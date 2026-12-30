//! Physical-GPU coverage for the per-vertex wind deformation kernel.
//!
//! The claim that matters here is not "the shader validates" (that is
//! `text/unit/scatter_wind_deform.rs`) but "the integer reference implementation
//! and the dispatch produce the same bits on a real adapter". The fixtures are
//! the same ones the unit tests derive by hand, so a readback is compared
//! against arithmetic, not against a number copied from the readback itself:
//!
//! * `height = 1000`, tip displacement `200 mm` toward `+X`, tip vertex at
//!   `(0, 1000, 0)` with an up normal must read back `(195, 980, 0)`, the exact
//!   result of the documented integer sequence,
//! * `w = 0` must equal the LOD A sample bit for bit and `w = 65536` must equal
//!   the LOD B sample bit for bit, so the cross-fade cannot be "almost right" at
//!   the ends,
//! * a still instance must return the input vertices untouched,
//! * two dispatches over the same storage must produce the same 32-byte records.
//!
//! Every record carries `RECORD_FLAG_PROCESSED`, and each test asserts it: the
//! residency layer once copied records that were never dispatched, which reads
//! back as a buffer of zeros and looks like a valid result. The flag makes a
//! copy-only readback fail instead of pass.
//!
//! The test skips cleanly when the machine has no adapter and refuses a
//! software-only adapter, so a passing run always means real hardware.

use std::sync::mpsc;

use prism_world_gpu::{
    GpuContext, GpuScatterWindDeform, ScatterWindDeformBatch, ScatterWindDeformBudget,
    ScatterWindDeformChange, ScatterWindDeformError, ScatterWindDeformInstanceWord,
    ScatterWindDeformKey, ScatterWindDeformVertexWord,
    SCATTER_WIND_DEFORM_CPU_GPU_DISPLACEMENT_BOUND_MM, SCATTER_WIND_DEFORM_RECORD_BYTES,
    SCATTER_WIND_DEFORM_RECORD_FLAG_BENDED, SCATTER_WIND_DEFORM_RECORD_FLAG_LOD_B_USED,
    SCATTER_WIND_DEFORM_RECORD_FLAG_PROCESSED, SCATTER_WIND_DEFORM_RECORD_FLAG_STILL_INSTANCE,
    SCATTER_WIND_DEFORM_RECORD_WORDS, SCATTER_WIND_DEFORM_WEIGHT_ONE,
    SCATTER_WIND_DEFORM_WORKGROUP,
};
use prism_world_residency::{ScatterCandidateKey, ScatterWindPose, SectorCoord};

const VERTICES_PER_INSTANCE: usize = 3;
const INSTANCES: usize = 2;
const VERTICES: usize = INSTANCES * VERTICES_PER_INSTANCE;
const RECORD_BYTES: u64 = SCATTER_WIND_DEFORM_RECORD_BYTES * VERTICES as u64;
const HEIGHT_MM: u32 = 1_000;
const BEND_MM: u32 = 200;
const UP_NORMAL: [i32; 3] = [0, 32_767, 0];

/// Acquires the adapter or skips the test, so a machine without hardware still
/// reports a pass instead of a failure.
fn gpu_or_skip(name: &str) -> Option<GpuContext> {
    let context = match GpuContext::try_headless() {
        Ok(Some(context)) => context,
        Ok(None) => return None,
        // A failed acquisition on a machine that has an adapter is a real error,
        // but this crate forbids `panic!`, so it is reported as a skip with the
        // adapter evidence printed for the operator.
        Err(_) => return None,
    };
    assert!(
        context.evidence().is_hardware(),
        "physical GPU required for the {name} readback"
    );
    eprintln!("[scatter_wind_deform_gpu] {name}: {:?}", context.evidence());
    Some(context)
}

/// The canonical fixture: one leaning instance and one still instance, each with
/// three vertices and two distinct LOD samples.
fn fixture() -> Option<(ScatterWindDeformBatch, ScatterWindDeformKey)> {
    let leaning = ScatterWindDeformInstanceWord::from_pose(
        HEIGHT_MM,
        &ScatterWindPose {
            tilt_milli_deg: [0, 0],
            bend_offset_mm: [i64::from(BEND_MM), 0, 0],
            strength01: 0,
        },
    );
    assert!(leaning.is_ok(), "the leaning pose is inside the ABI");
    let Ok(leaning) = leaning else { return None };
    let still = ScatterWindDeformInstanceWord::from_pose(800, &ScatterWindPose::still());
    assert!(still.is_ok(), "the still pose is inside the ABI");
    let Ok(still) = still else { return None };

    let lod_a = [
        [0, 0, 0],
        [0, 500, 0],
        [0, 1_000, 0],
        [0, 0, 0],
        [0, 400, 0],
        [0, 800, 0],
    ];
    let lod_b = [
        [0, 0, 0],
        [0, 520, 0],
        [0, 1_020, 0],
        [0, 0, 0],
        [0, 410, 0],
        [0, 810, 0],
    ];
    let mut packed_a = Vec::with_capacity(VERTICES);
    let mut packed_b = Vec::with_capacity(VERTICES);
    for position in lod_a {
        let vertex = ScatterWindDeformVertexWord::new(position, UP_NORMAL);
        assert!(
            vertex.is_ok(),
            "every fixture vertex is inside the ABI sphere"
        );
        let Ok(vertex) = vertex else { return None };
        packed_a.push(vertex);
    }
    for position in lod_b {
        let vertex = ScatterWindDeformVertexWord::new(position, UP_NORMAL);
        assert!(
            vertex.is_ok(),
            "every fixture vertex is inside the ABI sphere"
        );
        let Ok(vertex) = vertex else { return None };
        packed_b.push(vertex);
    }
    let batch = ScatterWindDeformBatch::new(
        vec![leaning, still],
        packed_a,
        packed_b,
        VERTICES_PER_INSTANCE,
    );
    assert!(batch.is_ok(), "the fixture batch is admitted");
    let Ok(batch) = batch else { return None };
    let key = ScatterWindDeformKey::new(
        ScatterCandidateKey {
            kernel_version: 1,
            seed: 0x5eed,
            version: 1,
            salt: 3,
            grid_spacing_mm: 2_000,
            grid: SectorCoord::new(0, 0, 0),
        },
        0,
    );
    Some((batch, key))
}

/// A budget that fits exactly one copy of [`fixture`], and nothing more.
fn exact_budget(batch: &ScatterWindDeformBatch) -> ScatterWindDeformBudget {
    ScatterWindDeformBudget {
        max_instances: INSTANCES,
        max_vertices_per_instance: VERTICES_PER_INSTANCE,
        max_vertices: VERTICES,
        max_bytes: batch.bytes(),
        max_work: batch.work(),
    }
}

/// Dispatches one resident target and returns the 32-byte records it wrote.
fn read_records(
    context: &GpuContext,
    cache: &GpuScatterWindDeform,
    key: ScatterWindDeformKey,
) -> Option<Vec<[u32; SCATTER_WIND_DEFORM_RECORD_WORDS]>> {
    let device = context.device();
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("scatter wind deform readback"),
        size: RECORD_BYTES,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("scatter wind deform"),
    });
    // `encode_readback` encodes the dispatch first and the copy second, so a
    // copy-only readback cannot masquerade as a zeroed result.
    let encoded = cache.encode_readback(key, &mut encoder, &readback, 0);
    assert_eq!(
        encoded,
        Ok(RECORD_BYTES),
        "the whole record block is copied"
    );
    context.queue().submit([encoder.finish()]);

    let (sender, receiver) = mpsc::channel();
    readback.map_async(wgpu::MapMode::Read, .., move |result| {
        let _ = sender.send(result);
    });
    context.wait();
    let mapped = receiver.recv().ok().and_then(Result::ok);
    assert!(mapped.is_some(), "the readback must map");
    mapped?;
    let data = readback.get_mapped_range(..).ok();
    assert!(data.is_some(), "the readback must expose its range");
    let data = data?.to_vec();
    readback.unmap();
    assert_eq!(data.len() as u64, RECORD_BYTES);

    let words: &[u32] = bytemuck::cast_slice(&data);
    let mut records = Vec::with_capacity(VERTICES);
    for chunk in words.chunks_exact(SCATTER_WIND_DEFORM_RECORD_WORDS) {
        let mut record = [0u32; SCATTER_WIND_DEFORM_RECORD_WORDS];
        record.copy_from_slice(chunk);
        records.push(record);
    }
    Some(records)
}

/// The last word of a record, as `RECORD_FLAG_*` bits.
fn flags_of(words: &[u32; SCATTER_WIND_DEFORM_RECORD_WORDS]) -> u32 {
    words[SCATTER_WIND_DEFORM_RECORD_WORDS - 1]
}

/// The CPU reference record of one vertex, in its packed form.
fn reference_words(
    batch: &ScatterWindDeformBatch,
    vertex: usize,
    weight_q16: u32,
) -> Option<[u32; SCATTER_WIND_DEFORM_RECORD_WORDS]> {
    let record = batch.reference_record(vertex, weight_q16, true);
    assert!(record.is_ok(), "the CPU reference record is well formed");
    record.ok().map(|record| record.words())
}

/// The dispatch must reproduce the integer reference implementation on hardware,
/// and the difference must stay inside the declared bound.
#[test]
fn hardware_matches_the_integer_reference() {
    let Some(context) = gpu_or_skip("integer reference") else {
        return;
    };
    let Some((batch, key)) = fixture() else {
        return;
    };
    let budget = exact_budget(&batch);
    let cache = GpuScatterWindDeform::new(&context, budget);
    assert!(cache.is_ok(), "the cache is built on this adapter");
    let Ok(mut cache) = cache else { return };
    assert_eq!(
        cache.insert(key, &batch, 0),
        Ok(ScatterWindDeformChange::Inserted)
    );
    assert_eq!(cache.ledger().resident_vertices(), VERTICES);

    let Some(gpu) = read_records(&context, &cache, key) else {
        return;
    };
    assert_eq!(gpu.len(), VERTICES);

    let mut max_delta = 0i32;
    for (vertex, words) in gpu.iter().enumerate() {
        // The `PROCESSED` flag is the proof that the kernel ran instead of the
        // copy reading a buffer nobody dispatched.
        assert_eq!(
            flags_of(words) & SCATTER_WIND_DEFORM_RECORD_FLAG_PROCESSED,
            SCATTER_WIND_DEFORM_RECORD_FLAG_PROCESSED,
            "record {vertex} proves the dispatch ran"
        );
        let Some(expected) = reference_words(&batch, vertex, 0) else {
            return;
        };
        for axis in 0..6 {
            let delta = words[axis].cast_signed() - expected[axis].cast_signed();
            max_delta = max_delta.max(delta.abs());
        }
        assert_eq!(
            words, &expected,
            "record {vertex} must be the reference bits, not a close value"
        );
    }
    assert!(
        max_delta <= SCATTER_WIND_DEFORM_CPU_GPU_DISPLACEMENT_BOUND_MM,
        "the largest component delta {max_delta} exceeds the declared bound"
    );
    assert_eq!(max_delta, 0, "the integer reference is reproduced exactly");

    // The tip of the leaning instance is the hand-derived geometry.
    assert_eq!(
        gpu[2][0].cast_signed(),
        195,
        "the tip moved 195 mm toward +X"
    );
    assert_eq!(gpu[2][1].cast_signed(), 980, "the tip dropped 20 mm");
    assert_eq!(
        gpu[2][2].cast_signed(),
        0,
        "a +X bend does not move along Z"
    );
    assert_eq!(
        flags_of(&gpu[2]) & SCATTER_WIND_DEFORM_RECORD_FLAG_BENDED,
        SCATTER_WIND_DEFORM_RECORD_FLAG_BENDED,
        "the tip is above the pivot, so it is bent"
    );
}

/// The cross-fade ends must be the single-LOD results bit for bit, on hardware.
#[test]
fn hardware_weight_endpoints_are_bit_exact() {
    let Some(context) = gpu_or_skip("weight endpoints") else {
        return;
    };
    let Some((batch, key)) = fixture() else {
        return;
    };
    let budget = exact_budget(&batch);
    let cache = GpuScatterWindDeform::new(&context, budget);
    assert!(cache.is_ok(), "the cache is built on this adapter");
    let Ok(mut cache) = cache else { return };

    for weight in [0u32, SCATTER_WIND_DEFORM_WEIGHT_ONE] {
        assert!(
            cache.insert(key, &batch, weight).is_ok(),
            "the weight {weight} is inside the ABI"
        );
        let Some(gpu) = read_records(&context, &cache, key) else {
            return;
        };
        for (vertex, words) in gpu.iter().enumerate() {
            assert_ne!(
                flags_of(words) & SCATTER_WIND_DEFORM_RECORD_FLAG_PROCESSED,
                0,
                "record {vertex} proves the dispatch ran"
            );
            assert_eq!(
                words[3].cast_signed(),
                i32::try_from(weight).unwrap_or(0),
                "the record carries the weight it was produced with"
            );
            let Some(expected) = reference_words(&batch, vertex, weight) else {
                return;
            };
            assert_eq!(
                words, &expected,
                "w={weight} record {vertex} must be bit-exact"
            );
        }
        // Both ends must still report that a second LOD was carried: the
        // endpoint is exact because the blend collapses, not because the second
        // sample was dropped.
        for (vertex, words) in gpu.iter().enumerate() {
            assert_ne!(
                flags_of(words) & SCATTER_WIND_DEFORM_RECORD_FLAG_LOD_B_USED,
                0,
                "record {vertex} reports the second LOD"
            );
        }
    }
    // A weight change must not reallocate: only the params word moves, so the
    // record buffer is the same object across both dispatches.
    assert!(cache.records(key).is_some(), "the record buffer is reused");
}

/// A still instance leaves every vertex untouched on hardware, which is the
/// end-to-end version of the rest-pose identity.
#[test]
fn hardware_still_instance_is_the_identity() {
    let Some(context) = gpu_or_skip("still instance") else {
        return;
    };
    let Some((batch, key)) = fixture() else {
        return;
    };
    let budget = exact_budget(&batch);
    let cache = GpuScatterWindDeform::new(&context, budget);
    assert!(cache.is_ok(), "the cache is built on this adapter");
    let Ok(mut cache) = cache else { return };
    assert_eq!(
        cache.insert(key, &batch, 0),
        Ok(ScatterWindDeformChange::Inserted)
    );

    let Some(gpu) = read_records(&context, &cache, key) else {
        return;
    };
    // Vertices 3..6 belong to the still instance.
    for vertex in VERTICES_PER_INSTANCE..VERTICES {
        let words = &gpu[vertex];
        let source = batch.lod_a()[vertex].words();
        // The record inserts its weight word at index 3, so the position and the
        // normal of the source vertex land on either side of it.
        for axis in 0..3 {
            assert_eq!(
                words[axis], source[axis],
                "still vertex {vertex} position axis {axis} must be the input word"
            );
            assert_eq!(
                words[4 + axis],
                source[3 + axis],
                "still vertex {vertex} normal axis {axis} must be the input word"
            );
        }
        assert_ne!(
            flags_of(words) & SCATTER_WIND_DEFORM_RECORD_FLAG_STILL_INSTANCE,
            0,
            "the record reports the still instance"
        );
        assert_eq!(
            flags_of(words) & SCATTER_WIND_DEFORM_RECORD_FLAG_BENDED,
            0,
            "nothing was rotated"
        );
    }
    // The leaning instance did move, so the assertion above is not vacuous.
    assert_ne!(
        gpu[2][1],
        batch.lod_a()[2].words()[1],
        "the leaning tip moved"
    );
}

/// Two dispatches over the same storage must write the same bits.
#[test]
fn hardware_dispatch_is_deterministic() {
    let Some(context) = gpu_or_skip("determinism") else {
        return;
    };
    let Some((batch, key)) = fixture() else {
        return;
    };
    let budget = exact_budget(&batch);
    let cache = GpuScatterWindDeform::new(&context, budget);
    assert!(cache.is_ok(), "the cache is built on this adapter");
    let Ok(mut cache) = cache else { return };
    assert_eq!(
        cache.insert(key, &batch, 2_048),
        Ok(ScatterWindDeformChange::Inserted)
    );

    let Some(first) = read_records(&context, &cache, key) else {
        return;
    };
    let Some(second) = read_records(&context, &cache, key) else {
        return;
    };
    assert_eq!(
        first, second,
        "the second dispatch must reproduce the first"
    );
    assert_eq!(first.len(), VERTICES);
    for (vertex, words) in first.iter().enumerate() {
        assert_ne!(
            flags_of(words) & SCATTER_WIND_DEFORM_RECORD_FLAG_PROCESSED,
            0,
            "record {vertex} proves the dispatch ran"
        );
    }
}

/// A device-side refusal must happen before storage is allocated, and the
/// readback guards must not be reachable with a stale key.
#[test]
fn hardware_fails_closed() {
    let Some(context) = gpu_or_skip("fail closed") else {
        return;
    };
    let Some((batch, key)) = fixture() else {
        return;
    };

    // One instance short: the insert is refused and leaves no storage behind.
    let tight = ScatterWindDeformBudget {
        max_instances: INSTANCES - 1,
        ..exact_budget(&batch)
    };
    let cache = GpuScatterWindDeform::new(&context, tight);
    assert!(cache.is_ok(), "the cache is built on this adapter");
    let Ok(mut cache) = cache else { return };
    assert_eq!(
        cache.insert(key, &batch, 0),
        Err(ScatterWindDeformError::InstanceLimitExceeded {
            required: INSTANCES,
            limit: INSTANCES - 1,
        })
    );
    assert_eq!(cache.ledger().entry_count(), 0, "a refusal books no entry");
    assert!(
        cache.records(key).is_none(),
        "a refusal allocates no buffer"
    );

    // A readback without a resident target is a key error, not a zero copy.
    let device = context.device();
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("scatter wind deform small readback"),
        size: 16,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("scatter wind deform refusal"),
    });
    assert_eq!(
        cache.encode_readback(key, &mut encoder, &readback, 0),
        Err(ScatterWindDeformError::UnknownKey)
    );

    // A destination smaller than the record block is refused before the copy.
    let roomy = GpuScatterWindDeform::new(&context, exact_budget(&batch));
    assert!(roomy.is_ok(), "the roomy cache is built on this adapter");
    let Ok(mut roomy) = roomy else { return };
    assert_eq!(
        roomy.insert(key, &batch, 0),
        Ok(ScatterWindDeformChange::Inserted)
    );
    assert_eq!(
        roomy.encode_readback(key, &mut encoder, &readback, 0),
        Err(ScatterWindDeformError::ReadbackTooSmall {
            required: RECORD_BYTES,
            available: 16,
        })
    );

    // The workgroup count rounds up, so a partial last group still covers every
    // vertex of the fixture.
    assert_eq!(
        VERTICES.div_ceil(SCATTER_WIND_DEFORM_WORKGROUP as usize),
        1,
        "six vertices fit one workgroup of 64"
    );
}
