//! Physical-GPU coverage for the scatter wind placement pose application.
//!
//! The claim that matters here is not "the shader validates" (that is
//! `text/unit/scatter_wind_placement.rs`) but "the lean actually reaches the
//! record on a device": this test uploads real 116-byte placement records, runs
//! the pose kernel on a hardware adapter, copies the v2 records back and decodes
//! the normal words by hand.
//!
//! Fixtures are chosen so the expected result is exact geometry, not a number
//! copied from the implementation:
//!
//! * a 30 degree lean toward +X on an up normal must give `(sin 30, cos 30, 0)`,
//! * a 45 degree lean toward +X on a +Z normal must give `(sin 45, 0, cos 45)`,
//! * a normal that already points along the lean axis has no perpendicular
//!   component and must stay untouched with a reported lean of `0`, which is how
//!   the ABI distinguishes "no rotation happened" from "wind was not applied",
//! * a still pose must leave the whole 116-byte record byte-identical to the
//!   producer's v1 record.
//!
//! The CPU golden twin in `text/reference/` is compared against the readback
//! with an absolute tolerance, because Metal and libm `sin`/`cos` differ by a few
//! ULP; the exact-geometry assertions above are checked independently at 1e-5.
//!
//! The test skips cleanly when the machine has no adapter and refuses a
//! software-only adapter, so a passing run always means real hardware.

#[path = "../reference/scatter_wind_placement.rs"]
mod reference;

use std::num::NonZeroUsize;
use std::sync::mpsc;

use prism_world_gpu::{
    GpuContext, GpuScatterWindPlacement, ScatterWindPlacementBudget, ScatterWindPoseScratch,
    ScatterWindPoseWord, SCATTER_WIND_PLACEMENT_NORMAL_WORD, SCATTER_WIND_PLACEMENT_RECORD_BYTES,
    SCATTER_WIND_PLACEMENT_RECORD_WORDS, SCATTER_WIND_PLACEMENT_TILT_WORD, SCATTER_WIND_POSE_BYTES,
};

const INSTANCES: usize = 6;
const BYTES: u64 = SCATTER_WIND_PLACEMENT_RECORD_BYTES * INSTANCES as u64;

type Record = [u32; SCATTER_WIND_PLACEMENT_RECORD_WORDS];

/// Acquires a hardware adapter, or `None` when this machine has no adapter.
fn gpu_or_skip(name: &str) -> Option<GpuContext> {
    let context = match GpuContext::try_headless() {
        Ok(Some(context)) => context,
        Ok(None) => {
            eprintln!("[scatter_wind_placement_gpu] {name}: no adapter, skipped");
            return None;
        }
        Err(error) => panic!("scatter wind placement adapter acquisition failed: {error:?}"),
    };
    assert!(
        context.evidence().is_hardware(),
        "physical GPU required for the scatter wind placement readback"
    );
    eprintln!(
        "[scatter_wind_placement_gpu] {name}: {:?}",
        context.evidence()
    );
    Some(context)
}

/// Builds one v1 producer record: identity prefix, i128 millimetre position,
/// f32 normal, acceptance/rank, zero height numerator and the reserved zero.
fn record(position_mm: [i64; 3], normal: [f32; 3]) -> Record {
    let mut words = [0u32; SCATTER_WIND_PLACEMENT_RECORD_WORDS];
    for (index, prefix) in words.iter_mut().enumerate().take(6) {
        *prefix = index as u32 + 1;
    }
    for (axis, value) in position_mm.iter().enumerate() {
        let limb_base = 6 + axis * 4;
        let wide = i128::from(*value);
        for limb in 0..4 {
            words[limb_base + limb] = (wide >> (32 * limb)) as u32;
        }
    }
    for (offset, component) in normal.iter().enumerate() {
        words[SCATTER_WIND_PLACEMENT_NORMAL_WORD + offset] = component.to_bits();
    }
    words[21] = 1;
    words[22] = 7;
    words
}

/// The producer records every instance is built from: up / +Z / along-axis
/// normals, one per pose kind exercised below.
fn base_records() -> [Record; INSTANCES] {
    [
        record([1_000, 0, 0], [0.0, 1.0, 0.0]),
        record([2_000, 0, 0], [0.0, 1.0, 0.0]),
        record([3_000, 0, 0], [0.0, 0.0, 1.0]),
        record([4_000, 0, 0], [1.0, 0.0, 0.0]),
        record([5_000, 0, 0], [0.0, 1.0, 0.0]),
        record([6_000, 0, 0], [0.0, 1.0, 0.0]),
    ]
}

/// Decodes the normal words of one v1/v2 record.
fn normal_of(words: &Record) -> [f32; 3] {
    [
        f32::from_bits(words[SCATTER_WIND_PLACEMENT_NORMAL_WORD]),
        f32::from_bits(words[SCATTER_WIND_PLACEMENT_NORMAL_WORD + 1]),
        f32::from_bits(words[SCATTER_WIND_PLACEMENT_NORMAL_WORD + 2]),
    ]
}

/// Absolute distance of the decoded normal from unit length.
fn length_error(normal: [f32; 3]) -> f32 {
    let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
    (length - 1.0).abs()
}

fn assert_close(actual: [f32; 3], expected: [f32; 3], name: &str) {
    for axis in 0..3 {
        assert!(
            (actual[axis] - expected[axis]).abs() < 1e-5,
            "{name}: axis {axis} is {} but expected {} (whole vector {actual:?})",
            actual[axis],
            expected[axis]
        );
    }
}

/// Runs the pose kernel on the device and returns the v2 record words.
fn apply_on_device(context: &GpuContext, poses: &[ScatterWindPoseWord]) -> Vec<Record> {
    let device = context.device();
    let flat: Vec<u32> = base_records().iter().flatten().copied().collect();
    let base_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("scatter wind placement base records"),
        size: BYTES,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    context
        .queue()
        .write_buffer(&base_buffer, 0, bytemuck::cast_slice(&flat));

    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("scatter wind placement readback"),
        size: BYTES,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let stage = GpuScatterWindPlacement::new(
        context,
        &base_buffer,
        NonZeroUsize::new(INSTANCES).expect("non-zero capacity"),
        1 << 20,
    )
    .expect("scatter wind placement stage");
    assert_eq!(stage.capacity(), INSTANCES);
    assert_eq!(
        stage.logical_bytes(),
        BYTES + SCATTER_WIND_POSE_BYTES * INSTANCES as u64 + SCATTER_WIND_POSE_BYTES,
        "pose side-band plus v2 records plus the dispatch uniform"
    );

    let mut scratch =
        ScatterWindPoseScratch::new(ScatterWindPlacementBudget::for_instances(INSTANCES));
    for pose in poses {
        scratch.push(*pose).expect("stage pose");
    }
    stage
        .upload_poses(&scratch, poses.len())
        .expect("upload poses");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("scatter wind placement"),
    });
    stage
        .encode(&mut encoder, poses.len())
        .expect("encode pose application");
    stage
        .encode_records_readback(&mut encoder, &readback, 0, poses.len())
        .expect("encode readback");
    context.queue().submit([encoder.finish()]);

    let (sender, receiver) = mpsc::channel();
    readback.map_async(wgpu::MapMode::Read, .., move |result| {
        sender.send(result).expect("readback receiver");
    });
    context.wait();
    receiver
        .recv()
        .expect("readback callback")
        .expect("readback mapping");
    let data = readback
        .get_mapped_range(..)
        .expect("mapped readback range")
        .to_vec();
    readback.unmap();

    let words: &[u32] = bytemuck::cast_slice(&data);
    assert_eq!(words.len(), INSTANCES * SCATTER_WIND_PLACEMENT_RECORD_WORDS);
    words
        .chunks_exact(SCATTER_WIND_PLACEMENT_RECORD_WORDS)
        .map(|chunk| {
            let mut record = [0u32; SCATTER_WIND_PLACEMENT_RECORD_WORDS];
            record.copy_from_slice(chunk);
            record
        })
        .collect()
}

/// The lean must reach the record as a real rotation on real hardware.
#[test]
fn hardware_readback_applies_the_lean_to_record_normals() {
    let Some(context) = gpu_or_skip("lean") else {
        return;
    };

    let still = ScatterWindPoseWord::from_tilt([0, 0], 0, 0).expect("still pose");
    let thirty = ScatterWindPoseWord::from_tilt([30_000, 0], 1_000, 0).expect("30 degree lean");
    let forty_five = ScatterWindPoseWord::from_tilt([45_000, 0], 7_000, 0).expect("45 degree lean");
    // The normal of instance 3 already points along +X, so the lean axis has no
    // perpendicular component and the kernel must report "not tilted".
    let along_axis = ScatterWindPoseWord::from_tilt([30_000, 0], 500, 0).expect("degenerate lean");
    // A load without a lean must not move the normal.
    let load_only = ScatterWindPoseWord::from_tilt([0, 0], 9_000, 0).expect("load only");
    let poses = [still, thirty, forty_five, along_axis, load_only, thirty];

    let bases = base_records();
    let records = apply_on_device(&context, &poses);
    assert_eq!(records.len(), INSTANCES);

    // Instance 0: still pose, record byte-identical to the v1 producer bytes.
    assert_eq!(records[0], bases[0]);
    assert_eq!(records[0][SCATTER_WIND_PLACEMENT_TILT_WORD], 0);

    // Instance 1: 30 degrees toward +X on an up normal.
    assert_close(normal_of(&records[1]), [0.5, 0.866_025_4, 0.0], "30 degree");
    assert_eq!(records[1][SCATTER_WIND_PLACEMENT_TILT_WORD], 30_000);
    assert!(length_error(normal_of(&records[1])) < 1e-5);

    // Instance 2: 45 degrees toward +X on a +Z normal.
    assert_close(
        normal_of(&records[2]),
        [0.707_106_77, 0.0, 0.707_106_77],
        "45 degree",
    );
    assert_eq!(records[2][SCATTER_WIND_PLACEMENT_TILT_WORD], 45_000);

    // Instance 3: degenerate perpendicular component, so nothing rotates and the
    // record honestly reports a zero applied lean.
    assert_eq!(normal_of(&records[3]), [1.0, 0.0, 0.0]);
    assert_eq!(records[3][SCATTER_WIND_PLACEMENT_TILT_WORD], 0);

    // Instance 4: load only.
    assert_eq!(normal_of(&records[4]), [0.0, 1.0, 0.0]);
    assert_eq!(records[4][SCATTER_WIND_PLACEMENT_TILT_WORD], 0);

    // Instance 5: repeats instance 1, so the kernel is a per-row function.
    assert_eq!(normal_of(&records[5]), normal_of(&records[1]));

    // Everything outside the normal and the v2 lean word is preserved exactly:
    // identity, i128 position limbs, acceptance/rank, height numerator and the
    // invalid flag all survive the round trip.
    for (index, produced) in records.iter().enumerate() {
        assert_eq!(
            produced[0..18],
            bases[index][0..18],
            "record {index} prefix"
        );
        assert_eq!(
            produced[21..28],
            bases[index][21..28],
            "record {index} tail"
        );
    }

    // The device agrees with the CPU golden twin within an ULP-scale tolerance.
    for (index, pose) in poses.iter().enumerate() {
        let (twin, applied) = reference::tilted_normal(pose.words(), normal_of(&bases[index]));
        assert_eq!(
            records[index][SCATTER_WIND_PLACEMENT_TILT_WORD], applied,
            "record {index} applied lean"
        );
        assert_close(normal_of(&records[index]), twin, "golden twin");
    }

    eprintln!(
        "[scatter_wind_placement_gpu] lean readback: 30deg={:?} 45deg={:?} degenerate={:?}",
        normal_of(&records[1]),
        normal_of(&records[2]),
        normal_of(&records[3])
    );
}

/// Replaying the same batch must be bit-identical: the stage and the kernel hold
/// no cross-batch state, so a frame replay cannot drift.
#[test]
fn hardware_replay_is_bit_identical() {
    let Some(context) = gpu_or_skip("replay") else {
        return;
    };
    let poses: Vec<ScatterWindPoseWord> = (0..INSTANCES)
        .map(|index| {
            ScatterWindPoseWord::from_tilt([1_000 * index as i32, 0], 0, 0)
                .expect("in-contract lean")
        })
        .collect();
    let first = apply_on_device(&context, &poses);
    let second = apply_on_device(&context, &poses);
    assert_eq!(
        first, second,
        "replaying the same batch must be bit-identical"
    );
    assert_eq!(
        first[INSTANCES - 1][SCATTER_WIND_PLACEMENT_TILT_WORD] as usize,
        1_000 * (INSTANCES - 1)
    );
}
