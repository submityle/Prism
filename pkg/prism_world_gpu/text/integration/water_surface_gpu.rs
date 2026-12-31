//! Physical-GPU coverage for the water-surface vertex expansion.
//!
//! The claim under test is not that the kernel parses (that is
//! `text/unit/water_surface_geometry.rs`, and the shader gate below) but that a
//! real adapter expands the 64-byte cell records into exactly the vertex bytes the
//! host twin and the welded CPU mesh produce. Three properties are asserted:
//!
//! * the readback is byte-identical to `text/reference/water_surface.rs`, the
//!   independent host implementation that reads only record bytes;
//! * every readback vertex is the welded mesh's vertex for its lattice corner, so
//!   the seam the CPU guarantees survives the device round trip;
//! * the same upload dispatched twice yields byte-identical vertices, and every
//!   capacity, byte-budget and readback ceiling refuses before writing.
//!
//! The test skips cleanly when the machine has no adapter and refuses a
//! software-only adapter, so a passing run always means real hardware.

use std::num::NonZeroUsize;
use std::sync::mpsc;

use prism_world_gpu::{
    corner_lattice, GpuContext, GpuWaterSurface, WaterCellCoord, WaterCellSample,
    WaterSurfaceBudget, WaterSurfaceCellRecord, WaterSurfaceError, WaterSurfaceMesh,
    WaterSurfaceProfile, WaterSurfaceVertex, WaterSurfaceWorld, WATER_SURFACE_CELL_RECORD_BYTES,
    WATER_SURFACE_ENTRY, WATER_SURFACE_VERTEX_BYTES_PER_RECORD, WATER_SURFACE_WGSL,
    WATER_SURFACE_WORKGROUP,
};

#[path = "../reference/water_surface.rs"]
mod twin;

/// Acquires a hardware adapter, or `None` when this machine has no adapter.
fn gpu_or_skip(name: &str) -> Option<GpuContext> {
    let context = match GpuContext::try_headless() {
        Ok(Some(context)) => context,
        Ok(None) => {
            eprintln!("[water_surface_gpu] {name}: no adapter, skipped");
            return None;
        }
        Err(error) => panic!("water surface adapter acquisition failed: {error:?}"),
    };
    assert!(
        context.evidence().is_hardware(),
        "physical GPU required for the water surface readback"
    );
    eprintln!("[water_surface_gpu] {name}: {:?}", context.evidence());
    Some(context)
}

/// The fixture profile.
fn profile() -> WaterSurfaceProfile {
    WaterSurfaceProfile::baseline()
}

/// A wet sample at `(x, z)`.
fn sample(x: i32, z: i32, elevation: i32, water: u32, accumulation: u64) -> WaterCellSample {
    WaterCellSample::new(
        WaterCellCoord::new(x, z),
        elevation,
        water,
        0,
        1_000,
        accumulation,
    )
}

/// Two parallel reaches plus one pond: 5 cells, 4 shared lattice corners.
fn world() -> WaterSurfaceWorld {
    WaterSurfaceWorld::new()
        .with_reach(vec![WaterCellCoord::new(0, 0), WaterCellCoord::new(1, 0)])
        .with_reach(vec![WaterCellCoord::new(0, 1), WaterCellCoord::new(1, 1)])
        .with_pond(WaterCellCoord::new(4, 4))
        .with_sample(sample(0, 0, 10, 500, 0))
        .with_sample(sample(1, 0, 10, 500, 4_096))
        .with_sample(sample(0, 1, 12, 250, 0))
        .with_sample(sample(1, 1, 12, 250, 4_096))
        .with_sample(sample(4, 4, 8, 1_000, 0))
}

/// Builds the fixture mesh with the unlimited budget.
fn mesh() -> WaterSurfaceMesh {
    WaterSurfaceMesh::build(&world(), &profile(), &WaterSurfaceBudget::unlimited())
        .expect("the fixture is inside every admitted domain")
}

/// Creates a readback buffer of `bytes`, for a `MAP_READ | COPY_DST` copy.
fn readback_buffer(context: &GpuContext, label: &str, bytes: u64) -> wgpu::Buffer {
    context.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    })
}

/// Unwraps the error of `result`, panicking with `context` for an `Ok`.
fn expect_err<T>(result: Result<T, WaterSurfaceError>, context: &str) -> WaterSurfaceError {
    match result {
        Ok(_) => panic!("{context}: expected a refusal"),
        Err(error) => error,
    }
}

/// Submits `encode`, waits for the queue and returns the mapped bytes.
fn submit_and_read(
    context: &GpuContext,
    readback: &wgpu::Buffer,
    encode: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer),
) -> Vec<u8> {
    let mut encoder = context
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("water surface"),
        });
    encode(&mut encoder, readback);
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
    data
}

/// Runs the stage once and returns the expanded vertex bytes.
fn expand_on_device(context: &GpuContext, records: &[WaterSurfaceCellRecord]) -> Vec<u8> {
    let cells = records.len();
    let bytes = cells as u64 * WATER_SURFACE_VERTEX_BYTES_PER_RECORD;
    let readback = readback_buffer(context, "water surface readback", bytes);
    let stage = GpuWaterSurface::new(
        context,
        &profile(),
        NonZeroUsize::new(cells).expect("non-zero capacity"),
        1 << 20,
    )
    .expect("water surface stage");
    assert_eq!(stage.capacity(), cells);
    assert_eq!(stage.cell_mm(), profile().cell_mm);
    assert_eq!(
        stage.logical_bytes(),
        cells as u64 * (WATER_SURFACE_CELL_RECORD_BYTES as u64)
            + cells as u64 * WATER_SURFACE_VERTEX_BYTES_PER_RECORD
            + 16,
        "records plus vertices plus the dispatch uniform"
    );
    stage.upload(records).expect("upload records");
    submit_and_read(context, &readback, |encoder, readback| {
        stage.encode(encoder, cells).expect("encode expansion");
        stage
            .encode_readback(encoder, readback, 0, cells)
            .expect("encode readback");
    })
}

#[test]
fn the_shader_is_the_documented_integer_kernel() {
    use wgpu::naga::{AddressSpace, ScalarKind, StorageAccess, TypeInner};

    let source = WATER_SURFACE_WGSL;
    let module = wgpu::naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("water surface: {}", error.emit_to_string(source)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("water surface: {error}"));

    let [entry] = module.entry_points.as_slice() else {
        panic!("water surface must expose exactly one entry point");
    };
    assert_eq!(entry.name, WATER_SURFACE_ENTRY);
    assert_eq!(entry.workgroup_size, [WATER_SURFACE_WORKGROUP, 1, 1]);

    let mut bindings = std::collections::BTreeMap::new();
    for (_, variable) in module.global_variables.iter() {
        if let Some(binding) = variable.binding {
            assert_eq!(binding.group, 0);
            assert!(bindings.insert(binding.binding, variable).is_none());
        }
    }
    assert_eq!(bindings.len(), 3);
    assert_eq!(bindings[&0].space, AddressSpace::Uniform);
    assert_eq!(
        bindings[&1].space,
        AddressSpace::Storage {
            access: StorageAccess::LOAD,
        },
        "cell records are read-only"
    );
    assert_eq!(
        bindings[&2].space,
        AddressSpace::Storage {
            access: StorageAccess::LOAD | StorageAccess::STORE,
        },
        "vertices are read-write"
    );
    for (_, ty) in module.types.iter() {
        match ty.inner {
            TypeInner::Scalar(scalar)
            | TypeInner::Atomic(scalar)
            | TypeInner::Vector { scalar, .. } => {
                assert_ne!(scalar.kind, ScalarKind::Float, "the kernel is integer-only");
                assert!(scalar.width <= 4);
            }
            _ => {}
        }
    }
}

#[test]
fn hardware_readback_is_byte_identical_to_the_host_twin() {
    let Some(context) = gpu_or_skip("readback parity") else {
        return;
    };
    let mesh = mesh();
    let records = mesh.records();
    let readback = expand_on_device(&context, records);
    let record_bytes = mesh.records_bytes();
    let expected = twin::bytes(&record_bytes, records.len(), profile().cell_mm).expect("twin");
    assert_eq!(readback.len(), expected.len());
    let mut differences = 0_u32;
    for (index, (got, want)) in readback.iter().zip(expected.iter()).enumerate() {
        if got != want {
            eprintln!("byte {index}: gpu {got} twin {want}");
            differences += 1;
        }
    }
    eprintln!(
        "[water_surface_gpu] {} cells, {} vertices, {differences} differing bytes",
        records.len(),
        readback.len() / 16
    );
    assert_eq!(differences, 0, "the device must reproduce the twin exactly");
    assert_eq!(readback, expected);
}

#[test]
fn every_readback_vertex_is_the_welded_mesh_vertex_of_its_corner() {
    let Some(context) = gpu_or_skip("weld parity") else {
        return;
    };
    let mesh = mesh();
    let readback = expand_on_device(&context, mesh.records());
    let record_bytes = mesh.records_bytes();
    let words =
        twin::vertices(&record_bytes, mesh.records().len(), profile().cell_mm).expect("twin");
    assert_eq!(readback.len(), words.len() * 16);
    let mut corners = 0_u32;
    for (index, record) in mesh.records().iter().enumerate() {
        for corner in 0..4_u8 {
            let word = words[index * 4 + corner as usize];
            let vertex =
                WaterSurfaceVertex::new(word[0] as i32, word[1] as i32, word[2] as i32, word[3]);
            let key = corner_lattice(record.coord(), corner).expect("in domain");
            let welded = mesh.vertex_at(key).expect("corner is on the surface");
            assert_eq!(vertex.to_bytes(), welded.to_bytes(), "corner {key:?}");
            // The bytes the device produced for this corner are the welded ones.
            let start = (index * 4 + corner as usize) * 16;
            assert_eq!(&readback[start..start + 16], &welded.to_bytes());
            corners += 1;
        }
    }
    assert_eq!(corners as usize, words.len());
    // The two reaches cover the 3 x 3 lattice block of z in 0..=2 (9 corners) and
    // the pond adds its own 2 x 2 block (4 corners), so 20 quad corners weld to 13.
    assert_eq!(mesh.vertices().len(), 13);
    eprintln!(
        "[water_surface_gpu] {} welded vertices for {corners} quad corners",
        mesh.vertices().len()
    );
}

#[test]
fn two_dispatches_of_one_upload_are_byte_identical() {
    let Some(context) = gpu_or_skip("determinism") else {
        return;
    };
    let mesh = mesh();
    let records = mesh.records();
    let first = expand_on_device(&context, records);
    let second = expand_on_device(&context, records);
    assert_eq!(first, second, "the kernel is deterministic on one adapter");
}

#[test]
fn the_stage_refuses_every_ceiling_before_writing() {
    let Some(context) = gpu_or_skip("fail-closed") else {
        return;
    };
    let mesh = mesh();
    let records = mesh.records();
    let cells = records.len();
    let capacity = NonZeroUsize::new(cells).expect("non-zero capacity");

    // A byte ceiling one under the footprint is refused before the first buffer.
    let footprint = cells as u64 * (WATER_SURFACE_CELL_RECORD_BYTES as u64)
        + cells as u64 * WATER_SURFACE_VERTEX_BYTES_PER_RECORD
        + 16;
    let error = expect_err(
        GpuWaterSurface::new(&context, &profile(), capacity, footprint - 1),
        "one byte under the footprint",
    );
    assert!(
        matches!(
            error,
            WaterSurfaceError::BufferBudgetExceeded {
                required,
                limit,
            } if required == footprint && limit == footprint - 1
        ),
        "{error:?}"
    );

    let stage = GpuWaterSurface::new(&context, &profile(), capacity, 1 << 20).expect("stage");

    // One record over the capacity is refused before the copy.
    let mut over = records.to_vec();
    over.push(records[0]);
    let error = expect_err(stage.upload(&over), "one record over capacity");
    assert!(
        matches!(error, WaterSurfaceError::CapacityExceeded { required, capacity } if required as usize == cells + 1 && capacity as usize == cells),
        "{error:?}"
    );

    let mut encoder = context
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("water surface refusal"),
        });

    // One cell over capacity is refused before a dispatch is encoded.
    let error = expect_err(
        stage.encode(&mut encoder, cells + 1),
        "one cell over capacity",
    );
    assert!(
        matches!(error, WaterSurfaceError::CapacityExceeded { required, capacity } if required as usize == cells + 1 && capacity as usize == cells),
        "{error:?}"
    );

    // A readback one byte short is refused by the range check.
    let short = readback_buffer(
        &context,
        "short",
        cells as u64 * WATER_SURFACE_VERTEX_BYTES_PER_RECORD - 1,
    );
    let error = expect_err(
        stage.encode_readback(&mut encoder, &short, 0, cells),
        "a short destination",
    );
    assert!(
        matches!(error, WaterSurfaceError::ReadbackTooShort { .. }),
        "{error:?}"
    );
    // Nothing was encoded, so submitting this encoder must not dispatch anything.
    context.queue().submit([encoder.finish()]);

    // The refused stage never dispatched, so its vertices are still zero.
    let readback = readback_buffer(
        &context,
        "untouched",
        cells as u64 * WATER_SURFACE_VERTEX_BYTES_PER_RECORD,
    );
    stage
        .upload(records)
        .expect("a valid upload after the refusals");
    let bytes = submit_and_read(&context, &readback, |encoder, readback| {
        stage
            .encode_readback(encoder, readback, 0, cells)
            .expect("readback without a dispatch");
    });
    assert!(bytes.iter().all(|byte| *byte == 0), "no dispatch ran");
}

#[test]
fn a_cell_over_capacity_is_refused_before_the_records_are_rewritten() {
    let Some(context) = gpu_or_skip("capacity") else {
        return;
    };
    let mesh = mesh();
    let records = mesh.records();
    let cells = records.len();
    let stage = GpuWaterSurface::new(
        &context,
        &profile(),
        NonZeroUsize::new(cells).expect("non-zero capacity"),
        1 << 20,
    )
    .expect("stage");
    stage.upload(records).expect("upload");

    // One record more than the capacity is refused by the length check, which runs
    // before anything is copied.
    let mut over = records.to_vec();
    over.push(records[0]);
    let error = expect_err(stage.upload(&over), "one record over capacity");
    assert!(
        matches!(error, WaterSurfaceError::CapacityExceeded { required, capacity } if required as usize == cells + 1 && capacity as usize == cells),
        "{error:?}"
    );

    // The previously uploaded records still expand correctly.
    let readback = readback_buffer(
        &context,
        "after refusal",
        cells as u64 * WATER_SURFACE_VERTEX_BYTES_PER_RECORD,
    );
    let bytes = submit_and_read(&context, &readback, |encoder, readback| {
        stage.encode(encoder, cells).expect("encode");
        stage
            .encode_readback(encoder, readback, 0, cells)
            .expect("readback");
    });
    let record_bytes = mesh.records_bytes();
    assert_eq!(
        bytes,
        twin::bytes(&record_bytes, records.len(), profile().cell_mm).expect("twin")
    );
}
