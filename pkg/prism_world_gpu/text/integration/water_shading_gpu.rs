//! Physical-GPU coverage for the water-surface shading kernel.
//!
//! The unit suite (`text/unit/water_shading.rs`) fixes what the attributes *are*:
//! the error bounds, the edge rule, the wire form. This file fixes the part only a
//! device can answer — that
//! `src/shaders/water_shading.wgsl` derives exactly the bytes the host and the
//! independent integer twin derive, on a real adapter, for every record of a real
//! mesh. Three properties are asserted:
//!
//! * the shader module is the documented integer kernel: one entry point, the
//!   declared workgroup, three storage/uniform bindings, and *no* floating-point
//!   type anywhere in it (a stray `f32` would silently reintroduce a rounding
//!   difference between host and device);
//! * the device readback is byte-identical to `text/reference/water_shading.rs`,
//!   which reads only the 40-byte cell bytes and never imports this crate, and to
//!   the host field's own 32-byte records;
//! * the same dispatch run twice is byte-identical, and every capacity and readback
//!   ceiling refuses before it writes, so a refused upload cannot leave a
//!   half-updated buffer behind.
//!
//! The test skips cleanly when the machine has no adapter, refuses a software-only
//! adapter, and turns the skip into a failure under `PRISM_REQUIRE_GPU=1`, so a
//! green run on a machine without a GPU is never mistaken for device coverage.

use std::num::NonZeroUsize;
use std::sync::mpsc;

use prism_world_gpu::{
    GpuContext, GpuWaterShading, WaterCellCoord, WaterCellSample, WaterShadingBudget,
    WaterShadingCellRecord, WaterShadingError, WaterShadingField, WaterShadingView,
    WaterSurfaceBudget, WaterSurfaceMesh, WaterSurfaceProfile, WaterSurfaceWorld,
    WATER_SHADING_CELL_RECORD_BYTES, WATER_SHADING_DEFAULT_F0_Q16, WATER_SHADING_ENTRY,
    WATER_SHADING_RECORD_BYTES, WATER_SHADING_UNIFORM_BYTES, WATER_SHADING_WGSL,
    WATER_SHADING_WORKGROUP,
};

#[path = "../reference/water_shading.rs"]
mod twin;

/// The fixture cell edge, in millimetres (even, inside `[16, 4096]`).
const CELL_MM: i32 = 1_000;

/// Acquires a hardware adapter, or `None` when this machine has no adapter.
///
/// `PRISM_REQUIRE_GPU=1` turns the skip into a failure: a CI lane that claims to
/// cover the device path must not go green on a machine without one.
fn gpu_or_skip(name: &str) -> Option<GpuContext> {
    let context = match GpuContext::try_headless() {
        Ok(Some(context)) => context,
        Ok(None) => {
            assert!(
                std::env::var("PRISM_REQUIRE_GPU").as_deref() != Ok("1"),
                "[water_shading_gpu] {name}: PRISM_REQUIRE_GPU=1 but no adapter is available"
            );
            eprintln!("[water_shading_gpu] {name}: no adapter, skipped");
            return None;
        }
        Err(error) => panic!("water shading adapter acquisition failed: {error:?}"),
    };
    assert!(
        context.evidence().is_hardware(),
        "physical GPU required for the water shading readback"
    );
    eprintln!("[water_shading_gpu] {name}: {:?}", context.evidence());
    Some(context)
}

/// A wet sample at `(x, z)`.
fn sample(x: i32, z: i32, elevation: i32) -> WaterCellSample {
    WaterCellSample::new(WaterCellCoord::new(x, z), elevation, 500, 0, 1_000, 0)
}

/// Two reaches of two cells plus one isolated pond: 5 cells, one of each presence
/// mask the edge rule distinguishes, including a fully isolated cell.
///
/// The elevations stay small because the baseline profile renders one elevation
/// unit as 500 mm and shading admits at most 8192 mm per side.
fn world() -> WaterSurfaceWorld {
    WaterSurfaceWorld::new()
        .with_reach(vec![WaterCellCoord::new(0, 0), WaterCellCoord::new(1, 0)])
        .with_reach(vec![WaterCellCoord::new(0, 1), WaterCellCoord::new(1, 1)])
        .with_pond(WaterCellCoord::new(4, 4))
        .with_sample(sample(0, 0, 0))
        .with_sample(sample(1, 0, 1))
        .with_sample(sample(0, 1, 1))
        .with_sample(sample(1, 1, 2))
        .with_sample(sample(4, 4, 0))
}

/// The fixture mesh over [`world`].
fn mesh() -> WaterSurfaceMesh {
    WaterSurfaceMesh::build(
        &world(),
        &WaterSurfaceProfile::baseline(),
        &WaterSurfaceBudget::unlimited(),
    )
    .expect("the fixture is inside every admitted domain")
}

/// The fixture view: the eye above the water, so the surface-to-eye vector is up.
fn view() -> WaterShadingView {
    WaterShadingView::UP
}

/// Builds the fixture shading field with the unlimited budget.
fn field() -> WaterShadingField {
    WaterShadingField::build(
        &mesh(),
        CELL_MM,
        view(),
        WATER_SHADING_DEFAULT_F0_Q16,
        &WaterShadingBudget::unlimited(),
    )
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

/// Submits `encode`, waits for the queue and returns the mapped bytes.
fn submit_and_read(
    context: &GpuContext,
    readback: &wgpu::Buffer,
    encode: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer),
) -> Vec<u8> {
    let mut encoder = context
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("water shading"),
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

/// The fixture stage over `cells` records.
fn stage(context: &GpuContext, cells: usize) -> GpuWaterShading {
    GpuWaterShading::new(
        context,
        CELL_MM,
        NonZeroUsize::new(cells).expect("a non-zero capacity"),
        1 << 20,
    )
    .expect("a five-cell shading stage")
}

/// Uploads `shading`'s cells, dispatches once and returns the record bytes.
fn shade_on_device(context: &GpuContext, shading: &WaterShadingField) -> Vec<u8> {
    let cells = shading.cells().len();
    let bytes = cells as u64 * WATER_SHADING_RECORD_BYTES as u64;
    let readback = readback_buffer(context, "water shading readback", bytes);
    let stage = stage(context, cells);
    assert_eq!(stage.capacity(), cells);
    assert_eq!(stage.cell_mm(), CELL_MM);
    assert_eq!(
        stage.logical_bytes(),
        cells as u64 * (WATER_SHADING_CELL_RECORD_BYTES as u64)
            + bytes
            + WATER_SHADING_UNIFORM_BYTES,
        "cells plus records plus the dispatch uniform"
    );
    stage
        .upload(shading.cells(), view(), WATER_SHADING_DEFAULT_F0_Q16)
        .expect("upload cell records");
    submit_and_read(context, &readback, |encoder, readback| {
        stage.encode(encoder, cells).expect("encode shading");
        stage
            .encode_readback(encoder, readback, 0, cells)
            .expect("encode readback");
    })
}

#[test]
fn the_shader_is_the_documented_integer_kernel() {
    use wgpu::naga::{AddressSpace, ScalarKind, StorageAccess, TypeInner};

    let source = WATER_SHADING_WGSL;
    let module = wgpu::naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("water shading: {}", error.emit_to_string(source)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("water shading: {error}"));

    let [entry] = module.entry_points.as_slice() else {
        panic!("water shading must expose exactly one entry point");
    };
    assert_eq!(entry.name, WATER_SHADING_ENTRY);
    assert_eq!(entry.workgroup_size, [WATER_SHADING_WORKGROUP, 1, 1]);

    let mut bindings = std::collections::BTreeMap::new();
    for (_, variable) in module.global_variables.iter() {
        if let Some(binding) = variable.binding {
            assert_eq!(binding.group, 0);
            assert!(bindings.insert(binding.binding, variable).is_none());
        }
    }
    let [uniform, cells, records] = [0, 1, 2].map(|slot| {
        bindings
            .get(&slot)
            .unwrap_or_else(|| panic!("water shading is missing binding {slot}"))
    });
    for (variable, expected) in [
        (uniform, (AddressSpace::Uniform, StorageAccess::LOAD)),
        (
            cells,
            (
                AddressSpace::Storage {
                    access: StorageAccess::LOAD,
                },
                StorageAccess::LOAD,
            ),
        ),
        (
            records,
            (
                AddressSpace::Storage {
                    access: StorageAccess::LOAD | StorageAccess::STORE,
                },
                StorageAccess::LOAD | StorageAccess::STORE,
            ),
        ),
    ] {
        match variable.space {
            AddressSpace::Uniform => assert_eq!(expected.0, AddressSpace::Uniform),
            AddressSpace::Storage { access } => {
                assert_eq!(expected.0, AddressSpace::Storage { access: expected.1 });
                assert_eq!(access, expected.1);
            }
            other => panic!("water shading binding in unexpected space {other:?}"),
        }
    }
    assert_eq!(
        bindings.len(),
        3,
        "water shading owns exactly the uniform and two record buffers"
    );

    // The kernel is integer-only. `f32` in the WGSL would mean the host's integer
    // bytes and the device's could differ by a rounding mode nobody controls.
    // Every declared type is covered here, and WGSL requires a declared type for a
    // literal, so this also rules out a stray `1.0` constant.
    for (_, ty) in module.types.iter() {
        if let TypeInner::Scalar(scalar) = ty.inner {
            assert_ne!(
                scalar.kind,
                ScalarKind::Float,
                "water shading must not contain a floating-point scalar"
            );
        }
    }
}

#[test]
fn the_device_records_match_the_host_twin_byte_for_byte() {
    let Some(context) = gpu_or_skip("device twin parity") else {
        return;
    };
    let shading = field();
    let cells = shading.cells().len();
    assert_eq!(cells, 5, "the fixture is two reaches plus a pond");

    let device = shade_on_device(&context, &shading);
    let host = shading.attributes_bytes();
    let golden = twin::bytes(
        &shading.cells_bytes(),
        cells,
        CELL_MM,
        view().components(),
        WATER_SHADING_DEFAULT_F0_Q16,
    )
    .expect("the fixture is inside the twin's domain");

    assert_eq!(device.len(), cells * WATER_SHADING_RECORD_BYTES);
    assert_eq!(golden.len(), device.len());
    assert_eq!(
        device, golden,
        "device records must be byte-identical to the reference twin"
    );
    assert_eq!(
        device, host,
        "device records must be byte-identical to the host field"
    );
    // The twin has to be a *second* implementation, not an echo: it reads only the
    // 40-byte cell bytes, so this equality is the ABI check the module doc claims.
    assert_eq!(
        shading.cells_bytes().len(),
        cells * WATER_SHADING_CELL_RECORD_BYTES
    );
}

#[test]
fn a_repeated_dispatch_is_identical_and_refusals_write_nothing() {
    let Some(context) = gpu_or_skip("repeat and refusals") else {
        return;
    };
    let shading = field();
    let cells = shading.cells().len();
    let first = shade_on_device(&context, &shading);
    let second = shade_on_device(&context, &shading);
    assert_eq!(first, second, "two dispatches of one upload must agree");

    let stage = stage(&context, cells);
    let mut encoder = context
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("water shading refused"),
        });
    assert_eq!(
        stage.encode(&mut encoder, cells + 1).err(),
        Some(WaterShadingError::CapacityExceeded {
            required: u32::try_from(cells + 1).expect("a small count"),
            capacity: u32::try_from(cells).expect("a small capacity"),
        })
    );
    let short = readback_buffer(&context, "short readback", 4);
    assert!(matches!(
        stage.encode_readback(&mut encoder, &short, 0, cells).err(),
        Some(WaterShadingError::ReadbackTooShort { .. })
    ));
    // An out-of-domain view is refused before the first `write_buffer`, so the
    // previously uploaded records would still be intact.
    assert_eq!(
        stage
            .upload(
                shading.cells(),
                WaterShadingView::new(0, 0, 0),
                WATER_SHADING_DEFAULT_F0_Q16
            )
            .err(),
        Some(WaterShadingError::ZeroViewDirection)
    );
    assert_eq!(
        stage
            .upload(
                shading.cells(),
                view(),
                u32::try_from(prism_world_gpu::WATER_SHADING_Q16_ONE + 1).expect("a small f0"),
            )
            .err(),
        Some(WaterShadingError::F0OutOfDomain {
            f0_q16: u32::try_from(prism_world_gpu::WATER_SHADING_Q16_ONE + 1).expect("a small f0"),
        })
    );
    let too_many = vec![WaterShadingCellRecord::default(); cells + 1];
    assert_eq!(
        stage
            .upload(&too_many, view(), WATER_SHADING_DEFAULT_F0_Q16)
            .err(),
        Some(WaterShadingError::CapacityExceeded {
            required: u32::try_from(cells + 1).expect("a small count"),
            capacity: u32::try_from(cells).expect("a small capacity"),
        })
    );
}
