//! The device-loss contract: typed, sticky, terminal — proven without a real
//! adapter reset.
//!
//! A `GPU` cannot be made to die on demand, so these tests drive the first
//! failure into the context's latch directly through the documented test hook
//! ([`GpuContext::trip_fault_for_test`]) and then assert the behaviour a caller
//! observes afterwards:
//!
//! - a readback after the fault returns the typed [`GpuFault`] instead of
//!   panicking,
//! - every later call keeps returning that same first fault,
//! - [`GpuContext::is_device_lost`] reports the loss, and
//! - a healthy readback still returns exactly the copied bytes, so the typed
//!   path has not broken the success case it replaced.
//!
//! The latch is the only thing faked: everything after it — the entry checks,
//! the refusal to submit, the panic message of the infallible wrappers — is the
//! production path, exercised against a real adapter when one is present. Each
//! test skips loudly rather than failing when this machine has no adapter.

#![expect(
    clippy::print_stderr,
    reason = "a skipped GPU test must say so out loud instead of passing silently"
)]

use prism_physics_gpu::context::GpuContext;
use prism_physics_gpu::{GpuFault, GpuScan, buffer};

/// A real context, or `None` (with a loud skip) when no adapter is available.
fn context(test: &str) -> Option<GpuContext> {
    match GpuContext::try_headless() {
        Some(ctx) => Some(ctx),
        None => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "PRISM_REQUIRE_GPU is set but no compute adapter is available"
            );
            eprintln!("skipping {test}: no compute adapter available");
            None
        }
    }
}

/// Uploads `values`, copies them into a staging buffer, and submits the copy.
///
/// The returned staging buffer is ready to map: the caller decides whether to
/// read it back through the fallible or the infallible path.
fn submitted_readback(ctx: &GpuContext, label: &str, values: &[u32]) -> wgpu::Buffer {
    let bytes = size_of_val(values) as u64;
    let source = buffer::storage_rw_init(ctx.device(), label, values);
    let staging = buffer::staging(ctx.device(), &format!("{label}-staging"), bytes);
    let mut encoder = ctx
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
    buffer::copy(&mut encoder, &source, &staging, bytes);
    ctx.queue().submit([encoder.finish()]);
    staging
}

#[test]
fn healthy_read_back_returns_exactly_the_copied_bytes() {
    let Some(ctx) = context("healthy_read_back_returns_exactly_the_copied_bytes") else {
        return;
    };
    let values = [0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888];
    let staging = submitted_readback(&ctx, "loss-healthy", &values);

    let read = buffer::try_read_back::<u32>(&ctx, &staging, "test.healthy")
        .expect("a healthy device returns the copied bytes");
    assert_eq!(read, values, "the readback must be bit-exact");
    assert_eq!(
        ctx.fault(),
        None,
        "a successful readback must not latch a fault"
    );
    assert!(
        !ctx.is_device_lost(),
        "a successful readback leaves the context healthy"
    );
}

#[test]
fn a_tripped_device_fault_is_returned_not_panicked_and_stays_latched() {
    let Some(ctx) = context("a_tripped_device_fault_is_returned_not_panicked_and_stays_latched")
    else {
        return;
    };
    let values = [7u32; 4];
    let staging = submitted_readback(&ctx, "loss-tripped", &values);

    // Drive the first failure in exactly as a failed map would.
    let tripped = GpuFault::DeviceLost {
        stage: "test.trip_first_read_back",
    };
    ctx.trip_fault_for_test(tripped);

    let first = buffer::try_read_back::<u32>(&ctx, &staging, "test.first_after_trip");
    assert_eq!(
        first,
        Err(tripped),
        "the first readback after the fault must return DeviceLost, not panic"
    );

    // Sticky: a later call, with a different stage, still reports the first one.
    let second = buffer::try_read_back::<u32>(&ctx, &staging, "test.second_after_trip");
    assert_eq!(
        second,
        Err(tripped),
        "a later call must stay failed with the fault that actually broke the device"
    );

    assert!(
        ctx.is_device_lost(),
        "the context must report the loss to a caller observing it from a clone"
    );
    assert_eq!(
        ctx.fault(),
        Some(tripped),
        "the typed fault must be readable without panic machinery"
    );

    // A clone shares the latch, because every clone watches one device.
    let clone = ctx.clone();
    assert!(
        clone.is_device_lost(),
        "the latch must be shared by every clone of the context"
    );
    assert_eq!(
        buffer::try_read_back::<u32>(&clone, &staging, "test.clone_after_trip"),
        Err(tripped),
        "a clone must refuse work through the same latch"
    );
}

#[test]
fn the_infallible_read_back_panics_with_the_latched_fault_display() {
    let Some(ctx) = context("the_infallible_read_back_panics_with_the_latched_fault_display")
    else {
        return;
    };
    let staging = submitted_readback(&ctx, "loss-panic", &[1u32, 2, 3]);
    let tripped = GpuFault::DeviceLost {
        stage: "test.panic_stage",
    };
    ctx.trip_fault_for_test(tripped);

    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        buffer::read_back::<u32>(&ctx, &staging)
    }));
    let payload = outcome.expect_err("the infallible wrapper must panic, not return bytes");
    let message = payload
        .downcast_ref::<String>()
        .expect("panic!(\"{fault}\") formats to a String payload");
    assert!(
        message.contains("test.panic_stage") && message.contains("device lost"),
        "the panic must carry the latched fault's Display, got {message:?}"
    );
}

#[test]
fn the_scan_returns_the_latched_fault_instead_of_dispatching() {
    let Some(ctx) = context("the_scan_returns_the_latched_fault_instead_of_dispatching") else {
        return;
    };
    let scan = GpuScan::new(&ctx);
    let tripped = GpuFault::DeviceLost {
        stage: "test.scan_entry",
    };
    ctx.trip_fault_for_test(tripped);

    let outcome = scan.try_exclusive_scan(&ctx, &[1, 2, 3, 4]);
    assert_eq!(
        outcome,
        Err(tripped),
        "a converted primitive must report the latched fault on entry"
    );
}

#[test]
fn a_resident_rigid_world_refuses_to_step_after_the_device_fails() {
    use glam::Vec3;
    use prism_physics_gpu::rigid::resident::{
        GpuResidentRigidWorld, ResidentBody, ResidentWorldConfig,
    };

    let Some(ctx) = context("a_resident_rigid_world_refuses_to_step_after_the_device_fails")
    else {
        return;
    };
    let radius = 0.5;
    let bodies = vec![
        ResidentBody::solid_sphere(Vec3::new(0.0, radius, 0.0), radius, 1000.0),
        ResidentBody::halfspace(Vec3::Y, 0.0),
    ];
    let mut world = GpuResidentRigidWorld::new(&ctx, &bodies, ResidentWorldConfig::default())
        .expect("a sphere over a halfspace is a supported scene");
    world.step().expect("a healthy world steps once");

    let tripped = GpuFault::DeviceLost {
        stage: "test.world_step",
    };
    ctx.trip_fault_for_test(tripped);

    // Both host-observed entry points must report the typed fault, and neither
    // may panic or silently produce a frame from a dead device.
    let step = world.step();
    assert_eq!(
        step,
        Err(prism_physics_gpu::rigid::resident::ResidentRigidError::DeviceFault { fault: tripped }),
        "step must return the typed device fault instead of recording another frame"
    );
    let read = world.read_bodies();
    assert_eq!(
        read.err(),
        Some(prism_physics_gpu::rigid::resident::ResidentRigidError::DeviceFault { fault: tripped }),
        "read_bodies must not invent a snapshot from a failed device"
    );
}
