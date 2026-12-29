//! The resident rigid world's motion gate: a frame whose bodies all kept their
//! frame-start pose must skip the broad phase entirely on the device, and a frame
//! that moved anything must not.

use glam::Vec3;
use prism_physics_gpu::context::GpuContext;
use prism_physics_gpu::rigid::resident::{
    GpuResidentRigidWorld, ResidentBody, ResidentMetrics, ResidentWorldConfig,
};

/// The world's device, or `None` when this machine has no adapter.
fn context() -> Option<GpuContext> {
    match GpuContext::try_headless() {
        Some(ctx) => Some(ctx),
        None => {
            println!("no compute adapter available; skipping the resident motion-gate test");
            None
        }
    }
}

/// Waits (briefly) for the next completed metrics frame.
fn metrics_now(world: &mut GpuResidentRigidWorld) -> ResidentMetrics {
    for _ in 0..200 {
        if let Some(metrics) = world.poll_metrics() {
            return metrics;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    world
        .latest_metrics()
        .expect("a stepped world always publishes metrics")
}

/// A square grid of spheres resting on the ground plane.
fn resting_grid(side: usize) -> Vec<ResidentBody> {
    let radius = 0.5;
    let mut bodies = Vec::with_capacity(side * side + 1);
    for row in 0..side {
        for col in 0..side {
            bodies.push(ResidentBody::solid_sphere(
                Vec3::new(col as f32 * 1.05, radius, row as f32 * 1.05),
                radius,
                1000.0,
            ));
        }
    }
    bodies.push(ResidentBody::halfspace(Vec3::Y, 0.0));
    bodies
}

/// Advances until every body has slept, then reports the gate for that frame.
fn settle(world: &mut GpuResidentRigidWorld) -> ResidentMetrics {
    let mut metrics = None;
    for _ in 0..240 {
        world.step().expect("a supported scene never faults");
        metrics = Some(metrics_now(world));
        if metrics.expect("stepped once").pairs == 0 {
            break;
        }
    }
    metrics.expect("settle steps at least one frame")
}

#[test]
fn a_frame_with_no_movement_gates_the_broad_phase_off() {
    let Some(ctx) = context() else {
        return;
    };

    let bodies = resting_grid(5);
    let body_count = bodies.len();
    let mut world =
        GpuResidentRigidWorld::new(&ctx, &bodies, ResidentWorldConfig::default()).expect("grid");
    let metrics = settle(&mut world);

    // A settled frame reports no pair, no point, and the gate bit set: the broad
    // phase executed zero workgroups rather than finding zero overlaps.
    assert_eq!(metrics.pairs, 0, "a gated frame emits no pair");
    assert_eq!(metrics.points, 0, "a gated frame resolves no contact point");
    assert_eq!(
        metrics.skipped, 1,
        "a frame whose bodies all kept their pose must report the gate set"
    );

    // The gate is not a physics change: the settled world keeps the exact poses it
    // settled in, so thirty further gated frames cannot drift it.
    let before = world.read_bodies().expect("readback never faults");
    for _ in 0..30 {
        world.step().expect("a supported scene never faults");
    }
    let after = world.read_bodies().expect("readback never faults");
    for (index, (before, after)) in before.iter().zip(after.iter()).enumerate() {
        assert_eq!(
            before.position, after.position,
            "body {index} of {body_count} must not drift through gated frames"
        );
        assert_eq!(
            before.orientation.to_array(),
            after.orientation.to_array(),
            "body {index} of {body_count} must not rotate through gated frames"
        );
    }
    // Two readbacks, and no sync anywhere else: the step path never waits.
    assert_eq!(world.host_sync_count(), 2, "two readbacks are exactly two syncs");
}

#[test]
fn a_frame_with_movement_keeps_the_gate_open() {
    let Some(ctx) = context() else {
        return;
    };

    // A sphere still falling is moving every frame, so every frame must rebuild.
    let bodies = vec![
        ResidentBody::solid_sphere(Vec3::new(0.0, 4.0, 0.0), 0.5, 1000.0),
        ResidentBody::halfspace(Vec3::Y, 0.0),
    ];
    let mut world =
        GpuResidentRigidWorld::new(&ctx, &bodies, ResidentWorldConfig::default()).expect("fall");
    for _ in 0..10 {
        world.step().expect("a supported scene never faults");
    }
    let metrics = metrics_now(&mut world);
    assert_eq!(metrics.skipped, 0, "a falling body keeps the broad phase awake");
    assert_eq!(metrics.pairs, 1, "the falling sphere overlaps the ground plane");
}
