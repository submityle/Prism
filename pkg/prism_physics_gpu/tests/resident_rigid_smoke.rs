//! The resident rigid world's smoke test: a sphere falls onto a halfspace and
//! comes to rest on its surface, with no host synchronisation on the step path.


#![expect(
    clippy::print_stdout,
    reason = "this test is a measurement harness: it prints the numbers the operator audits"
)]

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
            println!("no compute adapter available; skipping the resident rigid smoke test");
            None
        }
    }
}

#[test]
fn overlapping_bodies_emit_each_pair_exactly_once() {
    let Some(ctx) = context() else {
        return;
    };

    // Three spheres in a row: neighbours overlap, the outer two do not. Each
    // also touches the ground, so a correct broad phase reports two
    // sphere/sphere pairs and three sphere/halfspace pairs.
    let radius = 0.5;
    let bodies = vec![
        ResidentBody::solid_sphere(Vec3::new(0.0, radius, 0.0), radius, 1000.0),
        ResidentBody::solid_sphere(Vec3::new(0.9, radius, 0.0), radius, 1000.0),
        ResidentBody::solid_sphere(Vec3::new(1.8, radius, 0.0), radius, 1000.0),
        ResidentBody::halfspace(Vec3::Y, 0.0),
    ];
    let mut world = GpuResidentRigidWorld::new(&ctx, &bodies, ResidentWorldConfig::default())
        .expect("spheres over a halfspace are a supported scene");
    world.step().expect("a supported scene never faults");

    let metrics = metrics_now(&mut world);
    println!("overlapping row metrics {metrics:?}");
    assert_eq!(
        metrics.pairs, 5,
        "two sphere pairs and three ground pairs, not {}",
        metrics.pairs
    );
    assert_eq!(
        metrics.unsupported, 0,
        "sphere/sphere and sphere/halfspace are both supported"
    );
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

#[test]
fn sphere_comes_to_rest_on_a_halfspace() {
    let Some(ctx) = context() else {
        return;
    };

    let radius = 0.5;
    let bodies = vec![
        ResidentBody::solid_sphere(Vec3::new(0.0, 3.0, 0.0), radius, 1000.0),
        ResidentBody::halfspace(Vec3::Y, 0.0),
    ];
    let mut world = GpuResidentRigidWorld::new(&ctx, &bodies, ResidentWorldConfig::default())
        .expect("a sphere over a halfspace is a supported scene");

    for _ in 0..240 {
        world.step().expect("a supported scene never faults");
    }

    assert_eq!(
        world.host_sync_count(),
        0,
        "stepping must not synchronise with the host"
    );
    assert_eq!(world.step_count(), 240);

    let read = world.read_bodies().expect("readback of a healthy world");
    assert_eq!(read.len(), 2);
    let sphere = read[0];
    println!(
        "sphere rested at {:?} with velocity {:?} after {} steps",
        sphere.position, sphere.linear_velocity, world.step_count()
    );
    assert!(
        (sphere.position.y - radius).abs() < 0.01,
        "sphere should rest on the halfspace surface at y={radius}, got {}",
        sphere.position.y
    );
    assert!(
        sphere.linear_velocity.length() < 0.05,
        "sphere should have come to rest, got {:?}",
        sphere.linear_velocity
    );
}

#[test]
fn a_falling_body_gathers_contacts_and_warm_starts_them() {
    let Some(ctx) = context() else {
        return;
    };

    let bodies = vec![
        ResidentBody::solid_sphere(Vec3::new(0.0, 0.8, 0.0), 0.5, 1000.0),
        ResidentBody::halfspace(Vec3::Y, 0.0),
    ];
    let mut world = GpuResidentRigidWorld::new(&ctx, &bodies, ResidentWorldConfig::default())
        .expect("supported scene");

    for _ in 0..30 {
        world.step().expect("no fault");
        // Drain whatever the ring has landed so the last observation is recent.
        let _ = world.poll_metrics();
    }

    let metrics = world.latest_metrics().expect("some metrics landed");
    println!("metrics: {metrics:?}");
    assert!(metrics.pairs > 0, "the sphere must overlap the halfspace");
    assert!(metrics.points > 0, "the overlap must produce contact points");
    assert_eq!(metrics.unsupported, 0);
    assert_eq!(metrics.overflow, 0);
    // Warm start needs a second frame with the same pair identity.
    assert!(
        metrics.warm_started > 0,
        "a resting contact must adopt its previous impulse, got {metrics:?}"
    );
}

#[test]
fn two_identically_built_worlds_step_identically() {
    let Some(ctx) = context() else {
        return;
    };

    // Sphere/sphere and sphere/halfspace are the two supported dynamic pairs,
    // so both kinds of contact are exercised by one deterministic scene.
    let make = || {
        vec![
            ResidentBody::solid_sphere(Vec3::new(-0.4, 2.0, 0.0), 0.5, 1000.0),
            ResidentBody::solid_sphere(Vec3::new(0.4, 3.0, 0.0), 0.5, 1000.0),
            ResidentBody::halfspace(Vec3::Y, 0.0),
        ]
    };

    let mut first =
        GpuResidentRigidWorld::new(&ctx, &make(), ResidentWorldConfig::default()).expect("first");
    let mut second =
        GpuResidentRigidWorld::new(&ctx, &make(), ResidentWorldConfig::default()).expect("second");

    for _ in 0..120 {
        first.step().expect("first step");
        second.step().expect("second step");
    }

    let a = first.read_bodies().expect("first readback");
    let b = second.read_bodies().expect("second readback");
    assert_eq!(a.len(), b.len());
    for (index, (left, right)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            left.position.to_array(),
            right.position.to_array(),
            "body {index} diverged between identical worlds"
        );
        assert_eq!(
            left.linear_velocity.to_array(),
            right.linear_velocity.to_array(),
            "body {index} velocity diverged between identical worlds"
        );
        assert_eq!(
            left.orientation.to_array(),
            right.orientation.to_array(),
            "body {index} orientation diverged between identical worlds"
        );
    }
}

#[test]
fn unsupported_scenes_are_rejected_before_device_setup() {
    // No adapter is required: validation happens on the host.
    let sphere = |x: f32| ResidentBody::solid_sphere(Vec3::new(x, 1.0, 0.0), 0.5, 1000.0);
    let bodies = vec![
        sphere(0.0),
        ResidentBody::solid_box(Vec3::ZERO, glam::Quat::IDENTITY, Vec3::splat(0.5), 1000.0),
    ];
    prism_physics_gpu::rigid::resident::validate_scene(&bodies, ResidentWorldConfig::default())
        .expect("a sphere over a box has an analytic manifold");

    // The one remaining typed rejection: two halfspaces share no bounded contact
    // patch, so no manifold can describe their meeting.
    let planes = vec![
        ResidentBody::halfspace(Vec3::Y, 0.0),
        ResidentBody::halfspace(Vec3::Y, 1.0),
    ];
    let error = prism_physics_gpu::rigid::resident::validate_scene(
        &planes,
        ResidentWorldConfig::default(),
    )
    .expect_err("two halfspaces have no bounded contact patch");
    println!("rejected as {error}");
    assert!(matches!(
        error,
        prism_physics_gpu::rigid::resident::ResidentRigidError::UnsupportedPair { .. }
    ));
}
