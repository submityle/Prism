//! The resident rigid world's motion gate with joints in the scene.
//!
//! Joints are a second row set in the solver, not a separate pass that runs after
//! it, so the gate has to stay honest for them too: a jointed scene that has come
//! to rest must still gate the broad phase off, and a jointed scene whose only
//! motion is a hinged body must keep it open.

#![expect(
    clippy::print_stdout,
    reason = "the no-adapter path prints why it is skipping, as the sibling resident tests do"
)]

use glam::Vec3;
use prism_physics_gpu::context::GpuContext;
use prism_physics_gpu::rigid::resident::{
    GpuResidentRigidWorld, ResidentBody, ResidentJoint, ResidentMetrics, ResidentWorldConfig,
};

/// The world's device, or `None` when this machine has no adapter.
fn context() -> Option<GpuContext> {
    match GpuContext::try_headless() {
        Some(ctx) => Some(ctx),
        None => {
            println!("no compute adapter available; skipping the resident joint motion-gate test");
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

/// A grid of spheres resting on the ground, each linked to its right-hand
/// neighbour by a ball joint whose two anchors already coincide. The joints
/// therefore hold no error at rest, so the scene can still fall asleep and the
/// gate must close exactly as it does without them.
fn linked_grid(side: usize) -> (Vec<ResidentBody>, Vec<ResidentJoint>) {
    let radius = 0.5;
    let spacing = 1.05;
    let half = spacing * 0.5;
    let mut bodies = Vec::with_capacity(side * side + 1);
    for row in 0..side {
        for col in 0..side {
            bodies.push(ResidentBody::solid_sphere(
                Vec3::new(col as f32 * spacing, radius, row as f32 * spacing),
                radius,
                1000.0,
            ));
        }
    }
    let mut joints = Vec::new();
    for row in 0..side {
        for col in 0..side - 1 {
            let index = (row * side + col) as u32;
            joints.push(ResidentJoint::Ball {
                body_a: index,
                body_b: index + 1,
                anchor_a: Vec3::new(half, 0.0, 0.0),
                anchor_b: Vec3::new(-half, 0.0, 0.0),
                cone_limit: None,
            });
        }
    }
    bodies.push(ResidentBody::halfspace(Vec3::Y, 0.0));
    (bodies, joints)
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
fn a_settled_jointed_scene_still_gates_the_broad_phase_off() {
    let Some(ctx) = context() else {
        return;
    };

    let (bodies, joints) = linked_grid(6);
    let body_count = bodies.len();
    let joint_count = joints.len();
    let config = ResidentWorldConfig {
        joint_capacity: joint_count as u32,
        ..ResidentWorldConfig::default()
    };
    let mut world = GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, config)
        .expect("a linked grid is a supported scene");
    assert_eq!(world.joint_count() as usize, joint_count);

    let metrics = settle(&mut world);
    assert_eq!(metrics.pairs, 0, "a gated frame emits no pair");
    assert_eq!(metrics.points, 0, "a gated frame resolves no contact point");
    assert_eq!(
        metrics.skipped, 1,
        "{joint_count} joints holding {body_count} bodies at rest must not keep the gate open"
    );

    // Gated frames must not drift the pose, joints included: a joint that added a
    // correction to an asleep body every frame would show up here as creep.
    let before = world.read_bodies().expect("readback never faults");
    let impulses_before = world
        .read_joints()
        .expect("readback never faults")
        .len();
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
    assert_eq!(
        world.read_joints().expect("readback never faults").len(),
        impulses_before,
        "the joint table is authored state and cannot grow through stepping"
    );
}

#[test]
fn a_hinged_body_keeps_the_gate_open() {
    let Some(ctx) = context() else {
        return;
    };

    // A static hub and an arm hinged to it, high above the ground so the only
    // reason anything moves is the joint. A joint pass that forgot to move the
    // body would leave the gate closed and this test would see `skipped == 1`.
    let bodies = vec![
        ResidentBody::static_sphere(Vec3::ZERO, 0.05),
        ResidentBody::solid_box(Vec3::new(0.5, 0.0, 0.0), glam::Quat::IDENTITY, Vec3::new(0.5, 0.05, 0.05), 100.0),
        ResidentBody::halfspace(Vec3::new(0.0, 1.0, 0.0), -50.0),
    ];
    let joints = vec![ResidentJoint::Revolute {
        body_a: 0,
        body_b: 1,
        anchor_a: Vec3::ZERO,
        anchor_b: Vec3::new(-0.5, 0.0, 0.0),
        axis: Vec3::Z,
        limit: None,
        motor: None,
    }];
    let config = ResidentWorldConfig {
        joint_capacity: 1,
        sleep_time: f32::MAX,
        ..ResidentWorldConfig::default()
    };
    let mut world = GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, config)
        .expect("a hinged arm is a supported scene");

    let start = world.read_bodies().expect("readback never faults")[1].position;
    for _ in 0..20 {
        world.step().expect("a supported scene never faults");
    }
    let metrics = metrics_now(&mut world);
    let end = world.read_bodies().expect("readback never faults")[1].position;

    assert_eq!(
        metrics.skipped, 0,
        "a body the hinge is swinging keeps the broad phase awake"
    );
    assert!(
        (end - start).length() > 0.01,
        "the hinged arm must have moved: {start:?} -> {end:?}"
    );
}
