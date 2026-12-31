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
    assert_eq!(
        metrics.joint_workgroups,
        [0, 0, 0],
        "the joint stage must launch no workgroup on a gated frame, yet reported \
         {joint_count} joint slots and {body_count} bodies worth of dispatches"
    );

    // Gated frames must not drift the pose, joints included: a joint that added a
    // correction to an asleep body every frame would show up here as creep.
    let before = world.read_bodies().expect("readback never faults");
    let impulses_before = world
        .read_joints()
        .expect("readback never faults")
        .len();
    for frame in 0..30 {
        world.step().expect("a supported scene never faults");
        assert_eq!(
            metrics_now(&mut world).joint_workgroups,
            [0, 0, 0],
            "gated frame {frame} of a settled jointed scene still launched joint work"
        );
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

#[test]
fn a_poked_body_restores_joint_work_in_the_same_frame() {
    let Some(ctx) = context() else {
        return;
    };

    // The settled jointed grid, plus one free sphere that no joint touches. The
    // poke goes to that sphere because a body pinned by a ball joint to a sleeping
    // neighbour legitimately cannot move — the link is inextensible and the
    // neighbour is immovable — while the gate itself is global: waking anything
    // must restore joint work for every row, including rows it does not touch.
    let (mut bodies, joints) = linked_grid(4);
    let free_body = bodies.len() as u32;
    bodies.push(ResidentBody::solid_sphere(
        Vec3::new(10.0, 0.5, 0.0),
        0.5,
        1000.0,
    ));
    let body_count = bodies.len() as u32;
    let joint_count = joints.len() as u32;
    let config = ResidentWorldConfig {
        joint_capacity: joint_count,
        ..ResidentWorldConfig::default()
    };
    let mut world = GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, config)
        .expect("a linked grid with a free sphere is a supported scene");

    let settled = settle(&mut world);
    assert_eq!(settled.skipped, 1);
    assert_eq!(settled.joint_workgroups, [0, 0, 0]);
    assert_eq!(
        world.host_sync_count(),
        0,
        "stepping and polling metrics are not host syncs"
    );

    let start = world.read_bodies().expect("readback never faults");
    assert!(
        start[free_body as usize].asleep,
        "the settled scene must have put the free sphere to sleep"
    );

    // One poke: a settled body is asleep, and nothing in the frame wakes it on its
    // own, so the gate can only reopen if the poke is a complete wake.
    world
        .wake_body(free_body, Vec3::new(3.0, 0.0, 0.0))
        .expect("the free sphere is a body of this world");

    world.step().expect("a supported scene never faults");
    let metrics = metrics_now(&mut world);
    assert_eq!(
        metrics.skipped, 0,
        "the frame after a poke cannot reuse a settled pair set"
    );
    assert_eq!(
        metrics.joint_workgroups[0],
        joint_count.div_ceil(64),
        "the joint-slot passes must be sized for {joint_count} joints again"
    );
    assert_eq!(
        metrics.joint_workgroups[1],
        body_count.div_ceil(64),
        "the per-body joint passes must be sized for {body_count} bodies again"
    );
    assert!(
        metrics.joint_workgroups[2] >= 1,
        "the joint row scan must run at least one workgroup, got {}",
        metrics.joint_workgroups[2]
    );

    let end = world.read_bodies().expect("readback never faults");
    let moved = (end[free_body as usize].position - start[free_body as usize].position).length();
    assert!(
        moved > 1.0e-3,
        "the poked body must have moved this frame, moved {moved} m"
    );
    assert_eq!(
        world.host_sync_count(),
        2,
        "the poke itself must not synchronise: two explicit readbacks, no more"
    );
}

/// Timing instrument for the settled regime, in the same spirit as the sibling
/// benches: `#[ignore]` so it never slows the suite, run it with
/// `cargo test --offline -p prism_physics_gpu --test resident_rigid_joint_motion
/// -- --ignored --nocapture settled_joint_frame_cost`.
///
/// It measures the same scene twice — with joints and without — because the two
/// are now expected to cost the same on a settled frame: the joint stage launches
/// zero workgroups, so the difference between the columns is the residual cost of
/// carrying 1 560 joints that a settled scene does not solve.
#[test]
#[ignore = "timing instrument; run explicitly with --ignored --nocapture"]
#[expect(
    clippy::cast_precision_loss,
    clippy::print_stdout,
    reason = "the bench reports frame times as f32 milliseconds"
)]
fn settled_joint_frame_cost() {
    let Some(ctx) = context() else {
        return;
    };

    const FRAMES: usize = 120;
    let (bodies, joints) = linked_grid(40);
    println!(
        "settled bench: {} bodies, {} joints, {FRAMES} frames, one metrics poll per frame",
        bodies.len(),
        joints.len()
    );

    let mut with_joints = GpuResidentRigidWorld::new_with_joints(
        &ctx,
        &bodies,
        &joints,
        ResidentWorldConfig {
            joint_capacity: joints.len() as u32,
            ..ResidentWorldConfig::default()
        },
    )
    .expect("a linked grid is a supported scene");
    let settled = settle(&mut with_joints);
    println!(
        "  settled frame: skipped {} pairs {} points {} joint_workgroups {:?}",
        settled.skipped, settled.pairs, settled.points, settled.joint_workgroups
    );
    let jointed = measure_settled(&mut with_joints, FRAMES, true);
    let jointed_encode = measure_settled(&mut with_joints, FRAMES, false);

    let joint_count = joints.len();
    let mut without_joints = GpuResidentRigidWorld::new(
        &ctx,
        &bodies,
        ResidentWorldConfig::default(),
    )
    .expect("the same bodies without joints are a supported scene");
    let settled = settle(&mut without_joints);
    println!(
        "  settled frame without joints: skipped {} pairs {} points {}",
        settled.skipped, settled.pairs, settled.points
    );
    let plain = measure_settled(&mut without_joints, FRAMES, true);
    let plain_encode = measure_settled(&mut without_joints, FRAMES, false);

    println!(
        "  with {joint_count} joints: mean {:.3} ms p50 {:.3} ms p95 {:.3} ms",
        jointed.0, jointed.1, jointed.2
    );
    println!(
        "  without joints:          mean {:.3} ms p50 {:.3} ms p95 {:.3} ms",
        plain.0, plain.1, plain.2
    );
    println!(
        "  encode+submit only: with joints {:.3} ms, without {:.3} ms (the difference is \
         host-side pass recording, not device work)",
        jointed_encode.0, plain_encode.0
    );
    println!(
        "  joint-stage cost on a settled frame: {:.3} ms mean (pre-change this was the \
         always-running joint stage: {} joint slots and {} bodies worth of dispatches)",
        jointed.0 - plain.0,
        joint_count.div_ceil(64),
        bodies.len().div_ceil(64)
    );
}

/// Steps a settled world `frames` times and reports mean, p50 and p95 frame time
/// in milliseconds, polling metrics once per frame as the sibling bench does.
#[expect(
    clippy::cast_precision_loss,
    reason = "frame times are reported as f32 milliseconds"
)]
fn measure_settled(
    world: &mut GpuResidentRigidWorld,
    frames: usize,
    wait_each_frame: bool,
) -> (f32, f32, f32) {
    let mut samples = Vec::with_capacity(frames);
    for frame in 0..frames {
        let start = std::time::Instant::now();
        world.step().expect("a settled world never faults");
        if wait_each_frame {
            let metrics = metrics_now(world);
            assert_eq!(metrics.skipped, 1, "the measured frames must all be gated");
            assert_eq!(metrics.joint_workgroups, [0, 0, 0]);
        } else if frame + 1 == frames {
            let metrics = metrics_now(world);
            assert_eq!(metrics.skipped, 1, "the measured frames must all be gated");
        }
        samples.push(start.elapsed().as_secs_f64() * 1e3);
    }
    samples.sort_by(f64::total_cmp);
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let p50 = samples[samples.len() / 2];
    let p95 = samples[samples.len() * 95 / 100];
    (mean as f32, p50 as f32, p95 as f32)
}
