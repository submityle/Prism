//! Ten-thousand-body frame time with two thousand joints in the same scene.
//!
//! Ignored by default: it is a measurement, not an assertion. Run with
//!
//! ```text
//! cargo test --offline -p prism_physics_gpu --test resident_rigid_joint_bench -- --ignored --nocapture
//! ```
//!
//! The same body set is measured twice: once with joints absent (the "before"
//! number, which is what the resident stepper cost before the joint stage
//! existed) and once with 1,800 ball joints and 200 revolute joints that have a
//! limit and a motor. Every joint links neighbouring bodies in the grid, and
//! every anchor is authored to coincide at construction, so the joints start with
//! zero error: the difference between the two numbers is the cost of the stage
//! itself, not of a scene that has been set up badly.
//!
//! Each measured frame is followed by a device poll, so the reported time is a
//! complete frame -- encode, submit and device execution. That poll is a
//! benchmark instrument: the measured loop is the only place in this crate that
//! waits on the device inside a step.

#![expect(
    clippy::print_stdout,
    reason = "this test is a measurement harness: it prints the numbers the operator audits"
)]

use std::time::Instant;

use glam::Vec3;
use prism_physics_gpu::context::GpuContext;
use prism_physics_gpu::rigid::resident::{
    GpuResidentRigidWorld, ResidentBody, ResidentJoint, ResidentJointMotor, ResidentWorldConfig,
};

/// Bodies in the measured scene, excluding the ground.
const BODIES: usize = 10_000;

/// Frames discarded before measuring, to reach a steady state.
const WARMUP: usize = 30;

/// Frames measured.
const FRAMES: usize = 150;

/// Bodies per row of the grid.
const SIDE: usize = 100;

/// Centre spacing of the grid, slightly wider than two half-extents so
/// neighbours start out of contact.
const SPACING: f32 = 1.05;

/// Ball joints authored into the jointed scenes.
const BALL_JOINTS: usize = 1_800;

/// Revolute joints authored into the jointed scenes, each with a limit and a
/// motor so the full row set is exercised.
const REVOLUTE_JOINTS: usize = 200;

/// A resting grid: every sphere sits on the ground a hair above contact.
fn resting_bodies() -> Vec<ResidentBody> {
    let mut bodies = Vec::with_capacity(BODIES + 1);
    for index in 0..BODIES {
        let x = (index % SIDE) as f32 * SPACING;
        let z = (index / SIDE) as f32 * SPACING;
        bodies.push(ResidentBody::solid_sphere(Vec3::new(x, 0.5, z), 0.5, 1000.0));
    }
    bodies.push(ResidentBody::halfspace(Vec3::Y, 0.0));
    bodies
}

/// An awake grid: two stacked layers at staggered heights, so every body is
/// moving or in contact for the whole measured window.
fn awake_bodies() -> Vec<ResidentBody> {
    let mut bodies = Vec::with_capacity(BODIES + 1);
    for index in 0..BODIES {
        let x = (index % SIDE) as f32 * SPACING;
        let z = (index / SIDE) as f32 * SPACING;
        let layer = index / (BODIES / 2);
        let height = if layer == 0 { 1.2 } else { 2.6 };
        bodies.push(ResidentBody::solid_sphere(Vec3::new(x, height, z), 0.5, 1000.0));
    }
    bodies.push(ResidentBody::halfspace(Vec3::Y, 0.0));
    bodies
}

/// The joints the jointed scenes carry: horizontal ball links along each row,
/// then a ring of revolute links between rows with a limit, plus a motor when
/// `motor` is given.
///
/// Every anchor is placed so that the two world anchors of a pair coincide in the
/// body set it is attached to, which is what makes the jointed-vs-jointless
/// comparison a measurement of the stage rather than of a violated constraint.
fn joints(body_count: usize, motor: Option<ResidentJointMotor>) -> Vec<ResidentJoint> {
    let half = SPACING * 0.5;
    let mut joints = Vec::with_capacity(BALL_JOINTS + REVOLUTE_JOINTS);
    let mut index = 0;
    while joints.len() < BALL_JOINTS && index < body_count - 1 {
        let col = index % SIDE;
        if col + 1 < SIDE {
            joints.push(ResidentJoint::Ball {
                body_a: index as u32,
                body_b: (index + 1) as u32,
                anchor_a: Vec3::new(half, 0.0, 0.0),
                anchor_b: Vec3::new(-half, 0.0, 0.0),
                cone_limit: None,
            });
        }
        index += 1;
    }
    // Revolute links step to the next row, so the hinge axis is world z and the
    // construction angle of both bodies is zero.
    let mut index = 0;
    let mut revolute = 0;
    while revolute < REVOLUTE_JOINTS && index + SIDE < body_count {
        joints.push(ResidentJoint::Revolute {
            body_a: index as u32,
            body_b: (index + SIDE) as u32,
            anchor_a: Vec3::new(0.0, 0.0, half),
            anchor_b: Vec3::new(0.0, 0.0, -half),
            axis: Vec3::Z,
            limit: Some((-0.3, 0.3)),
            motor,
        });
        index += 1;
        revolute += 1;
    }
    joints
}

/// Mean, P50, P95 and P99 of `samples`, in milliseconds.
fn percentiles(samples: &mut [f64]) -> (f64, f64, f64, f64) {
    samples.sort_by(|a, b| a.partial_cmp(b).expect("finite frame times"));
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let pick = |quantile: f64| {
        let index = ((samples.len() as f64 - 1.0) * quantile).round() as usize;
        samples[index]
    };
    (mean, pick(0.50), pick(0.95), pick(0.99))
}

/// Builds, warms up and measures one scene, printing its frame-time summary.
fn measure(
    label: &str,
    ctx: &GpuContext,
    bodies: &[ResidentBody],
    joints: &[ResidentJoint],
    config: ResidentWorldConfig,
) {
    let mut world = GpuResidentRigidWorld::new_with_joints(ctx, bodies, joints, config)
        .expect("supported scene");
    println!(
        "{label}: {} bodies, {} joints ({} row sets), pair capacity {}, incidence capacity {}, \
         device bytes {}",
        world.body_count(),
        world.joint_count(),
        world.joint_row_capacity(),
        world.pair_capacity(),
        world.incidence_capacity(),
        world.device_bytes()
    );

    for _ in 0..WARMUP {
        world.step().expect("no fault");
    }
    ctx.wait();

    let mut samples = Vec::with_capacity(FRAMES);
    let mut last_metrics = None;
    for _ in 0..FRAMES {
        let start = Instant::now();
        world.step().expect("no fault");
        ctx.wait();
        samples.push(start.elapsed().as_secs_f64() * 1.0e3);
        if let Some(metrics) = world.poll_metrics() {
            last_metrics = Some(metrics);
        }
    }

    let (mean, p50, p95, p99) = percentiles(&mut samples);
    println!("{label}: mean {mean:.3} ms, P50 {p50:.3} ms, P95 {p95:.3} ms, P99 {p99:.3} ms");
    if let Some(metrics) = last_metrics {
        println!(
            "{label}: last metrics pairs {} points {} warm_started {} overflow {} unsupported {} \
             skipped {} (frame {})",
            metrics.pairs,
            metrics.points,
            metrics.warm_started,
            metrics.overflow,
            metrics.unsupported,
            metrics.skipped,
            metrics.frame_index
        );
    }
    assert_eq!(
        world.host_sync_count(),
        0,
        "the measured loop must not synchronise"
    );
}

#[test]
#[ignore = "measurement; run explicitly with --ignored --nocapture"]
fn ten_thousand_bodies_with_two_thousand_joints() {
    let Some(ctx) = context() else {
        return;
    };
    println!("adapter: {}", ctx.adapter().get_info().name);

    // Two regimes, each measured without and then with joints. The awake regime
    // keeps every body awake for the whole window: with the default sleep timer a
    // falling grid is asleep again long before the measured frames end.
    let asleep = ResidentWorldConfig::default();
    let awake = ResidentWorldConfig {
        sleep_time: f32::MAX,
        ..ResidentWorldConfig::default()
    };
    let joint_capacity = (BALL_JOINTS + REVOLUTE_JOINTS) as u32;

    // The resting scene gets no motor: a drive holds its bodies awake by design,
    // and the point of this measurement is that a settled jointed scene still
    // reaches the gated regime.
    let resting = resting_bodies();
    let hanging = joints(resting.len(), None);
    measure("resting, no joints", &ctx, &resting, &[], asleep);
    measure(
        "resting, 2000 joints",
        &ctx,
        &resting,
        &hanging,
        ResidentWorldConfig {
            joint_capacity,
            ..asleep
        },
    );

    let falling = awake_bodies();
    let linked = joints(
        falling.len(),
        Some(ResidentJointMotor {
            target_velocity: 1.0,
            max_effort: 0.5,
        }),
    );
    measure("awake, no joints", &ctx, &falling, &[], awake);
    measure(
        "awake, 2000 joints",
        &ctx,
        &falling,
        &linked,
        ResidentWorldConfig {
            joint_capacity,
            ..awake
        },
    );
}

/// The world's device, or `None` when this machine has no adapter.
fn context() -> Option<GpuContext> {
    match GpuContext::try_headless() {
        Some(ctx) => Some(ctx),
        None => {
            println!("no compute adapter available; skipping the resident joint benchmark");
            None
        }
    }
}
