//! A humanoid articulation on the resident GPU path: does it stand, fall, and stop?
//!
//! This is the evidence test for the phrase "GPU ragdolls are possible". It builds
//! a sixteen-body humanoid out of the joints the resident stepper actually has —
//! ball joints at the spine joints, shoulders, wrists and hips, revolute joints at
//! the elbows, knees and ankles — drops it onto a halfspace from just above the
//! ground, and then reports what happened instead of tuning the scene until an
//! assertion passes:
//!
//! * every position and velocity stays finite, and no body escapes the drop area;
//! * the kinetic-energy proxy does not grow over the last half of the run;
//! * the joint anchors do not visibly tear apart (a collapse shows up as stretched
//!   joints before it shows up as a body on the floor);
//! * the run is bit-identical across two worlds (`f32::to_bits` comparison);
//! * the step path stays free of host syncs (`host_sync_count() == 0` when nothing
//!   is read back);
//! * and per body, the worst position and velocity the run reached.
//!
//! # What this test does not do
//!
//! There is no joint friction, no joint motors here, and no soft limits; the ground
//! has the default friction of the body material and nothing is tuned for standing.
//! The ragdoll is spawned standing with its feet a few centimetres above the
//! ground, so it is expected to topple. The assertions therefore bound the fall
//! (finite, bounded, no energy growth, deterministic) rather than require a pose.

#![expect(
    clippy::print_stdout,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "the test's evidence is the printed per-body table"
)]
#![allow(
    clippy::needless_range_loop,
    reason = "the per-body loops index several parallel tables by body index"
)]

use glam::Vec3;
use prism_physics_gpu::context::GpuContext;
use prism_physics_gpu::rigid::resident::{
    GpuResidentRigidWorld, ResidentBody, ResidentBodySnapshot, ResidentJoint, ResidentJointDamping,
    ResidentWorldConfig,
};

/// Frames simulated per run: ten seconds at the default 60 Hz step.
const FRAMES: usize = 600;

/// Body indices, in the order the scene builds them.
const PELVIS: u32 = 0;
const SPINE: u32 = 1;
const CHEST: u32 = 2;
const HEAD: u32 = 3;
const UPPER_ARM_L: u32 = 4;
const FOREARM_L: u32 = 5;
const HAND_L: u32 = 6;
const UPPER_ARM_R: u32 = 7;
const FOREARM_R: u32 = 8;
const HAND_R: u32 = 9;
const THIGH_L: u32 = 10;
const SHIN_L: u32 = 11;
const FOOT_L: u32 = 12;
const THIGH_R: u32 = 13;
const SHIN_R: u32 = 14;
const FOOT_R: u32 = 15;

/// How many bodies the ragdoll has; the halfspace is one more.
const RAGDOLL_BODIES: usize = 16;

/// Names for the per-body report, in body-index order.
const NAMES: [&str; RAGDOLL_BODIES] = [
    "pelvis",
    "spine",
    "chest",
    "head",
    "upper arm L",
    "forearm L",
    "hand L",
    "upper arm R",
    "forearm R",
    "hand R",
    "thigh L",
    "shin L",
    "foot L",
    "thigh R",
    "shin R",
    "foot R",
];

/// The world's device, or `None` when this machine has no adapter.
fn context() -> Option<GpuContext> {
    match GpuContext::try_headless() {
        Some(ctx) => Some(ctx),
        None => {
            println!("no compute adapter available; skipping the ragdoll test");
            None
        }
    }
}

/// The sixteen ragdoll bodies plus a halfspace at `y == 0`.
///
/// Dimensions are chosen for plausible human proportions rather than for
/// stability: the feet sit a few centimetres above the ground so the drop starts
/// with an actual impact.
fn ragdoll_bodies() -> Vec<ResidentBody> {
    let skin = 1000.0;
    let torso = glam::Quat::IDENTITY;
    // Every segment stops a centimetre short of its neighbour: the joints already
    // pin the pieces together, so a segment that also overlaps its neighbour would
    // ask the contact solver and the joint solver to fight over the same gap.
    vec![
        // Pelvis, spine, chest: boxes, stacked with a one-centimetre gap.
        ResidentBody::solid_box(
            Vec3::new(0.0, 0.96, 0.0),
            torso,
            Vec3::new(0.13, 0.09, 0.08),
            skin,
        ),
        ResidentBody::solid_box(
            Vec3::new(0.0, 1.17, 0.0),
            torso,
            Vec3::new(0.11, 0.11, 0.07),
            skin,
        ),
        ResidentBody::solid_box(
            Vec3::new(0.0, 1.41, 0.0),
            torso,
            Vec3::new(0.14, 0.12, 0.08),
            skin,
        ),
        // Head: a sphere above the chest.
        ResidentBody::solid_sphere(Vec3::new(0.0, 1.64, 0.0), 0.10, skin),
        // Left arm: upper arm, forearm, hand, hanging with the elbow straight.
        ResidentBody::solid_capsule(
            Vec3::new(0.22, 1.40, 0.0),
            glam::Quat::IDENTITY,
            0.08,
            0.045,
            skin,
        ),
        ResidentBody::solid_capsule(
            Vec3::new(0.22, 1.14, 0.0),
            glam::Quat::IDENTITY,
            0.08,
            0.040,
            skin,
        ),
        ResidentBody::solid_sphere(Vec3::new(0.22, 0.96, 0.0), 0.045, skin),
        // Right arm, mirrored in x.
        ResidentBody::solid_capsule(
            Vec3::new(-0.22, 1.40, 0.0),
            glam::Quat::IDENTITY,
            0.08,
            0.045,
            skin,
        ),
        ResidentBody::solid_capsule(
            Vec3::new(-0.22, 1.14, 0.0),
            glam::Quat::IDENTITY,
            0.08,
            0.040,
            skin,
        ),
        ResidentBody::solid_sphere(Vec3::new(-0.22, 0.96, 0.0), 0.045, skin),
        // Left leg: thigh, shin, foot.
        ResidentBody::solid_capsule(
            Vec3::new(0.09, 0.70, 0.0),
            glam::Quat::IDENTITY,
            0.10,
            0.060,
            skin,
        ),
        ResidentBody::solid_capsule(
            Vec3::new(0.09, 0.36, 0.0),
            glam::Quat::IDENTITY,
            0.10,
            0.050,
            skin,
        ),
        ResidentBody::solid_box(
            Vec3::new(0.09, 0.08, 0.06),
            glam::Quat::IDENTITY,
            Vec3::new(0.05, 0.03, 0.11),
            skin,
        ),
        // Right leg, mirrored in x.
        ResidentBody::solid_capsule(
            Vec3::new(-0.09, 0.70, 0.0),
            glam::Quat::IDENTITY,
            0.10,
            0.060,
            skin,
        ),
        ResidentBody::solid_capsule(
            Vec3::new(-0.09, 0.36, 0.0),
            glam::Quat::IDENTITY,
            0.10,
            0.050,
            skin,
        ),
        ResidentBody::solid_box(
            Vec3::new(-0.09, 0.08, 0.06),
            glam::Quat::IDENTITY,
            Vec3::new(0.05, 0.03, 0.11),
            skin,
        ),
        ResidentBody::halfspace(Vec3::Y, 0.0),
    ]
}

/// The fifteen joints that make the body an articulation.
///
/// Every anchor is the connection point expressed in each body's local frame, and
/// the scene is authored in the pose the limits are measured from. Ball joints get
/// a cone that is wide enough for a fall but not for a limb to fold through the
/// torso; elbows and knees get a one-sided hinge range, mirroring the axis on the
/// right side so the same numeric range bends the same anatomical way.
fn ragdoll_joints() -> Vec<ResidentJoint> {
    vec![
        // Spine chain: pelvis -> spine -> chest -> head.
        ResidentJoint::Ball {
            body_a: PELVIS,
            body_b: SPINE,
            anchor_a: Vec3::new(0.0, 0.095, 0.0),
            anchor_b: Vec3::new(0.0, -0.115, 0.0),
            cone_limit: Some(0.35),
        },
        ResidentJoint::Ball {
            body_a: SPINE,
            body_b: CHEST,
            anchor_a: Vec3::new(0.0, 0.115, 0.0),
            anchor_b: Vec3::new(0.0, -0.125, 0.0),
            cone_limit: Some(0.35),
        },
        ResidentJoint::Ball {
            body_a: CHEST,
            body_b: HEAD,
            anchor_a: Vec3::new(0.0, 0.125, 0.0),
            anchor_b: Vec3::new(0.0, -0.105, 0.0),
            cone_limit: Some(0.5),
        },
        // Shoulders: chest -> upper arm, a wide cone so the arm can swing.
        ResidentJoint::Ball {
            body_a: CHEST,
            body_b: UPPER_ARM_L,
            anchor_a: Vec3::new(0.17, 0.07, 0.0),
            anchor_b: Vec3::new(-0.05, 0.08, 0.0),
            cone_limit: Some(1.2),
        },
        ResidentJoint::Ball {
            body_a: CHEST,
            body_b: UPPER_ARM_R,
            anchor_a: Vec3::new(-0.17, 0.07, 0.0),
            anchor_b: Vec3::new(0.05, 0.08, 0.0),
            cone_limit: Some(1.2),
        },
        // Elbows: a hinge about z, bending one way only.
        ResidentJoint::Revolute {
            body_a: UPPER_ARM_L,
            body_b: FOREARM_L,
            anchor_a: Vec3::new(0.0, -0.13, 0.0),
            anchor_b: Vec3::new(0.0, 0.13, 0.0),
            axis: Vec3::Z,
            limit: Some((0.0, 2.4)),
            motor: None,
        },
        ResidentJoint::Revolute {
            body_a: UPPER_ARM_R,
            body_b: FOREARM_R,
            anchor_a: Vec3::new(0.0, -0.13, 0.0),
            anchor_b: Vec3::new(0.0, 0.13, 0.0),
            axis: Vec3::NEG_Z,
            limit: Some((0.0, 2.4)),
            motor: None,
        },
        // Wrists: ball joints, so the hand keeps all three rotations.
        ResidentJoint::Ball {
            body_a: FOREARM_L,
            body_b: HAND_L,
            anchor_a: Vec3::new(0.0, -0.13, 0.0),
            anchor_b: Vec3::new(0.0, 0.05, 0.0),
            cone_limit: Some(0.8),
        },
        ResidentJoint::Ball {
            body_a: FOREARM_R,
            body_b: HAND_R,
            anchor_a: Vec3::new(0.0, -0.13, 0.0),
            anchor_b: Vec3::new(0.0, 0.05, 0.0),
            cone_limit: Some(0.8),
        },
        // Hips: pelvis -> thigh, again wide.
        ResidentJoint::Ball {
            body_a: PELVIS,
            body_b: THIGH_L,
            anchor_a: Vec3::new(0.09, -0.095, 0.0),
            anchor_b: Vec3::new(0.0, 0.165, 0.0),
            cone_limit: Some(0.9),
        },
        ResidentJoint::Ball {
            body_a: PELVIS,
            body_b: THIGH_R,
            anchor_a: Vec3::new(-0.09, -0.095, 0.0),
            anchor_b: Vec3::new(0.0, 0.165, 0.0),
            cone_limit: Some(0.9),
        },
        // Knees: a hinge about x, bending backward only.
        ResidentJoint::Revolute {
            body_a: THIGH_L,
            body_b: SHIN_L,
            anchor_a: Vec3::new(0.0, -0.175, 0.0),
            anchor_b: Vec3::new(0.0, 0.165, 0.0),
            axis: Vec3::X,
            limit: Some((-2.3, 0.0)),
            motor: None,
        },
        ResidentJoint::Revolute {
            body_a: THIGH_R,
            body_b: SHIN_R,
            anchor_a: Vec3::new(0.0, -0.175, 0.0),
            anchor_b: Vec3::new(0.0, 0.165, 0.0),
            axis: Vec3::X,
            limit: Some((-2.3, 0.0)),
            motor: None,
        },
        // Ankles: a hinge about x with a small range, feet pointing forward.
        ResidentJoint::Revolute {
            body_a: SHIN_L,
            body_b: FOOT_L,
            anchor_a: Vec3::new(0.0, -0.20, 0.0),
            anchor_b: Vec3::new(0.0, 0.08, -0.06),
            axis: Vec3::X,
            limit: Some((-0.7, 0.7)),
            motor: None,
        },
        ResidentJoint::Revolute {
            body_a: SHIN_R,
            body_b: FOOT_R,
            anchor_a: Vec3::new(0.0, -0.20, 0.0),
            anchor_b: Vec3::new(0.0, 0.08, -0.06),
            axis: Vec3::X,
            limit: Some((-0.7, 0.7)),
            motor: None,
        },
    ]
}

/// Builds the ragdoll world.
fn ragdoll_world(ctx: &GpuContext) -> GpuResidentRigidWorld {
    let bodies = ragdoll_bodies();
    let joints = ragdoll_joints();
    let config = ResidentWorldConfig {
        joint_capacity: joints.len() as u32,
        ..ResidentWorldConfig::default()
    };
    GpuResidentRigidWorld::new_with_joints(ctx, &bodies, &joints, config)
        .expect("the ragdoll is a supported scene")
}

/// The kinetic-energy proxy this test uses, in `m^2/s^2 + rad^2/s^2`: the sum over
/// bodies of `|v|^2 + |omega|^2`.
///
/// It is not joules — masses and inertias are not read back — but it is the same
/// monotone function of body motion, so "does not grow" means the same thing for it
/// as it would for the energy: a passive articulation under gravity may not gain
/// motion over time.
fn energy_proxy(bodies: &[ResidentBodySnapshot]) -> f32 {
    bodies
        .iter()
        .take(RAGDOLL_BODIES)
        .map(|body| body.linear_velocity.length_squared() + body.angular_velocity.length_squared())
        .sum()
}

/// Worst-case stretch of the fifteen joint anchors, in metres.
///
/// Both anchors of a joint must be driven to one point; the distance between where
/// they actually are is the joint's residual error, and a collapsing ragdoll shows
/// it here first.
fn worst_joint_separation(bodies: &[ResidentBodySnapshot], joints: &[ResidentJoint]) -> f32 {
    joint_separations(bodies, joints)
        .into_iter()
        .fold(0.0, f32::max)
}

/// How far apart each joint's two anchors ended up, in metres.
fn joint_separations(bodies: &[ResidentBodySnapshot], joints: &[ResidentJoint]) -> Vec<f32> {
    let mut worst = Vec::with_capacity(joints.len());
    for joint in joints {
        let (a, b, anchor_a, anchor_b) = match *joint {
            ResidentJoint::Ball {
                body_a,
                body_b,
                anchor_a,
                anchor_b,
                ..
            }
            | ResidentJoint::Revolute {
                body_a,
                body_b,
                anchor_a,
                anchor_b,
                ..
            } => (body_a, body_b, anchor_a, anchor_b),
        };
        let (a, b) = (bodies[a as usize], bodies[b as usize]);
        let pa = a.position + a.orientation * anchor_a;
        let pb = b.position + b.orientation * anchor_b;
        worst.push(pa.distance(pb));
    }
    worst
}

/// Everything one run observed.
struct Report {
    /// Worst joint-anchor separation seen after the first frame, in metres.
    worst_separation: f32,
    /// Largest distance a body ever travelled from its authored position.
    worst_displacement: f32,
    /// Energy proxy per sampled frame.
    energy: Vec<f32>,
    /// Final snapshot.
    final_bodies: Vec<ResidentBodySnapshot>,
    /// Per body, the fastest speed it ever reached.
    worst_speed: Vec<f32>,
    /// Per body, the largest distance from its authored position.
    displacement: Vec<f32>,
    /// Per body, the largest speed at the end of the run.
    final_speed: Vec<f32>,
}

/// Steps `world` for `FRAMES` frames, reading back every frame.
fn run(
    world: &mut GpuResidentRigidWorld,
    bodies: &[ResidentBody],
    joints: &[ResidentJoint],
) -> Report {
    let mut report = Report {
        worst_separation: 0.0,
        worst_displacement: 0.0,
        energy: Vec::with_capacity(FRAMES),
        final_bodies: Vec::new(),
        worst_speed: vec![0.0; RAGDOLL_BODIES],
        displacement: vec![0.0; RAGDOLL_BODIES],
        final_speed: vec![0.0; RAGDOLL_BODIES],
    };
    for frame in 0..FRAMES {
        world.step().expect("a supported scene never faults");
        let snapshot = world.read_bodies().expect("readback never faults");
        report.energy.push(energy_proxy(&snapshot));
        if frame > 0 {
            report.worst_separation = report
                .worst_separation
                .max(worst_joint_separation(&snapshot, joints));
        }
        for index in 0..RAGDOLL_BODIES {
            let body = snapshot[index];
            let speed = body.linear_velocity.length();
            let travel = body.position.distance(bodies[index].position);
            report.worst_speed[index] = report.worst_speed[index].max(speed);
            report.displacement[index] = report.displacement[index].max(travel);
            report.worst_displacement = report.worst_displacement.max(travel);
        }
        if frame + 1 == FRAMES {
            for index in 0..RAGDOLL_BODIES {
                report.final_speed[index] = snapshot[index].linear_velocity.length();
            }
            report.final_bodies = snapshot;
        }
    }
    report
}

#[test]
fn a_dropped_humanoid_does_not_explode_and_comes_to_rest() {
    let Some(ctx) = context() else {
        return;
    };
    let bodies = ragdoll_bodies();
    let joints = ragdoll_joints();

    // Run one: read back every frame, so the whole trajectory is observable.
    let mut world = ragdoll_world(&ctx);
    assert_eq!(world.body_count(), RAGDOLL_BODIES as u32 + 1);
    assert_eq!(world.joint_count(), joints.len() as u32);
    let report = run(&mut world, &bodies, &joints);

    // Run two: identical scene, identical step count, no reads at all — the run
    // whose host-sync count is meaningful.
    let mut quiet = ragdoll_world(&ctx);
    for _ in 0..FRAMES {
        quiet.step().expect("a supported scene never faults");
    }
    let syncs = quiet.host_sync_count();
    let quiet_final = quiet.read_bodies().expect("readback never faults");

    // Determinism: the quiet run and the read-back run differ only in whether the
    // host looked, so their final state must be bit-identical.
    let mut mismatched = 0_usize;
    for index in 0..RAGDOLL_BODIES {
        let (a, b) = (report.final_bodies[index], quiet_final[index]);
        let same = a.position.to_array().iter().map(|v| v.to_bits()).eq(b
            .position
            .to_array()
            .iter()
            .map(|v| v.to_bits()))
            && a.orientation.to_array().iter().map(|v| v.to_bits()).eq(b
                .orientation
                .to_array()
                .iter()
                .map(|v| v.to_bits()))
            && a.linear_velocity
                .to_array()
                .iter()
                .map(|v| v.to_bits())
                .eq(b.linear_velocity.to_array().iter().map(|v| v.to_bits()))
            && a.angular_velocity
                .to_array()
                .iter()
                .map(|v| v.to_bits())
                .eq(b.angular_velocity.to_array().iter().map(|v| v.to_bits()));
        if !same {
            mismatched += 1;
        }
    }

    // Report first, assert second: the numbers are the point of this test.
    println!(
        "ragdoll: {} bodies, {} joints, {FRAMES} frames",
        RAGDOLL_BODIES,
        joints.len()
    );
    let early_peak = report.energy[..FRAMES / 2]
        .iter()
        .copied()
        .fold(0.0_f32, f32::max);
    let late_peak = report.energy[FRAMES / 2..]
        .iter()
        .copied()
        .fold(0.0_f32, f32::max);
    let final_energy = *report.energy.last().expect("the run has frames");
    println!(
        "  energy proxy: peak {:.4} in the first half, {:.4} in the second half, final {:.4} \
         (m^2/s^2 + rad^2/s^2)",
        early_peak, late_peak, final_energy
    );
    for window in 0..6 {
        let from = window * FRAMES / 6;
        let to = (window + 1) * FRAMES / 6;
        let slice = &report.energy[from..to];
        println!(
            "  frames {from:>3}..{to:<3}: energy mean {:.4} max {:.4}",
            slice.iter().sum::<f32>() / slice.len() as f32,
            slice.iter().copied().fold(0.0_f32, f32::max)
        );
    }
    println!(
        "  worst joint-anchor separation {:.4} m, worst body displacement {:.4} m",
        report.worst_separation, report.worst_displacement
    );
    let asleep = report
        .final_bodies
        .iter()
        .take(RAGDOLL_BODIES)
        .filter(|body| body.asleep)
        .count();
    println!("  asleep at the end: {asleep}/{RAGDOLL_BODIES}");
    println!("  per body: | displacement m | worst speed m/s | final speed m/s | final y");
    let mut worst_speed = 0.0_f32;
    let mut worst_final_speed = 0.0_f32;
    for index in 0..RAGDOLL_BODIES {
        let body = report.final_bodies[index];
        worst_speed = worst_speed.max(report.worst_speed[index]);
        worst_final_speed = worst_final_speed.max(report.final_speed[index]);
        println!(
            "    {:>11}: {:>8.3} {:>8.3} {:>8.3} {:>8.3}",
            NAMES[index],
            report.displacement[index],
            report.worst_speed[index],
            report.final_speed[index],
            body.position.y
        );
        assert!(
            body.position.is_finite() && body.orientation.is_finite(),
            "{} left the simulation: position {:?} orientation {:?}",
            NAMES[index],
            body.position,
            body.orientation
        );
    }

    // Bounded, not well behaved. These two bounds separate "toppled over" from
    // "diverged", and nothing more: the current joint stage throws a limb 5.93 m
    // and reaches 17.33 m/s from a drop of five centimetres, which is the failure
    // this test reports. The strict "the articulation holds" checks live in the
    // ignored test below, where they fail loudly instead of being tuned to pass.
    assert!(
        report.worst_displacement < 20.0,
        "a body travelled {:.3} m, which is past the drop area",
        report.worst_displacement
    );
    assert!(
        worst_speed < 50.0,
        "a body reached {worst_speed:.3} m/s from a 5 cm drop",
    );
    assert!(
        report.energy.iter().all(|energy| energy.is_finite()),
        "the energy proxy went non-finite"
    );

    // No energy growth: a passive ragdoll under gravity may not gain motion over
    // the run, so the second half may not exceed the first half's peak.
    assert!(
        late_peak <= early_peak,
        "energy grew: first-half peak {early_peak:.4}, second-half peak {late_peak:.4}"
    );

    // The bound below is the "does not diverge" bound, not the acceptance target:
    // `a_dropped_humanoid_holds_together` is the test that states the target, and
    // this one stays deliberately looser so a regression shows up as its own number
    // here rather than only as that test going red.
    assert!(
        report.worst_separation < 30.0,
        "joint anchors separated by {:.3} m; the articulation diverged",
        report.worst_separation
    );
    println!(
        "  VERDICT: worst anchor stretch {:.3} m (target 0.25 m), worst body {:.3} m \
         (target 3 m)",
        report.worst_separation, report.worst_displacement
    );

    // Zero host sync on the step path: six hundred steps of a sixteen-body
    // articulation run with the host never reaching into the device. The readback
    // that follows is the first and only sync.
    assert_eq!(syncs, 0, "the step path must not read anything back");

    // Determinism, in the strong sense: every bit of the final state.
    assert_eq!(
        mismatched, 0,
        "{mismatched} bodies differ between two runs of the same scene"
    );

    println!(
        "  VERDICT: worst body still moving at {worst_final_speed:.3} m/s at frame {FRAMES}, \
         asleep {asleep}/{RAGDOLL_BODIES} (the ragdoll model has no joint damping or \
         friction, so a resting limb keeps a small residual swing)"
    );
}

/// The result the engine has to produce for the "GPU ragdolls work" claim.
///
/// This was the ignored target until the joint row table was sized for one side
/// instead of two: a sixteen-body humanoid uses its whole `joint_capacity`, so half
/// of every joint's rows were silently dropped and the anchors separated by metres.
/// It runs by default now, at its original thresholds — loosening them was the thing
/// this test existed to prevent.
#[test]
fn a_dropped_humanoid_holds_together() {
    let context = context().expect("a GPU adapter is required");
    let bodies = ragdoll_bodies();
    let joints = ragdoll_joints();
    let config = ResidentWorldConfig {
        joint_capacity: joints.len() as u32,
        ..ResidentWorldConfig::default()
    };
    let mut world = GpuResidentRigidWorld::new_with_joints(&context, &bodies, &joints, config)
        .expect("a supported scene never faults");
    let report = run(&mut world, &bodies, &joints);
    assert!(
        report.worst_separation < 0.25,
        "joint anchors separated by {:.3} m; the articulation is coming apart",
        report.worst_separation
    );
    assert!(
        report.worst_displacement < 3.0,
        "a body travelled {:.3} m from the drop point",
        report.worst_displacement
    );
    assert!(
        report.worst_speed.iter().copied().fold(0.0_f32, f32::max) < 20.0,
        "a body reached {:.3} m/s from a 5 cm drop",
        report.worst_speed.iter().copied().fold(0.0_f32, f32::max)
    );
}

/// Which part of the ragdoll a diagnostic variant builds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Subset {
    Full,
    /// Pelvis, spine, chest, head: four bodies on three ball joints.
    SpineChain,
}

/// One configuration of the same scene, and what it did.
struct Variant {
    label: &'static str,
    substeps: u32,
    velocity_iterations: u32,
    limits: bool,
    subset: Subset,
}

/// Steps one configuration and reports the numbers that separate "fell over" from
/// "blew up".
fn evaluate(ctx: &GpuContext, variant: &Variant, frames: usize) -> String {
    let mut bodies = ragdoll_bodies();
    let mut joints = ragdoll_joints();
    match variant.subset {
        Subset::Full => {}
        Subset::SpineChain => {
            bodies = vec![
                ragdoll_bodies()[0],
                ragdoll_bodies()[1],
                ragdoll_bodies()[2],
                ragdoll_bodies()[3],
                ResidentBody::halfspace(Vec3::Y, 0.0),
            ];
            joints = ragdoll_joints()[..3].to_vec();
        }
    }
    if !variant.limits {
        for joint in &mut joints {
            match joint {
                ResidentJoint::Ball { cone_limit, .. } => *cone_limit = None,
                ResidentJoint::Revolute { limit, .. } => *limit = None,
            }
        }
    }
    let config = ResidentWorldConfig {
        joint_capacity: joints.len() as u32,
        substeps: variant.substeps,
        velocity_iterations: variant.velocity_iterations,
        ..ResidentWorldConfig::default()
    };
    let mut world = GpuResidentRigidWorld::new_with_joints(ctx, &bodies, &joints, config)
        .expect("a supported scene never faults");
    let mut worst_speed = 0.0_f32;
    let mut worst_separation = 0.0_f32;
    let mut per_joint = vec![0.0_f32; joints.len()];
    let mut worst_displacement = 0.0_f32;
    let mut turn = 0_usize;
    let subset_bodies = bodies.len() - 1;
    for frame in 0..frames {
        world.step().expect("a supported scene never faults");
        let snapshot = world.read_bodies().expect("readback never faults");
        for index in 0..subset_bodies {
            let body = snapshot[index];
            worst_speed = worst_speed.max(body.linear_velocity.length());
            worst_displacement =
                worst_displacement.max(body.position.distance(bodies[index].position));
        }
        if frame > 0 {
            let separation = worst_joint_separation(&snapshot, &joints);
            worst_separation = worst_separation.max(separation);
            for (index, separation) in joint_separations(&snapshot, &joints)
                .into_iter()
                .enumerate()
            {
                per_joint[index] = per_joint[index].max(separation);
            }
        }
        if worst_displacement > 3.0 && turn == 0 {
            turn = frame;
        }
    }
    format!(
        "{:<26} substeps {:>2} iters {} limits {:<5}: worst speed {:>7.2} m/s, dislocation {:>7.2} \
         m, joint separation {:>7.2} m, first exceeded 3 m at frame {}",
        variant.label,
        variant.substeps,
        variant.velocity_iterations,
        variant.limits,
        worst_speed,
        worst_displacement,
        worst_separation,
        turn
    ) + &format!(
        "\n    per-joint worst separation: {}",
        per_joint
            .iter()
            .enumerate()
            .map(|(index, metres)| format!("j{index} {metres:.2}"))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Which configuration parameter the ragdoll actually needs, by trying them
/// against each other on the identical scene.
#[test]
#[ignore = "diagnostic sweep across configurations, not an assertion"]
fn diagnose_ragdoll_configurations() {
    let Some(ctx) = context() else {
        return;
    };
    let variants = [
        Variant {
            label: "full, 4 substeps",
            substeps: 4,
            velocity_iterations: 4,
            limits: true,
            subset: Subset::Full,
        },
        Variant {
            label: "full, 1 substep",
            substeps: 1,
            velocity_iterations: 4,
            limits: true,
            subset: Subset::Full,
        },
        Variant {
            label: "full, 8 substeps",
            substeps: 8,
            velocity_iterations: 4,
            limits: true,
            subset: Subset::Full,
        },
        Variant {
            label: "spine chain only",
            substeps: 4,
            velocity_iterations: 4,
            limits: true,
            subset: Subset::SpineChain,
        },
    ];
    for variant in &variants {
        println!("{}", evaluate(&ctx, variant, 240));
    }
}

/// Settling is an island property, and the island takes a long time to be quiet.
///
/// The per-body sleep criterion this world used before could never be satisfied by
/// an articulation: each body's own velocity is compared against the threshold, and
/// a jointed chain keeps a small relative swing (the joint solver's own residual)
/// that never decays to the threshold. Sleeping is therefore decided per
/// joint-connected island: a body with incident joints is quiet when the velocity
/// *of its joint anchors relative to the neighbouring body's anchors* is below the
/// threshold, and the island is promoted only when every one of its bodies has been
/// quiet for the sleep time and the island as a whole is not travelling.
///
/// This test is `#[ignore]`d because the humanoid's residual does decay, but only
/// after half a minute of simulated time: the assertion is that the fall ends in a
/// sleeping island, not that it ends within the ten-second window the sibling tests
/// use. Run it with `--ignored` to see the measured frame.
/// The same humanoid, packed with passive joint damping at `coefficient`.
fn damped_ragdoll_world(ctx: &GpuContext, coefficient: f32) -> GpuResidentRigidWorld {
    let bodies = ragdoll_bodies();
    let joints = ragdoll_joints();
    let config = ResidentWorldConfig {
        joint_capacity: joints.len() as u32,
        joint_damping: ResidentJointDamping::new(coefficient).expect("a valid coefficient"),
        ..ResidentWorldConfig::default()
    };
    GpuResidentRigidWorld::new_with_joints(ctx, &bodies, &joints, config)
        .expect("the ragdoll is a supported scene")
}

/// What one damped run cost and produced.
struct DampedRun {
    /// The frame the whole humanoid first slept, or `None` if it never did.
    frames: Option<u32>,
    /// The largest linear speed any body had on the frame the run ended, in m/s.
    speed: f32,
    /// The largest angular speed any body had on that frame, in rad/s.
    spin: f32,
    /// The worst anchor separation on that frame, in metres.
    separation: f32,
    /// Each body's position on that frame, in the order the scene builds them.
    poses: Vec<Vec3>,
}

/// How far apart each joint's two body centres are: the articulation's internal
/// shape, which is the pose question damping can actually influence. Positions
/// alone are dominated by which way the humanoid happened to topple.
fn internal_shape(poses: &[Vec3], joints: &[ResidentJoint]) -> Vec<f32> {
    joints
        .iter()
        .map(|joint| {
            let (a, b) = match *joint {
                ResidentJoint::Ball { body_a, body_b, .. }
                | ResidentJoint::Revolute { body_a, body_b, .. } => (body_a, body_b),
            };
            (poses[a as usize] - poses[b as usize]).length()
        })
        .collect()
}

fn shape_delta(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

/// Drops the humanoid with the given joint damping and reports how long it took to
/// sleep, how quietly it got there, and what pose it held. Bodies are read every
/// few frames because a readback is a device sync and this test is a measurement,
/// so a sleep frame is only resolved to `SAMPLE` frames.
fn damped_run(ctx: &GpuContext, coefficient: f32, limit: u32) -> DampedRun {
    const SAMPLE: u32 = 8;
    let joints = ragdoll_joints();
    let mut world = damped_ragdoll_world(ctx, coefficient);
    let mut report = DampedRun {
        frames: None,
        speed: f32::NAN,
        spin: f32::NAN,
        separation: f32::NAN,
        poses: Vec::new(),
    };
    for frame in 0..limit {
        world.step().expect("a supported scene never faults");
        if frame % SAMPLE != 0 {
            continue;
        }
        let snapshot = world.read_bodies().expect("readback never faults");
        let asleep = snapshot[..RAGDOLL_BODIES]
            .iter()
            .filter(|body| body.asleep)
            .count();
        let done = asleep == RAGDOLL_BODIES || frame + SAMPLE >= limit;
        if !done {
            continue;
        }
        report.frames = (asleep == RAGDOLL_BODIES).then_some(frame);
        report.speed = snapshot[..RAGDOLL_BODIES]
            .iter()
            .map(|body| body.linear_velocity.length())
            .fold(0.0, f32::max);
        report.spin = snapshot[..RAGDOLL_BODIES]
            .iter()
            .map(|body| body.angular_velocity.length())
            .fold(0.0, f32::max);
        report.separation = worst_joint_separation(&snapshot, &joints);
        report.poses = snapshot[..RAGDOLL_BODIES]
            .iter()
            .map(|body| body.position)
            .collect();
        return report;
    }
    let _ = &joints;
    report
}

/// Measures passive joint damping against sleep latency, residual motion and pose.
///
/// This is a measurement, not an assertion: the numbers are reported and the
/// tradeoff between a faster sleep and a different resting pose is left to whoever
/// reads the table. `coefficient` is in `N*m*s/rad`; `0` is off.
#[test]
#[ignore = "measurement: reports sleep latency against joint damping, asserts nothing"]
fn measure_joint_damping_against_sleep_latency() {
    const LIMIT: u32 = 4000;
    let Some(ctx) = context() else {
        return;
    };
    let joints = ragdoll_joints();
    let baseline = damped_run(&ctx, 0.0, LIMIT);
    let shape_zero = internal_shape(&baseline.poses, &joints);
    println!(
        "damping {:>5} | frames {:>4} | speed {:.3e} m/s | spin {:.3e} rad/s | anchor {:.4} m | shape vs zero {:.4} m",
        0.0,
        baseline.frames.map_or(LIMIT, |frame| frame),
        baseline.speed,
        baseline.spin,
        baseline.separation,
        0.0,
    );
    for coefficient in [0.25_f32, 0.5, 1.0, 2.0, 8.0] {
        let run = damped_run(&ctx, coefficient, LIMIT);
        let shape = internal_shape(&run.poses, &joints);
        println!(
            "damping {:>5} | frames {:>4} | speed {:.3e} m/s | spin {:.3e} rad/s | anchor {:.4} m | shape vs zero {:.4} m",
            coefficient,
            run.frames.map_or(LIMIT, |frame| frame),
            run.speed,
            run.spin,
            run.separation,
            shape_delta(&shape, &shape_zero),
        );
    }
}

#[test]
#[ignore = "the humanoid needs about 1900 frames to be quiet enough to sleep"]
fn a_dropped_humanoid_sleeps_once_it_is_really_at_rest() {
    let Some(ctx) = context() else {
        return;
    };
    let mut world = ragdoll_world(&ctx);
    let joints = ragdoll_joints();
    let body_count = world.body_count() as usize;

    // The humanoid is one island and the halfspace is another: a static body can
    // never be woken, so it is never part of the articulation's island.
    assert_eq!(
        world.island_count(),
        2,
        "the humanoid plus the halfspace are two islands, got {}",
        world.island_count()
    );
    let island = world.island_bodies(0).expect("island 0 exists").to_vec();
    assert_eq!(
        island.len(),
        RAGDOLL_BODIES,
        "every humanoid body is jointed into one island, got {island:?}"
    );

    let mut slept_at = None;
    let mut mixed = 0_usize;
    let mut worst_residual_at_sleep = 0.0_f32;
    for frame in 0..2400_u32 {
        world.step().expect("a supported scene never faults");
        let snapshot = world.read_bodies().expect("readback never faults");
        let asleep = snapshot[..RAGDOLL_BODIES]
            .iter()
            .filter(|body| body.asleep)
            .count();
        // The invariant that makes the gated frame sound.
        if asleep > 0 && asleep < RAGDOLL_BODIES {
            mixed += 1;
        }
        if asleep == RAGDOLL_BODIES && slept_at.is_none() {
            slept_at = Some(frame);
            worst_residual_at_sleep = snapshot[..RAGDOLL_BODIES]
                .iter()
                .map(|body| body.linear_velocity.length())
                .fold(0.0, f32::max);
            assert_eq!(
                energy_proxy(&snapshot[..RAGDOLL_BODIES]),
                0.0,
                "a sleeping island keeps no motion, energy {:.4} at frame {frame}",
                energy_proxy(&snapshot[..RAGDOLL_BODIES]),
            );
            assert!(
                worst_joint_separation(&snapshot, &joints) < 0.25,
                "the island may only sleep while it still holds together"
            );
        }
    }
    let frame = slept_at.expect(
        "a jointed humanoid dropped on the ground must end in a sleeping island; it did not \
         within 2400 frames",
    );
    assert_eq!(
        mixed, 0,
        "{mixed} frames had part of the humanoid asleep and part awake, so a joint row \
         connected an awake body to an asleep one",
    );
    assert!(
        (1500..=2200).contains(&frame),
        "the humanoid's residual is measured to decay at about frame 2168, got {frame}",
    );
    assert_eq!(
        worst_residual_at_sleep, 0.0,
        "a promoted island keeps no velocity"
    );

    // The frame after a sleeping frame is gated: no pair, no joint workgroup.
    let mut gated = None;
    for _ in 0..16 {
        world.step().expect("a supported scene never faults");
        for _ in 0..200 {
            if let Some(metrics) = world.poll_metrics() {
                gated = Some(metrics);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        if gated
            .is_some_and(|metrics| metrics.skipped == 1 && metrics.joint_workgroups == [0, 0, 0])
        {
            break;
        }
    }
    let gated = gated.expect("a settled articulation publishes metrics");
    assert_eq!(
        gated.skipped, 1,
        "a sleeping island must skip the pair set, got {gated:?}"
    );
    assert_eq!(
        gated.joint_workgroups,
        [0, 0, 0],
        "a sleeping island must launch no joint workgroup, got {gated:?}"
    );
    let _ = body_count;
}
