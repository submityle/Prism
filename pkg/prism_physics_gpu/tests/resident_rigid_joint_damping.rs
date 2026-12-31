//! Passive joint damping.
//!
//! # What the term is
//!
//! A joint has free rotational degrees of freedom: one for a revolute (its
//! hinge) and three for a ball. Passive damping applies the physical
//! generalized force `-c * qd` to those coordinates and integrates it with
//! backward Euler inside the substep, exactly the way
//! `pkg/prism_physics_core/src/solver/xpbd/joint_damping.rs` does it for the
//! CPU core's scalar coordinates:
//!
//! ```text
//! qd_new = qd - h * c * qd_new        =>     qd_new = qd / (1 + h * c * W)
//! lambda = -h * c * qd / (1 + h * c * W)
//! ```
//!
//! where `W = J M^-1 J^T` is the effective inverse inertia about the damped
//! axis and `h` is the substep. Written as an impulse the kernel applies, the
//! torque is `lambda = -(qd * W) * h*c / (W + h*c)`, which is the same number
//! rearranged. The decay factor `W / (W + h*c)` is in `(0, 1]` for every
//! `c >= 0`, so the term can never overshoot the equilibrium or inject energy.
//!
//! The CPU core refuses to damp `Spherical` joints (`JointDampingFailure::
//! UnsupportedFamily`); this implementation does not, because the ragdoll is
//! built entirely from ball joints and the whole point of the term is to let
//! its limit cycle decay. For a ball the three world-axis rows are treated as
//! the diagonal of the coupled backward-Euler system — an approximation the
//! off-diagonal coupling of a single body's inertia makes exact for a sphere
//! and mildly over-damped for an asymmetric body. A revolute's hinge uses its
//! own axis and is exact.
//!
//! Damping touches only the free rotational coordinates. The point rows that
//! hold the anchors together are untouched, so a damped joint cannot be pulled
//! apart by its own damping — the settled pose can only change through the
//! slower decay of the rotational limit cycle itself.
//!
//! # Cost
//!
//! Zero when `joint_damping.coefficient() == 0.0`: the kernel reads the
//! coefficient, sees `h * c` is not positive, and writes nothing. There is no
//! extra dispatch, buffer, or binding; the term reuses the unused joint row the
//! solver already gathers.

use glam::Vec3;
use prism_physics_gpu::rigid::resident::{
    GpuResidentRigidWorld, ResidentBody, ResidentJoint, ResidentJointDamping, ResidentRigidError,
    ResidentWorldConfig,
};
use prism_physics_gpu::GpuContext;

/// The four-link chain's body words over 60 frames on the kernel that predates
/// the damping term: `0xcbf29ce484222325` FNV-1a over 14 `f32::to_bits` words
/// per body per frame (position xyz, orientation xyzw, linear xyz, angular xyz,
/// sleep flag). Captured by running this scene against
/// `git show HEAD:pkg/prism_physics_gpu/src/shaders/resident_rigid_joint.wgsl`
/// — the file as it stood before the term existed.
const ZERO_DAMPING_GOLDEN: u64 = 0x3685_843b_8886_4e47;
const ZERO_DAMPING_FIRST_BODY: [u32; 14] = [0, 0, 0, 0, 0, 0, 1_065_353_216, 0, 0, 0, 0, 0, 0, 1];
const ZERO_DAMPING_LAST_BODY: [u32; 14] = [
    0,
    1_053_677_102,
    0,
    0,
    0,
    0,
    1_065_353_216,
    0,
    846_075_516,
    0,
    0,
    0,
    0,
    0,
];

fn context() -> Option<GpuContext> {
    match GpuContext::try_headless() {
        Some(ctx) => Some(ctx),
        None => {
            eprintln!("no headless device available; skipping");
            None
        }
    }
}

fn unslept(slots: u32) -> ResidentWorldConfig {
    ResidentWorldConfig {
        sleep_time: f32::MAX,
        joint_capacity: slots,
        ..ResidentWorldConfig::default()
    }
}

fn body_bits(world: &mut GpuResidentRigidWorld) -> Vec<u32> {
    let snapshot = world.read_bodies().expect("readable");
    let mut bits = Vec::with_capacity(snapshot.len() * 14);
    for body in snapshot {
        bits.extend([
            body.position.x.to_bits(),
            body.position.y.to_bits(),
            body.position.z.to_bits(),
            body.orientation.x.to_bits(),
            body.orientation.y.to_bits(),
            body.orientation.z.to_bits(),
            body.orientation.w.to_bits(),
            body.linear_velocity.x.to_bits(),
            body.linear_velocity.y.to_bits(),
            body.linear_velocity.z.to_bits(),
            body.angular_velocity.x.to_bits(),
            body.angular_velocity.y.to_bits(),
            body.angular_velocity.z.to_bits(),
            u32::from(body.asleep),
        ]);
    }
    bits
}

fn fnv1a(words: &[u32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for word in words {
        for byte in word.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// Halfspace plus four solid spheres hanging off each other by ball joints: the
/// smallest scene where a ball joint carries load in three dimensions.
fn chain() -> (Vec<ResidentBody>, Vec<ResidentJoint>) {
    let mut bodies = vec![ResidentBody::halfspace(Vec3::Y, 0.0)];
    for link in 0..4 {
        bodies.push(ResidentBody::solid_sphere(
            Vec3::new(
                0.0,
                1.2 + 1.2 * f32::from(u8::try_from(link).expect("small")),
                0.0,
            ),
            0.5,
            1000.0,
        ));
    }
    let joints = (0..3u32)
        .map(|link| ResidentJoint::Ball {
            body_a: link,
            body_b: link + 1,
            anchor_a: Vec3::new(0.0, -0.6, 0.0),
            anchor_b: Vec3::new(0.0, 0.6, 0.0),
            cone_limit: None,
        })
        .collect();
    (bodies, joints)
}

/// Two spheres stacked on the world z axis and joined at the origin, spinning
/// in opposite directions about that axis. The anchors are both the origin and
/// a spin about z cannot move a point on the z axis, so the point rows see zero
/// relative velocity and stay inert: the relative spin about z is a genuinely
/// free coordinate whose only force is the damping term. The geometry is
/// therefore the one place where the decay ratio can be checked against
/// `W / (W + h*c)` directly.
fn axial_pair(kind: Axial, coefficient: f32) -> GpuResidentRigidWorld {
    let bodies = vec![
        ResidentBody::solid_sphere(Vec3::new(0.0, 0.0, 0.5), 0.2, 1000.0)
            .with_velocities(Vec3::ZERO, Vec3::new(0.0, 0.0, 2.0)),
        ResidentBody::solid_sphere(Vec3::new(0.0, 0.0, -0.5), 0.2, 1000.0)
            .with_velocities(Vec3::ZERO, Vec3::new(0.0, 0.0, -2.0)),
    ];
    let joint = match kind {
        Axial::Ball => ResidentJoint::Ball {
            body_a: 0,
            body_b: 1,
            anchor_a: Vec3::new(0.0, 0.0, -0.5),
            anchor_b: Vec3::new(0.0, 0.0, 0.5),
            cone_limit: None,
        },
        Axial::Revolute => ResidentJoint::Revolute {
            body_a: 0,
            body_b: 1,
            anchor_a: Vec3::new(0.0, 0.0, -0.5),
            anchor_b: Vec3::new(0.0, 0.0, 0.5),
            axis: Vec3::Z,
            limit: None,
            motor: None,
        },
    };
    let ctx = context().expect("device");
    let config = ResidentWorldConfig {
        sleep_time: f32::MAX,
        joint_capacity: 1,
        gravity: Vec3::ZERO,
        joint_damping: ResidentJointDamping::new(coefficient).expect("valid coefficient"),
        ..ResidentWorldConfig::default()
    };
    GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &[joint], config).expect("world")
}

#[derive(Clone, Copy, Debug)]
enum Axial {
    Ball,
    Revolute,
}

fn axial_spin(world: &mut GpuResidentRigidWorld) -> f32 {
    let snapshot = world.read_bodies().expect("readable");
    (snapshot[0].angular_velocity - snapshot[1].angular_velocity).z
}

/// The effective inverse inertia `W` the damping term divides by, for the
/// `axial_pair` geometry: two equal spheres share the spin, so the pair's
/// inverse inertia about z is the sum of theirs.
fn axial_inertia() -> f32 {
    let body = ResidentBody::solid_sphere(Vec3::ZERO, 0.2, 1000.0);
    1.0 / (2.0 * body.inverse_inertia.z)
}

#[test]
fn zero_damping_reproduces_the_trace_from_before_the_term_existed() {
    let Some(ctx) = context() else { return };
    let (bodies, joints) = chain();
    let mut world =
        GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, unslept(4)).expect("world");
    let mut trace = Vec::new();
    for _ in 0..60 {
        world.step().expect("step");
        trace.extend(body_bits(&mut world));
    }
    assert_eq!(
        fnv1a(&trace),
        ZERO_DAMPING_GOLDEN,
        "the undamped kernel must be the kernel that existed before the term"
    );
    assert_eq!(&trace[..14], &ZERO_DAMPING_FIRST_BODY);
    assert_eq!(&trace[trace.len() - 14..], &ZERO_DAMPING_LAST_BODY);
}

#[test]
fn a_world_that_leaves_damping_at_zero_is_untouched_by_the_term() {
    let Some(ctx) = context() else { return };
    let (bodies, joints) = chain();

    let mut implicit = GpuResidentRigidWorld::new_with_joints(
        &ctx,
        &bodies,
        &joints,
        ResidentWorldConfig {
            joint_damping: ResidentJointDamping::ZERO,
            ..unslept(4)
        },
    )
    .expect("implicit zero");

    let explicit_config = unslept(4);
    let mut explicit =
        GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, explicit_config)
            .expect("explicit zero");
    for slot in 0..3 {
        let handle = explicit.joint_handle(slot).expect("live slot");
        explicit
            .set_joint_damping(handle, ResidentJointDamping::new(0.0).expect("zero"))
            .expect("settable");
        assert_eq!(
            explicit.joint_damping(handle),
            Some(ResidentJointDamping::ZERO)
        );
    }

    for frame in 0..40 {
        implicit.step().expect("step");
        explicit.step().expect("step");
        assert_eq!(
            body_bits(&mut implicit),
            body_bits(&mut explicit),
            "damping set to zero through any door must be the same world at frame {frame}"
        );
    }
}

#[test]
fn a_damped_free_joint_follows_the_backward_euler_ratio() {
    let Some(_ctx) = context() else { return };
    let coefficient = 2.0;
    let config = ResidentWorldConfig::default();
    let inertia = f64::from(axial_inertia());
    let substep = f64::from(config.time_step) / f64::from(config.substeps);
    let per_substep = inertia / (inertia + substep * f64::from(coefficient));
    let per_frame: f64 = per_substep.powi(i32::try_from(config.substeps).expect("substeps fit"));

    for kind in [Axial::Ball, Axial::Revolute] {
        let mut world = axial_pair(kind, coefficient);
        let initial = axial_spin(&mut world);
        assert!(initial > 0.0, "{kind:?} starts spinning, got {initial}");
        let mut previous = initial;
        for frame in 0..120 {
            world.step().expect("step");
            let spin = axial_spin(&mut world);
            assert!(
                spin >= 0.0,
                "{kind:?} damping overshot past the equilibrium at frame {frame}: {spin}"
            );
            assert!(
                spin <= previous,
                "{kind:?} damping injected spin at frame {frame}: {spin} > {previous}"
            );
            let predicted = f64::from(previous) * per_frame;
            let measured = f64::from(spin);
            assert!(
                (measured - predicted).abs() <= 2.0e-6 * f64::from(initial),
                "{kind:?} frame {frame}: W/(W+h*c) over {} substeps predicts {predicted}, measured {measured}",
                config.substeps
            );
            previous = spin;
        }
        assert!(
            previous < initial * 0.01,
            "{kind:?}: 120 frames at c = {coefficient} should all but stop the joint, left {previous} of {initial}"
        );
    }
}

#[test]
fn damping_shortens_a_free_joints_decay() {
    let Some(_ctx) = context() else { return };
    let frames_to_rest = |coefficient: f32| -> Option<usize> {
        let mut world = axial_pair(Axial::Revolute, coefficient);
        for frame in 0..600 {
            world.step().expect("step");
            if axial_spin(&mut world).abs() < 1.0e-3 {
                return Some(frame);
            }
        }
        None
    };
    let damped = frames_to_rest(5.0).expect("a damped hinge comes to rest");
    assert!(
        frames_to_rest(0.0).is_none(),
        "an undamped free hinge never stops"
    );
    assert!(
        damped < 200,
        "c = 5 should stop a free hinge well inside 200 frames, took {damped}"
    );
}

#[test]
fn a_large_coefficient_stays_stable() {
    let Some(_ctx) = context() else { return };
    for coefficient in [100.0, 10_000.0, 1.0e6] {
        let mut world = axial_pair(Axial::Ball, coefficient);
        let initial = axial_spin(&mut world).abs();
        for frame in 0..60 {
            world.step().expect("step");
            let snapshot = world.read_bodies().expect("readable");
            for (index, body) in snapshot.iter().enumerate() {
                assert!(
                    body.position.is_finite()
                        && body.orientation.is_finite()
                        && body.linear_velocity.is_finite()
                        && body.angular_velocity.is_finite(),
                    "c = {coefficient} frame {frame} body {index} went non-finite"
                );
            }
            let spin = (snapshot[0].angular_velocity - snapshot[1].angular_velocity).z;
            assert!(
                spin.abs() <= initial,
                "c = {coefficient} frame {frame} amplified the spin to {spin} from {initial}"
            );
            assert!(spin >= 0.0, "c = {coefficient} overshot to {spin}");
        }
    }
}

#[test]
fn damping_is_deterministic() {
    let Some(ctx) = context() else { return };
    let run = || {
        let (bodies, joints) = chain();
        let mut world = GpuResidentRigidWorld::new_with_joints(
            &ctx,
            &bodies,
            &joints,
            ResidentWorldConfig {
                joint_damping: ResidentJointDamping::new(7.5).expect("valid"),
                ..unslept(4)
            },
        )
        .expect("world");
        let mut trace = Vec::new();
        for _ in 0..60 {
            world.step().expect("step");
            trace.extend(body_bits(&mut world));
        }
        trace
    };
    assert_eq!(run(), run(), "the same damped script must be bit-identical");
}

#[test]
fn the_damping_type_rejects_coefficients_it_cannot_mean() {
    for coefficient in [-1.0, -1.0e-9, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        match ResidentJointDamping::new(coefficient) {
            Err(ResidentRigidError::InvalidInput { what, .. }) => {
                assert_eq!(what, "joint damping", "for {coefficient}")
            }
            other => panic!("expected a rejection for {coefficient}, got {other:?}"),
        }
    }
    assert_eq!(
        ResidentJointDamping::new(0.0).expect("zero is valid"),
        ResidentJointDamping::ZERO
    );
    assert_eq!(
        ResidentJointDamping::default(),
        ResidentJointDamping::ZERO,
        "the default must be off"
    );
}

#[test]
fn the_damping_setter_rejects_a_handle_that_is_not_live() {
    let Some(ctx) = context() else { return };
    let (bodies, joints) = chain();
    let mut world =
        GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, unslept(4)).expect("world");
    let damping = ResidentJointDamping::new(3.0).expect("valid");

    let handle = world.joint_handle(0).expect("live");
    world.set_joint_damping(handle, damping).expect("settable");
    assert_eq!(world.joint_damping(handle), Some(damping));

    let snapshot = world.remove_joint(handle).expect("removable");
    assert_eq!(snapshot.kind, joints[0].kind());
    assert!(matches!(
        world.set_joint_damping(handle, damping),
        Err(ResidentRigidError::JointHandleReleased { slot: 0, .. })
    ));
    assert!(world.joint_damping(handle).is_none());
    assert!(world.joint_handle(0).is_none(), "a dead slot has no handle");

    let elsewhere = {
        let other =
            GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, unslept(4)).expect("w");
        other.joint_handle(1).expect("live")
    };
    assert!(matches!(
        world.set_joint_damping(elsewhere, damping),
        Err(ResidentRigidError::JointHandleUnknown { .. })
    ));
}

#[test]
fn a_damped_chain_still_keeps_its_anchors_together() {
    let Some(ctx) = context() else { return };
    let (bodies, joints) = chain();
    let mut undamped =
        GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, unslept(4)).expect("world");
    let mut damped = GpuResidentRigidWorld::new_with_joints(
        &ctx,
        &bodies,
        &joints,
        ResidentWorldConfig {
            joint_damping: ResidentJointDamping::new(8.0).expect("valid"),
            ..unslept(4)
        },
    )
    .expect("world");

    let separation = |world: &mut GpuResidentRigidWorld| -> f32 {
        let snapshot = world.read_bodies().expect("readable");
        let mut worst = 0.0f32;
        for joint in &joints {
            let (a, anchor_a, b, anchor_b) = match *joint {
                ResidentJoint::Ball {
                    body_a,
                    body_b,
                    anchor_a,
                    anchor_b,
                    ..
                } => (body_a, anchor_a, body_b, anchor_b),
                ResidentJoint::Revolute { .. } => unreachable!("the chain is all ball joints"),
            };
            let (index_a, index_b) = (a as usize, b as usize);
            let world_a = snapshot[index_a].position + snapshot[index_a].orientation * anchor_a;
            let world_b = snapshot[index_b].position + snapshot[index_b].orientation * anchor_b;
            worst = worst.max((world_a - world_b).length());
        }
        worst
    };

    for _ in 0..120 {
        undamped.step().expect("step");
        damped.step().expect("step");
    }
    // The point rows are hard constraints in both worlds; damping the free
    // rotation cannot soften them, so the anchors stay as tight as they were.
    let damped_gap = separation(&mut damped);
    let undamped_gap = separation(&mut undamped);
    assert!(
        damped_gap <= undamped_gap.max(0.02),
        "damping pulled the chain apart: damped {damped_gap}, undamped {undamped_gap}"
    );
}

#[test]
fn a_damped_revolute_hinge_slows_its_own_hinge() {
    let Some(_ctx) = context() else { return };
    let mut undamped = axial_pair(Axial::Revolute, 0.0);
    let mut damped = axial_pair(Axial::Revolute, 6.0);
    for _ in 0..60 {
        undamped.step().expect("step");
        damped.step().expect("step");
    }
    let (free, slowed) = (axial_spin(&mut undamped), axial_spin(&mut damped));
    assert!(
        (free - 4.0).abs() < 1.0e-2,
        "the undamped hinge should still be turning at its initial 4 rad/s, got {free}"
    );
    assert!(
        slowed < free * 0.5,
        "damping must slow the hinge: undamped {free}, damped {slowed}"
    );
    assert!(slowed >= 0.0, "the hinge overshot to {slowed}");
}
