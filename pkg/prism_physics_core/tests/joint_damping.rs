//! Passive scalar joint damping: implicit semantics, per-joint family
//! diagnostics with an atomic batch for real row failures, and composition
//! with drives, sleeping, substepping and snapshots.

use glam::Vec3;
use prism_physics_core::joint::{
    BoundedPd, DistanceJoint, JointAnchor, JointDamping, JointDampingFailure, JointDesc, JointHandle,
    JointKind, PrismaticJoint, RevoluteJoint, SphericalJoint,
};
use prism_physics_core::snapshot::hash::hash_world;
use prism_physics_core::snapshot::world::FullStateSnapshot;
use prism_physics_core::solver::{Solver, XpbdSolver};
use prism_physics_core::state::body::{BodyDesc, MassProperties};
use prism_physics_core::state::handle::BodyHandle;
use prism_physics_core::{PhysicsWorld, WorldConfig};

fn world() -> PhysicsWorld {
    let mut config = WorldConfig::with_gravity(Vec3::ZERO);
    config.sleep.enabled = false;
    PhysicsWorld::new(config)
}

fn solver() -> XpbdSolver {
    XpbdSolver::new()
}

fn damping(coefficient: f64) -> JointDamping {
    JointDamping::new(coefficient).unwrap()
}

/// Backward-Euler decay for one row: `qd / (1 + h * coefficient * W)`.
fn damped(speed: f64, h: f64, coefficient: f64, inverse_mass: f64) -> f64 {
    speed / (1.0 + h * coefficient * inverse_mass)
}

/// Angular velocity reported after prediction and finite-difference recovery.
///
/// Orientation is integrated to first order and recovery is the small-angle
/// `2 * vec(q_delta) / h`, so a pure spin at `speed` is reported as
/// `speed / sqrt(1 + (speed * h / 2)^2)`. Linear coordinates have no such bias.
fn implied(speed: f64, h: f64) -> f64 {
    speed / (1.0 + (speed * h * 0.5).powi(2)).sqrt()
}

fn near(actual: f32, expected: f32, tolerance: f32) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} != {expected} (tolerance {tolerance})"
    );
}

fn near_vec(actual: Vec3, expected: Vec3, tolerance: f32) {
    assert!(
        (actual - expected).length() <= tolerance,
        "{actual:?} != {expected:?} (tolerance {tolerance})"
    );
}

fn angular_speed(world: &PhysicsWorld, body: BodyHandle) -> f32 {
    world.bodies.angular_velocity(body).unwrap().length()
}

fn linear_velocity(world: &PhysicsWorld, body: BodyHandle) -> Vec3 {
    world.bodies.linear_velocity(body).unwrap()
}

/// A static hinge pin plus one dynamic body spinning about Z.
fn hinge(coefficient: f64, inv_inertia_z: f32) -> (PhysicsWorld, BodyHandle, JointHandle) {
    let mut world = world();
    let anchor = world.spawn(BodyDesc::static_at(Vec3::ZERO));
    let body = world.spawn(
        BodyDesc::dynamic_at(Vec3::ZERO)
            .with_mass_properties(MassProperties {
                inv_mass: 1.0,
                inv_inertia: Vec3::new(1.0, 1.0, inv_inertia_z),
            })
            .with_angular_velocity(Vec3::Z * 2.0),
    );
    let joint = world.spawn_joint(
        JointDesc::new(
            JointAnchor::at_center(anchor),
            JointAnchor::at_center(body),
            JointKind::Revolute(RevoluteJoint::new(Vec3::Z)),
        )
        .with_joint_damping(damping(coefficient)),
    );
    (world, body, joint)
}

#[test]
fn revolute_decay_follows_analytic_backward_euler() {
    let h = 0.05_f32;
    let coefficient = 3.0_f64;
    let inv_inertia_z = 1.0_f32;
    let (mut world, body, joint) = hinge(coefficient, inv_inertia_z);
    let mut solver = solver();
    // Each step starts from the previous *recovered* spin, so the pipeline
    // model chains the implicit decay and the finite-difference recovery.
    let mut expected = 2.0_f64;
    for step in 0..8 {
        solver.step(&mut world, h, 1);
        expected = implied(
            damped(
                expected,
                f64::from(h),
                coefficient,
                f64::from(inv_inertia_z),
            ),
            f64::from(h),
        );
        near(angular_speed(&world, body), expected as f32, 3.0e-4);
        assert!(
            world
                .joints
                .get(joint)
                .unwrap()
                .joint_damping_failure
                .is_none(),
            "step {step} rejected"
        );
    }
    // The decay must converge to a full stop, never oscillate or diverge.
    for _ in 0..200 {
        solver.step(&mut world, h, 1);
    }
    assert!(angular_speed(&world, body) < 1.0e-6);
}

#[test]
fn damping_acceleration_depends_on_endpoint_inertia() {
    let h = 0.05_f32;
    let coefficient = 4.0_f64;
    // Same authored coefficient and initial speed: the high-inertia body must
    // decay slower because the implicit solve divides by the generalized mass.
    let (mut light_world, light, _) = hinge(coefficient, 1.0);
    let (mut heavy_world, heavy, _) = hinge(coefficient, 0.25);
    let mut solver = solver();
    for _ in 0..4 {
        solver.step(&mut light_world, h, 1);
        solver.step(&mut heavy_world, h, 1);
    }
    let mut light_expected = 2.0_f64;
    let mut heavy_expected = 2.0_f64;
    for _ in 0..4 {
        light_expected = implied(
            damped(light_expected, f64::from(h), coefficient, 1.0),
            f64::from(h),
        );
        heavy_expected = implied(
            damped(heavy_expected, f64::from(h), coefficient, 0.25),
            f64::from(h),
        );
    }
    near(angular_speed(&light_world, light), light_expected as f32, 3.0e-4);
    near(angular_speed(&heavy_world, heavy), heavy_expected as f32, 3.0e-4);
    assert!(
        angular_speed(&heavy_world, heavy) > angular_speed(&light_world, light),
        "a heavier body must decay slower for the same coefficient"
    );
}

#[test]
fn prismatic_decay_uses_the_translational_inverse_mass() {
    let h = 0.1_f32;
    let coefficient = 2.0_f64;
    let inv_mass = 0.25_f32;
    let mut world = world();
    let anchor = world.spawn(BodyDesc::static_at(Vec3::ZERO));
    let body = world.spawn(
        BodyDesc::dynamic_at(Vec3::ZERO)
            .with_mass_properties(MassProperties {
                inv_mass,
                inv_inertia: Vec3::ONE,
            })
            .with_linear_velocity(Vec3::X * 4.0),
    );
    let joint = world.spawn_joint(
        JointDesc::new(
            JointAnchor::at_center(anchor),
            JointAnchor::at_center(body),
            JointKind::Prismatic(PrismaticJoint::new(Vec3::X)),
        )
        .with_joint_damping(damping(coefficient)),
    );
    let mut solver = solver();
    let mut expected = 4.0_f64;
    for _ in 0..5 {
        solver.step(&mut world, h, 1);
        expected = damped(expected, f64::from(h), coefficient, f64::from(inv_mass));
        near_vec(
            linear_velocity(&world, body),
            Vec3::X * expected as f32,
            2.0e-5,
        );
        assert!(world
            .joints
            .get(joint)
            .unwrap()
            .joint_damping_failure
            .is_none());
    }
}

#[test]
fn rows_sharing_a_body_are_solved_as_one_implicit_system() {
    // Two independent damping elements on the same scalar coordinate are two
    // coupled backward-Euler rows; the coupled solution adds their
    // coefficients instead of applying two independent decays.
    let mut world = world();
    let anchor = world.spawn(BodyDesc::static_at(Vec3::ZERO));
    let body = world.spawn(
        BodyDesc::dynamic_at(Vec3::ZERO)
            .with_mass_properties(MassProperties {
                inv_mass: 1.0,
                inv_inertia: Vec3::ONE,
            })
            .with_angular_velocity(Vec3::Z * 2.0),
    );
    for _ in 0..2 {
        world.spawn_joint(
            JointDesc::new(
                JointAnchor::at_center(anchor),
                JointAnchor::at_center(body),
                JointKind::Revolute(RevoluteJoint::new(Vec3::Z)),
            )
            .with_joint_damping(damping(2.0)),
        );
    }
    let h = 0.1_f32;
    solver().step(&mut world, h, 1);
    let expected = implied(damped(2.0, f64::from(h), 4.0, 1.0), f64::from(h));
    near(angular_speed(&world, body), expected as f32, 2.0e-5);
}

#[test]
fn unsupported_family_is_diagnosed_without_rejecting_other_rows() {
    // A family that has no scalar coordinate (`Spherical`, `Fixed`) cannot
    // carry this policy at all. That is a fact about one joint's authoring, so
    // it must not strip damping from every other joint in the world: the
    // spherical joint reports `UnsupportedFamily` on itself once, and both
    // revolutes still decay at their predicted per-frame ratios in the same
    // step.
    let h = 0.05_f32;
    let coefficient = 5.0_f64;
    let mut world = world();
    let anchor = world.spawn(BodyDesc::static_at(Vec3::ZERO));
    let mut spinning = Vec::new();
    let mut revolute_joints = Vec::new();
    for axis in [Vec3::Z, Vec3::X] {
        let body = world.spawn(
            BodyDesc::dynamic_at(Vec3::ZERO)
                .with_mass_properties(MassProperties {
                    inv_mass: 1.0,
                    inv_inertia: Vec3::ONE,
                })
                .with_angular_velocity(axis * 2.0),
        );
        let joint = world.spawn_joint(
            JointDesc::new(
                JointAnchor::at_center(anchor),
                JointAnchor::at_center(body),
                JointKind::Revolute(RevoluteJoint::new(axis)),
            )
            .with_joint_damping(damping(coefficient)),
        );
        spinning.push(body);
        revolute_joints.push(joint);
    }
    let unreachable = world.spawn(
        BodyDesc::dynamic_at(Vec3::ZERO)
            .with_mass_properties(MassProperties {
                inv_mass: 1.0,
                inv_inertia: Vec3::ONE,
            })
            .with_angular_velocity(Vec3::Z * 2.0),
    );
    let spherical = world.spawn_joint(
        JointDesc::new(
            JointAnchor::at_center(anchor),
            JointAnchor::at_center(unreachable),
            JointKind::Spherical(SphericalJoint::default()),
        )
        .with_joint_damping(damping(coefficient)),
    );
    // Reference: the same spin with no joint at all. The skipped joint must
    // leave its body bit-identical to this one.
    let free = world.spawn(
        BodyDesc::dynamic_at(Vec3::ZERO)
            .with_mass_properties(MassProperties {
                inv_mass: 1.0,
                inv_inertia: Vec3::ONE,
            })
            .with_angular_velocity(Vec3::Z * 2.0),
    );

    let mut solver = solver();
    let mut expected = [2.0_f64; 2];
    let mut step_once = |world: &mut PhysicsWorld, expected: &mut [f64; 2]| {
        solver.step(world, h, 1);
        for (index, body) in spinning.iter().enumerate() {
            expected[index] = implied(
                damped(expected[index], f64::from(h), coefficient, 1.0),
                f64::from(h),
            );
            near(angular_speed(world, *body), expected[index] as f32, 3.0e-4);
        }
        // Exactly one diagnostic value per joint: never the batch rejection
        // and never a per-substep accumulation.
        assert_eq!(
            world.joints.get(spherical).unwrap().joint_damping_failure,
            Some(JointDampingFailure::UnsupportedFamily)
        );
        for joint in revolute_joints.iter() {
            assert_eq!(
                world.joints.get(*joint).unwrap().joint_damping_failure,
                None,
                "the unsupported joint must not reject a supported row"
            );
        }
    };
    for _ in 0..5 {
        step_once(&mut world, &mut expected);
    }
    // Substepping must not multiply the diagnostic either: four substeps of a
    // step still leave one `UnsupportedFamily` on that joint.
    solver.step(&mut world, h, 4);
    for value in expected.iter_mut() {
        for _ in 0..4 {
            *value = implied(
                damped(*value, f64::from(h) / 4.0, coefficient, 1.0),
                f64::from(h) / 4.0,
            );
        }
    }
    for (index, body) in spinning.iter().enumerate() {
        near(
            angular_speed(&world, *body),
            expected[index] as f32,
            1.0e-3,
        );
    }
    assert_eq!(
        world.joints.get(spherical).unwrap().joint_damping_failure,
        Some(JointDampingFailure::UnsupportedFamily)
    );
    // The unsupported joint itself is still undamped: it has no row at all, so
    // its body follows the free spin exactly, recovery bias included.
    assert_eq!(
        world.bodies.angular_velocity(unreachable),
        world.bodies.angular_velocity(free)
    );
}

#[test]
fn stale_and_aliased_endpoints_are_reported_atomically() {
    let mut stale = world();
    let anchor = stale.spawn(BodyDesc::static_at(Vec3::ZERO));
    let body = stale.spawn(
        BodyDesc::dynamic_at(Vec3::ZERO)
            .with_angular_velocity(Vec3::Z * 2.0)
            .with_mass_properties(MassProperties {
                inv_mass: 1.0,
                inv_inertia: Vec3::ONE,
            }),
    );
    let joint = stale.spawn_joint(
        JointDesc::new(
            JointAnchor::at_center(anchor),
            JointAnchor::at_center(body),
            JointKind::Revolute(RevoluteJoint::new(Vec3::Z)),
        )
        .with_joint_damping(damping(1.0)),
    );
    assert!(stale.remove_body(body));
    solver().step(&mut stale, 0.05, 1);
    assert_eq!(
        stale.joints.get(joint).unwrap().joint_damping_failure,
        Some(JointDampingFailure::InvalidEndpoints)
    );

    // An aliased endpoint (the same body on both sides) is rejected the same
    // way instead of indexing the same slot twice.
    let mut aliased_world = world();
    let body = aliased_world.spawn(BodyDesc::dynamic_at(Vec3::ZERO));
    let aliased = aliased_world.spawn_joint(
        JointDesc::new(
            JointAnchor::at_center(body),
            JointAnchor::at_center(body),
            JointKind::Revolute(RevoluteJoint::new(Vec3::Z)),
        )
        .with_joint_damping(damping(1.0)),
    );
    solver().step(&mut aliased_world, 0.05, 1);
    assert_eq!(
        aliased_world.joints.get(aliased).unwrap().joint_damping_failure,
        Some(JointDampingFailure::InvalidEndpoints)
    );
}

#[test]
fn coefficient_times_step_of_one_million_stays_finite_and_stable() {
    let h = 1.0e-3_f32;
    let coefficient = 1.0e6 / f64::from(h);
    let (mut world, body, joint) = hinge(coefficient, 1.0);
    let mut solver = solver();
    for _ in 0..4 {
        solver.step(&mut world, h, 1);
        assert!(world.bodies.angular_velocity(body).unwrap().is_finite());
        assert!(
            world
                .joints
                .get(joint)
                .unwrap()
                .joint_damping_failure
                .is_none(),
            "finite coupled system must not be rejected"
        );
    }
    let speed = angular_speed(&world, body);
    assert!(speed.is_finite() && speed < 1.0e-3, "speed {speed}");
}

#[test]
fn huge_authored_coefficient_never_diverges() {
    // A readable f64 coefficient far beyond any physical value must converge
    // to a stop (or fail closed), never produce NaN or a reversed spin.
    let h = 1.0e-3_f32;
    let (mut world, body, joint) = hinge(1.0e300, 1.0);
    solver().step(&mut world, h, 1);
    let speed = world.bodies.angular_velocity(body).unwrap();
    assert!(speed.is_finite(), "{speed:?}");
    let failure = world.joints.get(joint).unwrap().joint_damping_failure;
    match failure {
        None => assert!(angular_speed(&world, body) < 1.0e-3),
        Some(JointDampingFailure::SingularSystem | JointDampingFailure::NonFiniteImpulse) => {
            near(
                angular_speed(&world, body),
                implied(2.0, f64::from(h)) as f32,
                2.0e-5,
            );
        }
        Some(other) => panic!("unexpected failure {other:?}"),
    }
}

#[test]
fn substep_consistency_is_close_but_not_identical() {
    let dt = 0.1_f32;
    let (mut one, one_body, _) = hinge(2.0, 1.0);
    let (mut two, two_body, _) = hinge(2.0, 1.0);
    let mut solver = solver();
    solver.step(&mut one, dt, 1);
    solver.step(&mut two, dt, 2);
    let h = f64::from(dt);
    let one_step = implied(damped(2.0, h, 2.0, 1.0), h);
    let mut speed = 2.0;
    for _ in 0..2 {
        speed = implied(damped(speed, h * 0.5, 2.0, 1.0), h * 0.5);
    }
    let two_steps = speed;
    near(angular_speed(&one, one_body), one_step as f32, 3.0e-4);
    near(angular_speed(&two, two_body), two_steps as f32, 3.0e-4);
    let difference = (two_steps - one_step).abs();
    assert!(difference > 1.0e-4, "backward Euler must be substep sensitive");
    assert!(difference < 5.0e-2, "difference {difference}");
}

#[test]
fn zero_coefficient_is_a_valid_no_op() {
    let (mut world, body, joint) = hinge(0.0, 1.0);
    let h = 0.05_f32;
    solver().step(&mut world, h, 1);
    near(
        angular_speed(&world, body),
        implied(2.0, f64::from(h)) as f32,
        2.0e-5,
    );
    assert_eq!(world.joints.get(joint).unwrap().joint_damping_failure, None);
}

#[test]
fn composes_with_an_explicit_velocity_drive() {
    let mut world = world();
    let anchor = world.spawn(BodyDesc::static_at(Vec3::ZERO));
    let body = world.spawn(
        BodyDesc::dynamic_at(Vec3::ZERO)
            .with_mass_properties(MassProperties {
                inv_mass: 1.0,
                inv_inertia: Vec3::ONE,
            })
            .with_angular_velocity(Vec3::Z * 2.0),
    );
    // A pure velocity servo with no position gain and no cap: it removes
    // `h * speed` before damping sees the same coordinate.
    let drive = BoundedPd::new(0.0, 0.0, 0.0, 1.0, 1.0e6).unwrap();
    let joint = world.spawn_joint(
        JointDesc::new(
            JointAnchor::at_center(anchor),
            JointAnchor::at_center(body),
            JointKind::Revolute(RevoluteJoint::new(Vec3::Z)),
        )
        .with_bounded_pd(drive)
        .with_joint_damping(damping(4.0)),
    );
    let h = 0.05_f32;
    solver().step(&mut world, h, 1);
    let after_drive = 2.0_f64 * (1.0 - f64::from(h));
    let expected = damped(after_drive, f64::from(h), 4.0, 1.0);
    near(
        angular_speed(&world, body),
        implied(expected, f64::from(h)) as f32,
        2.0e-5,
    );
    assert_eq!(world.joints.get(joint).unwrap().joint_damping_failure, None);
}

#[test]
fn sleeping_pair_is_never_woken_by_damping() {
    let mut world = world();
    world.config.sleep.enabled = true;
    world.config.sleep.time_to_sleep = 0.2;
    let a = world.spawn(BodyDesc::dynamic_at(Vec3::ZERO));
    let b = world.spawn(BodyDesc::dynamic_at(Vec3::new(0.5, 0.0, 0.0)));
    let joint = world.spawn_joint(
        JointDesc::new(
            JointAnchor::at_center(a),
            JointAnchor::at_center(b),
            JointKind::Revolute(RevoluteJoint::new(Vec3::Z)),
        )
        .with_joint_damping(damping(50.0)),
    );
    let mut solver = solver();
    for _ in 0..6 {
        solver.step(&mut world, 0.05, 1);
    }
    assert!(world.bodies.is_sleeping(a).unwrap());
    assert!(world.bodies.is_sleeping(b).unwrap());
    let timers = [
        world.bodies.sleep_timer(a).unwrap(),
        world.bodies.sleep_timer(b).unwrap(),
    ];
    for _ in 0..5 {
        solver.step(&mut world, 0.05, 1);
    }
    assert!(world.bodies.is_sleeping(a).unwrap());
    assert!(world.bodies.is_sleeping(b).unwrap());
    assert_eq!(
        [
            world.bodies.sleep_timer(a).unwrap(),
            world.bodies.sleep_timer(b).unwrap()
        ],
        timers,
        "damping must not reset sleep timers"
    );
    assert_eq!(
        world.joints.get(joint).unwrap().joint_damping_failure,
        None
    );
    assert_eq!(world.bodies.angular_velocity(a), Some(Vec3::ZERO));
    assert_eq!(world.bodies.linear_velocity(b), Some(Vec3::ZERO));
}

#[test]
fn snapshot_round_trip_preserves_policy_and_failure_state() {
    let mut world = world();
    let anchor = world.spawn(BodyDesc::static_at(Vec3::ZERO));
    let body = world.spawn(
        BodyDesc::dynamic_at(Vec3::ZERO)
            .with_mass_properties(MassProperties {
                inv_mass: 1.0,
                inv_inertia: Vec3::ONE,
            })
            .with_angular_velocity(Vec3::Z * 2.0),
    );
    let good = world.spawn_joint(
        JointDesc::new(
            JointAnchor::at_center(anchor),
            JointAnchor::at_center(body),
            JointKind::Revolute(RevoluteJoint::new(Vec3::Z)),
        )
        .with_joint_damping(damping(3.0)),
    );
    let bad = world.spawn_joint(
        JointDesc::new(
            JointAnchor::at_center(anchor),
            JointAnchor::at_center(body),
            JointKind::Spherical(SphericalJoint::default()),
        )
        .with_joint_damping(damping(3.0)),
    );
    let mut solver = solver();
    solver.step(&mut world, 0.05, 1);
    assert_eq!(
        world.joints.get(bad).unwrap().joint_damping_failure,
        Some(JointDampingFailure::UnsupportedFamily)
    );
    // The supported row kept damping in the same step, so it carries no
    // diagnostic; only the family that cannot use the policy reports one.
    assert_eq!(world.joints.get(good).unwrap().joint_damping_failure, None);
    let snapshot = FullStateSnapshot::capture(7, &world);
    let mut restored = snapshot.fork_world();
    assert_eq!(restored.joints.get(good), world.joints.get(good));
    assert_eq!(restored.joints.get(bad), world.joints.get(bad));
    assert_eq!(
        hash_world(&world).unwrap(),
        hash_world(&restored).unwrap()
    );
    for _ in 0..3 {
        solver.step(&mut world, 0.05, 1);
        solver.step(&mut restored, 0.05, 1);
    }
    assert_eq!(
        hash_world(&world).unwrap(),
        hash_world(&restored).unwrap(),
        "restored damping state must replay identically"
    );
}

#[test]
fn damping_state_is_deterministic_across_repeated_runs() {
    let run = || {
        let mut world = world();
        let anchor = world.spawn(BodyDesc::static_at(Vec3::ZERO));
        let body = world.spawn(
            BodyDesc::dynamic_at(Vec3::new(0.25, -0.5, 0.0))
                .with_mass_properties(MassProperties {
                    inv_mass: 0.5,
                    inv_inertia: Vec3::new(2.0, 3.0, 4.0),
                })
                .with_angular_velocity(Vec3::new(1.0, 2.0, 3.0))
                .with_linear_velocity(Vec3::new(-1.0, 0.5, 2.0)),
        );
        let mut joints = Vec::new();
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            joints.push(world.spawn_joint(
                JointDesc::new(
                    JointAnchor::at_center(anchor),
                    JointAnchor::at_center(body),
                    JointKind::Revolute(RevoluteJoint::new(axis)),
                )
                .with_joint_damping(damping(1.5)),
            ));
        }
        let mut solver = solver();
        for _ in 0..5 {
            solver.step(&mut world, 0.02, 2);
        }
        hash_world(&world).unwrap()
    };
    assert_eq!(run(), run());
}

#[cfg(feature = "serialize")]
#[test]
fn damping_wire_forms_are_validated_on_decode() {
    use serde::de::value::{EnumAccessDeserializer, F64Deserializer, Error as ValueError};
    use serde::de::{Deserialize, IntoDeserializer};

    fn assert_serializable<T: serde::Serialize + serde::de::DeserializeOwned>() {}
    assert_serializable::<JointDamping>();
    assert_serializable::<JointDampingFailure>();
    assert_serializable::<JointDesc>();

    let valid: F64Deserializer<ValueError> = 2.0_f64.into_deserializer();
    assert_eq!(
        JointDamping::deserialize(valid).unwrap().coefficient(),
        2.0
    );
    let negative: F64Deserializer<ValueError> = (-0.5_f64).into_deserializer();
    assert!(JointDamping::deserialize(negative).is_err());
    let infinite: F64Deserializer<ValueError> = f64::INFINITY.into_deserializer();
    assert!(JointDamping::deserialize(infinite).is_err());

    let variant: serde::de::value::U32Deserializer<ValueError> = 3u32.into_deserializer();
    let failure = JointDampingFailure::deserialize(EnumAccessDeserializer::new(variant)).unwrap();
    assert_eq!(failure, JointDampingFailure::BatchRejected);
}

#[test]
fn disabled_joint_does_not_participate_in_the_batch() {
    let mut world = world();
    let anchor = world.spawn(BodyDesc::static_at(Vec3::ZERO));
    let body = world.spawn(
        BodyDesc::dynamic_at(Vec3::ZERO)
            .with_mass_properties(MassProperties {
                inv_mass: 1.0,
                inv_inertia: Vec3::ONE,
            })
            .with_angular_velocity(Vec3::Z * 2.0),
    );
    let joint = world.spawn_joint(
        JointDesc::new(
            JointAnchor::at_center(anchor),
            JointAnchor::at_center(body),
            JointKind::Revolute(RevoluteJoint::new(Vec3::Z)),
        )
        .with_joint_damping(damping(5.0))
        .with_enabled(false),
    );
    let h = 0.05_f32;
    solver().step(&mut world, h, 1);
    near(
        angular_speed(&world, body),
        implied(2.0, f64::from(h)) as f32,
        2.0e-5,
    );
    assert_eq!(world.joints.get(joint).unwrap().joint_damping_failure, None);
}

#[test]
fn distance_family_reports_unsupported_without_aliasing_the_batch() {
    // Distance joints keep the authored geometry valid but are not scalar
    // damping coordinates; they must reject the batch explicitly.
    let mut world = world();
    let a = world.spawn(BodyDesc::dynamic_at(Vec3::ZERO));
    let b = world.spawn(BodyDesc::dynamic_at(Vec3::X));
    let joint = world.spawn_joint(
        JointDesc::new(
            JointAnchor::at_center(a),
            JointAnchor::at_center(b),
            JointKind::Distance(DistanceJoint::rigid(1.0)),
        )
        .with_joint_damping(damping(1.0)),
    );
    solver().step(&mut world, 0.05, 1);
    assert_eq!(
        world.joints.get(joint).unwrap().joint_damping_failure,
        Some(JointDampingFailure::UnsupportedFamily)
    );
}
