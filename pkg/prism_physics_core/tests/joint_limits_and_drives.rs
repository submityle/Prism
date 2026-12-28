//! Spherical cone/twist limits, fixed per-axis pose limits, and the bounded
//! three-axis and pose drives that the maximal solver now honours.
//!
//! Every test pins one invariant: a limit is a hard one-sided projection that
//! never adds outward motion, a zero-width box reproduces the rigid weld, and a
//! bounded drive cannot fight its own hard stop.

use glam::{Quat, Vec3};
use prism_physics_core::joint::{
    AxisBox, AxisPd, BoundedPd, ConeTwistLimits, FixedLimits, JointAnchor, JointDamping, JointDesc,
    JointKind, JointLimit, RevoluteJoint, SphericalLimit,
};
use prism_physics_core::solver::{Solver, XpbdSolver};
use prism_physics_core::state::body::{BodyDesc, MassProperties};
use prism_physics_core::state::handle::BodyHandle;
use prism_physics_core::{PhysicsWorld, WorldConfig};

const DT: f32 = 1.0 / 60.0;
const SUBSTEPS: u32 = 4;

fn world() -> PhysicsWorld {
    let mut config = WorldConfig::with_gravity(Vec3::ZERO);
    config.sleep.enabled = false;
    PhysicsWorld::new(config)
}

fn world_with_gravity(gravity: Vec3) -> PhysicsWorld {
    let mut world = PhysicsWorld::with_gravity(gravity);
    world.config.sleep.enabled = false;
    world
}

fn solver() -> XpbdSolver {
    XpbdSolver::new()
}

fn anchor(body: BodyHandle) -> JointAnchor {
    JointAnchor::new(body, Vec3::ZERO, Quat::IDENTITY)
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

fn relative(world: &PhysicsWorld, a: BodyHandle, b: BodyHandle) -> Quat {
    let orientation_a = world.bodies.orientation(a).unwrap();
    let orientation_b = world.bodies.orientation(b).unwrap();
    orientation_a.inverse() * orientation_b
}

/// Swing magnitude of a relative rotation about the anchor's `X` twist axis.
///
/// This mirrors `SwingTwistJoint::measure`: the swing angle is the angle
/// between the two twist axes, independent of how the joint splits the rest.
fn swing_angle(relative: Quat) -> f32 {
    (relative * Vec3::X).dot(Vec3::X).clamp(-1.0, 1.0).acos()
}

/// Signed twist about the anchor's `X` axis, measured between the `Y`
/// references projected perpendicular to the axis.
fn twist_angle(relative: Quat) -> f32 {
    let axis = Vec3::X;
    let reference_a = Vec3::Y - axis * Vec3::Y.dot(axis);
    let reference_b = relative * Vec3::Y;
    let reference_b = reference_b - axis * reference_b.dot(axis);
    reference_a.cross(reference_b).dot(axis).atan2(reference_a.dot(reference_b))
}

fn rotation_vector(rotation: Quat) -> Vec3 {
    let rotation = if rotation.w < 0.0 {
        -rotation
    } else {
        rotation
    };
    let sin_half = rotation.xyz().length();
    if sin_half > 1.0e-6 {
        rotation.xyz() * (2.0 * sin_half.atan2(rotation.w) / sin_half)
    } else {
        rotation.xyz() * 2.0
    }
}

fn spherical_with_cone(world: &mut PhysicsWorld, a: BodyHandle, b: BodyHandle, cone: f32) {
    let limits = ConeTwistLimits::new(cone, cone, -0.3, 0.3).unwrap();
    let desc = JointDesc::spherical(anchor(a), anchor(b))
        .with_limits(JointLimit::Spherical(SphericalLimit::ConeTwist(limits)))
        .unwrap();
    world.spawn_joint(desc);
}

/// A body that starts outside a cone must settle exactly on the cone and stop
/// there: the projection is one-sided and its recovered velocity vanishes once
/// the pose no longer changes.
#[test]
fn spherical_cone_limit_settles_on_the_boundary_without_oscillation() {
    let mut world = world();
    let a = world.spawn(BodyDesc::static_at(Vec3::ZERO));
    let b = world.spawn(BodyDesc::dynamic_at(Vec3::ZERO));
    world
        .bodies
        .set_orientation(b, Quat::from_rotation_z(1.2));
    spherical_with_cone(&mut world, a, b, 0.4);

    let mut solver = solver();
    let mut worst = 0.0f32;
    for frame in 0..120 {
        solver.step(&mut world, DT, SUBSTEPS);
        let relative = relative(&world, a, b);
        let swing = swing_angle(relative);
        assert!(swing.is_finite());
        assert!(swing <= 0.4 + 1.0e-2, "frame {frame}: swing {swing}");
        worst = worst.max(swing);
    }
    near(worst, 0.4, 2.0e-2);
    let speed = world.bodies.angular_velocity(b).unwrap().length();
    assert!(speed < 1.0e-2, "residual angular speed {speed}");
    near(swing_angle(relative(&world, a, b)), 0.4, 2.0e-2);
}

/// A large authored cone must stay stable: the projection resolves the whole
/// violation instead of only the small-angle part.
#[test]
fn spherical_cone_limit_is_stable_at_a_large_angle() {
    let mut world = world();
    let a = world.spawn(BodyDesc::static_at(Vec3::ZERO));
    let b = world.spawn(BodyDesc::dynamic_at(Vec3::ZERO));
    world
        .bodies
        .set_orientation(b, Quat::from_rotation_z(3.0));
    spherical_with_cone(&mut world, a, b, 2.6);

    let mut solver = solver();
    for _ in 0..120 {
        solver.step(&mut world, DT, SUBSTEPS);
        assert!(swing_angle(relative(&world, a, b)).is_finite());
    }
    let swing = swing_angle(relative(&world, a, b));
    assert!(swing <= 2.6 + 1.0e-2, "swing {swing}");
    assert!(world.bodies.position(b).unwrap().is_finite());
}

#[test]
fn spherical_twist_limit_clamps_both_directions() {
    for initial in [1.0f32, -1.0] {
        let mut world = world();
        let a = world.spawn(BodyDesc::static_at(Vec3::ZERO));
        let b = world.spawn(BodyDesc::dynamic_at(Vec3::ZERO));
        world
            .bodies
            .set_orientation(b, Quat::from_rotation_x(initial));
        spherical_with_cone(&mut world, a, b, 1.2);

        let mut solver = solver();
        for _ in 0..120 {
            solver.step(&mut world, DT, SUBSTEPS);
        }
        let twist = twist_angle(relative(&world, a, b));
        assert!(twist.is_finite());
        assert!(twist.abs() <= 0.3 + 1.0e-2, "initial {initial}: twist {twist}");
        assert!(
            twist.signum() == initial.signum(),
            "initial {initial}: twist {twist} reversed"
        );
    }
}

/// The componentwise chart is the reduced limit's own chart, so the admissible
/// set is preserved exactly across a handoff.
#[test]
fn spherical_component_limit_clamps_the_reduced_chart() {
    let mut world = world();
    let a = world.spawn(BodyDesc::static_at(Vec3::ZERO));
    let b = world.spawn(BodyDesc::dynamic_at(Vec3::ZERO));
    world
        .bodies
        .set_orientation(b, Quat::from_rotation_x(0.6));
    let bounds = AxisBox::new(Vec3::splat(-0.2), Vec3::splat(0.2)).unwrap();
    let desc = JointDesc::spherical(anchor(a), anchor(b))
        .with_limits(JointLimit::Spherical(SphericalLimit::Components(bounds)))
        .unwrap();
    world.spawn_joint(desc);

    let mut solver = solver();
    for _ in 0..120 {
        solver.step(&mut world, DT, SUBSTEPS);
    }
    let chart = rotation_vector(relative(&world, a, b));
    near(chart.x, 0.2, 1.0e-2);
    near(chart.y, 0.0, 1.0e-3);
    near(chart.z, 0.0, 1.0e-3);
}

/// A fixed joint with a zero-width pose box must behave like the weld it
/// replaces: gravity cannot move the child and the pose does not drift.
#[test]
fn fixed_zero_width_limits_lock_the_pose_without_drift() {
    let mut world = world_with_gravity(Vec3::new(0.0, -9.81, 0.0));
    let a = world.spawn(BodyDesc::static_at(Vec3::ZERO));
    let b = world.spawn(BodyDesc::dynamic_at(Vec3::ZERO));
    let locked = FixedLimits::new(AxisBox::locked(), AxisBox::locked());
    let desc = JointDesc::fixed(anchor(a), anchor(b))
        .with_limits(JointLimit::Fixed(locked))
        .unwrap();
    world.spawn_joint(desc);

    let mut solver = solver();
    for _ in 0..600 {
        solver.step(&mut world, DT, SUBSTEPS);
    }
    near_vec(world.bodies.position(b).unwrap(), Vec3::ZERO, 1.0e-3);
    let orientation = world.bodies.orientation(b).unwrap();
    assert!(
        (rotation_vector(orientation)).length() <= 1.0e-3,
        "orientation drifts: {orientation:?}"
    );
}

/// Bounds are one-sided: a crossing is stopped on the boundary without a
/// bounce, an offset inside the box is untouched, and a depenetration snap
/// never leaves the body outside the admissible set.
#[test]
fn fixed_limit_boxes_project_only_the_excess() {
    fn limited(offset: Vec3, velocity: Vec3) -> (PhysicsWorld, BodyHandle, BodyHandle) {
        let mut world = world();
        let a = world.spawn(BodyDesc::static_at(Vec3::ZERO));
        let b = world.spawn(BodyDesc::dynamic_at(Vec3::ZERO).with_linear_velocity(velocity));
        // Free only along `Y`, locked everywhere else.
        let translation = AxisBox::new(Vec3::new(0.0, -0.2, 0.0), Vec3::new(0.0, 0.2, 0.0)).unwrap();
        let limits = FixedLimits::new(translation, AxisBox::locked());
        let desc = JointDesc::fixed(anchor(a), anchor(b))
            .with_limits(JointLimit::Fixed(limits))
            .unwrap();
        world.spawn_joint(desc);
        world.bodies.set_position(b, offset);
        (world, a, b)
    }

    // Crossing the upper bound at speed: stopped on it, no bounce back.
    let (mut world, _, b) = limited(Vec3::new(0.0, 0.19, 0.0), Vec3::new(0.0, 5.0, 0.0));
    let mut solver = solver();
    for _ in 0..240 {
        solver.step(&mut world, DT, SUBSTEPS);
    }
    let position = world.bodies.position(b).unwrap();
    near(position.x, 0.0, 1.0e-3);
    near(position.z, 0.0, 1.0e-3);
    near(position.y, 0.2, 1.0e-2);
    assert!(
        world.bodies.linear_velocity(b).unwrap().length() < 1.0e-2,
        "the stop bounced: {:?}",
        world.bodies.linear_velocity(b).unwrap()
    );
    // Rotation stays locked because the box has zero width.
    assert!(rotation_vector(world.bodies.orientation(b).unwrap()).length() <= 1.0e-2);

    // Strictly inside and at rest: the projection is a no-op.
    let (mut world, _, b) = limited(Vec3::new(0.0, 0.1, 0.0), Vec3::ZERO);
    let before = world.bodies.position(b).unwrap();
    for _ in 0..60 {
        solver.step(&mut world, DT, SUBSTEPS);
    }
    near_vec(world.bodies.position(b).unwrap(), before, 1.0e-4);

    // Teleported outside: the snap lands on the boundary instead of being
    // reported as motion, so the body does not cross to the opposite bound.
    let (mut world, _, b) = limited(Vec3::new(0.0, 0.6, 0.0), Vec3::ZERO);
    for _ in 0..240 {
        solver.step(&mut world, DT, SUBSTEPS);
    }
    let position = world.bodies.position(b).unwrap();
    assert!(position.is_finite());
    near(position.y, 0.2, 2.0e-2);
    assert!(position.x.abs() <= 1.0e-3 && position.z.abs() <= 1.0e-3);
    // The snap is 0.4 m in one frame: reported as motion it would be about
    // 0.4 / DT = 24 m/s and would carry the body to the opposite bound.
    assert!(
        world.bodies.linear_velocity(b).unwrap().length() < 1.0,
        "the snap was reported as motion: {:?}",
        world.bodies.linear_velocity(b).unwrap()
    );
}

fn capped_angular_drive(target: Vec3, stiffness: f32, damping: f32, cap: Vec3) -> BoundedPd {
    BoundedPd::angular(target, Vec3::ZERO, stiffness, damping, cap).unwrap()
}

/// The effort cap is applied to the sampled effort, not to the gain: the same
/// law with a large cap produces the uncapped impulse.
#[test]
fn spherical_motor_effort_is_capped_by_max_torque() {
    let mut capped_world = world();
    let a = capped_world.spawn(BodyDesc::static_at(Vec3::ZERO));
    let b = capped_world.spawn(BodyDesc::dynamic_at(Vec3::ZERO));
    let desc = JointDesc::spherical(anchor(a), anchor(b))
        .with_bounded_pd(capped_angular_drive(
            Vec3::X,
            10.0,
            0.0,
            Vec3::splat(2.0),
        ));
    capped_world.spawn_joint(desc);

    let mut capped_solver = solver();
    capped_solver.step(&mut capped_world, DT, SUBSTEPS);
    let capped = capped_world.bodies.angular_velocity(b).unwrap();
    // Clamp(10 * 1.0, +-2) spent once per substep over the whole frame: the
    // capped body ends the frame at 2 * DT and the uncapped one at 10 * DT.
    near(capped.x, 2.0 * DT, 2.0e-3);
    near(capped.y, 0.0, 1.0e-6);
    near(capped.z, 0.0, 1.0e-6);

    let mut world = world();
    let a = world.spawn(BodyDesc::static_at(Vec3::ZERO));
    let b = world.spawn(BodyDesc::dynamic_at(Vec3::ZERO));
    let desc = JointDesc::spherical(anchor(a), anchor(b))
        .with_bounded_pd(capped_angular_drive(
            Vec3::X,
            10.0,
            0.0,
            Vec3::splat(1000.0),
        ));
    world.spawn_joint(desc);
    let mut uncapped = solver();
    uncapped.step(&mut world, DT, SUBSTEPS);
    let uncapped = world.bodies.angular_velocity(b).unwrap();
    near(uncapped.x, 10.0 * DT, 2.0e-3);
}

#[test]
fn zero_effort_cap_leaves_a_driven_joint_inert() {
    let mut world = world();
    let a = world.spawn(BodyDesc::static_at(Vec3::ZERO));
    let b = world.spawn(BodyDesc::dynamic_at(Vec3::ZERO));
    let desc = JointDesc::spherical(anchor(a), anchor(b))
        .with_bounded_pd(capped_angular_drive(Vec3::X, 100.0, 5.0, Vec3::ZERO));
    let joint = world.spawn_joint(desc);
    let mut solver = solver();
    for _ in 0..10 {
        solver.step(&mut world, DT, SUBSTEPS);
    }
    near_vec(world.bodies.angular_velocity(b).unwrap(), Vec3::ZERO, 1.0e-6);
    near_vec(world.bodies.position(b).unwrap(), Vec3::ZERO, 1.0e-6);
    assert_eq!(world.joints.get(joint).unwrap().bounded_pd_failure, None);
}

/// A drive whose target lies outside the hard stop is retargeted onto the stop
/// instead of pushing against it, so the joint settles on the boundary with no
/// residual speed.
#[test]
fn drive_target_is_clamped_into_the_hard_stop() {
    let mut world = world();
    let a = world.spawn(BodyDesc::static_at(Vec3::ZERO));
    let b = world.spawn(BodyDesc::dynamic_at(Vec3::ZERO));
    let limits = ConeTwistLimits::new(0.4, 0.4, -0.3, 0.3).unwrap();
    let desc = JointDesc::spherical(anchor(a), anchor(b))
        .with_limits(JointLimit::Spherical(SphericalLimit::ConeTwist(limits)))
        .unwrap()
        .with_bounded_pd(capped_angular_drive(
            Vec3::Z * 1.2,
            50.0,
            2.0,
            Vec3::splat(50.0),
        ));
    world.spawn_joint(desc);

    let mut solver = solver();
    for _ in 0..240 {
        solver.step(&mut world, DT, SUBSTEPS);
    }
    let swing = swing_angle(relative(&world, a, b));
    near(swing, 0.4, 2.0e-2);
    assert!(
        world.bodies.angular_velocity(b).unwrap().length() < 5.0e-2,
        "the drive fights the stop"
    );
}

/// Passive damping is a separate implicit pass: a zero motor cap must not
/// suppress it.
#[test]
fn passive_damping_is_not_capped_by_the_motor_effort() {
    fn angular_speed(damping: Option<f64>) -> f32 {
        let mut world = world();
        let a = world.spawn(BodyDesc::static_at(Vec3::ZERO));
        let b = world.spawn(BodyDesc::dynamic_at(Vec3::ZERO));
        world.bodies.set_angular_velocity(b, Vec3::Y);
        let mut desc = JointDesc::revolute(anchor(a), anchor(b), RevoluteJoint::new(Vec3::Y))
            .with_bounded_pd(
                BoundedPd::new(1.0, 0.0, 100.0, 0.0, 0.0).expect("valid zero-cap drive"),
            );
        if let Some(coefficient) = damping {
            desc = desc.with_joint_damping(JointDamping::new(coefficient).unwrap());
        }
        world.spawn_joint(desc);
        solver().step(&mut world, DT, SUBSTEPS);
        world.bodies.angular_velocity(b).unwrap().length()
    }

    let free = angular_speed(None);
    let damped = angular_speed(Some(2.0));
    assert!(free > 0.99, "zero-cap drive must keep the body inert: {free}");
    assert!(
        damped < free - 1.0e-2,
        "passive damping was capped by the motor: {damped} vs {free}"
    );
}

/// A thousand-fold mass ratio must not turn the pose box into a spring: the
/// box is a hard projection with no compliance by default.
#[test]
fn fixed_limits_hold_a_thousand_to_one_mass_ratio_without_drift() {
    let mut world = world_with_gravity(Vec3::new(0.0, -9.81, 0.0));
    let a = world.spawn(BodyDesc::static_at(Vec3::ZERO));
    let b = world.spawn(
        BodyDesc::dynamic_at(Vec3::ZERO).with_mass_properties(MassProperties {
            inv_mass: 1.0e-3,
            inv_inertia: Vec3::splat(1.0e-3),
        }),
    );
    let limits = FixedLimits::new(AxisBox::locked(), AxisBox::locked());
    let desc = JointDesc::fixed(anchor(a), anchor(b))
        .with_limits(JointLimit::Fixed(limits))
        .unwrap();
    world.spawn_joint(desc);

    let mut solver = solver();
    for _ in 0..1200 {
        solver.step(&mut world, DT, SUBSTEPS);
    }
    near_vec(world.bodies.position(b).unwrap(), Vec3::ZERO, 2.0e-3);
    assert!(rotation_vector(world.bodies.orientation(b).unwrap()).length() <= 2.0e-3);
}

/// A pose drive on a limited fixed joint must remain stable across substeps,
/// keep the pose inside the boxes, and stay finite.
#[test]
fn fixed_limits_with_a_pose_drive_are_stable_across_substeps() {
    let mut world = world();
    let a = world.spawn(BodyDesc::static_at(Vec3::ZERO));
    let b = world.spawn(BodyDesc::dynamic_at(Vec3::ZERO));
    let translation = AxisBox::new(Vec3::splat(-0.1), Vec3::splat(0.1)).unwrap();
    let rotation = AxisBox::new(Vec3::splat(-0.25), Vec3::splat(0.25)).unwrap();
    let pose = BoundedPd::pose(
        AxisPd::new(Vec3::ZERO, Vec3::ZERO, 0.0, 1.0, Vec3::splat(4.0)).unwrap(),
        AxisPd::new(Vec3::new(0.2, 0.0, 0.0), Vec3::ZERO, 8.0, 2.0, Vec3::splat(3.0)).unwrap(),
    );
    let desc = JointDesc::fixed(anchor(a), anchor(b))
        .with_limits(JointLimit::Fixed(FixedLimits::new(translation, rotation)))
        .unwrap()
        .with_bounded_pd(pose);
    let joint = world.spawn_joint(desc);

    let mut solver = solver();
    for frame in 0..600 {
        solver.step(&mut world, DT, SUBSTEPS);
        let relative = relative(&world, a, b);
        let chart = rotation_vector(relative);
        assert!(chart.is_finite(), "frame {frame}");
        assert!(chart.abs().max_element() <= 0.25 + 1.0e-2, "frame {frame}: {chart:?}");
        let offset = world.bodies.position(b).unwrap();
        assert!(offset.abs().max_element() <= 0.1 + 1.0e-2, "frame {frame}: {offset:?}");
        assert_eq!(world.joints.get(joint).unwrap().bounded_pd_failure, None);
    }
    // The rotational drive reaches its clamped target and holds it.
    near(rotation_vector(relative(&world, a, b)).x, 0.2, 3.0e-2);
}

/// Only families that carry the corresponding chart accept a drive: a scalar
/// law on a spherical joint is reported, never silently reinterpreted.
#[test]
fn a_scalar_law_on_a_spherical_joint_reports_an_unsupported_family() {
    use prism_physics_core::joint::BoundedPdFailure;

    let mut world = world();
    let a = world.spawn(BodyDesc::static_at(Vec3::ZERO));
    let b = world.spawn(BodyDesc::dynamic_at(Vec3::ZERO));
    let desc = JointDesc::spherical(anchor(a), anchor(b))
        .with_bounded_pd(BoundedPd::new(1.0, 0.0, 10.0, 0.0, 10.0).unwrap());
    let joint = world.spawn_joint(desc);
    solver().step(&mut world, DT, SUBSTEPS);
    assert_eq!(
        world.joints.get(joint).unwrap().bounded_pd_failure,
        Some(BoundedPdFailure::UnsupportedFamily)
    );
    assert!(matches!(
        world.joints.get(joint).unwrap().kind,
        JointKind::Spherical(_)
    ));
}

