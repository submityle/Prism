//! Passive joint policies across the reduced/maximal boundary.
//!
//! The reduced articulation already integrates a physical viscous coefficient
//! and a reflected rotor inertia in joint space. These tests pin the same
//! physical behaviour on the maximal side: long-horizon decay without energy
//! gain, a 1:1000 inertia chain that stays finite, the exact armature response
//! (`W' = 1 / (1 / W + armature)`), damping that is not limited by a drive's
//! `max_effort`, and a handoff that carries both across unchanged.

use glam::{Quat, Vec3};
use prism_physics_core::joint::{
    BoundedPd, JointAnchor, JointArmature, JointDamping, JointDesc, JointKind, RevoluteJoint,
};
use prism_physics_core::reduced::{
    ArticulationBase, ArticulationBuilder, ArticulationJoint, JointMotor, SpatialInertia,
    SpatialTransform,
};
use prism_physics_core::solver::{Solver, XpbdSolver};
use prism_physics_core::state::body::{BodyDesc, MassProperties};
use prism_physics_core::state::handle::BodyHandle;
use prism_physics_core::{PhysicsWorld, WorldConfig};

fn world() -> PhysicsWorld {
    let mut config = WorldConfig::with_gravity(Vec3::ZERO);
    config.sleep.enabled = false;
    PhysicsWorld::new(config)
}

fn damping(coefficient: f64) -> JointDamping {
    JointDamping::new(coefficient).unwrap()
}

fn armature(inertia: f64) -> JointArmature {
    JointArmature::new(inertia).unwrap()
}

fn solid(mass: f32) -> SpatialInertia {
    SpatialInertia::diagonal(mass, Vec3::ZERO, Vec3::splat(mass))
}

/// Backward-Euler decay for one row: `qd / (1 + h * coefficient * W)`.
fn damped(speed: f64, h: f64, coefficient: f64, inverse_mass: f64) -> f64 {
    speed / (1.0 + h * coefficient * inverse_mass)
}

/// Finite-difference recovery bias of a pure spin: `speed / sqrt(1 + (speed*h/2)^2)`.
fn implied(speed: f64, h: f64) -> f64 {
    speed / (1.0 + (speed * h * 0.5).powi(2)).sqrt()
}

fn angular_speed(world: &PhysicsWorld, body: BodyHandle) -> f32 {
    world.bodies.angular_velocity(body).unwrap().length()
}

/// Static pin plus one dynamic body spinning about Z, optional drive and
/// optional armature; `inv_inertia_z` is the body's own inverse inertia.
fn hinge(
    coefficient: f64,
    inv_inertia_z: f32,
    reflected: Option<f64>,
    drive: Option<BoundedPd>,
    start: Vec3,
) -> (PhysicsWorld, BodyHandle) {
    let mut world = world();
    let anchor = world.spawn(BodyDesc::static_at(Vec3::ZERO));
    let body = world.spawn(
        BodyDesc::dynamic_at(Vec3::ZERO)
            .with_mass_properties(MassProperties {
                inv_mass: 1.0,
                inv_inertia: Vec3::new(1.0, 1.0, inv_inertia_z),
            })
            .with_angular_velocity(start),
    );
    let mut desc = JointDesc::new(
        JointAnchor::at_center(anchor),
        JointAnchor::at_center(body),
        JointKind::Revolute(RevoluteJoint::new(Vec3::Z)),
    )
    .with_joint_damping(damping(coefficient));
    if let Some(policy) = drive {
        desc = desc.with_bounded_pd(policy);
    }
    if let Some(inertia) = reflected {
        desc = desc.with_joint_armature(armature(inertia));
    }
    world.spawn_joint(desc);
    (world, body)
}

/// Exact saturated push: `k * (target - q)` is far past `max_effort`.
fn saturated_push() -> BoundedPd {
    BoundedPd::new(100.0, 0.0, 4.0, 0.0, 1.0).unwrap()
}

#[test]
fn free_decay_over_600_steps_never_gains_energy_or_overshoots() {
    let h = 1.0 / 60.0;
    let coefficient = 2.0;
    let (mut world, body) = hinge(coefficient, 1.0, None, None, Vec3::Z);
    let mut solver = XpbdSolver::new();
    let initial = angular_speed(&world, body);
    let initial_energy = 0.5 * f64::from(initial) * f64::from(initial);
    let mut previous = f64::from(initial);
    for step in 0..600 {
        solver.step(&mut world, h, 1);
        let speed = f64::from(angular_speed(&world, body));
        assert!(
            speed.is_finite() && speed >= 0.0,
            "step {step}: non-physical speed {speed}"
        );
        // Monotone decay: no overshoot through zero and no energy gain.
        assert!(
            speed <= previous * (1.0 + 1.0e-6),
            "step {step}: speed grew from {previous} to {speed}"
        );
        assert!(
            0.5 * speed * speed <= initial_energy * (1.0 + 1.0e-6),
            "step {step}: kinetic energy above the initial value"
        );
        previous = speed;
    }
    // 10 s at 2/s: exp(-20) of the initial spin.
    assert!(
        previous <= 1.0e-6,
        "expected the viscous law to drain the spin, left {previous}"
    );
    // The stored velocity is the only state left; position must stay finite.
    assert!(world
        .bodies
        .angular_velocity(body)
        .unwrap()
        .is_finite());
}

#[test]
fn thousand_to_one_inertia_chain_stays_finite_under_damping_and_armature() {
    let h = 1.0 / 60.0;
    let mut world = world();
    let anchor = world.spawn(BodyDesc::static_at(Vec3::ZERO));
    // Mass 1000 next to mass 1: the reduced and maximal factorizations both
    // see a 1:1000 diagonal ratio once armature and damping are present.
    let heavy_inv = 1.0e-3_f32;
    let heavy = world.spawn(
        BodyDesc::dynamic_at(Vec3::ZERO)
            .with_mass_properties(MassProperties {
                inv_mass: heavy_inv,
                inv_inertia: Vec3::splat(heavy_inv),
            })
            .with_angular_velocity(Vec3::Z * 10.0),
    );
    let light = world.spawn(
        BodyDesc::dynamic_at(Vec3::Y)
            .with_mass_properties(MassProperties {
                inv_mass: 1.0,
                inv_inertia: Vec3::ONE,
            })
            .with_angular_velocity(Vec3::Z * 30.0),
    );
    for (a, b) in [(anchor, heavy), (heavy, light)] {
        world.spawn_joint(
            JointDesc::new(
                JointAnchor::at_center(a),
                JointAnchor::at_center(b),
                JointKind::Revolute(RevoluteJoint::new(Vec3::Z)),
            )
            .with_joint_damping(damping(2.0))
            .with_joint_armature(armature(3.0)),
        );
    }
    let mut solver = XpbdSolver::new();
    let mut solver_world = world;
    let mut previous = angular_speed(&solver_world, heavy) + angular_speed(&solver_world, light);
    for step in 0..600 {
        solver.step(&mut solver_world, h, 1);
        let heavy_speed = angular_speed(&solver_world, heavy);
        let light_speed = angular_speed(&solver_world, light);
        assert!(
            heavy_speed.is_finite() && light_speed.is_finite(),
            "step {step}: non-finite speeds {heavy_speed} / {light_speed}"
        );
        let total = heavy_speed + light_speed;
        assert!(
            total >= 0.0 && total <= 1.0e3,
            "step {step}: unbounded speed {total}"
        );
        assert!(
            total <= previous * (1.0 + 1.0e-5),
            "step {step}: total speed grew from {previous} to {total}"
        );
        previous = total;
    }
    // The coefficient is the same in joint space, so the 1000x heavier link
    // keeps the same physical law but decays 1000x slower: bounded, not drained.
    assert!(
        previous <= 11.0,
        "the light link must decay and the heavy one must not gain speed: {previous}"
    );
}

/// `W' = 1 / (1 / W + armature)`, so an armature of 3 on a unit inverse
/// inertia leaves exactly a quarter of the response, and damping uses the
/// augmented weight rather than the body's own.
#[test]
fn armature_scales_drive_response_and_damping_by_the_predicted_amount() {
    let h = 0.05_f32;
    let inv_inertia_z = 1.0_f32;
    let inertia = 3.0_f64;
    let predicted_weight = 1.0 / (1.0 / f64::from(inv_inertia_z) + inertia);
    assert!((predicted_weight - 0.25).abs() <= 1.0e-12);

    // Drive response: the capped impulse is the same in both worlds.
    let mut responses = Vec::new();
    for reflected in [None, Some(inertia)] {
        let (mut world, body) =
            hinge(0.0, inv_inertia_z, reflected, Some(saturated_push()), Vec3::ZERO);
        XpbdSolver::new().step(&mut world, h, 1);
        responses.push(f64::from(angular_speed(&world, body)));
    }
    let plain = responses[0];
    let augmented = responses[1];
    assert!(plain.is_finite() && augmented.is_finite());
    let ratio = augmented / plain;
    let predicted = predicted_weight / f64::from(inv_inertia_z);
    assert!(
        (ratio - predicted).abs() <= 1.0e-3,
        "measured response ratio {ratio}, predicted {predicted}"
    );

    // Damping decay uses the same augmented weight.
    let coefficient = 1.0_f64;
    let (mut world, body) = hinge(coefficient, inv_inertia_z, Some(inertia), None, Vec3::Z);
    let mut expected = 1.0_f64;
    let mut solver = XpbdSolver::new();
    for _ in 0..4 {
        solver.step(&mut world, h, 1);
        expected = implied(
            damped(expected, f64::from(h), coefficient, predicted_weight),
            f64::from(h),
        );
        let speed = f64::from(angular_speed(&world, body));
        assert!(
            (speed - expected).abs() <= 3.0e-4,
            "measured {speed}, predicted {expected}"
        );
    }
}

/// The damping impulse is not a drive effort: a 50 N*m*s coefficient on a
/// 1 kg*m^2 body must still remove 3.33 rad/s in one 10 ms step even though the
/// joint's drive declares `max_effort = 1`.
#[test]
fn damping_is_not_capped_by_the_drive_effort_budget() {
    let h = 0.01_f32;
    let coefficient = 50.0_f64;
    let idle_drive = BoundedPd::new(0.0, 0.0, 0.0, 0.0, 1.0).unwrap();
    let (mut world, body) = hinge(coefficient, 1.0, None, Some(idle_drive), Vec3::Z);
    XpbdSolver::new().step(&mut world, h, 1);
    // Exact implicit decay: 1 / (1 + h * c) = 1 / 1.5.
    let exact = 1.0 / (1.0 + f64::from(h) * coefficient);
    let measured = f64::from(angular_speed(&world, body));
    assert!(
        (measured - exact).abs() <= 5.0e-4,
        "measured {measured}, exact {exact}"
    );

    // A damping impulse capped at the 1 N*m drive budget would leave 0.01 of
    // the spin only after 100 steps; one step would read 0.99 of the speed.
    let capped = implied(1.0 - f64::from(h) * 1.0, f64::from(h));
    assert!(
        (capped - measured).abs() > 0.3,
        "the two hypotheses ({capped}, {measured}) must be distinguishable"
    );
}

/// Reduced articulation with damping, armature and a saturated motor, then a
/// handoff: velocity and both passive policies cross unchanged and the maximal
/// side keeps decaying toward the same terminal speed.
#[test]
fn handoff_carries_damping_and_armature_into_the_maximal_chain() {
    let h = 1.0 / 60.0;
    let inertia = solid(1.0);
    let motor = JointMotor::new(
        Vec3::splat(100.0),
        Vec3::ZERO,
        4.0,
        0.0,
        Vec3::splat(1.0),
    );
    let mut builder =
        ArticulationBuilder::new(ArticulationBase::Fixed, solid(1.0)).with_gravity(Vec3::ZERO);
    builder
        .add_link(
            None,
            SpatialTransform::new(Quat::IDENTITY, Vec3::ZERO),
            inertia,
            ArticulationJoint::revolute(Vec3::Z)
                .with_damping(2.0)
                .with_armature(3.0)
                .with_motor(motor),
        )
        .unwrap();
    // A tiny second link only supplies the broken joint the handoff needs.
    builder
        .add_link(
            Some(0),
            SpatialTransform::new(Quat::IDENTITY, Vec3::ZERO),
            solid(1.0e-6),
            ArticulationJoint::fixed(),
        )
        .unwrap();
    let mut tree = builder.build().unwrap();
    // Continuous law `qd(t) = (tau/c)(1 - exp(-c t / M'))` with tau = 1 (the
    // saturated cap), c = 2 and M' = 1 + armature = 4.
    let tau = 1.0_f64;
    let c = 2.0_f64;
    let augmented_inertia = 1.0 + 3.0;
    let reduced_steps = 240;
    for _ in 0..reduced_steps {
        tree.step(h);
    }
    let t_reduced = f64::from(h) * f64::from(reduced_steps);
    let predicted_before = (tau / c) * (1.0 - (-c * t_reduced / augmented_inertia).exp());
    let carried_speed = tree.velocities()[0];
    assert!(
        (f64::from(carried_speed) - predicted_before).abs() <= 5.0e-3,
        "reduced speed {carried_speed}, predicted {predicted_before}"
    );
    assert!(tree.break_joint(1).is_some());

    let mut world = PhysicsWorld::with_gravity(Vec3::ZERO);
    let source = world.spawn_articulation(tree);
    let report = world.handoff_articulation(source).unwrap();
    let joint = world.joints.get(report.joints[0].joint).unwrap();
    assert_eq!(
        joint.joint_damping.map(JointDamping::coefficient),
        Some(2.0),
        "damping must survive the handoff"
    );
    assert_eq!(
        joint.joint_armature.map(JointArmature::inertia),
        Some(3.0),
        "armature must survive the handoff"
    );
    assert_eq!(joint.joint_damping_failure, None);
    let child = report.links[0].body;
    let received = f64::from(angular_speed(&world, child));
    assert!(
        (received - f64::from(carried_speed)).abs() <= 1.0e-3,
        "velocity must cross the handoff: {received} vs {carried_speed}"
    );

    // One more second of maximal stepping continues the same curve.
    let mut solver = XpbdSolver::new();
    let continued_steps = 60;
    for _ in 0..continued_steps {
        solver.step(&mut world, h, 1);
    }
    let t_after = f64::from(h) * f64::from(continued_steps);
    let predicted_after = tau / c
        - (tau / c - predicted_before) * (-c * t_after / augmented_inertia).exp();
    let terminal = f64::from(angular_speed(&world, child));
    assert!(
        (terminal - predicted_after).abs() <= 1.5e-2,
        "maximal speed {terminal}, predicted {predicted_after}"
    );
}
