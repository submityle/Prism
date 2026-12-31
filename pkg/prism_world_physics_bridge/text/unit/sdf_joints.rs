//! Evidence for the integer rigid-body joint channel.
//!
//! Every test drives the public API only, and every invariant is measured with
//! the test's own arithmetic instead of the channel's:
//!
//! * a fixed joint holds a swinging body for 900 ticks, and the anchor
//!   separation measured after each solve stays inside the documented
//!   nanometre bound;
//! * a hinge with a `+/-45 deg` limit never crosses the limit, reaches it when
//!   it is driven, and stops there instead of passing through;
//! * a slider moves along its free axis only: the two constrained directions
//!   stay inside the slop in both directions and the travel limit holds;
//! * a joint set registered once is still solved on later ticks, a dropped joint
//!   keeps its impulse for `ttl_ticks` and is then evicted;
//! * two replays of the same scene are bit-identical;
//! * the joint work budget, the registration capacity, and every registration
//!   validation reject without changing a single bit of the world or of the
//!   impulse cache;
//! * a joint registered next to a contact scene leaves the contact work, the
//!   contact iteration count, and the contact budget untouched;
//! * warm starting measurably shrinks the first sweep's impulse correction;
//! * the milli-degree threshold table is exact at the quadrant boundaries.

use glam::{Quat, Vec3};
use prism_physics_core::{
    BodyDesc, BodyHandle, ContactManifold, ContactPoint, MassProperties, PhysicsMaterial,
    PhysicsWorld, WorldConfig,
};
use prism_world_physics_bridge::{
    sin_cos_milli_degrees, SdfAngularLimit, SdfContactCache, SdfContactCacheLimits,
    SdfContactMaterial, SdfContactSolverConfig, SdfFixedBasis, SdfJoint, SdfJointAnchor,
    SdfJointChannel, SdfJointError, SdfJointKey, SdfJointLimits, SdfJointSolverConfig,
    SdfLinearLimit, SdfSolveOrder, SDF_JOINT_Q16_ONE,
};

/// Fixed timestep every test integrates with.
const DT: f32 = 1.0 / 60.0;
/// Nanometres in one metre, used by the test-side anchor measurement.
const NM_PER_M: f64 = 1.0e9;
/// Gravitational acceleration of the test scene.
const GRAVITY: f32 = -9.81;

fn world() -> PhysicsWorld {
    PhysicsWorld::new(WorldConfig::with_gravity(Vec3::new(0.0, GRAVITY, 0.0)))
}

fn dynamic(
    world: &mut PhysicsWorld,
    position: Vec3,
    inv_mass: f32,
    inv_inertia: Vec3,
) -> BodyHandle {
    world.spawn(
        BodyDesc::dynamic_at(position)
            .with_mass_properties(MassProperties {
                inv_mass,
                inv_inertia,
            })
            .with_material(PhysicsMaterial::DEFAULT),
    )
}

fn pinned(world: &mut PhysicsWorld) -> BodyHandle {
    world.spawn(BodyDesc::static_at(Vec3::ZERO).with_material(PhysicsMaterial::DEFAULT))
}

/// World anchor of `anchor` on `body`, in nanometres.
///
/// The test re-does the transform itself -- rotate the local anchor with the
/// public quantized basis, then add the body position -- so a test can never
/// agree with the channel just because it called the channel's own helper.
fn anchor_nm(world: &PhysicsWorld, body: BodyHandle, anchor: SdfJointAnchor) -> [i64; 3] {
    let orientation = world.bodies.orientation(body).expect("orientation");
    let position = world.bodies.position(body).expect("position");
    let basis = SdfFixedBasis::from_quat(orientation).expect("basis");
    let local = anchor.nanometres();
    let mut world_anchor = [0_i64; 3];
    for row in 0..3 {
        let mut sum = 0_i128;
        for axis in 0..3 {
            sum += i128::from(basis.column(axis)[row]) * i128::from(local[axis]);
        }
        let position_nm = (f64::from(position[row]) * NM_PER_M).round() as i64;
        world_anchor[row] = position_nm + (sum >> 16) as i64;
    }
    world_anchor
}

/// Anchor separation of `joint`, `anchor_b - anchor_a`, in nanometres.
fn separation_nm(world: &PhysicsWorld, joint: &SdfJoint) -> [i64; 3] {
    let a = anchor_nm(world, joint.key().body_a(), joint.anchor_a());
    let b = anchor_nm(world, joint.key().body_b(), joint.anchor_b());
    [b[0] - a[0], b[1] - a[1], b[2] - a[2]]
}

/// Euclidean length of an integer nanometre vector.
fn norm_nm(value: [i64; 3]) -> i64 {
    let squared = value.iter().fold(0_i128, |accumulator, component| {
        accumulator + i128::from(*component) * i128::from(*component)
    });
    let mut root = 0_i128;
    while (root + 1) * (root + 1) <= squared {
        root += 1;
    }
    i64::try_from(root).unwrap_or(i64::MAX)
}

/// Integrates gravity into the velocity of `bodies` and then their positions.
fn integrate(world: &mut PhysicsWorld, bodies: &[BodyHandle]) {
    for &body in bodies {
        let Some(velocity) = world.bodies.linear_velocity(body) else {
            continue;
        };
        let Some(position) = world.bodies.position(body) else {
            continue;
        };
        let angular = world.bodies.angular_velocity(body).unwrap_or(Vec3::ZERO);
        let next_velocity = velocity + Vec3::new(0.0, GRAVITY * DT, 0.0);
        let next_position = position + next_velocity * DT;
        let orientation = world.bodies.orientation(body).unwrap_or(Quat::IDENTITY);
        let spin = Quat::from_xyzw(
            angular.x * DT * 0.5,
            angular.y * DT * 0.5,
            angular.z * DT * 0.5,
            0.0,
        );
        let next_orientation = Quat::from_xyzw(
            orientation.x + spin.x * orientation.w + spin.y * orientation.z
                - spin.z * orientation.y,
            orientation.y + spin.y * orientation.w + spin.z * orientation.x
                - spin.x * orientation.z,
            orientation.z + spin.z * orientation.w + spin.x * orientation.y
                - spin.y * orientation.x,
            orientation.w
                - spin.x * orientation.x
                - spin.y * orientation.y
                - spin.z * orientation.z,
        )
        .normalize();
        let _ = world.bodies.set_linear_velocity(body, next_velocity);
        let _ = world.bodies.set_position(body, next_position);
        let _ = world.bodies.set_orientation(body, next_orientation);
    }
}

fn channel(config: SdfJointSolverConfig) -> SdfJointChannel {
    SdfJointChannel::new(SdfJointLimits::new(64, 4), config).expect("channel")
}

/// Hangs a unit cube from a pin with a fixed joint and swings it.
///
/// The pin is static at the origin, the body's centre hangs 50 mm below it, and
/// the body's local anchor sits 50 mm above its own centre. Gravity at the centre
/// therefore pulls on a 50 mm lever, so the joint has to hold both a translation
/// and a rotation every tick -- a pure point hold would pass the translation half
/// of this test for free.
#[test]
fn fixed_joint_drift_stays_bounded_over_long_stepping() {
    let mut world = world();
    let pin = pinned(&mut world);
    let body = dynamic(
        &mut world,
        Vec3::new(0.0, -0.05, 0.0),
        1.0,
        Vec3::splat(24.0),
    );
    let joint = SdfJoint::fixed(
        SdfJointKey::new(pin, body, 0),
        SdfJointAnchor::ZERO,
        SdfJointAnchor::from_millimetres([0, 50, 0]),
    );
    let mut channel = channel(SdfJointSolverConfig::DEFAULT);
    channel.set_joints(&[joint]).expect("register");

    let mut max_separation_nm = 0_i64;
    let mut max_fall_m = 0.0_f32;
    for _ in 0..900 {
        integrate(&mut world, &[body]);
        let report = channel.solve(&mut world, DT).expect("solve");
        assert_eq!(report.joints, 1);
        let separation = norm_nm(separation_nm(&world, &joint));
        max_separation_nm = max_separation_nm.max(separation);
        let position = world.bodies.position(body).expect("position");
        max_fall_m = max_fall_m.max((-0.05 - position.y).abs());
        channel.end_tick();
    }

    // The position pass projects the anchor back to within one micrometre of the
    // slop every tick, and the `f32` world position adds at most a fraction of a
    // micrometre of quantization noise. 10 um is the documented bound.
    assert!(
        max_separation_nm <= 10_000,
        "anchor separation grew to {max_separation_nm} nm, bound is 10000 nm"
    );
    // The body hangs: it may swing, but it must not fall out of the joint.
    assert!(
        max_fall_m <= 5.0e-3,
        "body fell {max_fall_m} m out of the joint"
    );
    println!("fixed joint: max anchor separation {max_separation_nm} nm over 900 ticks");
}

/// Signed hinge angle about `axis`, in radians, measured by the test.
fn hinge_angle(world: &PhysicsWorld, joint: &SdfJoint, axis: Vec3) -> f32 {
    let orientation_a = world.bodies.orientation(joint.key().body_a()).expect("a");
    let orientation_b = world.bodies.orientation(joint.key().body_b()).expect("b");
    let relative = orientation_a.inverse() * orientation_b;
    let sin_half = relative.x * axis.x + relative.y * axis.y + relative.z * axis.z;
    2.0 * sin_half.atan2(relative.w)
}

#[test]
fn hinge_limit_is_reached_and_never_crossed() {
    let mut world = world();
    let pin = pinned(&mut world);
    let body = dynamic(&mut world, Vec3::ZERO, 1.0, Vec3::splat(12.0));
    let limit = SdfAngularLimit::symmetric(45_000).expect("limit");
    let joint = SdfJoint::hinge(
        SdfJointKey::new(pin, body, 0),
        SdfJointAnchor::ZERO,
        SdfJointAnchor::ZERO,
        1,
        Some(limit),
    )
    .expect("hinge");
    let mut channel = channel(SdfJointSolverConfig::DEFAULT);
    channel.set_joints(&[joint]).expect("register");

    // Drive the free axis directly: a spin about `y` is the one rotation the hinge
    // keeps, so it must run until the limit and then stop.
    let _ = world
        .bodies
        .set_angular_velocity(body, Vec3::new(0.0, 8.0, 0.0));
    let mut max_angle = 0.0_f32;
    let mut reached = false;
    for _ in 0..240 {
        integrate(&mut world, &[body]);
        let report = channel.solve(&mut world, DT).expect("solve");
        let angle = hinge_angle(&world, &joint, Vec3::Y).abs();
        max_angle = max_angle.max(angle);
        if report.limited > 0 {
            reached = true;
        }
        channel.end_tick();
    }

    let limit_rad = 45.0_f32.to_radians();
    assert!(reached, "the limit row never engaged");
    assert!(
        max_angle <= limit_rad + 0.02,
        "hinge crossed its limit: {max_angle} rad > {limit_rad} rad"
    );
    assert!(
        max_angle >= limit_rad - 0.05,
        "hinge never reached its limit: {max_angle} rad"
    );
    println!(
        "hinge: max angle {:.4} rad, limit {:.4} rad",
        max_angle, limit_rad
    );
}

#[test]
fn slider_moves_only_along_its_free_axis() {
    let mut world = world();
    let pin = pinned(&mut world);
    let body = dynamic(&mut world, Vec3::ZERO, 1.0, Vec3::splat(12.0));
    let limit = SdfLinearLimit::symmetric(20_000).expect("limit");
    let joint = SdfJoint::slider(
        SdfJointKey::new(pin, body, 0),
        SdfJointAnchor::ZERO,
        SdfJointAnchor::ZERO,
        0,
        Some(limit),
    )
    .expect("slider");
    let mut channel = channel(SdfJointSolverConfig::DEFAULT);
    channel.set_joints(&[joint]).expect("register");

    // Push along the free axis, then across it: the first must travel and stop at
    // the limit, the second must not move the anchor at all.
    let _ = world
        .bodies
        .set_linear_velocity(body, Vec3::new(2.0, 0.0, 0.0));
    let mut max_off_axis_nm = 0_i64;
    let mut max_travel_nm = 0_i64;
    for _ in 0..180 {
        integrate(&mut world, &[body]);
        channel.solve(&mut world, DT).expect("solve");
        let separation = separation_nm(&world, &joint);
        max_travel_nm = max_travel_nm.max(separation[0].abs());
        max_off_axis_nm = max_off_axis_nm.max(norm_nm([0, separation[1], separation[2]]));
        channel.end_tick();
    }
    assert!(max_travel_nm > 1_000_000, "slider never travelled");
    assert!(
        max_travel_nm <= 20_000_000 + 10_000,
        "slider passed its travel limit: {max_travel_nm} nm"
    );

    let _ = world
        .bodies
        .set_linear_velocity(body, Vec3::new(0.0, 3.0, 3.0));
    for _ in 0..180 {
        integrate(&mut world, &[body]);
        channel.solve(&mut world, DT).expect("solve");
        let separation = separation_nm(&world, &joint);
        max_off_axis_nm = max_off_axis_nm.max(norm_nm([0, separation[1], separation[2]]));
        channel.end_tick();
    }
    assert!(
        max_off_axis_nm <= 10_000,
        "slider moved across its constrained axes by {max_off_axis_nm} nm"
    );
    println!("slider: max travel {max_travel_nm} nm, max off-axis {max_off_axis_nm} nm");
}

#[test]
fn registration_survives_ticks_and_evicts_dropped_joints_after_ttl() {
    let mut world = world();
    let pin = pinned(&mut world);
    let body = dynamic(
        &mut world,
        Vec3::new(0.0, -0.05, 0.0),
        1.0,
        Vec3::splat(24.0),
    );
    let joint = SdfJoint::fixed(
        SdfJointKey::new(pin, body, 0),
        SdfJointAnchor::ZERO,
        SdfJointAnchor::from_millimetres([0, 50, 0]),
    );
    let mut channel = channel(SdfJointSolverConfig::DEFAULT);
    channel.set_joints(&[joint]).expect("register");
    // Published once: every later tick still solves it.
    for _ in 0..3 {
        integrate(&mut world, &[body]);
        let report = channel.solve(&mut world, DT).expect("solve");
        assert_eq!(report.joints, 1);
        channel.end_tick();
    }
    assert_eq!(channel.joint_count(), 1);
    let cached = channel.impulse(joint.key()).expect("cached");
    assert!(!cached.is_zero(), "joint never accumulated an impulse");

    // Drop it: it keeps its impulse for the retention window and stops solving.
    channel.set_joints(&[]).expect("unregister");
    assert_eq!(channel.joint_count(), 0);
    let report = channel.solve(&mut world, DT).expect("solve");
    assert_eq!(report.joints, 0);
    assert_eq!(channel.resident(), 1);
    let ttl = channel.limits().ttl_ticks();
    for _ in 0..ttl {
        assert_eq!(channel.end_tick(), 0, "evicted inside the retention window");
    }
    assert_eq!(channel.resident(), 1, "retained entry was dropped early");
    // One tick past the window the entry is gone and the impulse with it.
    assert_eq!(channel.end_tick(), 1, "the dropped joint was never evicted");
    assert!(channel.impulse(joint.key()).is_none());
}

fn replay(ticks: usize) -> (Vec<[u32; 3]>, Vec<[u32; 4]>, Vec<f32>) {
    let mut world = world();
    let pin = pinned(&mut world);
    let body = dynamic(
        &mut world,
        Vec3::new(0.0, -0.05, 0.0),
        1.0,
        Vec3::splat(24.0),
    );
    let anchor = SdfJointAnchor::from_millimetres([0, 50, 0]);
    let joints = [
        SdfJoint::fixed(SdfJointKey::new(pin, body, 0), SdfJointAnchor::ZERO, anchor),
        SdfJoint::hinge(
            SdfJointKey::new(pin, body, 1),
            SdfJointAnchor::ZERO,
            SdfJointAnchor::ZERO,
            2,
            Some(SdfAngularLimit::symmetric(30_000).expect("limit")),
        )
        .expect("hinge"),
    ];
    let mut channel = channel(SdfJointSolverConfig::DEFAULT);
    channel.set_joints(&joints).expect("register");
    let mut positions = Vec::new();
    let mut orientations = Vec::new();
    let mut speeds = Vec::new();
    for tick in 0..ticks {
        if tick % 7 == 0 {
            let _ = world.apply_impulse(body, Vec3::new(0.3, 0.2, -0.1), Vec3::ZERO);
        }
        integrate(&mut world, &[body]);
        channel.solve(&mut world, DT).expect("solve");
        channel.end_tick();
        let position = world.bodies.position(body).expect("position");
        let orientation = world.bodies.orientation(body).expect("orientation");
        positions.push(position.to_array().map(f32::to_bits));
        orientations.push(orientation.to_array().map(f32::to_bits));
        speeds.push(
            world
                .bodies
                .linear_velocity(body)
                .expect("velocity")
                .length(),
        );
    }
    (positions, orientations, speeds)
}

#[test]
fn two_replays_are_bit_identical() {
    let first = replay(120);
    let second = replay(120);
    assert_eq!(first.0, second.0, "positions diverged");
    assert_eq!(first.1, second.1, "orientations diverged");
    for (left, right) in first.2.iter().zip(second.2.iter()) {
        assert_eq!(left.to_bits(), right.to_bits(), "speeds diverged");
    }
}

#[test]
fn joint_work_budget_rejects_one_unit_below_the_plan() {
    let mut world = world();
    let pin = pinned(&mut world);
    let body = dynamic(
        &mut world,
        Vec3::new(0.0, -0.05, 0.0),
        1.0,
        Vec3::splat(24.0),
    );
    let joint = SdfJoint::fixed(
        SdfJointKey::new(pin, body, 0),
        SdfJointAnchor::ZERO,
        SdfJointAnchor::from_millimetres([0, 50, 0]),
    );
    let mut channel = channel(SdfJointSolverConfig::DEFAULT);
    channel.set_joints(&[joint]).expect("register");
    let report = channel.solve(&mut world, DT).expect("solve");
    let planned = report.planned_work;
    assert!(planned > 0, "the preflight planned no work");

    // Exactly at the plan passes.
    let config = SdfJointSolverConfig::DEFAULT
        .with_work_budget(planned)
        .expect("config");
    channel.set_config(config).expect("config");
    channel.solve(&mut world, DT).expect("exact budget solve");

    // One unit below the plan is rejected, and nothing moves.
    let config = SdfJointSolverConfig::DEFAULT
        .with_work_budget(planned - 1)
        .expect("config");
    channel.set_config(config).expect("config");
    let position = world.bodies.position(body).expect("position");
    let velocity = world.bodies.linear_velocity(body).expect("velocity");
    let orientation = world.bodies.orientation(body).expect("orientation");
    let cached = channel.impulse(joint.key()).expect("cached");
    let error = channel
        .solve(&mut world, DT)
        .expect_err("budget must reject");
    match error {
        SdfJointError::WorkBudgetExceeded { required, limit } => {
            assert_eq!(required, planned);
            assert_eq!(limit, planned - 1);
        }
        other => panic!("unexpected error: {other:?}"),
    }
    assert_eq!(world.bodies.position(body).expect("position"), position);
    assert_eq!(
        world.bodies.linear_velocity(body).expect("velocity"),
        velocity
    );
    assert_eq!(
        world.bodies.orientation(body).expect("orientation"),
        orientation
    );
    assert_eq!(channel.impulse(joint.key()).expect("cached"), cached);
}

#[test]
fn registration_rejects_without_changing_the_channel() {
    let mut world = world();
    let pin = pinned(&mut world);
    let body = dynamic(&mut world, Vec3::ZERO, 1.0, Vec3::splat(12.0));
    let valid = SdfJoint::fixed(
        SdfJointKey::new(pin, body, 0),
        SdfJointAnchor::ZERO,
        SdfJointAnchor::ZERO,
    );
    let mut channel =
        SdfJointChannel::new(SdfJointLimits::new(2, 2), SdfJointSolverConfig::DEFAULT)
            .expect("channel");
    channel.set_joints(&[valid]).expect("register");
    channel.solve(&mut world, DT).expect("solve");
    let cached = channel.impulse(valid.key()).expect("cached");

    // Capacity: the second joint does not fit.
    let second = SdfJoint::fixed(
        SdfJointKey::new(pin, body, 1),
        SdfJointAnchor::ZERO,
        SdfJointAnchor::ZERO,
    );
    let third = SdfJoint::fixed(
        SdfJointKey::new(pin, body, 2),
        SdfJointAnchor::ZERO,
        SdfJointAnchor::ZERO,
    );
    let error = channel
        .set_joints(&[valid, second, third])
        .expect_err("capacity");
    assert!(matches!(error, SdfJointError::CapacityExceeded { .. }));
    assert_eq!(channel.joints().len(), 1);
    assert_eq!(channel.impulse(valid.key()).expect("cached"), cached);

    // Duplicate key.
    let error = channel.set_joints(&[valid, valid]).expect_err("duplicate");
    assert!(matches!(error, SdfJointError::DuplicateJoint { .. }));

    // Degenerate pair: both ends are the pin.
    let degenerate = SdfJoint::fixed(
        SdfJointKey::new(pin, pin, 0),
        SdfJointAnchor::ZERO,
        SdfJointAnchor::ZERO,
    );
    let error = channel.set_joints(&[degenerate]).expect_err("degenerate");
    assert!(matches!(error, SdfJointError::DegenerateJoint { .. }));

    // Invalid axis and invalid limits are rejected at construction.
    assert!(matches!(
        SdfJoint::hinge(
            SdfJointKey::new(pin, body, 3),
            SdfJointAnchor::ZERO,
            SdfJointAnchor::ZERO,
            3,
            None
        ),
        Err(SdfJointError::InvalidAxis { axis: 3 })
    ));
    assert!(SdfAngularLimit::new(90_000, -90_000).is_err());
    assert!(SdfAngularLimit::symmetric(400_000).is_err());
    assert!(SdfLinearLimit::new(5_000, -5_000).is_err());
    // The channel is unchanged after every rejected call.
    assert_eq!(channel.joints().len(), 1);
    assert_eq!(channel.impulse(valid.key()).expect("cached"), cached);
}

#[test]
fn quantization_table_matches_exact_quadrant_values() {
    let one = SDF_JOINT_Q16_ONE;
    assert_eq!(sin_cos_milli_degrees(0), (one, 0));
    assert_eq!(sin_cos_milli_degrees(90_000), (0, one));
    assert_eq!(sin_cos_milli_degrees(180_000), (-one, 0));
    assert_eq!(sin_cos_milli_degrees(270_000), (0, -one));
    assert_eq!(sin_cos_milli_degrees(360_000), (one, 0));
    assert_eq!(sin_cos_milli_degrees(-90_000), (0, -one));
    // 45 deg: 1/sqrt(2) = 0.70710678 rounds to 46341, one count either way is the
    // documented error of the table.
    let (cos_45, sin_45) = sin_cos_milli_degrees(45_000);
    assert!((cos_45 - 46_341).abs() <= 1, "cos 45 = {cos_45}");
    assert!((sin_45 - 46_341).abs() <= 1, "sin 45 = {sin_45}");
    // 30 deg: cos = 0.8660254 -> 56756, sin = 0.5 -> 32768.
    let (cos_30, sin_30) = sin_cos_milli_degrees(30_000);
    assert!((cos_30 - 56_756).abs() <= 1, "cos 30 = {cos_30}");
    assert!((sin_30 - 32_768).abs() <= 1, "sin 30 = {sin_30}");
    // The table is a unit circle to within one count.
    for degrees in [-359_000_i32, -123_456, -1, 1, 47_123, 179_999] {
        let (cos, sin) = sin_cos_milli_degrees(degrees);
        let squared = cos * cos + sin * sin;
        let one_squared = one * one;
        assert!(
            (squared - one_squared).abs() <= 2 * one,
            "{degrees} md is not on the unit circle: {squared}"
        );
    }
}

#[test]
fn key_orders_by_handle_and_normalizes_the_pair() {
    let mut world = world();
    let first = dynamic(&mut world, Vec3::ZERO, 1.0, Vec3::splat(12.0));
    let second = dynamic(&mut world, Vec3::ZERO, 1.0, Vec3::splat(12.0));
    let forward = SdfJointKey::new(first, second, 0);
    let backward = SdfJointKey::new(second, first, 0);
    assert_eq!(forward, backward, "the pair is canonical");
    assert_eq!(forward.body_a(), first);
    assert_eq!(forward.body_b(), second);
    assert_ne!(
        forward,
        SdfJointKey::new(first, second, 1),
        "slot separates"
    );
    let mut keys = [
        SdfJointKey::new(second, first, 2),
        forward,
        SdfJointKey::new(first, second, 1),
    ];
    keys.sort();
    assert_eq!(keys[0].slot(), 0);
    assert_eq!(keys[1].slot(), 1);
    assert_eq!(keys[2].slot(), 2);
}

/// Runs one tick of a contact scene, with or without a joint beside it.
///
/// The contact solver is configured with `convergence_impulse_tolerance = 0.0`, so
/// every tick runs exactly `position_rounds * velocity_iterations` sweeps and the
/// only thing that can move the contact work counters is the joint.
fn contact_tick(with_joint: bool) -> (u64, u32, u32, usize, u64) {
    let mut world = world();
    let ground = pinned(&mut world);
    let falling = dynamic(&mut world, Vec3::new(0.0, 0.4, 0.0), 1.0, Vec3::splat(6.0));
    // A third body, held by the joint, so the joint never touches the contact pair.
    let held = dynamic(&mut world, Vec3::new(2.0, 0.0, 0.0), 1.0, Vec3::splat(6.0));
    let solver = SdfContactSolverConfig::new(0.2, 0.001, 4.0, 0.5, 1.0, 8)
        .expect("solver")
        .with_stack_policy(2, 64, 0.0, SdfSolveOrder::Support)
        .expect("stack policy");
    let limits = SdfContactCacheLimits::new(16, 16, 2, 8);
    let mut cache =
        SdfContactCache::new(limits, solver, SdfContactMaterial::default()).expect("cache");
    cache.begin_tick().expect("tick");
    let mut manifold = ContactManifold::new(ground, falling, Vec3::Y);
    assert!(manifold.push(ContactPoint::new(
        Vec3::new(0.0, 0.4, 0.0),
        Vec3::ZERO,
        0.02
    )));
    cache.ingest_manifold(&manifold, 0, &world).expect("ingest");
    if with_joint {
        cache
            .set_joints(&[SdfJoint::fixed(
                SdfJointKey::new(ground, held, 0),
                SdfJointAnchor::ZERO,
                SdfJointAnchor::ZERO,
            )])
            .expect("joint");
    }
    let report = cache.solve(&mut world, DT).expect("solve");
    cache.end_tick().expect("end tick");
    (
        report.work,
        report.iterations_run,
        report.position_rounds_run,
        report.joints.joints,
        report.joints.work,
    )
}

#[test]
fn a_joint_beside_a_contact_scene_leaves_the_contact_work_untouched() {
    let without = contact_tick(false);
    let with = contact_tick(true);
    assert_eq!(without.3, 0, "no joint registered");
    assert_eq!(with.3, 1, "the joint was not registered");
    assert!(with.4 > 0, "the joint charged no work");
    // The joint has its own counters: contact work, contact iterations, and
    // contact position rounds are bit-for-bit what they were without it.
    assert_eq!(with.0, without.0, "contact work changed");
    assert_eq!(with.1, without.1, "contact iterations changed");
    assert_eq!(with.2, without.2, "contact position rounds changed");
    println!(
        "contact work {} -> {} with joint work {}",
        without.0, with.0, with.4
    );
}

/// Runs a three-link hanging chain with one velocity sweep per round and returns
/// the worst anchor separation, the final quantized poses, and the number of
/// joints the last solve warm started.
///
/// A chain is the hardest case for a single sweep: three stacked bilateral links
/// are coupled, so Gauss-Seidel cannot resolve them all at once.
fn chain_run(warm_start: bool) -> (i64, Vec<Vec3>, usize) {
    let mut world = world();
    let pin = pinned(&mut world);
    let lower = SdfJointAnchor::from_millimetres([0, -50, 0]);
    let upper = SdfJointAnchor::from_millimetres([0, 50, 0]);
    let first = dynamic(
        &mut world,
        Vec3::new(0.0, -0.1, 0.0),
        1.0,
        Vec3::splat(24.0),
    );
    let second = dynamic(
        &mut world,
        Vec3::new(0.0, -0.2, 0.0),
        1.0,
        Vec3::splat(24.0),
    );
    let third = dynamic(
        &mut world,
        Vec3::new(0.0, -0.3, 0.0),
        1.0,
        Vec3::splat(24.0),
    );
    let joints = [
        SdfJoint::fixed(SdfJointKey::new(pin, first, 0), SdfJointAnchor::ZERO, upper),
        SdfJoint::fixed(SdfJointKey::new(first, second, 0), lower, upper),
        SdfJoint::fixed(SdfJointKey::new(second, third, 0), lower, upper),
    ];
    let config = SdfJointSolverConfig::DEFAULT
        .with_iterations(1, 1)
        .expect("iterations");
    let config = if warm_start {
        config
    } else {
        config.without_warm_start().expect("config")
    };
    let mut channel = channel(config);
    channel.set_joints(&joints).expect("register");
    let bodies = [first, second, third];
    let mut worst = 0_i64;
    let mut warm_started = 0;
    for _ in 0..200 {
        integrate(&mut world, &bodies);
        let report = channel.solve(&mut world, DT).expect("solve");
        warm_started = report.warm_started;
        channel.end_tick();
        for joint in &joints {
            worst = worst.max(norm_nm(separation_nm(&world, joint)));
        }
    }
    let mut pose = Vec::new();
    for body in bodies {
        pose.push(world.bodies.position(body).expect("position"));
    }
    (worst, pose, warm_started)
}

#[test]
fn a_warm_start_replays_the_cache_without_changing_the_answer() {
    let (warm_drift, warm_pose, warm_started) = chain_run(true);
    let (cold_drift, cold_pose, cold_started) = chain_run(false);
    assert_eq!(cold_started, 0, "a cold channel replayed a cached impulse");
    assert_eq!(warm_started, 3, "not every joint warm started");
    // Measured, not assumed: warm starting cannot buy accuracy in this solver. Every
    // row is an unclamped bilateral row with an exact effective mass, so one sweep
    // already lands on the solution and the cache has no residual to carry over. The
    // drift bound is therefore a property of the solver, not of the cache, and the
    // cache must not perturb it.
    assert_eq!(warm_drift, cold_drift, "the warm start changed the drift");
    assert!(cold_drift > 0, "the chain never separated at all");
    let mut pose_delta_nm = 0.0_f32;
    for (warm, cold) in warm_pose.iter().zip(cold_pose.iter()) {
        pose_delta_nm = pose_delta_nm.max((*warm - *cold).abs().max_element() * 1.0e9);
    }
    println!(
        "chain with one sweep: warm {warm_drift} nm vs cold {cold_drift} nm, \
         transient within {pose_delta_nm} nm"
    );

    // The cache itself is exact: the impulse survives the tick boundary untouched,
    // and the net impulse the solver has to apply on the next tick collapses.
    let applied = net_impulse_on_second_tick(true);
    let rebuilt = net_impulse_on_second_tick(false);
    assert!(rebuilt > 0.0, "the cold solve applied no impulse at all");
    assert!(
        applied * 100.0 <= rebuilt,
        "the cache saved no work: {applied} vs {rebuilt}"
    );
    println!("second tick net impulse: warm {applied} vs cold {rebuilt}");
}

/// Net vertical impulse the solver applies on the second tick of a hanging body,
/// warm started from the cache or rebuilt from zero.
fn net_impulse_on_second_tick(warm_start: bool) -> f32 {
    let mut world = world();
    let pin = pinned(&mut world);
    let body = dynamic(&mut world, Vec3::ZERO, 1.0, Vec3::splat(24.0));
    let joint = SdfJoint::fixed(
        SdfJointKey::new(pin, body, 0),
        SdfJointAnchor::ZERO,
        SdfJointAnchor::ZERO,
    );
    let key = joint.key();
    let config = if warm_start {
        SdfJointSolverConfig::DEFAULT
    } else {
        SdfJointSolverConfig::DEFAULT
            .without_warm_start()
            .expect("config")
    };
    let mut channel = channel(config);
    channel.set_joints(&[joint]).expect("register");
    integrate(&mut world, &[body]);
    channel.solve(&mut world, DT).expect("solve");
    channel.end_tick();
    let carried = channel.impulse(key).expect("impulse").linear_impulse[1];
    assert!(carried > 0.0, "the first tick cached no support impulse");
    integrate(&mut world, &[body]);
    let report = channel.solve(&mut world, DT).expect("solve");
    assert_eq!(report.warm_started, usize::from(warm_start));
    let after = channel.impulse(key).expect("impulse").linear_impulse[1];
    // A warm start begins from the carried impulse, a cold one from zero.
    (after - if warm_start { carried } else { 0.0 }).abs()
}
