//! Evidence for the ECS physics integration.
//!
//! Every test here drives the public systems, so the evidence is about the
//! integration and not about a private helper:
//!
//! * the empty scene takes the zero-cost path and grows none of the runtime's
//!   buffers;
//! * extraction is independent of entity registration order;
//! * an ECS tick and a hand-written library tick produce bit-identical poses and
//!   velocities;
//! * a resting body falls asleep on a named tick and wakes on an authored
//!   impulse;
//! * each of the four ceilings, lowered by one, rejects the tick and leaves every
//!   component bit-identical;
//! * two replays of the same scene are bit-identical.

use glam::{Quat, Vec3};
use prism_ecs::component::Component;
use prism_ecs::entity::Entity;
use prism_ecs::world::World;
use prism_physics_core::{BodyDesc, BodyHandle, MassProperties, PhysicsWorld, WorldConfig};
use prism_world_physics_bridge::{
    sdf_physics_commit_system, sdf_physics_step_system, sdf_physics_writeback_system, SdfBodyState,
    SdfBodyWriteback, SdfColliderShape, SdfContactCache, SdfExtractPass, SdfExtractedBody,
    SdfPairBatchLimits, SdfPairContactBatch, SdfPairDescriptor, SdfPairShape, SdfPhysicsBudget,
    SdfPhysicsBudgetKind, SdfPhysicsCommitBarrier, SdfPhysicsConfig, SdfPhysicsFailure,
    SdfPhysicsRuntime, SdfPhysicsTickReport, SdfRigidBody, SdfSleepFlag,
};

/// Fixed timestep of the tick under test.
const DT: f32 = 1.0 / 60.0;
/// Radius of every sphere body, in millimetres.
const RADIUS_MM: u32 = 100;
/// Half extent of the static ground box, in millimetres.
const GROUND_HALF: [u32; 3] = [2_000, 100, 2_000];
/// Penetration the sleeping sphere rests with, in metres.
///
/// It is below the solver slop, so the solver applies no correction and the
/// quiet predicate sees a constant penetration instead of a shrinking one.
const REST_PENETRATION: f32 = 5.0e-4;

/// A component that carries no physics meaning.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Marker;

impl Component for Marker {}

/// One authored body, in the exact form the tests feed to the ECS.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Authored {
    position: [f32; 3],
    velocity: [f32; 3],
    shape: SdfColliderShape,
    inv_mass: f32,
    immovable: bool,
}

impl Authored {
    const fn dynamic(position: [f32; 3], shape: SdfColliderShape) -> Self {
        Self {
            position,
            velocity: [0.0, 0.0, 0.0],
            shape,
            inv_mass: 1.0,
            immovable: false,
        }
    }

    const fn ground() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            velocity: [0.0, 0.0, 0.0],
            shape: SdfColliderShape::oriented_box(GROUND_HALF),
            inv_mass: 0.0,
            immovable: true,
        }
    }

    fn spawn_into(self, world: &mut World) -> Entity {
        let rigid = if self.immovable {
            SdfRigidBody::immovable()
        } else {
            SdfRigidBody {
                inv_mass: self.inv_mass,
                inv_inertia: [1.0, 1.0, 1.0],
                linear_damping: 0.0,
                angular_damping: 0.0,
            }
        };
        let mut state = SdfBodyState::at_rest(self.position);
        state.linear_velocity = self.velocity;
        world.spawn((state, rigid, self.shape, SdfSleepFlag::default()))
    }
}

/// Installs the barrier and the runtime, returning `false` if the config was
/// rejected.
fn install(world: &mut World, config: SdfPhysicsConfig) -> bool {
    world.insert_resource(SdfPhysicsCommitBarrier::new());
    match SdfPhysicsRuntime::new(config) {
        Ok(runtime) => {
            world.insert_resource(runtime);
            true
        }
        Err(_) => false,
    }
}

/// Runs one frame: commit, step, write back.
fn frame(world: &mut World) -> SdfPhysicsTickReport {
    sdf_physics_commit_system(world);
    sdf_physics_step_system(world);
    sdf_physics_writeback_system(world);
    report_of(world)
}

/// The most recent tick report.
fn report_of(world: &World) -> SdfPhysicsTickReport {
    match world.get_resource::<SdfPhysicsTickReport>() {
        Some(report) => *report,
        None => SdfPhysicsTickReport::default(),
    }
}

/// The write-back table of the most recent tick.
fn rows_of(world: &World) -> Vec<SdfBodyWriteback> {
    match world.get_resource::<SdfPhysicsRuntime>() {
        Some(runtime) => runtime.writeback().to_vec(),
        None => Vec::new(),
    }
}

/// The state component of one entity.
fn state_of(world: &World, entity: Entity) -> SdfBodyState {
    match world.get::<SdfBodyState>(entity) {
        Some(state) => *state,
        None => SdfBodyState::default(),
    }
}

/// The sleep flag of one entity.
fn flag_of(world: &World, entity: Entity) -> SdfSleepFlag {
    match world.get::<SdfSleepFlag>(entity) {
        Some(flag) => *flag,
        None => SdfSleepFlag::default(),
    }
}

/// Asserts two float triples are bit-identical.
fn assert_bits_eq(left: [f32; 3], right: [f32; 3], context: &str) {
    for axis in 0..3 {
        assert_eq!(
            left[axis].to_bits(),
            right[axis].to_bits(),
            "{context}: component {axis} differs"
        );
    }
}

/// Asserts two float quaternions are bit-identical.
fn assert_quat_bits_eq(left: [f32; 4], right: [f32; 4], context: &str) {
    for axis in 0..4 {
        assert_eq!(
            left[axis].to_bits(),
            right[axis].to_bits(),
            "{context}: component {axis} differs"
        );
    }
}

/// Asserts two write-back tables are bit-identical.
fn assert_rows_eq(left: &[SdfBodyWriteback], right: &[SdfBodyWriteback]) {
    assert_eq!(left.len(), right.len(), "row count");
    for (index, (a, b)) in left.iter().zip(right.iter()).enumerate() {
        assert_eq!(a.entity, b.entity, "row {index} entity");
        assert_bits_eq(a.position, b.position, &format!("row {index} position"));
        assert_quat_bits_eq(
            a.orientation,
            b.orientation,
            &format!("row {index} orientation"),
        );
        assert_bits_eq(
            a.linear_velocity,
            b.linear_velocity,
            &format!("row {index} linear velocity"),
        );
        assert_bits_eq(
            a.angular_velocity,
            b.angular_velocity,
            &format!("row {index} angular velocity"),
        );
        assert_eq!(a.sleeping, b.sleeping, "row {index} sleeping");
    }
}

/// Asserts two extraction results carry the same canonical body sequence.
fn assert_extracted_eq(left: &[SdfExtractedBody], right: &[SdfExtractedBody]) {
    assert_eq!(left.len(), right.len(), "extracted body count");
    for (index, (a, b)) in left.iter().zip(right.iter()).enumerate() {
        assert_eq!(a.shape, b.shape, "body {index} shape");
        assert_eq!(
            a.rigid.inv_mass.to_bits(),
            b.rigid.inv_mass.to_bits(),
            "body {index} inverse mass"
        );
        assert_bits_eq(a.rigid.inv_inertia, b.rigid.inv_inertia, "inv inertia");
        assert_bits_eq(a.state.position, b.state.position, "extracted position");
        assert_quat_bits_eq(
            a.state.orientation,
            b.state.orientation,
            "extracted orientation",
        );
        assert_bits_eq(
            a.state.linear_velocity,
            b.state.linear_velocity,
            "extracted velocity",
        );
        assert_bits_eq(
            a.state.angular_velocity,
            b.state.angular_velocity,
            "extracted angular velocity",
        );
    }
}

/// The canonical ordering the extractor produced, as authored indices.
fn authored_order(world: &World, entities: &[Entity]) -> Vec<usize> {
    rows_of(world)
        .iter()
        .filter_map(|row| entities.iter().position(|entity| *entity == row.entity))
        .collect()
}

/// A hand-written library tick that mirrors the runtime's own sequence.
///
/// This is the reference the ECS path is compared against: same bodies in the
/// same canonical order, same semi-implicit gravity step, same pairs, same cache
/// settings, same call order.
fn direct_tick(
    config: &SdfPhysicsConfig,
    bodies: &[Authored],
    order: &[usize],
) -> Option<(PhysicsWorld, Vec<BodyHandle>)> {
    let gravity = Vec3::from_array(config.gravity);
    let mut world = PhysicsWorld::new(WorldConfig::with_gravity(gravity));
    let mut handles = Vec::with_capacity(order.len());
    for index in order {
        let body = bodies[*index];
        let integrated_velocity = Vec3::from_array(body.velocity) + gravity * config.dt;
        let integrated_position = Vec3::from_array(body.position) + integrated_velocity * config.dt;
        let mut description = if body.immovable {
            BodyDesc::static_at(Vec3::from_array(body.position))
        } else {
            BodyDesc::dynamic_at(integrated_position).with_mass_properties(MassProperties {
                inv_mass: body.inv_mass,
                inv_inertia: Vec3::ONE,
            })
        };
        if !body.immovable {
            description.position = integrated_position;
            description.linear_velocity = integrated_velocity;
        }
        description.orientation = Quat::IDENTITY;
        description.angular_velocity = Vec3::ZERO;
        description.linear_damping = 0.0;
        description.angular_damping = 0.0;
        handles.push(world.spawn(description));
    }

    let mut pairs = Vec::new();
    for left in 0..order.len() {
        for right in (left + 1)..order.len() {
            let first = bodies[order[left]];
            let second = bodies[order[right]];
            if first.immovable && second.immovable {
                continue;
            }
            pairs.push(SdfPairDescriptor {
                body_a: handles[left],
                body_b: handles[right],
                shape_a: pair_shape(first.shape),
                shape_b: pair_shape(second.shape),
            });
        }
    }

    let mut cache = SdfContactCache::new(config.limits, config.solver, config.material).ok()?;
    cache.set_sleep_config(config.sleep).ok()?;
    cache.begin_tick().ok()?;
    if !pairs.is_empty() {
        let limits =
            SdfPairBatchLimits::new(pairs.len(), 4, config.limits.max_contacts, 30, usize::MAX);
        let mut batch = SdfPairContactBatch::new(&pairs, None, limits).ok()?;
        cache.generate_pairs(&mut batch, &world).ok()?;
    }
    cache.solve(&mut world, config.dt).ok()?;
    cache.end_tick().ok()?;
    Some((world, handles))
}

/// Maps an ECS shape onto the bridge's pair shape.
fn pair_shape(shape: SdfColliderShape) -> SdfPairShape {
    match shape {
        SdfColliderShape::OrientedBox { half_extents_mm } => SdfPairShape::Box { half_extents_mm },
        SdfColliderShape::SphereBatch { radius_mm } => SdfPairShape::Sphere { radius_mm },
        SdfColliderShape::Capsule {
            half_segment_mm,
            radius_mm,
        } => SdfPairShape::Capsule {
            half_segment_mm,
            radius_mm,
        },
    }
}

/// Two bodies that touch: a static ground box and a sphere resting on it with
/// a sub-slop penetration, so every tick produces exactly one contact and the
/// solver never corrects the penetration.
fn resting_bodies() -> Vec<Authored> {
    let ground_top = GROUND_HALF[1] as f32 / 1_000.0;
    let sphere_center = ground_top - REST_PENETRATION + RADIUS_MM as f32 / 1_000.0;
    vec![
        Authored::dynamic(
            [0.0, sphere_center, 0.0],
            SdfColliderShape::sphere_batch(RADIUS_MM),
        ),
        Authored::ground(),
    ]
}

/// Three bodies: two dynamic spheres above one static ground box.
fn stack_bodies() -> Vec<Authored> {
    vec![
        Authored::dynamic([0.0, 0.3, 0.0], SdfColliderShape::sphere_batch(RADIUS_MM)),
        Authored::dynamic([0.4, 0.5, 0.0], SdfColliderShape::sphere_batch(RADIUS_MM)),
        Authored::ground(),
    ]
}

#[test]
fn empty_scene_takes_the_zero_cost_path() {
    let mut world = World::new();
    // A non-physics entity proves the extractor looks at components, not at the
    // entity count alone.
    let marker = world.spawn((Marker,));
    assert!(world.get::<Marker>(marker).is_some(), "marker must exist");
    assert!(install(&mut world, SdfPhysicsConfig::default()), "config");
    let before = match world.get_resource::<SdfPhysicsRuntime>() {
        Some(runtime) => runtime.capacities(),
        None => return,
    };
    let entity_count = world.entity_count();

    for expected_frame in 1..=64u64 {
        let report = frame(&mut world);
        assert!(!report.ran, "an empty scene must not run the pipeline");
        assert_eq!(report.failure, None, "an empty scene must not fail");
        assert_eq!(report.frame, expected_frame, "frame counter");
        assert_eq!(report.bodies, 0, "bodies");
        assert_eq!(report.pairs, 0, "pairs");
        assert_eq!(report.contacts, 0, "contacts");
        assert_eq!(report.queries, 0, "queries");
        assert_eq!(report.work, 0, "work");
        assert_eq!(report.applied, 0, "applied");
        assert_eq!(report.rebuilds, 0, "no mirror may be built");
        let Some(runtime) = world.get_resource::<SdfPhysicsRuntime>() else {
            return;
        };
        assert_eq!(runtime.body_count(), 0, "no body may be tracked");
        assert_eq!(runtime.world().bodies.len(), 0, "no mirror body");
        assert_eq!(runtime.writeback().len(), 0, "no write-back row");
        assert_eq!(
            runtime.capacities(),
            before,
            "no runtime buffer may grow on an empty frame"
        );
    }
    assert_eq!(
        world.entity_count(),
        entity_count,
        "no entity may be created"
    );
    assert!(world.get::<Marker>(marker).is_some(), "marker untouched");
}

#[test]
fn extract_is_registration_order_independent() {
    let bodies = stack_bodies();
    let mut forwards = World::new();
    let mut entities_forwards = Vec::new();
    for body in &bodies {
        entities_forwards.push(body.spawn_into(&mut forwards));
    }
    let mut backwards = World::new();
    backwards.spawn((Marker,));
    let mut entities_backwards = Vec::new();
    for body in bodies.iter().rev() {
        entities_backwards.push(body.spawn_into(&mut backwards));
    }
    assert_ne!(
        entities_forwards[0], entities_backwards[2],
        "the two worlds must register the same body at different entities"
    );

    let mut pass = SdfExtractPass::new();
    let mut left = Vec::new();
    let mut right = Vec::new();
    assert!(
        pass.run(&mut forwards, &mut left).is_ok(),
        "extraction must accept valid bodies"
    );
    assert!(
        pass.run(&mut backwards, &mut right).is_ok(),
        "extraction must accept valid bodies"
    );
    assert_extracted_eq(&left, &right);
    // The canonical order is by value, not by entity, so both worlds must place
    // the body at the origin first regardless of when it was registered.
    assert_eq!(left.len(), 3, "all three bodies extracted");
    assert_eq!(
        left.first().map(|body| body.shape),
        Some(SdfColliderShape::oriented_box(GROUND_HALF)),
        "the body at the origin sorts first"
    );
    assert_eq!(
        left.first().map(|body| body.state.position),
        Some([0.0, 0.0, 0.0]),
        "canonical order starts at the origin"
    );
}

#[test]
fn ecs_tick_matches_the_direct_library_tick_bit_for_bit() {
    let config = SdfPhysicsConfig::default();
    let bodies = stack_bodies();
    let mut world = World::new();
    let mut entities = Vec::new();
    for body in &bodies {
        entities.push(body.spawn_into(&mut world));
    }
    assert!(install(&mut world, config), "config");

    let report = frame(&mut world);
    assert_eq!(report.failure, None, "the tick must succeed");
    assert!(report.ran, "the tick must run");
    assert_eq!(report.bodies, 3, "three bodies");
    assert_eq!(report.pairs, 3, "three unordered movable pairs");
    assert_eq!(report.applied, 3, "three rows applied");

    let order = authored_order(&world, &entities);
    assert_eq!(order.len(), 3, "the order must cover every body");
    let direct_tick = direct_tick(&config, &bodies, &order);
    assert!(
        direct_tick.is_some(),
        "the direct library tick must succeed"
    );
    let Some((direct, direct_handles)) = direct_tick else {
        return;
    };
    let rows = rows_of(&world);
    assert_eq!(rows.len(), 3, "three write-back rows");
    // The mirror assigns handles in canonical order, so row `i` must match
    // handle `i` of the reference world exactly.
    let runtime = world.get_resource::<SdfPhysicsRuntime>();
    assert!(runtime.is_some(), "the runtime must be installed");
    let Some(runtime) = runtime else {
        return;
    };
    let mirror = runtime.world();
    for (rank, row) in rows.iter().enumerate() {
        let handle = direct_handles.get(rank).copied();
        assert!(
            handle.is_some(),
            "the reference world must own handle {rank}"
        );
        let Some(handle) = handle else {
            return;
        };
        let position = direct.bodies.position(handle);
        assert!(position.is_some(), "reference position {rank}");
        let Some(position) = position else {
            return;
        };
        let velocity = direct.bodies.linear_velocity(handle);
        assert!(velocity.is_some(), "reference velocity {rank}");
        let Some(velocity) = velocity else {
            return;
        };
        assert_bits_eq(row.position, position.to_array(), "position vs direct");
        assert_bits_eq(
            row.linear_velocity,
            velocity.to_array(),
            "velocity vs direct",
        );
        // The ECS mirror must hold the same value the row carries.
        let mirror_position = mirror.bodies.position(handle);
        assert!(mirror_position.is_some(), "mirror position {rank}");
        let Some(mirror_position) = mirror_position else {
            return;
        };
        assert_bits_eq(
            row.position,
            mirror_position.to_array(),
            "row vs mirror position",
        );
    }
}

#[test]
fn resting_body_sleeps_on_tick_thirty_and_wakes_on_impulse() {
    // No gravity: the sphere must start already quiet, so the sleep tick is a
    // property of the tick counter and not of an integration transient.
    let config = SdfPhysicsConfig {
        gravity: [0.0, 0.0, 0.0],
        ..SdfPhysicsConfig::default()
    };
    assert!(config.sleep.enabled, "sleep must be enabled");
    assert_eq!(config.sleep.quiet_ticks, 30, "documented quiet window");

    let bodies = resting_bodies();
    let mut world = World::new();
    let sphere = bodies[0].spawn_into(&mut world);
    let ground = bodies[1].spawn_into(&mut world);
    assert!(world.get::<SdfBodyState>(ground).is_some(), "ground state");
    assert!(install(&mut world, config), "config");

    for tick in 1..30u64 {
        let report = frame(&mut world);
        assert_eq!(report.failure, None, "tick {tick} must not fail");
        assert_eq!(report.sleeping, 0, "tick {tick}: nothing may sleep yet");
        assert!(!flag_of(&world, sphere).sleeping, "tick {tick} flag");
    }
    let before = state_of(&world, sphere);
    let report = frame(&mut world);
    assert_eq!(report.failure, None, "tick 30 must not fail");
    assert_eq!(report.fell_asleep, 1, "tick 30 puts the sphere to sleep");
    assert_eq!(report.sleeping, 1, "tick 30: one sleeping body");
    assert_eq!(
        report.quiet_ticks_max, 30,
        "the quiet counter reaches the window"
    );
    assert!(
        flag_of(&world, sphere).sleeping,
        "the flag must be written back"
    );
    let asleep = state_of(&world, sphere);
    assert_bits_eq(
        asleep.position,
        before.position,
        "a sleeping body keeps its pose",
    );
    assert_eq!(
        asleep.linear_velocity,
        [0.0, 0.0, 0.0],
        "a sleeping body is frozen"
    );

    // Wake it with an authored impulse: a host sets a velocity above the wake
    // threshold (`wake_speed_m_s == 0.05`).
    {
        let mut state = world.get_mut::<SdfBodyState>(sphere);
        assert!(state.is_some(), "the sphere state must be writable");
        if let Some(state) = state.as_mut() {
            state.linear_velocity = [0.5, 0.0, 0.0];
        }
    }
    let report = frame(&mut world);
    assert_eq!(report.failure, None, "the wake tick must not fail");
    assert_eq!(report.woke, 1, "the impulse must wake exactly one body");
    assert_eq!(report.sleeping, 0, "nothing may stay asleep");
    assert_eq!(
        report.fell_asleep, 0,
        "a woken body must not sleep in the same tick"
    );
    assert!(
        !flag_of(&world, sphere).sleeping,
        "the flag must be cleared"
    );
    let awake = state_of(&world, sphere);
    assert_bits_eq(
        awake.linear_velocity,
        [0.5, 0.0, 0.0],
        "the authored velocity survives",
    );
    // The wake happens inside the solve, after the integration step of this
    // tick, so the body starts moving on the next tick.
    assert_bits_eq(
        awake.position,
        asleep.position,
        "the wake tick keeps the pose",
    );
    let report = frame(&mut world);
    assert_eq!(report.failure, None, "the first awake tick must not fail");
    let moving = state_of(&world, sphere);
    assert!(
        moving.position[0] > asleep.position[0],
        "an awake body must integrate its authored velocity"
    );
    assert!(
        (moving.position[0] - (asleep.position[0] + 0.5 * DT)).abs() < 1.0e-6,
        "the body must move by velocity times the fixed step"
    );
}

#[test]
fn every_budget_lowered_by_one_rejects_before_any_write() {
    let reference = SdfPhysicsConfig::default();
    let bodies = resting_bodies();

    // Measure the four costs of one successful tick.
    let mut measured_world = World::new();
    let mut measured_entities = Vec::new();
    for body in &bodies {
        measured_entities.push(body.spawn_into(&mut measured_world));
    }
    assert!(install(&mut measured_world, reference), "config");
    let measured = frame(&mut measured_world);
    assert_eq!(measured.failure, None, "the reference tick must succeed");
    assert!(measured.bodies > 0, "bodies measured");
    assert!(measured.contacts > 0, "contacts measured");
    assert!(measured.queries > 0, "queries measured");
    assert!(measured.work > 0, "work measured");

    let cases = [
        (
            SdfPhysicsBudgetKind::Bodies,
            SdfPhysicsBudget {
                max_bodies: measured.bodies as u64 - 1,
                ..SdfPhysicsBudget::default()
            },
        ),
        (
            SdfPhysicsBudgetKind::Contacts,
            SdfPhysicsBudget {
                max_contacts: measured.contacts as u64 - 1,
                ..SdfPhysicsBudget::default()
            },
        ),
        (
            SdfPhysicsBudgetKind::Queries,
            SdfPhysicsBudget {
                max_queries: measured.queries - 1,
                ..SdfPhysicsBudget::default()
            },
        ),
        (
            SdfPhysicsBudgetKind::Work,
            SdfPhysicsBudget {
                max_work: measured.work - 1,
                ..SdfPhysicsBudget::default()
            },
        ),
    ];

    for (kind, budget) in cases {
        let config = SdfPhysicsConfig {
            budget,
            ..reference
        };
        let mut world = World::new();
        let mut entities = Vec::new();
        for body in &bodies {
            entities.push(body.spawn_into(&mut world));
        }
        let before: Vec<SdfBodyState> = entities.iter().map(|e| state_of(&world, *e)).collect();
        assert!(install(&mut world, config), "config for {kind:?}");
        let report = frame(&mut world);
        assert!(!report.ran, "{kind:?}: the tick must not run");
        assert_eq!(report.applied, 0, "{kind:?}: nothing may be applied");
        assert!(
            rows_of(&world).is_empty(),
            "{kind:?}: the write-back table must stay empty"
        );
        assert!(
            matches!(
                report.failure,
                Some(SdfPhysicsFailure::BudgetExceeded { kind: reported, .. }) if reported == kind
            ),
            "{kind:?}: expected a budget failure, got {:?}",
            report.failure
        );
        if let Some(SdfPhysicsFailure::BudgetExceeded {
            required, limit, ..
        }) = report.failure
        {
            assert!(required > limit, "{kind:?}: {required} > {limit}");
        }
        for (entity, expected) in entities.iter().zip(before.iter()) {
            let actual = state_of(&world, *entity);
            assert_bits_eq(actual.position, expected.position, "rejected position");
            assert_bits_eq(
                actual.linear_velocity,
                expected.linear_velocity,
                "rejected velocity",
            );
            assert_quat_bits_eq(
                actual.orientation,
                expected.orientation,
                "rejected orientation",
            );
        }
    }
}

#[test]
fn replaying_the_same_scene_is_bit_identical() {
    let bodies = stack_bodies();
    let mut runs = Vec::new();
    for _ in 0..2 {
        let mut world = World::new();
        for body in &bodies {
            body.spawn_into(&mut world);
        }
        assert!(install(&mut world, SdfPhysicsConfig::default()), "config");
        let mut reports = Vec::new();
        for _ in 0..8 {
            reports.push(frame(&mut world));
        }
        runs.push((reports, rows_of(&world)));
    }
    assert_eq!(runs.len(), 2, "two runs");
    assert_eq!(runs[0].0.len(), 8, "eight ticks per run");
    assert_eq!(runs[0].0, runs[1].0, "tick reports must match");
    assert_rows_eq(&runs[0].1, &runs[1].1);
}

#[test]
fn a_rejected_runtime_config_is_reported_and_never_installed() {
    let mut world = World::new();
    let config = SdfPhysicsConfig {
        dt: 0.0,
        ..SdfPhysicsConfig::default()
    };
    assert!(
        !install(&mut world, config),
        "a zero timestep must be rejected"
    );
    assert!(
        world.get_resource::<SdfPhysicsRuntime>().is_none(),
        "no runtime"
    );
    let report = frame(&mut world);
    assert_eq!(
        report.failure,
        Some(SdfPhysicsFailure::NotInitialized),
        "the step must report the missing runtime instead of panicking"
    );
    assert!(!report.ran, "nothing ran");
}

#[test]
fn dt_constant_matches_the_default_config() {
    assert_eq!(
        SdfPhysicsConfig::default().dt,
        DT,
        "the fixed timestep the tests integrate with"
    );
}

#[path = "sdf_ecs_substeps.rs"]
mod sdf_ecs_substeps;
