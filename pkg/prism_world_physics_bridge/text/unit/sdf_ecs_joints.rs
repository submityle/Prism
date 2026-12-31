//! Evidence for the ECS half of the joint channel.
//!
//! Each test drives the public systems, so the evidence is about the
//! integration rather than about a private helper:
//!
//! * a [`SdfJoint`] component is collected on the step, mapped to `BodyHandle`
//!   rank, and reported — and a fixed joint holds a hanging body at its anchor
//!   for a whole second of ticks;
//! * two joints over the same pair are distinguished by `slot`, not by entity;
//! * a joint whose endpoint is not a physics body fails the tick and writes
//!   nothing back, so no component moves;
//! * two replays of the same joint scene are bit-identical, which is the reason
//!   the key is a handle pair instead of an entity pair.

use prism_ecs::entity::Entity;
use prism_ecs::world::World;
use prism_world_physics_bridge::ecs::SdfJoint;
use prism_world_physics_bridge::{
    sdf_physics_commit_system, sdf_physics_step_system, sdf_physics_writeback_system, SdfBodyState,
    SdfBodyWriteback, SdfColliderShape, SdfJointAnchor, SdfJointKind, SdfPhysicsBudget,
    SdfPhysicsCommitBarrier, SdfPhysicsConfig, SdfPhysicsFailure, SdfPhysicsRuntime,
    SdfPhysicsTickReport, SdfRigidBody, SdfSleepFlag,
};

/// Fixed timestep of the tick under test.
const DT: f32 = 1.0 / 60.0;
/// Radius of every sphere body, in millimetres.
const RADIUS_MM: u32 = 100;
/// Length of the joint, in metres.
const LINK_M: f32 = 0.5;

/// One authored body, in the exact form the tests feed to the ECS.
struct Authored {
    position: [f32; 3],
    inv_mass: f32,
}

impl Authored {
    fn spawn_into(&self, world: &mut World) -> Entity {
        let rigid = if self.inv_mass == 0.0 {
            SdfRigidBody::immovable()
        } else {
            SdfRigidBody {
                inv_mass: self.inv_mass,
                inv_inertia: [1.0, 1.0, 1.0],
                linear_damping: 0.0,
                angular_damping: 0.0,
            }
        };
        world.spawn((
            SdfBodyState::at_rest(self.position),
            rigid,
            SdfColliderShape::sphere_batch(RADIUS_MM),
            SdfSleepFlag::default(),
        ))
    }
}

/// Installs the barrier and the runtime.
fn install(world: &mut World, config: SdfPhysicsConfig) {
    world.insert_resource(SdfPhysicsCommitBarrier::new());
    match SdfPhysicsRuntime::new(config) {
        Ok(runtime) => {
            world.insert_resource(runtime);
        }
        Err(error) => panic!("runtime rejected: {error}"),
    }
}

/// A config with gravity pointing down `-Y` and no deactivation.
fn config() -> SdfPhysicsConfig {
    SdfPhysicsConfig {
        gravity: [0.0, -9.81, 0.0],
        sleep: prism_world_physics_bridge::SdfSleepConfig::disabled(),
        ..SdfPhysicsConfig::default()
    }
}

/// Runs one frame: commit, step, write back.
fn frame(world: &mut World) -> SdfPhysicsTickReport {
    sdf_physics_commit_system(world);
    sdf_physics_step_system(world);
    sdf_physics_writeback_system(world);
    match world.get_resource::<SdfPhysicsTickReport>() {
        Some(report) => *report,
        None => SdfPhysicsTickReport::default(),
    }
}

/// The state component of one entity.
fn state_of(world: &World, entity: Entity) -> SdfBodyState {
    match world.get::<SdfBodyState>(entity) {
        Some(state) => *state,
        None => SdfBodyState::default(),
    }
}

/// A pin at the origin and one hanging body, joined by a fixed joint.
fn hanging_scene(config: SdfPhysicsConfig, gap_m: f32) -> (World, Entity, Entity) {
    let mut world = World::new();
    install(&mut world, config);
    let pin = Authored {
        position: [0.0, 0.0, 0.0],
        inv_mass: 0.0,
    }
    .spawn_into(&mut world);
    let body = Authored {
        position: [0.0, -LINK_M, 0.0],
        inv_mass: 1.0,
    }
    .spawn_into(&mut world);
    // The joint sits on its own entity: it names the two bodies instead of
    // carrying their state, so a joint can be added and removed without
    // touching either body.
    world.spawn(SdfJoint::new(
        pin,
        body,
        0,
        SdfJointKind::Fixed,
        SdfJointAnchor::from_millimetres([0, 0, 0]),
        SdfJointAnchor::from_millimetres([0, (gap_m * 1_000.0) as i32, 0]),
    ));
    (world, pin, body)
}

#[test]
fn a_fixed_joint_component_holds_a_hanging_body() {
    let (mut world, pin, body) = hanging_scene(config(), LINK_M);
    let mut joints = 0;
    for _ in 0..60 {
        let report = frame(&mut world);
        assert_eq!(report.failure, None, "the tick failed");
        joints = report.joints;
    }
    assert_eq!(joints, 1, "the joint was not collected");
    let state = state_of(&world, body);
    // Free fall for one second would drop the body by ~4.9 m; the joint holds it
    // within a micrometre of its authored pose.
    let drift = (state.position[1] + LINK_M).abs();
    assert!(
        drift < 1.0e-5,
        "the fixed joint let the body fall: {drift} m"
    );
    let pin_state = state_of(&world, pin);
    assert_eq!(pin_state.position, [0.0, 0.0, 0.0], "the pin moved");
    println!("fixed joint: y drift {drift} m over 60 ticks");
}

#[test]
fn two_joints_over_the_same_pair_are_separated_by_slot() {
    let (mut world, pin, body) = hanging_scene(config(), LINK_M);
    // A second joint over the very same pair: same bodies, different slot.
    world.spawn(SdfJoint::new(
        body,
        pin,
        1,
        SdfJointKind::Fixed,
        SdfJointAnchor::from_millimetres([0, 500, 0]),
        SdfJointAnchor::from_millimetres([0, 0, 0]),
    ));
    let report = frame(&mut world);
    assert_eq!(report.failure, None, "the tick failed");
    assert_eq!(report.joints, 2, "the second joint was dropped");
    for _ in 0..59 {
        assert_eq!(frame(&mut world).joints, 2, "a joint disappeared");
    }
    let drift = (state_of(&world, body).position[1] + LINK_M).abs();
    assert!(drift < 1.0e-5, "two joints did not hold: {drift} m");
}

#[test]
fn a_joint_naming_a_non_physics_entity_fails_the_tick_and_writes_nothing() {
    let mut world = World::new();
    install(&mut world, config());
    let pin = Authored {
        position: [0.0, 0.0, 0.0],
        inv_mass: 0.0,
    }
    .spawn_into(&mut world);
    let body = Authored {
        position: [0.0, -LINK_M, 0.0],
        inv_mass: 1.0,
    }
    .spawn_into(&mut world);
    // An entity with no physics components at all.
    let ghost = world.spawn(prism_world_physics_bridge::SdfSleepFlag::default());
    world.spawn(SdfJoint::new(
        pin,
        ghost,
        0,
        SdfJointKind::Fixed,
        SdfJointAnchor::ZERO,
        SdfJointAnchor::ZERO,
    ));
    let before = state_of(&world, body);
    let report = frame(&mut world);
    assert_eq!(
        report.failure,
        Some(SdfPhysicsFailure::JointBodyMissing { entity: ghost }),
        "the tick did not reject the unmapped joint body"
    );
    assert_eq!(report.applied, 0, "a failed tick wrote back");
    let after = state_of(&world, body);
    assert_eq!(after.position, before.position, "a component moved");
    assert_eq!(
        after.linear_velocity, before.linear_velocity,
        "a velocity changed"
    );
}

#[test]
fn two_replays_of_a_joint_scene_are_bit_identical() {
    let run = || {
        let (mut world, _, body) = hanging_scene(config(), LINK_M);
        let mut rows: Vec<SdfBodyWriteback> = Vec::new();
        for _ in 0..30 {
            let report = frame(&mut world);
            assert_eq!(report.failure, None, "the tick failed");
            if let Some(runtime) = world.get_resource::<SdfPhysicsRuntime>() {
                rows.clear();
                rows.extend(runtime.writeback().iter().copied());
            }
            let state = state_of(&world, body);
            for value in state.position.iter().chain(state.linear_velocity.iter()) {
                assert!(
                    value.is_finite(),
                    "a non-finite value reached the component"
                );
            }
        }
        (rows, state_of(&world, body))
    };
    let (first_rows, first_state) = run();
    let (second_rows, second_state) = run();
    assert_eq!(first_rows.len(), second_rows.len(), "row count");
    for (index, (left, right)) in first_rows.iter().zip(second_rows.iter()).enumerate() {
        assert_eq!(left.entity, right.entity, "row {index} entity");
        for axis in 0..3 {
            assert_eq!(
                left.position[axis].to_bits(),
                right.position[axis].to_bits(),
                "row {index} position {axis}"
            );
            assert_eq!(
                left.linear_velocity[axis].to_bits(),
                right.linear_velocity[axis].to_bits(),
                "row {index} velocity {axis}"
            );
        }
    }
    for axis in 0..3 {
        assert_eq!(
            first_state.position[axis].to_bits(),
            second_state.position[axis].to_bits(),
            "final position {axis}"
        );
    }
}

/// The joint budget is unchanged by the extra channel: an ECS tick with joints
/// still charges only the contact work it charged without them.
#[test]
fn a_joint_does_not_consume_the_contact_work_budget() {
    let (mut world, _, _) = hanging_scene(config(), LINK_M);
    let report = frame(&mut world);
    assert_eq!(report.failure, None, "the tick failed");
    assert_eq!(report.joints, 1, "the joint was not collected");
    // The scene has one static and one dynamic sphere, far enough apart that the
    // pair channel generates no contact, so contact work is exactly zero.
    assert_eq!(report.contacts, 0, "the scene generated a contact");
    assert_eq!(report.work, 0, "the joint charged the contact work budget");
    assert_eq!(
        SdfPhysicsConfig::default().budget.max_work,
        SdfPhysicsBudget::default().max_work,
        "the joint channel must not raise the contact work ceiling"
    );
}
