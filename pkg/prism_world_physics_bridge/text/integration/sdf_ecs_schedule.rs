//! Schedule-level evidence: physics really runs as a registered system, in the
//! declared order, and a misordered or uncommitted frame is detected instead of
//! silently simulating stale world data.

use prism_ecs::entity::Entity;
use prism_ecs::schedule::{IntoSystemConfigs, Schedule};
use prism_ecs::world::World;
use prism_world_physics_bridge::{
    install_physics_schedule, sdf_physics_commit_system, sdf_physics_step_system,
    sdf_physics_writeback_system, SdfBodyState, SdfColliderShape, SdfPhysicsCommitBarrier,
    SdfPhysicsConfig, SdfPhysicsFailure, SdfPhysicsRuntime, SdfPhysicsTickReport, SdfRigidBody,
    SdfSleepFlag,
};

/// Builds a world with one dynamic sphere under gravity.
fn sphere_world() -> (World, Entity) {
    let mut world = World::new();
    let sphere = world.spawn((
        SdfBodyState::at_rest([0.0, 1.0, 0.0]),
        SdfRigidBody {
            inv_mass: 1.0,
            inv_inertia: [1.0, 1.0, 1.0],
            linear_damping: 0.0,
            angular_damping: 0.0,
        },
        SdfColliderShape::sphere_batch(100),
        SdfSleepFlag::default(),
    ));
    (world, sphere)
}

/// Installs the barrier and the runtime.
fn install_resources(world: &mut World) -> bool {
    world.insert_resource(SdfPhysicsCommitBarrier::new());
    match SdfPhysicsRuntime::new(SdfPhysicsConfig::default()) {
        Ok(runtime) => {
            world.insert_resource(runtime);
            true
        }
        Err(_) => false,
    }
}

/// The most recent tick report.
fn report_of(world: &World) -> SdfPhysicsTickReport {
    match world.get_resource::<SdfPhysicsTickReport>() {
        Some(report) => *report,
        None => SdfPhysicsTickReport::default(),
    }
}

/// The sphere's state component.
fn sphere_state(world: &World, sphere: Entity) -> SdfBodyState {
    match world.get::<SdfBodyState>(sphere) {
        Some(state) => *state,
        None => SdfBodyState::default(),
    }
}

#[test]
fn installed_schedule_runs_physics_after_the_commit() {
    let (mut world, sphere) = sphere_world();
    assert!(install_resources(&mut world), "resources");
    let mut schedule = Schedule::new();
    install_physics_schedule(&mut schedule).add_systems(
        sdf_physics_commit_system.in_set(prism_world_physics_bridge::SdfPhysicsSet::Commit),
    );
    schedule.initialize(&mut world);

    let before = sphere_state(&world, sphere);
    schedule.run(&mut world);
    let report = report_of(&world);
    // Passing at all proves `Step` ran after `Commit`: the barrier refuses to
    // run the tick unless the commit for this very frame was published.
    assert_eq!(report.frame, 1, "the commit advanced the barrier once");
    assert_eq!(report.failure, None, "the tick must succeed");
    assert!(report.ran, "the schedule must run physics");
    assert_eq!(report.bodies, 1, "one body");
    assert_eq!(report.applied, 1, "one row written back");
    let after = sphere_state(&world, sphere);
    assert!(after.position[1] < before.position[1], "gravity applied");
    assert!(after.linear_velocity[1] < 0.0, "gravity integrated");
}

#[test]
fn schedule_without_a_commit_fails_closed() {
    let (mut world, sphere) = sphere_world();
    assert!(install_resources(&mut world), "resources");
    let mut schedule = Schedule::new();
    // Physics is installed, but nothing ever commits this frame.
    install_physics_schedule(&mut schedule);
    schedule.initialize(&mut world);
    let before = sphere_state(&world, sphere);
    schedule.run(&mut world);
    let report = report_of(&world);
    assert!(!report.ran, "physics must refuse to run");
    assert_eq!(report.applied, 0, "nothing may be written back");
    assert_eq!(
        report.failure,
        Some(SdfPhysicsFailure::OrderingViolation {
            frame: 0,
            committed: None,
        }),
        "the tick must report that it ran before the commit"
    );
    let after = sphere_state(&world, sphere);
    assert_eq!(
        after.position, before.position,
        "a rejected tick leaves the component untouched"
    );
}

#[test]
fn missing_barrier_resource_is_reported() {
    let (mut world, sphere) = sphere_world();
    // Deliberately no barrier: the host forgot the whole wiring.
    assert!(
        match SdfPhysicsRuntime::new(SdfPhysicsConfig::default()) {
            Ok(runtime) => {
                world.insert_resource(runtime);
                true
            }
            Err(_) => false,
        },
        "runtime"
    );
    let before = sphere_state(&world, sphere);
    sdf_physics_step_system(&mut world);
    sdf_physics_writeback_system(&mut world);
    let report = report_of(&world);
    assert!(!report.ran, "physics must refuse to run");
    assert_eq!(
        report.failure,
        Some(SdfPhysicsFailure::MissingCommitBarrier),
        "the tick must report the missing barrier"
    );
    assert_eq!(
        sphere_state(&world, sphere).position,
        before.position,
        "no write"
    );
}

#[test]
fn the_schedule_advances_one_frame_per_run() {
    let (mut world, sphere) = sphere_world();
    assert!(install_resources(&mut world), "resources");
    let mut schedule = Schedule::new();
    install_physics_schedule(&mut schedule).add_systems(
        sdf_physics_commit_system.in_set(prism_world_physics_bridge::SdfPhysicsSet::Commit),
    );
    schedule.initialize(&mut world);
    for expected in 1..=3u64 {
        schedule.run(&mut world);
        let report = report_of(&world);
        assert_eq!(report.frame, expected, "frame {expected}");
        assert_eq!(report.failure, None, "frame {expected} must succeed");
        assert_eq!(report.applied, 1, "frame {expected} must write back");
        assert!(
            world.get::<SdfBodyState>(sphere).is_some(),
            "frame {expected} must keep the sphere state"
        );
    }
}

/// A capsule dropped onto a static box runs the whole chain through the
/// schedule: extract, pair generation, solve, and write-back.
#[test]
fn installed_schedule_simulates_a_capsule_on_a_box() {
    let mut world = World::new();
    let ground = world.spawn((
        SdfBodyState::at_rest([0.0, 0.0, 0.0]),
        SdfRigidBody::immovable(),
        SdfColliderShape::oriented_box([400, 100, 400]),
        SdfSleepFlag::default(),
    ));
    let radius_m = 0.02f32;
    let capsule = world.spawn((
        SdfBodyState::at_rest([0.0, 0.5, 0.0]),
        SdfRigidBody {
            inv_mass: 1.0,
            // A capsule rolls about its own axis, so its inertia has to be the
            // real one rather than an arbitrary diagonal.
            inv_inertia: [1.0 / (0.5 * radius_m * radius_m); 3],
            linear_damping: 0.0,
            angular_damping: 0.0,
        },
        SdfColliderShape::capsule(100, 20),
        SdfSleepFlag::default(),
    ));
    assert!(install_resources(&mut world), "resources");
    let mut schedule = Schedule::new();
    install_physics_schedule(&mut schedule).add_systems(
        sdf_physics_commit_system.in_set(prism_world_physics_bridge::SdfPhysicsSet::Commit),
    );
    schedule.initialize(&mut world);

    let mut saw_contact = false;
    for frame in 1..=120u64 {
        schedule.run(&mut world);
        let report = report_of(&world);
        assert_eq!(report.failure, None, "frame {frame} failed");
        assert_eq!(report.frame, frame, "frame {frame} advanced the barrier");
        assert_eq!(report.bodies, 2, "frame {frame} extracted both bodies");
        assert_eq!(
            report.pairs, 1,
            "frame {frame} paired the capsule and the box"
        );
        assert_eq!(report.applied, 2, "frame {frame} wrote both bodies back");
        if report.contacts > 0 {
            saw_contact = true;
            assert!(
                report.support_evaluations > 0,
                "frame {frame} reported contacts without support evaluations"
            );
            assert!(
                report.support_evaluations <= 30,
                "frame {frame} spent {} support evaluations",
                report.support_evaluations
            );
        }
    }
    assert!(saw_contact, "the capsule never touched the box");
    assert!(
        world.get::<SdfBodyState>(capsule).is_some(),
        "the capsule lost its state component"
    );
    let state = world
        .get::<SdfBodyState>(capsule)
        .copied()
        .unwrap_or_default();
    // The box top is at 0.1 m and the capsule's surface radius is 0.02 m, so a
    // capsule with a horizontal axis rests 0.12 m above the ground.
    assert!(
        (state.position[1] - 0.12).abs() < 0.01,
        "the capsule settled at {} m, expected about 0.12 m",
        state.position[1]
    );
    assert!(
        state.position[1] < 0.5,
        "the capsule did not fall from its start height"
    );
    assert!(
        state.linear_velocity[1].abs() < 0.5,
        "the capsule is still falling at {} m/s",
        state.linear_velocity[1]
    );
    assert!(
        world.get::<SdfBodyState>(ground).is_some(),
        "the static body kept its state"
    );
}
