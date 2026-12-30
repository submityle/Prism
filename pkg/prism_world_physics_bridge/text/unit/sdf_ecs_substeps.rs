//! Evidence that one frame of N sub-steps is N complete physics steps.
//!
//! The scheduler cannot name this crate (the dependency edge runs the other
//! way), so the integration is proved through the public systems exactly as a
//! host drives them:
//!
//! * a two-sub-step frame runs physics twice, writes its results back once per
//!   sub-step, and reports a consecutive ledger;
//! * a one-sub-step frame is bit-identical to the historical single-step tick;
//! * one frame of two sub-steps is bit-identical to two frames of one;
//! * a duplicate or skipped sub-step is refused, and a refused sub-step leaves
//!   every component untouched;
//! * the sub-step, contact and work ceilings each reject before any write;
//! * an abandoned frame is counted and cannot be silently overwritten;
//! * replaying the same sub-step sequence is bit-identical.
use prism_ecs::entity::Entity;
use prism_ecs::world::World;
use prism_world_physics_bridge::{
    sdf_physics_commit_frame, sdf_physics_commit_system, sdf_physics_step_system,
    sdf_physics_writeback_system, SdfBarrierError, SdfBodyState, SdfBodyWriteback,
    SdfColliderShape, SdfPhysicsBudget, SdfPhysicsBudgetKind, SdfPhysicsCommitBarrier,
    SdfPhysicsConfig, SdfPhysicsFailure, SdfPhysicsTickReport, SdfRigidBody, SdfSleepFlag,
    SdfSubStepId, SdfSubStepTicket,
};

/// One fixed step of the tick under test, in nanoseconds.
const STEP_NANOS: u64 = 16_666_666;
/// Radius of the dynamic sphere, in millimetres.
const RADIUS_MM: u32 = 100;
/// Half extent of the static ground box, in millimetres.
const GROUND_HALF: [u32; 3] = [2_000, 100, 2_000];
/// Height of the sphere centre that penetrates the ground top by one centimetre.
const PENETRATING_Y: f32 = 0.19;

/// Builds a configuration with `budget`.
fn config_with(budget: SdfPhysicsBudget) -> SdfPhysicsConfig {
    SdfPhysicsConfig {
        budget,
        ..SdfPhysicsConfig::default()
    }
}

/// Spawns one body and returns its entity.
fn spawn_body(
    world: &mut World,
    position: [f32; 3],
    shape: SdfColliderShape,
    immovable: bool,
) -> Entity {
    let rigid = if immovable {
        SdfRigidBody::immovable()
    } else {
        SdfRigidBody {
            inv_mass: 1.0,
            inv_inertia: [1.0, 1.0, 1.0],
            linear_damping: 0.0,
            angular_damping: 0.0,
        }
    };
    world.spawn((
        SdfBodyState::at_rest(position),
        rigid,
        shape,
        SdfSleepFlag::default(),
    ))
}

/// A world with a penetrating sphere above the static ground.
///
/// The penetration guarantees a contact and therefore real solver work, so the
/// contact and work ceilings have something to reject.
fn scene(budget: SdfPhysicsBudget) -> (World, Entity, Entity) {
    scene_at(budget, PENETRATING_Y)
}

/// A world with one dynamic sphere at `height` above the static ground.
///
/// A height above `0.1 m` leaves the sphere in free fall, which exercises
/// gravity without solver correction; the default penetrating height exercises
/// the contact path instead.
fn scene_at(budget: SdfPhysicsBudget, height: f32) -> (World, Entity, Entity) {
    let mut world = World::new();
    let installed = match prism_world_physics_bridge::SdfPhysicsRuntime::new(config_with(budget)) {
        Ok(runtime) => {
            world.insert_resource(SdfPhysicsCommitBarrier::new());
            world.insert_resource(runtime);
            true
        }
        Err(_) => false,
    };
    assert!(installed, "the configuration under test must be accepted");
    let ground = spawn_body(
        &mut world,
        [0.0, 0.0, 0.0],
        SdfColliderShape::oriented_box(GROUND_HALF),
        true,
    );
    let sphere = spawn_body(
        &mut world,
        [0.0, height, 0.0],
        SdfColliderShape::sphere_batch(RADIUS_MM),
        false,
    );
    (world, sphere, ground)
}

/// Commits `steps` sub-steps, runs them, and returns the tick report.
///
/// The write-back system is called afterwards on purpose: after an inline
/// per-sub-step write-back it must be a no-op, and this proves it.
fn run_frame(world: &mut World, steps: u32) -> SdfPhysicsTickReport {
    let expected = committed_frame(world).saturating_add(1);
    let committed = sdf_physics_commit_frame(world, steps);
    assert_eq!(committed, Ok(expected), "commit of {steps} steps");
    sdf_physics_step_system(world);
    sdf_physics_writeback_system(world);
    report_of(world)
}

/// Frame number the barrier currently holds.
///
/// A missing barrier reports frame `0`, which no test commits.
fn committed_frame(world: &World) -> u64 {
    match world.get_resource::<SdfPhysicsCommitBarrier>() {
        Some(barrier) => barrier.frame(),
        None => 0,
    }
}

/// The most recent tick report.
fn report_of(world: &World) -> SdfPhysicsTickReport {
    match world.get_resource::<SdfPhysicsTickReport>() {
        Some(report) => *report,
        None => SdfPhysicsTickReport::default(),
    }
}

/// The state component of `entity`.
fn state_of(world: &World, entity: Entity) -> SdfBodyState {
    match world.get::<SdfBodyState>(entity) {
        Some(state) => *state,
        None => SdfBodyState::default(),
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

/// Asserts two bodies hold bit-identical state.
fn assert_state_eq(left: SdfBodyState, right: SdfBodyState, context: &str) {
    assert_bits_eq(left.position, right.position, context);
    for axis in 0..4 {
        assert_eq!(
            left.orientation[axis].to_bits(),
            right.orientation[axis].to_bits(),
            "{context}: orientation component {axis} differs"
        );
    }
    assert_bits_eq(left.linear_velocity, right.linear_velocity, context);
    assert_bits_eq(left.angular_velocity, right.angular_velocity, context);
}

/// Asserts two write-back tables are bit-identical.
fn assert_rows_eq(left: &[SdfBodyWriteback], right: &[SdfBodyWriteback]) {
    assert_eq!(left.len(), right.len(), "row count");
    for (index, (a, b)) in left.iter().zip(right.iter()).enumerate() {
        assert_eq!(a.entity, b.entity, "row {index} entity");
        assert_bits_eq(a.position, b.position, &format!("row {index} position"));
        for axis in 0..4 {
            assert_eq!(
                a.orientation[axis].to_bits(),
                b.orientation[axis].to_bits(),
                "row {index} orientation component {axis}"
            );
        }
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

/// A frame of two sub-steps runs physics twice and writes back twice.
#[test]
fn two_substep_frame_runs_physics_twice() {
    let (mut world, sphere, _ground) = scene_at(SdfPhysicsBudget::default(), 1.0);
    let before = state_of(&world, sphere);
    let report = run_frame(&mut world, 2);

    assert!(
        report.is_ok(),
        "the two-step frame must succeed: {report:?}"
    );
    assert_eq!(report.steps_planned, 2);
    assert_eq!(report.steps_executed, 2, "physics ran once per sub-step");
    assert_eq!(report.steps_abandoned, 0);
    assert_eq!(report.first_step_id, 1, "ids start at one");
    assert_eq!(report.last_step_id, 2, "ids are consecutive");
    assert_eq!(
        report.substep, 1,
        "the last completed sub-step is index one"
    );
    assert!(
        report.covers_all_steps(),
        "two planned steps must be two executed steps"
    );
    assert_eq!(report.applied, 2, "one write-back row per sub-step");
    assert_eq!(report.skipped, 0);
    assert!(report.queries > 0, "each sub-step runs the narrow phase");
    assert_eq!(report.bodies, 2, "both bodies are extracted");

    let state = state_of(&world, sphere);
    assert!(
        state.linear_velocity[1] < 0.0,
        "two gravity steps must accumulate downward velocity: {:?}",
        state.linear_velocity
    );
    assert!(
        state.position[1] < before.position[1],
        "two gravity steps must move the sphere down"
    );
    assert_eq!(
        state.linear_velocity[1].to_bits(),
        (before.linear_velocity[1] - 9.81 * 2.0 / 60.0).to_bits(),
        "two steps of gravity accumulate exactly twice one step"
    );

    let barrier = world.get_resource::<SdfPhysicsCommitBarrier>();
    assert_eq!(
        barrier.map(SdfPhysicsCommitBarrier::steps_executed),
        Some(2),
        "the ledger records both steps"
    );
    assert_eq!(
        barrier.map(SdfPhysicsCommitBarrier::is_frame_complete),
        Some(true),
        "the frame sealed itself after the last step"
    );
}

/// A frame of one sub-step matches the historical single-step tick bit for bit.
#[test]
fn one_substep_frame_matches_the_single_step_system() {
    let (mut legacy, legacy_sphere, _) = scene(SdfPhysicsBudget::default());
    sdf_physics_commit_system(&mut legacy);
    sdf_physics_step_system(&mut legacy);
    sdf_physics_writeback_system(&mut legacy);
    let legacy_report = report_of(&legacy);

    let (mut substep, substep_sphere, _) = scene(SdfPhysicsBudget::default());
    let substep_report = run_frame(&mut substep, 1);

    assert!(legacy_report.is_ok(), "{legacy_report:?}");
    assert!(substep_report.is_ok(), "{substep_report:?}");
    assert_eq!(legacy_report.steps_planned, 1);
    assert_eq!(substep_report.steps_planned, 1);
    assert_eq!(legacy_report.steps_executed, 1);
    assert_eq!(substep_report.steps_executed, 1);
    assert_eq!(
        (substep_report.first_step_id, substep_report.last_step_id),
        (legacy_report.first_step_id, legacy_report.last_step_id)
    );
    assert_eq!(substep_report.frame, legacy_report.frame);
    assert_eq!(
        substep_report.applied, legacy_report.applied,
        "the write-back count must not change"
    );

    assert_state_eq(
        state_of(&substep, substep_sphere),
        state_of(&legacy, legacy_sphere),
        "one substep must equal the legacy tick",
    );
}

/// One frame of two sub-steps integrates exactly what two frames of one do.
#[test]
fn one_frame_of_two_substeps_equals_two_frames_of_one() {
    let (mut batched, batched_sphere, _) = scene(SdfPhysicsBudget::default());
    let batched_report = run_frame(&mut batched, 2);

    let (mut split, split_sphere, _) = scene(SdfPhysicsBudget::default());
    let split_first = run_frame(&mut split, 1);
    let split_second = run_frame(&mut split, 1);

    assert!(batched_report.is_ok(), "{batched_report:?}");
    assert!(split_first.is_ok(), "{split_first:?}");
    assert!(split_second.is_ok(), "{split_second:?}");
    assert_eq!(batched_report.steps_executed, 2);
    assert_eq!(split_first.steps_executed + split_second.steps_executed, 2);

    assert_state_eq(
        state_of(&batched, batched_sphere),
        state_of(&split, split_sphere),
        "one frame of two sub-steps must match two frames of one",
    );
    assert_eq!(
        batched_report.work,
        split_first.work.saturating_add(split_second.work),
        "the batched frame must spend the same work as the two frames"
    );
    assert_eq!(
        batched_report.queries,
        split_first.queries.saturating_add(split_second.queries)
    );
    assert_eq!(
        batched_report.contacts, split_second.contacts,
        "the last sub-step decides the reported contact count"
    );
    assert_eq!(
        batched_report.last_step_id, split_second.last_step_id,
        "the ledger ids are absolute, not per frame"
    );
}

/// A step system call that would run a sub-step twice fails and changes nothing.
#[test]
fn duplicate_substep_is_refused_and_changes_nothing() {
    let (mut world, sphere, _) = scene(SdfPhysicsBudget::default());
    let first = run_frame(&mut world, 1);
    assert!(first.is_ok(), "{first:?}");
    let before = state_of(&world, sphere);

    sdf_physics_step_system(&mut world);
    let duplicate = report_of(&world);
    assert_eq!(
        duplicate.failure,
        Some(SdfPhysicsFailure::Barrier(
            SdfBarrierError::SubStepsExhausted {
                frame: 1,
                planned: 1,
            }
        )),
        "a second step call in one frame must fail loudly: {duplicate:?}"
    );
    assert_eq!(duplicate.steps_executed, 0, "no sub-step of the frame ran");
    assert_eq!(duplicate.applied, 0, "the failed call wrote nothing");
    assert_state_eq(
        state_of(&world, sphere),
        before,
        "a refused sub-step must leave the body untouched",
    );
}

/// A ticket that skips an id and a frame that ran too few steps are both
/// refused.
#[test]
fn skipped_and_missing_substeps_are_refused() {
    let mut barrier = SdfPhysicsCommitBarrier::new();
    assert_eq!(barrier.commit_frame(2), Ok(1), "commit two sub-steps");
    let Ok(first) = barrier.commit_step(STEP_NANOS) else {
        return;
    };
    assert_eq!(barrier.step(first), Ok(SdfSubStepId::new(1)));
    assert_eq!(
        barrier.finish_frame(),
        Err(SdfBarrierError::MissingSubSteps {
            frame: 1,
            planned: 2,
            executed: 1,
        }),
        "two planned steps that ran one cannot seal"
    );
    assert_eq!(
        barrier.commit_frame(1),
        Err(SdfBarrierError::FrameNotSealed {
            frame: 1,
            planned: 2,
            executed: 1,
        }),
        "a lost sub-step cannot be overwritten by the next frame"
    );

    let Ok(second) = barrier.commit_step(STEP_NANOS) else {
        return;
    };
    assert_eq!(
        barrier.commit_step(STEP_NANOS),
        Err(SdfBarrierError::PendingStepNotStepped {
            step_id: SdfSubStepId::new(2)
        }),
        "a ticket that was never stepped cannot be replaced"
    );

    let forged = SdfSubStepTicket::new(1, 1, 2, SdfSubStepId::new(5), STEP_NANOS);
    assert_eq!(
        barrier.step(forged),
        Err(SdfBarrierError::StepOutOfOrder {
            expected: SdfSubStepId::new(2),
            got: SdfSubStepId::new(5),
        }),
        "a skipped id must be refused, never accepted as step five"
    );
    assert_eq!(
        barrier.steps_executed(),
        1,
        "the forged step is not counted"
    );

    assert_eq!(barrier.step(second), Ok(SdfSubStepId::new(2)));
    assert_eq!(barrier.finish_frame(), Ok(1), "the frame now seals");

    let mut stale = SdfPhysicsCommitBarrier::new();
    assert_eq!(stale.commit_frame(1), Ok(1));
    let Ok(ticket) = stale.commit_step(STEP_NANOS) else {
        return;
    };
    let next_frame = stale.advance();
    assert_eq!(next_frame, 2);
    assert_eq!(
        stale.step(ticket),
        Err(SdfBarrierError::StaleTicket {
            frame: 2,
            ticket_frame: 1,
        }),
        "a ticket from a sealed frame cannot step the new one"
    );
}

/// Each of the three ceilings, lowered by one, rejects before any write.
#[test]
fn each_ceiling_rejects_before_any_write() {
    let (mut probe, _, _) = scene(SdfPhysicsBudget::default());
    let measured = run_frame(&mut probe, 1);
    assert!(measured.is_ok(), "{measured:?}");
    assert!(measured.contacts > 0, "the scene must generate a contact");
    assert!(measured.work > 0, "the scene must spend work");

    let base = SdfPhysicsBudget::default();
    let substep_budget = SdfPhysicsBudget {
        max_substeps_per_frame: 1,
        ..base
    };
    let (mut world, sphere, _) = scene(substep_budget);
    let before = state_of(&world, sphere);
    let report = run_frame(&mut world, 2);
    assert_eq!(
        report.failure,
        Some(SdfPhysicsFailure::BudgetExceeded {
            kind: SdfPhysicsBudgetKind::SubSteps,
            required: 2,
            limit: 1,
        }),
        "two planned sub-steps against a ceiling of one: {report:?}"
    );
    assert_eq!(report.steps_executed, 0);
    assert_eq!(report.applied, 0);
    assert_state_eq(
        state_of(&world, sphere),
        before,
        "the sub-step ceiling rejects before any physics runs",
    );

    let contacts = u64::try_from(measured.contacts).unwrap_or(u64::MAX);
    let contact_budget = SdfPhysicsBudget {
        max_contacts: contacts.saturating_sub(1),
        ..base
    };
    let (mut world, sphere, _) = scene(contact_budget);
    let before = state_of(&world, sphere);
    let report = run_frame(&mut world, 1);
    assert_eq!(
        report.failure,
        Some(SdfPhysicsFailure::BudgetExceeded {
            kind: SdfPhysicsBudgetKind::Contacts,
            required: contacts,
            limit: contacts.saturating_sub(1),
        }),
        "one contact below the measured count: {report:?}"
    );
    assert_eq!(report.applied, 0);
    assert_state_eq(
        state_of(&world, sphere),
        before,
        "the contact ceiling rejects before the solver and the write-back",
    );

    let work_budget = SdfPhysicsBudget {
        max_work: measured.work.saturating_sub(1),
        ..base
    };
    let (mut world, sphere, _) = scene(work_budget);
    let before = state_of(&world, sphere);
    let report = run_frame(&mut world, 1);
    assert_eq!(
        report.failure,
        Some(SdfPhysicsFailure::BudgetExceeded {
            kind: SdfPhysicsBudgetKind::Work,
            required: measured.work,
            limit: measured.work.saturating_sub(1),
        }),
        "one work unit below the measured spend: {report:?}"
    );
    assert_eq!(report.applied, 0);
    assert_state_eq(
        state_of(&world, sphere),
        before,
        "the work ceiling rejects before the write-back",
    );
}

/// An abandoned frame is counted and its loss cannot be overwritten silently.
#[test]
fn abandoned_substeps_are_counted_and_the_next_frame_commits() {
    let mut barrier = SdfPhysicsCommitBarrier::new();
    assert_eq!(barrier.commit_frame(4), Ok(1));
    for _ in 0..2 {
        let Ok(ticket) = barrier.commit_step(STEP_NANOS) else {
            return;
        };
        assert!(barrier.step(ticket).is_ok(), "two of the four steps run");
    }
    assert_eq!(
        barrier.abandon_frame(),
        2,
        "the two unrun steps are abandoned"
    );
    assert_eq!(barrier.steps_abandoned(), 2);
    assert_eq!(
        barrier.finish_frame(),
        Ok(1),
        "abandonment seals the frame: executed plus abandoned covers the plan"
    );
    assert_eq!(
        barrier.commit_frame(1),
        Ok(2),
        "abandonment is the explicit way to replace a short frame"
    );
    assert_eq!(barrier.steps_planned(), 1);
    assert_eq!(barrier.steps_executed(), 0);
    assert_eq!(barrier.steps_abandoned(), 0);
    assert_eq!(barrier.last_step_id(), SdfSubStepId::new(2));
    assert_eq!(
        barrier.next_step_id(),
        SdfSubStepId::new(3),
        "ids never rewind, so a stale ticket stays detectable"
    );
}

/// Replaying the same sub-step sequence is bit-identical.
#[test]
fn replaying_the_same_substep_sequence_is_bit_identical() {
    let run = || {
        let (mut world, sphere, ground) = scene(SdfPhysicsBudget::default());
        let mut reports = Vec::new();
        for _ in 0..3 {
            reports.push(run_frame(&mut world, 2));
        }
        (
            reports,
            state_of(&world, sphere),
            state_of(&world, ground),
            rows_of(&world),
        )
    };

    let first = run();
    let second = run();
    assert_eq!(first.0.len(), 3);
    for (index, (a, b)) in first.0.iter().zip(second.0.iter()).enumerate() {
        assert_eq!(a.frame, b.frame, "frame {index}");
        assert_eq!(a.steps_planned, b.steps_planned, "frame {index}");
        assert_eq!(a.first_step_id, b.first_step_id, "frame {index}");
        assert_eq!(a.last_step_id, b.last_step_id, "frame {index}");
        assert_eq!(a.work, b.work, "frame {index}");
        assert_eq!(a.queries, b.queries, "frame {index}");
        assert_eq!(a.contacts, b.contacts, "frame {index}");
        assert_eq!(a.applied, b.applied, "frame {index}");
        assert_eq!(a.failure, b.failure, "frame {index}");
    }
    assert_eq!(
        first.0.last().map(|report| report.last_step_id),
        Some(6),
        "three frames of two steps run six steps"
    );
    assert_state_eq(first.1, second.1, "the sphere must replay bit-identically");
    assert_state_eq(first.2, second.2, "the ground must replay bit-identically");
    assert_rows_eq(&first.3, &second.3);
}

/// The write-back table of the most recent tick.
fn rows_of(world: &World) -> Vec<SdfBodyWriteback> {
    match world.get_resource::<prism_world_physics_bridge::SdfPhysicsRuntime>() {
        Some(runtime) => runtime.writeback().to_vec(),
        None => Vec::new(),
    }
}
