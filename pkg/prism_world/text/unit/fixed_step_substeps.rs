//! Executable evidence that one frame of N sub-steps is N complete physics
//! steps.
//!
//! The scheduler cannot name the physics ECS crate (the dependency edge runs the
//! other way), so the contract is proved here against a body that keeps the same
//! sub-step ledger the bridge's commit barrier keeps: one announcement per
//! frame, one accepted step id per physics call, and an id that does not match
//! its predecessor is an explicit failure rather than a silently skipped step.
//!
//! The numbers are hand-derivable: a 60 Hz step is `16_666_666` ns, a 30 Hz
//! frame is `33_333_333` ns and therefore two steps plus one carried nanosecond,
//! and a five second stall admits `250 ms` of it, which is fifteen steps of
//! which the eight-step cap can run eight.
use alloc::vec::Vec;

use crate::fixed_step::{
    step_nanos_for_rate, FixedStepBudget, FixedStepClock, FramePass, FramePlan, FrameSeal,
    FrameStepReport, StepIndex, SubStepBody, SubStepDomain, SubStepOutcome, SubStepScheduler,
    NANOS_PER_MILLI, NANOS_PER_SECOND,
};

/// One 60 Hz step, in nanoseconds.
const STEP_60: u64 = 16_666_666;

/// One 30 Hz frame, in nanoseconds: exactly two 60 Hz steps plus one nanosecond.
const FRAME_30: u64 = 33_333_333;

/// Three 60 Hz steps, in nanoseconds.
const THREE_STEPS: u64 = 49_999_998;

/// Gravity the test body integrates, in metres per second squared.
const GRAVITY: f32 = -9.81;

/// Failure a test body reports.
#[derive(Debug)]
struct BodyFailure(&'static str);

/// Physics body that keeps the commit-ledger discipline a real backend keeps.
///
/// It is deliberately strict: the physics callback accepts only the step id the
/// ledger expects next, so a duplicate or skipped id becomes an `Err` and the
/// scheduler aborts the frame instead of quietly integrating the wrong interval.
struct LedgerBody {
    /// Plans announced through `begin_frame`, in order.
    plans: Vec<FramePlan>,
    /// Seals published through `end_frame`, in order.
    seals: Vec<FrameSeal>,
    /// Steps the physics callback accepted, in order.
    steps: Vec<StepIndex>,
    /// Ids of those steps, in order.
    ids: Vec<u64>,
    /// Integrated velocity, in metres per second.
    velocity: f32,
    /// Integrated position, in metres.
    position: f32,
    /// Frames whose plan announced zero steps.
    idle_plans: u32,
    /// When set, physics fails on the step at this position inside its frame.
    fail_at_substep: Option<u32>,
    /// When set, `begin_frame` refuses the plan.
    refuse_plan: bool,
    /// Id the next physics call must carry.
    expected_next_id: u64,
}

impl Default for LedgerBody {
    fn default() -> Self {
        Self {
            plans: Vec::new(),
            seals: Vec::new(),
            steps: Vec::new(),
            ids: Vec::new(),
            velocity: 0.0,
            position: 0.0,
            idle_plans: 0,
            fail_at_substep: None,
            refuse_plan: false,
            expected_next_id: 1,
        }
    }
}

impl LedgerBody {
    /// Body that refuses the first announced plan.
    fn refusing_plan() -> Self {
        Self {
            refuse_plan: true,
            ..Self::default()
        }
    }

    /// Body whose ledger already expects `expected_next_id`.
    fn expecting(expected_next_id: u64) -> Self {
        Self {
            expected_next_id,
            ..Self::default()
        }
    }

    /// Pose and velocity as raw bits, for exact comparison.
    fn state_bits(&self) -> (u32, u32) {
        (self.position.to_bits(), self.velocity.to_bits())
    }
}

impl SubStepBody for LedgerBody {
    type Error = BodyFailure;

    fn begin_frame(&mut self, plan: FramePlan) -> Result<(), BodyFailure> {
        if self.refuse_plan {
            return Err(BodyFailure("refused plan"));
        }
        if plan.steps == 0 {
            self.idle_plans = self.idle_plans.saturating_add(1);
        }
        self.plans.push(plan);
        Ok(())
    }

    fn physics_step(&mut self, step: StepIndex) -> Result<(), BodyFailure> {
        if self.fail_at_substep == Some(step.substep) {
            return Err(BodyFailure("physics"));
        }
        if step.step_id() != self.expected_next_id {
            return Err(BodyFailure("step id out of order"));
        }
        self.expected_next_id = step.step_id().saturating_add(1);
        self.ids.push(step.step_id());
        // One fixed step of the same arithmetic a solver would run, so two
        // schedules that simulate the same interval must agree bit for bit.
        let dt = step.dt_nanos as f32 * 1.0e-9;
        self.velocity += GRAVITY * dt;
        self.position += self.velocity * dt;
        self.steps.push(step);
        Ok(())
    }

    fn streaming_pass(&mut self, _pass: FramePass) -> Result<(), BodyFailure> {
        Ok(())
    }

    fn end_frame(&mut self, seal: FrameSeal) {
        self.seals.push(seal);
    }
}

/// A 60 Hz clock with the default ceilings.
fn clock_60() -> FixedStepClock {
    let built = FixedStepClock::new(STEP_60, FixedStepBudget::DEFAULT);
    assert!(built.is_ok(), "the default budget must validate: {built:?}");
    built.unwrap_or_default()
}

/// Advances `scheduler` to `now`, asserting the timestamp was accepted.
fn advance(
    scheduler: &mut SubStepScheduler,
    body: &mut LedgerBody,
    now: u64,
) -> SubStepOutcome<BodyFailure> {
    let outcome = scheduler.advance(now, body);
    assert!(
        !matches!(outcome, SubStepOutcome::Rejected(_)),
        "timestamp {now} must be accepted: {outcome:?}"
    );
    outcome
}

/// Report of `outcome` when it completed, `None` when it was rejected or
/// aborted.
///
/// Callers either compare the `Option` (which fails with the report in the
/// message) or match it, so a test never has to unwrap.
fn completed(outcome: &SubStepOutcome<BodyFailure>) -> Option<FrameStepReport> {
    outcome.frame().copied()
}

/// One frame of two sub-steps announces once, runs physics twice, and reports
/// consecutive step ids.
#[test]
fn two_step_frame_announces_once_and_runs_two_physics_steps() {
    let mut scheduler = SubStepScheduler::new(clock_60());
    let mut body = LedgerBody::default();
    let origin = advance(&mut scheduler, &mut body, 0);
    assert_eq!(
        completed(&origin).map(|report| report.steps_planned),
        Some(0)
    );
    assert_eq!(body.plans.len(), 1, "the origin frame is announced too");
    assert_eq!(body.plans[0].steps, 0, "the origin frame plans no step");

    let outcome = advance(&mut scheduler, &mut body, FRAME_30);
    let report = completed(&outcome);
    assert_eq!(report.map(|report| report.steps_planned), Some(2));
    assert_eq!(report.map(|report| report.physics_steps), Some(2));
    assert_eq!(report.map(|report| report.steps_executed), Some(2));
    assert!(
        report.is_some_and(|report| report.physics_covers_all_steps()),
        "two planned steps must be two physics steps: {report:?}"
    );

    assert_eq!(body.plans.len(), 2, "one announcement per frame, never two");
    assert_eq!(body.plans[1].steps, 2);
    assert_eq!(body.plans[1].dt_nanos, STEP_60);
    assert_eq!(body.steps.len(), 2, "physics ran once per sub-step");
    assert_eq!(body.ids, [1, 2], "step ids must be consecutive");
    assert_eq!(body.steps[0].substep, 0);
    assert_eq!(body.steps[1].substep, 1);
    assert_eq!(body.steps[0].start_nanos, 0);
    assert_eq!(body.steps[1].start_nanos, STEP_60);

    assert_eq!(body.seals.len(), 2, "every frame is sealed exactly once");
    assert!(
        body.seals[1].is_complete(),
        "the two-step frame must seal complete: {:?}",
        body.seals[1]
    );
    assert_eq!(body.seals[1].physics_steps, 2);
    assert_eq!(body.seals[1].dropped_steps, 0);
}

/// One frame of one sub-step keeps the behaviour of the single-frame path.
#[test]
fn one_step_frame_keeps_the_single_step_behaviour() {
    let mut scheduler = SubStepScheduler::new(clock_60());
    let mut body = LedgerBody::default();
    let _ = advance(&mut scheduler, &mut body, 0);

    let outcome = advance(&mut scheduler, &mut body, STEP_60);
    let report = completed(&outcome);
    assert_eq!(report.map(|report| report.steps_planned), Some(1));
    assert_eq!(report.map(|report| report.physics_steps), Some(1));
    assert_eq!(report.map(|report| report.simulation_steps), Some(1));
    assert_eq!(report.map(|report| report.streaming_passes), Some(1));
    assert!(report.is_some_and(|report| report.physics_covers_all_steps()));
    assert_eq!(body.ids, [1]);
    assert_eq!(body.plans[1].steps, 1);
    assert!(body.seals[1].is_complete());
    assert_eq!(body.seals[1].steps_planned, 1);
}

/// A frame of two steps integrates exactly what two frames of one step do.
#[test]
fn two_steps_in_one_frame_equal_two_single_step_frames() {
    let mut batched = SubStepScheduler::new(clock_60());
    let mut batched_body = LedgerBody::default();
    let _ = advance(&mut batched, &mut batched_body, 0);
    assert!(matches!(
        advance(&mut batched, &mut batched_body, FRAME_30),
        SubStepOutcome::Frame(_)
    ));

    let mut split = SubStepScheduler::new(clock_60());
    let mut split_body = LedgerBody::default();
    let _ = advance(&mut split, &mut split_body, 0);
    assert!(matches!(
        advance(&mut split, &mut split_body, STEP_60),
        SubStepOutcome::Frame(_)
    ));
    assert!(matches!(
        advance(&mut split, &mut split_body, FRAME_30),
        SubStepOutcome::Frame(_)
    ));

    assert_eq!(
        batched_body.steps.len(),
        split_body.steps.len(),
        "two steps either way"
    );
    assert_eq!(
        batched_body.state_bits(),
        split_body.state_bits(),
        "one frame of two steps must match two frames of one step bit for bit"
    );
    assert_eq!(batched_body.ids, split_body.ids, "ids are absolute");
    for (batched_step, split_step) in batched_body.steps.iter().zip(split_body.steps.iter()) {
        assert_eq!(batched_step.absolute, split_step.absolute);
        assert_eq!(batched_step.start_nanos, split_step.start_nanos);
        assert_eq!(batched_step.dt_nanos, split_step.dt_nanos);
        assert_eq!(batched_step.step_id(), split_step.step_id());
    }
    assert_eq!(split_body.plans.len(), 3, "one plan per frame either way");
    assert_eq!(batched_body.plans.len(), 2, "the batched frame plans once");
    assert_eq!(split.clock().steps(), batched.clock().steps());
    assert_eq!(
        split.clock().presentation_nanos(),
        batched.clock().presentation_nanos()
    );
}

/// Streaming keeps being decimated by the stride while physics still runs on
/// every sub-step.
#[test]
fn streaming_stride_decimates_but_physics_covers_every_step() {
    let mut scheduler = SubStepScheduler::new(clock_60()).with_streaming_stride(2);
    let mut body = LedgerBody::default();
    let _ = advance(&mut scheduler, &mut body, 0);

    let outcome = advance(&mut scheduler, &mut body, THREE_STEPS);
    let report = completed(&outcome);
    assert_eq!(report.map(|report| report.steps_planned), Some(3));
    assert_eq!(report.map(|report| report.physics_steps), Some(3));
    assert_eq!(
        report.map(|report| report.streaming_passes),
        Some(2),
        "stride two over three steps passes after step two and after the last"
    );
    assert!(report.is_some_and(|report| report.physics_covers_all_steps()));
    assert_eq!(body.ids, [1, 2, 3], "decimation must not touch physics ids");
    assert!(body.seals[1].is_complete());
}

/// A long stall runs only the steps the ceilings admit, and counts the rest.
#[test]
fn long_stall_runs_only_admitted_steps_and_counts_every_drop() {
    let mut scheduler = SubStepScheduler::new(clock_60());
    let mut body = LedgerBody::default();
    let _ = advance(&mut scheduler, &mut body, 0);

    let outcome = advance(&mut scheduler, &mut body, 5 * NANOS_PER_SECOND);
    let capped = completed(&outcome);
    assert_eq!(
        capped.map(|report| report.steps_requested),
        Some(300),
        "five seconds request three hundred 60 Hz steps"
    );
    assert_eq!(
        capped.map(|report| report.admitted_nanos),
        Some(250 * NANOS_PER_MILLI),
        "the pending ceiling admits 250 ms of the stall"
    );
    assert_eq!(
        capped.map(|report| report.steps_planned),
        Some(8),
        "the eight-step cap admits eight of the fifteen admissible steps"
    );
    assert_eq!(capped.map(|report| report.physics_steps), Some(8));
    assert_eq!(
        capped.map(|report| report.drops.substeps),
        Some(7),
        "the seven steps the cap denied are counted, never deferred"
    );
    assert_eq!(
        capped.map(|report| report.drops.pending_nanos),
        Some(5 * NANOS_PER_SECOND - 250 * NANOS_PER_MILLI)
    );
    assert!(capped.is_some_and(|report| report.physics_covers_all_steps()));

    assert_eq!(body.steps.len(), 8, "physics ran eight times, not fifteen");
    assert_eq!(
        body.ids,
        [1, 2, 3, 4, 5, 6, 7, 8],
        "admitted steps keep consecutive ids"
    );
    assert_eq!(body.seals[1].steps_planned, 8);
    assert_eq!(
        body.seals[1].dropped_steps, 292,
        "292 of the 300 requested steps did not run this frame"
    );
    assert!(body.seals[1].is_complete(), "the admitted steps all ran");
}

/// A physics ledger that sees an unexpected step id errors out, and the frame
/// keeps the state it had before.
#[test]
fn physics_id_mismatch_aborts_explicitly_and_leaves_state_unchanged() {
    let mut scheduler = SubStepScheduler::new(clock_60());
    let mut body = LedgerBody::expecting(99);
    let _ = advance(&mut scheduler, &mut body, 0);
    let before = body.state_bits();

    let outcome = advance(&mut scheduler, &mut body, THREE_STEPS);
    assert!(
        matches!(outcome, SubStepOutcome::Aborted(_)),
        "a wrong step id must abort the frame: {outcome:?}"
    );
    let SubStepOutcome::Aborted(abort) = outcome else {
        return;
    };
    assert_eq!(abort.domain, SubStepDomain::Physics);
    assert_eq!(abort.domain.label(), "physics");
    assert_eq!(abort.step.substep, 0);
    assert_eq!(abort.report.physics_steps, 0);
    assert_eq!(abort.report.steps_executed, 0);
    assert_eq!(
        abort.report.drops.aborted, 3,
        "all three planned steps are retracted"
    );
    assert!(
        !abort.report.physics_covers_all_steps(),
        "an aborted frame never claims full coverage"
    );
    let BodyFailure(label) = abort.error;
    assert_eq!(label, "step id out of order");
    assert_eq!(body.state_bits(), before, "no physics step was integrated");
    assert_eq!(
        body.seals.len(),
        2,
        "the aborted frame is sealed, not left open"
    );
    assert!(body.seals[1].aborted);
    assert!(!body.seals[1].is_complete());
    assert_eq!(body.seals[1].dropped_steps, 3);
    assert_eq!(
        scheduler.clock().steps(),
        0,
        "the clock retracted the steps that never ran"
    );
}

/// A body that refuses the announced plan cannot silently run zero of N steps.
#[test]
fn a_refused_frame_plan_retracts_all_of_its_steps() {
    let mut scheduler = SubStepScheduler::new(clock_60());
    let mut body = LedgerBody::default();
    let _ = advance(&mut scheduler, &mut body, 0);

    let mut refusing = LedgerBody::refusing_plan();
    let outcome = advance(&mut scheduler, &mut refusing, THREE_STEPS);
    assert!(
        matches!(outcome, SubStepOutcome::Aborted(_)),
        "a refused plan must abort the frame: {outcome:?}"
    );
    let SubStepOutcome::Aborted(abort) = outcome else {
        return;
    };
    assert_eq!(abort.domain, SubStepDomain::Physics);
    assert_eq!(abort.report.steps_planned, 3);
    assert_eq!(
        abort.report.physics_steps, 0,
        "no step may run after a refusal"
    );
    assert_eq!(abort.report.drops.aborted, 3);
    assert!(refusing.steps.is_empty());
    assert!(
        refusing.plans.is_empty(),
        "the plan was refused, not stored"
    );
    assert_eq!(refusing.seals.len(), 1, "the frame is sealed as aborted");
    assert!(refusing.seals[0].aborted);
    assert_eq!(scheduler.clock().steps(), 0);
}

/// A frame that plans no step is still announced and still sealed.
#[test]
fn idle_frame_announces_zero_steps_and_still_seals() {
    let mut scheduler = SubStepScheduler::new(clock_60());
    let mut body = LedgerBody::default();
    let _ = advance(&mut scheduler, &mut body, 0);

    let outcome = advance(&mut scheduler, &mut body, 0);
    let report = completed(&outcome);
    assert_eq!(report.map(|report| report.steps_planned), Some(0));
    assert!(report.is_some_and(|report| report.idle));
    assert_eq!(body.plans.len(), 2);
    assert_eq!(body.idle_plans, 2, "both frames announced zero steps");
    assert!(body.steps.is_empty(), "an idle frame runs no physics");
    assert_eq!(body.seals.len(), 2);
    assert!(
        body.seals[1].is_complete(),
        "an idle frame is complete, not aborted"
    );
    assert_eq!(body.seals[1].dropped_steps, 0);
}

/// The same timestamp sequence twice produces identical ledgers, seals
/// included.
#[test]
fn identical_timestamp_sequences_produce_identical_ledgers() {
    let run = || {
        let mut scheduler = SubStepScheduler::new(clock_60()).with_streaming_stride(3);
        let mut body = LedgerBody::default();
        let mut reports = Vec::new();
        let mut now = 0_u64;
        for _ in 0..3 {
            if let Some(report) = completed(&advance(&mut scheduler, &mut body, now)) {
                reports.push(report);
            }
            now = now.saturating_add(FRAME_30);
            if let Some(report) = completed(&advance(&mut scheduler, &mut body, now)) {
                reports.push(report);
            }
        }
        let bits = body.state_bits();
        (reports, body.plans, body.seals, body.ids, bits)
    };

    let first = run();
    let second = run();
    assert_eq!(first.0, second.0, "frame reports must replay identically");
    assert_eq!(first.1, second.1, "frame plans must replay identically");
    assert_eq!(first.2, second.2, "frame seals must replay identically");
    assert_eq!(first.3, second.3, "step ids must replay identically");
    assert_eq!(first.4, second.4, "integrated state must be bit-identical");
    assert!(!first.3.is_empty(), "the run must actually step");
    assert!(first.0.iter().any(|report| report.streaming_passes > 0));
}

/// `step_nanos_for_rate` is the only source of the step interval, so the plan's
/// interval and the step's interval cannot disagree.
#[test]
fn the_plan_and_every_step_use_the_same_interval() {
    let step_nanos = step_nanos_for_rate(60);
    assert_eq!(step_nanos, Some(STEP_60));
    let mut scheduler = SubStepScheduler::new(clock_60());
    let mut body = LedgerBody::default();
    let _ = advance(&mut scheduler, &mut body, 0);
    let _ = advance(&mut scheduler, &mut body, THREE_STEPS);

    assert_eq!(body.plans[1].dt_nanos, STEP_60);
    assert_eq!(body.plans[1].step_id_of(0), 1);
    assert_eq!(body.plans[1].step_id_of(2), 3);
    for step in &body.steps {
        assert_eq!(step.dt_nanos, body.plans[1].dt_nanos);
        assert_eq!(step.step_id(), step.absolute.saturating_add(1));
    }
}
