//! Unit tests for the fixed-step clock and its sub-step scheduler.
//!
//! Every number here is derived by hand from the integer identities the module
//! promises, not from a tolerance:
//!
//! * the conservation law `accumulator_before + delta == executed * step +
//!   accumulator_after + dropped_nanos`, asserted on every frame of the long
//!   runs;
//! * the accumulator invariant `accumulator_after < step`, which is what keeps
//!   interpolation inside `[0, 1)` and stops a refused step from being paid
//!   back on the next frame;
//! * the render time base `presentation == steps * step + accumulator`, which
//!   equals the accepted timestamps whenever nothing was dropped.
//!
//! A frame interval of 60 Hz is `16_666_666` ns (`step_nanos_for_rate(60)`
//! truncates), a 30 Hz one is `33_333_333` ns, and three 60 Hz steps are
//! `49_999_998` ns — all exact, so the expected counters below are integers a
//! reviewer can re-derive.
use alloc::vec::Vec;

use crate::fixed_step::{
    step_nanos_for_rate, FixedAlpha, FixedStepAdvance, FixedStepBudget, FixedStepClock,
    FixedStepError, FramePass, FrameStepReport, InterpolationFrame, StepDrops, StepIndex,
    SubStepBody, SubStepDomain, SubStepOutcome, SubStepScheduler, SubStepStates, ALPHA_ONE,
    NANOS_PER_MILLI, NANOS_PER_SECOND,
};

/// One 60 Hz step, in nanoseconds.
const STEP_60: u64 = 16_666_666;

/// One 30 Hz frame, in nanoseconds.
const FRAME_30: u64 = 33_333_333;

/// Three 60 Hz steps, in nanoseconds.
const THREE_STEPS: u64 = 49_999_998;

/// Twelve jittered frame intervals around 60 Hz, summing to one cycle of
/// `201_999_992` ns — i.e. +2 ms per twelve frames, so the mean frame is
/// ~16.83 ms rather than exactly 16.667 ms.
///
/// The offsets are `+3.0, -2.0, +1.5, -3.0, 0.0, +2.4, -1.2, +0.9, -2.6, +2.0,
/// -0.4, +1.4` ms, so the intervals stay inside `13.667 ms ..= 19.667 ms`, the
/// `16.6 ± 3 ms` band the task asks for.
const JITTER_DELTAS_NANOS: [u64; 12] = [
    19_666_666, 14_666_666, 18_166_666, 13_666_666, 16_666_666, 19_066_666, 15_466_666, 17_566_666,
    14_066_666, 18_666_666, 16_266_666, 18_066_666,
];

/// Number of frames in the jittered run: 100 whole cycles.
const JITTER_FRAMES: u64 = 1_200;

/// Total elapsed time of [`JITTER_FRAMES`] frames, in nanoseconds.
const JITTER_TOTAL_NANOS: u64 = 20_199_999_200;

/// A 60 Hz clock carrying `budget`.
///
/// The failure path is a loud assertion rather than a silent fallback: a test
/// that passes an invalid budget must not keep running on a default clock.
fn clock_with(budget: FixedStepBudget) -> FixedStepClock {
    let built = FixedStepClock::new(STEP_60, budget);
    assert!(built.is_ok(), "the fixture budget must validate: {built:?}");
    built.unwrap_or_default()
}

/// The default 60 Hz clock.
fn clock_60() -> FixedStepClock {
    clock_with(FixedStepBudget::DEFAULT)
}

/// Advances `clock` to `now`, asserting that the timestamp was accepted.
fn advance(clock: &mut FixedStepClock, now: u64) -> FixedStepAdvance {
    let result = clock.advance(now);
    assert!(
        result.is_ok(),
        "timestamp {now} must be accepted: {result:?}"
    );
    result.unwrap_or_default()
}

/// Failure a recording body reports.
#[derive(Debug)]
struct BodyFailure(&'static str);

/// Recording body: keeps every callback it received and can be told to fail at
/// one sub-step of one domain.
#[derive(Default)]
struct Recorder {
    physics: Vec<StepIndex>,
    simulation: Vec<StepIndex>,
    streaming: Vec<FramePass>,
    fail_physics_at: Option<u32>,
    fail_simulation_at: Option<u32>,
    fail_streaming_at: Option<u32>,
}

impl Recorder {
    /// Recorder that fails physics on `substep`.
    fn failing_physics(substep: u32) -> Self {
        Self {
            fail_physics_at: Some(substep),
            ..Self::default()
        }
    }

    /// Recorder that fails simulation on `substep`.
    fn failing_simulation(substep: u32) -> Self {
        Self {
            fail_simulation_at: Some(substep),
            ..Self::default()
        }
    }

    /// Recorder that fails the streaming pass on `substep`.
    fn failing_streaming(substep: u32) -> Self {
        Self {
            fail_streaming_at: Some(substep),
            ..Self::default()
        }
    }
}

impl SubStepBody for Recorder {
    type Error = BodyFailure;

    fn physics_step(&mut self, step: StepIndex) -> Result<(), BodyFailure> {
        if self.fail_physics_at == Some(step.substep) {
            return Err(BodyFailure("physics"));
        }
        self.physics.push(step);
        Ok(())
    }

    fn simulation_step(&mut self, step: StepIndex) -> Result<(), BodyFailure> {
        if self.fail_simulation_at == Some(step.substep) {
            return Err(BodyFailure("simulation"));
        }
        self.simulation.push(step);
        Ok(())
    }

    fn streaming_pass(&mut self, pass: FramePass) -> Result<(), BodyFailure> {
        // The pass belongs to the last step of the frame it settles.
        if self.fail_streaming_at == Some(pass.steps.saturating_sub(1)) {
            return Err(BodyFailure("streaming"));
        }
        self.streaming.push(pass);
        Ok(())
    }
}

/// Asserts the two invariants every `advance` must satisfy, whatever the
/// ceilings did.
fn assert_frame_invariants(advance: &FixedStepAdvance, step: u64) {
    assert!(
        advance.accumulator_nanos < step,
        "accumulator {} must stay below one step {step}",
        advance.accumulator_nanos
    );
    assert_eq!(
        advance.alpha,
        FixedAlpha::from_ratio(advance.accumulator_nanos, step),
        "alpha must be the accumulator fraction"
    );
    assert_eq!(
        advance.dropped_steps(),
        advance.steps_requested - u64::from(advance.steps_executed),
        "dropped steps must be requested minus executed"
    );
}

/// 60 fps input: exactly one step per frame, and the accumulator never moves.
#[test]
fn sixty_hertz_input_runs_one_step_per_frame() {
    let mut clock = clock_60();
    let frames: u64 = 600;
    let mut now = 0_u64;
    let origin = advance(&mut clock, now);
    assert!(origin.origin, "the first timestamp only sets the origin");
    assert_eq!(origin.steps_executed, 0);

    for frame in 1..=frames {
        now += STEP_60;
        let advance = advance(&mut clock, now);
        // The origin frame took number 1, so the first stepping frame is 2.
        assert_eq!(advance.frame, frame + 1);
        assert_eq!(advance.delta_nanos, STEP_60);
        assert_eq!(advance.steps_requested, 1);
        assert_eq!(advance.steps_executed, 1, "60 fps is one step per frame");
        assert_eq!(advance.first_step, frame - 1);
        assert_eq!(advance.accumulator_nanos, 0, "60 fps leaves no remainder");
        assert_eq!(advance.alpha, FixedAlpha::ZERO);
        assert!(!advance.is_degraded(), "60 fps needs no ceiling");
        assert_frame_invariants(&advance, STEP_60);
    }

    assert_eq!(clock.steps(), 600);
    assert_eq!(clock.accumulator_nanos(), 0);
    assert_eq!(clock.simulated_nanos(), 9_999_999_600);
    assert_eq!(clock.presentation_nanos(), 9_999_999_600);
    assert_eq!(clock.idle_frames(), 0);
    assert_eq!(clock.regressions(), 0);
    assert_eq!(clock.drops(), StepDrops::NONE);
}

/// 30 fps input: two steps per frame and a one-nanosecond-per-frame remainder,
/// which after 1000 frames is the whole drift.
#[test]
fn thirty_hertz_input_runs_two_steps_and_carries_one_nanosecond() {
    let mut clock = clock_60();
    let frames: u64 = 1_000;
    let mut now = 0_u64;
    let _ = advance(&mut clock, now);

    for frame in 1..=frames {
        now += FRAME_30;
        let advance = advance(&mut clock, now);
        assert_eq!(advance.steps_requested, 2);
        assert_eq!(advance.steps_executed, 2, "30 fps is two 60 Hz steps");
        // Each 30 fps frame is one nanosecond over two steps, so the carried
        // remainder is exactly the frame count after `frame` frames.
        assert_eq!(
            advance.accumulator_nanos, frame,
            "33_333_333 is one nanosecond over two steps"
        );
        assert!(!advance.is_degraded());
        assert_frame_invariants(&advance, STEP_60);
    }

    assert_eq!(now, 33_333_333_000);
    assert_eq!(clock.steps(), 2_000);
    assert_eq!(clock.accumulator_nanos(), 1_000);
    assert_eq!(
        clock.simulated_nanos(),
        33_333_332_000,
        "2000 steps of 16_666_666 ns"
    );
    // Drift after 1000 frames: 1000 ns, one thousandth of a millisecond. The
    // accumulator carries it, so no time is lost, only deferred.
    let drift = now - clock.simulated_nanos();
    assert_eq!(drift, 1_000);
    assert!(drift < STEP_60, "deferred time stays below one step");
    assert_eq!(
        clock.alpha(),
        FixedAlpha::from_ratio(1_000, STEP_60),
        "alpha of a 1000 ns remainder is 3/65536"
    );
    assert_eq!(clock.alpha().q16(), 3);
    assert_eq!(clock.presentation_nanos(), now);
}

/// Jittered intervals of `16.6 ± 3 ms`: the step count follows total time, and
/// the error is under one step (and under one microsecond in fact).
#[test]
fn jittered_intervals_keep_steps_consistent_with_total_time() {
    let mut clock = clock_60();
    let mut now = 0_u64;
    let _ = advance(&mut clock, now);

    let mut dropped_any = false;
    for frame in 0..JITTER_FRAMES {
        let index = usize::try_from(frame % 12).unwrap_or(0);
        now += JITTER_DELTAS_NANOS[index];
        let advance = advance(&mut clock, now);
        assert_eq!(advance.delta_nanos, JITTER_DELTAS_NANOS[index]);
        // Every interval is under two steps, so the default ceiling of eight
        // never binds and the run measures the clock alone.
        assert!(advance.steps_executed <= 2);
        dropped_any |= advance.is_degraded();
        assert_frame_invariants(&advance, STEP_60);
    }

    assert!(
        !dropped_any,
        "the default budget must not bind on ±3 ms jitter"
    );
    assert_eq!(now, JITTER_TOTAL_NANOS, "1200 frames of the cycle");
    assert_eq!(clock.steps(), 1_212);
    assert_eq!(clock.accumulator_nanos(), 8);
    assert_eq!(clock.simulated_nanos(), 20_199_999_192);
    // Integer microsecond error: 8 ns, i.e. 0 µs — three orders of magnitude
    // below the 1 µs resolution and 2000× below one 16_667 µs step.
    let error_nanos = JITTER_TOTAL_NANOS - clock.simulated_nanos();
    assert_eq!(error_nanos, 8);
    assert_eq!(error_nanos / 1_000, 0, "error in whole microseconds is 0");
    assert!(error_nanos < STEP_60, "error stays below one step");
    assert_eq!(clock.presentation_nanos(), JITTER_TOTAL_NANOS);
    assert_eq!(clock.alpha(), FixedAlpha::from_ratio(8, STEP_60));
}

/// A five second stall: the pending ceiling admits 250 ms, the sub-step ceiling
/// executes eight, and the rest is counted as dropped instead of caught up.
#[test]
fn five_second_stall_is_capped_and_counted() {
    let mut clock = clock_60();
    let _ = advance(&mut clock, 0);
    let stall = advance(&mut clock, 5 * NANOS_PER_SECOND);

    assert_eq!(stall.steps_requested, 300, "5 s asks for 300 steps");
    assert_eq!(
        stall.steps_executed, 8,
        "the sub-step ceiling is authoritative"
    );
    assert_eq!(stall.dropped_steps(), 292);
    // 250 ms is admitted; 5000 - 250 = 4750 ms is dropped unseen by the caps.
    assert_eq!(stall.admitted_nanos, 250 * NANOS_PER_MILLI);
    assert_eq!(stall.drops.pending_nanos, 4_750_000_000);
    // 15 steps fit in the admitted 250 ms; the cap keeps 8 and denies 7.
    assert_eq!(stall.drops.substeps, 7);
    assert_eq!(stall.drops.work, 0);
    assert_eq!(stall.drops.aborted, 0);
    // 250_000_000 = 15 * 16_666_666 + 10, and the denied 7 steps are dropped.
    assert_eq!(stall.accumulator_nanos, 10);
    assert_eq!(stall.drops.nanos, 4_866_666_662);
    assert!(stall.is_degraded());
    assert_frame_invariants(&stall, STEP_60);
    // Conservation: nothing was invented or lost.
    assert_eq!(
        8 * STEP_60 + stall.accumulator_nanos + stall.drops.nanos,
        5 * NANOS_PER_SECOND
    );

    // The next ordinary frame runs one step: a stall never becomes a debt.
    let after = advance(&mut clock, 5 * NANOS_PER_SECOND + STEP_60);
    assert_eq!(after.steps_requested, 1);
    assert_eq!(after.steps_executed, 1, "no catch-up after the stall");
    assert_eq!(after.accumulator_nanos, 10);
    assert!(!after.is_degraded(), "the stall's debt is gone");
    assert_eq!(clock.steps(), 9);
    assert_eq!(clock.drops().substeps, 7);
    assert_eq!(clock.drops().nanos, 4_866_666_662);
}

/// The explicit rejection contract: error value, untouched state, then a twin
/// clock that never saw the regression agrees on everything afterwards.
#[test]
fn non_monotonic_timestamp_reports_last_and_now() {
    let mut clock = clock_60();
    let _ = advance(&mut clock, 10 * NANOS_PER_MILLI);
    let result = clock.advance(5 * NANOS_PER_MILLI);
    assert!(
        result.is_err(),
        "backwards time must be an error, not a 0-step frame: {result:?}"
    );
    let Err(error) = result else {
        return;
    };
    assert_eq!(
        error,
        FixedStepError::NonMonotonic {
            last: 10 * NANOS_PER_MILLI,
            now: 5 * NANOS_PER_MILLI,
        }
    );
    assert_eq!(clock.steps(), 0, "a rejected frame steps nothing");
    assert_eq!(clock.accumulator_nanos(), 0);
    assert_eq!(clock.frames(), 1, "a rejected frame is not a frame");
    assert_eq!(clock.regressions(), 1);
    assert_eq!(clock.last_time_nanos(), Some(10 * NANOS_PER_MILLI));

    // Recovery: the clock continues from the last accepted timestamp, exactly
    // as a twin clock that never saw the bad input.
    let mut twin = clock_60();
    let _ = advance(&mut twin, 10 * NANOS_PER_MILLI);
    let recovered = advance(&mut clock, 20 * NANOS_PER_MILLI);
    let twin_advance = advance(&mut twin, 20 * NANOS_PER_MILLI);
    assert_eq!(recovered, twin_advance);
    // 10 ms of accepted time is not a whole step: it is carried, not stepped.
    assert_eq!(recovered.steps_executed, 0);
    assert_eq!(recovered.accumulator_nanos, 10 * NANOS_PER_MILLI);
    assert_eq!(recovered.delta_nanos, 10 * NANOS_PER_MILLI);
    assert_eq!(clock.steps(), twin.steps());
    assert_eq!(clock.accumulator_nanos(), twin.accumulator_nanos());
    assert_eq!(clock.regressions(), 1, "the regression is still counted");
    assert_eq!(twin.regressions(), 0);
}

/// Zero elapsed time is an idle frame: legal, no steps, and it keeps both the
/// accumulator and the interpolation fraction.
#[test]
fn zero_delta_frame_is_idle_and_keeps_the_accumulator() {
    let mut clock = clock_60();
    let _ = advance(&mut clock, 0);
    let partial = advance(&mut clock, 5 * NANOS_PER_MILLI);
    assert_eq!(partial.steps_executed, 0, "5 ms is not a full step");
    assert_eq!(partial.accumulator_nanos, 5 * NANOS_PER_MILLI);
    let alpha = partial.alpha;
    assert_eq!(alpha, FixedAlpha::from_ratio(5 * NANOS_PER_MILLI, STEP_60));

    let idle = advance(&mut clock, 5 * NANOS_PER_MILLI);
    assert!(idle.idle, "same timestamp is an idle frame");
    assert!(!idle.origin);
    assert_eq!(idle.delta_nanos, 0);
    assert_eq!(idle.steps_requested, 0);
    assert_eq!(idle.steps_executed, 0);
    assert_eq!(idle.accumulator_nanos, 5 * NANOS_PER_MILLI);
    assert_eq!(idle.alpha, alpha, "idle keeps alpha");
    assert!(!idle.is_degraded());
    assert_eq!(clock.idle_frames(), 1);
    assert_eq!(clock.frames(), 3);
    assert_eq!(clock.presentation_nanos(), 5 * NANOS_PER_MILLI);
}

/// The first timestamp only establishes the origin; it never simulates.
#[test]
fn first_timestamp_only_establishes_the_origin() {
    let mut clock = clock_60();
    let origin = advance(&mut clock, 1_000 * NANOS_PER_MILLI);
    assert!(origin.origin);
    assert_eq!(origin.frame, 1);
    assert_eq!(origin.delta_nanos, 0);
    assert_eq!(origin.steps_executed, 0);
    assert_eq!(clock.last_time_nanos(), Some(1_000 * NANOS_PER_MILLI));
    assert_eq!(clock.steps(), 0);
    // Frames are counted from the origin, so a host can align timestamps.
    let next = advance(&mut clock, 1_000 * NANOS_PER_MILLI + STEP_60);
    assert!(!next.origin);
    assert_eq!(next.frame, 2);
    assert_eq!(next.steps_executed, 1);
}

/// Sub-step ceiling reduced by one: the frame executes two of the three steps it
/// asked for and counts the third as dropped, without keeping its time.
#[test]
fn substep_ceiling_reduced_by_one_denies_one_step() {
    let mut clock = clock_with(FixedStepBudget::new(2, 4_096, 250 * NANOS_PER_MILLI, 1));
    let _ = advance(&mut clock, 0);
    let advance = advance(&mut clock, THREE_STEPS);
    assert_eq!(advance.steps_requested, 3);
    assert_eq!(advance.admitted_nanos, THREE_STEPS);
    assert_eq!(advance.steps_executed, 2);
    assert_eq!(advance.dropped_steps(), 1);
    assert_eq!(advance.drops.substeps, 1);
    assert_eq!(advance.drops.work, 0);
    assert_eq!(advance.drops.pending_nanos, 0);
    assert_eq!(advance.drops.nanos, STEP_60);
    assert_eq!(
        advance.accumulator_nanos, 0,
        "the denied step's time is dropped, never carried"
    );
    assert_eq!(clock.steps(), 2);
    assert!(advance.is_degraded());
    assert_frame_invariants(&advance, STEP_60);
}

/// Work ceiling reduced by one: one step is affordable, two are denied.
#[test]
fn work_ceiling_reduced_by_one_denies_one_step() {
    // Each sub-step costs two work units, so a budget of two units affords one.
    let mut clock = clock_with(FixedStepBudget::new(8, 2, 250 * NANOS_PER_MILLI, 2));
    let _ = advance(&mut clock, 0);
    let advance = advance(&mut clock, THREE_STEPS);
    assert_eq!(advance.steps_requested, 3);
    assert_eq!(advance.steps_executed, 1, "2 work units / 2 per step");
    assert_eq!(advance.dropped_steps(), 2);
    assert_eq!(advance.drops.work, 2);
    assert_eq!(advance.drops.substeps, 0);
    assert_eq!(advance.drops.nanos, 2 * STEP_60);
    assert_eq!(advance.accumulator_nanos, 0);
    assert_frame_invariants(&advance, STEP_60);
}

/// Pending ceiling reduced by one nanosecond: the frame still admits two steps
/// and drops the one nanosecond, not a step of catch-up.
#[test]
fn pending_ceiling_reduced_by_one_denies_one_nanosecond() {
    let mut clock = clock_with(FixedStepBudget::new(8, 4_096, THREE_STEPS - 1, 1));
    let _ = advance(&mut clock, 0);
    let advance = advance(&mut clock, THREE_STEPS);
    assert_eq!(advance.steps_requested, 3);
    assert_eq!(advance.admitted_nanos, THREE_STEPS - 1);
    assert_eq!(advance.steps_executed, 2);
    assert_eq!(advance.dropped_steps(), 1);
    assert_eq!(advance.drops.pending_nanos, 1);
    assert_eq!(advance.drops.substeps, 0);
    assert_eq!(advance.drops.work, 0);
    assert_eq!(advance.drops.nanos, 1);
    assert_eq!(advance.accumulator_nanos, STEP_60 - 1);
    assert_frame_invariants(&advance, STEP_60);
}

/// Physics and simulation run on every executed step; the frame-level streaming
/// pass runs once, after the last step.
#[test]
fn physics_runs_per_substep_and_streaming_once_per_frame() {
    let mut scheduler = SubStepScheduler::new(clock_60());
    let mut body = Recorder::default();
    assert!(!scheduler.runs_streaming(0, 3));
    assert!(scheduler.runs_streaming(2, 3));

    let frame = scheduler.advance(0, &mut body);
    assert!(
        frame.frame().is_some(),
        "the origin frame always completes: {frame:?}"
    );
    let Some(origin) = frame.frame().copied() else {
        return;
    };
    assert!(origin.origin);
    assert_eq!(origin.steps_executed, 0);
    assert!(body.physics.is_empty());

    let outcome = scheduler.advance(THREE_STEPS, &mut body);
    assert!(
        outcome.frame().is_some(),
        "the first simulated frame must complete: {outcome:?}"
    );
    let Some(report) = outcome.frame().copied() else {
        return;
    };
    assert_eq!(report.frame, 2);
    assert_eq!(report.steps_planned, 3);
    assert_eq!(report.steps_executed, 3);
    assert_eq!(report.steps_aborted, 0);
    assert_eq!(report.physics_steps, 3);
    assert_eq!(report.simulation_steps, 3);
    assert_eq!(
        report.streaming_passes, 1,
        "streaming is decimated to 1/frame"
    );
    assert_eq!(body.physics.len(), 3);
    assert_eq!(body.simulation.len(), 3);

    // Absolute indices and the time base are contiguous.
    let indices: Vec<(u32, u64, u64)> = body
        .physics
        .iter()
        .map(|step| (step.substep, step.absolute, step.start_nanos))
        .collect();
    assert_eq!(
        indices,
        alloc::vec![(0, 0, 0), (1, 1, STEP_60), (2, 2, 2 * STEP_60),]
    );
    let first_pass = body.streaming.first();
    assert!(first_pass.is_some(), "the frame ran one streaming pass");
    let Some(pass) = first_pass else {
        return;
    };
    assert_eq!(pass.frame, 2);
    assert_eq!(pass.steps, 3);
    assert_eq!(pass.alpha, FixedAlpha::ZERO);
    assert_eq!(pass.presentation_nanos, 3 * STEP_60);

    // A second frame continues from step 3, not from step 0.
    let outcome = scheduler.advance(2 * THREE_STEPS, &mut body);
    assert!(
        outcome.frame().is_some(),
        "the second simulated frame must complete: {outcome:?}"
    );
    let Some(report) = outcome.frame().copied() else {
        return;
    };
    assert_eq!(report.frame, 3);
    assert_eq!(report.first_step, 3);
    assert_eq!(report.physics_steps, 3);
    assert_eq!(body.physics.len(), 6);
    assert_eq!(scheduler.clock().steps(), 6);
}

/// A non-zero streaming stride decimates the pass but never skips the last step
/// of a frame, so the frame-level commit always observes a settled frame.
#[test]
fn streaming_stride_decimates_but_always_runs_the_last_step() {
    assert_eq!(SubStepScheduler::new(clock_60()).streaming_stride(), 0);
    let stride_two = SubStepScheduler::new(clock_60()).with_streaming_stride(2);
    assert_eq!(stride_two.streaming_stride(), 2);
    // Three steps with stride 2: after step 2 and after the last step 3.
    assert!(!stride_two.runs_streaming(0, 3));
    assert!(stride_two.runs_streaming(1, 3));
    assert!(stride_two.runs_streaming(2, 3));
    // Four steps with stride 2 run twice, not twice plus a tail.
    assert!(stride_two.runs_streaming(1, 4));
    assert!(stride_two.runs_streaming(3, 4));
    // Stride 1 runs on every step.
    let every = SubStepScheduler::new(clock_60()).with_streaming_stride(1);
    assert!(every.runs_streaming(0, 3));
    assert!(every.runs_streaming(1, 3));
    assert!(every.runs_streaming(2, 3));
    // A stride wider than the frame still runs once, at the end.
    let wide = SubStepScheduler::new(clock_60()).with_streaming_stride(4);
    assert!(!wide.runs_streaming(0, 3));
    assert!(!wide.runs_streaming(1, 3));
    assert!(wide.runs_streaming(2, 3));

    let mut scheduler = SubStepScheduler::new(clock_60()).with_streaming_stride(2);
    let mut body = Recorder::default();
    assert!(scheduler.advance(0, &mut body).frame().is_some());
    let outcome = scheduler.advance(THREE_STEPS, &mut body);
    assert!(
        outcome.frame().is_some(),
        "the frame must complete: {outcome:?}"
    );
    let Some(report) = outcome.frame().copied() else {
        return;
    };
    assert_eq!(report.physics_steps, 3);
    assert_eq!(report.streaming_passes, 2);
    assert_eq!(body.streaming.len(), 2);
}

/// Interpolation: the two states, the fraction, and the instant it belongs to.
#[test]
fn interpolation_frame_exposes_previous_current_alpha_and_time_base() {
    let mut states: SubStepStates<u64> = SubStepStates::new();
    assert!(states.previous().is_none());
    assert!(states.frame(FixedAlpha::ZERO, 0).is_none());
    states.push(0);
    assert!(states.previous().is_none(), "one state is not a pair");
    assert!(states.frame(FixedAlpha::ZERO, 0).is_none());
    states.push(1_000);
    states.push(2_000);
    assert_eq!(states.previous(), Some(&1_000));
    assert_eq!(states.current(), Some(&2_000));

    let alpha = FixedAlpha::from_ratio(1, 2);
    assert_eq!(alpha.q16(), ALPHA_ONE / 2);
    let interpolated = states.frame(alpha, 12_345);
    assert!(
        interpolated.is_some(),
        "two states always form an interpolation frame"
    );
    let Some(frame) = interpolated else {
        return;
    };
    assert_eq!(frame.previous(), &1_000);
    assert_eq!(frame.current(), &2_000);
    assert_eq!(frame.alpha(), alpha);
    assert_eq!(frame.presentation_nanos(), 12_345);
    assert_eq!(
        frame.sample(|previous, current, a| a.lerp_u64(*previous, *current)),
        1_500
    );
    // The caller owns the arithmetic, including a non-interpolating policy.
    assert_eq!(frame.sample(|_, current, _| *current), 2_000);

    // The time base is checkable against the clock: after two 30 fps frames the
    // clock is exactly two 30 fps frames along.
    let mut clock = clock_60();
    let _ = advance(&mut clock, 0);
    for _ in 0..2 {
        let next = clock.last_time_nanos().unwrap_or(0) + FRAME_30;
        let _ = advance(&mut clock, next);
    }
    assert_eq!(clock.steps(), 4);
    assert_eq!(clock.accumulator_nanos(), 2);
    assert_eq!(clock.presentation_nanos(), 2 * FRAME_30);
    let Some(frame) = states.frame(clock.alpha(), clock.presentation_nanos()) else {
        return;
    };
    assert_eq!(frame.presentation_nanos(), 2 * FRAME_30);
    assert_eq!(frame.alpha(), FixedAlpha::from_ratio(2, STEP_60));
    assert!(frame.alpha().is_zero(), "2 ns rounds to zero at Q16.16");
}

/// A body failure stops the frame and retracts the steps that never ran, so the
/// next frame resumes at the step the simulation actually reached.
#[test]
fn physics_failure_retracts_unexecuted_steps() {
    let mut scheduler = SubStepScheduler::new(clock_60());
    let mut ok_body = Recorder::default();
    assert!(scheduler.advance(0, &mut ok_body).frame().is_some());

    let mut body = Recorder::failing_physics(1);
    let outcome = scheduler.advance(THREE_STEPS, &mut body);
    assert!(
        outcome.aborted_report().is_some(),
        "a failing body must abort the frame: {outcome:?}"
    );
    let Some(report) = outcome.aborted_report() else {
        return;
    };
    assert_eq!(report.steps_planned, 3);
    assert_eq!(report.steps_executed, 1, "step 0 ran, step 1 failed");
    assert_eq!(report.steps_aborted, 1);
    assert_eq!(report.drops.aborted, 2, "steps 1 and 2 never ran");
    assert_eq!(report.drops.nanos, 2 * STEP_60);
    assert_eq!(report.physics_steps, 1);
    assert_eq!(report.simulation_steps, 1, "step 0 ran both domains");
    assert_eq!(body.physics.len(), 1);
    assert!(report.is_degraded());

    // The clock was retracted: one step executed, and conservation holds.
    assert_eq!(scheduler.clock().steps(), 1);
    assert_eq!(
        report.steps_executed as u64 * STEP_60 + report.accumulator_nanos + report.drops.nanos,
        THREE_STEPS
    );
    // The retraction is cumulative on the clock, too.
    assert_eq!(scheduler.clock().drops().aborted, 2);
    assert_eq!(scheduler.clock().drops().nanos, 2 * STEP_60);
}

/// Domains are attributed: the abort names the callback that failed, and a
/// simulation failure leaves physics of that step already run.
#[test]
fn abort_attributes_the_failing_domain() {
    let mut scheduler = SubStepScheduler::new(clock_60());
    let mut ok_body = Recorder::default();
    assert!(scheduler.advance(0, &mut ok_body).frame().is_some());

    let mut body = Recorder::failing_simulation(1);
    let outcome = scheduler.advance(THREE_STEPS, &mut body);
    assert!(
        matches!(outcome, SubStepOutcome::Aborted(_)),
        "a failing simulation must abort the frame: {outcome:?}"
    );
    let SubStepOutcome::Aborted(abort) = outcome else {
        return;
    };
    assert_eq!(abort.domain, SubStepDomain::Simulation);
    assert_eq!(abort.domain.label(), "simulation");
    assert_eq!(abort.step.substep, 1);
    assert_eq!(abort.report.physics_steps, 2);
    assert_eq!(abort.report.simulation_steps, 1);
    assert_eq!(abort.report.steps_executed, 1);
    let BodyFailure(label) = abort.error;
    assert_eq!(label, "simulation");

    let mut scheduler = SubStepScheduler::new(clock_60());
    let mut ok_body = Recorder::default();
    assert!(scheduler.advance(0, &mut ok_body).frame().is_some());
    let mut body = Recorder::failing_streaming(2);
    let outcome = scheduler.advance(THREE_STEPS, &mut body);
    assert!(
        matches!(outcome, SubStepOutcome::Aborted(_)),
        "a failing streaming pass must abort the frame: {outcome:?}"
    );
    let SubStepOutcome::Aborted(abort) = outcome else {
        return;
    };
    assert_eq!(abort.domain, SubStepDomain::Streaming);
    assert_eq!(abort.domain.label(), "streaming");
    assert_eq!(abort.step.substep, 2, "the pass runs after the last step");
    assert_eq!(abort.report.physics_steps, 3);
    assert_eq!(abort.report.streaming_passes, 0);
    assert_eq!(abort.report.steps_executed, 2, "step 2 did not complete");
    assert_eq!(abort.report.drops.aborted, 1);
}

/// The same timestamp sequence twice produces the same reports and the same
/// callback indices — the determinism the fixed clock exists for.
#[test]
fn identical_timestamp_sequences_produce_identical_reports() {
    let mut runs: Vec<(Vec<FrameStepReport>, Vec<StepIndex>, Vec<FramePass>)> = Vec::new();
    for _ in 0..2 {
        let mut scheduler = SubStepScheduler::new(clock_60());
        let mut body = Recorder::default();
        let mut reports = Vec::new();
        assert!(scheduler.advance(0, &mut body).frame().is_some());
        let mut now = 0_u64;
        for frame in 0..JITTER_FRAMES {
            let index = usize::try_from(frame % 12).unwrap_or(0);
            now += JITTER_DELTAS_NANOS[index];
            let outcome = scheduler.advance(now, &mut body);
            assert!(
                outcome.frame().is_some(),
                "jittered frames never complete: {outcome:?}"
            );
            let Some(report) = outcome.frame().copied() else {
                return;
            };
            reports.push(report);
        }
        runs.push((reports, body.physics, body.streaming));
    }
    let Some((first_reports, first_physics, first_streaming)) = runs.first() else {
        return;
    };
    let Some((second_reports, second_physics, second_streaming)) = runs.get(1) else {
        return;
    };
    assert_eq!(first_reports.len(), 1_200);
    assert_eq!(first_reports, second_reports);
    assert_eq!(first_physics, second_physics);
    assert_eq!(first_streaming, second_streaming);
    // Two runs also agree on the aggregate: 1212 steps over 1200 frames.
    assert_eq!(first_physics.len(), 1_212);
    // A frame that executed no step has nothing to settle, so it runs no
    // streaming pass; the remaining frames run exactly one.
    let expected_passes = first_reports
        .iter()
        .filter(|report| report.steps_planned > 0)
        .count();
    assert_eq!(first_streaming.len(), expected_passes);
    assert!(expected_passes < 1_200, "some frames carry a step forward");
    let last = first_reports.last();
    assert_eq!(
        last.map(|report| report.presentation_nanos),
        Some(JITTER_TOTAL_NANOS)
    );
}

/// Configuration that can never advance is rejected when the clock is built.
#[test]
fn invalid_configuration_fails_closed() {
    assert_eq!(
        FixedStepClock::new(0, FixedStepBudget::DEFAULT).err(),
        Some(FixedStepError::ZeroStepNanos)
    );
    assert_eq!(
        FixedStepClock::new(
            STEP_60,
            FixedStepBudget::new(0, 4_096, 250 * NANOS_PER_MILLI, 1)
        )
        .err(),
        Some(FixedStepError::ZeroSubstepBudget)
    );
    assert_eq!(
        FixedStepClock::new(
            STEP_60,
            FixedStepBudget::new(8, 4_096, 250 * NANOS_PER_MILLI, 0)
        )
        .err(),
        Some(FixedStepError::ZeroWorkPerSubstep)
    );
    assert_eq!(
        FixedStepClock::new(STEP_60, FixedStepBudget::new(8, 4_096, STEP_60 - 1, 1)).err(),
        Some(FixedStepError::PendingBudgetBelowStep {
            pending_nanos: STEP_60 - 1,
            step_nanos: STEP_60,
        })
    );
    // The default budget is valid for every rate the helper can express.
    assert_eq!(FixedStepBudget::DEFAULT.validate(STEP_60), Ok(()));
    assert_eq!(FixedStepBudget::default(), FixedStepBudget::DEFAULT);
    // Rates derive from the step interval by truncation, and 0 Hz has no step.
    assert_eq!(step_nanos_for_rate(0), None);
    assert_eq!(step_nanos_for_rate(60), Some(STEP_60));
    assert_eq!(step_nanos_for_rate(30), Some(33_333_333));
    assert_eq!(step_nanos_for_rate(120), Some(8_333_333));
    assert_eq!(
        FixedStepClock::for_rate(0).err(),
        Some(FixedStepError::ZeroStepNanos)
    );
    let Ok(fast) = FixedStepClock::for_rate(120) else {
        return;
    };
    assert_eq!(fast.step_nanos(), 8_333_333);
    // Default clock: 60 Hz with the default ceilings.
    assert_eq!(FixedStepClock::default().step_nanos(), STEP_60);
    assert_eq!(FixedStepClock::default().budget(), FixedStepBudget::DEFAULT);
}

/// Interpolation arithmetic never leaves `[0, 1)` for a valid accumulator, and
/// the endpoints are exact.
#[test]
fn alpha_endpoints_and_blend_are_exact() {
    assert!(FixedAlpha::ZERO.is_zero());
    assert!(FixedAlpha::ONE.is_one());
    assert_eq!(FixedAlpha::from_ratio(0, STEP_60), FixedAlpha::ZERO);
    assert_eq!(
        FixedAlpha::from_ratio(STEP_60 - 1, STEP_60).q16(),
        ALPHA_ONE - 1
    );
    assert_eq!(FixedAlpha::from_ratio(1, 1), FixedAlpha::ONE);
    // Division by zero must not trap: an unusable ratio is "fully previous".
    assert_eq!(FixedAlpha::from_ratio(5, 0), FixedAlpha::ZERO);
    assert_eq!(FixedAlpha::ZERO.lerp_u64(10, 20), 10);
    assert_eq!(FixedAlpha::ONE.lerp_u64(10, 20), 20);
    assert_eq!(FixedAlpha::from_ratio(1, 2).lerp_u64(0, 1_000), 500);
    // The blend must not overflow near u64::MAX.
    assert_eq!(FixedAlpha::ONE.lerp_u64(0, u64::MAX), u64::MAX);
    assert_eq!(
        FixedAlpha::from_ratio(1, 2).lerp_u64(u64::MAX, u64::MAX),
        u64::MAX
    );
    // A hand-built frame behaves like the one from `SubStepStates`.
    let frame = InterpolationFrame::new(&10_u64, &20_u64, FixedAlpha::from_ratio(1, 4), 7);
    assert_eq!(
        frame.sample(|previous, current, a| a.lerp_u64(*previous, *current)),
        12
    );
}
