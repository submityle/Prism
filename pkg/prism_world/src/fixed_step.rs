//! Fixed-step clock, sub-step scheduling and the interpolation seam.
//!
//! Every other tick path in this crate assumes *one call is one tick*: the
//! streaming driver, the HLOD section and the unified transaction all advance
//! by exactly one. That assumption is wrong the moment a host feeds a real
//! frame delta in, because a delta is a wall-clock duration while a tick is a
//! simulation step. This module turns the former into the latter with integer
//! arithmetic only, and then schedules the N steps one frame may run.
//!
//! # Time is integer nanoseconds
//!
//! The clock never touches a floating point value. A step interval is a
//! `u64` count of nanoseconds, the accumulator is a `u64` remainder, and the
//! interpolation fraction is Q16.16 in an integer [`FixedAlpha`]. Three
//! properties follow, and each one is asserted by the tests in
//! `pkg/prism_world/text/unit/fixed_step.rs`:
//!
//! 1. **Conservation.** For every frame,
//!    `accumulator_before + delta == executed * step + accumulator_after + dropped`.
//!    No nanosecond is invented and none silently disappears: time that is not
//!    simulated is either still in the accumulator or counted in
//!    [`StepDrops`].
//! 2. **No drift under a fractional frame rate.** A 30 Hz display feeding
//!    `33_333_333` ns per frame with a `16_666_666` ns step runs exactly two
//!    steps per frame and leaves `1` ns in the accumulator, so after 1000
//!    frames the accumulator is `1000` ns and the step count is exactly 2000.
//! 3. **Replayability.** Identical input sequences produce identical
//!    [`FixedStepAdvance`] and [`FrameStepReport`] values, including the
//!    degradation counters, because nothing timing-dependent is observed.
//!
//! # Fail-closed degradation, never unbounded catch-up
//!
//! A five second stall asks for 300 steps at 16.6 ms. Running them would
//! freeze the frame that is *already late*, so three ceilings are applied
//! before any body runs, in this order:
//!
//! 1. [`FixedStepBudget::max_pending_nanos`] — how much of the elapsed time
//!    this frame admits at all. The rest is discarded and counted.
//! 2. [`FixedStepBudget::max_substeps_per_frame`] — the per-frame step cap.
//! 3. [`FixedStepBudget::max_work_units_per_frame`] — the per-frame work
//!    ceiling, priced by [`FixedStepBudget::work_units_per_substep`].
//!
//! A frame that hits a ceiling reports the denial in [`StepDrops`] and drops
//! the excess instead of deferring it, which is what makes the loop bounded:
//! the accumulator after a frame is always strictly smaller than one step, so
//! a host can never enter a fetch loop that never catches up.
//!
//! # Backwards time is an error, not zero steps
//!
//! A timestamp earlier than the previous one is rejected with
//! [`FixedStepError::NonMonotonic`] and the stepping state is left *frozen*:
//! the accumulator, the step counter and the last timestamp do not move, only
//! the diagnostic [`FixedStepClock::regressions`] counter does. A host that
//! retries with a correct timestamp therefore produces exactly the sequence it
//! would have produced had the bad timestamp never arrived — which is why
//! erroring is strictly better than silently counting zero steps, as silence
//! would hide the clock-source bug that caused it. Zero elapsed time *is*
//! legal: it yields zero steps and keeps the accumulator, because polling the
//! clock twice inside one frame is a legitimate host behaviour.

use alloc::boxed::Box;
use core::fmt;

/// Nanoseconds in one millisecond.
pub const NANOS_PER_MILLI: u64 = 1_000_000;

/// Nanoseconds in one second.
pub const NANOS_PER_SECOND: u64 = 1_000_000_000;

/// Fixed-point one of [`FixedAlpha`], i.e. the whole of a sub-step.
pub const ALPHA_ONE: u32 = 1 << 16;

/// Step interval, in nanoseconds, of a `hertz`-rate simulation clock.
///
/// The division truncates, so the interval is never *longer* than the nominal
/// frame it has to fit into: a 60 Hz clock gets `16_666_666` ns, and a frame
/// that arrives exactly `16_666_666` ns later runs exactly one step instead of
/// oscillating between zero and one.
///
/// Returns `None` for a zero rate, which has no meaningful interval.
pub const fn step_nanos_for_rate(hertz: u32) -> Option<u64> {
    if hertz == 0 {
        return None;
    }
    Some(NANOS_PER_SECOND / hertz as u64)
}

/// Why a clock could not be built or could not accept a timestamp.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum FixedStepError {
    /// The step interval was zero, which would divide by zero.
    ZeroStepNanos,
    /// The per-frame sub-step cap was zero, which would never advance.
    ZeroSubstepBudget,
    /// The per-frame work ceiling could not price a single sub-step.
    ZeroWorkPerSubstep,
    /// The pending-time ceiling is smaller than one step, so no frame could
    /// ever execute a step.
    PendingBudgetBelowStep {
        /// The ceiling that was configured.
        pending_nanos: u64,
        /// The step interval it had to cover.
        step_nanos: u64,
    },
    /// The timestamp is earlier than the previous one.
    NonMonotonic {
        /// The last timestamp the clock accepted.
        last: u64,
        /// The timestamp that was rejected.
        now: u64,
    },
}

impl fmt::Display for FixedStepError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroStepNanos => formatter.write_str("fixed step interval is zero"),
            Self::ZeroSubstepBudget => formatter.write_str("sub-step budget is zero"),
            Self::ZeroWorkPerSubstep => formatter.write_str("work per sub-step is zero"),
            Self::PendingBudgetBelowStep {
                pending_nanos,
                step_nanos,
            } => write!(
                formatter,
                "pending budget {pending_nanos} ns is below one step of {step_nanos} ns"
            ),
            Self::NonMonotonic { last, now } => {
                write!(formatter, "time went backwards: {now} ns after {last} ns")
            }
        }
    }
}

impl core::error::Error for FixedStepError {}

/// Per-frame ceilings of the fixed-step loop.
///
/// All three ceilings are *work* or *time* ceilings checked before a body runs,
/// never a deadline measured while it runs: a wall-clock ceiling could not be
/// replayed, and the whole loop is specified to be a pure function of its
/// inputs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FixedStepBudget {
    /// Maximum fixed steps one frame may execute.
    pub max_substeps_per_frame: u32,
    /// Maximum work units one frame may spend.
    pub max_work_units_per_frame: u64,
    /// Maximum elapsed time one frame admits, in nanoseconds.
    ///
    /// Time beyond this ceiling is discarded rather than accumulated, which is
    /// what stops a long stall from turning into an unbounded catch-up.
    pub max_pending_nanos: u64,
    /// Declared cost of one sub-step, in work units.
    ///
    /// The loop cannot measure work, so the host prices it: the work ceiling is
    /// divided by this price to get a step ceiling, which keeps the decision
    /// deterministic and checkable before the work happens.
    pub work_units_per_substep: u64,
}

impl FixedStepBudget {
    /// Eight steps, 4096 work units, 250 ms of admitted time per frame, and one
    /// work unit per sub-step.
    pub const DEFAULT: Self = Self {
        max_substeps_per_frame: 8,
        max_work_units_per_frame: 4096,
        max_pending_nanos: 250 * NANOS_PER_MILLI,
        work_units_per_substep: 1,
    };

    /// Builds a budget from its four ceilings.
    pub const fn new(
        max_substeps_per_frame: u32,
        max_work_units_per_frame: u64,
        max_pending_nanos: u64,
        work_units_per_substep: u64,
    ) -> Self {
        Self {
            max_substeps_per_frame,
            max_work_units_per_frame,
            max_pending_nanos,
            work_units_per_substep,
        }
    }

    /// Steps the work ceiling can afford, saturating at the sub-step cap.
    ///
    /// A zero [`Self::work_units_per_substep`] is rejected by
    /// [`Self::validate`], so the division here always has a nonzero divisor
    /// once a clock exists.
    pub const fn work_capped_steps(&self) -> u64 {
        if self.work_units_per_substep == 0 {
            return 0;
        }
        let steps = self.max_work_units_per_frame / self.work_units_per_substep;
        if steps > self.max_substeps_per_frame as u64 {
            self.max_substeps_per_frame as u64
        } else {
            steps
        }
    }

    /// Checks the four ceilings against the step interval they must cover.
    pub const fn validate(&self, step_nanos: u64) -> Result<(), FixedStepError> {
        if step_nanos == 0 {
            return Err(FixedStepError::ZeroStepNanos);
        }
        if self.max_substeps_per_frame == 0 {
            return Err(FixedStepError::ZeroSubstepBudget);
        }
        if self.work_units_per_substep == 0 {
            return Err(FixedStepError::ZeroWorkPerSubstep);
        }
        if self.max_pending_nanos < step_nanos {
            return Err(FixedStepError::PendingBudgetBelowStep {
                pending_nanos: self.max_pending_nanos,
                step_nanos,
            });
        }
        Ok(())
    }
}

impl Default for FixedStepBudget {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Sub-step time that was not simulated, in the units each ceiling counts.
///
/// The three counters are cumulative over the run, so a host can report a
/// degradation rate rather than a single frame's hiccup.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct StepDrops {
    /// Steps denied by [`FixedStepBudget::max_substeps_per_frame`].
    pub substeps: u64,
    /// Steps denied by [`FixedStepBudget::max_work_units_per_frame`].
    pub work: u64,
    /// Time denied by [`FixedStepBudget::max_pending_nanos`], in nanoseconds.
    ///
    /// Expressed in time rather than steps because the ceiling itself is a time
    /// ceiling: a frame may be denied a fraction of a step worth of time and
    /// still execute every step it asked for.
    pub pending_nanos: u64,
    /// Steps abandoned because a body failed mid-frame (fail-closed).
    pub aborted: u64,
    /// Total time discarded, `substeps + work + aborted` steps plus
    /// [`Self::pending_nanos`], in nanoseconds.
    pub nanos: u64,
}

impl StepDrops {
    /// No denial at all.
    pub const NONE: Self = Self {
        substeps: 0,
        work: 0,
        pending_nanos: 0,
        aborted: 0,
        nanos: 0,
    };

    /// Whether this frame degraded at all.
    pub const fn is_degraded(&self) -> bool {
        self.substeps != 0 || self.work != 0 || self.pending_nanos != 0 || self.aborted != 0
    }

    /// Sum of two drop reports without wrapping.
    pub const fn saturating_add(&self, other: Self) -> Self {
        Self {
            substeps: self.substeps.saturating_add(other.substeps),
            work: self.work.saturating_add(other.work),
            pending_nanos: self.pending_nanos.saturating_add(other.pending_nanos),
            aborted: self.aborted.saturating_add(other.aborted),
            nanos: self.nanos.saturating_add(other.nanos),
        }
    }
}

/// Q16.16 fraction between two adjacent sub-steps.
///
/// `0` means "exactly at the previous sub-step", [`ALPHA_ONE`] means "exactly
/// at the current one". The clock derives it from the accumulator as
/// `residual / step`, so it is a pure function of the leftover integer time and
/// never of a measured duration.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub struct FixedAlpha(u32);

impl FixedAlpha {
    /// Exactly at the previous sub-step.
    pub const ZERO: Self = Self(0);

    /// Exactly at the current sub-step.
    pub const ONE: Self = Self(ALPHA_ONE);

    /// Wraps a raw Q16.16 value, clamping to `[0, 1]`.
    pub const fn from_q16(value: u32) -> Self {
        if value > ALPHA_ONE {
            Self(ALPHA_ONE)
        } else {
            Self(value)
        }
    }

    /// Raw Q16.16 value.
    pub const fn q16(self) -> u32 {
        self.0
    }

    /// Ratio between two integer times, clamped to `[0, 1]`.
    ///
    /// A zero denominator has no ratio and yields [`Self::ZERO`], which keeps
    /// the conversion total instead of introducing a panic path.
    pub fn from_ratio(numerator: u64, denominator: u64) -> Self {
        if denominator == 0 {
            return Self::ZERO;
        }
        let scaled = u128::from(numerator) * u128::from(ALPHA_ONE) / u128::from(denominator);
        if scaled > u128::from(ALPHA_ONE) {
            return Self::ONE;
        }
        Self(u32::try_from(scaled).unwrap_or(ALPHA_ONE))
    }

    /// Whether the fraction is exactly zero.
    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }

    /// Whether the fraction is exactly one.
    pub const fn is_one(self) -> bool {
        self.0 == ALPHA_ONE
    }

    /// Interpolates two unsigned values without wrapping through a negative
    /// intermediate.
    pub fn lerp_u64(self, previous: u64, current: u64) -> u64 {
        let delta = i128::from(current) - i128::from(previous);
        let scaled = delta * i128::from(self.0) / i128::from(ALPHA_ONE);
        let value = i128::from(previous) + scaled;
        if value < 0 {
            return 0;
        }
        u64::try_from(value).unwrap_or(u64::MAX)
    }
}

/// One frame's worth of clock decision, before any body runs.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FixedStepAdvance {
    /// One-based frame number this decision belongs to.
    pub frame: u64,
    /// Whether this call only established the time origin.
    ///
    /// The first timestamp a clock sees defines `t = 0`; nothing has elapsed
    /// yet, so it never simulates.
    pub origin: bool,
    /// Whether the elapsed time was exactly zero.
    pub idle: bool,
    /// Elapsed time this frame observed, in nanoseconds.
    pub delta_nanos: u64,
    /// Elapsed time this frame admitted, in nanoseconds.
    pub admitted_nanos: u64,
    /// Steps the raw elapsed time asked for, ignoring every ceiling.
    pub steps_requested: u64,
    /// Steps this frame may execute, after every ceiling.
    pub steps_executed: u32,
    /// Absolute index of the first step of this frame.
    pub first_step: u64,
    /// Accumulator after this frame, always smaller than one step.
    pub accumulator_nanos: u64,
    /// Interpolation fraction of the leftover accumulator.
    pub alpha: FixedAlpha,
    /// Time and steps this frame dropped.
    pub drops: StepDrops,
}

impl FixedStepAdvance {
    /// Steps this frame asked for but did not execute.
    pub const fn dropped_steps(&self) -> u64 {
        self.steps_requested
            .saturating_sub(self.steps_executed as u64)
    }

    /// Absolute index of the last executed step, if any.
    pub const fn last_step(&self) -> Option<u64> {
        if self.steps_executed == 0 {
            return None;
        }
        Some(
            self.first_step
                .saturating_add(self.steps_executed as u64 - 1),
        )
    }

    /// Whether any ceiling denied work this frame.
    pub const fn is_degraded(&self) -> bool {
        self.drops.is_degraded()
    }
}

/// Integer fixed-step clock.
///
/// The clock owns the accumulator and every counter; it never observes a body,
/// which is what lets [`Self::advance`] be a pure function of the timestamp
/// sequence and the budget.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FixedStepClock {
    step_nanos: u64,
    budget: FixedStepBudget,
    accumulator_nanos: u64,
    last_time_nanos: Option<u64>,
    steps: u64,
    frames: u64,
    drops: StepDrops,
    idle_frames: u64,
    regressions: u64,
    alpha: FixedAlpha,
}

impl Default for FixedStepClock {
    /// A 60 Hz clock with the [`FixedStepBudget::DEFAULT`] ceilings.
    ///
    /// The engine's default simulation rate is 60 Hz, so this is the clock a
    /// host gets from [`Default`] rather than an arbitrary placeholder.
    fn default() -> Self {
        Self {
            step_nanos: 16_666_666,
            budget: FixedStepBudget::DEFAULT,
            accumulator_nanos: 0,
            last_time_nanos: None,
            steps: 0,
            frames: 0,
            drops: StepDrops::NONE,
            idle_frames: 0,
            regressions: 0,
            alpha: FixedAlpha::ZERO,
        }
    }
}

impl FixedStepClock {
    /// Builds a clock for `step_nanos` with the given per-frame ceilings.
    ///
    /// Fails closed on any configuration that could never advance, so a host
    /// cannot create a clock that silently runs zero steps forever.
    pub fn new(step_nanos: u64, budget: FixedStepBudget) -> Result<Self, FixedStepError> {
        budget.validate(step_nanos)?;
        Ok(Self {
            step_nanos,
            budget,
            accumulator_nanos: 0,
            last_time_nanos: None,
            steps: 0,
            frames: 0,
            drops: StepDrops::NONE,
            idle_frames: 0,
            regressions: 0,
            alpha: FixedAlpha::ZERO,
        })
    }

    /// Clock of a `hertz`-rate simulation with default ceilings.
    pub fn for_rate(hertz: u32) -> Result<Self, FixedStepError> {
        let step = step_nanos_for_rate(hertz).ok_or(FixedStepError::ZeroStepNanos)?;
        Self::new(step, FixedStepBudget::DEFAULT)
    }

    /// Step interval, in nanoseconds.
    pub const fn step_nanos(&self) -> u64 {
        self.step_nanos
    }

    /// Per-frame ceilings.
    pub const fn budget(&self) -> FixedStepBudget {
        self.budget
    }

    /// Leftover time not yet simulated, always smaller than one step.
    pub const fn accumulator_nanos(&self) -> u64 {
        self.accumulator_nanos
    }

    /// Absolute step index of the next step to execute.
    pub const fn steps(&self) -> u64 {
        self.steps
    }

    /// Frames advanced, including origin and idle frames.
    pub const fn frames(&self) -> u64 {
        self.frames
    }

    /// Cumulative drops.
    pub const fn drops(&self) -> StepDrops {
        self.drops
    }

    /// Frames whose elapsed time was exactly zero.
    pub const fn idle_frames(&self) -> u64 {
        self.idle_frames
    }

    /// Timestamps rejected because they went backwards.
    pub const fn regressions(&self) -> u64 {
        self.regressions
    }

    /// Interpolation fraction of the current accumulator.
    pub const fn alpha(&self) -> FixedAlpha {
        self.alpha
    }

    /// Simulated time, `steps * step`.
    pub const fn simulated_nanos(&self) -> u64 {
        self.steps.saturating_mul(self.step_nanos)
    }

    /// Render time base, `simulated_nanos + accumulator`.
    ///
    /// This is the instant the renderer is drawing: the last simulated step
    /// plus the fraction of the next step that has already elapsed. It is
    /// monotonic in the accepted timestamps and exact in integer nanoseconds,
    /// so an interpolation test can assert it instead of trusting a float.
    pub const fn presentation_nanos(&self) -> u64 {
        self.simulated_nanos()
            .saturating_add(self.accumulator_nanos)
    }

    /// Last accepted timestamp, if any.
    pub const fn last_time_nanos(&self) -> Option<u64> {
        self.last_time_nanos
    }

    /// Advances the clock to `now_nanos` and returns the frame's decision.
    ///
    /// The first call only establishes the origin. A timestamp equal to the
    /// previous one is a legal idle frame. A timestamp *earlier* than the
    /// previous one is [`FixedStepError::NonMonotonic`] and leaves the stepping
    /// state untouched apart from [`Self::regressions`].
    pub fn advance(&mut self, now_nanos: u64) -> Result<FixedStepAdvance, FixedStepError> {
        let Some(last) = self.last_time_nanos else {
            self.last_time_nanos = Some(now_nanos);
            self.frames = self.frames.saturating_add(1);
            return Ok(FixedStepAdvance {
                frame: self.frames,
                origin: true,
                idle: true,
                delta_nanos: 0,
                admitted_nanos: 0,
                steps_requested: 0,
                steps_executed: 0,
                first_step: self.steps,
                accumulator_nanos: self.accumulator_nanos,
                alpha: self.alpha,
                drops: StepDrops::NONE,
            });
        };
        if now_nanos < last {
            self.regressions = self.regressions.saturating_add(1);
            return Err(FixedStepError::NonMonotonic {
                last,
                now: now_nanos,
            });
        }
        let delta = now_nanos - last;
        self.last_time_nanos = Some(now_nanos);
        self.frames = self.frames.saturating_add(1);
        if delta == 0 {
            self.idle_frames = self.idle_frames.saturating_add(1);
            return Ok(FixedStepAdvance {
                frame: self.frames,
                origin: false,
                idle: true,
                delta_nanos: 0,
                admitted_nanos: 0,
                steps_requested: 0,
                steps_executed: 0,
                first_step: self.steps,
                accumulator_nanos: self.accumulator_nanos,
                alpha: self.alpha,
                drops: StepDrops::NONE,
            });
        }

        let step = self.step_nanos;
        let total = self.accumulator_nanos.saturating_add(delta);
        let steps_requested = total / step;

        // Ceiling 1: admitted time. Everything above it is discarded, never
        // carried, so a stall cannot become a debt this frame pays back.
        let admitted = if total > self.budget.max_pending_nanos {
            self.budget.max_pending_nanos
        } else {
            total
        };
        let pending_nanos = total - admitted;

        // Ceiling 2 then 3: sub-step cap, then work cap. Clamping sequentially
        // keeps the attribution exact, so `substeps + work + aborted` always
        // equals the number of steps the caps removed.
        let mut executed = admitted / step;
        let mut denied_substeps: u64 = 0;
        let mut denied_work: u64 = 0;
        let substep_cap = u64::from(self.budget.max_substeps_per_frame);
        if executed > substep_cap {
            denied_substeps = executed - substep_cap;
            executed = substep_cap;
        }
        let work_cap = self.budget.work_capped_steps();
        if executed > work_cap {
            denied_work = executed - work_cap;
            executed = work_cap;
        }

        // The accumulator keeps only the sub-step remainder of the admitted
        // time. Deriving it by subtraction would leave a whole step behind
        // whenever a ceiling denied one: `admitted - executed * step` is a full
        // `step` in that case, and the next frame would then execute the step
        // this frame refused to run — the catch-up a ceiling exists to prevent.
        // The denied steps' time is already accounted as dropped below, so the
        // remainder is the only part that may survive.
        let residual = admitted % step;
        let dropped_nanos = pending_nanos
            .saturating_add(denied_substeps.saturating_mul(step))
            .saturating_add(denied_work.saturating_mul(step));
        let executed_steps = u32::try_from(executed).unwrap_or(u32::MAX);
        let first_step = self.steps;
        self.steps = self.steps.saturating_add(executed);
        self.accumulator_nanos = residual;
        self.alpha = FixedAlpha::from_ratio(residual, step);
        self.drops = self.drops.saturating_add(StepDrops {
            substeps: denied_substeps,
            work: denied_work,
            pending_nanos,
            aborted: 0,
            nanos: dropped_nanos,
        });
        Ok(FixedStepAdvance {
            frame: self.frames,
            origin: false,
            idle: false,
            delta_nanos: delta,
            admitted_nanos: admitted,
            steps_requested,
            steps_executed: executed_steps,
            first_step,
            accumulator_nanos: residual,
            alpha: self.alpha,
            drops: StepDrops {
                substeps: denied_substeps,
                work: denied_work,
                pending_nanos,
                aborted: 0,
                nanos: dropped_nanos,
            },
        })
    }

    /// Retracts `steps` the clock had planned but the body never executed.
    ///
    /// This is the fail-closed half of [`Self::advance`]: the clock decided N
    /// steps from pure time, and a body then failed at step `k`. The unexecuted
    /// steps must not stay counted, or the next frame would resume at a step
    /// index the simulation never reached and the conservation law would break.
    /// Their time is counted as dropped, never returned to the accumulator, so
    /// an abort can never turn into a catch-up.
    pub fn abandon_unexecuted_steps(&mut self, steps: u32) {
        if steps == 0 {
            return;
        }
        let steps = u64::from(steps);
        self.steps = self.steps.saturating_sub(steps);
        let nanos = steps.saturating_mul(self.step_nanos);
        self.drops = self.drops.saturating_add(StepDrops {
            aborted: steps,
            nanos,
            ..StepDrops::NONE
        });
    }
}

/// Which domain one sub-step callback belongs to.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum SubStepDomain {
    /// Physics, which runs on *every* executed sub-step.
    Physics,
    /// Host simulation logic, which also runs on every executed sub-step.
    Simulation,
    /// Streaming/HLOD, which may be decimated to once per frame.
    Streaming,
}

impl SubStepDomain {
    /// Stable label, used in failure reporting.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Physics => "physics",
            Self::Simulation => "simulation",
            Self::Streaming => "streaming",
        }
    }
}

/// Identity and time base of one executed fixed step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StepIndex {
    /// One-based frame this step belongs to.
    pub frame: u64,
    /// Zero-based position of this step inside its frame.
    pub substep: u32,
    /// Absolute step index since the clock was created.
    pub absolute: u64,
    /// Simulated time at the start of this step, in nanoseconds.
    pub start_nanos: u64,
    /// Step interval, in nanoseconds.
    pub dt_nanos: u64,
}

impl StepIndex {
    /// Simulated time at the end of this step.
    pub const fn end_nanos(&self) -> u64 {
        self.start_nanos.saturating_add(self.dt_nanos)
    }

    /// One-based identity of this step since the clock was created.
    ///
    /// This is the id a physics backend publishes as its commit ticket. The
    /// scheduler calls physics on every executed step and never twice for one,
    /// so consecutive steps differ by exactly one; a backend that sees a
    /// repeated id, or a gap, knows its own accounting is wrong rather than the
    /// scheduler's.
    pub const fn step_id(&self) -> u64 {
        self.absolute.saturating_add(1)
    }
}

/// One frame-level streaming/HLOD pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FramePass {
    /// One-based frame this pass belongs to.
    pub frame: u64,
    /// Sub-steps the frame executed, so the pass can size its own work.
    pub steps: u32,
    /// Interpolation fraction at the end of the frame.
    pub alpha: FixedAlpha,
    /// Render time base at the end of the frame, in nanoseconds.
    pub presentation_nanos: u64,
}

/// The frame a [`SubStepBody`] is about to run.
///
/// Published by [`SubStepBody::begin_frame`] before the first physics step of
/// the frame, *including* frames that plan no step at all, so a body can size
/// its per-frame ledger from one announcement instead of inferring it from the
/// step callbacks it happens to receive.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FramePlan {
    /// One-based frame number.
    pub frame: u64,
    /// Sub-steps the frame plans to run; `0` is a legal idle frame.
    pub steps: u32,
    /// Absolute index of the first planned step.
    pub first_step: u64,
    /// Step interval, in nanoseconds.
    pub dt_nanos: u64,
    /// Interpolation fraction at the end of the frame.
    pub alpha: FixedAlpha,
    /// Render time base at the end of the frame, in nanoseconds.
    pub presentation_nanos: u64,
}

impl FramePlan {
    /// One-based id of the step at `substep`, matching
    /// [`StepIndex::step_id`] of the call that will run it.
    pub const fn step_id_of(&self, substep: u32) -> u64 {
        self.first_step
            .saturating_add(substep as u64)
            .saturating_add(1)
    }
}

/// How much of a planned frame actually ran, published to
/// [`SubStepBody::end_frame`].
///
/// The seal is the scheduler's own accounting, handed back to the body so it
/// can assert coverage instead of trusting that every callback it expected
/// arrived. [`Self::is_complete`] is the single check a physics backend needs:
/// it is `false` for an aborted frame and for any frame whose physics passes
/// did not cover every executed step.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FrameSeal {
    /// One-based frame number.
    pub frame: u64,
    /// Sub-steps the frame planned.
    pub steps_planned: u32,
    /// Sub-steps that ran to completion.
    pub steps_executed: u32,
    /// Physics callbacks that returned successfully.
    pub physics_steps: u32,
    /// Callbacks that failed, `1` when the frame aborted.
    pub steps_aborted: u32,
    /// Whether the frame stopped early.
    pub aborted: bool,
    /// Steps the frame asked for but did not execute, abort included.
    pub dropped_steps: u64,
}

impl FrameSeal {
    /// Builds the seal of `report`, marked aborted when the frame failed.
    pub const fn from_report(report: &FrameStepReport, aborted: bool) -> Self {
        Self {
            frame: report.frame,
            steps_planned: report.steps_planned,
            steps_executed: report.steps_executed,
            physics_steps: report.physics_steps,
            steps_aborted: report.steps_aborted,
            aborted,
            dropped_steps: report.dropped_steps(),
        }
    }

    /// Whether every planned step ran physics to completion.
    pub const fn is_complete(&self) -> bool {
        !self.aborted
            && self.steps_executed == self.steps_planned
            && self.physics_steps == self.steps_planned
    }
}

/// The three domains a fixed step drives.
///
/// Physics and simulation are mandatory per sub-step; streaming is a frame
/// level pass that the scheduler may decimate. A body that has nothing to do
/// for the frame pass keeps the default no-op implementation.
pub trait SubStepBody {
    /// Failure reported by the body.
    type Error: fmt::Debug;

    /// Announces the frame the following physics steps belong to.
    ///
    /// Called exactly once per scheduled frame, before the first
    /// [`Self::physics_step`], and also for frames that plan zero steps. A
    /// physics backend commits its frame ledger here, so the number of commits
    /// and the number of announcements are the same by construction rather than
    /// by convention.
    ///
    /// Returning an error aborts the frame before any step runs and retracts
    /// every planned step, which is the fail-closed answer to "I cannot accept
    /// this many sub-steps".
    fn begin_frame(&mut self, _plan: FramePlan) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Runs physics for one executed step.
    ///
    /// Called for *every* step the clock executes, with no decimation: a
    /// physics solver that skipped a step would integrate a different time
    /// interval than the one the clock counted.
    fn physics_step(&mut self, step: StepIndex) -> Result<(), Self::Error>;

    /// Runs host simulation for one executed step.
    fn simulation_step(&mut self, _step: StepIndex) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Runs the frame-level streaming/HLOD pass.
    ///
    /// Called at least once per frame that executes a step, and at most
    /// `ceil(steps / stride)` times; see
    /// [`SubStepScheduler::with_streaming_stride`].
    fn streaming_pass(&mut self, _pass: FramePass) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Seals the frame that just ran, complete or aborted.
    ///
    /// The seal carries the scheduler's accounting, so a backend checks
    /// [`FrameSeal::is_complete`] here instead of counting callbacks on its own.
    /// This callback cannot fail: the frame is already over, and a body that
    /// disagrees with the seal has found a bug worth reporting, not a step worth
    /// retrying.
    fn end_frame(&mut self, _seal: FrameSeal) {}
}

/// One frame of sub-step scheduling.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FrameStepReport {
    /// One-based frame number.
    pub frame: u64,
    /// Whether this frame only established the time origin.
    pub origin: bool,
    /// Whether the elapsed time was exactly zero.
    pub idle: bool,
    /// Elapsed time observed, in nanoseconds.
    pub delta_nanos: u64,
    /// Elapsed time admitted by the pending ceiling, in nanoseconds.
    pub admitted_nanos: u64,
    /// Steps the raw elapsed time asked for.
    pub steps_requested: u64,
    /// Steps this frame planned after every ceiling.
    pub steps_planned: u32,
    /// Steps the body actually executed.
    pub steps_executed: u32,
    /// Steps the body failed on, if it failed.
    pub steps_aborted: u32,
    /// Absolute index of the first executed step.
    pub first_step: u64,
    /// Accumulator after the frame.
    pub accumulator_nanos: u64,
    /// Interpolation fraction after the frame.
    pub alpha: FixedAlpha,
    /// Render time base after the frame, in nanoseconds.
    pub presentation_nanos: u64,
    /// Physics callbacks run.
    pub physics_steps: u32,
    /// Simulation callbacks run.
    pub simulation_steps: u32,
    /// Streaming passes run.
    pub streaming_passes: u32,
    /// Drops of this frame, attributed per ceiling.
    pub drops: StepDrops,
}

impl FrameStepReport {
    /// Steps this frame asked for but did not execute, abort included.
    pub const fn dropped_steps(&self) -> u64 {
        self.steps_requested
            .saturating_sub(self.steps_executed as u64)
    }

    /// Whether anything degraded this frame.
    pub const fn is_degraded(&self) -> bool {
        self.drops.is_degraded()
    }

    /// Whether physics ran on every step the frame executed.
    ///
    /// The scheduler calls [`SubStepBody::physics_step`] first on every step it
    /// executes and has no path that omits one, so a complete frame reporting
    /// `false` here means a physics callback failed and the frame was aborted:
    /// the missing coverage is the dropped tail, never a silently skipped step.
    pub const fn physics_covers_all_steps(&self) -> bool {
        self.physics_steps == self.steps_executed && self.steps_executed == self.steps_planned
    }
}

/// Fail-closed abort of one frame: which domain failed, on which step, and how
/// much of the frame had already run.
#[derive(Debug)]
pub struct FrameAbort<E> {
    /// Domain whose callback failed.
    pub domain: SubStepDomain,
    /// Step the failing callback was given.
    pub step: StepIndex,
    /// Error the callback reported.
    pub error: E,
    /// What the frame had done before the failure.
    pub report: Box<FrameStepReport>,
}

/// Outcome of one scheduled frame.
#[derive(Debug)]
pub enum SubStepOutcome<E> {
    /// The frame ran to completion.
    Frame(FrameStepReport),
    /// The clock refused the timestamp; nothing ran and no state moved.
    Rejected(FixedStepError),
    /// A body failed; the frame stopped and the unexecuted steps were dropped.
    Aborted(Box<FrameAbort<E>>),
}

impl<E> SubStepOutcome<E> {
    /// Report of a completed frame.
    pub const fn frame(&self) -> Option<&FrameStepReport> {
        match self {
            Self::Frame(report) => Some(report),
            Self::Rejected(_) | Self::Aborted(_) => None,
        }
    }

    /// Report of an aborted frame, describing what had already run.
    pub fn aborted_report(&self) -> Option<&FrameStepReport> {
        match self {
            Self::Aborted(abort) => Some(&abort.report),
            Self::Frame(_) | Self::Rejected(_) => None,
        }
    }
}

/// Fixed-step clock plus the sub-step policy that turns N steps into calls.
///
/// The scheduler is the only place that decides *which* domain runs on which
/// sub-step, so physics coverage and streaming decimation are a single explicit
/// policy instead of an accident of call order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SubStepScheduler {
    clock: FixedStepClock,
    streaming_stride: u32,
}

impl SubStepScheduler {
    /// Scheduler that runs streaming once per frame, after the last step.
    pub const fn new(clock: FixedStepClock) -> Self {
        Self {
            clock,
            streaming_stride: 0,
        }
    }

    /// Scheduler with an explicit streaming stride.
    ///
    /// `0` means "once per frame": the pass runs after the last executed step,
    /// so the frame-level commit always observes the settled state. `n > 0`
    /// runs a pass after every `n`-th step *and* after the last one, because a
    /// frame that never streams would leave its commit pending forever.
    pub const fn with_streaming_stride(mut self, stride: u32) -> Self {
        self.streaming_stride = stride;
        self
    }

    /// The clock this scheduler drives.
    pub const fn clock(&self) -> &FixedStepClock {
        &self.clock
    }

    /// Mutable clock access, for reading counters between frames.
    pub const fn clock_mut(&mut self) -> &mut FixedStepClock {
        &mut self.clock
    }

    /// Streaming stride, as configured.
    pub const fn streaming_stride(&self) -> u32 {
        self.streaming_stride
    }

    /// Whether a streaming pass runs after the step at `substep` of `steps`.
    pub const fn runs_streaming(&self, substep: u32, steps: u32) -> bool {
        if steps == 0 {
            return false;
        }
        if self.streaming_stride == 0 {
            return substep + 1 == steps;
        }
        let position = substep.wrapping_add(1);
        position.is_multiple_of(self.streaming_stride) || position == steps
    }

    /// Advances the clock to `now_nanos` and runs the frame against `body`.
    ///
    /// Order inside a frame is fixed: for each executed step, physics first,
    /// then simulation, then — when the stride says so — the streaming pass.
    /// Physics therefore never observes a simulation result of its own step,
    /// and the streaming pass always observes a fully stepped frame.
    pub fn advance<B>(&mut self, now_nanos: u64, body: &mut B) -> SubStepOutcome<B::Error>
    where
        B: SubStepBody,
    {
        let advance = match self.clock.advance(now_nanos) {
            Ok(advance) => advance,
            Err(error) => return SubStepOutcome::Rejected(error),
        };
        let mut report = FrameStepReport {
            frame: advance.frame,
            origin: advance.origin,
            idle: advance.idle,
            delta_nanos: advance.delta_nanos,
            admitted_nanos: advance.admitted_nanos,
            steps_requested: advance.steps_requested,
            steps_planned: advance.steps_executed,
            steps_executed: 0,
            steps_aborted: 0,
            first_step: advance.first_step,
            accumulator_nanos: advance.accumulator_nanos,
            alpha: advance.alpha,
            presentation_nanos: self.clock.presentation_nanos(),
            physics_steps: 0,
            simulation_steps: 0,
            streaming_passes: 0,
            drops: advance.drops,
        };
        let planned = advance.steps_executed;
        let plan = FramePlan {
            frame: advance.frame,
            steps: planned,
            first_step: advance.first_step,
            dt_nanos: self.clock.step_nanos(),
            alpha: report.alpha,
            presentation_nanos: report.presentation_nanos,
        };
        if let Err(error) = body.begin_frame(plan) {
            let step = StepIndex {
                frame: advance.frame,
                substep: 0,
                absolute: advance.first_step,
                start_nanos: advance.first_step.saturating_mul(self.clock.step_nanos()),
                dt_nanos: self.clock.step_nanos(),
            };
            return self.abort(
                body,
                SubStepDomain::Physics,
                step,
                error,
                report,
                planned,
                0,
            );
        }
        for substep in 0..planned {
            let absolute = advance.first_step.saturating_add(u64::from(substep));
            let step = StepIndex {
                frame: advance.frame,
                substep,
                absolute,
                start_nanos: absolute.saturating_mul(self.clock.step_nanos()),
                dt_nanos: self.clock.step_nanos(),
            };
            if let Err(error) = body.physics_step(step) {
                return self.abort(
                    body,
                    SubStepDomain::Physics,
                    step,
                    error,
                    report,
                    planned,
                    substep,
                );
            }
            report.physics_steps = report.physics_steps.saturating_add(1);
            if let Err(error) = body.simulation_step(step) {
                return self.abort(
                    body,
                    SubStepDomain::Simulation,
                    step,
                    error,
                    report,
                    planned,
                    substep,
                );
            }
            report.simulation_steps = report.simulation_steps.saturating_add(1);
            if self.runs_streaming(substep, planned) {
                let pass = FramePass {
                    frame: advance.frame,
                    steps: planned,
                    alpha: self.clock.alpha(),
                    presentation_nanos: self.clock.presentation_nanos(),
                };
                if let Err(error) = body.streaming_pass(pass) {
                    return self.abort(
                        body,
                        SubStepDomain::Streaming,
                        step,
                        error,
                        report,
                        planned,
                        substep,
                    );
                }
                report.streaming_passes = report.streaming_passes.saturating_add(1);
            }
            report.steps_executed = report.steps_executed.saturating_add(1);
        }
        body.end_frame(FrameSeal::from_report(&report, false));
        SubStepOutcome::Frame(report)
    }

    /// Stops the frame at `failed`, retracting every step that never ran.
    ///
    /// The body is sealed here rather than by the caller so an aborted frame is
    /// sealed exactly once, on the same path that retracts its unexecuted
    /// steps: a backend cannot observe a dropped tail without also being told
    /// that the frame ended.
    fn abort<B>(
        &mut self,
        body: &mut B,
        domain: SubStepDomain,
        step: StepIndex,
        error: B::Error,
        mut report: FrameStepReport,
        planned: u32,
        failed: u32,
    ) -> SubStepOutcome<B::Error>
    where
        B: SubStepBody,
    {
        let remaining = planned.saturating_sub(failed);
        if remaining > 0 {
            self.clock.abandon_unexecuted_steps(remaining);
            let nanos = u64::from(remaining).saturating_mul(self.clock.step_nanos());
            report.drops = report.drops.saturating_add(StepDrops {
                aborted: u64::from(remaining),
                nanos,
                ..StepDrops::NONE
            });
        }
        report.steps_aborted = report.steps_aborted.saturating_add(1);
        report.accumulator_nanos = self.clock.accumulator_nanos();
        report.alpha = self.clock.alpha();
        report.presentation_nanos = self.clock.presentation_nanos();
        body.end_frame(FrameSeal::from_report(&report, true));
        SubStepOutcome::Aborted(Box::new(FrameAbort {
            domain,
            step,
            error,
            report: Box::new(report),
        }))
    }
}

/// The last two sub-step states plus the fraction between them.
///
/// The renderer draws `previous` and `current` blended by `alpha`. This type
/// deliberately does not know how a component is blended: it owns the *time
/// base* (which two states, which fraction, which instant) and delegates the
/// arithmetic to the caller's `sample` closure, so a host can interpolate
/// transforms, cameras, or nothing at all.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InterpolationFrame<'a, S> {
    previous: &'a S,
    current: &'a S,
    alpha: FixedAlpha,
    presentation_nanos: u64,
}

impl<'a, S> InterpolationFrame<'a, S> {
    /// Builds a frame from two adjacent states and a fraction.
    pub const fn new(
        previous: &'a S,
        current: &'a S,
        alpha: FixedAlpha,
        presentation_nanos: u64,
    ) -> Self {
        Self {
            previous,
            current,
            alpha,
            presentation_nanos,
        }
    }

    /// State of the previous sub-step.
    pub const fn previous(&self) -> &'a S {
        self.previous
    }

    /// State of the current sub-step.
    pub const fn current(&self) -> &'a S {
        self.current
    }

    /// Fraction between the two states.
    pub const fn alpha(&self) -> FixedAlpha {
        self.alpha
    }

    /// Instant the renderer is drawing, in nanoseconds since the clock origin.
    pub const fn presentation_nanos(&self) -> u64 {
        self.presentation_nanos
    }

    /// Blends the two states with the caller's own arithmetic.
    pub fn sample<T>(&self, blend: impl FnOnce(&S, &S, FixedAlpha) -> T) -> T {
        blend(self.previous, self.current, self.alpha)
    }
}

/// The two most recent sub-step states, in step order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SubStepStates<S> {
    previous: Option<S>,
    current: Option<S>,
}

impl<S> Default for SubStepStates<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S> SubStepStates<S> {
    /// Empty history.
    pub const fn new() -> Self {
        Self {
            previous: None,
            current: None,
        }
    }

    /// Records a freshly simulated state and rotates the older one out.
    pub fn push(&mut self, state: S) {
        let next = Some(state);
        let old = self.current.take();
        self.current = next;
        if old.is_some() {
            self.previous = old;
        }
    }

    /// State of the previous sub-step.
    pub const fn previous(&self) -> Option<&S> {
        self.previous.as_ref()
    }

    /// State of the current sub-step.
    pub const fn current(&self) -> Option<&S> {
        self.current.as_ref()
    }

    /// Interpolation frame of the two recorded states, if both exist.
    pub fn frame(
        &self,
        alpha: FixedAlpha,
        presentation_nanos: u64,
    ) -> Option<InterpolationFrame<'_, S>> {
        let previous = self.previous.as_ref()?;
        let current = self.current.as_ref()?;
        Some(InterpolationFrame::new(
            previous,
            current,
            alpha,
            presentation_nanos,
        ))
    }
}

#[cfg(feature = "scene_host")]
pub use streaming_owned::SchedulerOwnedPhysics;

#[cfg(feature = "scene_host")]
mod streaming_owned {
    use core::convert::Infallible;

    use prism_ecs::world::World;
    use prism_world_stream::SectorId;

    use crate::scene_transaction::SceneTreeKey;
    use crate::streaming_tick::StreamingPhysicsHook;

    /// Streaming physics hook for a host whose physics runs in the fixed-step
    /// loop.
    ///
    /// Phase ⑤ of the streaming tick is the driver's only physics slot. Under a
    /// sub-step loop the scheduler already runs physics on every executed step,
    /// so letting phase ⑤ step again would integrate the same interval twice —
    /// which is exactly the drift this module exists to remove. This hook
    /// therefore steps nothing and only counts its invocations, giving a test
    /// (and a host dashboard) direct evidence that physics ran once per
    /// sub-step and not once more per streaming pass.
    #[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
    pub struct SchedulerOwnedPhysics {
        calls: u64,
    }

    impl SchedulerOwnedPhysics {
        /// Streaming ticks whose phase ⑤ this hook absorbed.
        pub const fn calls(&self) -> u64 {
            self.calls
        }
    }

    impl StreamingPhysicsHook for SchedulerOwnedPhysics {
        type Error = Infallible;

        fn after_commit(
            &mut self,
            _world: &World,
            _tick: u64,
            _committed: &[SectorId],
            _trees: &[SceneTreeKey],
        ) -> Result<(), Self::Error> {
            self.calls = self.calls.saturating_add(1);
            Ok(())
        }
    }
}
