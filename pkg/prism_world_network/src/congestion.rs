//! Deterministic sender-side congestion control for replication budgets.
//!
//! The replication planner in [`crate::bandwidth`] spends at most one byte budget
//! per tick, but that budget is a *fixed* ceiling: a link that starts dropping
//! packets or whose round-trip time climbs keeps receiving the same allowance as
//! a healthy one, and a link that recovers never gets anything back because
//! there is nothing to give back to. This module adds the missing feedback loop.
//!
//! # One observation per tick, one integer window
//!
//! [`CongestionController::observe`] takes one [`CongestionObservation`] — the
//! packets sent and lost in the tick, an optional batch of round-trip samples,
//! and whether the link timed out — and returns the window that is legal for the
//! *next* tick. The window is a byte count, because the planner budgets in bytes.
//!
//! | 阶段 | 触发条件 | 每轮窗口增量 |
//! | --- | --- | --- |
//! | 慢启动 `SlowStart` | `window < ssthresh` | `+ mss × 已送达包数`（满窗时每个 RTT 翻倍） |
//! | 拥塞避免 `CongestionAvoidance` | `window >= ssthresh` | `+ max(1, mss × min(window, acked) / window)`（满窗时每个 RTT 恰好 `+mss`） |
//! | 丢包 | `lost > 0` 且未超时 | `window = ssthresh = max(floor, window × β/1000)` |
//! | 超时 | `timed_out` | `ssthresh = max(floor, window × β/1000)`，`window = floor`，`rto ×= 2` |
//!
//! `floor = max(mss, MIN_TICK_BYTES)` is the window floor. It is not cosmetic:
//! a window below [`MIN_TICK_BYTES`] cannot carry a single op, so a controller
//! that collapsed that far would ask the planner for a budget that
//! `ReplicationBudget::validate` rejects. The floor makes every allowance a
//! legal tick budget by construction.
//!
//! Transitions are *per round*, not per loss: one observation cuts the window at
//! most once, no matter how many packets it reports as lost. Otherwise a burst
//! of 100 losses in one RTT would multiply the window by `β/1000` a hundred
//! times and collapse it to the floor for a transient.
//!
//! # Integer only, replayable by construction
//!
//! There is no floating point anywhere. The round-trip smoother is the integer
//! form of RFC 6298:
//!
//! ```text
//! first sample R:  SRTT = R,                    RTTVAR = R / 2
//! later  sample R: RTTVAR = (3 × RTTVAR + |SRTT - R|) / 4
//!                  SRTT   = (7 × SRTT + R) / 8
//!                  RTO    = clamp(SRTT + 4 × RTTVAR, min_rto, max_rto)
//! ```
//!
//! Every division is a floor on non-negative integers and every intermediate is
//! widened to `u128` before multiplying, so the same observation sequence
//! produces the same window, the same `SRTT`, and the same signature on every
//! platform and in every build. The clock granularity `G` of RFC 6298 is folded
//! into `min_rto_nanos`, because this crate never reads a clock: the caller
//! supplies nanoseconds explicitly.
//!
//! # Narrowing, never widening
//!
//! [`CongestionController::allowance_bytes`] is the controller's own view of the
//! path. It never replaces the configured budget; it can only be composed with
//! it through [`CongestionController::narrow_tick_bytes`] /
//! [`CongestionController::narrow_replication_budget`], which return
//! `min(base, allowance)`. See `docs/prism_world_network_congestion_zh.md` §4 for
//! why the composition must be an intersection and not a union.
//!
//! # Fail-closed
//!
//! A rejected observation leaves the controller byte-identical, including its
//! window, its `SRTT`, and its signature. Validation happens on the raw numbers
//! *before* a working copy is mutated, and the working copy is committed only on
//! success — see [`CongestionController::snapshot`] for a byte-identical state
//! value to compare against.

use alloc::vec::Vec;

use crate::bandwidth::{ReplicationBudget, MIN_TICK_BYTES};

/// Default maximum segment size in bytes.
///
/// One window unit. Chosen at 1 KiB because it is the granularity the delta
/// planner already reasons about (`DELTA_BODY_HEADER` + a few op bytes), not
/// because it matches any wire MTU: the encoder chunks to
/// [`crate::wire::MAX_TRANSPORT_PAYLOAD`] on its own.
pub const DEFAULT_MSS_BYTES: usize = 1024;

/// Default multiplicative-decrease factor in parts per thousand (`700` = 0.7).
pub const DEFAULT_BETA_PER_MILLE: u32 = 700;

/// Default initial congestion window in bytes (four segments).
pub const DEFAULT_INITIAL_WINDOW_BYTES: usize = 4 * DEFAULT_MSS_BYTES;

/// Default congestion window ceiling in bytes (64 segments).
pub const DEFAULT_MAX_WINDOW_BYTES: usize = 64 * DEFAULT_MSS_BYTES;

/// Default number of round-trip samples retained as replay evidence.
pub const DEFAULT_MAX_SAMPLES: usize = 64;

/// Default number of round-trip samples one observation may carry.
pub const DEFAULT_MAX_SAMPLES_PER_OBSERVATION: usize = 1;

/// Default number of packets one observation may report as sent.
pub const DEFAULT_MAX_PACKETS_PER_OBSERVATION: u32 = 4096;

/// Default initial retransmission timeout in nanoseconds (one second).
pub const DEFAULT_INITIAL_RTO_NANOS: u64 = 1_000_000_000;

/// Default lower clamp of the retransmission timeout in nanoseconds (10 ms).
///
/// This is also where RFC 6298's clock granularity `G` lives: the crate never
/// reads a clock, so the granularity is the caller's, and the floor is the only
/// place it can influence the arithmetic.
pub const DEFAULT_MIN_RTO_NANOS: u64 = 10_000_000;

/// Default upper clamp of the retransmission timeout in nanoseconds (60 s).
pub const DEFAULT_MAX_RTO_NANOS: u64 = 60_000_000_000;

/// One fail-closed dimension of a [`CongestionConfig`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum CongestionBudgetKind {
    /// The congestion window in bytes.
    Window,
    /// The number of round-trip samples one observation carries.
    Samples,
    /// The number of packets one observation reports.
    Packets,
}

impl CongestionBudgetKind {
    /// Returns the stable lower-case name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Window => "window",
            Self::Samples => "samples",
            Self::Packets => "packets",
        }
    }
}

/// Errors of the congestion controller.
///
/// Every variant means the controller's state is unchanged. The only counts a
/// rejection may touch are the caller's own diagnostics, never the window.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CongestionError {
    /// A configuration field is outside its accepted range.
    InvalidConfig {
        /// Stable name of the offending field.
        field: &'static str,
        /// Smallest accepted value, in the field's own unit.
        minimum: u64,
        /// Largest accepted value, in the field's own unit.
        maximum: u64,
        /// Rejected value.
        value: u64,
    },
    /// An observation field contradicts the rest of the observation.
    InvalidObservation {
        /// Stable name of the offending field.
        field: &'static str,
        /// Largest value the field admits here.
        limit: u64,
        /// Rejected value.
        value: u64,
    },
    /// The observation carries no evidence, so no transition is justified.
    ///
    /// Silently reading "no packets sent, no loss, no samples, no timeout" as
    /// "the link is healthy" is exactly how a controller inflates its window
    /// while learning nothing, so it is refused instead.
    NoEvidence,
    /// One observation carried more round-trip samples than configured.
    SampleCapacityExceeded {
        /// Configured per-observation limit.
        limit: usize,
        /// Number of samples offered.
        requested: usize,
    },
    /// The narrowed tick budget would be below the smallest legal budget.
    NarrowedBelowMinimum {
        /// Budget the narrowing produced.
        limit: usize,
        /// Smallest budget [`ReplicationBudget::validate`] accepts.
        minimum: usize,
    },
    /// The base budget handed to the adapter was already invalid.
    BaseBudget(ReplicationErrorRef),
}

/// The replication-budget error the adapter forwards, boxed out of line to keep
/// [`CongestionError`] small.
///
/// [`crate::bandwidth::ReplicationError`] carries a tree of encoder errors, so it
/// is stored behind an [`alloc::boxed::Box`] instead of inline. The wrapper is
/// transparent: `PartialEq` compares the underlying error.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReplicationErrorRef(alloc::boxed::Box<crate::bandwidth::ReplicationError>);

impl ReplicationErrorRef {
    /// Wraps one replication error.
    pub fn new(error: crate::bandwidth::ReplicationError) -> Self {
        Self(alloc::boxed::Box::new(error))
    }

    /// Returns the wrapped error.
    pub fn get(&self) -> &crate::bandwidth::ReplicationError {
        &self.0
    }
}

impl From<crate::bandwidth::ReplicationError> for ReplicationErrorRef {
    fn from(error: crate::bandwidth::ReplicationError) -> Self {
        Self::new(error)
    }
}

impl CongestionError {
    /// Returns the stable field name of a configuration or observation refusal.
    ///
    /// Returns `None` for the refusals that are not about one field.
    pub fn field(&self) -> Option<&'static str> {
        match self {
            Self::InvalidConfig { field, .. } | Self::InvalidObservation { field, .. } => {
                Some(field)
            }
            Self::NoEvidence
            | Self::SampleCapacityExceeded { .. }
            | Self::NarrowedBelowMinimum { .. }
            | Self::BaseBudget(_) => None,
        }
    }

    /// Returns the fail-closed dimension this refusal belongs to.
    pub fn kind(&self) -> Option<CongestionBudgetKind> {
        match self {
            Self::InvalidConfig {
                field: "max_samples" | "max_samples_per_observation",
                ..
            }
            | Self::SampleCapacityExceeded { .. } => Some(CongestionBudgetKind::Samples),
            Self::InvalidObservation {
                field: "sent_packets",
                ..
            } => Some(CongestionBudgetKind::Packets),
            Self::InvalidConfig {
                field: "initial_window_bytes" | "max_window_bytes" | "mss_bytes" | "beta_per_mille",
                ..
            }
            | Self::NarrowedBelowMinimum { .. } => Some(CongestionBudgetKind::Window),
            Self::InvalidConfig { .. }
            | Self::InvalidObservation { .. }
            | Self::NoEvidence
            | Self::BaseBudget(_) => None,
        }
    }
}

/// Fail-closed tuning of one [`CongestionController`].
///
/// All fields are private and every constructor returns a value that still has
/// to pass [`Self::validate`] before use; [`CongestionController::new`] runs it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CongestionConfig {
    mss_bytes: usize,
    beta_per_mille: u32,
    initial_window_bytes: usize,
    max_window_bytes: usize,
    max_samples: usize,
    max_samples_per_observation: usize,
    max_packets_per_observation: u32,
    initial_rto_nanos: u64,
    min_rto_nanos: u64,
    max_rto_nanos: u64,
}

impl CongestionConfig {
    /// Default configuration: 1 KiB segments, β = 0.7, four initial segments, a
    /// 64-segment ceiling, 64 retained samples with at most one per observation,
    /// at most 4096 packets per observation, and an RTO clamped to 10 ms–60 s.
    pub const DEFAULT: Self = Self::new(
        DEFAULT_MSS_BYTES,
        DEFAULT_BETA_PER_MILLE,
        DEFAULT_INITIAL_WINDOW_BYTES,
        DEFAULT_MAX_WINDOW_BYTES,
    );

    /// Creates a configuration from the four window parameters.
    ///
    /// The sample and RTO dimensions take their defaults; chain
    /// [`Self::with_sample_limits`], [`Self::with_max_packets_per_observation`],
    /// and [`Self::with_rto_bounds`] to change them.
    pub const fn new(
        mss_bytes: usize,
        beta_per_mille: u32,
        initial_window_bytes: usize,
        max_window_bytes: usize,
    ) -> Self {
        Self {
            mss_bytes,
            beta_per_mille,
            initial_window_bytes,
            max_window_bytes,
            max_samples: DEFAULT_MAX_SAMPLES,
            max_samples_per_observation: DEFAULT_MAX_SAMPLES_PER_OBSERVATION,
            max_packets_per_observation: DEFAULT_MAX_PACKETS_PER_OBSERVATION,
            initial_rto_nanos: DEFAULT_INITIAL_RTO_NANOS,
            min_rto_nanos: DEFAULT_MIN_RTO_NANOS,
            max_rto_nanos: DEFAULT_MAX_RTO_NANOS,
        }
    }

    /// Returns the same configuration with different sample limits.
    pub const fn with_sample_limits(
        self,
        max_samples: usize,
        max_samples_per_observation: usize,
    ) -> Self {
        Self {
            max_samples,
            max_samples_per_observation,
            ..self
        }
    }

    /// Returns the same configuration with a different per-observation packet cap.
    pub const fn with_max_packets_per_observation(self, max_packets: u32) -> Self {
        Self {
            max_packets_per_observation: max_packets,
            ..self
        }
    }

    /// Returns the same configuration with different retransmission-timeout bounds.
    pub const fn with_rto_bounds(
        self,
        initial_rto_nanos: u64,
        min_rto_nanos: u64,
        max_rto_nanos: u64,
    ) -> Self {
        Self {
            initial_rto_nanos,
            min_rto_nanos,
            max_rto_nanos,
            ..self
        }
    }

    /// Returns the window floor: `max(mss, MIN_TICK_BYTES)`.
    ///
    /// A window at or above this value always narrows to a legal tick budget.
    pub const fn window_floor(&self) -> usize {
        if self.mss_bytes > MIN_TICK_BYTES {
            self.mss_bytes
        } else {
            MIN_TICK_BYTES
        }
    }

    /// Validates every dimension.
    ///
    /// # Errors
    ///
    /// Returns [`CongestionError::InvalidConfig`] for the first out-of-range
    /// field, in the fixed order `mss_bytes`, `beta_per_mille`,
    /// `max_window_bytes`, `initial_window_bytes`, `max_samples`,
    /// `max_samples_per_observation`, `max_packets_per_observation`,
    /// `rto bounds`.
    pub fn validate(&self) -> Result<(), CongestionError> {
        if self.mss_bytes == 0 {
            return Err(CongestionError::InvalidConfig {
                field: "mss_bytes",
                minimum: 1,
                maximum: u64::MAX,
                value: 0,
            });
        }
        if self.beta_per_mille == 0 || self.beta_per_mille >= 1000 {
            return Err(CongestionError::InvalidConfig {
                field: "beta_per_mille",
                minimum: 1,
                maximum: 999,
                value: u64::from(self.beta_per_mille),
            });
        }
        if self.max_window_bytes < self.window_floor() {
            return Err(CongestionError::InvalidConfig {
                field: "max_window_bytes",
                minimum: self.window_floor() as u64,
                maximum: u64::MAX,
                value: self.max_window_bytes as u64,
            });
        }
        if self.initial_window_bytes < self.window_floor() {
            return Err(CongestionError::InvalidConfig {
                field: "initial_window_bytes",
                minimum: self.window_floor() as u64,
                maximum: self.max_window_bytes as u64,
                value: self.initial_window_bytes as u64,
            });
        }
        if self.initial_window_bytes > self.max_window_bytes {
            return Err(CongestionError::InvalidConfig {
                field: "initial_window_bytes",
                minimum: self.window_floor() as u64,
                maximum: self.max_window_bytes as u64,
                value: self.initial_window_bytes as u64,
            });
        }
        if self.max_samples == 0 {
            return Err(CongestionError::InvalidConfig {
                field: "max_samples",
                minimum: 1,
                maximum: u64::MAX,
                value: 0,
            });
        }
        if self.max_samples_per_observation == 0 {
            return Err(CongestionError::InvalidConfig {
                field: "max_samples_per_observation",
                minimum: 1,
                maximum: self.max_samples as u64,
                value: 0,
            });
        }
        if self.max_samples_per_observation > self.max_samples {
            return Err(CongestionError::InvalidConfig {
                field: "max_samples_per_observation",
                minimum: 1,
                maximum: self.max_samples as u64,
                value: self.max_samples_per_observation as u64,
            });
        }
        if self.max_packets_per_observation == 0 {
            return Err(CongestionError::InvalidConfig {
                field: "max_packets_per_observation",
                minimum: 1,
                maximum: u64::from(u32::MAX),
                value: 0,
            });
        }
        if self.min_rto_nanos == 0 {
            return Err(CongestionError::InvalidConfig {
                field: "min_rto_nanos",
                minimum: 1,
                maximum: self.max_rto_nanos,
                value: 0,
            });
        }
        if self.min_rto_nanos > self.max_rto_nanos {
            return Err(CongestionError::InvalidConfig {
                field: "min_rto_nanos",
                minimum: 1,
                maximum: self.max_rto_nanos,
                value: self.min_rto_nanos,
            });
        }
        if self.initial_rto_nanos < self.min_rto_nanos
            || self.initial_rto_nanos > self.max_rto_nanos
        {
            return Err(CongestionError::InvalidConfig {
                field: "initial_rto_nanos",
                minimum: self.min_rto_nanos,
                maximum: self.max_rto_nanos,
                value: self.initial_rto_nanos,
            });
        }
        Ok(())
    }

    /// Returns the maximum segment size in bytes.
    pub const fn mss_bytes(&self) -> usize {
        self.mss_bytes
    }

    /// Returns the multiplicative-decrease factor in parts per thousand.
    pub const fn beta_per_mille(&self) -> u32 {
        self.beta_per_mille
    }

    /// Returns the initial congestion window in bytes.
    pub const fn initial_window_bytes(&self) -> usize {
        self.initial_window_bytes
    }

    /// Returns the congestion window ceiling in bytes.
    pub const fn max_window_bytes(&self) -> usize {
        self.max_window_bytes
    }

    /// Returns how many round-trip samples are retained as evidence.
    pub const fn max_samples(&self) -> usize {
        self.max_samples
    }

    /// Returns how many round-trip samples one observation may carry.
    pub const fn max_samples_per_observation(&self) -> usize {
        self.max_samples_per_observation
    }

    /// Returns how many packets one observation may report as sent.
    pub const fn max_packets_per_observation(&self) -> u32 {
        self.max_packets_per_observation
    }

    /// Returns the initial retransmission timeout in nanoseconds.
    pub const fn initial_rto_nanos(&self) -> u64 {
        self.initial_rto_nanos
    }

    /// Returns the lower clamp of the retransmission timeout in nanoseconds.
    pub const fn min_rto_nanos(&self) -> u64 {
        self.min_rto_nanos
    }

    /// Returns the upper clamp of the retransmission timeout in nanoseconds.
    pub const fn max_rto_nanos(&self) -> u64 {
        self.max_rto_nanos
    }
}

/// Congestion-avoidance phase of the controller.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum CongestionPhase {
    /// `window < ssthresh`: the window grows by one segment per delivered packet.
    SlowStart,
    /// `window >= ssthresh`: the window grows by at most one segment per round.
    CongestionAvoidance,
}

impl CongestionPhase {
    /// Returns the stable lower-case name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SlowStart => "slow_start",
            Self::CongestionAvoidance => "congestion_avoidance",
        }
    }

    /// Returns whether the phase is slow start.
    pub const fn is_slow_start(self) -> bool {
        matches!(self, Self::SlowStart)
    }
}

/// What one tick observed on the path.
///
/// The caller builds this from its own transport counters; the controller never
/// reads a clock, so an RTT is only ever a number the caller measured. The
/// lifetime lets the sample batch borrow the caller's slice instead of
/// allocating.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CongestionObservation<'a> {
    sent_packets: u32,
    lost_packets: u32,
    timed_out: bool,
    rtt_samples_nanos: &'a [u64],
}

impl<'a> CongestionObservation<'a> {
    /// Creates an observation of `sent` packets of which `lost` were lost.
    ///
    /// `lost > sent` is rejected by [`CongestionController::observe`].
    pub const fn new(sent_packets: u32, lost_packets: u32) -> Self {
        Self {
            sent_packets,
            lost_packets,
            timed_out: false,
            rtt_samples_nanos: &[],
        }
    }

    /// Creates an observation of `sent` packets with no loss.
    pub const fn lossless(sent_packets: u32) -> Self {
        Self::new(sent_packets, 0)
    }

    /// Creates a timeout observation.
    ///
    /// Nothing needs to have been sent in the same tick: a retransmission that
    /// was already outstanding can time out while the sender is idle.
    pub const fn timeout() -> Self {
        Self {
            sent_packets: 0,
            lost_packets: 0,
            timed_out: true,
            rtt_samples_nanos: &[],
        }
    }

    /// Returns the same observation carrying `samples` round-trip measurements.
    pub const fn with_rtt_samples(mut self, samples: &'a [u64]) -> Self {
        self.rtt_samples_nanos = samples;
        self
    }

    /// Returns the same observation marked as having timed out.
    pub const fn with_timeout(mut self) -> Self {
        self.timed_out = true;
        self
    }

    /// Returns the number of packets sent in the tick.
    pub const fn sent_packets(&self) -> u32 {
        self.sent_packets
    }

    /// Returns the number of packets lost in the tick.
    pub const fn lost_packets(&self) -> u32 {
        self.lost_packets
    }

    /// Returns the number of packets that survived the tick.
    pub const fn delivered_packets(&self) -> u32 {
        self.sent_packets.saturating_sub(self.lost_packets)
    }

    /// Returns whether the link timed out.
    pub const fn timed_out(&self) -> bool {
        self.timed_out
    }

    /// Returns the round-trip samples in nanoseconds.
    pub const fn rtt_samples(&self) -> &'a [u64] {
        self.rtt_samples_nanos
    }
}

/// Byte-identical snapshot of a controller, for replay comparison.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CongestionSnapshot {
    window_bytes: usize,
    ssthresh_bytes: usize,
    srtt_nanos: Option<u64>,
    rttvar_nanos: u64,
    rto_nanos: u64,
    rounds: u64,
    loss_events: u64,
    timeouts: u64,
    samples_seen: u64,
    signature: u64,
}

impl CongestionSnapshot {
    /// Returns the congestion window in bytes.
    pub const fn window_bytes(&self) -> usize {
        self.window_bytes
    }

    /// Returns the slow-start threshold in bytes.
    pub const fn ssthresh_bytes(&self) -> usize {
        self.ssthresh_bytes
    }

    /// Returns the smoothed round-trip time in nanoseconds, when a sample arrived.
    pub const fn srtt_nanos(&self) -> Option<u64> {
        self.srtt_nanos
    }

    /// Returns the round-trip variation in nanoseconds.
    pub const fn rttvar_nanos(&self) -> u64 {
        self.rttvar_nanos
    }

    /// Returns the current retransmission timeout in nanoseconds.
    pub const fn rto_nanos(&self) -> u64 {
        self.rto_nanos
    }

    /// Returns how many observations this controller accepted.
    pub const fn rounds(&self) -> u64 {
        self.rounds
    }

    /// Returns how many loss events (including timeouts) this controller saw.
    pub const fn loss_events(&self) -> u64 {
        self.loss_events
    }

    /// Returns how many timeouts this controller saw.
    pub const fn timeouts(&self) -> u64 {
        self.timeouts
    }

    /// Returns the total number of round-trip samples ever accepted.
    pub const fn samples_seen(&self) -> u64 {
        self.samples_seen
    }

    /// Returns the FNV-1a signature of the controller state.
    pub const fn signature(&self) -> u64 {
        self.signature
    }
}

/// One accepted transition, reported to the caller.
///
/// The report is the replay record: a vector of these from two runs over the same
/// observations is equal field for field, which is how
/// `same_observation_sequence_replays_bit_identical` proves determinism.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CongestionReport {
    round: u64,
    window_bytes: usize,
    allowance_bytes: usize,
    ssthresh_bytes: usize,
    phase: CongestionPhase,
    srtt_nanos: Option<u64>,
    rttvar_nanos: u64,
    rto_nanos: u64,
    loss_events: u64,
    timeouts: u64,
    signature: u64,
}

impl CongestionReport {
    /// Returns the 1-based observation index this report belongs to.
    pub const fn round(&self) -> u64 {
        self.round
    }

    /// Returns the window after the transition, in bytes.
    pub const fn window_bytes(&self) -> usize {
        self.window_bytes
    }

    /// Returns the window the next tick may spend, in bytes.
    ///
    /// Equal to [`Self::window_bytes`] today; kept separate because the allowance
    /// is the contract the planner depends on, not the raw window.
    pub const fn allowance_bytes(&self) -> usize {
        self.allowance_bytes
    }

    /// Returns the slow-start threshold after the transition, in bytes.
    pub const fn ssthresh_bytes(&self) -> usize {
        self.ssthresh_bytes
    }

    /// Returns the phase after the transition.
    pub const fn phase(&self) -> CongestionPhase {
        self.phase
    }

    /// Returns the smoothed round-trip time in nanoseconds.
    pub const fn srtt_nanos(&self) -> Option<u64> {
        self.srtt_nanos
    }

    /// Returns the round-trip variation in nanoseconds.
    pub const fn rttvar_nanos(&self) -> u64 {
        self.rttvar_nanos
    }

    /// Returns the retransmission timeout in nanoseconds.
    pub const fn rto_nanos(&self) -> u64 {
        self.rto_nanos
    }

    /// Returns the cumulative number of loss events.
    pub const fn loss_events(&self) -> u64 {
        self.loss_events
    }

    /// Returns the cumulative number of timeouts.
    pub const fn timeouts(&self) -> u64 {
        self.timeouts
    }

    /// Returns the controller signature after the transition.
    pub const fn signature(&self) -> u64 {
        self.signature
    }
}

/// Deterministic additive-increase / multiplicative-decrease window.
///
/// See the module documentation for the control law, the default parameters, and
/// why the window can only narrow a configured budget.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CongestionController {
    config: CongestionConfig,
    window_bytes: usize,
    ssthresh_bytes: usize,
    srtt_nanos: Option<u64>,
    rttvar_nanos: u64,
    rto_nanos: u64,
    samples: Vec<u64>,
    samples_seen: u64,
    rounds: u64,
    loss_events: u64,
    timeouts: u64,
}

impl CongestionController {
    /// Creates a controller from a validated configuration.
    ///
    /// The window starts at [`CongestionConfig::initial_window_bytes`] and
    /// `ssthresh` starts at [`CongestionConfig::max_window_bytes`], so the first
    /// phase is always slow start.
    ///
    /// # Errors
    ///
    /// Returns every [`CongestionError::InvalidConfig`] of
    /// [`CongestionConfig::validate`].
    pub fn new(config: CongestionConfig) -> Result<Self, CongestionError> {
        config.validate()?;
        Ok(Self {
            window_bytes: config.initial_window_bytes,
            ssthresh_bytes: config.max_window_bytes,
            srtt_nanos: None,
            rttvar_nanos: 0,
            rto_nanos: config.initial_rto_nanos,
            samples: Vec::new(),
            samples_seen: 0,
            rounds: 0,
            loss_events: 0,
            timeouts: 0,
            config,
        })
    }

    /// Creates a controller with [`CongestionConfig::DEFAULT`].
    ///
    /// # Errors
    ///
    /// Infallible for the crate's own default, but the signature stays a `Result`
    /// so a caller cannot accidentally depend on that.
    pub fn with_defaults() -> Result<Self, CongestionError> {
        Self::new(CongestionConfig::DEFAULT)
    }

    /// Returns the configuration.
    pub const fn config(&self) -> &CongestionConfig {
        &self.config
    }

    /// Returns the current congestion window in bytes.
    pub const fn window_bytes(&self) -> usize {
        self.window_bytes
    }

    /// Returns the slow-start threshold in bytes.
    pub const fn ssthresh_bytes(&self) -> usize {
        self.ssthresh_bytes
    }

    /// Returns the current phase.
    ///
    /// Derived, not stored: the phase is `SlowStart` exactly while
    /// `window < ssthresh`. That single rule makes the transition conditions
    /// auditable and keeps the state from ever disagreeing with itself.
    pub const fn phase(&self) -> CongestionPhase {
        if self.window_bytes < self.ssthresh_bytes {
            CongestionPhase::SlowStart
        } else {
            CongestionPhase::CongestionAvoidance
        }
    }

    /// Returns the smoothed round-trip time in nanoseconds, when one is known.
    pub const fn srtt_nanos(&self) -> Option<u64> {
        self.srtt_nanos
    }

    /// Returns the round-trip variation in nanoseconds.
    pub const fn rttvar_nanos(&self) -> u64 {
        self.rttvar_nanos
    }

    /// Returns the current retransmission timeout in nanoseconds.
    pub const fn rto_nanos(&self) -> u64 {
        self.rto_nanos
    }

    /// Returns how many observations were accepted.
    pub const fn rounds(&self) -> u64 {
        self.rounds
    }

    /// Returns how many loss events (including timeouts) were seen.
    pub const fn loss_events(&self) -> u64 {
        self.loss_events
    }

    /// Returns how many timeouts were seen.
    pub const fn timeouts(&self) -> u64 {
        self.timeouts
    }

    /// Returns the total number of round-trip samples ever accepted.
    pub const fn samples_seen(&self) -> u64 {
        self.samples_seen
    }

    /// Returns the retained round-trip samples, oldest first.
    ///
    /// The log is a bounded ring: it keeps at most
    /// [`CongestionConfig::max_samples`] entries and evicts the oldest. It is
    /// evidence for replay, not control state — the control state is `SRTT` and
    /// `RTTVAR`, which never evict anything.
    pub fn retained_samples(&self) -> &[u64] {
        &self.samples
    }

    /// Returns the bytes the next tick may spend.
    ///
    /// This is the controller's own view of the path. It is never a replacement
    /// for a configured budget: compose it with
    /// [`Self::narrow_tick_bytes`] or [`Self::narrow_replication_budget`].
    pub const fn allowance_bytes(&self) -> usize {
        self.window_bytes
    }

    /// Returns `min(base, allowance)`.
    ///
    /// The result is always `<= base`, which is the whole point: the controller
    /// can only take budget away. See the module documentation.
    pub const fn narrow_tick_bytes(&self, base: usize) -> usize {
        if base < self.window_bytes {
            base
        } else {
            self.window_bytes
        }
    }

    /// Returns the base replication budget with its tick byte limit narrowed.
    ///
    /// The other three dimensions (connections, interest items, deferred ops) are
    /// copied unchanged: they are not network-path resources and the controller
    /// has no opinion about them.
    ///
    /// # Errors
    ///
    /// Returns [`CongestionError::BaseBudget`] when `base` is already invalid, and
    /// [`CongestionError::NarrowedBelowMinimum`] when the narrowed tick budget
    /// could not carry a single op. Neither case is silently rounded up: a budget
    /// that cannot carry one op must be reported, not promoted.
    pub fn narrow_replication_budget(
        &self,
        base: &ReplicationBudget,
    ) -> Result<ReplicationBudget, CongestionError> {
        base.validate()
            .map_err(|error| CongestionError::BaseBudget(ReplicationErrorRef::new(error)))?;
        let narrowed = self.narrow_tick_bytes(base.max_tick_bytes());
        if narrowed < MIN_TICK_BYTES {
            return Err(CongestionError::NarrowedBelowMinimum {
                limit: narrowed,
                minimum: MIN_TICK_BYTES,
            });
        }
        Ok(ReplicationBudget::new(
            base.max_connections(),
            base.max_interest(),
            narrowed,
            base.max_pending(),
        ))
    }

    /// Returns a byte-identical snapshot of the control state.
    pub fn snapshot(&self) -> CongestionSnapshot {
        CongestionSnapshot {
            window_bytes: self.window_bytes,
            ssthresh_bytes: self.ssthresh_bytes,
            srtt_nanos: self.srtt_nanos,
            rttvar_nanos: self.rttvar_nanos,
            rto_nanos: self.rto_nanos,
            rounds: self.rounds,
            loss_events: self.loss_events,
            timeouts: self.timeouts,
            samples_seen: self.samples_seen,
            signature: self.signature(),
        }
    }

    /// Returns the FNV-1a signature of the control state.
    ///
    /// Two controllers fed the same observation sequence have equal signatures;
    /// that is the replay proof the tests assert on.
    pub fn signature(&self) -> u64 {
        let mut state = 0xcbf2_9ce4_8422_2325;
        state = mix(state, self.window_bytes as u64);
        state = mix(state, self.ssthresh_bytes as u64);
        state = mix(state, self.srtt_nanos.unwrap_or(u64::MAX));
        state = mix(state, self.rttvar_nanos);
        state = mix(state, self.rto_nanos);
        state = mix(state, self.rounds);
        state = mix(state, self.loss_events);
        state = mix(state, self.timeouts);
        state = mix(state, self.samples_seen);
        state = mix(state, self.samples.len() as u64);
        for sample in &self.samples {
            state = mix(state, *sample);
        }
        state
    }

    /// Applies one tick of observations.
    ///
    /// # Errors
    ///
    /// Returns [`CongestionError::InvalidObservation`] when `lost > sent`, when
    /// `sent` exceeds [`CongestionConfig::max_packets_per_observation`], or when
    /// an RTT sample is zero or above [`CongestionConfig::max_rto_nanos`];
    /// [`CongestionError::NoEvidence`] when the observation carries nothing;
    /// [`CongestionError::SampleCapacityExceeded`] when it carries more samples
    /// than [`CongestionConfig::max_samples_per_observation`].
    ///
    /// On every error the controller is byte-identical: the transition runs on a
    /// working copy that is committed only on success.
    pub fn observe(
        &mut self,
        observation: &CongestionObservation<'_>,
    ) -> Result<CongestionReport, CongestionError> {
        self.validate_observation(observation)?;

        let mut next = self.clone();
        next.rounds = next.rounds.saturating_add(1);

        // The smoother runs before the window update so a tick that both measured
        // an RTT and lost a packet still moves `SRTT` with the fresh sample.
        for sample in observation.rtt_samples_nanos {
            next.apply_rtt_sample(*sample);
        }

        let floor = next.config.window_floor();
        let beta = next.config.beta_per_mille;
        if observation.timed_out {
            next.timeouts = next.timeouts.saturating_add(1);
            next.loss_events = next.loss_events.saturating_add(1);
            next.ssthresh_bytes = scaled_window(next.window_bytes, beta).max(floor);
            next.window_bytes = floor;
            // Exponential backoff, applied after the smoother so a concurrent
            // sample cannot mask a timeout.
            next.rto_nanos = next
                .rto_nanos
                .saturating_mul(2)
                .min(next.config.max_rto_nanos)
                .max(next.config.min_rto_nanos);
        } else if observation.lost_packets > 0 {
            next.loss_events = next.loss_events.saturating_add(1);
            let reduced = scaled_window(next.window_bytes, beta).max(floor);
            next.ssthresh_bytes = reduced;
            next.window_bytes = reduced;
        } else {
            let delivered = observation.sent_packets as usize;
            let mss = next.config.mss_bytes;
            if next.window_bytes < next.ssthresh_bytes {
                next.window_bytes = next
                    .window_bytes
                    .saturating_add(mss.saturating_mul(delivered));
            } else {
                let acked = mss.saturating_mul(delivered);
                let credited = next.window_bytes.min(acked);
                let increment = additive_increment(mss, credited, next.window_bytes);
                next.window_bytes = next.window_bytes.saturating_add(increment);
            }
        }
        next.window_bytes = next
            .window_bytes
            .min(next.config.max_window_bytes)
            .max(floor);

        next.record_samples(observation.rtt_samples_nanos);
        *self = next;

        Ok(CongestionReport {
            round: self.rounds,
            window_bytes: self.window_bytes,
            allowance_bytes: self.allowance_bytes(),
            ssthresh_bytes: self.ssthresh_bytes,
            phase: self.phase(),
            srtt_nanos: self.srtt_nanos,
            rttvar_nanos: self.rttvar_nanos,
            rto_nanos: self.rto_nanos,
            loss_events: self.loss_events,
            timeouts: self.timeouts,
            signature: self.signature(),
        })
    }

    /// Validates one observation against the configuration.
    fn validate_observation(
        &self,
        observation: &CongestionObservation<'_>,
    ) -> Result<(), CongestionError> {
        if observation.lost_packets > observation.sent_packets {
            return Err(CongestionError::InvalidObservation {
                field: "lost_packets",
                limit: u64::from(observation.sent_packets),
                value: u64::from(observation.lost_packets),
            });
        }
        if observation.sent_packets > self.config.max_packets_per_observation {
            return Err(CongestionError::InvalidObservation {
                field: "sent_packets",
                limit: u64::from(self.config.max_packets_per_observation),
                value: u64::from(observation.sent_packets),
            });
        }
        if observation.rtt_samples_nanos.len() > self.config.max_samples_per_observation {
            return Err(CongestionError::SampleCapacityExceeded {
                limit: self.config.max_samples_per_observation,
                requested: observation.rtt_samples_nanos.len(),
            });
        }
        for sample in observation.rtt_samples_nanos {
            if *sample == 0 || *sample > self.config.max_rto_nanos {
                return Err(CongestionError::InvalidObservation {
                    field: "rtt_sample_nanos",
                    limit: self.config.max_rto_nanos,
                    value: *sample,
                });
            }
        }
        if observation.sent_packets == 0
            && !observation.timed_out
            && observation.rtt_samples_nanos.is_empty()
        {
            return Err(CongestionError::NoEvidence);
        }
        Ok(())
    }

    /// Folds one round-trip sample into `SRTT`, `RTTVAR`, and `RTO`.
    ///
    /// `RTTVAR` is updated first and from the *old* `SRTT`, exactly as RFC 6298
    /// orders it; swapping the two steps changes the numbers, which is why the
    /// order is stated in the module documentation and pinned by a test.
    fn apply_rtt_sample(&mut self, sample_nanos: u64) {
        match self.srtt_nanos {
            None => {
                self.srtt_nanos = Some(sample_nanos);
                self.rttvar_nanos = sample_nanos / 2;
            }
            Some(srtt) => {
                let deviation = srtt.abs_diff(sample_nanos);
                self.rttvar_nanos = (3 * self.rttvar_nanos + deviation) / 4;
                self.srtt_nanos = Some((7 * srtt + sample_nanos) / 8);
            }
        }
        self.rto_nanos = self.compute_rto();
    }

    /// Returns `clamp(SRTT + 4 × RTTVAR, min_rto, max_rto)`.
    fn compute_rto(&self) -> u64 {
        let srtt = self.srtt_nanos.unwrap_or(self.config.initial_rto_nanos);
        let estimate = srtt.saturating_add(self.rttvar_nanos.saturating_mul(4));
        estimate
            .min(self.config.max_rto_nanos)
            .max(self.config.min_rto_nanos)
    }

    /// Appends samples to the bounded evidence ring, evicting the oldest.
    fn record_samples(&mut self, samples: &[u64]) {
        let capacity = self.config.max_samples;
        self.samples_seen = self.samples_seen.saturating_add(samples.len() as u64);
        for sample in samples {
            if self.samples.len() == capacity {
                self.samples.remove(0);
            }
            self.samples.push(*sample);
        }
    }
}

/// Returns `window × beta / 1000`, floored, without overflowing.
fn scaled_window(window: usize, beta_per_mille: u32) -> usize {
    let scaled = (window as u128) * u128::from(beta_per_mille) / 1000;
    usize::try_from(scaled).unwrap_or(usize::MAX)
}

/// Returns the congestion-avoidance increment for one round.
///
/// `mss × credited / window`, floored, at least one byte so a window that is
/// already far above `mss` still creeps forward instead of stalling forever on
/// integer truncation.
fn additive_increment(mss_bytes: usize, credited: usize, window_bytes: usize) -> usize {
    if window_bytes == 0 {
        return mss_bytes;
    }
    let increment = (mss_bytes as u128) * (credited as u128) / (window_bytes as u128);
    let increment = if increment == 0 {
        1
    } else {
        usize::try_from(increment).unwrap_or(usize::MAX)
    };
    increment.max(1)
}

/// Folds one `u64` into an FNV-1a state, little-endian.
fn mix(state: u64, value: u64) -> u64 {
    let mut state = state;
    for byte in value.to_le_bytes() {
        state ^= u64::from(byte);
        state = state.wrapping_mul(0x0000_0100_0000_01B3);
    }
    state
}

#[cfg(test)]
#[path = "../text/unit/congestion_tests.rs"]
mod congestion_tests;
