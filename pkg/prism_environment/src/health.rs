//! Degradation ladder and watchdog: what the view gives up when it cannot keep up.
//!
//! The single rule this module exists to enforce is **degradation changes the
//! view, never the truth**. A player on a low tier must still stand in the same
//! weather, be seen by the same AI and hit by the same lightning as a player on
//! a high tier; only the *depiction* gets cheaper. `ViewLimits` is therefore the
//! only thing `Health::level` is allowed to influence, and the tests assert that
//! two tiers produce identical truth digests.
//!
//! Hysteresis is deliberately stateful and integer-only:
//!
//! - a downgrade needs [`OVER_WINDOW_TICKS`] consecutive over-budget samples;
//! - an upgrade needs [`UPGRADE_WINDOWS`] consecutive under-budget windows, each
//!   of [`UNDER_WINDOW_TICKS`] samples, so it costs roughly twice as much
//!   evidence to go up as to come down;
//! - after any change the ladder stays put for [`SETTLE_TICKS`], which is what
//!   stops the classic "quality oscillates every two seconds" bug.
//!
//! There is no clock here and no floating point: `observe` takes the tick and
//! the measured cost, so the whole ladder is a pure function of the sample
//! sequence and can be replayed (and tested) exactly.

/// Truth ticks per second.
pub const TICKS_PER_SECOND: u64 = 20;

/// Samples over this multiple of budget for `OVER_WINDOW_TICKS` degrade a level.
pub const OVER_PERMILLE: u32 = 1_100;

/// Samples under this multiple of budget count toward an upgrade.
pub const UNDER_PERMILLE: u32 = 850;

/// Consecutive over-budget samples needed to degrade (2 s at 20 Hz).
pub const OVER_WINDOW_TICKS: u16 = 40;

/// Samples in one under-budget window (2 s at 20 Hz).
pub const UNDER_WINDOW_TICKS: u16 = 40;

/// Consecutive under-budget windows needed to improve one level.
pub const UPGRADE_WINDOWS: u8 = 2;

/// Ticks the ladder holds still after any transition (5 s at 20 Hz).
pub const SETTLE_TICKS: u64 = 100;

/// A single tick costing this multiple of budget is a watchdog `SlowTick`.
pub const SLOW_TICK_MULTIPLE: u32 = 3;

/// Lowest (best) degradation level.
pub const LEVEL_MIN: u8 = 0;
/// Highest (cheapest) degradation level.
pub const LEVEL_MAX: u8 = 4;

/// Why a level changed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DegradeReason {
    /// Sustained over-budget frames.
    OverBudget,
    /// Sustained headroom, so the level was restored.
    Headroom,
}

/// One level transition, suitable for the telemetry ring.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HealthEvent {
    /// Level before the change.
    pub from: u8,
    /// Level after the change.
    pub to: u8,
    /// Cause.
    pub reason: DegradeReason,
    /// Tick at which the change happened.
    pub tick: u64,
}

/// What a tier is allowed to spend. Everything here is view-side only.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ViewLimits {
    /// Weather-map update rate, in Hz (0 = do not update; reuse the last map).
    pub map_hz: u8,
    /// Weather-map resolution along one edge, in texels.
    pub map_res: u16,
    /// Cloud-shadow resolution, in permille of the tier-0 value.
    pub shadow_permille: u16,
    /// Regions the view may sample, at most `REGION_MAX`.
    pub regions: u8,
    /// Precipitation particles, in permille of the tier-0 count.
    pub precip_permille: u16,
    /// Whether the view may use the AVSM / multi-octave cloud path.
    pub advanced_clouds: bool,
    /// Raymarched clouds on (false = static sky + single layer).
    pub raymarched_clouds: bool,
}

/// The ladder's limits per level, from full quality to static sky.
pub const LIMITS: [ViewLimits; 5] = [
    ViewLimits {
        map_hz: 10,
        map_res: 512,
        shadow_permille: 1000,
        regions: 8,
        precip_permille: 1000,
        advanced_clouds: true,
        raymarched_clouds: true,
    },
    ViewLimits {
        map_hz: 5,
        map_res: 512,
        shadow_permille: 500,
        regions: 8,
        precip_permille: 1000,
        advanced_clouds: true,
        raymarched_clouds: true,
    },
    ViewLimits {
        map_hz: 5,
        map_res: 384,
        shadow_permille: 500,
        regions: 4,
        precip_permille: 500,
        advanced_clouds: true,
        raymarched_clouds: true,
    },
    ViewLimits {
        map_hz: 0,
        map_res: 256,
        shadow_permille: 0,
        regions: 2,
        precip_permille: 250,
        advanced_clouds: false,
        raymarched_clouds: true,
    },
    ViewLimits {
        map_hz: 0,
        map_res: 128,
        shadow_permille: 0,
        regions: 1,
        precip_permille: 0,
        advanced_clouds: false,
        raymarched_clouds: false,
    },
];

/// The degradation ladder plus the taint flag.
///
/// `tainted` is not a quality level: a tainted truth is one whose invariants
/// failed, and the only legal move is `ResetToLastGood`. Keeping it here (rather
/// than in the driver) means every host that renders the health overlay sees the
/// same two bits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Health {
    level: u8,
    settle_until: u64,
    over_streak: u16,
    under_streak: u16,
    under_windows: u8,
    slow_ticks: u32,
    changes: u32,
    tainted: bool,
}

impl Default for Health {
    fn default() -> Self {
        Self::new()
    }
}

impl Health {
    /// A healthy system at level 0.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            level: LEVEL_MIN,
            settle_until: 0,
            over_streak: 0,
            under_streak: 0,
            under_windows: 0,
            slow_ticks: 0,
            changes: 0,
            tainted: false,
        }
    }

    /// Current level, `0..=4`.
    #[must_use]
    pub const fn level(&self) -> u8 {
        self.level
    }

    /// View limits for the current level.
    #[must_use]
    pub const fn limits(&self) -> ViewLimits {
        LIMITS[self.level as usize]
    }

    /// Whether the truth is tainted (commands refused until a reset).
    #[must_use]
    pub const fn is_tainted(&self) -> bool {
        self.tainted
    }

    /// Mark the truth tainted. Idempotent.
    pub fn taint(&mut self) {
        self.tainted = true;
    }

    /// Clear the taint. Only `ResetToLastGood` should call this.
    pub fn clear_taint(&mut self) {
        self.tainted = false;
    }

    /// Number of level transitions so far.
    #[must_use]
    pub const fn changes(&self) -> u32 {
        self.changes
    }

    /// Number of watchdog `SlowTick` samples.
    #[must_use]
    pub const fn slow_ticks(&self) -> u32 {
        self.slow_ticks
    }

    /// Feed one measured tick. Returns a transition when a level changed.
    ///
    /// `budget_us == 0` means "no budget declared": the ladder declines to
    /// judge rather than dividing by zero or guessing, and returns `None`.
    pub fn observe(&mut self, tick: u64, cost_us: u32, budget_us: u32) -> Option<HealthEvent> {
        if budget_us == 0 {
            return None;
        }
        if cost_us >= budget_us.saturating_mul(SLOW_TICK_MULTIPLE) {
            self.slow_ticks = self.slow_ticks.saturating_add(1);
        }
        // Ignore the opposite kind of evidence right after a change, otherwise a
        // noisy signal flips the level back and forth every couple of seconds.
        if tick < self.settle_until {
            return None;
        }

        let over = u64::from(cost_us) * 1000 >= u64::from(budget_us) * u64::from(OVER_PERMILLE);
        let under = u64::from(cost_us) * 1000 <= u64::from(budget_us) * u64::from(UNDER_PERMILLE);

        if over {
            self.over_streak = self.over_streak.saturating_add(1);
            self.under_streak = 0;
            self.under_windows = 0;
        } else if under {
            self.over_streak = 0;
            self.under_streak = self.under_streak.saturating_add(1);
            if self.under_streak >= UNDER_WINDOW_TICKS {
                self.under_streak = 0;
                self.under_windows = self.under_windows.saturating_add(1);
            }
        } else {
            self.over_streak = 0;
            self.under_streak = 0;
        }

        if self.over_streak >= OVER_WINDOW_TICKS && self.level < LEVEL_MAX {
            return Some(self.move_to(tick, self.level + 1, DegradeReason::OverBudget));
        }
        if self.under_windows >= UPGRADE_WINDOWS && self.level > LEVEL_MIN {
            return Some(self.move_to(tick, self.level - 1, DegradeReason::Headroom));
        }
        None
    }

    fn move_to(&mut self, tick: u64, to: u8, reason: DegradeReason) -> HealthEvent {
        let from = self.level;
        self.level = to;
        self.settle_until = tick.saturating_add(SETTLE_TICKS);
        self.over_streak = 0;
        self.under_streak = 0;
        self.under_windows = 0;
        self.changes = self.changes.saturating_add(1);
        HealthEvent {
            from,
            to,
            reason,
            tick,
        }
    }
}
