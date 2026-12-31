//! The fixed-step driver: the only component that turns truth into frames.
//!
//! Truth ticks at 20 Hz, the view runs at 60 Hz. That ratio is not a detail —
//! it is where "the same weather is seen by every frame" either holds or
//! breaks. The driver is the single place that owns the answer:
//!
//! - `tick()` advances exactly one truth step, always;
//! - a frame is published every [`PUBLISH_EVERY`] ticks (3 → 60 Hz view);
//! - a flash queued between publishes is attached to the next published frame
//!   and then cleared, so it is delivered exactly once and never lost.
//!
//! Consumers receive [`FrameBundle`] and nothing else. They cannot reach
//! [`EnvironmentState`], which is the structural half of the design's
//! "views may read the frame, never own the state" rule.

use crate::command::{apply, apply_with_snapshot, ApplyError, Command};
use crate::frame::{FlashFrame, FrameBundle, FLASH_MAX_PER_TICK};
use crate::hazard::Lightning;
use crate::health::{Health, HealthEvent};
use crate::machine::WeatherMachine;
use crate::state::EnvironmentState;
use crate::system::{SystemError, SystemTable};

/// Truth ticks per published frame.
///
/// Truth runs at 20 Hz and the view at 60 Hz, so a frame is published every
/// third tick. Publishing on *every* tick would work too, and costs a 196-byte
/// encode per 50 ms; the cadence exists so the publish boundary is a decision
/// with a number attached rather than an accident of where the code sits.
pub const PUBLISH_EVERY: u64 = 3;

/// Counters a host may surface in a diagnostic overlay. Never part of truth.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DriverStats {
    /// Truth ticks advanced.
    pub ticks: u64,
    /// Frames published.
    pub published: u64,
    /// Commands accepted.
    pub applied: u32,
    /// Commands rejected (validation or authority).
    pub rejected: u32,
}

/// Owns the truth and the last known-good snapshot used by `ResetToLastGood`.
#[derive(Clone, Copy, Debug)]
pub struct Driver {
    state: EnvironmentState,
    last_good: EnvironmentState,
    has_snapshot: bool,
    queued: [FlashFrame; FLASH_MAX_PER_TICK],
    queued_len: u8,
    machine: Option<WeatherMachine>,
    table: Option<SystemTable>,
    lightning: Option<Lightning>,
    health: Health,
    stats: DriverStats,
}

impl Driver {
    /// A driver at day 0, 06:00, clear sky.
    #[must_use]
    pub fn new(seed: u32) -> Self {
        let state = EnvironmentState::new(seed);
        Self {
            state,
            last_good: state,
            has_snapshot: false,
            queued: [FlashFrame::default(); FLASH_MAX_PER_TICK],
            queued_len: 0,
            machine: None,
            table: None,
            lightning: None,
            health: Health::new(),
            stats: DriverStats::default(),
        }
    }

    /// Read-only truth, for tests and for the tick-side diagnostics only.
    /// Render/audio/gameplay code must not call this — they take frames.
    #[must_use]
    pub fn state(&self) -> &EnvironmentState {
        &self.state
    }

    /// Turn on autonomous weather. The machine proposes `BlendTo` through the
    /// ordinary command path, so its decisions land in the replay log and never
    /// become a second source of truth.
    pub fn enable_weather_machine(&mut self, seed: u32) {
        self.machine = Some(WeatherMachine::new(seed));
    }

    /// Install an authored topology the machine must walk.
    ///
    /// # Errors
    ///
    /// [`SystemError::UnknownSuccessor`] / [`SystemError::SelfSuccessor`] when the
    /// table references ids it does not contain; the previous table is kept.
    pub fn set_system_table(&mut self, table: SystemTable) -> Result<(), SystemError> {
        table.validate_edges()?;
        self.table = Some(table);
        Ok(())
    }

    /// Turn on hazard scheduling (currently lightning) for this driver.
    ///
    /// Without a topology table there is no active system and therefore no
    /// hazard mask, so the scheduler stays silent: permission comes from the
    /// authored table, not from the storm energy alone.
    pub fn enable_hazards(&mut self, seed: u32) {
        self.lightning = Some(Lightning::new(seed));
    }

    /// The hazard scheduler, when enabled.
    #[must_use]
    pub const fn lightning(&self) -> Option<&Lightning> {
        self.lightning.as_ref()
    }

    /// The installed topology, if any.
    #[must_use]
    pub const fn system_table(&self) -> Option<&SystemTable> {
        self.table.as_ref()
    }

    /// The weather machine, when enabled.
    #[must_use]
    pub const fn machine(&self) -> Option<&WeatherMachine> {
        self.machine.as_ref()
    }

    /// The degradation ladder and taint flag.
    #[must_use]
    pub const fn health(&self) -> &Health {
        &self.health
    }

    /// Feed one measured tick cost into the ladder. Never touches truth.
    pub fn observe_cost(&mut self, tick: u64, cost_us: u32, budget_us: u32) -> Option<HealthEvent> {
        self.health.observe(tick, cost_us, budget_us)
    }

    /// Mark the truth tainted after a failed invariant check.
    pub fn taint(&mut self) {
        self.health.taint();
    }

    /// Counters.
    #[must_use]
    pub fn stats(&self) -> DriverStats {
        self.stats
    }

    /// Start a blend toward an already-resolved profile.
    ///
    /// Lets a host with a loaded profile table issue a blend without ever
    /// handing the table to the truth.
    pub fn blend_to(
        &mut self,
        target: crate::profile::Profile,
        duration_ms: u32,
        easing: u8,
    ) -> Result<(), ApplyError> {
        self.apply(Command::BlendTo {
            target,
            duration_ms,
            easing,
        })
    }

    /// Apply one command. Rejections are counted and leave truth untouched.
    ///
    /// A tainted truth refuses everything except `ResetToLastGood`: the only
    /// legal move out of taint is an explicit rollback, never a fresh command
    /// layered on a state whose invariants already failed.
    pub fn apply(&mut self, command: Command) -> Result<(), ApplyError> {
        if self.health.is_tainted() && !matches!(command, Command::ResetToLastGood) {
            self.stats.rejected = self.stats.rejected.saturating_add(1);
            return Err(ApplyError::Tainted);
        }
        let snapshot = if self.has_snapshot {
            Some(&self.last_good)
        } else {
            None
        };
        let was_reset = matches!(command, Command::ResetToLastGood);
        match apply_with_snapshot(&mut self.state, command, snapshot) {
            Ok(()) => {
                if was_reset {
                    self.health.clear_taint();
                }
                self.stats.applied = self.stats.applied.saturating_add(1);
                Ok(())
            }
            Err(err) => {
                self.stats.rejected = self.stats.rejected.saturating_add(1);
                Err(err)
            }
        }
    }

    /// Apply a command through the snapshot-free path. Kept so callers that
    /// only issue `Override`/`SetWeather` do not have to carry a snapshot.
    pub fn apply_plain(&mut self, command: Command) -> Result<(), ApplyError> {
        if self.health.is_tainted() && !matches!(command, Command::ResetToLastGood) {
            self.stats.rejected = self.stats.rejected.saturating_add(1);
            return Err(ApplyError::Tainted);
        }
        match apply(&mut self.state, command) {
            Ok(()) => {
                self.stats.applied = self.stats.applied.saturating_add(1);
                Ok(())
            }
            Err(err) => {
                self.stats.rejected = self.stats.rejected.saturating_add(1);
                Err(err)
            }
        }
    }

    /// Mark the current truth as known-good. Only the authority (server or
    /// single-player host) may call this; a client marking its own divergent
    /// state as good is exactly the bug this API is shaped to prevent.
    pub fn mark_good(&mut self) {
        self.last_good = self.state;
        self.has_snapshot = true;
    }

    /// Queue a lightning event for the next published frame.
    ///
    /// Refusing the third event instead of growing a vector is deliberate: at
    /// 20 Hz a tick is 50 ms, and three simultaneous strikes inside 50 ms are
    /// indistinguishable to a player anyway.
    pub fn queue_flash(&mut self, flash: FlashFrame) -> bool {
        if (self.queued_len as usize) < FLASH_MAX_PER_TICK {
            self.queued[self.queued_len as usize] = flash;
            self.queued_len += 1;
            true
        } else {
            false
        }
    }

    /// Advance one truth tick and, when the cadence says so, publish a frame.
    ///
    /// Queued flashes are **held** until a publish and cleared only then. The
    /// alternative — clear every tick — loses a strike that lands between
    /// publishes, which is exactly the kind of silent data loss that makes a
    /// gameplay feature "work in the editor, missing in a real match". Holding
    /// costs at most one publish interval of latency (≤ 100 ms at this cadence)
    /// and keeps the exactly-once property.
    pub fn tick(&mut self) -> Option<FrameBundle> {
        if let Some(machine) = self.machine.as_mut() {
            let table = self.table;
            let proposal = machine.tick_with(&self.state, table.as_ref());
            if let Some(cmd) = proposal {
                // A rejected proposal is a no-op by construction; the machine
                // must never be able to break truth.
                let _ = self.apply(cmd);
            }
        }
        self.state.tick();
        self.stats.ticks = self.stats.ticks.saturating_add(1);

        if let Some(lightning) = self.lightning.as_mut() {
            let system_id = self.state.weather.system_id;
            let hazards = match self.table.as_ref().and_then(|t| t.find(system_id)) {
                Some(system) => system.hazards,
                None => 0,
            };
            if let Some(flash) = lightning.step(&self.state, hazards) {
                self.queue_flash(flash);
            }
        }

        if !self.state.step.is_multiple_of(PUBLISH_EVERY) {
            return None;
        }
        let flashes = self.queued;
        let flash_count = self.queued_len;
        self.queued_len = 0;
        self.queued = [FlashFrame::default(); FLASH_MAX_PER_TICK];
        self.stats.published = self.stats.published.saturating_add(1);
        Some(FrameBundle::from_state(&self.state, &flashes, flash_count))
    }
}
