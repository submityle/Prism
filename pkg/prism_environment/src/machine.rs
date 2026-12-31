//! The seeded weather machine: decides *when* the weather changes.
//!
//! This is the piece that turns a frame pipeline into a weather system. Without
//! it, weather only changes when someone types a command — which makes every
//! gameplay hook (visibility, snow, sailing) a scripted set piece instead of a
//! world that keeps running when nobody is watching.
//!
//! Three rules keep it honest:
//!
//! 1. **It never owns truth.** The machine proposes `BlendTo` commands through
//!    the ordinary command path, so a rejected proposal is a no-op and an
//!    accepted one is in the replay log. Nothing about the machine needs to be
//!    serialised: replaying the command log reproduces it exactly.
//! 2. **It is a pure function of `(seed, step, state)`.** No clock, no entropy,
//!    no float. Two servers with the same seed make the same decisions on the
//!    same ticks, which is what makes "same weather everywhere" testable.
//! 3. **It yields.** While a blend is running it does nothing; it never fights
//!    the per-tick clamp table (design §4.4) or an authored transition.
//!
//! Dwell times are in truth ticks (20 Hz): [`MIN_DWELL_TICKS`] is one minute,
//! [`MAX_DWELL_TICKS`] is five. Those are short by design — a player should see
//! the sky change within a session, and the numbers are the ones an authoring
//! tool (M3) will override per region.

use crate::command::Command;
use crate::profile::{self, PROFILE_CLEAR};
use crate::state::EnvironmentState;
use crate::system::SystemTable;

/// Shortest time a weather state may persist before the machine may change it.
pub const MIN_DWELL_TICKS: u32 = 1_200;

/// Longest time a weather state may persist before the machine may change it.
pub const MAX_DWELL_TICKS: u32 = 6_000;

/// Shortest machine-chosen blend, in milliseconds.
pub const MIN_MACHINE_BLEND_MS: u32 = 20_000;

/// Longest machine-chosen blend, in milliseconds.
pub const MAX_MACHINE_BLEND_MS: u32 = 60_000;

/// SplitMix-style finaliser: deterministic, branch-free, no float.
const fn mix(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^ (x >> 16)
}

/// Weighted target set: `[clear, overcast, rain, storm]`.
///
/// Cold air gets more overcast and less rain: below freezing, precipitation is
/// snow, and the machine prefers the dry-but-grey state over a storm that would
/// imply lightning above a frozen surface.
const fn weights(temp_c_q16: i32) -> [u32; 4] {
    if temp_c_q16 < 0 {
        [4, 4, 1, 1]
    } else {
        [5, 3, 2, 1]
    }
}

/// A seeded, deterministic weather machine.
#[derive(Clone, Copy, Debug)]
pub struct WeatherMachine {
    seed: u32,
    dwell_left: u32,
    decisions: u32,
}

impl WeatherMachine {
    /// A machine that may first act after one [`MIN_DWELL_TICKS`].
    #[must_use]
    pub const fn new(seed: u32) -> Self {
        Self {
            seed,
            dwell_left: MIN_DWELL_TICKS,
            decisions: 0,
        }
    }

    /// Ticks until the machine may act again (0 = may act now).
    #[must_use]
    pub const fn dwell_left(&self) -> u32 {
        self.dwell_left
    }

    /// Number of proposals emitted so far.
    #[must_use]
    pub const fn decisions(&self) -> u32 {
        self.decisions
    }

    /// Called once per truth tick, before the state advances.
    ///
    /// Returns a `BlendTo` when the current weather has had its time, `None`
    /// while it is still settling or a blend is in flight.
    #[must_use]
    pub fn tick(&mut self, state: &EnvironmentState) -> Option<Command> {
        self.tick_with(state, None)
    }

    /// Like [`Self::tick`], but walks an authored topology when one is supplied.
    ///
    /// With a table, the machine may only move along a declared edge. The
    /// successor is resolved to a full [`crate::profile::Profile`] here, before
    /// the command is built, so editing the table later cannot retarget a blend
    /// that is already in flight.
    #[must_use]
    pub fn tick_with(
        &mut self,
        state: &EnvironmentState,
        table: Option<&SystemTable>,
    ) -> Option<Command> {
        if state.transition.is_active() {
            return None;
        }
        if self.dwell_left > 0 {
            self.dwell_left -= 1;
            return None;
        }

        let step = state.step as u32;
        let roll = mix(self.seed ^ step.wrapping_mul(0x9E37_79B9));

        if let Some(table) = table {
            return self.tick_table(state, table, roll);
        }

        // Never "choose" the state we are already in: that would burn a dwell
        // window on a no-op and make the decision log lie about how often the
        // weather actually changed.
        let current = profile::nearest(&state.weather);
        let target = self.choose(roll, state.weather.temp_c, current);

        self.dwell_left =
            MIN_DWELL_TICKS + mix(roll ^ 0x5A5A_5A5A) % (MAX_DWELL_TICKS - MIN_DWELL_TICKS);
        self.decisions = self.decisions.saturating_add(1);

        let span = MAX_MACHINE_BLEND_MS - MIN_MACHINE_BLEND_MS;
        let duration_ms = MIN_MACHINE_BLEND_MS + (mix(roll ^ 0xA5A5_A5A5) % span) / 500 * 500;
        Command::blend_to(target, duration_ms, 1)
    }

    fn tick_table(
        &mut self,
        state: &EnvironmentState,
        table: &SystemTable,
        roll: u32,
    ) -> Option<Command> {
        let current = state.weather.system_id;
        let edges = table.edges_from(current);
        if edges.is_empty() {
            // No declared edge: stay put and retry after one dwell window rather
            // than spinning every tick on a decision that cannot be made.
            self.dwell_left = MIN_DWELL_TICKS;
            return None;
        }
        let pick = edges[(roll as usize) % edges.len()];
        let system = table.find(pick)?;
        let target = system.profile;

        let dwell_span = u32::from(system.dwell_max - system.dwell_min);
        self.dwell_left = u32::from(system.dwell_min)
            + if dwell_span == 0 {
                0
            } else {
                mix(roll ^ 0x5A5A_5A5A) % dwell_span
            };
        self.decisions = self.decisions.saturating_add(1);

        let blend_span = system.blend_max_ms - system.blend_min_ms;
        let duration_ms = system.blend_min_ms
            + if blend_span == 0 {
                0
            } else {
                (mix(roll ^ 0xA5A5_A5A5) % blend_span) / 500 * 500
            };
        Some(Command::BlendTo {
            target,
            duration_ms,
            easing: 1,
        })
    }

    /// Weighted pick over the four built-ins, excluding `current`.
    const fn choose(&self, roll: u32, temp_c_q16: i32, current: u16) -> u16 {
        let w = weights(temp_c_q16);
        let mut total = 0;
        let mut i = 0;
        while i < 4 {
            if i as u16 != current {
                total += w[i];
            }
            i += 1;
        }
        let mut point = roll % total;
        i = 0;
        while i < 4 {
            if i as u16 != current {
                if point < w[i] {
                    return i as u16;
                }
                point -= w[i];
            }
            i += 1;
        }
        PROFILE_CLEAR
    }
}
