//! Hazard scheduling: lightning that comes from the storm instead of a script.
//!
//! Before this module, flashes were queued by hand — in tests and in the
//! scenarios. That makes "thunder during a storm" a set piece: it happens
//! because someone wrote it down, not because the storm is energetic. The
//! difference matters for G1 (§11.6): a strike that damages or ignites has to be
//! *caused* by the weather the player is standing in, otherwise it is a timer.
//!
//! Three rules keep the scheduler honest:
//!
//! 1. **It never mutates truth.** It reads `(seed, step, storm, regions, hazards)`
//!    and returns a `FlashFrame`; the frame is the only thing that leaves.
//! 2. **It is a pure function of the tick.** Two servers with the same seed and
//!    the same weather strike the same place at the same millisecond, and the
//!    replay log reproduces it without extra state.
//! 3. **The hazard bit is the permission.** No `HAZARD_LIGHTNING` on the active
//!    system means no strikes at all, however violent the storm energy claims to
//!    be — the bit is what an author uses to say "this weather can hurt you".

use crate::frame::FlashFrame;
use crate::state::{EnvironmentState, RegionState, DT_MS};
use crate::system::HAZARD_LIGHTNING;

/// Storm energy below which no lightning is scheduled, `Q0.16`.
///
/// Half of full scale: a drizzle with a high `storm` value is still a drizzle,
/// and an author who wants a light show has to author a system with the bit and
/// real energy behind it.
pub const MIN_STORM_Q16: u16 = 32_768;

/// Strikes per thousand ticks at full storm energy (4‰ = ~4.8 per minute at 20 Hz).
pub const PEAK_PERMILLE: u32 = 4;

/// Lowest intensity a strike may carry, `Q0.16`.
pub const MIN_INTENSITY_Q16: u16 = 32_768;

/// How far from a region centre a strike may land when the world has no regions.
pub const OPEN_FIELD_HALF_EXTENT_M: i32 = 2_000;

/// Same finaliser as the weather machine: deterministic, no float.
const fn mix(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^ (x >> 16)
}

/// Seeded lightning scheduler.
#[derive(Clone, Copy, Debug)]
pub struct Lightning {
    seed: u32,
    strikes: u32,
}

impl Lightning {
    /// A scheduler for one driver.
    #[must_use]
    pub const fn new(seed: u32) -> Self {
        Self { seed, strikes: 0 }
    }

    /// Total strikes scheduled so far.
    #[must_use]
    pub const fn strikes(&self) -> u32 {
        self.strikes
    }

    /// Decide whether this tick strikes, and where.
    ///
    /// `hazards` is the active system's hazard mask; the caller passes it so the
    /// scheduler does not need to know about tables, ids, or authoring.
    #[must_use]
    pub fn step(&mut self, state: &EnvironmentState, hazards: u8) -> Option<FlashFrame> {
        if hazards & HAZARD_LIGHTNING == 0 {
            return None;
        }
        let storm = state.weather.storm;
        if storm < MIN_STORM_Q16 {
            return None;
        }

        let step = state.step as u32;
        let roll = mix(self.seed ^ step.wrapping_mul(0x9E37_79B9));
        let chance = (u32::from(storm) * PEAK_PERMILLE) / u32::from(u16::MAX);
        if roll % 1_000 >= chance {
            return None;
        }

        self.strikes = self.strikes.saturating_add(1);

        let intensity = MIN_INTENSITY_Q16
            + (mix(roll ^ 0x00C0_FFEE) % u32::from(u16::MAX - MIN_INTENSITY_Q16)) as u16;
        let (x_m, z_m) = self.position(state, roll);
        Some(FlashFrame {
            t_offset_ms: (mix(roll ^ 0x1234_5678) % DT_MS) as u16,
            intensity_q16: intensity,
            strike_x_m: x_m,
            strike_z_m: z_m,
        })
    }

    /// Deterministic strike position: inside a live region when there is one.
    fn position(&self, state: &EnvironmentState, roll: u32) -> (i32, i32) {
        let mut live = 0u32;
        for region in &state.regions {
            if region.weight != 0 {
                live += 1;
            }
        }
        if live > 0 {
            let pick = mix(roll ^ 0xDEAD_BEEF) % live;
            let mut seen = 0u32;
            let mut chosen = state.regions[0];
            for region in &state.regions {
                if region.weight != 0 {
                    if seen == pick {
                        chosen = *region;
                        break;
                    }
                    seen += 1;
                }
            }
            let radius = i32::from(chosen.radius_m);
            let centre_x = i32::from(chosen.center_cell[0]) * i32::from(RegionState::CELL_M);
            let centre_z = i32::from(chosen.center_cell[1]) * i32::from(RegionState::CELL_M);
            let dx = offset(mix(roll ^ 0x0000_0001), radius);
            let dz = offset(mix(roll ^ 0x0000_0002), radius);
            (centre_x + dx, centre_z + dz)
        } else {
            let extent = OPEN_FIELD_HALF_EXTENT_M;
            let dx = offset(mix(roll ^ 0x0000_0003), extent);
            let dz = offset(mix(roll ^ 0x0000_0004), extent);
            (dx, dz)
        }
    }
}

/// Map a hash into `-radius..=radius` metres, inclusive.
const fn offset(roll: u32, radius: i32) -> i32 {
    if radius <= 0 {
        return 0;
    }
    let span = (radius as u32) * 2 + 1;
    (roll % span) as i32 - radius
}
