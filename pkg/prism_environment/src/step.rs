//! One fixed step of the truth: clock, transition and the surface integrator.
//!
//! The step is deliberately boring. Every quantity that changes here is either
//! a counter, a clamped interpolation, or an accumulator with an explicit carry,
//! so the same `(seed, step, commands)` always produces the same bytes.
//!
//! The carry is the part that is easy to get wrong: a Q16 multiply truncates,
//! and with a 50 ms step a 0.3 gain spread over 1200 ticks floors to zero and
//! stays there. Each slow quantity therefore keeps its sub-unit remainder in a
//! `u8` field and adds it back next tick.

use crate::fixed::Q16;
use crate::state::{EnvironmentState, DAY_MS, DT_MS};

/// Largest coverage change per tick: 0.02 of full sky (design §4.4).
pub const MAX_COVERAGE_STEP: Q16 = 1_310;
/// Largest precipitation change per tick: 0.02 of full intensity.
pub const MAX_PRECIP_STEP: Q16 = 1_310;
/// Largest humidity change per tick: 0.0125.
pub const MAX_HUMIDITY_STEP: Q16 = 819;
/// Largest storm-energy change per tick: 0.0125.
pub const MAX_STORM_STEP: Q16 = 819;
/// Largest temperature change per tick: 0.25 °C in Q16.16.
pub const MAX_TEMP_STEP_Q16: i32 = 16_384;
/// Largest wind change per axis per tick: 0.25 m/s in Q8.8.
///
/// The first value tried was 1/32 m/s (8 LSB), which sounds conservative and is
/// actually a 21-second ramp for a storm force wind — long enough that the
/// nominal blend duration never means anything. 0.25 m/s per tick reaches storm
/// wind in ~2.6 s, still well inside "no visible jump".
pub const MAX_WIND_STEP: i16 = 64;

/// Precipitation below this is treated as "not raining" for wetting.
pub const PRECIP_TRIGGER_Q: Q16 = 13_107; // 0.2

/// Wetness gain in Q8 per tick at full precipitation.
const WET_RATE_Q8: u32 = 288;

/// Snow gain: `precip * SNOW_GAIN >> 16` units of 1/65536 mm per tick.
///
/// At `160` a 0.6-intensity snowfall gains ~97 units/tick, i.e. 8.9 mm in the
/// five minutes that design §11.2 A4 asks for. The rate is only reachable
/// because `snow_mm` stores 1/256 mm internally; in whole millimetres the same
/// number of millimetres would truncate to zero every tick.
const SNOW_GAIN_Q8: u32 = 160;

/// Snowmelt in 1/65536 mm per tick per degree above freezing.
const MELT_RATE_Q8: u32 = 1_024;

/// Ice growth in 1/256 of a milli per tick once wet and cold enough.
const ICE_RATE_Q8: u32 = 512;

/// Wetness (1/1000) above which ice starts to form.
const ICE_GROW_MILLI: u32 = 520;

/// Wetness (1/1000) below which ice starts to leave.
const ICE_SHRINK_MILLI: u32 = 480;

impl EnvironmentState {
    /// Advance exactly one fixed step.
    pub fn tick(&mut self) {
        self.step = self.step.wrapping_add(1);
        self.expire_claims();
        self.advance_transition();
        if !self.clock.paused {
            self.advance_clock();
        }
        self.integrate_surface();
        self.update_media();
    }

    /// Advance the day clock by one scaled step.
    pub fn advance_clock(&mut self) {
        let delta = ((DT_MS as u64 * self.clock.scale_q8 as u64) >> 8) as u32;
        let tod = self.clock.tod_ms as u64 + delta as u64;
        let days = tod / DAY_MS as u64;
        self.clock.day = self.clock.day.wrapping_add(days as u32);
        self.clock.tod_ms = (tod % DAY_MS as u64) as u32;
    }

    /// Advance an in-flight blend, one clamped step per tick.
    ///
    /// Two rules, both from design §4.4, and both only checkable because a
    /// target profile exists:
    ///
    /// 1. **Every continuous field moves at most `MAX_*_STEP` per tick.** A
    ///    short nominal duration therefore cannot produce a jump: the clamp
    ///    wins and the blend simply takes longer than asked.
    /// 2. **The blend settles as soon as the target is reached**, not on the
    ///    nominal clock. Otherwise a `1.5 s` blend of a `0.84` coverage delta
    ///    would keep "finishing" for 30 ticks after it already arrived.
    pub fn advance_transition(&mut self) {
        if !self.transition.is_active() {
            return;
        }
        self.transition.elapsed_ms = self.transition.elapsed_ms.saturating_add(DT_MS);

        // The target was resolved and copied in when the command was accepted
        // (ADR-016), so ticking never consults content tables.
        let target = &self.transition.target;

        {
            self.weather.coverage =
                approach_u16(self.weather.coverage, target.coverage, MAX_COVERAGE_STEP);
            self.weather.precip = approach_u16(self.weather.precip, target.precip, MAX_PRECIP_STEP);
            self.weather.humidity =
                approach_u16(self.weather.humidity, target.humidity, MAX_HUMIDITY_STEP);
            self.weather.storm = approach_u16(self.weather.storm, target.storm, MAX_STORM_STEP);
            self.weather.temp_c =
                approach_i32(self.weather.temp_c, target.temp_c_q16, MAX_TEMP_STEP_Q16);
            self.weather.wind[0] =
                approach_i16(self.weather.wind[0], target.wind[0], MAX_WIND_STEP);
            self.weather.wind[1] =
                approach_i16(self.weather.wind[1], target.wind[1], MAX_WIND_STEP);
            // Discrete tag: switching is not a jump in a continuous quantity.
            self.weather.cloud_type = target.cloud_type;

            let arrived = self.weather.coverage == target.coverage
                && self.weather.precip == target.precip
                && self.weather.humidity == target.humidity
                && self.weather.storm == target.storm
                && self.weather.temp_c == target.temp_c_q16
                && self.weather.wind == target.wind;
            if arrived {
                // The identity of the state we arrived in is part of truth, not
                // just a UI label: the weather machine walks edges out of it,
                // and an authored system with no reachable id is a system the
                // machine can never leave.
                self.weather.system_id = target.id;
                self.transition.elapsed_ms = 0;
                self.transition.duration_ms = 0;
                self.transition.from = target.id;
            }
        }
        // Note: the nominal duration is **not** an authority. Settlement happens
        // on arrival only (above). Ending on the clock used to leave a blend
        // frozen at 80% of its target with no way to finish — a "storm" that
        // never quite arrives and cannot be re-asked for, because the transition
        // had already settled.
    }

    /// Integrate wetness, snow and ice with per-quantity carries.
    pub fn integrate_surface(&mut self) {
        let precip = self.weather.precip as u32;
        let temp_c_q16 = self.weather.temp_c;
        let wetting = precip > PRECIP_TRIGGER_Q as u32;

        // Wetness: acc is milli * 256.
        let mut acc = self.surface.wetness_milli as u32 * 256 + self.surface.wetness_carry as u32;
        if wetting {
            acc += ((precip - PRECIP_TRIGGER_Q as u32) * WET_RATE_Q8) >> 16;
        } else {
            acc = acc.saturating_sub((acc >> 5).max(1));
        }
        let wet_milli = (acc / 256).min(1000);
        self.surface.wetness_milli = wet_milli as u16;
        self.surface.wetness_carry = if wet_milli == 1000 {
            0
        } else {
            (acc % 256) as u8
        };

        // Snow: only forms below freezing, melts above it.
        //
        // The accumulator is in 1/65536 mm, not 1/256 mm. At 1/256 the
        // physically right rate is **0.29 LSB per tick**, and `(p * 2) >> 16`
        // truncates that to zero forever — the snow never appears and a golden
        // test happily pins "no snow". Finer units are not a style choice here;
        // they are what makes the quantity observable at a 50 ms step.
        // Snow is stored as 1/256 mm in `snow_mm` with an 8-bit fraction of
        // that in `snow_carry`, i.e. `acc = snow_mm * 256 + carry` units of
        // 1/65536 mm. That resolution is the whole point: a realistic snowfall
        // is ~0.0015 mm per 50 ms tick, which is 0.38 of the *stored* unit. In
        // plain millimetres it is 0.0015 LSB/tick and truncates to zero — the
        // exact bug that made "5 min of blizzard" produce no snow at all.
        let mut snow_acc = self.surface.snow_mm as u32 * 256 + self.surface.snow_carry as u32;
        if temp_c_q16 < 0 {
            if wetting {
                snow_acc += (precip * SNOW_GAIN_Q8) >> 16;
            }
        } else {
            let degrees = ((temp_c_q16 >> 16).max(0) as u32) + 1;
            snow_acc = snow_acc.saturating_sub(MELT_RATE_Q8 * degrees);
        }
        let snow_256 = (snow_acc / 256).min(u16::MAX as u32);
        self.surface.snow_mm = snow_256 as u16;
        self.surface.snow_carry = (snow_acc % 256) as u8;

        // Ice: grows while wet and freezing, retreats once the wetness is gone.
        let mut ice_acc = self.surface.ice_milli as u32 * 256 + self.surface.ice_carry as u32;
        if temp_c_q16 < 0 && self.surface.wetness_milli as u32 >= ICE_GROW_MILLI {
            ice_acc = (ice_acc + ICE_RATE_Q8).min(1000 * 256);
        } else if self.surface.wetness_milli as u32 <= ICE_SHRINK_MILLI {
            ice_acc = ice_acc.saturating_sub(ICE_RATE_Q8);
        }
        let ice_milli = (ice_acc / 256).min(1000);
        self.surface.ice_milli = ice_milli as u16;
        self.surface.ice_carry = (ice_acc % 256) as u8;

        // Standing water above the infiltration threshold, mud from dust in rain.
        self.surface.puddle_milli = if self.surface.wetness_milli > 300 {
            ((self.surface.wetness_milli - 300) / 2).min(700)
        } else {
            0
        };
        if self.surface.wetness_milli > 200 && self.surface.dust_milli > 0 {
            let moved = (self.surface.dust_milli / 8).max(1);
            self.surface.dust_milli -= moved;
            self.surface.mud_milli = (self.surface.mud_milli + moved).min(1000);
        } else if self.surface.wetness_milli < 100 && self.surface.mud_milli > 0 {
            let dried = (self.surface.mud_milli / 32).max(1);
            self.surface.mud_milli -= dried;
        }
    }

    /// Derive the coarse media values the shading pass consumes.
    ///
    /// This is intentionally crude: the shading pass owns the final fog and haze
    /// look, this only keeps the numbers monotone with humidity and precipitation
    /// so audio and gameplay see the same direction as the renderer.
    pub fn update_media(&mut self) {
        let precip = self.weather.precip as u32;
        let humidity = self.weather.humidity as u32;
        let fog = ((humidity * precip) / u16::MAX as u32).min(u16::MAX as u32);
        self.media.fog = fog as Q16;
        self.media.haze = (humidity / 3) as Q16;
        self.media.cloud_shadow = self.weather.storm;
        self.media.fog_height_hm = if fog > 8_000 { 12 } else { 0 };
        self.weather.visibility_m = crate::resolve::visibility_m(20_000, self.weather.precip);
    }
}

/// Move `cur` toward `target` by at most `limit` (unsigned).
#[must_use]
pub const fn approach_u16(cur: u16, target: u16, limit: u16) -> u16 {
    if target > cur {
        let d = target - cur;
        if d > limit {
            cur + limit
        } else {
            target
        }
    } else {
        let d = cur - target;
        if d > limit {
            cur - limit
        } else {
            target
        }
    }
}

/// Move `cur` toward `target` by at most `limit` (`i16`).
#[must_use]
pub const fn approach_i16(cur: i16, target: i16, limit: i16) -> i16 {
    let diff = target.saturating_sub(cur);
    if diff > limit {
        cur + limit
    } else if diff < -limit {
        cur - limit
    } else {
        target
    }
}

/// Move `cur` toward `target` by at most `limit` (`i32`).
#[must_use]
pub const fn approach_i32(cur: i32, target: i32, limit: i32) -> i32 {
    let diff = target.saturating_sub(cur);
    if diff > limit {
        cur + limit
    } else if diff < -limit {
        cur - limit
    } else {
        target
    }
}
