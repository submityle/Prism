//! The one place that answers "what is the weather at this point".
//!
//! Every consumer — gameplay collision, AI perception, audio, the renderer's
//! per-pixel parameters — calls [`EnvironmentState::resolve_at`]. A view must
//! never interpolate regions on its own: two views with different quality tiers
//! would then disagree about the same world position, and a client could not
//! reconcile a hit against the server.
//!
//! Regions blend by a **normalised sum capped at one**, not by "whichever region
//! is strongest". A pure max makes a point jump the moment two neighbouring
//! regions of similar strength trade places; an uncapped sum makes every
//! region's influence depend on how many others exist, so adding a third zone
//! silently changes the weather under the player. Capping the total at 1.0
//! gives the property we actually want: overlapping regions produce a smooth
//! average, and a solo region reaches its full value without needing to know
//! how many peers exist.

use crate::fixed::{Q16, Q8_ONE};
use crate::state::{EnvironmentState, RegionState};

/// The scalar weather at one world position. All quantities are integers so the
/// value can be hashed, compared and replayed.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ScalarSet {
    /// Cloud coverage in Q0.16.
    pub coverage: Q16,
    /// Precipitation intensity in Q0.16.
    pub precip: Q16,
    /// Wind in Q8.8 m/s, `[east, north]`.
    pub wind_q8: [i16; 2],
    /// Temperature in Q16.16 degrees Celsius, after regional offsets.
    pub temp_c_q16: i32,
    /// Wetness in 1/1000.
    pub wetness_milli: u16,
    /// Snow depth in millimetres.
    pub snow_mm: u16,
    /// Ice in 1/1000.
    pub ice_milli: u16,
    /// Visibility in metres.
    pub visibility_m: u16,
}

impl RegionState {
    /// Blend weight at a world position, in Q0.8 (`0..=256`).
    ///
    /// `blend_m == 0` keeps the pre-gradient shape: quadratic from the centre to
    /// the rim. With a blend band the weight is linear in squared distance inside
    /// the band and a flat 1.0 inside `radius - blend`, which is what a
    /// gradient brush in an authoring tool previews: a plateau plus a soft edge.
    fn weight_at(&self, x_m: i32, z_m: i32) -> u16 {
        if self.weight == 0 || self.radius_m == 0 {
            return 0;
        }
        let cx = self.center_cell[0] as i64 * Self::CELL_M as i64;
        let cz = self.center_cell[1] as i64 * Self::CELL_M as i64;
        let dx = x_m as i64 - cx;
        let dz = z_m as i64 - cz;
        let d2 = dx * dx + dz * dz;
        let r = self.radius_m as i64;
        let r2 = r * r;
        if d2 >= r2 {
            return 0;
        }
        let shape = if self.blend_m == 0 || self.blend_m as i64 >= r {
            ((r2 - d2) * Q8_ONE as i64) / r2
        } else {
            let inner = r - self.blend_m as i64;
            let inner2 = inner * inner;
            if d2 >= inner2 {
                ((r2 - d2) * Q8_ONE as i64) / (r2 - inner2)
            } else {
                Q8_ONE as i64
            }
        };
        let combined = (shape * self.weight as i64) / u16::MAX as i64;
        combined as u16
    }
}

impl EnvironmentState {
    /// Resolve every scalar at `(x_m, z_m)`.
    ///
    /// The base is the global weather; regions pull coverage, precipitation and
    /// temperature toward their own values by their normalised weight (capped at
    /// one). A region with `flags & 1` suppresses precipitation when the regions
    /// that ask for it hold at least half the weight — deterministic, so a client
    /// and a server agree on whether it is raining in this cave.
    ///
    /// Wind and the integrated surface stay global: a per-region surface
    /// integrator would multiply the truth budget by `REGION_MAX` for a detail
    /// nobody can observe walking through a 200 m zone.
    #[must_use]
    pub fn resolve_at(&self, x_m: i32, z_m: i32) -> ScalarSet {
        let mut total = 0u32;
        let mut coverage_acc = 0i64;
        let mut precip_acc = 0i64;
        let mut temp_acc = 0i64;
        let mut suppress = 0u32;
        for r in &self.regions {
            let w = r.weight_at(x_m, z_m) as u32;
            if w == 0 {
                continue;
            }
            total += w;
            coverage_acc += r.coverage as i64 * w as i64;
            precip_acc += r.precip as i64 * w as i64;
            temp_acc += ((r.temp_offset_q8 as i64) << 8) * w as i64;
            if r.flags & 1 != 0 {
                suppress += w;
            }
        }

        let base_coverage = self.weather.coverage as i64;
        let base_precip = self.weather.precip as i64;
        let mut coverage = base_coverage;
        let mut precip = base_precip;
        let mut temp_c_q16 = self.weather.temp_c as i64;
        if total > 0 {
            let weight = total.min(Q8_ONE as u32) as i64;
            let n = total as i64;
            coverage =
                base_coverage + ((coverage_acc / n - base_coverage) * weight) / Q8_ONE as i64;
            precip = base_precip + ((precip_acc / n - base_precip) * weight) / Q8_ONE as i64;
            temp_c_q16 += ((temp_acc / n) * weight) / Q8_ONE as i64;
            if suppress * 2 >= total {
                precip = 0;
            }
        }

        ScalarSet {
            coverage: coverage.clamp(0, i64::from(u16::MAX)) as Q16,
            precip: precip.clamp(0, i64::from(u16::MAX)) as Q16,
            wind_q8: self.weather.wind,
            temp_c_q16: temp_c_q16.clamp(-400 << 16, 100 << 16) as i32,
            wetness_milli: self.surface.wetness_milli,
            snow_mm: self.surface.snow_depth_mm(),
            ice_milli: self.surface.ice_milli,
            visibility_m: visibility_m(self.weather.visibility_m, precip.max(0) as u16),
        }
    }
}

/// Visibility after precipitation extinction, floored at 50 m.
#[must_use]
pub fn visibility_m(base_m: u16, precip: Q16) -> u16 {
    let extinction = 1000 + (precip as u32 * 3) / 2;
    let v = (base_m as u32 * 1000) / extinction;
    v.clamp(50, 20_000) as u16
}

const _: () = assert!(size_of::<ScalarSet>() <= 32);
