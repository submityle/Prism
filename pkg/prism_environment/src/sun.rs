//! Coarse sun path: a 48-step table, no trigonometry, no float.
//!
//! The frame carries a sun direction so the sky pass and the surface shading
//! agree on where the light comes from. A full ephemeris (latitude, date,
//! refraction) is an M4 concern; until then a half-hour table at a mid-latitude
//! equinox is honest about its precision and cheap to audit.
//!
//! `index = tod_ms / 1_800_000` (one entry per half hour), linear interpolation
//! inside an entry. Values are tenths of a degree, so `450` is 45°.

use crate::state::DAY_MS;

/// Elevation above the horizon in tenths of a degree, one entry per half hour.
const ELEVATION_TENTHS: [i16; 48] = [
    -450, -446, -435, -416, -390, -357, -318, -274, -225, -172, -116, -59, 0, 59, 116, 172, 225,
    274, 318, 357, 390, 416, 435, 446, 450, 446, 435, 416, 390, 357, 318, 274, 225, 172, 116, 59,
    0, -59, -116, -172, -225, -274, -318, -357, -390, -416, -435, -446,
];

/// Half-hour bucket in milliseconds.
const BUCKET_MS: u32 = 1_800_000;

/// Sun elevation at `tod_ms`, in tenths of a degree (`-450..=450`).
#[must_use]
pub fn elevation_tenths(tod_ms: u32) -> i16 {
    let t = tod_ms % DAY_MS;
    let bucket = (t / BUCKET_MS) as usize;
    let frac = t % BUCKET_MS;
    let a = ELEVATION_TENTHS[bucket % 48] as i32;
    let b = ELEVATION_TENTHS[(bucket + 1) % 48] as i32;
    (a + ((b - a) * frac as i32) / BUCKET_MS as i32) as i16
}

/// Sun azimuth in tenths of a degree, `0..=3599`.
///
/// Azimuth advances linearly with the clock: 90° at 06:00, 180° at noon,
/// 270° at 18:00. Good enough for shadow direction; not a navigational tool.
#[must_use]
pub fn azimuth_tenths(tod_ms: u32) -> u16 {
    let t = tod_ms % DAY_MS;
    let deg = (t as u64 * 3600 / DAY_MS as u64) as u32;
    let shifted = deg + 900; // sunrise in the east
    (shifted % 3600) as u16
}

/// `(elevation_tenths, azimuth_tenths)` for a time of day.
#[must_use]
pub fn sun(tod_ms: u32) -> (i16, u16) {
    (elevation_tenths(tod_ms), azimuth_tenths(tod_ms))
}
