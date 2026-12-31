//! Fake consumers that prove the boundary is real.
//!
//! These are not the production renderer and audio engine. They are the
//! smallest possible views: each function takes a [`FrameBundle`] and nothing
//! else. That signature is the point — a renderer that needs an extra input
//! will not compile against it, so "views read the frame" stops being a
//! promise in a document and becomes something `rustc` enforces on this
//! crate's public surface.
//!
//! When the real consumers land (M3/M5), they must be able to compute the same
//! numbers from the same frame; if they need more, the frame is missing a
//! field and both this file and the design's §6.4 have to change together.

use crate::frame::{FrameBundle, FLAG_FLASH};

/// What a renderer is allowed to know about the weather this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderInputs {
    /// Truth tick the frame belongs to (for interpolation history lookups).
    pub sim_tick: u64,
    /// Sun elevation in centi-degrees (−9000..9000), for shadow direction.
    pub sun_elev_centi_deg: i16,
    /// Sun azimuth in centi-degrees (0..36000).
    pub sun_azim_centi_deg: u16,
    /// Cloud coverage, 0..=255.
    pub coverage: u8,
    /// Cloud family tag.
    pub cloud_type: u8,
    /// Precipitation intensity, 0..=255 (drives rain/snow particles).
    pub precipitation: u8,
    /// Fog density, 0..=255.
    pub fog: u8,
    /// Cloud shadow strength, 0..=255.
    pub cloud_shadow: u8,
    /// Exposure bias in Q8.8 EV.
    pub exposure_bias_q8: i16,
    /// Live region slots the renderer may draw local weather for.
    pub region_count: u8,
    /// Lightning strikes in this frame.
    pub flash_count: u8,
}

/// Build renderer inputs from a frame. Reads the frame only.
#[must_use]
pub fn render_inputs(bundle: &FrameBundle) -> RenderInputs {
    let f = &bundle.frame;
    RenderInputs {
        sim_tick: f.sim_tick,
        sun_elev_centi_deg: f.sun_elev_centi_deg,
        sun_azim_centi_deg: f.sun_azim_centi_deg,
        coverage: f.weather.coverage,
        cloud_type: f.weather.cloud_type,
        precipitation: f.weather.precip,
        fog: f.media.fog,
        cloud_shadow: f.media.cloud_shadow,
        exposure_bias_q8: f.media.exposure_bias_q8,
        region_count: bundle.region_count,
        flash_count: bundle.flash_count,
    }
}

/// What an audio engine is allowed to know about the weather this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AudioInputs {
    /// Rain loop loudness, 0..=255.
    pub rain_level: u8,
    /// Wind loudness in Q8.8 m/s (absolute, both axes considered).
    pub wind_level: i16,
    /// Low-pass muffle amount, 0..=255 (fog + snow).
    pub muffle: u8,
    /// Thunder one-shots this frame.
    pub thunder: u8,
}

/// Build audio inputs from a frame. Reads the frame only.
#[must_use]
pub fn audio_inputs(bundle: &FrameBundle) -> AudioInputs {
    let f = &bundle.frame;
    let wind_abs = {
        let e = f.weather.wind_q8[0].unsigned_abs();
        let n = f.weather.wind_q8[1].unsigned_abs();
        let m = if e > n { e } else { n };
        m as i16
    };
    AudioInputs {
        rain_level: f.weather.precip,
        wind_level: wind_abs,
        muffle: f
            .media
            .fog
            .saturating_add((f.surface.snow_mm.min(255) / 4) as u8),
        thunder: if f.flags & FLAG_FLASH != 0 {
            bundle.flash_count
        } else {
            0
        },
    }
}
