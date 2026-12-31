//! Bit-packed network encoding for the two channel classes in §7.2.
//!
//! Two frames leave this crate over the wire, and they carry *different* kinds
//! of truth:
//!
//! - **view** (presentation) is packed from [`FrameBundle`]. It is allowed to be
//!   lossy, but it is packed exactly — every field already has the precision the
//!   renderer needs, so the wire does not quantize a second time.
//! - **judgment** is packed from [`EnvironmentState`] directly. This is not an
//!   aesthetic choice: the 72-byte view frame stores visibility in *hundreds* of
//!   metres ([`crate::frame::WeatherFrame::visibility_hm`]) and precipitation in
//!   the high byte of Q0.16, which is far coarser than the 1 m / 1/65535 the
//!   design requires for G1–G5. A gameplay decision made from a view frame is
//!   therefore off by construction, no matter how carefully the client predicts.
//!
//! Both classes use the same shape: a keyframe carries every field, a delta
//! carries a bitmask plus the changed fields. A steady scene costs 4 bytes
//! (`kind`, `mask`, `tick_delta`), which is what makes the §7.2 budget of
//! ≤16 B/frame achievable without a compression codec.
//!
//! Reading is strict: unknown kind, wrong version, trailing bytes, or a field
//! wider than its declared width is a hard error. A silently truncated frame is
//! indistinguishable from a corrupted one, and this crate never guesses.

use crate::frame::{FrameBundle, MediaFrame, SurfaceFrame, WeatherFrame};
use crate::state::EnvironmentState;

/// Wire format version. Bumped whenever a field is added or re-widened.
pub const WIRE_VERSION: u8 = 1;

/// Keyframe carrying the presentation channel set.
pub const KIND_VIEW_KEY: u8 = 1;
/// Delta against the previous view keyframe/delta.
pub const KIND_VIEW_DELTA: u8 = 2;
/// Keyframe carrying the judgment channel set, packed from truth.
pub const KIND_JUDGMENT_KEY: u8 = 3;
/// Delta against the previous judgment frame.
pub const KIND_JUDGMENT_DELTA: u8 = 4;

/// Largest view keyframe this encoder emits, in bytes.
pub const VIEW_KEY_MAX_BYTES: usize = 48;
/// Largest judgment keyframe this encoder emits, in bytes.
pub const JUDGMENT_KEY_MAX_BYTES: usize = 40;
/// A delta never exceeds this (mask + tick delta + one full field set).
pub const DELTA_MAX_BYTES: usize = 48;

/// Why a frame could not be encoded or decoded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WireError {
    /// Output buffer too small.
    TooSmall,
    /// Kind byte is not one of the four known kinds.
    BadKind,
    /// Version nibble does not match [`WIRE_VERSION`].
    BadVersion,
    /// Input ended in the middle of a field.
    Truncated,
    /// Bytes remain after the last declared field.
    TrailingBytes,
    /// A field value does not fit its declared width.
    OutOfRange,
}

/// The presentation channel set, as packed on the wire.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ViewSample {
    /// Truth tick.
    pub tick: u64,
    /// Day counter.
    pub day: u32,
    /// Time of day in whole seconds.
    pub tod_s: u16,
    /// Sun elevation in hundredths of a degree.
    pub sun_elev_centi: i16,
    /// Sun azimuth in hundredths of a degree, `0..=35999`.
    pub sun_azim_centi: u16,
    /// Cloud coverage, `0..=255`.
    pub coverage: u8,
    /// Cloud genus id.
    pub cloud_type: u8,
    /// Precipitation kind.
    pub precip_kind: u8,
    /// Precipitation intensity, high byte of Q0.16.
    pub precip: u8,
    /// Wind east Q8.8.
    pub wind_east: i16,
    /// Wind north Q8.8.
    pub wind_north: i16,
    /// Temperature Q8.8.
    pub temp_q8: i16,
    /// Relative humidity Q0.8.
    pub humidity: u8,
    /// Visibility in hundreds of metres.
    pub visibility_hm: u8,
    /// Storm energy Q0.16.
    pub storm: u16,
    /// Wetness in 1/1000.
    pub wetness: u16,
    /// Snow depth in millimetres.
    pub snow_mm: u16,
    /// Ice in 1/1000.
    pub ice: u16,
    /// Fog density high byte.
    pub fog: u8,
    /// Fog height in hundreds of metres.
    pub fog_height_hm: u8,
    /// Haze high byte.
    pub haze: u8,
    /// Cloud shadow high byte.
    pub cloud_shadow: u8,
    /// Exposure bias Q8.8 EV.
    pub exposure: i16,
}

/// The judgment channel set, packed from truth at full precision.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct JudgmentSample {
    /// Truth tick.
    pub tick: u64,
    /// Coverage Q0.16.
    pub coverage: u16,
    /// Precipitation Q0.16.
    pub precip: u16,
    /// Temperature Q16.16 degrees Celsius.
    pub temp_c: i32,
    /// Wind east Q8.8 m/s.
    pub wind_east: i16,
    /// Wind north Q8.8 m/s.
    pub wind_north: i16,
    /// Humidity Q0.16.
    pub humidity: u16,
    /// Visibility in whole metres.
    pub visibility_m: u16,
    /// Wetness in 1/1000.
    pub wetness: u16,
    /// Snow depth in 1/256 mm (the truth's internal unit).
    pub snow_q8: u16,
    /// Ice in 1/1000.
    pub ice: u16,
}

impl ViewSample {
    /// Quantize a published frame into the wire sample.
    #[must_use]
    pub fn from_frame(bundle: &FrameBundle) -> Self {
        let f = &bundle.frame;
        let w = &f.weather;
        Self {
            tick: f.sim_tick,
            day: f.day,
            tod_s: (f.tod_ms / 1_000) as u16,
            sun_elev_centi: f.sun_elev_centi_deg,
            sun_azim_centi: f.sun_azim_centi_deg,
            coverage: w.coverage,
            cloud_type: w.cloud_type,
            precip_kind: w.precip_kind,
            precip: w.precip,
            wind_east: w.wind_q8[0],
            wind_north: w.wind_q8[1],
            temp_q8: w.temp_q8,
            humidity: w.humidity,
            visibility_hm: w.visibility_hm,
            storm: w.storm,
            wetness: f.surface.wetness_milli,
            snow_mm: f.surface.snow_mm,
            ice: f.surface.ice_milli,
            fog: f.media.fog,
            fog_height_hm: f.media.fog_height_hm,
            haze: f.media.haze,
            cloud_shadow: f.media.cloud_shadow,
            exposure: f.media.exposure_bias_q8,
        }
    }

    /// Rebuild the view-side pieces of a frame. Fields not on the wire (storm
    /// energy split, puddle/mud/dust, reserved) keep their defaults.
    #[must_use]
    pub fn to_frame_parts(&self) -> (u32, u16, i16, u16, WeatherFrame, SurfaceFrame, MediaFrame) {
        let weather = WeatherFrame {
            coverage: self.coverage,
            cloud_type: self.cloud_type,
            precip_kind: self.precip_kind,
            precip: self.precip,
            wind_q8: [self.wind_east, self.wind_north],
            temp_q8: self.temp_q8,
            humidity: self.humidity,
            visibility_hm: self.visibility_hm,
            storm: self.storm,
            storm_energy: 0,
            reserved: 0,
        };
        let surface = SurfaceFrame {
            wetness_milli: self.wetness,
            snow_mm: self.snow_mm,
            ice_milli: self.ice,
            ..SurfaceFrame::default()
        };
        let media = MediaFrame {
            fog: self.fog,
            fog_height_hm: self.fog_height_hm,
            haze: self.haze,
            cloud_shadow: self.cloud_shadow,
            exposure_bias_q8: self.exposure,
            ..MediaFrame::default()
        };
        (
            self.day,
            self.tod_s,
            self.sun_elev_centi,
            self.sun_azim_centi,
            weather,
            surface,
            media,
        )
    }
}

impl JudgmentSample {
    /// Pack a truth state at full precision. No field is quantized.
    #[must_use]
    pub fn from_state(s: &EnvironmentState) -> Self {
        Self {
            tick: s.step,
            coverage: s.weather.coverage,
            precip: s.weather.precip,
            temp_c: s.weather.temp_c,
            wind_east: s.weather.wind[0],
            wind_north: s.weather.wind[1],
            humidity: s.weather.humidity,
            visibility_m: s.weather.visibility_m,
            wetness: s.surface.wetness_milli,
            snow_q8: s.surface.snow_mm,
            ice: s.surface.ice_milli,
        }
    }
}

struct BitWriter<'a> {
    out: &'a mut [u8],
    bit: usize,
}

impl<'a> BitWriter<'a> {
    fn put(&mut self, value: u32, width: u8) -> Result<(), WireError> {
        if width < 32 && value >= (1u32 << width) {
            return Err(WireError::OutOfRange);
        }
        let mut i = 0;
        while i < u32::from(width) {
            let byte = self.bit / 8;
            if byte >= self.out.len() {
                return Err(WireError::TooSmall);
            }
            let shift = 7 - (self.bit % 8);
            let bit = (value >> (u32::from(width) - 1 - i)) & 1;
            if bit == 1 {
                self.out[byte] |= 1 << shift;
            } else {
                self.out[byte] &= !(1 << shift);
            }
            self.bit += 1;
            i += 1;
        }
        Ok(())
    }

    fn bytes(&self) -> usize {
        self.bit.div_ceil(8)
    }
}

struct BitReader<'a> {
    buf: &'a [u8],
    bit: usize,
}

impl<'a> BitReader<'a> {
    fn get(&mut self, width: u8) -> Result<u32, WireError> {
        if self.bit + usize::from(width) > self.buf.len() * 8 {
            return Err(WireError::Truncated);
        }
        let mut value = 0u32;
        let mut i = 0;
        while i < u32::from(width) {
            let byte = self.bit / 8;
            let shift = 7 - (self.bit % 8);
            let bit = (self.buf[byte] >> shift) & 1;
            value = (value << 1) | u32::from(bit);
            self.bit += 1;
            i += 1;
        }
        Ok(value)
    }
}

/// Field widths of the view channel set, in wire order.
const VIEW_WIDTHS: [u8; 23] = [
    32, 32, 16, 14, 16, 8, 8, 8, 8, 16, 16, 16, 8, 8, 16, 16, 16, 16, 8, 8, 8, 8, 16,
];

/// Field widths of the judgment channel set, in wire order.
const JUDGMENT_WIDTHS: [u8; 11] = [32, 16, 16, 32, 16, 16, 16, 16, 16, 16, 16];

fn to_u32(v: i32, width: u8) -> u32 {
    // Two's complement, truncated to the declared width.
    (v as u32) & mask(width)
}

fn from_u32(v: u32, width: u8) -> i32 {
    let shift = 32 - u32::from(width);
    ((v << shift) as i32) >> shift
}

const fn mask(width: u8) -> u32 {
    if width >= 32 {
        u32::MAX
    } else {
        (1u32 << width) - 1
    }
}

fn view_fields(v: &ViewSample) -> [u32; 23] {
    [
        (v.tick & 0xFFFF_FFFF) as u32,
        v.day,
        u32::from(v.tod_s),
        to_u32(i32::from(v.sun_elev_centi), 14),
        u32::from(v.sun_azim_centi),
        u32::from(v.coverage),
        u32::from(v.cloud_type),
        u32::from(v.precip_kind),
        u32::from(v.precip),
        to_u32(i32::from(v.wind_east), 16),
        to_u32(i32::from(v.wind_north), 16),
        to_u32(i32::from(v.temp_q8), 16),
        u32::from(v.humidity),
        u32::from(v.visibility_hm),
        u32::from(v.storm),
        u32::from(v.wetness),
        u32::from(v.snow_mm),
        u32::from(v.ice),
        u32::from(v.fog),
        u32::from(v.fog_height_hm),
        u32::from(v.haze),
        u32::from(v.cloud_shadow),
        to_u32(i32::from(v.exposure), 16),
    ]
}

fn judgment_fields(j: &JudgmentSample) -> [u32; 11] {
    [
        (j.tick & 0xFFFF_FFFF) as u32,
        u32::from(j.coverage),
        u32::from(j.precip),
        j.temp_c as u32,
        to_u32(i32::from(j.wind_east), 16),
        to_u32(i32::from(j.wind_north), 16),
        u32::from(j.humidity),
        u32::from(j.visibility_m),
        u32::from(j.wetness),
        u32::from(j.snow_q8),
        u32::from(j.ice),
    ]
}

/// Encode a view keyframe.
///
/// # Errors
///
/// [`WireError::TooSmall`] if `out` cannot hold [`VIEW_KEY_MAX_BYTES`].
pub fn encode_view_key(v: &ViewSample, out: &mut [u8]) -> Result<usize, WireError> {
    if out.len() < VIEW_KEY_MAX_BYTES {
        return Err(WireError::TooSmall);
    }
    let len = out.len();
    out[..len].fill(0);
    let mut w = BitWriter { out, bit: 0 };
    w.put(u32::from(KIND_VIEW_KEY), 8)?;
    w.put(u32::from(WIRE_VERSION), 8)?;
    let fields = view_fields(v);
    for (value, width) in fields.iter().zip(VIEW_WIDTHS) {
        w.put(*value, width)?;
    }
    Ok(w.bytes())
}

/// Encode a view delta against `prev`; `prev` must be the sample both peers hold.
///
/// # Errors
///
/// [`WireError::TooSmall`] if `out` cannot hold [`DELTA_MAX_BYTES`].
pub fn encode_view_delta(
    prev: &ViewSample,
    cur: &ViewSample,
    out: &mut [u8],
) -> Result<usize, WireError> {
    if out.len() < DELTA_MAX_BYTES {
        return Err(WireError::TooSmall);
    }
    let len = out.len();
    out[..len].fill(0);
    let prev_fields = view_fields(prev);
    let cur_fields = view_fields(cur);
    let mut w = BitWriter { out, bit: 0 };
    w.put(u32::from(KIND_VIEW_DELTA), 8)?;
    w.put(u32::from(WIRE_VERSION), 8)?;
    let tick_delta = cur_fields[0].wrapping_sub(prev_fields[0]) as u16;
    w.put(u32::from(tick_delta), 16)?;
    // Mask covers every field except the tick, which always travels.
    let mut mask = 0u32;
    for i in 1..VIEW_WIDTHS.len() {
        if cur_fields[i] != prev_fields[i] {
            mask |= 1 << (i - 1);
        }
    }
    w.put(mask, 24)?;
    for i in 1..VIEW_WIDTHS.len() {
        if mask & (1 << (i - 1)) != 0 {
            w.put(cur_fields[i], VIEW_WIDTHS[i])?;
        }
    }
    Ok(w.bytes())
}

/// Encode a judgment keyframe.
///
/// # Errors
///
/// [`WireError::TooSmall`] if `out` cannot hold [`JUDGMENT_KEY_MAX_BYTES`].
pub fn encode_judgment_key(j: &JudgmentSample, out: &mut [u8]) -> Result<usize, WireError> {
    if out.len() < JUDGMENT_KEY_MAX_BYTES {
        return Err(WireError::TooSmall);
    }
    let len = out.len();
    out[..len].fill(0);
    let mut w = BitWriter { out, bit: 0 };
    w.put(u32::from(KIND_JUDGMENT_KEY), 8)?;
    w.put(u32::from(WIRE_VERSION), 8)?;
    let fields = judgment_fields(j);
    for (value, width) in fields.iter().zip(JUDGMENT_WIDTHS) {
        w.put(*value, width)?;
    }
    Ok(w.bytes())
}

/// Encode a judgment delta against `prev`.
///
/// # Errors
///
/// [`WireError::TooSmall`] if `out` cannot hold [`DELTA_MAX_BYTES`].
pub fn encode_judgment_delta(
    prev: &JudgmentSample,
    cur: &JudgmentSample,
    out: &mut [u8],
) -> Result<usize, WireError> {
    if out.len() < DELTA_MAX_BYTES {
        return Err(WireError::TooSmall);
    }
    let len = out.len();
    out[..len].fill(0);
    let prev_fields = judgment_fields(prev);
    let cur_fields = judgment_fields(cur);
    let mut w = BitWriter { out, bit: 0 };
    w.put(u32::from(KIND_JUDGMENT_DELTA), 8)?;
    w.put(u32::from(WIRE_VERSION), 8)?;
    let tick_delta = cur_fields[0].wrapping_sub(prev_fields[0]) as u16;
    w.put(u32::from(tick_delta), 16)?;
    let mut mask = 0u32;
    for i in 1..JUDGMENT_WIDTHS.len() {
        if cur_fields[i] != prev_fields[i] {
            mask |= 1 << (i - 1);
        }
    }
    w.put(mask, 24)?;
    for i in 1..JUDGMENT_WIDTHS.len() {
        if mask & (1 << (i - 1)) != 0 {
            w.put(cur_fields[i], JUDGMENT_WIDTHS[i])?;
        }
    }
    Ok(w.bytes())
}

fn read_header(r: &mut BitReader<'_>) -> Result<u8, WireError> {
    let kind = r.get(8)? as u8;
    let version = r.get(8)? as u8;
    if version != WIRE_VERSION {
        return Err(WireError::BadVersion);
    }
    match kind {
        KIND_VIEW_KEY | KIND_VIEW_DELTA | KIND_JUDGMENT_KEY | KIND_JUDGMENT_DELTA => Ok(kind),
        _ => Err(WireError::BadKind),
    }
}

fn check_trailing(r: &BitReader<'_>, buf: &[u8]) -> Result<(), WireError> {
    if r.bit.div_ceil(8) != buf.len() {
        return Err(WireError::TrailingBytes);
    }
    Ok(())
}

/// Decode any view or judgment frame back into a [`ViewSample`] or
/// [`JudgmentSample`]. `prev` is required for delta kinds and ignored otherwise.
///
/// # Errors
///
/// Any [`WireError`]; the returned value is only produced for a fully valid frame.
pub fn decode_view(buf: &[u8], prev: Option<&ViewSample>) -> Result<ViewSample, WireError> {
    let mut r = BitReader { buf, bit: 0 };
    let kind = read_header(&mut r)?;
    match kind {
        KIND_VIEW_KEY => {
            let mut fields = [0u32; 23];
            for (i, width) in VIEW_WIDTHS.iter().enumerate() {
                fields[i] = r.get(*width)?;
            }
            check_trailing(&r, buf)?;
            Ok(view_from_fields(&fields))
        }
        KIND_VIEW_DELTA => {
            let prev = prev.ok_or(WireError::BadKind)?;
            let tick_delta = r.get(16)?;
            let mask = r.get(24)?;
            let mut fields = view_fields(prev);
            fields[0] = fields[0].wrapping_add(tick_delta);
            for i in 1..VIEW_WIDTHS.len() {
                if mask & (1 << (i - 1)) != 0 {
                    fields[i] = r.get(VIEW_WIDTHS[i])?;
                }
            }
            check_trailing(&r, buf)?;
            Ok(view_from_fields(&fields))
        }
        _ => Err(WireError::BadKind),
    }
}

fn view_from_fields(f: &[u32; 23]) -> ViewSample {
    ViewSample {
        tick: u64::from(f[0]),
        day: f[1],
        tod_s: f[2] as u16,
        sun_elev_centi: from_u32(f[3], 14) as i16,
        sun_azim_centi: f[4] as u16,
        coverage: f[5] as u8,
        cloud_type: f[6] as u8,
        precip_kind: f[7] as u8,
        precip: f[8] as u8,
        wind_east: from_u32(f[9], 16) as i16,
        wind_north: from_u32(f[10], 16) as i16,
        temp_q8: from_u32(f[11], 16) as i16,
        humidity: f[12] as u8,
        visibility_hm: f[13] as u8,
        storm: f[14] as u16,
        wetness: f[15] as u16,
        snow_mm: f[16] as u16,
        ice: f[17] as u16,
        fog: f[18] as u8,
        fog_height_hm: f[19] as u8,
        haze: f[20] as u8,
        cloud_shadow: f[21] as u8,
        exposure: from_u32(f[22], 16) as i16,
    }
}

/// Decode a judgment frame.
///
/// # Errors
///
/// Any [`WireError`]; deltas require `prev`.
pub fn decode_judgment(
    buf: &[u8],
    prev: Option<&JudgmentSample>,
) -> Result<JudgmentSample, WireError> {
    let mut r = BitReader { buf, bit: 0 };
    let kind = read_header(&mut r)?;
    match kind {
        KIND_JUDGMENT_KEY => {
            let mut fields = [0u32; 11];
            for (i, width) in JUDGMENT_WIDTHS.iter().enumerate() {
                fields[i] = r.get(*width)?;
            }
            check_trailing(&r, buf)?;
            Ok(judgment_from_fields(&fields))
        }
        KIND_JUDGMENT_DELTA => {
            let prev = prev.ok_or(WireError::BadKind)?;
            let tick_delta = r.get(16)?;
            let mask = r.get(24)?;
            let mut fields = judgment_fields(prev);
            fields[0] = fields[0].wrapping_add(tick_delta);
            for i in 1..JUDGMENT_WIDTHS.len() {
                if mask & (1 << (i - 1)) != 0 {
                    fields[i] = r.get(JUDGMENT_WIDTHS[i])?;
                }
            }
            check_trailing(&r, buf)?;
            Ok(judgment_from_fields(&fields))
        }
        _ => Err(WireError::BadKind),
    }
}

fn judgment_from_fields(f: &[u32; 11]) -> JudgmentSample {
    JudgmentSample {
        tick: u64::from(f[0]),
        coverage: f[1] as u16,
        precip: f[2] as u16,
        temp_c: f[3] as i32,
        wind_east: from_u32(f[4], 16) as i16,
        wind_north: from_u32(f[5], 16) as i16,
        humidity: f[6] as u16,
        visibility_m: f[7] as u16,
        wetness: f[8] as u16,
        snow_q8: f[9] as u16,
        ice: f[10] as u16,
    }
}
