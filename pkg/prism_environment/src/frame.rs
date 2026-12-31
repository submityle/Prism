//! The wire frame: 72 bytes of body plus length-prefixed optional blocks.
//!
//! Nothing in this module reads the state directly; a view is handed a decoded
//! [`FrameBundle`] and has no way to obtain a `&EnvironmentState`. The decoder
//! fails closed on every ambiguity (short buffer, bad magic, unknown version,
//! lying block length, trailing bytes), because a partially-understood frame is
//! worse than no frame: the view would render a plausible lie.

use crate::state::{EnvironmentState, DAY_MS, REGION_MAX};

/// Frame magic, read as `u32` by tools that inspect captures.
pub const FRAME_MAGIC: [u8; 4] = *b"ENVF";

/// Wire version. Bumped only for body layout changes; new blocks are additive.
pub const FRAME_VERSION: u8 = 1;

/// `flags` bit: a region block follows the body.
pub const FLAG_REGIONS: u8 = 1 << 0;

/// `flags` bit: a lightning block follows the body.
pub const FLAG_FLASH: u8 = 1 << 1;

/// Maximum lightning events published per tick.
pub const FLASH_MAX_PER_TICK: usize = 2;

/// Body size in bytes.
pub const FRAME_BODY_BYTES: usize = 72;

/// Region block size: `u16` length + `REGION_MAX * 12`.
pub const REGION_BLOCK_BYTES: usize = 2 + REGION_MAX * 16;

/// Lightning block size: `u16` length + `FLASH_MAX_PER_TICK * 12`.
pub const FLASH_BLOCK_BYTES: usize = 2 + FLASH_MAX_PER_TICK * 12;

/// Largest frame the encoder can emit.
pub const FRAME_MAX_BYTES: usize = FRAME_BODY_BYTES + REGION_BLOCK_BYTES + FLASH_BLOCK_BYTES;

/// Hard receive limit; a larger buffer is rejected before parsing.
pub const MAX_FRAME_BYTES: usize = 256;

/// A decode or encode failure. Every variant is a caller bug or a corrupt peer,
/// never a condition that should be papered over.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DecodeError {
    /// The output buffer is too small for the frame.
    BufferTooSmall,
    /// The input ended before the declared bytes were read.
    Truncated,
    /// The magic was not `ENVF`.
    BadMagic,
    /// The peer spoke a version this build does not implement.
    UnsupportedVersion,
    /// A block's declared length is impossible for its kind.
    BadBlockLength,
    /// More regions than `REGION_MAX` were declared.
    TooManyRegions,
    /// More lightning events than `FLASH_MAX_PER_TICK` were declared.
    TooManyFlashes,
    /// Bytes remained after every declared block was consumed.
    TrailingBytes,
}

impl core::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = match self {
            Self::BufferTooSmall => "output buffer too small",
            Self::Truncated => "input truncated",
            Self::BadMagic => "bad frame magic",
            Self::UnsupportedVersion => "unsupported frame version",
            Self::BadBlockLength => "impossible block length",
            Self::TooManyRegions => "too many regions",
            Self::TooManyFlashes => "too many lightning events",
            Self::TrailingBytes => "trailing bytes after last block",
        };
        f.write_str(s)
    }
}

impl core::error::Error for DecodeError {}

/// Weather slice of the frame (20 bytes).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(C)]
pub struct WeatherFrame {
    /// Cloud coverage in Q0.16.
    pub coverage: u8,
    /// Cloud genus id.
    pub cloud_type: u8,
    /// Precipitation kind.
    pub precip_kind: u8,
    /// Precipitation intensity in Q0.16, high byte.
    pub precip: u8,
    /// Wind in Q8.8 m/s, `[east, north]`.
    pub wind_q8: [i16; 2],
    /// Temperature in Q8.8 degrees Celsius.
    pub temp_q8: i16,
    /// Relative humidity in Q0.8.
    pub humidity: u8,
    /// Visibility in hundreds of metres.
    pub visibility_hm: u8,
    /// Storm energy in Q0.16.
    pub storm: u16,
    /// Storm energy for VFX in Q0.16.
    pub storm_energy: u16,
    /// Reserved; must stay zero until a version bump.
    pub reserved: u32,
}

/// Surface slice of the frame (12 bytes).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(C)]
pub struct SurfaceFrame {
    /// Wetness in 1/1000.
    pub wetness_milli: u16,
    /// Snow depth in millimetres.
    pub snow_mm: u16,
    /// Ice in 1/1000.
    pub ice_milli: u16,
    /// Standing water in 1/1000.
    pub puddle: u8,
    /// Mud in 1/1000 (high byte).
    pub mud: u8,
    /// Dust in 1/1000 (high byte).
    pub dust: u8,
    /// Bit 0: any standing water, bit 1: any ice.
    pub flags: u8,
    /// Reserved; must stay zero until a version bump.
    pub reserved: u16,
}

/// Media slice of the frame (10 bytes).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(C)]
pub struct MediaFrame {
    /// Fog density in Q0.16, high byte.
    pub fog: u8,
    /// Fog height in hundreds of metres.
    pub fog_height_hm: u8,
    /// Haze in Q0.16, high byte.
    pub haze: u8,
    /// Cloud shadow density in Q0.16, high byte.
    pub cloud_shadow: u8,
    /// Sun transmittance in Q0.8.
    pub sun_transmittance: u8,
    /// Ambient boost in Q0.8.
    pub ambient_boost: u8,
    /// Auto-exposure bias in Q8.8 EV.
    pub exposure_bias_q8: i16,
    /// Reserved; must stay zero until a version bump.
    pub reserved: u16,
}

/// The fixed 72-byte body.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(C)]
pub struct EnvironmentFrame {
    /// Always [`FRAME_MAGIC`].
    pub magic: [u8; 4],
    /// Always [`FRAME_VERSION`] for this build.
    pub version: u8,
    /// [`FLAG_REGIONS`] / [`FLAG_FLASH`] / reserved bits.
    pub flags: u8,
    /// Reserved; written as zero.
    pub reserved: u16,
    /// Fixed-step counter.
    pub sim_tick: u64,
    /// In-game day.
    pub day: u32,
    /// Milliseconds since midnight.
    pub tod_ms: u32,
    /// Sun elevation in centi-degrees (`-9000..=9000`).
    pub sun_elev_centi_deg: i16,
    /// Sun azimuth in centi-degrees (`0..=35999`).
    pub sun_azim_centi_deg: u16,
    /// Weather slice.
    pub weather: WeatherFrame,
    /// Surface slice.
    pub surface: SurfaceFrame,
    /// Media slice.
    pub media: MediaFrame,
    /// Exposure compensation in Q8.8 EV.
    pub exposure_ev_q8: i16,
}

/// One region in the region block (12 bytes).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(C)]
pub struct RegionFrame {
    /// Centre in 8 m cells.
    pub center_cell: [u16; 2],
    /// Influence radius in metres.
    pub radius_m: u16,
    /// Falloff band at the rim, in metres (`0` = quadratic from the centre).
    pub blend_m: u16,
    /// Coverage in Q0.16 (high byte).
    pub coverage: u8,
    /// Precipitation in Q0.16 (high byte).
    pub precip: u8,
    /// Temperature offset in Q8.8 °C.
    pub temp_offset_q8: i8,
    /// Bit 0: suppress precipitation.
    pub flags: u8,
    /// Blend weight in Q0.16.
    pub weight: u16,
    /// Reserved; must stay zero until a version bump.
    pub reserved: u16,
}

/// One lightning event (12 bytes).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(C)]
pub struct FlashFrame {
    /// Offset inside the tick in milliseconds.
    pub t_offset_ms: u16,
    /// Intensity in Q0.16.
    pub intensity_q16: u16,
    /// Strike position, metres east.
    pub strike_x_m: i32,
    /// Strike position, metres north.
    pub strike_z_m: i32,
}

/// Body plus the optional blocks it declares.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FrameBundle {
    /// The fixed body.
    pub frame: EnvironmentFrame,
    /// Region slots; only `region_count` are meaningful.
    pub regions: [RegionFrame; REGION_MAX],
    /// Number of live region slots (`0..=REGION_MAX`).
    pub region_count: u8,
    /// Lightning events; only `flash_count` are meaningful.
    pub flashes: [FlashFrame; FLASH_MAX_PER_TICK],
    /// Number of live lightning events (`0..=FLASH_MAX_PER_TICK`).
    pub flash_count: u8,
}

const _: () = assert!(size_of::<WeatherFrame>() == 20);
const _: () = assert!(size_of::<SurfaceFrame>() == 12);
const _: () = assert!(size_of::<MediaFrame>() == 10);
const _: () = assert!(size_of::<EnvironmentFrame>() == FRAME_BODY_BYTES);
const _: () = assert!(align_of::<EnvironmentFrame>() == 8);
const _: () = assert!(size_of::<RegionFrame>() == 16);
const _: () = assert!(size_of::<FlashFrame>() == 12);
const _: () = assert!(FRAME_MAX_BYTES == 228);
const _: () = assert!(REGION_BLOCK_BYTES == 130);
const _: () = assert!(FLASH_BLOCK_BYTES == 26);

const _: () = assert!(core::mem::offset_of!(EnvironmentFrame, sim_tick) == 8);
const _: () = assert!(core::mem::offset_of!(EnvironmentFrame, day) == 16);
const _: () = assert!(core::mem::offset_of!(EnvironmentFrame, tod_ms) == 20);
const _: () = assert!(core::mem::offset_of!(EnvironmentFrame, weather) == 28);
const _: () = assert!(core::mem::offset_of!(EnvironmentFrame, surface) == 48);
const _: () = assert!(core::mem::offset_of!(EnvironmentFrame, media) == 60);
const _: () = assert!(core::mem::offset_of!(EnvironmentFrame, exposure_ev_q8) == 70);

fn wr_u16(out: &mut [u8], at: usize, v: u16) {
    out[at..at + 2].copy_from_slice(&v.to_le_bytes());
}

fn wr_u32(out: &mut [u8], at: usize, v: u32) {
    out[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

fn wr_u64(out: &mut [u8], at: usize, v: u64) {
    out[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

fn rd_u16(buf: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([buf[at], buf[at + 1]])
}

fn rd_u32(buf: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([buf[at], buf[at + 1], buf[at + 2], buf[at + 3]])
}

fn rd_u64(buf: &[u8], at: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&buf[at..at + 8]);
    u64::from_le_bytes(b)
}

impl EnvironmentFrame {
    /// Build the body for a state, deriving the sun direction from the clock.
    ///
    /// The caller still owns the block flags: [`FrameBundle::from_state`] sets
    /// them, a bare body keeps them clear.
    #[must_use]
    pub fn from_state(state: &EnvironmentState) -> Self {
        let (elev, azim) = crate::sun::sun(state.clock.tod_ms);
        Self {
            magic: FRAME_MAGIC,
            version: FRAME_VERSION,
            flags: 0,
            reserved: 0,
            sim_tick: state.step,
            day: state.clock.day,
            tod_ms: state.clock.tod_ms,
            sun_elev_centi_deg: elev * 10,
            sun_azim_centi_deg: azim * 10,
            weather: WeatherFrame {
                coverage: (state.weather.coverage >> 8) as u8,
                cloud_type: (state.weather.cloud_type >> 8) as u8,
                precip_kind: state.weather.precip_kind,
                precip: (state.weather.precip >> 8) as u8,
                wind_q8: state.weather.wind,
                temp_q8: (state.weather.temp_c >> 8) as i16,
                humidity: (state.weather.humidity >> 8) as u8,
                visibility_hm: (state.weather.visibility_m / 100) as u8,
                storm: state.weather.storm,
                storm_energy: state.weather.storm,
                reserved: 0,
            },
            surface: SurfaceFrame {
                wetness_milli: state.surface.wetness_milli,
                snow_mm: state.surface.snow_depth_mm(),
                ice_milli: state.surface.ice_milli,
                puddle: (state.surface.puddle_milli >> 2) as u8,
                mud: (state.surface.mud_milli >> 2) as u8,
                dust: (state.surface.dust_milli >> 2) as u8,
                flags: u8::from(state.surface.puddle_milli > 0)
                    | (u8::from(state.surface.ice_milli > 0) << 1),
                reserved: 0,
            },
            media: MediaFrame {
                fog: (state.media.fog >> 8) as u8,
                fog_height_hm: state.media.fog_height_hm.min(u16::from(u8::MAX)) as u8,
                haze: (state.media.haze >> 8) as u8,
                cloud_shadow: (state.media.cloud_shadow >> 8) as u8,
                sun_transmittance: 255,
                ambient_boost: 0,
                exposure_bias_q8: state.media.exposure_bias_q8,
                reserved: 0,
            },
            exposure_ev_q8: state.media.exposure_bias_q8,
        }
    }

    /// Encode the body into `out`, returning the bytes written.
    ///
    /// # Errors
    ///
    /// [`DecodeError::BufferTooSmall`] when `out` cannot hold the body.
    pub fn encode_into(&self, out: &mut [u8]) -> Result<usize, DecodeError> {
        if out.len() < FRAME_BODY_BYTES {
            return Err(DecodeError::BufferTooSmall);
        }
        out[0..4].copy_from_slice(&FRAME_MAGIC);
        out[4] = FRAME_VERSION;
        out[5] = self.flags;
        wr_u16(out, 6, 0);
        wr_u64(out, 8, self.sim_tick);
        wr_u32(out, 16, self.day);
        wr_u32(out, 20, self.tod_ms);
        wr_u16(out, 24, self.sun_elev_centi_deg as u16);
        wr_u16(out, 26, self.sun_azim_centi_deg);
        let w = &self.weather;
        out[28] = w.coverage;
        out[29] = w.cloud_type;
        out[30] = w.precip_kind;
        out[31] = w.precip;
        wr_u16(out, 32, w.wind_q8[0] as u16);
        wr_u16(out, 34, w.wind_q8[1] as u16);
        wr_u16(out, 36, w.temp_q8 as u16);
        out[38] = w.humidity;
        out[39] = w.visibility_hm;
        wr_u16(out, 40, w.storm);
        wr_u16(out, 42, w.storm_energy);
        wr_u32(out, 44, w.reserved);
        let s = &self.surface;
        wr_u16(out, 48, s.wetness_milli);
        wr_u16(out, 50, s.snow_mm);
        wr_u16(out, 52, s.ice_milli);
        out[54] = s.puddle;
        out[55] = s.mud;
        out[56] = s.dust;
        out[57] = s.flags;
        wr_u16(out, 58, s.reserved);
        let m = &self.media;
        out[60] = m.fog;
        out[61] = m.fog_height_hm;
        out[62] = m.haze;
        out[63] = m.cloud_shadow;
        out[64] = m.sun_transmittance;
        out[65] = m.ambient_boost;
        wr_u16(out, 66, m.exposure_bias_q8 as u16);
        wr_u16(out, 68, m.reserved);
        wr_u16(out, 70, self.exposure_ev_q8 as u16);
        Ok(FRAME_BODY_BYTES)
    }

    /// Decode a body from `buf`, ignoring any blocks that follow it.
    ///
    /// # Errors
    ///
    /// [`DecodeError::Truncated`], [`DecodeError::BadMagic`] or
    /// [`DecodeError::UnsupportedVersion`].
    pub fn decode_body(buf: &[u8]) -> Result<Self, DecodeError> {
        if buf.len() < FRAME_BODY_BYTES {
            return Err(DecodeError::Truncated);
        }
        if buf[0..4] != FRAME_MAGIC {
            return Err(DecodeError::BadMagic);
        }
        if buf[4] != FRAME_VERSION {
            return Err(DecodeError::UnsupportedVersion);
        }
        let frame = Self {
            magic: FRAME_MAGIC,
            version: FRAME_VERSION,
            flags: buf[5],
            reserved: rd_u16(buf, 6),
            sim_tick: rd_u64(buf, 8),
            day: rd_u32(buf, 16),
            tod_ms: rd_u32(buf, 20),
            sun_elev_centi_deg: rd_u16(buf, 24) as i16,
            sun_azim_centi_deg: rd_u16(buf, 26),
            weather: WeatherFrame {
                coverage: buf[28],
                cloud_type: buf[29],
                precip_kind: buf[30],
                precip: buf[31],
                wind_q8: [rd_u16(buf, 32) as i16, rd_u16(buf, 34) as i16],
                temp_q8: rd_u16(buf, 36) as i16,
                humidity: buf[38],
                visibility_hm: buf[39],
                storm: rd_u16(buf, 40),
                storm_energy: rd_u16(buf, 42),
                reserved: rd_u32(buf, 44),
            },
            surface: SurfaceFrame {
                wetness_milli: rd_u16(buf, 48),
                snow_mm: rd_u16(buf, 50),
                ice_milli: rd_u16(buf, 52),
                puddle: buf[54],
                mud: buf[55],
                dust: buf[56],
                flags: buf[57],
                reserved: rd_u16(buf, 58),
            },
            media: MediaFrame {
                fog: buf[60],
                fog_height_hm: buf[61],
                haze: buf[62],
                cloud_shadow: buf[63],
                sun_transmittance: buf[64],
                ambient_boost: buf[65],
                exposure_bias_q8: rd_u16(buf, 66) as i16,
                reserved: rd_u16(buf, 68),
            },
            exposure_ev_q8: rd_u16(buf, 70) as i16,
        };
        // Reserved bytes must be zero, otherwise a peer can hand us a frame that
        // decodes fine but re-encodes to different bytes: two encodings for one
        // state, which breaks any digest- or signature-based comparison.
        if frame.reserved != 0
            || frame.weather.reserved != 0
            || frame.surface.reserved != 0
            || frame.media.reserved != 0
        {
            return Err(DecodeError::BadBlockLength);
        }
        // `surface.flags` is derived, not free: it must agree with the values it
        // summarises, otherwise a peer can claim "dry" while sending standing
        // water and the view and the gameplay layer disagree about the same frame.
        let expected =
            u8::from(frame.surface.puddle > 0) | (u8::from(frame.surface.ice_milli > 0) << 1);
        if frame.surface.flags != expected {
            return Err(DecodeError::BadBlockLength);
        }
        Ok(frame)
    }
}

impl RegionFrame {
    /// Convert a truth region into its wire form.
    #[must_use]
    pub fn from_state(region: &crate::state::RegionState) -> Self {
        Self {
            center_cell: region.center_cell,
            radius_m: region.radius_m,
            blend_m: region.blend_m,
            coverage: (region.coverage >> 8) as u8,
            precip: (region.precip >> 8) as u8,
            temp_offset_q8: region.temp_offset_q8,
            flags: region.flags,
            weight: region.weight,
            reserved: 0,
        }
    }
}

impl FrameBundle {
    /// Build a bundle, setting the block flags from which slices are non-empty.
    #[must_use]
    pub fn from_state(state: &EnvironmentState, flashes: &[FlashFrame], flash_count: u8) -> Self {
        let mut frame = EnvironmentFrame::from_state(state);
        let mut regions = [RegionFrame::default(); REGION_MAX];
        let mut region_count = 0u8;
        for (slot, region) in state.regions.iter().enumerate() {
            if region.weight == 0 {
                continue;
            }
            regions[slot] = RegionFrame::from_state(region);
            region_count += 1;
        }
        let count = (flash_count as usize).min(FLASH_MAX_PER_TICK) as u8;
        let mut flash_slots = [FlashFrame::default(); FLASH_MAX_PER_TICK];
        flash_slots[..count as usize].copy_from_slice(&flashes[..count as usize]);
        if region_count > 0 {
            frame.flags |= FLAG_REGIONS;
        }
        if count > 0 {
            frame.flags |= FLAG_FLASH;
        }
        Self {
            frame,
            regions,
            region_count,
            flashes: flash_slots,
            flash_count: count,
        }
    }

    /// Encode body plus declared blocks, returning the bytes written.
    ///
    /// # Errors
    ///
    /// [`DecodeError::BufferTooSmall`] when `out` cannot hold every declared block.
    pub fn encode_into(&self, out: &mut [u8]) -> Result<usize, DecodeError> {
        let mut at = self.frame.encode_into(out)?;
        if self.frame.flags & FLAG_REGIONS != 0 {
            if out.len() < at + REGION_BLOCK_BYTES {
                return Err(DecodeError::BufferTooSmall);
            }
            wr_u16(out, at, REGION_BLOCK_BYTES as u16);
            at += 2;
            for region in &self.regions {
                wr_u16(out, at, region.center_cell[0]);
                wr_u16(out, at + 2, region.center_cell[1]);
                wr_u16(out, at + 4, region.radius_m);
                wr_u16(out, at + 6, region.blend_m);
                out[at + 8] = region.coverage;
                out[at + 9] = region.precip;
                out[at + 10] = region.temp_offset_q8 as u8;
                out[at + 11] = region.flags;
                wr_u16(out, at + 12, region.weight);
                wr_u16(out, at + 14, region.reserved);
                at += 16;
            }
        }
        if self.frame.flags & FLAG_FLASH != 0 {
            let live = self.flash_count.clamp(0, FLASH_MAX_PER_TICK as u8) as usize;
            let len = 2 + live * 12;
            if out.len() < at + len {
                return Err(DecodeError::BufferTooSmall);
            }
            wr_u16(out, at, len as u16);
            at += 2;
            for flash in &self.flashes[..live] {
                wr_u16(out, at, flash.t_offset_ms);
                wr_u16(out, at + 2, flash.intensity_q16);
                wr_u32(out, at + 4, flash.strike_x_m as u32);
                wr_u32(out, at + 8, flash.strike_z_m as u32);
                at += 12;
            }
        }
        Ok(at)
    }

    /// Decode a full frame, consuming declared blocks in ascending flag order.
    ///
    /// Unknown flag bits are skipped by their length prefix so a newer peer can
    /// add a block without breaking this build; a block length that does not fit
    /// the remaining buffer, or a length that lies about its kind, is rejected.
    ///
    /// # Errors
    ///
    /// Any [`DecodeError`] variant; see the variants for the exact condition.
    pub fn decode(buf: &[u8]) -> Result<Self, DecodeError> {
        let frame = EnvironmentFrame::decode_body(buf)?;
        let mut regions = [RegionFrame::default(); REGION_MAX];
        let mut region_count = 0u8;
        let mut flashes = [FlashFrame::default(); FLASH_MAX_PER_TICK];
        let mut flash_count = 0u8;
        let mut at = FRAME_BODY_BYTES;
        for bit in 0..8u8 {
            if frame.flags & (1 << bit) == 0 {
                continue;
            }
            if buf.len() < at + 2 {
                return Err(DecodeError::Truncated);
            }
            let len = rd_u16(buf, at) as usize;
            if len < 2 || len > buf.len() - at {
                return Err(DecodeError::Truncated);
            }
            let payload = &buf[at + 2..at + len];
            match bit {
                0 => {
                    if len != REGION_BLOCK_BYTES {
                        return Err(DecodeError::BadBlockLength);
                    }
                    for (slot, slot_out) in regions.iter_mut().enumerate() {
                        let p = slot * 16;
                        *slot_out = RegionFrame {
                            center_cell: [u16::from_le_bytes([payload[p], payload[p + 1]]), {
                                u16::from_le_bytes([payload[p + 2], payload[p + 3]])
                            }],
                            radius_m: u16::from_le_bytes([payload[p + 4], payload[p + 5]]),
                            blend_m: u16::from_le_bytes([payload[p + 6], payload[p + 7]]),
                            coverage: payload[p + 8],
                            precip: payload[p + 9],
                            temp_offset_q8: payload[p + 10] as i8,
                            flags: payload[p + 11],
                            weight: u16::from_le_bytes([payload[p + 12], payload[p + 13]]),
                            reserved: u16::from_le_bytes([payload[p + 14], payload[p + 15]]),
                        };
                        if slot_out.weight != 0 {
                            region_count += 1;
                        }
                    }
                }
                1 => {
                    if !(len - 2).is_multiple_of(12) || (len - 2) / 12 > FLASH_MAX_PER_TICK {
                        return Err(DecodeError::BadBlockLength);
                    }
                    let live = (len - 2) / 12;
                    for (slot, slot_out) in flashes.iter_mut().enumerate().take(live) {
                        let p = slot * 12;
                        *slot_out = FlashFrame {
                            t_offset_ms: u16::from_le_bytes([payload[p], payload[p + 1]]),
                            intensity_q16: u16::from_le_bytes([payload[p + 2], payload[p + 3]]),
                            strike_x_m: u32::from_le_bytes([
                                payload[p + 4],
                                payload[p + 5],
                                payload[p + 6],
                                payload[p + 7],
                            ]) as i32,
                            strike_z_m: u32::from_le_bytes([
                                payload[p + 8],
                                payload[p + 9],
                                payload[p + 10],
                                payload[p + 11],
                            ]) as i32,
                        };
                    }
                    flash_count = live as u8;
                }
                _ => {}
            }
            at += len;
        }
        // Canonical form: a declared block must carry at least one entry. A peer
        // may otherwise send `flags=REGIONS` with all-zero weights (or a
        // zero-length flash block) and decode into the same state as `flags=0`,
        // which would make two distinct byte strings share one state digest —
        // i.e. the same state would have two valid encodings.
        if frame.flags & FLAG_REGIONS != 0 && region_count == 0 {
            return Err(DecodeError::BadBlockLength);
        }
        if frame.flags & FLAG_FLASH != 0 && flash_count == 0 {
            return Err(DecodeError::BadBlockLength);
        }
        if at != buf.len() {
            return Err(DecodeError::TrailingBytes);
        }
        Ok(Self {
            frame,
            regions,
            region_count,
            flashes,
            flash_count,
        })
    }
}

/// Validate that a frame's time fields stay inside one day.
///
/// # Errors
///
/// [`DecodeError::BadBlockLength`] is reused here as "field out of range" so the
/// error surface stays small; callers treat it as a corrupt peer either way.
pub fn validate_time(frame: &EnvironmentFrame) -> Result<(), DecodeError> {
    if frame.tod_ms >= DAY_MS {
        return Err(DecodeError::BadBlockLength);
    }
    if frame.weather.precip_kind > 4 {
        return Err(DecodeError::BadBlockLength);
    }
    Ok(())
}
