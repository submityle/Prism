//! Digest of the truth, used by replay, divergence detection and the frame
//! parity assertions.
//!
//! FNV-1a on little-endian field encodings. It is not cryptographic: it only has
//! to make an accidental divergence loud, and it must be identical on every
//! platform, which rules out anything using pointers, padding or locale.

use crate::frame::{EnvironmentFrame, FrameBundle, FLASH_MAX_PER_TICK, MAX_FRAME_BYTES};
use crate::state::{EnvironmentState, CHANNEL_MAX, REGION_MAX};

/// FNV-1a 64-bit offset basis.
pub const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64-bit prime.
pub const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Domain separator, so a state digest can never equal a frame digest by
/// accident.
const DOMAIN_STATE: u8 = b'S';
/// Domain separator for encoded frames.
const DOMAIN_FRAME: u8 = b'F';

/// An incremental FNV-1a hasher.
///
/// Fields are written one at a time in a fixed order; there is no `Default` and
/// no padding is ever hashed, so the value is a pure function of the fields.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Digest64 {
    value: u64,
}

impl Default for Digest64 {
    fn default() -> Self {
        Self::new()
    }
}

impl Digest64 {
    /// A fresh hasher.
    #[must_use]
    pub const fn new() -> Self {
        Self { value: FNV_OFFSET }
    }

    /// Hash one byte.
    pub const fn write_u8(&mut self, byte: u8) {
        self.value ^= byte as u64;
        self.value = self.value.wrapping_mul(FNV_PRIME);
    }

    /// Hash two bytes, little-endian.
    pub const fn write_u16(&mut self, v: u16) {
        self.write_u8(v as u8);
        self.write_u8((v >> 8) as u8);
    }

    /// Hash four bytes, little-endian.
    pub const fn write_u32(&mut self, v: u32) {
        self.write_u16(v as u16);
        self.write_u16((v >> 16) as u16);
    }

    /// Hash eight bytes, little-endian.
    pub const fn write_u64(&mut self, v: u64) {
        self.write_u32(v as u32);
        self.write_u32((v >> 32) as u32);
    }

    /// Hash an `i16` by its two's-complement bit pattern.
    pub const fn write_i16(&mut self, v: i16) {
        self.write_u16(v as u16);
    }

    /// Hash an `i32` by its two's-complement bit pattern.
    pub const fn write_i32(&mut self, v: i32) {
        self.write_u32(v as u32);
    }

    /// Hash a byte slice.
    pub const fn write_bytes(&mut self, bytes: &[u8]) {
        let mut i = 0;
        while i < bytes.len() {
            self.write_u8(bytes[i]);
            i += 1;
        }
    }

    /// The digest so far.
    #[must_use]
    pub const fn finish(&self) -> u64 {
        self.value
    }
}

/// FNV-1a over a byte slice.
#[must_use]
pub const fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hasher = Digest64::new();
    hasher.write_bytes(bytes);
    hasher.finish()
}

/// Digest every authoritative field, in declaration order.
///
/// Claims and the command counter are included on purpose: a state that differs
/// only in who owns a channel is a different state for replay purposes, and that
/// is exactly the bug the old design shipped.
#[must_use]
pub const fn state_digest(state: &EnvironmentState) -> u64 {
    let mut h = Digest64::new();
    h.write_u8(DOMAIN_STATE);
    h.write_u8(2); // digest revision: 2 adds the resolved blend target
    h.write_u32(state.seed);
    h.write_u64(state.step);
    h.write_u32(state.cmd_seq);
    h.write_u32(state.clock.day);
    h.write_u32(state.clock.tod_ms);
    h.write_u16(state.clock.scale_q8);
    h.write_u8(if state.clock.paused { 1 } else { 0 });
    h.write_u16(state.weather.system_id);
    h.write_u16(state.weather.phase);
    h.write_u16(state.weather.coverage);
    h.write_u16(state.weather.cloud_type);
    h.write_u8(state.weather.precip_kind);
    h.write_u16(state.weather.precip);
    h.write_i16(state.weather.wind[0]);
    h.write_i16(state.weather.wind[1]);
    h.write_i32(state.weather.temp_c);
    h.write_u16(state.weather.humidity);
    h.write_u16(state.weather.visibility_m);
    h.write_u16(state.weather.storm);
    h.write_u16(state.transition.from);
    h.write_u16(state.transition.to);
    h.write_u16(state.transition.target.id);
    h.write_u16(state.transition.target.coverage);
    h.write_u16(state.transition.target.precip);
    h.write_u16(state.transition.target.cloud_type);
    h.write_i16(state.transition.target.wind[0]);
    h.write_i16(state.transition.target.wind[1]);
    h.write_i32(state.transition.target.temp_c_q16);
    h.write_u16(state.transition.target.humidity);
    h.write_u16(state.transition.target.storm);
    h.write_u32(state.transition.elapsed_ms);
    h.write_u32(state.transition.duration_ms);
    h.write_u8(state.transition.easing);
    h.write_u16(state.surface.wetness_milli);
    h.write_u16(state.surface.snow_mm);
    h.write_u16(state.surface.ice_milli);
    h.write_u16(state.surface.puddle_milli);
    h.write_u16(state.surface.mud_milli);
    h.write_u16(state.surface.dust_milli);
    h.write_u8(state.surface.wetness_carry);
    h.write_u8(state.surface.snow_carry);
    h.write_u8(state.surface.ice_carry);
    h.write_u16(state.media.fog);
    h.write_u16(state.media.fog_height_hm);
    h.write_u16(state.media.haze);
    h.write_u16(state.media.cloud_shadow);
    h.write_i16(state.media.exposure_bias_q8);
    let mut i = 0;
    while i < REGION_MAX {
        let region = &state.regions[i];
        h.write_u16(region.center_cell[0]);
        h.write_u16(region.center_cell[1]);
        h.write_u16(region.radius_m);
        h.write_u16(region.coverage);
        h.write_u16(region.precip);
        h.write_u16(region.weight);
        i += 1;
    }
    let mut c = 0;
    while c < CHANNEL_MAX {
        let claim = &state.claims[c];
        h.write_u8(if claim.active { 1 } else { 0 });
        h.write_u8(claim.priority);
        h.write_u8(claim.source);
        h.write_u32(claim.expires_tick);
        h.write_u32(claim.seq);
        c += 1;
    }
    h.finish()
}

/// Digest an encoded frame bundle: the bytes on the wire, plus block lengths.
///
/// Hashing the *encoded* form catches codec drift (a field written at the wrong
/// offset) that hashing the struct would hide.
#[must_use]
pub fn bundle_digest(bundle: &FrameBundle) -> u64 {
    let mut buf = [0u8; MAX_FRAME_BYTES];
    let Ok(len) = bundle.encode_into(&mut buf) else {
        return 0;
    };
    let mut h = Digest64::new();
    h.write_u8(DOMAIN_FRAME);
    h.write_bytes(&buf[..len]);
    h.write_u8(bundle.region_count);
    h.write_u8(bundle.flash_count);
    h.finish()
}

/// Digest the fixed frame body only (used by parity tests that ignore blocks).
#[must_use]
pub fn frame_body_digest(frame: &EnvironmentFrame) -> u64 {
    let mut buf = [0u8; crate::frame::FRAME_BODY_BYTES];
    let Ok(len) = frame.encode_into(&mut buf) else {
        return 0;
    };
    let mut h = Digest64::new();
    h.write_u8(DOMAIN_FRAME);
    h.write_bytes(&buf[..len]);
    h.finish()
}

const _: () = assert!(FLASH_MAX_PER_TICK == 2);
