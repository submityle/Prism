//! Archivable snapshot of the truth, and the rules for reading one back.
//!
//! The in-memory state is `#[repr(C)]` so the ABI is checkable, but a save file
//! must **not** be the raw struct: padding bytes, endianness, and field order
//! would then be part of the on-disk format, and any compiler change becomes a
//! save-file break. This module writes an explicit field sequence instead, with
//! a magic, an explicit version, and a CRC-32 over the body.
//!
//! Read policy mirrors `pkg/prism_world_persist`: the version axis is split into
//! *current*, *readable* (older, but only after an explicit migration step), and
//! *unreadable*. A blob from a newer build is refused **before** its payload is
//! interpreted, so a downgraded build can never rewrite an archive it cannot
//! represent. Truncation, a bad checksum, or a trailing byte is a hard error,
//! never a best-effort parse: a half-read truth is indistinguishable from a
//! cheat.
//!
//! Sizes: the body is fixed (no length prefixes, no optional blocks), so a
//! snapshot is one predictable allocation and a corruption is one predictable
//! failure. Adding a field means bumping [`SNAPSHOT_VERSION`] and writing the
//! adjacent migration step — the same rule as every other persisted family.

use crate::profile::Profile;
use crate::state::{Claim, ClaimSource, Clock, EnvironmentState, Media, RegionState};
use crate::state::{SurfaceState, Transition, Weather, CHANNEL_MAX, DAY_MS, REGION_MAX};

/// Magic bytes at the front of every environment snapshot.
pub const SNAPSHOT_MAGIC: [u8; 4] = *b"ENVS";

/// Format version this build writes.
///
/// v2 added the resolved blend target to the transition block (ADR-016). v1
/// blobs are still readable; see [`EnvironmentState::snapshot_from`].
pub const SNAPSHOT_VERSION: u8 = 2;

/// Oldest version this build can read (after migration).
pub const SNAPSHOT_MIN_READABLE: u8 = 1;

/// Body length of a v1 snapshot: everything before the blend target was stored.
const BODY_V1: usize = 311;

/// Encoded size of a v1 snapshot, including its checksum.
pub const SNAPSHOT_V1_BYTES: usize = BODY_V1 + 4;

/// Encoded size of a snapshot, in bytes, for the current version.
///
/// header 21 + clock 11 + weather 25 + transition 33 + surface 15 + media 10
/// + regions 128 + claims 88 + checksum 4.
pub const SNAPSHOT_BYTES: usize =
    4 + 1 + 8 + 4 + 4 + 11 + 25 + 33 + 15 + 10 + (16 * REGION_MAX) + (11 * CHANNEL_MAX) + 4;

/// Why a snapshot could not be read or written.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SnapshotError {
    /// Output buffer smaller than [`SNAPSHOT_BYTES`].
    BufferTooSmall,
    /// Magic does not match [`SNAPSHOT_MAGIC`].
    BadMagic,
    /// Version is older than [`SNAPSHOT_MIN_READABLE`]; no migration path.
    TooOld,
    /// Version is newer than [`SNAPSHOT_VERSION`]; this build cannot read it.
    TooNew,
    /// Body length is wrong (truncated, or trailing bytes).
    BadLength,
    /// CRC-32 mismatch.
    BadChecksum,
    /// A field is outside its legal range.
    OutOfRange,
}

/// CRC-32 (IEEE 802.3), bitwise: no table, no dependency, no allocation.
#[must_use]
pub fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= b as u32;
        let mut k = 0;
        while k < 8 {
            let mask = 0u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            k += 1;
        }
    }
    !crc
}

struct Writer<'a> {
    out: &'a mut [u8],
    at: usize,
}

impl<'a> Writer<'a> {
    fn u8(&mut self, v: u8) {
        self.out[self.at] = v;
        self.at += 1;
    }
    fn u16(&mut self, v: u16) {
        let b = v.to_le_bytes();
        self.out[self.at] = b[0];
        self.out[self.at + 1] = b[1];
        self.at += 2;
    }
    fn u32(&mut self, v: u32) {
        let b = v.to_le_bytes();
        self.out[self.at..self.at + 4].copy_from_slice(&b);
        self.at += 4;
    }
    fn u64(&mut self, v: u64) {
        let b = v.to_le_bytes();
        self.out[self.at..self.at + 8].copy_from_slice(&b);
        self.at += 8;
    }
    fn i8(&mut self, v: i8) {
        self.u8(v as u8);
    }
    fn i16(&mut self, v: i16) {
        self.u16(v as u16);
    }
    fn i32(&mut self, v: i32) {
        self.u32(v as u32);
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn u8(&mut self) -> u8 {
        let v = self.buf[self.at];
        self.at += 1;
        v
    }
    fn u16(&mut self) -> u16 {
        let v = u16::from_le_bytes([self.buf[self.at], self.buf[self.at + 1]]);
        self.at += 2;
        v
    }
    fn u32(&mut self) -> u32 {
        let v = u32::from_le_bytes([
            self.buf[self.at],
            self.buf[self.at + 1],
            self.buf[self.at + 2],
            self.buf[self.at + 3],
        ]);
        self.at += 4;
        v
    }
    fn u64(&mut self) -> u64 {
        let mut b = [0u8; 8];
        b.copy_from_slice(&self.buf[self.at..self.at + 8]);
        self.at += 8;
        u64::from_le_bytes(b)
    }
    fn i8(&mut self) -> i8 {
        self.u8() as i8
    }
    fn i16(&mut self) -> i16 {
        self.u16() as i16
    }
    fn i32(&mut self) -> i32 {
        self.u32() as i32
    }
}

impl EnvironmentState {
    /// Encode this state as an archive blob. Returns the bytes written.
    ///
    /// # Errors
    ///
    /// [`SnapshotError::BufferTooSmall`] if `out` cannot hold [`SNAPSHOT_BYTES`].
    pub fn snapshot_into(&self, out: &mut [u8]) -> Result<usize, SnapshotError> {
        if out.len() < SNAPSHOT_BYTES {
            return Err(SnapshotError::BufferTooSmall);
        }
        let mut w = Writer { out, at: 0 };
        for &b in &SNAPSHOT_MAGIC {
            w.u8(b);
        }
        w.u8(SNAPSHOT_VERSION);
        w.u64(self.step);
        w.u32(self.seed);
        w.u32(self.cmd_seq);

        w.u32(self.clock.day);
        w.u32(self.clock.tod_ms);
        w.u16(self.clock.scale_q8);
        w.u8(u8::from(self.clock.paused));

        w.u16(self.weather.system_id);
        w.u16(self.weather.phase);
        w.u16(self.weather.coverage);
        w.u16(self.weather.cloud_type);
        w.u8(self.weather.precip_kind);
        w.u16(self.weather.precip);
        w.i16(self.weather.wind[0]);
        w.i16(self.weather.wind[1]);
        w.i32(self.weather.temp_c);
        w.u16(self.weather.humidity);
        w.u16(self.weather.visibility_m);
        w.u16(self.weather.storm);

        w.u16(self.transition.from);
        w.u16(self.transition.to);
        w.u16(self.transition.target.id);
        w.u16(self.transition.target.coverage);
        w.u16(self.transition.target.precip);
        w.u16(self.transition.target.cloud_type);
        w.i16(self.transition.target.wind[0]);
        w.i16(self.transition.target.wind[1]);
        w.i32(self.transition.target.temp_c_q16);
        w.u16(self.transition.target.humidity);
        w.u16(self.transition.target.storm);
        w.u32(self.transition.elapsed_ms);
        w.u32(self.transition.duration_ms);
        w.u8(self.transition.easing);

        w.u16(self.surface.wetness_milli);
        w.u16(self.surface.snow_mm);
        w.u16(self.surface.ice_milli);
        w.u16(self.surface.puddle_milli);
        w.u16(self.surface.mud_milli);
        w.u16(self.surface.dust_milli);
        w.u8(self.surface.wetness_carry);
        w.u8(self.surface.snow_carry);
        w.u8(self.surface.ice_carry);

        w.u16(self.media.fog);
        w.u16(self.media.fog_height_hm);
        w.u16(self.media.haze);
        w.u16(self.media.cloud_shadow);
        w.i16(self.media.exposure_bias_q8);

        for r in &self.regions {
            w.u16(r.center_cell[0]);
            w.u16(r.center_cell[1]);
            w.u16(r.radius_m);
            w.u16(r.blend_m);
            w.u16(r.coverage);
            w.u16(r.precip);
            w.i8(r.temp_offset_q8);
            w.u8(r.flags);
            w.u16(r.weight);
        }
        for c in &self.claims {
            w.u8(u8::from(c.active));
            w.u8(c.priority);
            w.u8(c.source);
            w.u32(c.expires_tick);
            w.u32(c.seq);
        }

        let body_len = w.at;
        let sum = crc32(&w.out[..body_len]);
        w.u32(sum);
        Ok(w.at)
    }

    /// Decode an archive blob.
    ///
    /// # Errors
    ///
    /// See [`SnapshotError`]; every variant is a hard failure. The returned state
    /// is only produced once the whole blob has been checked, so a rejected
    /// snapshot can never leave a partially applied truth behind.
    pub fn snapshot_from(buf: &[u8]) -> Result<Self, SnapshotError> {
        if buf.len() < 5 {
            return Err(SnapshotError::BadLength);
        }
        if buf[..4] != SNAPSHOT_MAGIC {
            return Err(SnapshotError::BadMagic);
        }
        let version = buf[4];
        if version < SNAPSHOT_MIN_READABLE {
            return Err(SnapshotError::TooOld);
        }
        if version > SNAPSHOT_VERSION {
            // Refuse before interpreting a single field: a newer layout may move
            // everything, and guessing would be worse than failing.
            return Err(SnapshotError::TooNew);
        }
        let (total, body_len) = if version == 1 {
            (SNAPSHOT_V1_BYTES, BODY_V1)
        } else {
            (SNAPSHOT_BYTES, SNAPSHOT_BYTES - 4)
        };
        if buf.len() != total {
            return Err(SnapshotError::BadLength);
        }
        let expected = u32::from_le_bytes([
            buf[body_len],
            buf[body_len + 1],
            buf[body_len + 2],
            buf[body_len + 3],
        ]);
        if crc32(&buf[..body_len]) != expected {
            return Err(SnapshotError::BadChecksum);
        }

        let mut r = Reader { buf, at: 0 };
        for _ in 0..4 {
            r.u8();
        }
        r.u8(); // version, checked above
        let step = r.u64();
        let seed = r.u32();
        let cmd_seq = r.u32();

        let clock = Clock {
            day: r.u32(),
            tod_ms: r.u32(),
            scale_q8: r.u16(),
            paused: r.u8() != 0,
        };
        let weather = Weather {
            system_id: r.u16(),
            phase: r.u16(),
            coverage: r.u16(),
            cloud_type: r.u16(),
            precip_kind: r.u8(),
            precip: r.u16(),
            wind: [r.i16(), r.i16()],
            temp_c: r.i32(),
            humidity: r.u16(),
            visibility_m: r.u16(),
            storm: r.u16(),
        };
        let from = r.u16();
        let to = r.u16();
        let target = if version == 1 {
            // v1 never stored the target, so an in-flight blend cannot be
            // resumed without inventing one. Settle at the current weather:
            // that is the only choice that neither invents a destination nor
            // silently changes what the player sees.
            Profile {
                id: to,
                coverage: weather.coverage,
                precip: weather.precip,
                cloud_type: weather.cloud_type,
                wind: weather.wind,
                temp_c_q16: weather.temp_c,
                humidity: weather.humidity,
                storm: weather.storm,
            }
        } else {
            Profile {
                id: r.u16(),
                coverage: r.u16(),
                precip: r.u16(),
                cloud_type: r.u16(),
                wind: [r.i16(), r.i16()],
                temp_c_q16: r.i32(),
                humidity: r.u16(),
                storm: r.u16(),
            }
        };
        let elapsed_ms = r.u32();
        let duration_ms = r.u32();
        let easing = r.u8();
        let (elapsed_ms, duration_ms) = if version == 1 {
            (0, 0)
        } else {
            (elapsed_ms, duration_ms)
        };
        let transition = Transition {
            from,
            to,
            target,
            elapsed_ms,
            duration_ms,
            easing,
        };
        let surface = SurfaceState {
            wetness_milli: r.u16(),
            snow_mm: r.u16(),
            ice_milli: r.u16(),
            puddle_milli: r.u16(),
            mud_milli: r.u16(),
            dust_milli: r.u16(),
            wetness_carry: r.u8(),
            snow_carry: r.u8(),
            ice_carry: r.u8(),
        };
        let media = Media {
            fog: r.u16(),
            fog_height_hm: r.u16(),
            haze: r.u16(),
            cloud_shadow: r.u16(),
            exposure_bias_q8: r.i16(),
        };
        let mut regions = [RegionState {
            center_cell: [0, 0],
            radius_m: 0,
            blend_m: 0,
            coverage: 0,
            precip: 0,
            temp_offset_q8: 0,
            flags: 0,
            weight: 0,
        }; REGION_MAX];
        for slot in &mut regions {
            slot.center_cell = [r.u16(), r.u16()];
            slot.radius_m = r.u16();
            slot.blend_m = r.u16();
            slot.coverage = r.u16();
            slot.precip = r.u16();
            slot.temp_offset_q8 = r.i8();
            slot.flags = r.u8();
            slot.weight = r.u16();
        }
        let mut claims = [Claim {
            active: false,
            priority: 0,
            source: 0,
            expires_tick: 0,
            seq: 0,
        }; CHANNEL_MAX];
        for slot in &mut claims {
            slot.active = r.u8() != 0;
            slot.priority = r.u8();
            slot.source = r.u8();
            slot.expires_tick = r.u32();
            slot.seq = r.u32();
        }

        let state = Self {
            clock,
            weather,
            transition,
            surface,
            media,
            regions,
            claims,
            seed,
            step,
            cmd_seq,
        };
        validate_snapshot(&state)?;
        Ok(state)
    }
}

/// The range checks a snapshot must pass before it may replace live truth.
fn validate_snapshot(s: &EnvironmentState) -> Result<(), SnapshotError> {
    if s.clock.tod_ms >= DAY_MS {
        return Err(SnapshotError::OutOfRange);
    }
    for c in &s.claims {
        if c.priority > ClaimSource::Editor as u8 {
            return Err(SnapshotError::OutOfRange);
        }
        if c.active && ClaimSource::from_u8(c.source).is_none() {
            return Err(SnapshotError::OutOfRange);
        }
    }
    for r in &s.regions {
        if r.blend_m > r.radius_m {
            return Err(SnapshotError::OutOfRange);
        }
        if r.flags & !1 != 0 {
            return Err(SnapshotError::OutOfRange);
        }
        if r.weight != 0 && r.radius_m == 0 {
            return Err(SnapshotError::OutOfRange);
        }
    }
    if s.surface.wetness_milli > 1000 || s.surface.ice_milli > 1000 || s.surface.puddle_milli > 1000
    {
        return Err(SnapshotError::OutOfRange);
    }
    Ok(())
}
