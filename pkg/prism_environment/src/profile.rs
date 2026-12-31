//! Built-in weather profiles: the blend targets `BlendTo` converges on.
//!
//! The real home for profile data is the authoring pipeline (M3). This table
//! exists so that `BlendTo` has something concrete to converge on, which is
//! what makes the per-tick clamp table (design §4.4) testable instead of
//! aspirational: a blend that cannot name its target cannot be checked for
//! jumps.
//!
//! Everything here is `const`, integer, and `Copy` — no allocation, no file
//! parse, no float. A loaded profile (M3) must be **validated into the same
//! field ranges** before it may be used as a target.

use crate::fixed::Q16;
use crate::state::Weather;

/// Maximum number of loaded (non-built-in) profiles a session may register.
///
/// 32 keeps the table inside a single cache line budget and makes "the editor
/// loaded 300 profiles" a validation error rather than an allocation in the
/// hot path. Content packs that need more than this must be split into
/// palettes, exactly like the audio bank limit.
pub const PROFILE_MAX: usize = 32;

/// Ids `0..BUILTIN_COUNT` are reserved for the built-in profiles, so a loaded
/// profile can never shadow clear sky by accident.
pub const BUILTIN_COUNT: u16 = 4;

/// Why a profile (or a push into the table) was refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProfileError {
    /// The table already holds [`PROFILE_MAX`] entries.
    TableFull,
    /// A loaded profile reuses an id already in the table.
    DuplicateId,
    /// The id is inside the reserved built-in range.
    ReservedId,
    /// A field is outside the range the truth can represent.
    OutOfRange,
}

/// The last profile id a loaded table may use. Ids are `u16` on the wire, but a
/// table this small does not need the whole space, and bounding it keeps the
/// "id looks valid" failures to one place.
pub const MAX_PROFILE_ID: u16 = 4_095;

/// Reject a profile whose fields the truth could not hold, before it can ever
/// become a blend target.
///
/// Ranges are physical, not arbitrary: a wind above 40 m/s or a temperature
/// below −60 °C is a content bug, and a `cloud_type` outside the four families
/// would make a view index past its table.
pub const fn validate_profile(p: &Profile) -> Result<(), ProfileError> {
    if p.id < BUILTIN_COUNT || p.id > MAX_PROFILE_ID {
        return Err(ProfileError::ReservedId);
    }
    validate_target(p)
}

/// Range check for a profile used as a **blend target**.
///
/// Differs from [`validate_profile`] in exactly one way: built-in ids are legal
/// here, because `BlendTo` may legitimately head for clear sky. Everything else
/// (cloud family, wind, temperature, storm energy, id bound) is the same, so a
/// target is never looser than what a content table would accept.
pub const fn validate_target(p: &Profile) -> Result<(), ProfileError> {
    if p.id > MAX_PROFILE_ID {
        return Err(ProfileError::ReservedId);
    }
    if p.cloud_type > 3 {
        return Err(ProfileError::OutOfRange);
    }
    if p.storm > 60_000 {
        return Err(ProfileError::OutOfRange);
    }
    if p.temp_c_q16 < -(60 << 16) || p.temp_c_q16 > (60 << 16) {
        return Err(ProfileError::OutOfRange);
    }
    let mut i = 0;
    while i < 2 {
        if p.wind[i] < -10_240 || p.wind[i] > 10_240 {
            return Err(ProfileError::OutOfRange);
        }
        i += 1;
    }
    Ok(())
}

/// A small, validated set of loaded profiles, addressed by id.
///
/// The table is **content**, not truth: it is never serialized into a frame and
/// never part of the state digest. What is in the truth is the *resolved*
/// blend target (`Transition::target`), which is why a replay can be checked
/// without shipping the table (ADR-016).
#[derive(Clone, Copy, Debug)]
pub struct ProfileTable {
    slots: [Profile; PROFILE_MAX],
    count: usize,
}

impl Default for Profile {
    fn default() -> Self {
        BUILTIN[0]
    }
}

/// The clear-sky profile, for `const` contexts that need a harmless target
/// (a settled transition, an out-of-band reset).
pub const CLEAR_PROFILE: Profile = BUILTIN[0];

impl Default for ProfileTable {
    fn default() -> Self {
        Self::new()
    }
}

impl ProfileTable {
    /// An empty table.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: [BUILTIN[0]; PROFILE_MAX],
            count: 0,
        }
    }

    /// Number of loaded profiles (built-ins are not counted).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Whether the table holds no loaded profiles.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Load one profile. Built-in ids are reserved and duplicates are refused,
    /// so `id` always identifies exactly one profile per session.
    pub fn push(&mut self, profile: Profile) -> Result<(), ProfileError> {
        validate_profile(&profile)?;
        let mut i = 0;
        while i < self.count {
            if self.slots[i].id == profile.id {
                return Err(ProfileError::DuplicateId);
            }
            i += 1;
        }
        if self.count == PROFILE_MAX {
            return Err(ProfileError::TableFull);
        }
        self.slots[self.count] = profile;
        self.count += 1;
        Ok(())
    }

    /// Look up a loaded profile by id (built-ins are *not* searched here; use
    /// [`resolve`] when either source may answer).
    #[must_use]
    pub fn loaded(&self, id: u16) -> Option<&Profile> {
        let mut i = 0;
        while i < self.count {
            if self.slots[i].id == id {
                return Some(&self.slots[i]);
            }
            i += 1;
        }
        None
    }

    /// Remove a loaded profile, shifting the tail down. Built-in ids are not
    /// removable, so this fails for them.
    pub fn remove(&mut self, id: u16) -> Result<(), ProfileError> {
        let mut i = 0;
        while i < self.count {
            if self.slots[i].id == id {
                let mut j = i;
                while j + 1 < self.count {
                    self.slots[j] = self.slots[j + 1];
                    j += 1;
                }
                self.count -= 1;
                return Ok(());
            }
            i += 1;
        }
        Err(ProfileError::OutOfRange)
    }

    /// Ids are the contract with content; this digest lets a replay check that
    /// the same profile set is loaded before comparing digests.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut i = 0;
        while i < self.count {
            let p = &self.slots[i];
            for byte in p.id.to_le_bytes() {
                hash = (hash ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
            }
            for byte in p.coverage.to_le_bytes() {
                hash = (hash ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
            }
            for byte in p.precip.to_le_bytes() {
                hash = (hash ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
            }
            for byte in p.cloud_type.to_le_bytes() {
                hash = (hash ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
            }
            for v in p.wind {
                for byte in v.to_le_bytes() {
                    hash = (hash ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
            for byte in p.temp_c_q16.to_le_bytes() {
                hash = (hash ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
            }
            for byte in p.humidity.to_le_bytes() {
                hash = (hash ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
            }
            for byte in p.storm.to_le_bytes() {
                hash = (hash ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
            }
            i += 1;
        }
        hash
    }
}

impl ProfileTable {
    /// Build a `BlendTo` command for a profile in this table (or a built-in).
    ///
    /// This is the only supported way to turn an authoring id into a command:
    /// resolution happens exactly once, here, and the command carries the
    /// resolved values (ADR-016).
    #[must_use]
    pub fn blend_to(
        &self,
        id: u16,
        duration_ms: u32,
        easing: u8,
    ) -> Option<crate::command::Command> {
        let target = resolve(id, self)?;
        Some(crate::command::Command::BlendTo {
            target,
            duration_ms,
            easing,
        })
    }
}

/// Resolve an id against the built-ins first, then a loaded table.
///
/// Resolution order is fixed and documented so content can never shadow a
/// built-in (that would make a shipped save behave differently after a content
/// patch).
#[must_use]
pub fn resolve(id: u16, table: &ProfileTable) -> Option<Profile> {
    if let Some(builtin) = builtin(id) {
        return Some(*builtin);
    }
    table.loaded(id).copied()
}

/// One named weather state. Field meaning matches the corresponding
/// `Weather` fields one-to-one, so blending is a straight per-field approach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Profile {
    /// Stable id, referenced by `Transition::to` and `BlendTo::system_id`.
    pub id: u16,
    /// Total cloud coverage, `Q0.16` of full sky.
    pub coverage: Q16,
    /// Precipitation intensity, `Q0.16`.
    pub precip: Q16,
    /// Cloud family tag; discrete, so it switches rather than blends.
    pub cloud_type: u16,
    /// Ground wind in `Q8.8` m/s, `[east, north]`.
    pub wind: [i16; 2],
    /// Air temperature in `Q16.16` °C.
    pub temp_c_q16: i32,
    /// Relative humidity, `Q0.16`.
    pub humidity: Q16,
    /// Storm energy driving cloud shadow and lightning, `Q0.16`.
    pub storm: Q16,
}

/// Id of the clear-sky baseline profile.
pub const PROFILE_CLEAR: u16 = 0;
/// Id of the overcast (no precipitation) profile.
pub const PROFILE_OVERCAST: u16 = 1;
/// Id of the steady-rain profile.
pub const PROFILE_RAIN: u16 = 2;
/// Id of the thunderstorm profile.
pub const PROFILE_STORM: u16 = 3;

/// The four built-in profiles. Order is by id; `builtin` relies on it only for
/// readability, not for correctness.
pub const BUILTIN: [Profile; 4] = [
    Profile {
        id: PROFILE_CLEAR,
        coverage: 3_277, // 0.05
        precip: 0,
        cloud_type: 0,
        wind: [256, 0], // 1.0 m/s east
        temp_c_q16: 15 << 16,
        humidity: 32_768, // 0.50
        storm: 0,
    },
    Profile {
        id: PROFILE_OVERCAST,
        coverage: 19_661, // 0.30
        precip: 0,
        cloud_type: 2,
        wind: [512, 128],
        temp_c_q16: 13 << 16,
        humidity: 45_056,
        storm: 4_000,
    },
    Profile {
        id: PROFILE_RAIN,
        coverage: 32_768, // 0.50
        precip: 26_214,   // 0.40
        cloud_type: 3,
        wind: [1_600, 300], // 6.25 / 1.17 m/s
        temp_c_q16: 11 << 16,
        humidity: 56_000,
        storm: 12_000,
    },
    Profile {
        id: PROFILE_STORM,
        coverage: 55_000, // 0.84
        precip: 56_000,   // 0.85
        cloud_type: 3,
        wind: [3_600, -800], // 14.06 / -3.13 m/s
        temp_c_q16: 9 << 16,
        humidity: 61_000,
        storm: 50_000,
    },
];

/// Nearest built-in profile to an observed weather state.
///
/// Used by the weather machine to answer "what is the sky right now?" without
/// the machine keeping a copy of truth (which would be a second source of
/// truth the moment an authored command lands). Distance is a cheap integer
/// metric: coverage and precipitation differences in `Q0.16` LSBs, plus a flat
/// penalty for a different cloud family, because a stratus deck and a cumulus
/// tower are not "close" just because their coverage matches.
#[must_use]
pub fn nearest(weather: &Weather) -> u16 {
    let mut best = PROFILE_CLEAR;
    let mut best_d = u32::MAX;
    let mut i = 0;
    while i < BUILTIN.len() {
        let p = &BUILTIN[i];
        let mut d =
            weather.coverage.abs_diff(p.coverage) as u32 + weather.precip.abs_diff(p.precip) as u32;
        if weather.cloud_type != p.cloud_type {
            d += 4_000;
        }
        if d < best_d {
            best_d = d;
            best = p.id;
        }
        i += 1;
    }
    best
}

/// Look up a built-in profile by id.
#[must_use]
pub fn builtin(id: u16) -> Option<&'static Profile> {
    let mut i = 0;
    while i < BUILTIN.len() {
        if BUILTIN[i].id == id {
            return Some(&BUILTIN[i]);
        }
        i += 1;
    }
    None
}
