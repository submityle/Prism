//! Authored weather systems and the topology they may move along.
//!
//! The seeded machine ([`crate::machine`]) answers *when* the weather changes.
//! This module answers *what it is allowed to change into*: a table of named
//! systems, each with its own dwell range, blend range, hazard bits, and a short
//! list of successors. Without it the machine can only shuffle the four built-in
//! profiles, which means "this region never gets thunderstorms, it gets fog
//! banks" is not expressible as data.
//!
//! The design choice worth defending: **the topology is data, but the table is
//! not truth.** A table is content (it ships with a patch, like a texture), while
//! truth is the 352-byte state. The machine resolves a successor to a full
//! [`Profile`] before proposing a `BlendTo`, so a patch that edits the table
//! cannot retarget a blend that is already in flight (ADR-016), and a replay
//! never needs the table to reproduce the weather (ADR-013).
//!
//! Validation is strict and total, because a dangling successor is a save-file
//! time bomb: it would only fail when a player happens to sit in that system at
//! that moment, possibly hours into a session.

use crate::profile::{Profile, BUILTIN};

/// Most systems a table may hold. Sized so a table fits in 4 KiB with profiles.
pub const SYSTEM_MAX: usize = 32;

/// Most successors one system may declare.
pub const SYSTEM_MAX_SUCCESSORS: usize = 4;

/// Highest legal system id. Ids are resolved by binary search, not by index.
pub const SYSTEM_MAX_ID: u16 = 4095;

/// Hazard: cloud-to-ground lightning is possible.
pub const HAZARD_LIGHTNING: u8 = 1 << 0;
/// Hazard: hail.
pub const HAZARD_HAIL: u8 = 1 << 1;
/// Hazard: a fog bank the view must not cull.
pub const HAZARD_FOG_BANK: u8 = 1 << 2;
/// Hazard: gusts strong enough to matter to physics.
pub const HAZARD_GUST: u8 = 1 << 3;
/// Hazard: freezing precipitation (ice on surfaces).
pub const HAZARD_FREEZE: u8 = 1 << 4;
/// All hazard bits that exist in this version.
pub const HAZARD_BITS: u8 =
    HAZARD_LIGHTNING | HAZARD_HAIL | HAZARD_FOG_BANK | HAZARD_GUST | HAZARD_FREEZE;

/// One authored weather system.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct WeatherSystem {
    /// Stable id, referenced by save files and successors.
    pub id: u16,
    /// The look and feel, in the same form `BlendTo` carries.
    pub profile: Profile,
    /// Shortest time this system persists, in truth ticks.
    pub dwell_min: u16,
    /// Longest time this system persists, in truth ticks.
    pub dwell_max: u16,
    /// Shortest blend into this system, in milliseconds.
    pub blend_min_ms: u32,
    /// Longest blend into this system, in milliseconds.
    pub blend_max_ms: u32,
    /// [`HAZARD_BITS`] subset.
    pub hazards: u8,
    /// Successor ids; only the first `successor_count` entries are read.
    pub successors: [u16; SYSTEM_MAX_SUCCESSORS],
    /// Number of valid entries in [`Self::successors`].
    pub successor_count: u8,
}

impl WeatherSystem {
    /// A system that may not transition anywhere.
    #[must_use]
    pub const fn new(id: u16, profile: Profile) -> Self {
        Self {
            id,
            profile,
            dwell_min: 1_200,
            dwell_max: 6_000,
            blend_min_ms: 20_000,
            blend_max_ms: 60_000,
            hazards: 0,
            successors: [0; SYSTEM_MAX_SUCCESSORS],
            successor_count: 0,
        }
    }

    /// The declared successors, as a slice.
    #[must_use]
    pub fn edges(&self) -> &[u16] {
        &self.successors[..self.successor_count as usize]
    }
}

/// Why a table was rejected.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SystemError {
    /// Table already holds [`SYSTEM_MAX`] systems.
    TableFull,
    /// Another system already owns this id.
    DuplicateId,
    /// Ids below [`crate::profile::BUILTIN_COUNT`] belong to the built-ins.
    ReservedId,
    /// Id above [`SYSTEM_MAX_ID`].
    IdOutOfRange,
    /// `dwell_min > dwell_max`, or a zero dwell.
    BadDwell,
    /// `blend_min_ms > blend_max_ms`, or outside `MIN_BLEND_MS..=MAX_BLEND_MS`.
    BadBlend,
    /// Hazard bits outside [`HAZARD_BITS`].
    BadHazard,
    /// More successors than [`SYSTEM_MAX_SUCCESSORS`].
    TooManySuccessors,
    /// A successor id is not present in this table.
    UnknownSuccessor,
    /// A system lists itself as a successor.
    SelfSuccessor,
}

/// A validated, ordered set of systems.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SystemTable {
    slots: [WeatherSystem; SYSTEM_MAX],
    count: u8,
}

impl Default for SystemTable {
    fn default() -> Self {
        Self::new()
    }
}

impl SystemTable {
    /// An empty table.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: [WeatherSystem::new(0, BUILTIN[0]); SYSTEM_MAX],
            count: 0,
        }
    }

    /// Number of systems.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.count as usize
    }

    /// Whether the table is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Systems in insertion order.
    #[must_use]
    pub fn systems(&self) -> &[WeatherSystem] {
        &self.slots[..self.count as usize]
    }

    /// Append a system. The id must not already exist.
    ///
    /// # Errors
    ///
    /// [`SystemError`] for any structural problem; on error the table is unchanged.
    pub fn push(&mut self, system: WeatherSystem) -> Result<(), SystemError> {
        validate_system(&system)?;
        if self.len() >= SYSTEM_MAX {
            return Err(SystemError::TableFull);
        }
        if self.find(system.id).is_some() {
            return Err(SystemError::DuplicateId);
        }
        self.slots[self.count as usize] = system;
        self.count += 1;
        Ok(())
    }

    /// Look up a system by id.
    #[must_use]
    pub fn find(&self, id: u16) -> Option<&WeatherSystem> {
        self.systems().iter().find(|s| s.id == id)
    }

    /// Successor ids of `id`, or an empty slice when it is absent.
    #[must_use]
    pub fn edges_from(&self, id: u16) -> &[u16] {
        match self.find(id) {
            Some(s) => s.edges(),
            None => &[],
        }
    }

    /// Every declared successor must exist and no system may succeed itself.
    ///
    /// # Errors
    ///
    /// [`SystemError::UnknownSuccessor`] or [`SystemError::SelfSuccessor`].
    pub fn validate_edges(&self) -> Result<(), SystemError> {
        for system in self.systems() {
            for &next in system.edges() {
                if next == system.id {
                    return Err(SystemError::SelfSuccessor);
                }
                if self.find(next).is_none() {
                    return Err(SystemError::UnknownSuccessor);
                }
            }
        }
        Ok(())
    }

    /// Order-independent digest of the table, for replay logs and patch audits.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for system in self.systems() {
            for b in system.id.to_le_bytes() {
                h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3);
            }
            for b in system
                .profile
                .coverage
                .to_le_bytes()
                .into_iter()
                .chain(system.profile.precip.to_le_bytes())
                .chain(system.profile.cloud_type.to_le_bytes())
                .chain(system.profile.temp_c_q16.to_le_bytes())
            {
                h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3);
            }
            h = (h ^ u64::from(system.hazards)).wrapping_mul(0x0000_0100_0000_01B3);
            h = (h ^ u64::from(system.successor_count)).wrapping_mul(0x0000_0100_0000_01B3);
            for next in system.edges() {
                for b in next.to_le_bytes() {
                    h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3);
                }
            }
        }
        h
    }
}

/// Check one system in isolation (edges are checked at table level).
///
/// # Errors
///
/// [`SystemError`]: reserved/out-of-range id, bad dwell, bad blend, bad hazards,
/// or too many successors.
pub fn validate_system(system: &WeatherSystem) -> Result<(), SystemError> {
    if system.id < crate::profile::BUILTIN_COUNT {
        return Err(SystemError::ReservedId);
    }
    if system.id > SYSTEM_MAX_ID {
        return Err(SystemError::IdOutOfRange);
    }
    if system.dwell_min == 0 || system.dwell_min > system.dwell_max {
        return Err(SystemError::BadDwell);
    }
    if system.blend_min_ms > system.blend_max_ms
        || system.blend_min_ms < crate::command::MIN_BLEND_MS
        || system.blend_max_ms > crate::command::MAX_BLEND_MS
    {
        return Err(SystemError::BadBlend);
    }
    if system.hazards & !HAZARD_BITS != 0 {
        return Err(SystemError::BadHazard);
    }
    if usize::from(system.successor_count) > SYSTEM_MAX_SUCCESSORS {
        return Err(SystemError::TooManySuccessors);
    }
    Ok(())
}
