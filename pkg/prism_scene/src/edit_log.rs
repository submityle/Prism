//! Persistable edit records and their deterministic replay.
//!
//! [`crate::edit_history`] records an edit as a pair of closures that capture
//! arbitrary Rust values. Closures cannot be serialized, so an undo unit built
//! by that journal lives and dies with the process. This module is the *second*,
//! purely declarative description of the same edits:
//!
//! - [`EditOp`] names the effect of one command as data — an integer key plus an
//!   opaque, caller-canonicalized byte payload — with no closures and no
//!   floating point.
//! - [`RecordedUnit`] is one undo unit: the unit id plus its ops in apply order.
//! - [`SceneEditState`] is the pure-data replay target: a canonical, totally
//!   ordered map of instance slots. Replaying a record sequence onto a baseline
//!   state is a forward fold over these maps, so it never touches the ECS and
//!   never re-runs an inverse.
//!
//! Three properties are load bearing and are pinned by tests in
//! `text/unit/edit_log_tests.rs`:
//!
//! 1. **Unique encoding.** [`encode_record`] is a function of the value alone:
//!    ordering-carrying collections are `BTreeMap`/sorted `Vec`, every optional
//!    side carries an explicit presence byte, and reserved fields are zero.
//!    [`decode_record`] re-encodes what it decoded and rejects any input that
//!    does not come back byte for byte ([`EditLogError::NonCanonical`]).
//! 2. **Layered, fail-closed errors.** Damage is reported at the layer that
//!    found it: frame (magic, version, reserved, truncation, checksum) before
//!    structure (op tag, presence byte, ordering) before canonicality before
//!    budgets. A rejected input yields `Err`, never a partially applied state.
//! 3. **Replay is not undo.** [`replay`] applies the recorded *forward* sides in
//!    order; [`rewind`] applies the recorded *inverse* sides in reverse order.
//!    Neither consults the live journal, and a replay that lands on the pre-edit
//!    baseline proves the record is a complete description of the transition.
//!
//! The wire form is versioned independently of every other Prism format:
//! [`EDIT_RECORD_MAGIC`] + [`EDIT_RECORD_VERSION`]. A newer record is rejected,
//! never silently downgraded.
//!
//! # Transport seam
//!
//! This module never touches the filesystem: it has no `std::fs` handle and no
//! segment type, because the durable transport already exists one crate down the
//! dependency graph (`prism_world_persist` cannot depend on this crate and this
//! crate must not depend on it). The contract is therefore explicit and narrow —
//! a caller stores [`encode_record`] output and replays it through
//! [`decode_records`]:
//!
//! ```text
//! let frame = encode_record(&unit)?;
//! journal.append(EditEntry::new(unit.work(), frame))?;   // prism_world_persist
//! let ordered = decode_records(&journal.concat_frames()?, budget)?;
//! let restored = replay(&baseline, &ordered)?;
//! ```
//!
//! [`RecordedUnit::work`] is the third budget dimension: the transport keeps it
//! beside the frame so a reopen can re-check the work total without decoding
//! every record.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::fmt;

/// Frame magic of one recorded undo unit: `PWED` ("prism world edit").
pub const EDIT_RECORD_MAGIC: [u8; 4] = *b"PWED";
/// Wire version of the edit-record frame understood by this module.
pub const EDIT_RECORD_VERSION: u16 = 1;
/// Bytes before the variable-length body.
///
/// `magic(4) | version:u16 | flags:u16 | unit_id:u64 | op_count:u32 |
/// body_len:u32`.
pub const EDIT_RECORD_HEADER_LEN: usize = 24;
/// Bytes appended after the body: `crc32:u32` over the header and body.
pub const EDIT_RECORD_TRAILER_LEN: usize = 4;
/// Magic of the canonical [`SceneEditState`] encoding: `PWSX`.
pub const EDIT_STATE_MAGIC: [u8; 4] = *b"PWSX";
/// Wire version of the canonical [`SceneEditState`] encoding.
pub const EDIT_STATE_VERSION: u16 = 1;

/// Op tag of [`EditOp::Value`].
const TAG_VALUE: u8 = 1;
/// Op tag of [`EditOp::Overrides`].
const TAG_OVERRIDES: u8 = 2;
/// Op tag of [`EditOp::Instances`].
const TAG_INSTANCES: u8 = 3;
/// Op tag of [`EditOp::Anchor`].
const TAG_ANCHOR: u8 = 4;
/// Presence byte value meaning "the side is absent".
const PRESENT_NO: u8 = 0;
/// Presence byte value meaning "the side is present".
const PRESENT_YES: u8 = 1;

/// Which of the three fail-closed edit-log budgets a push exceeded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EditLogBudgetKind {
    /// [`EditLogBudget::max_units`]: how many records may be appended.
    Units,
    /// [`EditLogBudget::max_bytes`]: how many encoded bytes may be appended.
    Bytes,
    /// [`EditLogBudget::max_work`]: how many replay terms the records contain.
    Work,
}

impl EditLogBudgetKind {
    /// The stable label used in reports.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Units => "units",
            Self::Bytes => "bytes",
            Self::Work => "work",
        }
    }
}

/// The three-dimensional budget a recorded edit log is written under.
///
/// The dimensions are deliberately independent, because they bound different
/// failure modes: `units` bounds undo depth, `bytes` bounds the record file, and
/// `work` bounds the cost of replaying a record whose bytes are small but whose
/// structure is deep (thousands of instance seeds sharing one length prefix).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EditLogBudget {
    /// Maximum number of records ([`RecordedUnit`]s) in the log.
    pub max_units: u64,
    /// Maximum number of encoded bytes in the log.
    pub max_bytes: u64,
    /// Maximum number of replay terms, see [`EditOp::work`].
    pub max_work: u64,
}

impl EditLogBudget {
    /// The default budget: 1024 records, 4 MiB, 262 144 replay terms.
    pub const DEFAULT: Self = Self {
        max_units: 1024,
        max_bytes: 4 * 1024 * 1024,
        max_work: 262_144,
    };

    /// Builds an explicit budget.
    #[must_use]
    pub const fn new(max_units: u64, max_bytes: u64, max_work: u64) -> Self {
        Self {
            max_units,
            max_bytes,
            max_work,
        }
    }
}

impl Default for EditLogBudget {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A rejected edit record, a rejected replay, or an exhausted budget.
///
/// Variants are ordered by the layer that raised them: frame, then structure,
/// then canonicality, then budget. Callers can therefore classify a corrupt
/// record without matching on every variant.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EditLogError {
    /// The frame does not start with [`EDIT_RECORD_MAGIC`].
    BadMagic {
        /// The four bytes that were found.
        found: [u8; 4],
    },
    /// The frame states a version this module does not understand.
    UnsupportedVersion {
        /// The version found in the frame.
        found: u16,
        /// The version this module writes.
        supported: u16,
    },
    /// A reserved field that must be zero was not.
    NonZeroReserved {
        /// Byte offset of the offending field inside the frame.
        offset: usize,
    },
    /// The input ended before the frame was complete.
    Truncated {
        /// Byte offset at which the reader ran out.
        offset: usize,
        /// Bytes the reader still needed.
        needed: usize,
    },
    /// The declared body length disagrees with the bytes available.
    LengthMismatch {
        /// Body length the frame declares.
        declared: usize,
        /// Body length the frame actually carries.
        actual: usize,
    },
    /// Bytes were left over after the last decoded term.
    TrailingBytes {
        /// Number of leftover bytes.
        bytes: usize,
    },
    /// A length or count did not fit its wire width.
    LengthOverflow {
        /// The value that did not fit.
        requested: u64,
    },
    /// The stored checksum disagrees with the recomputed one.
    ChecksumMismatch {
        /// The checksum the frame carries.
        expected: u32,
        /// The checksum recomputed from the bytes.
        actual: u32,
    },
    /// An op tag outside the known vocabulary.
    BadOpTag {
        /// The tag byte that was found.
        tag: u8,
    },
    /// A presence byte that is neither [`PRESENT_NO`] nor [`PRESENT_YES`].
    BadPresence {
        /// The presence byte that was found.
        found: u8,
    },
    /// An instance-delta list that is not strictly increasing.
    UnsortedInstances {
        /// Index of the first out-of-order element.
        at: usize,
    },
    /// An instance delta that both adds and removes the same local id.
    DeltaOverlap {
        /// The local id that appears on both sides.
        local: u64,
    },
    /// An instance seed that names itself as its own parent.
    SelfParent {
        /// The local id that names itself.
        local: u64,
    },
    /// Two ops in one record target the same slot.
    ///
    /// Replay would apply them in order, which is well defined, but the record
    /// would then have two encodings of the same transition once a canonical
    /// writer merges them — so the format refuses the ambiguity instead.
    DuplicateTarget {
        /// Instance the duplicated op targets.
        instance: u64,
        /// Component of the duplicated op, `None` for an override-set op.
        component: Option<u64>,
    },
    /// A record with no ops.
    EmptyRecord,
    /// An input that decodes to a value whose re-encoding differs.
    ///
    /// This is the explicit rejection the format promises: only one byte string
    /// per value is legal, so a record that round-trips to different bytes is
    /// not merely redundant, it is unrepresentable.
    NonCanonical {
        /// Offset of the first byte that differs on re-encoding.
        offset: usize,
    },
    /// A recorded sequence whose unit ids do not strictly increase.
    UnitOrder {
        /// The unit id that is not greater than its predecessor.
        unit: u64,
    },
    /// A live undo unit that carries no record and therefore cannot be replayed.
    UnrecordedUnit {
        /// The unit id that is missing a record.
        unit: u64,
    },
    /// One of the three budgets was exhausted.
    Budget {
        /// Which budget.
        kind: EditLogBudgetKind,
        /// The configured limit.
        limit: u64,
        /// What the log would have needed.
        requested: u64,
    },
}

impl fmt::Display for EditLogError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic { found } => {
                write!(formatter, "edit record magic {found:?} is not PWED")
            }
            Self::UnsupportedVersion { found, supported } => write!(
                formatter,
                "edit record version {found} is unsupported (this build writes {supported})"
            ),
            Self::NonZeroReserved { offset } => {
                write!(formatter, "reserved bytes at offset {offset} are not zero")
            }
            Self::Truncated { offset, needed } => {
                write!(
                    formatter,
                    "edit record truncated at {offset}, need {needed} more"
                )
            }
            Self::LengthMismatch { declared, actual } => write!(
                formatter,
                "edit record body declares {declared} bytes but carries {actual}"
            ),
            Self::TrailingBytes { bytes } => {
                write!(formatter, "{bytes} trailing bytes after the last edit term")
            }
            Self::LengthOverflow { requested } => {
                write!(formatter, "length {requested} does not fit its wire field")
            }
            Self::ChecksumMismatch { expected, actual } => write!(
                formatter,
                "edit record checksum {expected:#010x} does not match {actual:#010x}"
            ),
            Self::BadOpTag { tag } => write!(formatter, "unknown edit op tag {tag}"),
            Self::BadPresence { found } => write!(formatter, "presence byte {found} is not 0 or 1"),
            Self::UnsortedInstances { at } => {
                write!(formatter, "instance list is unsorted at position {at}")
            }
            Self::DeltaOverlap { local } => {
                write!(formatter, "instance {local} is both added and removed")
            }
            Self::SelfParent { local } => {
                write!(formatter, "instance {local} names itself as its parent")
            }
            Self::DuplicateTarget {
                instance,
                component,
            } => match component {
                Some(component) => write!(
                    formatter,
                    "one record targets instance {instance} component {component} twice"
                ),
                None => write!(formatter, "one record targets instance {instance} twice"),
            },
            Self::EmptyRecord => write!(formatter, "edit record carries no ops"),
            Self::NonCanonical { offset } => write!(
                formatter,
                "edit record re-encoding differs at offset {offset}"
            ),
            Self::UnitOrder { unit } => write!(formatter, "unit id {unit} does not increase"),
            Self::UnrecordedUnit { unit } => {
                write!(formatter, "undo unit {unit} carries no persistable record")
            }
            Self::Budget {
                kind,
                limit,
                requested,
            } => write!(
                formatter,
                "edit log {} budget exceeded: limit {limit}, requested {requested}",
                kind.label()
            ),
        }
    }
}

fn checksum32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = 0_u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0xedb8_8320_u32 & mask);
        }
    }
    !crc
}

fn put_u8(buffer: &mut Vec<u8>, value: u8) {
    buffer.push(value);
}

fn put_u16(buffer: &mut Vec<u8>, value: u16) {
    buffer.extend_from_slice(&value.to_le_bytes());
}

fn put_u32(buffer: &mut Vec<u8>, value: u32) {
    buffer.extend_from_slice(&value.to_le_bytes());
}

fn put_u64(buffer: &mut Vec<u8>, value: u64) {
    buffer.extend_from_slice(&value.to_le_bytes());
}

fn put_u128(buffer: &mut Vec<u8>, value: u128) {
    buffer.extend_from_slice(&value.to_le_bytes());
}

fn put_len(buffer: &mut Vec<u8>, len: usize) -> Result<(), EditLogError> {
    let value = u32::try_from(len).map_err(|_| EditLogError::LengthOverflow {
        requested: len as u64,
    })?;
    put_u32(buffer, value);
    Ok(())
}

fn put_payload(buffer: &mut Vec<u8>, payload: Option<&[u8]>) -> Result<(), EditLogError> {
    match payload {
        None => {
            put_u8(buffer, PRESENT_NO);
            Ok(())
        }
        Some(bytes) => {
            put_u8(buffer, PRESENT_YES);
            put_len(buffer, bytes.len())?;
            buffer.extend_from_slice(bytes);
            Ok(())
        }
    }
}

/// A bounded little-endian reader that reports the offset it failed at.
struct Reader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], EditLogError> {
        let end = self
            .offset
            .checked_add(count)
            .ok_or(EditLogError::LengthOverflow {
                requested: u64::MAX,
            })?;
        if end > self.bytes.len() {
            return Err(EditLogError::Truncated {
                offset: self.offset,
                needed: end.saturating_sub(self.bytes.len()),
            });
        }
        let slice = &self.bytes[self.offset..end];
        self.offset = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, EditLogError> {
        Ok(self.take(1)?[0])
    }

    fn presence(&mut self) -> Result<bool, EditLogError> {
        match self.u8()? {
            PRESENT_NO => Ok(false),
            PRESENT_YES => Ok(true),
            found => Err(EditLogError::BadPresence { found }),
        }
    }

    fn u16(&mut self) -> Result<u16, EditLogError> {
        let raw = self.take(2)?;
        Ok(u16::from_le_bytes([raw[0], raw[1]]))
    }

    fn u32(&mut self) -> Result<u32, EditLogError> {
        let raw = self.take(4)?;
        Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
    }

    fn u64(&mut self) -> Result<u64, EditLogError> {
        let raw = self.take(8)?;
        let mut bytes = [0_u8; 8];
        bytes.copy_from_slice(raw);
        Ok(u64::from_le_bytes(bytes))
    }

    fn u128(&mut self) -> Result<u128, EditLogError> {
        let raw = self.take(16)?;
        let mut bytes = [0_u8; 16];
        bytes.copy_from_slice(raw);
        Ok(u128::from_le_bytes(bytes))
    }

    fn payload(&mut self) -> Result<Option<Vec<u8>>, EditLogError> {
        if !self.presence()? {
            return Ok(None);
        }
        let len = self.u32()? as usize;
        Ok(Some(self.take(len)?.to_vec()))
    }

    fn is_empty(&self) -> bool {
        self.offset >= self.bytes.len()
    }
}

/// One derived instance inside a structural edit: the seed of a subtree node.
///
/// `parent` is the local id of the parent instance inside the same record, or
/// `None` for a root. Nested trees are therefore expressed as a flat, sorted
/// seed list whose parent links form the tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InstanceSeed {
    /// Local instance id, unique inside one [`SceneEditState`].
    pub local: u64,
    /// Stable template guid the instance was spawned from.
    pub template: u128,
    /// Residency tier the instance was admitted at.
    pub tier: u8,
    /// Local id of the parent instance inside the same record.
    pub parent: Option<u64>,
}

impl InstanceSeed {
    /// Builds a seed.
    #[must_use]
    pub const fn new(local: u64, template: u128, tier: u8, parent: Option<u64>) -> Self {
        Self {
            local,
            template,
            tier,
            parent,
        }
    }

    fn encode(self, buffer: &mut Vec<u8>) {
        put_u64(buffer, self.local);
        put_u128(buffer, self.template);
        put_u8(buffer, self.tier);
        match self.parent {
            None => put_u8(buffer, PRESENT_NO),
            Some(parent) => {
                put_u8(buffer, PRESENT_YES);
                put_u64(buffer, parent);
            }
        }
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self, EditLogError> {
        let local = reader.u64()?;
        let template = reader.u128()?;
        let tier = reader.u8()?;
        let parent = if reader.presence()? {
            Some(reader.u64()?)
        } else {
            None
        };
        if parent == Some(local) {
            return Err(EditLogError::SelfParent { local });
        }
        Ok(Self {
            local,
            template,
            tier,
            parent,
        })
    }
}

/// The instances one side of an [`EditOp::Instances`] adds and removes.
///
/// Removals are applied before additions, and both lists are strictly
/// increasing by local id, which is what makes the encoding unique.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InstanceDelta {
    /// Local ids this side removes, strictly increasing.
    pub removed: Vec<u64>,
    /// Seeds this side adds, strictly increasing by [`InstanceSeed::local`].
    pub added: Vec<InstanceSeed>,
}

impl InstanceDelta {
    /// Builds a delta, checking the ordering the encoding requires.
    ///
    /// # Errors
    /// Returns [`EditLogError::UnsortedInstances`] when either list is not
    /// strictly increasing, [`EditLogError::DeltaOverlap`] when one id is on
    /// both sides, and [`EditLogError::SelfParent`] for a self-parented seed.
    pub fn new(removed: Vec<u64>, added: Vec<InstanceSeed>) -> Result<Self, EditLogError> {
        let delta = Self { removed, added };
        delta.validate()?;
        Ok(delta)
    }

    /// An empty delta.
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// Whether the delta changes nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.removed.is_empty() && self.added.is_empty()
    }

    /// How many replay terms the delta costs; see [`EditOp::work`].
    #[must_use]
    pub fn work(&self) -> u64 {
        // One term per removed id, two per seed: a seed carries a guid and a
        // parent link, so it is the more expensive term to replay.
        u64::try_from(self.removed.len()).unwrap_or(u64::MAX)
            + u64::try_from(self.added.len())
                .unwrap_or(u64::MAX)
                .saturating_mul(2)
    }

    /// The number of entries the delta carries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.removed.len() + self.added.len()
    }

    fn validate(&self) -> Result<(), EditLogError> {
        let mut previous: Option<u64> = None;
        for (index, id) in self.removed.iter().enumerate() {
            if let Some(last) = previous
                && *id <= last
            {
                return Err(EditLogError::UnsortedInstances { at: index });
            }
            previous = Some(*id);
        }
        let mut previous: Option<u64> = None;
        for (index, seed) in self.added.iter().enumerate() {
            if let Some(last) = previous
                && seed.local <= last
            {
                return Err(EditLogError::UnsortedInstances { at: index });
            }
            if seed.parent == Some(seed.local) {
                return Err(EditLogError::SelfParent { local: seed.local });
            }
            previous = Some(seed.local);
        }
        for id in &self.removed {
            if self.added.iter().any(|seed| seed.local == *id) {
                return Err(EditLogError::DeltaOverlap { local: *id });
            }
        }
        Ok(())
    }

    fn encode(&self, buffer: &mut Vec<u8>) -> Result<(), EditLogError> {
        put_len(buffer, self.removed.len())?;
        for id in &self.removed {
            put_u64(buffer, *id);
        }
        put_len(buffer, self.added.len())?;
        for seed in &self.added {
            seed.encode(buffer);
        }
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self, EditLogError> {
        let removed_len = reader.u32()? as usize;
        let mut removed = Vec::with_capacity(removed_len.min(1024));
        for _ in 0..removed_len {
            removed.push(reader.u64()?);
        }
        let added_len = reader.u32()? as usize;
        let mut added = Vec::with_capacity(added_len.min(1024));
        for _ in 0..added_len {
            added.push(InstanceSeed::decode(reader)?);
        }
        let delta = Self { removed, added };
        delta.validate()?;
        Ok(delta)
    }
}

/// The declarative effect of one journal command.
///
/// Each variant carries both directions, exactly like one undo step in
/// [`crate::edit_history`] carries a forward and an inverse closure. `None` means
/// "absent": for a component slot that is a removal, for an anchor it is a
/// cleared variant.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EditOp {
    /// A component value write (or removal) on one instance slot.
    Value {
        /// Instance the slot belongs to.
        instance: u64,
        /// Component id of the slot.
        component: u64,
        /// Bytes the forward run installs; `None` removes the component.
        forward: Option<Vec<u8>>,
        /// Bytes the inverse run installs; `None` removes the component.
        inverse: Option<Vec<u8>>,
    },
    /// A whole prefab override set installed on one instance.
    ///
    /// The payload is the canonical `OVRD` encoding from
    /// [`crate::prefab_override::encode_override_layers`], carried as opaque
    /// bytes so this crate never re-derives another crate's wire format.
    Overrides {
        /// Instance the override set belongs to.
        instance: u64,
        /// Override-set bytes the forward run installs; `None` clears them.
        forward: Option<Vec<u8>>,
        /// Override-set bytes the inverse run installs; `None` clears them.
        inverse: Option<Vec<u8>>,
    },
    /// A structural spawn or despawn of a nested instance subtree.
    Instances {
        /// Instances the forward run adds and removes.
        forward: InstanceDelta,
        /// Instances the inverse run adds and removes.
        inverse: InstanceDelta,
    },
    /// A variant-anchor switch on one instance.
    Anchor {
        /// Instance the anchor belongs to.
        instance: u64,
        /// Variant slot the forward run selects; `None` clears the anchor.
        forward: Option<u32>,
        /// Variant slot the inverse run selects; `None` clears the anchor.
        inverse: Option<u32>,
    },
}

impl EditOp {
    /// The slot this op targets, or `None` for a structural op.
    #[must_use]
    fn target(&self) -> Option<(u64, Option<u64>)> {
        match self {
            Self::Value {
                instance,
                component,
                ..
            } => Some((*instance, Some(*component))),
            Self::Overrides { instance, .. } => Some((*instance, None)),
            Self::Anchor { instance, .. } => Some((*instance, Some(ANCHOR_SLOT))),
            Self::Instances { .. } => None,
        }
    }

    /// How many replay terms this op costs.
    ///
    /// The accounting is a wire-term count, not a byte count, so it grows with
    /// structure rather than with payload size: one term for the op tag, one per
    /// present optional side, and [`InstanceDelta::work`] for a structural op.
    #[must_use]
    pub fn work(&self) -> u64 {
        match self {
            Self::Value {
                forward, inverse, ..
            }
            | Self::Overrides {
                forward, inverse, ..
            } => 1 + u64::from(forward.is_some()) + u64::from(inverse.is_some()),
            Self::Instances { forward, inverse } => 1 + forward.work() + inverse.work(),
            Self::Anchor {
                forward, inverse, ..
            } => 1 + u64::from(forward.is_some()) + u64::from(inverse.is_some()),
        }
    }

    fn validate(&self) -> Result<(), EditLogError> {
        match self {
            Self::Instances { forward, inverse } => {
                forward.validate()?;
                inverse.validate()?;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn encode(&self, buffer: &mut Vec<u8>) -> Result<(), EditLogError> {
        match self {
            Self::Value {
                instance,
                component,
                forward,
                inverse,
            } => {
                put_u8(buffer, TAG_VALUE);
                put_u64(buffer, *instance);
                put_u64(buffer, *component);
                put_payload(buffer, forward.as_deref())?;
                put_payload(buffer, inverse.as_deref())?;
            }
            Self::Overrides {
                instance,
                forward,
                inverse,
            } => {
                put_u8(buffer, TAG_OVERRIDES);
                put_u64(buffer, *instance);
                put_payload(buffer, forward.as_deref())?;
                put_payload(buffer, inverse.as_deref())?;
            }
            Self::Instances { forward, inverse } => {
                put_u8(buffer, TAG_INSTANCES);
                forward.encode(buffer)?;
                inverse.encode(buffer)?;
            }
            Self::Anchor {
                instance,
                forward,
                inverse,
            } => {
                put_u8(buffer, TAG_ANCHOR);
                put_u64(buffer, *instance);
                put_optional_u32(buffer, *forward);
                put_optional_u32(buffer, *inverse);
            }
        }
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self, EditLogError> {
        match reader.u8()? {
            TAG_VALUE => Ok(Self::Value {
                instance: reader.u64()?,
                component: reader.u64()?,
                forward: reader.payload()?,
                inverse: reader.payload()?,
            }),
            TAG_OVERRIDES => Ok(Self::Overrides {
                instance: reader.u64()?,
                forward: reader.payload()?,
                inverse: reader.payload()?,
            }),
            TAG_INSTANCES => Ok(Self::Instances {
                forward: InstanceDelta::decode(reader)?,
                inverse: InstanceDelta::decode(reader)?,
            }),
            TAG_ANCHOR => Ok(Self::Anchor {
                instance: reader.u64()?,
                forward: read_optional_u32(reader)?,
                inverse: read_optional_u32(reader)?,
            }),
            tag => Err(EditLogError::BadOpTag { tag }),
        }
    }
}

/// Slot id used for [`EditOp::Anchor`] when checking for duplicate targets.
///
/// Anchors live in the same per-instance key space as component slots, so the
/// duplicate check has to give them a reserved component id. `u64::MAX` can
/// never be a real component id: component ids come from the ECS registry and
/// are dense from zero.
pub const ANCHOR_SLOT: u64 = u64::MAX;

fn put_optional_u32(buffer: &mut Vec<u8>, value: Option<u32>) {
    match value {
        None => put_u8(buffer, PRESENT_NO),
        Some(inner) => {
            put_u8(buffer, PRESENT_YES);
            put_u32(buffer, inner);
        }
    }
}

fn read_optional_u32(reader: &mut Reader<'_>) -> Result<Option<u32>, EditLogError> {
    if reader.presence()? {
        Ok(Some(reader.u32()?))
    } else {
        Ok(None)
    }
}

/// The declarative description of one transaction, without its unit id.
///
/// The live journal assigns a unit id when it commits, so a command built before
/// then can only describe its ops. `EditRecord` is that description: an ordered,
/// validated op list that is a value rather than a closure.
///
/// ```
/// use prism_scene::edit_log::{EditOp, EditRecord};
///
/// let record = EditRecord::new(vec![EditOp::Value {
///     instance: 1,
///     component: 2,
///     forward: Some(vec![0, 1, 2, 3]),
///     inverse: None,
/// }])
/// .expect("one value op is a valid record");
/// assert_eq!(record.len(), 1);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EditRecord {
    ops: Vec<EditOp>,
}

impl EditRecord {
    /// Builds a record, validating the ops it carries.
    ///
    /// # Errors
    /// Returns [`EditLogError::EmptyRecord`] for an empty op list,
    /// [`EditLogError::DuplicateTarget`] when two ops target one slot, and the
    /// structural validation error of an [`EditOp::Instances`] delta.
    pub fn new(ops: Vec<EditOp>) -> Result<Self, EditLogError> {
        validate_ops(&ops)?;
        Ok(Self { ops })
    }

    /// The ops in apply order.
    #[must_use]
    pub fn ops(&self) -> &[EditOp] {
        &self.ops
    }

    /// The number of ops.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Whether the record carries no ops; [`Self::new`] never produces one.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// How many replay terms the record costs; see [`EditOp::work`].
    #[must_use]
    pub fn work(&self) -> u64 {
        self.ops.iter().map(EditOp::work).sum::<u64>()
    }
}

/// One undo unit, in the declarative form this module can persist and replay.
///
/// The ops are in *apply* order: index 0 ran first. A replay applies them in
/// that order and a rewind applies their inverses in reverse order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordedUnit {
    unit_id: u64,
    record: EditRecord,
}

impl RecordedUnit {
    /// Builds a unit, validating the ops it carries.
    ///
    /// # Errors
    /// Returns the same errors as [`EditRecord::new`].
    pub fn new(unit_id: u64, ops: Vec<EditOp>) -> Result<Self, EditLogError> {
        Ok(Self::from_record(unit_id, EditRecord::new(ops)?))
    }

    /// Pairs an already validated record with the unit id that committed it.
    #[must_use]
    pub fn from_record(unit_id: u64, record: EditRecord) -> Self {
        Self { unit_id, record }
    }

    /// The unit id assigned by the live journal.
    #[must_use]
    pub const fn unit_id(&self) -> u64 {
        self.unit_id
    }

    /// The record this unit committed.
    #[must_use]
    pub const fn record(&self) -> &EditRecord {
        &self.record
    }

    /// The ops in apply order.
    #[must_use]
    pub fn ops(&self) -> &[EditOp] {
        self.record.ops()
    }

    /// The number of ops.
    #[must_use]
    pub fn len(&self) -> usize {
        self.record.len()
    }

    /// Whether the unit carries no ops; [`Self::new`] never produces one.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.record.is_empty()
    }

    /// How many replay terms the whole unit costs; one for the unit header plus
    /// the ops.
    #[must_use]
    pub fn work(&self) -> u64 {
        1 + self.record.work()
    }
}

/// Checks the invariants that make one record's encoding unambiguous.
fn validate_ops(ops: &[EditOp]) -> Result<(), EditLogError> {
    if ops.is_empty() {
        return Err(EditLogError::EmptyRecord);
    }
    let mut seen: Vec<(u64, Option<u64>)> = Vec::with_capacity(ops.len());
    for op in ops {
        op.validate()?;
        if let Some(target) = op.target() {
            if seen.contains(&target) {
                return Err(EditLogError::DuplicateTarget {
                    instance: target.0,
                    component: target.1,
                });
            }
            seen.push(target);
        }
    }
    Ok(())
}

/// Encodes one unit into its canonical frame.
///
/// # Errors
/// Returns [`EditLogError::EmptyRecord`], [`EditLogError::DuplicateTarget`] or a
/// structural validation error when `unit` is not representable, and
/// [`EditLogError::LengthOverflow`] when a field does not fit its wire width.
pub fn encode_record(unit: &RecordedUnit) -> Result<Vec<u8>, EditLogError> {
    validate_ops(unit.ops())?;
    let mut body = Vec::new();
    for op in unit.ops() {
        op.encode(&mut body)?;
    }
    let op_count = u32::try_from(unit.ops().len()).map_err(|_| EditLogError::LengthOverflow {
        requested: unit.ops().len() as u64,
    })?;
    let body_len = u32::try_from(body.len()).map_err(|_| EditLogError::LengthOverflow {
        requested: body.len() as u64,
    })?;
    let mut frame = Vec::with_capacity(EDIT_RECORD_HEADER_LEN + body.len() + 4);
    frame.extend_from_slice(&EDIT_RECORD_MAGIC);
    put_u16(&mut frame, EDIT_RECORD_VERSION);
    put_u16(&mut frame, 0);
    put_u64(&mut frame, unit.unit_id());
    put_u32(&mut frame, op_count);
    put_u32(&mut frame, body_len);
    frame.extend_from_slice(&body);
    let crc = checksum32(&frame);
    put_u32(&mut frame, crc);
    Ok(frame)
}

/// Decodes one unit frame and rejects any non-canonical encoding.
///
/// The check order is the error layering this module promises: frame, then
/// checksum, then structure, then canonicality, then budget.
///
/// # Errors
/// Returns the layered [`EditLogError`] of the first layer that rejects the
/// input, and [`EditLogError::Budget`] when the frame exceeds `budget`.
pub fn decode_record(bytes: &[u8], budget: EditLogBudget) -> Result<RecordedUnit, EditLogError> {
    let byte_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    if byte_len > budget.max_bytes {
        return Err(EditLogError::Budget {
            kind: EditLogBudgetKind::Bytes,
            limit: budget.max_bytes,
            requested: byte_len,
        });
    }
    if bytes.len() < EDIT_RECORD_HEADER_LEN + EDIT_RECORD_TRAILER_LEN {
        return Err(EditLogError::Truncated {
            offset: 0,
            needed: (EDIT_RECORD_HEADER_LEN + EDIT_RECORD_TRAILER_LEN).saturating_sub(bytes.len()),
        });
    }
    let mut magic = [0_u8; 4];
    magic.copy_from_slice(&bytes[..4]);
    if magic != EDIT_RECORD_MAGIC {
        return Err(EditLogError::BadMagic { found: magic });
    }
    let mut reader = Reader::new(&bytes[4..]);
    let version = reader.u16()?;
    if version != EDIT_RECORD_VERSION {
        return Err(EditLogError::UnsupportedVersion {
            found: version,
            supported: EDIT_RECORD_VERSION,
        });
    }
    let flags = reader.u16()?;
    if flags != 0 {
        return Err(EditLogError::NonZeroReserved { offset: 6 });
    }
    let unit_id = reader.u64()?;
    let op_count = reader.u32()? as usize;
    let body_len = reader.u32()? as usize;
    let body_start = 4 + reader.offset;
    let body_end = body_start
        .checked_add(body_len)
        .ok_or(EditLogError::LengthOverflow {
            requested: u64::MAX,
        })?;
    if body_end + EDIT_RECORD_TRAILER_LEN != bytes.len() {
        return Err(EditLogError::LengthMismatch {
            declared: body_len,
            actual: bytes
                .len()
                .saturating_sub(body_start)
                .saturating_sub(EDIT_RECORD_TRAILER_LEN),
        });
    }
    let expected = read_checksum(&bytes[body_end..])?;
    let actual = checksum32(&bytes[..body_end]);
    if expected != actual {
        return Err(EditLogError::ChecksumMismatch { expected, actual });
    }
    if op_count == 0 {
        return Err(EditLogError::EmptyRecord);
    }
    let mut body_reader = Reader::new(&bytes[body_start..body_end]);
    let mut ops = Vec::with_capacity(op_count.min(1024));
    for _ in 0..op_count {
        ops.push(EditOp::decode(&mut body_reader)?);
    }
    if !body_reader.is_empty() {
        return Err(EditLogError::TrailingBytes {
            bytes: body_end - body_start - body_reader.offset,
        });
    }
    let unit = RecordedUnit::new(unit_id, ops)?;
    let work = unit.work();
    if work > budget.max_work {
        return Err(EditLogError::Budget {
            kind: EditLogBudgetKind::Work,
            limit: budget.max_work,
            requested: work,
        });
    }
    let canonical = encode_record(&unit)?;
    if canonical != bytes {
        let offset = canonical
            .iter()
            .zip(bytes.iter())
            .position(|(left, right)| left != right)
            .unwrap_or_else(|| canonical.len().min(bytes.len()));
        return Err(EditLogError::NonCanonical { offset });
    }
    Ok(unit)
}

fn read_checksum(bytes: &[u8]) -> Result<u32, EditLogError> {
    if bytes.len() != 4 {
        return Err(EditLogError::Truncated {
            offset: 0,
            needed: 4_usize.saturating_sub(bytes.len()),
        });
    }
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// Decodes a whole recorded stream, enforcing one budget across all records.
///
/// # Errors
/// Returns [`EditLogError::UnitOrder`] when unit ids do not strictly increase,
/// the layered decode error of the first bad frame, or
/// [`EditLogError::Budget`] when the stream exceeds `budget` in any dimension.
pub fn decode_records(
    bytes: &[u8],
    budget: EditLogBudget,
) -> Result<Vec<RecordedUnit>, EditLogError> {
    let mut units: Vec<RecordedUnit> = Vec::new();
    let mut offset = 0usize;
    let mut work = 0u64;
    while offset < bytes.len() {
        let remaining = &bytes[offset..];
        if remaining.len() < EDIT_RECORD_HEADER_LEN + EDIT_RECORD_TRAILER_LEN {
            return Err(EditLogError::Truncated {
                offset,
                needed: (EDIT_RECORD_HEADER_LEN + EDIT_RECORD_TRAILER_LEN)
                    .saturating_sub(remaining.len()),
            });
        }
        let frame_len = record_frame_len(remaining).map_err(|error| match error {
            EditLogError::Truncated {
                offset: inner,
                needed,
            } => EditLogError::Truncated {
                offset: offset + inner,
                needed,
            },
            other => other,
        })?;
        let unit = decode_record(&remaining[..frame_len], budget)?;
        if let Some(last) = units.last()
            && unit.unit_id() <= last.unit_id()
        {
            return Err(EditLogError::UnitOrder {
                unit: unit.unit_id(),
            });
        }
        let count = u64::try_from(units.len() + 1).unwrap_or(u64::MAX);
        if count > budget.max_units {
            return Err(EditLogError::Budget {
                kind: EditLogBudgetKind::Units,
                limit: budget.max_units,
                requested: count,
            });
        }
        work = work.saturating_add(unit.work());
        if work > budget.max_work {
            return Err(EditLogError::Budget {
                kind: EditLogBudgetKind::Work,
                limit: budget.max_work,
                requested: work,
            });
        }
        units.push(unit);
        offset += frame_len;
    }
    Ok(units)
}

/// Returns the length of the record frame that starts at `bytes[0]`.
///
/// This is what a segment reader needs to walk a stream one frame at a time
/// without decoding it: the declared body length plus the fixed head and tail.
///
/// # Errors
/// Returns [`EditLogError::BadMagic`] when the frame does not start with
/// [`EDIT_RECORD_MAGIC`] and [`EditLogError::Truncated`] when it is incomplete.
pub fn record_frame_len(bytes: &[u8]) -> Result<usize, EditLogError> {
    if bytes.len() < EDIT_RECORD_HEADER_LEN + EDIT_RECORD_TRAILER_LEN {
        return Err(EditLogError::Truncated {
            offset: 0,
            needed: (EDIT_RECORD_HEADER_LEN + EDIT_RECORD_TRAILER_LEN).saturating_sub(bytes.len()),
        });
    }
    let mut magic = [0_u8; 4];
    magic.copy_from_slice(&bytes[..4]);
    if magic != EDIT_RECORD_MAGIC {
        return Err(EditLogError::BadMagic { found: magic });
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != EDIT_RECORD_VERSION {
        return Err(EditLogError::UnsupportedVersion {
            found: version,
            supported: EDIT_RECORD_VERSION,
        });
    }
    let body_len = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as usize;
    let total = EDIT_RECORD_HEADER_LEN
        .checked_add(body_len)
        .and_then(|value| value.checked_add(EDIT_RECORD_TRAILER_LEN))
        .ok_or(EditLogError::LengthOverflow {
            requested: body_len as u64,
        })?;
    if total > bytes.len() {
        return Err(EditLogError::Truncated {
            offset: 0,
            needed: total - bytes.len(),
        });
    }
    Ok(total)
}

/// Appends units under a three-dimensional budget without ever writing past it.
///
/// Every push encodes first, checks all three dimensions against the *post-push*
/// totals, and only then extends the buffer — so a refused push leaves
/// `bytes()`, `units()` and `work()` exactly as they were. That is the
/// fail-closed guarantee the on-disk wiring depends on: a refused record costs
/// zero bytes on disk because the caller never sees a partial buffer to write.
#[derive(Debug)]
pub struct EditLogBuilder {
    budget: EditLogBudget,
    bytes: Vec<u8>,
    units: u64,
    work: u64,
}

impl EditLogBuilder {
    /// Creates an empty builder.
    #[must_use]
    pub fn new(budget: EditLogBudget) -> Self {
        Self {
            budget,
            bytes: Vec::new(),
            units: 0,
            work: 0,
        }
    }

    /// The configured budget.
    #[must_use]
    pub const fn budget(&self) -> EditLogBudget {
        self.budget
    }

    /// The bytes appended so far.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The number of units appended so far.
    #[must_use]
    pub const fn units(&self) -> u64 {
        self.units
    }

    /// The replay terms appended so far.
    #[must_use]
    pub const fn work(&self) -> u64 {
        self.work
    }

    /// Whether nothing was appended.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Appends one unit, or refuses without changing anything.
    ///
    /// # Errors
    /// Returns [`EditLogError::Budget`] naming the first exhausted dimension, in
    /// the fixed order units, bytes, work.
    pub fn push(&mut self, unit: &RecordedUnit) -> Result<(), EditLogError> {
        let frame = encode_record(unit)?;
        self.reserve(frame.len(), unit.work(), 1)?;
        self.bytes.extend_from_slice(&frame);
        self.units += 1;
        self.work += unit.work();
        Ok(())
    }

    /// Appends a whole batch, or refuses without changing anything.
    ///
    /// # Errors
    /// Returns the same errors as [`Self::push`], but only when the *entire*
    /// batch would fit: a half-written batch is never observable.
    pub fn push_all(&mut self, units: &[RecordedUnit]) -> Result<(), EditLogError> {
        if units.is_empty() {
            return Ok(());
        }
        let mut frames = Vec::new();
        let mut work = 0u64;
        for unit in units {
            frames.extend_from_slice(&encode_record(unit)?);
            work = work.saturating_add(unit.work());
        }
        let count = u64::try_from(units.len()).unwrap_or(u64::MAX);
        self.reserve(frames.len(), work, count)?;
        self.bytes.extend_from_slice(&frames);
        self.units = self.units.saturating_add(count);
        self.work = self.work.saturating_add(work);
        Ok(())
    }

    /// Checks all three dimensions against the post-push totals.
    fn reserve(&self, frame_bytes: usize, work: u64, count: u64) -> Result<(), EditLogError> {
        let units = self.units.saturating_add(count);
        if units > self.budget.max_units {
            return Err(EditLogError::Budget {
                kind: EditLogBudgetKind::Units,
                limit: self.budget.max_units,
                requested: units,
            });
        }
        let bytes = (self.bytes.len() as u64).saturating_add(frame_bytes as u64);
        if bytes > self.budget.max_bytes {
            return Err(EditLogError::Budget {
                kind: EditLogBudgetKind::Bytes,
                limit: self.budget.max_bytes,
                requested: bytes,
            });
        }
        let total_work = self.work.saturating_add(work);
        if total_work > self.budget.max_work {
            return Err(EditLogError::Budget {
                kind: EditLogBudgetKind::Work,
                limit: self.budget.max_work,
                requested: total_work,
            });
        }
        Ok(())
    }

    /// Consumes the builder and returns the recorded stream.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

/// The pure-data replay target: a canonical, totally ordered scene slot map.
///
/// Nothing here is an ECS handle: `instance`, `component` and `local` are stable
/// ids, which is why a replay can run in a fresh process and produce a state
/// that compares byte for byte with the one the live process held.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SceneEditState {
    values: BTreeMap<(u64, u64), Vec<u8>>,
    overrides: BTreeMap<u64, Vec<u8>>,
    instances: BTreeMap<u64, InstanceSeed>,
    anchors: BTreeMap<u64, u32>,
}

impl SceneEditState {
    /// Creates an empty state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The component bytes of one slot, if present.
    #[must_use]
    pub fn value(&self, instance: u64, component: u64) -> Option<&[u8]> {
        self.values.get(&(instance, component)).map(Vec::as_slice)
    }

    /// Every component-value slot, ascending by `(instance, component)`.
    ///
    /// The fold target is a `BTreeMap`, so this order is the map's own total
    /// order: two states holding the same slots iterate identically regardless of
    /// the order they were built in. Borrowing the bytes keeps a replay report
    /// free of copies; a caller that needs to keep them clones.
    pub fn values(&self) -> impl Iterator<Item = (u64, u64, &[u8])> {
        self.values
            .iter()
            .map(|(&(instance, component), bytes)| (instance, component, bytes.as_slice()))
    }

    /// The override-set bytes of one instance, if present.
    #[must_use]
    pub fn overrides(&self, instance: u64) -> Option<&[u8]> {
        self.overrides.get(&instance).map(Vec::as_slice)
    }

    /// The recorded seed of one instance, if present.
    #[must_use]
    pub fn instance(&self, local: u64) -> Option<InstanceSeed> {
        self.instances.get(&local).copied()
    }

    /// The variant anchor of one instance, if present.
    #[must_use]
    pub fn anchor(&self, instance: u64) -> Option<u32> {
        self.anchors.get(&instance).copied()
    }

    /// The number of populated component slots.
    #[must_use]
    pub fn value_count(&self) -> usize {
        self.values.len()
    }

    /// The number of populated override sets.
    #[must_use]
    pub fn override_count(&self) -> usize {
        self.overrides.len()
    }

    /// The number of resident instances.
    #[must_use]
    pub fn instance_count(&self) -> usize {
        self.instances.len()
    }

    /// The number of populated anchors.
    #[must_use]
    pub fn anchor_count(&self) -> usize {
        self.anchors.len()
    }

    /// Whether every map is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
            && self.overrides.is_empty()
            && self.instances.is_empty()
            && self.anchors.is_empty()
    }

    /// Applies one op's forward side.
    pub fn apply(&mut self, op: &EditOp) {
        self.apply_side(op, true);
    }

    /// Applies one op's inverse side: the recorded undo, not a re-derivation.
    pub fn apply_inverse(&mut self, op: &EditOp) {
        self.apply_side(op, false);
    }

    /// Applies an op in the given direction.
    fn apply_side(&mut self, op: &EditOp, forward: bool) {
        match op {
            EditOp::Value {
                instance,
                component,
                forward: forward_bytes,
                inverse,
            } => {
                let payload = if forward { forward_bytes } else { inverse };
                match payload {
                    None => {
                        self.values.remove(&(*instance, *component));
                    }
                    Some(bytes) => {
                        self.values.insert((*instance, *component), bytes.clone());
                    }
                }
            }
            EditOp::Overrides {
                instance,
                forward: forward_bytes,
                inverse,
            } => {
                let payload = if forward { forward_bytes } else { inverse };
                match payload {
                    None => {
                        self.overrides.remove(instance);
                    }
                    Some(bytes) => {
                        self.overrides.insert(*instance, bytes.clone());
                    }
                }
            }
            EditOp::Instances {
                forward: forward_delta,
                inverse,
            } => {
                let delta = if forward { forward_delta } else { inverse };
                // Removals run first so that a delta that both frees and
                // reuses a local id (a delete plus an insert in one unit) lands
                // on the added seed rather than the removed one.
                for local in &delta.removed {
                    self.instances.remove(local);
                }
                for seed in &delta.added {
                    self.instances.insert(seed.local, *seed);
                }
            }
            EditOp::Anchor {
                instance,
                forward: forward_variant,
                inverse,
            } => {
                let variant = if forward { forward_variant } else { inverse };
                match variant {
                    None => {
                        self.anchors.remove(instance);
                    }
                    Some(inner) => {
                        self.anchors.insert(*instance, *inner);
                    }
                }
            }
        }
    }

    /// Encodes the state canonically.
    ///
    /// The encoding is a function of the value: `BTreeMap` iteration is key
    /// order, and every map is emitted with an explicit count.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut buffer = Vec::new();
        buffer.extend_from_slice(&EDIT_STATE_MAGIC);
        put_u16(&mut buffer, EDIT_STATE_VERSION);
        put_u16(&mut buffer, 0);
        put_u32(&mut buffer, self.values.len() as u32);
        for ((instance, component), bytes) in &self.values {
            put_u64(&mut buffer, *instance);
            put_u64(&mut buffer, *component);
            // The length is infallible for any in-memory payload this crate can
            // build, and a truncated length would be caught by the round-trip
            // check in `decode_state`.
            put_u32(&mut buffer, bytes.len() as u32);
            buffer.extend_from_slice(bytes);
        }
        put_u32(&mut buffer, self.overrides.len() as u32);
        for (instance, bytes) in &self.overrides {
            put_u64(&mut buffer, *instance);
            put_u32(&mut buffer, bytes.len() as u32);
            buffer.extend_from_slice(bytes);
        }
        put_u32(&mut buffer, self.instances.len() as u32);
        for seed in self.instances.values() {
            seed.encode(&mut buffer);
        }
        put_u32(&mut buffer, self.anchors.len() as u32);
        for (instance, variant) in &self.anchors {
            put_u64(&mut buffer, *instance);
            put_u32(&mut buffer, *variant);
        }
        buffer
    }

    /// Decodes a canonical state encoding.
    ///
    /// # Errors
    /// Returns the layered [`EditLogError`] of the first rejecting layer, and
    /// [`EditLogError::NonCanonical`] when the input is not the unique encoding
    /// of the value it decodes to.
    pub fn decode(bytes: &[u8]) -> Result<Self, EditLogError> {
        if bytes.len() < 12 {
            return Err(EditLogError::Truncated {
                offset: 0,
                needed: 12_usize.saturating_sub(bytes.len()),
            });
        }
        let mut magic = [0_u8; 4];
        magic.copy_from_slice(&bytes[..4]);
        if magic != EDIT_STATE_MAGIC {
            return Err(EditLogError::BadMagic { found: magic });
        }
        let mut reader = Reader::new(&bytes[4..]);
        let version = reader.u16()?;
        if version != EDIT_STATE_VERSION {
            return Err(EditLogError::UnsupportedVersion {
                found: version,
                supported: EDIT_STATE_VERSION,
            });
        }
        if reader.u16()? != 0 {
            return Err(EditLogError::NonZeroReserved { offset: 6 });
        }
        let mut state = Self::new();
        let values = reader.u32()? as usize;
        for _ in 0..values {
            let instance = reader.u64()?;
            let component = reader.u64()?;
            let len = reader.u32()? as usize;
            let payload = reader.take(len)?.to_vec();
            state.values.insert((instance, component), payload);
        }
        let overrides = reader.u32()? as usize;
        for _ in 0..overrides {
            let instance = reader.u64()?;
            let len = reader.u32()? as usize;
            let payload = reader.take(len)?.to_vec();
            state.overrides.insert(instance, payload);
        }
        let instances = reader.u32()? as usize;
        for _ in 0..instances {
            let seed = InstanceSeed::decode(&mut reader)?;
            state.instances.insert(seed.local, seed);
        }
        let anchors = reader.u32()? as usize;
        for _ in 0..anchors {
            let instance = reader.u64()?;
            let variant = reader.u32()?;
            state.anchors.insert(instance, variant);
        }
        if !reader.is_empty() {
            return Err(EditLogError::TrailingBytes {
                bytes: bytes.len() - 4 - reader.offset,
            });
        }
        let canonical = state.encode();
        if canonical != bytes {
            let offset = canonical
                .iter()
                .zip(bytes.iter())
                .position(|(left, right)| left != right)
                .unwrap_or_else(|| canonical.len().min(bytes.len()));
            return Err(EditLogError::NonCanonical { offset });
        }
        Ok(state)
    }
}

/// Replays a recorded sequence onto `baseline`, forward.
///
/// The fold is independent of [`crate::edit_history`]: it applies the recorded
/// forward sides in unit order and op order, so it is a different path from
/// running the journal's closures and from running the recorded inverses.
/// Replaying a complete log produced by a live journal onto the pre-edit
/// baseline reproduces the live state byte for byte.
///
/// # Errors
/// Returns [`EditLogError::UnitOrder`] when unit ids do not strictly increase.
pub fn replay(
    baseline: &SceneEditState,
    units: &[RecordedUnit],
) -> Result<SceneEditState, EditLogError> {
    check_unit_order(units)?;
    let mut state = baseline.clone();
    for unit in units {
        for op in unit.ops() {
            state.apply(op);
        }
    }
    Ok(state)
}

/// Rewinds a recorded sequence: the recorded inverses, newest unit first.
///
/// Rewinding a complete log from the post-edit state reproduces the baseline.
/// This is *not* how replay works — replay never consults an inverse — but it is
/// the property that proves the inverse halves of the records are faithful.
///
/// # Errors
/// Returns [`EditLogError::UnitOrder`] when unit ids do not strictly increase.
pub fn rewind(
    state: &SceneEditState,
    units: &[RecordedUnit],
) -> Result<SceneEditState, EditLogError> {
    check_unit_order(units)?;
    let mut state = state.clone();
    for unit in units.iter().rev() {
        for op in unit.ops().iter().rev() {
            state.apply_inverse(op);
        }
    }
    Ok(state)
}

/// Requires unit ids to strictly increase, which is what makes a log a history.
fn check_unit_order(units: &[RecordedUnit]) -> Result<(), EditLogError> {
    let mut previous: Option<u64> = None;
    for unit in units {
        if let Some(last) = previous
            && unit.unit_id() <= last
        {
            return Err(EditLogError::UnitOrder {
                unit: unit.unit_id(),
            });
        }
        previous = Some(unit.unit_id());
    }
    Ok(())
}
