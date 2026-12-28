//! Replayable, deterministic material state graph.
//!
//! Wetness, snow, ice, oxidation, wear and damage are authored as a state
//! graph over one material instance: the graph is versioned, serializable,
//! undoable and deterministically replayable, and it bakes the channels the
//! runtime modulates.
//!
//! # Model
//!
//! A graph owns a [`MaterialStateValues`] *base* and an ordered list of
//! [`MaterialStateKey`] samples. Time is an **absolute monotonic timestamp in
//! milliseconds** ([`MaterialStateKey::time_ms`], `u64`). Integer time removes
//! the last source of authoring ambiguity: key ordering, duplicate detection
//! and delta identity are exact comparisons, never floating-point ones.
//!
//! [`MaterialStateGraph::sample_at`] evaluates the graph:
//!
//! * no keys, or a time before the first key → the base values (the graph holds
//!   the base pose until the first authored key, a documented step);
//! * a time at or past the last key → the last key's values;
//! * otherwise the two bracketing keys are linearly interpolated with a
//!   normalized `f32` parameter.
//!
//! # Determinism
//!
//! Sampling, baking, hashing and serialization only use IEEE-754 `f32`
//! addition, subtraction, multiplication and division, `u64`/`f32` conversions
//! and raw bit copies. No transcendental function, no fused multiply-add, no
//! hasher with randomized state, no native-endian write and no iteration order
//! that depends on pointer identity is involved. The same graph sampled at the
//! same time therefore produces bit-identical bytes on every platform, and two
//! instances that replay the same edit sequence produce the same
//! [`MaterialStateGraph::content_hash`].
//!
//! Non-finite values are rejected at every entry point, so a graph can never
//! carry a `NaN` payload (this is what makes the FNV hash well defined).

use alloc::{string::String, vec::Vec};
use core::fmt;

/// Maximum number of keyframes a graph can hold.
pub const MAX_STATE_KEYS: usize = 4096;

/// Maximum length of a state graph name in UTF-8 bytes.
pub const MAX_STATE_NAME_BYTES: usize = 96;

/// Maximum number of entries retained in the undo (and redo) log.
///
/// The log is bounded so a long editing session cannot grow without limit;
/// the oldest entries are discarded first.
pub const MAX_EDIT_LOG: usize = 1024;

/// Number of stable state kinds; also the arity of a dense value block.
pub const MATERIAL_STATE_KIND_COUNT: usize = 9;

/// Lowest accepted `Temperature` value in degrees Celsius (absolute zero).
pub const MIN_TEMPERATURE_C: f32 = -273.15;

/// Highest accepted `Temperature` value in degrees Celsius.
///
/// The upper bound is a validation guard, not a physical claim: it rejects
/// obviously broken authoring data (for example a `1e9` placeholder) while
/// staying far above any plausible rendered surface temperature.
pub const MAX_TEMPERATURE_C: f32 = 10_000.0;

/// Format version of the binary graph encoding ([`MaterialStateGraph::to_bytes`]).
pub const STATE_GRAPH_FORMAT_VERSION: u8 = 1;

/// Format version of the binary delta encoding ([`MaterialStateDelta::to_bytes`]).
pub const STATE_DELTA_FORMAT_VERSION: u8 = 1;

// -------------------------------------------------------------------------
// Kinds
// -------------------------------------------------------------------------

/// Stable state category. The numeric tag is part of the wire format.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(u8)]
pub enum MaterialStateKind {
    /// Liquid or condensed water on the surface, normalized `[0, 1]`.
    Wetness = 0,
    /// Snow accumulation, normalized `[0, 1]`.
    Snow = 1,
    /// Ice crust, normalized `[0, 1]`.
    Ice = 2,
    /// Oxide scale (rust, magnetite), normalized `[0, 1]`.
    Oxidation = 3,
    /// Dust, soot and grime layer, normalized `[0, 1]`.
    Contamination = 4,
    /// Surface temperature in degrees Celsius, `[-273.15, 10000]`.
    Temperature = 5,
    /// Collection of micro-scratches, normalized `[0, 1]`.
    Scratches = 6,
    /// Abrasive wear of the authored finish, normalized `[0, 1]`.
    Wear = 7,
    /// Structural damage (cracks, chipping), normalized `[0, 1]`.
    Damage = 8,
}

impl MaterialStateKind {
    /// Every kind in canonical (tag) order.
    pub const ALL: [Self; MATERIAL_STATE_KIND_COUNT] = [
        Self::Wetness,
        Self::Snow,
        Self::Ice,
        Self::Oxidation,
        Self::Contamination,
        Self::Temperature,
        Self::Scratches,
        Self::Wear,
        Self::Damage,
    ];

    /// Stable numeric tag used by the dense value block and the wire format.
    #[must_use]
    pub const fn tag(self) -> u8 {
        self as u8
    }

    /// Whether the kind is a normalized `[0, 1]` quantity.
    ///
    /// `Temperature` is the single non-normalized kind: it is an absolute
    /// physical quantity in degrees Celsius.
    #[must_use]
    pub const fn is_normalized(self) -> bool {
        !matches!(self, Self::Temperature)
    }

    /// Accepted value range of the kind, inclusive.
    #[must_use]
    pub const fn range(self) -> (f32, f32) {
        if self.is_normalized() {
            (0.0, 1.0)
        } else {
            (MIN_TEMPERATURE_C, MAX_TEMPERATURE_C)
        }
    }

    /// Stable, human-readable name (also used in error messages).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Wetness => "wetness",
            Self::Snow => "snow",
            Self::Ice => "ice",
            Self::Oxidation => "oxidation",
            Self::Contamination => "contamination",
            Self::Temperature => "temperature",
            Self::Scratches => "scratches",
            Self::Wear => "wear",
            Self::Damage => "damage",
        }
    }

    /// Decode a wire tag, rejecting unknown categories.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialStateError::UnknownKind`] for any tag above
    /// [`MaterialStateKind::Damage`].
    pub const fn from_tag(tag: u8) -> Result<Self, MaterialStateError> {
        match tag {
            0 => Ok(Self::Wetness),
            1 => Ok(Self::Snow),
            2 => Ok(Self::Ice),
            3 => Ok(Self::Oxidation),
            4 => Ok(Self::Contamination),
            5 => Ok(Self::Temperature),
            6 => Ok(Self::Scratches),
            7 => Ok(Self::Wear),
            8 => Ok(Self::Damage),
            other => Err(MaterialStateError::UnknownKind(other)),
        }
    }
}

// -------------------------------------------------------------------------
// Errors
// -------------------------------------------------------------------------

/// Stable, comparable failure modes of the state graph.
///
/// Every variant is deterministic for its input: the same malformed payload
/// always produces the same variant, which lets tests, editors and network
/// peers match on errors instead of parsing messages.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MaterialStateError {
    /// The name exceeds [`MAX_STATE_NAME_BYTES`].
    NameTooLong {
        /// Actual length in bytes.
        len: usize,
        /// Permitted maximum.
        max: usize,
    },
    /// A value was `NaN` or infinite and was rejected.
    NonFiniteValue {
        /// Category the value belongs to.
        kind: MaterialStateKind,
        /// Raw `f32` bits of the rejected value.
        value_bits: u32,
    },
    /// A value was finite but outside the kind's accepted range.
    ValueOutOfRange {
        /// Category the value belongs to.
        kind: MaterialStateKind,
        /// Raw `f32` bits of the rejected value.
        value_bits: u32,
    },
    /// An edit would break the strictly increasing key time invariant.
    TimeNotIncreasing {
        /// Time of the preceding key.
        previous: u64,
        /// Time the edit tried to insert.
        incoming: u64,
    },
    /// An edit would create a second key at the same time.
    DuplicateTime {
        /// Colliding timestamp in milliseconds.
        time_ms: u64,
    },
    /// The edit would exceed [`MAX_STATE_KEYS`].
    KeyLimitExceeded {
        /// Resulting key count.
        count: usize,
        /// Permitted maximum.
        max: usize,
    },
    /// A wire tag does not denote a known [`MaterialStateKind`].
    UnknownKind(u8),
    /// A sparse value list named the same kind twice.
    DuplicateKind {
        /// Kind that appeared twice.
        kind: MaterialStateKind,
    },
    /// Text bytes (name) were not valid UTF-8.
    InvalidText {
        /// Byte offset of the first invalid sequence.
        offset: usize,
    },
    /// A presence flag in the delta encoding was neither `0` nor `1`.
    MalformedFlag {
        /// Byte offset of the offending flag.
        offset: usize,
    },
    /// The payload ended before the declared structure was complete.
    Truncated {
        /// Bytes the reader still needed.
        needed: usize,
        /// Bytes actually left.
        available: usize,
    },
    /// The payload declares an unsupported format version.
    UnsupportedVersion {
        /// Version found in the payload.
        found: u8,
        /// Version this build writes and accepts.
        expected: u8,
    },
    /// The payload carries bytes after the described structure.
    TrailingBytes {
        /// Bytes left after decoding.
        remaining: usize,
    },
    /// An edit referenced a key time that does not exist.
    KeyNotFound {
        /// Missing timestamp in milliseconds.
        time_ms: u64,
    },
    /// [`MaterialStateGraph::undo`] was called with an empty undo log.
    UndoLogEmpty,
    /// [`MaterialStateGraph::redo`] was called with an empty redo log.
    RedoLogEmpty,
    /// A delta listed the same removed time twice or out of order.
    DeltaNotCanonical {
        /// Offending timestamp in milliseconds.
        time_ms: u64,
    },
}

impl fmt::Display for MaterialStateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NameTooLong { len, max } => {
                write!(f, "state graph name is {len} bytes, limit is {max}")
            }
            Self::NonFiniteValue { kind, value_bits } => write!(
                f,
                "{} value is not finite (bits 0x{value_bits:08x})",
                kind.name()
            ),
            Self::ValueOutOfRange { kind, value_bits } => {
                let value = f32::from_bits(value_bits);
                let (low, high) = kind.range();
                write!(
                    f,
                    "{} value {value} is outside [{low}, {high}]",
                    kind.name()
                )
            }
            Self::TimeNotIncreasing { previous, incoming } => write!(
                f,
                "key time {incoming} ms does not increase past {previous} ms"
            ),
            Self::DuplicateTime { time_ms } => {
                write!(f, "a key already exists at {time_ms} ms")
            }
            Self::KeyLimitExceeded { count, max } => {
                write!(f, "{count} keys requested, limit is {max}")
            }
            Self::UnknownKind(tag) => write!(f, "unknown material state kind tag {tag}"),
            Self::DuplicateKind { kind } => {
                write!(f, "{} appears twice in the sparse value list", kind.name())
            }
            Self::MalformedFlag { offset } => {
                write!(f, "presence flag at byte {offset} is not 0 or 1")
            }
            Self::InvalidText { offset } => {
                write!(f, "text payload is not UTF-8 at byte {offset}")
            }
            Self::Truncated { needed, available } => {
                write!(f, "payload truncated: need {needed} bytes, {available} left")
            }
            Self::UnsupportedVersion { found, expected } => {
                write!(f, "format version {found}, expected {expected}")
            }
            Self::TrailingBytes { remaining } => {
                write!(f, "{remaining} trailing bytes after the decoded graph")
            }
            Self::KeyNotFound { time_ms } => write!(f, "no key at {time_ms} ms"),
            Self::UndoLogEmpty => f.write_str("undo log is empty"),
            Self::RedoLogEmpty => f.write_str("redo log is empty"),
            Self::DeltaNotCanonical { time_ms } => write!(
                f,
                "delta removal list is not strictly increasing (at {time_ms} ms)"
            ),
        }
    }
}

impl core::error::Error for MaterialStateError {}

// -------------------------------------------------------------------------
// Values
// -------------------------------------------------------------------------

/// One sparse state parameter: a category and its value.
///
/// The sparse form is the authoring/network shape. Runtime sampling uses the
/// dense, fixed-arity [`MaterialStateValues`], which cannot be missing a kind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialStateValue {
    /// Category of the parameter.
    pub kind: MaterialStateKind,
    /// Normalized `[0, 1]` value, or degrees Celsius for `Temperature`.
    pub value: f32,
}

impl MaterialStateValue {
    /// Construct a sparse value without validating it.
    ///
    /// Use [`MaterialStateValues::from_sparse`] (or the graph mutators) to
    /// obtain the checked form; this constructor exists so callers can build
    /// literals for tests and tables.
    #[must_use]
    pub const fn new(kind: MaterialStateKind, value: f32) -> Self {
        Self { kind, value }
    }
}

/// Canonicalize one value: reject non-finite input, clamp the zero sign.
///
/// `-0.0` is folded to `+0.0` so that two numerically equal authoring paths can
/// never hash or serialize differently.
fn canonical_value(kind: MaterialStateKind, value: f32) -> Result<f32, MaterialStateError> {
    if !value.is_finite() {
        return Err(MaterialStateError::NonFiniteValue {
            kind,
            value_bits: value.to_bits(),
        });
    }
    let (low, high) = kind.range();
    if value < low || value > high {
        return Err(MaterialStateError::ValueOutOfRange {
            kind,
            value_bits: value.to_bits(),
        });
    }
    Ok(if value == 0.0 { 0.0 } else { value })
}

/// Dense state block: exactly one value per [`MaterialStateKind`].
///
/// The block is `Copy` and always valid: every constructor rejects non-finite
/// and out-of-range values, so downstream sampling and baking never re-validate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialStateValues {
    values: [f32; MATERIAL_STATE_KIND_COUNT],
}

impl Default for MaterialStateValues {
    /// All kinds at `0.0`.
    ///
    /// `0.0` °C is the water freezing point, which is the neutral reference
    /// temperature of the phase gate in [`bake_channels`]: a default graph is
    /// dry, clean, undamaged and at the melting point.
    fn default() -> Self {
        Self {
            values: [0.0; MATERIAL_STATE_KIND_COUNT],
        }
    }
}

impl MaterialStateValues {
    /// Build a dense block from a dense array, validating every component.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialStateError::NonFiniteValue`] or
    /// [`MaterialStateError::ValueOutOfRange`] for the first offending kind in
    /// canonical order.
    pub fn from_array(values: [f32; MATERIAL_STATE_KIND_COUNT]) -> Result<Self, MaterialStateError> {
        let mut out = [0.0_f32; MATERIAL_STATE_KIND_COUNT];
        for (slot, kind) in out.iter_mut().zip(MaterialStateKind::ALL) {
            *slot = canonical_value(kind, values[kind.tag() as usize])?;
        }
        Ok(Self { values: out })
    }

    /// Build a dense block from a sparse list, defaulting absent kinds to `0.0`.
    ///
    /// # Errors
    ///
    /// * [`MaterialStateError::DuplicateKind`] when a kind appears twice;
    /// * value validation errors as in [`Self::from_array`].
    pub fn from_sparse(values: &[MaterialStateValue]) -> Result<Self, MaterialStateError> {
        let mut out = [0.0_f32; MATERIAL_STATE_KIND_COUNT];
        let mut seen = [false; MATERIAL_STATE_KIND_COUNT];
        for entry in values {
            let tag = entry.kind.tag() as usize;
            if seen[tag] {
                return Err(MaterialStateError::DuplicateKind { kind: entry.kind });
            }
            seen[tag] = true;
            out[tag] = canonical_value(entry.kind, entry.value)?;
        }
        Ok(Self { values: out })
    }

    /// Expand the block into canonical (tag-ordered) sparse values.
    #[must_use]
    pub fn to_sparse(self) -> Vec<MaterialStateValue> {
        MaterialStateKind::ALL
            .into_iter()
            .map(|kind| MaterialStateValue::new(kind, self.values[kind.tag() as usize]))
            .collect()
    }

    /// Read one kind.
    #[must_use]
    pub fn get(self, kind: MaterialStateKind) -> f32 {
        self.values[kind.tag() as usize]
    }

    /// Write one kind, validating the new value.
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Self::from_array`]; the block is
    /// left untouched on failure.
    pub fn set(&mut self, kind: MaterialStateKind, value: f32) -> Result<(), MaterialStateError> {
        let value = canonical_value(kind, value)?;
        self.values[kind.tag() as usize] = value;
        Ok(())
    }

    /// Borrow the dense block in canonical order.
    #[must_use]
    pub const fn as_array(&self) -> &[f32; MATERIAL_STATE_KIND_COUNT] {
        &self.values
    }

    /// Copy the dense block in canonical order.
    #[must_use]
    pub const fn to_array(self) -> [f32; MATERIAL_STATE_KIND_COUNT] {
        self.values
    }
}

// -------------------------------------------------------------------------
// Keyframes
// -------------------------------------------------------------------------

/// One authored keyframe: an absolute time and a full state block.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialStateKey {
    /// Absolute timestamp in milliseconds since the material's time origin.
    pub time_ms: u64,
    /// State values held at exactly `time_ms`.
    pub values: MaterialStateValues,
}

impl MaterialStateKey {
    /// Build a keyframe from a validated dense block.
    #[must_use]
    pub const fn new(time_ms: u64, values: MaterialStateValues) -> Self {
        Self { time_ms, values }
    }

    /// Build a keyframe from a sparse list (absent kinds default to `0.0`).
    ///
    /// # Errors
    ///
    /// Propagates [`MaterialStateValues::from_sparse`] failures.
    pub fn from_sparse(
        time_ms: u64,
        values: &[MaterialStateValue],
    ) -> Result<Self, MaterialStateError> {
        Ok(Self {
            time_ms,
            values: MaterialStateValues::from_sparse(values)?,
        })
    }
}

// -------------------------------------------------------------------------
// Sampling helper
// -------------------------------------------------------------------------

/// Interpolate one `f32` pair with the normalized parameter `alpha`.
///
/// Uses the monotone form `a + (b - a) * alpha` and returns both endpoints
/// exactly when `alpha` is exactly `0.0` or `1.0`, so interpolation never
/// introduces drift at a key time.
fn lerp_f32(a: f32, b: f32, alpha: f32) -> f32 {
    if alpha == 0.0 {
        return a;
    }
    if alpha == 1.0 {
        return b;
    }
    a + (b - a) * alpha
}

impl MaterialStateGraph {
    /// Evaluate the graph at `time_ms`.
    ///
    /// The result is a pure function of `(self, time_ms)`:
    ///
    /// * empty graph or `time_ms` before the first key → [`Self::base`];
    /// * at or after the last key → the last key's block;
    /// * otherwise linear interpolation between the two bracketing keys with
    ///   `alpha = (t - t0) as f32 / (t1 - t0) as f32`.
    ///
    /// Only `f32` add/subtract/multiply/divide and integer→`f32` conversions
    /// are used, so the bit pattern is platform independent.
    #[must_use]
    pub fn sample_at(&self, time_ms: u64) -> MaterialStateValues {
        let Some(first) = self.keys.first() else {
            return self.base;
        };
        if time_ms < first.time_ms {
            return self.base;
        }
        // Index of the first key strictly later than `time_ms`.
        let next = self.keys.partition_point(|key| key.time_ms <= time_ms);
        let left = &self.keys[next - 1];
        if next == self.keys.len() {
            return left.values;
        }
        let right = &self.keys[next];
        let span = (right.time_ms - left.time_ms) as f32;
        let alpha = (time_ms - left.time_ms) as f32 / span;
        let mut out = [0.0_f32; MATERIAL_STATE_KIND_COUNT];
        for (index, slot) in out.iter_mut().enumerate() {
            *slot = lerp_f32(left.values.values[index], right.values.values[index], alpha);
        }
        MaterialStateValues { values: out }
    }
}

// -------------------------------------------------------------------------
// Edits
// -------------------------------------------------------------------------

/// One replayable mutation of a state graph.
///
/// Every variant is fully described by value (no external handles, no
/// closures), so an edit sequence can be logged, serialized by the caller and
/// replayed on another instance with identical results.
#[derive(Clone, Debug, PartialEq)]
pub enum MaterialStateEdit {
    /// Replace the base pose.
    SetBase(MaterialStateValues),
    /// Append a keyframe; the time must be strictly greater than the last key.
    PushKey(MaterialStateKey),
    /// Insert a keyframe at its sorted position, rejecting colliding times.
    InsertKey(MaterialStateKey),
    /// Remove the keyframe at `time_ms`.
    RemoveKey {
        /// Timestamp of the keyframe to remove.
        time_ms: u64,
    },
    /// Rename the graph.
    Rename(String),
}

/// Forward edit plus the edit that exactly reverts it.
#[derive(Clone, Debug)]
struct EditLogEntry {
    forward: MaterialStateEdit,
    inverse: MaterialStateEdit,
}

// -------------------------------------------------------------------------
// Graph
// -------------------------------------------------------------------------

/// Versioned, replayable material state graph.
///
/// Construct with [`Self::new`], author through the edit API, and consume
/// through [`Self::sample_at`] plus [`bake_channels`].
#[derive(Clone, Debug)]
pub struct MaterialStateGraph {
    name: String,
    base: MaterialStateValues,
    keys: Vec<MaterialStateKey>,
    revision: u64,
    undo: Vec<EditLogEntry>,
    redo: Vec<EditLogEntry>,
}

impl MaterialStateGraph {
    /// Create an empty graph with the default (dry, undamaged) base pose.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialStateError::NameTooLong`] when `name` exceeds
    /// [`MAX_STATE_NAME_BYTES`]. The name may be empty: unnamed instances are
    /// legal and serialize as a zero-length name.
    pub fn new(name: impl Into<String>) -> Result<Self, MaterialStateError> {
        let name = name.into();
        validate_name(&name)?;
        Ok(Self {
            name,
            base: MaterialStateValues::default(),
            keys: Vec::new(),
            revision: 0,
            undo: Vec::new(),
            redo: Vec::new(),
        })
    }

    /// Graph name used for editor identity and diagnostics.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Base pose, evaluated before the first key.
    #[must_use]
    pub fn base(&self) -> MaterialStateValues {
        self.base
    }

    /// Keyframes in strictly increasing time order.
    #[must_use]
    pub fn keys(&self) -> &[MaterialStateKey] {
        &self.keys
    }

    /// Monotonic revision counter.
    ///
    /// Incremented by every successful mutation (edit, undo, redo, delta
    /// application) and persisted by [`Self::to_bytes`]. It is **not** part of
    /// [`Self::content_hash`]: the hash describes the material state, not how
    /// many edits produced it.
    #[must_use]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Number of entries currently available to [`Self::undo`].
    #[must_use]
    pub fn undo_depth(&self) -> usize {
        self.undo.len()
    }

    /// Number of entries currently available to [`Self::redo`].
    #[must_use]
    pub fn redo_depth(&self) -> usize {
        self.redo.len()
    }

    /// Whether [`Self::undo`] would succeed.
    #[must_use]
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    /// Whether [`Self::redo`] would succeed.
    #[must_use]
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    /// Re-check every invariant of the graph.
    ///
    /// Construction, edits and decoding already enforce these, so a failure
    /// here indicates a corrupted instance rather than user input. The first
    /// violation in canonical order is reported.
    ///
    /// # Errors
    ///
    /// Name length, value range/finiteness, key count or key ordering errors.
    pub fn validate(&self) -> Result<(), MaterialStateError> {
        validate_name(&self.name)?;
        for kind in MaterialStateKind::ALL {
            canonical_value(kind, self.base.get(kind))?;
        }
        if self.keys.len() > MAX_STATE_KEYS {
            return Err(MaterialStateError::KeyLimitExceeded {
                count: self.keys.len(),
                max: MAX_STATE_KEYS,
            });
        }
        let mut previous: Option<u64> = None;
        for key in &self.keys {
            if let Some(previous) = previous {
                if key.time_ms == previous {
                    return Err(MaterialStateError::DuplicateTime {
                        time_ms: key.time_ms,
                    });
                }
                if key.time_ms < previous {
                    return Err(MaterialStateError::TimeNotIncreasing {
                        previous,
                        incoming: key.time_ms,
                    });
                }
            }
            previous = Some(key.time_ms);
            for kind in MaterialStateKind::ALL {
                canonical_value(kind, key.values.get(kind))?;
            }
        }
        Ok(())
    }

    /// Record and apply `edit`.
    ///
    /// The call is transactional: on `Err` neither the content, the revision
    /// nor the edit log changed.
    ///
    /// # Errors
    ///
    /// * [`MaterialStateError::NameTooLong`] for [`MaterialStateEdit::Rename`];
    /// * [`MaterialStateError::DuplicateTime`] when a key already exists at the
    ///   edited time;
    /// * [`MaterialStateError::TimeNotIncreasing`] when
    ///   [`MaterialStateEdit::PushKey`] does not advance past the last key;
    /// * [`MaterialStateError::KeyLimitExceeded`] when the graph already holds
    ///   [`MAX_STATE_KEYS`] keys;
    /// * [`MaterialStateError::KeyNotFound`] when removing a missing key.
    pub fn apply(&mut self, edit: &MaterialStateEdit) -> Result<u64, MaterialStateError> {
        let inverse = self.preview_inverse(edit)?;
        self.apply_checked(edit)?;
        self.push_log(EditLogEntry {
            forward: edit.clone(),
            inverse,
        });
        Ok(self.bump_revision())
    }

    /// Replace the base pose. Equivalent to
    /// [`Self::apply`]`(`[`MaterialStateEdit::SetBase`]`(values))`.
    ///
    /// # Errors
    ///
    /// As [`Self::apply`].
    pub fn set_base(&mut self, values: MaterialStateValues) -> Result<u64, MaterialStateError> {
        self.apply(&MaterialStateEdit::SetBase(values))
    }

    /// Append a keyframe. The time must strictly increase.
    ///
    /// # Errors
    ///
    /// As [`Self::apply`].
    pub fn push_key(&mut self, key: MaterialStateKey) -> Result<u64, MaterialStateError> {
        self.apply(&MaterialStateEdit::PushKey(key))
    }

    /// Remove the keyframe at `time_ms`.
    ///
    /// # Errors
    ///
    /// As [`Self::apply`].
    pub fn remove_key(&mut self, time_ms: u64) -> Result<u64, MaterialStateError> {
        self.apply(&MaterialStateEdit::RemoveKey { time_ms })
    }

    /// Undo the most recent logged edit.
    ///
    /// # Errors
    ///
    /// [`MaterialStateError::UndoLogEmpty`] when there is nothing to undo.
    pub fn undo(&mut self) -> Result<u64, MaterialStateError> {
        let Some(entry) = self.undo.pop() else {
            return Err(MaterialStateError::UndoLogEmpty);
        };
        self.apply_checked(&entry.inverse)?;
        push_bounded(&mut self.redo, entry);
        Ok(self.bump_revision())
    }

    /// Redo the most recently undone edit.
    ///
    /// # Errors
    ///
    /// [`MaterialStateError::RedoLogEmpty`] when there is nothing to redo.
    pub fn redo(&mut self) -> Result<u64, MaterialStateError> {
        let Some(entry) = self.redo.pop() else {
            return Err(MaterialStateError::RedoLogEmpty);
        };
        self.apply_checked(&entry.forward)?;
        push_bounded(&mut self.undo, entry);
        Ok(self.bump_revision())
    }

    fn bump_revision(&mut self) -> u64 {
        self.revision = self.revision.wrapping_add(1);
        self.revision
    }

    fn push_log(&mut self, entry: EditLogEntry) {
        push_bounded(&mut self.undo, entry);
        self.redo.clear();
    }

    /// Compute the exact inverse of `edit` **without** mutating the graph.
    ///
    /// This is also the validation pass: it rejects the edit before anything is
    /// written, which is what makes [`Self::apply`] transactional.
    fn preview_inverse(&self, edit: &MaterialStateEdit) -> Result<MaterialStateEdit, MaterialStateError> {
        match edit {
            MaterialStateEdit::SetBase(values) => {
                for kind in MaterialStateKind::ALL {
                    canonical_value(kind, values.get(kind))?;
                }
                Ok(MaterialStateEdit::SetBase(self.base))
            }
            MaterialStateEdit::PushKey(key) => {
                self.check_insert(key, true)?;
                Ok(MaterialStateEdit::RemoveKey {
                    time_ms: key.time_ms,
                })
            }
            MaterialStateEdit::InsertKey(key) => {
                self.check_insert(key, false)?;
                Ok(MaterialStateEdit::RemoveKey {
                    time_ms: key.time_ms,
                })
            }
            MaterialStateEdit::RemoveKey { time_ms } => {
                let index = self
                    .key_index(*time_ms)
                    .ok_or(MaterialStateError::KeyNotFound { time_ms: *time_ms })?;
                Ok(MaterialStateEdit::InsertKey(self.keys[index].clone()))
            }
            MaterialStateEdit::Rename(name) => {
                validate_name(name)?;
                Ok(MaterialStateEdit::Rename(self.name.clone()))
            }
        }
    }

    /// Validate a key insertion. `append_only` enforces `PushKey` semantics.
    fn check_insert(&self, key: &MaterialStateKey, append_only: bool) -> Result<(), MaterialStateError> {
        for kind in MaterialStateKind::ALL {
            canonical_value(kind, key.values.get(kind))?;
        }
        if self.keys.len() >= MAX_STATE_KEYS {
            return Err(MaterialStateError::KeyLimitExceeded {
                count: self.keys.len() + 1,
                max: MAX_STATE_KEYS,
            });
        }
        if let Some(last) = self.keys.last()
            && key.time_ms <= last.time_ms
        {
            if key.time_ms == last.time_ms {
                return Err(MaterialStateError::DuplicateTime {
                    time_ms: key.time_ms,
                });
            }
            if append_only {
                return Err(MaterialStateError::TimeNotIncreasing {
                    previous: last.time_ms,
                    incoming: key.time_ms,
                });
            }
        }
        if !append_only && self.key_index(key.time_ms).is_some() {
            return Err(MaterialStateError::DuplicateTime {
                time_ms: key.time_ms,
            });
        }
        Ok(())
    }

    /// Apply an edit with no logging and no revision change.
    fn apply_checked(&mut self, edit: &MaterialStateEdit) -> Result<(), MaterialStateError> {
        match edit {
            MaterialStateEdit::SetBase(values) => {
                self.base = *values;
            }
            MaterialStateEdit::PushKey(key) | MaterialStateEdit::InsertKey(key) => {
                let index = self.key_insert_index(key.time_ms);
                self.keys.insert(index, key.clone());
            }
            MaterialStateEdit::RemoveKey { time_ms } => {
                let Some(index) = self.key_index(*time_ms) else {
                    return Err(MaterialStateError::KeyNotFound { time_ms: *time_ms });
                };
                self.keys.remove(index);
            }
            MaterialStateEdit::Rename(name) => {
                self.name.clone_from(name);
            }
        }
        Ok(())
    }

    /// Index of the key exactly at `time_ms`, if any.
    fn key_index(&self, time_ms: u64) -> Option<usize> {
        self.keys
            .binary_search_by_key(&time_ms, |key| key.time_ms)
            .ok()
    }

    /// Sorted insertion index for `time_ms` (caller guarantees uniqueness).
    fn key_insert_index(&self, time_ms: u64) -> usize {
        self.keys.binary_search_by_key(&time_ms, |key| key.time_ms).unwrap_or_else(|index| index)
    }
}

fn validate_name(name: &str) -> Result<(), MaterialStateError> {
    if name.len() > MAX_STATE_NAME_BYTES {
        return Err(MaterialStateError::NameTooLong {
            len: name.len(),
            max: MAX_STATE_NAME_BYTES,
        });
    }
    Ok(())
}

fn push_bounded(log: &mut Vec<EditLogEntry>, entry: EditLogEntry) {
    if log.len() >= MAX_EDIT_LOG {
        log.remove(0);
    }
    log.push(entry);
}

// -------------------------------------------------------------------------
// Content hash
// -------------------------------------------------------------------------

/// Stable little-endian FNV-1a content hasher.
///
/// No randomized seed, no native endianness, no `std` hasher: the digest of a
/// given byte stream is fixed forever, which is what makes it usable as a
/// replay/divergence check between peers.
struct ContentHasher(u64);

impl ContentHasher {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    fn bytes(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 = (self.0 ^ u64::from(*byte)).wrapping_mul(Self::PRIME);
        }
    }

    fn u32(&mut self, value: u32) {
        self.bytes(&value.to_le_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.bytes(&value.to_le_bytes());
    }

    fn f32(&mut self, value: f32) {
        self.u32(value.to_bits());
    }

    fn text(&mut self, value: &str) {
        self.u32(value.len() as u32);
        self.bytes(value.as_bytes());
    }

    fn values(&mut self, values: &MaterialStateValues) {
        for value in values.values {
            self.f32(value);
        }
    }

    fn finish(self) -> u64 {
        self.0
    }
}

impl MaterialStateGraph {
    /// FNV-1a content hash over the name, the base pose and every keyframe.
    ///
    /// The hash is order sensitive (keyframes are hashed in time order, with
    /// explicit time and length prefixes so that no two distinct graphs can
    /// collide by re-segmentation), ignores the revision, and never sees a
    /// `NaN` because non-finite values are rejected at construction.
    #[must_use]
    pub fn content_hash(&self) -> u64 {
        let mut hasher = ContentHasher::new();
        hasher.text(&self.name);
        hasher.values(&self.base);
        hasher.u32(self.keys.len() as u32);
        for key in &self.keys {
            hasher.u64(key.time_ms);
            hasher.values(&key.values);
        }
        hasher.finish()
    }
}

// -------------------------------------------------------------------------
// Serialization
// -------------------------------------------------------------------------

/// Bounds-checked little-endian reader. Never panics and never allocates.
struct Reader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.offset)
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], MaterialStateError> {
        let available = self.remaining();
        if available < count {
            return Err(MaterialStateError::Truncated {
                needed: count,
                available,
            });
        }
        let start = self.offset;
        self.offset += count;
        Ok(&self.bytes[start..self.offset])
    }

    fn u8(&mut self) -> Result<u8, MaterialStateError> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, MaterialStateError> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn u64(&mut self) -> Result<u64, MaterialStateError> {
        let bytes = self.take(8)?;
        Ok(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    fn f32(&mut self) -> Result<f32, MaterialStateError> {
        Ok(f32::from_bits(self.u32()?))
    }
}

fn push_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(bytes: &mut Vec<u8>, value: u64) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_f32(bytes: &mut Vec<u8>, value: f32) {
    bytes.extend_from_slice(&value.to_bits().to_le_bytes());
}

fn push_values(bytes: &mut Vec<u8>, values: &MaterialStateValues) {
    for value in values.values {
        push_f32(bytes, value);
    }
}

fn read_values(reader: &mut Reader<'_>) -> Result<MaterialStateValues, MaterialStateError> {
    let mut raw = [0.0_f32; MATERIAL_STATE_KIND_COUNT];
    for slot in &mut raw {
        *slot = reader.f32()?;
    }
    MaterialStateValues::from_array(raw)
}

fn read_string(reader: &mut Reader<'_>, limit: usize) -> Result<String, MaterialStateError> {
    let declared = reader.u32()? as usize;
    if declared > limit {
        return Err(MaterialStateError::NameTooLong {
            len: declared,
            max: limit,
        });
    }
    let bytes = reader.take(declared)?;
    let text = core::str::from_utf8(bytes).map_err(|error| MaterialStateError::InvalidText {
        offset: reader.offset - declared + error.valid_up_to(),
    })?;
    Ok(String::from(text))
}

fn push_string(bytes: &mut Vec<u8>, value: &str) {
    push_u32(bytes, value.len() as u32);
    bytes.extend_from_slice(value.as_bytes());
}

impl MaterialStateGraph {
    /// Encode the graph into the versioned binary format.
    ///
    /// Layout (all integers little-endian):
    ///
    /// | field | width |
    /// | --- | --- |
    /// | format version | `u8` (`STATE_GRAPH_FORMAT_VERSION`) |
    /// | revision | `u64` |
    /// | name length + name | `u32` + UTF-8 bytes (≤ 96) |
    /// | base block | 9 × `f32` bits |
    /// | key count | `u32` (≤ 4096) |
    /// | per key: time, block | `u64` + 9 × `f32` bits |
    ///
    /// The encoding is canonical: [`Self::from_bytes`] regenerates the same
    /// bytes for any accepted payload, so a round trip is byte-stable.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(
            1 + 8 + 4 + self.name.len() + 4 * MATERIAL_STATE_KIND_COUNT + 4
                + self.keys.len() * (8 + 4 * MATERIAL_STATE_KIND_COUNT),
        );
        bytes.push(STATE_GRAPH_FORMAT_VERSION);
        push_u64(&mut bytes, self.revision);
        push_string(&mut bytes, &self.name);
        push_values(&mut bytes, &self.base);
        push_u32(&mut bytes, self.keys.len() as u32);
        for key in &self.keys {
            push_u64(&mut bytes, key.time_ms);
            push_values(&mut bytes, &key.values);
        }
        bytes
    }

    /// Decode a graph from [`Self::to_bytes`] output.
    ///
    /// Every length is validated **before** it is used to reserve memory, so a
    /// hostile payload cannot trigger unbounded allocation; every read is
    /// bounds checked, so a truncated or malformed payload returns `Err`
    /// instead of panicking. Trailing bytes are rejected, which keeps the
    /// accepted language exactly equal to the canonical encoding.
    ///
    /// # Errors
    ///
    /// [`MaterialStateError::Truncated`], [`MaterialStateError::UnsupportedVersion`],
    /// [`MaterialStateError::NameTooLong`], [`MaterialStateError::InvalidText`],
    /// [`MaterialStateError::UnknownKind`] (unknown tags appear only if the
    /// format grows), value validation errors, key ordering errors and
    /// [`MaterialStateError::TrailingBytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, MaterialStateError> {
        let mut reader = Reader::new(bytes);
        let version = reader.u8()?;
        if version != STATE_GRAPH_FORMAT_VERSION {
            return Err(MaterialStateError::UnsupportedVersion {
                found: version,
                expected: STATE_GRAPH_FORMAT_VERSION,
            });
        }
        let revision = reader.u64()?;
        let name = read_string(&mut reader, MAX_STATE_NAME_BYTES)?;
        let base = read_values(&mut reader)?;
        let key_count = reader.u32()? as usize;
        if key_count > MAX_STATE_KEYS {
            return Err(MaterialStateError::KeyLimitExceeded {
                count: key_count,
                max: MAX_STATE_KEYS,
            });
        }
        let mut keys = Vec::with_capacity(key_count);
        let mut previous: Option<u64> = None;
        for _ in 0..key_count {
            let time_ms = reader.u64()?;
            let values = read_values(&mut reader)?;
            if let Some(previous) = previous {
                if time_ms == previous {
                    return Err(MaterialStateError::DuplicateTime { time_ms });
                }
                if time_ms < previous {
                    return Err(MaterialStateError::TimeNotIncreasing {
                        previous,
                        incoming: time_ms,
                    });
                }
            }
            previous = Some(time_ms);
            keys.push(MaterialStateKey::new(time_ms, values));
        }
        let trailing = reader.remaining();
        if trailing != 0 {
            return Err(MaterialStateError::TrailingBytes { remaining: trailing });
        }
        Ok(Self {
            name,
            base,
            keys,
            revision,
            undo: Vec::new(),
            redo: Vec::new(),
        })
    }
}

// -------------------------------------------------------------------------
// Delta (network sync)
// -------------------------------------------------------------------------

/// Deterministic description of the difference between two graphs.
///
/// [`MaterialStateGraph::diff_since`] computes `other → self`, so
/// `let delta = later.diff_since(&earlier)` applied to `earlier` reproduces
/// `later`'s content hash.
///
/// Applying a delta is idempotent: removals of already absent keys are no-ops
/// and upserts of already equal keys rewrite the same bytes, so a retransmitted
/// delta never changes the hash.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MaterialStateDelta {
    name: Option<String>,
    base: Option<MaterialStateValues>,
    removed_times: Vec<u64>,
    upserts: Vec<MaterialStateKey>,
}

impl MaterialStateDelta {
    /// Whether the delta changes nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.name.is_none()
            && self.base.is_none()
            && self.removed_times.is_empty()
            && self.upserts.is_empty()
    }

    /// Target name when it differs from the baseline.
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Target base pose when it differs from the baseline.
    #[must_use]
    pub fn base(&self) -> Option<MaterialStateValues> {
        self.base
    }

    /// Times removed by the delta, strictly increasing.
    #[must_use]
    pub fn removed_times(&self) -> &[u64] {
        &self.removed_times
    }

    /// Keyframes added or modified by the delta, strictly increasing by time.
    #[must_use]
    pub fn upserts(&self) -> &[MaterialStateKey] {
        &self.upserts
    }

    /// Encode the delta into its versioned binary format.
    ///
    /// Layout: `u8` version, `u8` name-present + optional length-prefixed name,
    /// `u8` base-present + optional 9 × `f32`, `u32` removed count + `u64`
    /// times, `u32` upsert count + key records (same record layout as the graph).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.push(STATE_DELTA_FORMAT_VERSION);
        match &self.name {
            Some(name) => {
                bytes.push(1);
                push_string(&mut bytes, name);
            }
            None => bytes.push(0),
        }
        match self.base {
            Some(base) => {
                bytes.push(1);
                push_values(&mut bytes, &base);
            }
            None => bytes.push(0),
        }
        push_u32(&mut bytes, self.removed_times.len() as u32);
        for time in &self.removed_times {
            push_u64(&mut bytes, *time);
        }
        push_u32(&mut bytes, self.upserts.len() as u32);
        for key in &self.upserts {
            push_u64(&mut bytes, key.time_ms);
            push_values(&mut bytes, &key.values);
        }
        bytes
    }

    /// Decode a delta produced by [`Self::to_bytes`].
    ///
    /// # Errors
    ///
    /// Same failure classes as [`MaterialStateGraph::from_bytes`], plus
    /// [`MaterialStateError::DeltaNotCanonical`] when the removal list is not
    /// strictly increasing.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, MaterialStateError> {
        let mut reader = Reader::new(bytes);
        let version = reader.u8()?;
        if version != STATE_DELTA_FORMAT_VERSION {
            return Err(MaterialStateError::UnsupportedVersion {
                found: version,
                expected: STATE_DELTA_FORMAT_VERSION,
            });
        }
        let name = match reader.u8()? {
            0 => None,
            1 => Some(read_string(&mut reader, MAX_STATE_NAME_BYTES)?),
            _ => {
                return Err(MaterialStateError::MalformedFlag {
                    offset: reader.offset - 1,
                });
            }
        };
        let base = match reader.u8()? {
            0 => None,
            1 => Some(read_values(&mut reader)?),
            _ => {
                return Err(MaterialStateError::MalformedFlag {
                    offset: reader.offset - 1,
                });
            }
        };
        let removed_count = reader.u32()? as usize;
        if removed_count > MAX_STATE_KEYS {
            return Err(MaterialStateError::KeyLimitExceeded {
                count: removed_count,
                max: MAX_STATE_KEYS,
            });
        }
        let mut removed_times = Vec::with_capacity(removed_count);
        let mut previous: Option<u64> = None;
        for _ in 0..removed_count {
            let time = reader.u64()?;
            if let Some(previous) = previous
                && time <= previous
            {
                return Err(MaterialStateError::DeltaNotCanonical { time_ms: time });
            }
            previous = Some(time);
            removed_times.push(time);
        }
        let upsert_count = reader.u32()? as usize;
        if upsert_count > MAX_STATE_KEYS {
            return Err(MaterialStateError::KeyLimitExceeded {
                count: upsert_count,
                max: MAX_STATE_KEYS,
            });
        }
        let mut upserts = Vec::with_capacity(upsert_count);
        let mut previous: Option<u64> = None;
        for _ in 0..upsert_count {
            let time_ms = reader.u64()?;
            let values = read_values(&mut reader)?;
            if let Some(previous) = previous
                && time_ms <= previous
            {
                return Err(MaterialStateError::TimeNotIncreasing {
                    previous,
                    incoming: time_ms,
                });
            }
            previous = Some(time_ms);
            upserts.push(MaterialStateKey::new(time_ms, values));
        }
        let trailing = reader.remaining();
        if trailing != 0 {
            return Err(MaterialStateError::TrailingBytes { remaining: trailing });
        }
        Ok(Self {
            name,
            base,
            removed_times,
            upserts,
        })
    }
}

impl MaterialStateGraph {
    /// Deterministic delta that transforms `other` into `self`.
    ///
    /// `removed_times` lists baseline keys absent from `self`, `upserts` lists
    /// keys that are new or whose block differs, both ordered by time. The name
    /// and base pose are carried only when they differ, so a content-preserving
    /// edit produces an empty delta.
    #[must_use]
    pub fn diff_since(&self, other: &Self) -> MaterialStateDelta {
        let name = if self.name == other.name {
            None
        } else {
            Some(self.name.clone())
        };
        let base = if self.base == other.base {
            None
        } else {
            Some(self.base)
        };
        let removed_times: Vec<u64> = other
            .keys
            .iter()
            .filter(|key| self.key_index(key.time_ms).is_none())
            .map(|key| key.time_ms)
            .collect();
        let upserts: Vec<MaterialStateKey> = self
            .keys
            .iter()
            .filter(|key| match other.key_index(key.time_ms) {
                Some(index) => other.keys[index].values != key.values,
                None => true,
            })
            .cloned()
            .collect();
        MaterialStateDelta {
            name,
            base,
            removed_times,
            upserts,
        }
    }

    /// Apply a delta in place.
    ///
    /// Removals run first (absent times are ignored, which makes retransmission
    /// idempotent), then upserts overwrite or insert by time. The call is
    /// transactional: on `Err` the graph is unchanged.
    ///
    /// Deltas do **not** generate undo entries — they are a synchronization
    /// primitive, not a user edit; the redo log is dropped because the previous
    /// future no longer applies.
    ///
    /// # Errors
    ///
    /// [`MaterialStateError::NameTooLong`], value validation errors,
    /// [`MaterialStateError::KeyLimitExceeded`] when upserts would exceed
    /// [`MAX_STATE_KEYS`].
    pub fn apply_delta(&mut self, delta: &MaterialStateDelta) -> Result<u64, MaterialStateError> {
        // Validate everything before touching the graph.
        if let Some(name) = &delta.name {
            validate_name(name)?;
        }
        if let Some(base) = &delta.base {
            for kind in MaterialStateKind::ALL {
                canonical_value(kind, base.get(kind))?;
            }
        }
        for key in &delta.upserts {
            for kind in MaterialStateKind::ALL {
                canonical_value(kind, key.values.get(kind))?;
            }
        }
        let mut resulting = self.keys.len();
        for key in &delta.upserts {
            if self.key_index(key.time_ms).is_none() {
                resulting += 1;
            }
        }
        if resulting > MAX_STATE_KEYS {
            return Err(MaterialStateError::KeyLimitExceeded {
                count: resulting,
                max: MAX_STATE_KEYS,
            });
        }

        if let Some(name) = &delta.name {
            self.name.clone_from(name);
        }
        if let Some(base) = delta.base {
            self.base = base;
        }
        for time in &delta.removed_times {
            if let Some(index) = self.key_index(*time) {
                self.keys.remove(index);
            }
        }
        for key in &delta.upserts {
            match self.key_index(key.time_ms) {
                Some(index) => self.keys[index] = key.clone(),
                None => {
                    let index = self.key_insert_index(key.time_ms);
                    self.keys.insert(index, key.clone());
                }
            }
        }
        self.redo.clear();
        Ok(self.bump_revision())
    }
}

// -------------------------------------------------------------------------
// Runtime bake
// -------------------------------------------------------------------------

// Every constant below is a **dimensionless weight** except where a unit is
// named. They are first-order approximations of published appearance ranges,
// chosen so that the channel modulates monotonically, stays inside its clamp,
// and can be re-derived from the physical argument in the comment. They are not
// fitted magic numbers and do not encode any renderer-specific unit.

/// Water freezing point in degrees Celsius (0 °C at 101.325 kPa).
pub const FREEZING_POINT_C: f32 = 0.0;

/// Width of the modelled liquid/ice coexistence band in kelvin (5 K).
///
/// Real water releases latent heat over a plateau; the bake approximates the
/// coexistence band as a linear ramp over ±5 K around the freezing point, which
/// is inside the noise of surface temperature authoring.
pub const PHASE_BAND_C: f32 = 5.0;

/// Fractional albedo drop of a porous dielectric when its pores fill with water
/// (25–45 % measured for stone, concrete, sand; 0.35 is the mid point).
pub const WET_DIFFUSE_DROP: f32 = 0.35;

/// Roughness drop caused by a continuous water film (0.40: a 0.6-rough
/// micro-textured dielectric reads as ~0.2 when wet).
pub const WET_ROUGHNESS_DROP: f32 = 0.40;

/// Specular gain compensating the energy moved from diffuse into the water
/// interface (0.25, so the wet surface never gains more than 25 % specular
/// weight from the film alone).
pub const WET_SPECULAR_GAIN: f32 = 0.25;

/// Thickness of the modelled water film at full wetness, in micrometres (3 μm).
///
/// Three micrometres is a continuous film that is visually smooth but thin
/// enough that visible-light absorption (absorption length ~0.5 m) is
/// negligible, so the film changes the specular lobe, not the colour.
pub const WATER_FILM_UM: f32 = 3.0;

/// Diffuse gain of a full snow cover (0.25: snow albedo peaks near 0.85 in the
/// visible, so a 0.2-albedo substrate brightens by roughly this factor at half
/// coverage, which is the blend the multiplier targets).
pub const SNOW_DIFFUSE_GAIN: f32 = 0.25;

/// Roughness gain of snow (0.25: millimetre-scale grains scatter diffusely).
pub const SNOW_ROUGHNESS_GAIN: f32 = 0.25;

/// Wrapped-diffuse (subsurface) weight of snow (0.45: snow single-scattering
/// albedo is ~0.99, so multiple scattering dominates; 45 % of the diffuse
/// response is modelled as a wrapped lobe).
pub const SNOW_SSS_WEIGHT: f32 = 0.45;

/// Specular loss under snow (0.35: a Lambertian scatterer suppresses the mirror
/// lobe of the substrate).
pub const SNOW_SPECULAR_LOSS: f32 = 0.35;

/// Roughness gain of an ice crust (0.15: bubble-rich clear ice scatters inside
/// the volume, broadening the lobe without a diffuse layer).
pub const ICE_ROUGHNESS_GAIN: f32 = 0.15;

/// Wrapped-diffuse (subsurface) weight of ice (0.20: translucent ice
/// re-emits part of the transmitted light as a diffuse halo).
pub const ICE_SSS_WEIGHT: f32 = 0.20;

/// Overlay coverage gain of ice (0.60: an ice crust covers the substrate but
/// keeps optically visible edges, unlike opaque snow).
pub const ICE_COVERAGE_GAIN: f32 = 0.60;

/// Metalness offset of an oxide scale (0.35: magnetite-type scale is an
/// electronic conductor and reads as a semimetallic layer on a metal
/// substrate; the offset is clamped by the consumer into `[0, 1]`).
pub const OXIDE_METALNESS_OFFSET: f32 = 0.35;

/// Roughness gain of an oxide scale (0.20: the scale is porous and rougher than
/// the bare metal).
pub const OXIDE_ROUGHNESS_GAIN: f32 = 0.20;

/// Diffuse gain of an oxide scale (0.10: the scale adds a dielectric diffuse
/// component on top of the metal response).
pub const OXIDE_DIFFUSE_GAIN: f32 = 0.10;

/// Diffuse loss of a contamination layer (0.30: dust and soot are dark diffuse
/// absorbers that replace the substrate albedo).
pub const CONTAM_DIFFUSE_LOSS: f32 = 0.30;

/// Roughness gain of a contamination layer (0.15: a particulate layer adds
/// diffuse micro-roughness).
pub const CONTAM_ROUGHNESS_GAIN: f32 = 0.15;

/// Specular loss of a contamination layer (0.45: a near-black diffuse layer
/// dominates the reflectance, so the mirror lobe of the substrate is largely
/// hidden).
pub const CONTAM_SPECULAR_LOSS: f32 = 0.45;

/// Overlay coverage gain of contamination (0.80: a grime layer covers most, but
/// not all, of the substrate).
pub const CONTAM_COVERAGE_GAIN: f32 = 0.80;

/// Roughness gain of scratches (0.10: micro-scratches break up the polished
/// lobe).
pub const SCRATCH_ROUGHNESS_GAIN: f32 = 0.10;

/// Specular gain of scratches (0.20: the scratch walls add glinting
/// micro-facets, the classic scratch highlight).
pub const SCRATCH_SPECULAR_GAIN: f32 = 0.20;

/// Roughness gain of abrasive wear (0.12: wear removes the polished finish
/// while keeping the substrate material).
pub const WEAR_ROUGHNESS_GAIN: f32 = 0.12;

/// Diffuse loss of structural damage (0.15: cracks and chips expose a darker
/// interior and break up the surface).
pub const DAMAGE_DIFFUSE_LOSS: f32 = 0.15;

/// Specular loss of structural damage (0.10: broken microstructure scatters
/// specular energy away from the mirror direction).
pub const DAMAGE_SPECULAR_LOSS: f32 = 0.10;

/// Shed fraction of the snow overlay per unit damage (1.0: at full damage the
/// snow layer is entirely gone, the strongest coupling in the model). Damage
/// only sheds the *overlay*: bonded ice, grime and the substrate stay.
pub const DAMAGE_COVERAGE_LOSS: f32 = 1.0;

/// Lower clamp applied to roughness by consumers after the bake offset.
pub const MIN_ROUGHNESS: f32 = 0.02;

/// Inclusive clamp of [`BakedMaterialState::diffuse_scale`].
pub const DIFFUSE_SCALE_RANGE: (f32, f32) = (0.0, 4.0);

/// Inclusive clamp of [`BakedMaterialState::roughness_offset`].
pub const ROUGHNESS_OFFSET_RANGE: (f32, f32) = (-0.9, 0.9);

/// Inclusive clamp of [`BakedMaterialState::metalness_offset`].
pub const METALNESS_OFFSET_RANGE: (f32, f32) = (-1.0, 1.0);

/// Inclusive clamp of [`BakedMaterialState::specular_scale`].
pub const SPECULAR_SCALE_RANGE: (f32, f32) = (0.0, 2.0);

fn clamp(value: f32, (low, high): (f32, f32)) -> f32 {
    if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}

/// Runtime channels produced from one sampled state block.
///
/// Each field is a *modulation* of the authored surface, with an explicit unit
/// and clamp, so the renderer multiplies it into the surface parameter block
/// instead of interpreting opaque numbers. The consumer applies, in order:
///
/// ```text
/// albedo    *= diffuse_scale
/// roughness  = clamp(roughness + roughness_offset, MIN_ROUGHNESS, 1.0)
/// metalness  = clamp(metalness + metalness_offset, 0.0, 1.0)
/// specular  *= specular_scale
/// sss_weight = subsurface_weight          (wrapped-diffuse blend weight)
/// coverage   = coverage                   (overlay alpha / geometry coverage)
/// water_film = water_film_um              (μm, transmission/thin-film input)
/// ice        = ice_fraction               (fraction of the water that is ice)
/// temperature = temperature_c             (°C, propagated, not optical)
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BakedMaterialState {
    /// Multiplier on the authored diffuse/albedo, clamp
    /// [`DIFFUSE_SCALE_RANGE`], dimensionless.
    pub diffuse_scale: f32,
    /// Additive offset on authored roughness, clamp
    /// [`ROUGHNESS_OFFSET_RANGE`], dimensionless; consumers clamp the sum into
    /// `[MIN_ROUGHNESS, 1.0]`.
    pub roughness_offset: f32,
    /// Additive offset on authored metalness, clamp
    /// [`METALNESS_OFFSET_RANGE`], dimensionless; consumers clamp the sum into
    /// `[0, 1]`.
    pub metalness_offset: f32,
    /// Multiplier on the authored specular lobe weight, clamp
    /// [`SPECULAR_SCALE_RANGE`], dimensionless.
    pub specular_scale: f32,
    /// Wrapped-diffuse (subsurface) blend weight in `[0, 1]`.
    pub subsurface_weight: f32,
    /// Overlay coverage in `[0, 1]` (snow, ice, grime drawn over the
    /// substrate).
    pub coverage: f32,
    /// Condensed water film thickness in micrometres, `[0, WATER_FILM_UM]`.
    pub water_film_um: f32,
    /// Fraction of the water present as ice, `[0, 1]`.
    pub ice_fraction: f32,
    /// Sampled surface temperature in degrees Celsius, propagated unchanged.
    ///
    /// Temperature does not modulate any optical channel directly. Its only
    /// optical effect is through [`Self::ice_fraction`] (the liquid/ice phase
    /// gate), which then drives roughness, subsurface and specular through the
    /// ice weights.
    pub temperature_c: f32,
}

impl BakedMaterialState {
    /// Number of baked channels, equal to the width of [`Self::to_array`].
    pub const CHANNEL_COUNT: usize = 9;

    /// Pack the channels into a fixed array for upload or comparison.
    #[must_use]
    pub const fn to_array(self) -> [f32; Self::CHANNEL_COUNT] {
        [
            self.diffuse_scale,
            self.roughness_offset,
            self.metalness_offset,
            self.specular_scale,
            self.subsurface_weight,
            self.coverage,
            self.water_film_um,
            self.ice_fraction,
            self.temperature_c,
        ]
    }
}

/// Bake a sampled state block into the runtime channels.
///
/// # Formulas
///
/// Let `w, s, i, o, c, sc, we, d ∈ [0, 1]` be wetness, snow, ice, oxidation,
/// contamination, scratches, wear and damage, and `T` the temperature in °C.
///
/// **Phase gate.** `freeze = clamp((FREEZING_POINT_C - T) / PHASE_BAND_C, 0, 1)`
/// is the frozen fraction of the liquid water; `liquid = w * (1 - freeze)` and
/// `ice_total = clamp(i + w * freeze, 0, 1)` is the ice actually present.
///
/// **Effective snow.** `snow_eff = s * (1 - DAMAGE_COVERAGE_LOSS * d)`, in
/// `[0, 1]` because damage never exceeds 1: damage sheds the loose overlay
/// before it affects the substrate, so every snow term uses `snow_eff`.
///
/// | channel | formula |
/// | --- | --- |
/// | `diffuse_scale` | `clamp((1 - WET_DIFFUSE_DROP·liquid)·(1 + SNOW_DIFFUSE_GAIN·snow_eff)·(1 + OXIDE_DIFFUSE_GAIN·o)·(1 - CONTAM_DIFFUSE_LOSS·c)·(1 - DAMAGE_DIFFUSE_LOSS·d))` |
/// | `roughness_offset` | `clamp(-WET_ROUGHNESS_DROP·liquid + SNOW_ROUGHNESS_GAIN·snow_eff + ICE_ROUGHNESS_GAIN·ice_total + OXIDE_ROUGHNESS_GAIN·o + CONTAM_ROUGHNESS_GAIN·c + SCRATCH_ROUGHNESS_GAIN·sc + WEAR_ROUGHNESS_GAIN·we)` |
/// | `metalness_offset` | `clamp(OXIDE_METALNESS_OFFSET·o)` |
/// | `specular_scale` | `clamp((1 + WET_SPECULAR_GAIN·liquid + SCRATCH_SPECULAR_GAIN·sc)·(1 - SNOW_SPECULAR_LOSS·snow_eff)·(1 - CONTAM_SPECULAR_LOSS·c)·(1 - DAMAGE_SPECULAR_LOSS·d))` |
/// | `subsurface_weight` | `clamp(SNOW_SSS_WEIGHT·snow_eff + ICE_SSS_WEIGHT·ice_total, 0, 1)` |
/// | `coverage` | `clamp(SNOW_COVERAGE_GAIN·snow_eff + ICE_COVERAGE_GAIN·ice_total + CONTAM_COVERAGE_GAIN·c, 0, 1)` |
/// | `water_film_um` | `WATER_FILM_UM·liquid` |
/// | `ice_fraction` | `ice_total` |
/// | `temperature_c` | `T` |
///
/// `SNOW_COVERAGE_GAIN` is exactly `1.0` by definition of full coverage, so it
/// is not a tunable constant.
///
/// Every term is monotone in its own channel (given the others fixed), which
/// the contract tests assert numerically.
#[must_use]
pub fn bake_channels(sample: &MaterialStateValues) -> BakedMaterialState {
    let wetness = sample.get(MaterialStateKind::Wetness);
    let snow = sample.get(MaterialStateKind::Snow);
    let ice = sample.get(MaterialStateKind::Ice);
    let oxidation = sample.get(MaterialStateKind::Oxidation);
    let contamination = sample.get(MaterialStateKind::Contamination);
    let scratches = sample.get(MaterialStateKind::Scratches);
    let wear = sample.get(MaterialStateKind::Wear);
    let damage = sample.get(MaterialStateKind::Damage);
    let temperature_c = sample.get(MaterialStateKind::Temperature);

    // Frozen fraction of the liquid water: 0 at and above the freezing point,
    // 1 at or below FREEZING_POINT_C - PHASE_BAND_C.
    let freeze = clamp(
        (FREEZING_POINT_C - temperature_c) / PHASE_BAND_C,
        (0.0, 1.0),
    );
    let liquid = wetness * (1.0 - freeze);
    let ice_total = clamp(ice + wetness * freeze, (0.0, 1.0));
    // Loose snow is an overlay: damage sheds it before it eats the substrate,
    // so every snow term reads the effective (surviving) layer instead of `snow`.
    let snow_eff = snow * (1.0 - DAMAGE_COVERAGE_LOSS * damage);

    let diffuse_scale = clamp(
        (1.0 - WET_DIFFUSE_DROP * liquid)
            * (1.0 + SNOW_DIFFUSE_GAIN * snow_eff)
            * (1.0 + OXIDE_DIFFUSE_GAIN * oxidation)
            * (1.0 - CONTAM_DIFFUSE_LOSS * contamination)
            * (1.0 - DAMAGE_DIFFUSE_LOSS * damage),
        DIFFUSE_SCALE_RANGE,
    );
    let roughness_offset = clamp(
        -WET_ROUGHNESS_DROP * liquid
            + SNOW_ROUGHNESS_GAIN * snow_eff
            + ICE_ROUGHNESS_GAIN * ice_total
            + OXIDE_ROUGHNESS_GAIN * oxidation
            + CONTAM_ROUGHNESS_GAIN * contamination
            + SCRATCH_ROUGHNESS_GAIN * scratches
            + WEAR_ROUGHNESS_GAIN * wear,
        ROUGHNESS_OFFSET_RANGE,
    );
    let metalness_offset = clamp(OXIDE_METALNESS_OFFSET * oxidation, METALNESS_OFFSET_RANGE);
    let specular_scale = clamp(
        (1.0 + WET_SPECULAR_GAIN * liquid + SCRATCH_SPECULAR_GAIN * scratches)
            * (1.0 - SNOW_SPECULAR_LOSS * snow_eff)
            * (1.0 - CONTAM_SPECULAR_LOSS * contamination)
            * (1.0 - DAMAGE_SPECULAR_LOSS * damage),
        SPECULAR_SCALE_RANGE,
    );
    let subsurface_weight = clamp(
        SNOW_SSS_WEIGHT * snow_eff + ICE_SSS_WEIGHT * ice_total,
        (0.0, 1.0),
    );
    // Full snow defines coverage 1.0, hence the implicit unit gain.
    let coverage = clamp(
        snow_eff + ICE_COVERAGE_GAIN * ice_total
            + CONTAM_COVERAGE_GAIN * contamination,
        (0.0, 1.0),
    );

    BakedMaterialState {
        diffuse_scale,
        roughness_offset,
        metalness_offset,
        specular_scale,
        subsurface_weight,
        coverage,
        water_film_um: WATER_FILM_UM * liquid,
        ice_fraction: ice_total,
        temperature_c,
    }
}
