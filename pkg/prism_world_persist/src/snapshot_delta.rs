//! Field-level snapshot deltas: one `PWDF` frame per incremental generation.
//!
//! A checkpoint generation normally stores the complete materialized state.
//! This module defines the *incremental* alternative: a generation that stores
//! only the field-level difference between one committed generation and the
//! next one, so the bytes a checkpoint writes shrink from "whole world" to
//! "fields that changed since the last generation".
//!
//! # Frame
//!
//! ```text
//! PWDF | version:u8 | payload_len:u32le | payload | crc32(payload):u32le
//!
//! payload:
//!   base_generation   : u64     generation the delta is relative to
//!   base_sequence     : u64     sequence the base generation covered
//!   target_sequence   : u64     sequence this delta covers
//!   base_state_hash   : u64     hash64 of the base state's canonical encoding
//!   target_state_hash : u64     hash64 of the target state's canonical encoding
//!   object_count      : u32
//!   objects[]         : object u128, change_count u32,
//!                       changes[]: field u64, value (tag + payload)
//! ```
//!
//! Values reuse the snapshot codec's field encoding, including the
//! [`OverrideValue::Delete`] tag that removes a field the base still had. The
//! frame is self-describing and carries its own CRC-32, so a truncated or
//! bit-flipped delta is rejected without consulting any other file. The two
//! state hashes make the delta *independently verifiable*: replay proves the
//! reconstructed state is the state the writer encoded, and that the base it
//! replayed onto is the base the writer diffed against.
//!
//! # Determinism
//!
//! Objects are encoded in ascending [`PersistentId`] order and fields in
//! ascending [`FieldId`] order, `OverrideDelta::new` re-validates that ordering
//! on decode, and both hashes are computed over the canonical snapshot state
//! encoding. A delta built from the same two states therefore encodes to the
//! same bytes, and replaying it yields a state that encodes byte-identically to
//! the full generation of that state.

use alloc::vec::Vec;

use crate::codec::{put_count, put_u128, put_u32, put_u64, read_value, write_value, Reader};
use crate::hash::{checksum32, hash64};
use crate::{
    CodecError, FieldId, FieldOverride, ObjectState, OverrideDelta, PersistentId, Snapshot,
    WorldState,
};

/// Four-byte marker that starts an incremental generation.
pub const DELTA_MAGIC: [u8; 4] = *b"PWDF";

/// Only payload version understood by this codec.
pub const DELTA_VERSION: u8 = 1;

/// Bytes of a delta frame before its payload: magic, version, and length.
const DELTA_HEADER_LEN: usize = 4 + 1 + 4;

/// Default maximum number of delta generations chained behind one full one.
pub const MAX_DELTA_CHAIN: u64 = 8;

/// Default maximum encoded size of one incremental generation.
pub const MAX_DELTA_BYTES: u64 = 16 * 1024 * 1024;

/// Default maximum decode work spent reconstructing one generation.
///
/// One unit is one decoded generation frame plus one applied field change, so
/// the bound covers both a long chain and a wide delta.
pub const MAX_DELTA_DECODE_WORK: u64 = 8 * 1024 * 1024;

/// Default maximum total bytes read to reconstruct one generation.
pub const MAX_DELTA_RECOVERY_BYTES: u64 = 256 * 1024 * 1024;

/// Failures raised while encoding, decoding, replaying, or budgeting a delta.
///
/// Every variant is a refusal: a delta is never partially applied, and a
/// reconstruction that cannot be proven correct is reported instead of
/// returning a partially replayed world.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SnapshotDeltaError {
    /// A field payload could not be framed or decoded.
    Codec(CodecError),
    /// A replayed change set is not a canonical override delta.
    InvalidChange(crate::DeltaError),
    /// The four-byte frame marker is not `PWDF`.
    InvalidMagic,
    /// The payload version is not [`DELTA_VERSION`].
    UnsupportedVersion(u8),
    /// A length could not be represented by the wire format.
    LengthOverflow,
    /// The stored payload CRC-32 disagrees with the payload bytes.
    ChecksumMismatch {
        /// CRC stored in the frame.
        expected: u32,
        /// CRC computed from the payload.
        actual: u32,
    },
    /// Extra bytes follow a complete frame.
    TrailingBytes,
    /// The decoded object or field order is not canonical.
    InvalidOrdering,
    /// A delta named generation zero as its base.
    InvalidBaseGeneration(u64),
    /// A delta's base generation is not present on disk.
    MissingBase {
        /// Generation the delta requires.
        generation: u64,
    },
    /// Extending the chain would exceed the configured chain budget.
    ChainTooLong {
        /// Delta generations the chain would hold.
        generations: u64,
        /// Configured maximum.
        max: u64,
    },
    /// The target snapshot covers fewer sequences than its base.
    SequenceRegression {
        /// Sequence of the base generation.
        base: u64,
        /// Sequence of the target snapshot.
        target: u64,
    },
    /// The state a delta replayed onto is not the state it was diffed against.
    BaseStateMismatch {
        /// Generation the delta named as base.
        generation: u64,
    },
    /// Replaying the delta did not produce the state the writer hashed.
    TargetStateMismatch {
        /// Generation the delta named as base.
        generation: u64,
    },
    /// One incremental generation exceeds the delta byte budget.
    DeltaTooLarge {
        /// Encoded delta bytes.
        bytes: u64,
        /// Configured maximum.
        max: u64,
    },
    /// Reconstructing the chain would read more bytes than the budget allows.
    RecoveryBytesExceeded {
        /// Bytes the reconstruction would read.
        bytes: u64,
        /// Configured maximum.
        max: u64,
    },
    /// Reconstructing the chain would need more decode work than allowed.
    DecodeWorkExceeded {
        /// Work units the reconstruction would need.
        work: u64,
        /// Configured maximum.
        max: u64,
    },
    /// A generation in the chain is present but its frames are damaged.
    ChainCorrupt {
        /// Generation that failed to decode.
        generation: u64,
    },
}

impl core::fmt::Display for SnapshotDeltaError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Codec(error) => write!(formatter, "snapshot delta codec error: {error:?}"),
            Self::InvalidChange(error) => {
                write!(formatter, "snapshot delta change set is invalid: {error:?}")
            }
            Self::InvalidMagic => formatter.write_str("snapshot delta frame has the wrong marker"),
            Self::UnsupportedVersion(version) => {
                write!(
                    formatter,
                    "snapshot delta version {version} is not supported"
                )
            }
            Self::LengthOverflow => formatter.write_str("snapshot delta length overflow"),
            Self::ChecksumMismatch { expected, actual } => write!(
                formatter,
                "snapshot delta checksum {actual:#010x} does not match {expected:#010x}"
            ),
            Self::TrailingBytes => formatter.write_str("snapshot delta frame has trailing bytes"),
            Self::InvalidOrdering => {
                formatter.write_str("snapshot delta entries are not in canonical order")
            }
            Self::InvalidBaseGeneration(generation) => {
                write!(
                    formatter,
                    "snapshot delta names base generation {generation}"
                )
            }
            Self::MissingBase { generation } => write!(
                formatter,
                "incremental generation requires missing base generation {generation}"
            ),
            Self::ChainTooLong { generations, max } => write!(
                formatter,
                "delta chain of {generations} generations exceeds the {max}-generation budget"
            ),
            Self::SequenceRegression { base, target } => write!(
                formatter,
                "delta target sequence {target} is behind base sequence {base}"
            ),
            Self::BaseStateMismatch { generation } => write!(
                formatter,
                "base state of generation {generation} does not match the delta's base hash"
            ),
            Self::TargetStateMismatch { generation } => write!(
                formatter,
                "replayed state does not match the delta's target hash for base {generation}"
            ),
            Self::DeltaTooLarge { bytes, max } => write!(
                formatter,
                "incremental generation is {bytes} bytes, over the {max}-byte delta budget"
            ),
            Self::RecoveryBytesExceeded { bytes, max } => write!(
                formatter,
                "reconstructing the delta chain needs {bytes} bytes, over the {max}-byte budget"
            ),
            Self::DecodeWorkExceeded { work, max } => write!(
                formatter,
                "reconstructing the delta chain needs {work} decode units, over the {max} budget"
            ),
            Self::ChainCorrupt { generation } => {
                write!(
                    formatter,
                    "generation {generation} in the delta chain is damaged"
                )
            }
        }
    }
}

impl core::error::Error for SnapshotDeltaError {}

impl From<CodecError> for SnapshotDeltaError {
    fn from(error: CodecError) -> Self {
        Self::Codec(error)
    }
}

impl From<crate::DeltaError> for SnapshotDeltaError {
    fn from(error: crate::DeltaError) -> Self {
        Self::InvalidChange(error)
    }
}

/// Fail-closed limits applied to incremental generations.
///
/// The first two limits govern writing (they are checked before any byte
/// reaches the disk), the last two govern reconstruction (they are checked
/// before and while the chain is read). Every limit is inclusive: a value equal
/// to the limit is accepted and one unit more is rejected.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaBudget {
    max_chain: u64,
    max_bytes: u64,
    max_decode_work: u64,
    max_recovery_bytes: u64,
}

impl DeltaBudget {
    /// Creates a budget from its four independent limits.
    pub const fn new(
        max_chain: u64,
        max_bytes: u64,
        max_decode_work: u64,
        max_recovery_bytes: u64,
    ) -> Self {
        Self {
            max_chain,
            max_bytes,
            max_decode_work,
            max_recovery_bytes,
        }
    }

    /// Creates the default budget built from the `MAX_DELTA_*` constants.
    pub const fn default_limits() -> Self {
        Self::new(
            MAX_DELTA_CHAIN,
            MAX_DELTA_BYTES,
            MAX_DELTA_DECODE_WORK,
            MAX_DELTA_RECOVERY_BYTES,
        )
    }

    /// Returns the maximum number of delta generations behind one full one.
    pub const fn max_chain(self) -> u64 {
        self.max_chain
    }

    /// Returns the maximum encoded size of one incremental generation.
    pub const fn max_bytes(self) -> u64 {
        self.max_bytes
    }

    /// Returns the maximum decode work spent reconstructing one generation.
    pub const fn max_decode_work(self) -> u64 {
        self.max_decode_work
    }

    /// Returns the maximum total bytes read to reconstruct one generation.
    pub const fn max_recovery_bytes(self) -> u64 {
        self.max_recovery_bytes
    }

    /// Returns the budget with a different chain limit.
    pub const fn with_max_chain(mut self, max_chain: u64) -> Self {
        self.max_chain = max_chain;
        self
    }

    /// Returns the budget with a different incremental byte limit.
    pub const fn with_max_bytes(mut self, max_bytes: u64) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Returns the budget with a different decode work limit.
    pub const fn with_max_decode_work(mut self, max_decode_work: u64) -> Self {
        self.max_decode_work = max_decode_work;
        self
    }

    /// Returns the budget with a different recovery byte limit.
    pub const fn with_max_recovery_bytes(mut self, max_recovery_bytes: u64) -> Self {
        self.max_recovery_bytes = max_recovery_bytes;
        self
    }
}

impl Default for DeltaBudget {
    fn default() -> Self {
        Self::default_limits()
    }
}

/// Field-level changes for one object.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ObjectDelta {
    object: PersistentId,
    changes: Vec<FieldOverride>,
}

impl ObjectDelta {
    /// Returns the object these changes belong to.
    pub const fn object(&self) -> PersistentId {
        self.object
    }

    /// Returns the canonical field changes.
    pub fn changes(&self) -> &[FieldOverride] {
        &self.changes
    }
}

/// The difference between two snapshots, bound to the generation it applies to.
///
/// A delta is only meaningful relative to one committed generation: it records
/// that generation's number, the sequence it covered, and a hash of its state.
/// Replaying a delta onto any other state therefore fails instead of producing a
/// plausible but wrong world.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SnapshotDelta {
    base_generation: u64,
    base_sequence: u64,
    target_sequence: u64,
    base_state_hash: u64,
    target_state_hash: u64,
    objects: Vec<ObjectDelta>,
}

impl SnapshotDelta {
    /// Diffs `target` against `base`, which must be generation `base_generation`.
    ///
    /// The diff is field-level: a field whose value changed is recorded with its
    /// new value, a field the base had and the target no longer has is recorded
    /// as [`OverrideValue::Delete`], and unchanged fields are omitted. Both state
    /// hashes are computed here, so an encoded delta proves which state it
    /// belongs to in either direction.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotDeltaError::SequenceRegression`] when the target covers fewer
    /// sequences than the base and [`SnapshotDeltaError::InvalidBaseGeneration`] when the
    /// base generation is zero.
    pub fn between(
        base_generation: u64,
        base: &Snapshot,
        target: &Snapshot,
    ) -> Result<Self, SnapshotDeltaError> {
        if base_generation == 0 {
            return Err(SnapshotDeltaError::InvalidBaseGeneration(base_generation));
        }
        if target.sequence() < base.sequence() {
            return Err(SnapshotDeltaError::SequenceRegression {
                base: base.sequence(),
                target: target.sequence(),
            });
        }
        let base_state_hash = state_hash(base.state())?;
        let target_state_hash = state_hash(target.state())?;
        Ok(Self {
            base_generation,
            base_sequence: base.sequence(),
            target_sequence: target.sequence(),
            base_state_hash,
            target_state_hash,
            objects: diff_objects(base.state(), target.state()),
        })
    }

    /// Returns the generation this delta applies to.
    pub const fn base_generation(&self) -> u64 {
        self.base_generation
    }

    /// Returns the sequence the base generation covered.
    pub const fn base_sequence(&self) -> u64 {
        self.base_sequence
    }

    /// Returns the sequence this delta covers.
    pub const fn target_sequence(&self) -> u64 {
        self.target_sequence
    }

    /// Returns the hash of the base state this delta was diffed against.
    pub const fn base_state_hash(&self) -> u64 {
        self.base_state_hash
    }

    /// Returns the hash of the state this delta reconstructs.
    pub const fn target_state_hash(&self) -> u64 {
        self.target_state_hash
    }

    /// Returns the object changes in ascending [`PersistentId`] order.
    pub fn objects(&self) -> &[ObjectDelta] {
        &self.objects
    }

    /// Returns the number of objects with at least one field change.
    pub fn object_count(&self) -> usize {
        self.objects.len()
    }

    /// Returns the total number of field changes.
    pub fn change_count(&self) -> usize {
        self.objects.iter().map(|object| object.changes.len()).sum()
    }

    /// Returns true when the target state equals the base state field for field.
    pub fn is_empty(&self) -> bool {
        self.objects.is_empty()
    }

    /// Encodes the delta as one complete `PWDF` frame.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotDeltaError::LengthOverflow`] when the payload cannot be framed
    /// and the codec's value errors when a stored value is not representable.
    pub fn encode(&self) -> Result<Vec<u8>, SnapshotDeltaError> {
        let mut payload = Vec::new();
        put_u64(&mut payload, self.base_generation);
        put_u64(&mut payload, self.base_sequence);
        put_u64(&mut payload, self.target_sequence);
        put_u64(&mut payload, self.base_state_hash);
        put_u64(&mut payload, self.target_state_hash);
        put_count(&mut payload, self.objects.len())?;
        for object in &self.objects {
            put_u128(&mut payload, object.object.0);
            put_count(&mut payload, object.changes.len())?;
            for change in &object.changes {
                put_u64(&mut payload, change.field.0);
                write_value(&mut payload, &change.value)?;
            }
        }
        let length =
            u32::try_from(payload.len()).map_err(|_| SnapshotDeltaError::LengthOverflow)?;
        let mut bytes = Vec::with_capacity(DELTA_HEADER_LEN + payload.len() + 4);
        bytes.extend_from_slice(&DELTA_MAGIC);
        bytes.push(DELTA_VERSION);
        put_u32(&mut bytes, length);
        bytes.extend_from_slice(&payload);
        put_u32(&mut bytes, checksum32(&payload));
        Ok(bytes)
    }

    /// Decodes one delta frame that may be followed by more bytes.
    ///
    /// Returns the delta and the offset of the first byte after its frame, so a
    /// generation file can carry a scene segment after the delta the same way a
    /// full generation carries one after its snapshot frame.
    ///
    /// # Errors
    ///
    /// Returns the matching [`SnapshotDeltaError`] for a wrong marker, unsupported
    /// version, damaged length, checksum mismatch, non-canonical ordering, or an
    /// unrepresentable value.
    pub fn decode_prefix(bytes: &[u8]) -> Result<(Self, usize), SnapshotDeltaError> {
        let mut reader = Reader::new(bytes);
        if reader.take(4)? != DELTA_MAGIC {
            return Err(SnapshotDeltaError::InvalidMagic);
        }
        let version = reader.u8()?;
        if version != DELTA_VERSION {
            return Err(SnapshotDeltaError::UnsupportedVersion(version));
        }
        let length =
            usize::try_from(reader.u32()?).map_err(|_| SnapshotDeltaError::LengthOverflow)?;
        let payload = reader.take(length)?;
        let expected = reader.u32()?;
        let actual = checksum32(payload);
        if actual != expected {
            return Err(SnapshotDeltaError::ChecksumMismatch { expected, actual });
        }
        let consumed = reader.position();
        let mut reader = Reader::new(payload);
        let base_generation = reader.u64()?;
        let base_sequence = reader.u64()?;
        let target_sequence = reader.u64()?;
        let base_state_hash = reader.u64()?;
        let target_state_hash = reader.u64()?;
        if base_generation == 0 {
            return Err(SnapshotDeltaError::InvalidBaseGeneration(base_generation));
        }
        if target_sequence < base_sequence {
            return Err(SnapshotDeltaError::SequenceRegression {
                base: base_sequence,
                target: target_sequence,
            });
        }
        let object_count = reader.count()?;
        let mut objects: Vec<ObjectDelta> = Vec::new();
        let mut previous_object = None;
        for _ in 0..object_count {
            let object = PersistentId(reader.u128()?);
            if let Some(previous) = previous_object
                && previous >= object
            {
                return Err(SnapshotDeltaError::InvalidOrdering);
            }
            previous_object = Some(object);
            let change_count = reader.count()?;
            let mut changes: Vec<FieldOverride> = Vec::with_capacity(change_count as usize);
            let mut previous_field: Option<FieldId> = None;
            for _ in 0..change_count {
                let field = FieldId(reader.u64()?);
                if let Some(previous) = previous_field
                    && previous >= field
                {
                    return Err(SnapshotDeltaError::InvalidOrdering);
                }
                previous_field = Some(field);
                let value = read_value(&mut reader)?;
                changes.push(FieldOverride { field, value });
            }
            objects.push(ObjectDelta { object, changes });
        }
        reader.finish()?;
        Ok((
            Self {
                base_generation,
                base_sequence,
                target_sequence,
                base_state_hash,
                target_state_hash,
                objects,
            },
            consumed,
        ))
    }

    /// Decodes exactly one delta frame and rejects trailing bytes.
    ///
    /// # Errors
    ///
    /// Returns the decode errors of [`Self::decode_prefix`] and
    /// [`SnapshotDeltaError::TrailingBytes`] when the frame is not the whole input.
    pub fn decode(bytes: &[u8]) -> Result<Self, SnapshotDeltaError> {
        let (delta, consumed) = Self::decode_prefix(bytes)?;
        if consumed == bytes.len() {
            Ok(delta)
        } else {
            Err(SnapshotDeltaError::TrailingBytes)
        }
    }

    /// Replays the delta onto `base_state` and verifies both state hashes.
    ///
    /// `base_state` must be the state of [`Self::base_generation`]; the recorded
    /// base hash is recomputed from it before any change is applied, so a delta
    /// replayed onto the wrong generation fails instead of corrupting the world.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotDeltaError::BaseStateMismatch`] when `base_state` is not the
    /// diffed state, [`SnapshotDeltaError::TargetStateMismatch`] when the replayed state
    /// is not the hashed target, and the codec errors for a damaged payload.
    pub fn replay(&self, base_state: &WorldState) -> Result<WorldState, SnapshotDeltaError> {
        if state_hash(base_state)? != self.base_state_hash {
            return Err(SnapshotDeltaError::BaseStateMismatch {
                generation: self.base_generation,
            });
        }
        let mut state = base_state.clone();
        for object in &self.objects {
            let delta = OverrideDelta::new(object.changes.clone())?;
            state.apply_delta(object.object, &delta);
        }
        if state_hash(&state)? != self.target_state_hash {
            return Err(SnapshotDeltaError::TargetStateMismatch {
                generation: self.base_generation,
            });
        }
        Ok(state)
    }

    /// Replays the delta and binds it to [`Self::target_sequence`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::replay`].
    pub fn replay_snapshot(&self, base_state: &WorldState) -> Result<Snapshot, SnapshotDeltaError> {
        let state = self.replay(base_state)?;
        Ok(Snapshot::new(self.target_sequence, state))
    }
}

/// Computes the stable hash of one materialized state.
///
/// The hash covers the canonical snapshot state encoding, so it changes when any
/// field value, object, or field identity changes and never when the state is
/// merely re-encoded.
///
/// # Errors
///
/// Returns the codec error of the canonical encoding, which can only happen for
/// an unrepresentable field count or value.
pub fn state_hash(state: &WorldState) -> Result<u64, SnapshotDeltaError> {
    Ok(hash64(&crate::codec::encode_state_payload(state)?))
}

/// Diffs two states into canonical object changes.
fn diff_objects(base: &WorldState, target: &WorldState) -> Vec<ObjectDelta> {
    let mut objects = Vec::new();
    let mut base_objects = base.iter().peekable();
    let mut target_objects = target.iter().peekable();
    loop {
        let next = match (base_objects.peek(), target_objects.peek()) {
            (Some((base_id, _)), Some((target_id, _))) => {
                if base_id <= target_id {
                    Some((**base_id, true))
                } else {
                    Some((**target_id, false))
                }
            }
            (Some((base_id, _)), None) => Some((**base_id, true)),
            (None, Some((target_id, _))) => Some((**target_id, false)),
            (None, None) => None,
        };
        let Some((object, take_base)) = next else {
            break;
        };
        let changes = if take_base {
            let base_state = base_objects.next().map(|(_, state)| state);
            let target_state = if target_objects
                .peek()
                .is_some_and(|(target_id, _)| **target_id == object)
            {
                target_objects.next().map(|(_, state)| state)
            } else {
                None
            };
            field_changes(base_state, target_state)
        } else {
            let target_state = target_objects.next().map(|(_, state)| state);
            field_changes(None, target_state)
        };
        if !changes.is_empty() {
            objects.push(ObjectDelta { object, changes });
        }
    }
    objects
}

/// Diffs one object's fields, encoding removals as deletions.
fn field_changes(base: Option<&ObjectState>, target: Option<&ObjectState>) -> Vec<FieldOverride> {
    let mut changes = Vec::new();
    let mut base_fields = base.map(ObjectState::iter).into_iter().flatten().peekable();
    let mut target_fields = target
        .map(ObjectState::iter)
        .into_iter()
        .flatten()
        .peekable();
    loop {
        let next = match (base_fields.peek(), target_fields.peek()) {
            (Some((base_field, _)), Some((target_field, _))) => {
                if base_field <= target_field {
                    Some((**base_field, true))
                } else {
                    Some((**target_field, false))
                }
            }
            (Some((base_field, _)), None) => Some((**base_field, true)),
            (None, Some((target_field, _))) => Some((**target_field, false)),
            (None, None) => None,
        };
        let Some((field, take_base)) = next else {
            break;
        };
        if take_base {
            let base_value = base_fields.next().map(|(_, value)| value);
            let target_value = if target_fields
                .peek()
                .is_some_and(|(target_field, _)| **target_field == field)
            {
                target_fields.next().map(|(_, value)| value)
            } else {
                None
            };
            match (base_value, target_value) {
                (Some(base_value), Some(target_value)) if base_value != target_value => {
                    changes.push(FieldOverride {
                        field,
                        value: target_value.clone(),
                    });
                }
                (Some(_), None) => changes.push(FieldOverride {
                    field,
                    value: crate::OverrideValue::Delete,
                }),
                _ => {}
            }
        } else if let Some((_, value)) = target_fields.next() {
            changes.push(FieldOverride {
                field,
                value: value.clone(),
            });
        }
    }
    changes
}
