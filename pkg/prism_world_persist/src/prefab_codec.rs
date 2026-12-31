//! Prefab-override frame codec.
//!
//! An override segment is one standalone frame in the same shape the snapshot,
//! scene, and physics frames use:
//!
//! ```text
//! PWF1 | format_version:u16le | payload_len:u32le | payload | crc32:u32le
//! ```
//!
//! The marker and the version field are both explicit, and the version is
//! interpreted before a single payload byte is: a frame written by a newer build
//! states a version above [`FormatTag::Prefab`]'s current version and is refused
//! as [`crate::PrefabSegmentError::UnsupportedVersion`] with a `FromNewer`
//! rejection, which the checkpoint store turns into a hard [`crate::FormatError`]
//! instead of rolling back to an older generation. That keeps a downgraded build
//! from overwriting a newer archive's overrides with its own reading of them.
//!
//! # Payload layout
//!
//! ```text
//! sequence:u64 | instance_count:u32
//! instance_count × {
//!     entity:u64 | local:u64 | property_count:u32 | op_count:u32
//!     property_count × { target:u32 | component:u64 | path | value }
//!     op_count       × { tag:u8 | ... }
//! }
//! ```
//!
//! A path is `segment_count:u32` followed by one record per segment:
//! `tag:u8` plus either `len:u32 | utf8` for a name or `index:u32` for an index.
//! A value is `tag:u8` plus `bool:u8`, `i64:u64le`, `u64:u64le`, `f32:u32le` bit
//! pattern, `f64:u64le` bit pattern, `len:u32 | utf8`, or `len:u32 | bytes`.
//! Structural ops are `1 AddEntity {local:u32, parent:u32, archetype:u32-len
//! vector of u64, data:u32-len bytes}`, `2 RemoveEntity {local:u32}`,
//! `3 AddComponent {target:u32, component:u64, data:u32-len bytes}`, and
//! `4 RemoveComponent {target:u32, component:u64}`.
//!
//! An empty segment is 26 bytes: 10 header, 12 payload, 4 trailer. Every count
//! and length is bounded by the segment budget before it is allocated, so a
//! forged count cannot turn into a large allocation.
//!
//! # Order is part of the format
//!
//! Instances are written in strictly ascending entity order and the field
//! overrides of an instance in ascending `(target, component, path)` order. The
//! decoder rebuilds the set with
//! [`crate::PrefabOverrideSet::from_canonical`], which refuses any other order, so
//! a payload whose order was changed in place fails instead of attaching an
//! override to a different instance. Encoding is a pure function of the set,
//! which is what makes two encodes of one set byte-identical.
//!
//! # Where the segment sits in a generation
//!
//! A generation file is `snapshot frame | scene frame? | physics frame? |
//! prefab frame?`. The override frame comes last because it is the only one whose
//! validation needs another segment: instance identity is proven against the
//! scene's entity mapping, so a generation that carries overrides without a scene
//! is refused as [`crate::PrefabSegmentError::SceneRequired`].

use alloc::string::String;
use alloc::vec::Vec;

use crate::codec::{put_u32, put_u64, CodecError, Reader};
use crate::format::{FormatTag, FormatVersion};
use crate::hash::checksum32;
use crate::prefab::{
    unsupported_prefab_version, PrefabFieldPath, PrefabFieldSegment, PrefabOverrideEntry,
    PrefabOverrideSet, PrefabPropertyOverride, PrefabSegmentBudget, PrefabSegmentError,
    PrefabStructuralOp, PrefabValue, OP_ADD_COMPONENT, OP_ADD_ENTITY, OP_REMOVE_COMPONENT,
    OP_REMOVE_ENTITY, SEGMENT_INDEX, SEGMENT_NAME, VALUE_BOOL, VALUE_BYTES, VALUE_F32, VALUE_F64,
    VALUE_I64, VALUE_STR, VALUE_U64,
};
use crate::scene::LocalInstanceId;

/// Four-byte marker that starts an override segment frame.
pub(crate) const PREFAB_MAGIC: [u8; 4] = *b"PWF1";

/// Bytes before the payload: marker, `u16` version, `u32` payload length.
const PREFAB_HEADER_LEN: usize = 4 + 2 + 4;

/// Bytes of the `u16` version field.
const PREFAB_VERSION_LEN: usize = 2;

/// Bytes of the trailing CRC-32.
const PREFAB_TRAILER_LEN: usize = 4;

/// Bytes of one instance's fixed part: entity, local, both counts.
const ENTRY_HEADER_LEN: usize = 8 + 8 + 4 + 4;

/// Encodes one override segment frame.
///
/// The instance count, the validation work, and the finished frame length are
/// checked before the frame is returned, so a set that would exceed any budget
/// dimension never leaves this function.
///
/// # Errors
///
/// Returns [`PrefabSegmentError::BudgetExceeded`] for the first exceeded
/// dimension and [`PrefabSegmentError::LengthOverflow`] when a count or the frame
/// length does not fit its encoded width.
pub fn encode_prefab_frame(
    set: &PrefabOverrideSet,
    budget: PrefabSegmentBudget,
) -> Result<Vec<u8>, PrefabSegmentError> {
    budget.check_snapshot(set)?;
    let mut payload = Vec::with_capacity(
        ENTRY_HEADER_LEN
            .saturating_mul(set.entries().len())
            .saturating_add(12),
    );
    put_u64(&mut payload, set.sequence());
    put_count(&mut payload, set.entries().len())?;
    for entry in set.entries() {
        put_u64(&mut payload, entry.entity());
        put_u64(&mut payload, entry.local().0);
        put_count(&mut payload, entry.properties().len())?;
        put_count(&mut payload, entry.structural().len())?;
        for property in entry.properties() {
            write_property(&mut payload, property)?;
        }
        for op in entry.structural() {
            write_op(&mut payload, op)?;
        }
    }
    let total = PREFAB_HEADER_LEN
        .checked_add(payload.len())
        .and_then(|partial| partial.checked_add(PREFAB_TRAILER_LEN))
        .ok_or(PrefabSegmentError::LengthOverflow)?;
    budget.check_frame_bytes(total as u64)?;
    build_frame(&payload)
}

/// Wraps a payload in a versioned override frame.
fn build_frame(payload: &[u8]) -> Result<Vec<u8>, PrefabSegmentError> {
    let length = u32::try_from(payload.len()).map_err(|_| PrefabSegmentError::LengthOverflow)?;
    let version = FormatTag::Prefab.current().raw();
    let mut bytes = Vec::with_capacity(PREFAB_HEADER_LEN + payload.len() + PREFAB_TRAILER_LEN);
    bytes.extend_from_slice(&PREFAB_MAGIC);
    bytes.extend_from_slice(&version.to_le_bytes());
    put_u32(&mut bytes, length);
    bytes.extend_from_slice(payload);
    put_u32(&mut bytes, checksum32(payload));
    Ok(bytes)
}

/// Appends one local count as a `u32`.
fn put_count(output: &mut Vec<u8>, count: usize) -> Result<(), PrefabSegmentError> {
    let count = u32::try_from(count).map_err(|_| PrefabSegmentError::LengthOverflow)?;
    put_u32(output, count);
    Ok(())
}

/// Appends one byte slice as a `u32` length plus its bytes.
fn write_bytes(output: &mut Vec<u8>, bytes: &[u8]) -> Result<(), PrefabSegmentError> {
    put_count(output, bytes.len())?;
    output.extend_from_slice(bytes);
    Ok(())
}

/// Appends one field override.
fn write_property(
    output: &mut Vec<u8>,
    property: &PrefabPropertyOverride,
) -> Result<(), PrefabSegmentError> {
    put_u32(output, property.target());
    put_u64(output, property.component());
    write_path(output, property.path())?;
    write_value(output, property.value())
}

/// Appends one field path.
fn write_path(output: &mut Vec<u8>, path: &PrefabFieldPath) -> Result<(), PrefabSegmentError> {
    put_count(output, path.len())?;
    for segment in path.segments() {
        match segment {
            PrefabFieldSegment::Name(name) => {
                output.push(SEGMENT_NAME);
                write_bytes(output, name.as_bytes())?;
            }
            PrefabFieldSegment::Index(index) => {
                output.push(SEGMENT_INDEX);
                put_u32(output, *index);
            }
        }
    }
    Ok(())
}

/// Appends one override value.
fn write_value(output: &mut Vec<u8>, value: &PrefabValue) -> Result<(), PrefabSegmentError> {
    output.push(value.tag());
    match value {
        PrefabValue::Bool(flag) => output.push(u8::from(*flag)),
        PrefabValue::I64(number) => output.extend_from_slice(&number.to_le_bytes()),
        PrefabValue::U64(number) => put_u64(output, *number),
        PrefabValue::F32(number) => put_u32(output, number.to_bits()),
        PrefabValue::F64(number) => put_u64(output, number.to_bits()),
        PrefabValue::Str(text) => write_bytes(output, text.as_bytes())?,
        PrefabValue::Bytes(bytes) => write_bytes(output, bytes)?,
    }
    Ok(())
}

/// Appends one structural op.
fn write_op(output: &mut Vec<u8>, op: &PrefabStructuralOp) -> Result<(), PrefabSegmentError> {
    output.push(op.tag());
    match op {
        PrefabStructuralOp::AddEntity {
            local,
            parent,
            archetype,
            data,
        } => {
            put_u32(output, *local);
            put_u32(output, *parent);
            put_count(output, archetype.len())?;
            for component in archetype {
                put_u64(output, *component);
            }
            write_bytes(output, data)?;
        }
        PrefabStructuralOp::RemoveEntity { local } => {
            put_u32(output, *local);
        }
        PrefabStructuralOp::AddComponent {
            target,
            component,
            data,
        } => {
            put_u32(output, *target);
            put_u64(output, *component);
            write_bytes(output, data)?;
        }
        PrefabStructuralOp::RemoveComponent { target, component } => {
            put_u32(output, *target);
            put_u64(output, *component);
        }
    }
    Ok(())
}

/// Decodes one override frame and reports the version it was written with.
///
/// The budget is applied in this order: the whole frame must fit the byte limit,
/// the declared payload length must fit it too, the instance count is checked
/// before the entries are read, and the accumulated validation work is checked
/// after every instance. The version is interpreted before the payload, so a
/// frame from a newer build is rejected before its contents are looked at.
///
/// # Errors
///
/// Returns [`PrefabSegmentError::UnsupportedVersion`] for a frame this build
/// cannot read, the framing variants for a truncated, oversized,
/// mis-checksummed, or trailing-byte frame, the budget variant for an exceeded
/// dimension, and the validation variants of
/// [`PrefabOverrideEntry::from_canonical`].
pub fn decode_prefab_frame_versioned(
    bytes: &[u8],
    budget: PrefabSegmentBudget,
) -> Result<(PrefabOverrideSet, FormatVersion), PrefabSegmentError> {
    budget.check_frame_bytes(bytes.len() as u64)?;
    let mut reader = Reader::new(bytes);
    let magic = reader.take(4)?;
    if magic != PREFAB_MAGIC {
        return Err(PrefabSegmentError::InvalidMagic);
    }
    let low = u16::from(reader.u8()?);
    let high = u16::from(reader.u8()?);
    let found = FormatVersion::new(low | (high << 8));
    let layout = FormatTag::Prefab.current();
    if found != layout {
        return Err(unsupported_prefab_version(layout, found));
    }
    let declared = u64::from(reader.u32()?);
    if declared > budget.max_bytes() {
        return Err(PrefabSegmentError::PayloadTooLarge {
            bytes: declared,
            max: budget.max_bytes(),
        });
    }
    let length = usize::try_from(declared).map_err(|_| PrefabSegmentError::LengthOverflow)?;
    let payload = reader.take(length)?;
    let expected = reader.u32()?;
    finish(&mut reader)?;
    let actual = checksum32(payload);
    if actual != expected {
        return Err(PrefabSegmentError::ChecksumMismatch { expected, actual });
    }

    let mut reader = Reader::new(payload);
    let sequence = reader.u64()?;
    let count = reader.count()?;
    budget.check_instances(count)?;
    let mut work = 0u64;
    let mut entries = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let entity = reader.u64()?;
        let local = LocalInstanceId(reader.u64()?);
        let properties = reader.count()?;
        let ops = reader.count()?;
        let mut field_overrides = Vec::with_capacity(properties as usize);
        for _ in 0..properties {
            field_overrides.push(read_property(&mut reader)?);
        }
        let mut structural = Vec::with_capacity(ops as usize);
        for _ in 0..ops {
            structural.push(read_op(&mut reader)?);
        }
        let entry =
            PrefabOverrideEntry::from_canonical(entity, local, field_overrides, structural)?;
        work = work.saturating_add(entry.work());
        budget.check_work(work)?;
        entries.push(entry);
    }
    finish(&mut reader)?;
    let set = PrefabOverrideSet::from_canonical(sequence, entries)?;
    Ok((set, layout))
}

/// Decodes one override frame without reporting its version.
///
/// # Errors
///
/// See [`decode_prefab_frame_versioned`].
pub fn decode_prefab_frame(
    bytes: &[u8],
    budget: PrefabSegmentBudget,
) -> Result<PrefabOverrideSet, PrefabSegmentError> {
    decode_prefab_frame_versioned(bytes, budget).map(|(set, _version)| set)
}

/// Returns the byte length of the override frame at the front of `bytes`.
///
/// Only the header is interpreted; the payload, its checksum, and its budget are
/// still enforced by [`decode_prefab_frame_versioned`].
///
/// # Errors
///
/// Returns [`PrefabSegmentError::InvalidMagic`] when `bytes` does not start with
/// the override marker, [`PrefabSegmentError::UnexpectedEof`] when the declared
/// frame is not fully present, and [`PrefabSegmentError::LengthOverflow`] when the
/// declared length cannot be addressed.
pub(crate) fn prefab_frame_len(bytes: &[u8]) -> Result<usize, PrefabSegmentError> {
    let mut reader = Reader::new(bytes);
    let magic = reader.take(4)?;
    if magic != PREFAB_MAGIC {
        return Err(PrefabSegmentError::InvalidMagic);
    }
    reader.take(PREFAB_VERSION_LEN)?;
    let declared = u64::from(reader.u32()?);
    let length = usize::try_from(declared).map_err(|_| PrefabSegmentError::LengthOverflow)?;
    let total = reader
        .position()
        .checked_add(length)
        .and_then(|partial| partial.checked_add(PREFAB_TRAILER_LEN))
        .ok_or(PrefabSegmentError::LengthOverflow)?;
    if total > bytes.len() {
        return Err(PrefabSegmentError::UnexpectedEof);
    }
    Ok(total)
}

/// Reads one field override.
fn read_property(reader: &mut Reader<'_>) -> Result<PrefabPropertyOverride, PrefabSegmentError> {
    let target = reader.u32()?;
    let component = reader.u64()?;
    let path = read_path(reader)?;
    let value = read_value(reader)?;
    Ok(PrefabPropertyOverride::new(target, component, path, value))
}

/// Reads one field path.
fn read_path(reader: &mut Reader<'_>) -> Result<PrefabFieldPath, PrefabSegmentError> {
    let count = reader.count()?;
    let mut segments = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let segment = match reader.u8()? {
            SEGMENT_NAME => PrefabFieldSegment::Name(read_text(reader)?.into_boxed_str()),
            SEGMENT_INDEX => PrefabFieldSegment::Index(reader.u32()?),
            other => return Err(PrefabSegmentError::InvalidSegmentTag(other)),
        };
        segments.push(segment);
    }
    Ok(PrefabFieldPath::from_segments(segments))
}

/// Reads one `u32`-length-prefixed UTF-8 string.
fn read_text(reader: &mut Reader<'_>) -> Result<String, PrefabSegmentError> {
    let length = reader.count()? as usize;
    let bytes = reader.take(length)?;
    let text = core::str::from_utf8(bytes).map_err(|_| PrefabSegmentError::InvalidUtf8)?;
    Ok(String::from(text))
}

/// Reads one `u32`-length-prefixed byte string.
fn read_bytes(reader: &mut Reader<'_>) -> Result<Vec<u8>, PrefabSegmentError> {
    let length = reader.count()? as usize;
    Ok(reader.take(length)?.to_vec())
}

/// Reads one override value.
fn read_value(reader: &mut Reader<'_>) -> Result<PrefabValue, PrefabSegmentError> {
    let tag = reader.u8()?;
    let value = match tag {
        VALUE_BOOL => match reader.u8()? {
            0 => PrefabValue::Bool(false),
            1 => PrefabValue::Bool(true),
            other => return Err(PrefabSegmentError::InvalidBoolean(other)),
        },
        VALUE_I64 => {
            let bits = reader.u64()?;
            PrefabValue::I64(i64::from_le_bytes(bits.to_le_bytes()))
        }
        VALUE_U64 => PrefabValue::U64(reader.u64()?),
        VALUE_F32 => PrefabValue::F32(f32::from_bits(reader.u32()?)),
        VALUE_F64 => PrefabValue::F64(f64::from_bits(reader.u64()?)),
        VALUE_STR => PrefabValue::Str(read_text(reader)?),
        VALUE_BYTES => PrefabValue::Bytes(read_bytes(reader)?),
        other => return Err(PrefabSegmentError::InvalidValueTag(other)),
    };
    Ok(value)
}

/// Reads one structural op.
fn read_op(reader: &mut Reader<'_>) -> Result<PrefabStructuralOp, PrefabSegmentError> {
    let op = match reader.u8()? {
        OP_ADD_ENTITY => {
            let local = reader.u32()?;
            let parent = reader.u32()?;
            let count = reader.count()?;
            let mut archetype = Vec::with_capacity(count as usize);
            for _ in 0..count {
                archetype.push(reader.u64()?);
            }
            let data = read_bytes(reader)?;
            PrefabStructuralOp::AddEntity {
                local,
                parent,
                archetype,
                data,
            }
        }
        OP_REMOVE_ENTITY => PrefabStructuralOp::RemoveEntity {
            local: reader.u32()?,
        },
        OP_ADD_COMPONENT => PrefabStructuralOp::AddComponent {
            target: reader.u32()?,
            component: reader.u64()?,
            data: read_bytes(reader)?,
        },
        OP_REMOVE_COMPONENT => PrefabStructuralOp::RemoveComponent {
            target: reader.u32()?,
            component: reader.u64()?,
        },
        other => return Err(PrefabSegmentError::InvalidOpTag(other)),
    };
    Ok(op)
}

/// Finishes one reader, reporting trailing bytes as this segment's own error.
///
/// The frame and the payload are both exact-length, so leftover bytes mean the
/// declared length disagrees with the content. Naming that rejection directly
/// keeps it distinguishable from a codec failure of a different shape.
///
/// # Errors
///
/// Returns [`PrefabSegmentError::TrailingBytes`] when bytes remain, and the
/// underlying codec failure otherwise.
fn finish(reader: &mut Reader<'_>) -> Result<(), PrefabSegmentError> {
    match reader.finish() {
        Ok(()) => Ok(()),
        Err(CodecError::TrailingBytes) => Err(PrefabSegmentError::TrailingBytes),
        Err(other) => Err(PrefabSegmentError::Codec(other)),
    }
}
