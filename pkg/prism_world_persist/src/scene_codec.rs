//! Scene-segment frame codec.
//!
//! A scene segment is one standalone frame in the same shape the snapshot
//! frames use, and its format version is explicit:
//!
//! * version 1 — `PWS1 | version:u8 | payload_len:u32le | payload | crc32:u32le`
//! * version 2 — `PWS2 | format_version:u16le | payload_len:u32le | payload | crc32:u32le`
//!
//! Both layouts carry the same payload body. Version 2 exists so the scene
//! family states its version in a `u16` like the snapshot family does, and so a
//! reader can tell the two layouts apart from the marker alone instead of from
//! the header length. A `PWS1` frame is read as version 1 only; any other
//! version byte in that layout, and any version other than the current one in
//! the `PWS2` layout, is refused with an explicit
//! [`SceneSegmentError::UnsupportedVersion`] rather than guessed at.
//!
//! The segment is appended to the snapshot frame inside a single generation
//! file, so an older generation that has no segment still decodes: the
//! snapshot frame is self-delimiting and the loader treats "no trailing
//! bytes" as "no scene segment". A generation that has a segment is checked
//! against the snapshot frame's sequence before it is accepted, which keeps
//! one sequence covering both halves of the checkpoint.

use alloc::vec::Vec;

use crate::codec::{put_count, put_u128, put_u32, put_u64, read_delta, write_delta, Reader};
use crate::format::{FormatTag, FormatVersion, UnsupportedVersion, VersionRange, VersionRejection};
use crate::hash::checksum32;
use crate::scene::{
    EntityBinding, InstanceVariant, LocalInstanceId, SceneResidencySnapshot, SceneSegmentBudget,
    SceneSegmentError, SceneTreeKey, SceneTreeSnapshot, SectorKey, SectorResidency, TemplateId,
};
use crate::{PersistentId, Snapshot};

/// Four-byte marker that starts a version 1 scene segment.
const SCENE_MAGIC_V1: [u8; 4] = *b"PWS1";

/// Four-byte marker that starts a version 2 (and later) scene segment.
const SCENE_MAGIC: [u8; 4] = *b"PWS2";

/// Bytes of a scene frame before its payload: magic, `u16` version, and length.
const SCENE_HEADER_LEN: usize = 4 + 2 + 4;

/// Tag stored for "the tree has no persisted variant".
const VARIANT_NONE: u8 = 0;

/// Tag stored for "the tree has a persisted variant".
const VARIANT_PRESENT: u8 = 1;

/// A decoded generation file: the snapshot frame and its optional scene segment.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointBundle {
    snapshot: Snapshot,
    snapshot_version: FormatVersion,
    scene: Option<SceneResidencySnapshot>,
    scene_version: Option<FormatVersion>,
}

impl CheckpointBundle {
    /// Returns the materialized world state of the generation.
    pub const fn snapshot(&self) -> &Snapshot {
        &self.snapshot
    }

    /// Returns the format version the snapshot frame declared.
    pub const fn snapshot_version(&self) -> FormatVersion {
        self.snapshot_version
    }

    /// Returns the scene segment, or `None` for a pre-scene generation.
    pub const fn scene(&self) -> Option<&SceneResidencySnapshot> {
        self.scene.as_ref()
    }

    /// Returns the format version the scene segment declared, when present.
    pub const fn scene_version(&self) -> Option<FormatVersion> {
        self.scene_version
    }

    /// Consumes the bundle and returns both halves.
    pub fn into_parts(self) -> (Snapshot, Option<SceneResidencySnapshot>) {
        (self.snapshot, self.scene)
    }
}

/// Encodes one scene segment frame.
///
/// The entry-count budgets are checked before encoding and the encoded byte
/// budget is checked before the frame is returned, so an over-budget segment
/// never reaches a caller that would hand it to the filesystem.
///
/// # Errors
///
/// Returns [`SceneSegmentError::BudgetExceeded`] when a budget is exceeded and
/// [`SceneSegmentError::LengthOverflow`] when the payload cannot be framed.
pub fn encode_scene_frame(
    snapshot: &SceneResidencySnapshot,
    budget: SceneSegmentBudget,
) -> Result<Vec<u8>, SceneSegmentError> {
    budget.check_snapshot(snapshot)?;
    let mut payload = Vec::new();
    put_u64(&mut payload, snapshot.sequence());
    put_count(&mut payload, snapshot.sector_count())?;
    for entry in snapshot.sectors() {
        let sector = entry.sector();
        payload.push(sector.level);
        put_u64(&mut payload, sector.x as u64);
        put_u64(&mut payload, sector.y as u64);
        put_u64(&mut payload, sector.z as u64);
        put_u64(&mut payload, entry.generation());
    }
    put_count(&mut payload, snapshot.tree_count())?;
    for tree in snapshot.trees() {
        let key = tree.key();
        put_u128(&mut payload, key.template.0);
        put_u64(&mut payload, key.id);
        put_u64(&mut payload, tree.generation());
        put_u64(&mut payload, tree.root().unwrap_or(0));
        put_u32(&mut payload, tree.instances());
        match tree.variant() {
            None => payload.push(VARIANT_NONE),
            Some(variant) => {
                payload.push(VARIANT_PRESENT);
                match variant.persistent() {
                    None => payload.push(0),
                    Some(persistent) => {
                        payload.push(1);
                        put_u128(&mut payload, persistent.0);
                    }
                }
                payload.push(variant.tier());
                write_delta(&mut payload, variant.overrides())?;
            }
        }
        put_count(&mut payload, tree.bindings().len())?;
        for binding in tree.bindings() {
            put_u64(&mut payload, binding.entity);
            put_u64(&mut payload, binding.local.0);
        }
    }
    let length = u64::try_from(SCENE_HEADER_LEN + payload.len() + 4)
        .map_err(|_| SceneSegmentError::LengthOverflow)?;
    budget.check_frame_bytes(length)?;
    build_frame(payload)
}

/// Decodes one complete scene segment frame.
///
/// Decoding checks the frame marker, version, length, CRC-32, every entry
/// budget, and the canonical ordering of the decoded entries. A truncated or
/// bit-flipped segment is reported instead of being returned partially.
///
/// # Errors
///
/// Returns the matching [`SceneSegmentError`] variant for any structural
/// damage, unreadable format version, budget violation, or invalid entry.
pub fn decode_scene_frame(
    bytes: &[u8],
    budget: SceneSegmentBudget,
) -> Result<SceneResidencySnapshot, SceneSegmentError> {
    decode_scene_frame_versioned(bytes, budget).map(|(scene, _version)| scene)
}

/// Returns the byte length of the scene frame at the front of `bytes`.
///
/// The length comes from the frame's own header, so a caller that appends
/// another frame after a scene segment can find the boundary without decoding
/// the payload first. Only the header is interpreted: the payload, its checksum,
/// and its budget are still enforced by [`decode_scene_frame_versioned`], so a
/// split frame is never trusted on the strength of this function alone.
///
/// # Errors
///
/// Returns [`SceneSegmentError::InvalidMagic`] when `bytes` does not start with
/// a scene marker, [`SceneSegmentError::UnexpectedEof`] when the header or the
/// declared frame is not fully present, and
/// [`SceneSegmentError::LengthOverflow`] when the declared length cannot be
/// addressed.
pub fn scene_frame_len(bytes: &[u8]) -> Result<usize, SceneSegmentError> {
    let mut reader = Reader::new(bytes);
    let magic = reader.take(4)?;
    let version_len = if magic == SCENE_MAGIC_V1 {
        1
    } else if magic == SCENE_MAGIC {
        2
    } else {
        return Err(SceneSegmentError::InvalidMagic);
    };
    reader.take(version_len)?;
    let declared = u64::from(reader.u32()?);
    let length = usize::try_from(declared).map_err(|_| SceneSegmentError::LengthOverflow)?;
    let total = reader
        .position()
        .checked_add(length)
        .and_then(|partial| partial.checked_add(4))
        .ok_or(SceneSegmentError::LengthOverflow)?;
    if total > bytes.len() {
        return Err(SceneSegmentError::UnexpectedEof);
    }
    Ok(total)
}

/// Decodes one complete scene segment frame and reports its format version.
///
/// # Errors
///
/// Returns [`SceneSegmentError::UnsupportedVersion`] when the frame declares a
/// version this build cannot read, and the same variants
/// [`decode_scene_frame`] reports otherwise.
pub fn decode_scene_frame_versioned(
    bytes: &[u8],
    budget: SceneSegmentBudget,
) -> Result<(SceneResidencySnapshot, FormatVersion), SceneSegmentError> {
    budget.check_frame_bytes(bytes.len() as u64)?;
    let mut reader = Reader::new(bytes);
    let magic = reader.take(4)?;
    let version = if magic == SCENE_MAGIC_V1 {
        let found = FormatVersion::new(u16::from(reader.u8()?));
        if found != FormatVersion::FIRST {
            return Err(unsupported_scene_version(FormatVersion::FIRST, found));
        }
        FormatVersion::FIRST
    } else if magic == SCENE_MAGIC {
        let low = u16::from(reader.u8()?);
        let high = u16::from(reader.u8()?);
        let found = FormatVersion::new(low | (high << 8));
        let layout = FormatTag::Scene.current();
        if found != layout {
            return Err(unsupported_scene_version(layout, found));
        }
        layout
    } else {
        return Err(SceneSegmentError::InvalidMagic);
    };
    let declared = u64::from(reader.u32()?);
    if declared > budget.max_bytes() {
        return Err(SceneSegmentError::PayloadTooLarge {
            bytes: declared,
            max: budget.max_bytes(),
        });
    }
    let length = usize::try_from(declared).map_err(|_| SceneSegmentError::LengthOverflow)?;
    let payload = reader.take(length)?;
    let expected = reader.u32()?;
    reader.finish()?;
    let actual = checksum32(payload);
    if actual != expected {
        return Err(SceneSegmentError::ChecksumMismatch { expected, actual });
    }

    let mut reader = Reader::new(payload);
    let sequence = reader.u64()?;
    let sector_count = reader.count()?;
    budget.check_counts(u64::from(sector_count), 0, 0)?;
    let mut sectors = Vec::new();
    for _ in 0..sector_count {
        let level = reader.u8()?;
        let x = reader.u64()? as i64;
        let y = reader.u64()? as i64;
        let z = reader.u64()? as i64;
        let generation = reader.u64()?;
        sectors.push(SectorResidency::new(
            SectorKey::new(level, x, y, z),
            generation,
        ));
    }
    let tree_count = reader.count()?;
    budget.check_counts(u64::from(sector_count), u64::from(tree_count), 0)?;
    let mut trees = Vec::new();
    let mut bindings_total = 0_u64;
    for _ in 0..tree_count {
        let template = TemplateId(reader.u128()?);
        let id = reader.u64()?;
        let generation = reader.u64()?;
        let root = match reader.u64()? {
            0 => None,
            bits => Some(bits),
        };
        let instances = reader.u32()?;
        let variant = match reader.u8()? {
            VARIANT_NONE => None,
            VARIANT_PRESENT => {
                let persistent = match reader.u8()? {
                    0 => None,
                    1 => Some(PersistentId(reader.u128()?)),
                    flag => return Err(SceneSegmentError::InvalidBoolean(flag)),
                };
                let tier = reader.u8()?;
                let overrides = read_delta(&mut reader)?;
                Some(InstanceVariant::new(persistent, tier, overrides)?)
            }
            flag => return Err(SceneSegmentError::InvalidVariantFlag(flag)),
        };
        let binding_count = reader.count()?;
        bindings_total = bindings_total.saturating_add(u64::from(binding_count));
        budget.check_counts(
            u64::from(sector_count),
            u64::from(tree_count),
            bindings_total,
        )?;
        let mut bindings = Vec::new();
        for _ in 0..binding_count {
            let entity = reader.u64()?;
            let local = LocalInstanceId(reader.u64()?);
            bindings.push(EntityBinding::new(entity, local));
        }
        trees.push(SceneTreeSnapshot::new(
            SceneTreeKey::new(template, id),
            generation,
            root,
            instances,
            variant,
            bindings,
        )?);
    }
    reader.finish()?;
    Ok((
        SceneResidencySnapshot::new(sequence, sectors, trees)?,
        version,
    ))
}

/// Builds the rejection for a scene version that does not match its layout.
///
/// The marker selects the layout, so only that layout's own version is
/// meaningful; a lower version is too old and a higher one comes from a newer
/// build.
fn unsupported_scene_version(layout: FormatVersion, found: FormatVersion) -> SceneSegmentError {
    let reason = if found > layout {
        VersionRejection::FromNewer
    } else {
        VersionRejection::TooOld
    };
    SceneSegmentError::UnsupportedVersion(UnsupportedVersion::new(
        FormatTag::Scene,
        found,
        VersionRange::new(layout, layout),
        reason,
    ))
}

/// Splits a generation file into its snapshot frame and optional scene segment.
///
/// This is the reading path every checkpoint recovery uses. A file that holds
/// only the snapshot frame is a legacy generation and returns `scene == None`;
/// a file with trailing bytes must carry one valid `PWS1` frame covering the
/// same sequence, otherwise the generation is rejected.
///
/// # Errors
///
/// Returns [`SceneSegmentError::Codec`] when the leading snapshot frame is
/// damaged and the scene-segment variants when the trailing frame is damaged
/// or belongs to a different sequence.
pub fn decode_checkpoint_bundle(
    bytes: &[u8],
    budget: SceneSegmentBudget,
) -> Result<CheckpointBundle, SceneSegmentError> {
    let (snapshot, snapshot_version, consumed) = crate::codec::decode_snapshot_prefix(bytes)?;
    let rest = &bytes[consumed..];
    if rest.is_empty() {
        return Ok(CheckpointBundle {
            snapshot,
            snapshot_version,
            scene: None,
            scene_version: None,
        });
    }
    let (scene, scene_version) = decode_scene_frame_versioned(rest, budget)?;
    if scene.sequence() != snapshot.sequence() {
        return Err(SceneSegmentError::SequenceMismatch {
            scene: scene.sequence(),
            checkpoint: snapshot.sequence(),
        });
    }
    Ok(CheckpointBundle {
        snapshot,
        snapshot_version,
        scene: Some(scene),
        scene_version: Some(scene_version),
    })
}

/// Wraps an encoded payload in the current `PWS2` frame.
fn build_frame(payload: Vec<u8>) -> Result<Vec<u8>, SceneSegmentError> {
    let length = u32::try_from(payload.len()).map_err(|_| SceneSegmentError::LengthOverflow)?;
    let mut bytes = Vec::with_capacity(SCENE_HEADER_LEN + payload.len() + 4);
    bytes.extend_from_slice(&SCENE_MAGIC);
    let raw = FormatTag::Scene.current().raw();
    bytes.push((raw & 0xff) as u8);
    bytes.push((raw >> 8) as u8);
    put_u32(&mut bytes, length);
    bytes.extend_from_slice(&payload);
    put_u32(&mut bytes, checksum32(&payload));
    Ok(bytes)
}
