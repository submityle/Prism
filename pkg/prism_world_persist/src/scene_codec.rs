//! `PWS1` scene-segment frame codec.
//!
//! A scene segment is one standalone frame in the same shape the snapshot
//! frames use:
//!
//! `PWS1 | version:u8 | payload_len:u32le | payload | crc32:u32le`
//!
//! The segment is appended to the snapshot frame inside a single generation
//! file, so an older generation that has no segment still decodes: the
//! snapshot frame is self-delimiting and the loader treats "no trailing
//! bytes" as "no scene segment". A generation that has a segment is checked
//! against the snapshot frame's sequence before it is accepted, which keeps
//! one sequence covering both halves of the checkpoint.

use alloc::vec::Vec;

use crate::codec::{put_count, put_u128, put_u32, put_u64, read_delta, write_delta, Reader};
use crate::hash::checksum32;
use crate::scene::{
    EntityBinding, InstanceVariant, LocalInstanceId, SceneResidencySnapshot, SceneSegmentBudget,
    SceneSegmentError, SceneTreeKey, SceneTreeSnapshot, SectorKey, SectorResidency, TemplateId,
};
use crate::{PersistentId, Snapshot};

/// Four-byte marker that starts a scene segment.
const SCENE_MAGIC: [u8; 4] = *b"PWS1";

/// Only version understood by this codec.
const SCENE_VERSION: u8 = 1;

/// Bytes of a scene frame before its payload: magic, version, and length.
const SCENE_HEADER_LEN: usize = 4 + 1 + 4;

/// Tag stored for "the tree has no persisted variant".
const VARIANT_NONE: u8 = 0;

/// Tag stored for "the tree has a persisted variant".
const VARIANT_PRESENT: u8 = 1;

/// A decoded generation file: the snapshot frame and its optional scene segment.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointBundle {
    snapshot: Snapshot,
    scene: Option<SceneResidencySnapshot>,
}

impl CheckpointBundle {
    /// Returns the materialized world state of the generation.
    pub const fn snapshot(&self) -> &Snapshot {
        &self.snapshot
    }

    /// Returns the scene segment, or `None` for a pre-scene generation.
    pub const fn scene(&self) -> Option<&SceneResidencySnapshot> {
        self.scene.as_ref()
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
/// damage, budget violation, or invalid entry.
pub fn decode_scene_frame(
    bytes: &[u8],
    budget: SceneSegmentBudget,
) -> Result<SceneResidencySnapshot, SceneSegmentError> {
    budget.check_frame_bytes(bytes.len() as u64)?;
    let mut reader = Reader::new(bytes);
    if reader.take(4)? != SCENE_MAGIC {
        return Err(SceneSegmentError::InvalidMagic);
    }
    let version = reader.u8()?;
    if version != SCENE_VERSION {
        return Err(SceneSegmentError::UnsupportedVersion(version));
    }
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
    SceneResidencySnapshot::new(sequence, sectors, trees)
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
    let (snapshot, consumed) = crate::codec::decode_snapshot_prefix(bytes)?;
    let rest = &bytes[consumed..];
    if rest.is_empty() {
        return Ok(CheckpointBundle {
            snapshot,
            scene: None,
        });
    }
    let scene = decode_scene_frame(rest, budget)?;
    if scene.sequence() != snapshot.sequence() {
        return Err(SceneSegmentError::SequenceMismatch {
            scene: scene.sequence(),
            checkpoint: snapshot.sequence(),
        });
    }
    Ok(CheckpointBundle {
        snapshot,
        scene: Some(scene),
    })
}

/// Wraps an encoded payload in the `PWS1` frame.
fn build_frame(payload: Vec<u8>) -> Result<Vec<u8>, SceneSegmentError> {
    let length = u32::try_from(payload.len()).map_err(|_| SceneSegmentError::LengthOverflow)?;
    let mut bytes = Vec::with_capacity(SCENE_HEADER_LEN + payload.len() + 4);
    bytes.extend_from_slice(&SCENE_MAGIC);
    bytes.push(SCENE_VERSION);
    put_u32(&mut bytes, length);
    bytes.extend_from_slice(&payload);
    put_u32(&mut bytes, checksum32(&payload));
    Ok(bytes)
}
