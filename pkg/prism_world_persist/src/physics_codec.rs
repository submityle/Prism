//! Physics-segment frame codec.
//!
//! A physics segment is one standalone frame in the same shape the snapshot and
//! scene frames use:
//!
//! ```text
//! PWH1 | format_version:u16le | payload_len:u32le | payload | crc32:u32le
//! ```
//!
//! `v1` is the first physics layout that has ever been written, so the marker
//! and the version field are both explicit and a reader never has to infer the
//! layout from the header length. The payload is a fixed-width record per body,
//! in strictly ascending [`BodyKey`] order:
//!
//! ```text
//! sequence:u64 | tick:u64 | body_count:u32
//! body_count × { entity:u64 | position:3×f32 | orientation:4×f32 |
//!                linear_velocity:3×f32 | angular_velocity:3×f32 |
//!                sleeping:u8 | quiet_ticks:u32 }
//! ```
//!
//! Poses are stored as raw IEEE-754 bit patterns, so the restored value is the
//! stored value: the record is a snapshot of the runtime, not a re-quantized
//! copy. Encoding is a pure function of the snapshot, which is what makes two
//! encodes of the same state byte-identical.
//!
//! # Where the segment sits in a generation
//!
//! A generation file is `snapshot frame | scene frame? | physics frame? |
//! prefab frame?`. The snapshot frame is self-delimiting and every tail frame
//! states its own length, so [`decode_archive`] can split the file into its
//! frames and hand each one to its own decoder. Each tail frame is optional: a
//! generation without a physics frame is a valid pre-physics checkpoint that
//! reads as "no physics runtime", and a generation without a prefab frame is a
//! valid pre-override checkpoint that reads as "no authored override".

use alloc::vec::Vec;

use crate::codec::{decode_snapshot_prefix, put_count, put_u32, put_u64, Reader};
use crate::format::{FormatTag, FormatVersion};
use crate::hash::checksum32;
use crate::physics::{
    unsupported_physics_version, BodyKey, BodyMotion, BodySleep, PhysicsBody,
    PhysicsResidencySnapshot, PhysicsSegmentBudget, PhysicsSegmentError, PHYSICS_WORK_PER_BODY,
};
use crate::prefab::{PrefabOverrideSet, PrefabSegmentBudget, PrefabSegmentError};
use crate::prefab_codec::{decode_prefab_frame_versioned, prefab_frame_len, PREFAB_MAGIC};
use crate::scene::SceneSegmentBudget;
use crate::scene::SceneSegmentError;
use crate::scene_codec::{decode_scene_frame_versioned, scene_frame_len};
use crate::Snapshot;

/// Four-byte marker that starts a physics segment frame.
const PHYSICS_MAGIC: [u8; 4] = *b"PWH1";

/// Bytes before the payload: marker, `u16` version, `u32` payload length.
const PHYSICS_HEADER_LEN: usize = 4 + 2 + 4;

/// Bytes of the `u16` version field.
const PHYSICS_VERSION_LEN: usize = 2;

/// Bytes of the trailing CRC-32.
const PHYSICS_TRAILER_LEN: usize = 4;

/// Sleep-flag byte of an awake body.
const SLEEP_AWAKE: u8 = 0;

/// Sleep-flag byte of a sleeping body.
const SLEEP_SLEEPING: u8 = 1;

/// Bytes one body occupies in the payload.
const BODY_PAYLOAD_LEN: usize = 8 + 12 + 16 + 12 + 12 + 1 + 4;

/// The frames of one checkpoint generation, as found on disk.
///
/// The struct is the decoded counterpart of one generation file and is the only
/// supported way to read a generation that may carry all three frames.
#[derive(Clone, Debug, PartialEq)]
pub struct ArchiveBundle {
    snapshot: Snapshot,
    snapshot_version: FormatVersion,
    scene: Option<crate::scene::SceneResidencySnapshot>,
    scene_version: Option<FormatVersion>,
    physics: Option<PhysicsResidencySnapshot>,
    physics_version: Option<FormatVersion>,
    prefab: Option<PrefabOverrideSet>,
    prefab_version: Option<FormatVersion>,
}

impl ArchiveBundle {
    /// Returns the materialized snapshot frame.
    pub const fn snapshot(&self) -> &Snapshot {
        &self.snapshot
    }

    /// Returns the snapshot frame version.
    pub const fn snapshot_version(&self) -> FormatVersion {
        self.snapshot_version
    }

    /// Returns the scene segment, when present.
    pub const fn scene(&self) -> Option<&crate::scene::SceneResidencySnapshot> {
        self.scene.as_ref()
    }

    /// Returns the scene segment version, when present.
    pub const fn scene_version(&self) -> Option<FormatVersion> {
        self.scene_version
    }

    /// Returns the physics segment, when present.
    pub const fn physics(&self) -> Option<&PhysicsResidencySnapshot> {
        self.physics.as_ref()
    }

    /// Returns the physics segment version, when present.
    pub const fn physics_version(&self) -> Option<FormatVersion> {
        self.physics_version
    }

    /// Returns the prefab-override segment, when present.
    pub const fn prefab(&self) -> Option<&PrefabOverrideSet> {
        self.prefab.as_ref()
    }

    /// Returns the prefab-override segment version, when present.
    pub const fn prefab_version(&self) -> Option<FormatVersion> {
        self.prefab_version
    }

    /// Consumes the bundle and returns the snapshot plus the scene segment.
    pub fn into_parts(self) -> (Snapshot, Option<crate::scene::SceneResidencySnapshot>) {
        (self.snapshot, self.scene)
    }

    /// Consumes the bundle and returns all three frames.
    pub fn into_all(
        self,
    ) -> (
        Snapshot,
        Option<crate::scene::SceneResidencySnapshot>,
        Option<PhysicsResidencySnapshot>,
    ) {
        (self.snapshot, self.scene, self.physics)
    }

    /// Consumes the bundle and returns all four frames.
    ///
    /// [`Self::into_all`] stays the three-frame accessor so the pre-override
    /// call sites keep compiling and keep meaning what they meant; this method
    /// is the one that also yields the override segment.
    pub fn into_complete(
        self,
    ) -> (
        Snapshot,
        Option<crate::scene::SceneResidencySnapshot>,
        Option<PhysicsResidencySnapshot>,
        Option<PrefabOverrideSet>,
    ) {
        (self.snapshot, self.scene, self.physics, self.prefab)
    }
}

/// Encodes one physics segment frame.
///
/// The body count and the validation work are checked before a byte is built,
/// and the finished frame length is checked before it is returned, so a segment
/// that would exceed any budget dimension never leaves this function.
///
/// # Errors
///
/// Returns [`PhysicsSegmentError::BudgetExceeded`] for the first exceeded
/// dimension and [`PhysicsSegmentError::LengthOverflow`] when the payload or the
/// frame length does not fit its encoded width.
pub fn encode_physics_frame(
    snapshot: &PhysicsResidencySnapshot,
    budget: PhysicsSegmentBudget,
) -> Result<Vec<u8>, PhysicsSegmentError> {
    budget.check_snapshot(snapshot)?;
    let mut payload =
        Vec::with_capacity(BODY_PAYLOAD_LEN.saturating_mul(snapshot.bodies().len()) + 20);
    put_u64(&mut payload, snapshot.sequence());
    put_u64(&mut payload, snapshot.tick());
    put_count(&mut payload, snapshot.bodies().len())?;
    for body in snapshot.bodies() {
        put_u64(&mut payload, body.entity());
        write_vec3(&mut payload, body.motion().position());
        write_vec4(&mut payload, body.motion().orientation());
        write_vec3(&mut payload, body.motion().linear_velocity());
        write_vec3(&mut payload, body.motion().angular_velocity());
        payload.push(if body.sleep().sleeping() {
            SLEEP_SLEEPING
        } else {
            SLEEP_AWAKE
        });
        put_u32(&mut payload, body.sleep().quiet_ticks());
    }
    let total = PHYSICS_HEADER_LEN
        .checked_add(payload.len())
        .and_then(|partial| partial.checked_add(PHYSICS_TRAILER_LEN))
        .ok_or(PhysicsSegmentError::LengthOverflow)?;
    budget.check_frame_bytes(total as u64)?;
    build_frame(&payload)
}

/// Wraps a payload in a versioned physics frame.
fn build_frame(payload: &[u8]) -> Result<Vec<u8>, PhysicsSegmentError> {
    let length = u32::try_from(payload.len()).map_err(|_| PhysicsSegmentError::LengthOverflow)?;
    let version = FormatTag::Physics.current().raw();
    let mut bytes = Vec::with_capacity(PHYSICS_HEADER_LEN + payload.len() + PHYSICS_TRAILER_LEN);
    bytes.extend_from_slice(&PHYSICS_MAGIC);
    bytes.extend_from_slice(&version.to_le_bytes());
    put_u32(&mut bytes, length);
    bytes.extend_from_slice(payload);
    put_u32(&mut bytes, checksum32(payload));
    Ok(bytes)
}

/// Decodes one physics frame and reports the version it was written with.
///
/// # Errors
///
/// Returns [`PhysicsSegmentError::UnsupportedVersion`] when the frame declares a
/// version this build cannot read, the same validation and budget variants as
/// [`PhysicsResidencySnapshot::new`], and the framing variants for a truncated,
/// oversized, mis-checksummed, or trailing-byte frame.
pub fn decode_physics_frame_versioned(
    bytes: &[u8],
    budget: PhysicsSegmentBudget,
) -> Result<(PhysicsResidencySnapshot, FormatVersion), PhysicsSegmentError> {
    budget.check_frame_bytes(bytes.len() as u64)?;
    let mut reader = Reader::new(bytes);
    let magic = reader.take(4)?;
    if magic != PHYSICS_MAGIC {
        return Err(PhysicsSegmentError::InvalidMagic);
    }
    let low = u16::from(reader.u8()?);
    let high = u16::from(reader.u8()?);
    let found = FormatVersion::new(low | (high << 8));
    let layout = FormatTag::Physics.current();
    if found != layout {
        return Err(unsupported_physics_version(layout, found));
    }
    let declared = u64::from(reader.u32()?);
    if declared > budget.max_bytes() {
        return Err(PhysicsSegmentError::PayloadTooLarge {
            bytes: declared,
            max: budget.max_bytes(),
        });
    }
    let length = usize::try_from(declared).map_err(|_| PhysicsSegmentError::LengthOverflow)?;
    let payload = reader.take(length)?;
    let expected = reader.u32()?;
    reader.finish()?;
    let actual = checksum32(payload);
    if actual != expected {
        return Err(PhysicsSegmentError::ChecksumMismatch { expected, actual });
    }

    let mut reader = Reader::new(payload);
    let sequence = reader.u64()?;
    let tick = reader.u64()?;
    let count = reader.count()?;
    budget.check_counts(count)?;
    budget.check_work(u64::from(count).saturating_mul(PHYSICS_WORK_PER_BODY))?;
    let mut bodies = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let entity = reader.u64()?;
        let motion = BodyMotion::new(
            read_vec3(&mut reader)?,
            read_vec4(&mut reader)?,
            read_vec3(&mut reader)?,
            read_vec3(&mut reader)?,
        );
        let sleeping = match reader.u8()? {
            SLEEP_AWAKE => false,
            SLEEP_SLEEPING => true,
            other => return Err(PhysicsSegmentError::InvalidBoolean(other)),
        };
        let quiet_ticks = reader.u32()?;
        bodies.push(PhysicsBody::new(
            BodyKey::new(entity),
            motion,
            BodySleep::new(sleeping, quiet_ticks),
        )?);
    }
    reader.finish()?;
    let snapshot = PhysicsResidencySnapshot::new(sequence, tick, bodies)?;
    Ok((snapshot, layout))
}

/// Decodes one physics frame without reporting its version.
///
/// # Errors
///
/// See [`decode_physics_frame_versioned`].
pub fn decode_physics_frame(
    bytes: &[u8],
    budget: PhysicsSegmentBudget,
) -> Result<PhysicsResidencySnapshot, PhysicsSegmentError> {
    decode_physics_frame_versioned(bytes, budget).map(|(snapshot, _version)| snapshot)
}

/// Returns the byte length of the physics frame at the front of `bytes`.
///
/// Only the header is interpreted; the payload, its checksum, and its budget are
/// still enforced by [`decode_physics_frame_versioned`].
///
/// # Errors
///
/// Returns [`PhysicsSegmentError::InvalidMagic`] when `bytes` does not start with
/// the physics marker, [`PhysicsSegmentError::UnexpectedEof`] when the declared
/// frame is not fully present, and [`PhysicsSegmentError::LengthOverflow`] when
/// the declared length cannot be addressed.
pub fn physics_frame_len(bytes: &[u8]) -> Result<usize, PhysicsSegmentError> {
    let mut reader = Reader::new(bytes);
    let magic = reader.take(4)?;
    if magic != PHYSICS_MAGIC {
        return Err(PhysicsSegmentError::InvalidMagic);
    }
    reader.take(PHYSICS_VERSION_LEN)?;
    let declared = u64::from(reader.u32()?);
    let length = usize::try_from(declared).map_err(|_| PhysicsSegmentError::LengthOverflow)?;
    let total = reader
        .position()
        .checked_add(length)
        .and_then(|partial| partial.checked_add(PHYSICS_TRAILER_LEN))
        .ok_or(PhysicsSegmentError::LengthOverflow)?;
    if total > bytes.len() {
        return Err(PhysicsSegmentError::UnexpectedEof);
    }
    Ok(total)
}

/// The frame ranges of one generation file.
pub(crate) struct TailFrames<'a> {
    pub(crate) scene: Option<&'a [u8]>,
    pub(crate) physics: Option<&'a [u8]>,
    pub(crate) prefab: Option<&'a [u8]>,
}

/// Splits the bytes after the snapshot frame into an optional scene frame, an
/// optional physics frame, and an optional prefab-override frame.
///
/// The frames are detected in generation order — scene, then physics, then
/// prefab — because each one follows the previous. A physics frame is accepted
/// on its own, so a world that saves its bodies without a scene residency
/// snapshot is still readable, and an override frame is accepted without a
/// physics frame, since instance identity is proven against the scene and not
/// against the body runtime. Bytes that no frame claims are
/// [`PhysicsSegmentError::TrailingBytes`]: a generation is a closed sequence, so
/// an unclaimed tail means the file is damaged rather than extended.
pub(crate) fn split_tail_frames(rest: &[u8]) -> Result<TailFrames<'_>, PhysicsSegmentError> {
    if rest.is_empty() {
        return Ok(TailFrames {
            scene: None,
            physics: None,
            prefab: None,
        });
    }
    let scene = match scene_frame_len(rest) {
        Ok(length) => Some(&rest[..length]),
        Err(SceneSegmentError::InvalidMagic) => None,
        Err(error) => return Err(PhysicsSegmentError::Scene(error)),
    };
    let after_scene = match scene {
        Some(frame) => &rest[frame.len()..],
        None => rest,
    };
    if after_scene.is_empty() {
        return Ok(TailFrames {
            scene,
            physics: None,
            prefab: None,
        });
    }
    let (physics, after_physics) = match physics_frame_len(after_scene) {
        Ok(length) => (Some(&after_scene[..length]), &after_scene[length..]),
        Err(PhysicsSegmentError::InvalidMagic) if after_scene.starts_with(&PREFAB_MAGIC) => {
            (None, after_scene)
        }
        Err(error) => return Err(error),
    };
    if after_physics.is_empty() {
        return Ok(TailFrames {
            scene,
            physics,
            prefab: None,
        });
    }
    let prefab_len = prefab_frame_len(after_physics)?;
    if prefab_len != after_physics.len() {
        return Err(PhysicsSegmentError::TrailingBytes);
    }
    Ok(TailFrames {
        scene,
        physics,
        prefab: Some(after_physics),
    })
}

/// Decodes one complete generation: snapshot frame, optional scene frame,
/// optional physics frame, and optional prefab-override frame.
///
/// The frames must agree on their sequence, and a generation that carries a
/// scene segment plus a physics or override segment is cross-checked against the
/// scene's entity mapping before it is returned, so a segment whose bodies or
/// instances the scene does not bind is refused instead of restored onto the
/// wrong entities. The override segment is decoded with
/// [`PrefabSegmentBudget::DEFAULT`]; use [`decode_archive_complete`] to supply an
/// explicit budget.
///
/// # Errors
///
/// Returns the snapshot codec error, the scene-segment error, or the
/// physics-segment error of the first frame that fails, and
/// [`PhysicsSegmentError::SequenceMismatch`] when a segment covers a different
/// sequence than the snapshot frame.
pub fn decode_archive(
    bytes: &[u8],
    scene_budget: SceneSegmentBudget,
    physics_budget: PhysicsSegmentBudget,
) -> Result<ArchiveBundle, PhysicsSegmentError> {
    decode_archive_complete(
        bytes,
        scene_budget,
        physics_budget,
        PrefabSegmentBudget::DEFAULT,
    )
}

/// Decodes one complete generation, applying an explicit override budget.
///
/// This is [`decode_archive`] with the fourth budget spelled out, for callers
/// that hold a configured [`PrefabSegmentBudget`] instead of accepting the
/// default.
///
/// # Errors
///
/// See [`decode_archive`], plus
/// [`PhysicsSegmentError::Prefab`] for an override frame that fails its own
/// validation, and [`PrefabSegmentError::SceneRequired`] when the generation
/// carries overrides without the scene mapping they must be proven against.
pub fn decode_archive_complete(
    bytes: &[u8],
    scene_budget: SceneSegmentBudget,
    physics_budget: PhysicsSegmentBudget,
    prefab_budget: PrefabSegmentBudget,
) -> Result<ArchiveBundle, PhysicsSegmentError> {
    let (snapshot, snapshot_version, consumed) = decode_snapshot_prefix(bytes)?;
    let frames = split_tail_frames(&bytes[consumed..])?;
    let (scene, scene_version) = match frames.scene {
        Some(frame) => {
            let (scene, version) = decode_scene_frame_versioned(frame, scene_budget)?;
            if scene.sequence() != snapshot.sequence() {
                return Err(SceneSegmentError::SequenceMismatch {
                    scene: scene.sequence(),
                    checkpoint: snapshot.sequence(),
                }
                .into());
            }
            (Some(scene), Some(version))
        }
        None => (None, None),
    };
    let (physics, physics_version) = match frames.physics {
        Some(frame) => {
            let (physics, version) = decode_physics_frame_versioned(frame, physics_budget)?;
            if physics.sequence() != snapshot.sequence() {
                return Err(PhysicsSegmentError::SequenceMismatch {
                    physics: physics.sequence(),
                    checkpoint: snapshot.sequence(),
                });
            }
            if let Some(scene) = scene.as_ref() {
                physics.validate_against_scene(scene)?;
            } else {
                // Body identity is proven against the scene's entity mapping, so a
                // segment with no mapping beside it is refused rather than restored
                // onto entities nobody can confirm.
                return Err(PhysicsSegmentError::SceneRequired);
            }
            (Some(physics), Some(version))
        }
        None => (None, None),
    };
    let (prefab, prefab_version) = match frames.prefab {
        Some(frame) => {
            let (prefab, version) = decode_prefab_frame_versioned(frame, prefab_budget)
                .map_err(PhysicsSegmentError::Prefab)?;
            // Instance identity is proven against the scene's entity mapping, so
            // overrides with no mapping beside them are refused rather than
            // restored onto instances nobody can confirm.
            let Some(scene) = scene.as_ref() else {
                return Err(PhysicsSegmentError::Prefab(
                    PrefabSegmentError::SceneRequired,
                ));
            };
            prefab
                .validate_against_scene(scene)
                .map_err(PhysicsSegmentError::Prefab)?;
            (Some(prefab), Some(version))
        }
        None => (None, None),
    };
    Ok(ArchiveBundle {
        snapshot,
        snapshot_version,
        scene,
        scene_version,
        physics,
        physics_version,
        prefab,
        prefab_version,
    })
}

/// Appends one little-endian `f32` bit pattern.
fn put_f32(output: &mut Vec<u8>, value: f32) {
    put_u32(output, value.to_bits());
}

/// Appends three little-endian `f32` bit patterns.
fn write_vec3(output: &mut Vec<u8>, values: [f32; 3]) {
    for value in values {
        put_f32(output, value);
    }
}

/// Appends four little-endian `f32` bit patterns.
fn write_vec4(output: &mut Vec<u8>, values: [f32; 4]) {
    for value in values {
        put_f32(output, value);
    }
}

/// Reads one `f32` from its little-endian bit pattern.
fn read_f32(reader: &mut Reader<'_>) -> Result<f32, PhysicsSegmentError> {
    Ok(f32::from_bits(reader.u32()?))
}

/// Reads three `f32` values.
fn read_vec3(reader: &mut Reader<'_>) -> Result<[f32; 3], PhysicsSegmentError> {
    Ok([read_f32(reader)?, read_f32(reader)?, read_f32(reader)?])
}

/// Reads four `f32` values.
fn read_vec4(reader: &mut Reader<'_>) -> Result<[f32; 4], PhysicsSegmentError> {
    Ok([
        read_f32(reader)?,
        read_f32(reader)?,
        read_f32(reader)?,
        read_f32(reader)?,
    ])
}
