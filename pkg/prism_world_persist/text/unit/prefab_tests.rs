//! Executable evidence for the prefab-override checkpoint segment.
//!
//! Every test here drives the real codec and, where the property needs a
//! checkpoint, the real store against the real filesystem: the generation files
//! and the manifest are files these tests write and re-read, never in-memory
//! stand-ins.
//!
//! The segment exists for three properties, and each is proven end to end.
//! Byte-identical round trips prove the authored override survives a restart
//! unchanged. Exhaustive truncation and bit-flip sweeps prove damage is either
//! refused or repaired by falling back to the previous complete generation — never
//! decoded into different content. Identity checks prove an override can only be
//! restored onto the instance the scene mapping says hosts it, so an archive
//! cannot silently repaint the wrong entity.

use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::checkpoint::ManifestFields;
use crate::checkpoint::{encode_manifest, manifest_path, write_atomic};
use crate::prefab_codec::{decode_prefab_frame, decode_prefab_frame_versioned, PREFAB_MAGIC};
use crate::{
    checksum32, decode_archive, encode_prefab_frame, encode_scene_frame, encode_snapshot,
    CheckpointError, CheckpointFallback, CheckpointStore, EntityBinding, FieldId, FormatTag,
    FormatVersion, LocalInstanceId, OverrideDelta, OverrideValue, PersistentId, PrefabBudgetKind,
    PrefabFieldPath, PrefabOverrideEntry, PrefabOverrideSet, PrefabPropertyOverride,
    PrefabSegmentBudget, PrefabSegmentError, PrefabStructuralOp, PrefabValue,
    SceneResidencySnapshot, SceneTreeKey, SceneTreeSnapshot, SectorKey, SectorResidency, Snapshot,
    TemplateId, WorldState, RESERVED_LOCAL_BASE,
};

/// Result of one test body.
type TestResult = Result<(), Box<dyn std::error::Error>>;

const TEMPLATE_A: TemplateId = TemplateId(0xA100_0000_0000_0000_0000_0000_0000_0001);
const SECTOR_A: SectorKey = SectorKey::new(0, 0, 0, 0);
/// Component type id of the "motion" struct the fixtures override.
const COMPONENT_MOTION: u64 = 0xAA01;
/// Component type id of the "render" struct the fixtures override.
const COMPONENT_RENDER: u64 = 0xAA02;
/// Component type id added by the structural fixture.
const COMPONENT_ADDED: u64 = 0xBB02;

static SCRATCH_COUNTER: AtomicU64 = AtomicU64::new(0);

fn fail(message: impl Into<String>) -> Box<dyn std::error::Error> {
    Box::new(io::Error::other(message.into()))
}

fn check(condition: bool, message: &str) -> Result<(), Box<dyn std::error::Error>> {
    if condition {
        Ok(())
    } else {
        Err(fail(message))
    }
}

/// Converts a scene-segment error into a boxed test error.
fn scene_error(error: crate::SceneSegmentError) -> io::Error {
    io::Error::other(error)
}

/// Converts a checkpoint error into a boxed test error.
fn checkpoint_error(error: CheckpointError) -> io::Error {
    io::Error::other(error)
}

/// Isolated directory that removes itself when the test ends.
struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new(label: &str) -> io::Result<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.as_nanos())
            .unwrap_or_default();
        let counter = SCRATCH_COUNTER.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(std::format!(
            "prism-prefab-{label}-{}-{nanos}-{counter}",
            std::process::id()
        ));
        fs::create_dir_all(&root)?;
        Ok(Self { root })
    }

    fn base(&self) -> PathBuf {
        self.root.join("world.ckpt")
    }

    /// Base path whose parent directory does not exist yet, so a rejected save
    /// that creates the directory is observable.
    fn nested_base(&self) -> PathBuf {
        self.root.join("nested").join("world.ckpt")
    }

    fn nested_parent(&self) -> PathBuf {
        self.root.join("nested")
    }

    fn generation_path(&self, generation: u64) -> PathBuf {
        self.root.join(std::format!("world.ckpt.g{generation}"))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// Builds the packed `slot | generation << 32` handle the scene fixtures use.
fn entity_bits(index: u32, generation: u32) -> u64 {
    (u64::from(generation) << 32) | u64::from(index)
}

/// Parses a canonical dotted path.
fn path(text: &str) -> PrefabFieldPath {
    match PrefabFieldPath::parse(text) {
        Some(path) => path,
        // The fixtures never pass a non-canonical path, so a parse failure here
        // is a broken fixture rather than test input.
        None => PrefabFieldPath::new(),
    }
}

/// Builds the one-tree, three-binding scene every identity test checks against.
///
/// The mapping is the authority on which entity hosts which instance, so the
/// fixtures keep it deliberately small and explicit: entity 0 of generation 9 is
/// local 10, entity 1 is local 11, entity 2 is local 12.
fn scene(sequence: u64) -> io::Result<SceneResidencySnapshot> {
    let tree = SceneTreeSnapshot::new(
        SceneTreeKey::new(TEMPLATE_A, 1),
        2,
        Some(entity_bits(9, 9)),
        3,
        None,
        vec![
            EntityBinding::new(entity_bits(0, 9), LocalInstanceId(10)),
            EntityBinding::new(entity_bits(1, 9), LocalInstanceId(11)),
            EntityBinding::new(entity_bits(2, 9), LocalInstanceId(12)),
        ],
    )
    .map_err(scene_error)?;
    SceneResidencySnapshot::new(
        sequence,
        vec![SectorResidency::new(SECTOR_A, 3)],
        vec![tree],
    )
    .map_err(scene_error)
}

/// Builds the two-instance set every round-trip test encodes.
///
/// The first instance carries three field overrides across two components, so
/// the property window ordering and the component ids are exercised. The second
/// carries one field override plus a structural add, so the op tags and the
/// reserved-id density rule are exercised.
fn sample_set(sequence: u64) -> Result<PrefabOverrideSet, PrefabSegmentError> {
    let first = PrefabOverrideEntry::new(
        entity_bits(0, 9),
        LocalInstanceId(10),
        vec![
            PrefabPropertyOverride::new(
                10,
                COMPONENT_RENDER,
                path("flags.visible"),
                PrefabValue::Bool(true),
            ),
            PrefabPropertyOverride::new(10, COMPONENT_MOTION, path("speed"), PrefabValue::F32(1.5)),
            PrefabPropertyOverride::new(
                10,
                COMPONENT_MOTION,
                path("tags.0"),
                PrefabValue::Str("hero".into()),
            ),
        ],
        Vec::new(),
    )?;
    let second = PrefabOverrideEntry::new(
        entity_bits(2, 9),
        LocalInstanceId(12),
        vec![PrefabPropertyOverride::new(
            12,
            COMPONENT_MOTION,
            path("count"),
            PrefabValue::U64(7),
        )],
        vec![
            PrefabStructuralOp::AddEntity {
                local: RESERVED_LOCAL_BASE,
                parent: 12,
                archetype: vec![0x1000_0000_0000_0001],
                data: vec![1, 2, 3],
            },
            PrefabStructuralOp::AddComponent {
                target: RESERVED_LOCAL_BASE,
                component: COMPONENT_ADDED,
                data: vec![9],
            },
        ],
    )?;
    PrefabOverrideSet::new(sequence, vec![second, first])
}

/// Builds one instance that carries every value kind the wire format can hold.
fn all_values_set(sequence: u64) -> Result<PrefabOverrideSet, PrefabSegmentError> {
    let entry = PrefabOverrideEntry::new(
        entity_bits(1, 9),
        LocalInstanceId(11),
        vec![
            PrefabPropertyOverride::new(11, COMPONENT_MOTION, path("a"), PrefabValue::Bool(false)),
            PrefabPropertyOverride::new(11, COMPONENT_MOTION, path("b"), PrefabValue::I64(-9)),
            PrefabPropertyOverride::new(
                11,
                COMPONENT_MOTION,
                path("c"),
                PrefabValue::U64(u64::MAX),
            ),
            PrefabPropertyOverride::new(
                11,
                COMPONENT_MOTION,
                path("d"),
                PrefabValue::F32(core::f32::consts::PI),
            ),
            PrefabPropertyOverride::new(
                11,
                COMPONENT_MOTION,
                path("e"),
                PrefabValue::F64(core::f64::consts::E),
            ),
            PrefabPropertyOverride::new(
                11,
                COMPONENT_MOTION,
                path("f"),
                PrefabValue::Str("名字".into()),
            ),
            PrefabPropertyOverride::new(
                11,
                COMPONENT_MOTION,
                path("g.1.h"),
                PrefabValue::Bytes(vec![0, 255, 128]),
            ),
        ],
        Vec::new(),
    )?;
    PrefabOverrideSet::new(sequence, vec![entry])
}

/// Encodes one set with the default budget.
fn frame_of(set: &PrefabOverrideSet) -> Result<Vec<u8>, PrefabSegmentError> {
    encode_prefab_frame(set, PrefabSegmentBudget::DEFAULT)
}

/// Returns whether `error` is the budget rejection for `kind`.
fn is_budget(error: &PrefabSegmentError, kind: PrefabBudgetKind) -> bool {
    matches!(error, PrefabSegmentError::BudgetExceeded { kind: found, .. } if *found == kind)
}

#[test]
fn empty_set_round_trips_through_a_minimal_frame() -> TestResult {
    let set = PrefabOverrideSet::empty(7);
    let frame = frame_of(&set)?;
    // 10-byte header, 12-byte payload (sequence + count), 4-byte trailer: an
    // empty set is the smallest legal frame, and it must be exactly that small.
    check(frame.len() == 26, "empty frame must be 26 bytes")?;
    check(
        frame[..4] == PREFAB_MAGIC,
        "frame must start with the magic",
    )?;
    check(
        frame[4] == 1 && frame[5] == 0,
        "frame must declare version 1 little-endian",
    )?;
    let decoded = decode_prefab_frame(&frame, PrefabSegmentBudget::DEFAULT)?;
    check(decoded == set, "empty set must round-trip equal")?;
    check(decoded.sequence() == 7, "sequence must survive")?;
    check(decoded.is_empty(), "decoded set must be empty")?;
    check(
        decoded.entry_count() == 0 && decoded.property_count() == 0,
        "counts must be zero",
    )?;
    Ok(())
}

#[test]
fn single_instance_round_trips_byte_for_byte() -> TestResult {
    let set = all_values_set(3)?;
    let first = frame_of(&set)?;
    let decoded = decode_prefab_frame(&first, PrefabSegmentBudget::DEFAULT)?;
    check(decoded == set, "decoded set must equal the encoded one")?;
    // Re-encoding the decoded value must reproduce the exact input bytes: the
    // decoder is not allowed to normalize anything the encoder could not have
    // written.
    let second = frame_of(&decoded)?;
    check(first == second, "re-encoding must be byte-identical")?;
    let count = decoded.entry_count();
    check(count == 1, "one instance must be recorded")?;
    check(
        decoded.property_count() == 7,
        "seven field overrides must be recorded",
    )?;
    check(
        decoded.structural_count() == 0,
        "no structural op must be recorded",
    )?;
    Ok(())
}

#[test]
fn multi_instance_round_trips_with_fields_and_structure() -> TestResult {
    let set = sample_set(11)?;
    let bytes = frame_of(&set)?;
    let decoded = decode_prefab_frame(&bytes, PrefabSegmentBudget::DEFAULT)?;
    check(decoded == set, "multi-instance set must round-trip equal")?;
    check(decoded.entry_count() == 2, "two instances must be recorded")?;
    check(
        decoded.property_count() == 4,
        "four field overrides must be recorded",
    )?;
    check(
        decoded.structural_count() == 2,
        "two structural ops must be recorded",
    )?;
    let entry = decoded.entry(entity_bits(2, 9));
    check(entry.is_some(), "the second instance must be addressable")?;
    if let Some(entry) = entry {
        check(
            entry.local() == LocalInstanceId(12),
            "the instance's local id must survive",
        )?;
        check(
            entry.structural().len() == 2,
            "both structural ops must survive",
        )?;
    }
    Ok(())
}

#[test]
fn encoding_is_deterministic_across_build_orders() -> TestResult {
    // The same content assembled in a different order must encode identically:
    // `new` sorts, so a caller's insertion order cannot leak into the bytes.
    let first = sample_set(11)?;
    let reordered = PrefabOverrideSet::new(
        11,
        vec![
            PrefabOverrideEntry::new(
                entity_bits(0, 9),
                LocalInstanceId(10),
                vec![
                    PrefabPropertyOverride::new(
                        10,
                        COMPONENT_MOTION,
                        path("tags.0"),
                        PrefabValue::Str("hero".into()),
                    ),
                    PrefabPropertyOverride::new(
                        10,
                        COMPONENT_MOTION,
                        path("speed"),
                        PrefabValue::F32(1.5),
                    ),
                    PrefabPropertyOverride::new(
                        10,
                        COMPONENT_RENDER,
                        path("flags.visible"),
                        PrefabValue::Bool(true),
                    ),
                ],
                Vec::new(),
            )?,
            PrefabOverrideEntry::new(
                entity_bits(2, 9),
                LocalInstanceId(12),
                vec![PrefabPropertyOverride::new(
                    12,
                    COMPONENT_MOTION,
                    path("count"),
                    PrefabValue::U64(7),
                )],
                vec![
                    PrefabStructuralOp::AddEntity {
                        local: RESERVED_LOCAL_BASE,
                        parent: 12,
                        archetype: vec![0x1000_0000_0000_0001],
                        data: vec![1, 2, 3],
                    },
                    PrefabStructuralOp::AddComponent {
                        target: RESERVED_LOCAL_BASE,
                        component: COMPONENT_ADDED,
                        data: vec![9],
                    },
                ],
            )?,
        ],
    )?;
    check(
        first == reordered,
        "content must be equal regardless of order",
    )?;
    check(
        frame_of(&first)? == frame_of(&reordered)?,
        "two passes over equal content must produce identical bytes",
    )?;
    check(
        frame_of(&first)? == frame_of(&first)?,
        "encoding the same value twice must be identical",
    )?;
    Ok(())
}

#[test]
fn unmapped_instance_is_refused() -> TestResult {
    let mapping = scene(4)?;
    // Entity 5 of generation 9 is not in the scene's mapping at all: the override
    // names an instance nobody hosts.
    let stray = PrefabOverrideEntry::new(
        entity_bits(5, 9),
        LocalInstanceId(10),
        vec![PrefabPropertyOverride::new(
            10,
            COMPONENT_MOTION,
            path("speed"),
            PrefabValue::F32(2.0),
        )],
        Vec::new(),
    )?;
    let set = PrefabOverrideSet::new(4, vec![stray])?;
    match set.validate_against_scene(&mapping) {
        Err(PrefabSegmentError::UnmappedInstance { entity }) => {
            check(
                entity == entity_bits(5, 9),
                "the rejection must name the entity",
            )?;
        }
        other => {
            return Err(fail(std::format!(
                "expected UnmappedInstance, got {other:?}"
            )))
        }
    }
    Ok(())
}

#[test]
fn instance_local_mismatch_is_refused() -> TestResult {
    let mapping = scene(4)?;
    // The entity is mapped, but to local 10 — not to the local the override was
    // authored against, so restoring it would repaint a different instance.
    let wrong_local = PrefabOverrideEntry::new(
        entity_bits(0, 9),
        LocalInstanceId(99),
        vec![PrefabPropertyOverride::new(
            99,
            COMPONENT_MOTION,
            path("speed"),
            PrefabValue::F32(2.0),
        )],
        Vec::new(),
    )?;
    let set = PrefabOverrideSet::new(4, vec![wrong_local])?;
    match set.validate_against_scene(&mapping) {
        Err(PrefabSegmentError::InstanceLocalMismatch {
            entity,
            stored,
            scene,
        }) => {
            check(
                entity == entity_bits(0, 9),
                "the rejection must name the entity",
            )?;
            check(stored == 99 && scene == 10, "both locals must be reported")?;
        }
        other => {
            return Err(fail(std::format!(
                "expected InstanceLocalMismatch, got {other:?}"
            )));
        }
    }
    Ok(())
}

#[test]
fn sequence_mismatch_is_refused() -> TestResult {
    let mapping = scene(4)?;
    let set = sample_set(5)?;
    match set.validate_against_scene(&mapping) {
        Err(PrefabSegmentError::SequenceMismatch { prefab, checkpoint }) => {
            check(
                prefab == 5 && checkpoint == 4,
                "both sequences must be reported",
            )?;
        }
        other => {
            return Err(fail(std::format!(
                "expected SequenceMismatch, got {other:?}"
            )));
        }
    }
    // `restore` splits the same disagreement by direction, so a caller resuming
    // past the segment and one resuming below it get distinct rejections.
    match set.restore(4) {
        Err(PrefabSegmentError::SequenceMismatch { .. }) => {}
        other => {
            return Err(fail(std::format!(
                "expected newer-set rejection, got {other:?}"
            )))
        }
    }
    match set.restore(6) {
        Err(PrefabSegmentError::StaleSequence { found, expected }) => {
            check(
                found == 5 && expected == 6,
                "both sequences must be reported",
            )?;
        }
        other => return Err(fail(std::format!("expected StaleSequence, got {other:?}"))),
    }
    check(set.restore(5).is_ok(), "the matching sequence must resume")?;
    Ok(())
}

#[test]
fn out_of_range_target_is_refused() -> TestResult {
    // Target 77 is neither the instance's base local (10) nor an entity the
    // entry adds, so it addresses an entity this instance does not own.
    match PrefabOverrideEntry::new(
        entity_bits(0, 9),
        LocalInstanceId(10),
        vec![PrefabPropertyOverride::new(
            77,
            COMPONENT_MOTION,
            path("speed"),
            PrefabValue::F32(1.0),
        )],
        Vec::new(),
    ) {
        Err(PrefabSegmentError::ForeignTarget { entity, target }) => {
            check(
                entity == entity_bits(0, 9),
                "the rejection must name the entity",
            )?;
            check(target == 77, "the rejection must name the target")?;
        }
        other => return Err(fail(std::format!("expected ForeignTarget, got {other:?}"))),
    }
    // An added entity must be dense from the reserved base: skipping the first
    // offset would leave an unaddressable gap in the instance.
    match PrefabOverrideEntry::new(
        entity_bits(0, 9),
        LocalInstanceId(10),
        Vec::new(),
        vec![PrefabStructuralOp::AddEntity {
            local: RESERVED_LOCAL_BASE + 1,
            parent: 10,
            archetype: vec![1],
            data: Vec::new(),
        }],
    ) {
        Err(PrefabSegmentError::ReservedNotDense { expected, found }) => {
            check(
                expected == RESERVED_LOCAL_BASE && found == RESERVED_LOCAL_BASE + 1,
                "both reserved ids must be reported",
            )?;
        }
        other => {
            return Err(fail(std::format!(
                "expected ReservedNotDense, got {other:?}"
            )))
        }
    }
    Ok(())
}

#[test]
fn budget_minus_one_is_refused_in_every_dimension() -> TestResult {
    let set = sample_set(11)?;
    let frame = frame_of(&set)?;
    let instances = set.entry_count();
    let work = set.work();
    let bytes = frame.len() as u64;

    // Instance count: one below the set's own count.
    let narrowed = PrefabSegmentBudget::new(
        instances - 1,
        PrefabSegmentBudget::DEFAULT.max_bytes(),
        PrefabSegmentBudget::DEFAULT.max_check_work(),
    );
    match encode_prefab_frame(&set, narrowed) {
        Err(error) if is_budget(&error, PrefabBudgetKind::Instances) => {}
        other => {
            return Err(fail(std::format!(
                "expected instance budget, got {other:?}"
            )))
        }
    }

    // Byte length: one below the frame the encoder produces.
    let narrow_bytes = PrefabSegmentBudget::new(
        PrefabSegmentBudget::DEFAULT.max_instances(),
        bytes - 1,
        PrefabSegmentBudget::DEFAULT.max_check_work(),
    );
    match encode_prefab_frame(&set, narrow_bytes) {
        Err(error) if is_budget(&error, PrefabBudgetKind::Bytes) => {}
        other => return Err(fail(std::format!("expected byte budget, got {other:?}"))),
    }

    // Validation work: one below the set's own work.
    let narrow_work = PrefabSegmentBudget::new(
        PrefabSegmentBudget::DEFAULT.max_instances(),
        PrefabSegmentBudget::DEFAULT.max_bytes(),
        work - 1,
    );
    match encode_prefab_frame(&set, narrow_work) {
        Err(error) if is_budget(&error, PrefabBudgetKind::CheckWork) => {}
        other => return Err(fail(std::format!("expected work budget, got {other:?}"))),
    }

    // The decoder enforces the same three dimensions on the way back, so a
    // segment written under a wide budget cannot be read under a narrower one.
    match decode_prefab_frame(&frame, narrowed) {
        Err(error) if is_budget(&error, PrefabBudgetKind::Instances) => {}
        other => {
            return Err(fail(std::format!(
                "expected decode instance budget, got {other:?}"
            )))
        }
    }
    match decode_prefab_frame(&frame, narrow_bytes) {
        Err(error) if is_budget(&error, PrefabBudgetKind::Bytes) => {}
        other => {
            return Err(fail(std::format!(
                "expected decode byte budget, got {other:?}"
            )))
        }
    }
    match decode_prefab_frame(&frame, narrow_work) {
        Err(error) if is_budget(&error, PrefabBudgetKind::CheckWork) => {}
        other => {
            return Err(fail(std::format!(
                "expected decode work budget, got {other:?}"
            )))
        }
    }

    // Exactly at the limit is accepted: the budgets reject one *above*, never
    // one equal, so a checkpoint written at the limit stays readable.
    let exact = PrefabSegmentBudget::new(instances, bytes, work);
    check(
        encode_prefab_frame(&set, exact).is_ok(),
        "a budget exactly at the limit must accept",
    )?;
    check(
        decode_prefab_frame(&frame, exact).is_ok(),
        "a frame exactly at the limit must decode",
    )?;
    Ok(())
}

#[test]
fn every_truncation_is_refused() -> TestResult {
    let set = sample_set(11)?;
    let frame = frame_of(&set)?;
    let mut refusals = 0usize;
    for length in 0..frame.len() {
        if decode_prefab_frame(&frame[..length], PrefabSegmentBudget::DEFAULT).is_err() {
            refusals += 1;
        }
    }
    check(
        refusals == frame.len(),
        "every proper prefix of the frame must be refused",
    )?;

    // Trailing bytes are refused too: a segment that ends early and is followed
    // by unreachable bytes is a length disagreement, not a longer frame.
    let mut padded = frame.clone();
    padded.extend_from_slice(&[0, 0, 0, 0]);
    match decode_prefab_frame(&padded, PrefabSegmentBudget::DEFAULT) {
        Err(PrefabSegmentError::TrailingBytes) => {}
        other => return Err(fail(std::format!("expected TrailingBytes, got {other:?}"))),
    }
    Ok(())
}

#[test]
fn every_single_bit_flip_is_refused() -> TestResult {
    let set = sample_set(11)?;
    let frame = frame_of(&set)?;
    let mut refusals = 0usize;
    let attempts = frame.len() * 8;
    for index in 0..frame.len() {
        for bit in 0..8 {
            let mut broken = frame.clone();
            broken[index] ^= 1u8 << bit;
            match decode_prefab_frame(&broken, PrefabSegmentBudget::DEFAULT) {
                // A flip that still decodes must reproduce the original content
                // exactly. "Decoded differently" is the one outcome the CRC and
                // the canonical checks exist to make impossible.
                Ok(decoded) => check(
                    decoded == set,
                    "a bit flip must never decode into different content",
                )?,
                Err(_) => refusals += 1,
            }
        }
    }
    check(
        refusals == attempts,
        "every single-bit corruption must be detected",
    )?;
    Ok(())
}

#[test]
fn a_newer_version_is_rejected_before_the_payload_is_read() -> TestResult {
    let set = sample_set(11)?;
    let frame = frame_of(&set)?;

    let mut newer = frame.clone();
    newer[4] = 2;
    newer[5] = 0;
    // Damage the payload as well: the version gate must run first, so the
    // rejection is still the version and not a checksum failure. Refusing on the
    // version is what stops a newer build's archive from being downgraded.
    newer[20] ^= 0xFF;
    match decode_prefab_frame_versioned(&newer, PrefabSegmentBudget::DEFAULT) {
        Err(PrefabSegmentError::UnsupportedVersion(unsupported)) => {
            check(
                unsupported.tag() == FormatTag::Prefab,
                "the rejection must name the segment family",
            )?;
            check(
                unsupported.found() == FormatVersion::new(2),
                "the rejection must report the declared version",
            )?;
        }
        other => {
            return Err(fail(std::format!(
                "expected UnsupportedVersion, got {other:?}"
            )))
        }
    }

    let mut older = frame.clone();
    older[4] = 0;
    older[5] = 0;
    match decode_prefab_frame_versioned(&older, PrefabSegmentBudget::DEFAULT) {
        Err(PrefabSegmentError::UnsupportedVersion(_)) => {}
        other => {
            return Err(fail(std::format!(
                "expected version 0 rejection, got {other:?}"
            )))
        }
    }

    let ok = decode_prefab_frame_versioned(&frame, PrefabSegmentBudget::DEFAULT)?;
    check(
        ok.1 == FormatTag::Prefab.current(),
        "a current frame must report the current version",
    )?;
    check(ok.0 == set, "the versioned decoder must return the set")?;
    Ok(())
}

#[test]
fn a_legacy_generation_without_overrides_still_loads() -> TestResult {
    let scratch = Scratch::new("legacy")?;
    let store = CheckpointStore::new(scratch.base());
    let mapping = scene(2)?;
    let snapshot = Snapshot::new(2, WorldState::new());
    store
        .save_with_scene(&snapshot, &mapping)
        .map_err(checkpoint_error)?;
    let loaded = store
        .load()
        .map_err(checkpoint_error)?
        .ok_or_else(|| fail("a committed generation must load"))?;
    check(
        loaded.prefab().is_none(),
        "an archive without an override segment must read as no overrides",
    )?;
    check(
        loaded.prefab_version().is_none(),
        "an absent segment must report no version",
    )?;
    check(
        loaded.scene().is_some(),
        "the legacy scene segment must still load",
    )?;
    // The same bytes must also decode through the frame splitter the loader uses,
    // which is the path a mixed archive with and without the segment shares.
    let bytes = fs::read(scratch.generation_path(1))?;
    let bundle = decode_archive(
        &bytes,
        crate::SceneSegmentBudget::DEFAULT,
        crate::PhysicsSegmentBudget::DEFAULT,
    )
    .map_err(|error| io::Error::other(std::format!("bundle: {error}")))?;
    check(
        bundle.prefab().is_none(),
        "the frame splitter must report no override segment",
    )?;
    Ok(())
}

#[test]
fn store_round_trips_overrides_through_a_restart() -> TestResult {
    let scratch = Scratch::new("roundtrip")?;
    let store = CheckpointStore::new(scratch.base());
    let mapping = scene(5)?;
    let set = sample_set(5)?;
    let snapshot = Snapshot::new(5, WorldState::new());
    store
        .save_complete_with_prefab(&snapshot, Some(&mapping), None, Some(&set))
        .map_err(checkpoint_error)?;

    // A fresh store object is the restart: nothing is carried in memory, so the
    // override set can only come back from the generation file.
    let reopened = CheckpointStore::new(scratch.base());
    let loaded = reopened
        .load()
        .map_err(checkpoint_error)?
        .ok_or_else(|| fail("a committed generation must load"))?;
    let decoded = loaded
        .prefab()
        .ok_or_else(|| fail("the override segment must be recovered"))?;
    check(
        decoded == &set,
        "the recovered set must equal the saved one",
    )?;
    check(
        loaded.prefab_version() == Some(FormatTag::Prefab.current()),
        "the recovered segment must report the current version",
    )?;
    check(
        loaded.scene().is_some(),
        "the scene segment must travel along",
    )?;

    // Re-encoding the recovered value must reproduce the file's own segment
    // bytes, which is the byte-level claim the segment exists for.
    let bytes = fs::read(scratch.generation_path(1))?;
    let offset = bytes
        .windows(PREFAB_MAGIC.len())
        .position(|window| window == PREFAB_MAGIC)
        .ok_or_else(|| fail("the generation must carry an override frame"))?;
    let segment = &bytes[offset..];
    check(
        segment == frame_of(&set)?.as_slice(),
        "the segment in the file must be the standalone encoding",
    )?;
    Ok(())
}

#[test]
fn an_override_segment_without_a_scene_is_refused_before_any_write() -> TestResult {
    let scratch = Scratch::new("scene-required")?;
    let store = CheckpointStore::new(scratch.nested_base());
    let set = sample_set(1)?;
    let snapshot = Snapshot::new(1, WorldState::new());
    match store.save_complete_with_prefab(&snapshot, None, None, Some(&set)) {
        Err(CheckpointError::Prefab(PrefabSegmentError::SceneRequired)) => {}
        other => return Err(fail(std::format!("expected SceneRequired, got {other:?}"))),
    }
    check(
        !scratch.nested_parent().exists(),
        "a rejected save must not create the checkpoint directory",
    )?;
    Ok(())
}

#[test]
fn a_mismatched_sequence_is_refused_before_any_write() -> TestResult {
    let scratch = Scratch::new("sequence")?;
    let store = CheckpointStore::new(scratch.nested_base());
    let mapping = scene(3)?;
    let set = sample_set(4)?;
    let snapshot = Snapshot::new(3, WorldState::new());
    match store.save_complete_with_prefab(&snapshot, Some(&mapping), None, Some(&set)) {
        Err(CheckpointError::Prefab(PrefabSegmentError::SequenceMismatch {
            prefab,
            checkpoint,
        })) => check(
            prefab == 4 && checkpoint == 3,
            "both sequences must be reported",
        )?,
        other => {
            return Err(fail(std::format!(
                "expected prefab SequenceMismatch, got {other:?}"
            )));
        }
    }
    // An unmapped instance is the other identity failure, and it must be refused
    // just as early: no directory, no generation file.
    let stray = PrefabOverrideSet::new(
        3,
        vec![PrefabOverrideEntry::new(
            entity_bits(5, 9),
            LocalInstanceId(10),
            vec![PrefabPropertyOverride::new(
                10,
                COMPONENT_MOTION,
                path("speed"),
                PrefabValue::F32(1.0),
            )],
            Vec::new(),
        )?],
    )?;
    match store.save_complete_with_prefab(&snapshot, Some(&mapping), None, Some(&stray)) {
        Err(CheckpointError::Prefab(PrefabSegmentError::UnmappedInstance { entity })) => {
            check(
                entity == entity_bits(5, 9),
                "the rejection must name the entity",
            )?;
        }
        other => {
            return Err(fail(std::format!(
                "expected UnmappedInstance, got {other:?}"
            )));
        }
    }
    check(
        !scratch.nested_parent().exists(),
        "a rejected save must not create the checkpoint directory",
    )?;
    Ok(())
}

#[test]
fn a_budget_rejection_writes_nothing() -> TestResult {
    let scratch = Scratch::new("budget")?;
    let mapping = scene(6)?;
    let set = sample_set(6)?;
    let snapshot = Snapshot::new(6, WorldState::new());

    // One below the instance count is the smallest possible overrun, and it must
    // still be refused before the directory is created.
    let narrow = PrefabSegmentBudget::new(
        set.entry_count() - 1,
        PrefabSegmentBudget::DEFAULT.max_bytes(),
        PrefabSegmentBudget::DEFAULT.max_check_work(),
    );
    let store = CheckpointStore::new(scratch.nested_base()).with_prefab_budget(narrow);
    match store.save_complete_with_prefab(&snapshot, Some(&mapping), None, Some(&set)) {
        Err(CheckpointError::Prefab(error)) if is_budget(&error, PrefabBudgetKind::Instances) => {}
        other => {
            return Err(fail(std::format!(
                "expected instance budget rejection, got {other:?}"
            )));
        }
    }
    check(
        !scratch.nested_parent().exists(),
        "a budget rejection must not create the checkpoint directory",
    )?;
    Ok(())
}

#[test]
fn a_damaged_override_segment_falls_back_to_the_previous_generation() -> TestResult {
    let scratch = Scratch::new("fallback")?;
    let store = CheckpointStore::new(scratch.base());
    let first_mapping = scene(1)?;
    let first_set = sample_set(1)?;
    store
        .save_complete_with_prefab(
            &Snapshot::new(1, WorldState::new()),
            Some(&first_mapping),
            None,
            Some(&first_set),
        )
        .map_err(checkpoint_error)?;
    let second_mapping = scene(2)?;
    let second_set = sample_set(2)?;
    store
        .save_complete_with_prefab(
            &Snapshot::new(2, WorldState::new()),
            Some(&second_mapping),
            None,
            Some(&second_set),
        )
        .map_err(checkpoint_error)?;

    // Damage one payload byte of the newest generation's override frame: the
    // frame stays well-formed in length, so only the CRC can catch it.
    let path = scratch.generation_path(2);
    let bytes = fs::read(&path)?;
    let offset = bytes
        .windows(PREFAB_MAGIC.len())
        .position(|window| window == PREFAB_MAGIC)
        .ok_or_else(|| fail("the second generation must carry an override frame"))?;
    let mut damaged = bytes;
    damaged[offset + 12] ^= 0x01;
    // Rewriting the manifest keeps the generation's own length and CRC valid, so
    // the rejection has to come from the override frame's checksum rather than
    // from the file-level guard that runs before any segment is parsed.
    write_atomic(&path, &damaged)?;
    write_atomic(
        &manifest_path(&scratch.base()),
        &encode_manifest(ManifestFields {
            generation: 2,
            sequence: 2,
            bytes_len: damaged.len() as u64,
            bytes_crc32: checksum32(&damaged),
        }),
    )?;

    let loaded = store
        .load()
        .map_err(checkpoint_error)?
        .ok_or_else(|| fail("the previous generation must still load"))?;
    check(
        loaded.generation() == 1,
        "recovery must fall back to the previous complete generation",
    )?;
    let rollback = loaded
        .rollback()
        .ok_or_else(|| fail("the rollback reason must be recorded"))?;
    check(
        rollback.reason() == CheckpointFallback::InvalidPrefabSegment,
        "the rollback reason must name the override segment",
    )?;
    let recovered = loaded
        .prefab()
        .ok_or_else(|| fail("the previous generation's overrides must load"))?;
    check(
        recovered == &first_set,
        "the fallback must return the previous generation's own overrides",
    )?;
    check(
        recovered.sequence() == 1,
        "the fallback's sequence must be the older one",
    )?;
    Ok(())
}

#[test]
fn an_override_segment_is_additive_to_a_full_and_a_delta_generation() -> TestResult {
    let scratch = Scratch::new("delta")?;
    let store = CheckpointStore::new(scratch.base());
    let first_mapping = scene(1)?;
    let first_set = sample_set(1)?;
    store
        .save_complete_with_prefab(
            &Snapshot::new(1, WorldState::new()),
            Some(&first_mapping),
            None,
            Some(&first_set),
        )
        .map_err(checkpoint_error)?;

    // A second save with a different state takes the delta path; the override
    // segment is stored in full beside the delta frame either way.
    let mut state = WorldState::new();
    let change = OverrideDelta::single(FieldId(1), OverrideValue::Integer(5))
        .map_err(|error| io::Error::other(std::format!("delta: {error:?}")))?;
    state.apply_delta(PersistentId(99), &change);
    let second_mapping = scene(2)?;
    let second_set = sample_set(2)?;
    let generation = store
        .save_complete_with_prefab(
            &Snapshot::new(2, state),
            Some(&second_mapping),
            None,
            Some(&second_set),
        )
        .map_err(checkpoint_error)?;
    check(generation == 2, "the second save must use generation 2")?;

    let loaded = store
        .load()
        .map_err(checkpoint_error)?
        .ok_or_else(|| fail("the delta generation must load"))?;
    let recovered = loaded
        .prefab()
        .ok_or_else(|| fail("the delta generation must carry overrides"))?;
    check(
        recovered == &second_set,
        "the delta generation's overrides must decode",
    )?;
    check(
        loaded
            .scene()
            .is_some_and(|mapping| mapping.sequence() == 2),
        "the delta generation's scene must decode",
    )?;
    Ok(())
}

#[test]
fn a_frame_split_out_of_a_generation_is_the_standalone_encoding() -> TestResult {
    let scratch = Scratch::new("split")?;
    let store = CheckpointStore::new(scratch.base());
    let mapping = scene(9)?;
    let set = sample_set(9)?;
    store
        .save_complete_with_prefab(
            &Snapshot::new(9, WorldState::new()),
            Some(&mapping),
            None,
            Some(&set),
        )
        .map_err(checkpoint_error)?;

    // The generation must be exactly the concatenation the writer promises:
    // snapshot frame, scene frame, override frame — with no padding invented in
    // between, which is what makes the tail splitter reusable.
    let bytes = fs::read(scratch.generation_path(1))?;
    let mut expected = encode_snapshot(&Snapshot::new(9, WorldState::new()))
        .map_err(|error| io::Error::other(std::format!("snapshot: {error:?}")))?;
    expected.extend_from_slice(
        &encode_scene_frame(&mapping, crate::SceneSegmentBudget::DEFAULT).map_err(scene_error)?,
    );
    expected.extend_from_slice(&frame_of(&set)?);
    check(
        bytes == expected,
        "the generation must be the frames concatenated in order",
    )?;

    let bundle = decode_archive(
        &bytes,
        crate::SceneSegmentBudget::DEFAULT,
        crate::PhysicsSegmentBudget::DEFAULT,
    )
    .map_err(|error| io::Error::other(std::format!("bundle: {error}")))?;
    check(
        bundle.prefab() == Some(&set),
        "the frame splitter must return the same set",
    )?;
    check(
        bundle.scene().is_some_and(|scene| scene.sequence() == 9),
        "the scene frame must still be found",
    )?;
    Ok(())
}
