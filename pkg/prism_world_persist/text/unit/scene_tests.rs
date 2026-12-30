//! Executable evidence for the scene-residency checkpoint segment.
//!
//! Every test here drives the real store against the real filesystem: the
//! checkpoint generations, the manifest, and the journal are files the tests
//! write and re-read, never in-memory stand-ins.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::{
    decode_checkpoint_bundle, encode_scene_frame, encode_snapshot, ActorId, CheckpointError,
    CheckpointFallback, CheckpointRollback, CheckpointStore, CheckpointedWorld, CodecError,
    DeltaError, EntityBinding, FieldId, FieldOverride, InstanceVariant, LocalInstanceId,
    LogicalClock, OverrideDelta, OverrideValue, PersistentId, SceneBudgetKind,
    SceneGenerationExpectation, SceneResidencySnapshot, SceneSegmentBudget, SceneSegmentError,
    SceneTreeKey, SceneTreeSnapshot, SectorKey, SectorResidency, Snapshot, TemplateId, Transaction,
    TransactionId, WorldState,
};

/// Result of one test body.
type TestResult = Result<(), Box<dyn std::error::Error>>;

const TEMPLATE_A: TemplateId = TemplateId(0xA100_0000_0000_0000_0000_0000_0000_0001);
const TEMPLATE_B: TemplateId = TemplateId(0xB200_0000_0000_0000_0000_0000_0000_0002);
const SECTOR_A: SectorKey = SectorKey::new(0, 0, 0, 0);
const SECTOR_B: SectorKey = SectorKey::new(0, 1, 0, 0);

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

fn scene_error(error: SceneSegmentError) -> io::Error {
    io::Error::other(error)
}

fn checkpoint_error(error: CheckpointError) -> io::Error {
    io::Error::other(error)
}

fn codec_error(error: CodecError) -> io::Error {
    io::Error::other(SceneSegmentError::from(error))
}

fn delta_error(error: DeltaError) -> io::Error {
    io::Error::other(std::format!("invalid delta: {error:?}"))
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
            "prism-scene-{label}-{}-{nanos}-{counter}",
            std::process::id()
        ));
        fs::create_dir_all(&root)?;
        Ok(Self { root })
    }

    fn base(&self) -> PathBuf {
        self.root.join("world.ckpt")
    }

    fn journal(&self) -> PathBuf {
        self.root.join("world.journal")
    }

    /// Base path whose parent directory does not exist yet, so a rejected save
    /// that creates the directory is observable.
    fn nested_base(&self) -> PathBuf {
        self.nested_parent().join("world.ckpt")
    }

    fn nested_parent(&self) -> PathBuf {
        self.root.join("nested")
    }

    fn generation_path(&self, generation: u64) -> PathBuf {
        self.root.join(std::format!("world.ckpt.g{generation}"))
    }

    fn is_empty(&self) -> io::Result<bool> {
        Ok(fs::read_dir(&self.root)?.next().is_none())
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn entity_bits(index: u32, generation: u32) -> u64 {
    (u64::from(generation) << 32) | u64::from(index)
}

fn transaction(id: u128, clock: u64, sequence: u64, value: i64) -> io::Result<Transaction> {
    let forward =
        OverrideDelta::single(FieldId(1), OverrideValue::Integer(value)).map_err(delta_error)?;
    let inverse = OverrideDelta::single(FieldId(1), OverrideValue::Delete).map_err(delta_error)?;
    Transaction::new(
        TransactionId(id),
        ActorId(7),
        LogicalClock(clock),
        sequence,
        PersistentId(99),
        forward,
        inverse,
    )
    .map_err(delta_error)
}

fn overrides_a() -> io::Result<OverrideDelta> {
    OverrideDelta::new(vec![
        FieldOverride {
            field: FieldId(1),
            value: OverrideValue::Integer(41),
        },
        FieldOverride {
            field: FieldId(2),
            value: OverrideValue::Boolean(true),
        },
    ])
    .map_err(delta_error)
}

fn overrides_b() -> io::Result<OverrideDelta> {
    OverrideDelta::single(FieldId(7), OverrideValue::Integer(-7)).map_err(delta_error)
}

/// Builds the two-sector, three-tree scene every test works with.
///
/// The third tree is the "in-place updated" one: its generation is 11, above
/// the sector generations, which is exactly the shape a tree has after an
/// in-place reload bumped it.
fn scene(sequence: u64) -> io::Result<SceneResidencySnapshot> {
    let sector_a = SectorResidency::new(SECTOR_A, 3);
    let sector_b = SectorResidency::new(SECTOR_B, 7);
    let tree_a = SceneTreeSnapshot::new(
        SceneTreeKey::new(TEMPLATE_A, 1),
        2,
        Some(entity_bits(1, 9)),
        3,
        Some(
            InstanceVariant::new(
                Some(PersistentId(0x5151_0000_0000_0000_0000_0000_0000_0001)),
                2,
                overrides_a()?,
            )
            .map_err(scene_error)?,
        ),
        vec![
            EntityBinding::new(entity_bits(0, 9), LocalInstanceId(10)),
            EntityBinding::new(entity_bits(1, 9), LocalInstanceId(11)),
            EntityBinding::new(entity_bits(2, 9), LocalInstanceId(12)),
        ],
    )
    .map_err(scene_error)?;
    let tree_b = SceneTreeSnapshot::new(
        SceneTreeKey::new(TEMPLATE_A, 2),
        5,
        Some(entity_bits(4, 9)),
        1,
        None,
        vec![EntityBinding::new(entity_bits(3, 9), LocalInstanceId(20))],
    )
    .map_err(scene_error)?;
    let tree_c = SceneTreeSnapshot::new(
        SceneTreeKey::new(TEMPLATE_B, 3),
        11,
        Some(entity_bits(7, 9)),
        2,
        Some(InstanceVariant::new(None, 0, overrides_b()?).map_err(scene_error)?),
        vec![
            EntityBinding::new(entity_bits(5, 9), LocalInstanceId(30)),
            EntityBinding::new(entity_bits(6, 9), LocalInstanceId(31)),
        ],
    )
    .map_err(scene_error)?;
    SceneResidencySnapshot::new(
        sequence,
        vec![sector_a, sector_b],
        vec![tree_a, tree_b, tree_c],
    )
    .map_err(scene_error)
}

/// Appends `count` transactions to a fresh world and commits one scene segment.
fn world_with_scene(scratch: &Scratch, count: u64) -> io::Result<SceneResidencySnapshot> {
    let mut world =
        CheckpointedWorld::open(scratch.base(), scratch.journal()).map_err(checkpoint_error)?;
    for index in 0..count {
        world
            .append(transaction(
                u128::from(index) + 1,
                index + 1,
                index,
                index as i64 * 10,
            )?)
            .map_err(checkpoint_error)?;
    }
    let scene = scene(count)?;
    world
        .checkpoint_with_scene(&scene)
        .map_err(checkpoint_error)?;
    drop(world);
    Ok(scene)
}

/// Builds two generations so every damaged-generation test has a fallback.
fn two_generations(
    scratch: &Scratch,
) -> io::Result<(SceneResidencySnapshot, SceneResidencySnapshot)> {
    let mut world =
        CheckpointedWorld::open(scratch.base(), scratch.journal()).map_err(checkpoint_error)?;
    world
        .append(transaction(1, 1, 0, 10)?)
        .map_err(checkpoint_error)?;
    world
        .append(transaction(2, 2, 1, 20)?)
        .map_err(checkpoint_error)?;
    let first = scene(2)?;
    world
        .checkpoint_with_scene(&first)
        .map_err(checkpoint_error)?;
    world
        .append(transaction(3, 3, 2, 30)?)
        .map_err(checkpoint_error)?;
    let second = scene(3)?;
    world
        .checkpoint_with_scene(&second)
        .map_err(checkpoint_error)?;
    drop(world);
    Ok((first, second))
}

fn provider(templates: &[TemplateId]) -> BTreeMap<TemplateId, ()> {
    templates
        .iter()
        .copied()
        .map(|template| (template, ()))
        .collect()
}

#[test]
fn scene_segment_round_trips_every_field_through_a_reopen() -> TestResult {
    let scratch = Scratch::new("round-trip")?;
    let expected = scene(2)?;
    let mut world =
        CheckpointedWorld::open(scratch.base(), scratch.journal()).map_err(checkpoint_error)?;
    world
        .append(transaction(1, 1, 0, 10)?)
        .map_err(checkpoint_error)?;
    world
        .append(transaction(2, 2, 1, 20)?)
        .map_err(checkpoint_error)?;
    let generation = world
        .checkpoint_with_scene(&expected)
        .map_err(checkpoint_error)?;
    check(generation == 1, "first committed generation is not 1")?;
    world
        .append(transaction(3, 3, 2, 30)?)
        .map_err(checkpoint_error)?;
    drop(world);

    let reopened =
        CheckpointedWorld::open(scratch.base(), scratch.journal()).map_err(checkpoint_error)?;
    check(
        reopened.report().base_generation() == Some(1),
        "recovery did not start from generation 1",
    )?;
    check(
        reopened.report().base_sequence() == 2,
        "recovery covered an unexpected sequence",
    )?;
    check(
        reopened.report().replayed_transactions() == 1,
        "journal tail after the checkpoint was not replayed exactly once",
    )?;
    check(
        reopened.state().len() == 1,
        "replayed state lost its object",
    )?;

    let stored = reopened
        .scene()
        .ok_or_else(|| fail("the reopened world lost its scene segment"))?;
    check(
        stored == &expected,
        "stored scene segment differs from the saved one",
    )?;

    let restored = reopened
        .restore_scene()
        .map_err(scene_error)?
        .ok_or_else(|| fail("restore returned no scene"))?;
    check(
        restored.replay_sequence() == 2,
        "restored scene is not bound to the checkpoint sequence",
    )?;
    check(
        restored.sequence() == 2,
        "restored scene recorded a different sequence",
    )?;
    check(
        restored.snapshot() == &expected,
        "restored snapshot differs field by field",
    )?;

    check(
        restored.sectors().len() == 2,
        "restored sector count changed",
    )?;
    for (found, wanted) in restored.sectors().iter().zip(expected.sectors()) {
        check(
            found.sector() == wanted.sector(),
            "restored sector identity changed",
        )?;
        check(
            found.generation() == wanted.generation(),
            "restored sector generation changed",
        )?;
    }

    check(restored.trees().len() == 3, "restored tree count changed")?;
    for (found, wanted) in restored.trees().iter().zip(expected.trees()) {
        check(found.key() == wanted.key(), "restored tree key changed")?;
        check(
            found.generation() == wanted.generation(),
            "restored tree generation changed",
        )?;
        check(found.root() == wanted.root(), "restored tree root changed")?;
        check(
            found.instances() == wanted.instances(),
            "restored instance count changed",
        )?;
        check(
            found.bindings() == wanted.bindings(),
            "restored entity mapping changed",
        )?;
        check(
            found.variant() == wanted.variant(),
            "restored variant state changed",
        )?;
    }

    let updated = restored
        .tree(SceneTreeKey::new(TEMPLATE_B, 3))
        .ok_or_else(|| fail("in-place updated tree was not restored"))?;
    check(
        updated.generation() == 11,
        "in-place updated tree lost its generation",
    )?;
    check(
        updated.local_for(entity_bits(6, 9)) == Some(LocalInstanceId(31)),
        "restored tree lost its entity mapping",
    )?;
    let variant = updated
        .variant()
        .ok_or_else(|| fail("in-place updated tree lost its variant"))?;
    check(variant.tier() == 0, "variant tier changed")?;
    check(
        variant.persistent().is_none(),
        "variant gained a persistent id it never had",
    )?;
    Ok(())
}

#[test]
fn every_truncation_inside_the_scene_segment_falls_back_to_the_previous_generation() -> TestResult {
    let scratch = Scratch::new("truncate")?;
    let (first, second) = two_generations(&scratch)?;
    let pristine = fs::read(scratch.generation_path(2))?;
    let segment = encode_scene_frame(&second, SceneSegmentBudget::DEFAULT).map_err(scene_error)?;
    check(
        pristine.len() > segment.len(),
        "generation holds no snapshot frame",
    )?;
    let segment_start = pristine.len() - segment.len();
    check(
        &pristine[segment_start..] == segment.as_slice(),
        "the scene segment is not the file tail",
    )?;

    let store = CheckpointStore::new(scratch.base());
    let mut checked = 0_u64;
    for cut in segment_start..pristine.len() {
        fs::write(scratch.generation_path(2), &pristine[..cut])?;
        let loaded = store
            .load()
            .map_err(checkpoint_error)?
            .ok_or_else(|| fail("a damaged generation made the checkpoint vanish"))?;
        check(
            loaded.generation() == 1,
            "a truncated scene segment was accepted as the newest generation",
        )?;
        check(
            loaded.scene() == Some(&first),
            "the fallback generation did not restore the previous scene",
        )?;
        check(
            loaded.rollback().map(CheckpointRollback::reason)
                == Some(CheckpointFallback::LengthMismatch),
            "the truncation was not reported as a length mismatch",
        )?;
        checked += 1;
    }
    check(
        checked == segment.len() as u64,
        "not every truncation offset of the scene segment was exercised",
    )?;
    Ok(())
}

#[test]
fn every_bit_flip_inside_the_scene_segment_falls_back_to_the_previous_generation() -> TestResult {
    let scratch = Scratch::new("bitflip")?;
    let (first, second) = two_generations(&scratch)?;
    let pristine = fs::read(scratch.generation_path(2))?;
    let segment = encode_scene_frame(&second, SceneSegmentBudget::DEFAULT).map_err(scene_error)?;
    let segment_start = pristine.len() - segment.len();

    let store = CheckpointStore::new(scratch.base());
    let mut checked = 0_u64;
    for offset in segment_start..pristine.len() {
        for bit in 0..8_u32 {
            let mut corrupted = pristine.clone();
            corrupted[offset] ^= 1_u8 << bit;
            fs::write(scratch.generation_path(2), &corrupted)?;
            let loaded = store
                .load()
                .map_err(checkpoint_error)?
                .ok_or_else(|| fail("a bit flip made the checkpoint vanish"))?;
            check(
                loaded.generation() == 1,
                "a bit-flipped scene segment was accepted as the newest generation",
            )?;
            check(
                loaded.scene() == Some(&first),
                "the fallback generation did not restore the previous scene",
            )?;
            check(
                loaded.rollback().map(CheckpointRollback::reason)
                    == Some(CheckpointFallback::ChecksumMismatch),
                "the bit flip was not reported as a checksum mismatch",
            )?;
            checked += 1;
        }
    }
    check(
        checked == (segment.len() * 8) as u64,
        "not every bit of the scene segment was flipped",
    )?;
    Ok(())
}

#[test]
fn a_generation_without_a_scene_segment_opens_as_no_scene() -> TestResult {
    let scratch = Scratch::new("legacy")?;
    let mut world =
        CheckpointedWorld::open(scratch.base(), scratch.journal()).map_err(checkpoint_error)?;
    world
        .append(transaction(1, 1, 0, 10)?)
        .map_err(checkpoint_error)?;
    let generation = world.checkpoint().map_err(checkpoint_error)?;
    check(generation == 1, "legacy checkpoint was not committed")?;
    drop(world);

    let bytes = fs::read(scratch.generation_path(1))?;
    check(
        !bytes.windows(4).any(|window| window == b"PWS1"),
        "a snapshot-only generation still carries a legacy scene segment",
    )?;
    check(
        !bytes.windows(4).any(|window| window == b"PWS2"),
        "a snapshot-only generation still carries a current scene segment",
    )?;
    check(
        decode_checkpoint_bundle(&bytes, SceneSegmentBudget::DEFAULT)
            .map_err(scene_error)?
            .scene()
            .is_none(),
        "the bundle decoder invented a scene segment",
    )?;

    let reopened =
        CheckpointedWorld::open(scratch.base(), scratch.journal()).map_err(checkpoint_error)?;
    check(
        reopened.scene().is_none(),
        "a pre-scene generation reported a scene segment",
    )?;
    check(
        reopened.restore_scene().map_err(scene_error)?.is_none(),
        "restore invented a scene for a pre-scene generation",
    )?;
    check(
        reopened
            .resume_world(&provider(&[TEMPLATE_A]), None)
            .map_err(scene_error)?
            .is_none(),
        "resume invented a scene for a pre-scene generation",
    )?;
    check(
        reopened.report().replayed_transactions() == 0,
        "the legacy checkpoint was not used as the replay base",
    )?;
    check(
        reopened.state().len() == 1,
        "the legacy checkpoint lost its world state",
    )?;
    Ok(())
}

#[test]
fn a_scene_segment_with_a_foreign_sequence_is_rejected_before_any_write() -> TestResult {
    let scratch = Scratch::new("sequence")?;
    let store = CheckpointStore::new(scratch.nested_base());
    let snapshot = Snapshot::new(5, WorldState::new());
    let foreign = scene(7)?;
    match store.save_with_scene(&snapshot, &foreign) {
        Err(CheckpointError::Scene(SceneSegmentError::SequenceMismatch {
            scene: found,
            checkpoint,
        })) => {
            check(found == 7, "the rejected scene sequence was not reported")?;
            check(checkpoint == 5, "the checkpoint sequence was not reported")?;
        }
        Err(other) => {
            return Err(fail(std::format!("unexpected save error: {other:?}")));
        }
        Ok(generation) => {
            return Err(fail(std::format!(
                "a foreign scene sequence was committed as generation {generation}"
            )));
        }
    }
    check(
        !scratch.nested_parent().exists(),
        "a rejected save created the checkpoint directory",
    )?;
    check(
        scratch.is_empty()?,
        "a rejected save wrote into the checkpoint directory",
    )?;
    check(
        store.load().map_err(checkpoint_error)?.is_none(),
        "a rejected save left a loadable checkpoint behind",
    )?;

    let mut bytes = encode_snapshot(&snapshot).map_err(codec_error)?;
    bytes.extend_from_slice(
        &encode_scene_frame(&foreign, SceneSegmentBudget::DEFAULT).map_err(scene_error)?,
    );
    match decode_checkpoint_bundle(&bytes, SceneSegmentBudget::DEFAULT) {
        Err(SceneSegmentError::SequenceMismatch {
            scene: found,
            checkpoint,
        }) => {
            check(found == 7, "the decoder did not report the scene sequence")?;
            check(
                checkpoint == 5,
                "the decoder did not report the frame sequence",
            )?;
        }
        other => {
            return Err(fail(std::format!(
                "the bundle decoder accepted a foreign scene sequence: {other:?}"
            )));
        }
    }
    Ok(())
}

#[test]
fn a_scene_generation_ahead_of_the_journal_falls_back_or_fails_closed() -> TestResult {
    let scratch = Scratch::new("ahead")?;
    let (first, second) = two_generations(&scratch)?;
    let store = CheckpointStore::new(scratch.base());

    let loaded = store
        .load_at_most(2)
        .map_err(checkpoint_error)?
        .ok_or_else(|| fail("no checkpoint at or below the journal end"))?;
    check(
        loaded.generation() == 1,
        "the checkpoint ahead of the journal was not skipped",
    )?;
    check(
        loaded.rollback().map(CheckpointRollback::reason)
            == Some(CheckpointFallback::AheadOfJournal),
        "the skip was not reported as ahead-of-journal",
    )?;
    check(
        loaded.scene() == Some(&first),
        "the fallback did not keep the older scene segment",
    )?;
    check(
        loaded.scene().map(SceneResidencySnapshot::sequence) == Some(2),
        "the older scene segment is not bound to the fallback sequence",
    )?;

    match store.load_at_most(1) {
        Err(CheckpointError::NoValidCheckpoint {
            generation: 2,
            reason: CheckpointFallback::AheadOfJournal,
        }) => {}
        other => {
            return Err(fail(std::format!(
                "a fully ahead checkpoint did not fail closed: {other:?}"
            )));
        }
    }

    let journal_bytes = fs::read(scratch.journal())?;
    let header = journal_bytes
        .get(..8)
        .ok_or_else(|| fail("journal is shorter than its header"))?
        .to_vec();
    fs::write(scratch.journal(), &header)?;
    match CheckpointedWorld::open(scratch.base(), scratch.journal()) {
        Err(CheckpointError::NoValidCheckpoint {
            reason: CheckpointFallback::AheadOfJournal,
            ..
        }) => {}
        Err(other) => {
            return Err(fail(std::format!(
                "an empty journal failed for the wrong reason: {other:?}"
            )));
        }
        Ok(_) => {
            return Err(fail(
                "a checkpoint ahead of an empty journal opened silently",
            ));
        }
    }

    fs::write(scratch.journal(), &journal_bytes)?;
    let reopened =
        CheckpointedWorld::open(scratch.base(), scratch.journal()).map_err(checkpoint_error)?;
    check(
        reopened.report().base_sequence() == 3,
        "the newest generation was not used after the journal came back",
    )?;
    check(
        reopened.scene() == Some(&second),
        "the newest scene segment was not restored after the journal came back",
    )?;
    Ok(())
}

#[test]
fn resume_world_reports_missing_templates_and_stale_generations() -> TestResult {
    let scratch = Scratch::new("resume")?;
    let expected = world_with_scene(&scratch, 2)?;
    let world =
        CheckpointedWorld::open(scratch.base(), scratch.journal()).map_err(checkpoint_error)?;

    let all = provider(&[TEMPLATE_A, TEMPLATE_B]);
    let restored = world
        .resume_world(&all, None)
        .map_err(scene_error)?
        .ok_or_else(|| fail("resume returned no scene"))?;
    check(
        restored.snapshot() == &expected,
        "resume changed the restored scene",
    )?;

    let partial = provider(&[TEMPLATE_A]);
    match world.resume_world(&partial, None) {
        Err(SceneSegmentError::TemplateMissing(template)) if template == TEMPLATE_B => {}
        other => {
            return Err(fail(std::format!(
                "a missing template was not reported: {other:?}"
            )));
        }
    }

    let stale_sequence =
        SceneGenerationExpectation::new(3, Vec::new(), Vec::new()).map_err(scene_error)?;
    match restored.validate_generations(&stale_sequence) {
        Err(SceneSegmentError::StaleSequence {
            found: 2,
            expected: 3,
        }) => {}
        other => {
            return Err(fail(std::format!(
                "a stale scene sequence was not reported: {other:?}"
            )));
        }
    }

    let satisfied = SceneGenerationExpectation::new(
        2,
        vec![(SECTOR_B, 7)],
        vec![(SceneTreeKey::new(TEMPLATE_B, 3), 11)],
    )
    .map_err(scene_error)?;
    restored
        .validate_generations(&satisfied)
        .map_err(scene_error)?;

    let stale_sector =
        SceneGenerationExpectation::new(2, vec![(SECTOR_A, 4)], Vec::new()).map_err(scene_error)?;
    match restored.validate_generations(&stale_sector) {
        Err(SceneSegmentError::StaleSectorGeneration {
            sector,
            found: 3,
            expected: 4,
        }) if sector == SECTOR_A => {}
        other => {
            return Err(fail(std::format!(
                "a stale sector generation was not reported: {other:?}"
            )));
        }
    }

    let stale_tree = SceneGenerationExpectation::new(
        2,
        Vec::new(),
        vec![(SceneTreeKey::new(TEMPLATE_B, 3), 12)],
    )
    .map_err(scene_error)?;
    match restored.validate_generations(&stale_tree) {
        Err(SceneSegmentError::StaleTreeGeneration {
            key,
            found: 11,
            expected: 12,
        }) if key == SceneTreeKey::new(TEMPLATE_B, 3) => {}
        other => {
            return Err(fail(std::format!(
                "a stale tree generation was not reported: {other:?}"
            )));
        }
    }

    let missing_tree =
        SceneGenerationExpectation::new(2, Vec::new(), vec![(SceneTreeKey::new(TEMPLATE_A, 9), 1)])
            .map_err(scene_error)?;
    match restored.validate_generations(&missing_tree) {
        Err(SceneSegmentError::MissingTree(key)) if key == SceneTreeKey::new(TEMPLATE_A, 9) => {}
        other => {
            return Err(fail(std::format!(
                "a tree missing from the segment was not reported: {other:?}"
            )));
        }
    }

    let missing_sector =
        SceneGenerationExpectation::new(2, vec![(SectorKey::new(9, 0, 0, 0), 1)], Vec::new())
            .map_err(scene_error)?;
    match restored.validate_generations(&missing_sector) {
        Err(SceneSegmentError::MissingSector(sector)) if sector == SectorKey::new(9, 0, 0, 0) => {}
        other => {
            return Err(fail(std::format!(
                "a sector missing from the segment was not reported: {other:?}"
            )));
        }
    }
    Ok(())
}

#[test]
fn incomplete_entity_mappings_and_sequences_are_rejected_by_restore() -> TestResult {
    let tree = SceneTreeSnapshot::new(
        SceneTreeKey::new(TEMPLATE_A, 4),
        1,
        None,
        2,
        None,
        vec![EntityBinding::new(entity_bits(0, 1), LocalInstanceId(1))],
    )
    .map_err(scene_error)?;
    let snapshot = SceneResidencySnapshot::new(2, Vec::new(), vec![tree]).map_err(scene_error)?;

    match snapshot.restore(2) {
        Err(SceneSegmentError::EntityMappingIncomplete {
            tree: key,
            instances: 2,
            bindings: 1,
        }) if key == SceneTreeKey::new(TEMPLATE_A, 4) => {}
        other => {
            return Err(fail(std::format!(
                "an incomplete entity mapping was not reported: {other:?}"
            )));
        }
    }
    match snapshot.restore(3) {
        Err(SceneSegmentError::StaleSequence {
            found: 2,
            expected: 3,
        }) => {}
        other => {
            return Err(fail(std::format!(
                "a stale sequence was not reported by restore: {other:?}"
            )));
        }
    }
    match snapshot.restore(1) {
        Err(SceneSegmentError::SequenceMismatch {
            scene: 2,
            checkpoint: 1,
        }) => {}
        other => {
            return Err(fail(std::format!(
                "a scene newer than its checkpoint was not reported: {other:?}"
            )));
        }
    }
    Ok(())
}

#[test]
fn each_scene_budget_shrunk_by_one_is_rejected_without_writing() -> TestResult {
    let snapshot = Snapshot::new(2, WorldState::new());
    let scene = scene(2)?;
    let frame_len = encode_scene_frame(&scene, SceneSegmentBudget::DEFAULT)
        .map_err(scene_error)?
        .len() as u64;
    let sectors = scene.sector_count() as u32;
    let trees = scene.tree_count() as u32;
    let bindings = scene.binding_count() as u32;
    check(sectors == 2, "the fixture no longer has two sectors")?;
    check(trees == 3, "the fixture no longer has three trees")?;
    check(bindings == 6, "the fixture no longer has six bindings")?;

    let cases = [
        (
            SceneSegmentBudget::new(frame_len - 1, sectors, trees, bindings),
            SceneBudgetKind::Bytes,
        ),
        (
            SceneSegmentBudget::new(frame_len, sectors - 1, trees, bindings),
            SceneBudgetKind::Sectors,
        ),
        (
            SceneSegmentBudget::new(frame_len, sectors, trees - 1, bindings),
            SceneBudgetKind::Trees,
        ),
        (
            SceneSegmentBudget::new(frame_len, sectors, trees, bindings - 1),
            SceneBudgetKind::EntityBindings,
        ),
    ];
    for (budget, kind) in cases {
        let scratch = Scratch::new("budget")?;
        let store = CheckpointStore::new(scratch.nested_base()).with_scene_budget(budget);
        match store.save_with_scene(&snapshot, &scene) {
            Err(CheckpointError::Scene(SceneSegmentError::BudgetExceeded {
                kind: found, ..
            })) if found == kind => {}
            other => {
                return Err(fail(std::format!(
                    "the {kind} budget was not enforced: {other:?}"
                )));
            }
        }
        check(
            !scratch.nested_parent().exists(),
            "an over-budget save created the checkpoint directory",
        )?;
        check(
            scratch.is_empty()?,
            "an over-budget save wrote into the checkpoint directory",
        )?;
        check(
            store.load().map_err(checkpoint_error)?.is_none(),
            "an over-budget save left a loadable checkpoint behind",
        )?;
    }

    let scratch = Scratch::new("budget-exact")?;
    let store = CheckpointStore::new(scratch.base())
        .with_scene_budget(SceneSegmentBudget::new(frame_len, sectors, trees, bindings));
    let generation = store
        .save_with_scene(&snapshot, &scene)
        .map_err(checkpoint_error)?;
    check(generation == 1, "the exact-budget save did not commit")?;
    let loaded = store
        .load()
        .map_err(checkpoint_error)?
        .ok_or_else(|| fail("the exact-budget checkpoint did not load"))?;
    check(
        loaded.scene() == Some(&scene),
        "the exact-budget round trip changed the scene segment",
    )?;
    Ok(())
}

#[test]
fn non_canonical_entries_are_rejected_at_construction() -> TestResult {
    let sector_b = SectorResidency::new(SECTOR_B, 1);
    let sector_a = SectorResidency::new(SECTOR_A, 1);
    match SceneResidencySnapshot::new(0, vec![sector_b, sector_a], Vec::new()) {
        Err(SceneSegmentError::NotCanonical) => {}
        other => {
            return Err(fail(std::format!(
                "unsorted sectors were not rejected: {other:?}"
            )));
        }
    }
    match SceneResidencySnapshot::new(0, vec![sector_a, sector_a], Vec::new()) {
        Err(SceneSegmentError::DuplicateSector(sector)) if sector == SECTOR_A => {}
        other => {
            return Err(fail(std::format!(
                "a duplicate sector was not rejected: {other:?}"
            )));
        }
    }

    let tree = |id: u64| -> io::Result<SceneTreeSnapshot> {
        SceneTreeSnapshot::new(
            SceneTreeKey::new(TEMPLATE_A, id),
            1,
            None,
            0,
            None,
            Vec::new(),
        )
        .map_err(scene_error)
    };
    match SceneResidencySnapshot::new(0, Vec::new(), vec![tree(2)?, tree(1)?]) {
        Err(SceneSegmentError::NotCanonical) => {}
        other => {
            return Err(fail(std::format!(
                "unsorted trees were not rejected: {other:?}"
            )));
        }
    }
    match SceneResidencySnapshot::new(0, Vec::new(), vec![tree(1)?, tree(1)?]) {
        Err(SceneSegmentError::DuplicateTree(_)) => {}
        other => {
            return Err(fail(std::format!(
                "a duplicate tree was not rejected: {other:?}"
            )));
        }
    }

    match SceneTreeSnapshot::new(
        SceneTreeKey::new(TEMPLATE_A, 1),
        1,
        Some(entity_bits(0, 0)),
        0,
        None,
        Vec::new(),
    ) {
        Err(SceneSegmentError::InvalidEntity(0)) => {}
        other => {
            return Err(fail(std::format!(
                "a zero-generation entity was not rejected: {other:?}"
            )));
        }
    }
    match SceneTreeSnapshot::new(
        SceneTreeKey::new(TEMPLATE_A, 1),
        1,
        None,
        2,
        None,
        vec![
            EntityBinding::new(entity_bits(1, 1), LocalInstanceId(1)),
            EntityBinding::new(entity_bits(0, 1), LocalInstanceId(2)),
        ],
    ) {
        Err(SceneSegmentError::NotCanonical) => {}
        other => {
            return Err(fail(std::format!(
                "unsorted bindings were not rejected: {other:?}"
            )));
        }
    }
    match SceneTreeSnapshot::new(
        SceneTreeKey::new(TEMPLATE_A, 1),
        1,
        None,
        2,
        None,
        vec![
            EntityBinding::new(entity_bits(0, 1), LocalInstanceId(1)),
            EntityBinding::new(entity_bits(0, 1), LocalInstanceId(2)),
        ],
    ) {
        Err(SceneSegmentError::EntityConflict(_)) => {}
        other => {
            return Err(fail(std::format!(
                "a duplicate binding was not rejected: {other:?}"
            )));
        }
    }
    match SceneTreeSnapshot::new(
        SceneTreeKey::new(TEMPLATE_A, 1),
        1,
        None,
        0,
        None,
        vec![EntityBinding::new(entity_bits(0, 1), LocalInstanceId(1))],
    ) {
        Err(SceneSegmentError::EntityMappingIncomplete { .. }) => {}
        other => {
            return Err(fail(std::format!(
                "an over-mapped tree was not rejected: {other:?}"
            )));
        }
    }
    match InstanceVariant::new(
        None,
        4,
        OverrideDelta::new(Vec::new()).map_err(delta_error)?,
    ) {
        Err(SceneSegmentError::InvalidTier(4)) => {}
        other => {
            return Err(fail(std::format!(
                "an out-of-range tier was not rejected: {other:?}"
            )));
        }
    }
    match InstanceVariant::new(
        None,
        0,
        OverrideDelta::single(FieldId(1), OverrideValue::Delete).map_err(delta_error)?,
    ) {
        Err(SceneSegmentError::DeleteOverride) => {}
        other => {
            return Err(fail(std::format!(
                "a deletion override was not rejected: {other:?}"
            )));
        }
    }
    match SceneGenerationExpectation::new(0, vec![(SECTOR_B, 1), (SECTOR_A, 1)], Vec::new()) {
        Err(SceneSegmentError::NotCanonical) => {}
        other => {
            return Err(fail(std::format!(
                "an unsorted generation expectation was not rejected: {other:?}"
            )));
        }
    }
    Ok(())
}
