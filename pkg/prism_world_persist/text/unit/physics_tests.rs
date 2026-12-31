//! Executable evidence for the physics-residency checkpoint segment.
//!
//! Every test here drives the real store against the real filesystem: the
//! generation files, the manifest, and the journal are files these tests write
//! and re-read, never in-memory stand-ins. The three properties the segment
//! exists for are proven end to end — byte-identical round trips, fail-closed
//! recovery to the previous complete generation, and a first tick that cannot
//! bounce because the contact cache came back empty.

use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::checkpoint::ManifestFields;
use crate::checkpoint::{encode_manifest, generation_path, manifest_path, write_atomic};
use crate::{
    checksum32, decode_archive, decode_physics_frame, encode_physics_frame, encode_scene_frame,
    encode_snapshot, ActorId, BodyKey, BodyMotion, BodySleep, CheckpointError, CheckpointFallback,
    CheckpointRollback, CheckpointStore, CheckpointedWorld, EntityBinding, FieldId,
    LocalInstanceId, LogicalClock, OverrideDelta, OverrideValue, PersistentId, PhysicsBody,
    PhysicsBudgetKind, PhysicsResidencySnapshot, PhysicsSegmentBudget, PhysicsSegmentError,
    SceneResidencySnapshot, SceneSegmentBudget, SceneTreeKey, SceneTreeSnapshot, SectorKey,
    SectorResidency, Snapshot, TemplateId, Transaction, TransactionId, WorldState,
};

/// Result of one test body.
type TestResult = Result<(), Box<dyn std::error::Error>>;

const TEMPLATE_A: TemplateId = TemplateId(0xA100_0000_0000_0000_0000_0000_0000_0001);
const SECTOR_A: SectorKey = SectorKey::new(0, 0, 0, 0);
/// Tree root entity, deliberately outside the binding set: the mapping a
/// physics body is checked against is the roots plus the bindings.
const ROOT: u64 = 0x9000_0000_0000_0001;
/// One tick of a 60 Hz simulation.
const STEP_SECONDS: f32 = 1.0 / 60.0;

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

/// Converts any crate error into a boxed test error.
fn convert<E: std::error::Error + Send + Sync + 'static>(error: E) -> io::Error {
    io::Error::other(error)
}

/// Converts a codec error, which carries no `std::error::Error` impl.
fn codec_error(error: crate::CodecError) -> io::Error {
    io::Error::other(std::format!("codec: {error:?}"))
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
            "prism-physics-{label}-{}-{nanos}-{counter}",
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
        generation_path(&self.base(), generation)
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

/// Entity id of the `index`-th body the scene binds.
fn bound_entity(index: u32) -> u64 {
    0x9000_0000_0000_0100 + u64::from(index)
}

fn transaction(id: u128, clock: u64, sequence: u64, value: i64) -> io::Result<Transaction> {
    let forward = OverrideDelta::single(FieldId(1), OverrideValue::Integer(value))
        .map_err(|error| io::Error::other(std::format!("invalid delta: {error:?}")))?;
    let inverse = OverrideDelta::single(FieldId(1), OverrideValue::Delete)
        .map_err(|error| io::Error::other(std::format!("invalid delta: {error:?}")))?;
    Transaction::new(
        TransactionId(id),
        ActorId(7),
        LogicalClock(clock),
        sequence,
        PersistentId(99),
        forward,
        inverse,
    )
    .map_err(|error| io::Error::other(std::format!("invalid transaction: {error:?}")))
}

/// Builds a scene that maps exactly `bodies` body entities.
fn scene(sequence: u64, bodies: u32) -> io::Result<SceneResidencySnapshot> {
    let mut bindings = Vec::new();
    for index in 0..bodies {
        bindings.push(EntityBinding::new(
            bound_entity(index),
            LocalInstanceId(u64::from(index) + 10),
        ));
    }
    let tree = SceneTreeSnapshot::new(
        SceneTreeKey::new(TEMPLATE_A, 1),
        sequence,
        Some(ROOT),
        bodies,
        None,
        bindings,
    )
    .map_err(convert)?;
    SceneResidencySnapshot::new(
        sequence,
        vec![SectorResidency::new(SECTOR_A, sequence)],
        vec![tree],
    )
    .map_err(convert)
}

/// One awake body at `position` moving at `velocity`.
fn body(
    entity: u64,
    position: [f32; 3],
    velocity: [f32; 3],
) -> Result<PhysicsBody, PhysicsSegmentError> {
    PhysicsBody::new(
        BodyKey::new(entity),
        BodyMotion::new(position, [0.0, 0.0, 0.0, 1.0], velocity, [0.0, 0.0, 0.0]),
        BodySleep::awake(),
    )
}

/// Two bodies in flight: a canonical, sorted, validated segment.
fn physics(sequence: u64, tick: u64) -> Result<PhysicsResidencySnapshot, PhysicsSegmentError> {
    PhysicsResidencySnapshot::new(
        sequence,
        tick,
        vec![
            body(bound_entity(0), [1.5, 0.0, -2.0], [12.0, 0.5, -3.0])?,
            body(bound_entity(1), [-0.25, 3.0, 0.5], [-4.0, 0.0, 7.5])?,
        ],
    )
}

/// Appends `count` transactions and commits one generation with all three frames.
fn world_without_physics(scratch: &Scratch, count: u64) -> io::Result<SceneResidencySnapshot> {
    let mut world = CheckpointedWorld::open(scratch.base(), scratch.journal()).map_err(convert)?;
    for index in 0..count {
        world
            .append(transaction(
                u128::from(index) + 1,
                index + 1,
                index,
                index as i64 * 10,
            )?)
            .map_err(convert)?;
    }
    let scene = scene(count, 2)?;
    world.checkpoint_with_scene(&scene).map_err(convert)?;
    drop(world);
    Ok(scene)
}

/// Builds two generations, both carrying the full physics runtime.
fn two_generations(
    scratch: &Scratch,
) -> io::Result<(PhysicsResidencySnapshot, PhysicsResidencySnapshot)> {
    let mut world = CheckpointedWorld::open(scratch.base(), scratch.journal()).map_err(convert)?;
    world.append(transaction(1, 1, 0, 10)?).map_err(convert)?;
    world.append(transaction(2, 2, 1, 20)?).map_err(convert)?;
    let first = physics(2, 120).map_err(convert)?;
    world
        .checkpoint_complete(&scene(2, 2)?, &first)
        .map_err(convert)?;
    world.append(transaction(3, 3, 2, 30)?).map_err(convert)?;
    let second = physics(3, 180).map_err(convert)?;
    world
        .checkpoint_complete(&scene(3, 2)?, &second)
        .map_err(convert)?;
    drop(world);
    Ok((first, second))
}

/// Writes generation 2 by hand with a valid manifest, so the decoder — not the
/// writer — is what rejects the physics frame.
fn write_generation_two(scratch: &Scratch, bytes: &[u8], sequence: u64) -> io::Result<()> {
    write_atomic(&scratch.generation_path(2), bytes)?;
    write_atomic(
        &manifest_path(&scratch.base()),
        &encode_manifest(ManifestFields {
            generation: 2,
            sequence,
            bytes_len: bytes.len() as u64,
            bytes_crc32: checksum32(bytes),
        }),
    )
}

#[test]
fn the_physics_segment_round_trips_byte_identically() -> TestResult {
    let expected = physics(4, 240).map_err(convert)?;
    let frame = encode_physics_frame(&expected, PhysicsSegmentBudget::DEFAULT).map_err(convert)?;
    let decoded = decode_physics_frame(&frame, PhysicsSegmentBudget::DEFAULT).map_err(convert)?;
    let (_, version) =
        crate::physics_codec::decode_physics_frame_versioned(&frame, PhysicsSegmentBudget::DEFAULT)
            .map_err(convert)?;
    check(decoded == expected, "the decoded segment changed a field")?;
    check(
        version.raw() == crate::FormatTag::Physics.current().raw(),
        "the decoded segment reported an unexpected version",
    )?;
    let reencoded =
        encode_physics_frame(&decoded, PhysicsSegmentBudget::DEFAULT).map_err(convert)?;
    check(
        reencoded == frame,
        "re-encoding a decoded physics segment was not byte-identical",
    )?;
    // magic (4) + version (2) + length (4) + sequence (8) + tick (8) + count (4)
    // + two 65-byte bodies + crc (4).
    check(
        frame.len() == 164,
        "the frame is not header + two 65-byte bodies + trailer",
    )?;
    Ok(())
}

#[test]
fn a_physics_segment_survives_a_real_reopen() -> TestResult {
    let scratch = Scratch::new("reopen")?;
    let (first, _) = two_generations(&scratch)?;
    let reopened = CheckpointedWorld::open(scratch.base(), scratch.journal()).map_err(convert)?;
    check(
        reopened.report().base_generation() == Some(2),
        "recovery did not start from the newest generation",
    )?;
    check(
        reopened.physics() == Some(&physics(3, 180).map_err(convert)?),
        "the recovered runtime is not the one generation 2 saved",
    )?;
    let restored = reopened
        .restore_physics()
        .map_err(convert)?
        .ok_or_else(|| fail("the recovered generation reported no physics runtime"))?;
    check(
        restored.tick() == 180,
        "the recovered tick was not preserved",
    )?;
    check(
        restored.sequence() == 3,
        "the recovered sequence was not preserved",
    )?;
    check(
        first.body_count() == 2,
        "the fixture no longer carries two bodies",
    )?;
    Ok(())
}

#[test]
fn a_generation_without_a_physics_segment_stays_readable() -> TestResult {
    let scratch = Scratch::new("legacy")?;
    let scene = world_without_physics(&scratch, 2)?;
    let bytes = fs::read(scratch.generation_path(1))?;
    check(
        !bytes.windows(4).any(|window| window == b"PWH1"),
        "a snapshot-and-scene generation still carries a physics segment",
    )?;
    let (_, _, consumed) = crate::codec::decode_snapshot_prefix(&bytes).map_err(codec_error)?;
    check(
        bytes.len()
            == consumed
                + encode_scene_frame(&scene, SceneSegmentBudget::DEFAULT)
                    .map_err(convert)?
                    .len(),
        "the legacy generation is no longer exactly snapshot + scene",
    )?;

    let reopened = CheckpointedWorld::open(scratch.base(), scratch.journal()).map_err(convert)?;
    check(
        reopened.physics().is_none(),
        "a pre-physics generation reported a runtime",
    )?;
    check(
        reopened.restore_physics().map_err(convert)?.is_none(),
        "a pre-physics generation restored a runtime",
    )?;
    check(
        reopened.scene() == Some(&scene),
        "the legacy generation lost its scene segment",
    )?;
    Ok(())
}

#[test]
fn a_body_the_scene_does_not_bind_falls_back_to_the_previous_generation() -> TestResult {
    let scratch = Scratch::new("unbound")?;
    let (first, _) = two_generations(&scratch)?;
    let mut bytes = encode_snapshot(&Snapshot::new(3, WorldState::new())).map_err(codec_error)?;
    bytes.extend_from_slice(
        &encode_scene_frame(&scene(3, 2)?, SceneSegmentBudget::DEFAULT).map_err(convert)?,
    );
    // A body whose entity the scene never binds: the segment's identity claim is
    // unprovable, so the generation must not be accepted.
    let unbound = PhysicsResidencySnapshot::new(
        3,
        180,
        vec![body(0xDEAD_BEEF, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])?],
    )
    .map_err(convert)?;
    bytes.extend_from_slice(
        &encode_physics_frame(&unbound, PhysicsSegmentBudget::DEFAULT).map_err(convert)?,
    );
    write_generation_two(&scratch, &bytes, 3)?;

    let store = CheckpointStore::new(scratch.base());
    let loaded = store
        .load()
        .map_err(convert)?
        .ok_or_else(|| fail("an unbound body made the checkpoint vanish"))?;
    check(
        loaded.generation() == 1,
        "an unbound body was accepted as the newest generation",
    )?;
    check(
        loaded.physics() == Some(&first),
        "the fallback generation did not restore the previous runtime",
    )?;
    check(
        loaded.rollback().map(CheckpointRollback::reason)
            == Some(CheckpointFallback::InvalidPhysicsSegment),
        "the unbound body was not classified as an invalid physics segment",
    )?;
    Ok(())
}

#[test]
fn a_physics_sequence_that_disagrees_with_the_scene_falls_back() -> TestResult {
    let scratch = Scratch::new("sequence")?;
    let (first, _) = two_generations(&scratch)?;
    let mut bytes = encode_snapshot(&Snapshot::new(3, WorldState::new())).map_err(codec_error)?;
    bytes.extend_from_slice(
        &encode_scene_frame(&scene(3, 2)?, SceneSegmentBudget::DEFAULT).map_err(convert)?,
    );
    bytes.extend_from_slice(
        &encode_physics_frame(
            &physics(5, 300).map_err(convert)?,
            PhysicsSegmentBudget::DEFAULT,
        )
        .map_err(convert)?,
    );
    write_generation_two(&scratch, &bytes, 3)?;

    let store = CheckpointStore::new(scratch.base());
    let loaded = store
        .load()
        .map_err(convert)?
        .ok_or_else(|| fail("a mis-sequenced segment made the checkpoint vanish"))?;
    check(
        loaded.generation() == 1,
        "a mis-sequenced physics segment was accepted",
    )?;
    check(
        loaded.physics() == Some(&first),
        "the fallback generation did not restore the previous runtime",
    )?;
    check(
        loaded.rollback().map(CheckpointRollback::reason)
            == Some(CheckpointFallback::PhysicsSequenceMismatch),
        "the sequence disagreement was not classified as a physics sequence mismatch",
    )?;
    Ok(())
}

#[test]
fn a_physics_segment_without_a_scene_segment_falls_back() -> TestResult {
    let scratch = Scratch::new("orphan")?;
    let (first, _) = two_generations(&scratch)?;
    let mut bytes = encode_snapshot(&Snapshot::new(3, WorldState::new())).map_err(codec_error)?;
    bytes.extend_from_slice(
        &encode_physics_frame(
            &physics(3, 180).map_err(convert)?,
            PhysicsSegmentBudget::DEFAULT,
        )
        .map_err(convert)?,
    );
    write_generation_two(&scratch, &bytes, 3)?;

    let store = CheckpointStore::new(scratch.base());
    let loaded = store
        .load()
        .map_err(convert)?
        .ok_or_else(|| fail("an orphan segment made the checkpoint vanish"))?;
    check(
        loaded.generation() == 1,
        "a physics segment without its scene was accepted",
    )?;
    check(
        loaded.physics() == Some(&first),
        "the fallback generation did not restore the previous runtime",
    )?;
    check(
        loaded.rollback().map(CheckpointRollback::reason)
            == Some(CheckpointFallback::InvalidPhysicsSegment),
        "an orphan segment was not classified as an invalid physics segment",
    )?;
    Ok(())
}

#[test]
fn a_physics_segment_without_a_scene_segment_is_refused_before_any_write() -> TestResult {
    let scratch = Scratch::new("scene-required")?;
    let store = CheckpointStore::new(scratch.nested_base());
    let snapshot = Snapshot::new(2, WorldState::new());
    match store.save_complete(&snapshot, None, Some(&physics(2, 120).map_err(convert)?)) {
        Err(CheckpointError::Physics(PhysicsSegmentError::SceneRequired)) => {}
        other => {
            return Err(fail(std::format!(
                "an orphan physics segment was not refused: {other:?}"
            )));
        }
    }
    check(
        !scratch.nested_parent().exists(),
        "a refused save created the checkpoint directory",
    )?;
    check(scratch.is_empty()?, "a refused save wrote anything")?;
    Ok(())
}

#[test]
fn each_physics_budget_shrunk_by_one_is_rejected_without_writing() -> TestResult {
    let snapshot = Snapshot::new(2, WorldState::new());
    let scene = scene(2, 2)?;
    let physics = physics(2, 120).map_err(convert)?;
    let frame_len = encode_physics_frame(&physics, PhysicsSegmentBudget::DEFAULT)
        .map_err(convert)?
        .len() as u64;
    let bodies = physics.body_count();
    let work = physics.work();
    check(bodies == 2, "the fixture no longer has two bodies")?;
    check(work == 18, "the fixture work is not 2 bodies x 9 units")?;

    let cases = [
        (
            PhysicsSegmentBudget::new(bodies - 1, frame_len, work),
            PhysicsBudgetKind::Bodies,
        ),
        (
            PhysicsSegmentBudget::new(bodies, frame_len - 1, work),
            PhysicsBudgetKind::Bytes,
        ),
        (
            PhysicsSegmentBudget::new(bodies, frame_len, work - 1),
            PhysicsBudgetKind::CheckWork,
        ),
    ];
    for (budget, kind) in cases {
        let scratch = Scratch::new("budget")?;
        let store = CheckpointStore::new(scratch.nested_base()).with_physics_budget(budget);
        match store.save_complete(&snapshot, Some(&scene), Some(&physics)) {
            Err(CheckpointError::Physics(PhysicsSegmentError::BudgetExceeded {
                kind: found,
                ..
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
            store.load().map_err(convert)?.is_none(),
            "an over-budget save left a loadable checkpoint behind",
        )?;
    }

    let scratch = Scratch::new("budget-exact")?;
    let store = CheckpointStore::new(scratch.base())
        .with_physics_budget(PhysicsSegmentBudget::new(bodies, frame_len, work));
    let generation = store
        .save_complete(&snapshot, Some(&scene), Some(&physics))
        .map_err(convert)?;
    check(generation == 1, "the exact-budget save did not commit")?;
    let loaded = store
        .load()
        .map_err(convert)?
        .ok_or_else(|| fail("the exact-budget checkpoint did not load"))?;
    check(
        loaded.physics() == Some(&physics),
        "the exact-budget round trip changed the physics segment",
    )?;
    Ok(())
}

#[test]
fn every_truncation_inside_the_physics_segment_falls_back_to_the_previous_generation() -> TestResult
{
    let scratch = Scratch::new("truncate")?;
    let (first, second) = two_generations(&scratch)?;
    let pristine = fs::read(scratch.generation_path(2))?;
    let segment = encode_physics_frame(&second, PhysicsSegmentBudget::DEFAULT).map_err(convert)?;
    check(
        pristine.len() > segment.len(),
        "generation holds no snapshot frame",
    )?;
    let segment_start = pristine.len() - segment.len();
    check(
        &pristine[segment_start..] == segment.as_slice(),
        "the physics segment is not the file tail",
    )?;

    let store = CheckpointStore::new(scratch.base());
    let mut checked = 0_u64;
    for cut in segment_start..pristine.len() {
        fs::write(scratch.generation_path(2), &pristine[..cut])?;
        let loaded = store
            .load()
            .map_err(convert)?
            .ok_or_else(|| fail("a damaged generation made the checkpoint vanish"))?;
        check(
            loaded.generation() == 1,
            "a truncated physics segment was accepted as the newest generation",
        )?;
        check(
            loaded.physics() == Some(&first),
            "the fallback generation did not restore the previous runtime",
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
        "not every truncation offset of the physics segment was exercised",
    )?;
    Ok(())
}

#[test]
fn every_bit_flip_inside_the_physics_segment_falls_back_to_the_previous_generation() -> TestResult {
    let scratch = Scratch::new("bitflip")?;
    let (first, second) = two_generations(&scratch)?;
    let pristine = fs::read(scratch.generation_path(2))?;
    let segment = encode_physics_frame(&second, PhysicsSegmentBudget::DEFAULT).map_err(convert)?;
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
                .map_err(convert)?
                .ok_or_else(|| fail("a bit flip made the checkpoint vanish"))?;
            check(
                loaded.generation() == 1,
                "a bit-flipped physics segment was accepted as the newest generation",
            )?;
            check(
                loaded.physics() == Some(&first),
                "the fallback generation did not restore the previous runtime",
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
        "not every bit of the physics segment was flipped",
    )?;
    Ok(())
}

#[test]
fn the_restored_first_tick_cannot_bounce_though_the_contact_cache_is_empty() -> TestResult {
    let scratch = Scratch::new("first-tick")?;
    let (_, second) = two_generations(&scratch)?;
    let reopened = CheckpointedWorld::open(scratch.base(), scratch.journal()).map_err(convert)?;
    let restored = reopened
        .restore_physics()
        .map_err(convert)?
        .ok_or_else(|| fail("the newest generation lost its runtime"))?;

    let continuity = restored.compare_to_saved(&second).map_err(convert)?;
    check(
        continuity.is_exact(),
        "the restored runtime is not the runtime that was saved",
    )?;
    check(
        continuity.max_position_delta_m() == 0.0
            && continuity.max_orientation_delta() == 0.0
            && continuity.max_linear_velocity_delta_m_s() == 0.0
            && continuity.max_angular_velocity_delta_rad_s() == 0.0,
        "a pose or velocity component changed across the round trip",
    )?;
    check(
        continuity.missing_bodies() == 0 && continuity.extra_bodies() == 0,
        "a body was lost or invented",
    )?;
    check(
        continuity.tick_delta() == 0 && continuity.sequence_delta() == 0,
        "the tick or the sequence moved across the round trip",
    )?;

    // The evidence against a first-frame bounce: with an empty contact cache the
    // first tick can only integrate the velocity that came back, so the body
    // travels at most `speed * step` before any contact is re-solved.
    let bound = continuity.first_step_travel_bound_m(STEP_SECONDS);
    let fastest = (12.0_f32 * 12.0 + 0.5 * 0.5 + 3.0 * 3.0).sqrt();
    check(
        (bound - fastest * STEP_SECONDS).abs() < 1.0e-6,
        "the first-step bound is not the restored speed times the step",
    )?;
    check(
        bound < 1.0,
        "one restored tick could travel more than a metre, so the bound proves nothing",
    )?;

    // The contrast: a body that restarted from its authored pose would reopen a
    // gap of metres in the same instant. That gap is what the segment removes.
    let authored = [0.0_f32, 0.0, 0.0];
    let saved = restored
        .body(BodyKey::new(bound_entity(0)))
        .ok_or_else(|| fail("the first body was not restored"))?;
    let position = saved.motion().position();
    let x = position[0] - authored[0];
    let y = position[1] - authored[1];
    let z = position[2] - authored[2];
    let gap = (x * x + y * y + z * z).sqrt();
    check(
        gap > 2.0 && gap > bound * 10.0,
        "the reset baseline is not distinguishable from the restored state",
    )?;
    Ok(())
}

#[test]
fn two_opens_of_the_same_state_encode_identical_bytes() -> TestResult {
    let first = Scratch::new("determinism-a")?;
    let second = Scratch::new("determinism-b")?;
    let left = world_without_physics(&first, 3)?;
    let right = world_without_physics(&second, 3)?;
    check(left == right, "the two scenes differ")?;
    let left_bytes = fs::read(first.generation_path(1))?;
    let right_bytes = fs::read(second.generation_path(1))?;
    check(
        left_bytes == right_bytes,
        "two identical runs encoded different generation bytes",
    )?;
    let left_manifest = fs::read(manifest_path(&first.base()))?;
    let right_manifest = fs::read(manifest_path(&second.base()))?;
    check(
        left_manifest == right_manifest,
        "two identical runs encoded different manifests",
    )?;

    // And the physics frame itself is a pure function of the runtime state.
    let physics = physics(3, 180).map_err(convert)?;
    let once = encode_physics_frame(&physics, PhysicsSegmentBudget::DEFAULT).map_err(convert)?;
    let twice = encode_physics_frame(&physics, PhysicsSegmentBudget::DEFAULT).map_err(convert)?;
    check(once == twice, "encoding the same runtime twice differed")?;
    Ok(())
}

#[test]
fn a_body_that_cannot_be_true_is_rejected_at_construction() -> TestResult {
    let entity = bound_entity(0);
    let awake = BodySleep::awake();
    let rest = [0.0_f32, 0.0, 0.0];

    match PhysicsBody::new(
        BodyKey::new(entity),
        BodyMotion::new([f32::NAN, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], rest, rest),
        awake,
    ) {
        Err(PhysicsSegmentError::NonFiniteBody { entity: found }) if found == entity => {}
        other => {
            return Err(fail(std::format!(
                "a non-finite pose was accepted: {other:?}"
            )))
        }
    }
    match PhysicsBody::new(
        BodyKey::new(entity),
        BodyMotion::new(rest, [0.0, 0.0, 0.0, 0.0], rest, rest),
        awake,
    ) {
        Err(PhysicsSegmentError::NonUnitQuaternion { entity: found }) if found == entity => {}
        other => {
            return Err(fail(std::format!(
                "a zero quaternion was accepted: {other:?}"
            )));
        }
    }
    match PhysicsBody::new(
        BodyKey::new(entity),
        BodyMotion::new(rest, [0.0, 0.0, 0.0, 1.0], [20_000.0, 0.0, 0.0], rest),
        awake,
    ) {
        Err(PhysicsSegmentError::VelocityExceeded { entity: found, .. }) if found == entity => {}
        other => {
            return Err(fail(std::format!(
                "an out-of-bounds velocity was accepted: {other:?}"
            )));
        }
    }
    match PhysicsBody::new(
        BodyKey::new(entity),
        BodyMotion::new(rest, [0.0, 0.0, 0.0, 1.0], [5.0, 0.0, 0.0], rest),
        BodySleep::asleep(4),
    ) {
        Err(PhysicsSegmentError::SleepInconsistent { entity: found }) if found == entity => {}
        other => {
            return Err(fail(std::format!(
                "a moving sleeping body was accepted: {other:?}"
            )));
        }
    }
    match PhysicsBody::new(
        BodyKey::new(entity),
        BodyMotion::new(rest, [0.0, 0.0, 0.0, 1.0], rest, rest),
        BodySleep::asleep(0),
    ) {
        Err(PhysicsSegmentError::SleepInconsistent { .. }) => {}
        other => {
            return Err(fail(std::format!(
                "a sleeping body with no quiet tick was accepted: {other:?}"
            )));
        }
    }
    match PhysicsBody::new(
        BodyKey::new(0),
        BodyMotion::new(rest, [0.0, 0.0, 0.0, 1.0], rest, rest),
        awake,
    ) {
        Err(PhysicsSegmentError::InvalidEntity(0)) => {}
        other => {
            return Err(fail(std::format!(
                "the zero entity was accepted: {other:?}"
            )))
        }
    }
    Ok(())
}

#[test]
fn a_non_canonical_or_duplicated_body_set_is_rejected_at_construction() -> TestResult {
    let low = body(bound_entity(0), [0.0, 0.0, 0.0], [0.0; 3])?;
    let high = body(bound_entity(1), [0.0, 0.0, 0.0], [0.0; 3])?;
    match PhysicsResidencySnapshot::new(0, 0, vec![high, low]) {
        Err(PhysicsSegmentError::NotCanonical) => {}
        other => {
            return Err(fail(std::format!(
                "an unsorted body set was accepted: {other:?}"
            )));
        }
    }
    match PhysicsResidencySnapshot::new(0, 0, vec![low, low]) {
        Err(PhysicsSegmentError::DuplicateBody { .. }) => {}
        other => {
            return Err(fail(std::format!(
                "a duplicated body was accepted: {other:?}"
            )));
        }
    }
    Ok(())
}

#[test]
fn a_stale_runtime_is_reported_instead_of_pretended_away() -> TestResult {
    let scratch = Scratch::new("stale")?;
    let (first, _) = two_generations(&scratch)?;
    match first.restore(3) {
        Err(PhysicsSegmentError::StaleSequence {
            found: 2,
            expected: 3,
        }) => {}
        other => {
            return Err(fail(std::format!(
                "a stale runtime was not reported: {other:?}"
            )));
        }
    }
    match first.restore(1) {
        Err(PhysicsSegmentError::SequenceMismatch {
            physics: 2,
            checkpoint: 1,
        }) => {}
        other => {
            return Err(fail(std::format!(
                "a runtime from the future was not reported: {other:?}"
            )));
        }
    }
    Ok(())
}

#[test]
fn an_empty_runtime_round_trips_and_still_requires_its_scene() -> TestResult {
    let scratch = Scratch::new("empty")?;
    let mut world = CheckpointedWorld::open(scratch.base(), scratch.journal()).map_err(convert)?;
    world.append(transaction(1, 1, 0, 10)?).map_err(convert)?;
    let empty = PhysicsResidencySnapshot::empty(1, 60);
    world
        .checkpoint_complete(&scene(1, 2)?, &empty)
        .map_err(convert)?;
    drop(world);

    let reopened = CheckpointedWorld::open(scratch.base(), scratch.journal()).map_err(convert)?;
    check(
        reopened.physics() == Some(&empty),
        "an empty runtime did not survive the reopen",
    )?;
    check(
        reopened
            .restore_physics()
            .map_err(convert)?
            .ok_or_else(|| fail("an empty runtime did not restore"))?
            .bodies()
            .is_empty(),
        "an empty runtime came back with bodies",
    )?;
    Ok(())
}

#[test]
fn decode_archive_reports_the_frame_pair_it_found() -> TestResult {
    let snapshot = Snapshot::new(2, WorldState::new());
    let scene = scene(2, 2)?;
    let physics = physics(2, 120).map_err(convert)?;
    let mut bytes = encode_snapshot(&snapshot).map_err(codec_error)?;
    bytes.extend_from_slice(
        &encode_scene_frame(&scene, SceneSegmentBudget::DEFAULT).map_err(convert)?,
    );
    bytes.extend_from_slice(
        &encode_physics_frame(&physics, PhysicsSegmentBudget::DEFAULT).map_err(convert)?,
    );

    let bundle = decode_archive(
        &bytes,
        SceneSegmentBudget::DEFAULT,
        PhysicsSegmentBudget::DEFAULT,
    )
    .map_err(convert)?;
    check(
        bundle.scene() == Some(&scene),
        "the archive bundle lost the scene segment",
    )?;
    check(
        bundle.physics() == Some(&physics),
        "the archive bundle lost the physics segment",
    )?;
    let (_, _, decoded) = bundle.into_all();
    check(
        decoded == Some(physics),
        "the archive bundle did not hand back the runtime",
    )?;
    Ok(())
}
