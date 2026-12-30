//! Evidence for incremental checkpoint generations.
//!
//! Each test below is an executable claim about the delta encoding: the frame
//! round-trips, a chain replays to exactly the bytes of a complete generation,
//! compaction is byte-identical to a direct complete write, the four budgets
//! fail closed, a missing base is reported instead of masked, and a directory
//! written before deltas existed still restores.

use crate::{
    encode_snapshot, state_hash, CheckpointError, CheckpointFallback, CheckpointStore, DeltaBudget,
    FieldId, FieldOverride, OverrideDelta, OverrideValue, PersistentId, Snapshot, SnapshotDelta,
    SnapshotDeltaError, WorldState, DELTA_MAGIC, MAX_DELTA_BYTES, MAX_DELTA_DECODE_WORK,
    MAX_DELTA_RECOVERY_BYTES,
};
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Objects and fields each synthetic state holds.
const OBJECTS: u128 = 40;
/// Fields written per object.
const FIELDS: u64 = 6;
/// Modulus that decides which fields change between two rounds.
const CHURN: u64 = 37;
/// Marker of a complete generation, which the pre-delta format wrote too.
const FULL_MARKER: [u8; 4] = *b"PWP1";
/// Generations retained by a store that writes complete generations only.
const FULL_WINDOW: usize = 2;

static SCRATCH_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A throw-away checkpoint directory that removes itself when the test ends.
struct Scratch {
    path: PathBuf,
}

impl Scratch {
    fn new(label: &str) -> Result<Self, Box<dyn Error>> {
        let counter = SCRATCH_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "prism-delta-{}-{counter}-{label}",
            std::process::id()
        ));
        if path.exists() {
            fs::remove_dir_all(&path)?;
        }
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn base(&self) -> PathBuf {
        self.path.join("world.ckpt")
    }

    fn generation(&self, generation: u64) -> PathBuf {
        self.path.join(format!("world.ckpt.g{generation}"))
    }

    fn names(&self) -> Result<Vec<String>, Box<dyn Error>> {
        let mut names = Vec::new();
        for entry in fs::read_dir(&self.path)? {
            names.push(entry?.file_name().to_string_lossy().into_owned());
        }
        names.sort();
        Ok(names)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Builds a deterministic state whose fields mostly stay put between rounds, so
/// a delta of it is far smaller than a complete generation.
fn world(round: u64) -> Result<WorldState, Box<dyn Error>> {
    let mut state = WorldState::new();
    for object in 0..OBJECTS {
        let mut changes = Vec::new();
        for field in 0..FIELDS {
            let touched = (object as u64 * FIELDS + field) % CHURN == round % CHURN;
            let value = if touched {
                OverrideValue::Integer(round as i64 * 1_000 + field as i64)
            } else {
                OverrideValue::Integer(field as i64 * 11)
            };
            changes.push(FieldOverride {
                field: FieldId(field),
                value,
            });
        }
        state.apply_delta(
            PersistentId(object),
            &OverrideDelta::new(changes).map_err(|error| format!("{error:?}"))?,
        );
    }
    Ok(state)
}

/// Reads the leading four bytes that tell a complete generation from a delta.
fn marker(path: &Path) -> Result<[u8; 4], Box<dyn Error>> {
    let bytes = fs::read(path)?;
    let head = bytes
        .get(..4)
        .ok_or("a generation file is shorter than its magic")?;
    let mut marker = [0u8; 4];
    marker.copy_from_slice(head);
    Ok(marker)
}

/// A store that only ever writes complete generations, like the pre-delta format.
fn complete_only(base: impl Into<PathBuf>) -> CheckpointStore {
    CheckpointStore::new(base).with_delta_budget(DeltaBudget::default_limits().with_max_chain(0))
}

/// Invariant: a delta frame survives an encode/decode round trip with both state
/// hashes intact, replays onto its base, and rejects a corrupted frame.
#[test]
fn delta_frames_round_trip_and_reject_corruption() -> Result<(), Box<dyn Error>> {
    let base = Snapshot::new(4, world(1)?);
    let target = Snapshot::new(5, world(2)?);
    let delta = SnapshotDelta::between(1, &base, &target)?;
    assert!(delta.change_count() > 0, "the target differs from its base");
    assert!(!delta.is_empty());

    let bytes = delta.encode()?;
    assert_eq!(bytes.get(..4), Some(&DELTA_MAGIC[..]));
    let decoded = SnapshotDelta::decode(&bytes)?;
    assert_eq!(decoded, delta);
    assert_eq!(decoded.base_generation(), 1);
    assert_eq!(decoded.base_sequence(), base.sequence());
    assert_eq!(decoded.target_sequence(), target.sequence());
    assert_eq!(decoded.base_state_hash(), state_hash(base.state())?);
    assert_eq!(decoded.target_state_hash(), state_hash(target.state())?);
    assert_eq!(&decoded.replay(base.state())?, target.state());

    // An unchanged state still has a well-formed, empty delta.
    let empty = SnapshotDelta::between(2, &base, &Snapshot::new(9, base.state().clone()))?;
    assert!(empty.is_empty());
    assert_eq!(empty.change_count(), 0);
    assert_eq!(&empty.replay(base.state())?, base.state());

    // Generation zero is not a base, and a target cannot cover fewer sequences
    // than the base it was diffed against.
    assert!(matches!(
        SnapshotDelta::between(0, &base, &target),
        Err(SnapshotDeltaError::InvalidBaseGeneration(0))
    ));
    assert!(matches!(
        SnapshotDelta::between(1, &target, &base),
        Err(SnapshotDeltaError::SequenceRegression { base: 5, target: 4 })
    ));

    let mut wrong_magic = bytes.clone();
    wrong_magic[0] = b'X';
    assert!(matches!(
        SnapshotDelta::decode(&wrong_magic),
        Err(SnapshotDeltaError::InvalidMagic)
    ));

    let mut flipped = bytes.clone();
    let last = flipped.len() - 1;
    flipped[last] ^= 0xff;
    assert!(matches!(
        SnapshotDelta::decode(&flipped),
        Err(SnapshotDeltaError::ChecksumMismatch { .. })
    ));

    let truncated = bytes
        .get(..bytes.len() - 1)
        .ok_or("the frame is not empty")?;
    assert!(SnapshotDelta::decode(truncated).is_err());

    let mut extended = bytes.clone();
    extended.push(0);
    assert!(SnapshotDelta::decode(&extended).is_err());
    Ok(())
}

/// Invariant: a chain of deltas replays to exactly the snapshot a directory of
/// complete generations restores, byte for byte.
#[test]
fn a_delta_chain_replays_to_the_bytes_of_complete_generations() -> Result<(), Box<dyn Error>> {
    let incremental = Scratch::new("replay-delta")?;
    let complete = Scratch::new("replay-full")?;
    let delta_store = CheckpointStore::new(incremental.base());
    let full_store = complete_only(complete.base());

    let mut newest = None;
    for round in 1..=4u64 {
        let snapshot = Snapshot::new(round, world(round)?);
        assert_eq!(delta_store.save(&snapshot)?, round);
        full_store.save(&snapshot)?;
        newest = Some(snapshot);
    }

    assert_eq!(marker(&incremental.generation(1))?, FULL_MARKER);
    for generation in 2..=4u64 {
        assert_eq!(
            marker(&incremental.generation(generation))?,
            DELTA_MAGIC,
            "generation {generation} records only a difference"
        );
    }

    let replayed = delta_store
        .load()?
        .ok_or("the delta directory holds a checkpoint")?;
    let direct = full_store
        .load()?
        .ok_or("the complete directory holds a checkpoint")?;
    assert_eq!(replayed.generation(), 4);
    assert_eq!(replayed.rollback(), None);
    assert_eq!(replayed.snapshot(), direct.snapshot());
    assert_eq!(
        encode_snapshot(replayed.snapshot()).map_err(|error| format!("{error:?}"))?,
        encode_snapshot(direct.snapshot()).map_err(|error| format!("{error:?}"))?,
        "a replayed chain encodes to the same bytes as a complete generation"
    );
    assert_eq!(Some(replayed.snapshot()), newest.as_ref());
    Ok(())
}

/// Invariant: compaction folds a chain into one complete generation whose bytes
/// are identical to writing that same snapshot directly.
#[test]
fn compaction_writes_the_same_bytes_as_a_complete_generation() -> Result<(), Box<dyn Error>> {
    let chain = Scratch::new("compact-chain")?;
    let direct = Scratch::new("compact-direct")?;
    let store = CheckpointStore::new(chain.base());
    for round in 1..=3u64 {
        store.save(&Snapshot::new(round, world(round)?))?;
    }
    let generation = store.compact()?.ok_or("a chain exists to compact")?;
    assert_eq!(generation, 4);

    let direct_store = complete_only(direct.base());
    direct_store.save(&Snapshot::new(3, world(3)?))?;

    let folded = fs::read(chain.generation(generation))?;
    let written = fs::read(direct.generation(1))?;
    assert_eq!(
        folded, written,
        "compaction must not depend on how the chain was built"
    );
    assert_eq!(marker(&chain.generation(generation))?, FULL_MARKER);

    let names = chain.names()?;
    let generations = names
        .iter()
        .filter(|name| name.starts_with("world.ckpt.g"))
        .count();
    assert_eq!(
        generations, 1,
        "compaction leaves only the folded generation: {names:?}"
    );

    let loaded = store.load()?.ok_or("the folded checkpoint")?;
    assert_eq!(loaded.generation(), 4);
    assert_eq!(loaded.rollback(), None);
    assert_eq!(loaded.snapshot().state(), &world(3)?);

    // rebuild folds and reloads through the same path
    let rebuilt = store.rebuild()?.ok_or("the rebuilt checkpoint")?;
    assert_eq!(rebuilt.generation(), 5);
    assert_eq!(rebuilt.rollback(), None);
    assert_eq!(rebuilt.snapshot().state(), &world(3)?);
    Ok(())
}

/// Evidence: total bytes written for six generations, incremental versus
/// complete.
#[test]
fn write_amplification_after_six_generations() -> Result<(), Box<dyn Error>> {
    let incremental = Scratch::new("amp-delta")?;
    let complete = Scratch::new("amp-full")?;
    let delta_store = CheckpointStore::new(incremental.base());
    let full_store = complete_only(complete.base());

    let mut delta_sizes = Vec::new();
    let mut full_sizes = Vec::new();
    for round in 1..=6u64 {
        let snapshot = Snapshot::new(round, world(round)?);
        let generation = delta_store.save(&snapshot)?;
        delta_sizes.push(fs::metadata(incremental.generation(generation))?.len());
        let generation = full_store.save(&snapshot)?;
        full_sizes.push(fs::metadata(complete.generation(generation))?.len());
    }

    // The first generation of both stores is complete, so they are equal.
    assert_eq!(delta_sizes.first(), full_sizes.first());
    for (index, (delta, full)) in delta_sizes.iter().zip(full_sizes.iter()).enumerate() {
        if index == 0 {
            continue;
        }
        assert!(
            delta * 8 < *full,
            "generation {}: {delta} delta bytes versus {full} complete bytes",
            index + 1
        );
    }

    let delta_total: u64 = delta_sizes.iter().sum();
    let full_total: u64 = full_sizes.iter().sum();
    // Each snapshot frame carries the explicit format version (two bytes) from
    // version 2 on, so the complete first generation is two bytes larger than
    // the version-1 layout this number was first measured at.
    assert_eq!(delta_total, 7_202);
    // Six complete generations, each two bytes larger than the version-1 layout.
    assert_eq!(full_total, 29_442);
    Ok(())
}

/// Invariant: once the chain reaches `max_delta_chain`, the next save writes a
/// complete generation instead of another link.
#[test]
fn the_chain_limit_forces_a_complete_generation() -> Result<(), Box<dyn Error>> {
    let scratch = Scratch::new("chain-limit")?;
    let store = CheckpointStore::new(scratch.base()).with_delta_budget(DeltaBudget::new(
        2,
        MAX_DELTA_BYTES,
        MAX_DELTA_DECODE_WORK,
        MAX_DELTA_RECOVERY_BYTES,
    ));
    let mut markers = Vec::new();
    for round in 1..=5u64 {
        let generation = store.save(&Snapshot::new(round, world(round)?))?;
        assert_eq!(generation, round);
        // Read the marker while the generation is still the newest one: pruning
        // drops it as soon as a later generation no longer needs it.
        markers.push(marker(&scratch.generation(generation))?);
    }

    // g1 is complete, g2 and g3 extend it, and g4 has to break the chain
    // because g3 already sits two links away from g1.
    let expected = [
        FULL_MARKER,
        DELTA_MAGIC,
        DELTA_MAGIC,
        FULL_MARKER,
        DELTA_MAGIC,
    ];
    for (index, (got, want)) in markers.iter().zip(expected.iter()).enumerate() {
        assert_eq!(got, want, "generation {} is {want:?}", index + 1);
    }

    let loaded = store.load()?.ok_or("the chained checkpoint")?;
    assert_eq!(loaded.generation(), 5);
    assert_eq!(loaded.rollback(), None);
    assert_eq!(loaded.snapshot().state(), &world(5)?);
    Ok(())
}

/// Invariant: a delta whose base file is gone is a hard error, never a silent
/// fallback to an older or empty state.
#[test]
fn a_delta_without_its_base_is_a_hard_error() -> Result<(), Box<dyn Error>> {
    let scratch = Scratch::new("missing-base")?;
    let store = CheckpointStore::new(scratch.base());
    store.save(&Snapshot::new(1, world(1)?))?;
    store.save(&Snapshot::new(2, world(2)?))?;
    assert_eq!(marker(&scratch.generation(2))?, DELTA_MAGIC);

    fs::remove_file(scratch.generation(1))?;
    match store.load() {
        Err(CheckpointError::Delta(SnapshotDeltaError::MissingBase { generation })) => {
            assert_eq!(generation, 1);
        }
        Err(error) => return Err(format!("expected MissingBase, got {error:?}").into()),
        Ok(other) => return Err(format!("expected MissingBase, got {other:?}").into()),
    }
    Ok(())
}

/// Invariant: a delta torn in the middle of its frame falls back to the previous
/// complete generation with exactly that generation's state.
#[test]
fn a_torn_delta_falls_back_to_the_previous_generation() -> Result<(), Box<dyn Error>> {
    let scratch = Scratch::new("torn-delta")?;
    let store = CheckpointStore::new(scratch.base());
    for round in 1..=3u64 {
        store.save(&Snapshot::new(round, world(round)?))?;
    }

    let path = scratch.generation(3);
    let bytes = fs::read(&path)?;
    let cut = bytes
        .get(..bytes.len() / 2)
        .ok_or("a generation file is not empty")?
        .to_vec();
    drop(bytes);
    fs::write(&path, &cut)?;

    let loaded = store.load()?.ok_or("the previous generation survives")?;
    assert_eq!(loaded.generation(), 2);
    let rollback = loaded.rollback().ok_or("the torn generation was skipped")?;
    assert_eq!(rollback.reason(), CheckpointFallback::LengthMismatch);
    assert_eq!(rollback.skipped_generations(), 1);
    assert_eq!(loaded.snapshot().state(), &world(2)?);

    // A torn file that was never committed cannot displace the committed one.
    let uncommitted = Scratch::new("torn-delta-uncommitted")?;
    let store = CheckpointStore::new(uncommitted.base());
    store.save(&Snapshot::new(1, world(1)?))?;
    store.save(&Snapshot::new(2, world(2)?))?;
    let bytes = fs::read(uncommitted.generation(2))?;
    let half = bytes
        .get(..bytes.len() / 2)
        .ok_or("a generation file is not empty")?
        .to_vec();
    fs::write(uncommitted.generation(3), &half)?;

    let loaded = store.load()?.ok_or("the committed generation survives")?;
    assert_eq!(loaded.generation(), 2);
    assert_eq!(loaded.rollback(), None);
    assert_eq!(loaded.snapshot().state(), &world(2)?);
    Ok(())
}

/// Invariant: a delta whose bytes were corrupted after commit is rejected by the
/// manifest checksum and the previous generation is used instead.
#[test]
fn a_corrupted_delta_falls_back_to_the_previous_generation() -> Result<(), Box<dyn Error>> {
    let scratch = Scratch::new("flipped-delta")?;
    let store = CheckpointStore::new(scratch.base());
    for round in 1..=3u64 {
        store.save(&Snapshot::new(round, world(round)?))?;
    }

    let path = scratch.generation(3);
    let mut bytes = fs::read(&path)?;
    let victim = bytes.len() / 2;
    let byte = bytes
        .get_mut(victim)
        .ok_or("a generation file is not empty")?;
    *byte ^= 0x01;
    fs::write(&path, &bytes)?;

    let loaded = store.load()?.ok_or("the previous generation survives")?;
    assert_eq!(loaded.generation(), 2);
    let rollback = loaded
        .rollback()
        .ok_or("the corrupted generation was skipped")?;
    assert_eq!(rollback.reason(), CheckpointFallback::ChecksumMismatch);
    assert_eq!(rollback.skipped_generations(), 1);
    assert_eq!(loaded.snapshot().state(), &world(2)?);
    Ok(())
}

/// Invariant: the delta byte budget, one byte short of the encoded frame, is
/// refused before the directory changes; a budget of exactly the frame length
/// accepts it.
#[test]
fn the_delta_byte_budget_rejects_before_anything_is_written() -> Result<(), Box<dyn Error>> {
    let scratch = Scratch::new("budget-delta-bytes")?;
    let store = CheckpointStore::new(scratch.base());
    assert_eq!(store.save(&Snapshot::new(1, world(1)?))?, 1);

    let delta = SnapshotDelta::between(
        1,
        &Snapshot::new(1, world(1)?),
        &Snapshot::new(2, world(2)?),
    )?;
    let frame_len = delta.encode()?.len() as u64;
    let before = scratch.names()?;

    let narrow = CheckpointStore::new(scratch.base())
        .with_delta_budget(DeltaBudget::default_limits().with_max_bytes(frame_len - 1));
    match narrow.save(&Snapshot::new(2, world(2)?)) {
        Err(CheckpointError::Delta(SnapshotDeltaError::DeltaTooLarge { bytes, max })) => {
            assert_eq!(bytes, frame_len);
            assert_eq!(max, frame_len - 1);
        }
        Err(error) => return Err(format!("expected DeltaTooLarge, got {error:?}").into()),
        Ok(generation) => {
            return Err(format!("expected DeltaTooLarge, wrote generation {generation}").into());
        }
    }
    assert_eq!(
        scratch.names()?,
        before,
        "a rejected save leaves no file, no manifest and no temporary behind"
    );

    // The budget is inclusive, so the same frame fits exactly and stays
    // incremental instead of degrading to a complete generation.
    let exact = CheckpointStore::new(scratch.base())
        .with_delta_budget(DeltaBudget::default_limits().with_max_bytes(frame_len));
    assert_eq!(exact.save(&Snapshot::new(2, world(2)?))?, 2);
    assert_eq!(marker(&scratch.generation(2))?, DELTA_MAGIC);
    Ok(())
}

/// Invariant: the chain length budget rejects recovery of a chain longer than it
/// allows.
#[test]
fn the_chain_budget_rejects_recovery() -> Result<(), Box<dyn Error>> {
    let scratch = Scratch::new("budget-chain")?;
    let store = CheckpointStore::new(scratch.base());
    for round in 1..=3u64 {
        store.save(&Snapshot::new(round, world(round)?))?;
    }
    assert_eq!(marker(&scratch.generation(3))?, DELTA_MAGIC);

    let narrow = CheckpointStore::new(scratch.base())
        .with_delta_budget(DeltaBudget::default_limits().with_max_chain(1));
    match narrow.load() {
        Err(CheckpointError::Delta(SnapshotDeltaError::ChainTooLong { generations, max })) => {
            assert_eq!(generations, 2);
            assert_eq!(max, 1);
        }
        Err(error) => return Err(format!("expected ChainTooLong, got {error:?}").into()),
        Ok(other) => return Err(format!("expected ChainTooLong, got {other:?}").into()),
    }

    // The default budget accepts the same chain.
    assert_eq!(store.load()?.ok_or("checkpoint")?.generation(), 3);
    Ok(())
}

/// Invariant: the decode work budget rejects recovery before any state is built.
#[test]
fn the_decode_work_budget_rejects_recovery() -> Result<(), Box<dyn Error>> {
    let scratch = Scratch::new("budget-work")?;
    let store = CheckpointStore::new(scratch.base());
    for round in 1..=3u64 {
        store.save(&Snapshot::new(round, world(round)?))?;
    }

    let second = SnapshotDelta::decode(&fs::read(scratch.generation(2))?)?;
    let third = SnapshotDelta::decode(&fs::read(scratch.generation(3))?)?;
    let work = 2 + third.change_count() as u64 + second.change_count() as u64;

    let narrow = CheckpointStore::new(scratch.base())
        .with_delta_budget(DeltaBudget::default_limits().with_max_decode_work(work - 1));
    match narrow.load() {
        Err(CheckpointError::Delta(SnapshotDeltaError::DecodeWorkExceeded { max, .. })) => {
            assert_eq!(max, work - 1);
        }
        Err(error) => return Err(format!("expected DecodeWorkExceeded, got {error:?}").into()),
        Ok(other) => return Err(format!("expected DecodeWorkExceeded, got {other:?}").into()),
    }
    Ok(())
}

/// Invariant: the total recovery byte budget rejects recovery of the whole chain.
#[test]
fn the_recovery_byte_budget_rejects_recovery() -> Result<(), Box<dyn Error>> {
    let scratch = Scratch::new("budget-recovery-bytes")?;
    let store = CheckpointStore::new(scratch.base());
    for round in 1..=3u64 {
        store.save(&Snapshot::new(round, world(round)?))?;
    }

    let mut chain_bytes = 0u64;
    for generation in 1..=3u64 {
        chain_bytes += fs::metadata(scratch.generation(generation))?.len();
    }
    let narrow = CheckpointStore::new(scratch.base())
        .with_delta_budget(DeltaBudget::default_limits().with_max_recovery_bytes(chain_bytes - 1));
    match narrow.load() {
        Err(CheckpointError::Delta(SnapshotDeltaError::RecoveryBytesExceeded { max, .. })) => {
            assert_eq!(max, chain_bytes - 1);
        }
        Err(error) => {
            return Err(format!("expected RecoveryBytesExceeded, got {error:?}").into());
        }
        Ok(other) => {
            return Err(format!("expected RecoveryBytesExceeded, got {other:?}").into());
        }
    }
    Ok(())
}

/// Invariant: a directory that only holds complete generations, the format that
/// existed before deltas, still restores on a delta-capable store.
#[test]
fn a_directory_of_complete_generations_still_restores() -> Result<(), Box<dyn Error>> {
    let scratch = Scratch::new("legacy")?;
    let legacy = complete_only(scratch.base());
    legacy.save(&Snapshot::new(1, world(1)?))?;
    legacy.save(&Snapshot::new(2, world(2)?))?;
    assert_eq!(marker(&scratch.generation(1))?, FULL_MARKER);
    assert_eq!(marker(&scratch.generation(2))?, FULL_MARKER);

    let reader = CheckpointStore::new(scratch.base());
    let loaded = reader.load()?.ok_or("the legacy checkpoint")?;
    assert_eq!(loaded.generation(), 2);
    assert_eq!(loaded.rollback(), None);
    assert_eq!(loaded.snapshot().state(), &world(2)?);
    assert_eq!(
        encode_snapshot(loaded.snapshot()).map_err(|error| format!("{error:?}"))?,
        encode_snapshot(&Snapshot::new(2, world(2)?)).map_err(|error| format!("{error:?}"))?
    );
    Ok(())
}

/// Invariant: disabling deltas keeps the previous retention behaviour, a window
/// of complete generations.
#[test]
fn a_store_without_deltas_keeps_the_complete_generation_window() -> Result<(), Box<dyn Error>> {
    let scratch = Scratch::new("full-window")?;
    let store = complete_only(scratch.base());
    for round in 1..=3u64 {
        store.save(&Snapshot::new(round, world(round)?))?;
    }

    let names = scratch.names()?;
    assert!(
        !names.iter().any(|name| name == "world.ckpt.g1"),
        "the generation outside the window is pruned: {names:?}"
    );
    assert!(names.iter().any(|name| name == "world.ckpt.g2"));
    assert!(names.iter().any(|name| name == "world.ckpt.g3"));
    assert_eq!(
        names
            .iter()
            .filter(|name| name.starts_with("world.ckpt.g"))
            .count(),
        FULL_WINDOW
    );
    Ok(())
}
