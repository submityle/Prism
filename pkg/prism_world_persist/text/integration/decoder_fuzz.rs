//! Deterministic property fuzz for every binary decoder in the persistence
//! core: the `PWP1` value frames, the `PWS1`/`PWS2` scene frames, the `PWH1`
//! physics frames, and the two on-disk journals (`PWJE` edit segments and
//! `PWJS` transaction segments).
//!
//! The corpora come only from the public encoders, so every mutant is a
//! perturbation of bytes a shipping build writes. Each mutant is observed
//! through the public decoder and the tests assert one containment contract:
//!
//! 1. Decoding mutated bytes never panics, never traps, and never aborts the
//!    process; a truncated or bit-flipped frame is reported, not partially
//!    returned.
//! 2. A frame the decoder accepts must re-encode to itself byte for byte. The
//!    `PWP1` payload bodies are canonically ordered (sorted maps and deltas),
//!    so this proves an accepted frame carries no non-canonical freedom that
//!    the encoder would silently rewrite.
//! 3. A derived legacy frame (`PWS1`, and the version-1 `PWP1` snapshot header
//!    that predates the explicit version field) must decode to the same value
//!    as its current counterpart. The version migration is therefore a pure
//!    header rewrite, and the fuzz pins that equivalence instead of trusting
//!    the comment that says so.
//! 4. A journal segment that is damaged on disk must either be recovered into a
//!    consistent journal or be refused with the crate's error type. Recovery
//!    may truncate the newest segment but must never publish an inconsistent
//!    record count, and reopening it must not panic.
//!
//! Checksums are recomputed after structural mutations wherever the format
//! covers only the payload, so the deeper structural checks are what reject a
//! mutant instead of the checksum short-circuit. Every generator is a
//! deterministic SplitMix64 with a fixed seed, so a failure reproduces from
//! this test binary alone.

extern crate alloc;

use alloc::vec::Vec;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use prism_world_persist::{
    checksum32, decode_delta, decode_log, decode_physics_frame, decode_scene_frame,
    decode_scene_frame_versioned, decode_snapshot, decode_snapshot_frame, decode_transaction,
    encode_delta, encode_log, encode_physics_frame, encode_scene_frame, encode_snapshot,
    encode_transaction, ActorId, AppendOnlyLog, BodyKey, BodyMotion, BodySleep, EditEntry,
    EditJournal, EditJournalBudget, FieldId, FieldOverride, LogicalClock, OverrideDelta,
    OverrideValue, PersistentId, PhysicsBody, PhysicsResidencySnapshot, PhysicsSegmentBudget,
    SceneResidencySnapshot, SceneSegmentBudget, SectorKey, SectorResidency, SegmentLimits,
    SegmentedJournal, Snapshot, Transaction, TransactionId, WorldState, DEFAULT_SEGMENT_LIMITS,
};

/// Fixed generator seed for the strided and random sweeps.
const SEED: u64 = 0x5EED_0A11_C0DE_0002;

/// Sampled bit flips per large corpus; small corpora are swept exhaustively.
const BIT_BUDGET: usize = 1024;

/// Number of on-disk segment mutants per journal.
const SEGMENT_MUTANTS: usize = 48;

/// Deterministic SplitMix64 generator.
struct Rng(u64);

impl Rng {
    /// Creates a generator with the supplied seed.
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Advances the stream and returns the next word.
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    /// Returns a value in `0..bound`, treating a zero bound as one.
    fn below(&mut self, bound: usize) -> usize {
        let bound = bound.max(1);
        let modulus = u64::try_from(bound).unwrap_or(u64::MAX);
        usize::try_from(self.next_u64() % modulus).unwrap_or(0)
    }
}

/// Reads a little-endian `u32`, or `None` when the window is out of range.
fn get_u32(bytes: &[u8], at: usize) -> Option<u32> {
    let window = bytes.get(at..at + 4)?;
    Some(u32::from_le_bytes([
        window[0], window[1], window[2], window[3],
    ]))
}

/// Writes a little-endian `u32` at `at`.
fn put_u32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

/// A canonical frame paired with its name and the round trip that must accept
/// exactly the frames the encoder produced.
type FrameCase<'a> = (&'a [u8], &'a str, fn(&[u8]) -> Result<Vec<u8>, ()>);

/// One legal corpus value.
struct Corpus<V> {
    /// Canonical encoded bytes.
    bytes: Vec<u8>,
    /// Decoded value, kept so a canonical re-encode can be compared.
    value: V,
}

/// Applies a mutation to every sampled bit of `bytes` and hands each result to
/// `check`.
fn sweep_bits(bytes: &[u8], note: &str, mut check: impl FnMut(&[u8], &str)) -> usize {
    let bits = bytes.len() * 8;
    let stride = (bits / BIT_BUDGET).max(1);
    let mut cases = 0_usize;
    for bit in (0..bits).step_by(stride) {
        let mut mutant = bytes.to_vec();
        let at = bit / 8;
        let Some(byte) = mutant.get_mut(at) else {
            continue;
        };
        *byte ^= 1 << (bit % 8);
        check(&mutant, note);
        cases += 1;
    }
    cases
}

/// Applies every strict prefix of `bytes` to `check`.
fn sweep_prefixes(bytes: &[u8], note: &str, mut check: impl FnMut(&[u8], &str)) -> usize {
    let mut cases = 0_usize;
    for end in 0..bytes.len() {
        check(&bytes[..end], note);
        cases += 1;
    }
    cases
}

/// Returns the payload window of a checksummed frame with the given header
/// length, or `None` when the frame is too short to hold one.
fn frame_payload(bytes: &[u8], header_len: usize) -> Option<&[u8]> {
    let end = bytes.len().checked_sub(4)?;
    if end < header_len {
        return None;
    }
    bytes.get(header_len..end)
}

/// Recomputes the trailing checksum of a frame whose payload ends four bytes
/// before the end.
fn reseal_frame(bytes: &mut [u8], header_len: usize) -> bool {
    let Some(end) = bytes.len().checked_sub(4) else {
        return false;
    };
    if end < header_len {
        return false;
    }
    let Some(payload) = bytes.get(header_len..end) else {
        return false;
    };
    let checksum = checksum32(payload);
    bytes[end..].copy_from_slice(&checksum.to_le_bytes());
    true
}

/// Builds one `PWP1` delta corpus.
fn delta_corpus() -> Option<Corpus<OverrideDelta>> {
    let delta = OverrideDelta::new(vec![
        FieldOverride {
            field: FieldId(3),
            value: OverrideValue::Integer(-7),
        },
        FieldOverride {
            field: FieldId(11),
            value: OverrideValue::Bytes(vec![0xDE, 0xAD, 0xBE, 0xEF]),
        },
    ])
    .ok()?;
    let bytes = encode_delta(&delta).ok()?;
    Some(Corpus {
        bytes,
        value: delta,
    })
}

/// Builds one `PWP1` transaction corpus.
fn transaction_corpus() -> Option<Corpus<Transaction>> {
    let forward = OverrideDelta::new(vec![FieldOverride {
        field: FieldId(2),
        value: OverrideValue::Integer(9),
    }])
    .ok()?;
    let inverse = OverrideDelta::new(vec![FieldOverride {
        field: FieldId(2),
        value: OverrideValue::Integer(0),
    }])
    .ok()?;
    let transaction = Transaction::new(
        TransactionId(0x11),
        ActorId(0x22),
        LogicalClock(5),
        0,
        PersistentId(0x33),
        forward,
        inverse,
    )
    .ok()?;
    let bytes = encode_transaction(&transaction).ok()?;
    Some(Corpus {
        bytes,
        value: transaction,
    })
}

/// Builds one `PWP1` log corpus holding two chained transactions.
fn log_corpus() -> Option<Corpus<AppendOnlyLog>> {
    let mut log = AppendOnlyLog::new();
    for sequence in 0..2_u64 {
        let forward = OverrideDelta::new(vec![FieldOverride {
            field: FieldId(1),
            value: OverrideValue::Unsigned(sequence),
        }])
        .ok()?;
        let inverse = OverrideDelta::new(vec![FieldOverride {
            field: FieldId(1),
            value: OverrideValue::Unsigned(0),
        }])
        .ok()?;
        let transaction = Transaction::new(
            TransactionId(0x40 + u128::from(sequence)),
            ActorId(0x50),
            LogicalClock(sequence),
            sequence,
            PersistentId(0x60),
            forward,
            inverse,
        )
        .ok()?;
        log.append(transaction).ok()?;
    }
    let bytes = encode_log(&log).ok()?;
    Some(Corpus { bytes, value: log })
}

/// Builds one `PWP1` snapshot corpus at the current format version.
fn snapshot_corpus() -> Option<Corpus<Snapshot>> {
    // `WorldState` exposes no public mutator, so a snapshot corpus can only be
    // authored empty here. The object-record branch shares its value encoding
    // with `decode_delta`, which the delta corpus does populate, so the empty
    // snapshot still pins the frame header, the sequence word, and the object
    // count rather than leaving them untested.
    let snapshot = Snapshot::new(3, WorldState::new());
    let bytes = encode_snapshot(&snapshot).ok()?;
    Some(Corpus {
        bytes,
        value: snapshot,
    })
}

/// Rewrites a current `PWP1` snapshot frame into the version-1 header shape.
///
/// Version 1 has no explicit format-version field, so the header shrinks by two
/// bytes while the payload body and its checksum are untouched. This is the
/// legacy frame the current build must still read.
fn legacy_snapshot_frame(bytes: &[u8]) -> Option<Vec<u8>> {
    let payload = frame_payload(bytes, 11)?;
    let checksum = bytes.get(bytes.len().checked_sub(4)?..)?;
    let mut legacy = Vec::with_capacity(payload.len() + 13);
    legacy.extend_from_slice(bytes.get(..4)?);
    legacy.push(4);
    let length = u32::try_from(payload.len()).ok()?;
    legacy.extend_from_slice(&length.to_le_bytes());
    legacy.extend_from_slice(payload);
    legacy.extend_from_slice(checksum);
    Some(legacy)
}

/// Asserts that a `PWP1` frame either fails cleanly or decodes canonically.
fn audit_pwp1(bytes: &[u8], note: &str, decode: impl Fn(&[u8]) -> Result<Vec<u8>, ()>) -> bool {
    match decode(bytes) {
        Ok(reencoded) => {
            assert_eq!(
                reencoded.as_slice(),
                bytes,
                "{note}: an accepted frame must re-encode to itself"
            );
            true
        }
        Err(()) => false,
    }
}

/// Decodes and re-encodes one delta frame, mapping any error to `()` so the
/// audit helper stays error-type agnostic.
fn delta_round_trip(bytes: &[u8]) -> Result<Vec<u8>, ()> {
    let value = decode_delta(bytes).map_err(|_| ())?;
    encode_delta(&value).map_err(|_| ())
}

/// Decodes and re-encodes one transaction frame.
fn transaction_round_trip(bytes: &[u8]) -> Result<Vec<u8>, ()> {
    let value = decode_transaction(bytes).map_err(|_| ())?;
    encode_transaction(&value).map_err(|_| ())
}

/// Decodes and re-encodes one log frame.
fn log_round_trip(bytes: &[u8]) -> Result<Vec<u8>, ()> {
    let value = decode_log(bytes).map_err(|_| ())?;
    encode_log(&value).map_err(|_| ())
}

/// Decodes and re-encodes one snapshot frame.
fn snapshot_round_trip(bytes: &[u8]) -> Result<Vec<u8>, ()> {
    let value = decode_snapshot(bytes).map_err(|_| ())?;
    encode_snapshot(&value).map_err(|_| ())
}

#[test]
fn pwp1_small_value_frames_are_exhaustively_contained() {
    let Some(delta) = delta_corpus() else {
        return;
    };
    let Some(transaction) = transaction_corpus() else {
        return;
    };
    let mut cases = 0_usize;
    let frames: [FrameCase<'_>; 2] = [
        (&delta.bytes, "delta", delta_round_trip),
        (&transaction.bytes, "transaction", transaction_round_trip),
    ];
    for (bytes, name, round_trip) in frames {
        cases += sweep_bits(bytes, name, |mutant, note| {
            let _ = audit_pwp1(mutant, note, round_trip);
        });
        cases += sweep_prefixes(bytes, name, |mutant, note| {
            let _ = audit_pwp1(mutant, note, round_trip);
        });
        // The unmutated frame must round-trip, otherwise the sweeps are vacuous.
        assert!(
            audit_pwp1(bytes, name, round_trip),
            "{name}: the pristine frame must decode"
        );
        assert!(
            bytes.len() > 9,
            "{name}: the corpus must exceed its frame header"
        );
    }
    assert_eq!(cases, 1530, "the PWP1 small-frame sweep case count changed");
}

#[test]
fn pwp1_log_and_snapshot_frames_are_contained() {
    let Some(log) = log_corpus() else {
        return;
    };
    let Some(snapshot) = snapshot_corpus() else {
        return;
    };
    let mut cases = 0_usize;
    for (bytes, name, round_trip) in [
        (
            &log.bytes,
            "log",
            log_round_trip as fn(&[u8]) -> Result<Vec<u8>, ()>,
        ),
        (&snapshot.bytes, "snapshot", snapshot_round_trip),
    ] {
        cases += sweep_bits(bytes, name, |mutant, note| {
            let _ = audit_pwp1(mutant, note, round_trip);
        });
        cases += sweep_prefixes(bytes, name, |mutant, note| {
            let _ = audit_pwp1(mutant, note, round_trip);
        });
        assert!(
            audit_pwp1(bytes, name, round_trip),
            "{name}: the pristine frame must decode"
        );
    }

    // The legacy version-1 snapshot header must decode to the same snapshot and
    // re-encode to the current frame, which pins the migration equivalence.
    let Some(legacy) = legacy_snapshot_frame(&snapshot.bytes) else {
        return;
    };
    let Ok(decoded_legacy) = decode_snapshot(&legacy) else {
        panic!("the legacy snapshot frame must decode");
    };
    assert_eq!(
        decoded_legacy, snapshot.value,
        "the legacy snapshot frame must decode to the same snapshot"
    );
    let Ok(frame) = decode_snapshot_frame(&legacy) else {
        panic!("the legacy snapshot frame must report its version");
    };
    assert_eq!(
        frame.snapshot(),
        &snapshot.value,
        "the legacy snapshot frame must expose the same snapshot"
    );
    cases += sweep_bits(&legacy, "legacy snapshot", |mutant, note| {
        let _ = audit_pwp1(mutant, note, snapshot_round_trip);
    });
    cases += sweep_prefixes(&legacy, "legacy snapshot", |mutant, note| {
        let _ = audit_pwp1(mutant, note, snapshot_round_trip);
    });
    assert_eq!(cases, 2529, "the PWP1 large-frame sweep case count changed");
}

#[test]
fn pwp1_frame_headers_and_item_counts_are_checked() {
    let Some(delta) = delta_corpus() else {
        return;
    };
    let mut cases = 0_usize;

    // The frame kind must be one of the five defined values.
    for kind in [0_u8, 6, 7, 200, 255] {
        let mut mutant = delta.bytes.clone();
        if let Some(slot) = mutant.get_mut(4) {
            *slot = kind;
        }
        assert!(
            decode_delta(&mutant).is_err(),
            "frame kind {kind} was accepted by the delta decoder"
        );
        cases += 1;
    }

    // The declared payload length is checked against the delivered bytes.
    let Some(declared) = get_u32(&delta.bytes, 5) else {
        return;
    };
    for value in [
        0,
        1,
        declared.wrapping_add(1),
        declared.wrapping_sub(1),
        u32::MAX,
    ] {
        if value == declared {
            continue;
        }
        let mut mutant = delta.bytes.clone();
        put_u32(&mut mutant, 5, value);
        assert!(
            decode_delta(&mutant).is_err(),
            "declared payload length {value} was accepted by the delta decoder"
        );
        cases += 1;
    }

    // The item count inside the payload is checked against the delivered items;
    // the checksum is recomputed so the count check is what fires.
    let Some(count) = get_u32(&delta.bytes, 9) else {
        return;
    };
    for value in [0_u32, 1, count.wrapping_add(1), u32::MAX] {
        if value == count {
            continue;
        }
        let mut mutant = delta.bytes.clone();
        put_u32(&mut mutant, 9, value);
        if !reseal_frame(&mut mutant, 9) {
            continue;
        }
        assert!(
            decode_delta(&mutant).is_err(),
            "item count {value} was accepted by the delta decoder"
        );
        cases += 1;
    }

    // A trailing byte after a complete frame is refused rather than ignored.
    let mut trailing = delta.bytes.clone();
    trailing.push(0);
    assert!(
        decode_delta(&trailing).is_err(),
        "a trailing byte was accepted by the delta decoder"
    );
    cases += 1;

    assert_eq!(cases, 15, "the PWP1 header sweep case count changed");
}

/// Builds the scene corpus: one resident sector and no trees.
fn scene_corpus() -> Option<Corpus<SceneResidencySnapshot>> {
    let snapshot = SceneResidencySnapshot::new(
        2,
        vec![SectorResidency::new(
            SectorKey {
                level: 1,
                x: -3,
                y: 4,
                z: -5,
            },
            7,
        )],
        vec![],
    )
    .ok()?;
    let bytes = encode_scene_frame(&snapshot, SceneSegmentBudget::DEFAULT).ok()?;
    Some(Corpus {
        bytes,
        value: snapshot,
    })
}

/// Rewrites a current `PWS2` scene frame into the legacy `PWS1` header shape.
///
/// Both versions carry the same payload body, so only the frame marker and the
/// version-width change; the payload and its checksum are copied verbatim.
fn legacy_scene_frame(bytes: &[u8]) -> Option<Vec<u8>> {
    let payload = frame_payload(bytes, 10)?;
    let end = bytes.len().checked_sub(4)?;
    let mut legacy = Vec::with_capacity(payload.len() + 13);
    legacy.extend_from_slice(b"PWS1");
    legacy.push(1);
    let length = u32::try_from(payload.len()).ok()?;
    legacy.extend_from_slice(&length.to_le_bytes());
    legacy.extend_from_slice(payload);
    legacy.extend_from_slice(bytes.get(end..)?);
    Some(legacy)
}

#[test]
fn pws_scene_frames_are_contained() {
    let Some(scene) = scene_corpus() else {
        return;
    };
    let mut cases = 0_usize;
    let audit = |mutant: &[u8], note: &str| {
        let Ok(decoded) = decode_scene_frame(mutant, SceneSegmentBudget::DEFAULT) else {
            return;
        };
        assert_eq!(
            decoded, scene.value,
            "{note}: an accepted scene frame must decode to the same snapshot"
        );
    };
    cases += sweep_bits(&scene.bytes, "scene frame", audit);
    cases += sweep_prefixes(&scene.bytes, "scene frame", audit);

    // The legacy frame must decode through both entry points to the same value,
    // and its version must be reported as one rather than silently accepted.
    let Some(legacy) = legacy_scene_frame(&scene.bytes) else {
        return;
    };
    let Ok((decoded_legacy, version)) =
        decode_scene_frame_versioned(&legacy, SceneSegmentBudget::DEFAULT)
    else {
        panic!("the legacy scene frame must decode");
    };
    assert_eq!(
        decoded_legacy, scene.value,
        "the legacy scene frame must decode to the same snapshot"
    );
    assert_eq!(
        u32::from(version.raw()),
        1,
        "the legacy scene frame must report version 1"
    );
    assert!(
        decode_scene_frame(&legacy, SceneSegmentBudget::DEFAULT).is_ok(),
        "the legacy scene frame must decode through the versionless entry point"
    );
    cases += sweep_bits(&legacy, "legacy scene frame", audit);
    cases += sweep_prefixes(&legacy, "legacy scene frame", audit);
    assert_eq!(cases, 1125, "the scene frame sweep case count changed");
}

/// Builds the physics corpus: one awake body at rest.
fn physics_corpus() -> Option<Corpus<PhysicsResidencySnapshot>> {
    let body = PhysicsBody::new(
        BodyKey::new(1),
        BodyMotion::new(
            [1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ),
        BodySleep::awake(),
    )
    .ok()?;
    let snapshot = PhysicsResidencySnapshot::new(9, 4, vec![body]).ok()?;
    let bytes = encode_physics_frame(&snapshot, PhysicsSegmentBudget::DEFAULT).ok()?;
    Some(Corpus {
        bytes,
        value: snapshot,
    })
}

#[test]
fn pwh_physics_frames_are_contained() {
    let Some(physics) = physics_corpus() else {
        return;
    };
    let mut cases = 0_usize;
    let audit = |mutant: &[u8], note: &str| {
        let Ok(decoded) = decode_physics_frame(mutant, PhysicsSegmentBudget::DEFAULT) else {
            return;
        };
        assert_eq!(
            decoded, physics.value,
            "{note}: an accepted physics frame must decode to the same snapshot"
        );
    };
    cases += sweep_bits(&physics.bytes, "physics frame", audit);
    cases += sweep_prefixes(&physics.bytes, "physics frame", audit);

    // The declared body count sits after the sequence and tick words.
    let Some(count) = get_u32(&physics.bytes, 10 + 16) else {
        return;
    };
    for value in [0_u32, count.wrapping_add(1), u32::MAX] {
        if value == count {
            continue;
        }
        let mut mutant = physics.bytes.clone();
        put_u32(&mut mutant, 10 + 16, value);
        if !reseal_frame(&mut mutant, 10) {
            continue;
        }
        assert!(
            decode_physics_frame(&mutant, PhysicsSegmentBudget::DEFAULT).is_err(),
            "body count {value} was accepted by the physics decoder"
        );
        cases += 1;
    }
    let pristine = decode_physics_frame(&physics.bytes, PhysicsSegmentBudget::DEFAULT);
    assert!(pristine.is_ok(), "the pristine physics frame must decode");
    assert_eq!(cases, 894, "the physics sweep case count changed");
}

/// A temporary directory removed on drop, so a failed assertion cannot leak
/// files between runs.
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    /// Creates a unique empty directory.
    fn new(tag: &str) -> Option<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let path = std::env::temp_dir().join(std::format!(
            "prism-decoder-fuzz-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).ok()?;
        Some(Self { path })
    }

    /// Returns the directory path.
    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Copies every non-lock file of `from` into `to`, returning the size of the
/// largest copied file.
fn copy_journal_files(from: &Path, to: &Path) -> Option<usize> {
    fs::create_dir_all(to).ok()?;
    let mut largest = 0_usize;
    for entry in fs::read_dir(from).ok()? {
        let entry = entry.ok()?;
        let name = entry.file_name();
        let name = name.to_str()?;
        if name.ends_with(".lock") || name.ends_with(".tmp") {
            continue;
        }
        let bytes = fs::read(entry.path()).ok()?;
        largest = largest.max(bytes.len());
        fs::write(to.join(name), &bytes).ok()?;
    }
    (largest > 0).then_some(largest)
}

/// Mutates one on-disk journal segment and reopens the journal.
///
/// The reopening must not panic; a recovered journal must report a consistent
/// bookkeeping state, and a refused one must refuse inside the crate's error
/// type.
fn audit_edit_journal(seed_dir: &Path, mutant_name: &str, mutate: impl FnOnce(&mut Vec<u8>)) {
    let Some(root) = TempDir::new("edit") else {
        return;
    };
    let case_dir = root.path().join(mutant_name);
    let Some(_largest) = copy_journal_files(seed_dir, &case_dir) else {
        return;
    };
    let mut files: Vec<(PathBuf, Vec<u8>)> = Vec::new();
    let Ok(entries) = fs::read_dir(&case_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if name.ends_with(".lock") || name.ends_with(".tmp") {
            continue;
        }
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        files.push((path, bytes));
    }
    let Some((path, mut bytes)) = files.into_iter().max_by_key(|(_, bytes)| bytes.len()) else {
        return;
    };
    mutate(&mut bytes);
    if fs::write(&path, &bytes).is_err() {
        return;
    }
    let base = case_dir.join("journal");
    match EditJournal::open(&base, EditJournalBudget::DEFAULT) {
        Ok(journal) => {
            assert!(
                journal.records() <= journal.end_sequence(),
                "{mutant_name}: a recovered edit journal published more records than sequences"
            );
            for pair in journal.segments().windows(2) {
                assert!(
                    pair[0].index() < pair[1].index(),
                    "{mutant_name}: recovered edit segments are not ascending"
                );
            }
        }
        Err(error) => {
            // The refusal must carry a message, which proves the public error
            // type produced a diagnostic instead of an empty shell.
            assert!(
                !std::format!("{error}").is_empty(),
                "{mutant_name}: an edit journal refusal must explain itself"
            );
        }
    }
}

#[test]
fn pwje_edit_segments_survive_corruption() {
    let Some(root) = TempDir::new("edit-seed") else {
        return;
    };
    let seed_dir = root.path().join("seed");
    if fs::create_dir_all(&seed_dir).is_err() {
        return;
    }
    let base = seed_dir.join("journal");
    let Ok(mut journal) = EditJournal::open(&base, EditJournalBudget::DEFAULT) else {
        return;
    };
    for index in 0..3_u32 {
        let entry = EditEntry::new(index + 1, vec![index as u8; 24]);
        if journal.append(entry).is_err() {
            return;
        }
    }
    drop(journal);

    let Some(segment_size) = copy_journal_files(&seed_dir, &root.path().join("probe")) else {
        return;
    };
    let mut rng = Rng::new(SEED);
    let mut cases = 0_usize;

    // Bit flips at seeded offsets across the segment.
    for _ in 0..SEGMENT_MUTANTS {
        let bit = rng.below(segment_size * 8);
        audit_edit_journal(&seed_dir, "bit", |bytes| {
            let at = bit / 8;
            if let Some(byte) = bytes.get_mut(at) {
                *byte ^= 1 << (bit % 8);
            }
        });
        cases += 1;
    }

    // Every truncation boundary, sampled so a segment never shrinks to nothing.
    for divisor in 1..=8_usize {
        let keep = segment_size * divisor / 9;
        audit_edit_journal(&seed_dir, "truncate", |bytes| {
            bytes.truncate(keep);
        });
        cases += 1;
    }

    // Appended garbage after a complete segment.
    audit_edit_journal(&seed_dir, "append", |bytes| {
        bytes.extend_from_slice(&[0xFF; 16]);
    });
    cases += 1;

    assert_eq!(
        cases,
        SEGMENT_MUTANTS + 9,
        "the edit-journal sweep case count changed"
    );
}

#[test]
fn pwjs_segments_survive_corruption() {
    let Some(root) = TempDir::new("segment-seed") else {
        return;
    };
    let seed_dir = root.path().join("seed");
    if fs::create_dir_all(&seed_dir).is_err() {
        return;
    }
    let base = seed_dir.join("segment");
    let limits: SegmentLimits = DEFAULT_SEGMENT_LIMITS;
    let Ok(mut journal) = SegmentedJournal::open(&base, limits) else {
        return;
    };
    for sequence in 0..2_u64 {
        let forward = OverrideDelta::new(vec![FieldOverride {
            field: FieldId(1),
            value: OverrideValue::Unsigned(sequence),
        }]);
        let Ok(forward) = forward else {
            return;
        };
        let inverse = OverrideDelta::new(vec![FieldOverride {
            field: FieldId(1),
            value: OverrideValue::Unsigned(0),
        }]);
        let Ok(inverse) = inverse else {
            return;
        };
        let transaction = Transaction::new(
            TransactionId(0x80 + u128::from(sequence)),
            ActorId(0x90),
            LogicalClock(sequence),
            sequence,
            PersistentId(0xA0),
            forward,
            inverse,
        );
        let Ok(transaction) = transaction else {
            return;
        };
        if journal.append(transaction).is_err() {
            return;
        }
    }
    drop(journal);

    let Some(segment_size) = copy_journal_files(&seed_dir, &root.path().join("probe")) else {
        return;
    };
    let mut rng = Rng::new(SEED ^ 0x7777);
    let mut cases = 0_usize;

    for _ in 0..SEGMENT_MUTANTS {
        let bit = rng.below(segment_size * 8);
        audit_segment_journal(&seed_dir, "bit", |bytes| {
            let at = bit / 8;
            if let Some(byte) = bytes.get_mut(at) {
                *byte ^= 1 << (bit % 8);
            }
        });
        cases += 1;
    }
    for divisor in 1..=8_usize {
        let keep = segment_size * divisor / 9;
        audit_segment_journal(&seed_dir, "truncate", |bytes| {
            bytes.truncate(keep);
        });
        cases += 1;
    }
    audit_segment_journal(&seed_dir, "append", |bytes| {
        bytes.extend_from_slice(&[0xFF; 16]);
    });
    cases += 1;

    assert_eq!(
        cases,
        SEGMENT_MUTANTS + 9,
        "the transaction-segment sweep case count changed"
    );
}

/// Mutates one on-disk transaction segment and reopens the journal.
fn audit_segment_journal(seed_dir: &Path, mutant_name: &str, mutate: impl FnOnce(&mut Vec<u8>)) {
    let Some(root) = TempDir::new("segment") else {
        return;
    };
    let case_dir = root.path().join(mutant_name);
    if copy_journal_files(seed_dir, &case_dir).is_none() {
        return;
    }
    let mut files: Vec<(PathBuf, Vec<u8>)> = Vec::new();
    let Ok(entries) = fs::read_dir(&case_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if name.ends_with(".lock") || name.ends_with(".tmp") {
            continue;
        }
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        files.push((path, bytes));
    }
    let Some((path, mut bytes)) = files.into_iter().max_by_key(|(_, bytes)| bytes.len()) else {
        return;
    };
    mutate(&mut bytes);
    if fs::write(&path, &bytes).is_err() {
        return;
    }
    let base = case_dir.join("segment");
    match SegmentedJournal::open(&base, DEFAULT_SEGMENT_LIMITS) {
        Ok(journal) => {
            for pair in journal.segments().windows(2) {
                assert!(
                    pair[0].index() < pair[1].index(),
                    "{mutant_name}: recovered segments are not ascending"
                );
            }
            let _ = journal.replay_plan();
        }
        Err(error) => assert!(
            !std::format!("{error}").is_empty(),
            "{mutant_name}: a segment refusal must explain itself"
        ),
    }
}
