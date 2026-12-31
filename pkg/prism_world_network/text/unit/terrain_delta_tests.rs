//! Executable evidence for terrain geometry replication.
//!
//! The cases are grouped by the property they defend: canonical round trip at
//! three scales, the determinism contract (byte-identical re-encode), the
//! per-tile version gate and its idempotence under replay, atomic apply, the
//! full-replacement recovery path for a drifted tile, fail-closed budgets, the
//! sender-side ratio downgrade, the amplification seam, chunked reassembly, and
//! the corruption domain — every prefix truncation, every single-bit flip, and
//! seeded random mutation. Malformed corpora come from a seeded xorshift PRNG so
//! the corpus is reproducible without a new dependency.

use alloc::vec;
use alloc::vec::Vec;

use super::*;

use crate::amplification::AmplificationPolicy;
use crate::{
    decode_packet, encode_packet, ActorId, AuthToken, AuthorityPolicy, PermissionError,
    ReplicationPolicy, Session, SessionConfig, SessionError, SessionId, TransportPacket,
    WorldMessage,
};

/// The default budget, used wherever a case is not about a budget dimension.
const BUDGET: TerrainBudget = TerrainBudget::DEFAULT;

fn tile(face: u8, level: u8, x: u32, y: u32) -> TerrainTileKey {
    TerrainTileKey::new(face, level, x, y).unwrap()
}

fn version(value: u64) -> TerrainTileVersion {
    TerrainTileVersion(value)
}

fn rect(min: [u32; 2], max: [u32; 2]) -> TerrainChangeSpan {
    TerrainChangeSpan::Rect(TerrainSampleWindow::new(min, max).unwrap())
}

/// A deterministic height image for one tile.
fn heights(grid: u32, seed: i64) -> Vec<i64> {
    let samples = u64::from(grid) * u64::from(grid);
    (0..samples)
        .map(|ordinal| seed + ordinal as i64 * 3 - 17)
        .collect()
}

/// A deterministic delta payload of `count` samples.
fn deltas(count: usize, seed: i64) -> Vec<i64> {
    (0..count).map(|ordinal| seed + ordinal as i64).collect()
}

/// A delta with one increment tile and one full replacement tile.
///
/// The increment covers 4 of 16 samples, exactly the default 1/4 ratio, so the
/// small scale stays inside the sender ratio and the two tiles exercise both
/// record shapes.
fn small_delta() -> TerrainDelta {
    let increment = TerrainTileChange::incremental(
        tile(0, 3, 1, 2),
        version(1),
        version(2),
        4,
        rect([0, 0], [1, 1]),
        vec![1, -2, 3, -4],
    )
    .unwrap();
    let full = TerrainTileChange::full(tile(1, 2, 0, 3), version(2), 4, heights(4, 5)).unwrap();
    TerrainDelta::new(1, 2, vec![increment, full]).unwrap()
}

/// A delta whose single tile is a full replacement large enough to need several
/// chunks.
fn multi_chunk_delta(grid: u32) -> TerrainDelta {
    let change =
        TerrainTileChange::full(tile(2, 4, 3, 3), version(2), grid, heights(grid, 11)).unwrap();
    TerrainDelta::new(1, 2, vec![change]).unwrap()
}

/// Decodes every frame of a slice into chunks.
fn decode_chunks(frames: &[Vec<u8>], budget: &TerrainBudget) -> Vec<TerrainDeltaChunk> {
    frames
        .iter()
        .map(|bytes| match decode_frame(bytes, budget).unwrap() {
            TerrainFrame::DeltaChunk(chunk) => chunk,
            TerrainFrame::ResyncRequest(_) => panic!("frame is not a chunk"),
        })
        .collect()
}

/// Reassembles a complete frame slice into the delta it carries.
fn reassemble(frames: &[Vec<u8>], budget: &TerrainBudget) -> TerrainDelta {
    let mut assembler = TerrainChunkAssembler::new(*budget).unwrap();
    let mut assembled = None;
    for chunk in decode_chunks(frames, budget) {
        if let TerrainAssembly::Complete(delta) = assembler.push(&chunk).unwrap() {
            assembled = Some(delta);
        }
    }
    assembled.expect("every frame set was complete")
}

/// Rewrites the trailing frame checksum after a deliberate patch.
fn repatch(mut bytes: Vec<u8>) -> Vec<u8> {
    let len = bytes.len();
    let checksum = checksum32(&bytes[..len - 4]);
    bytes[len - 4..].copy_from_slice(&checksum.to_le_bytes());
    bytes
}

/// Deterministic xorshift64* generator used to build the mutation corpus.
struct Rng(u64);

impl Rng {
    const SEED: u64 = 0x7e44_a1ce_0bad_f00d;

    fn seeded() -> Self {
        Self(Self::SEED)
    }

    fn next_u64(&mut self) -> u64 {
        let mut state = self.0;
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        self.0 = state;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() % bound as u64) as usize
    }
}

/// A session that owns world authority.
fn authority_session(actor: u128) -> Session {
    let mut session = Session::new(SessionConfig {
        session: SessionId(1),
        actor: ActorId(actor),
        token: AuthToken(0xfeed),
        authority: AuthorityPolicy::new(ActorId(7), ReplicationPolicy::AuthorityOnly),
        outbound_capacity: 4,
        inbound_capacity: 4,
        max_attempts: 2,
        retry_after_ticks: 1,
    })
    .unwrap();
    session.authenticate(AuthToken(0xfeed)).unwrap();
    session
}

/// A read-only session: authenticated, but not allowed to publish replication.
fn read_only_session() -> Session {
    let mut session = Session::new(SessionConfig {
        session: SessionId(2),
        actor: ActorId(7),
        token: AuthToken(1),
        authority: AuthorityPolicy::new(ActorId(7), ReplicationPolicy::ReadOnly),
        outbound_capacity: 2,
        inbound_capacity: 2,
        max_attempts: 1,
        retry_after_ticks: 0,
    })
    .unwrap();
    session.authenticate(AuthToken(1)).unwrap();
    session
}

#[test]
fn body_round_trip_preserves_every_field() {
    let delta = small_delta();
    let body = delta.encode_body().unwrap();
    assert_eq!(
        body.len(),
        delta.body_len().unwrap(),
        "declared body length"
    );
    let decoded = TerrainDelta::decode_body(&body, delta.base(), delta.target(), &BUDGET).unwrap();
    assert_eq!(decoded, delta, "decoded delta differs from the original");
    assert_eq!(decoded.tiles().len(), 2);
    assert_eq!(decoded.samples(), 4 + 16);
}

#[test]
fn body_round_trip_survives_the_whole_tile_key_range() {
    // Six faces, the deepest level, and the largest coordinates a key can hold:
    // the key is fixed-width precisely so these encode without a length prefix.
    let key = tile(5, 30, (1 << 30) - 1, (1 << 30) - 2);
    let change = TerrainTileChange::full(key, version(9), 2, heights(2, -3)).unwrap();
    let delta = TerrainDelta::new(8, 9, vec![change]).unwrap();
    let body = delta.encode_body().unwrap();
    let decoded = TerrainDelta::decode_body(&body, 8, 9, &BUDGET).unwrap();
    assert_eq!(decoded, delta);
    assert_eq!(decoded.tiles()[0].key(), key);
}

#[test]
fn frame_round_trip_preserves_the_chunk_header() {
    let delta = small_delta();
    let frames = delta.encode_frames(&BUDGET, usize::MAX).unwrap();
    assert_eq!(frames.len(), 1, "the small delta fits one chunk");
    let chunk = match decode_frame(&frames[0], &BUDGET).unwrap() {
        TerrainFrame::DeltaChunk(chunk) => chunk,
        TerrainFrame::ResyncRequest(_) => panic!("frame is not a chunk"),
    };
    assert_eq!(chunk.base(), delta.base());
    assert_eq!(chunk.target(), delta.target());
    assert_eq!(chunk.index(), 1);
    assert_eq!(chunk.total(), 1);
    assert_eq!(
        chunk.format(),
        BodyFormat::from_protocol_version(TERRAIN_PROTOCOL_VERSION).unwrap()
    );
    assert_eq!(
        chunk.body_checksum(),
        checksum32(&delta.encode_body().unwrap())
    );
    assert_eq!(reassemble(&frames, &BUDGET), delta);
}

#[test]
fn empty_delta_emits_no_frame() {
    let delta = TerrainDelta::new(4, 5, Vec::new()).unwrap();
    assert!(delta.is_empty());
    assert_eq!(delta.encode_frames(&BUDGET, usize::MAX).unwrap().len(), 0);
}

#[test]
fn multi_chunk_reassembly_accepts_any_order() {
    let delta = multi_chunk_delta(16);
    let body = delta.encode_body().unwrap();
    let frames = delta.encode_frames(&BUDGET, 64).unwrap();
    assert!(frames.len() > 1, "the case needs more than one chunk");
    let mut chunks = decode_chunks(&frames, &BUDGET);
    assert_eq!(chunks.len(), frames.len());
    assert_eq!(chunks[0].body_bytes() as usize, body.len());
    // Reverse order: a reliable stream may deliver chunks in any arrival order.
    chunks.reverse();
    let mut assembler = TerrainChunkAssembler::new(BUDGET).unwrap();
    let mut complete = None;
    for chunk in chunks {
        match assembler.push(&chunk).unwrap() {
            TerrainAssembly::Complete(decoded) => complete = Some(decoded),
            TerrainAssembly::NeedMore { .. } => {}
            TerrainAssembly::Duplicate { .. } => panic!("no chunk repeated"),
        }
    }
    let decoded = complete.expect("every chunk arrived");
    assert_eq!(decoded, delta);
    assert_eq!(assembler.missing(), Vec::new());
}

#[test]
fn partial_reassembly_reports_the_missing_indices() {
    let delta = multi_chunk_delta(16);
    let frames = delta.encode_frames(&BUDGET, 48).unwrap();
    assert!(frames.len() >= 3);
    let chunks = decode_chunks(&frames, &BUDGET);
    let mut assembler = TerrainChunkAssembler::new(BUDGET).unwrap();
    let need_more = assembler.push(&chunks[1]).unwrap();
    let TerrainAssembly::NeedMore {
        received,
        total,
        missing,
    } = need_more
    else {
        panic!("one of several chunks must be incomplete");
    };
    assert_eq!(received, 1);
    assert_eq!(total, frames.len());
    assert!(!missing.contains(&chunks[1].index()));
    assert_eq!(missing.len(), frames.len() - 1);
    // A repeat of the same index is reported, not folded in twice.
    assert_eq!(
        assembler.push(&chunks[1]).unwrap(),
        TerrainAssembly::Duplicate {
            index: chunks[1].index()
        }
    );
    assert_eq!(assembler.received(), 1);
    assembler.reset();
    assert_eq!(assembler.received(), 0);
}

#[test]
fn encoding_is_byte_identical_across_two_runs() {
    let delta = small_delta();
    let first = delta.encode_body().unwrap();
    let second = delta.encode_body().unwrap();
    assert_eq!(first, second, "body encoding is not deterministic");
    let first_frames = delta.encode_frames(&BUDGET, 32).unwrap();
    let second_frames = delta.encode_frames(&BUDGET, 32).unwrap();
    assert_eq!(
        first_frames, second_frames,
        "frame encoding is not deterministic"
    );
    // A second, independently built delta with the same content must agree.
    assert_eq!(small_delta().encode_body().unwrap(), first);
}

#[test]
fn decode_then_reencode_is_the_identity() {
    for delta in [small_delta(), multi_chunk_delta(8), multi_chunk_delta(16)] {
        let body = delta.encode_body().unwrap();
        let decoded =
            TerrainDelta::decode_body(&body, delta.base(), delta.target(), &BUDGET).unwrap();
        assert_eq!(
            decoded.encode_body().unwrap(),
            body,
            "re-encode changed bytes"
        );
        let frames = delta.encode_frames(&BUDGET, 48).unwrap();
        let rebuilt = decoded.encode_frames(&BUDGET, 48).unwrap();
        assert_eq!(rebuilt, frames, "re-encoded frames changed bytes");
    }
}

#[test]
fn varint_is_minimal_and_round_trips_the_extremes() {
    for value in [0_u64, 1, 127, 128, 255, 256, u64::MAX / 2, u64::MAX] {
        let mut bytes = Vec::new();
        put_varint(&mut bytes, value);
        assert_eq!(bytes.len(), varint_len(value), "declared length differs");
        assert_eq!(
            read_varint(&mut ByteReader::new(&bytes), "value").unwrap(),
            value
        );
    }
    for value in [0_i64, 1, -1, i64::MAX, i64::MIN] {
        let mut bytes = Vec::new();
        put_zigzag(&mut bytes, value);
        assert_eq!(
            bytes.len(),
            zigzag_len(value),
            "declared zig-zag length differs"
        );
        assert_eq!(
            read_zigzag(&mut ByteReader::new(&bytes), "value").unwrap(),
            value
        );
    }
}

#[test]
fn non_minimal_and_overlong_varints_are_rejected() {
    // 0x80 0x00 encodes zero with a useless continuation byte.
    let padded = [0x80_u8, 0x00];
    assert_eq!(
        read_varint(&mut ByteReader::new(&padded), "value"),
        Err(TerrainError::NonCanonicalInteger { field: "value" })
    );
    // Eleven continuation bytes can never be a u64.
    let overlong = [0xff_u8; 11];
    assert_eq!(
        read_varint(&mut ByteReader::new(&overlong), "value"),
        Err(TerrainError::IntegerOverflow { field: "value" })
    );
}

#[test]
fn gate_table_covers_every_branch_in_order() {
    let key_base = version(3);
    let target = version(5);
    assert_eq!(
        gate_tile(None, TerrainTileVersion::ZERO, target),
        TerrainTileGate::Apply,
        "a full replacement applies to an empty receiver"
    );
    assert_eq!(
        gate_tile(Some(target), TerrainTileVersion::ZERO, target),
        TerrainTileGate::AlreadyCurrent,
        "a replay of the current revision is a no-op"
    );
    assert_eq!(
        gate_tile(Some(version(7)), TerrainTileVersion::ZERO, target),
        TerrainTileGate::Stale {
            held: version(7),
            target
        },
        "a receiver ahead of the authority refuses"
    );
    assert_eq!(
        gate_tile(Some(key_base), key_base, target),
        TerrainTileGate::Apply,
        "a matching base applies"
    );
    assert_eq!(
        gate_tile(Some(version(4)), key_base, target),
        TerrainTileGate::RequiresFull {
            held: Some(version(4)),
            base: key_base
        },
        "an unmatched base asks for a full replacement"
    );
    assert_eq!(
        gate_tile(None, key_base, target),
        TerrainTileGate::RequiresFull {
            held: None,
            base: key_base
        },
        "an increment cannot install a tile the receiver never held"
    );
    // The diagnostic names are part of the observable surface.
    assert_eq!(TerrainTileGate::Apply.as_str(), "apply");
    assert_eq!(TerrainTileGate::AlreadyCurrent.as_str(), "already_current");
    assert_eq!(
        TerrainTileGate::Stale {
            held: version(1),
            target
        }
        .as_str(),
        "stale"
    );
    assert!(TerrainTileGate::Apply.is_applicable());
    assert!(!TerrainTileGate::Stale {
        held: version(1),
        target
    }
    .is_applicable());
}

#[test]
fn replayed_delta_is_idempotent() {
    let delta = small_delta();
    let mut state = TerrainState::new(BUDGET).unwrap();
    install_increment_base(&mut state);
    let first = state.apply(&delta).unwrap();
    assert_eq!(first.applied(), 2);
    assert_eq!(first.samples(), 20);
    assert!(!first.is_noop());
    let fingerprint = state.fingerprint();
    let second = state.apply(&delta).unwrap();
    assert_eq!(second.applied(), 0);
    assert_eq!(second.unchanged(), 2);
    assert!(second.is_noop(), "a replay may not write anything");
    assert_eq!(
        state.fingerprint(),
        fingerprint,
        "a replay changed the state"
    );
    assert_eq!(state.version(delta.tiles()[0].key()), Some(version(2)));
}

#[test]
fn stale_delta_is_refused_and_changes_nothing() {
    // An older authority reply: the tile is already ahead of it.
    let stale = TerrainDelta::new(
        1,
        2,
        vec![TerrainTileChange::incremental(
            tile(0, 3, 1, 2),
            version(1),
            version(2),
            4,
            rect([0, 0], [1, 1]),
            vec![1, -2, 3, -4],
        )
        .unwrap()],
    )
    .unwrap();
    let mut ahead = TerrainState::new(BUDGET).unwrap();
    ahead.apply(&multi_chunk_delta_full_tile()).unwrap();
    let fingerprint = ahead.fingerprint();
    let refused = ahead.apply(&stale);
    assert!(
        matches!(
            refused,
            Err(TerrainError::TileRefused {
                gate: TerrainTileGate::Stale { .. },
                ..
            })
        ),
        "a stale tile must be refused: {refused:?}"
    );
    assert_eq!(
        ahead.fingerprint(),
        fingerprint,
        "a refusal changed the state"
    );
    // The same delta against a receiver holding nothing needs a full tile.
    let needs_full = TerrainState::new(BUDGET).unwrap().apply(&stale);
    assert!(matches!(
        needs_full,
        Err(TerrainError::TileRefused {
            gate: TerrainTileGate::RequiresFull { .. },
            ..
        })
    ));
}

/// Installs revision 1 of `small_delta`'s increment tile.
///
/// An increment is placeable only on top of the revision it names, so a test
/// that starts from a fresh client must install that revision first. This is
/// the convergence path itself: full replacement first, increments afterwards.
fn install_increment_base(state: &mut TerrainState) {
    let install = TerrainDelta::new(
        0,
        1,
        vec![TerrainTileChange::full(tile(0, 3, 1, 2), version(1), 4, heights(4, 0)).unwrap()],
    )
    .unwrap();
    state.apply(&install).unwrap();
}

/// A delta whose single tile is a full replacement of the increment's tile.
fn multi_chunk_delta_full_tile() -> TerrainDelta {
    let change = TerrainTileChange::full(tile(0, 3, 1, 2), version(6), 4, heights(4, 21)).unwrap();
    TerrainDelta::new(5, 6, vec![change]).unwrap()
}

#[test]
fn requires_full_then_full_replacement_recovers() {
    let mut state = TerrainState::new(BUDGET).unwrap();
    // The client holds revision 4 of the tile; the authority's increment
    // advertises base 3, so the increment cannot be placed.
    let installed = TerrainDelta::new(
        3,
        4,
        vec![TerrainTileChange::full(tile(0, 3, 1, 2), version(4), 4, heights(4, 1)).unwrap()],
    )
    .unwrap();
    state.apply(&installed).unwrap();
    let increment = TerrainDelta::new(
        3,
        5,
        vec![TerrainTileChange::incremental(
            tile(0, 3, 1, 2),
            version(3),
            version(5),
            4,
            rect([0, 0], [0, 0]),
            vec![100],
        )
        .unwrap()],
    )
    .unwrap();
    assert_eq!(
        state.gate(&increment.tiles()[0]),
        TerrainTileGate::RequiresFull {
            held: Some(version(4)),
            base: version(3)
        }
    );
    assert!(matches!(
        state.apply(&increment),
        Err(TerrainError::TileRefused { .. })
    ));
    // The client asks for exactly this tile, not the whole scene.
    let request = TerrainResyncRequest::new(4, vec![tile(0, 3, 1, 2)]).unwrap();
    assert!(request.contains(tile(0, 3, 1, 2)));
    assert!(!request.contains(tile(1, 2, 0, 3)));
    // The full replacement applies from the drifted revision.
    state.apply(&multi_chunk_delta_full_tile()).unwrap();
    assert_eq!(state.version(tile(0, 3, 1, 2)), Some(version(6)));
    assert_eq!(
        state.heights(tile(0, 3, 1, 2)),
        Some(heights(4, 21).as_slice())
    );
}

#[test]
fn apply_is_all_or_nothing_when_one_tile_is_refused() {
    let mut state = TerrainState::new(BUDGET).unwrap();
    let install = TerrainDelta::new(
        1,
        2,
        vec![
            TerrainTileChange::full(tile(0, 2, 0, 0), version(2), 2, heights(2, 1)).unwrap(),
            TerrainTileChange::full(tile(0, 2, 1, 0), version(7), 2, heights(2, 2)).unwrap(),
        ],
    )
    .unwrap();
    state.apply(&install).unwrap();
    let fingerprint = state.fingerprint();
    // Tile A applies cleanly; tile B is already ahead, so the whole delta fails.
    let mixed = TerrainDelta::new(
        1,
        2,
        vec![
            TerrainTileChange::incremental(
                tile(0, 2, 0, 0),
                version(2),
                version(3),
                2,
                rect([0, 0], [0, 0]),
                vec![5],
            )
            .unwrap(),
            TerrainTileChange::incremental(
                tile(0, 2, 1, 0),
                version(1),
                version(2),
                2,
                rect([0, 0], [0, 0]),
                vec![5],
            )
            .unwrap(),
        ],
    )
    .unwrap();
    let refused = state.apply(&mixed);
    assert!(
        matches!(
            refused,
            Err(TerrainError::TileRefused {
                gate: TerrainTileGate::Stale { .. },
                ..
            })
        ),
        "the second tile must be refused: {refused:?}"
    );
    assert_eq!(state.fingerprint(), fingerprint, "a partial apply leaked");
    assert_eq!(
        state.version(tile(0, 2, 0, 0)),
        Some(version(2)),
        "the first tile was written despite the refusal"
    );
}

#[test]
fn apply_refuses_a_grid_change_atomically() {
    let mut state = TerrainState::new(BUDGET).unwrap();
    state.apply(&multi_chunk_delta_full_tile()).unwrap();
    let fingerprint = state.fingerprint();
    let wrong_grid = TerrainDelta::new(
        6,
        7,
        vec![TerrainTileChange::incremental(
            tile(0, 3, 1, 2),
            version(6),
            version(7),
            8,
            rect([0, 0], [0, 0]),
            vec![1],
        )
        .unwrap()],
    )
    .unwrap();
    let refused = state.apply(&wrong_grid);
    assert!(
        matches!(
            refused,
            Err(TerrainError::GridMismatch {
                held: 4,
                change: 8,
                ..
            })
        ),
        "a grid change needs a full replacement: {refused:?}"
    );
    assert_eq!(state.fingerprint(), fingerprint);
}

#[test]
fn apply_refuses_an_overflowing_height_atomically() {
    let mut state = TerrainState::new(BUDGET).unwrap();
    let saturated = TerrainDelta::new(
        1,
        2,
        vec![TerrainTileChange::full(tile(0, 1, 0, 0), version(2), 2, vec![i64::MAX; 4]).unwrap()],
    )
    .unwrap();
    state.apply(&saturated).unwrap();
    let fingerprint = state.fingerprint();
    let overflow = TerrainDelta::new(
        2,
        3,
        vec![TerrainTileChange::incremental(
            tile(0, 1, 0, 0),
            version(2),
            version(3),
            2,
            rect([1, 1], [1, 1]),
            vec![1],
        )
        .unwrap()],
    )
    .unwrap();
    let refused = state.apply(&overflow);
    assert!(
        matches!(
            refused,
            Err(TerrainError::HeightOverflow {
                current: i64::MAX,
                delta: 1,
                ..
            })
        ),
        "adding one to a saturated sample must fail: {refused:?}"
    );
    assert_eq!(state.fingerprint(), fingerprint);
    assert_eq!(state.height_mm(tile(0, 1, 0, 0), [1, 1]), Some(i64::MAX));
}

#[test]
fn increment_applies_only_inside_its_span() {
    let mut state = TerrainState::new(BUDGET).unwrap();
    let base = heights(4, 0);
    let install = TerrainDelta::new(
        1,
        2,
        vec![TerrainTileChange::full(tile(0, 2, 1, 1), version(2), 4, base.clone()).unwrap()],
    )
    .unwrap();
    state.apply(&install).unwrap();
    let patch = TerrainDelta::new(
        2,
        3,
        vec![TerrainTileChange::incremental(
            tile(0, 2, 1, 1),
            version(2),
            version(3),
            4,
            TerrainChangeSpan::Runs(vec![TerrainSampleRun::new(1, 1, 2).unwrap()]),
            vec![10, -10],
        )
        .unwrap()],
    )
    .unwrap();
    state.apply(&patch).unwrap();
    let expected: Vec<i64> = base
        .iter()
        .enumerate()
        .map(|(ordinal, height)| {
            let x = ordinal % 4;
            let y = ordinal / 4;
            if y == 1 && (x == 1 || x == 2) {
                height + 10 - 2 * (x as i64 - 1) * 10
            } else {
                *height
            }
        })
        .collect();
    assert_eq!(state.heights(tile(0, 2, 1, 1)), Some(expected.as_slice()));
    assert_eq!(state.version(tile(0, 2, 1, 1)), Some(version(3)));
}

#[test]
fn change_span_counts_runs_and_windows() {
    let window = TerrainSampleWindow::new([1, 2], [3, 5]).unwrap();
    assert_eq!(window.count(), 3 * 4);
    assert!(window.contains([1, 2]));
    assert!(window.contains([3, 5]));
    assert!(!window.contains([0, 2]));
    assert!(!window.contains([4, 5]));
    assert_eq!(TerrainSampleWindow::new([2, 0], [1, 0]), None);
    let runs = TerrainChangeSpan::Runs(vec![
        TerrainSampleRun::new(0, 0, 2).unwrap(),
        TerrainSampleRun::new(2, 1, 3).unwrap(),
    ]);
    assert_eq!(runs.samples(), 5);
    assert!(runs.contains([0, 0]));
    assert!(runs.contains([3, 2]));
    assert!(!runs.contains([2, 1]));
    assert_eq!(runs.tag(), SPAN_RUNS);
    assert_eq!(rect([0, 0], [0, 0]).tag(), SPAN_RECT);
    assert_eq!(TerrainSampleRun::new(0, 0, 0), None);
    assert_eq!(
        TerrainSampleRun::new(0, u32::MAX, 1).and_then(TerrainSampleRun::end),
        None
    );
    assert!(!TerrainSampleRun::new(0, 0, 1).unwrap().is_empty());
}

#[test]
fn span_outside_the_tile_is_rejected() {
    let key = tile(0, 2, 0, 0);
    let outside = rect([0, 0], [8, 8]);
    assert_eq!(
        outside.validate(key, 4),
        Err(TerrainError::SpanOutOfTile {
            key,
            span: outside.clone()
        })
    );
    let change = TerrainTileChange::incremental(
        key,
        version(1),
        version(2),
        4,
        rect([0, 0], [4, 4]),
        deltas(25, 0),
    );
    assert!(matches!(change, Err(TerrainError::SpanOutOfTile { .. })));
}

#[test]
fn tile_change_validation_is_fail_closed() {
    // A version that does not advance.
    assert_eq!(
        TerrainTileChange::full(tile(0, 1, 0, 0), version(0), 2, vec![0; 4]),
        Err(TerrainError::TileVersionSpan {
            key: tile(0, 1, 0, 0),
            base: 0,
            target: 0
        })
    );
    // A full replacement must carry one value per sample.
    assert!(matches!(
        TerrainTileChange::full(tile(0, 1, 0, 0), version(1), 2, vec![0; 3]),
        Err(TerrainError::InvalidSampleCount {
            declared: 3,
            expected: 4
        })
    ));
    // An increment cannot claim the empty base: that is a full replacement.
    assert!(matches!(
        TerrainTileChange::incremental(
            tile(0, 1, 0, 0),
            TerrainTileVersion::ZERO,
            version(2),
            2,
            rect([0, 0], [0, 0]),
            vec![1],
        ),
        Err(TerrainError::IncrementalWithoutBase { .. })
    ));
    // A zero grid is unusable.
    assert!(matches!(
        TerrainTileChange::full(tile(0, 1, 0, 0), version(1), 0, Vec::new()),
        Err(TerrainError::InvalidGrid(0))
    ));
}

#[test]
fn delta_requires_a_strictly_ascending_tile_list() {
    let a = TerrainTileChange::full(tile(0, 1, 0, 0), version(2), 2, vec![0; 4]).unwrap();
    let duplicate = TerrainDelta::new(1, 2, vec![a.clone(), a.clone()]);
    assert_eq!(
        duplicate,
        Err(TerrainError::DuplicateTile(tile(0, 1, 0, 0)))
    );
    let b = TerrainTileChange::full(tile(0, 1, 1, 0), version(2), 2, vec![0; 4]).unwrap();
    let descending = TerrainDelta::new(1, 2, vec![b, a]);
    assert!(matches!(
        descending,
        Err(TerrainError::NotCanonicalTile { .. })
    ));
    // A chunk header needs a strictly increasing generation span.
    assert_eq!(
        TerrainDelta::new(4, 4, Vec::new()),
        Err(TerrainError::InvalidVersionSpan { base: 4, target: 4 })
    );
}

#[test]
fn budget_rejects_every_dimension_it_declares() {
    let delta = small_delta();
    let too_few_tiles = TerrainBudget::new(64 * 1024, 1, 1 << 20, 512, TerrainRatio::WHOLE);
    assert!(matches!(
        delta.validate(&too_few_tiles),
        Err(TerrainError::BudgetExceeded {
            kind: TerrainBudgetKind::Tiles,
            ..
        })
    ));
    let too_few_samples = TerrainBudget::new(64 * 1024, 1024, 4, 512, TerrainRatio::WHOLE);
    assert!(matches!(
        delta.validate(&too_few_samples),
        Err(TerrainError::BudgetExceeded {
            kind: TerrainBudgetKind::Samples,
            ..
        })
    ));
    let too_small_grid = TerrainBudget::new(64 * 1024, 1024, 1 << 20, 2, TerrainRatio::WHOLE);
    assert!(matches!(
        delta.validate(&too_small_grid),
        Err(TerrainError::BudgetExceeded {
            kind: TerrainBudgetKind::Grid,
            ..
        })
    ));
    let tiny_message = TerrainBudget::new(40, 1024, 1 << 20, 512, TerrainRatio::WHOLE);
    assert!(matches!(
        delta.validate(&tiny_message),
        Err(TerrainError::MessageTooSmall { .. })
    ));
    let one_chunk = TerrainBudget::new(64 * 1024, 1024, 1 << 20, 512, TerrainRatio::WHOLE);
    // A body that cannot fit one frame at the transport ceiling is refused.
    let huge = TerrainDelta::new(
        1,
        2,
        vec![TerrainTileChange::full(tile(0, 5, 0, 0), version(2), 128, heights(128, 0)).unwrap()],
    )
    .unwrap();
    let narrow = TerrainBudget::new(256, 1024, 1 << 20, 512, TerrainRatio::WHOLE);
    assert!(matches!(
        huge.validate(&narrow),
        Err(TerrainError::MessageTooLarge { .. })
    ));
    // The same delta chunks cleanly once the split size is realistic.
    assert!(huge.encode_frames(&one_chunk, 16 * 1024).is_ok());
}

#[test]
fn chunk_count_ceiling_is_enforced() {
    let delta = multi_chunk_delta(16);
    let error = delta.encode_frames(&BUDGET, 1).unwrap_err();
    assert!(
        matches!(error, TerrainError::InvalidChunkCount(total) if total > MAX_TERRAIN_CHUNKS),
        "a body split one byte per chunk must exceed the chunk ceiling: {error:?}"
    );
}

#[test]
fn ratio_is_a_sender_policy_not_a_wire_rule() {
    let strict = BUDGET.with_ratio(TerrainRatio::new(1, 8));
    // 16 of 64 samples is over 1/8, so the sender must downgrade the tile.
    let wide = TerrainTileChange::incremental(
        tile(0, 3, 1, 2),
        version(1),
        version(2),
        8,
        rect([0, 0], [3, 3]),
        deltas(16, 0),
    )
    .unwrap();
    assert_eq!(
        strict.check_increment_ratio(&wide),
        Err(TerrainError::DeltaRatioExceeded {
            key: tile(0, 3, 1, 2),
            changed: 16,
            total: 64,
            ratio: strict.max_delta_ratio()
        })
    );
    // A full replacement has nothing cheaper to downgrade to.
    let full = TerrainTileChange::full(tile(0, 3, 1, 2), version(2), 8, heights(8, 0)).unwrap();
    assert_eq!(strict.check_increment_ratio(&full), Ok(()));
    // And the receiver still accepts the wide increment: the ratio is a
    // sending decision, so refusing it on receive would be a convergence bug.
    let mut state = TerrainState::new(BUDGET).unwrap();
    let install = TerrainDelta::new(
        1,
        2,
        vec![TerrainTileChange::full(tile(0, 3, 1, 2), version(1), 8, heights(8, 0)).unwrap()],
    )
    .unwrap();
    state.apply(&install).unwrap();
    let wide_delta = TerrainDelta::new(1, 2, vec![wide]).unwrap();
    assert!(
        state.apply(&wide_delta).is_ok(),
        "the receiver must accept it"
    );
    assert_eq!(
        wide_delta.validate(&strict),
        Ok(()),
        "validate is not a ratio gate"
    );
}

#[test]
fn ratio_validation_rejects_unusable_fractions() {
    assert_eq!(
        TerrainRatio::new(0, 4).validate(),
        Err(TerrainError::InvalidRatio)
    );
    assert_eq!(
        TerrainRatio::new(4, 0).validate(),
        Err(TerrainError::InvalidRatio)
    );
    assert_eq!(
        TerrainRatio::new(5, 4).validate(),
        Err(TerrainError::InvalidRatio)
    );
    assert_eq!(TerrainRatio::new(1, 1).validate(), Ok(()));
    assert!(TerrainRatio::new(1, 4).permits(16, 64));
    assert!(!TerrainRatio::new(1, 4).permits(17, 64));
    assert!(TerrainRatio::WHOLE.permits(64, 64));
}

#[test]
fn resync_request_round_trips_and_orders_its_tiles() {
    let request = TerrainResyncRequest::new(4, vec![tile(0, 1, 0, 0), tile(3, 2, 1, 1)]).unwrap();
    let frame = encode_frame(&TerrainFrame::ResyncRequest(request.clone()), &BUDGET).unwrap();
    assert_eq!(frame.len(), request.encoded_len());
    assert_eq!(
        frame.len(),
        TERRAIN_RESYNC_OVERHEAD + 2 * TERRAIN_TILE_KEY_BYTES
    );
    let decoded = decode_frame(&frame, &BUDGET).unwrap();
    assert_eq!(decoded, TerrainFrame::ResyncRequest(request.clone()));
    assert_eq!(decoded.resync_request(), Some(&request));
    assert_eq!(decoded.chunk(), None);
    assert!(!request.is_all());
    assert_eq!(request.have(), 4);
    // Unsorted keys are refused at construction and on the wire.
    assert!(matches!(
        TerrainResyncRequest::new(4, vec![tile(3, 2, 1, 1), tile(0, 1, 0, 0)]),
        Err(TerrainError::NotCanonicalTile { .. })
    ));
    assert_eq!(
        TerrainResyncRequest::new(0, Vec::new()).unwrap().is_all(),
        true
    );
}

#[test]
fn frame_header_violations_are_rejected() {
    let delta = small_delta();
    let frame = delta.encode_frames(&BUDGET, usize::MAX).unwrap()[0].clone();
    // total == 0.
    let mut zero_total = frame.clone();
    zero_total[22..24].copy_from_slice(&0_u16.to_le_bytes());
    assert!(matches!(
        decode_frame(&repatch(zero_total), &BUDGET),
        Err(TerrainError::InvalidChunkCount(0))
    ));
    // total above the protocol ceiling.
    let mut huge_total = frame.clone();
    huge_total[22..24].copy_from_slice(&(MAX_TERRAIN_CHUNKS + 1).to_le_bytes());
    assert!(matches!(
        decode_frame(&repatch(huge_total), &BUDGET),
        Err(TerrainError::InvalidChunkCount(_))
    ));
    // index == 0.
    let mut zero_index = frame.clone();
    zero_index[24..26].copy_from_slice(&0_u16.to_le_bytes());
    assert!(matches!(
        decode_frame(&repatch(zero_index), &BUDGET),
        Err(TerrainError::InvalidChunkIndex { index: 0, .. })
    ));
    // A wrong magic.
    let mut bad_magic = frame.clone();
    bad_magic[0] = b'X';
    assert!(matches!(
        decode_frame(&bad_magic, &BUDGET),
        Err(TerrainError::InvalidMagic(_))
    ));
    // An unsupported version.
    let mut bad_version = frame.clone();
    bad_version[4] = 2;
    assert!(matches!(
        decode_frame(&bad_version, &BUDGET),
        Err(TerrainError::UnsupportedVersion(2))
    ));
    // An unsupported kind.
    let mut bad_kind = frame.clone();
    bad_kind[5] = 9;
    assert!(matches!(
        decode_frame(&bad_kind, &BUDGET),
        Err(TerrainError::UnsupportedKind(9))
    ));
    // A truncated trailing checksum: the last four bytes are read as the
    // trailer, so dropping one byte shifts the payload into it and the checksum
    // no longer matches. The variant is a checksum mismatch, not a silent
    // accept; `every_prefix_of_a_frame_and_body_is_refused` sweeps the rest.
    assert!(matches!(
        decode_frame(&frame[..frame.len() - 1], &BUDGET),
        Err(TerrainError::ChunkChecksumMismatch { .. })
    ));
    // A flipped checksum byte is a checksum mismatch, not a silent accept.
    let mut bad_checksum = frame.clone();
    let last = bad_checksum.len() - 1;
    bad_checksum[last] ^= 0xff;
    assert!(matches!(
        decode_frame(&bad_checksum, &BUDGET),
        Err(TerrainError::ChunkChecksumMismatch { .. })
    ));
    // A frame larger than the budget.
    // Room for a header and nothing else: the frame itself is over the limit,
    // while the budget is still large enough to be a usable budget at all.
    let narrow = TerrainBudget::new(
        CHUNK_FRAME_OVERHEAD + 8,
        1024,
        1 << 20,
        512,
        TerrainRatio::WHOLE,
    );
    assert!(matches!(
        decode_frame(&frame, &narrow),
        Err(TerrainError::MessageTooLarge { .. })
    ));
}

#[test]
fn every_prefix_of_a_frame_and_body_is_refused() {
    let delta = small_delta();
    let body = delta.encode_body().unwrap();
    let frame = delta.encode_frames(&BUDGET, usize::MAX).unwrap()[0].clone();
    assert_eq!(
        TerrainDelta::decode_body(&[], delta.base(), delta.target(), &BUDGET),
        Err(TerrainError::UnexpectedEof)
    );
    for len in 1..body.len() {
        let decoded =
            TerrainDelta::decode_body(&body[..len], delta.base(), delta.target(), &BUDGET);
        if let Ok(decoded) = decoded {
            assert_ne!(decoded, delta, "body prefix {len} decoded to the original");
        }
    }
    for len in 0..frame.len() {
        let decoded = decode_frame(&frame[..len], &BUDGET);
        if let Ok(frame) = decoded {
            let TerrainFrame::DeltaChunk(chunk) = frame else {
                panic!("a truncated frame became a resync request");
            };
            let mut assembler = TerrainChunkAssembler::new(BUDGET).unwrap();
            if let Ok(TerrainAssembly::Complete(decoded)) = assembler.push(&chunk) {
                assert_ne!(decoded, delta, "frame prefix {len} decoded to the original");
            }
        }
    }
}

#[test]
fn every_single_bit_flip_is_refused_or_changes_the_value() {
    let delta = small_delta();
    let body = delta.encode_body().unwrap();
    for bit in 0..body.len() * 8 {
        let mut mutated = body.clone();
        mutated[bit / 8] ^= 1 << (bit % 8);
        if let Ok(decoded) =
            TerrainDelta::decode_body(&mutated, delta.base(), delta.target(), &BUDGET)
        {
            assert_ne!(
                decoded, delta,
                "bit {bit} of the body decoded to the original"
            );
        }
    }
    let frame = delta.encode_frames(&BUDGET, usize::MAX).unwrap()[0].clone();
    for bit in 0..frame.len() * 8 {
        let mut mutated = frame.clone();
        mutated[bit / 8] ^= 1 << (bit % 8);
        let Ok(frame) = decode_frame(&mutated, &BUDGET) else {
            continue;
        };
        let TerrainFrame::DeltaChunk(chunk) = frame else {
            panic!("a bit flip turned a chunk into a resync request");
        };
        let mut assembler = TerrainChunkAssembler::new(BUDGET).unwrap();
        if let Ok(TerrainAssembly::Complete(decoded)) = assembler.push(&chunk) {
            assert_ne!(
                decoded, delta,
                "bit {bit} of the frame decoded to the original"
            );
        }
    }
}

#[test]
fn random_mutations_are_refused_or_change_the_value() {
    let delta = small_delta();
    let body = delta.encode_body().unwrap();
    let mut rng = Rng::seeded();
    for _ in 0..512 {
        let mut mutated = body.clone();
        let flips = 1 + rng.next_usize(3);
        for _ in 0..flips {
            let at = rng.next_usize(mutated.len());
            let mask = 1_u8 << (rng.next_usize(8) as u8);
            mutated[at] ^= mask;
        }
        if let Ok(decoded) =
            TerrainDelta::decode_body(&mutated, delta.base(), delta.target(), &BUDGET)
        {
            assert_ne!(decoded, delta, "a random mutation decoded to the original");
        }
    }
    // The same corpus over frames, including the trailing checksum.
    let mut frames = delta.encode_frames(&BUDGET, 24).unwrap();
    for _ in 0..512 {
        let at = rng.next_usize(frames.len());
        let byte = rng.next_usize(frames[at].len());
        let mask = 1_u8 << (rng.next_usize(8) as u8);
        frames[at][byte] ^= mask;
        if let Ok(TerrainFrame::DeltaChunk(chunk)) = decode_frame(&frames[at], &BUDGET) {
            let mut assembler = TerrainChunkAssembler::new(BUDGET).unwrap();
            if let Ok(TerrainAssembly::Complete(decoded)) = assembler.push(&chunk) {
                assert_ne!(
                    decoded, delta,
                    "a random frame mutation decoded to the original"
                );
            }
        }
        frames[at][byte] ^= mask;
    }
}

#[test]
fn class_mapping_reuses_the_existing_response_classes() {
    assert_eq!(
        TerrainTickPlanner::class_for(&small_delta()),
        ResponseClass::Resync,
        "a delta that installs a whole tile is a resync"
    );
    let increments = TerrainDelta::new(
        1,
        2,
        vec![TerrainTileChange::incremental(
            tile(0, 3, 1, 2),
            version(1),
            version(2),
            4,
            rect([0, 0], [0, 0]),
            vec![1],
        )
        .unwrap()],
    )
    .unwrap();
    assert_eq!(
        TerrainTickPlanner::class_for(&increments),
        ResponseClass::ChunkRetransmit,
        "an in-place patch is bulk chunk delivery"
    );
}

#[test]
fn plan_tick_skips_what_the_receiver_already_holds() {
    let delta = small_delta();
    let mut planner = TerrainTickPlanner::new(BUDGET).unwrap();
    let mut guard = AmplificationGuard::new(AmplificationPolicy::DEFAULT_RESYNC).unwrap();
    planner
        .note_request(&TerrainResyncRequest::all(0), &mut guard)
        .unwrap();
    let tick = planner.plan_tick(&delta, &mut guard).unwrap();
    assert_eq!(tick.frames().len(), 1);
    assert!(tick.downgraded().is_empty());
    assert!(tick.skipped().is_empty());
    assert_eq!(tick.samples(), 20);
    assert!(tick.bytes() > 0);
    // Once delivery is recorded, the same delta costs nothing to plan again.
    planner.note_delivered(&delta);
    assert_eq!(planner.held_version(tile(0, 3, 1, 2)), Some(version(2)));
    let quiet = planner.plan_tick(&delta, &mut guard).unwrap();
    assert!(quiet.is_empty(), "a repeated delta must not be re-sent");
    assert_eq!(quiet.skipped().len(), 2);
    assert_eq!(quiet.bytes(), 0);
    // Rebuilding the belief restores the work.
    planner.reset();
    assert!(planner.held_version(tile(0, 3, 1, 2)).is_none());
    assert_eq!(
        planner
            .plan_tick(&delta, &mut guard)
            .unwrap()
            .frames()
            .len(),
        1
    );
}

#[test]
fn plan_tick_downgrades_a_wide_increment_instead_of_truncating() {
    let strict = BUDGET.with_ratio(TerrainRatio::new(1, 8));
    let planner = TerrainTickPlanner::new(strict).unwrap();
    let mut guard = AmplificationGuard::new(AmplificationPolicy::DEFAULT_RESYNC).unwrap();
    planner
        .note_request(&TerrainResyncRequest::all(0), &mut guard)
        .unwrap();
    let wide = TerrainDelta::new(
        1,
        2,
        vec![TerrainTileChange::incremental(
            tile(0, 3, 1, 2),
            version(1),
            version(2),
            8,
            rect([0, 0], [3, 3]),
            deltas(16, 0),
        )
        .unwrap()],
    )
    .unwrap();
    let tick = planner.plan_tick(&wide, &mut guard).unwrap();
    assert_eq!(tick.downgraded(), &[tile(0, 3, 1, 2)]);
    assert!(tick.frames().is_empty(), "the increment must not be sent");
    assert_eq!(tick.bytes(), 0, "nothing was truncated into a frame");
    assert!(planner.held_version(tile(0, 3, 1, 2)).is_none());
    // The authority answers with the whole tile, which the client can take.
    let full = TerrainDelta::new(
        1,
        2,
        vec![TerrainTileChange::full(tile(0, 3, 1, 2), version(2), 8, heights(8, 0)).unwrap()],
    )
    .unwrap();
    let recovered = planner.plan_tick(&full, &mut guard).unwrap();
    assert_eq!(recovered.frames().len(), 1);
    assert!(recovered.downgraded().is_empty());
    let mut client = TerrainState::new(BUDGET).unwrap();
    client
        .apply(&reassemble(recovered.frames(), &BUDGET))
        .unwrap();
    assert_eq!(client.version(tile(0, 3, 1, 2)), Some(version(2)));
}

#[test]
fn plan_tick_refuses_the_whole_reply_when_the_ledger_says_no() {
    let planner = TerrainTickPlanner::new(BUDGET).unwrap();
    let mut guard = AmplificationGuard::new(AmplificationPolicy::DEFAULT_RESYNC).unwrap();
    // A small request earns a small credit; a large full replacement exceeds it.
    let credit = planner
        .note_request(&TerrainResyncRequest::all(0), &mut guard)
        .unwrap();
    assert!(credit > 0, "a request must earn credit");
    let big = TerrainDelta::new(
        1,
        2,
        vec![TerrainTileChange::full(tile(0, 8, 0, 0), version(2), 96, heights(96, 0)).unwrap()],
    )
    .unwrap();
    let refused = planner.plan_tick(&big, &mut guard);
    assert!(
        matches!(refused, Err(TerrainError::Amplification(_))),
        "the ledger must refuse the whole reply: {refused:?}"
    );
    assert!(planner.held_version(tile(0, 8, 0, 0)).is_none());
}

#[test]
fn frame_loop_seam_delivers_a_tagged_frame_to_a_client_state() {
    let planner = TerrainTickPlanner::new(BUDGET).unwrap();
    let mut guard = AmplificationGuard::new(AmplificationPolicy::DEFAULT_RESYNC).unwrap();
    planner
        .note_request(&TerrainResyncRequest::all(0), &mut guard)
        .unwrap();
    let delta = small_delta();
    let tick = planner.plan_tick(&delta, &mut guard).unwrap();
    // This is the shape the driver's tick loop needs: one tag, then the frame.
    let datagrams: Vec<Vec<u8>> = tick
        .frames()
        .iter()
        .map(|frame| {
            let mut datagram = Vec::with_capacity(frame.len() + 1);
            datagram.push(TERRAIN_FRAME_TAG);
            datagram.extend_from_slice(frame);
            datagram
        })
        .collect();
    assert_eq!(datagrams.len(), 1);
    assert_eq!(datagrams[0][0], 4, "terrain takes the next free tag");
    let mut assembler = TerrainChunkAssembler::new(BUDGET).unwrap();
    let mut state = TerrainState::new(BUDGET).unwrap();
    install_increment_base(&mut state);
    for datagram in &datagrams {
        assert_eq!(datagram[0], TERRAIN_FRAME_TAG);
        let TerrainFrame::DeltaChunk(chunk) = decode_frame(&datagram[1..], &BUDGET).unwrap() else {
            panic!("a terrain frame is a chunk");
        };
        if let TerrainAssembly::Complete(decoded) = assembler.push(&chunk).unwrap() {
            state.apply(&decoded).unwrap();
        }
    }
    assert_eq!(state.tile_count(), 2);
    assert_eq!(state.version(tile(0, 3, 1, 2)), Some(version(2)));
    // The client's converged state and the authority's delta agree on bytes.
    assert_eq!(
        state.heights(tile(1, 2, 0, 3)),
        Some(heights(4, 5).as_slice())
    );
}

#[test]
fn wire_kind_carries_terrain_and_session_gates_publishers() {
    let delta = small_delta();
    let frames = delta.encode_frames(&BUDGET, usize::MAX).unwrap();
    let chunk = decode_chunks(&frames, &BUDGET).into_iter().next().unwrap();
    let message = WorldMessage::Terrain(TerrainFrame::DeltaChunk(chunk.clone()));
    let packet = TransportPacket::Data {
        session: SessionId(3),
        sequence: 1,
        message: message.clone(),
    };
    let bytes = encode_packet(&packet).unwrap();
    // The transport kind byte sits after magic, version, session, and sequence.
    assert_eq!(
        bytes[4 + 1 + 16 + 8],
        7,
        "terrain must use the next free kind"
    );
    assert_eq!(decode_packet(&bytes).unwrap(), packet);
    // A resync request travels the same kind.
    let request = TerrainResyncRequest::new(2, vec![tile(0, 3, 1, 2)]).unwrap();
    let request_packet = TransportPacket::Data {
        session: SessionId(3),
        sequence: 2,
        message: WorldMessage::Terrain(TerrainFrame::ResyncRequest(request)),
    };
    let request_bytes = encode_packet(&request_packet).unwrap();
    assert_eq!(decode_packet(&request_bytes).unwrap(), request_packet);
    // Only the world authority may publish a terrain chunk.
    let mut authority = authority_session(7);
    assert_eq!(authority.send(message.clone()).unwrap(), 1);
    let mut read_only = read_only_session();
    assert_eq!(
        read_only.send(message.clone()),
        Err(SessionError::Permission(PermissionError::ReadOnly))
    );
    // A resync request is not a publish, so a read-only client may ask.
    let mut client = authority_session(8);
    assert_eq!(
        client
            .send(WorldMessage::Terrain(TerrainFrame::ResyncRequest(
                TerrainResyncRequest::all(1)
            )))
            .unwrap(),
        1
    );
}

#[test]
fn wire_rejects_a_corrupted_terrain_payload() {
    let delta = small_delta();
    let frames = delta.encode_frames(&BUDGET, usize::MAX).unwrap();
    let chunk = decode_chunks(&frames, &BUDGET).into_iter().next().unwrap();
    let packet = TransportPacket::Data {
        session: SessionId(3),
        sequence: 1,
        message: WorldMessage::Terrain(TerrainFrame::DeltaChunk(chunk)),
    };
    let bytes = encode_packet(&packet).unwrap();
    // The payload sits after the 34-byte header; corrupt its trailing checksum.
    let mut corrupted = bytes.clone();
    let last = corrupted.len() - 1;
    corrupted[last] ^= 0xff;
    let error = decode_packet(&corrupted).unwrap_err();
    assert!(
        matches!(error, crate::WireCodecError::Terrain(_)),
        "a corrupted terrain payload must surface as a terrain error: {error:?}"
    );
}
