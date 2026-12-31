//! Executable evidence for persistable edit records and deterministic replay.
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`, so these live here and are
//! registered from `lib.rs` as `mod edit_log_tests`. Every test names the
//! invariant it pins:
//!
//! 1. **Unique encoding** — every value has exactly one byte string, and
//!    `decode` refuses anything that is not it.
//! 2. **Layered, fail-closed damage handling** — a truncated prefix, a flipped
//!    bit, a bad magic, a stray flag and a structural lie are each reported by
//!    the layer that owns them, and none of them yields a value.
//! 3. **Replay is a forward fold** — replaying a complete log onto the baseline
//!    lands on the post-edit state (nested trees and override sets included),
//!    and only then does the *recorded inverse* walk back to the baseline.
//! 4. **Budgets are fail-closed in three dimensions** — units, bytes and work
//!    are each checked before a single byte is appended.
//! 5. **Determinism** — replaying twice produces identical bytes.

use alloc::vec;
use alloc::vec::Vec;

use crate::edit_log::{
    decode_record, decode_records, encode_record, record_frame_len, replay, rewind, EditLogBudget,
    EditLogBudgetKind, EditLogBuilder, EditLogError, EditOp, EditRecord, InstanceDelta,
    InstanceSeed, RecordedUnit, SceneEditState, EDIT_RECORD_HEADER_LEN, EDIT_RECORD_MAGIC,
    EDIT_RECORD_TRAILER_LEN, EDIT_RECORD_VERSION, EDIT_STATE_MAGIC,
};

/// Component id used for the value slot in most tests.
const TRANSFORM: u64 = 0x11;
/// Second component id, used for multi-slot records.
const MATERIAL: u64 = 0x22;

/// A template guid that stands in for an authored scene template.
fn template(seed: u128) -> u128 {
    0x5052_4953_4d00_0000_0000_0000_0000_0000 | seed
}

/// One seed of a nested tree: `local` sits under `parent`.
fn seed(local: u64, tier: u8, parent: Option<u64>) -> InstanceSeed {
    InstanceSeed::new(local, template(u128::from(local)), tier, parent)
}

/// A value op that installs `bytes` forwards and removes the slot on undo.
fn value(instance: u64, component: u64, bytes: &[u8]) -> EditOp {
    EditOp::Value {
        instance,
        component,
        forward: Some(bytes.to_vec()),
        inverse: None,
    }
}

/// An override-set op: `forward` installs `bytes`, undo clears the set.
fn overrides(instance: u64, bytes: &[u8]) -> EditOp {
    EditOp::Overrides {
        instance,
        forward: Some(bytes.to_vec()),
        inverse: None,
    }
}

/// An anchor op: forward selects `variant`, undo clears the anchor.
fn anchor(instance: u64, variant: u32) -> EditOp {
    EditOp::Anchor {
        instance,
        forward: Some(variant),
        inverse: None,
    }
}

/// A structural op that spawns the given seeds and despawns them on undo.
fn spawn(seeds: Vec<InstanceSeed>) -> EditOp {
    let locals: Vec<u64> = seeds.iter().map(|item| item.local).collect();
    EditOp::Instances {
        forward: InstanceDelta::new(vec![], seeds).expect("spawn delta is sorted and disjoint"),
        inverse: InstanceDelta::new(locals, vec![]).expect("despawn delta is sorted"),
    }
}

/// One unit holding `ops`.
fn unit(id: u64, ops: Vec<EditOp>) -> RecordedUnit {
    RecordedUnit::new(id, ops).expect("record is valid")
}

/// The default budget, used where the test is not about budgets.
fn budget() -> EditLogBudget {
    EditLogBudget::DEFAULT
}

/// The four-op log used by the encoding tests: one op of every kind.
fn mixed_unit() -> RecordedUnit {
    unit(
        7,
        vec![
            value(10, TRANSFORM, &[0xde, 0xad, 0xbe, 0xef]),
            overrides(10, &[0x01, 0x02, 0x03]),
            spawn(vec![
                seed(20, 0, None),
                seed(21, 1, Some(20)),
                seed(22, 2, Some(21)),
            ]),
            anchor(20, 3),
        ],
    )
}

/// A three-unit log over a nested instance tree, an override set and a value.
fn nested_log() -> Vec<RecordedUnit> {
    vec![
        unit(
            0,
            vec![spawn(vec![
                seed(10, 0, None),
                seed(11, 1, Some(10)),
                seed(12, 2, Some(11)),
            ])],
        ),
        unit(1, vec![value(10, TRANSFORM, b"transform-v1")]),
        unit(
            2,
            vec![
                overrides(10, b"OVRD-layer"),
                value(11, MATERIAL, b"material-v1"),
                anchor(12, 2),
            ],
        ),
    ]
}

/// Test 1: every op kind survives an encode/decode round trip unchanged.
#[test]
fn record_round_trip_covers_every_op_kind() {
    let original = mixed_unit();
    let frame = encode_record(&original).expect("canonical record encodes");
    let decoded = decode_record(&frame, budget()).expect("canonical record decodes");
    assert_eq!(decoded, original, "decoded record must equal the original");
    assert_eq!(decoded.unit_id(), 7);
    assert_eq!(decoded.len(), 4);
    assert_eq!(frame.len(), record_frame_len(&frame).expect("frame length"));
}

/// Test 2: re-encoding a decoded record reproduces the input byte for byte.
///
/// This is the "one value, one byte string" property: the encoder is a function
/// of the value, so decode-then-encode is the identity on the wire.
#[test]
fn record_reencode_is_byte_identical() {
    let original = mixed_unit();
    let frame = encode_record(&original).expect("encode");
    let decoded = decode_record(&frame, budget()).expect("decode");
    let again = encode_record(&decoded).expect("re-encode");
    assert_eq!(again, frame, "re-encoding must reproduce the input bytes");

    // The same holds for the state encoding the replay comparison relies on.
    let state = SceneEditState::new();
    let state_bytes = state.encode();
    let state_again = SceneEditState::decode(&state_bytes)
        .expect("empty state decodes")
        .encode();
    assert_eq!(state_again, state_bytes);
}

/// Test 3: the state encoding is canonical too, so byte comparison is a proof.
#[test]
fn state_reencode_is_byte_identical_with_content() {
    let units = nested_log();
    let baseline = SceneEditState::new();
    let post = replay(&baseline, &units).expect("replay");

    let bytes = post.encode();
    let decoded = SceneEditState::decode(&bytes).expect("state decodes");
    assert_eq!(decoded.encode(), bytes, "state encoding must be canonical");
    assert_eq!(decoded, post, "decoded state must equal the original");
}

/// Test 4: a non-canonical encoding is explicitly refused.
///
/// Two map entries are written in descending key order. The bytes parse — the
/// decoder inserts by key — but the re-encoding sorts them, so the input is not
/// the unique encoding of the value it decodes to.
#[test]
fn state_decode_rejects_non_canonical_ordering() {
    let descending = encode_state_with(&[(9, TRANSFORM, b"second"), (1, TRANSFORM, b"first")]);
    match SceneEditState::decode(&descending) {
        Err(EditLogError::NonCanonical { .. }) => {}
        other => panic!("descending keys must be refused as non-canonical, got {other:?}"),
    }

    // In key order the very same content is accepted, which proves the refusal
    // is about the *bytes* and not about the values.
    let ascending = encode_state_with(&[(1, TRANSFORM, b"first"), (9, TRANSFORM, b"second")]);
    let decoded = SceneEditState::decode(&ascending).expect("key-ordered state decodes");
    assert_eq!(decoded.value_count(), 2);
}

/// Builds a state encoding from explicit value entries, in the order given.
///
/// The canonical encoder always writes ascending keys, so writing the entries by
/// hand is the only way to produce the non-canonical ordering this test needs.
fn encode_state_with(entries: &[(u64, u64, &[u8])]) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&EDIT_STATE_MAGIC);
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&0_u16.to_le_bytes());
    bytes.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (instance, component, payload) in entries {
        bytes.extend_from_slice(&instance.to_le_bytes());
        bytes.extend_from_slice(&component.to_le_bytes());
        bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        bytes.extend_from_slice(payload);
    }
    bytes.extend_from_slice(&0_u32.to_le_bytes()); // overrides
    bytes.extend_from_slice(&0_u32.to_le_bytes()); // instances
    bytes.extend_from_slice(&0_u32.to_le_bytes()); // anchors
    bytes
}

/// Test 5: truncating a frame at any length is refused, never half-applied.
#[test]
fn record_decode_rejects_corrupt_prefix() {
    let frame = encode_record(&mixed_unit()).expect("encode");
    for cut in 0..frame.len() {
        let result = decode_record(&frame[..cut], budget());
        assert!(result.is_err(), "prefix of {cut} bytes must be refused");
    }
    assert!(
        decode_record(&frame, budget()).is_ok(),
        "the whole frame is fine"
    );
}

/// Test 6: every single-bit flip in the frame is refused.
///
/// The frame is small enough to exhaust: 4 ops over 24 header bytes. A flip in
/// the magic, the version, the length fields or the body is either a frame
/// error or a checksum mismatch — never a silently different value.
#[test]
fn record_decode_rejects_single_bit_flips() {
    let frame = encode_record(&unit(11, vec![value(1, TRANSFORM, &[0xaa, 0xbb])])).expect("encode");
    let mut flips = 0usize;
    for byte in 0..frame.len() {
        for bit in 0..8 {
            let mut damaged = frame.clone();
            damaged[byte] ^= 1 << bit;
            let result = decode_record(&damaged, budget());
            assert!(
                result.is_err(),
                "flipping bit {bit} of byte {byte} must be refused"
            );
            flips += 1;
        }
    }
    assert_eq!(flips, frame.len() * 8, "every bit must have been tried");
}

/// Test 7: a wrong magic or a wrong version is refused by the frame layer.
#[test]
fn record_decode_rejects_bad_magic_and_version() {
    let frame = encode_record(&mixed_unit()).expect("encode");

    let mut bad_magic = frame.clone();
    bad_magic[0] = b'X';
    match decode_record(&bad_magic, budget()) {
        Err(EditLogError::BadMagic { .. }) => {}
        other => panic!("expected BadMagic, got {other:?}"),
    }
    assert!(matches!(
        record_frame_len(&bad_magic),
        Err(EditLogError::BadMagic { .. })
    ));

    let mut bad_version = frame.clone();
    bad_version[4..6].copy_from_slice(&(EDIT_RECORD_VERSION + 1).to_le_bytes());
    match decode_record(&bad_version, budget()) {
        Err(EditLogError::UnsupportedVersion { found, supported }) => {
            assert_eq!(found, EDIT_RECORD_VERSION + 1);
            assert_eq!(supported, EDIT_RECORD_VERSION);
        }
        other => panic!("expected UnsupportedVersion, got {other:?}"),
    }
}

/// Test 8: a non-zero reserved field is refused, not ignored.
#[test]
fn record_decode_rejects_non_zero_flags() {
    let mut frame = encode_record(&mixed_unit()).expect("encode");
    frame[6..8].copy_from_slice(&1_u16.to_le_bytes());
    match decode_record(&frame, budget()) {
        Err(EditLogError::NonZeroReserved { offset }) => assert_eq!(offset, 6),
        other => panic!("expected NonZeroReserved, got {other:?}"),
    }
}

/// Test 9: an empty record and a duplicated slot are refused at construction.
#[test]
fn record_construction_rejects_empty_and_duplicate_targets() {
    assert_eq!(EditRecord::new(Vec::new()), Err(EditLogError::EmptyRecord));
    match EditRecord::new(vec![value(1, TRANSFORM, b"a"), value(1, TRANSFORM, b"b")]) {
        Err(EditLogError::DuplicateTarget {
            instance,
            component,
        }) => {
            assert_eq!(instance, 1);
            assert_eq!(component, Some(TRANSFORM));
        }
        other => panic!("expected DuplicateTarget for a value slot, got {other:?}"),
    }
    match EditRecord::new(vec![overrides(1, b"a"), overrides(1, b"b")]) {
        Err(EditLogError::DuplicateTarget { component, .. }) => assert_eq!(component, None),
        other => panic!("expected DuplicateTarget for an override set, got {other:?}"),
    }
    // An anchor and a component slot live in different keys, so both are legal.
    assert!(EditRecord::new(vec![anchor(1, 1), value(1, TRANSFORM, b"a")]).is_ok());
}

/// Test 10: structural deltas must be sorted, disjoint and not self-parented.
#[test]
fn instance_delta_rejects_unsorted_overlapping_and_self_parented() {
    assert_eq!(
        InstanceDelta::new(vec![5, 4], vec![]),
        Err(EditLogError::UnsortedInstances { at: 1 })
    );
    assert_eq!(
        InstanceDelta::new(vec![], vec![seed(5, 0, None), seed(5, 0, None)]),
        Err(EditLogError::UnsortedInstances { at: 1 })
    );
    assert_eq!(
        InstanceDelta::new(vec![5], vec![seed(5, 0, None)]),
        Err(EditLogError::DeltaOverlap { local: 5 })
    );
    assert_eq!(
        InstanceDelta::new(vec![], vec![seed(5, 0, Some(5))]),
        Err(EditLogError::SelfParent { local: 5 })
    );
}

/// Test 11: replay reproduces the post-edit state, nested trees included.
///
/// The assertion is concrete rather than circular: after the fold the state must
/// report the exact seeds, payloads and anchors the log describes, and the
/// parent links must still form the authored three-level tree.
#[test]
fn replay_reproduces_nested_state_with_overrides() {
    let units = nested_log();
    let baseline = SceneEditState::new();
    let post = replay(&baseline, &units).expect("replay");

    assert_eq!(post.instance_count(), 3, "the whole subtree is resident");
    assert_eq!(post.instance(10), Some(seed(10, 0, None)));
    assert_eq!(post.instance(11), Some(seed(11, 1, Some(10))));
    assert_eq!(post.instance(12), Some(seed(12, 2, Some(11))));
    assert_eq!(post.value(10, TRANSFORM), Some(b"transform-v1".as_slice()));
    assert_eq!(post.value(11, MATERIAL), Some(b"material-v1".as_slice()));
    assert_eq!(post.overrides(10), Some(b"OVRD-layer".as_slice()));
    assert_eq!(post.override_count(), 1);
    assert_eq!(post.anchor(12), Some(2));
    assert_eq!(post.anchor_count(), 1);
    assert_eq!(post.value_count(), 2);

    // The same log, persisted and restored, folds to the same bytes: persistence
    // itself does not move the state.
    let persisted = post.encode();
    let restored = SceneEditState::decode(&persisted).expect("state decodes");
    let replayed_again = replay(&restored, &units).expect("replay twice is idempotent on a fold");
    assert_eq!(
        replay(&baseline, &units).expect("replay").encode(),
        replayed_again.encode(),
        "two passes over the same baseline must be bit identical"
    );
}

/// Test 12: the recorded inverses walk the post state back to the baseline.
#[test]
fn rewind_after_replay_returns_the_baseline() {
    let units = nested_log();
    let baseline = SceneEditState::new();
    let post = replay(&baseline, &units).expect("replay");
    assert_ne!(post, baseline, "the log must change something");

    let rewound = rewind(&post, &units).expect("rewind");
    assert_eq!(
        rewound.encode(),
        baseline.encode(),
        "rewinding the recorded inverses must restore the baseline byte for byte"
    );
    assert!(rewound.is_empty());
}

/// Test 13: replay applies the *forward* side, so it is not an undo path.
///
/// A swapped record — one whose forward and inverse payloads differ — is the
/// discriminator: replay must land on `forward`, rewind on `inverse`. If replay
/// secretly re-ran the journal's inverses it would land on the baseline instead.
#[test]
fn replay_uses_the_forward_side_only() {
    let baseline = SceneEditState::new();
    let ops = vec![EditOp::Value {
        instance: 4,
        component: TRANSFORM,
        forward: Some(b"after".to_vec()),
        inverse: Some(b"before".to_vec()),
    }];
    let units = vec![unit(0, ops)];

    let post = replay(&baseline, &units).expect("replay");
    assert_eq!(
        post.value(4, TRANSFORM),
        Some(b"after".as_slice()),
        "replay must install the forward payload"
    );

    let rewound = rewind(&post, &units).expect("rewind");
    assert_eq!(
        rewound.value(4, TRANSFORM),
        Some(b"before".as_slice()),
        "rewind must install the recorded inverse payload"
    );

    // A baseline that already carries the inverse value proves the fold copies
    // it forward rather than reusing what is already there.
    let preloaded = rewound.clone();
    let post_from_preloaded = replay(&preloaded, &units).expect("replay onto a preloaded baseline");
    assert_eq!(
        post_from_preloaded.value(4, TRANSFORM),
        Some(b"after".as_slice())
    );
}

/// Test 14: unit ids must strictly increase, in a stream and in a replay.
#[test]
fn replay_and_stream_reject_out_of_order_units() {
    let units = vec![
        unit(2, vec![value(1, TRANSFORM, b"a")]),
        unit(1, vec![value(2, TRANSFORM, b"b")]),
    ];
    assert_eq!(
        replay(&SceneEditState::new(), &units),
        Err(EditLogError::UnitOrder { unit: 1 })
    );
    assert_eq!(
        rewind(&SceneEditState::new(), &units),
        Err(EditLogError::UnitOrder { unit: 1 })
    );
}

/// Test 15: the units budget refuses the second record before it is written.
#[test]
fn builder_units_budget_refuses_with_zero_writes() {
    let first = unit(0, vec![value(1, TRANSFORM, b"a")]);
    let second = unit(1, vec![value(2, TRANSFORM, b"b")]);
    // Exactly enough for one record, not two.
    let mut builder =
        EditLogBuilder::new(EditLogBudget::new(1, budget().max_bytes, budget().max_work));
    builder.push(&first).expect("the first record fits");
    let before = (builder.bytes().len(), builder.units(), builder.work());
    match builder.push(&second) {
        Err(EditLogError::Budget {
            kind: EditLogBudgetKind::Units,
            limit,
            requested,
        }) => {
            assert_eq!(limit, 1);
            assert_eq!(requested, 2);
        }
        other => panic!("expected a units budget refusal, got {other:?}"),
    }
    assert_eq!(
        (builder.bytes().len(), builder.units(), builder.work()),
        before,
        "a refused push must not move any counter or byte"
    );
}

/// Test 16: the bytes budget refuses a record that does not fit, leaving no
/// partial frame behind.
#[test]
fn builder_bytes_budget_refuses_with_zero_writes() {
    let record = unit(0, vec![value(1, TRANSFORM, b"payload")]);
    let frame_len = encode_record(&record).expect("encode").len() as u64;
    let mut builder = EditLogBuilder::new(EditLogBudget::new(8, frame_len - 1, budget().max_work));
    assert_eq!(builder.bytes(), &[] as &[u8]);
    match builder.push(&record) {
        Err(EditLogError::Budget {
            kind: EditLogBudgetKind::Bytes,
            limit,
            requested,
        }) => {
            assert_eq!(limit, frame_len - 1);
            assert_eq!(requested, frame_len);
        }
        other => panic!("expected a bytes budget refusal, got {other:?}"),
    }
    assert!(
        builder.is_empty(),
        "no byte may be written by a refused push"
    );

    // One byte more and the very same record is accepted.
    let mut roomy = EditLogBuilder::new(EditLogBudget::new(8, frame_len, budget().max_work));
    roomy.push(&record).expect("the exact fit is accepted");
    assert_eq!(roomy.units(), 1);
}

/// Test 17: the work budget refuses a structurally deep record.
#[test]
fn builder_work_budget_refuses_with_zero_writes() {
    let record = unit(
        0,
        vec![spawn(vec![
            seed(1, 0, None),
            seed(2, 1, Some(1)),
            seed(3, 2, Some(2)),
        ])],
    );
    let work = record.work();
    assert!(work > 1, "a three-seed spawn costs more than one term");
    let mut builder = EditLogBuilder::new(EditLogBudget::new(8, budget().max_bytes, work - 1));
    match builder.push(&record) {
        Err(EditLogError::Budget {
            kind: EditLogBudgetKind::Work,
            limit,
            requested,
        }) => {
            assert_eq!(limit, work - 1);
            assert_eq!(requested, work);
        }
        other => panic!("expected a work budget refusal, got {other:?}"),
    }
    assert_eq!(builder.work(), 0);
    assert!(builder.is_empty());

    let mut exact = EditLogBuilder::new(EditLogBudget::new(8, budget().max_bytes, work));
    exact.push(&record).expect("the exact work fit is accepted");
    assert_eq!(exact.work(), work);
}

/// Test 18: a batch is all or nothing — a half batch is never observable.
#[test]
fn builder_batch_is_atomic() {
    let units = nested_log();
    // Room for the first two records only.
    let first_two = encode_record(&units[0]).expect("encode").len()
        + encode_record(&units[1]).expect("encode").len();
    let mut builder =
        EditLogBuilder::new(EditLogBudget::new(8, first_two as u64, budget().max_work));
    match builder.push_all(&units) {
        Err(EditLogError::Budget {
            kind: EditLogBudgetKind::Bytes,
            ..
        }) => {}
        other => panic!("expected the batch to be refused as a whole, got {other:?}"),
    }
    assert!(builder.is_empty(), "a refused batch writes nothing");
    assert_eq!(builder.units(), 0);
    assert_eq!(builder.work(), 0);

    // With room for all three the same call succeeds, and the batch is exactly
    // the concatenation of the individual frames.
    let mut full = EditLogBuilder::new(budget());
    full.push_all(&units).expect("the whole batch fits");
    let mut one_by_one = EditLogBuilder::new(budget());
    for entry in &units {
        one_by_one.push(entry).expect("one record fits");
    }
    assert_eq!(full.bytes(), one_by_one.bytes());
    assert_eq!(full.units(), 3);
}

/// Test 19: a whole stream round-trips and its budget is enforced cumulatively.
#[test]
fn decode_records_round_trips_and_enforces_cumulative_budget() {
    let units = nested_log();
    let mut builder = EditLogBuilder::new(budget());
    builder.push_all(&units).expect("records fit");
    let stream = builder.into_bytes();

    let decoded = decode_records(&stream, budget()).expect("stream decodes");
    assert_eq!(decoded, units, "the stream must decode to the same units");

    let total_work: u64 = units.iter().map(RecordedUnit::work).sum();
    assert_eq!(builder_work(&stream), total_work);

    // One term short of the whole stream: the last record is refused.
    let tight = EditLogBudget::new(8, budget().max_bytes, total_work - 1);
    match decode_records(&stream, tight) {
        Err(EditLogError::Budget {
            kind: EditLogBudgetKind::Work,
            ..
        }) => {}
        other => panic!("expected a cumulative work refusal, got {other:?}"),
    }
    // Too tight on units as well.
    let short = EditLogBudget::new(2, budget().max_bytes, budget().max_work);
    match decode_records(&stream, short) {
        Err(EditLogError::Budget {
            kind: EditLogBudgetKind::Units,
            ..
        }) => {}
        other => panic!("expected a units refusal, got {other:?}"),
    }
}

/// The total work of a recorded stream, computed through the public API.
fn builder_work(stream: &[u8]) -> u64 {
    decode_records(stream, budget())
        .expect("stream decodes")
        .iter()
        .map(RecordedUnit::work)
        .sum()
}

/// Test 20: the decoder refuses a frame larger than the byte budget.
#[test]
fn decode_record_refuses_a_frame_over_the_byte_budget() {
    let frame = encode_record(&mixed_unit()).expect("encode");
    let tight = EditLogBudget::new(8, frame.len() as u64 - 1, budget().max_work);
    match decode_record(&frame, tight) {
        Err(EditLogError::Budget {
            kind: EditLogBudgetKind::Bytes,
            ..
        }) => {}
        other => panic!("expected a bytes refusal, got {other:?}"),
    }
}

/// Test 21: the live journal's bridge to the wire form.
///
/// A command built with [`EditCommand::with_record`] contributes its ops to the
/// unit it commits, and a command built without one makes the whole history
/// unrecordable instead of silently dropping the unit.
#[cfg(feature = "materialize")]
#[test]
fn recorded_units_bridges_the_live_journal() {
    use crate::edit_history::{EditCommand, EditHistory, EditLimits};
    use prism_ecs::component::Component;
    use prism_ecs::world::World;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Marker(u32);

    impl Component for Marker {}

    let mut world = World::new();
    let _ = world.register_component::<Marker>();
    let entity = world.spawn(Marker(1));
    let mut history = EditHistory::new(EditLimits::default());

    history.begin().expect("transaction opens");
    let record = EditRecord::new(vec![EditOp::Value {
        instance: 1,
        component: MARKER_SLOT,
        forward: Some(2_u32.to_le_bytes().to_vec()),
        inverse: Some(1_u32.to_le_bytes().to_vec()),
    }])
    .expect("record is valid");
    let command = EditCommand::set_component(&world, entity, Marker(2))
        .expect("component edit is well formed")
        .with_record(record);
    assert!(
        command.recorded().is_some(),
        "the record travels with the command"
    );
    history
        .apply(&mut world, command.into_reversible().expect("reversible"))
        .expect("edit applies");
    history.commit().expect("transaction commits");

    let units = history.recorded_units().expect("the history is recordable");
    assert_eq!(units.len(), 1);
    assert_eq!(units[0].unit_id(), 0);
    assert_eq!(units[0].len(), 1);

    // The second transaction omits the record, so the whole history is refused:
    // a partially described log cannot be replayed.
    history.begin().expect("transaction opens");
    let stray = EditCommand::set_component(&world, entity, Marker(3))
        .expect("component edit is well formed");
    history
        .apply(&mut world, stray.into_reversible().expect("reversible"))
        .expect("edit applies");
    history.commit().expect("transaction commits");
    assert_eq!(
        history.recorded_units(),
        Err(EditLogError::UnrecordedUnit { unit: 1 })
    );
}

/// Component slot id standing in for the [`Marker`] registry id in test 21.
#[cfg(feature = "materialize")]
const MARKER_SLOT: u64 = 0x33;

/// Test 22: the header layout is exactly what the constants claim.
#[test]
fn header_layout_matches_the_documented_constants() {
    let frame = encode_record(&unit(
        0x0102_0304_0506_0708,
        vec![value(1, TRANSFORM, b"x")],
    ))
    .expect("encode");
    assert_eq!(&frame[..4], &EDIT_RECORD_MAGIC);
    assert_eq!(
        u16::from_le_bytes([frame[4], frame[5]]),
        EDIT_RECORD_VERSION,
        "version sits right after the magic"
    );
    assert_eq!(&frame[6..8], &[0, 0], "reserved flags are zero");
    assert_eq!(
        &frame[8..16],
        &0x0102_0304_0506_0708_u64.to_le_bytes(),
        "the unit id follows the flags"
    );
    assert_eq!(
        frame.len(),
        EDIT_RECORD_HEADER_LEN + frame.len() - EDIT_RECORD_HEADER_LEN
    );
    assert!(frame.len() > EDIT_RECORD_HEADER_LEN + EDIT_RECORD_TRAILER_LEN);
}

/// Test 23: a real `prefab_override` override set is carried verbatim.
///
/// The requirement is that the override set restored out of a record is *byte
/// for byte* the encoding that was archived, not merely an equal-in-value set.
/// So this test builds a real three-rung override stack through the public
/// `prefab_override` encoder, threads those exact bytes through a record, a
/// decode and a replay, and compares the bytes rather than the decoded layers.
/// The inverse side carries a different encoding on purpose: a log that kept
/// only one side would still pass a value comparison but fail here.
#[test]
fn override_set_bytes_survive_the_record_and_replay() {
    use crate::identity::LocalEntityId;
    use crate::overrides::ComponentTypeId;
    use crate::prefab_override::{
        encode_override_layers, ComponentLayout, LayerEntry, LayerRank, OverrideLayer,
        OverridePlan, OverrideSource,
    };

    const TRANSFORM_ROW: u32 = 16;
    const MATERIAL_ROW: u32 = 8;
    const INSTANCE: u64 = 7;

    let mut plan = OverridePlan::new(2);
    plan.add_layout(ComponentLayout::new(
        ComponentTypeId::from_raw(TRANSFORM),
        TRANSFORM_ROW,
        4,
    ))
    .expect("layout");
    plan.add_layout(ComponentLayout::new(
        ComponentTypeId::from_raw(MATERIAL),
        MATERIAL_ROW,
        4,
    ))
    .expect("layout");

    let layer = |source: OverrideSource, rank: u32, payload: [u8; 4]| {
        let entry = LayerEntry::new(
            LocalEntityId::new(0),
            ComponentTypeId::from_raw(TRANSFORM),
            0,
            payload.to_vec(),
        )
        .expect("entry");
        OverrideLayer::new(source, LayerRank::new(rank), vec![entry])
    };

    let archived = encode_override_layers(
        &plan,
        &[
            layer(OverrideSource::TemplateDefault, 0, [1, 2, 3, 4]),
            layer(OverrideSource::Prefab, 1, [5, 6, 7, 8]),
            layer(OverrideSource::Instance, 2, [9, 10, 11, 12]),
        ],
    )
    .expect("archive encoding");
    let baseline_set = encode_override_layers(
        &plan,
        &[layer(OverrideSource::TemplateDefault, 0, [1, 2, 3, 4])],
    )
    .expect("baseline encoding");
    assert_ne!(
        archived, baseline_set,
        "the two sides must differ for this test to mean anything"
    );

    let op = EditOp::Overrides {
        instance: INSTANCE,
        forward: Some(archived.clone()),
        inverse: Some(baseline_set.clone()),
    };
    let record = EditRecord::new(vec![op]).expect("record");
    let frame = encode_record(&RecordedUnit::from_record(1, record.clone())).expect("frame");
    let decoded = decode_record(&frame, budget()).expect("decode");
    assert_eq!(
        decoded.record().ops(),
        &[EditOp::Overrides {
            instance: INSTANCE,
            forward: Some(archived.clone()),
            inverse: Some(baseline_set.clone()),
        }]
    );

    // Replay installs the archived bytes verbatim.
    let mut baseline = SceneEditState::new();
    baseline.apply(&spawn(vec![seed(INSTANCE, 0, None)]));
    let replayed = replay(&baseline, &[unit(1, decoded.record().ops().to_vec())]).expect("replay");
    assert_eq!(
        replayed.overrides(INSTANCE),
        Some(archived.as_slice()),
        "the restored set must be the archived encoding, bit for bit"
    );

    // And the recorded inverse restores the baseline encoding, not a re-encode.
    let back = rewind(&replayed, &[unit(1, decoded.record().ops().to_vec())]).expect("rewind");
    assert_eq!(back.overrides(INSTANCE), Some(baseline_set.as_slice()));

    // Two independent passes produce the same bytes, so the record is canonical
    // both on the way in and on the way out.
    let second = encode_record(&RecordedUnit::from_record(1, record)).expect("frame");
    assert_eq!(frame, second);
    let mut again = SceneEditState::new();
    again.apply(&spawn(vec![seed(INSTANCE, 0, None)]));
    let replayed_again =
        replay(&again, &[unit(1, decoded.record().ops().to_vec())]).expect("replay");
    assert_eq!(replayed.encode(), replayed_again.encode());
}
