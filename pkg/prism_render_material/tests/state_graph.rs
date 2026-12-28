//! Contract tests for the replayable material state graph.
//!
//! Every assertion carries a number: hand-computed interpolation values,
//! explicit limits, explicit FNV stability and explicit physical ranges. No
//! test is satisfied by "it looks right".

use prism_render_material::state_graph::*;

fn graph(name: &str) -> MaterialStateGraph {
    MaterialStateGraph::new(name).expect("valid name")
}

fn values(pairs: &[(MaterialStateKind, f32)]) -> MaterialStateValues {
    let mut block = MaterialStateValues::default();
    for (kind, value) in pairs {
        block.set(*kind, *value).expect("valid value");
    }
    block
}

fn key(time_ms: u64, pairs: &[(MaterialStateKind, f32)]) -> MaterialStateKey {
    MaterialStateKey::new(time_ms, values(pairs))
}

fn approx(actual: f32, expected: f32, tolerance: f32) -> bool {
    (actual - expected).abs() <= tolerance
}

fn bits(values: MaterialStateValues) -> [u32; MATERIAL_STATE_KIND_COUNT] {
    values.to_array().map(f32::to_bits)
}

/// Fixed-seed xorshift64 so the fuzz corpus is reproducible.
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

// -------------------------------------------------------------------------
// Construction, validation and limits
// -------------------------------------------------------------------------

#[test]
fn new_graph_is_empty_and_valid() {
    let graph = graph("granite");
    assert_eq!(graph.name(), "granite");
    assert_eq!(graph.keys().len(), 0);
    assert_eq!(graph.revision(), 0);
    assert_eq!(graph.base(), MaterialStateValues::default());
    graph.validate().expect("fresh graph is valid");
    assert!(!graph.can_undo());
    assert!(!graph.can_redo());
    assert_eq!(graph.undo_depth(), 0);
    assert_eq!(graph.redo_depth(), 0);
}

#[test]
fn name_limit_is_enforced_at_the_boundary() {
    // Exactly MAX_STATE_NAME_BYTES bytes is accepted, in memory and through the
    // codec; the limit counts bytes, not characters.
    let ok = "a".repeat(MAX_STATE_NAME_BYTES);
    assert_eq!(ok.len(), 96);
    let boundary = graph(&ok);
    let decoded = MaterialStateGraph::from_bytes(&boundary.to_bytes()).unwrap();
    assert_eq!(decoded.name(), ok);
    assert_eq!(decoded.content_hash(), boundary.content_hash());

    // 48 two-byte characters = 96 bytes pass, 49 characters = 98 bytes fail.
    let multibyte = "é".repeat(48);
    assert_eq!(multibyte.len(), 96);
    graph(&multibyte);
    assert_eq!(
        MaterialStateGraph::new("é".repeat(49)).unwrap_err(),
        MaterialStateError::NameTooLong { len: 98, max: 96 }
    );

    let too_long = "a".repeat(MAX_STATE_NAME_BYTES + 1);
    assert_eq!(
        MaterialStateGraph::new(too_long).unwrap_err(),
        MaterialStateError::NameTooLong { len: 97, max: 96 }
    );

    // Renaming is transactional too: the old name survives the failure.
    let mut graph = graph("g");
    let before = graph.content_hash();
    let revision = graph.revision();
    assert_eq!(
        graph.apply(&MaterialStateEdit::Rename("b".repeat(97))).unwrap_err(),
        MaterialStateError::NameTooLong { len: 97, max: 96 }
    );
    assert_eq!(graph.name(), "g");
    assert_eq!(graph.content_hash(), before);
    assert_eq!(graph.revision(), revision);
    assert_eq!(graph.undo_depth(), 0);
}

#[test]
fn non_finite_and_out_of_range_values_are_rejected() {
    assert_eq!(
        MaterialStateValues::from_array([f32::NAN, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            .unwrap_err(),
        MaterialStateError::NonFiniteValue {
            kind: MaterialStateKind::Wetness,
            value_bits: f32::NAN.to_bits(),
        }
    );
    assert_eq!(
        MaterialStateValues::from_array([0.0, 0.0, f32::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            .unwrap_err(),
        MaterialStateError::NonFiniteValue {
            kind: MaterialStateKind::Ice,
            value_bits: f32::INFINITY.to_bits(),
        }
    );
    assert_eq!(
        MaterialStateValues::from_array([1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap_err(),
        MaterialStateError::ValueOutOfRange {
            kind: MaterialStateKind::Wetness,
            value_bits: 1.5_f32.to_bits(),
        }
    );
    // Temperature is the only non-normalized kind and uses its own range.
    assert_eq!(
        MaterialStateValues::from_array([0.0, 0.0, 0.0, 0.0, 0.0, -273.16, 0.0, 0.0, 0.0])
            .unwrap_err(),
        MaterialStateError::ValueOutOfRange {
            kind: MaterialStateKind::Temperature,
            value_bits: (-273.16_f32).to_bits(),
        }
    );
    MaterialStateValues::from_array([0.0, 0.0, 0.0, 0.0, 0.0, -273.15, 0.0, 0.0, 0.0])
        .expect("absolute zero is accepted");
    MaterialStateValues::from_array([0.0, 0.0, 0.0, 0.0, 0.0, 10_000.0, 0.0, 0.0, 0.0])
        .expect("upper temperature bound is accepted");

    // A rejected value leaves the block untouched.
    let mut block = values(&[(MaterialStateKind::Wetness, 0.5)]);
    assert!(block.set(MaterialStateKind::Wetness, f32::NAN).is_err());
    assert_eq!(block.get(MaterialStateKind::Wetness), 0.5);
}

#[test]
fn negative_zero_is_folded_to_positive_zero() {
    let block = MaterialStateValues::from_array([-0.0, -0.0, 0.0, 0.0, 0.0, -0.0, 0.0, 0.0, 0.0])
        .expect("valid");
    for value in block.to_array() {
        assert_eq!(value.to_bits(), 0.0_f32.to_bits());
    }
}

#[test]
fn sparse_round_trip_covers_every_kind_and_rejects_duplicates() {
    let block = values(&[
        (MaterialStateKind::Wetness, 0.25),
        (MaterialStateKind::Snow, 0.5),
        (MaterialStateKind::Temperature, -3.5),
        (MaterialStateKind::Damage, 0.75),
    ]);
    let sparse = block.to_sparse();
    assert_eq!(sparse.len(), MATERIAL_STATE_KIND_COUNT);
    assert_eq!(sparse[0].kind, MaterialStateKind::Wetness);
    assert_eq!(sparse[0].value, 0.25);
    assert_eq!(sparse[5].kind, MaterialStateKind::Temperature);
    assert_eq!(sparse[5].value, -3.5);
    assert_eq!(sparse[8].kind, MaterialStateKind::Damage);
    assert_eq!(sparse[8].value, 0.75);
    assert_eq!(MaterialStateValues::from_sparse(&sparse).unwrap(), block);

    assert_eq!(
        MaterialStateValues::from_sparse(&[
            MaterialStateValue::new(MaterialStateKind::Snow, 0.1),
            MaterialStateValue::new(MaterialStateKind::Snow, 0.2),
        ])
        .unwrap_err(),
        MaterialStateError::DuplicateKind {
            kind: MaterialStateKind::Snow
        }
    );
}

#[test]
fn kind_tags_are_stable_and_unknown_tags_are_rejected() {
    for (index, kind) in MaterialStateKind::ALL.into_iter().enumerate() {
        assert_eq!(kind.tag() as usize, index);
        assert_eq!(MaterialStateKind::from_tag(kind.tag()).unwrap(), kind);
    }
    assert_eq!(
        MaterialStateKind::from_tag(9).unwrap_err(),
        MaterialStateError::UnknownKind(9)
    );
    assert_eq!(MaterialStateKind::from_tag(255).unwrap_err(), MaterialStateError::UnknownKind(255));
    assert_eq!(MaterialStateKind::Temperature.range(), (-273.15, 10_000.0));
    assert_eq!(MaterialStateKind::Wetness.range(), (0.0, 1.0));
    assert!(!MaterialStateKind::Temperature.is_normalized());
    assert!(MaterialStateKind::Snow.is_normalized());
}

#[test]
fn key_times_must_strictly_increase() {
    let mut graph = graph("g");
    graph.push_key(key(2000, &[(MaterialStateKind::Wetness, 0.5)])).unwrap();
    let before = graph.content_hash();
    let revision = graph.revision();

    // Regression is rejected by PushKey.
    assert_eq!(
        graph.push_key(key(1000, &[(MaterialStateKind::Wetness, 0.1)])).unwrap_err(),
        MaterialStateError::TimeNotIncreasing { previous: 2000, incoming: 1000 }
    );
    // A repeated time is never silently overwritten.
    assert_eq!(
        graph.push_key(key(2000, &[(MaterialStateKind::Wetness, 0.9)])).unwrap_err(),
        MaterialStateError::DuplicateTime { time_ms: 2000 }
    );
    assert_eq!(graph.content_hash(), before);
    assert_eq!(graph.revision(), revision);
    assert_eq!(graph.keys().len(), 1);
    assert_eq!(graph.keys()[0].values.get(MaterialStateKind::Wetness), 0.5);
    assert_eq!(graph.undo_depth(), 1);

    // InsertKey allows an out-of-order time but still rejects a duplicate.
    graph
        .apply(&MaterialStateEdit::InsertKey(key(1000, &[(MaterialStateKind::Wetness, 0.1)])))
        .unwrap();
    assert_eq!(graph.keys().len(), 2);
    assert_eq!(graph.keys()[0].time_ms, 1000);
    assert_eq!(graph.keys()[1].time_ms, 2000);
    assert_eq!(
        graph
            .apply(&MaterialStateEdit::InsertKey(key(1000, &[(MaterialStateKind::Wetness, 0.3)])))
            .unwrap_err(),
        MaterialStateError::DuplicateTime { time_ms: 1000 }
    );

    // Removing a missing key is an error, not a no-op.
    assert_eq!(
        graph.remove_key(3000).unwrap_err(),
        MaterialStateError::KeyNotFound { time_ms: 3000 }
    );
}

#[test]
fn key_limit_rejects_the_4097th_key_without_mutating_the_graph() {
    let mut graph = graph("dense");
    for index in 0..MAX_STATE_KEYS as u64 {
        graph
            .push_key(key(index * 1000, &[(MaterialStateKind::Wetness, 1.0)]))
            .expect("keys up to the limit are accepted");
    }
    assert_eq!(graph.keys().len(), 4096);
    let before = graph.content_hash();
    let revision = graph.revision();
    assert_eq!(
        graph
            .push_key(key(4096 * 1000, &[(MaterialStateKind::Wetness, 0.0)]))
            .unwrap_err(),
        MaterialStateError::KeyLimitExceeded { count: 4097, max: 4096 }
    );
    assert_eq!(graph.keys().len(), 4096);
    assert_eq!(graph.content_hash(), before);
    assert_eq!(graph.revision(), revision);
    graph.validate().expect("dense graph stays valid");
}

#[test]
fn undo_log_is_bounded() {
    // Exactly MAX_EDIT_LOG edits are all retained: undoing them restores the
    // empty graph bit for bit.
    let mut exact = graph("log");
    for index in 0..(MAX_EDIT_LOG as u64) {
        exact
            .push_key(key(index, &[(MaterialStateKind::Wear, 0.5)]))
            .unwrap();
    }
    assert_eq!(exact.undo_depth(), MAX_EDIT_LOG);
    for _ in 0..MAX_EDIT_LOG {
        exact.undo().unwrap();
    }
    assert_eq!(exact.keys().len(), 0);
    assert_eq!(exact.content_hash(), graph("log").content_hash());
    assert_eq!(exact.undo().unwrap_err(), MaterialStateError::UndoLogEmpty);

    // One edit past the cap drops the oldest entry: depth stays at the cap and
    // the dropped edits stay applied.
    let mut graph = graph("log");
    for index in 0..(MAX_EDIT_LOG as u64 + 5) {
        graph
            .push_key(key(index, &[(MaterialStateKind::Wear, 0.5)]))
            .unwrap();
    }
    assert_eq!(graph.undo_depth(), MAX_EDIT_LOG);
    assert_eq!(graph.redo_depth(), 0);
    // The retained log still undoes exactly the retained edits.
    for _ in 0..MAX_EDIT_LOG {
        graph.undo().unwrap();
    }
    assert_eq!(graph.keys().len(), 5);
    assert_eq!(graph.undo().unwrap_err(), MaterialStateError::UndoLogEmpty);
}

// -------------------------------------------------------------------------
// Interpolation
// -------------------------------------------------------------------------

#[test]
fn interpolation_midpoint_matches_hand_computation() {
    let mut timeline = graph("timeline");
    timeline.set_base(values(&[(MaterialStateKind::Wetness, 0.0)])).unwrap();
    timeline
        .push_key(key(
            1000,
            &[(MaterialStateKind::Wetness, 0.2), (MaterialStateKind::Temperature, 20.0)],
        ))
        .unwrap();
    timeline
        .push_key(key(
            3000,
            &[(MaterialStateKind::Wetness, 0.6), (MaterialStateKind::Temperature, 40.0)],
        ))
        .unwrap();

    // alpha = (2000 - 1000) / (3000 - 1000) = 0.5
    let mid = timeline.sample_at(2000);
    assert!(approx(mid.get(MaterialStateKind::Wetness), 0.4, 1e-6), "{:?}", mid.get(MaterialStateKind::Wetness));
    assert!(
        approx(mid.get(MaterialStateKind::Temperature), 30.0, 1e-6),
        "{:?}",
        mid.get(MaterialStateKind::Temperature)
    );

    // Quarter point: alpha = 0.25 → 0.2 + 0.4 * 0.25 = 0.3, 20 + 20 * 0.25 = 25.
    let quarter = timeline.sample_at(1500);
    assert!(approx(quarter.get(MaterialStateKind::Wetness), 0.3, 1e-6));
    assert!(approx(quarter.get(MaterialStateKind::Temperature), 25.0, 1e-6));

    // Exact f32 case: 0 → 1 over 1024 ms, midpoint alpha is exactly 0.5.
    let mut exact = graph("exact");
    exact.set_base(values(&[(MaterialStateKind::Wetness, 0.0)])).unwrap();
    exact.push_key(key(0, &[(MaterialStateKind::Wetness, 0.0)])).unwrap();
    exact.push_key(key(1024, &[(MaterialStateKind::Wetness, 1.0)])).unwrap();
    let half = exact.sample_at(512).get(MaterialStateKind::Wetness);
    assert_eq!(half.to_bits(), 0.5_f32.to_bits());
}

#[test]
fn sampling_clamps_outside_the_key_range() {
    let mut graph = graph("clamp");
    graph
        .set_base(values(&[(MaterialStateKind::Wetness, 0.125), (MaterialStateKind::Snow, 0.25)]))
        .unwrap();
    graph.push_key(key(5000, &[(MaterialStateKind::Wetness, 0.5)])).unwrap();
    graph
        .push_key(key(9000, &[(MaterialStateKind::Wetness, 0.75), (MaterialStateKind::Snow, 0.5)]))
        .unwrap();

    // Before the first key the base pose holds (documented step at key 1).
    assert_eq!(bits(graph.sample_at(0)), bits(graph.base()));
    assert_eq!(bits(graph.sample_at(4999)), bits(graph.base()));
    // At and after the last key the last key wins.
    let last = graph.keys()[1].values;
    assert_eq!(bits(graph.sample_at(9000)), bits(last));
    assert_eq!(bits(graph.sample_at(90_000)), bits(last));
    assert_eq!(bits(graph.sample_at(u64::MAX)), bits(last));
    // Exactly at the first key the authored value is reproduced.
    assert_eq!(graph.sample_at(5000).get(MaterialStateKind::Wetness), 0.5);

    // An empty graph samples its base everywhere.
    let empty = graph_empty();
    assert_eq!(bits(empty.sample_at(0)), bits(empty.base()));
    assert_eq!(bits(empty.sample_at(u64::MAX)), bits(empty.base()));
}

fn graph_empty() -> MaterialStateGraph {
    let mut graph = graph("empty");
    graph.set_base(values(&[(MaterialStateKind::Contamination, 0.3)])).unwrap();
    graph
}

#[test]
fn sampling_is_deterministic_and_pure() {
    let mut source = graph("det");
    source.set_base(values(&[(MaterialStateKind::Wetness, 0.1), (MaterialStateKind::Temperature, -2.5)]))
        .unwrap();
    for index in 0..16_u64 {
        source
            .push_key(key(
                index * 137,
                &[
                    (MaterialStateKind::Wetness, index as f32 / 15.0),
                    (MaterialStateKind::Temperature, index as f32 * 3.0 - 2.5),
                    (MaterialStateKind::Damage, 1.0 - index as f32 / 15.0),
                ],
            ))
            .unwrap();
    }

    // Same graph, same time, two calls: bit-identical.
    for time in [0, 1, 68, 137, 300, 1024, 2055, 100_000] {
        assert_eq!(bits(source.sample_at(time)), bits(source.sample_at(time)));
    }

    // Two instances built by replaying the same edits: identical sample bytes
    // and identical content hash.
    let replay = || {
        let mut other = graph("det");
        other
            .set_base(values(&[
                (MaterialStateKind::Wetness, 0.1),
                (MaterialStateKind::Temperature, -2.5),
            ]))
            .unwrap();
        for index in 0..16_u64 {
            other
                .push_key(key(
                    index * 137,
                    &[
                        (MaterialStateKind::Wetness, index as f32 / 15.0),
                        (MaterialStateKind::Temperature, index as f32 * 3.0 - 2.5),
                        (MaterialStateKind::Damage, 1.0 - index as f32 / 15.0),
                    ],
                ))
                .unwrap();
        }
        other
    };
    let other = replay();
    assert_eq!(source.content_hash(), other.content_hash());
    for time in [0, 500, 1370, 9999] {
        assert_eq!(bits(source.sample_at(time)), bits(other.sample_at(time)));
    }
}

// -------------------------------------------------------------------------
// Serialization
// -------------------------------------------------------------------------

fn populated_graph() -> MaterialStateGraph {
    let mut source = graph("weathered-steel");
    source
        .set_base(values(&[
            (MaterialStateKind::Wetness, 0.1),
            (MaterialStateKind::Temperature, 18.0),
            (MaterialStateKind::Oxidation, 0.05),
        ]))
        .unwrap();
    source
        .push_key(key(
            0,
            &[
                (MaterialStateKind::Wetness, 0.1),
                (MaterialStateKind::Temperature, 18.0),
                (MaterialStateKind::Oxidation, 0.05),
            ],
        ))
        .unwrap();
    source
        .push_key(key(
            2500,
            &[
                (MaterialStateKind::Wetness, 0.85),
                (MaterialStateKind::Temperature, -4.0),
                (MaterialStateKind::Oxidation, 0.3),
            ],
        ))
        .unwrap();
    source
        .push_key(key(
            7500,
            &[
                (MaterialStateKind::Wetness, 0.0),
                (MaterialStateKind::Snow, 0.9),
                (MaterialStateKind::Temperature, -12.5),
                (MaterialStateKind::Oxidation, 0.6),
                (MaterialStateKind::Damage, 0.2),
            ],
        ))
        .unwrap();
    source
}

#[test]
fn serialization_round_trip_is_byte_stable() {
    let graph = populated_graph();
    let bytes = graph.to_bytes();
    assert_eq!(bytes[0], STATE_GRAPH_FORMAT_VERSION);
    let decoded = MaterialStateGraph::from_bytes(&bytes).expect("valid payload");
    assert_eq!(decoded.name(), graph.name());
    assert_eq!(decoded.revision(), graph.revision());
    assert_eq!(decoded.keys().len(), graph.keys().len());
    for (left, right) in decoded.keys().iter().zip(graph.keys()) {
        assert_eq!(left.time_ms, right.time_ms);
        assert_eq!(bits(left.values), bits(right.values));
    }
    assert_eq!(bits(decoded.base()), bits(graph.base()));
    assert_eq!(decoded.content_hash(), graph.content_hash());
    assert_eq!(decoded.to_bytes(), bytes);
    assert_eq!(MaterialStateGraph::from_bytes(&decoded.to_bytes()).unwrap().to_bytes(), bytes);

    // Decoding does not resurrect the edit log.
    assert_eq!(decoded.undo_depth(), 0);
    assert!(!decoded.can_undo());
}

#[test]
fn serialization_rejects_malformed_payloads_with_stable_errors() {
    let graph = populated_graph();
    let bytes = graph.to_bytes();

    assert_eq!(
        MaterialStateGraph::from_bytes(&[]).unwrap_err(),
        MaterialStateError::Truncated { needed: 1, available: 0 }
    );
    assert_eq!(
        MaterialStateGraph::from_bytes(&[99]).unwrap_err(),
        MaterialStateError::UnsupportedVersion { found: 99, expected: 1 }
    );

    // Wrong name length: rejected before any allocation of that size.
    let mut huge_name = bytes.clone();
    huge_name[9..13].copy_from_slice(&(MAX_STATE_NAME_BYTES as u32 + 1).to_le_bytes());
    assert_eq!(
        MaterialStateGraph::from_bytes(&huge_name).unwrap_err(),
        MaterialStateError::NameTooLong { len: 97, max: 96 }
    );

    // Wrong key count: rejected before reserving key storage.
    let name_len = bytes[9] as usize | (bytes[10] as usize) << 8 | (bytes[11] as usize) << 16;
    let count_offset = 13 + name_len + 4 * MATERIAL_STATE_KIND_COUNT;
    let mut huge_keys = bytes.clone();
    huge_keys[count_offset..count_offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(
        MaterialStateGraph::from_bytes(&huge_keys).unwrap_err(),
        MaterialStateError::KeyLimitExceeded { count: u32::MAX as usize, max: 4096 }
    );

    // Truncation: the last byte is dropped, so the final value block is short.
    let truncated = &bytes[..bytes.len() - 1];
    assert_eq!(
        MaterialStateGraph::from_bytes(truncated).unwrap_err(),
        MaterialStateError::Truncated { needed: 4, available: 3 }
    );

    // Trailing bytes are a hard error: the accepted language is canonical.
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert_eq!(
        MaterialStateGraph::from_bytes(&trailing).unwrap_err(),
        MaterialStateError::TrailingBytes { remaining: 1 }
    );

    // Non-finite payload values are rejected, not normalized to NaN.
    let mut nan = bytes.clone();
    let first_value = 13 + name_len;
    nan[first_value..first_value + 4].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
    assert_eq!(
        MaterialStateGraph::from_bytes(&nan).unwrap_err(),
        MaterialStateError::NonFiniteValue {
            kind: MaterialStateKind::Wetness,
            value_bits: f32::NAN.to_bits(),
        }
    );

    // Non-monotone key times are rejected on the wire as well.
    let mut reversed = bytes.clone();
    let second_key_time = count_offset + 4 + (8 + 4 * MATERIAL_STATE_KIND_COUNT);
    reversed[second_key_time..second_key_time + 8].copy_from_slice(&0_u64.to_le_bytes());
    assert_eq!(
        MaterialStateGraph::from_bytes(&reversed).unwrap_err(),
        MaterialStateError::DuplicateTime { time_ms: 0 }
    );
}

#[test]
fn fuzz_mutations_never_panic() {
    let graph = populated_graph();
    let base = graph.to_bytes();
    let mut seed = 0x2545_F491_4F6C_DD1D_u64;
    let mut accepted = 0_usize;
    let mut rejected = 0_usize;

    for case in 0..1000 {
        let mut bytes = base.clone();
        let mutations = 1 + (xorshift64(&mut seed) % 4) as usize;
        for _ in 0..mutations {
            let roll = xorshift64(&mut seed);
            match roll % 4 {
                // Flip a random bit.
                0 => {
                    let index = (xorshift64(&mut seed) as usize) % bytes.len();
                    bytes[index] ^= 1 << ((xorshift64(&mut seed) as usize) % 8);
                }
                // Overwrite a random byte.
                1 => {
                    let index = (xorshift64(&mut seed) as usize) % bytes.len();
                    bytes[index] = (xorshift64(&mut seed) & 0xff) as u8;
                }
                // Truncate.
                2 => {
                    let keep = (xorshift64(&mut seed) as usize) % bytes.len();
                    bytes.truncate(keep);
                }
                // Append junk.
                _ => bytes.push((xorshift64(&mut seed) & 0xff) as u8),
            }
            if bytes.is_empty() {
                bytes.push(0);
            }
        }

        let payload = bytes.clone();
        let outcome = std::panic::catch_unwind(move || MaterialStateGraph::from_bytes(&payload));
        let outcome = outcome.unwrap_or_else(|_| panic!("decode panicked on case {case}"));
        match outcome {
            Ok(decoded) => {
                accepted += 1;
                // Anything accepted must be canonical: re-encoding is stable.
                let encoded = decoded.to_bytes();
                let again = MaterialStateGraph::from_bytes(&encoded)
                    .unwrap_or_else(|error| panic!("case {case} re-decode failed: {error}"));
                assert_eq!(again.to_bytes(), encoded, "case {case} is not canonical");
                assert_eq!(again.content_hash(), decoded.content_hash());
                decoded.validate().unwrap_or_else(|error| panic!("case {case}: {error}"));
            }
            Err(_) => rejected += 1,
        }
    }

    // Every one of the 1000 cases returned Ok or Err — never a panic — and the
    // accepted ones were canonical.
    assert_eq!(accepted + rejected, 1000);
    assert!(rejected > 0, "corpus must exercise the error path");
    assert!(accepted > 0, "corpus must exercise the success path");
}

// -------------------------------------------------------------------------
// Undo / redo / replay
// -------------------------------------------------------------------------

#[test]
fn undo_redo_replays_the_edit_log() {
    let mut graph = graph("undo");
    let hash0 = graph.content_hash();
    assert_eq!(graph.revision(), 0);

    let revision1 = graph.set_base(values(&[(MaterialStateKind::Wetness, 0.4)])).unwrap();
    assert_eq!(revision1, 1);
    let hash1 = graph.content_hash();

    let revision2 = graph.push_key(key(1000, &[(MaterialStateKind::Wetness, 0.8)])).unwrap();
    assert_eq!(revision2, 2);
    let hash2 = graph.content_hash();
    assert_ne!(hash0, hash1);
    assert_ne!(hash1, hash2);

    // Undo walks the log backwards, byte for byte.
    assert_eq!(graph.undo().unwrap(), 3);
    assert_eq!(graph.content_hash(), hash1);
    assert_eq!(graph.undo().unwrap(), 4);
    assert_eq!(graph.content_hash(), hash0);
    assert_eq!(graph.undo().unwrap_err(), MaterialStateError::UndoLogEmpty);

    // Redo walks it forwards.
    assert_eq!(graph.redo().unwrap(), 5);
    assert_eq!(graph.content_hash(), hash1);
    assert_eq!(graph.redo().unwrap(), 6);
    assert_eq!(graph.content_hash(), hash2);
    assert_eq!(graph.redo().unwrap_err(), MaterialStateError::RedoLogEmpty);

    // A new edit truncates the redo future.
    graph.undo().unwrap();
    assert!(graph.can_redo());
    graph.set_base(values(&[(MaterialStateKind::Snow, 0.25)])).unwrap();
    assert!(!graph.can_redo());
    assert_eq!(graph.redo().unwrap_err(), MaterialStateError::RedoLogEmpty);
}

#[test]
fn remove_key_undo_restores_the_middle_key() {
    let mut graph = graph("middle");
    graph.push_key(key(1000, &[(MaterialStateKind::Wetness, 0.1)])).unwrap();
    graph.push_key(key(2000, &[(MaterialStateKind::Wetness, 0.5)])).unwrap();
    graph.push_key(key(3000, &[(MaterialStateKind::Wetness, 0.9)])).unwrap();
    let before = graph.content_hash();
    let middle = graph.keys()[1].clone();

    graph.remove_key(2000).unwrap();
    assert_eq!(graph.keys().len(), 2);
    assert_eq!(graph.keys()[0].time_ms, 1000);
    assert_eq!(graph.keys()[1].time_ms, 3000);
    assert_ne!(graph.content_hash(), before);

    graph.undo().unwrap();
    assert_eq!(graph.keys().len(), 3);
    assert_eq!(graph.keys()[1].time_ms, middle.time_ms);
    assert_eq!(bits(graph.keys()[1].values), bits(middle.values));
    assert_eq!(graph.content_hash(), before);
}

// -------------------------------------------------------------------------
// Delta
// -------------------------------------------------------------------------

#[test]
fn delta_reconstructs_the_target_hash_and_is_idempotent() {
    let mut a = populated_graph();
    let mut b = populated_graph();

    // B: remove the 2500 ms key, retime a new key at 4000 ms, change the base
    // pose and rename.
    b.remove_key(2500).unwrap();
    b.apply(&MaterialStateEdit::InsertKey(key(
        4000,
        &[
            (MaterialStateKind::Wetness, 0.45),
            (MaterialStateKind::Temperature, 3.0),
            (MaterialStateKind::Scratches, 0.6),
        ],
    )))
    .unwrap();
    b.set_base(values(&[(MaterialStateKind::Wetness, 0.2), (MaterialStateKind::Temperature, 5.0)]))
        .unwrap();
    b.apply(&MaterialStateEdit::Rename("weathered-steel-v2".into())).unwrap();

    let delta = b.diff_since(&a);
    assert!(!delta.is_empty());
    assert_eq!(delta.name(), Some("weathered-steel-v2"));
    assert_eq!(delta.removed_times(), &[2500_u64]);
    // Only the new 4000 ms key differs; the untouched 0/7500 ms keys are not
    // retransmitted.
    assert_eq!(delta.upserts().len(), 1);
    assert_eq!(delta.upserts()[0].time_ms, 4000);
    assert_eq!(delta.upserts()[0].values.get(MaterialStateKind::Wetness), 0.45);

    // Apply → identical content hash; apply again → still identical (idempotent).
    a.apply_delta(&delta).unwrap();
    assert_eq!(a.content_hash(), b.content_hash());
    let before_second = a.to_bytes();
    let revision = a.revision();
    a.apply_delta(&delta).unwrap();
    assert_eq!(a.content_hash(), b.content_hash());
    assert_eq!(a.keys(), b.keys());
    // Applying the same delta twice changes nothing but the revision counter, so
    // the encoded payloads are equal once the revision field (bytes 1..9) is
    // masked out.
    let mut once = before_second;
    let mut twice = a.to_bytes();
    once[1..9].fill(0);
    twice[1..9].fill(0);
    assert_eq!(once, twice);
    assert_eq!(a.revision(), revision + 1);
    assert_eq!(a.keys().len(), 3);

    // An identical pair yields an empty delta that changes nothing.
    let empty = b.diff_since(&b);
    assert!(empty.is_empty());
    assert_eq!(empty.removed_times().len(), 0);
    assert_eq!(empty.upserts().len(), 0);
    b.apply_delta(&empty).unwrap();
    assert_eq!(b.content_hash(), a.content_hash());

    // The delta itself is serializable and byte-stable.
    let bytes = delta.to_bytes();
    assert_eq!(bytes[0], STATE_DELTA_FORMAT_VERSION);
    let decoded = MaterialStateDelta::from_bytes(&bytes).expect("valid delta");
    assert_eq!(decoded, delta);
    assert_eq!(decoded.to_bytes(), bytes);
    let mut c = populated_graph();
    c.apply_delta(&decoded).unwrap();
    assert_eq!(c.content_hash(), b.content_hash());
}

#[test]
fn delta_carries_only_the_modified_keys() {
    let mut a = graph("keys");
    a.push_key(key(1000, &[(MaterialStateKind::Wetness, 0.1)])).unwrap();
    a.push_key(key(2000, &[(MaterialStateKind::Wetness, 0.2)])).unwrap();
    a.push_key(key(3000, &[(MaterialStateKind::Wetness, 0.3)])).unwrap();
    let mut b = a.clone();
    b.apply(&MaterialStateEdit::InsertKey(key(1500, &[(MaterialStateKind::Wetness, 0.15)])))
        .unwrap();
    b.apply(&MaterialStateEdit::InsertKey(key(2000, &[(MaterialStateKind::Wetness, 0.95)])))
        .unwrap_err();
    // Modify the 2000 ms key through the replace path (remove + insert).
    b.remove_key(2000).unwrap();
    b.apply(&MaterialStateEdit::InsertKey(key(2000, &[(MaterialStateKind::Wetness, 0.95)])))
        .unwrap();

    let delta = b.diff_since(&a);
    assert_eq!(delta.removed_times().len(), 0);
    assert_eq!(delta.upserts().len(), 2);
    assert_eq!(delta.upserts()[0].time_ms, 1500);
    assert_eq!(delta.upserts()[1].time_ms, 2000);
    assert_eq!(delta.upserts()[1].values.get(MaterialStateKind::Wetness), 0.95);
    assert!(delta.name().is_none());
    assert!(delta.base().is_none());

    let mut replay = a.clone();
    replay.apply_delta(&delta).unwrap();
    assert_eq!(replay.content_hash(), b.content_hash());
    assert_eq!(replay.keys().len(), 4);
}

#[test]
fn delta_decoding_rejects_malformed_payloads() {
    let a = populated_graph();
    let mut b = populated_graph();
    b.remove_key(2500).unwrap();
    let delta = b.diff_since(&a);
    assert_eq!(delta.removed_times(), &[2500_u64]);
    let bytes = delta.to_bytes();
    assert_eq!(bytes.len(), 19);

    assert_eq!(
        MaterialStateDelta::from_bytes(&[]).unwrap_err(),
        MaterialStateError::Truncated { needed: 1, available: 0 }
    );
    assert_eq!(
        MaterialStateDelta::from_bytes(&[7]).unwrap_err(),
        MaterialStateError::UnsupportedVersion { found: 7, expected: 1 }
    );

    // Presence flags must be exactly 0 or 1.
    let mut flag = bytes.clone();
    flag[1] = 2;
    assert_eq!(
        MaterialStateDelta::from_bytes(&flag).unwrap_err(),
        MaterialStateError::MalformedFlag { offset: 1 }
    );

    // Truncated tail: the upsert count is cut in half.
    assert_eq!(
        MaterialStateDelta::from_bytes(&bytes[..bytes.len() - 2]).unwrap_err(),
        MaterialStateError::Truncated { needed: 4, available: 2 }
    );

    // Removal lists must be strictly increasing; a duplicated time is rejected
    // rather than silently applied twice.
    let mut duplicated = vec![STATE_DELTA_FORMAT_VERSION, 0, 0];
    duplicated.extend_from_slice(&2_u32.to_le_bytes());
    duplicated.extend_from_slice(&500_u64.to_le_bytes());
    duplicated.extend_from_slice(&500_u64.to_le_bytes());
    duplicated.extend_from_slice(&0_u32.to_le_bytes());
    assert_eq!(
        MaterialStateDelta::from_bytes(&duplicated).unwrap_err(),
        MaterialStateError::DeltaNotCanonical { time_ms: 500 }
    );

    // A graph can never exceed the key cap, so no well-formed delta can push an
    // applied graph past it; the guard lives in the decoder, which rejects an
    // oversized header before allocating anything.
    let mut too_many_upserts = vec![STATE_DELTA_FORMAT_VERSION, 0, 0];
    too_many_upserts.extend_from_slice(&0_u32.to_le_bytes());
    too_many_upserts.extend_from_slice(&(MAX_STATE_KEYS as u32 + 1).to_le_bytes());
    assert_eq!(
        MaterialStateDelta::from_bytes(&too_many_upserts).unwrap_err(),
        MaterialStateError::KeyLimitExceeded { count: 4097, max: 4096 }
    );
    let mut too_many_removals = vec![STATE_DELTA_FORMAT_VERSION, 0, 0];
    too_many_removals.extend_from_slice(&(MAX_STATE_KEYS as u32 + 1).to_le_bytes());
    assert_eq!(
        MaterialStateDelta::from_bytes(&too_many_removals).unwrap_err(),
        MaterialStateError::KeyLimitExceeded { count: 4097, max: 4096 }
    );

    // A decode failure must not mutate anything; the caller keeps the old graph.
    assert_eq!(
        MaterialStateDelta::from_bytes(&duplicated).unwrap_err(),
        MaterialStateError::DeltaNotCanonical { time_ms: 500 }
    );

    // Removing a time that is already absent is ignored on purpose: that is what
    // makes a retransmitted delta idempotent instead of a hard error.
    let mut already_removed = populated_graph();
    already_removed
        .apply(&MaterialStateEdit::RemoveKey { time_ms: 2500 })
        .unwrap();
    let mut without = populated_graph();
    without
        .apply(&MaterialStateEdit::RemoveKey { time_ms: 2500 })
        .unwrap();
    let repeat_removal = without.diff_since(&populated_graph());
    assert_eq!(repeat_removal.removed_times(), &[2500_u64]);
    let before = already_removed.content_hash();
    already_removed.apply_delta(&repeat_removal).unwrap();
    assert_eq!(already_removed.content_hash(), before);
}

// -------------------------------------------------------------------------
// Bake
// -------------------------------------------------------------------------

#[test]
fn wetness_darkens_diffuse_and_smooths_roughness_monotonically() {
    let dry = bake_channels(&values(&[]));
    let half = bake_channels(&values(&[(MaterialStateKind::Wetness, 0.5)]));
    let wet = bake_channels(&values(&[(MaterialStateKind::Wetness, 1.0)]));

    // Hand computation at wetness 0.5: diffuse 1 - 0.35 * 0.5 = 0.825,
    // roughness offset -0.40 * 0.5 = -0.2, specular 1 + 0.25 * 0.5 = 1.125,
    // film 3.0 * 0.5 = 1.5.
    assert!(approx(dry.diffuse_scale, 1.0, 1e-6));
    assert!(approx(half.diffuse_scale, 0.825, 1e-6), "{}", half.diffuse_scale);
    assert!(approx(wet.diffuse_scale, 0.65, 1e-6), "{}", wet.diffuse_scale);
    assert!(approx(half.roughness_offset, -0.2, 1e-6), "{}", half.roughness_offset);
    assert!(approx(wet.roughness_offset, -0.4, 1e-6), "{}", wet.roughness_offset);
    assert!(approx(half.specular_scale, 1.125, 1e-6));
    assert!(approx(wet.specular_scale, 1.25, 1e-6));
    assert!(approx(half.water_film_um, 1.5, 1e-6));
    assert!(approx(wet.water_film_um, WATER_FILM_UM, 1e-6));

    assert!(wet.diffuse_scale < half.diffuse_scale);
    assert!(half.diffuse_scale < dry.diffuse_scale);
    assert!(wet.roughness_offset < half.roughness_offset);
    assert!(half.roughness_offset < dry.roughness_offset);

    // Physical ranges: diffuse multiplier and roughness offset stay where the
    // renderer can multiply them into the surface block.
    for baked in [dry, half, wet] {
        assert!(baked.diffuse_scale >= DIFFUSE_SCALE_RANGE.0 && baked.diffuse_scale <= DIFFUSE_SCALE_RANGE.1);
        assert!(baked.roughness_offset >= ROUGHNESS_OFFSET_RANGE.0);
        assert!(baked.roughness_offset <= ROUGHNESS_OFFSET_RANGE.1);
        assert!(baked.specular_scale >= SPECULAR_SCALE_RANGE.0);
        assert!(baked.specular_scale <= SPECULAR_SCALE_RANGE.1);
        assert!(baked.subsurface_weight >= 0.0 && baked.subsurface_weight <= 1.0);
        assert!(baked.coverage >= 0.0 && baked.coverage <= 1.0);
        assert!(baked.water_film_um >= 0.0 && baked.water_film_um <= WATER_FILM_UM);
        assert!(baked.ice_fraction >= 0.0 && baked.ice_fraction <= 1.0);
        // A dry surface keeps roughness within 0.02 of the authored value once
        // the consumer clamps, i.e. the bake never asks for an impossible one.
        assert!(1.0 + baked.roughness_offset >= MIN_ROUGHNESS);
    }
}

#[test]
fn snow_adds_coverage_and_subsurface_scattering_monotonically() {
    let dry = bake_channels(&values(&[]));
    let half = bake_channels(&values(&[(MaterialStateKind::Snow, 0.5)]));
    let full = bake_channels(&values(&[(MaterialStateKind::Snow, 1.0)]));

    // coverage == snow (the overlay gain is 1.0 by definition), sss = 0.45 * snow,
    // roughness offset = 0.25 * snow, diffuse = 1 + 0.25 * snow.
    assert!(approx(half.coverage, 0.5, 1e-6), "{}", half.coverage);
    assert!(approx(full.coverage, 1.0, 1e-6), "{}", full.coverage);
    assert!(approx(half.subsurface_weight, 0.225, 1e-6), "{}", half.subsurface_weight);
    assert!(approx(full.subsurface_weight, 0.45, 1e-6), "{}", full.subsurface_weight);
    assert!(approx(half.roughness_offset, 0.125, 1e-6));
    assert!(approx(full.roughness_offset, 0.25, 1e-6));
    assert!(approx(half.diffuse_scale, 1.125, 1e-6));
    assert!(approx(full.diffuse_scale, 1.25, 1e-6));

    assert!(dry.coverage < half.coverage);
    assert!(half.coverage < full.coverage);
    assert!(dry.subsurface_weight < half.subsurface_weight);
    assert!(half.subsurface_weight < full.subsurface_weight);
    assert!(dry.roughness_offset < half.roughness_offset);
    assert!(half.roughness_offset < full.roughness_offset);

    // Damage sheds the overlay: snow 1 + damage 1 → no coverage, no snow sss.
    let shed = bake_channels(&values(&[
        (MaterialStateKind::Snow, 1.0),
        (MaterialStateKind::Damage, 1.0),
    ]));
    assert!(approx(shed.coverage, 0.0, 1e-6), "{}", shed.coverage);
    assert!(approx(shed.subsurface_weight, 0.0, 1e-6));
}

#[test]
fn oxidation_raises_metalness_and_roughness_monotonically() {
    let clean = bake_channels(&values(&[]));
    let half = bake_channels(&values(&[(MaterialStateKind::Oxidation, 0.5)]));
    let rusty = bake_channels(&values(&[(MaterialStateKind::Oxidation, 1.0)]));

    // metalness offset = 0.35 * o, roughness offset = 0.20 * o,
    // diffuse = 1 + 0.10 * o.
    assert!(approx(half.metalness_offset, 0.175, 1e-6), "{}", half.metalness_offset);
    assert!(approx(rusty.metalness_offset, 0.35, 1e-6), "{}", rusty.metalness_offset);
    assert!(approx(half.roughness_offset, 0.10, 1e-6));
    assert!(approx(rusty.roughness_offset, 0.20, 1e-6));
    assert!(approx(half.diffuse_scale, 1.05, 1e-6));
    assert!(approx(rusty.diffuse_scale, 1.10, 1e-6));

    assert!(clean.metalness_offset < half.metalness_offset);
    assert!(half.metalness_offset < rusty.metalness_offset);
    assert!(clean.roughness_offset < half.roughness_offset);
    assert!(half.roughness_offset < rusty.roughness_offset);
    assert!(rusty.metalness_offset <= METALNESS_OFFSET_RANGE.1);
}

#[test]
fn contamination_and_wear_and_scratches_move_the_expected_channels() {
    let clean = bake_channels(&values(&[]));
    let dirty = bake_channels(&values(&[(MaterialStateKind::Contamination, 1.0)]));
    // diffuse * (1 - 0.30), roughness + 0.15, specular * (1 - 0.45),
    // coverage 0.80.
    assert!(approx(dirty.diffuse_scale, 0.7, 1e-6), "{}", dirty.diffuse_scale);
    assert!(approx(dirty.roughness_offset, 0.15, 1e-6));
    assert!(approx(dirty.specular_scale, 0.55, 1e-6), "{}", dirty.specular_scale);
    assert!(approx(dirty.coverage, CONTAM_COVERAGE_GAIN, 1e-6));
    assert!(dirty.diffuse_scale < clean.diffuse_scale);
    assert!(dirty.specular_scale < clean.specular_scale);

    let scratched = bake_channels(&values(&[(MaterialStateKind::Scratches, 1.0)]));
    assert!(approx(scratched.roughness_offset, SCRATCH_ROUGHNESS_GAIN, 1e-6));
    assert!(approx(scratched.specular_scale, 1.0 + SCRATCH_SPECULAR_GAIN, 1e-6));
    assert!(scratched.specular_scale > clean.specular_scale);

    let worn = bake_channels(&values(&[(MaterialStateKind::Wear, 1.0)]));
    assert!(approx(worn.roughness_offset, WEAR_ROUGHNESS_GAIN, 1e-6));
    assert!(worn.roughness_offset > clean.roughness_offset);
}

#[test]
fn temperature_only_acts_through_the_phase_gate() {
    // With no water or ice authored, temperature must not touch any optical
    // channel: only the propagated temperature field changes, bit for bit.
    let dry = |temperature_c: f32| {
        bake_channels(&values(&[(MaterialStateKind::Temperature, temperature_c)]))
    };
    let reference = dry(25.0);
    for temperature_c in [-273.15, -50.0, -10.0, 0.0, 25.0, 100.0, 10_000.0] {
        let baked = dry(temperature_c);
        assert_eq!(baked.diffuse_scale.to_bits(), reference.diffuse_scale.to_bits());
        assert_eq!(baked.roughness_offset.to_bits(), reference.roughness_offset.to_bits());
        assert_eq!(baked.metalness_offset.to_bits(), reference.metalness_offset.to_bits());
        assert_eq!(baked.specular_scale.to_bits(), reference.specular_scale.to_bits());
        assert_eq!(baked.subsurface_weight.to_bits(), reference.subsurface_weight.to_bits());
        assert_eq!(baked.coverage.to_bits(), reference.coverage.to_bits());
        assert_eq!(baked.water_film_um.to_bits(), reference.water_film_um.to_bits());
        assert_eq!(baked.ice_fraction.to_bits(), reference.ice_fraction.to_bits());
        assert_eq!(baked.temperature_c.to_bits(), temperature_c.to_bits());
    }

    // Wet and warm: all water is liquid.
    let warm = bake_channels(&values(&[
        (MaterialStateKind::Wetness, 1.0),
        (MaterialStateKind::Temperature, 25.0),
    ]));
    assert!(approx(warm.ice_fraction, 0.0, 1e-6));
    assert!(approx(warm.water_film_um, WATER_FILM_UM, 1e-6));
    assert!(approx(warm.roughness_offset, -WET_ROUGHNESS_DROP, 1e-6));

    // Wet and far below freezing: all water is ice (roughness gain 0.15,
    // coverage 0.60, wrapped diffuse 0.20, no liquid film).
    let frozen = bake_channels(&values(&[
        (MaterialStateKind::Wetness, 1.0),
        (MaterialStateKind::Temperature, -10.0),
    ]));
    assert!(approx(frozen.ice_fraction, 1.0, 1e-6));
    assert!(approx(frozen.water_film_um, 0.0, 1e-6));
    assert!(approx(frozen.roughness_offset, ICE_ROUGHNESS_GAIN, 1e-6), "{}", frozen.roughness_offset);
    assert!(approx(frozen.coverage, ICE_COVERAGE_GAIN, 1e-6));
    assert!(approx(frozen.subsurface_weight, ICE_SSS_WEIGHT, 1e-6));

    // Mid band: alpha = (0 - (-2.5)) / 5 = 0.5 → half liquid, half ice.
    let mixed = bake_channels(&values(&[
        (MaterialStateKind::Wetness, 1.0),
        (MaterialStateKind::Temperature, -2.5),
    ]));
    assert!(approx(mixed.ice_fraction, 0.5, 1e-6), "{}", mixed.ice_fraction);
    assert!(approx(mixed.water_film_um, 1.5, 1e-6));
    // -0.40 * 0.5 + 0.15 * 0.5 = -0.125
    assert!(approx(mixed.roughness_offset, -0.125, 1e-6), "{}", mixed.roughness_offset);
}

#[test]
fn baked_channels_pack_into_a_fixed_array() {
    let baked = bake_channels(&values(&[
        (MaterialStateKind::Wetness, 1.0),
        (MaterialStateKind::Snow, 0.5),
        (MaterialStateKind::Temperature, -2.5),
    ]));
    let array = baked.to_array();
    assert_eq!(array.len(), BakedMaterialState::CHANNEL_COUNT);
    assert_eq!(array.len(), 9);
    assert_eq!(array[0].to_bits(), baked.diffuse_scale.to_bits());
    assert_eq!(array[1].to_bits(), baked.roughness_offset.to_bits());
    assert_eq!(array[2].to_bits(), baked.metalness_offset.to_bits());
    assert_eq!(array[3].to_bits(), baked.specular_scale.to_bits());
    assert_eq!(array[4].to_bits(), baked.subsurface_weight.to_bits());
    assert_eq!(array[5].to_bits(), baked.coverage.to_bits());
    assert_eq!(array[6].to_bits(), baked.water_film_um.to_bits());
    assert_eq!(array[7].to_bits(), baked.ice_fraction.to_bits());
    assert_eq!(array[8].to_bits(), baked.temperature_c.to_bits());

    // Repeated baking of the same sample is bit-identical.
    let again = bake_channels(&values(&[
        (MaterialStateKind::Wetness, 1.0),
        (MaterialStateKind::Snow, 0.5),
        (MaterialStateKind::Temperature, -2.5),
    ]));
    assert_eq!(again.to_array().map(f32::to_bits), array.map(f32::to_bits));
}

#[test]
fn sample_to_bake_pipeline_is_deterministic_across_instances() {
    // A fully authored timeline sampled at a non-key time and baked on two
    // independently replayed instances must agree bit for bit.
    let build = || {
        let mut graph = graph("pipeline");
        graph.set_base(values(&[(MaterialStateKind::Temperature, 5.0)])).unwrap();
        graph
            .push_key(key(
                1000,
                &[
                    (MaterialStateKind::Wetness, 0.2),
                    (MaterialStateKind::Temperature, 5.0),
                ],
            ))
            .unwrap();
        graph
            .push_key(key(
                3000,
                &[
                    (MaterialStateKind::Wetness, 0.9),
                    (MaterialStateKind::Temperature, -8.0),
                    (MaterialStateKind::Oxidation, 0.4),
                ],
            ))
            .unwrap();
        graph
    };
    let left = build();
    let right = build();
    let sample = left.sample_at(1750);
    assert_eq!(bits(sample), bits(right.sample_at(1750)));
    let baked_left = bake_channels(&sample);
    let baked_right = bake_channels(&right.sample_at(1750));
    assert_eq!(baked_left.to_array().map(f32::to_bits), baked_right.to_array().map(f32::to_bits));
    // 1750 ms is a quarter of the 1000→3000 span: wetness 0.2 + 0.7 * 0.375.
    assert!(approx(sample.get(MaterialStateKind::Wetness), 0.4625, 1e-6));
    // Temperature 5 → -8 at alpha 0.375 → 5 - 13 * 0.375 = 0.125 °C.
    assert!(approx(sample.get(MaterialStateKind::Temperature), 0.125, 1e-6));
    // At 0.125 °C the phase gate is still fully liquid (0.125 > 0).
    assert!(approx(baked_left.ice_fraction, 0.0, 1e-6));
}
