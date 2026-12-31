//! Executable evidence for the scene tree replication protocol.
//!
//! Every requirement of the protocol has a test here that fails if the
//! requirement regresses: exact byte counts at three scales, full snapshots
//! keyed on `base_version = 0`, out-of-order and duplicated chunk handling,
//! header disagreement, missing-chunk reporting, exhaustive single-bit
//! corruption, atomic application, incremental op accounting, the four
//! fail-closed budgets, the generation gate, and the wire/session seam.

use super::*;
use alloc::vec;
use alloc::vec::Vec;
use prism_world_persist::{checksum32, FieldId, TemplateId};

use crate::{
    decode_packet, encode_packet, ActorId, AuthToken, AuthorityPolicy, PermissionError,
    ReplicationPolicy, Session, SessionConfig, SessionConfigError, SessionError, SessionId,
    TransportPacket, WireCodecError, WorldMessage,
};

/// Failure of an executable evidence test.
enum TestFailure {
    /// The scene tree codec failed.
    Scene(SceneTreeError),
    /// The transport codec failed.
    Wire(WireCodecError),
    /// The session seam failed.
    Session(SessionError),
    /// The session configuration was rejected.
    Config(SessionConfigError),
    /// The persistence override codec failed.
    Codec,
    /// The persistence delta constructor failed.
    Delta,
    /// The encoded frame was too short for the field under test.
    Short,
    /// A chunked message did not complete.
    NotComplete,
}

impl From<SceneTreeError> for TestFailure {
    fn from(error: SceneTreeError) -> Self {
        Self::Scene(error)
    }
}

impl From<WireCodecError> for TestFailure {
    fn from(error: WireCodecError) -> Self {
        Self::Wire(error)
    }
}

impl From<SessionError> for TestFailure {
    fn from(error: SessionError) -> Self {
        Self::Session(error)
    }
}

impl From<SessionConfigError> for TestFailure {
    fn from(error: SessionConfigError) -> Self {
        Self::Config(error)
    }
}

impl core::fmt::Debug for TestFailure {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Scene(error) => formatter.debug_tuple("Scene").field(error).finish(),
            Self::Wire(error) => formatter.debug_tuple("Wire").field(error).finish(),
            Self::Session(error) => formatter.debug_tuple("Session").field(error).finish(),
            Self::Config(error) => formatter.debug_tuple("Config").field(error).finish(),
            Self::Codec => formatter.write_str("Codec"),
            Self::Delta => formatter.write_str("Delta"),
            Self::Short => formatter.write_str("Short"),
            Self::NotComplete => formatter.write_str("NotComplete"),
        }
    }
}

fn tree_key(template: u128, id: u64) -> SceneTreeKey {
    SceneTreeKey::new(TemplateId(template), id)
}

fn int(field: u64, value: i64) -> Result<OverrideDelta, TestFailure> {
    OverrideDelta::single(FieldId(field), OverrideValue::Integer(value))
        .map_err(|_| TestFailure::Delta)
}

fn pair(
    field: u64,
    value: i64,
    second: u64,
    second_value: i64,
) -> Result<OverrideDelta, TestFailure> {
    let records = vec![
        prism_world_persist::FieldOverride {
            field: FieldId(field),
            value: OverrideValue::Integer(value),
        },
        prism_world_persist::FieldOverride {
            field: FieldId(second),
            value: OverrideValue::Integer(second_value),
        },
    ];
    OverrideDelta::new(records).map_err(|_| TestFailure::Delta)
}

fn variant(persistent: Option<u128>, tier: u8) -> Result<InstanceVariantState, TestFailure> {
    InstanceVariantState::new(persistent.map(PersistentId), tier).map_err(TestFailure::Scene)
}

fn instance(
    local: u64,
    components: OverrideDelta,
    variant: InstanceVariantState,
) -> Result<InstanceState, TestFailure> {
    InstanceState::new(LocalInstanceId(local), components, variant).map_err(TestFailure::Scene)
}

fn tree(
    template: u128,
    id: u64,
    instances: Vec<InstanceState>,
) -> Result<SceneTreeEntry, TestFailure> {
    SceneTreeEntry::new(tree_key(template, id), instances).map_err(TestFailure::Scene)
}

fn state(version: u64, trees: Vec<SceneTreeEntry>) -> Result<SceneTreeState, TestFailure> {
    SceneTreeState::new(SceneTreeVersion(version), trees).map_err(TestFailure::Scene)
}

/// Builds one scale with per-instance component overrides.
///
/// Each tree holds `per_tree` instances. Instance `local` of tree `template`
/// carries one integer component whose value is `local` unless an override names
/// it. Even locals are persistent, odd locals are not, and the tier cycles
/// through every legal value so both variant encodings appear at every scale.
fn scaled(
    trees: u128,
    per_tree: u64,
    version: u64,
    overrides: &[(u128, u64, i64)],
) -> Result<SceneTreeState, TestFailure> {
    let mut entries = Vec::new();
    for template in 1..=trees {
        let mut instances = Vec::new();
        for local in 1..=per_tree {
            let value = overrides
                .iter()
                .find(|(owner, target, _)| *owner == template && *target == local)
                .map(|(_, _, value)| *value)
                .unwrap_or(local as i64);
            let persistent = if local % 2 == 0 {
                Some(template * 1_000 + u128::from(local))
            } else {
                None
            };
            let tier = (local % 4) as u8;
            instances.push(instance(
                local,
                int(local, value)?,
                variant(persistent, tier)?,
            )?);
        }
        entries.push(tree(template, template as u64, instances)?);
    }
    state(version, entries)
}

fn small_scale() -> Result<SceneTreeState, TestFailure> {
    scaled(1, 2, 1, &[])
}

fn medium_scale() -> Result<SceneTreeState, TestFailure> {
    scaled(3, 8, 1, &[])
}

fn boundary_scale() -> Result<SceneTreeState, TestFailure> {
    scaled(6, 32, 1, &[])
}

/// Returns the exact byte length a full snapshot of `state` must encode to in
/// the version one flat layout.
///
/// The formula is the flat protocol layout itself: six section counts, one
/// tagged tree record per tree, and one tagged instance record per instance,
/// each with the variant flag, the optional persistent id, and the
/// persistence-encoded component payload.
fn expected_flat_body_bytes(state: &SceneTreeState) -> Result<usize, TestFailure> {
    let mut total = BODY_SECTION_COUNT * 2 + state.tree_count() * (TAG_BYTES + TREE_KEY_BYTES);
    for entry in state.trees() {
        total += entry.instance_count()
            * (TAG_BYTES + TREE_KEY_BYTES + LOCAL_BYTES + COMPONENT_LEN_BYTES);
        for instance in entry.instances() {
            total += if instance.variant().persistent().is_some() {
                18
            } else {
                VARIANT_FIXED_BYTES
            };
            total += encode_delta(instance.components())
                .map_err(|_| TestFailure::Codec)?
                .len();
        }
    }
    Ok(total)
}

/// Encoded length of `value` under the compact integer prefix code.
///
/// Class `c` spends `c` bytes and carries `7c` bits, so the class is the
/// smallest `c` with `value < 2^(7c)`; a value that needs more than eight
/// classes escapes to one marker byte plus the field width. This reproduces the
/// encoder from the documented rule alone, which is what makes the byte counts
/// below a specification check instead of a copy of the implementation.
fn var_len_width(value: u128, escape_width: usize) -> usize {
    let mut class = 1_usize;
    let mut bits = 7_u32;
    while class < 8 && bits < 128 && value >= (1_u128 << bits) {
        class += 1;
        bits += 7;
    }
    if class == 8 && value >= (1_u128 << 56) {
        1 + escape_width
    } else {
        class
    }
}

/// Encoded length of an unsigned 64-bit field.
fn var_len_u64(value: u64) -> usize {
    var_len_width(u128::from(value), 8)
}

/// Encoded length of an unsigned 128-bit field.
fn var_len_u128(value: u128) -> usize {
    var_len_width(value, 16)
}

/// Encoded length of one tree key inside a compact record.
fn tree_key_len(key: SceneTreeKey) -> usize {
    var_len_u128(key.template.0) + var_len_u64(key.id)
}

/// Encoded length of one compact variant state: control byte, optional
/// persistent id, and tier.
fn variant_len(variant: InstanceVariantState) -> usize {
    let mut total = 2;
    if let Some(persistent) = variant.persistent() {
        total += var_len_u128(persistent.0);
    }
    total
}

/// Encoded length of one compact override payload: length prefix and bytes.
fn compact_blob_len(components: &OverrideDelta) -> Result<usize, TestFailure> {
    let encoded = encode_delta(components).map_err(|_| TestFailure::Codec)?;
    Ok(var_len_u64(encoded.len() as u64) + encoded.len())
}

/// Returns the exact byte length `delta` must encode to in the compact layout.
///
/// The sums walk the same six sections the encoder walks, in the same order, so
/// a regression in any single record shape changes this number.
fn expected_compact_body_bytes(delta: &SceneTreeDelta) -> Result<usize, TestFailure> {
    let mut total = BODY_SECTION_COUNT * 2;
    for key in delta.tree_additions().iter().chain(delta.tree_removals()) {
        total += tree_key_len(*key);
    }
    for addition in delta.instance_additions() {
        total += tree_key_len(addition.tree())
            + var_len_u64(addition.local().0)
            + variant_len(addition.variant())
            + compact_blob_len(addition.components())?;
    }
    for removal in delta.instance_removals() {
        total += tree_key_len(removal.tree()) + var_len_u64(removal.local().0);
    }
    for update in delta.component_updates() {
        total += tree_key_len(update.tree())
            + var_len_u64(update.local().0)
            + compact_blob_len(update.components())?;
    }
    for update in delta.variant_updates() {
        total += tree_key_len(update.tree())
            + var_len_u64(update.local().0)
            + variant_len(update.variant());
    }
    Ok(total)
}

fn le_u16(bytes: &[u8], at: usize) -> Result<u16, TestFailure> {
    let slice = bytes.get(at..at + 2).ok_or(TestFailure::Short)?;
    let mut array = [0_u8; 2];
    array.copy_from_slice(slice);
    Ok(u16::from_le_bytes(array))
}

fn le_u64(bytes: &[u8], at: usize) -> Result<u64, TestFailure> {
    let slice = bytes.get(at..at + 8).ok_or(TestFailure::Short)?;
    let mut array = [0_u8; 8];
    array.copy_from_slice(slice);
    Ok(u64::from_le_bytes(array))
}

fn le_u32(bytes: &[u8], at: usize) -> Result<u32, TestFailure> {
    let slice = bytes.get(at..at + 4).ok_or(TestFailure::Short)?;
    let mut array = [0_u8; 4];
    array.copy_from_slice(slice);
    Ok(u32::from_le_bytes(array))
}

fn decode_chunks(
    frames: &[Vec<u8>],
    budget: &SceneTreeBudget,
) -> Result<Vec<SceneTreeDeltaChunk>, TestFailure> {
    let mut chunks = Vec::new();
    for frame in frames {
        match decode_frame(frame, budget)? {
            SceneTreeFrame::DeltaChunk(chunk) => chunks.push(chunk),
            SceneTreeFrame::ResyncRequest(_) => return Err(TestFailure::NotComplete),
        }
    }
    Ok(chunks)
}

fn decode_single(bytes: &[u8], budget: &SceneTreeBudget) -> Result<SceneTreeDelta, TestFailure> {
    let chunk = match decode_frame(bytes, budget)? {
        SceneTreeFrame::DeltaChunk(chunk) => chunk,
        SceneTreeFrame::ResyncRequest(_) => return Err(TestFailure::NotComplete),
    };
    let mut assembler = SceneTreeChunkAssembler::new(*budget);
    match assembler.push(chunk)? {
        SceneTreeAssembly::Complete(delta) => Ok(delta),
        _ => Err(TestFailure::NotComplete),
    }
}

fn raw_body(counts: [u16; BODY_SECTION_COUNT], records: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    for count in counts {
        body.extend_from_slice(&count.to_le_bytes());
    }
    body.extend_from_slice(records);
    body
}

#[test]
fn three_scales_round_trip_with_exact_byte_counts() -> Result<(), TestFailure> {
    let budget = SceneTreeBudget::DEFAULT;
    let empty = SceneTreeState::empty(SceneTreeVersion::EMPTY);
    let mut observed = Vec::new();
    for (name, target) in [
        ("small", small_scale()?),
        ("medium", medium_scale()?),
        ("boundary", boundary_scale()?),
    ] {
        let delta = SceneTreeDelta::between(&empty, &target)?;
        assert!(delta.is_full_snapshot(), "{name}: full snapshot");
        assert_eq!(delta.base(), SceneTreeVersion::EMPTY, "{name}: base");
        assert_eq!(delta.target(), target.version(), "{name}: target");
        assert_eq!(delta.tree_count(), target.tree_count(), "{name}: trees");
        assert_eq!(
            delta.instance_count(),
            target.instance_count(),
            "{name}: instances"
        );
        assert_eq!(delta.instance_removals().len(), 0, "{name}: no removals");
        assert_eq!(delta.component_updates().len(), 0, "{name}: no updates");
        assert_eq!(delta.variant_updates().len(), 0, "{name}: no switches");

        let body = delta.encode_body()?;
        assert_eq!(
            body.len(),
            expected_compact_body_bytes(&delta)?,
            "{name}: compact body"
        );
        assert_eq!(
            delta.encode_body_v1()?.len(),
            expected_flat_body_bytes(&target)?,
            "{name}: flat body"
        );

        let frames = delta.encode_frames(&budget, usize::MAX)?;
        assert_eq!(frames.len(), 1, "{name}: one chunk");
        let frame = frames.first().ok_or(TestFailure::Short)?;
        assert_eq!(
            frame.len(),
            body.len() + CHUNK_FRAME_OVERHEAD,
            "{name}: frame"
        );
        assert_eq!(frame.get(..4), Some(MAGIC.as_slice()), "{name}: magic");
        assert_eq!(
            frame.get(4).copied(),
            Some(SCENE_TREE_PROTOCOL_VERSION),
            "{name}: version"
        );
        assert_eq!(
            frame.get(5).copied(),
            Some(KIND_DELTA_CHUNK),
            "{name}: kind"
        );
        assert_eq!(le_u64(frame, 6)?, 0, "{name}: base_version zero");
        assert_eq!(le_u64(frame, 14)?, target.version().get(), "{name}: target");
        assert_eq!(le_u16(frame, 22)?, 1, "{name}: chunk_total");
        assert_eq!(le_u16(frame, 24)?, 1, "{name}: chunk_index");
        assert_eq!(
            le_u32(frame, 34)? as usize,
            body.len(),
            "{name}: chunk_len is the body length"
        );

        let decoded = decode_single(frame, &budget)?;
        assert_eq!(decoded, delta, "{name}: round trip");

        let mut receiver = SceneTreeState::empty(SceneTreeVersion::EMPTY);
        assert_eq!(
            receiver.apply(&decoded)?,
            SceneTreeApplyOutcome::Applied {
                from: SceneTreeVersion::EMPTY,
                to: target.version(),
                changed: delta.op_count(),
            },
            "{name}: apply outcome"
        );
        assert_eq!(receiver, target, "{name}: materialized state");
        observed.push(body.len());
    }
    assert!(
        observed.iter().all(|bytes| *bytes > 0),
        "every scale encodes a body"
    );
    assert!(observed[0] < observed[1], "small < medium");
    assert!(observed[1] < observed[2], "medium < boundary");
    Ok(())
}

#[test]
fn full_snapshot_replaces_a_populated_receiver() -> Result<(), TestFailure> {
    let budget = SceneTreeBudget::DEFAULT;
    let mut receiver = scaled(2, 3, 1, &[])?;
    let before = receiver.clone();
    let target = scaled(1, 4, 3, &[])?;
    let empty = SceneTreeState::empty(SceneTreeVersion::EMPTY);
    let snapshot = SceneTreeDelta::between(&empty, &target)?;
    assert!(snapshot.is_full_snapshot());
    assert_eq!(snapshot.tree_removals().len(), 0, "snapshot removals");

    let outcome = receiver.apply(&snapshot)?;
    assert_eq!(
        outcome,
        SceneTreeApplyOutcome::Applied {
            from: SceneTreeVersion(1),
            to: SceneTreeVersion(3),
            changed: snapshot.op_count(),
        }
    );
    assert_eq!(receiver, target, "snapshot replaces the whole tree set");
    assert_ne!(receiver, before, "receiver actually changed");
    assert_eq!(receiver.tree_count(), 1);
    assert_eq!(receiver.instance_count(), 4);

    assert_eq!(
        receiver.apply(&snapshot)?,
        SceneTreeApplyOutcome::AlreadyCurrent {
            version: SceneTreeVersion(3),
        },
        "replaying a snapshot is a no-op"
    );
    assert_eq!(receiver, target);
    let bytes = snapshot.encode_frames(&budget, usize::MAX)?;
    assert_eq!(bytes.len(), 1);
    Ok(())
}

#[test]
fn forty_seven_chunks_complete_in_reverse_order() -> Result<(), TestFailure> {
    let budget = SceneTreeBudget::DEFAULT;
    let target = boundary_scale()?;
    let empty = SceneTreeState::empty(SceneTreeVersion::EMPTY);
    let delta = SceneTreeDelta::between(&empty, &target)?;
    let body = delta.encode_body()?;
    let capacity = body.len().div_ceil(47);
    assert_eq!(
        body.len(),
        expected_compact_body_bytes(&delta)?,
        "boundary body bytes"
    );
    assert_eq!(capacity, body.len().div_ceil(47), "capacity for 47 chunks");
    let frames = delta.encode_frames(&budget, capacity)?;
    assert_eq!(frames.len(), 47, "exactly 47 chunks");
    let chunks = decode_chunks(&frames, &budget)?;
    assert_eq!(chunks.len(), 47);

    let mut assembler = SceneTreeChunkAssembler::new(budget);
    let mut pushed = 0_usize;
    for chunk in chunks.iter().rev() {
        let index = chunk.index();
        if index == 1 {
            continue;
        }
        pushed += 1;
        match assembler.push(chunk.clone())? {
            SceneTreeAssembly::NeedMore {
                received,
                total,
                missing,
            } => {
                assert_eq!(total, 47, "total");
                assert_eq!(received, pushed, "received after {pushed} pushes");
                assert_eq!(missing.len(), 47 - pushed, "missing length");
                assert!(!missing.contains(&index), "index {index} not missing");
                assert_eq!(missing.first().copied(), Some(1), "still waiting for 1");
            }
            other => {
                assert_eq!(
                    other,
                    SceneTreeAssembly::Duplicate { index: 0 },
                    "unexpected outcome"
                );
            }
        }
    }
    assert_eq!(assembler.received(), 46);
    assert_eq!(assembler.missing(), vec![1]);
    let last = chunks.first().cloned().ok_or(TestFailure::Short)?;
    match assembler.push(last)? {
        SceneTreeAssembly::Complete(reassembled) => assert_eq!(reassembled, delta),
        _ => return Err(TestFailure::NotComplete),
    }
    assert_eq!(assembler.received(), 0, "assembler resets after completion");
    Ok(())
}

#[test]
fn duplicate_chunks_are_ignored_and_conflicting_chunks_rejected() -> Result<(), TestFailure> {
    let budget = SceneTreeBudget::DEFAULT;
    let target = medium_scale()?;
    let empty = SceneTreeState::empty(SceneTreeVersion::EMPTY);
    let delta = SceneTreeDelta::between(&empty, &target)?;
    let body = delta.encode_body()?;
    let frames = delta.encode_frames(&budget, body.len() / 3 + 1)?;
    assert_eq!(frames.len(), 3, "three chunks");
    let chunks = decode_chunks(&frames, &budget)?;
    let first = chunks.first().cloned().ok_or(TestFailure::Short)?;
    let second = chunks.get(1).cloned().ok_or(TestFailure::Short)?;
    let third = chunks.get(2).cloned().ok_or(TestFailure::Short)?;
    let mut assembler = SceneTreeChunkAssembler::new(budget);

    assert!(matches!(
        assembler.push(first.clone())?,
        SceneTreeAssembly::NeedMore { received: 1, .. }
    ));
    assert_eq!(
        assembler.push(first.clone())?,
        SceneTreeAssembly::Duplicate { index: 1 },
        "byte-identical duplicate is absorbed"
    );
    assert_eq!(assembler.received(), 1, "duplicate does not advance");

    let mut payload = first.payload().to_vec();
    let last = payload.pop().ok_or(TestFailure::Short)?;
    payload.push(last ^ 0x01);
    let conflicting = SceneTreeDeltaChunk::new(
        first.base(),
        first.target(),
        first.index(),
        first.total(),
        first.body_bytes(),
        first.body_checksum(),
        payload,
    )?;
    assert_eq!(
        assembler.push(conflicting),
        Err(SceneTreeError::ConflictingChunk(1)),
        "same index with different bytes conflicts"
    );
    assert_eq!(assembler.received(), 1, "conflict does not advance");
    assert_eq!(
        assembler.push(first)?,
        SceneTreeAssembly::Duplicate { index: 1 },
        "the original chunk is still intact after a rejected conflict"
    );
    assert!(matches!(
        assembler.push(second)?,
        SceneTreeAssembly::NeedMore { received: 2, .. }
    ));
    match assembler.push(third)? {
        SceneTreeAssembly::Complete(reassembled) => assert_eq!(reassembled, delta),
        _ => return Err(TestFailure::NotComplete),
    }
    Ok(())
}

#[test]
fn chunk_header_disagreement_names_the_field() -> Result<(), TestFailure> {
    let budget = SceneTreeBudget::DEFAULT;
    let target = medium_scale()?;
    let empty = SceneTreeState::empty(SceneTreeVersion::EMPTY);
    let snapshot = SceneTreeDelta::between(&empty, &target)?;
    // A wide generation span keeps every single-field mutation inside a legal
    // span, so the assembler is what rejects it rather than the chunk type.
    let delta = SceneTreeDelta::new(
        SceneTreeVersion(1),
        SceneTreeVersion(5),
        snapshot.sections().clone(),
    )?;
    let body = delta.encode_body()?;
    let frames = delta.encode_frames(&budget, body.len() / 3 + 1)?;
    let chunks = decode_chunks(&frames, &budget)?;
    let first = chunks.first().cloned().ok_or(TestFailure::Short)?;
    let second = chunks.get(1).cloned().ok_or(TestFailure::Short)?;

    let mutations: [(&'static str, SceneTreeDeltaChunk); 5] = [
        (
            "base_version",
            SceneTreeDeltaChunk::new(
                SceneTreeVersion(second.base().get() + 1),
                second.target(),
                second.index(),
                second.total(),
                second.body_bytes(),
                second.body_checksum(),
                second.payload().to_vec(),
            )?,
        ),
        (
            "target_version",
            SceneTreeDeltaChunk::new(
                second.base(),
                SceneTreeVersion(second.target().get() + 1),
                second.index(),
                second.total(),
                second.body_bytes(),
                second.body_checksum(),
                second.payload().to_vec(),
            )?,
        ),
        (
            "chunk_total",
            SceneTreeDeltaChunk::new(
                second.base(),
                second.target(),
                second.index(),
                second.total() + 1,
                second.body_bytes(),
                second.body_checksum(),
                second.payload().to_vec(),
            )?,
        ),
        (
            "body_bytes",
            SceneTreeDeltaChunk::new(
                second.base(),
                second.target(),
                second.index(),
                second.total(),
                second.body_bytes() + 1,
                second.body_checksum(),
                second.payload().to_vec(),
            )?,
        ),
        (
            "body_checksum",
            SceneTreeDeltaChunk::new(
                second.base(),
                second.target(),
                second.index(),
                second.total(),
                second.body_bytes(),
                second.body_checksum() ^ 0xffff_ffff,
                second.payload().to_vec(),
            )?,
        ),
    ];
    for (field, chunk) in mutations {
        let mut assembler = SceneTreeChunkAssembler::new(budget);
        assert!(matches!(
            assembler.push(first.clone())?,
            SceneTreeAssembly::NeedMore { .. }
        ));
        assert_eq!(
            assembler.push(chunk),
            Err(SceneTreeError::ChunkHeaderMismatch { field }),
            "field {field} must be named exactly"
        );
        assert_eq!(assembler.received(), 1, "mismatch does not advance");
    }
    Ok(())
}

#[test]
fn gaps_report_exactly_the_missing_chunk_indexes() -> Result<(), TestFailure> {
    let budget = SceneTreeBudget::DEFAULT;
    let target = medium_scale()?;
    let empty = SceneTreeState::empty(SceneTreeVersion::EMPTY);
    let delta = SceneTreeDelta::between(&empty, &target)?;
    let body = delta.encode_body()?;
    let frames = delta.encode_frames(&budget, body.len().div_ceil(7))?;
    assert_eq!(
        body.len(),
        expected_compact_body_bytes(&delta)?,
        "medium body bytes"
    );
    assert_eq!(frames.len(), 7, "seven chunks");
    let chunks = decode_chunks(&frames, &budget)?;
    let mut assembler = SceneTreeChunkAssembler::new(budget);
    assert_eq!(
        assembler.missing(),
        Vec::<u16>::new(),
        "nothing missing yet"
    );

    for wanted in [1_u16, 3, 5] {
        let chunk = chunks
            .iter()
            .find(|chunk| chunk.index() == wanted)
            .cloned()
            .ok_or(TestFailure::Short)?;
        assert!(matches!(
            assembler.push(chunk)?,
            SceneTreeAssembly::NeedMore { .. }
        ));
    }
    assert_eq!(assembler.received(), 3);
    assert_eq!(assembler.missing(), vec![2, 4, 6, 7], "gap is explicit");

    let second = chunks
        .iter()
        .find(|chunk| chunk.index() == 2)
        .cloned()
        .ok_or(TestFailure::Short)?;
    match assembler.push(second)? {
        SceneTreeAssembly::NeedMore {
            received,
            total,
            missing,
        } => {
            assert_eq!(received, 4);
            assert_eq!(total, 7);
            assert_eq!(missing, vec![4, 6, 7], "remaining gap is explicit");
        }
        _ => return Err(TestFailure::NotComplete),
    }
    Ok(())
}

#[test]
fn every_single_bit_flip_is_rejected() -> Result<(), TestFailure> {
    let budget = SceneTreeBudget::DEFAULT;
    let target = small_scale()?;
    let empty = SceneTreeState::empty(SceneTreeVersion::EMPTY);
    let delta = SceneTreeDelta::between(&empty, &target)?;
    let frames = delta.encode_frames(&budget, usize::MAX)?;
    let frame = frames.first().cloned().ok_or(TestFailure::Short)?;
    assert_eq!(
        frame.len(),
        delta.encode_body()?.len() + CHUNK_FRAME_OVERHEAD
    );

    let mut flips = 0_usize;
    for byte in 0..frame.len() {
        for bit in 0..8 {
            let mut corrupt = frame.clone();
            let mask = 1_u8 << bit;
            let original = corrupt.get(byte).copied().ok_or(TestFailure::Short)?;
            corrupt[byte] = original ^ mask;
            assert!(
                decode_frame(&corrupt, &budget).is_err(),
                "byte {byte} bit {bit} must be rejected"
            );
            flips += 1;
        }
    }
    assert_eq!(flips, frame.len() * 8, "exhaustive over the whole frame");

    let truncations = frame.len();
    for length in 0..truncations {
        let prefix = frame.get(..length).ok_or(TestFailure::Short)?;
        assert!(
            decode_frame(prefix, &budget).is_err(),
            "prefix of {length} bytes must be rejected"
        );
    }
    let mut extended = frame.clone();
    extended.push(0);
    assert!(
        decode_frame(&extended, &budget).is_err(),
        "trailing bytes are rejected"
    );
    Ok(())
}

#[test]
fn a_rejected_apply_leaves_no_half_tree() -> Result<(), TestFailure> {
    let receiver = medium_scale()?;
    let key = tree_key(1, 1);
    let budget = SceneTreeBudget::DEFAULT;

    let mut sections = SceneTreeDeltaSections::default();
    sections.component_updates.push(ComponentUpdate::new(
        key,
        LocalInstanceId(1),
        pair(1, 11, 2, 22)?,
    )?);
    sections.component_updates.push(ComponentUpdate::new(
        key,
        LocalInstanceId(999),
        int(1, 11)?,
    )?);
    sections.tree_additions.push(tree_key(9, 9));
    let delta = SceneTreeDelta::new(SceneTreeVersion(1), SceneTreeVersion(2), sections)?;
    assert_eq!(delta.component_updates().len(), 2);

    let mut victim = receiver.clone();
    let outcome = victim.apply(&delta);
    assert_eq!(
        outcome,
        Err(SceneTreeError::UnknownInstance {
            tree: key,
            local: LocalInstanceId(999),
        }),
        "the second op fails"
    );
    assert_eq!(victim, receiver, "no tree, no component, no version change");
    assert!(victim.tree(tree_key(9, 9)).is_none(), "no half tree");

    let mut rejected = SceneTreeDeltaSections::default();
    rejected.component_updates.push(ComponentUpdate::new(
        tree_key(9, 9),
        LocalInstanceId(1),
        int(1, 1)?,
    )?);
    let unknown_tree = SceneTreeDelta::new(SceneTreeVersion(1), SceneTreeVersion(2), rejected)?;
    assert_eq!(
        victim.apply(&unknown_tree),
        Err(SceneTreeError::UnknownTree(tree_key(9, 9)))
    );
    assert_eq!(victim, receiver);

    let encoded = delta.encode_frames(&budget, usize::MAX)?;
    assert_eq!(encoded.len(), 1, "the bad delta still encodes");
    Ok(())
}

#[test]
fn replaying_an_incremental_delta_is_idempotent() -> Result<(), TestFailure> {
    let from = scaled(2, 4, 1, &[])?;
    let to = scaled(2, 4, 2, &[(1, 2, -7), (2, 4, 900)])?;
    let delta = SceneTreeDelta::between(&from, &to)?;
    assert_eq!(delta.tree_count(), 0, "no tree moved");
    assert_eq!(delta.component_updates().len(), 2);
    assert_eq!(delta.instance_count(), 2);
    assert_eq!(delta.instance_removals().len(), 0);
    assert_eq!(delta.instance_additions().len(), 0);

    let mut first = from.clone();
    assert_eq!(
        first.apply(&delta)?,
        SceneTreeApplyOutcome::Applied {
            from: SceneTreeVersion(1),
            to: SceneTreeVersion(2),
            changed: 2,
        }
    );
    assert_eq!(first, to);
    let after_first = first.clone();

    assert_eq!(
        first.apply(&delta)?,
        SceneTreeApplyOutcome::AlreadyCurrent {
            version: SceneTreeVersion(2),
        }
    );
    assert_eq!(first, after_first, "replay is a no-op");
    assert_eq!(first, to);

    let mut second = from.clone();
    second.apply(&delta)?;
    assert_eq!(second, first, "absolute assignment is order-independent");
    Ok(())
}

#[test]
fn one_component_change_puts_exactly_one_instance_on_the_wire() -> Result<(), TestFailure> {
    let from = scaled(3, 40, 1, &[])?;
    let to = scaled(3, 40, 2, &[(2, 7, -99)])?;
    assert_eq!(from.instance_count(), 120);
    assert_eq!(to.instance_count(), 120);

    let delta = SceneTreeDelta::between(&from, &to)?;
    assert_eq!(delta.tree_count(), 0, "no trees recorded");
    assert_eq!(delta.instance_additions().len(), 0);
    assert_eq!(delta.instance_removals().len(), 0);
    assert_eq!(delta.component_updates().len(), 1, "exactly one update");
    assert_eq!(delta.variant_updates().len(), 0);
    assert_eq!(delta.op_count(), 1, "exactly one op");
    assert_eq!(
        delta.touched_instances().len(),
        1,
        "one instance on the wire"
    );
    assert_eq!(
        delta
            .component_updates()
            .first()
            .map(|update| update.local()),
        Some(LocalInstanceId(7))
    );
    assert_eq!(
        delta
            .component_updates()
            .first()
            .map(|update| update.tree()),
        Some(tree_key(2, 2))
    );

    let body = delta.encode_body()?;
    assert_eq!(
        body.len(),
        expected_compact_body_bytes(&delta)?,
        "one compact component-update record"
    );
    let encoded = encode_delta(
        delta
            .component_updates()
            .first()
            .ok_or(TestFailure::Short)?
            .components(),
    )
    .map_err(|_| TestFailure::Codec)?;
    assert_eq!(
        delta.encode_body_v1()?.len(),
        BODY_SECTION_COUNT * 2
            + TAG_BYTES
            + TREE_KEY_BYTES
            + LOCAL_BYTES
            + COMPONENT_LEN_BYTES
            + encoded.len(),
        "one flat component-update record"
    );

    let empty = SceneTreeState::empty(SceneTreeVersion::EMPTY);
    let full = SceneTreeDelta::between(&empty, &to)?;
    let full_body = full.encode_body()?;
    assert_eq!(
        full_body.len(),
        expected_compact_body_bytes(&full)?,
        "the same state as a full snapshot"
    );
    // Compaction shrinks both bodies, so the ratio narrows: one component op is
    // still more than fifty times smaller than the snapshot of the same state.
    assert!(
        body.len() * 50 < full_body.len(),
        "incremental {} vs full {}",
        body.len(),
        full_body.len()
    );

    let mut receiver = from;
    assert_eq!(
        receiver.apply(&delta)?,
        SceneTreeApplyOutcome::Applied {
            from: SceneTreeVersion(1),
            to: SceneTreeVersion(2),
            changed: 1,
        }
    );
    assert_eq!(receiver, to);
    Ok(())
}

#[test]
fn removal_and_variant_switch_have_distinct_tags_and_counts() -> Result<(), TestFailure> {
    let base = state(
        1,
        vec![tree(
            1,
            1,
            vec![
                instance(1, int(1, 5)?, variant(None, 0)?)?,
                instance(2, int(2, 6)?, variant(None, 0)?)?,
            ],
        )?],
    )?;
    let next = state(
        2,
        vec![tree(
            1,
            1,
            vec![instance(1, int(1, 5)?, variant(Some(0xabc), 2)?)?],
        )?],
    )?;
    let delta = SceneTreeDelta::between(&base, &next)?;
    assert_eq!(delta.instance_removals().len(), 1, "one removal");
    assert_eq!(delta.variant_updates().len(), 1, "one variant switch");
    assert_eq!(delta.component_updates().len(), 0, "components unchanged");
    assert_eq!(delta.instance_additions().len(), 0, "no additions");
    assert_eq!(delta.instance_count(), 2);
    assert_eq!(delta.variant_count(), 1);
    assert_eq!(delta.component_count(), 0);

    let removed = delta.instance_removals().first().copied();
    assert_eq!(
        removed,
        Some(InstanceRef::new(tree_key(1, 1), LocalInstanceId(2)))
    );
    let switched = delta.variant_updates().first().map(|update| update.local());
    assert_eq!(switched, Some(LocalInstanceId(1)));

    assert_eq!(SceneTreeOpTag::InstanceRemove.as_u8(), 4);
    assert_eq!(SceneTreeOpTag::VariantUpdate.as_u8(), 6);
    assert_ne!(
        SceneTreeOpTag::InstanceRemove.as_u8(),
        SceneTreeOpTag::VariantUpdate.as_u8()
    );

    let body = delta.encode_body()?;
    assert_eq!(
        body.len(),
        expected_compact_body_bytes(&delta)?,
        "one compact removal record plus one persistent variant record"
    );
    assert_eq!(
        delta.encode_body_v1()?.len(),
        BODY_SECTION_COUNT * 2
            + (TAG_BYTES + TREE_KEY_BYTES + LOCAL_BYTES)
            + (TAG_BYTES + TREE_KEY_BYTES + LOCAL_BYTES + 18),
        "one flat removal record plus one flat persistent variant record"
    );
    let mut receiver = base;
    receiver.apply(&delta)?;
    assert_eq!(receiver, next);
    Ok(())
}

#[test]
fn op_tags_are_explicit_and_round_trip() -> Result<(), TestFailure> {
    let tags = [
        SceneTreeOpTag::TreeAdd,
        SceneTreeOpTag::TreeRemove,
        SceneTreeOpTag::InstanceAdd,
        SceneTreeOpTag::InstanceRemove,
        SceneTreeOpTag::ComponentUpdate,
        SceneTreeOpTag::VariantUpdate,
    ];
    let mut seen = Vec::new();
    for (index, tag) in tags.iter().enumerate() {
        assert_eq!(tag.as_u8(), index as u8 + 1, "tag numbering");
        assert_eq!(SceneTreeOpTag::from_u8(tag.as_u8()), Some(*tag));
        assert!(!seen.contains(&tag.as_u8()), "tags are distinct");
        seen.push(tag.as_u8());
    }
    assert_eq!(SceneTreeOpTag::from_u8(0), None);
    assert_eq!(SceneTreeOpTag::from_u8(7), None);
    assert_eq!(SceneTreeOpTag::from_u8(255), None);
    Ok(())
}

#[test]
fn each_budget_dimension_minus_one_is_rejected() -> Result<(), TestFailure> {
    let target = scaled(2, 6, 1, &[])?;
    let empty = SceneTreeState::empty(SceneTreeVersion::EMPTY);
    let delta = SceneTreeDelta::between(&empty, &target)?;
    let body = delta.encode_body()?.len();
    let trees = delta.tree_count();
    let instances = delta.instance_count();
    assert!(trees > 0 && instances > 0 && body > 0);

    let frame_len = body + CHUNK_FRAME_OVERHEAD;
    let fits_one_frame = SceneTreeBudget::new(frame_len, trees, instances, 1);
    let frames = delta.encode_frames(&fits_one_frame, usize::MAX)?;
    assert_eq!(frames.len(), 1, "the exact frame budget fits one chunk");
    assert_eq!(frames.first().map(|frame| frame.len()), Some(frame_len));
    delta.validate(&fits_one_frame)?;

    let tight_bytes = SceneTreeBudget::new(body - 1, trees, instances, 4);
    assert_eq!(
        delta.validate(&tight_bytes),
        Err(SceneTreeError::BudgetExceeded {
            kind: SceneTreeBudgetKind::MessageBytes,
            limit: body - 1,
            requested: body,
        })
    );
    assert!(delta.encode_frames(&tight_bytes, usize::MAX).is_err());

    let tight_trees = SceneTreeBudget::new(frame_len, trees - 1, instances, 4);
    assert_eq!(
        delta.encode_frames(&tight_trees, usize::MAX),
        Err(SceneTreeError::BudgetExceeded {
            kind: SceneTreeBudgetKind::Trees,
            limit: trees - 1,
            requested: trees,
        })
    );
    let tight_instances = SceneTreeBudget::new(frame_len, trees, instances - 1, 4);
    assert_eq!(
        delta.encode_frames(&tight_instances, usize::MAX),
        Err(SceneTreeError::BudgetExceeded {
            kind: SceneTreeBudgetKind::Instances,
            limit: instances - 1,
            requested: instances,
        })
    );

    let capacity = body / 2 + 1;
    let two_chunks = SceneTreeBudget::new(frame_len, trees, instances, 2);
    assert_eq!(
        delta.encode_frames(&two_chunks, capacity)?.len(),
        2,
        "two chunks"
    );
    let tight_chunks = SceneTreeBudget::new(frame_len, trees, instances, 1);
    assert_eq!(
        delta.encode_frames(&tight_chunks, capacity),
        Err(SceneTreeError::BudgetExceeded {
            kind: SceneTreeBudgetKind::Chunks,
            limit: 1,
            requested: 2,
        })
    );
    assert_eq!(SceneTreeBudgetKind::Chunks.as_str(), "chunks");
    Ok(())
}

#[test]
fn unusable_budgets_fail_closed() -> Result<(), TestFailure> {
    let target = small_scale()?;
    let empty = SceneTreeState::empty(SceneTreeVersion::EMPTY);
    let delta = SceneTreeDelta::between(&empty, &target)?;
    for (budget, kind) in [
        (
            SceneTreeBudget::new(0, 8, 8, 8),
            SceneTreeBudgetKind::MessageBytes,
        ),
        (
            SceneTreeBudget::new(4096, 0, 8, 8),
            SceneTreeBudgetKind::Trees,
        ),
        (
            SceneTreeBudget::new(4096, 8, 0, 8),
            SceneTreeBudgetKind::Instances,
        ),
        (
            SceneTreeBudget::new(4096, 8, 8, 0),
            SceneTreeBudgetKind::Chunks,
        ),
    ] {
        assert_eq!(
            budget.validate(),
            Err(SceneTreeError::EmptyBudget(kind)),
            "{kind:?} zero"
        );
        assert!(delta.encode_frames(&budget, usize::MAX).is_err());
    }
    let tiny = SceneTreeBudget::new(CHUNK_FRAME_OVERHEAD, 8, 8, 8);
    assert_eq!(
        tiny.validate(),
        Err(SceneTreeError::MessageTooSmall {
            limit: CHUNK_FRAME_OVERHEAD,
            minimum: CHUNK_FRAME_OVERHEAD + 1,
        })
    );
    for kind in [
        SceneTreeBudgetKind::MessageBytes,
        SceneTreeBudgetKind::Trees,
        SceneTreeBudgetKind::Instances,
        SceneTreeBudgetKind::Chunks,
    ] {
        let expected = match kind {
            SceneTreeBudgetKind::MessageBytes => "message_bytes",
            SceneTreeBudgetKind::Trees => "trees",
            SceneTreeBudgetKind::Instances => "instances",
            SceneTreeBudgetKind::Chunks => "chunks",
        };
        assert_eq!(kind.as_str(), expected);
    }
    Ok(())
}

#[test]
fn generation_gate_reports_every_outcome() -> Result<(), TestFailure> {
    let empty = SceneTreeState::empty(SceneTreeVersion::EMPTY);
    let target = small_scale()?;
    let full = SceneTreeDelta::between(&empty, &target)?;
    assert_eq!(
        SceneTreeState::empty(SceneTreeVersion::EMPTY).gate(&full),
        SceneTreeGate::Apply
    );
    assert_eq!(
        SceneTreeState::empty(SceneTreeVersion(1)).gate(&full),
        SceneTreeGate::AlreadyCurrent
    );
    assert_eq!(
        SceneTreeState::empty(SceneTreeVersion(2)).gate(&full),
        SceneTreeGate::Stale
    );

    let mut sections = SceneTreeDeltaSections::default();
    sections.tree_additions.push(tree_key(7, 7));
    let incremental = SceneTreeDelta::new(SceneTreeVersion(5), SceneTreeVersion(6), sections)?;
    assert_eq!(
        SceneTreeState::empty(SceneTreeVersion(5)).gate(&incremental),
        SceneTreeGate::Apply
    );
    assert_eq!(
        SceneTreeState::empty(SceneTreeVersion(4)).gate(&incremental),
        SceneTreeGate::RequiresFullResync(SceneTreeResyncCause::BehindBase)
    );
    assert_eq!(
        SceneTreeState::empty(SceneTreeVersion(3)).gate(&incremental),
        SceneTreeGate::RequiresFullResync(SceneTreeResyncCause::BehindBase)
    );
    assert_eq!(
        SceneTreeState::empty(SceneTreeVersion(6)).gate(&incremental),
        SceneTreeGate::AlreadyCurrent
    );
    assert_eq!(
        SceneTreeState::empty(SceneTreeVersion(7)).gate(&incremental),
        SceneTreeGate::Stale
    );

    let mut cross = SceneTreeDeltaSections::default();
    cross.tree_additions.push(tree_key(8, 8));
    let spanning = SceneTreeDelta::new(SceneTreeVersion(4), SceneTreeVersion(8), cross)?;
    assert_eq!(
        SceneTreeState::empty(SceneTreeVersion(5)).gate(&spanning),
        SceneTreeGate::RequiresFullResync(SceneTreeResyncCause::CrossGeneration)
    );
    assert_eq!(
        SceneTreeState::empty(SceneTreeVersion(3)).gate(&spanning),
        SceneTreeGate::RequiresFullResync(SceneTreeResyncCause::BehindBase)
    );
    assert_eq!(
        SceneTreeState::empty(SceneTreeVersion(8)).gate(&spanning),
        SceneTreeGate::AlreadyCurrent
    );

    let mut receiver = SceneTreeState::empty(SceneTreeVersion(4));
    assert_eq!(
        receiver.apply(&spanning)?,
        SceneTreeApplyOutcome::Applied {
            from: SceneTreeVersion(4),
            to: SceneTreeVersion(8),
            changed: 1,
        },
        "a delta that starts at the current version applies"
    );
    assert_eq!(receiver.version(), SceneTreeVersion(8));

    let mut behind = SceneTreeState::empty(SceneTreeVersion(3));
    assert_eq!(
        behind.apply(&spanning)?,
        SceneTreeApplyOutcome::ResyncRequired {
            current: SceneTreeVersion(3),
            base: SceneTreeVersion(4),
            target: SceneTreeVersion(8),
            cause: SceneTreeResyncCause::BehindBase,
        },
        "a receiver behind the base must resync"
    );
    assert_eq!(behind.version(), SceneTreeVersion(3), "version untouched");
    Ok(())
}

#[test]
fn empty_transition_and_stale_transition_are_distinct() -> Result<(), TestFailure> {
    let delta = SceneTreeDelta::new(
        SceneTreeVersion(1),
        SceneTreeVersion(2),
        SceneTreeDeltaSections::default(),
    )?;
    assert!(delta.is_empty(), "no op at all");
    assert_eq!(delta.op_count(), 0);
    let mut receiver = SceneTreeState::empty(SceneTreeVersion(1));
    assert_eq!(
        receiver.apply(&delta)?,
        SceneTreeApplyOutcome::Applied {
            from: SceneTreeVersion(1),
            to: SceneTreeVersion(2),
            changed: 0,
        }
    );
    assert_eq!(receiver.version(), SceneTreeVersion(2));

    let mut ahead = SceneTreeState::empty(SceneTreeVersion(3));
    assert_eq!(
        ahead.apply(&delta)?,
        SceneTreeApplyOutcome::Stale {
            current: SceneTreeVersion(3),
            target: SceneTreeVersion(2),
        }
    );
    assert_eq!(ahead.version(), SceneTreeVersion(3));

    assert_eq!(
        SceneTreeDelta::new(
            SceneTreeVersion(2),
            SceneTreeVersion(2),
            SceneTreeDeltaSections::default()
        ),
        Err(SceneTreeError::InvalidVersionSpan {
            base: SceneTreeVersion(2),
            target: SceneTreeVersion(2),
        })
    );
    assert_eq!(
        SceneTreeDelta::between(&receiver, &receiver),
        Err(SceneTreeError::InvalidVersionSpan {
            base: SceneTreeVersion(2),
            target: SceneTreeVersion(2),
        })
    );
    Ok(())
}

#[test]
fn canonicality_is_enforced_on_decode() -> Result<(), TestFailure> {
    let budget = SceneTreeBudget::DEFAULT;
    let strict = tree_key(1, 1);
    let loose = tree_key(2, 2);

    let mut duplicated = Vec::new();
    for _ in 0..2 {
        duplicated.push(SceneTreeOpTag::TreeAdd.as_u8());
        put_tree_key(&mut duplicated, strict);
    }
    let body = raw_body([2, 0, 0, 0, 0, 0], &duplicated);
    assert_eq!(
        SceneTreeDelta::decode_body_v1(
            &body,
            SceneTreeVersion::EMPTY,
            SceneTreeVersion(1),
            &budget
        ),
        Err(SceneTreeError::DuplicateKey(SceneTreeListKey::Tree(strict)))
    );

    let mut descending = Vec::new();
    descending.push(SceneTreeOpTag::TreeAdd.as_u8());
    put_tree_key(&mut descending, loose);
    descending.push(SceneTreeOpTag::TreeAdd.as_u8());
    put_tree_key(&mut descending, strict);
    let body = raw_body([2, 0, 0, 0, 0, 0], &descending);
    assert_eq!(
        SceneTreeDelta::decode_body_v1(
            &body,
            SceneTreeVersion::EMPTY,
            SceneTreeVersion(1),
            &budget
        ),
        Err(SceneTreeError::NotCanonical(SceneTreeListKey::Tree(strict)))
    );

    let mut records = Vec::new();
    records.push(SceneTreeOpTag::TreeAdd.as_u8());
    put_tree_key(&mut records, strict);
    records.push(SceneTreeOpTag::TreeRemove.as_u8());
    put_tree_key(&mut records, strict);
    let body = raw_body([1, 1, 0, 0, 0, 0], &records);
    assert_eq!(
        SceneTreeDelta::decode_body_v1(
            &body,
            SceneTreeVersion::EMPTY,
            SceneTreeVersion(1),
            &budget
        ),
        Err(SceneTreeError::ConflictingKey(SceneTreeListKey::Tree(
            strict
        )))
    );

    let mut wrong_tag = Vec::new();
    wrong_tag.push(SceneTreeOpTag::InstanceAdd.as_u8());
    put_tree_key(&mut wrong_tag, strict);
    let body = raw_body([0, 0, 0, 0, 0, 1], &wrong_tag);
    assert_eq!(
        SceneTreeDelta::decode_body_v1(
            &body,
            SceneTreeVersion::EMPTY,
            SceneTreeVersion(1),
            &budget
        ),
        Err(SceneTreeError::InvalidOpTag {
            section: "variant_updates",
            tag: SceneTreeOpTag::InstanceAdd.as_u8(),
        })
    );

    let trailing = raw_body([0, 0, 0, 0, 0, 0], &[0]);
    assert_eq!(
        SceneTreeDelta::decode_body_v1(
            &trailing,
            SceneTreeVersion::EMPTY,
            SceneTreeVersion(1),
            &budget
        ),
        Err(SceneTreeError::InvalidLength)
    );
    let truncated = raw_body([0, 0, 1, 0, 0, 0], &[]);
    assert_eq!(
        SceneTreeDelta::decode_body_v1(
            &truncated,
            SceneTreeVersion::EMPTY,
            SceneTreeVersion(1),
            &budget
        ),
        Err(SceneTreeError::UnexpectedEof)
    );
    Ok(())
}

#[test]
fn persistence_contracts_are_enforced() -> Result<(), TestFailure> {
    assert_eq!(
        InstanceVariantState::new(None, MAX_INSTANCE_TIER + 1),
        Err(SceneTreeError::Scene(SceneSegmentError::InvalidTier(
            MAX_INSTANCE_TIER + 1
        )))
    );
    let deletion =
        OverrideDelta::single(FieldId(3), OverrideValue::Delete).map_err(|_| TestFailure::Delta)?;
    assert_eq!(
        InstanceState::new(
            LocalInstanceId(1),
            deletion.clone(),
            InstanceVariantState::none()
        ),
        Err(SceneTreeError::Scene(SceneSegmentError::DeleteOverride))
    );
    assert_eq!(
        ComponentUpdate::new(tree_key(1, 1), LocalInstanceId(1), deletion.clone()),
        Err(SceneTreeError::Scene(SceneSegmentError::DeleteOverride))
    );
    assert_eq!(
        InstanceAddition::new(
            tree_key(1, 1),
            LocalInstanceId(1),
            deletion.clone(),
            InstanceVariantState::none()
        ),
        Err(SceneTreeError::Scene(SceneSegmentError::DeleteOverride))
    );
    let switched = VariantUpdate::new(
        tree_key(1, 1),
        LocalInstanceId(2),
        InstanceVariantState::new(Some(PersistentId(3)), MAX_INSTANCE_TIER)
            .map_err(TestFailure::Scene)?,
    )?;
    assert_eq!(switched.tree(), tree_key(1, 1));
    assert_eq!(switched.local(), LocalInstanceId(2));
    assert_eq!(switched.variant().tier(), MAX_INSTANCE_TIER);
    assert_eq!(switched.variant().persistent(), Some(PersistentId(3)));
    let converted = instance(1, pair(1, 2, 3, 4)?, variant(Some(9), 3)?)?.to_variant()?;
    assert_eq!(converted.tier(), 3);
    assert_eq!(converted.persistent(), Some(PersistentId(9)));
    assert_eq!(converted.overrides().len(), 2);
    Ok(())
}

#[test]
fn wire_and_session_carry_scene_tree_frames() -> Result<(), TestFailure> {
    let budget = SceneTreeBudget::DEFAULT;
    let target = medium_scale()?;
    let empty = SceneTreeState::empty(SceneTreeVersion::EMPTY);
    let delta = SceneTreeDelta::between(&empty, &target)?;
    let frames = delta.encode_frames(&budget, 128)?;
    let chunks = decode_chunks(&frames, &budget)?;
    let first = chunks.first().cloned().ok_or(TestFailure::Short)?;
    for frame in [
        SceneTreeFrame::DeltaChunk(first),
        SceneTreeFrame::ResyncRequest(SceneTreeResyncRequest::new(SceneTreeVersion(4))),
    ] {
        let packet = TransportPacket::Data {
            session: SessionId(0xabc),
            sequence: 1,
            message: WorldMessage::SceneTree(frame),
        };
        let bytes = encode_packet(&packet)?;
        assert_eq!(decode_packet(&bytes)?, packet);
    }
    let resync = SceneTreeFrame::ResyncRequest(SceneTreeResyncRequest::new(SceneTreeVersion(9)));
    let bytes = encode_frame(&resync, &budget)?;
    assert_eq!(bytes.len(), delta_common::RESYNC_REQUEST_BYTES);
    assert_eq!(decode_frame(&bytes, &budget)?, resync);

    let mut foreign = bytes.clone();
    foreign[..4].copy_from_slice(b"PWR1");
    assert!(matches!(
        decode_frame(&foreign, &budget),
        Err(SceneTreeError::InvalidMagic(_))
    ));
    Ok(())
}

#[test]
fn session_gates_scene_tree_publishers_and_allows_resync_requests() -> Result<(), TestFailure> {
    let budget = SceneTreeBudget::DEFAULT;
    let target = small_scale()?;
    let empty = SceneTreeState::empty(SceneTreeVersion::EMPTY);
    let delta = SceneTreeDelta::between(&empty, &target)?;
    let chunk = decode_chunks(&delta.encode_frames(&budget, usize::MAX)?, &budget)?
        .into_iter()
        .next()
        .ok_or(TestFailure::Short)?;
    let resync = SceneTreeFrame::ResyncRequest(SceneTreeResyncRequest::new(SceneTreeVersion(1)));

    let mut authority = session(7)?;
    assert_eq!(
        authority.send(WorldMessage::SceneTree(SceneTreeFrame::DeltaChunk(
            chunk.clone()
        )))?,
        1
    );
    assert_eq!(
        authority.send(WorldMessage::SceneTree(resync.clone()))?,
        2,
        "the outbound queue depth is reported"
    );

    let mut client = session(9)?;
    assert_eq!(
        client.send(WorldMessage::SceneTree(SceneTreeFrame::DeltaChunk(chunk))),
        Err(SessionError::Permission(PermissionError::NotAuthority {
            expected: ActorId(7),
            actual: ActorId(9),
        }))
    );
    assert_eq!(client.send(WorldMessage::SceneTree(resync))?, 1);

    let mut read_only = Session::new(SessionConfig {
        session: SessionId(2),
        actor: ActorId(7),
        token: AuthToken(1),
        authority: AuthorityPolicy::new(ActorId(7), ReplicationPolicy::ReadOnly),
        outbound_capacity: 2,
        inbound_capacity: 2,
        max_attempts: 1,
        retry_after_ticks: 0,
    })?;
    read_only.authenticate(AuthToken(1))?;
    assert_eq!(
        read_only.send(WorldMessage::SceneTree(SceneTreeFrame::DeltaChunk(
            decode_chunks(&delta.encode_frames(&budget, usize::MAX)?, &budget)?
                .into_iter()
                .next()
                .ok_or(TestFailure::Short)?,
        ))),
        Err(SessionError::Permission(PermissionError::ReadOnly))
    );
    Ok(())
}

fn session(actor: u128) -> Result<Session, TestFailure> {
    let mut session = Session::new(SessionConfig {
        session: SessionId(1),
        actor: ActorId(actor),
        token: AuthToken(0xfeed),
        authority: AuthorityPolicy::new(ActorId(7), ReplicationPolicy::AuthorityOnly),
        outbound_capacity: 4,
        inbound_capacity: 4,
        max_attempts: 2,
        retry_after_ticks: 1,
    })?;
    session.authenticate(AuthToken(0xfeed))?;
    Ok(session)
}

#[test]
fn checksum_mismatch_and_length_mismatch_are_distinct() -> Result<(), TestFailure> {
    let budget = SceneTreeBudget::DEFAULT;
    let target = small_scale()?;
    let empty = SceneTreeState::empty(SceneTreeVersion::EMPTY);
    let delta = SceneTreeDelta::between(&empty, &target)?;
    let body = delta.encode_body()?;
    let frames = delta.encode_frames(&budget, usize::MAX)?;
    let first = decode_chunks(&frames, &budget)?
        .into_iter()
        .next()
        .ok_or(TestFailure::Short)?;
    assert_eq!(first.total(), 1, "the payload fits in one chunk");
    assert_eq!(first.body_checksum(), checksum32(&body));

    // The declared body checksum is what the reassembled body must hash to.
    let mismatched = SceneTreeDeltaChunk::new(
        first.base(),
        first.target(),
        1,
        1,
        body.len(),
        first.body_checksum() ^ 1,
        body.clone(),
    )?;
    let mut single = SceneTreeChunkAssembler::new(budget);
    assert_eq!(
        single.push(mismatched),
        Err(SceneTreeError::BodyChecksumMismatch {
            expected: first.body_checksum() ^ 1,
            actual: checksum32(&body),
        })
    );

    // A body that is one byte short of its declared length is a length failure,
    // which is reported before the checksum is even considered.
    let short = SceneTreeDeltaChunk::new(
        first.base(),
        first.target(),
        1,
        1,
        body.len() + 1,
        checksum32(&body),
        body.clone(),
    )?;
    let mut single = SceneTreeChunkAssembler::new(budget);
    assert_eq!(
        single.push(short),
        Err(SceneTreeError::BodyLengthMismatch {
            expected: body.len() + 1,
            actual: body.len(),
        })
    );

    // A body with trailing bytes is rejected by the body codec itself.
    let mut extended = body.clone();
    extended.push(0);
    let trailing = SceneTreeDeltaChunk::new(
        first.base(),
        first.target(),
        1,
        1,
        extended.len(),
        checksum32(&extended),
        extended,
    )?;
    let mut single = SceneTreeChunkAssembler::new(budget);
    assert_eq!(
        single.push(trailing),
        Err(SceneTreeError::Compression(
            DeltaCodecError::TrailingBytes {
                offset: body.len(),
                remaining: 1,
            }
        )),
        "trailing body bytes are rejected"
    );
    Ok(())
}

#[test]
fn chunk_index_bounds_are_validated() -> Result<(), TestFailure> {
    assert_eq!(
        SceneTreeDeltaChunk::new(
            SceneTreeVersion(1),
            SceneTreeVersion(2),
            0,
            1,
            0,
            0,
            Vec::new()
        ),
        Err(SceneTreeError::InvalidChunkIndex { index: 0, total: 1 })
    );
    assert_eq!(
        SceneTreeDeltaChunk::new(
            SceneTreeVersion(1),
            SceneTreeVersion(2),
            3,
            2,
            0,
            0,
            Vec::new()
        ),
        Err(SceneTreeError::InvalidChunkIndex { index: 3, total: 2 })
    );
    assert_eq!(
        SceneTreeDeltaChunk::new(
            SceneTreeVersion(1),
            SceneTreeVersion(2),
            1,
            0,
            0,
            0,
            Vec::new()
        ),
        Err(SceneTreeError::InvalidChunkCount(0))
    );
    assert_eq!(
        SceneTreeDeltaChunk::new(
            SceneTreeVersion(1),
            SceneTreeVersion(2),
            1,
            MAX_SCENE_TREE_CHUNKS + 1,
            0,
            0,
            Vec::new()
        ),
        Err(SceneTreeError::InvalidChunkCount(MAX_SCENE_TREE_CHUNKS + 1))
    );
    assert_eq!(
        SceneTreeDeltaChunk::new(
            SceneTreeVersion(2),
            SceneTreeVersion(2),
            1,
            1,
            0,
            0,
            Vec::new()
        ),
        Err(SceneTreeError::InvalidVersionSpan {
            base: SceneTreeVersion(2),
            target: SceneTreeVersion(2),
        })
    );
    Ok(())
}

#[test]
fn seeded_byte_mutations_never_decode_to_a_delta() -> Result<(), TestFailure> {
    let budget = SceneTreeBudget::DEFAULT;
    let target = medium_scale()?;
    let empty = SceneTreeState::empty(SceneTreeVersion::EMPTY);
    let delta = SceneTreeDelta::between(&empty, &target)?;
    let frames = delta.encode_frames(&budget, usize::MAX)?;
    let frame = frames.first().cloned().ok_or(TestFailure::Short)?;
    let mut rng = Rng(0x1234_5678_9abc_def0);
    for round in 0..512 {
        let mut corrupt = frame.clone();
        let position = (rng.next() % frame.len() as u64) as usize;
        let mutation = (rng.next() % 255) as u8 + 1;
        let original = corrupt.get(position).copied().ok_or(TestFailure::Short)?;
        corrupt[position] = original ^ mutation;
        assert!(
            decode_frame(&corrupt, &budget).is_err(),
            "round {round} at byte {position}"
        );
    }
    Ok(())
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}
