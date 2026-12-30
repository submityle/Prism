//! Executable evidence for residency delta replication.
//!
//! The cases are grouped by the property they defend: canonical round trip at
//! three scales, replay idempotence, the version gate, chunked reassembly,
//! fail-closed budgets, and malformed input. Malformed input is generated from
//! a seeded xorshift PRNG so the corpus is reproducible without a new
//! dependency.

use alloc::vec;
use alloc::vec::Vec;

use super::*;

use crate::{
    decode_packet, encode_packet, ActorId, AuthToken, AuthorityPolicy, PermissionError,
    ReplicationPolicy, Session, SessionConfig, SessionConfigError, SessionError, SessionId,
    TransportPacket, WorldMessage,
};
use prism_world_persist::{LocalInstanceId, TemplateId};

/// Failure surfaced by a test helper.
enum TestFailure {
    /// The residency codec rejected the input.
    Residency(ResidencyError),
    /// The transport codec rejected the input.
    Wire(crate::WireCodecError),
    /// The session seam rejected the message.
    Session(SessionError),
    /// The session configuration was rejected.
    Config(SessionConfigError),
}

impl From<ResidencyError> for TestFailure {
    fn from(error: ResidencyError) -> Self {
        Self::Residency(error)
    }
}

impl From<crate::WireCodecError> for TestFailure {
    fn from(error: crate::WireCodecError) -> Self {
        Self::Wire(error)
    }
}

impl From<SessionError> for TestFailure {
    fn from(error: SessionError) -> Self {
        Self::Session(error)
    }
}

impl core::fmt::Debug for TestFailure {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Residency(error) => formatter.debug_tuple("Residency").field(error).finish(),
            Self::Wire(error) => formatter.debug_tuple("Wire").field(error).finish(),
            Self::Session(error) => formatter.debug_tuple("Session").field(error).finish(),
            Self::Config(error) => formatter.debug_tuple("Config").field(error).finish(),
        }
    }
}

impl From<SessionConfigError> for TestFailure {
    fn from(error: SessionConfigError) -> Self {
        Self::Config(error)
    }
}

/// Deterministic xorshift64* generator used to build the mutation corpus.
struct Rng(u64);

impl Rng {
    const SEED: u64 = 0x5eed_0bad_c0de_1234;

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

fn sector(level: u8, x: i64, y: i64, z: i64) -> SectorId {
    SectorId::new(level, x, y, z)
}

fn tree(template: u128, id: u64) -> SceneTreeKey {
    SceneTreeKey::new(TemplateId(template), id)
}

fn variant(tier: u8) -> Result<InstanceVariant, ResidencyError> {
    InstanceVariant::new(None, tier, OverrideDelta::empty()).map_err(ResidencyError::Scene)
}

fn persistent_variant(id: u128, tier: u8) -> Result<InstanceVariant, ResidencyError> {
    InstanceVariant::new(Some(PersistentId(id)), tier, OverrideDelta::empty())
        .map_err(ResidencyError::Scene)
}

fn binding(entity: u64, local: u64) -> EntityBinding {
    EntityBinding::new(entity, LocalInstanceId(local))
}

/// Builds the small scale: two sectors, one tree, one binding, one variant.
fn small_scale() -> Result<(ResidencyState, ResidencyDelta), ResidencyError> {
    let from = ResidencyState::empty(ResidencyVersion(0));
    let to = ResidencyState::new(
        ResidencyVersion(1),
        vec![sector(0, 0, 0, 0), sector(0, 1, 0, 0)],
        vec![ResidentTree::new(
            tree(7, 1),
            Some(variant(1)?),
            vec![binding(0x1_0000_0001, 11)],
        )?],
    )?;
    let delta = ResidencyDelta::between(&from, &to)?;
    Ok((to, delta))
}

/// Builds the medium scale: 64 sectors, 32 trees with four bindings each, and
/// a variant on every third tree.
fn medium_scale() -> Result<(ResidencyState, ResidencyDelta), ResidencyError> {
    let from = ResidencyState::empty(ResidencyVersion(0));
    let sectors = (0..64_i64)
        .map(|axis| sector(0, axis, 0, 0))
        .collect::<Vec<_>>();
    let mut trees = Vec::new();
    for id in 0..32_u64 {
        let bindings = (0..4_u64)
            .map(|slot| binding(0x1_0000_0000 + id * 4 + slot, id * 4 + slot))
            .collect::<Vec<_>>();
        let variant = if id % 3 == 0 {
            Some(persistent_variant(u128::from(id) + 1, (id % 4) as u8)?)
        } else {
            None
        };
        trees.push(ResidentTree::new(tree(9, id), variant, bindings)?);
    }
    let to = ResidencyState::new(ResidencyVersion(2), sectors, trees)?;
    let delta = ResidencyDelta::between(&from, &to)?;
    Ok((to, delta))
}

/// Builds the boundary scale: the default budget's sector and tree limits with
/// no binding or variant payload.
fn boundary_scale() -> Result<(ResidencyState, ResidencyDelta), ResidencyError> {
    let budget = ResidencyBudget::DEFAULT;
    let from = ResidencyState::empty(ResidencyVersion(0));
    let sectors = (0..budget.max_sectors() as i64)
        .map(|axis| sector(1, axis, -axis, axis))
        .collect::<Vec<_>>();
    let trees = (0..budget.max_trees() as u64)
        .map(|id| ResidentTree::new(tree(3, id), None, Vec::new()))
        .collect::<Result<Vec<_>, ResidencyError>>()?;
    let to = ResidencyState::new(ResidencyVersion(3), sectors, trees)?;
    let delta = ResidencyDelta::between(&from, &to)?;
    Ok((to, delta))
}

fn assert_same_delta(actual: &ResidencyDelta, expected: &ResidencyDelta) {
    assert_eq!(actual.base(), expected.base(), "base version differs");
    assert_eq!(actual.target(), expected.target(), "target version differs");
    assert_eq!(
        actual.sector_additions(),
        expected.sector_additions(),
        "sector additions differ"
    );
    assert_eq!(
        actual.sector_removals(),
        expected.sector_removals(),
        "sector removals differ"
    );
    assert_eq!(
        actual.tree_registrations(),
        expected.tree_registrations(),
        "tree registrations differ"
    );
    assert_eq!(
        actual.tree_removals(),
        expected.tree_removals(),
        "tree removals differ"
    );
    assert_eq!(
        actual.tree_rebindings(),
        expected.tree_rebindings(),
        "tree rebindings differ"
    );
    assert_eq!(
        actual.variant_updates(),
        expected.variant_updates(),
        "variant updates differ"
    );
    assert_eq!(actual.sector_count(), expected.sector_count());
    assert_eq!(actual.tree_count(), expected.tree_count());
    assert_eq!(actual.binding_count(), expected.binding_count());
    assert_eq!(actual.variant_count(), expected.variant_count());
    assert_eq!(actual.op_count(), expected.op_count());
    assert_eq!(actual, expected, "whole delta differs");
}

/// Builds a delta from a version pair and explicit sections.
fn delta(
    base: u64,
    target: u64,
    sections: ResidencyDeltaSections,
) -> Result<ResidencyDelta, ResidencyError> {
    ResidencyDelta::new(ResidencyVersion(base), ResidencyVersion(target), sections)
}

fn assert_same_state(actual: &ResidencyState, expected: &ResidencyState) {
    assert_eq!(actual.version(), expected.version(), "version differs");
    assert_eq!(
        actual.sectors().collect::<Vec<_>>(),
        expected.sectors().collect::<Vec<_>>(),
        "sector set differs"
    );
    assert_eq!(
        actual.trees().collect::<Vec<_>>(),
        expected.trees().collect::<Vec<_>>(),
        "tree set differs"
    );
    assert_eq!(actual.sector_count(), expected.sector_count());
    assert_eq!(actual.tree_count(), expected.tree_count());
    assert_eq!(actual.binding_count(), expected.binding_count());
}

/// Decodes every frame of a chunked message into its chunk value.
fn decode_chunks(
    frames: &[Vec<u8>],
    budget: &ResidencyBudget,
) -> Result<Vec<ResidencyDeltaChunk>, TestFailure> {
    let mut chunks = Vec::new();
    for bytes in frames {
        match decode_frame(bytes, budget)? {
            ResidencyFrame::DeltaChunk(chunk) => chunks.push(chunk),
            ResidencyFrame::ResyncRequest(_) => {
                return Err(TestFailure::Residency(ResidencyError::InvalidLength));
            }
        }
    }
    Ok(chunks)
}

/// Feeds every chunk in order and returns the delta once the message completes.
fn reassemble(
    chunks: Vec<ResidencyDeltaChunk>,
    budget: &ResidencyBudget,
) -> Result<ResidencyDelta, TestFailure> {
    let mut assembler = ResidencyChunkAssembler::new(*budget);
    let mut complete = None;
    for chunk in chunks {
        if let ResidencyAssembly::Complete(delta) = assembler.push(chunk)? {
            complete = Some(delta);
        }
    }
    complete.ok_or(TestFailure::Residency(ResidencyError::UnexpectedEof))
}

/// Encodes a delta, decodes its chunks, and reassembles it.
fn round_trip(
    delta: &ResidencyDelta,
    budget: &ResidencyBudget,
    max_chunk_body: usize,
) -> Result<ResidencyDelta, TestFailure> {
    let frames = delta.encode_frames(budget, max_chunk_body)?;
    let chunks = decode_chunks(frames.as_slice(), budget)?;
    reassemble(chunks, budget)
}

// ---------------------------------------------------------------------------
// 1. Round trip at three scales.
// ---------------------------------------------------------------------------

#[test]
fn small_residency_delta_round_trips_field_by_field() -> Result<(), TestFailure> {
    let (state, delta) = small_scale()?;
    let budget = ResidencyBudget::DEFAULT;
    let decoded = round_trip(&delta, &budget, usize::MAX)?;
    assert_same_delta(&decoded, &delta);
    assert_eq!(delta.sector_additions().len(), 2);
    assert_eq!(delta.tree_registrations().len(), 1);
    assert_eq!(delta.binding_count(), 1);
    assert_eq!(delta.variant_count(), 1);
    assert!(delta.is_full_snapshot());

    let mut receiver = ResidencyState::empty(ResidencyVersion(0));
    let outcome = receiver.apply(&decoded)?;
    assert_eq!(
        outcome,
        ResidencyApplyOutcome::Applied {
            from: ResidencyVersion(0),
            to: ResidencyVersion(1),
            changed: delta.op_count(),
        }
    );
    assert_same_state(&receiver, &state);
    Ok(())
}

#[test]
fn medium_residency_delta_round_trips_field_by_field() -> Result<(), TestFailure> {
    let (state, delta) = medium_scale()?;
    let budget = ResidencyBudget::DEFAULT;
    let decoded = round_trip(&delta, &budget, usize::MAX)?;
    assert_same_delta(&decoded, &delta);
    assert_eq!(delta.sector_additions().len(), 64);
    assert_eq!(delta.tree_registrations().len(), 32);
    assert_eq!(delta.binding_count(), 128);
    assert_eq!(delta.variant_count(), 11);

    let mut receiver = ResidencyState::empty(ResidencyVersion(0));
    receiver.apply(&decoded)?;
    assert_same_state(&receiver, &state);
    Ok(())
}

#[test]
fn boundary_residency_delta_round_trips_at_the_budget_limit() -> Result<(), TestFailure> {
    let (state, delta) = boundary_scale()?;
    let budget = ResidencyBudget::DEFAULT;
    assert_eq!(delta.sector_additions().len(), budget.max_sectors());
    assert_eq!(delta.tree_registrations().len(), budget.max_trees());
    assert_eq!(delta.binding_count(), 0);

    let body = delta.encode_body()?;
    assert!(
        body.len() <= budget.max_message_bytes(),
        "boundary body {} exceeds {}",
        body.len(),
        budget.max_message_bytes()
    );
    let decoded = round_trip(&delta, &budget, usize::MAX)?;
    assert_same_delta(&decoded, &delta);

    let mut receiver = ResidencyState::empty(ResidencyVersion(0));
    receiver.apply(&decoded)?;
    assert_same_state(&receiver, &state);
    assert_eq!(receiver.sector_count(), budget.max_sectors());
    assert_eq!(receiver.tree_count(), budget.max_trees());
    Ok(())
}

// ---------------------------------------------------------------------------
// 2. Canonical order and duplicate rejection.
// ---------------------------------------------------------------------------

#[test]
fn duplicate_and_unordered_keys_are_rejected() -> Result<(), TestFailure> {
    let duplicate_sectors = delta(
        1,
        2,
        ResidencyDeltaSections {
            sector_additions: vec![sector(0, 1, 0, 0), sector(0, 1, 0, 0)],
            ..ResidencyDeltaSections::default()
        },
    );
    assert_eq!(
        duplicate_sectors,
        Err(ResidencyError::DuplicateKey(ResidencyKey::Sector(sector(
            0, 1, 0, 0
        ))))
    );

    let unordered_trees = delta(
        1,
        2,
        ResidencyDeltaSections {
            tree_registrations: vec![tree(4, 2), tree(4, 1)],
            ..ResidencyDeltaSections::default()
        },
    );
    assert_eq!(
        unordered_trees,
        Err(ResidencyError::NotCanonical(ResidencyKey::Tree(tree(4, 1))))
    );

    let conflicting = delta(
        1,
        2,
        ResidencyDeltaSections {
            sector_additions: vec![sector(0, 0, 0, 0)],
            sector_removals: vec![sector(0, 0, 0, 0)],
            ..ResidencyDeltaSections::default()
        },
    );
    assert_eq!(
        conflicting,
        Err(ResidencyError::ConflictingKey(ResidencyKey::Sector(
            sector(0, 0, 0, 0)
        )))
    );

    let backwards = delta(4, 4, ResidencyDeltaSections::default());
    assert_eq!(
        backwards,
        Err(ResidencyError::InvalidVersionSpan {
            base: ResidencyVersion(4),
            target: ResidencyVersion(4),
        })
    );

    let mut receiver = ResidencyState::empty(ResidencyVersion(1));
    receiver.apply(&delta(
        1,
        2,
        ResidencyDeltaSections {
            sector_additions: vec![sector(0, 4, 0, 0)],
            ..ResidencyDeltaSections::default()
        },
    )?)?;
    let repeated_add = delta(
        2,
        3,
        ResidencyDeltaSections {
            sector_additions: vec![sector(0, 4, 0, 0)],
            ..ResidencyDeltaSections::default()
        },
    )?;
    assert_eq!(
        receiver.apply(&repeated_add),
        Err(ResidencyError::AddResidentSector(sector(0, 4, 0, 0)))
    );
    assert_eq!(receiver.version(), ResidencyVersion(2));
    Ok(())
}

// ---------------------------------------------------------------------------
// 3. Idempotence.
// ---------------------------------------------------------------------------

#[test]
fn replaying_a_delta_is_an_empty_operation() -> Result<(), TestFailure> {
    let (state, delta) = medium_scale()?;
    let budget = ResidencyBudget::DEFAULT;
    let decoded = round_trip(&delta, &budget, 128)?;
    assert_same_delta(&decoded, &delta);

    let mut receiver = ResidencyState::empty(ResidencyVersion(0));
    let first = receiver.apply(&decoded)?;
    assert!(matches!(first, ResidencyApplyOutcome::Applied { .. }));
    let after_first = receiver.clone();
    assert_same_state(&receiver, &state);

    let second = receiver.apply(&decoded)?;
    assert_eq!(
        second,
        ResidencyApplyOutcome::AlreadyCurrent {
            version: ResidencyVersion(2),
        }
    );
    assert_eq!(receiver, after_first, "replay mutated the state");
    assert_same_state(&receiver, &state);

    // A third replay through the chunk path is likewise inert.
    let decoded_again = round_trip(&decoded, &budget, 128)?;
    assert_eq!(receiver.apply(&decoded_again)?, second);
    assert_eq!(receiver, after_first);
    Ok(())
}

#[test]
fn incremental_delta_over_a_live_state_converges_and_replays_inertly() -> Result<(), TestFailure> {
    let (base_state, _) = medium_scale()?;
    let mut receiver = ResidencyState::empty(ResidencyVersion(0));
    receiver.apply(&ResidencyDelta::between(
        &ResidencyState::empty(ResidencyVersion(0)),
        &base_state,
    )?)?;
    assert_same_state(&receiver, &base_state);

    // Second generation: drop two sectors, add one, rebind one tree, clear one
    // variant, register a new tree.
    let mut sectors = receiver.sectors().collect::<Vec<_>>();
    sectors.remove(0);
    sectors.remove(0);
    sectors.push(sector(5, 77, 77, 77));
    sectors.sort_unstable();
    let mut trees = receiver
        .trees()
        .map(|tree| {
            ResidentTree::new(
                tree.key(),
                tree.variant().cloned(),
                tree.bindings().to_vec(),
            )
        })
        .collect::<Result<Vec<_>, ResidencyError>>()?;
    if let Some(first) = trees.first_mut() {
        *first = ResidentTree::new(first.key(), first.variant().cloned(), vec![binding(9, 9)])?;
    }
    if let Some(second) = trees.get_mut(1) {
        *second = ResidentTree::new(second.key(), None, second.bindings().to_vec())?;
    }
    trees.push(ResidentTree::new(
        tree(9, 999),
        Some(variant(2)?),
        vec![binding(1, 1)],
    )?);
    let next = ResidencyState::new(ResidencyVersion(3), sectors, trees)?;
    let delta = ResidencyDelta::between(&receiver, &next)?;
    assert_eq!(delta.base(), ResidencyVersion(2));
    assert_eq!(delta.target(), ResidencyVersion(3));
    assert_eq!(delta.sector_removals().len(), 2);
    assert_eq!(delta.sector_additions().len(), 1);
    assert!(delta.tree_removals().is_empty());
    assert_eq!(delta.tree_registrations().len(), 1);
    assert_eq!(delta.tree_rebindings().len(), 2);
    assert_eq!(delta.variant_updates().len(), 1);

    let decoded = round_trip(&delta, &ResidencyBudget::DEFAULT, 96)?;
    assert_same_delta(&decoded, &delta);
    assert_eq!(
        receiver.apply(&decoded)?,
        ResidencyApplyOutcome::Applied {
            from: ResidencyVersion(2),
            to: ResidencyVersion(3),
            changed: delta.op_count(),
        }
    );
    assert_same_state(&receiver, &next);
    let snapshot = receiver.clone();
    assert_eq!(
        receiver.apply(&decoded)?,
        ResidencyApplyOutcome::AlreadyCurrent {
            version: ResidencyVersion(3),
        }
    );
    assert_eq!(receiver, snapshot);
    Ok(())
}

// ---------------------------------------------------------------------------
// 4. Version gate: behind, ahead, cross generation, and the full snapshot.
// ---------------------------------------------------------------------------

fn single_sector_delta(base: u64, target: u64) -> Result<ResidencyDelta, ResidencyError> {
    delta(
        base,
        target,
        ResidencyDeltaSections {
            sector_additions: vec![sector(0, 100, 0, 0)],
            ..ResidencyDeltaSections::default()
        },
    )
}

#[test]
fn version_gate_behind_base_requires_a_full_snapshot() -> Result<(), TestFailure> {
    let delta = single_sector_delta(5, 6)?;
    let mut receiver = ResidencyState::empty(ResidencyVersion(3));
    assert_eq!(
        receiver.gate(&delta),
        ResidencyGate::RequiresFullResync(ResyncCause::BehindBase)
    );
    let before = receiver.clone();
    assert_eq!(
        receiver.apply(&delta)?,
        ResidencyApplyOutcome::ResyncRequired {
            current: ResidencyVersion(3),
            base: ResidencyVersion(5),
            target: ResidencyVersion(6),
            cause: ResyncCause::BehindBase,
        }
    );
    assert_eq!(receiver, before, "resync request mutated the state");

    // The client asks for a snapshot and the server answers with base EMPTY.
    let budget = ResidencyBudget::DEFAULT;
    let request = ResidencyFrame::ResyncRequest(ResidencyResyncRequest::new(ResidencyVersion(3)));
    let request_bytes = encode_frame(&request, &budget)?;
    assert_eq!(decode_frame(&request_bytes, &budget)?, request);

    let snapshot = single_sector_delta(0, 6)?;
    assert!(snapshot.is_full_snapshot());
    assert_eq!(receiver.gate(&snapshot), ResidencyGate::Apply);
    assert_eq!(
        receiver.apply(&snapshot)?,
        ResidencyApplyOutcome::Applied {
            from: ResidencyVersion(3),
            to: ResidencyVersion(6),
            changed: 1,
        }
    );
    assert!(receiver.contains_sector(sector(0, 100, 0, 0)));
    assert_eq!(receiver.version(), ResidencyVersion(6));
    Ok(())
}

#[test]
fn version_gate_ahead_is_rejected_without_mutating() -> Result<(), TestFailure> {
    let delta = single_sector_delta(5, 6)?;
    let mut receiver = ResidencyState::empty(ResidencyVersion(10));
    assert_eq!(receiver.gate(&delta), ResidencyGate::Stale);
    let before = receiver.clone();
    assert_eq!(
        receiver.apply(&delta)?,
        ResidencyApplyOutcome::Stale {
            current: ResidencyVersion(10),
            target: ResidencyVersion(6),
        }
    );
    assert_eq!(receiver, before);

    // A stale full snapshot is rejected as well.
    let snapshot = single_sector_delta(0, 6)?;
    assert_eq!(receiver.gate(&snapshot), ResidencyGate::Stale);
    assert!(matches!(
        receiver.apply(&snapshot)?,
        ResidencyApplyOutcome::Stale { .. }
    ));
    assert_eq!(receiver, before);
    Ok(())
}

#[test]
fn version_gate_cross_generation_requires_a_full_snapshot() -> Result<(), TestFailure> {
    let delta = single_sector_delta(5, 9)?;
    let mut receiver = ResidencyState::empty(ResidencyVersion(7));
    assert_eq!(
        receiver.gate(&delta),
        ResidencyGate::RequiresFullResync(ResyncCause::CrossGeneration)
    );
    let before = receiver.clone();
    assert_eq!(
        receiver.apply(&delta)?,
        ResidencyApplyOutcome::ResyncRequired {
            current: ResidencyVersion(7),
            base: ResidencyVersion(5),
            target: ResidencyVersion(9),
            cause: ResyncCause::CrossGeneration,
        }
    );
    assert_eq!(receiver, before);

    // Exactly on the base is the accept case; the gate never silently
    // mis-applies, it either applies or asks.
    let mut on_base = ResidencyState::empty(ResidencyVersion(5));
    assert_eq!(on_base.gate(&delta), ResidencyGate::Apply);
    assert_eq!(
        on_base.apply(&delta)?,
        ResidencyApplyOutcome::Applied {
            from: ResidencyVersion(5),
            to: ResidencyVersion(9),
            changed: 1,
        }
    );
    assert_eq!(on_base.version(), ResidencyVersion(9));
    assert_eq!(on_base.gate(&delta), ResidencyGate::AlreadyCurrent);
    Ok(())
}

// ---------------------------------------------------------------------------
// 5. Chunked reassembly: out of order, missing, duplicate.
// ---------------------------------------------------------------------------

#[test]
fn out_of_order_chunks_reassemble_to_the_same_delta() -> Result<(), TestFailure> {
    let (_, delta) = medium_scale()?;
    let budget = ResidencyBudget::DEFAULT;
    let frames = delta.encode_frames(&budget, 128)?;
    assert!(frames.len() >= 2, "expected a chunked message");
    assert!(frames.len() <= usize::from(MAX_RESIDENCY_CHUNKS));
    let mut chunks = decode_chunks(frames.as_slice(), &budget)?;
    let total = chunks.len();
    assert!(chunks
        .iter()
        .all(|chunk| usize::from(chunk.total()) == total));
    chunks.reverse();

    let mut assembler = ResidencyChunkAssembler::new(budget);
    let mut received = 0;
    let mut complete = None;
    for chunk in chunks {
        let outcome = assembler.push(chunk)?;
        received += 1;
        if received < total {
            match outcome {
                ResidencyAssembly::NeedMore {
                    received: held,
                    total: reported,
                    missing,
                } => {
                    assert_eq!(held, received);
                    assert_eq!(usize::from(reported), total);
                    assert_eq!(missing.len(), total - received);
                    assert_eq!(assembler.missing().len(), total - received);
                }
                ResidencyAssembly::Duplicate { .. } | ResidencyAssembly::Complete(_) => {
                    return Err(TestFailure::Residency(ResidencyError::ConflictingChunk(
                        received as u16,
                    )));
                }
            }
        } else if let ResidencyAssembly::Complete(delta) = outcome {
            complete = Some(delta);
        }
    }
    let complete = complete.ok_or(TestFailure::Residency(ResidencyError::UnexpectedEof))?;
    assert_same_delta(&complete, &delta);
    Ok(())
}

#[test]
fn a_missing_chunk_never_yields_a_partial_delta() -> Result<(), TestFailure> {
    let (_, delta) = medium_scale()?;
    let budget = ResidencyBudget::DEFAULT;
    let frames = delta.encode_frames(&budget, 128)?;
    let chunks = decode_chunks(frames.as_slice(), &budget)?;
    let total = chunks.len();
    assert!(total >= 3);
    let dropped = chunks
        .get(1)
        .map(ResidencyDeltaChunk::index)
        .ok_or(TestFailure::Residency(ResidencyError::UnexpectedEof))?;

    let mut assembler = ResidencyChunkAssembler::new(budget);
    let mut held = 0;
    for chunk in chunks.iter().cloned() {
        if chunk.index() == dropped {
            continue;
        }
        let outcome = assembler.push(chunk)?;
        held += 1;
        match outcome {
            ResidencyAssembly::NeedMore { missing, .. } => {
                assert!(!missing.is_empty(), "a gap must be reported");
                assert!(
                    missing.contains(&dropped),
                    "the dropped chunk must stay reported as missing"
                );
                assert!(
                    missing.windows(2).all(|pair| pair[0] < pair[1]),
                    "missing indexes must be ascending"
                );
            }
            ResidencyAssembly::Duplicate { .. } | ResidencyAssembly::Complete(_) => {
                return Err(TestFailure::Residency(ResidencyError::ConflictingChunk(
                    held as u16,
                )));
            }
        }
    }
    assert_eq!(assembler.received(), total - 1);
    assert_eq!(assembler.missing(), vec![dropped]);

    // The gap is recoverable: the retransmitted chunk completes the message.
    let retransmitted = chunks
        .iter()
        .find(|chunk| chunk.index() == dropped)
        .cloned()
        .ok_or(TestFailure::Residency(ResidencyError::UnexpectedEof))?;
    let outcome = assembler.push(retransmitted)?;
    let ResidencyAssembly::Complete(recovered) = outcome else {
        return Err(TestFailure::Residency(ResidencyError::UnexpectedEof));
    };
    assert_same_delta(&recovered, &delta);
    assert_eq!(
        assembler.received(),
        0,
        "assembler must reset after completion"
    );
    Ok(())
}

#[test]
fn duplicate_chunks_are_absorbed_and_conflicts_are_rejected() -> Result<(), TestFailure> {
    let (_, delta) = medium_scale()?;
    let budget = ResidencyBudget::DEFAULT;
    let frames = delta.encode_frames(&budget, 128)?;
    let chunks = decode_chunks(frames.as_slice(), &budget)?;
    let first = chunks
        .first()
        .cloned()
        .ok_or(TestFailure::Residency(ResidencyError::UnexpectedEof))?;
    let index = first.index();

    let mut assembler = ResidencyChunkAssembler::new(budget);
    assert!(matches!(
        assembler.push(first.clone())?,
        ResidencyAssembly::NeedMore { .. }
    ));
    assert_eq!(
        assembler.push(first.clone())?,
        ResidencyAssembly::Duplicate { index }
    );

    let conflicting = ResidencyDeltaChunk::new(
        first.base(),
        first.target(),
        first.index(),
        first.total(),
        first.body_bytes(),
        first.body_checksum(),
        vec![0_u8; first.payload().len()],
    )?;
    assert_eq!(
        assembler.push(conflicting),
        Err(ResidencyError::ConflictingChunk(index))
    );

    let wrong_base = ResidencyDeltaChunk::new(
        ResidencyVersion(first.base().get() + 1),
        first.target(),
        first.index(),
        first.total(),
        first.body_bytes(),
        first.body_checksum(),
        first.payload().to_vec(),
    )?;
    assert_eq!(
        assembler.push(wrong_base),
        Err(ResidencyError::ChunkHeaderMismatch {
            field: "base_version",
        })
    );

    // The absorbed duplicate left the message intact; finish it.
    let mut complete = None;
    for chunk in chunks.into_iter().skip(1) {
        if let ResidencyAssembly::Complete(recovered) = assembler.push(chunk)? {
            complete = Some(recovered);
        }
    }
    let complete = complete.ok_or(TestFailure::Residency(ResidencyError::UnexpectedEof))?;
    assert_same_delta(&complete, &delta);
    Ok(())
}

// ---------------------------------------------------------------------------
// 6. Fail-closed budgets: one below each limit is rejected.
// ---------------------------------------------------------------------------

#[test]
fn every_budget_reduction_by_one_fails_closed() -> Result<(), TestFailure> {
    let (_, delta) = medium_scale()?;
    let budget = ResidencyBudget::DEFAULT;
    let body = delta.encode_body()?;
    let cases = [
        (
            ResidencyBudgetKind::MessageBytes,
            ResidencyBudget::new(
                body.len() - 1,
                budget.max_sectors(),
                budget.max_trees(),
                budget.max_bindings(),
                budget.max_variants(),
            ),
            body.len(),
            body.len() - 1,
        ),
        (
            ResidencyBudgetKind::Sectors,
            ResidencyBudget::new(
                budget.max_message_bytes(),
                delta.sector_count() - 1,
                budget.max_trees(),
                budget.max_bindings(),
                budget.max_variants(),
            ),
            delta.sector_count(),
            delta.sector_count() - 1,
        ),
        (
            ResidencyBudgetKind::Trees,
            ResidencyBudget::new(
                budget.max_message_bytes(),
                budget.max_sectors(),
                delta.tree_count() - 1,
                budget.max_bindings(),
                budget.max_variants(),
            ),
            delta.tree_count(),
            delta.tree_count() - 1,
        ),
        (
            ResidencyBudgetKind::Bindings,
            ResidencyBudget::new(
                budget.max_message_bytes(),
                budget.max_sectors(),
                budget.max_trees(),
                delta.binding_count() - 1,
                budget.max_variants(),
            ),
            delta.binding_count(),
            delta.binding_count() - 1,
        ),
        (
            ResidencyBudgetKind::Variants,
            ResidencyBudget::new(
                budget.max_message_bytes(),
                budget.max_sectors(),
                budget.max_trees(),
                budget.max_bindings(),
                delta.variant_count() - 1,
            ),
            delta.variant_count(),
            delta.variant_count() - 1,
        ),
    ];

    for (kind, narrowed, requested, limit) in cases {
        let expected = ResidencyError::BudgetExceeded {
            kind,
            limit,
            requested,
        };
        assert_eq!(narrowed.validate(), Ok(()), "{kind:?} budget unusable");
        assert_eq!(delta.validate(&narrowed), Err(expected.clone()), "{kind:?}");
        assert_eq!(
            delta.encode_frames(&narrowed, usize::MAX),
            Err(expected.clone()),
            "{kind:?} produced a partial message"
        );
        // The narrowing is exactly one below the requirement: at the limit the
        // same delta is accepted, so the check is not vacuous.
        let at_limit = match kind {
            ResidencyBudgetKind::MessageBytes => ResidencyBudget::new(
                body.len(),
                budget.max_sectors(),
                budget.max_trees(),
                budget.max_bindings(),
                budget.max_variants(),
            ),
            ResidencyBudgetKind::Sectors => ResidencyBudget::new(
                budget.max_message_bytes(),
                delta.sector_count(),
                budget.max_trees(),
                budget.max_bindings(),
                budget.max_variants(),
            ),
            ResidencyBudgetKind::Trees => ResidencyBudget::new(
                budget.max_message_bytes(),
                budget.max_sectors(),
                delta.tree_count(),
                budget.max_bindings(),
                budget.max_variants(),
            ),
            ResidencyBudgetKind::Bindings => ResidencyBudget::new(
                budget.max_message_bytes(),
                budget.max_sectors(),
                budget.max_trees(),
                delta.binding_count(),
                budget.max_variants(),
            ),
            ResidencyBudgetKind::Variants => ResidencyBudget::new(
                budget.max_message_bytes(),
                budget.max_sectors(),
                budget.max_trees(),
                budget.max_bindings(),
                delta.variant_count(),
            ),
        };
        assert_eq!(delta.validate(&at_limit), Ok(()), "{kind:?} at limit");
    }

    // Decoding is fail-closed too: the declared counts are checked before any
    // payload byte is read.
    let narrowed = ResidencyBudget::new(
        budget.max_message_bytes(),
        delta.sector_count() - 1,
        budget.max_trees(),
        budget.max_bindings(),
        budget.max_variants(),
    );
    assert_eq!(
        ResidencyDelta::decode_body(&body, delta.base(), delta.target(), &narrowed),
        Err(ResidencyError::BudgetExceeded {
            kind: ResidencyBudgetKind::Sectors,
            limit: delta.sector_count() - 1,
            requested: delta.sector_count(),
        })
    );

    // A zero limit is not "unlimited".
    let zero = ResidencyBudget::new(0, 1, 1, 1, 1);
    assert_eq!(
        zero.validate(),
        Err(ResidencyError::EmptyBudget(
            ResidencyBudgetKind::MessageBytes
        ))
    );
    assert_eq!(
        ResidencyBudget::new(8, 1, 1, 1, 1).validate(),
        Err(ResidencyError::MessageTooSmall {
            limit: 8,
            minimum: 43,
        })
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// 7. Malformed input: truncation, bit flips, and a seeded mutation corpus.
// ---------------------------------------------------------------------------

#[test]
fn truncation_never_decodes() -> Result<(), TestFailure> {
    let (_, delta) = small_scale()?;
    let budget = ResidencyBudget::DEFAULT;
    let frames = delta.encode_frames(&budget, usize::MAX)?;
    let frame = frames
        .first()
        .ok_or(TestFailure::Residency(ResidencyError::UnexpectedEof))?;
    assert!(!frame.is_empty());
    for length in 0..frame.len() {
        let prefix = frame.get(..length).unwrap_or(&[]);
        assert!(
            decode_frame(prefix, &budget).is_err(),
            "prefix of {length} bytes decoded"
        );
    }

    let request = encode_frame(
        &ResidencyFrame::ResyncRequest(ResidencyResyncRequest::new(ResidencyVersion(9))),
        &budget,
    )?;
    for length in 0..request.len() {
        let prefix = request.get(..length).unwrap_or(&[]);
        assert!(
            decode_frame(prefix, &budget).is_err(),
            "request prefix of {length} bytes decoded"
        );
    }

    // Truncation is rejected by the transport frame too.
    let packet = encode_packet(&TransportPacket::Data {
        session: SessionId(3),
        sequence: 1,
        message: WorldMessage::Residency(ResidencyFrame::DeltaChunk(
            decode_chunks(frames.as_slice(), &budget)?
                .into_iter()
                .next()
                .ok_or(TestFailure::Residency(ResidencyError::UnexpectedEof))?,
        )),
    })?;
    for length in 0..packet.len() {
        let prefix = packet.get(..length).unwrap_or(&[]);
        assert!(
            decode_packet(prefix).is_err(),
            "packet prefix of {length} bytes decoded"
        );
    }
    Ok(())
}

#[test]
fn every_single_bit_flip_is_rejected() -> Result<(), TestFailure> {
    let (_, delta) = small_scale()?;
    let budget = ResidencyBudget::DEFAULT;
    let frames = delta.encode_frames(&budget, usize::MAX)?;
    let frame = frames
        .first()
        .ok_or(TestFailure::Residency(ResidencyError::UnexpectedEof))?;
    let mut flips = 0_usize;
    for index in 0..frame.len() {
        for bit in 0..8_u32 {
            let mut mutated = frame.clone();
            let Some(byte) = mutated.get_mut(index) else {
                return Err(TestFailure::Residency(ResidencyError::InvalidLength));
            };
            *byte ^= 1 << bit;
            assert!(
                decode_frame(&mutated, &budget).is_err(),
                "bit {bit} of byte {index} decoded"
            );
            flips += 1;
        }
    }
    assert_eq!(flips, frame.len() * 8);

    // Inside a transport frame only the payload is covered by the residency
    // checksum, so flips are applied there; the packet header has its own
    // structural validation.
    let packet = encode_packet(&TransportPacket::Data {
        session: SessionId(5),
        sequence: 7,
        message: WorldMessage::Residency(ResidencyFrame::DeltaChunk(
            decode_chunks(frames.as_slice(), &budget)?
                .into_iter()
                .next()
                .ok_or(TestFailure::Residency(ResidencyError::UnexpectedEof))?,
        )),
    })?;
    let header = crate::wire::HEADER_BYTES;
    for index in header..packet.len() {
        for bit in 0..8_u32 {
            let mut mutated = packet.clone();
            let Some(byte) = mutated.get_mut(index) else {
                return Err(TestFailure::Residency(ResidencyError::InvalidLength));
            };
            *byte ^= 1 << bit;
            assert!(
                decode_packet(&mutated).is_err(),
                "packet bit {bit} of byte {index} decoded"
            );
        }
    }
    Ok(())
}

#[test]
fn seeded_random_mutations_never_panic() -> Result<(), TestFailure> {
    let (_, delta) = medium_scale()?;
    let budget = ResidencyBudget::DEFAULT;
    let frames = delta.encode_frames(&budget, 128)?;
    let frame = frames
        .first()
        .cloned()
        .ok_or(TestFailure::Residency(ResidencyError::UnexpectedEof))?;
    let mut rng = Rng::seeded();
    let mut rejections = 0_usize;
    for round in 0..512 {
        let mut mutated = frame.clone();
        let flips = 1 + rng.next_usize(8);
        for _ in 0..flips {
            let index = rng.next_usize(mutated.len());
            let bit = rng.next_usize(8);
            if let Some(byte) = mutated.get_mut(index) {
                *byte ^= 1_u8 << bit;
            }
        }
        if decode_frame(&mutated, &budget).is_err() {
            rejections += 1;
        }
        assert_eq!(
            mutated.len(),
            frame.len(),
            "round {round} changed the frame length"
        );
    }
    assert_eq!(rejections, 512, "a mutated frame decoded");

    // Arbitrary byte soup must only ever return an error or a coherent frame.
    let mut decoded = 0_usize;
    for _ in 0..256 {
        let length = rng.next_usize(96);
        let mut bytes = vec![0_u8; length];
        for byte in &mut bytes {
            *byte = (rng.next_u64() & 0xff) as u8;
        }
        if decode_frame(&bytes, &budget).is_ok() {
            decoded += 1;
        }
    }
    assert_eq!(decoded, 0, "random bytes produced a frame");

    // A random body must be rejected by the delta decoder without panicking.
    let mut decoded_bodies = 0_usize;
    for _ in 0..256 {
        let length = rng.next_usize(128);
        let mut body = vec![0_u8; length];
        for byte in &mut body {
            *byte = (rng.next_u64() & 0xff) as u8;
        }
        if ResidencyDelta::decode_body(&body, ResidencyVersion(1), ResidencyVersion(2), &budget)
            .is_ok()
        {
            decoded_bodies += 1;
        }
    }
    assert_eq!(decoded_bodies, 0, "random bytes produced a delta body");
    Ok(())
}

// ---------------------------------------------------------------------------
// 8. Transport and session seams.
// ---------------------------------------------------------------------------

#[test]
fn wire_round_trip_carries_both_residency_variants() -> Result<(), TestFailure> {
    let (_, delta) = medium_scale()?;
    let budget = ResidencyBudget::DEFAULT;
    let frames = delta.encode_frames(&budget, 128)?;
    let chunks = decode_chunks(frames.as_slice(), &budget)?;
    let first = chunks
        .first()
        .cloned()
        .ok_or(TestFailure::Residency(ResidencyError::UnexpectedEof))?;
    for frame in [
        ResidencyFrame::DeltaChunk(first),
        ResidencyFrame::ResyncRequest(ResidencyResyncRequest::new(ResidencyVersion(4))),
    ] {
        let packet = TransportPacket::Data {
            session: SessionId(0xabc),
            sequence: 1,
            message: WorldMessage::Residency(frame),
        };
        let bytes = encode_packet(&packet)?;
        assert_eq!(decode_packet(&bytes)?, packet);
    }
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
fn session_gates_residency_publishers_and_allows_resync_requests() -> Result<(), TestFailure> {
    let (_, delta) = small_scale()?;
    let budget = ResidencyBudget::DEFAULT;
    let chunk = decode_chunks(
        delta.encode_frames(&budget, usize::MAX)?.as_slice(),
        &budget,
    )?
    .into_iter()
    .next()
    .ok_or(TestFailure::Residency(ResidencyError::UnexpectedEof))?;
    let resync = ResidencyFrame::ResyncRequest(ResidencyResyncRequest::new(ResidencyVersion(1)));

    let mut authority = session(7)?;
    assert_eq!(
        authority.send(WorldMessage::Residency(ResidencyFrame::DeltaChunk(
            chunk.clone()
        )))?,
        1
    );

    let mut client = session(9)?;
    assert_eq!(
        client.send(WorldMessage::Residency(ResidencyFrame::DeltaChunk(chunk))),
        Err(SessionError::Permission(PermissionError::NotAuthority {
            expected: ActorId(7),
            actual: ActorId(9),
        }))
    );
    assert_eq!(client.send(WorldMessage::Residency(resync))?, 1);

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
        read_only.send(WorldMessage::Residency(ResidencyFrame::DeltaChunk(
            decode_chunks(
                delta.encode_frames(&budget, usize::MAX)?.as_slice(),
                &budget
            )?
            .into_iter()
            .next()
            .ok_or(TestFailure::Residency(ResidencyError::UnexpectedEof))?,
        ))),
        Err(SessionError::Permission(PermissionError::ReadOnly))
    );
    Ok(())
}
