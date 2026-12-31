//! Unit tests for the frame residency backend (`src/frame_residency_backend.rs`).
//!
//! Every test drives the real [`ResidencyStage`] against the real
//! [`HlodResidencyProvider`] and an in-memory byte source, so the assertions are
//! about the two subsystems agreeing rather than about a fake that was written to
//! agree. The invariant tests re-check the handle table themselves instead of
//! trusting the stage's verdict: a frame may not report success while a displayed
//! level has no handle, and a refused frame may not have moved anything.

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;

use prism_world_frame::{
    ResidencyBackend, ResidencyDemand, ResidencyDimension, ResidencyHandle, ResidencyKey,
    ResidencyLimits, ResidencyPhase, ResidencyRequest, ResidencySnapshot, ResidencyStageError,
    ResidencySwitch, ResidencyUsage, WorldFrameStageError,
};

use crate::{
    asset_key, provider_budget_for, residency_key, FrameResidencyBackend, FrameResidencyCounters,
    FrameResidencyError, FrameResidencyHost, FrameResidencyHostError, HlodAssetKey,
    HlodMemoryProxyReader, HlodProviderBudget, HlodProviderError, HlodProxyReadError,
    HlodResidencyProvider,
};

/// Payload size every fixture serves, in bytes.
const PAYLOAD: usize = 32;

/// The runtime key of one cluster level.
fn key(cluster: u64, level: u32) -> HlodAssetKey {
    HlodAssetKey::new(cluster, level)
}

/// A reader that serves every listed key with a fixed payload.
fn reader_for(keys: &[HlodAssetKey]) -> HlodMemoryProxyReader {
    let mut reader = HlodMemoryProxyReader::new();
    for asset in keys {
        reader.insert(*asset, vec![0x5a; PAYLOAD]);
    }
    reader
}

/// A demand that displays one level per listed pair.
fn displays(pairs: &[(u64, u32)]) -> ResidencyDemand {
    let mut demand = ResidencyDemand::new();
    for (cluster, level) in pairs {
        demand = demand.request(ResidencyRequest::display(*cluster, *level));
    }
    demand
}

/// A demand that hides every listed cluster.
fn hides(clusters: &[u64]) -> ResidencyDemand {
    let mut demand = ResidencyDemand::new();
    for cluster in clusters {
        demand = demand.request(ResidencyRequest::hidden(*cluster));
    }
    demand
}

/// Everything a refused frame must leave exactly as it was.
///
/// The provider's cumulative counters are deliberately not part of it: a frame
/// that tried a read and failed legitimately counts that read as a failure. The
/// gauges it also changes are checked separately where they matter.
fn fingerprint<R: crate::HlodProxyReader>(
    host: &FrameResidencyHost<R>,
) -> (
    ResidencySnapshot,
    ResidencyUsage,
    FrameResidencyCounters,
    Vec<(u64, u32)>,
) {
    (
        host.stage().snapshot(),
        host.usage(),
        host.backend().counters(),
        host.backend().visible_levels(),
    )
}

/// The provider's live gauges of resident payloads.
fn gauges<R: crate::HlodProxyReader>(host: &FrameResidencyHost<R>) -> (usize, u64, usize, u64) {
    let usage = host.backend().provider_usage();
    (
        usage.handles,
        usage.bytes,
        usage.deferred_unloads,
        usage.destroyed,
    )
}

/// Acquiring one key loads it once and ties one token to that residency.
#[test]
fn acquire_loads_the_proxy_once_and_mints_one_token() {
    let asset = key(7, 2);
    let mut backend = FrameResidencyBackend::new(reader_for(&[asset]), ResidencyLimits::UNLIMITED);

    let token = backend
        .acquire(ResidencyKey::new(7, 2))
        .expect("acquire should load the payload");

    assert_eq!(backend.held_len(), 1);
    assert_eq!(backend.token_of(asset), Some(token));
    assert_eq!(backend.counters().loads, 1);
    assert_eq!(backend.counters().reuse_hits, 0);
    assert_eq!(backend.provider_usage().handles, 1);
    assert_eq!(backend.provider_usage().bytes, PAYLOAD as u64);
    assert_eq!(backend.usage(), ResidencyUsage::new(1, PAYLOAD as u64));
}

/// Re-acquiring a held key returns the same token and performs no second read.
#[test]
fn acquire_is_idempotent_per_key() {
    let asset = key(3, 1);
    let mut backend = FrameResidencyBackend::new(reader_for(&[asset]), ResidencyLimits::UNLIMITED);

    let first = backend.acquire(ResidencyKey::new(3, 1)).expect("first");
    let second = backend.acquire(ResidencyKey::new(3, 1)).expect("second");

    assert_eq!(first, second);
    assert_eq!(backend.held_len(), 1);
    assert_eq!(backend.counters().loads, 1);
    assert_eq!(backend.counters().reuse_hits, 1);
    assert_eq!(backend.provider_usage().counters.reads, 1);
}

/// A resident key declares the bytes it occupies, even after its route breaks.
#[test]
fn declare_uses_the_payload_size_of_a_resident_key() {
    let asset = key(4, 0);
    let mut backend = FrameResidencyBackend::new(reader_for(&[asset]), ResidencyLimits::UNLIMITED);
    backend.acquire(ResidencyKey::new(4, 0)).expect("acquire");
    backend
        .reader_mut()
        .fail(asset, HlodProxyReadError::UnknownAsset { key: asset });

    let declared = backend
        .declare(ResidencyKey::new(4, 0))
        .expect("a held handle answers the declaration");

    assert_eq!(declared, PAYLOAD as u64);
}

/// A key that is not held declares through the byte source.
#[test]
fn declare_reads_the_source_for_a_key_that_is_not_resident() {
    let asset = key(9, 0);
    let backend = FrameResidencyBackend::new(reader_for(&[asset]), ResidencyLimits::UNLIMITED);

    assert_eq!(
        backend.declare(ResidencyKey::new(9, 0)).expect("declared"),
        PAYLOAD as u64
    );
    let missing = backend
        .declare(ResidencyKey::new(9, 5))
        .expect_err("an unrouted key cannot be declared");
    assert_eq!(
        missing,
        FrameResidencyError::Read(HlodProxyReadError::UnknownAsset { key: key(9, 5) })
    );
}

/// Releasing the last user's token destroys the payload.
#[test]
fn release_destroys_the_payload_of_the_last_user() {
    let asset = key(1, 0);
    let mut backend = FrameResidencyBackend::new(reader_for(&[asset]), ResidencyLimits::UNLIMITED);
    let token = backend.acquire(ResidencyKey::new(1, 0)).expect("acquire");

    backend.release(token).expect("release");

    assert_eq!(backend.held_len(), 0);
    assert_eq!(backend.counters().releases, 1);
    assert_eq!(backend.counters().deferred, 0);
    assert_eq!(backend.provider_usage().handles, 0);
    assert_eq!(backend.provider_usage().destroyed, 1);
    assert_eq!(backend.usage(), ResidencyUsage::new(0, 0));
}

/// A payload a consumer still holds is deferred, not refused and not destroyed.
#[test]
fn release_defers_a_shared_payload() {
    let asset = key(2, 0);
    let mut backend = FrameResidencyBackend::new(reader_for(&[asset]), ResidencyLimits::UNLIMITED);
    let token = backend.acquire(ResidencyKey::new(2, 0)).expect("acquire");
    let consumer = backend.handle(asset).expect("consumer handle");

    backend
        .release(token)
        .expect("release defers instead of failing");

    assert_eq!(backend.held_len(), 0);
    assert_eq!(backend.counters().deferred, 1);
    assert_eq!(backend.counters().releases, 0);
    assert_eq!(backend.deferred_len(), 1);
    assert_eq!(backend.provider_usage().handles, 1);
    assert_eq!(backend.provider_usage().deferred_unloads, 1);
    assert_eq!(consumer.byte_len(), PAYLOAD as u64);
}

/// The deferred payload dies once the consumer drops and a drain pass runs.
#[test]
fn deferred_payload_is_destroyed_when_the_last_consumer_drops() {
    let asset = key(2, 1);
    let mut backend = FrameResidencyBackend::new(reader_for(&[asset]), ResidencyLimits::UNLIMITED);
    let token = backend.acquire(ResidencyKey::new(2, 1)).expect("acquire");
    let consumer = backend.handle(asset).expect("consumer handle");
    backend.release(token).expect("release defers");

    let while_held = backend.drain_unloads();
    assert_eq!(while_held.released, 0);
    assert_eq!(while_held.remaining, 1);
    assert_eq!(backend.provider_usage().handles, 1);

    drop(consumer);
    let after_drop = backend.drain_unloads();
    assert_eq!(after_drop.released, 1);
    assert_eq!(after_drop.remaining, 0);
    assert_eq!(backend.counters().drained, 1);
    assert_eq!(backend.provider_usage().handles, 0);
    assert_eq!(backend.provider_usage().destroyed, 1);
}

/// Two consumers keep a released payload alive through two drain passes.
#[test]
fn shared_payload_survives_while_two_consumers_hold_it() {
    let asset = key(5, 2);
    let mut backend = FrameResidencyBackend::new(reader_for(&[asset]), ResidencyLimits::UNLIMITED);
    let token = backend.acquire(ResidencyKey::new(5, 2)).expect("acquire");
    let first = backend.handle(asset).expect("first consumer");
    let second = backend.handle(asset).expect("second consumer");
    backend.release(token).expect("release defers");

    assert_eq!(backend.drain_unloads().released, 0);
    drop(first);
    assert_eq!(backend.drain_unloads().released, 0);
    assert_eq!(backend.provider_usage().handles, 1);
    drop(second);
    let last = backend.drain_unloads();
    assert_eq!(last.released, 1);
    assert_eq!(last.remaining, 0);
    assert_eq!(backend.provider_usage().destroyed, 1);
}

/// A token this backend never minted is refused and nothing is disturbed.
#[test]
fn unknown_handle_is_refused_without_touching_the_table() {
    let asset = key(6, 0);
    let mut backend = FrameResidencyBackend::new(reader_for(&[asset]), ResidencyLimits::UNLIMITED);
    backend.acquire(ResidencyKey::new(6, 0)).expect("acquire");
    let before = backend.usage();

    let stranger = ResidencyHandle::new(999);
    let refused = backend.release(stranger).expect_err("unknown token");

    assert_eq!(
        refused,
        FrameResidencyError::UnknownHandle { handle: stranger }
    );
    assert_eq!(backend.counters().unknown_handles, 1);
    assert_eq!(backend.usage(), before);
    assert_eq!(backend.held_len(), 1);
}

/// A frame over the handle ceiling is refused before it touches anything.
#[test]
fn budget_refusal_leaves_state_bit_for_bit_identical() {
    let keys = [key(1, 0), key(2, 0), key(3, 0)];
    let mut host = FrameResidencyHost::new(reader_for(&keys), ResidencyLimits::new(16, 2, 4096, 4));
    let before = fingerprint(&host);

    let refused = host
        .advance_frame(1, &displays(&[(1, 0), (2, 0), (3, 0)]))
        .expect_err("three handles do not fit a ceiling of two");

    assert_eq!(refused.code(), "residency_budget");
    assert!(
        matches!(
            &refused,
            FrameResidencyHostError::Stage(ResidencyStageError::Budget {
                dimension: ResidencyDimension::Handles,
                ..
            })
        ),
        "{refused}"
    );
    assert_eq!(fingerprint(&host), before);
    assert_eq!(host.frames(), 0);
    assert_eq!(host.backend().provider_usage().counters.reads, 0);
}

/// A host-requested release of a token the ledger never minted is refused.
#[test]
fn unknown_release_leaves_state_bit_for_bit_identical() {
    let keys = [key(1, 0)];
    let mut host = FrameResidencyHost::new(reader_for(&keys), ResidencyLimits::UNLIMITED);
    host.advance_frame(1, &displays(&[(1, 0)]))
        .expect("frame 1");
    let before = fingerprint(&host);

    let refused = host
        .advance_frame(2, &ResidencyDemand::new().release(ResidencyHandle::new(77)))
        .expect_err("unknown token");

    assert_eq!(refused.code(), "residency_unknown_handle");
    assert_eq!(fingerprint(&host), before);
    assert_eq!(host.frames(), 1);
}

/// Two demands for one cluster are refused as ambiguous, not merged.
#[test]
fn duplicate_cluster_leaves_state_bit_for_bit_identical() {
    let keys = [key(1, 0), key(1, 1)];
    let mut host = FrameResidencyHost::new(reader_for(&keys), ResidencyLimits::UNLIMITED);
    let before = fingerprint(&host);

    let demand = ResidencyDemand::new()
        .request(ResidencyRequest::display(1, 0))
        .request(ResidencyRequest::display(1, 1));
    let refused = host
        .advance_frame(1, &demand)
        .expect_err("duplicate cluster");

    assert_eq!(refused.code(), "residency_duplicate_cluster");
    assert_eq!(fingerprint(&host), before);
    assert_eq!(host.backend().provider_usage().counters.reads, 0);
}

/// A failed load rolls the frame back and keeps the previous level displayed.
#[test]
fn failed_load_rolls_the_frame_back() {
    let missing = key(1, 1);
    let mut host = FrameResidencyHost::new(
        reader_for(&[key(1, 0), missing]),
        ResidencyLimits::UNLIMITED,
    );
    host.advance_frame(1, &displays(&[(1, 0)]))
        .expect("frame 1");
    let before = fingerprint(&host);
    let before_gauges = gauges(&host);
    host.backend_mut().reader_mut().fail(
        missing,
        HlodProxyReadError::Source {
            key: missing,
            code: 500,
        },
    );

    let refused = host
        .advance_frame(2, &displays(&[(1, 1)]))
        .expect_err("the read fails");

    assert_eq!(refused.code(), "residency_backend");
    assert!(
        matches!(
            &refused,
            FrameResidencyHostError::Stage(ResidencyStageError::Backend {
                phase: ResidencyPhase::Acquire,
                ..
            })
        ),
        "{refused}"
    );
    assert_eq!(fingerprint(&host), before);
    assert_eq!(gauges(&host), before_gauges);
    assert_eq!(host.visible_levels(), vec![(1, 0)]);
}

/// An identical demand twice issues no load at all, so a re-plan is free.
#[test]
fn second_frame_with_the_same_demand_issues_no_loads() {
    let keys = [key(1, 0), key(2, 0)];
    let mut host = FrameResidencyHost::new(reader_for(&keys), ResidencyLimits::UNLIMITED);
    let demand = displays(&[(1, 0), (2, 0)]);

    let first = host.advance_frame(1, &demand).expect("frame 1");
    let counters = host.backend().counters();
    let reads = host.backend().provider_usage().counters.reads;
    let second = host.advance_frame(2, &demand).expect("frame 2");

    assert!(second.loaded().is_empty());
    assert!(second.released().is_empty());
    assert!(second.switches().is_empty());
    assert_eq!(second.actual().requests(), 0);
    assert_eq!(second.actual().handles(), 2);
    assert_eq!(second.actual().bytes(), 2 * PAYLOAD as u64);
    assert_eq!(host.backend().counters(), counters);
    assert_eq!(host.backend().provider_usage().counters.reads, reads);
    assert_eq!(second.usage(), first.usage());
}

/// A level switch declares both levels as peak and keeps only the new one.
#[test]
fn switch_frame_declares_a_peak_above_its_end_usage() {
    let keys = [key(1, 0), key(1, 1)];
    let mut host = FrameResidencyHost::new(reader_for(&keys), ResidencyLimits::UNLIMITED);
    host.advance_frame(1, &displays(&[(1, 0)]))
        .expect("frame 1");

    let report = host.advance_frame(2, &displays(&[(1, 1)])).expect("switch");

    assert_eq!(report.projected().handles(), 2);
    assert_eq!(report.projected().bytes(), 2 * PAYLOAD as u64);
    assert_eq!(report.actual().handles(), 1);
    assert_eq!(report.actual().bytes(), PAYLOAD as u64);
    assert_eq!(report.loaded().len(), 1);
    assert_eq!(report.released().len(), 1);
    assert_eq!(report.switches().len(), 1);
    assert_eq!(report.switches()[0].to(), Some(1));
    assert_eq!(host.usage(), ResidencyUsage::new(1, PAYLOAD as u64));
    assert_eq!(host.backend().counters().releases, 1);
    assert_eq!(host.backend().counters().deferred, 0);
}

/// The frame never releases a payload it still displays.
#[test]
fn displayed_key_is_never_released_by_the_frame() {
    let keys = [key(1, 0)];
    let mut host = FrameResidencyHost::new(reader_for(&keys), ResidencyLimits::UNLIMITED);
    host.advance_frame(1, &displays(&[(1, 0)]))
        .expect("frame 1");
    let token = host.backend().token_of(key(1, 0)).expect("token");
    let before = fingerprint(&host);

    let demand = ResidencyDemand::new()
        .request(ResidencyRequest::display(1, 0))
        .release(token);
    let refused = host
        .advance_frame(2, &demand)
        .expect_err("displayed payload");

    assert_eq!(refused.code(), "residency_release_in_use");
    assert_eq!(fingerprint(&host), before);
    assert_eq!(host.backend().held_len(), 1);
}

/// A published slot without a handle is refused before any slot changes.
#[test]
fn publish_refuses_a_slot_without_a_handle() {
    let asset = key(1, 0);
    let mut backend = FrameResidencyBackend::new(reader_for(&[asset]), ResidencyLimits::UNLIMITED);

    let refused = backend
        .publish(&[ResidencySwitch::new(1, None, Some(0))])
        .expect_err("no handle was acquired for the level");

    assert_eq!(
        refused,
        FrameResidencyError::Gap {
            cluster_id: 1,
            level: 0
        }
    );
    assert!(backend.visible_levels().is_empty());
    assert_eq!(backend.verify_no_gap(), Ok(()));
}

/// An exhausted deferred queue turns a shared release into a reported refusal.
#[test]
fn exhausted_deferred_queue_is_reported_as_a_release_phase_failure() {
    let asset = key(1, 0);
    let provider =
        HlodResidencyProvider::new(reader_for(&[asset]), HlodProviderBudget::new(1, 4, 4096, 0));
    let mut host = FrameResidencyHost::from_backend(
        FrameResidencyBackend::from_provider(provider),
        ResidencyLimits::UNLIMITED,
    );
    host.advance_frame(1, &displays(&[(1, 0)]))
        .expect("frame 1");
    let consumer = host.backend().handle(asset).expect("consumer handle");

    let refused = host
        .advance_frame(2, &hides(&[1]))
        .expect_err("the deferral queue is closed");

    assert_eq!(refused.code(), "residency_backend");
    assert!(
        matches!(
            &refused,
            FrameResidencyHostError::Stage(ResidencyStageError::Backend {
                phase: ResidencyPhase::Release,
                ..
            })
        ),
        "{refused}"
    );
    assert_eq!(consumer.byte_len(), PAYLOAD as u64);
}

/// The frame's usage counts its own handles, not the provider's deferred tail.
#[test]
fn usage_counts_only_the_frames_handles() {
    let asset = key(8, 0);
    let mut host =
        FrameResidencyHost::new(reader_for(&[asset]), ResidencyLimits::new(16, 1, 4096, 4));
    host.advance_frame(1, &displays(&[(8, 0)]))
        .expect("frame 1");
    let consumer = host.backend().handle(asset).expect("consumer handle");

    let report = host
        .advance_frame(2, &hides(&[8]))
        .expect("frame 2 hides it");

    assert_eq!(host.usage(), ResidencyUsage::new(0, 0));
    assert_eq!(report.actual().handles(), 0);
    assert_eq!(report.actual().bytes(), 0);
    assert_eq!(host.backend().counters().deferred, 1);
    assert_eq!(host.backend().provider_usage().handles, 1);
    assert_eq!(host.backend().provider_usage().bytes, PAYLOAD as u64);
    assert_eq!(consumer.byte_len(), PAYLOAD as u64);
}

/// Every finished frame leaves the display set backed by live handles.
#[test]
fn display_set_and_handle_table_agree_after_every_frame() {
    let keys = [key(1, 0), key(1, 1), key(2, 0), key(3, 3)];
    let mut host = FrameResidencyHost::new(reader_for(&keys), ResidencyLimits::UNLIMITED);
    let demands = [
        vec![(1, 0)],
        vec![(1, 1), (2, 0)],
        vec![(2, 0)],
        vec![(1, 0), (3, 3)],
    ];

    for (index, pairs) in demands.iter().enumerate() {
        let frame = index as u64 + 1;
        let report = host
            .advance_frame(frame, &displays(pairs))
            .expect("frame completes");
        assert_eq!(host.backend().verify_no_gap(), Ok(()));
        assert_eq!(
            host.backend().visible_levels(),
            host.stage().snapshot().displays().to_vec()
        );
        for (cluster, level) in host.stage().snapshot().displays() {
            let resident_key = ResidencyKey::new(*cluster, *level);
            let token = host
                .backend()
                .token_of(key(*cluster, *level))
                .expect("a displayed level has a handle");
            assert_eq!(host.stage().handle_of(resident_key), Some(token));
        }
        assert_eq!(report.usage(), host.usage());
    }
}

/// The provider budget doubles the frame ceiling and saturates at the extremes.
#[test]
fn provider_budget_doubles_the_frame_ceiling() {
    let budget = provider_budget_for(ResidencyLimits::new(16, 4, 128, 2));

    assert_eq!(budget.max_in_flight_loads, 1);
    assert_eq!(budget.max_handles, 8);
    assert_eq!(budget.max_bytes, 256);
    assert_eq!(budget.max_deferred_unloads, 8);

    let unlimited = provider_budget_for(ResidencyLimits::UNLIMITED);
    let unlimited_handles = usize::try_from(u32::MAX).unwrap_or(usize::MAX);
    assert_eq!(unlimited.max_bytes, u64::MAX);
    assert_eq!(unlimited.max_handles, unlimited_handles.saturating_mul(2));
}

/// Key translation is a lossless identity between the two key spaces.
#[test]
fn key_translation_round_trips() {
    let frame_key = ResidencyKey::new(11, 3);

    let asset = asset_key(frame_key);

    assert_eq!(asset, key(11, 3));
    assert_eq!(residency_key(asset), frame_key);
}

/// Every refusal class keeps one stable code, so a host can react by code.
#[test]
fn error_codes_are_stable() {
    assert_eq!(
        FrameResidencyError::Read(HlodProxyReadError::UnknownAsset { key: key(1, 0) }).code(),
        "frame_residency_read"
    );
    assert_eq!(
        FrameResidencyError::Provider(HlodProviderError::StillReferenced {
            key: key(1, 0),
            references: 1
        })
        .code(),
        "frame_residency_provider"
    );
    assert_eq!(
        FrameResidencyError::UnknownHandle {
            handle: ResidencyHandle::new(1)
        }
        .code(),
        "frame_residency_unknown_handle"
    );
    assert_eq!(
        FrameResidencyError::MismatchedHandle {
            wanted: key(1, 0),
            produced: key(2, 0)
        }
        .code(),
        "frame_residency_mismatched_handle"
    );
    assert_eq!(
        FrameResidencyError::Gap {
            cluster_id: 1,
            level: 2
        }
        .code(),
        "frame_residency_gap"
    );
    assert_eq!(
        FrameResidencyError::ArithmeticOverflow.code(),
        "frame_residency_overflow"
    );
}
