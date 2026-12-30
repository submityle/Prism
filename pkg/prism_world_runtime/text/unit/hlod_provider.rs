//! HLOD proxy residency: idempotent loading, reference-proven release, the
//! four fail-closed budgets and the no-gap display ledger.
//!
//! Every test here drives the real [`HlodResidencyProvider`] and
//! [`HlodDisplayLedger`] over an in-memory byte source, so a claim is always
//! read off the provider's own usage snapshot, the ledger's ordered action
//! trace, or the destruction counter.

use alloc::vec;
use alloc::vec::Vec;

use crate::{
    HlodAssetKey, HlodDisplayLedger, HlodDisplayUpdate, HlodLedgerAction, HlodLoadOutcome,
    HlodMemoryProxyReader, HlodProviderBudget, HlodProviderError, HlodProviderUsage,
    HlodProxyHandle, HlodProxyProvider, HlodProxyReadError, HlodResidencyProvider,
    HlodUnloadOutcome,
};

/// Payload length every fixture asset publishes.
const PAYLOAD: usize = 64;

/// One asset identity.
fn key(cluster_id: u64, level: u32) -> HlodAssetKey {
    HlodAssetKey::new(cluster_id, level)
}

/// A byte source holding one fixed-size payload per asset.
fn reader(keys: &[HlodAssetKey]) -> HlodMemoryProxyReader {
    let mut reader = HlodMemoryProxyReader::new();
    for entry in keys {
        reader.insert(*entry, vec![0x5a; PAYLOAD]);
    }
    reader
}

/// The budgets every test starts from.
fn budget() -> HlodProviderBudget {
    HlodProviderBudget::new(4, 4, 4096, 4)
}

/// A provider over `keys` with `budget`.
fn provider(
    keys: &[HlodAssetKey],
    budget: HlodProviderBudget,
) -> HlodResidencyProvider<HlodMemoryProxyReader> {
    HlodResidencyProvider::new(reader(keys), budget)
}

/// The gauges a denied operation must leave untouched.
fn gauges(usage: &HlodProviderUsage) -> (usize, usize, u64, u64, usize) {
    (
        usage.in_flight_loads,
        usage.handles,
        usage.bytes,
        usage.reserved_bytes,
        usage.deferred_unloads,
    )
}

/// Loads one asset and returns its handle.
fn loaded<P: HlodProxyProvider>(
    provider: &mut P,
    asset: HlodAssetKey,
) -> HlodProxyHandle<P::Geometry> {
    match provider.load(asset) {
        Ok(HlodLoadOutcome::Loaded(handle)) | Ok(HlodLoadOutcome::Reused(handle)) => handle,
        Err(error) => panic!("fixture load failed: {error}"),
    }
}

// ---------------------------------------------------------------------------
// Idempotent loading
// ---------------------------------------------------------------------------

#[test]
fn repeated_load_reads_once_and_returns_the_same_residency() {
    let asset = key(1, 0);
    let mut provider = provider(&[asset], budget());

    let first = provider.load(asset).expect("first load succeeds");
    assert!(!first.is_reused(), "first load must read the payload");
    let first = first.handle();
    let second = provider.load(asset).expect("second load succeeds");
    assert!(second.is_reused(), "second load must reuse the residency");
    let second = second.handle();

    assert_eq!(
        first, second,
        "two loads of one asset must name one residency, not two"
    );
    assert_eq!(
        first.references(),
        3,
        "provider table plus two live handles"
    );
    assert_eq!(first.byte_len(), PAYLOAD as u64);

    let usage = provider.usage();
    assert_eq!(usage.counters.reads, 1, "the payload is read exactly once");
    assert_eq!(usage.counters.reuse_hits, 1);
    assert_eq!(usage.handles, 1);
    assert_eq!(usage.bytes, PAYLOAD as u64);

    // A third load still reads nothing.
    drop(provider.load(asset).expect("third load succeeds"));
    assert_eq!(provider.usage().counters.reads, 1);
    assert_eq!(provider.usage().counters.reuse_hits, 2);
}

#[test]
fn abort_load_releases_the_reservation_without_reading() {
    let asset = key(1, 0);
    let mut provider = provider(&[asset], budget());
    let before = provider.usage();

    let ticket = provider.begin_load(asset).expect("reservation is admitted");
    assert!(!ticket.is_resident());
    assert_eq!(ticket.reserved_bytes(), PAYLOAD as u64);
    let reserved = provider.usage();
    assert_eq!(reserved.in_flight_loads, 1);
    assert_eq!(reserved.reserved_bytes, PAYLOAD as u64);

    provider.abort_load(ticket);
    let after = provider.usage();
    assert_eq!(gauges(&after), gauges(&before), "abort leaves no trace");
    assert_eq!(after.counters.reads, 0);
}

// ---------------------------------------------------------------------------
// Explicit failure
// ---------------------------------------------------------------------------

#[test]
fn failed_read_leaves_residency_unchanged() {
    let asset = key(1, 0);
    let mut reader = reader(&[asset]);
    reader.fail(
        asset,
        HlodProxyReadError::Source {
            key: asset,
            code: 7,
        },
    );
    let mut provider = HlodResidencyProvider::new(reader, budget());
    let before = provider.usage();

    let error = match provider.load(asset) {
        Ok(_) => panic!("a failing source must not produce a handle"),
        Err(error) => error,
    };
    assert_eq!(
        error,
        HlodProviderError::Read(HlodProxyReadError::Source {
            key: asset,
            code: 7
        })
    );
    let after = provider.usage();
    assert_eq!(
        gauges(&after),
        gauges(&before),
        "no residency was published"
    );
    assert_eq!(
        (
            after.counters.reads,
            after.counters.read_failures,
            after.handles
        ),
        (0, 1, 0)
    );
    assert!(provider.handle(asset).is_none());
}

#[test]
fn unknown_asset_is_reported_before_any_reservation() {
    let mut provider = provider(&[key(1, 0)], budget());
    let before = provider.usage();
    assert_eq!(
        provider.load(key(9, 3)).expect_err("no route exists"),
        HlodProviderError::Read(HlodProxyReadError::UnknownAsset { key: key(9, 3) })
    );
    assert_eq!(gauges(&provider.usage()), gauges(&before));
}

#[test]
fn unload_refuses_while_a_handle_is_alive() {
    let asset = key(1, 0);
    let mut provider = provider(&[asset], budget());
    let handle = loaded(&mut provider, asset);

    assert_eq!(
        provider
            .unload(asset)
            .expect_err("the handle protects the asset"),
        HlodProviderError::StillReferenced {
            key: asset,
            references: 1
        }
    );
    assert_eq!(provider.usage().destroyed, 0, "nothing was destroyed");
    assert_eq!(provider.usage().handles, 1);

    drop(handle);
    match provider.unload(asset).expect("the last handle is gone") {
        HlodUnloadOutcome::Released {
            key: released,
            bytes,
        } => {
            assert_eq!(released, asset);
            assert_eq!(bytes, PAYLOAD as u64);
        }
        other => panic!("unexpected unload outcome: {other:?}"),
    }
    assert_eq!(provider.usage().destroyed, 1, "destroyed exactly once");
    assert_eq!(provider.usage().handles, 0);
    assert_eq!(provider.usage().bytes, 0);
    assert_eq!(
        provider.unload(asset).expect("unloading again is harmless"),
        HlodUnloadOutcome::AlreadyAbsent { key: asset }
    );
    assert_eq!(provider.usage().destroyed, 1);
}

#[test]
fn deferred_unload_waits_for_the_last_reference_and_drains_in_order() {
    let first = key(1, 0);
    let second = key(2, 0);
    let mut provider = provider(&[first, second], budget());
    let first_handle = loaded(&mut provider, first);
    let second_handle = loaded(&mut provider, second);

    match provider.defer_unload(first).expect("first is deferred") {
        HlodUnloadOutcome::Deferred {
            key: queued,
            references,
        } => {
            assert_eq!(queued, first);
            assert_eq!(references, 1);
        }
        other => panic!("unexpected unload outcome: {other:?}"),
    }
    let drain = provider.drain_unloads();
    assert_eq!(drain.released, 0);
    assert_eq!(drain.remaining, 1);
    assert_eq!(provider.usage().destroyed, 0);

    drop(first_handle);
    drop(second_handle);
    let drain = provider.drain_unloads();
    assert_eq!(drain.released, 1);
    assert_eq!(drain.remaining, 0);
    assert_eq!(provider.usage().destroyed, 1, "only the queued asset died");
    assert_eq!(
        provider.handle(first).map(|handle| handle.key()),
        None,
        "the drained asset is gone"
    );
    assert!(
        provider.handle(second).is_some(),
        "the other asset survived"
    );
}

#[test]
fn loading_a_queued_asset_cancels_its_deferred_unload() {
    let asset = key(1, 0);
    let mut provider = provider(&[asset], budget());
    let handle = loaded(&mut provider, asset);
    assert!(matches!(
        provider.defer_unload(asset).expect("queued"),
        HlodUnloadOutcome::Deferred { .. }
    ));
    assert_eq!(provider.deferred_len(), 1);

    drop(handle);
    let again = provider.load(asset).expect("reload succeeds");
    assert!(again.is_reused(), "the asset was still resident");
    assert_eq!(
        provider.deferred_len(),
        0,
        "reloading cancels the queued release"
    );
    assert_eq!(provider.usage().counters.reload_cancels, 1);
    assert_eq!(provider.usage().destroyed, 0);
}

// ---------------------------------------------------------------------------
// Four fail-closed budgets, each one denied at limit minus one
// ---------------------------------------------------------------------------

#[test]
fn in_flight_budget_denies_the_next_reservation() {
    let first = key(1, 0);
    let second = key(1, 1);
    let mut provider = provider(&[first, second], HlodProviderBudget::new(1, 4, 4096, 4));
    let ticket = provider.begin_load(first).expect("first reservation fits");
    let before = provider.usage();

    assert_eq!(
        provider
            .begin_load(second)
            .expect_err("a second in-flight load exceeds the budget of one"),
        HlodProviderError::InFlightBudget { limit: 1 }
    );
    assert_eq!(
        gauges(&provider.usage()),
        gauges(&before),
        "a denied admission changes nothing"
    );
    provider.abort_load(ticket);
}

#[test]
fn handle_budget_denies_the_next_residency() {
    let first = key(1, 0);
    let second = key(1, 1);
    let mut provider = provider(&[first, second], HlodProviderBudget::new(4, 1, 4096, 4));
    let handle = loaded(&mut provider, first);
    let before = provider.usage();

    assert_eq!(
        provider
            .load(second)
            .expect_err("a second residency exceeds the budget of one"),
        HlodProviderError::HandleBudget { limit: 1 }
    );
    assert_eq!(gauges(&provider.usage()), gauges(&before));
    assert!(provider.handle(second).is_none());
    drop(handle);
}

#[test]
fn byte_budget_denies_the_payload_that_does_not_fit() {
    let first = key(1, 0);
    let second = key(1, 1);
    let limit = (PAYLOAD * 2 - 1) as u64;
    let mut provider = provider(&[first, second], HlodProviderBudget::new(4, 4, limit, 4));
    let handle = loaded(&mut provider, first);
    let before = provider.usage();
    assert_eq!(before.bytes, PAYLOAD as u64);

    assert_eq!(
        provider
            .load(second)
            .expect_err("the second payload does not fit the byte budget"),
        HlodProviderError::ByteBudget {
            required: PAYLOAD as u64 * 2,
            limit
        }
    );
    assert_eq!(
        gauges(&provider.usage()),
        gauges(&before),
        "the denied payload left the byte accounting untouched"
    );
    drop(handle);
}

#[test]
fn deferred_unload_queue_budget_denies_the_next_referenced_release() {
    let first = key(1, 0);
    let second = key(2, 0);
    let mut provider = provider(&[first, second], HlodProviderBudget::new(4, 4, 4096, 1));
    let first_handle = loaded(&mut provider, first);
    let second_handle = loaded(&mut provider, second);
    assert!(matches!(
        provider.defer_unload(first).expect("first is queued"),
        HlodUnloadOutcome::Deferred { .. }
    ));
    let before = provider.usage();

    assert_eq!(
        provider
            .defer_unload(second)
            .expect_err("the queue of one is already full"),
        HlodProviderError::UnloadQueueBudget { limit: 1 }
    );
    assert_eq!(
        gauges(&provider.usage()),
        gauges(&before),
        "the refused release is not queued"
    );
    assert_eq!(provider.deferred_keys().collect::<Vec<_>>(), vec![first]);
    drop(first_handle);
    drop(second_handle);
}

#[test]
fn an_unreferenced_deferral_releases_immediately_even_with_a_full_queue() {
    let first = key(1, 0);
    let second = key(2, 0);
    let mut provider = provider(&[first, second], HlodProviderBudget::new(4, 4, 4096, 1));
    let first_handle = loaded(&mut provider, first);
    let _second_handle = loaded(&mut provider, second);
    assert!(matches!(
        provider.defer_unload(first).expect("first is queued"),
        HlodUnloadOutcome::Deferred { .. }
    ));
    drop(first_handle);
    match provider.defer_unload(first).expect("now free") {
        HlodUnloadOutcome::Released { key: released, .. } => assert_eq!(released, first),
        other => panic!("unexpected unload outcome: {other:?}"),
    }
    assert_eq!(provider.deferred_len(), 0);
    assert_eq!(provider.usage().destroyed, 1);
}

// ---------------------------------------------------------------------------
// No-gap display ledger
// ---------------------------------------------------------------------------

/// The display updates of one frame.
fn update(cluster_id: u64, display_level: Option<u32>, retained: &[u32]) -> HlodDisplayUpdate<'_> {
    HlodDisplayUpdate {
        cluster_id,
        display_level,
        retained_levels: retained,
    }
}

#[test]
fn switching_a_display_level_loads_before_it_releases() {
    let near = key(1, 0);
    let far = key(1, 1);
    let mut provider = provider(&[near, far], budget());
    let mut ledger = HlodDisplayLedger::new();

    let first = ledger.frame(&mut provider, 0, &[update(1, Some(0), &[0])]);
    assert_eq!(ledger.display(1), Some(0));
    assert_eq!(
        first.actions,
        vec![
            HlodLedgerAction::Loaded { key: near },
            HlodLedgerAction::DisplaySwitched {
                cluster_id: 1,
                from: None,
                to: 0,
            },
        ],
        "the initial display is reported as a switch from nothing"
    );
    assert!(ledger.verify_no_gap().is_ok());

    let second = ledger.frame(&mut provider, 1, &[update(1, Some(1), &[1])]);
    assert_eq!(ledger.display(1), Some(1), "the new level is displayed");
    assert!(ledger.verify_no_gap().is_ok());
    let load_at = second
        .position(|action| *action == HlodLedgerAction::Loaded { key: far })
        .expect("the new display level is read in this frame");
    let switch_at = second
        .position(|action| {
            *action
                == HlodLedgerAction::DisplaySwitched {
                    cluster_id: 1,
                    from: Some(0),
                    to: 1,
                }
        })
        .expect("the switch is recorded");
    let release_at = second
        .position(|action| *action == HlodLedgerAction::Released { key: near })
        .expect("the replaced level is released in this frame");
    assert!(
        load_at < switch_at,
        "the new level must be resident before the switch"
    );
    assert!(
        switch_at < release_at,
        "the replaced level must be released only after the switch"
    );
    assert_eq!(
        provider.usage().peak_handles,
        2,
        "both levels were resident at once, which is the whole point"
    );
    assert_eq!(provider.usage().handles, 1);
    assert_eq!(provider.usage().destroyed, 1);
    assert!(provider.handle(far).is_some());
}

#[test]
fn a_failed_switch_keeps_the_previous_level_displayed() {
    let near = key(1, 0);
    let far = key(1, 1);
    let mut reader = reader(&[near, far]);
    reader.fail(far, HlodProxyReadError::Source { key: far, code: 3 });
    let mut provider = HlodResidencyProvider::new(reader, budget());
    let mut ledger = HlodDisplayLedger::new();
    ledger.frame(&mut provider, 0, &[update(1, Some(0), &[0])]);

    let switches_before = ledger.totals().switches;
    let frame = ledger.frame(&mut provider, 1, &[update(1, Some(1), &[0, 1])]);
    assert_eq!(
        ledger.display(1),
        Some(0),
        "a failed load must not lose the displayed level"
    );
    assert!(ledger.verify_no_gap().is_ok());
    assert!(
        frame.actions.contains(&HlodLedgerAction::LoadFailed {
            key: far,
            error: HlodProviderError::Read(HlodProxyReadError::Source { key: far, code: 3 })
        }),
        "the failure is reported, not swallowed"
    );
    assert_eq!(ledger.totals().load_failures, 1);
    assert_eq!(
        ledger.totals().switches,
        switches_before,
        "no switch happened"
    );
    assert!(provider.handle(near).is_some());
}

#[test]
fn a_displayed_level_is_never_destroyed_while_its_cluster_displays_it() {
    let near = key(1, 0);
    let mut provider = provider(&[near], budget());
    let mut ledger = HlodDisplayLedger::new();
    ledger.frame(&mut provider, 0, &[update(1, Some(0), &[0])]);
    assert_eq!(provider.usage().destroyed, 0);

    // The cluster keeps displaying the same level across frames: no release.
    for tick in 1..4 {
        let frame = ledger.frame(&mut provider, tick, &[update(1, Some(0), &[0])]);
        assert_eq!(
            frame.actions,
            vec![HlodLedgerAction::DisplayHeld {
                cluster_id: 1,
                level: 0
            }]
        );
    }
    assert_eq!(
        provider.usage().destroyed,
        0,
        "still displayed, still alive"
    );
    assert_eq!(provider.usage().counters.reads, 1);

    // Dropping the cluster from the frame releases it.
    let frame = ledger.frame(&mut provider, 4, &[]);
    assert_eq!(
        frame.actions,
        vec![HlodLedgerAction::Released { key: near }],
        "an absent cluster is released in ascending key order"
    );
    assert_eq!(provider.usage().destroyed, 1);
    assert!(ledger.display(1).is_none());
    assert!(ledger.verify_no_gap().is_ok());
}

#[test]
fn a_level_retained_by_the_policy_survives_the_switch() {
    let near = key(1, 0);
    let far = key(1, 1);
    let mut provider = provider(&[near, far], budget());
    let mut ledger = HlodDisplayLedger::new();
    ledger.frame(&mut provider, 0, &[update(1, Some(0), &[0])]);
    ledger.frame(&mut provider, 1, &[update(1, Some(1), &[0, 1])]);

    assert!(provider.handle(near).is_some(), "the band keeps level 0");
    assert!(provider.handle(far).is_some());
    assert_eq!(ledger.resident_len(), 2);
    assert_eq!(provider.usage().destroyed, 0);
    assert_eq!(provider.usage().peak_handles, 2);
}

#[test]
fn two_clusters_switch_independently_and_deterministically() {
    let keys = [key(1, 0), key(1, 1), key(2, 0), key(2, 1)];
    let mut provider = provider(&keys, budget());
    let mut ledger = HlodDisplayLedger::new();
    ledger.frame(
        &mut provider,
        0,
        &[update(2, Some(0), &[0]), update(1, Some(0), &[0])],
    );
    assert_eq!(ledger.displayed_levels(), vec![(1, 0), (2, 0)]);

    let switches_before = ledger.totals().switches;
    let frame = ledger.frame(
        &mut provider,
        1,
        &[update(2, Some(1), &[1]), update(1, Some(1), &[1])],
    );
    assert_eq!(ledger.displayed_levels(), vec![(1, 1), (2, 1)]);
    // Loads happen cluster 1 then cluster 2 regardless of the update order.
    let order: Vec<u64> = frame
        .actions
        .iter()
        .filter_map(|action| match action {
            HlodLedgerAction::Loaded { key } => Some(key.cluster_id),
            _ => None,
        })
        .collect();
    assert_eq!(order, vec![1, 2]);
    assert!(ledger.verify_no_gap().is_ok());
    assert_eq!(ledger.totals().switches - switches_before, 2);
}

// ---------------------------------------------------------------------------
// Determinism
// ---------------------------------------------------------------------------

/// Runs four frames over both clusters in `order` and returns everything
/// observable about the run.
fn script(order: &[u64]) -> (Vec<HlodLedgerAction>, Vec<(u64, u32)>, HlodProviderUsage) {
    let mut provider = provider(&[key(1, 0), key(1, 1), key(2, 0), key(2, 1)], budget());
    let mut ledger = HlodDisplayLedger::new();
    let mut actions: Vec<HlodLedgerAction> = Vec::new();
    for tick in 0..4u64 {
        let level = u32::try_from(tick % 2).unwrap_or_default();
        let retained = [level];
        let updates: Vec<HlodDisplayUpdate<'_>> = order
            .iter()
            .map(|cluster_id| update(*cluster_id, Some(level), &retained))
            .collect();
        let frame = ledger.frame(&mut provider, tick, &updates);
        actions.extend_from_slice(&frame.actions);
    }
    (actions, ledger.displayed_levels(), provider.usage())
}

#[test]
fn identical_runs_produce_bit_identical_traces() {
    let first = script(&[1, 2, 1, 2]);
    let second = script(&[1, 2, 1, 2]);
    assert_eq!(first.0, second.0, "action traces are reproducible");
    assert_eq!(first.1, second.1);
    assert_eq!(first.2, second.2, "usage is reproducible");
}

#[test]
fn reversed_update_order_reaches_the_same_display_state() {
    let forward = script(&[1, 2, 1, 2]);
    let mut reversed_order = vec![1u64, 2, 1, 2];
    reversed_order.reverse();
    let reversed = script(&reversed_order);
    assert_eq!(
        forward.1, reversed.1,
        "each cluster lands on a deterministic display level"
    );
}
