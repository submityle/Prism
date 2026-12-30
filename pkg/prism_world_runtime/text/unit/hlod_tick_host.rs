//! Wiring HLOD proxy residency into `prism_world`'s tick section.
//!
//! These tests drive the real [`HlodTickSection`] — the same type the streaming
//! tick driver owns behind `hlod_mut` — through [`HlodTickHost`], so the
//! evidence is the section's own state (`display_level`, `ready_levels`,
//! `queue`) plus the ledger's ordered action trace.

use alloc::vec;

use prism_world::{HlodLoadState, HlodTickConfig, HlodTickInput, HlodTickSection};
use prism_world_residency::{
    HlodCluster, HlodLevel, HlodStreamingBudget, HlodStreamingCluster, HlodStreamingConfig,
    HlodView,
};

use crate::{
    HlodAssetKey, HlodHostConfig, HlodLedgerAction, HlodMemoryProxyReader, HlodProviderBudget,
    HlodProviderError, HlodProxyProvider, HlodProxyReadError, HlodResidencyProvider, HlodTickHost,
};

/// Proxy payload length of the fixture assets.
const PAYLOAD: usize = 32;

/// Distance at which the fixture cluster wants its coarse level.
const FAR: [i32; 3] = [100, 0, 0];

/// One asset identity.
fn key(cluster_id: u64, level: u32) -> HlodAssetKey {
    HlodAssetKey::new(cluster_id, level)
}

/// The single fixture cluster: level 0 inside 40 units, level 1 beyond.
fn cluster() -> HlodStreamingCluster {
    let levels = vec![
        HlodLevel {
            asset_key: 10,
            enter_distance: 0,
            transition_width: 4,
        },
        HlodLevel {
            asset_key: 11,
            enter_distance: 40,
            transition_width: 4,
        },
    ];
    let cluster = HlodCluster::new(1, vec![1], levels).expect("fixture cluster is valid");
    HlodStreamingCluster::new(cluster, [0, 0, 0], vec![3, 1])
        .expect("fixture streaming cluster is valid")
}

/// A section with the fixture selector configuration.
fn section() -> HlodTickSection {
    HlodTickSection::new(HlodTickConfig::new(HlodStreamingConfig::new(
        HlodStreamingBudget::new(8, 8, 8, 64),
        0,
        0,
        0,
    )))
}

/// A reader publishing both levels of the fixture cluster.
fn reader() -> HlodMemoryProxyReader {
    let mut reader = HlodMemoryProxyReader::new();
    reader.insert(key(1, 0), vec![0x11; PAYLOAD]);
    reader.insert(key(1, 1), vec![0x22; PAYLOAD]);
    reader
}

/// A host over `reader` with `budget`.
fn host(
    reader: HlodMemoryProxyReader,
    budget: HlodProviderBudget,
) -> HlodTickHost<HlodResidencyProvider<HlodMemoryProxyReader>> {
    HlodTickHost::new(HlodResidencyProvider::new(reader, budget))
}

/// Publishes one selector pass for `tick` with the camera far away.
fn plan_far(section: &mut HlodTickSection, tick: u64, cluster: &HlodStreamingCluster) {
    let draft = section.draft(
        tick,
        HlodTickInput {
            view: HlodView::new(FAR),
            clusters: core::slice::from_ref(cluster),
        },
    );
    section.publish(draft);
}

#[test]
fn seed_then_frame_loads_the_level_before_the_section_displays_it() {
    let cluster = cluster();
    let mut section = section();
    let mut host = host(reader(), HlodProviderBudget::new(4, 4, 1024, 4));

    host.seed(&mut section, &cluster, 0)
        .expect("the initial level is loadable");
    assert_eq!(section.display_level(1), Some(0));
    assert_eq!(host.ledger().display(1), Some(0));
    assert!(host.ledger().verify_no_gap().is_ok());
    assert_eq!(
        host.provider().usage().counters.reads,
        1,
        "seeding reads level 0 exactly once"
    );

    // The policy asks for the coarse level, but it is not ready yet, so the
    // section keeps displaying level 0 and queues the load.
    plan_far(&mut section, 1, &cluster);
    assert_eq!(
        section.display_level(1),
        Some(0),
        "a requested level is never displayed before it is ready"
    );
    let queued = section.queue();
    assert!(
        queued
            .iter()
            .any(|entry| entry.level == 1 && entry.state == HlodLoadState::Pending),
        "the coarse level is queued for the host"
    );

    // The host drains the queue: this is the `hlod_mut`/`complete` half.
    let frame = host
        .frame(&mut section, 1, core::slice::from_ref(&cluster))
        .expect("the frame keeps the display gap-free");
    assert_eq!(frame.loads.len(), 1, "one queued level was loaded");
    assert_eq!(frame.loads[0].key, key(1, 1));
    assert!(!frame.loads[0].reused);
    assert!(frame.failures.is_empty());
    assert_eq!(host.provider().usage().counters.reads, 2);
    assert_eq!(
        host.ledger().display(1),
        Some(0),
        "loading a level does not display it"
    );
    assert!(host.ledger().verify_no_gap().is_ok());

    // Now that level 1 is ready the next policy pass switches to it.
    plan_far(&mut section, 2, &cluster);
    assert_eq!(section.display_level(1), Some(1), "the switch is published");
    assert_eq!(section.ready_levels(1), vec![0, 1]);

    let frame = host
        .frame(&mut section, 2, core::slice::from_ref(&cluster))
        .expect("the switch is adopted");
    assert!(
        frame
            .ledger
            .actions
            .contains(&HlodLedgerAction::DisplaySwitched {
                cluster_id: 1,
                from: Some(0),
                to: 1,
            }),
        "the ledger adopted the published switch"
    );
    assert_eq!(host.ledger().display(1), Some(1));
    assert!(
        host.ledger().display_handle(1).is_some(),
        "the displayed level always has a live handle"
    );
    assert!(host.ledger().verify_no_gap().is_ok());
    assert_eq!(
        host.provider().usage().peak_handles,
        2,
        "both levels were resident at once, so the switch never had a gap"
    );
}

#[test]
fn a_failing_source_keeps_the_previous_display_level() {
    let cluster = cluster();
    let mut section = section();
    let mut reader = reader();
    reader.fail(
        key(1, 1),
        HlodProxyReadError::Source {
            key: key(1, 1),
            code: 5,
        },
    );
    let mut host = host(reader, HlodProviderBudget::new(4, 4, 1024, 4));
    host.seed(&mut section, &cluster, 0)
        .expect("level 0 is loadable");

    plan_far(&mut section, 1, &cluster);
    let frame = host
        .frame(&mut section, 1, core::slice::from_ref(&cluster))
        .expect("a failed load is a frame result, not a frame error");
    assert_eq!(frame.failures.len(), 1);
    assert_eq!(frame.failures[0].key, key(1, 1));
    assert_eq!(
        frame.failures[0].error,
        HlodProviderError::Read(HlodProxyReadError::Source {
            key: key(1, 1),
            code: 5
        })
    );
    assert!(frame.loads.is_empty(), "nothing was completed");
    assert_eq!(
        section.display_level(1),
        Some(0),
        "the section never saw the level become ready"
    );
    assert_eq!(host.ledger().display(1), Some(0));
    assert!(host.ledger().verify_no_gap().is_ok());
    assert!(
        section
            .queue()
            .iter()
            .any(|entry| entry.level == 1 && entry.state == HlodLoadState::Pending),
        "the failed level stays queued for a retry"
    );
    assert!(
        host.provider().handle(key(1, 0)).is_some(),
        "the displayed level is still resident"
    );
}

#[test]
fn retry_backoff_skips_an_unavailable_asset_until_it_is_due() {
    let cluster = cluster();
    let mut section = section();
    let mut reader = reader();
    reader.fail(
        key(1, 1),
        HlodProxyReadError::Source {
            key: key(1, 1),
            code: 9,
        },
    );
    let provider = HlodResidencyProvider::new(reader, HlodProviderBudget::new(4, 4, 1024, 4));
    let mut host = HlodTickHost::with_config(provider, HlodHostConfig::new(2, 3, true));
    host.seed(&mut section, &cluster, 0)
        .expect("level 0 is loadable");
    plan_far(&mut section, 1, &cluster);

    // First attempt at tick 1 fails and schedules the retry for tick 4.
    let first = host
        .frame(&mut section, 1, core::slice::from_ref(&cluster))
        .expect("frame applies");
    assert_eq!(first.failures.len(), 1);

    // Tick 2 is too early: the asset is skipped, not retried.
    let second = host
        .frame(&mut section, 2, core::slice::from_ref(&cluster))
        .expect("frame applies");
    assert!(
        second.failures.is_empty(),
        "the backoff suppressed the retry"
    );
    assert_eq!(second.skipped, vec![key(1, 1)]);

    // Tick 4 is due again, and this is the second and last attempt.
    let third = host
        .frame(&mut section, 4, core::slice::from_ref(&cluster))
        .expect("frame applies");
    assert_eq!(third.failures.len(), 1);

    // The attempt budget is now exhausted, so the asset is skipped forever.
    let fourth = host
        .frame(&mut section, 9, core::slice::from_ref(&cluster))
        .expect("frame applies");
    assert!(fourth.failures.is_empty());
    assert_eq!(fourth.skipped, vec![key(1, 1)]);

    assert_eq!(
        section.display_level(1),
        Some(0),
        "an unavailable asset never replaces the displayed level"
    );
    assert_eq!(host.ledger().display(1), Some(0));
    assert!(host.ledger().verify_no_gap().is_ok());
}

#[test]
fn a_budget_denial_stops_the_load_pass_and_leaves_the_queue_pending() {
    let cluster = cluster();
    let mut section = section();
    // Room for one payload only: the second level cannot fit.
    let budget = HlodProviderBudget::new(4, 4, (PAYLOAD * 2 - PAYLOAD / 2) as u64, 4);
    let mut host = host(reader(), budget);
    host.seed(&mut section, &cluster, 0)
        .expect("level 0 fits the budget");
    plan_far(&mut section, 1, &cluster);

    let frame = host
        .frame(&mut section, 1, core::slice::from_ref(&cluster))
        .expect("a denied admission is a frame result");
    assert!(frame.stopped_by_budget, "the pass stops at the denial");
    assert_eq!(frame.failures.len(), 1);
    assert_eq!(
        frame.failures[0].error,
        HlodProviderError::ByteBudget {
            required: (PAYLOAD * 2) as u64,
            limit: (PAYLOAD * 2 - PAYLOAD / 2) as u64,
        }
    );
    assert!(frame.loads.is_empty());
    assert_eq!(
        section.display_level(1),
        Some(0),
        "a denied load leaves the displayed level alone"
    );
    assert!(
        section
            .queue()
            .iter()
            .any(|entry| entry.level == 1 && entry.state == HlodLoadState::Pending),
        "the denied level stays queued"
    );
    assert_eq!(
        host.provider().usage().bytes,
        PAYLOAD as u64,
        "the denied payload never charged the byte budget"
    );
    assert!(host.ledger().verify_no_gap().is_ok());
}

#[test]
fn a_seeded_level_is_never_read_twice_across_frames() {
    let cluster = cluster();
    let mut section = section();
    let mut host = host(reader(), HlodProviderBudget::new(4, 4, 1024, 4));
    host.seed(&mut section, &cluster, 0)
        .expect("level 0 is loadable");

    for tick in 1..4 {
        let frame = host
            .frame(&mut section, tick, core::slice::from_ref(&cluster))
            .expect("an idle frame applies");
        assert!(frame.is_idle(), "an unchanged policy does nothing");
    }
    assert_eq!(
        host.provider().usage().counters.reads,
        1,
        "the seeded level is read once and then reused"
    );
    assert_eq!(host.ledger().display(1), Some(0));
    assert!(host.ledger().verify_no_gap().is_ok());
}
