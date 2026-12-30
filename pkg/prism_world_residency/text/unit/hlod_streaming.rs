//! Executable evidence for the HLOD level selection and streaming seam.
//!
//! Every test drives [`HlodStreamingSelector::plan`] exactly the way the frame
//! loop does: derive, admit, commit, then feed IO completions back with
//! [`HlodStreamingState::mark_ready`]. Distances are exact because a cluster
//! sits on the +x axis and the view origin is placed at an integer offset.

use alloc::vec;
use alloc::vec::Vec;

use crate::{
    HlodAdmission, HlodAssetState, HlodCluster, HlodClusterDecision, HlodClusterResidency,
    HlodDecisionReason, HlodLevel, HlodRequestKind, HlodStreamingBudget, HlodStreamingBudgetKind,
    HlodStreamingCluster, HlodStreamingConfig, HlodStreamingError, HlodStreamingPlan,
    HlodStreamingSelector, HlodStreamingState, HlodSwitchDirection, HlodUrgency, HlodView,
};

/// Transition width shared by every declared level.
const WIDTH: u32 = 10;
/// Deadline grace for a cross-fade completion.
const CROSSFADE_GRACE: u64 = 2;
/// Deadline grace for a speculative prefetch.
const PREFETCH_GRACE: u64 = 8;

fn levels_for(cluster_id: u64) -> Vec<HlodLevel> {
    vec![
        HlodLevel {
            asset_key: cluster_id * 100,
            enter_distance: 0,
            transition_width: WIDTH,
        },
        HlodLevel {
            asset_key: cluster_id * 100 + 1,
            enter_distance: 100,
            transition_width: WIDTH,
        },
        HlodLevel {
            asset_key: cluster_id * 100 + 2,
            enter_distance: 200,
            transition_width: WIDTH,
        },
    ]
}

fn declaration(cluster_id: u64) -> HlodCluster {
    HlodCluster::new(cluster_id, vec![cluster_id], levels_for(cluster_id)).unwrap()
}

fn streaming_at(cluster_id: u64, center: [i32; 3]) -> HlodStreamingCluster {
    HlodStreamingCluster::new(declaration(cluster_id), center, vec![4, 2, 1]).unwrap()
}

fn streaming(cluster_id: u64) -> HlodStreamingCluster {
    streaming_at(cluster_id, [0, 0, 0])
}

/// Places the view exactly `distance` world units from a cluster at the origin.
fn view_at(distance: i32) -> HlodView {
    HlodView::new([distance, 0, 0])
}

fn budget() -> HlodStreamingBudget {
    HlodStreamingBudget::new(16, 16, 64, 1_000)
}

fn config() -> HlodStreamingConfig {
    HlodStreamingConfig::new(budget(), 0, CROSSFADE_GRACE, PREFETCH_GRACE)
}

fn selector() -> HlodStreamingSelector {
    HlodStreamingSelector::new(config()).unwrap()
}

fn selector_with(budget: HlodStreamingBudget, admission: HlodAdmission) -> HlodStreamingSelector {
    let config = HlodStreamingConfig::new(budget, 0, CROSSFADE_GRACE, PREFETCH_GRACE)
        .with_admission(admission);
    HlodStreamingSelector::new(config).unwrap()
}

/// Applies every emitted load as an immediate completion, modelling an IO layer
/// that wins the race against the next frame.
fn complete_loads(
    state: &mut HlodStreamingState,
    clusters: &[HlodStreamingCluster],
    plan: &HlodStreamingPlan,
) {
    for request in &plan.requests {
        if request.kind != HlodRequestKind::Load {
            continue;
        }
        let Some(cluster) = clusters
            .iter()
            .find(|cluster| cluster.id() == request.cluster_id)
        else {
            continue;
        };
        state.mark_ready(cluster, request.level).unwrap();
    }
}

fn kind_count(plan: &HlodStreamingPlan, kind: HlodRequestKind) -> usize {
    plan.requests
        .iter()
        .filter(|request| request.kind == kind)
        .count()
}

fn residence_levels(state: &HlodStreamingState, cluster_id: u64) -> Vec<u32> {
    state
        .cluster(cluster_id)
        .map(|residency| residency.residence().keys().copied().collect())
        .unwrap_or_default()
}

#[test]
fn single_cluster_advance_switches_at_enter_distance_plus_width() {
    let clusters = vec![streaming(1)];
    let mut state = HlodStreamingState::new();
    state.insert_ready(&clusters[0], 0).unwrap();
    let selector = selector();

    let mut previous = state.display_level(1).unwrap();
    let mut switches: Vec<(i32, u32, u32, HlodSwitchDirection)> = Vec::new();
    let mut hysteresis_frames = 0_u32;

    for step in 0..=60 {
        let distance = step * 5;
        let plan = selector
            .plan(step as u64, view_at(distance), &clusters, &mut state)
            .unwrap();
        let decision = plan.selections[0];
        let candidate = clusters[0].cluster().level_for_distance(distance as u32) as u32;

        // The distance candidate is exactly `enter_distance` driven, no hysteresis.
        assert_eq!(
            decision.distance, distance as u32,
            "distance must be exact at {distance}"
        );
        assert_eq!(
            decision.candidate_level, candidate,
            "candidate must follow enter_distance at {distance}"
        );
        if matches!(
            decision.reason,
            HlodDecisionReason::Hysteresis { candidate: 1 }
        ) {
            hysteresis_frames += 1;
        }

        complete_loads(&mut state, &clusters, &plan);
        let current = state.display_level(1).unwrap();

        // Monotone coarsening, and the display never outruns the candidate.
        assert!(
            current >= previous,
            "display regressed {previous} -> {current} at {distance}"
        );
        assert!(
            current <= candidate,
            "display {current} outran candidate {candidate} at {distance}"
        );
        if current != previous {
            // A committed change is always reported as a switch that agrees
            // with the ledger, never silently.
            assert!(
                matches!(
                    decision.reason,
                    HlodDecisionReason::Switched {
                        from: Some(_),
                        to: _,
                        direction: _,
                    }
                ),
                "display moved on {:?} at {distance}",
                decision.reason
            );
            switches.push((distance, previous, current, HlodSwitchDirection::Coarsen));
            previous = current;
        }
    }

    // One switch per boundary, each exactly `transition_width` past the
    // `enter_distance` that the band closes at.
    assert_eq!(
        switches,
        vec![
            (110, 0, 1, HlodSwitchDirection::Coarsen),
            (210, 1, 2, HlodSwitchDirection::Coarsen),
        ]
    );
    // Steps 100 and 105 sit inside the band: distance already wants level 1 but
    // the display must not move yet.
    assert_eq!(hysteresis_frames, 2);
    assert_eq!(state.display_level(1), Some(2));
}

#[test]
fn twenty_round_trips_inside_the_band_never_switch() {
    let clusters = vec![streaming(7)];
    let mut state = HlodStreamingState::new();
    state.insert_ready(&clusters[0], 0).unwrap();
    let selector = selector();

    // Refine to level 1 first: request inside the band, commit at 110.
    let mut tick = 0_u64;
    for distance in [100, 105, 110] {
        let plan = selector
            .plan(tick, view_at(distance), &clusters, &mut state)
            .unwrap();
        complete_loads(&mut state, &clusters, &plan);
        tick += 1;
    }
    assert_eq!(state.display_level(7), Some(1));

    // Oscillate between the upper and lower edge of the band [90, 109].
    let mut switches = 0_usize;
    let mut requests = 0_usize;
    for _ in 0..20 {
        for distance in [90, 109] {
            let plan = selector
                .plan(tick, view_at(distance), &clusters, &mut state)
                .unwrap();
            switches += plan.switches().count();
            requests += plan.requests.len();
            for decision in &plan.selections {
                // Inside the band the candidate is the finer level while the
                // display is held; at the near edge the two coincide.
                assert!(
                    matches!(
                        decision.reason,
                        HlodDecisionReason::Hysteresis { candidate: 0 }
                            | HlodDecisionReason::Stable
                    ),
                    "unexpected reason {:?} at {distance}",
                    decision.reason
                );
            }
            assert!(
                state
                    .cluster(7)
                    .is_some_and(HlodClusterResidency::has_ready),
                "no ready level at {distance}"
            );
            complete_loads(&mut state, &clusters, &plan);
            tick += 1;
        }
    }

    assert_eq!(switches, 0, "the band must absorb every round trip");
    // The band also absorbs the request churn: level 0 stays resident because
    // level 1's hysteresis band contains the whole oscillation, so forty frames
    // emit no request at all.
    assert_eq!(requests, 0);
    // Both levels of the cross-fade pair are resident at the end.
    assert_eq!(residence_levels(&state, 7), vec![0, 1]);
    assert_eq!(state.display_level(7), Some(1));
}

#[test]
fn transition_budget_clips_switches_and_counts_deferrals() {
    let clusters: Vec<HlodStreamingCluster> =
        [10_u64, 20, 30, 40].into_iter().map(streaming).collect();
    let mut state = HlodStreamingState::new();
    for cluster in &clusters {
        state.insert_ready(cluster, 0).unwrap();
        state.insert_ready(cluster, 2).unwrap();
    }
    let selector = selector_with(
        HlodStreamingBudget::new(16, 1, 64, 1_000),
        HlodAdmission::Defer,
    );

    let plan = selector
        .plan(0, view_at(210), &clusters, &mut state)
        .unwrap();
    assert_eq!(plan.switches().count(), 1, "budget is one switch per frame");
    let switched = plan.switches().next().copied();
    // All four are equidistant, so stable identity order decides.
    assert_eq!(switched.map(|decision| decision.cluster_id), Some(10));
    assert_eq!(plan.deferrals.transitions, 3);
    assert_eq!(plan.deferrals.total(), 3);

    for decision in &plan.selections {
        if decision.cluster_id == 10 {
            continue;
        }
        assert_eq!(
            decision.reason,
            HlodDecisionReason::TransitionBudget { target: 2 }
        );
        assert_eq!(
            decision.from_level,
            Some(0),
            "deferred cluster keeps display"
        );
        assert_eq!(decision.to_level, Some(0));
    }
    assert_eq!(state.display_level(10), Some(2));

    // The budget defers instead of dropping: one switch per frame converges.
    let mut total = plan.switches().count();
    for tick in 1..4 {
        let plan = selector
            .plan(tick, view_at(210), &clusters, &mut state)
            .unwrap();
        let switches = plan.switches().count();
        assert!(switches <= 1, "frame {tick} committed {switches} switches");
        total += switches;
    }
    assert_eq!(total, 4);
    for cluster in &clusters {
        assert_eq!(state.display_level(cluster.id()), Some(2));
    }
}

#[test]
fn downgrade_never_opens_a_residency_gap() {
    let clusters = vec![streaming(3)];
    let mut state = HlodStreamingState::new();
    state.insert_ready(&clusters[0], 0).unwrap();
    let selector = selector();

    // Frame 0: the jump is seen, level 2 is not resident, level 0 must stay.
    let plan = selector
        .plan(0, view_at(210), &clusters, &mut state)
        .unwrap();
    assert_eq!(
        plan.selections[0].reason,
        HlodDecisionReason::AwaitingAsset { target: 2 }
    );
    assert_eq!(state.display_level(3), Some(0));
    assert!(state
        .cluster(3)
        .is_some_and(HlodClusterResidency::has_ready));
    assert_eq!(plan.requests.len(), 1);
    assert_eq!(plan.requests[0].kind, HlodRequestKind::Load);
    assert_eq!(plan.requests[0].level, 2);
    assert_eq!(
        state.cluster(3).and_then(|residency| residency.state_of(2)),
        Some(HlodAssetState::Requested)
    );

    // Frame 1: the outstanding load is a placeholder, so it is neither repeated
    // nor replaced by a release of level 0.
    let plan = selector
        .plan(1, view_at(210), &clusters, &mut state)
        .unwrap();
    assert!(plan.requests.is_empty());
    assert_eq!(state.display_level(3), Some(0));
    assert!(state
        .cluster(3)
        .is_some_and(HlodClusterResidency::has_ready));

    // Frame 2: completion arrives, the switch commits, only now is 0 released.
    state.mark_ready(&clusters[0], 2).unwrap();
    let plan = selector
        .plan(2, view_at(210), &clusters, &mut state)
        .unwrap();
    assert_eq!(
        plan.selections[0].reason,
        HlodDecisionReason::Switched {
            from: Some(0),
            to: 2,
            direction: HlodSwitchDirection::Coarsen,
        }
    );
    assert_eq!(state.display_level(3), Some(2));
    assert_eq!(plan.requests.len(), 1);
    assert_eq!(plan.requests[0].kind, HlodRequestKind::Release);
    assert_eq!(plan.requests[0].level, 0);
    assert!(state
        .cluster(3)
        .is_some_and(HlodClusterResidency::has_ready));
    assert_eq!(residence_levels(&state, 3), vec![2]);
    assert_eq!(
        state.cluster(3).and_then(|residency| residency.state_of(2)),
        Some(HlodAssetState::Ready)
    );
}

#[test]
fn steady_state_requests_an_asset_exactly_once() {
    let clusters = vec![streaming(5)];
    let mut state = HlodStreamingState::new();
    let selector = selector();

    let mut loads = 0_usize;
    for tick in 0..10 {
        let plan = selector
            .plan(tick, view_at(0), &clusters, &mut state)
            .unwrap();
        loads += kind_count(&plan, HlodRequestKind::Load);
        assert_eq!(plan.requests.len(), usize::from(tick == 0));
        // A requested level is never displayed, so the first frame cannot switch.
        assert_eq!(state.display_level(5), None);
        assert_eq!(
            plan.selections[0].reason,
            HlodDecisionReason::AwaitingAsset { target: 0 }
        );
    }
    assert_eq!(loads, 1, "ten identical frames must not repeat the request");

    // One completion later the level becomes displayable; from then on the pass
    // is silent.
    state.mark_ready(&clusters[0], 0).unwrap();
    let plan = selector
        .plan(10, view_at(0), &clusters, &mut state)
        .unwrap();
    assert_eq!(
        plan.selections[0].reason,
        HlodDecisionReason::Switched {
            from: None,
            to: 0,
            direction: HlodSwitchDirection::Initialize,
        }
    );
    assert_eq!(state.display_level(5), Some(0));
    for tick in 11..20 {
        let plan = selector
            .plan(tick, view_at(0), &clusters, &mut state)
            .unwrap();
        assert!(plan.requests.is_empty(), "frame {tick} re-issued a request");
        assert_eq!(plan.selections[0].reason, HlodDecisionReason::Stable);
        assert_eq!(state.display_level(5), Some(0));
    }
}

#[test]
fn every_budget_rejects_one_less_without_partial_state() {
    // Cluster count is a structural limit: it rejects before anything is derived.
    let two = vec![streaming(1), streaming(2)];
    let mut state = HlodStreamingState::new();
    let before = state.clone();
    let error = selector_with(
        HlodStreamingBudget::new(1, 16, 64, 1_000),
        HlodAdmission::Defer,
    )
    .plan(0, view_at(0), &two, &mut state)
    .unwrap_err();
    assert_eq!(
        error,
        HlodStreamingError::CountBudgetExceeded {
            kind: HlodStreamingBudgetKind::Clusters,
            required: 2,
            limit: 1,
        }
    );
    assert_eq!(state, before);

    // Transition budget: two ready switches, room for one.
    let mut state = HlodStreamingState::new();
    for cluster in &two {
        state.insert_ready(cluster, 0).unwrap();
        state.insert_ready(cluster, 2).unwrap();
    }
    let before = state.clone();
    let error = selector_with(
        HlodStreamingBudget::new(16, 1, 64, 1_000),
        HlodAdmission::Strict,
    )
    .plan(0, view_at(210), &two, &mut state)
    .unwrap_err();
    assert_eq!(
        error,
        HlodStreamingError::Deferred {
            kind: HlodStreamingBudgetKind::Transitions,
        }
    );
    assert_eq!(state, before, "a rejected pass must not commit");

    // Request budget: two loads, room for one.
    let mut state = HlodStreamingState::new();
    let before = state.clone();
    let error = selector_with(
        HlodStreamingBudget::new(16, 16, 1, 1_000),
        HlodAdmission::Strict,
    )
    .plan(0, view_at(0), &two, &mut state)
    .unwrap_err();
    assert_eq!(
        error,
        HlodStreamingError::Deferred {
            kind: HlodStreamingBudgetKind::Requests,
        }
    );
    assert_eq!(state, before);

    // Work budget: two loads of four work units, room for seven.
    let mut state = HlodStreamingState::new();
    let before = state.clone();
    let error = selector_with(
        HlodStreamingBudget::new(16, 16, 64, 7),
        HlodAdmission::Strict,
    )
    .plan(0, view_at(0), &two, &mut state)
    .unwrap_err();
    assert_eq!(
        error,
        HlodStreamingError::Deferred {
            kind: HlodStreamingBudgetKind::Work,
        }
    );
    assert_eq!(state, before);

    // Deferring mode: the same three limits clip exactly one unit each and leave
    // no half-materialized cluster behind.
    let mut state = HlodStreamingState::new();
    let plan = selector_with(
        HlodStreamingBudget::new(16, 16, 1, 1_000),
        HlodAdmission::Defer,
    )
    .plan(0, view_at(0), &two, &mut state)
    .unwrap();
    assert_eq!(plan.requests.len(), 1);
    assert_eq!(plan.deferrals.requests, 1);
    assert_eq!(plan.deferrals.transitions, 0);
    let clipped = plan
        .selections
        .iter()
        .find(|decision| decision.cluster_id == 2)
        .copied();
    assert_eq!(
        clipped.map(|decision| decision.reason),
        Some(HlodDecisionReason::AwaitingAsset { target: 0 })
    );
    assert_eq!(clipped.and_then(|decision| decision.from_level), None);
    assert_eq!(clipped.and_then(|decision| decision.to_level), None);
    assert!(
        residence_levels(&state, 2).is_empty(),
        "a clipped cluster must not hold a requested slot"
    );

    let mut state = HlodStreamingState::new();
    let plan = selector_with(
        HlodStreamingBudget::new(16, 16, 64, 7),
        HlodAdmission::Defer,
    )
    .plan(0, view_at(0), &two, &mut state)
    .unwrap();
    assert_eq!(kind_count(&plan, HlodRequestKind::Load), 1);
    assert_eq!(plan.work_used, 4);
    assert_eq!(plan.deferrals.work, 1);
    assert!(residence_levels(&state, 2).is_empty());

    let mut state = HlodStreamingState::new();
    for cluster in &two {
        state.insert_ready(cluster, 0).unwrap();
        state.insert_ready(cluster, 2).unwrap();
    }
    let plan = selector_with(
        HlodStreamingBudget::new(16, 1, 64, 1_000),
        HlodAdmission::Defer,
    )
    .plan(0, view_at(210), &two, &mut state)
    .unwrap();
    assert_eq!(plan.switches().count(), 1);
    assert_eq!(plan.deferrals.transitions, 1);
    assert_eq!(state.display_level(2), Some(0));
}

#[test]
fn cluster_order_and_replay_are_bit_identical() {
    let specs = [
        (10_u64, 0_i32),
        (20, 40),
        (30, 95),
        (40, 130),
        (50, 205),
        (60, 260),
    ];
    let clusters: Vec<HlodStreamingCluster> = specs
        .iter()
        .map(|(cluster_id, offset)| streaming_at(*cluster_id, [*offset, 0, 0]))
        .collect();
    let selector = HlodStreamingSelector::new(HlodStreamingConfig::new(
        budget(),
        20,
        CROSSFADE_GRACE,
        PREFETCH_GRACE,
    ))
    .unwrap();

    let warmed = |clusters: &[HlodStreamingCluster]| {
        let mut state = HlodStreamingState::new();
        for cluster in clusters {
            state.insert_ready(cluster, 0).unwrap();
        }
        state
    };
    let mut forward_state = warmed(&clusters);
    let mut reversed_state = warmed(&clusters);
    let mut rotated_state = warmed(&clusters);
    let mut replay_state = warmed(&clusters);

    let mut reversed = clusters.clone();
    reversed.reverse();
    let mut rotated = clusters.clone();
    rotated.rotate_left(3);

    let forward = selector
        .plan(7, view_at(0), &clusters, &mut forward_state)
        .unwrap();
    let reversed_plan = selector
        .plan(7, view_at(0), &reversed, &mut reversed_state)
        .unwrap();
    let rotated_plan = selector
        .plan(7, view_at(0), &rotated, &mut rotated_state)
        .unwrap();
    let replay = selector
        .plan(7, view_at(0), &clusters, &mut replay_state)
        .unwrap();

    assert_eq!(
        forward, reversed_plan,
        "reversing the table changed the plan"
    );
    assert_eq!(forward, rotated_plan, "rotating the table changed the plan");
    assert_eq!(forward, replay, "replay changed the plan");
    assert_eq!(forward.digest(), reversed_plan.digest());
    assert_eq!(forward.digest(), rotated_plan.digest());
    assert_eq!(forward.digest(), replay.digest());
    assert_eq!(forward_state, reversed_state);
    assert_eq!(forward_state, rotated_state);
    assert_eq!(forward_state, replay_state);
    // The selections themselves are ordered by stable identity, not by input.
    let ids: Vec<u64> = forward
        .selections
        .iter()
        .map(|decision| decision.cluster_id)
        .collect();
    assert_eq!(ids, vec![10, 20, 30, 40, 50, 60]);
    // The window exercises both speculative and cross-fade requests.
    assert!(forward.requests.iter().any(|request| {
        request.kind == HlodRequestKind::Load && request.urgency == HlodUrgency::Prefetch
    }));
}

#[test]
fn band_placeholder_is_requested_once_and_never_released() {
    let clusters = vec![streaming(9)];
    let mut state = HlodStreamingState::new();
    state.insert_ready(&clusters[0], 0).unwrap();
    let selector = selector();

    let plan = selector
        .plan(4, view_at(105), &clusters, &mut state)
        .unwrap();
    let decision = plan.selections[0];
    assert_eq!(decision.candidate_level, 1);
    assert_eq!(decision.target_level, 0);
    assert_eq!(
        decision.reason,
        HlodDecisionReason::Hysteresis { candidate: 1 }
    );
    assert_eq!(plan.requests.len(), 1);
    let request = plan.requests[0];
    assert_eq!(request.kind, HlodRequestKind::Load);
    assert_eq!(request.level, 1);
    assert_eq!(request.asset_key, 901);
    assert_eq!(request.urgency, HlodUrgency::Crossfade);
    assert_eq!(request.priority(), 2);
    assert_eq!(request.deadline_tick, 4 + CROSSFADE_GRACE);
    assert_eq!(request.work, 2);

    // The placeholder is occupancy: later frames neither repeat nor free it.
    for tick in 5..10 {
        let plan = selector
            .plan(tick, view_at(105), &clusters, &mut state)
            .unwrap();
        assert!(plan.requests.is_empty(), "frame {tick} touched the asset");
        assert_eq!(
            state.cluster(9).and_then(|residency| residency.state_of(1)),
            Some(HlodAssetState::Requested)
        );
        assert_eq!(state.display_level(9), Some(0));
        assert_eq!(
            plan.selections[0].reason,
            HlodDecisionReason::Hysteresis { candidate: 1 }
        );
    }
}

#[test]
fn requests_are_ordered_by_priority_then_distance() {
    let fresh = streaming_at(2, [0, 0, 0]);
    let near = streaming_at(1, [185, 0, 0]);
    let clusters = vec![near.clone(), fresh.clone()];
    let mut state = HlodStreamingState::new();
    state.insert_ready(&near, 0).unwrap();
    let selector = HlodStreamingSelector::new(HlodStreamingConfig::new(
        budget(),
        20,
        CROSSFADE_GRACE,
        PREFETCH_GRACE,
    ))
    .unwrap();

    let plan = selector.plan(3, view_at(0), &clusters, &mut state).unwrap();
    let summary: Vec<(u64, u32, HlodUrgency, u8, u64)> = plan
        .requests
        .iter()
        .map(|request| {
            (
                request.cluster_id,
                request.level,
                request.urgency,
                request.priority(),
                request.deadline_tick,
            )
        })
        .collect();
    assert_eq!(
        summary,
        vec![
            // Nothing is resident, so the bootstrap load is critical and due now.
            (2, 0, HlodUrgency::Critical, 3, 3),
            // A cross-fade load is due after the cross-fade grace.
            (1, 1, HlodUrgency::Crossfade, 2, 3 + CROSSFADE_GRACE),
            // The speculative prefetch is last and slackest.
            (1, 2, HlodUrgency::Prefetch, 1, 3 + PREFETCH_GRACE),
        ]
    );
    assert_eq!(plan.work_used, 4 + 2 + 1);
    assert_eq!(plan.deferrals.total(), 0);
}

#[test]
fn cluster_decisions_are_addressable_by_identity() {
    let clusters = vec![streaming(4), streaming(8)];
    let mut state = HlodStreamingState::new();
    state.insert_ready(&clusters[1], 2).unwrap();
    let selector = selector();

    let plan = selector.plan(0, view_at(0), &clusters, &mut state).unwrap();
    let first: &HlodClusterDecision = &plan.selections[0];
    assert_eq!(first.cluster_id, 4);
    assert_eq!(plan.deferrals.of(HlodStreamingBudgetKind::Clusters), 0);
    assert_eq!(plan.deferrals.of(HlodStreamingBudgetKind::Work), 0);
    assert_eq!(residence_levels(&state, 4), vec![0]);
    assert_eq!(state.display_level(4), None);
    assert_eq!(
        state
            .cluster(4)
            .map(|residency| residency.residence().len()),
        Some(1),
        "the bootstrap request occupies exactly one slot"
    );
    // The warm-started cluster is displayed at its seeded level.
    assert_eq!(state.display_level(8), Some(2));
}
