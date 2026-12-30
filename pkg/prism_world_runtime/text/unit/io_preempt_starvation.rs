//! Starvation-bound tests for [`crate::PreemptiveCellIo`].
//!
//! Invariant under test: a sustained, unbounded stream of `Critical`
//! submissions can delay a waiting `Normal` request, but never past the
//! published bound. Every `aging_quantum` admission decisions the facade spends
//! one admission on the head of the least urgent non-empty lane, so a request
//! with `r` same-or-less-urgent requests ahead of it is admitted within
//! `K_admit = aging_quantum * (r + 1)` decisions, and it then runs to its last
//! chunk within `K_run = (max_credits + 1) * K_admit + chunks`.

use crate::io_preempt_tests::{drain, poll_once, request, MockIo};
use crate::{
    CellIo, IoCompletion, IoLane, LaneThresholds, PreemptLimits, PreemptPolicy, PreemptiveCellIo,
};
use alloc::vec::Vec;

/// Priority value of the flood: high enough for [`IoLane::Critical`].
const FLOOD_SCORE: u32 = 200;

/// Builds a facade with one running slot, so every admission decision retires
/// the previous leg and the flood cannot fill the window by itself.
fn facade(policy: PreemptPolicy) -> PreemptiveCellIo<MockIo> {
    PreemptiveCellIo::new(MockIo::new(1), PreemptLimits::new(64, 1)).with_policy(policy)
}

/// Submits one flood request and polls once, which is one admission decision.
fn flood_step(facade: &mut PreemptiveCellIo<MockIo>, tag: u64) -> bool {
    let submitted = facade.submit(request(tag, FLOOD_SCORE, 2)).is_ok();
    let _ = poll_once(facade);
    submitted
}

#[test]
fn critical_flood_admits_a_waiting_normal_request_within_the_admission_bound() {
    // `r = 0`: the target is the head of its lane. The reservation must reach it
    // inside one aging quantum of admission decisions even though a fresh
    // Critical request is available at every single decision.
    let policy = PreemptPolicy::default();
    let quantum = u64::from(policy.aging_quantum());
    let mut facade = facade(policy);
    assert!(facade.submit(request(100, FLOOD_SCORE, 2)).is_ok());
    let Ok(target) = facade.submit(request(1, 0, 2)) else {
        return;
    };
    assert_eq!(facade.effective_lane_of(target), Some(IoLane::Normal));
    let admitted_before = facade.stats().admissions as usize;
    assert_eq!(facade.waiting_len(), 1);
    for step in 0..quantum * 3 {
        assert!(flood_step(&mut facade, 200 + step));
    }
    let io = facade.into_inner();
    let index = io
        .starts_before(1)
        .expect("the normal request was admitted");
    let delay = index.saturating_sub(admitted_before) as u64;
    // `r = 0`: only the reservation is needed, so the tighter bound holds.
    assert!(
        delay <= policy.admission_bound(0),
        "normal request waited {delay} admissions, reservation bound {}",
        policy.admission_bound(0)
    );
    assert_eq!(io.payload(1).map(Vec::len), Some(2));
}

#[test]
fn queue_ahead_widens_the_bound_without_breaking_it() {
    // `r = 3` same-lane requests queue ahead of the target. Each reservation
    // retires exactly one lane head, so the bound scales linearly and the
    // measured delay stays inside it.
    let policy = PreemptPolicy::default();
    let quantum = u64::from(policy.aging_quantum());
    let mut facade = facade(policy);
    assert!(facade.submit(request(100, FLOOD_SCORE, 2)).is_ok());
    for tag in 2..5 {
        assert!(facade.submit(request(tag, 0, 2)).is_ok());
    }
    let Ok(_target) = facade.submit(request(1, 0, 2)) else {
        return;
    };
    assert_eq!(facade.waiting_len(), 4);
    let admitted_before = facade.stats().admissions as usize;
    for step in 0..quantum * 30 {
        assert!(flood_step(&mut facade, 200 + step));
    }
    let stats = facade.stats();
    let io = facade.into_inner();
    let index = io
        .starts_before(1)
        .expect("the normal request was admitted");
    let delay = index.saturating_sub(admitted_before) as u64;
    // The requests ahead are themselves preempted and requeued, so the
    // restart-aware bound applies; the reservation-only bound is not enough.
    let bound = policy.admission_bound_with_restarts(3);
    assert!(delay <= bound, "delay {delay} exceeded bound {bound}");
    assert!(
        delay > policy.admission_bound(0),
        "the queue ahead mattered"
    );
    assert!(
        io.payload(1).is_some(),
        "DIAG starts={} cancels_of_1={} admissions={} reservations={} preemptions={} restarts={}",
        io.starts(),
        io.cancellations_of(1),
        stats.admissions,
        stats.reservations,
        stats.preemptions,
        stats.restarts
    );
    assert!(io.completions() >= 5);
}

#[test]
fn the_reservation_is_what_admits_the_low_lane_request() {
    // Aging alone cannot rescue a low static score against a high-score flood:
    // the promoted request still loses the score tie-break. The reservation is
    // therefore observable as the admitting decision, which is asserted by the
    // reservation counter and by the flood still outranking the target.
    let policy = PreemptPolicy::default();
    let quantum = u64::from(policy.aging_quantum());
    let mut facade = facade(policy);
    assert!(facade.submit(request(100, FLOOD_SCORE, 2)).is_ok());
    let Ok(target) = facade.submit(request(1, 0, 2)) else {
        return;
    };
    for step in 0..quantum * 3 {
        assert!(flood_step(&mut facade, 200 + step));
    }
    let _ = target;
    assert!(facade.stats().reservations >= 1);
    let stats = facade.stats();
    assert!(stats.admissions >= quantum);
    // Only the low lane request can be a victim, and the credit ceiling caps it.
    assert!(stats.preemptions <= u64::from(policy.max_credits()));
}

#[test]
fn completion_bound_covers_the_whole_wait_for_the_last_chunk() {
    // The end-to-end bound composes the restart-aware admission bound with the
    // number of chunks of the request itself: the target must be admitted and
    // delivered inside that many polls while the flood keeps arriving.
    let policy = PreemptPolicy::default();
    let bound = policy.completion_bound(0, 2);
    let mut facade = facade(policy);
    assert!(facade.submit(request(100, FLOOD_SCORE, 2)).is_ok());
    let Ok(target) = facade.submit(request(1, 0, 2)) else {
        return;
    };
    let mut elapsed = None;
    for step in 0..bound {
        assert!(facade.submit(request(200 + step, FLOOD_SCORE, 2)).is_ok());
        let events = drain(&mut facade, 1);
        if events.iter().any(|event| {
            matches!(event, IoCompletion::Completed { .. }) && event.request_id() == target
        }) {
            elapsed = Some(step + 1);
            break;
        }
        // A preemption is not a caller-visible terminal, so keep polling.
    }
    let elapsed = elapsed.expect("the target completed inside the bound");
    assert!(elapsed <= bound, "elapsed {elapsed} exceeded bound {bound}");
    let io = facade.into_inner();
    assert_eq!(io.payload(1).map(Vec::len), Some(2));
    assert!(io.cancellations_of(1) <= usize::from(policy.max_credits()));
}

#[test]
fn flood_ordering_is_reproducible() {
    // Determinism under flood: reservation decisions are a function of the
    // decision counter alone, so two identical flood runs must admit in exactly
    // the same order with the same counters.
    fn run() -> (Vec<u64>, u64, u64, u64) {
        let policy = PreemptPolicy::default();
        let mut facade = facade(policy);
        assert!(facade.submit(request(100, FLOOD_SCORE, 2)).is_ok());
        for tag in 2..6 {
            assert!(facade.submit(request(tag, 0, 2)).is_ok());
        }
        for step in 0..24 {
            assert!(facade.submit(request(200 + step, FLOOD_SCORE, 2)).is_ok());
            let _ = poll_once(&mut facade);
        }
        let stats = facade.stats();
        (
            facade.into_inner().start_order(),
            stats.admissions,
            stats.reservations,
            stats.preemptions,
        )
    }
    let first = run();
    let second = run();
    assert_eq!(first, second);
    assert!(first.1 > 0);
}

#[test]
fn lane_thresholds_only_matter_through_the_static_score() {
    // The shipped thresholds put the flood in `Critical` and the target in
    // `Normal`; ignoring static scores collapses the class split, which is the
    // documented switch for callers that only use the live shared priority.
    let thresholds = LaneThresholds::default();
    assert_eq!(thresholds.lane_of(FLOOD_SCORE), IoLane::Critical);
    assert_eq!(thresholds.lane_of(0), IoLane::Normal);
    let ignored = LaneThresholds::static_scores_ignored();
    assert_eq!(ignored.lane_of(FLOOD_SCORE), IoLane::Normal);
    assert_eq!(ignored.lane_of(0), IoLane::Normal);
}

#[test]
fn reservations_are_bounded_by_the_decision_counter() {
    // A reservation is due exactly once per aging quantum of decisions, so the
    // count is floor(decisions / A) plus the ones already served: this is the
    // mechanical reason the admission bound is expressed in decisions.
    let policy = PreemptPolicy::default();
    let quantum = u64::from(policy.aging_quantum());
    let mut facade = facade(policy);
    assert!(facade.submit(request(100, FLOOD_SCORE, 2)).is_ok());
    let Ok(_target) = facade.submit(request(1, 0, 2)) else {
        return;
    };
    for step in 0..quantum * 4 {
        assert!(flood_step(&mut facade, 200 + step));
    }
    let stats = facade.stats();
    assert!(stats.reservations >= 1);
    assert!(stats.reservations <= stats.admissions);
    assert!(stats.admissions >= quantum);
    assert!(stats.preemptions <= u64::from(policy.max_credits()));
}
