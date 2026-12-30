//! Firewall evidence: the three layers compose in the documented order, an
//! over-limit plan is dropped whole and demands a resync, and an amplification
//! refusal never consumes rate allowance (nor the reverse).

use super::*;

use alloc::vec::Vec;

use crate::admission::ConnectionBudgetKind;
use crate::amplification::{AmplificationError, AmplificationRefusal};

const A: SessionId = SessionId(11);
const B: SessionId = SessionId(12);
const C: SessionId = SessionId(13);

fn budget() -> ConnectionBudget {
    ConnectionBudget::new(2, 4, 2048, 8192)
}

fn rate_policy() -> RateLimitPolicy {
    RateLimitPolicy::new(
        TickQuota::new(8192, 16, 8),
        TickQuota::new(8192 * 2, 32, 16),
    )
}

fn firewall() -> ReplicationFirewall {
    ReplicationFirewall::new(budget(), rate_policy()).unwrap()
}

#[test]
fn all_three_layers_are_armed_when_a_connection_opens() {
    let mut firewall = firewall();
    assert_eq!(firewall.open(A), Ok(()));
    assert_eq!(firewall.stats().opened(), 1);
    assert!(firewall.guard(A).is_some());
    assert_eq!(firewall.limiter().len(), 1);
    assert_eq!(firewall.ledger().len(), 1);
    // The default policies are the recommended per-class ones.
    assert_eq!(
        firewall.amplification_policy(ResponseClass::Resync),
        AmplificationPolicy::DEFAULT_RESYNC
    );
    assert_eq!(
        firewall.amplification_policy(ResponseClass::ChunkRetransmit),
        AmplificationPolicy::DEFAULT_RETRANSMIT
    );
    assert_eq!(
        firewall.amplification_policy(ResponseClass::AoiFullSnapshot),
        AmplificationPolicy::DEFAULT_AOI_SNAPSHOT
    );
    assert_eq!(firewall.over_limit_action(), OVER_LIMIT_ACTION);
}

#[test]
fn the_amplification_ratio_holds_end_to_end() {
    let mut firewall = firewall();
    firewall.open(A).unwrap();
    firewall.begin_tick(1).unwrap();
    // A 100-byte resync request earns 32:1 credit, i.e. 3200 response bytes.
    assert_eq!(
        firewall.note_request(A, ResponseClass::Resync, 100),
        Ok(3200)
    );
    // Exactly the credit is admitted.
    assert_eq!(
        firewall.admit_plan(A, ResponseClass::Resync, 3200, 1, 1),
        Ok(FirewallVerdict::Admit)
    );
    let guard = firewall.guard(A).unwrap();
    assert_eq!(guard.class_response_bytes(ResponseClass::Resync), 3200);
    // The measured ratio is 32.00x, i.e. 320_000 basis points.
    assert_eq!(guard.stats().peak_ratio_basis_points(), 320_000);
    // One more byte is refused as a whole.
    assert_eq!(
        firewall.admit_plan(A, ResponseClass::Resync, 1, 1, 1),
        Err(FirewallError::Amplification(AmplificationError::Refused {
            class: ResponseClass::Resync,
            attempted: 1,
            allowed: 0,
            reason: AmplificationRefusal::Credit,
        }))
    );
    assert_eq!(firewall.stats().amplification_refusals(), 1);
}

#[test]
fn one_byte_above_the_ratio_is_refused() {
    let mut firewall = firewall();
    firewall.open(A).unwrap();
    firewall.begin_tick(1).unwrap();
    firewall
        .note_request(A, ResponseClass::Resync, 100)
        .unwrap();
    assert_eq!(
        firewall.admit_plan(A, ResponseClass::Resync, 3201, 1, 1),
        Err(FirewallError::Amplification(AmplificationError::Refused {
            class: ResponseClass::Resync,
            attempted: 3201,
            allowed: 3200,
            reason: AmplificationRefusal::Credit,
        }))
    );
    // A refused amplification consumes neither rate allowance nor response bytes.
    assert_eq!(firewall.limiter().tick_usage(), TickQuota::ZERO);
    assert_eq!(
        firewall
            .guard(A)
            .unwrap()
            .class_response_bytes(ResponseClass::Resync),
        0
    );
    assert_eq!(firewall.stats().admitted_bytes(), 0);
}

#[test]
fn a_rate_drop_consumes_no_amplification_credit_and_requires_a_resync() {
    let mut firewall = firewall();
    firewall.open(A).unwrap();
    firewall.begin_tick(1).unwrap();
    firewall
        .note_request(A, ResponseClass::Resync, 100)
        .unwrap();
    // Spend the whole per-connection frame and chunk allowance, leaving byte
    // headroom so the next plan fails on the frame dimension.
    let cost = TickQuota::new(1000, 16, 8);
    assert_eq!(firewall.admit_frame(A, cost), Ok(FirewallVerdict::Admit));
    let guard_before = firewall
        .guard(A)
        .unwrap()
        .class_response_bytes(ResponseClass::Resync);

    // The next plan passes the amplification check (credit is untouched) but is
    // dropped by the rate layer, so it must not commit any response bytes.
    let verdict = firewall
        .admit_plan(A, ResponseClass::Resync, 100, 1, 0)
        .unwrap();
    assert_eq!(
        verdict,
        FirewallVerdict::Drop {
            scope: RateScope::Connection,
            field: RateField::Frames,
        }
    );
    assert!(verdict.requires_resync());
    assert_eq!(
        verdict.drop_reason(),
        Some((RateScope::Connection, RateField::Frames))
    );
    assert_eq!(firewall.stats().dropped(), 1);
    assert_eq!(firewall.stats().resync_required(), 1);
    assert_eq!(
        firewall
            .stats()
            .dropped_by(RateScope::Connection, RateField::Frames),
        1
    );
    assert_eq!(
        firewall
            .guard(A)
            .unwrap()
            .class_response_bytes(ResponseClass::Resync),
        guard_before,
        "a dropped frame must not consume amplification credit"
    );
}

#[test]
fn an_over_budget_plan_is_refused_whole() {
    let mut firewall = firewall();
    firewall.open(A).unwrap();
    firewall.begin_tick(1).unwrap();
    firewall
        .note_request(A, ResponseClass::AoiFullSnapshot, 1000)
        .unwrap();
    // The snapshot fits the ratio (16:1) and the burst ceiling, but not the
    // per-connection frame cap, so the rate layer drops the whole plan.
    assert_eq!(
        firewall.admit_plan(A, ResponseClass::AoiFullSnapshot, 100, 17, 0),
        Ok(FirewallVerdict::Drop {
            scope: RateScope::Connection,
            field: RateField::Frames,
        })
    );
    // Nothing was reserved for the refused plan.
    assert_eq!(firewall.limiter().tick_usage(), TickQuota::ZERO);
    assert_eq!(firewall.stats().admitted_bytes(), 0);
    assert_eq!(
        firewall
            .guard(A)
            .unwrap()
            .class_response_bytes(ResponseClass::AoiFullSnapshot),
        0
    );
    // A snapshot above the burst ceiling is an error instead, because the reply
    // cannot be truncated.
    assert_eq!(
        firewall.admit_plan(A, ResponseClass::AoiFullSnapshot, 8193, 1, 0),
        Err(FirewallError::Amplification(AmplificationError::Refused {
            class: ResponseClass::AoiFullSnapshot,
            attempted: 8193,
            allowed: 8192,
            reason: AmplificationRefusal::Burst,
        }))
    );
}

#[test]
fn the_connection_budget_rolls_back_a_partial_open() {
    let mut firewall = firewall();
    firewall.open(A).unwrap();
    firewall.open(B).unwrap();
    // The budget allows two connections; the third must leave no trace.
    assert_eq!(
        firewall.open(C),
        Err(FirewallError::Admission(AdmissionError::Rejected {
            kind: ConnectionBudgetKind::Connections,
            limit: 2,
            requested: 3,
        }))
    );
    assert_eq!(firewall.ledger().len(), 2);
    assert_eq!(firewall.limiter().len(), 2);
    assert!(firewall.guard(C).is_none());
    assert_eq!(firewall.stats().opened(), 2);
}

#[test]
fn closing_a_connection_releases_every_layer() {
    let mut firewall = firewall();
    firewall.open(A).unwrap();
    firewall.open(B).unwrap();
    firewall.reserve_chunk(A, 1000).unwrap();
    assert_eq!(firewall.ledger().global_assembly_bytes(), 1000);
    assert!(firewall.close(A));
    assert_eq!(firewall.ledger().global_assembly_bytes(), 0);
    assert_eq!(firewall.ledger().len(), 1);
    assert_eq!(firewall.limiter().len(), 1);
    assert!(firewall.guard(A).is_none());
    assert_eq!(firewall.stats().closed(), 1);
    assert!(!firewall.close(A));
    // The freed connection slot can be reused.
    firewall.open(C).unwrap();
    assert_eq!(firewall.ledger().len(), 2);
}

#[test]
fn unknown_connections_are_fail_closed_on_every_entry_point() {
    let mut firewall = firewall();
    let stats = firewall.stats();
    assert_eq!(
        firewall.note_request(A, ResponseClass::Resync, 10),
        Err(FirewallError::UnknownConnection(A))
    );
    assert_eq!(
        firewall.admit_response(A, ResponseClass::Resync, 10),
        Err(FirewallError::UnknownConnection(A))
    );
    assert_eq!(
        firewall.admit_frame(A, TickQuota::new(1, 1, 0)),
        Err(FirewallError::Rate(RateLimitError::UnknownConnection(A)))
    );
    assert_eq!(
        firewall.admit_plan(A, ResponseClass::Resync, 1, 1, 0),
        Err(FirewallError::UnknownConnection(A))
    );
    assert_eq!(
        firewall.reserve_chunk(A, 1),
        Err(FirewallError::Admission(AdmissionError::UnknownConnection(
            A
        )))
    );
    assert_eq!(
        firewall.stats(),
        stats,
        "unknown ids must not move counters"
    );
}

#[test]
fn begin_tick_must_advance_and_keeps_state_on_failure() {
    let mut firewall = firewall();
    firewall.open(A).unwrap();
    firewall.begin_tick(3).unwrap();
    firewall.admit_frame(A, TickQuota::new(10, 1, 0)).unwrap();
    let usage = firewall.limiter().tick_usage();
    let stats = firewall.stats();
    assert_eq!(
        firewall.begin_tick(3),
        Err(FirewallError::TickNotMonotonic { base: 3, tick: 3 })
    );
    assert_eq!(
        firewall.begin_tick(2),
        Err(FirewallError::TickNotMonotonic { base: 3, tick: 2 })
    );
    assert_eq!(firewall.limiter().tick_usage(), usage);
    assert_eq!(firewall.stats(), stats);
    firewall.begin_tick(4).unwrap();
    assert_eq!(firewall.limiter().tick_usage(), TickQuota::ZERO);
}

#[test]
fn chunk_reservations_share_the_admission_budget() {
    let mut firewall = firewall();
    firewall.open(A).unwrap();
    // Four chunks per connection, 2048 bytes each, 8192 bytes globally.
    for _ in 0..4 {
        firewall.reserve_chunk(A, 512).unwrap();
    }
    assert_eq!(firewall.ledger().assembly_bytes(A), Some(2048));
    assert_eq!(
        firewall.reserve_chunk(A, 1),
        Err(FirewallError::Admission(AdmissionError::Rejected {
            kind: ConnectionBudgetKind::InflightChunks,
            limit: 4,
            requested: 5,
        }))
    );
    assert!(firewall.release_chunk(A, 512));
    assert_eq!(firewall.ledger().assembly_bytes(A), Some(1536));
}

#[test]
fn two_identical_runs_produce_identical_stats() {
    let run = || {
        let mut firewall = firewall();
        let mut verdicts = Vec::new();
        for id in [A, B] {
            verdicts.push(firewall.open(id).is_ok());
        }
        for tick in 1..=4u64 {
            firewall.begin_tick(tick).unwrap();
            for id in [A, B] {
                firewall
                    .note_request(id, ResponseClass::Resync, 50)
                    .unwrap();
                verdicts.push(
                    firewall
                        .admit_plan(id, ResponseClass::Resync, 1600, 2, 1)
                        .is_ok(),
                );
                verdicts.push(
                    firewall
                        .admit_plan(id, ResponseClass::Resync, 1600, 2, 1)
                        .is_ok(),
                );
                verdicts.push(
                    firewall
                        .admit_plan(id, ResponseClass::Resync, 1, 1, 0)
                        .is_ok(),
                );
            }
        }
        (verdicts, firewall.stats())
    };
    let first = run();
    let second = run();
    assert_eq!(first, second);
    // 32:1 of 50 bytes is 1600, so each connection gets exactly one plan per
    // tick; the second and third plans are refused by the ratio.
    assert_eq!(first.1.admitted_frames(), 4 * 2 * 2);
    assert_eq!(first.1.amplification_refusals(), 4 * 2 * 2);
    assert_eq!(first.1.dropped(), 0);
}
