//! Anti-amplification evidence: ratio credit, burst and tick ceilings, and the
//! "one byte over the ratio is refused" boundary.

use super::*;

use alloc::vec::Vec;

const REQUEST: usize = 100;

fn resync_guard() -> AmplificationGuard {
    AmplificationGuard::new(AmplificationPolicy::DEFAULT_RESYNC).unwrap()
}

#[test]
fn credit_is_the_ratio_times_the_request_bytes() {
    let policy = AmplificationPolicy::DEFAULT_RESYNC;
    assert_eq!(policy.numerator(), 32);
    assert_eq!(policy.denominator(), 1);
    assert_eq!(policy.credit_for(REQUEST as u64), 32 * REQUEST);
    assert_eq!(policy.credit_for(0), 0);
    // Saturating arithmetic: a huge inbound count must not wrap.
    assert_eq!(policy.credit_for(u64::MAX), usize::MAX);
}

#[test]
fn ratio_boundary_admits_exactly_the_limit_and_refuses_one_more_byte() {
    let mut guard = resync_guard();
    assert_eq!(
        guard.note_request(ResponseClass::Resync, REQUEST).unwrap(),
        32 * REQUEST
    );

    // 3199 bytes leaves exactly one byte of credit.
    assert_eq!(guard.admit(ResponseClass::Resync, 3199), Ok(()));
    assert_eq!(guard.remaining(ResponseClass::Resync), 1);
    assert_eq!(guard.admit(ResponseClass::Resync, 1), Ok(()));
    assert_eq!(guard.remaining(ResponseClass::Resync), 0);

    // The ratio itself is the hard edge: one more byte is refused whole.
    let refused = guard.admit(ResponseClass::Resync, 1);
    assert_eq!(
        refused,
        Err(AmplificationError::Refused {
            class: ResponseClass::Resync,
            attempted: 1,
            allowed: 0,
            reason: AmplificationRefusal::Credit,
        })
    );
    assert_eq!(guard.stats().rejected_credit(), 1);
    assert_eq!(guard.stats().response_bytes(), 3200);
}

#[test]
fn one_byte_over_the_ratio_is_refused_and_nothing_is_reserved() {
    let mut guard = resync_guard();
    guard.note_request(ResponseClass::Resync, REQUEST).unwrap();
    let before = guard.stats();
    let refused = guard.admit(ResponseClass::Resync, 32 * REQUEST + 1);
    assert_eq!(
        refused,
        Err(AmplificationError::Refused {
            class: ResponseClass::Resync,
            attempted: 3201,
            allowed: 3200,
            reason: AmplificationRefusal::Credit,
        })
    );
    assert_eq!(guard.stats().response_bytes(), 0);
    assert_eq!(guard.stats().responses(), 0);
    assert_eq!(guard.stats().rejected(), before.rejected() + 1);
    // The whole allowance is still available: a refusal does not partially
    // consume credit.
    assert_eq!(guard.admit(ResponseClass::Resync, 3200), Ok(()));
}

#[test]
fn lowering_the_numerator_by_one_rejects_the_same_response() {
    let strict = AmplificationPolicy::new(31, 1, 8 * 1024, 64 * 1024);
    let mut guard = AmplificationGuard::new(strict).unwrap();
    guard.note_request(ResponseClass::Resync, REQUEST).unwrap();
    assert_eq!(strict.credit_for(REQUEST as u64), 3100);
    assert_eq!(
        guard.admit(ResponseClass::Resync, 3200),
        Err(AmplificationError::Refused {
            class: ResponseClass::Resync,
            attempted: 3200,
            allowed: 3100,
            reason: AmplificationRefusal::Credit,
        })
    );
    assert_eq!(guard.admit(ResponseClass::Resync, 3100), Ok(()));
}

#[test]
fn burst_ceiling_binds_before_the_ratio() {
    let policy = AmplificationPolicy::new(32, 1, 1024, 64 * 1024);
    let mut guard = AmplificationGuard::new(policy).unwrap();
    guard.note_request(ResponseClass::Resync, REQUEST).unwrap();
    assert_eq!(
        guard.admit(ResponseClass::Resync, 1025),
        Err(AmplificationError::Refused {
            class: ResponseClass::Resync,
            attempted: 1025,
            allowed: 1024,
            reason: AmplificationRefusal::Burst,
        })
    );
    assert_eq!(guard.admit(ResponseClass::Resync, 1024), Ok(()));
    assert_eq!(
        guard.admit(ResponseClass::Resync, 1),
        Err(AmplificationError::Refused {
            class: ResponseClass::Resync,
            attempted: 1,
            allowed: 0,
            reason: AmplificationRefusal::Burst,
        })
    );
    assert_eq!(guard.stats().rejected_burst(), 2);
}

#[test]
fn a_new_request_reopens_the_burst_window() {
    let policy = AmplificationPolicy::new(32, 1, 1024, 64 * 1024);
    let mut guard = AmplificationGuard::new(policy).unwrap();
    guard.note_request(ResponseClass::Resync, REQUEST).unwrap();
    assert_eq!(guard.admit(ResponseClass::Resync, 1024), Ok(()));
    assert_eq!(guard.remaining(ResponseClass::Resync), 0);
    // A second request earns more credit and resets the burst counter.
    assert_eq!(
        guard.note_request(ResponseClass::Resync, REQUEST).unwrap(),
        1024
    );
    assert_eq!(guard.admit(ResponseClass::Resync, 1024), Ok(()));
    assert_eq!(guard.stats().response_bytes(), 2048);
}

#[test]
fn tick_ceiling_binds_across_requests() {
    let policy = AmplificationPolicy::new(32, 1, 2048, 4096);
    let mut guard = AmplificationGuard::new(policy).unwrap();
    guard.note_request(ResponseClass::Resync, REQUEST).unwrap();
    assert_eq!(guard.admit(ResponseClass::Resync, 2048), Ok(()));
    guard.note_request(ResponseClass::Resync, REQUEST).unwrap();
    assert_eq!(guard.admit(ResponseClass::Resync, 2048), Ok(()));
    guard.note_request(ResponseClass::Resync, REQUEST).unwrap();
    assert_eq!(
        guard.admit(ResponseClass::Resync, 1),
        Err(AmplificationError::Refused {
            class: ResponseClass::Resync,
            attempted: 1,
            allowed: 0,
            reason: AmplificationRefusal::TickCeiling,
        })
    );
    assert_eq!(guard.stats().rejected_tick_ceiling(), 1);
    // The next tick restores the tick headroom; credit is per-lifetime.
    guard.begin_tick(1).unwrap();
    assert_eq!(guard.admit(ResponseClass::Resync, 2048), Ok(()));
}

#[test]
fn classes_are_accounted_separately() {
    let mut guard = AmplificationGuard::new_per_class([
        AmplificationPolicy::DEFAULT_RESYNC,
        AmplificationPolicy::DEFAULT_RETRANSMIT,
        AmplificationPolicy::DEFAULT_AOI_SNAPSHOT,
    ])
    .unwrap();
    guard.note_request(ResponseClass::Resync, REQUEST).unwrap();
    // Retransmit has no credit of its own yet: the resync request must not pay
    // for it, otherwise one cheap request would fund every response class.
    assert_eq!(
        guard.admit(ResponseClass::ChunkRetransmit, 1),
        Err(AmplificationError::Refused {
            class: ResponseClass::ChunkRetransmit,
            attempted: 1,
            allowed: 0,
            reason: AmplificationRefusal::Credit,
        })
    );
    assert_eq!(guard.class_response_bytes(ResponseClass::Resync), 0);
    assert_eq!(
        guard.stats().rejected_for(ResponseClass::ChunkRetransmit),
        1
    );
    assert_eq!(guard.stats().rejected_for(ResponseClass::Resync), 0);
}

#[test]
fn peak_ratio_is_reported_in_basis_points() {
    let mut guard = resync_guard();
    guard.note_request(ResponseClass::Resync, REQUEST).unwrap();
    guard.admit(ResponseClass::Resync, 3200).unwrap();
    // 3200 / 100 == 32.0 == 320_000 basis points.
    assert_eq!(guard.stats().peak_ratio_basis_points(), 320_000);
    assert_eq!(ratio_basis_points(3_200, 100), 320_000);
    assert_eq!(ratio_basis_points(0, 100), 0);
    assert_eq!(ratio_basis_points(1, 0), u32::MAX);
    assert_eq!(ratio_basis_points(0, 0), 0);
}

#[test]
fn tick_must_advance_and_refusal_leaves_every_counter_alone() {
    let mut guard = resync_guard();
    guard.begin_tick(10).unwrap();
    guard.note_request(ResponseClass::Resync, REQUEST).unwrap();
    let stats = guard.stats();
    assert_eq!(
        guard.begin_tick(9),
        Err(AmplificationError::TickNotMonotonic { base: 10, tick: 9 })
    );
    assert_eq!(guard.tick(), 10);
    assert_eq!(guard.stats(), stats);
    // Advancing to the current tick is not an advance.
    assert_eq!(
        guard.begin_tick(10),
        Err(AmplificationError::TickNotMonotonic { base: 10, tick: 10 })
    );
    assert_eq!(guard.begin_tick(11), Ok(()));
}

#[test]
fn policy_validation_rejects_degenerate_ratios_and_ceilings() {
    assert_eq!(
        AmplificationPolicy::new(0, 1, 1, 1).validate(),
        Err(AmplificationPolicyError::ZeroNumerator)
    );
    assert_eq!(
        AmplificationPolicy::new(1, 0, 1, 1).validate(),
        Err(AmplificationPolicyError::ZeroDenominator)
    );
    assert_eq!(
        AmplificationPolicy::new(1, 1, 0, 1).validate(),
        Err(AmplificationPolicyError::ZeroBurstCeiling)
    );
    assert_eq!(
        AmplificationPolicy::new(1, 1, 1, 0).validate(),
        Err(AmplificationPolicyError::ZeroTickCeiling)
    );
    assert_eq!(
        AmplificationPolicy::new(1, 1, 2048, 1024).validate(),
        Err(AmplificationPolicyError::BurstAboveTick {
            burst: 2048,
            tick: 1024,
        })
    );
    assert!(AmplificationGuard::new(AmplificationPolicy::new(0, 1, 1, 1)).is_err());
    assert!(AmplificationPolicy::DEFAULT_RESYNC.validate().is_ok());
    assert_eq!(
        AmplificationPolicy::recommended(ResponseClass::Resync),
        AmplificationPolicy::DEFAULT_RESYNC
    );
    assert_eq!(ResponseClass::COUNT, 3);
    assert_eq!(ResponseClass::ChunkRetransmit.as_str(), "chunk_retransmit");
}

#[test]
fn two_identical_runs_produce_identical_counters() {
    let run = || {
        let mut guard = AmplificationGuard::new_per_class([
            AmplificationPolicy::DEFAULT_RESYNC,
            AmplificationPolicy::DEFAULT_RETRANSMIT,
            AmplificationPolicy::DEFAULT_AOI_SNAPSHOT,
        ])
        .unwrap();
        let mut decisions = Vec::new();
        for tick in 1..=3u64 {
            guard.begin_tick(tick).unwrap();
            // The credit earned by the request, then the verdict of each reply.
            decisions.push(guard.note_request(ResponseClass::Resync, 64).unwrap());
            decisions.push(usize::from(
                guard.admit(ResponseClass::Resync, 2000).is_ok(),
            ));
            decisions.push(usize::from(
                guard.admit(ResponseClass::Resync, 2000).is_ok(),
            ));
            decisions.push(usize::from(
                guard.admit(ResponseClass::AoiFullSnapshot, 512).is_ok(),
            ));
        }
        (decisions, guard.stats())
    };
    let first = run();
    let second = run();
    assert_eq!(first, second);
    assert_eq!(first.1.requests(), 3);
    assert_eq!(first.1.responses(), 3);
    assert_eq!(first.1.response_bytes(), 3 * 2000);
    assert_eq!(first.1.rejected(), 6);
    assert_eq!(first.1.rejected_credit(), 6);
}
