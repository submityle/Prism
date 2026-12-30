//! Rate-limit evidence: the declared drop policy, per-dimension ceilings, the
//! global invariant, and a starvation test where a greedy stream cannot stop a
//! second stream from progressing.

use super::*;

use alloc::vec::Vec;

const A: SessionId = SessionId(1);
const B: SessionId = SessionId(2);
const C: SessionId = SessionId(3);
const D: SessionId = SessionId(4);

fn policy() -> RateLimitPolicy {
    RateLimitPolicy::new(TickQuota::new(1024, 8, 4), TickQuota::new(4096, 32, 16))
}

fn limiter() -> RateLimiter {
    let mut limiter = RateLimiter::new(policy()).unwrap();
    limiter.register(A).unwrap();
    limiter.register(B).unwrap();
    limiter
}

#[test]
fn over_limit_policy_is_declared_as_drop() {
    // The module declares the strategy as a constant so the choice is auditable
    // rather than implied by the call site.
    assert_eq!(OVER_LIMIT_ACTION, OverLimitAction::Drop);
    assert_eq!(OVER_LIMIT_ACTION.as_str(), "drop");
    assert!(!OVER_LIMIT_ACTION.admits_queued_work());
}

#[test]
fn even_split_gives_each_connection_the_per_connection_ceiling_when_full() {
    let mut limiter = limiter();
    // n = 2: global/2 = 2048 bytes, so the per-connection cap binds.
    assert_eq!(limiter.share(), TickQuota::new(2048, 16, 8));
    assert_eq!(limiter.allowance(), TickQuota::new(1024, 8, 4));
    for id in [C, D] {
        limiter.register(id).unwrap();
    }
    // n = 4: the even share now equals the per-connection ceiling exactly.
    assert_eq!(limiter.share(), TickQuota::new(1024, 8, 4));
    assert_eq!(limiter.allowance(), TickQuota::new(1024, 8, 4));
    // Past the configured connection count the share is clamped at one unit so
    // the limiter degrades instead of deadlocking.
    for extra in 5..10u128 {
        limiter.register(SessionId(extra)).unwrap();
    }
    assert_eq!(limiter.share().bytes(), 4096 / 9);
    assert!(limiter.share().frames() >= 1);
    assert!(limiter.share().chunks() >= 1);
}

#[test]
fn the_per_connection_cap_binds_and_reports_the_field() {
    let mut limiter = limiter();
    limiter.begin_tick(1).unwrap();
    assert_eq!(limiter.admit(A, TickQuota::new(1024, 8, 4)), Ok(()));
    let refused = limiter.admit(A, TickQuota::new(1, 0, 0));
    assert_eq!(
        refused,
        Err(RateLimitError::ConnectionLimit {
            field: RateField::Bytes,
            used: 1024,
            limit: 1024,
            requested: 1025,
        })
    );
    assert_eq!(limiter.stats().dropped_connection(RateField::Bytes), 1);
    assert_eq!(limiter.tick_usage(), TickQuota::new(1024, 8, 4));
    // The refused byte was not accounted anywhere.
    assert_eq!(limiter.connection_stats(A).unwrap().admitted_bytes(), 1024);
}

#[test]
fn every_dimension_is_classified_separately() {
    let mut limiter = limiter();
    limiter.begin_tick(1).unwrap();
    assert_eq!(
        limiter.admit(A, TickQuota::new(0, 9, 0)),
        Err(RateLimitError::ConnectionLimit {
            field: RateField::Frames,
            used: 0,
            limit: 8,
            requested: 9,
        })
    );
    assert_eq!(
        limiter.admit(A, TickQuota::new(0, 0, 5)),
        Err(RateLimitError::ConnectionLimit {
            field: RateField::Chunks,
            used: 0,
            limit: 4,
            requested: 5,
        })
    );
    let stats = limiter.stats();
    assert_eq!(stats.dropped_connection(RateField::Frames), 1);
    assert_eq!(stats.dropped_connection(RateField::Chunks), 1);
    assert_eq!(stats.dropped_connection(RateField::Bytes), 0);
    // The first overflowing dimension wins, and nothing was admitted.
    assert_eq!(limiter.tick_usage(), TickQuota::ZERO);
}

#[test]
fn a_greedy_stream_cannot_starve_another_stream() {
    let mut limiter = limiter();
    let mut greedy_admitted = 0usize;
    let mut honest_admitted = 0usize;
    let mut honest_progress_ticks = 0usize;
    let mut greedy_drops = 0usize;

    for tick in 1..=20u64 {
        limiter.begin_tick(tick).unwrap();
        // The greedy stream keeps asking for 256-byte frames until it is dropped.
        let mut requested = 0;
        while limiter.admit(A, TickQuota::new(256, 1, 0)).is_ok() {
            requested += 1;
            greedy_admitted += 1;
            assert!(requested < 64, "the greedy stream must be capped");
        }
        greedy_drops += 1;
        assert_eq!(limiter.remaining(A).unwrap(), TickQuota::new(0, 4, 4));

        // The honest stream still gets its own allowance in the same tick.
        assert_eq!(limiter.admit(B, TickQuota::new(100, 1, 0)), Ok(()));
        honest_admitted += 1;
        honest_progress_ticks += 1;
    }

    // 20 ticks, 20 honest frames: the greedy stream never blocked a single one.
    assert_eq!(honest_progress_ticks, 20);
    assert_eq!(honest_admitted, 20);
    assert_eq!(greedy_admitted, 20 * 4);
    assert_eq!(greedy_drops, 20);
    assert_eq!(limiter.stats().dropped_connection(RateField::Bytes), 20);
    assert_eq!(limiter.connection_stats(B).unwrap().dropped(), 0);
}

#[test]
fn the_global_ceiling_is_never_exceeded() {
    let mut limiter = limiter();
    limiter.register(C).unwrap();
    limiter.register(D).unwrap();
    let global = limiter.policy().global();
    for tick in 1..=10u64 {
        limiter.begin_tick(tick).unwrap();
        for id in [A, B, C, D] {
            // Every connection fills exactly its even share.
            assert_eq!(limiter.admit(id, TickQuota::new(1024, 8, 4)), Ok(()));
            let usage = limiter.tick_usage();
            assert!(usage.bytes() <= global.bytes(), "global byte ceiling held");
            assert!(
                usage.frames() <= global.frames(),
                "global frame ceiling held"
            );
            assert!(
                usage.chunks() <= global.chunks(),
                "global chunk ceiling held"
            );
            // And one more byte is refused for that connection.
            assert!(limiter.admit(id, TickQuota::new(1, 0, 0)).is_err());
        }
    }
    // With an even split each connection is capped by `global / n`, so the sum
    // can never exceed the global ceiling and the global rejection path stays a
    // defence-in-depth branch rather than a reachable state.
    // The last tick is exactly saturated: 4 x 1024 bytes, 4 x 8 frames, 4 x 4
    // chunks, which is the global ceiling and not one byte more.
    assert_eq!(limiter.tick_usage(), TickQuota::new(4096, 32, 16));
    assert_eq!(limiter.stats().dropped_global(RateField::Bytes), 0);
    assert_eq!(limiter.stats().dropped_connection(RateField::Bytes), 4 * 10);
}

#[test]
fn the_tick_resets_every_usage_counter() {
    let mut limiter = limiter();
    limiter.begin_tick(1).unwrap();
    limiter.admit(A, TickQuota::new(1024, 8, 4)).unwrap();
    assert_eq!(limiter.remaining(A).unwrap(), TickQuota::ZERO);
    limiter.begin_tick(2).unwrap();
    assert_eq!(limiter.tick_usage(), TickQuota::ZERO);
    assert_eq!(limiter.remaining(A).unwrap(), TickQuota::new(1024, 8, 4));
    assert_eq!(limiter.admit(A, TickQuota::new(1024, 8, 4)), Ok(()));
    assert_eq!(limiter.stats().ticks(), 2);
}

#[test]
fn a_non_advancing_tick_changes_nothing() {
    let mut limiter = limiter();
    limiter.begin_tick(5).unwrap();
    limiter.admit(A, TickQuota::new(100, 1, 0)).unwrap();
    let usage = limiter.tick_usage();
    let stats = limiter.stats();
    assert_eq!(
        limiter.begin_tick(5),
        Err(RateLimitError::TickNotMonotonic { base: 5, tick: 5 })
    );
    assert_eq!(
        limiter.begin_tick(4),
        Err(RateLimitError::TickNotMonotonic { base: 5, tick: 4 })
    );
    assert_eq!(limiter.tick_usage(), usage);
    assert_eq!(limiter.stats(), stats);
}

#[test]
fn registration_and_unknown_connections_are_fail_closed() {
    let mut limiter = limiter();
    let stats = limiter.stats();
    assert_eq!(
        limiter.admit(C, TickQuota::new(1, 0, 0)),
        Err(RateLimitError::UnknownConnection(C))
    );
    assert_eq!(
        limiter.stats(),
        stats,
        "an unknown id must not move counters"
    );
    assert_eq!(
        limiter.register(A),
        Err(RateLimitError::AlreadyRegistered(A))
    );
    assert_eq!(limiter.len(), 2);
    assert!(limiter.unregister(B));
    assert!(!limiter.unregister(B));
    assert_eq!(limiter.len(), 1);
    // The freed share goes to the remaining connection.
    assert_eq!(limiter.share(), TickQuota::new(4096, 32, 16));
    assert_eq!(limiter.allowance(), TickQuota::new(1024, 8, 4));
}

#[test]
fn quotas_compose_without_wrapping() {
    let quota = TickQuota::new(1024, 8, 4);
    assert!(quota.fits_within(quota));
    assert!(!TickQuota::new(1025, 8, 4).fits_within(quota));
    assert!(!TickQuota::new(1024, 9, 4).fits_within(quota));
    assert!(!TickQuota::new(1024, 8, 5).fits_within(quota));
    assert_eq!(
        TickQuota::new(1025, 9, 5).first_overflow(quota),
        Some(RateField::Bytes)
    );
    assert_eq!(
        TickQuota::new(1024, 9, 5).first_overflow(quota),
        Some(RateField::Frames)
    );
    assert_eq!(
        TickQuota::new(1024, 8, 5).first_overflow(quota),
        Some(RateField::Chunks)
    );
    assert_eq!(quota.first_overflow(quota), None);
    assert_eq!(
        TickQuota::new(usize::MAX, usize::MAX, usize::MAX).saturating_add(quota),
        TickQuota::new(usize::MAX, usize::MAX, usize::MAX)
    );
    assert_eq!(TickQuota::ZERO.saturating_sub(quota), TickQuota::ZERO);
    assert_eq!(
        quota.min(TickQuota::new(1, 100, 100)),
        TickQuota::new(1, 8, 4)
    );
    assert!(TickQuota::ZERO.is_zero());
}

#[test]
fn policy_validation_rejects_zero_and_inverted_ceilings() {
    assert_eq!(
        RateLimitPolicy::new(TickQuota::new(0, 8, 4), TickQuota::new(4096, 32, 16)).validate(),
        Err(RateLimitPolicyError::ZeroQuota {
            scope: RateScope::Connection,
            field: RateField::Bytes,
        })
    );
    assert_eq!(
        RateLimitPolicy::new(TickQuota::new(1024, 8, 4), TickQuota::new(1, 32, 16)).validate(),
        Err(RateLimitPolicyError::PerConnectionAboveGlobal {
            field: RateField::Bytes,
            per_connection: 1024,
            global: 1,
        })
    );
    assert!(RateLimitPolicy::DEFAULT.validate().is_ok());
    assert_eq!(
        RateLimitPolicy::DEFAULT.per_connection(),
        TickQuota::new(16 * 1024, 64, 32)
    );
}

#[test]
fn two_identical_runs_produce_identical_counters() {
    let run = || {
        let mut limiter = RateLimiter::new(policy()).unwrap();
        limiter.register(A).unwrap();
        limiter.register(B).unwrap();
        let mut verdicts = Vec::new();
        for tick in 1..=4u64 {
            limiter.begin_tick(tick).unwrap();
            for id in [A, B] {
                verdicts.push(limiter.admit(id, TickQuota::new(700, 3, 2)).is_ok());
                verdicts.push(limiter.admit(id, TickQuota::new(700, 3, 2)).is_ok());
            }
        }
        (verdicts, limiter.stats())
    };
    let first = run();
    let second = run();
    assert_eq!(first, second);
    assert_eq!(first.1.admitted_bytes(), 8 * 700);
    assert_eq!(first.1.dropped_connection(RateField::Bytes), 8);
}
