//! Compile-scheduler tests: clustering, priority, budgets, cache and invariants.
//!
//! Every test pins one dispatch decision, because those decisions are the ones
//! that show up as frame hitches. In order of what breaks first:
//!
//! 1. *coalescing* — one compile per variant, no matter how many systems ask;
//! 2. *priority* — visible work preempts prefetch preempts idle, and a
//!    promotion of an already-queued request cannot be forgotten;
//! 3. *budgets* — per-frame emission, in-flight deferral, and pending
//!    admission that rejects or displaces the right entry;
//! 4. *cache* — LRU ordering, hits that queue nothing, eviction counted apart
//!    from drops;
//! 5. *determinism* — a set of requests produces one plan, and a thousand
//!    random operations keep every invariant without panicking.

use super::*;
use alloc::collections::BTreeSet;
use alloc::vec::Vec;

fn key(topology: u64) -> ArchetypeKey {
    ArchetypeKey::new(topology, MaterialFeatureSet::FILM, 3, 5)
}

fn request(topology: u64, priority: RequestPriority) -> CompileRequest {
    CompileRequest::new(key(topology), priority, 1024)
}

/// The documented invariants, checked at every point a caller can observe.
fn assert_invariants(scheduler: &CompileScheduler) {
    let stats = scheduler.stats();
    assert_eq!(
        stats.requested,
        stats.cache_hits + stats.cache_misses,
        "every request is either a cache hit or a miss"
    );
    assert_eq!(
        stats.requested,
        stats.cache_hits + stats.coalesced + stats.dropped + stats.scheduled + stats.pending as u64,
        "every request ends up cached, coalesced, dropped, scheduled or pending"
    );
    assert_eq!(
        stats.scheduled,
        stats.completed + stats.in_flight as u64,
        "every scheduled job is either finished or in flight"
    );
    assert_eq!(stats.pending, scheduler.pending_len());
    assert_eq!(stats.in_flight, scheduler.in_flight_len());
    assert_eq!(stats.cached, scheduler.cached_variants());
}

/// Cumulative counters, which may never decrease.
fn cumulative(stats: &SchedulerStats) -> [u64; 9] {
    [
        stats.requested,
        stats.coalesced,
        stats.scheduled,
        stats.completed,
        stats.dropped,
        stats.cache_hits,
        stats.cache_misses,
        stats.evicted,
        stats.deferred_total,
    ]
}

/// Fixed-seed `xorshift64` so the random test replays identically everywhere.
struct XorShift(u64);

impl XorShift {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    fn next_u64(&mut self) -> u64 {
        let mut state = self.0;
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        self.0 = state;
        state
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next_u64() % bound as u64) as usize
    }
}

/// In-place Fisher-Yates with a fixed seed.
fn shuffle<T>(items: &mut [T], seed: u64) {
    let mut rng = XorShift::new(seed);
    for index in (1..items.len()).rev() {
        let swap = rng.below(index + 1);
        items.swap(index, swap);
    }
}

#[test]
fn duplicate_requests_coalesce_into_one_compile() {
    let mut scheduler = CompileScheduler::default();
    let variant = key(1);

    assert_eq!(
        scheduler.request(CompileRequest::new(variant, RequestPriority::Visible, 64)).unwrap(),
        RequestDisposition::Queued { sequence: 0 }
    );
    let second = scheduler
        .request(CompileRequest::new(variant, RequestPriority::Visible, 4096))
        .unwrap();
    assert_eq!(second, RequestDisposition::Coalesced { sequence: 0 });
    assert_eq!(second.code(), "coalesced");
    assert_eq!(second.sequence(), Some(0));
    assert_eq!(scheduler.pending_len(), 1);

    let stats = scheduler.stats();
    assert_eq!((stats.requested, stats.coalesced, stats.scheduled), (2, 1, 0));

    let plan = scheduler.tick(0);
    assert_eq!(plan.len(), 1);
    assert_eq!(plan.coalesced, 1);
    assert_eq!(plan.jobs[0].source_bytes, 4096, "the largest source size is kept");
    assert_eq!(scheduler.stats().scheduled, 1);

    // A duplicate arriving while the job is in flight is also coalesced.
    assert_eq!(
        scheduler.request(CompileRequest::new(variant, RequestPriority::Idle, 8)).unwrap(),
        RequestDisposition::Coalesced { sequence: 0 }
    );
    assert_eq!(scheduler.stats().coalesced, 2);
    assert_eq!(scheduler.tick(1).len(), 0);
    assert_invariants(&scheduler);
}

#[test]
fn visible_priority_overtakes_an_earlier_prefetch() {
    let mut scheduler = CompileScheduler::new(SchedulerLimits::new(64, 1, 4, 8));
    let prefetch = key(1);
    let visible = key(2);

    scheduler.request(CompileRequest::new(prefetch, RequestPriority::Prefetch, 10)).unwrap();
    scheduler.request(CompileRequest::new(visible, RequestPriority::Visible, 10)).unwrap();

    let plan = scheduler.tick(3);
    assert_eq!(plan.len(), 1);
    assert_eq!(plan.jobs[0].key, visible, "visible work wins despite arriving later");
    assert_eq!(plan.jobs[0].request_sequence, 1);
    assert_eq!(plan.jobs[0].deadline_frame, Some(3));
    assert!(scheduler.is_pending(prefetch));

    let plan = scheduler.tick(4);
    assert_eq!(plan.len(), 1);
    assert_eq!(plan.jobs[0].key, prefetch);
    assert_eq!(plan.jobs[0].deadline_frame, Some(4 + PREFETCH_DEADLINE_FRAMES));
    assert_invariants(&scheduler);
}

#[test]
fn per_frame_limit_caps_emission_and_drains_in_order() {
    let mut scheduler = CompileScheduler::new(SchedulerLimits::new(64, 4, 16, 8));
    for index in 0..10 {
        scheduler.request(request(index, RequestPriority::Visible)).unwrap();
    }

    let plan = scheduler.tick(0);
    assert_eq!(plan.len(), 4);
    assert_eq!(scheduler.pending_len(), 6);
    assert_eq!(plan.deferred, 0, "the frame cap is not a stall");
    assert_eq!(
        plan.jobs.iter().map(|job| job.request_sequence).collect::<Vec<_>>(),
        vec![0, 1, 2, 3],
        "same priority dispatches in arrival order"
    );

    assert_eq!(scheduler.tick(1).len(), 4);
    assert_eq!(scheduler.tick(2).len(), 2);
    assert_eq!(scheduler.pending_len(), 0);
    assert_eq!(scheduler.stats().deferred_total, 0);
    assert_invariants(&scheduler);
}

#[test]
fn in_flight_limit_defers_ready_work() {
    let mut scheduler = CompileScheduler::new(SchedulerLimits::new(64, 4, 2, 8));
    for index in 0..5 {
        scheduler.request(request(index, RequestPriority::Visible)).unwrap();
    }

    let plan = scheduler.tick(0);
    assert_eq!(plan.len(), 2);
    assert_eq!(scheduler.in_flight_len(), 2);
    assert_eq!(plan.deferred, 3);
    assert_eq!(scheduler.stats().deferred_total, 3);

    // Nothing can start while both slots are taken, so everything is deferred.
    let plan = scheduler.tick(1);
    assert_eq!(plan.len(), 0);
    assert_eq!(plan.deferred, 3);
    assert_eq!(scheduler.stats().deferred_total, 6);
    assert_eq!(scheduler.stats().scheduled, 2);

    scheduler.complete(key(0)).unwrap();
    scheduler.complete(key(1)).unwrap();
    let plan = scheduler.tick(2);
    assert_eq!(plan.len(), 2);
    assert_eq!(plan.deferred, 1);
    assert_invariants(&scheduler);
}

#[test]
fn pending_limit_refuses_the_least_urgent_newcomer() {
    let mut scheduler = CompileScheduler::new(SchedulerLimits::new(4, 4, 4, 8));
    for index in 0..4 {
        scheduler.request(request(index, RequestPriority::Visible)).unwrap();
    }
    let idle = key(99);

    let error = scheduler
        .request(CompileRequest::new(idle, RequestPriority::Idle, 8))
        .unwrap_err();
    assert_eq!(error, ScheduleError::TooManyPending { limit: 4, observed: 5 });
    assert_eq!(error.code(), "too_many_pending");
    assert!(!scheduler.is_pending(idle));
    assert_eq!(scheduler.pending_len(), 4, "the visible entries are kept");
    assert_eq!(scheduler.stats().dropped, 1);

    let plan = scheduler.tick(0);
    assert_eq!(plan.dropped, vec![idle], "the refusal is reported by the next plan");
    assert!(!plan.is_empty());
    assert_invariants(&scheduler);
}

#[test]
fn pending_limit_displaces_the_weakest_queued_variant() {
    let mut scheduler = CompileScheduler::new(SchedulerLimits::new(4, 4, 4, 8));
    for index in 0..4 {
        scheduler.request(request(index, RequestPriority::Idle)).unwrap();
    }
    let urgent = key(7);

    assert_eq!(
        scheduler.request(CompileRequest::new(urgent, RequestPriority::Visible, 8)).unwrap(),
        RequestDisposition::Queued { sequence: 4 }
    );
    assert!(scheduler.is_pending(urgent));
    assert!(!scheduler.is_pending(key(3)), "the newest idle entry is the weakest");
    assert_eq!(scheduler.pending_len(), 4);
    assert_eq!(scheduler.stats().dropped, 1);

    let plan = scheduler.tick(0);
    assert_eq!(plan.dropped, vec![key(3)]);
    assert_eq!(plan.jobs[0].key, urgent);
    assert_invariants(&scheduler);
}

#[test]
fn lru_evicts_the_least_recently_used_variant() {
    let mut scheduler = CompileScheduler::new(SchedulerLimits::new(16, 4, 4, 2));
    let (first, second, third) = (key(1), key(2), key(3));

    scheduler.request(CompileRequest::new(first, RequestPriority::Visible, 4)).unwrap();
    scheduler.request(CompileRequest::new(second, RequestPriority::Visible, 4)).unwrap();
    assert_eq!(scheduler.tick(0).len(), 2);
    scheduler.complete(first).unwrap();
    scheduler.complete(second).unwrap();
    assert_eq!(scheduler.cached_keys_by_recency(), vec![first, second]);

    // Re-requesting a cached variant is a hit and refreshes its recency.
    assert_eq!(
        scheduler.request(CompileRequest::new(first, RequestPriority::Visible, 4)).unwrap(),
        RequestDisposition::Cached
    );
    assert_eq!(scheduler.cached_keys_by_recency(), vec![second, first]);
    assert_eq!(scheduler.stats().cache_hits, 1);

    scheduler.request(CompileRequest::new(third, RequestPriority::Visible, 4)).unwrap();
    assert_eq!(scheduler.tick(1).len(), 1);
    scheduler.complete(third).unwrap();

    assert_eq!(scheduler.cached_variants(), 2);
    assert_eq!(scheduler.stats().evicted, 1);
    assert!(!scheduler.is_cached(second), "the least recently used entry goes");
    assert_eq!(scheduler.cached_keys_by_recency(), vec![first, third]);
    assert_eq!(scheduler.stats().dropped, 0, "eviction is not a drop");

    // The evicted variant must be compiled again, and counts as a miss.
    assert_eq!(
        scheduler.request(CompileRequest::new(second, RequestPriority::Visible, 4)).unwrap(),
        RequestDisposition::Queued { sequence: 3 }
    );
    assert_eq!(scheduler.stats().cache_misses, 4);
    assert_invariants(&scheduler);
}

#[test]
fn cached_variant_is_never_scheduled_again() {
    let mut scheduler = CompileScheduler::default();
    let variant = key(1);

    scheduler.request(CompileRequest::new(variant, RequestPriority::Visible, 4)).unwrap();
    assert_eq!(scheduler.tick(0).len(), 1);
    scheduler.complete(variant).unwrap();
    assert!(scheduler.tick(1).is_empty());

    assert_eq!(
        scheduler.request(CompileRequest::new(variant, RequestPriority::Idle, 4096)).unwrap(),
        RequestDisposition::Cached
    );
    let stats = scheduler.stats();
    assert_eq!(stats.cache_hits, 1);
    assert_eq!(stats.scheduled, 1);
    assert_eq!(stats.pending, 0);
    assert_eq!(stats.cached, 1);
    assert!(scheduler.tick(2).is_empty());
    assert_invariants(&scheduler);
}

#[test]
fn batch_admission_is_independent_of_input_order() {
    // Nine distinct keys and three duplicates of them, mixed priorities, so the
    // batch exercises coalescing, priority ordering, drops and deferral at once.
    let batch: Vec<CompileRequest> = (0..12)
        .map(|index| {
            let priority = RequestPriority::ALL[index % 3];
            let variant = ArchetypeKey::new((index % 9) as u64, MaterialFeatureSet::FILM, 3, 5);
            CompileRequest::new(variant, priority, 64 * (index as u64 + 1))
        })
        .collect();
    let limits = SchedulerLimits::new(6, 2, 3, 4);

    let mut forward = CompileScheduler::new(limits);
    let forward_results = forward.request_batch(batch.iter().copied());

    let mut reversed = CompileScheduler::new(limits);
    let mut reversed_batch = batch.clone();
    reversed_batch.reverse();
    let reversed_results = reversed.request_batch(reversed_batch.iter().copied());

    let mut shuffled = CompileScheduler::new(limits);
    let mut shuffled_batch = batch.clone();
    shuffle(&mut shuffled_batch, 0x5EED_5EED);
    shuffled.request_batch(shuffled_batch.iter().copied());

    assert_eq!(forward.pending_keys(), reversed.pending_keys());
    assert_eq!(forward.pending_keys(), shuffled.pending_keys());
    assert_eq!(
        forward_results,
        reversed_results.iter().rev().copied().collect::<Vec<_>>(),
        "results follow input order"
    );

    let forward_plan = forward.tick(7);
    let reversed_plan = reversed.tick(7);
    let shuffled_plan = shuffled.tick(7);
    assert_eq!(forward_plan, reversed_plan, "the same set must plan identically");
    assert_eq!(forward_plan, shuffled_plan);
    assert!(!forward_plan.dropped.is_empty(), "the batch is large enough to drop");
    assert_eq!(forward.stats(), reversed.stats());
    assert_eq!(forward.stats(), shuffled.stats());
    assert_invariants(&forward);
}

#[test]
fn stats_are_monotone_and_invariants_hold_across_a_scripted_run() {
    let mut scheduler = CompileScheduler::new(SchedulerLimits::new(8, 3, 2, 4));
    let mut previous = scheduler.stats();
    assert_invariants(&scheduler);
    let mut issued: Vec<ArchetypeKey> = Vec::new();

    for step in 0..40u64 {
        for offset in 0..3u64 {
            let priority = RequestPriority::ALL[((step + offset) % 3) as usize];
            let variant = key((step * 3 + offset) % 11);
            let _ = scheduler.request(CompileRequest::new(variant, priority, 32 * (offset + 1)));
        }
        let plan = scheduler.tick(step);
        issued.extend(plan.jobs.iter().map(|job| job.key));
        if !issued.is_empty() {
            let finished = issued.remove(0);
            scheduler.complete(finished).unwrap();
        }

        let current = scheduler.stats();
        let before = cumulative(&previous);
        let after = cumulative(&current);
        for (index, (old, new)) in before.iter().zip(after).enumerate() {
            assert!(new >= *old, "counter {index} went backwards: {old} -> {new}");
        }
        previous = current;
        assert!(
            scheduler.pending_len() <= scheduler.limits().max_pending,
            "pending never exceeds its limit"
        );
        assert_invariants(&scheduler);
    }
}

#[test]
fn empty_scheduler_plans_nothing() {
    let mut scheduler = CompileScheduler::default();
    let plan = scheduler.tick(0);
    assert!(plan.is_empty());
    assert_eq!(plan, SchedulePlan::default());
    assert_eq!(plan.len(), 0);
    assert_eq!(plan.source_bytes(), 0);
    assert_eq!(scheduler.stats(), SchedulerStats::default());
    assert_eq!(
        (scheduler.pending_len(), scheduler.in_flight_len(), scheduler.cached_variants()),
        (0, 0, 0)
    );
    assert_invariants(&scheduler);
}

#[test]
fn random_operation_sequence_stays_bounded() {
    for seed in [1u64, 0xDEAD_BEEF_CAFE_F00D] {
        let mut rng = XorShift::new(seed);
        let mut scheduler = CompileScheduler::new(SchedulerLimits::new(6, 3, 2, 4));
        let mut issued: Vec<ArchetypeKey> = Vec::new();

        for step in 0..1000u64 {
            match rng.below(5) {
                0 | 1 => {
                    let priority = RequestPriority::ALL[rng.below(3)];
                    let features = MaterialFeatureSet::from_bits_truncate(
                        (rng.below(4) as u32) * 0b01_0001,
                    );
                    let variant = ArchetypeKey::new(rng.below(20) as u64, features, 1, 1);
                    let _ = scheduler.request(CompileRequest::new(
                        variant,
                        priority,
                        rng.below(4096) as u64,
                    ));
                }
                2 => {
                    let plan = scheduler.tick(step);
                    let mut seen = BTreeSet::new();
                    for job in &plan.jobs {
                        assert!(seen.insert(job.key), "a plan emitted one key twice");
                        issued.push(job.key);
                    }
                    assert_eq!(seen.len(), plan.len());
                    assert!(plan.len() <= 3);
                }
                3 => {
                    if !issued.is_empty() {
                        let index = rng.below(issued.len());
                        let finished = issued.remove(index);
                        scheduler.complete(finished).unwrap();
                    }
                }
                _ => {
                    let cached = scheduler.cached_keys_by_recency();
                    if let Some(&variant) = cached.last() {
                        assert_eq!(
                            scheduler
                                .request(CompileRequest::new(
                                    variant,
                                    RequestPriority::Visible,
                                    1
                                ))
                                .unwrap(),
                            RequestDisposition::Cached
                        );
                    }
                }
            }
            assert!(scheduler.pending_len() <= 6, "pending exceeded its limit at step {step}");
            assert!(scheduler.in_flight_len() <= 2, "in-flight exceeded its limit at step {step}");
            assert!(scheduler.cached_variants() <= 4, "cache exceeded its capacity at step {step}");
            assert_invariants(&scheduler);
        }
    }
}

#[test]
fn completion_errors_are_stable_and_harmless() {
    let mut scheduler = CompileScheduler::default();
    let variant = key(1);

    assert_eq!(
        scheduler.complete(variant).unwrap_err(),
        ScheduleError::UnknownRequest { key: variant }
    );
    assert_eq!(scheduler.complete(variant).unwrap_err().code(), "unknown_request");

    scheduler.request(CompileRequest::new(variant, RequestPriority::Visible, 8)).unwrap();
    assert_eq!(scheduler.tick(0).len(), 1);
    assert_eq!(scheduler.complete(variant).unwrap(), 0);
    assert_eq!(
        scheduler.complete(variant).unwrap_err(),
        ScheduleError::DuplicateCompletion { key: variant }
    );
    assert_eq!(scheduler.complete(variant).unwrap_err().code(), "duplicate_completion");

    let stats = scheduler.stats();
    assert_eq!((stats.completed, stats.cached, stats.scheduled), (1, 1, 1));
    assert_invariants(&scheduler);
    // The error strings are part of the diagnostic surface.
    assert_eq!(
        ScheduleError::TooManyPending { limit: 4, observed: 5 }.to_string(),
        "pending limit 4 exceeded: 5 variants ready"
    );
}

#[test]
fn promotion_and_source_size_merge_on_coalesce() {
    let mut scheduler = CompileScheduler::new(SchedulerLimits::new(16, 1, 2, 4));
    let target = key(1);
    let decoy = key(2);

    scheduler.request(CompileRequest::new(target, RequestPriority::Idle, 128)).unwrap();
    scheduler.request(CompileRequest::new(decoy, RequestPriority::Prefetch, 128)).unwrap();
    assert_eq!(
        scheduler.request(CompileRequest::new(target, RequestPriority::Visible, 4096)).unwrap(),
        RequestDisposition::Coalesced { sequence: 0 }
    );

    let plan = scheduler.tick(0);
    assert_eq!(plan.len(), 1);
    assert_eq!(plan.jobs[0].key, target, "promotion must beat the earlier prefetch");
    assert_eq!(plan.jobs[0].source_bytes, 4096);
    assert_eq!(scheduler.stats().coalesced, 1);
    assert_invariants(&scheduler);
}

#[test]
fn feature_bits_and_versions_partition_archetypes() {
    let mut features = MaterialFeatureSet::FILM | MaterialFeatureSet::SPECTRAL;
    assert!(features.contains(MaterialFeatureSet::FILM));
    assert!(!features.contains(MaterialFeatureSet::GLINT));
    assert!(features.intersects(MaterialFeatureSet::SPECTRAL));
    assert_eq!(features.count(), 2);
    assert_eq!(features & MaterialFeatureSet::SPECTRAL, MaterialFeatureSet::SPECTRAL);
    assert_eq!(MaterialFeatureSet::from_bits(MaterialFeatureSet::ALL.bits()), Some(MaterialFeatureSet::ALL));
    assert_eq!(MaterialFeatureSet::from_bits(0x1FF), None, "unknown bits are rejected");
    assert_eq!(MaterialFeatureSet::from_bits_truncate(0x1FF), MaterialFeatureSet::ALL);
    assert!(MaterialFeatureSet::default().is_empty());
    features |= MaterialFeatureSet::COVERAGE;
    assert_eq!(features.count(), 3);

    let variants = [
        ArchetypeKey::new(7, MaterialFeatureSet::FILM, 3, 5),
        ArchetypeKey::new(7, MaterialFeatureSet::FILM | MaterialFeatureSet::GLINT, 3, 5),
        ArchetypeKey::new(7, MaterialFeatureSet::FILM, 4, 5),
        ArchetypeKey::new(7, MaterialFeatureSet::FILM, 3, 6),
        ArchetypeKey::new(8, MaterialFeatureSet::FILM, 3, 5),
    ];
    let mut scheduler = CompileScheduler::new(SchedulerLimits::new(16, 8, 8, 8));
    for variant in variants {
        scheduler.request(CompileRequest::new(variant, RequestPriority::Visible, 1)).unwrap();
    }
    assert_eq!(scheduler.pending_len(), variants.len(), "each identity compiles once");
    assert_eq!(scheduler.tick(0).len(), variants.len());
    assert!(key(7).same_variant(variants[0]));
    assert!(!key(7).same_variant(variants[1]));
    assert_ne!(key(7), key(8));
    assert_invariants(&scheduler);
}

#[test]
fn priority_codes_deadlines_and_limits_are_stable() {
    assert_eq!(
        RequestPriority::ALL.map(RequestPriority::code),
        ["visible", "prefetch", "idle"]
    );
    assert_eq!(RequestPriority::ALL.map(RequestPriority::rank), [0, 1, 2]);
    assert!(RequestPriority::Visible < RequestPriority::Prefetch);
    assert!(RequestPriority::Prefetch < RequestPriority::Idle);
    assert_eq!(RequestPriority::Visible.deadline_frame(12), Some(12));
    assert_eq!(
        RequestPriority::Prefetch.deadline_frame(12),
        Some(12 + PREFETCH_DEADLINE_FRAMES)
    );
    assert_eq!(RequestPriority::Idle.deadline_frame(12), None);
    assert_eq!(RequestPriority::Prefetch.deadline_frame(u64::MAX), Some(u64::MAX));

    assert_eq!(CompileRequest::new(key(1), RequestPriority::Idle, 7).sequence, 0);

    let defaults = SchedulerLimits::default();
    assert_eq!(
        defaults,
        SchedulerLimits::new(
            DEFAULT_MAX_PENDING,
            DEFAULT_MAX_PER_FRAME,
            DEFAULT_MAX_IN_FLIGHT,
            DEFAULT_CACHE_CAPACITY
        )
    );
    assert_eq!((DEFAULT_MAX_PENDING, DEFAULT_MAX_PER_FRAME), (256, 4));
    assert_eq!((DEFAULT_MAX_IN_FLIGHT, DEFAULT_CACHE_CAPACITY), (2, 512));

    // Zero bounds are raised to one; a zero cache capacity is meaningful.
    let clamped = CompileScheduler::new(SchedulerLimits::new(0, 0, 0, 0));
    assert_eq!(clamped.limits(), SchedulerLimits::new(1, 1, 1, 0));

    // With caching disabled every completion is forgotten and every request is
    // a miss, but nothing is ever counted as evicted.
    let mut scheduler = CompileScheduler::new(SchedulerLimits::new(8, 4, 4, 0));
    let variant = key(1);
    scheduler.request(CompileRequest::new(variant, RequestPriority::Visible, 4)).unwrap();
    assert_eq!(scheduler.tick(0).len(), 1);
    scheduler.complete(variant).unwrap();
    assert_eq!(scheduler.cached_variants(), 0);
    assert_eq!(scheduler.stats().evicted, 0);
    assert_eq!(
        scheduler.request(CompileRequest::new(variant, RequestPriority::Visible, 4)).unwrap(),
        RequestDisposition::Queued { sequence: 1 }
    );
    assert_invariants(&scheduler);
}
