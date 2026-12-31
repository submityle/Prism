//! Executable evidence for the multi-tenant residency budget arbiter.
//!
//! The invariants under test are the publication contract of `budget`: the total
//! grant fits the capacity, every grant fits its ceiling and honours its floor,
//! a continuously requesting tenant is guaranteed its minimum in one round even
//! under adversarial load, residual capacity is shared by fixed-point weight,
//! and the same input replays bit for bit regardless of registration or bid
//! order. Eviction advice is pinned separately because "never push holdings
//! below the floor" is the clause a naive ledger gets wrong.
//!
//! The final two tests are the plug-in evidence: [`TenantBudget`] narrows the
//! real [`HlodStreamingBudget`] and the unmodified HLOD selector then defers
//! exactly the work the grant cannot pay for.

extern crate std;

use alloc::vec;
use alloc::vec::Vec;
use std::time::Instant;

use crate::{
    arbitration_work_bound, BudgetArbiter, BudgetArbiterConfig, BudgetArbiterError, BudgetPlan,
    BudgetRequest, GrantReason, TenantAllocation, TenantBudget, TenantConfigError, TenantSpec,
    GUARANTEE_ROUNDS_UPPER_BOUND, WORK_PER_SWEEP_SLOT, WORK_PER_TENANT,
};
use crate::{
    HlodAssetState, HlodCluster, HlodClusterResidency, HlodLevel, HlodRequestKind,
    HlodStreamingBudget, HlodStreamingCluster, HlodStreamingConfig, HlodStreamingSelector,
    HlodStreamingState, HlodView,
};

/// Capacity used by the fixed-weight arithmetic tests, chosen so the residual
/// splits into exact 2:1:1 shares.
const EXACT_CAPACITY: u64 = 400;

fn config(capacity: u64) -> BudgetArbiterConfig {
    BudgetArbiterConfig::new(capacity, 16, 1 << 20, 1_000_000).unwrap()
}

fn arbiter(capacity: u64, specs: &[TenantSpec]) -> BudgetArbiter {
    let mut arbiter = BudgetArbiter::new(config(capacity));
    for spec in specs {
        arbiter.register(*spec).unwrap();
    }
    arbiter
}

fn bids(entries: &[(u64, u64, u64)]) -> Vec<BudgetRequest> {
    entries
        .iter()
        .map(|(key, request, held)| BudgetRequest::new(*key, *request, *held))
        .collect()
}

/// Bids where every tenant asks for everything and holds nothing.
fn hungry(keys: &[u64]) -> Vec<BudgetRequest> {
    keys.iter()
        .map(|key| BudgetRequest::new(*key, u64::MAX, 0))
        .collect()
}

fn total_granted(plan: &BudgetPlan) -> u64 {
    plan.allocations.iter().fold(0_u64, |sum, allocation| {
        sum.saturating_add(allocation.granted)
    })
}

fn allocation(plan: &BudgetPlan, key: u64) -> TenantAllocation {
    *plan.allocation(key).unwrap()
}

// ---------------------------------------------------------------------------
// Configuration-time rejection: the whole point is that a configuration that
// cannot honor the guarantee is refused with the offending values, not debugged
// later under load.
// ---------------------------------------------------------------------------

#[test]
fn invalid_contracts_are_rejected_with_the_offending_values() {
    let mut arbiter = BudgetArbiter::new(config(1_000));

    let cases: [(TenantSpec, TenantConfigError); 6] = [
        (
            TenantSpec::new(1, 0, 10, 0, 1_000),
            TenantConfigError::ZeroCeiling,
        ),
        (
            TenantSpec::new(2, 0, 0, 10, 1_000),
            TenantConfigError::ZeroTarget,
        ),
        (
            TenantSpec::new(3, 0, 10, 10, 0),
            TenantConfigError::ZeroWeight,
        ),
        (
            TenantSpec::new(4, 500, 600, 400, 1_000),
            TenantConfigError::FloorAboveCeiling {
                floor: 500,
                ceiling: 400,
            },
        ),
        (
            TenantSpec::new(5, 0, 500, 400, 1_000),
            TenantConfigError::TargetAboveCeiling {
                target: 500,
                ceiling: 400,
            },
        ),
        (
            TenantSpec::new(6, 300, 200, 400, 1_000),
            TenantConfigError::FloorAboveTarget {
                floor: 300,
                target: 200,
            },
        ),
    ];
    for (spec, expected) in cases {
        assert_eq!(
            arbiter.register(spec),
            Err(BudgetArbiterError::InvalidTenant {
                key: spec.key,
                reason: expected,
            }),
            "contract {spec:?} must be rejected with its offending values"
        );
    }
    assert!(arbiter.tenants().is_empty(), "rejections must not register");
}

#[test]
fn registration_rejects_reserve_over_capacity_before_any_pass() {
    // Eight tenants with a floor of 100 cannot fit a capacity of 700: the sum is
    // rejected at registration and the error carries every value involved.
    let mut arbiter = BudgetArbiter::new(config(700));
    for key in 0..7 {
        arbiter
            .register(TenantSpec::new(key, 100, 200, 200, 1_000))
            .unwrap();
    }
    assert_eq!(
        arbiter.register(TenantSpec::new(7, 100, 200, 200, 1_000)),
        Err(BudgetArbiterError::ReserveOverCapacity {
            floors: 800,
            reserve: 800,
            capacity: 700,
        })
    );
    assert_eq!(arbiter.reserve_total(), 700);
}

#[test]
fn reserve_counts_a_best_effort_tenant_as_one_unit() {
    // Floors alone fit, but four zero-floor tenants still claim one unit each and
    // the arbiter refuses to admit a configuration whose guarantee cannot hold.
    let mut arbiter = BudgetArbiter::new(config(3));
    for key in 0..3 {
        arbiter
            .register(TenantSpec::new(key, 0, 10, 10, 1_000))
            .unwrap();
    }
    assert_eq!(arbiter.reserve_total(), 3);
    assert_eq!(
        arbiter.register(TenantSpec::new(3, 0, 10, 10, 1_000)),
        Err(BudgetArbiterError::ReserveOverCapacity {
            floors: 0,
            reserve: 4,
            capacity: 3,
        })
    );
}

#[test]
fn tenant_count_duplicate_key_round_and_work_all_fail_closed() {
    let mut limited = BudgetArbiter::new(BudgetArbiterConfig::new(1_000, 2, 4, 1_000_000).unwrap());
    limited
        .register(TenantSpec::new(1, 1, 10, 10, 1_000))
        .unwrap();
    limited
        .register(TenantSpec::new(2, 1, 10, 10, 1_000))
        .unwrap();
    assert_eq!(
        limited.register(TenantSpec::new(3, 1, 10, 10, 1_000)),
        Err(BudgetArbiterError::TenantLimit {
            limit: 2,
            registered: 2,
        })
    );
    assert_eq!(
        limited.register(TenantSpec::new(2, 1, 10, 10, 1_000)),
        Err(BudgetArbiterError::DuplicateTenant { key: 2 })
    );

    // Round index is exclusive: round 4 is the first rejected round.
    assert_eq!(
        limited.arbitrate(4, &hungry(&[1, 2])),
        Err(BudgetArbiterError::RoundLimit { round: 4, limit: 4 })
    );
    assert!(limited.arbitrate(3, &hungry(&[1, 2])).is_ok());

    // A work limit one unit under the bound rejects the pass before allocating.
    let bound = arbitration_work_bound(2);
    let mut starved =
        BudgetArbiter::new(BudgetArbiterConfig::new(1_000, 16, 16, bound - 1).unwrap());
    starved
        .register(TenantSpec::new(1, 1, 10, 10, 1_000))
        .unwrap();
    starved
        .register(TenantSpec::new(2, 1, 10, 10, 1_000))
        .unwrap();
    assert_eq!(
        starved.arbitrate(0, &hungry(&[1, 2])),
        Err(BudgetArbiterError::WorkLimit {
            required: bound,
            limit: bound - 1,
        })
    );
}

#[test]
fn request_table_must_cover_every_tenant_exactly_once() {
    let arbiter = arbiter(
        1_000,
        &[
            TenantSpec::new(1, 0, 10, 10, 1_000),
            TenantSpec::new(2, 0, 10, 10, 1_000),
        ],
    );
    assert_eq!(
        arbiter.arbitrate(0, &hungry(&[1])),
        Err(BudgetArbiterError::RequestCountMismatch {
            requests: 1,
            tenants: 2,
        })
    );
    assert_eq!(
        arbiter.arbitrate(0, &hungry(&[1, 1])),
        Err(BudgetArbiterError::DuplicateRequest { key: 1 })
    );
    assert_eq!(
        arbiter.arbitrate(0, &hungry(&[1, 3])),
        Err(BudgetArbiterError::UnknownRequest { key: 3 })
    );
    assert!(arbiter.arbitrate(0, &hungry(&[1, 2])).is_ok());
}

// ---------------------------------------------------------------------------
// Runtime invariants (a), (b) and (d).
// ---------------------------------------------------------------------------

#[test]
fn total_grant_never_exceeds_capacity_and_stays_inside_each_contract() {
    let shapes = [0_u64, 1, 3, 97, 1_000, u64::MAX];
    // The smallest capacity that can still accept the contracts below: their
    // reserves are 1 + 5 + 1 + 7 = 14, which is the registration-time bound.
    let capacities = [14_u64, 15, 61, 400, 10_000];
    for &capacity in &capacities {
        for &request in &shapes {
            for &held in &shapes {
                let specs = [
                    TenantSpec::new(1, 1, 2, 4, 1_000),
                    TenantSpec::new(2, 5, 9, 9, 2_000),
                    TenantSpec::new(3, 0, 12, 12, 1),
                    TenantSpec::new(4, 7, 7, 7, 1_000),
                ];
                let arbiter = arbiter(capacity, &specs);
                let bids: Vec<BudgetRequest> = specs
                    .iter()
                    .map(|spec| BudgetRequest::new(spec.key, request, held))
                    .collect();
                let plan = arbiter.arbitrate(0, &bids).unwrap();

                assert!(
                    plan.granted <= capacity,
                    "granted {} over capacity {capacity}",
                    plan.granted
                );
                assert_eq!(plan.granted, total_granted(&plan));
                assert_eq!(plan.residual, capacity - plan.granted);
                for allocation in &plan.allocations {
                    let spec = arbiter.tenant(allocation.key).copied().unwrap();
                    assert!(
                        allocation.granted <= request.min(spec.ceiling),
                        "tenant {} granted {} above min(request {}, ceiling {})",
                        allocation.key,
                        allocation.granted,
                        request,
                        spec.ceiling
                    );
                    assert!(
                        allocation.granted >= allocation.reserved,
                        "tenant {} granted below its reservation",
                        allocation.key
                    );
                    assert_eq!(
                        allocation.evicted,
                        allocation.held.saturating_sub(allocation.retained)
                    );
                    assert!(
                        allocation.retained >= allocation.held.min(spec.floor),
                        "tenant {} evicted below its floor",
                        allocation.key
                    );
                    assert!(allocation.over_ceiling <= allocation.evicted);
                }
            }
        }
    }
}

#[test]
fn floor_is_honoured_under_unbounded_competing_requests() {
    let specs = [
        TenantSpec::new(1, 100, 400, 450, 1_000),
        TenantSpec::new(2, 200, 400, 450, 1_000),
        TenantSpec::new(3, 300, 400, 450, 1_000),
    ];
    let arbiter = arbiter(1_000, &specs);
    let plan = arbiter.arbitrate(0, &hungry(&[1, 2, 3])).unwrap();
    for spec in specs {
        let granted = allocation(&plan, spec.key).granted;
        assert!(
            granted >= spec.floor,
            "tenant {} got {granted} below floor {}",
            spec.key,
            spec.floor
        );
        assert!(
            granted <= spec.ceiling,
            "tenant {} got {granted} above ceiling {}",
            spec.key,
            spec.ceiling
        );
    }
    assert_eq!(plan.granted, 1_000, "every byte is accounted for");
    assert_eq!(plan.residual, 0);
}

// ---------------------------------------------------------------------------
// Invariant (c): no starvation, with the closed-form bound as an assertion.
// ---------------------------------------------------------------------------

#[test]
fn a_tenant_asking_below_its_guarantee_is_demand_limited_not_starved() {
    // The tenant wanted 5 with a floor of 10: it got all 5, so the shortfall is
    // its own demand, not the arbiter's choice. Distinguishing the two is what
    // keeps the reason field honest in a telemetry dashboard.
    let arbiter = arbiter(1_000, &[TenantSpec::new(1, 10, 20, 20, 1_000)]);
    let plan = arbiter.arbitrate(0, &bids(&[(1, 5, 0)])).unwrap();
    let entry = allocation(&plan, 1);
    assert_eq!(entry.granted, 5);
    assert_eq!(entry.request, 5);
    assert_eq!(entry.reason, GrantReason::DemandLimited);

    // Asking for the guarantee itself flips the reason: the reservation, not the
    // demand, is what bounds the grant.
    let full = arbiter.arbitrate(1, &bids(&[(1, 10, 0)])).unwrap();
    assert_eq!(allocation(&full, 1).granted, 10);
    assert_eq!(allocation(&full, 1).reason, GrantReason::Guaranteed);
}

#[test]
fn a_persistent_tenant_is_guaranteed_its_minimum_in_one_round() {
    assert_eq!(GUARANTEE_ROUNDS_UPPER_BOUND, 1);

    // Tenant 7 is small and polite; the four bullies claim ten times the weight
    // and ask for every byte available. The contract still binds the arbiter.
    let small = TenantSpec::new(7, 10, 20, 20, 1);
    let arbiter = arbiter(
        1_000,
        &[
            small,
            TenantSpec::new(1, 1, 1_000, 1_000, 10_000),
            TenantSpec::new(2, 1, 1_000, 1_000, 10_000),
            TenantSpec::new(3, 1, 1_000, 1_000, 10_000),
            TenantSpec::new(4, 1, 1_000, 1_000, 10_000),
        ],
    );
    let guarantee = small.guarantee();
    assert_eq!(guarantee, 10, "min(target 20, max(floor 10, 1))");
    for round in 0..=GUARANTEE_ROUNDS_UPPER_BOUND + 63 {
        let plan = arbiter.arbitrate(round, &hungry(&[1, 2, 3, 4, 7])).unwrap();
        let granted = allocation(&plan, 7).granted;
        assert!(
            granted >= guarantee,
            "round {round}: tenant 7 got {granted} below its guarantee {guarantee}"
        );
        assert!(granted <= small.ceiling);
        assert_eq!(plan.granted, 1_000, "round {round} under-fills capacity");
    }
}

#[test]
fn a_best_effort_tenant_still_receives_one_unit_every_round() {
    // A zero floor is a best-effort contract, not a starvation contract: the
    // reserve of one unit keeps the guarantee meaningful.
    let small = TenantSpec::new(9, 0, 1, 1, 1);
    let arbiter = arbiter(
        64,
        &[
            small,
            TenantSpec::new(1, 1, 64, 64, 10_000),
            TenantSpec::new(2, 1, 64, 64, 10_000),
        ],
    );
    assert_eq!(small.reserve(), 1);
    assert_eq!(small.guarantee(), 1);
    for round in 0..64 {
        let plan = arbiter.arbitrate(round, &hungry(&[1, 2, 9])).unwrap();
        assert_eq!(allocation(&plan, 9).granted, 1, "round {round}");
    }
}

// ---------------------------------------------------------------------------
// Invariant (d): weighted residual sharing.
// ---------------------------------------------------------------------------

#[test]
fn residual_is_shared_by_fixed_point_weight() {
    let specs = [
        TenantSpec::new(1, 0, 1_000, 1_000, 2_000),
        TenantSpec::new(2, 0, 1_000, 1_000, 1_000),
        TenantSpec::new(3, 0, 1_000, 1_000, 1_000),
    ];
    let arbiter = arbiter(EXACT_CAPACITY, &specs);
    let plan = arbiter.arbitrate(0, &hungry(&[1, 2, 3])).unwrap();
    // One reserved unit each, then the 397-unit residual splits 2:1:1 with the
    // division leftover going to the largest remainder (tenant 1).
    assert_eq!(allocation(&plan, 1).granted, 200);
    assert_eq!(allocation(&plan, 2).granted, 100);
    assert_eq!(allocation(&plan, 3).granted, 100);
    assert_eq!(plan.granted, EXACT_CAPACITY);
    assert_eq!(plan.residual, 0);
    for spec in specs {
        assert_eq!(allocation(&plan, spec.key).reason, GrantReason::Weighted);
    }
}

#[test]
fn a_demand_saturated_tenant_spills_its_share_to_the_next_sweep() {
    // Tenant 1 stops at its 50-unit demand; the rest of the pool keeps flowing to
    // tenant 2 instead of being held for a tenant that no longer wants it.
    let specs = [
        TenantSpec::new(1, 1, 50, 50, 4_000),
        TenantSpec::new(2, 1, 1_000, 1_000, 1_000),
    ];
    let arbiter = arbiter(300, &specs);
    let plan = arbiter.arbitrate(0, &hungry(&[1, 2])).unwrap();
    assert_eq!(allocation(&plan, 1).granted, 50);
    assert_eq!(allocation(&plan, 2).granted, 250);
    assert_eq!(plan.granted, 300);
    assert_eq!(allocation(&plan, 1).reason, GrantReason::Weighted);
    assert_eq!(allocation(&plan, 2).reason, GrantReason::Weighted);
}

#[test]
fn reservation_a_tenant_does_not_use_is_lent_and_returned_next_round() {
    // Round 0: the terrain tenant holds a 60-unit reservation but asks for
    // nothing, so those 60 units are lendable and the HLOD tenant takes them.
    // Round 1: the terrain tenant asks again and its reservation is honoured
    // first, in one round, before any residual sharing.
    let specs = [
        TenantSpec::new(1, 60, 60, 60, 1_000),
        TenantSpec::new(2, 0, 100, 100, 1_000),
    ];
    let arbiter = arbiter(100, &specs);

    let idle = arbiter
        .arbitrate(0, &bids(&[(1, 0, 60), (2, 100, 0)]))
        .unwrap();
    assert_eq!(allocation(&idle, 1).granted, 0);
    assert_eq!(allocation(&idle, 1).reason, GrantReason::Idle);
    assert_eq!(allocation(&idle, 2).granted, 100);
    assert_eq!(idle.lent, 60, "the unused reservation is lendable");
    assert_eq!(idle.granted, 100);
    assert_eq!(idle.residual, 0);

    let reclaimed = arbiter
        .arbitrate(1, &bids(&[(1, 60, 0), (2, 100, 100)]))
        .unwrap();
    assert_eq!(allocation(&reclaimed, 1).granted, 60);
    assert_eq!(reclaimed.lent, 0);
    assert_eq!(allocation(&reclaimed, 2).granted, 40);
    assert_eq!(reclaimed.granted, 100);
}

#[test]
fn idle_tenants_never_consume_capacity() {
    let specs = [
        TenantSpec::new(1, 10, 100, 100, 1_000),
        TenantSpec::new(2, 0, 500, 600, 1_000),
    ];
    let arbiter = arbiter(1_000, &specs);
    let plan = arbiter
        .arbitrate(0, &bids(&[(1, 0, 0), (2, 500, 0)]))
        .unwrap();
    assert_eq!(allocation(&plan, 1).granted, 0);
    assert_eq!(allocation(&plan, 1).reason, GrantReason::Idle);
    assert_eq!(allocation(&plan, 2).granted, 500);
    assert_eq!(plan.granted, 500);
    assert_eq!(plan.residual, 500);
}

// ---------------------------------------------------------------------------
// Invariant (e): replay determinism and order independence.
// ---------------------------------------------------------------------------

#[test]
fn arbitration_replays_bit_identically_and_ignores_registration_order() {
    let specs = [
        TenantSpec::new(30, 10, 40, 50, 3_000),
        TenantSpec::new(10, 5, 20, 20, 1_000),
        TenantSpec::new(20, 0, 60, 60, 2_000),
    ];
    let forward = arbiter(120, &specs);
    let reordered = arbiter(120, &[specs[2], specs[0], specs[1]]);

    let primary = hungry(&[30, 10, 20]);
    let shuffled = hungry(&[20, 30, 10]);
    let first = forward.arbitrate(3, &primary).unwrap();
    let replay = forward.arbitrate(3, &primary).unwrap();
    let other = reordered.arbitrate(3, &shuffled).unwrap();

    assert_eq!(first, replay, "same input must replay bit for bit");
    assert_eq!(first.digest(), replay.digest());
    assert_eq!(first, other, "registration and bid order must not matter");
    assert_eq!(first.digest(), other.digest());
    let keys: Vec<u64> = first.allocations.iter().map(|entry| entry.key).collect();
    assert_eq!(keys, vec![10, 20, 30], "output is sorted by stable key");
}

// ---------------------------------------------------------------------------
// Eviction advice.
// ---------------------------------------------------------------------------

#[test]
fn eviction_ladder_never_pushes_holdings_below_the_floor() {
    let spec = TenantSpec::new(1, 100, 200, 200, 1_000);
    let arbiter = arbiter(1_000, &[spec]);

    // Holding 500 against a 200-unit ceiling: 300 bytes are non-negotiable and
    // the remaining 100 is the part above this round's grant.
    let plan = arbiter.arbitrate(0, &bids(&[(1, 0, 500)])).unwrap();
    let entry = allocation(&plan, 1);
    assert_eq!(entry.granted, 0);
    assert_eq!(entry.retained, 100, "the floor is retained, not evicted");
    assert_eq!(entry.evicted, 400);
    assert_eq!(entry.over_ceiling, 300);
    assert_eq!(entry.over_grant(), 100);

    // Holding inside the ceiling but above the grant: nothing is
    // non-negotiable, the whole excess is a soft request.
    let inside = arbiter.arbitrate(1, &bids(&[(1, 0, 180)])).unwrap();
    let entry = allocation(&inside, 1);
    assert_eq!(entry.retained, 100);
    assert_eq!(entry.evicted, 80);
    assert_eq!(entry.over_ceiling, 0);
    assert_eq!(entry.over_grant(), 80);

    // Holding below the floor is not evicted at all: eviction only ever
    // removes bytes, it never grows a tenant to reach its floor.
    let below = arbiter.arbitrate(2, &bids(&[(1, 0, 50)])).unwrap();
    let entry = allocation(&below, 1);
    assert_eq!(entry.retained, 50);
    assert_eq!(entry.evicted, 0);

    // A grant above the floor raises the retained amount above it.
    let grown = arbiter.arbitrate(3, &bids(&[(1, 200, 0)])).unwrap();
    let entry = allocation(&grown, 1);
    assert_eq!(entry.granted, 200);
    assert_eq!(entry.retained, 200);
    assert_eq!(entry.evicted, 0);
}

#[test]
fn holdings_above_a_shrunk_capacity_are_fully_released() {
    let spec = TenantSpec::new(1, 10, 100, 100, 1_000);
    let arbiter = arbiter(100, &[spec]);
    let plan = arbiter.arbitrate(0, &bids(&[(1, 10, 10_000)])).unwrap();
    let entry = allocation(&plan, 1);
    assert_eq!(entry.granted, 10);
    assert_eq!(entry.retained, 10);
    assert_eq!(entry.evicted, 9_990);
    assert_eq!(entry.over_ceiling, 9_900);
    assert_eq!(entry.over_grant(), 90);
}

// ---------------------------------------------------------------------------
// Work accounting.
// ---------------------------------------------------------------------------

#[test]
fn work_bound_is_closed_form_and_never_exceeded_by_a_pass() {
    // 8 tenants: 8 base + 8*24 normalization + 8*8*12 sweep slots = 968.
    assert_eq!(arbitration_work_bound(8), 968);
    assert_eq!(arbitration_work_bound(0), 8);
    assert_eq!(
        arbitration_work_bound(1),
        8 + WORK_PER_TENANT + WORK_PER_SWEEP_SLOT
    );

    let specs: Vec<TenantSpec> = (0..8)
        .map(|key| TenantSpec::new(key, 10, 100, 200, 1_000))
        .collect();
    let arbiter = arbiter(1_000, &specs);
    let keys: Vec<u64> = (0..8).collect();
    let plan = arbiter.arbitrate(0, &hungry(&keys)).unwrap();
    assert_eq!(plan.work.tenants, 8);
    assert!(
        plan.work.units() <= arbitration_work_bound(8),
        "charged {} above the closed-form bound",
        plan.work.units()
    );
    assert_eq!(arbiter.worst_case_work(), arbitration_work_bound(8));
}

// ---------------------------------------------------------------------------
// Plug-in evidence: the arbiter narrows the existing HLOD budget type and the
// unmodified selector obeys it.
// ---------------------------------------------------------------------------

#[test]
fn a_grant_narrows_the_hlod_budget_without_raising_it() {
    let base = HlodStreamingBudget::new(16, 16, 64, 1_000);
    assert_eq!(
        <HlodStreamingBudget as TenantBudget>::fit_to_grant(base, 0, 1),
        None,
        "zero grant affords no work"
    );
    assert_eq!(
        <HlodStreamingBudget as TenantBudget>::fit_to_grant(base, 50, 100),
        None,
        "a grant below one work unit affords no work"
    );
    assert_eq!(
        <HlodStreamingBudget as TenantBudget>::fit_to_grant(base, 1_000, 0),
        None,
        "a zero scale cannot convert"
    );
    let narrowed = <HlodStreamingBudget as TenantBudget>::fit_to_grant(base, 500, 100).unwrap();
    assert_eq!(narrowed.max_work, 5);
    assert_eq!(
        narrowed.max_requests, base.max_requests,
        "only work narrows"
    );
    assert_eq!(narrowed.max_clusters, base.max_clusters);
    assert_eq!(narrowed.max_transitions, base.max_transitions);

    let clamped = <HlodStreamingBudget as TenantBudget>::fit_to_grant(base, u64::MAX, 1).unwrap();
    assert_eq!(
        clamped.max_work, base.max_work,
        "a grant never raises a cap"
    );

    let mut previous = 0;
    for units in [100, 200, 400, 800, 1_600] {
        let work = <HlodStreamingBudget as TenantBudget>::fit_to_grant(base, units, 100)
            .unwrap()
            .max_work;
        assert!(work >= previous, "narrowing must be monotone in the grant");
        previous = work;
    }
}

#[test]
fn narrowed_hlod_budget_defers_work_the_grant_cannot_pay() {
    let cluster = HlodStreamingCluster::new(
        HlodCluster::new(
            1,
            vec![1],
            vec![HlodLevel {
                asset_key: 11,
                enter_distance: 0,
                transition_width: 10,
            }],
        )
        .unwrap(),
        [0, 0, 0],
        vec![40],
    )
    .unwrap();
    let clusters = vec![cluster];
    let view = HlodView::new([0, 0, 0]);
    let base = HlodStreamingBudget::new(4, 4, 8, 1_000);

    // A grant of 20 bytes at 1 byte per work unit affords 20 work units: the
    // 40-unit bootstrap load is deferred, and nothing is requested.
    let tight = <HlodStreamingBudget as TenantBudget>::fit_to_grant(base, 20, 1).unwrap();
    assert_eq!(tight.max_work, 20);
    let selector = HlodStreamingSelector::new(HlodStreamingConfig::new(tight, 0, 2, 8)).unwrap();
    let mut state = HlodStreamingState::new();
    let plan = selector.plan(0, view, &clusters, &mut state).unwrap();
    assert_eq!(plan.requests.len(), 0, "no request fits the grant");
    assert_eq!(plan.deferrals.work, 1);
    assert_eq!(
        state.cluster(1).map(|residency| residency.state_of(0)),
        Some(None),
        "the cluster is tracked but no level was reserved"
    );

    // The same selector with the tenant's full grant admits the load unchanged.
    let full = <HlodStreamingBudget as TenantBudget>::fit_to_grant(base, 100, 1).unwrap();
    assert_eq!(full.max_work, 100);
    let selector = HlodStreamingSelector::new(HlodStreamingConfig::new(full, 0, 2, 8)).unwrap();
    let mut state = HlodStreamingState::new();
    let plan = selector.plan(0, view, &clusters, &mut state).unwrap();
    assert_eq!(plan.requests.len(), 1);
    assert_eq!(plan.requests[0].kind, HlodRequestKind::Load);
    assert_eq!(plan.deferrals.work, 0);
    assert_eq!(
        state.cluster(1).map(|residency| residency.state_of(0)),
        Some(Some(HlodAssetState::Requested)),
        "the unmodified selector committed the reserved slot"
    );
    let _: Option<&HlodClusterResidency> = state.cluster(1);
}

// ---------------------------------------------------------------------------
// Honest performance measurement: 8 tenants over 1000 rounds, debug profile.
// ---------------------------------------------------------------------------

#[test]
fn eight_tenants_over_a_thousand_rounds_stay_inside_the_work_bound() {
    let specs: Vec<TenantSpec> = (0..8)
        .map(|key| TenantSpec::new(key, 20, 300, 400, 1_000 + key as u32 * 100))
        .collect();
    let arbiter = arbiter(2_000, &specs);
    let keys: Vec<u64> = (0..8).collect();
    let table = hungry(&keys);

    let started = Instant::now();
    let mut digest = 0_u64;
    let mut work = 0_u64;
    for round in 0..1_000 {
        let plan = arbiter.arbitrate(round, &table).unwrap();
        digest ^= plan.digest();
        work += plan.work.units();
        assert!(plan.granted <= 2_000);
    }
    let elapsed = started.elapsed();
    let per_pass = elapsed.as_nanos() as f64 / 1_000.0;
    std::println!(
        "arbiter: 8 tenants x 1000 rounds in {elapsed:?} ({per_pass:.0} ns/pass, \
         {work} charged work units, digest {digest:016x})"
    );
    assert_eq!(
        arbiter.arbitrate(999, &table).unwrap().work.units(),
        work / 1_000
    );
}
