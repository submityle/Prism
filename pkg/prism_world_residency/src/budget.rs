//! Deterministic multi-tenant residency budget arbitration.
//!
//! Residency is a shared pool. HLOD levels, terrain morph residency, the scene
//! tree and scatter all charge the same bytes, and until now the pool was
//! first-come first-served: the consumer that asked last simply waited for
//! someone else to release. There was no reservation, no borrowing and no
//! fairness guarantee, so a low-volume consumer could be starved indefinitely by
//! a high-volume one.
//!
//! This module is the missing cross-tenant arbiter. A tenant (consumer)
//! registers a *contract* — a guaranteed floor, an expected target, a hard
//! ceiling and a fixed-point weight — and every round the arbiter turns
//! "how much each tenant asks for + how much each tenant already holds + the
//! global capacity" into "how much each tenant may hold this round and how much
//! it must evict". The output is a pure function of its input: integers only,
//! ordered by stable tenant key, so a recorded request stream replays bit for
//! bit.
//!
//! The arbiter is a *cap*, never a grant of extra work: it only narrows what a
//! consumer would otherwise do, and [`TenantBudget`] is the plug point that
//! feeds the verdict into an existing consumer budget (for example
//! [`HlodStreamingBudget`]) without changing that consumer's own semantics.
//!
//! # Allocation in one round
//!
//! Every tenant first becomes a *demand* `cap = min(request, ceiling)` — a
//! tenant never holds more than it asks for or more than its ceiling. Then:
//!
//! 1. **Reservation.** Each tenant receives `min(cap, max(floor, 1))`. The
//!    registration-time invariant `Σ max(floor, 1) ≤ capacity` makes this phase
//!    unconditionally affordable, which is exactly why the arbiter rejects such
//!    a configuration instead of discovering the problem at runtime.
//! 2. **Weighted residual.** Whatever the reservations left over — including
//!    reservation a tenant did not claim and therefore *lent* to the pool — is
//!    distributed over the still-hungry tenants in proportion to their
//!    fixed-point weights, with integer-division leftovers handed out by largest
//!    remainder (ties by ascending key). Tenants whose demand is satisfied stop
//!    participating and their withheld share spills to the next sweep, so the
//!    fill is a weighted water-filling and never over-allocates.
//! 3. **Eviction advice.** A tenant holding more than it may keep is told how
//!    many bytes to release and how much it retains. Holdings are never pushed
//!    below the floor, so a tenant is not churned between floor and zero.
//!
//! # No starvation
//!
//! Because phase 1 is unconditional and its reserve is checked at registration,
//! a tenant that asks for at least its guarantee `min(target, max(floor, 1))` is
//! granted at least that much in **one round** — regardless of how aggressively
//! the other tenants request. That closed-form bound is
//! [`GUARANTEE_ROUNDS_UPPER_BOUND`], and it is a property of the accepted
//! configuration rather than of the request stream, so it cannot regress under
//! adversarial load.

use alloc::vec::Vec;
use core::fmt;

use crate::hlod_streaming::HlodStreamingBudget;

/// Fixed work charged by one arbitration pass for call setup and limit checks.
pub const ARBITER_BASE_WORK: u64 = 8;

/// Work charged per registered tenant for normalization, reservation and
/// eviction advice, whether or not the tenant asks for anything.
pub const WORK_PER_TENANT: u64 = 24;

/// Work charged per tenant visited by one weighted water-filling sweep.
///
/// A sweep either satisfies every still-hungry tenant or saturates at least one
/// of them, so a pass performs at most `tenants` sweeps and the pass charges at
/// most `tenants * tenants` sweep slots.
pub const WORK_PER_SWEEP_SLOT: u64 = 12;

/// Closed-form upper bound, in rounds, on how long a continuously requesting
/// tenant waits for its guarantee.
///
/// The bound is one round because the guarantee is a registration-time
/// invariant: [`BudgetArbiter::register`] rejects a configuration whose minimum
/// reserve does not fit the capacity, so the reservation phase always succeeds
/// in full.
pub const GUARANTEE_ROUNDS_UPPER_BOUND: u64 = 1;

/// Worst-case work charged by one pass over `tenants` tenants.
///
/// This is the value [`BudgetArbiter::arbitrate`] checks against the configured
/// work limit *before* it allocates anything, so a pass that could exceed the
/// limit is rejected without a partial result.
pub const fn arbitration_work_bound(tenants: u32) -> u64 {
    let count = tenants as u64;
    ARBITER_BASE_WORK
        .saturating_add(count.saturating_mul(WORK_PER_TENANT))
        .saturating_add(
            count
                .saturating_mul(count)
                .saturating_mul(WORK_PER_SWEEP_SLOT),
        )
}

/// Why a tenant contract was rejected at registration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TenantConfigError {
    /// The hard ceiling is zero, so the tenant could never hold a byte.
    ZeroCeiling,
    /// The expected target is zero, so the tenant could never be guaranteed a
    /// byte even though zero-weight contracts are meaningless.
    ZeroTarget,
    /// The weight is zero, so the tenant would never receive a residual share.
    /// Weights are fixed-point and measured in per-mille: `1_000` is one share.
    ZeroWeight,
    /// The floor sits above the hard ceiling.
    FloorAboveCeiling {
        /// Declared guaranteed floor, in residency units.
        floor: u64,
        /// Declared hard ceiling, in residency units.
        ceiling: u64,
    },
    /// The expected target sits above the hard ceiling.
    TargetAboveCeiling {
        /// Declared expected target, in residency units.
        target: u64,
        /// Declared hard ceiling, in residency units.
        ceiling: u64,
    },
    /// The guaranteed floor sits above the expected target, which would make
    /// the guarantee stronger than the expectation.
    FloorAboveTarget {
        /// Declared guaranteed floor, in residency units.
        floor: u64,
        /// Declared expected target, in residency units.
        target: u64,
    },
}

impl fmt::Display for TenantConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroCeiling => f.write_str("ceiling is zero"),
            Self::ZeroTarget => f.write_str("target is zero"),
            Self::ZeroWeight => f.write_str("weight is zero"),
            Self::FloorAboveCeiling { floor, ceiling } => {
                write!(f, "floor {floor} is above ceiling {ceiling}")
            }
            Self::TargetAboveCeiling { target, ceiling } => {
                write!(f, "target {target} is above ceiling {ceiling}")
            }
            Self::FloorAboveTarget { floor, target } => {
                write!(f, "floor {floor} is above target {target}")
            }
        }
    }
}

/// The contract one residency consumer registers with the arbiter.
///
/// All quantities are residency units (bytes in practice). `weight_milli` is a
/// fixed-point share used only for the residual phase, so `2_000` receives twice
/// the residual of `1_000` when both are still hungry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TenantSpec {
    /// Stable identity. Doubles as the tie-break and output sort key, so it must
    /// be unique and independent of registration order.
    pub key: u64,
    /// Guaranteed floor: the arbiter protects this many units from eviction and
    /// reserves them every round. Zero means "one unit of reserve, best effort
    /// beyond that".
    pub floor: u64,
    /// Expected residency: the point the contract stops asking for and the
    /// guarantee is measured against. Must be at least one.
    pub target: u64,
    /// Hard ceiling: the most this tenant may ever hold. Must be at least one.
    pub ceiling: u64,
    /// Fixed-point residual weight in per-mille. Must be at least one.
    pub weight_milli: u32,
}

impl TenantSpec {
    /// Creates a tenant contract.
    pub const fn new(key: u64, floor: u64, target: u64, ceiling: u64, weight_milli: u32) -> Self {
        Self {
            key,
            floor,
            target,
            ceiling,
            weight_milli,
        }
    }

    /// Returns the reservation this tenant claims unconditionally each round.
    ///
    /// A zero floor still reserves one unit so the no-starvation bound holds for
    /// best-effort tenants too.
    pub const fn reserve(self) -> u64 {
        if self.floor == 0 {
            1
        } else {
            self.floor
        }
    }

    /// Returns the amount the arbiter guarantees the tenant when it asks for it.
    pub const fn guarantee(self) -> u64 {
        let reserve = self.reserve();
        if self.target < reserve {
            self.target
        } else {
            reserve
        }
    }

    /// Validates the contract in a fixed order so a rejection is deterministic.
    pub const fn validate(self) -> Result<(), TenantConfigError> {
        if self.ceiling == 0 {
            return Err(TenantConfigError::ZeroCeiling);
        }
        if self.target == 0 {
            return Err(TenantConfigError::ZeroTarget);
        }
        if self.weight_milli == 0 {
            return Err(TenantConfigError::ZeroWeight);
        }
        if self.floor > self.ceiling {
            return Err(TenantConfigError::FloorAboveCeiling {
                floor: self.floor,
                ceiling: self.ceiling,
            });
        }
        if self.target > self.ceiling {
            return Err(TenantConfigError::TargetAboveCeiling {
                target: self.target,
                ceiling: self.ceiling,
            });
        }
        if self.floor > self.target {
            return Err(TenantConfigError::FloorAboveTarget {
                floor: self.floor,
                target: self.target,
            });
        }
        Ok(())
    }
}

/// Hard limits of one arbiter.
///
/// The three dimensions are fail-closed: tenant count, round index and reserved
/// work are all rejected rather than clamped, so a caller cannot silently run a
/// configuration the arbiter was not sized for.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BudgetArbiterConfig {
    /// Total residency units shared by every tenant.
    pub capacity: u64,
    /// Maximum number of registered tenants.
    pub max_tenants: u32,
    /// Exclusive upper bound on the round index accepted by
    /// [`BudgetArbiter::arbitrate`].
    pub max_rounds: u64,
    /// Maximum work one pass may charge. See [`arbitration_work_bound`].
    pub max_work: u64,
}

impl BudgetArbiterConfig {
    /// Creates a configuration, or `None` when any limit is zero.
    pub const fn new(
        capacity: u64,
        max_tenants: u32,
        max_rounds: u64,
        max_work: u64,
    ) -> Option<Self> {
        if capacity == 0 || max_tenants == 0 || max_rounds == 0 || max_work == 0 {
            None
        } else {
            Some(Self {
                capacity,
                max_tenants,
                max_rounds,
                max_work,
            })
        }
    }
}

/// One tenant's bid for the round.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BudgetRequest {
    /// Stable tenant identity, matching a registered [`TenantSpec::key`].
    pub key: u64,
    /// Units this tenant wants to hold this round.
    pub request: u64,
    /// Units this tenant currently holds, which is what eviction is measured
    /// against.
    pub held: u64,
}

impl BudgetRequest {
    /// Creates a bid.
    pub const fn new(key: u64, request: u64, held: u64) -> Self {
        Self { key, request, held }
    }
}

/// Why a tenant received what it did.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GrantReason {
    /// The tenant asked for nothing and holds nothing.
    Idle,
    /// The tenant asked for less than its guarantee (or its ceiling sits below
    /// it), so it received everything it could be given and nothing was
    /// withheld from it.
    DemandLimited,
    /// The tenant received exactly its guaranteed minimum and no residual share.
    Guaranteed,
    /// The tenant received more than its guaranteed minimum from the weighted
    /// residual phase.
    Weighted,
}

/// The arbitration verdict for one tenant.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TenantAllocation {
    /// Stable tenant identity.
    pub key: u64,
    /// Units requested this round.
    pub request: u64,
    /// Units held before this round.
    pub held: u64,
    /// Units the tenant may hold after this round. Never above
    /// `min(request, ceiling)`.
    pub granted: u64,
    /// The guaranteed minimum applied this round, before any residual share.
    pub reserved: u64,
    /// Units retained after eviction: `granted`, but never below the floor when
    /// the tenant already held that much.
    pub retained: u64,
    /// Units to release: `held - retained`.
    pub evicted: u64,
    /// The part of [`Self::evicted`] that was above the hard ceiling and is
    /// therefore non-negotiable.
    pub over_ceiling: u64,
    /// Why the grant has this size.
    pub reason: GrantReason,
}

impl TenantAllocation {
    /// Returns the part of the eviction that is a soft request: above this
    /// round's grant but inside the ceiling.
    pub const fn over_grant(self) -> u64 {
        self.evicted.saturating_sub(self.over_ceiling)
    }
}

/// Work charged by one pass, reported for telemetry and budgeting.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BudgetWork {
    /// Tenants visited.
    pub tenants: u32,
    /// Weighted water-filling sweeps performed.
    pub sweeps: u32,
}

impl BudgetWork {
    /// Returns the charged work units.
    pub const fn units(self) -> u64 {
        let tenants = self.tenants as u64;
        ARBITER_BASE_WORK
            .saturating_add(tenants.saturating_mul(WORK_PER_TENANT))
            .saturating_add(
                (self.sweeps as u64)
                    .saturating_mul(tenants)
                    .saturating_mul(WORK_PER_SWEEP_SLOT),
            )
    }
}

/// Complete, replayable output of one arbitration round.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BudgetPlan {
    /// Round index this plan was derived for.
    pub round: u64,
    /// Global capacity the pass arbitrated.
    pub capacity: u64,
    /// Units granted across every tenant.
    pub granted: u64,
    /// Capacity left unclaimed because total demand was smaller than capacity.
    pub residual: u64,
    /// Reservation a tenant did not claim this round and that was therefore
    /// lendable to the others.
    pub lent: u64,
    /// One allocation per registered tenant, ordered by ascending key.
    pub allocations: Vec<TenantAllocation>,
    /// Work the pass charged.
    pub work: BudgetWork,
}

impl BudgetPlan {
    /// Returns the allocation for one tenant.
    pub fn allocation(&self, key: u64) -> Option<&TenantAllocation> {
        self.allocations
            .binary_search_by_key(&key, |allocation| allocation.key)
            .ok()
            .map(|index| &self.allocations[index])
    }

    /// Returns a stable hash of the complete plan.
    ///
    /// Two passes over the same input produce the same value, which lets a
    /// caller log or compare a plan without retaining every record.
    pub fn digest(&self) -> u64 {
        let mut hash = FNV_OFFSET;
        digest_mix(&mut hash, self.round);
        digest_mix(&mut hash, self.capacity);
        digest_mix(&mut hash, self.granted);
        digest_mix(&mut hash, self.residual);
        digest_mix(&mut hash, self.lent);
        digest_mix(&mut hash, self.allocations.len() as u64);
        for allocation in &self.allocations {
            digest_mix(&mut hash, allocation.key);
            digest_mix(&mut hash, allocation.request);
            digest_mix(&mut hash, allocation.held);
            digest_mix(&mut hash, allocation.granted);
            digest_mix(&mut hash, allocation.reserved);
            digest_mix(&mut hash, allocation.retained);
            digest_mix(&mut hash, allocation.evicted);
            digest_mix(&mut hash, allocation.over_ceiling);
            digest_mix(&mut hash, allocation.reason as u64);
        }
        digest_mix(&mut hash, u64::from(self.work.tenants));
        digest_mix(&mut hash, u64::from(self.work.sweeps));
        hash
    }
}

/// Errors returned by the arbiter.
///
/// Every variant carries the rejected value so a failing configuration is
/// actionable rather than merely fatal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BudgetArbiterError {
    /// A tenant contract is internally inconsistent.
    InvalidTenant {
        /// Stable tenant identity.
        key: u64,
        /// Which clause failed and the two values that disagree.
        reason: TenantConfigError,
    },
    /// Two tenants share one stable identity.
    DuplicateTenant {
        /// Duplicated identity.
        key: u64,
    },
    /// The registered tenant count would exceed the configured limit.
    TenantLimit {
        /// Configured maximum.
        limit: u32,
        /// Number of tenants already registered.
        registered: u32,
    },
    /// The minimum reserve — `Σ max(floor, 1)` — does not fit the capacity, so
    /// the no-starvation guarantee could not be honored.
    ReserveOverCapacity {
        /// Sum of the declared floors.
        floors: u64,
        /// Sum of the reservations actually claimed, `Σ max(floor, 1)`.
        reserve: u64,
        /// Configured capacity.
        capacity: u64,
    },
    /// The round index is outside the configured lifetime.
    RoundLimit {
        /// Rejected round index.
        round: u64,
        /// Configured exclusive upper bound.
        limit: u64,
    },
    /// One pass could not be arbitrated within the configured work limit.
    WorkLimit {
        /// Worst-case work the pass would charge.
        required: u64,
        /// Configured limit.
        limit: u64,
    },
    /// The round's request table does not have exactly one bid per tenant.
    RequestCountMismatch {
        /// Bids supplied.
        requests: u32,
        /// Tenants registered.
        tenants: u32,
    },
    /// A bid names a tenant that was never registered.
    UnknownRequest {
        /// Unregistered identity.
        key: u64,
    },
    /// A tenant supplied more than one bid in the same round.
    DuplicateRequest {
        /// Duplicated identity.
        key: u64,
    },
}

impl fmt::Display for BudgetArbiterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTenant { key, reason } => {
                write!(f, "tenant {key} is invalid: {reason}")
            }
            Self::DuplicateTenant { key } => write!(f, "duplicate tenant {key}"),
            Self::TenantLimit { limit, registered } => {
                write!(f, "tenant limit {limit} reached at {registered}")
            }
            Self::ReserveOverCapacity {
                floors,
                reserve,
                capacity,
            } => write!(
                f,
                "tenant reserve {reserve} (floors {floors}) exceeds capacity {capacity}"
            ),
            Self::RoundLimit { round, limit } => {
                write!(f, "round {round} is outside the configured limit {limit}")
            }
            Self::WorkLimit { required, limit } => {
                write!(f, "arbitration work {required} exceeds limit {limit}")
            }
            Self::RequestCountMismatch { requests, tenants } => {
                write!(f, "{requests} bids supplied for {tenants} tenants")
            }
            Self::UnknownRequest { key } => write!(f, "bid for unregistered tenant {key}"),
            Self::DuplicateRequest { key } => write!(f, "duplicate bid for tenant {key}"),
        }
    }
}

/// A consumer whose own per-pass budget can be narrowed to an arbitrated grant.
///
/// This is the plug point: the arbiter decides the global split, and the
/// consumer keeps owning its own budget type and its own semantics. Narrowing
/// only ever lowers a limit, so wiring the arbiter in can never make a consumer
/// do more work than its author configured.
pub trait TenantBudget: Sized {
    /// Returns a copy of `base` that admits at most `granted` residency units.
    ///
    /// `units_per_work` is the caller's conversion from residency units (bytes)
    /// to this consumer's work unit and must be at least one. `None` means the
    /// grant affords less than one work unit, which is the "no budget, no
    /// request" signal: the consumer must emit nothing this round rather than
    /// run work it cannot pay for.
    fn fit_to_grant(base: Self, granted: u64, units_per_work: u64) -> Option<Self>;
}

impl TenantBudget for HlodStreamingBudget {
    fn fit_to_grant(base: Self, granted: u64, units_per_work: u64) -> Option<Self> {
        if units_per_work == 0 {
            return None;
        }
        let affordable = granted / units_per_work;
        if affordable == 0 {
            return None;
        }
        Some(Self {
            max_work: affordable.min(base.max_work),
            ..base
        })
    }
}

/// Deterministic, order-independent multi-tenant residency arbiter.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BudgetArbiter {
    config: BudgetArbiterConfig,
    /// Registered tenants, kept sorted by ascending key so every pass and every
    /// output is independent of registration order.
    tenants: Vec<TenantSpec>,
    floor_total: u64,
    reserve_total: u64,
}

impl BudgetArbiter {
    /// Creates an arbiter with no tenants.
    pub const fn new(config: BudgetArbiterConfig) -> Self {
        Self {
            config,
            tenants: Vec::new(),
            floor_total: 0,
            reserve_total: 0,
        }
    }

    /// Returns the accepted configuration.
    pub const fn config(&self) -> BudgetArbiterConfig {
        self.config
    }

    /// Returns the registered tenants in ascending key order.
    pub fn tenants(&self) -> &[TenantSpec] {
        &self.tenants
    }

    /// Returns one registered contract.
    pub fn tenant(&self, key: u64) -> Option<&TenantSpec> {
        self.tenants
            .binary_search_by_key(&key, |spec| spec.key)
            .ok()
            .map(|index| &self.tenants[index])
    }

    /// Returns the reservation currently claimed across all tenants.
    pub const fn reserve_total(&self) -> u64 {
        self.reserve_total
    }

    /// Returns the worst-case work one pass over the registered tenants charges.
    pub fn worst_case_work(&self) -> u64 {
        arbitration_work_bound(self.tenants.len() as u32)
    }

    /// Registers one consumer contract.
    ///
    /// Validation happens here rather than at runtime: an inconsistent contract,
    /// a duplicate key, an over-limit tenant count and a reserve that does not
    /// fit the capacity are all rejected with the offending values before the
    /// arbiter can ever be asked to arbitrate.
    pub fn register(&mut self, spec: TenantSpec) -> Result<(), BudgetArbiterError> {
        spec.validate()
            .map_err(|reason| BudgetArbiterError::InvalidTenant {
                key: spec.key,
                reason,
            })?;
        if self
            .tenants
            .binary_search_by_key(&spec.key, |existing| existing.key)
            .is_ok()
        {
            return Err(BudgetArbiterError::DuplicateTenant { key: spec.key });
        }
        let registered = self.tenants.len() as u32;
        if registered >= self.config.max_tenants {
            return Err(BudgetArbiterError::TenantLimit {
                limit: self.config.max_tenants,
                registered,
            });
        }
        let floors = self.floor_total.saturating_add(spec.floor);
        let reserve = self.reserve_total.saturating_add(spec.reserve());
        if reserve > self.config.capacity {
            return Err(BudgetArbiterError::ReserveOverCapacity {
                floors,
                reserve,
                capacity: self.config.capacity,
            });
        }
        self.floor_total = floors;
        self.reserve_total = reserve;
        match self
            .tenants
            .binary_search_by_key(&spec.key, |existing| existing.key)
        {
            Ok(_) => Err(BudgetArbiterError::DuplicateTenant { key: spec.key }),
            Err(position) => {
                self.tenants.insert(position, spec);
                Ok(())
            }
        }
    }

    /// Arbitrates one round.
    ///
    /// `requests` must carry exactly one bid per registered tenant; order does
    /// not matter because the bids are matched by stable key. The result is a
    /// pure function of `(configuration, round, requests)`: it allocates nothing
    /// until every limit has been checked, so a rejected round produces no
    /// partial plan.
    pub fn arbitrate(
        &self,
        round: u64,
        requests: &[BudgetRequest],
    ) -> Result<BudgetPlan, BudgetArbiterError> {
        let config = self.config;
        if round >= config.max_rounds {
            return Err(BudgetArbiterError::RoundLimit {
                round,
                limit: config.max_rounds,
            });
        }
        let count = self.tenants.len();
        let bound = arbitration_work_bound(count as u32);
        if bound > config.max_work {
            return Err(BudgetArbiterError::WorkLimit {
                required: bound,
                limit: config.max_work,
            });
        }
        let bids = self.match_bids(requests)?;

        let mut grants: Vec<u64> = Vec::with_capacity(count);
        let mut caps: Vec<u64> = Vec::with_capacity(count);
        let mut reserved: Vec<u64> = Vec::with_capacity(count);
        let mut reserved_total = 0_u64;
        for (spec, bid) in self.tenants.iter().zip(bids.iter()) {
            let cap = bid.request.min(spec.ceiling);
            let guarantee = spec.reserve().min(spec.target);
            let reservation = cap.min(guarantee);
            reserved_total = reserved_total.saturating_add(reservation);
            caps.push(cap);
            reserved.push(reservation);
            grants.push(reservation);
        }
        let lendable = config.capacity.saturating_sub(reserved_total);
        let mut sweeps = 0_u32;
        let mut granted_total = reserved_total;
        if lendable > 0 {
            let (used, sweeps_used) = self.fill_residual(&caps, &mut grants, lendable);
            granted_total = granted_total.saturating_add(used);
            sweeps = sweeps_used;
        }

        let mut allocations: Vec<TenantAllocation> = Vec::with_capacity(count);
        for (index, (spec, bid)) in self.tenants.iter().zip(bids.iter()).enumerate() {
            let granted = grants[index];
            let reserve = reserved[index];
            let floor_kept = bid.held.min(spec.floor);
            let retained = granted.max(floor_kept);
            let evicted = bid.held.saturating_sub(retained);
            let over_ceiling = bid.held.saturating_sub(spec.ceiling).min(evicted);
            allocations.push(TenantAllocation {
                key: spec.key,
                request: bid.request,
                held: bid.held,
                granted,
                reserved: reserve,
                retained,
                evicted,
                over_ceiling,
                reason: grant_reason(bid.request, caps[index], granted, reserve, spec.guarantee()),
            });
        }

        Ok(BudgetPlan {
            round,
            capacity: config.capacity,
            granted: granted_total,
            residual: config.capacity.saturating_sub(granted_total),
            lent: self.reserve_total.saturating_sub(reserved_total),
            allocations,
            work: BudgetWork {
                tenants: count as u32,
                sweeps,
            },
        })
    }

    /// Matches the round's bids to the registered tenants by stable key.
    fn match_bids(
        &self,
        requests: &[BudgetRequest],
    ) -> Result<Vec<BudgetRequest>, BudgetArbiterError> {
        let count = self.tenants.len();
        if requests.len() != count {
            return Err(BudgetArbiterError::RequestCountMismatch {
                requests: requests.len() as u32,
                tenants: count as u32,
            });
        }
        let mut sorted: Vec<BudgetRequest> = requests.to_vec();
        sorted.sort_unstable_by_key(|bid| bid.key);
        for window in sorted.windows(2) {
            if window[0].key == window[1].key {
                return Err(BudgetArbiterError::DuplicateRequest { key: window[0].key });
            }
        }
        for (bid, spec) in sorted.iter().zip(self.tenants.iter()) {
            if bid.key != spec.key {
                return Err(BudgetArbiterError::UnknownRequest { key: bid.key });
            }
        }
        Ok(sorted)
    }

    /// Distributes `remaining` capacity over the still-hungry tenants by weight.
    ///
    /// Returns the units actually distributed and the number of sweeps used. A
    /// sweep either satisfies every hungry tenant or saturates at least one, so
    /// the loop runs at most `tenants` times; the trailing sweep hands out the
    /// integer-division leftovers by largest remainder.
    fn fill_residual(&self, caps: &[u64], grants: &mut [u64], mut remaining: u64) -> (u64, u32) {
        let mut distributed = 0_u64;
        let mut sweeps = 0_u32;
        let count = self.tenants.len();
        while remaining > 0 && sweeps < count as u32 {
            let active: Vec<usize> = (0..count)
                .filter(|index| grants[*index] < caps[*index])
                .collect();
            if active.is_empty() {
                break;
            }
            let weight_total: u128 = active
                .iter()
                .map(|index| u128::from(self.tenants[*index].weight_milli))
                .sum();
            let mut ideal: Vec<u64> = Vec::with_capacity(active.len());
            let mut remainder: Vec<u128> = Vec::with_capacity(active.len());
            for index in &active {
                let product = u128::from(remaining) * u128::from(self.tenants[*index].weight_milli);
                ideal.push((product / weight_total) as u64);
                remainder.push(product % weight_total);
            }
            let mut capped = false;
            let mut granted_now = 0_u64;
            for (slot, index) in active.iter().enumerate() {
                let room = caps[*index].saturating_sub(grants[*index]);
                let add = ideal[slot].min(room);
                capped |= add < ideal[slot];
                grants[*index] = grants[*index].saturating_add(add);
                granted_now = granted_now.saturating_add(add);
            }
            distributed = distributed.saturating_add(granted_now);
            remaining = remaining.saturating_sub(granted_now);
            sweeps = sweeps.saturating_add(1);
            if capped {
                // A saturating tenant stops participating; the rest re-share.
                continue;
            }
            if remaining == 0 {
                break;
            }
            let mut order: Vec<usize> = (0..active.len()).collect();
            order.sort_by(|left, right| {
                remainder[*right].cmp(&remainder[*left]).then_with(|| {
                    self.tenants[active[*left]]
                        .key
                        .cmp(&self.tenants[active[*right]].key)
                })
            });
            for slot in order {
                if remaining == 0 {
                    break;
                }
                let index = active[slot];
                if grants[index] < caps[index] {
                    grants[index] = grants[index].saturating_add(1);
                    distributed = distributed.saturating_add(1);
                    remaining = remaining.saturating_sub(1);
                }
            }
            break;
        }
        (distributed, sweeps)
    }
}

/// Classifies why a tenant's grant has the size it does.
fn grant_reason(
    request: u64,
    cap: u64,
    granted: u64,
    reserved: u64,
    guarantee: u64,
) -> GrantReason {
    if request == 0 {
        return GrantReason::Idle;
    }
    if granted > reserved {
        return GrantReason::Weighted;
    }
    if cap < guarantee {
        return GrantReason::DemandLimited;
    }
    GrantReason::Guaranteed
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn digest_mix(hash: &mut u64, value: u64) {
    for byte in value.to_le_bytes() {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}
