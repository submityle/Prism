//! Persistent SDF contact lifecycle: caching, warm starting, and a bounded solver tick.
//!
//! The World SDF narrow phase produces one-point manifolds for sphere bodies
//! ([`super::SdfSphereContactBatch`]). Feeding those manifolds to a physics
//! solver every frame is not enough for stable stacking: the solver needs the
//! previous frame's contact identity and accumulated impulses. This module owns
//! that state.
//!
//! # Lifecycle
//!
//! One tick is `begin_tick` -> `generate` (sphere batch) and/or
//! `ingest_manifold` (any other narrow-phase source) -> `solve` -> `end_tick`.
//! `generate` may run once per tick; `ingest_manifold` may run any number of
//! times. `solve` may run once per tick. Every call fails closed: an error
//! leaves the resident cache untouched, and no call panics on user input.
//!
//! # Contact identity
//!
//! Every manifold point becomes one [`SdfPersistentContact`] keyed by
//! [`SdfContactKey`]: the canonical body pair, the sphere ordinal inside the
//! generating batch, and the point index inside the manifold. The body pair is
//! sorted by `(index, generation)`; when the incoming manifold lists the pair in
//! the opposite order, the normal is negated and the witness points are swapped
//! so the core convention (`normal` points from `a` to `b`, and
//! `point_a == point_b + penetration * normal`) still holds.
//!
//! The sphere ordinal is the sphere's position in the batch's canonical
//! descriptor order, which is sorted by body handle. Reordering the descriptor
//! input therefore does not change any key. Adding or removing spheres can shift
//! ordinals, but the body handles in the key prevent aliasing another body, and
//! the shifted record simply ages out through the TTL.
//!
//! # Material merge
//!
//! [`SdfContactMaterial`] carries the static and dynamic Coulomb coefficients
//! plus restitution. Both friction channels merge with the geometric mean and
//! restitution with the maximum:
//!
//! - Geometric mean friction is symmetric, idempotent, and bounded by the two
//!   inputs. It matches the convention already used by
//!   [`prism_physics_core::PhysicsMaterial::combine`]. Taking the maximum would
//!   let a single sticky surface dominate, which overestimates friction for
//!   every other pair.
//! - Maximum restitution lets a bouncy surface keep its bounce, which is the
//!   convention the core XPBD solver already applies. A geometric mean would
//!   erase the bounce against a non-bouncy surface.
//!
//! Per-body overrides may split the single core friction coefficient into
//! static and dynamic values; without an override the core friction is used for
//! both. Dynamic friction is clamped to `[0, static]`, so a sliding contact can
//! never gain energy from the friction clamp.
//!
//! # Penetration recovery and determinism
//!
//! Overlap is corrected by translating the bodies apart. The correction depth is
//! `min(baumgarte * (penetration - slop), max_correction_speed * dt)` and is
//! split between the bodies by inverse mass. Correcting positions instead of
//! injecting a Baumgarte velocity keeps penetration recovery out of the velocity
//! state, so a persistent contact cannot pump energy into the stack; the clamp
//! bounds the correction for deep overlap instead of producing a jump. Rotations
//! are not corrected. All reusable buffers are reserved in
//! [`SdfContactCache::new`], record insertion keeps the cache sorted by key, and
//! every arithmetic step runs in a fixed order, so replaying the same call
//! sequence produces bit-identical state.
//!
//! # Broad-phase admission
//!
//! [`SdfContactCache::generate_with_broad_phase`] drives the same narrow phase
//! through a per-`(sphere, cell)` admission gate. Only the pairs the broad phase
//! published are sampled, so a consumer that walks the resident cells stops
//! paying for the sphere-by-cell cross product. The admitted path must stay
//! bit-identical to [`SdfContactCache::generate`]: the gate changes which bricks
//! are read, never the trilinear bracket, the manifold order, or the contact
//! key. Sphere ordinals are batch ordinals, so culling cannot renumber a key.
//!
//! The gate fails closed. A resident brick the trilinear bracket needs, but the
//! candidate set did not publish, is reported as
//! [`SdfContactCacheError::BroadPhaseCandidateMissing`] instead of silently
//! dropping the contact, which is what an under-padded query box would
//! otherwise cause.
//!
//! # Long-stack convergence
//!
//! One velocity sweep plus one position pass cannot hold a tall stack: each
//! tick gravity adds `g * dt` of approach speed to every body, the velocity
//! sweep removes it, and the single position pass removes only `baumgarte` of
//! the *remaining* overlap. Neighbouring contacts then push the same bodies back
//! together, so a tall stack settles at an overlap where correction and
//! re-compression balance. Sixteen unit spheres at one sweep keep sliding at
//! `0.43 m/s` and sink `0.30 m` over 300 ticks, which is the failure this
//! strategy removes.
//!
//! [`SdfContactCache::solve`] therefore alternates `position_rounds` rounds of
//! `velocity_iterations` velocity sweeps with one position pass each. Repeated
//! relaxation is what a stack actually needs: every pass removes overlap that
//! the previous pass exposed at the neighbouring contact, so `r` rounds remove
//! `1 - (1 - baumgarte)^r` of the residual instead of `baumgarte`.
//! [`SdfContactSolverConfig::solve_order`] additionally lets the solver visit
//! the deepest contact first, which propagates load down a stack in one sweep
//! even when bodies were spawned top-down. Both knobs are bounded:
//! `max_iterations` caps the total number of velocity sweeps per solve and a
//! configuration whose `velocity_iterations * position_rounds` exceeds it is
//! rejected with [`SdfContactCacheError::IterationBudgetExceeded`] before the
//! world is touched. [`SdfContactSolverConfig::convergence_impulse_tolerance`]
//! stops the rounds early once no contact receives an impulse larger than the
//! threshold, and the report says how many sweeps ran and whether the solve
//! converged, so a caller can see the cost instead of guessing.
//!
//! # Sleeping
//!
//! [`SdfSleepConfig`] adds deactivation. A body that has at least one contact,
//! moves slower than the linear and angular thresholds, and whose deepest
//! penetration neither exceeds `penetration_tolerance_m` nor drifts by more
//! than `penetration_drift_m` for `quiet_ticks` consecutive ticks enters
//! [`SdfBodySleep::Sleeping`]. Its velocities are zeroed and the solver stops
//! building solve points for its contacts, while the contacts keep being
//! regenerated and reported, so collision queries and [`Self::manifolds`] are
//! unaffected.
//!
//! Sleeping is island-consistent: a body only stays asleep while every movable
//! contact partner is asleep too, because an awake partner wakes it
//! (`woke_neighbor_awake`). That rule is what keeps the skipped contacts safe:
//! a sleeping body never has an awake body resting on it, so dropping its
//! contact from the velocity solve cannot let anything sink through it. The
//! other wake rules are a lost support (`woke_support_removed`), a body or
//! neighbour pushed further than `wake_displacement_m` from the anchor it fell
//! asleep at (`woke_displaced`), and a speed above `wake_speed_m_s`, which is
//! how a caller-applied impulse announces itself (`woke_external_force`).
//! [`SdfContactCache::wake`] and [`SdfContactCache::wake_all`] are the explicit
//! forms.
//!
//! Every sleep decision walks bodies in [`body_order`] order, so the
//! `fell_asleep` / `woke` tick sequence of a scene is part of the replayable
//! state, and [`SdfSleepReport`] reports it. Sleeping is off in
//! [`SdfSleepConfig::default`] so an existing caller keeps the shipped
//! always-solve semantics; [`SdfSleepConfig::enabled`] is the tuned
//! on-by-default bundle.

use core::cmp::Ordering;
use core::fmt;

use glam::{Mat3, Quat, Vec3};
use prism_physics_core::{
    BodyHandle, ContactManifold, ContactPoint, MassProperties, PhysicsMaterial, PhysicsWorld,
    MAX_MANIFOLD_POINTS,
};
use prism_world_residency::BrickCoord;

use super::orientation::{
    clamp_rotation, integrate_orientation, limit_rotation_displacement, raw_rotation, rotated,
    SdfOrientationConfig,
};
use super::{
    SdfBoxContactBatch, SdfBridgeError, SdfBroadPhase, SdfDistanceGradient, SdfJoint,
    SdfJointChannel, SdfJointError, SdfJointLimits, SdfJointSolveReport, SdfJointSolverConfig,
    SdfPairCacheError, SdfPairContactBatch, SdfPhysicsSnapshot, SdfSphereBatchError, SdfSphereBody,
    SdfSphereContactBatch, SdfTerrainContact, SdfTerrainContactBatch, SdfTerrainContactError,
    WorldSdfTransform,
};

/// Generation channel bit for the SDF field (sphere batch) contacts.
const CHANNEL_FIELD: u8 = 1 << 0;
/// Generation channel bit for the oriented box contacts.
const CHANNEL_BOX: u8 = 1 << 1;
/// Generation channel bit for the body-pair contacts.
const CHANNEL_PAIR: u8 = 1 << 2;
/// Generation channel bit for the terrain triangle contacts.
const CHANNEL_TERRAIN: u8 = 1 << 3;

/// Hard limits for [`SdfContactCache`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfContactCacheLimits {
    /// Maximum resident persistent contacts, and therefore the reserved record capacity.
    pub max_contacts: usize,
    /// Maximum contacts accepted by one `generate` call.
    pub max_contacts_per_tick: usize,
    /// Consecutive unmatched ticks a contact survives before eviction.
    pub ttl_ticks: u32,
    /// Maximum per-body material overrides.
    pub max_materials: usize,
    /// Maximum resident bytes of the tables the cache reserves, in bytes.
    ///
    /// [`SdfContactCache::new`] prices every reserved buffer with
    /// [`SdfContactCacheLimits::footprint_bytes`] *before* the first
    /// `try_reserve_exact`, and rejects the configuration with
    /// [`SdfContactCacheError::MemoryBudgetExceeded`] when the sum does not fit.
    /// The price includes the friction-anchor storage of every record
    /// ([`SDF_ANCHOR_BYTES_PER_CONTACT`]), so enabling the channel can never grow
    /// the cache past the ceiling unnoticed.
    pub max_memory_bytes: usize,
}

impl SdfContactCacheLimits {
    /// Creates explicit limits. Values are validated when a cache is built.
    ///
    /// The memory ceiling defaults to
    /// [`SDF_CONTACT_CACHE_DEFAULT_MEMORY_BYTES`]; use
    /// [`Self::with_memory_budget`] to lower or raise it.
    #[must_use]
    pub const fn new(
        max_contacts: usize,
        max_contacts_per_tick: usize,
        ttl_ticks: u32,
        max_materials: usize,
    ) -> Self {
        Self {
            max_contacts,
            max_contacts_per_tick,
            ttl_ticks,
            max_materials,
            max_memory_bytes: SDF_CONTACT_CACHE_DEFAULT_MEMORY_BYTES,
        }
    }

    /// Replaces the resident-byte ceiling.
    ///
    /// The resulting configuration is validated when the cache is built, because
    /// the price of a table depends on the solver and sleep configuration too.
    /// `0` is a legal ceiling only for a cache that reserves nothing; in practice
    /// it rejects every configuration, which is the fail-closed direction.
    #[must_use]
    pub const fn with_memory_budget(mut self, max_memory_bytes: usize) -> Self {
        self.max_memory_bytes = max_memory_bytes;
        self
    }

    /// Returns the resident bytes this configuration would reserve.
    ///
    /// Every buffer [`SdfContactCache::new`] reserves is priced at its exact
    /// capacity, so the sum is the number the memory ceiling is compared against.
    /// The friction anchors are part of `size_of::<SdfPersistentContact>()`, and
    /// [`Self::anchor_bytes`] reports their share separately.
    pub fn footprint_bytes(&self, sleep: SdfSleepConfig) -> Result<usize, SdfContactCacheError> {
        let staged = self.max_contacts_per_tick.max(MAX_MANIFOLD_POINTS);
        let doubled = self.max_contacts.saturating_mul(2);
        let terms = [
            (self.max_contacts, size_of::<SdfPersistentContact>()),
            (self.max_contacts, size_of::<SolvePoint>()),
            (self.max_contacts, size_of::<ContactManifold>()),
            (self.max_contacts, size_of::<usize>()),
            (staged, size_of::<StagedContact>()),
            (self.max_contacts_per_tick, size_of::<ContactManifold>()),
            (self.max_contacts_per_tick, size_of::<SdfTerrainContact>()),
            (
                self.max_materials,
                size_of::<(BodyHandle, SdfContactMaterial)>(),
            ),
            (sleep.max_sleeping_bodies, size_of::<SleepEntry>()),
            (sleep.max_sleeping_bodies, size_of::<usize>()),
            (sleep.max_sleeping_bodies, size_of::<u32>()),
            (doubled, size_of::<SleepLink>()),
            (doubled, size_of::<BodyContactStat>()),
            // Every one of these is a per-body 2N buffer: `rotation_bodies` and
            // `position_bodies` hold handles, `position_rotations` and
            // `position_translations` hold the pass-local displacement.
            (doubled, size_of::<BodyHandle>()),
            (doubled, size_of::<BodyHandle>()),
            (doubled, size_of::<Vec3>()),
            (doubled, size_of::<Vec3>()),
            (self.max_contacts, size_of::<ManifoldRange>()),
            (self.max_contacts, size_of::<u32>()),
            (self.max_contacts, size_of::<f32>()),
        ];
        let mut total = 0usize;
        for (count, width) in terms {
            total = count
                .checked_mul(width)
                .and_then(|bytes| total.checked_add(bytes))
                .ok_or(SdfContactCacheError::ArithmeticOverflow)?;
        }
        Ok(total)
    }

    /// Returns the share of [`Self::footprint_bytes`] the friction anchors cost.
    #[must_use]
    pub const fn anchor_bytes(&self) -> usize {
        self.max_contacts
            .saturating_mul(SDF_ANCHOR_BYTES_PER_CONTACT)
    }
}

/// Failure of a persistent contact cache operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfContactCacheError {
    /// A limit is inconsistent, such as a per-tick limit above the resident limit.
    InvalidLimits {
        /// Offending limit name.
        field: &'static str,
    },
    /// A required buffer could not be reserved.
    AllocationFailed,
    /// The reserved tables would exceed the configured resident-byte ceiling.
    ///
    /// The price includes the friction-anchor storage of every record and is
    /// computed before the first buffer is reserved, so an over-budget cache never
    /// allocates anything.
    MemoryBudgetExceeded {
        /// Bytes the configuration would reserve.
        required: usize,
        /// Configured resident-byte ceiling.
        limit: usize,
    },
    /// A tick is already open.
    TickAlreadyOpen,
    /// No tick is open.
    TickNotOpen,
    /// `generate` already ran for this tick.
    GenerateAlreadyPerformed,
    /// `solve` already ran for this tick.
    SolveAlreadyPerformed,
    /// The sphere batch would emit more contacts than the per-tick budget.
    GenerateBudgetExceeded {
        /// Contacts the batch could emit.
        required: usize,
        /// Configured per-tick limit.
        limit: usize,
    },
    /// A new contact would exceed the resident capacity.
    ContactCapacityExceeded {
        /// Resident contacts plus new contacts.
        required: usize,
        /// Configured resident limit.
        limit: usize,
    },
    /// The material override table is full.
    MaterialLimitExceeded {
        /// Overrides after the rejected insert.
        required: usize,
        /// Configured override limit.
        limit: usize,
    },
    /// A count does not fit the key representation.
    ArithmeticOverflow,
    /// A manifold names the sentinel body handle.
    InvalidBodyHandle,
    /// A manifold contains no points.
    EmptyManifold,
    /// A manifold normal is not finite or not close to unit length.
    InvalidContactNormal,
    /// A witness point is not finite.
    InvalidContactPoint,
    /// A penetration depth is negative or not finite.
    InvalidPenetration,
    /// The sphere batch failed.
    Batch(SdfSphereBatchError),
    /// A batch manifold names a body that is not one of its spheres.
    UnknownSphere(BodyHandle),
    /// A body state needed by the solver is missing.
    InvalidBody(BodyHandle),
    /// A body position, orientation, or velocity is not finite.
    NonFiniteState(BodyHandle),
    /// The solver time step is not finite or not positive.
    InvalidTimeStep,
    /// A solver configuration value is invalid.
    InvalidSolverConfig {
        /// Offending configuration field.
        field: &'static str,
    },
    /// One solve would need more velocity sweeps than the iteration budget allows.
    IterationBudgetExceeded {
        /// Sweeps implied by `velocity_iterations * position_rounds`.
        required: usize,
        /// Configured total sweep budget per solve.
        limit: usize,
    },
    /// One solve would spend more constraint evaluations than the work budget allows.
    ///
    /// The check is a worst-case preflight: it runs before the solver applies a
    /// warm-start impulse, so an over-budget tick leaves the world and the
    /// cached impulses untouched instead of running long and stopping midway.
    WorkBudgetExceeded {
        /// Worst-case evaluations implied by the active contact count.
        required: u64,
        /// Configured work budget per solve.
        limit: u64,
    },
    /// A sleeping-body configuration value is invalid.
    InvalidSleepConfig {
        /// Offending configuration field.
        field: &'static str,
    },
    /// The sleep registry cannot hold every body that would take part in sleeping.
    SleepBudgetExceeded {
        /// Bodies that need a sleep entry.
        required: usize,
        /// Configured sleeping-body limit.
        limit: usize,
    },
    /// One solve would rotate more bodies than the orientation budget allows.
    ///
    /// The check is a preflight over the solved contact set, so an over-budget
    /// tick fails closed before the solver writes a single orientation: the
    /// world, the cached impulses, and every pose stay bit-identical.
    OrientationBudgetExceeded {
        /// Distinct movable bodies with a solved contact this tick.
        required: usize,
        /// Configured bodies-per-solve limit.
        limit: usize,
    },
    /// One solve would anchor more contacts than the anchor budget allows.
    ///
    /// The check is a preflight over the solved contact set, so an over-budget
    /// tick fails closed before the warm-start impulse: the world, the cached
    /// impulses, and the persisted anchors stay bit-identical.
    AnchorBudgetExceeded {
        /// Contacts that would carry an anchor this tick.
        required: usize,
        /// Configured anchors-per-solve limit.
        limit: usize,
    },
    /// One solve would apply more per-witness positional rotations than the
    /// orientation budget allows.
    ///
    /// The position pass turns a body at the witness it is resolving rather than
    /// once per manifold, so its cost is one rotation per movable witness side per
    /// round. That upper bound is known from the contact set, and the check runs
    /// before the wake pass: an over-budget tick fails closed with the world, the
    /// cached impulses, and every pose bit-identical.
    PositionRotationBudgetExceeded {
        /// Per-witness rotations this tick could apply.
        required: usize,
        /// Configured rotations-per-solve limit.
        limit: usize,
    },
    /// One solve would recompute more manifold residuals than the budget allows.
    ///
    /// The manifold channel rewrites the residual of every witness of a manifold
    /// after one of them is corrected, so its cost is known from the contact set:
    /// `contacts * k * k * position_rounds` in the worst case. The check runs
    /// before the wake pass, so an over-budget tick fails closed with the world,
    /// the cached impulses, and every pose bit-identical.
    ManifoldCorrectionBudgetExceeded {
        /// Sibling residual writes this tick could perform.
        required: u64,
        /// Configured writes-per-solve limit.
        limit: u64,
    },
    /// The world rejected an impulse that the solver had already validated.
    SolverImpulseRejected(BodyHandle),
    /// The broad phase was queried for a different sphere count than the batch declares.
    BroadPhaseSphereCountMismatch {
        /// Spheres in the most recent broad-phase query.
        queried: usize,
        /// Spheres declared by the batch.
        batch: usize,
    },
    /// The declared cell set does not cover exactly the resident bricks.
    BroadPhaseCoverageMismatch {
        /// Cell records the broad phase published.
        cells: usize,
        /// Bricks resident in the snapshot grid.
        bricks: usize,
    },
    /// A cell's declared bounds do not match its brick's world extent.
    BroadPhaseCellBoundsMismatch {
        /// Offending cell identity.
        cell: u32,
    },
    /// A candidate names a brick that is not resident in the snapshot.
    BroadPhaseCandidateNotResident {
        /// Sphere ordinal that received the candidate.
        sphere: u32,
        /// Brick named by the candidate.
        brick: BrickCoord,
    },
    /// A resident brick the trilinear bracket needs was never admitted as a candidate.
    BroadPhaseCandidateMissing {
        /// Sphere ordinal whose bracket needs the brick.
        sphere: u32,
        /// Missing bracket brick.
        brick: BrickCoord,
    },
    /// A brick slice was shorter than its own lattice address.
    GridSampleOutOfRange {
        /// Brick whose slice was too short.
        brick: BrickCoord,
    },
    /// The snapshot rejected a read-only transform or grid operation.
    Bridge(SdfBridgeError),
    /// The parallel joint channel rejected a registration or a solve.
    ///
    /// Joints keep their own keys, impulses, and work budget, so a joint failure
    /// is reported here instead of being folded into a contact counter.
    Joint(SdfJointError),
}

impl fmt::Display for SdfContactCacheError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLimits { field } => {
                write!(formatter, "invalid contact cache limit: {field}")
            }
            Self::AllocationFailed => write!(formatter, "contact cache allocation failed"),
            Self::MemoryBudgetExceeded { required, limit } => write!(
                formatter,
                "contact cache tables would hold {required} bytes, memory budget is {limit}"
            ),
            Self::TickAlreadyOpen => write!(formatter, "a contact tick is already open"),
            Self::TickNotOpen => write!(formatter, "no contact tick is open"),
            Self::GenerateAlreadyPerformed => {
                write!(formatter, "the sphere batch already generated this tick")
            }
            Self::SolveAlreadyPerformed => {
                write!(formatter, "contacts were already solved this tick")
            }
            Self::GenerateBudgetExceeded { required, limit } => write!(
                formatter,
                "sphere batch could emit {required} contacts, per-tick limit is {limit}"
            ),
            Self::ContactCapacityExceeded { required, limit } => write!(
                formatter,
                "contact cache would hold {required} contacts, capacity is {limit}"
            ),
            Self::MaterialLimitExceeded { required, limit } => write!(
                formatter,
                "material override table would hold {required} entries, limit is {limit}"
            ),
            Self::ArithmeticOverflow => write!(formatter, "contact count overflowed its key field"),
            Self::InvalidBodyHandle => write!(formatter, "manifold uses the invalid body handle"),
            Self::EmptyManifold => write!(formatter, "manifold has no contact points"),
            Self::InvalidContactNormal => {
                write!(formatter, "manifold normal is not a finite unit vector")
            }
            Self::InvalidContactPoint => write!(formatter, "manifold witness point is not finite"),
            Self::InvalidPenetration => {
                write!(formatter, "manifold penetration is negative or not finite")
            }
            Self::Batch(error) => write!(formatter, "sphere batch failed: {error}"),
            Self::UnknownSphere(body) => write!(
                formatter,
                "manifold body {}.{} is not a sphere in this batch",
                body.index(),
                body.generation()
            ),
            Self::InvalidBody(body) => write!(
                formatter,
                "body {}.{} is missing from the world",
                body.index(),
                body.generation()
            ),
            Self::NonFiniteState(body) => write!(
                formatter,
                "body {}.{} has non-finite position, orientation, or velocity",
                body.index(),
                body.generation()
            ),
            Self::InvalidTimeStep => {
                write!(formatter, "solver time step is not finite and positive")
            }
            Self::InvalidSolverConfig { field } => {
                write!(formatter, "invalid contact solver setting: {field}")
            }
            Self::IterationBudgetExceeded { required, limit } => write!(
                formatter,
                "solve would run {required} velocity sweeps, iteration budget is {limit}"
            ),
            Self::WorkBudgetExceeded { required, limit } => write!(
                formatter,
                "solve would spend {required} constraint evaluations, work budget is {limit}"
            ),
            Self::InvalidSleepConfig { field } => {
                write!(formatter, "invalid contact sleep setting: {field}")
            }
            Self::SleepBudgetExceeded { required, limit } => write!(
                formatter,
                "sleeping registry would hold {required} bodies, limit is {limit}"
            ),
            Self::OrientationBudgetExceeded { required, limit } => write!(
                formatter,
                "solve would rotate {required} bodies, orientation budget is {limit}"
            ),
            Self::AnchorBudgetExceeded { required, limit } => write!(
                formatter,
                "solve would anchor {required} contacts, anchor budget is {limit}"
            ),
            Self::PositionRotationBudgetExceeded { required, limit } => write!(
                formatter,
                "solve would apply {required} positional rotations, orientation budget is {limit}"
            ),
            Self::ManifoldCorrectionBudgetExceeded { required, limit } => write!(
                formatter,
                "solve would recompute {required} manifold residuals, budget is {limit}"
            ),
            Self::SolverImpulseRejected(body) => write!(
                formatter,
                "world rejected an impulse on body {}.{}",
                body.index(),
                body.generation()
            ),
            Self::BroadPhaseSphereCountMismatch { queried, batch } => write!(
                formatter,
                "broad phase was queried for {queried} spheres but the batch declares {batch}"
            ),
            Self::BroadPhaseCoverageMismatch { cells, bricks } => write!(
                formatter,
                "broad phase declares {cells} cells but the snapshot holds {bricks} bricks"
            ),
            Self::BroadPhaseCellBoundsMismatch { cell } => write!(
                formatter,
                "broad phase cell {cell} bounds do not match its brick extent"
            ),
            Self::BroadPhaseCandidateNotResident { sphere, brick } => write!(
                formatter,
                "sphere {sphere} candidate brick {}.{}.{} is not resident",
                brick.x, brick.y, brick.z
            ),
            Self::BroadPhaseCandidateMissing { sphere, brick } => write!(
                formatter,
                "sphere {sphere} needs resident brick {}.{}.{} that the broad phase did not admit",
                brick.x, brick.y, brick.z
            ),
            Self::GridSampleOutOfRange { brick } => write!(
                formatter,
                "brick {}.{}.{} is shorter than its lattice address",
                brick.x, brick.y, brick.z
            ),
            Self::Bridge(error) => write!(formatter, "SDF snapshot query failed: {error}"),
            Self::Joint(error) => write!(formatter, "joint channel rejected the solve: {error}"),
        }
    }
}

impl std::error::Error for SdfContactCacheError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Batch(error) => Some(error),
            Self::Bridge(error) => Some(error),
            Self::Joint(error) => Some(error),
            _ => None,
        }
    }
}

impl From<SdfSphereBatchError> for SdfContactCacheError {
    fn from(error: SdfSphereBatchError) -> Self {
        Self::Batch(error)
    }
}

impl From<SdfJointError> for SdfContactCacheError {
    fn from(error: SdfJointError) -> Self {
        Self::Joint(error)
    }
}

/// Coulomb friction and restitution for one persistent contact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfContactMaterial {
    /// Static friction coefficient, used while the tangential impulse stays inside its cone.
    pub static_friction: f32,
    /// Dynamic friction coefficient, used once the contact slides.
    pub dynamic_friction: f32,
    /// Coefficient of restitution.
    pub restitution: f32,
}

impl SdfContactMaterial {
    /// A frictionless, inelastic material.
    pub const FRICTIONLESS: Self = Self {
        static_friction: 0.0,
        dynamic_friction: 0.0,
        restitution: 0.0,
    };

    /// Creates a material, clamping friction to `[0, static]` and restitution to `[0, 1]`.
    ///
    /// Non-finite values collapse to zero so a bad authoring value cannot
    /// poison the solver.
    #[must_use]
    pub fn new(static_friction: f32, dynamic_friction: f32, restitution: f32) -> Self {
        let static_friction = finite_or_zero(static_friction).max(0.0);
        let dynamic_friction = finite_or_zero(dynamic_friction).clamp(0.0, static_friction);
        let restitution = finite_or_zero(restitution).clamp(0.0, 1.0);
        Self {
            static_friction,
            dynamic_friction,
            restitution,
        }
    }

    /// Derives a material from the core single-coefficient material.
    ///
    /// The core stores one friction coefficient, so it becomes both the static
    /// and the dynamic coefficient until a caller overrides the split.
    #[must_use]
    pub fn from_physics(material: PhysicsMaterial) -> Self {
        Self::new(material.friction, material.friction, material.restitution)
    }

    /// Merges two materials with the documented geometric-mean friction and maximum restitution.
    #[must_use]
    pub fn combine(self, other: Self) -> Self {
        Self {
            static_friction: (self.static_friction * other.static_friction)
                .max(0.0)
                .sqrt(),
            dynamic_friction: (self.dynamic_friction * other.dynamic_friction)
                .max(0.0)
                .sqrt(),
            restitution: self.restitution.max(other.restitution),
        }
    }
}

impl Default for SdfContactMaterial {
    fn default() -> Self {
        Self::new(0.5, 0.5, 0.0)
    }
}

/// Rolling-resistance settings of the contact solver.
///
/// Coulomb friction resists the *tangential velocity of the contact point*.
/// On a sphere that also produces a torque, but it cannot express the separate
/// phenomenon of rolling resistance: a wheel that rolls without slipping still
/// decelerates. This channel adds a pure torque couple about the two axes of
/// the contact plane, so it opposes relative spin without touching the normal
/// or tangential impulses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfRollingConfig {
    /// Whether the rolling channel runs at all.
    pub enabled: bool,
    /// Rolling-resistance coefficient `μ_r`, in `[0, ∞)`.
    ///
    /// The resistance moment of one contact is `μ_r * N * R`, where `N` is the
    /// accumulated normal impulse and `R` is the lever from the body centre to
    /// the contact point. It can only *remove* spin, never create it: Coulomb
    /// friction is what turns sliding into rolling. A large enough `μ_r`
    /// therefore brakes a rolling body until the spin it needs to keep rolling
    /// is gone, and the body slips and descends more slowly.
    pub coefficient: f32,
    /// Hard ceiling on the angular impulse one contact may receive, in newton-metre-seconds.
    ///
    /// The resistance moment is clamped to this value *and* to
    /// `coefficient * normal_impulse * lever`, so a huge normal load can never
    /// inject an unbounded spin impulse. Zero disables the channel even when
    /// `enabled` is set.
    pub max_angular_impulse_ns: f32,
}

impl SdfRollingConfig {
    /// The shipped configuration: the channel is off.
    pub const DISABLED: Self = Self {
        enabled: false,
        coefficient: 0.0,
        max_angular_impulse_ns: 0.0,
    };

    /// Creates an enabled rolling model bounded by `max_angular_impulse_ns`.
    pub fn new(
        coefficient: f32,
        max_angular_impulse_ns: f32,
    ) -> Result<Self, SdfContactCacheError> {
        let config = Self {
            enabled: true,
            coefficient,
            max_angular_impulse_ns,
        };
        config.validate()?;
        Ok(config)
    }

    /// Checks that the coefficients are finite and non-negative.
    pub fn validate(&self) -> Result<(), SdfContactCacheError> {
        if !self.coefficient.is_finite() || self.coefficient < 0.0 {
            return Err(SdfContactCacheError::InvalidSolverConfig {
                field: "rolling.coefficient",
            });
        }
        if !self.max_angular_impulse_ns.is_finite() || self.max_angular_impulse_ns < 0.0 {
            return Err(SdfContactCacheError::InvalidSolverConfig {
                field: "rolling.max_angular_impulse_ns",
            });
        }
        Ok(())
    }
}

impl Default for SdfRollingConfig {
    fn default() -> Self {
        Self::DISABLED
    }
}

/// Smallest accepted friction-anchor drift before a witness snaps its anchor back.
///
/// The positional slop of the solver is 1 mm, so a threshold below half of it
/// would re-anchor on every tick and could never measure the reuse it exists
/// for. The bound is validated, which makes "one step below the floor" a
/// rejected configuration instead of a silently useless one.
pub const SDF_ANCHOR_MIN_REANCHOR_THRESHOLD_M: f32 = 5.0e-4;

/// Largest accepted friction-anchor drift before a witness snaps its anchor back.
///
/// A millimetre-scale contact patch cannot be considered the same physical point
/// once it has slid 20 mm across the face, so a larger threshold would keep
/// anchoring friction to a point that no longer touches. The bound is validated
/// like the floor.
pub const SDF_ANCHOR_MAX_REANCHOR_THRESHOLD_M: f32 = 2.0e-2;

/// Anchor storage one resident contact carries, in bytes.
///
/// A record stores the anchor of both witness points in the local frame of its
/// body, six `f32` in total. The constant exists so the memory budget can price
/// the channel explicitly instead of hiding it inside `size_of::<record>()`.
pub const SDF_ANCHOR_BYTES_PER_CONTACT: usize = 6 * size_of::<f32>();

/// Default ceiling on the resident bytes of one contact cache, in bytes.
///
/// 256 MiB covers the largest shipped configuration (`65_536` resident contacts,
/// see the ECS runtime) with the record, solve-point, manifold, and staging
/// tables, and anchor storage included. The budget is a fail-closed preflight:
/// [`SdfContactCache::new`] prices the tables *before* it reserves the first
/// buffer, so an over-budget configuration never allocates.
pub const SDF_CONTACT_CACHE_DEFAULT_MEMORY_BYTES: usize = 256 * 1024 * 1024;

/// Friction-anchor settings of the contact solver.
///
/// The tangential channel needs a *material* point, not a witness that is
/// recomputed from scratch every tick: two bodies resting on each other produce
/// a fresh witness inside the contact patch on every solve, so an impulse that
/// anchors to the witness anchors to a slightly different point each time. The
/// error is a torque about the patch, and a stack of eight boxes accumulates it
/// into visible lean and horizontal creep.
///
/// This channel anchors the tangential impulse in the *local frame of the two
/// bodies* instead. The anchor is stored as the lever `r_a` expressed in the
/// frame of body A and `r_b` in the frame of body B, so it follows the bodies
/// exactly: a body that translates or turns carries its anchor with it, and the
/// anchor only snaps back when the world-space anchor has drifted away from the
/// current witness by more than [`Self::reanchor_threshold_m`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfAnchorConfig {
    /// Whether the solver reuses a persisted anchor instead of the fresh witness.
    ///
    /// `false` reproduces the witness-anchored behaviour bit for bit, which is
    /// the control that makes the effect of the channel measurable.
    pub enabled: bool,
    /// Hard cap on the anchored contacts one solve may build.
    ///
    /// The check is a preflight: an over-budget solve fails closed with
    /// [`SdfContactCacheError::AnchorBudgetExceeded`] before the warm-start
    /// impulse, so the world and the cache stay bit-identical.
    pub max_anchors: usize,
    /// Witness drift at which an anchor snaps back onto the current witness, in metres.
    ///
    /// Validated in `[SDF_ANCHOR_MIN_REANCHOR_THRESHOLD_M,
    /// SDF_ANCHOR_MAX_REANCHOR_THRESHOLD_M]`.
    pub reanchor_threshold_m: f32,
}

impl SdfAnchorConfig {
    /// The witness-anchored behaviour: the channel is off.
    pub const DISABLED: Self = Self {
        enabled: false,
        max_anchors: 0,
        reanchor_threshold_m: 0.0,
    };

    /// The shipped configuration: anchors on, one solve per 4096 contacts,
    /// re-anchoring at the 1 mm positional slop.
    pub const ENABLED: Self = Self {
        enabled: true,
        max_anchors: 4096,
        reanchor_threshold_m: 5.0e-3,
    };

    /// Returns the configuration with a different re-anchor threshold.
    ///
    /// The threshold is not validated here, so a value outside the documented
    /// band is refused by [`Self::validate`] (and therefore by
    /// [`SdfContactSolverConfig::with_anchor`]) instead of being clamped.
    #[must_use]
    pub const fn with_reanchor_threshold(mut self, reanchor_threshold_m: f32) -> Self {
        self.reanchor_threshold_m = reanchor_threshold_m;
        self
    }

    /// Creates a validated enabled anchor configuration.
    ///
    /// `max_anchors` must be positive and the threshold must lie inside the
    /// documented band, so a configuration that could not anchor anything, or
    /// that would re-anchor on every tick, is refused here rather than silently
    /// degrading the solve.
    pub fn new(
        max_anchors: usize,
        reanchor_threshold_m: f32,
    ) -> Result<Self, SdfContactCacheError> {
        let config = Self {
            enabled: true,
            max_anchors,
            reanchor_threshold_m,
        };
        config.validate()?;
        Ok(config)
    }

    /// Checks the anchor budget and the drift threshold.
    pub fn validate(&self) -> Result<(), SdfContactCacheError> {
        if !self.enabled {
            return Ok(());
        }
        if self.max_anchors == 0 {
            return Err(SdfContactCacheError::InvalidSolverConfig {
                field: "anchor.max_anchors",
            });
        }
        if !self.reanchor_threshold_m.is_finite()
            || !(SDF_ANCHOR_MIN_REANCHOR_THRESHOLD_M..=SDF_ANCHOR_MAX_REANCHOR_THRESHOLD_M)
                .contains(&self.reanchor_threshold_m)
        {
            return Err(SdfContactCacheError::InvalidSolverConfig {
                field: "anchor.reanchor_threshold_m",
            });
        }
        Ok(())
    }
}

impl Default for SdfAnchorConfig {
    fn default() -> Self {
        Self::ENABLED
    }
}

/// Default cap on the sibling residual writes of one solve.
///
/// The manifold channel works on the witnesses of one contact manifold at a time.
/// Moving the pair for one witness also changes the separation every other witness
/// of that manifold measures, so the residual overlap of the whole group is
/// recomputed from its pass-start value after each correction. Without that step
/// the four corners of a resting box are each corrected for the same overlap.
///
/// See [`SdfContactSolverConfig::max_manifold_corrections`].
pub const SDF_MANIFOLD_MAX_CORRECTIONS: u64 = 4_194_304;

/// Sequential-impulse settings for [`SdfContactCache::solve`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfContactSolverConfig {
    /// Baumgarte fraction of the penetration beyond the slop corrected per tick, in `[0, 1]`.
    pub baumgarte: f32,
    /// Penetration ignored by position correction, in metres.
    pub penetration_slop_m: f32,
    /// Upper bound on the per-contact position-correction speed, in metres per second.
    pub max_correction_speed_m_s: f32,
    /// Approach speed above which restitution is applied, in metres per second.
    pub restitution_threshold_m_s: f32,
    /// Fraction of the previous impulse reused for warm starting, in `[0, 1]`.
    pub warm_start: f32,
    /// Sequential-impulse sweeps per position round, in `1..=64`.
    pub velocity_iterations: u32,
    /// Velocity-then-position rounds per solve, in `1..=8`.
    ///
    /// Each round runs [`Self::velocity_iterations`] sweeps and then one
    /// position pass. `1` reproduces the single-round behaviour of v0.1.0;
    /// taller stacks need two to three rounds to stop sinking.
    pub position_rounds: u32,
    /// Hard cap on the velocity sweeps one solve may run, in `1..=256`.
    ///
    /// Must be at least `velocity_iterations * position_rounds`, otherwise the
    /// configuration is rejected with
    /// [`SdfContactCacheError::IterationBudgetExceeded`]. The solver never
    /// exceeds this cap, so a tick can never degenerate into unbounded
    /// iteration.
    pub max_iterations: u32,
    /// Impulse change per contact under which a round counts as converged, in newton-seconds.
    ///
    /// Once no contact of a sweep receives a larger delta, the remaining rounds
    /// only re-apply zero impulses, so the solver stops early and reports
    /// `converged`. Zero or a negative value disables the early exit, which is
    /// the mode that reproduces the v0.1.0 sweep count exactly.
    pub convergence_impulse_tolerance: f32,
    /// Largest residual contact speed that still counts as settled, in metres per second.
    ///
    /// [`SdfContactSolveReport::residual_settled`] compares the reported residual
    /// normal and tangential speeds against this value. It is the second half of
    /// the convergence criterion: a resting stack passes it even when the impulse
    /// deltas of the last sweep are still above
    /// [`Self::convergence_impulse_tolerance`], and a sliding contact does not pass
    /// it, so the criterion never hides slip behind a quiet impulse trace.
    pub residual_tolerance_m_s: f32,
    /// Order in which contact points are visited within one sweep.
    pub solve_order: SdfSolveOrder,
    /// Rolling-resistance channel, disabled by default.
    pub rolling: SdfRollingConfig,
    /// Friction-anchor channel, enabled by default.
    ///
    /// It decides whether the tangential impulse of one contact is attached to a
    /// persisted material point or to the witness the narrow phase reports this
    /// tick. See [`SdfAnchorConfig`].
    pub anchor: SdfAnchorConfig,
    /// Orientation-integration channel, enabled by default.
    ///
    /// The velocity level of the solver has always produced angular velocity;
    /// this channel is what turns it into a rotation. It owns its own per-solve
    /// body budget and the angle cap of the positional rotation, so a scene that
    /// needs the v0.2.0 frozen-pose behaviour can disable it without touching
    /// anything else.
    pub orientation: SdfOrientationConfig,
    /// Manifold-internal residual decay, disabled by default.
    ///
    /// The position pass walks the witnesses of one manifold in order. A
    /// correction applied for one witness moves the body pair, which changes the
    /// separation the remaining witnesses of the same manifold measure. With this
    /// channel on, the residual overlap of the whole group is recomputed from each
    /// witness's pass-start value after every correction, so a later witness is
    /// never corrected for overlap the earlier one already closed and no overlap is
    /// removed twice. With it off the pass is the plain sequential sweep of v0.3.0,
    /// where each witness subtracts only its own travel.
    pub manifold_residual_decay: bool,
    /// Manifold wedge couple, disabled by default.
    ///
    /// The position pass subtracts [`Self::penetration_slop_m`] from the overlap of
    /// every witness on its own, so a wedge thinner than the slop is never
    /// straightened: the deepest corner of the pair has to overlap by more than the
    /// slop before it is corrected at all, and the shallowest corner is already
    /// inside the dead band. A stack hides exactly that error at every interface,
    /// and the leans add up, so a tower ends with a tilt none of its own interfaces
    /// could have removed.
    ///
    /// With this channel on, a manifold whose witnesses do not all sit at the same
    /// depth is closed by a *pure couple*: the deep corners are turned away from the
    /// contact plane and the shallow ones towards it by the same amount, so the pair
    /// straightens up without gaining or losing any of the lift the dead band
    /// already produced. The translation of the pass is untouched -- it still
    /// subtracts the bare slop -- and a manifold whose witnesses all sit at their own
    /// mean is a face parallel to its support, needs no rotation and gets none, so a
    /// resting flat patch keeps its exact pose.
    ///
    /// This is deliberately not a change of the slop reference. Re-referencing the
    /// lift to the manifold was measured as well and is rejected: the lift is what
    /// balances gravity, so moving its reference makes every scene breathe, and the
    /// flat or partial patches of a pyramid lose their mean lift and start to
    /// chatter. A pure couple cannot do that: its two halves cancel to first order
    /// about the centroid, so it changes the *shape* of the contact and not its
    /// height.
    pub manifold_wedge_correction: bool,
    /// Hard cap on the sibling residual writes one solve may perform.
    ///
    /// One write is one witness of a manifold recomputing its residual after a
    /// sibling was corrected, which is what
    /// [`SdfContactSolveReport::manifold_corrections`] counts. A manifold with `k`
    /// witnesses costs at most `k * k` writes per round, so the worst case of a
    /// tick is `contacts * k * k * position_rounds` with `k` =
    /// [`MAX_MANIFOLD_POINTS`]. The bound is checked after the contact set is known
    /// and before the wake pass, so an over-budget tick fails closed with
    /// [`SdfContactCacheError::ManifoldCorrectionBudgetExceeded`] after touching
    /// nothing.
    pub max_manifold_corrections: u64,
    /// Hard cap on constraint evaluations one solve may spend, checked before
    /// a single impulse is applied.
    ///
    /// One evaluation is one contact point visited by one velocity sweep or one
    /// position pass, which is exactly what
    /// [`SdfContactSolveReport::work`] counts. The worst case of a tick,
    /// `contacts * (velocity_iterations * position_rounds + position_rounds)`,
    /// is checked against this cap after the contact set is known, so an
    /// over-budget tick fails closed with
    /// [`SdfContactCacheError::WorkBudgetExceeded`] instead of running for an
    /// unbounded time. Because the bound is worst-case, a scene can be rejected
    /// that would have converged early; raise the cap rather than relying on the
    /// early exit.
    pub max_work: u64,
}

impl SdfContactSolverConfig {
    /// Creates a validated solver configuration.
    ///
    /// The stacking fields keep their [`Default`] values; use
    /// [`Self::with_stack_policy`] to override them.
    pub fn new(
        baumgarte: f32,
        penetration_slop_m: f32,
        max_correction_speed_m_s: f32,
        restitution_threshold_m_s: f32,
        warm_start: f32,
        velocity_iterations: u32,
    ) -> Result<Self, SdfContactCacheError> {
        let defaults = Self::default();
        let config = Self {
            baumgarte,
            penetration_slop_m,
            max_correction_speed_m_s,
            restitution_threshold_m_s,
            warm_start,
            velocity_iterations,
            position_rounds: defaults.position_rounds,
            max_iterations: defaults.max_iterations,
            convergence_impulse_tolerance: defaults.convergence_impulse_tolerance,
            residual_tolerance_m_s: defaults.residual_tolerance_m_s,
            solve_order: defaults.solve_order,
            rolling: defaults.rolling,
            anchor: defaults.anchor,
            orientation: defaults.orientation,
            manifold_residual_decay: defaults.manifold_residual_decay,
            manifold_wedge_correction: defaults.manifold_wedge_correction,
            max_manifold_corrections: defaults.max_manifold_corrections,
            max_work: defaults.max_work,
        };
        config.validate()?;
        Ok(config)
    }

    /// Replaces the stacking policy of an existing configuration.
    ///
    /// `position_rounds` is validated in `1..=8`, `max_iterations` in
    /// `1..=256`, and the tolerance must be finite. The combination is accepted
    /// only while it fits the iteration budget.
    pub fn with_stack_policy(
        mut self,
        position_rounds: u32,
        max_iterations: u32,
        convergence_impulse_tolerance: f32,
        solve_order: SdfSolveOrder,
    ) -> Result<Self, SdfContactCacheError> {
        self.position_rounds = position_rounds;
        self.max_iterations = max_iterations;
        self.convergence_impulse_tolerance = convergence_impulse_tolerance;
        self.solve_order = solve_order;
        self.validate()?;
        Ok(self)
    }

    /// Replaces the rolling-resistance channel of an existing configuration.
    ///
    /// The channel is validated immediately, so an enabled model always carries
    /// a finite non-negative coefficient and a finite impulse ceiling.
    pub fn with_rolling(mut self, rolling: SdfRollingConfig) -> Result<Self, SdfContactCacheError> {
        self.rolling = rolling;
        self.validate()?;
        Ok(self)
    }

    /// Replaces the friction-anchor channel of an existing configuration.
    ///
    /// The channel is validated immediately, so an enabled model always carries a
    /// non-zero anchor budget and a drift threshold inside the accepted band.
    pub fn with_anchor(mut self, anchor: SdfAnchorConfig) -> Result<Self, SdfContactCacheError> {
        self.anchor = anchor;
        self.validate()?;
        Ok(self)
    }

    /// Replaces the orientation-integration channel of an existing configuration.
    ///
    /// The channel is validated immediately, so an enabled model always carries a
    /// non-zero body budget and a finite non-negative angle cap.
    pub fn with_orientation(
        mut self,
        orientation: SdfOrientationConfig,
    ) -> Result<Self, SdfContactCacheError> {
        self.orientation = orientation;
        self.validate()?;
        Ok(self)
    }

    /// Replaces the per-solve work budget.
    ///
    /// Zero is rejected: a budget that admits no evaluation could never solve a
    /// tick, so it is treated as a configuration error rather than a scene that
    /// fails closed on every tick.
    pub fn with_work_budget(mut self, max_work: u64) -> Result<Self, SdfContactCacheError> {
        self.max_work = max_work;
        self.validate()?;
        Ok(self)
    }

    /// Replaces the manifold residual-decay channel of an existing configuration.
    ///
    /// Zero is rejected while the channel is on: a channel that admits no write
    /// could never remove a sibling's residual, so it is a configuration error
    /// rather than a scene that fails closed on every tick.
    pub fn with_manifold_decay(mut self, enabled: bool) -> Result<Self, SdfContactCacheError> {
        self.manifold_residual_decay = enabled;
        self.validate()?;
        Ok(self)
    }

    /// Replaces the manifold wedge couple of an existing configuration.
    ///
    /// Zero [`Self::max_manifold_corrections`] is rejected while the channel is on:
    /// the channel prices its wedge scan against that bound, so a channel that
    /// admits no scan is a configuration error rather than a scene that fails closed
    /// on every tick.
    pub fn with_manifold_wedge_correction(
        mut self,
        enabled: bool,
    ) -> Result<Self, SdfContactCacheError> {
        self.manifold_wedge_correction = enabled;
        self.validate()?;
        Ok(self)
    }

    /// Replaces the per-solve cap on sibling residual writes.
    pub fn with_manifold_budget(
        mut self,
        max_manifold_corrections: u64,
    ) -> Result<Self, SdfContactCacheError> {
        self.max_manifold_corrections = max_manifold_corrections;
        self.validate()?;
        Ok(self)
    }

    /// Checks every field, including the iteration-budget consistency rule.
    pub fn validate(&self) -> Result<(), SdfContactCacheError> {
        if !self.baumgarte.is_finite() || !(0.0..=1.0).contains(&self.baumgarte) {
            return Err(SdfContactCacheError::InvalidSolverConfig { field: "baumgarte" });
        }
        if !self.penetration_slop_m.is_finite() || self.penetration_slop_m < 0.0 {
            return Err(SdfContactCacheError::InvalidSolverConfig {
                field: "penetration_slop_m",
            });
        }
        if !self.max_correction_speed_m_s.is_finite() || self.max_correction_speed_m_s < 0.0 {
            return Err(SdfContactCacheError::InvalidSolverConfig {
                field: "max_correction_speed_m_s",
            });
        }
        if !self.restitution_threshold_m_s.is_finite() || self.restitution_threshold_m_s < 0.0 {
            return Err(SdfContactCacheError::InvalidSolverConfig {
                field: "restitution_threshold_m_s",
            });
        }
        if !self.residual_tolerance_m_s.is_finite() || self.residual_tolerance_m_s < 0.0 {
            return Err(SdfContactCacheError::InvalidSolverConfig {
                field: "residual_tolerance_m_s",
            });
        }
        if !self.warm_start.is_finite() || !(0.0..=1.0).contains(&self.warm_start) {
            return Err(SdfContactCacheError::InvalidSolverConfig {
                field: "warm_start",
            });
        }
        if !(1..=64).contains(&self.velocity_iterations) {
            return Err(SdfContactCacheError::InvalidSolverConfig {
                field: "velocity_iterations",
            });
        }
        if !(1..=8).contains(&self.position_rounds) {
            return Err(SdfContactCacheError::InvalidSolverConfig {
                field: "position_rounds",
            });
        }
        if !(1..=256).contains(&self.max_iterations) {
            return Err(SdfContactCacheError::InvalidSolverConfig {
                field: "max_iterations",
            });
        }
        if !self.convergence_impulse_tolerance.is_finite() {
            return Err(SdfContactCacheError::InvalidSolverConfig {
                field: "convergence_impulse_tolerance",
            });
        }
        if self.max_work == 0 {
            return Err(SdfContactCacheError::InvalidSolverConfig { field: "max_work" });
        }
        if (self.manifold_residual_decay || self.manifold_wedge_correction)
            && self.max_manifold_corrections == 0
        {
            return Err(SdfContactCacheError::InvalidSolverConfig {
                field: "max_manifold_corrections",
            });
        }
        self.rolling.validate()?;
        self.anchor.validate()?;
        self.orientation.validate()?;
        let sweeps = u64::from(self.velocity_iterations) * u64::from(self.position_rounds);
        if sweeps > u64::from(self.max_iterations) {
            return Err(SdfContactCacheError::IterationBudgetExceeded {
                required: usize::try_from(sweeps)
                    .map_err(|_| SdfContactCacheError::ArithmeticOverflow)?,
                limit: usize::try_from(self.max_iterations)
                    .map_err(|_| SdfContactCacheError::ArithmeticOverflow)?,
            });
        }
        Ok(())
    }
}

impl Default for SdfContactSolverConfig {
    fn default() -> Self {
        Self {
            baumgarte: 0.2,
            penetration_slop_m: 0.001,
            max_correction_speed_m_s: 4.0,
            restitution_threshold_m_s: 0.5,
            warm_start: 1.0,
            velocity_iterations: 64,
            position_rounds: 3,
            max_iterations: 256,
            convergence_impulse_tolerance: 1.0e-4,
            residual_tolerance_m_s: 1.0e-3,
            solve_order: SdfSolveOrder::Support,
            rolling: SdfRollingConfig::DISABLED,
            anchor: SdfAnchorConfig::DISABLED,
            orientation: SdfOrientationConfig::ENABLED,
            manifold_residual_decay: false,
            manifold_wedge_correction: true,
            max_manifold_corrections: SDF_MANIFOLD_MAX_CORRECTIONS,
            max_work: 1_048_576,
        }
    }
}

/// Order in which [`SdfContactCache::solve`] visits contact points.
///
/// The order is a pure function of the contact set, so it never introduces a
/// clock, randomness, or hash iteration into the tick.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SdfSolveOrder {
    /// Visit points in [`SdfContactKey`] order.
    ///
    /// This is the v0.1.0 order. It already propagates a stack correctly when
    /// bodies were spawned bottom-up, which is the common case.
    Key,
    /// Visit the deepest penetration first, breaking ties by key.
    ///
    /// Load propagates from the deepest contact outwards, so a stack spawned in
    /// any order converges in the same number of sweeps and does not depend on
    /// handle allocation order.
    Depth,
    /// Visit the lowest contact point first, breaking ties by key.
    ///
    /// The witness height is `min(point_a.y, point_b.y)`, so the ground and the
    /// bottom of a pile are solved before the load above them. That is the order
    /// a vertical stack needs: every box sees the impulse of the box below it in
    /// the same sweep, so the load reaches the ground in one pass instead of one
    /// pass per level. Like [`Self::Depth`] it is a pure function of the contact
    /// set, so it stays independent of handle allocation order.
    #[default]
    Support,
}

/// Deactivation state of one body in the contact cache.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SdfBodySleep {
    /// The body takes part in the velocity and position solve every tick.
    #[default]
    Awake,
    /// The body is frozen: its velocities are zero and its contacts are not solved.
    ///
    /// The contacts themselves keep being generated, cached, and reported, so
    /// collision queries and [`SdfContactCache::manifolds`] still see them.
    Sleeping,
}

impl SdfBodySleep {
    /// Returns `true` for [`Self::Sleeping`].
    #[must_use]
    pub const fn is_sleeping(self) -> bool {
        matches!(self, Self::Sleeping)
    }
}

/// Deactivation thresholds for [`SdfContactCache::solve`].
///
/// The criteria are the classic triplet of speed, contact stability, and dwell
/// time: a body must move slower than the speed thresholds, its deepest
/// penetration must stay inside `penetration_tolerance_m` without drifting by
/// more than `penetration_drift_m` between ticks, and all of that must hold for
/// `quiet_ticks` consecutive ticks. Every counter advances once per
/// [`SdfContactCache::solve`] call, so the decision is a function of the tick
/// sequence and nothing else.
///
/// [`Self::default`] leaves sleeping disabled so a caller that upgrades keeps
/// the shipped always-solve semantics; [`Self::enabled`] returns the tuned
/// configuration with sleeping switched on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfSleepConfig {
    /// Whether deactivation runs at all.
    pub enabled: bool,
    /// Largest linear speed a body may keep and still be considered at rest, in metres per second.
    pub linear_speed_m_s: f32,
    /// Largest angular speed a body may keep and still be considered at rest, in radians per second.
    pub angular_speed_rad_s: f32,
    /// Deepest penetration a body may hold and still be considered at rest, in metres.
    pub penetration_tolerance_m: f32,
    /// Largest per-tick change of the deepest penetration that still counts as stable, in metres.
    pub penetration_drift_m: f32,
    /// Consecutive quiet ticks required before a body is put to sleep.
    pub quiet_ticks: u32,
    /// Speed above which a sleeping body is woken as if an external impulse hit it, in metres per second.
    pub wake_speed_m_s: f32,
    /// Angular speed above which a sleeping body is woken, in radians per second.
    pub wake_angular_speed_rad_s: f32,
    /// Anchor displacement above which a sleeping body is woken, in metres.
    pub wake_displacement_m: f32,
    /// Maximum bodies the sleep registry may track; exceeding it is an error.
    pub max_sleeping_bodies: usize,
}

impl SdfSleepConfig {
    /// Returns the tuned configuration with deactivation switched on.
    #[must_use]
    pub const fn enabled() -> Self {
        Self {
            enabled: true,
            linear_speed_m_s: 0.02,
            angular_speed_rad_s: 0.05,
            penetration_tolerance_m: 0.01,
            penetration_drift_m: 5.0e-4,
            quiet_ticks: 30,
            wake_speed_m_s: 0.05,
            wake_angular_speed_rad_s: 0.1,
            wake_displacement_m: 2.0e-3,
            max_sleeping_bodies: 1024,
        }
    }

    /// Returns the same thresholds with deactivation switched off.
    #[must_use]
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::enabled()
        }
    }

    /// Checks every field.
    pub fn validate(&self) -> Result<(), SdfContactCacheError> {
        for (field, value) in [
            ("linear_speed_m_s", self.linear_speed_m_s),
            ("angular_speed_rad_s", self.angular_speed_rad_s),
            ("penetration_tolerance_m", self.penetration_tolerance_m),
            ("penetration_drift_m", self.penetration_drift_m),
            ("wake_speed_m_s", self.wake_speed_m_s),
            ("wake_angular_speed_rad_s", self.wake_angular_speed_rad_s),
            ("wake_displacement_m", self.wake_displacement_m),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(SdfContactCacheError::InvalidSleepConfig { field });
            }
        }
        if !(1..=600).contains(&self.quiet_ticks) {
            return Err(SdfContactCacheError::InvalidSleepConfig {
                field: "quiet_ticks",
            });
        }
        if self.max_sleeping_bodies == 0 {
            return Err(SdfContactCacheError::InvalidSleepConfig {
                field: "max_sleeping_bodies",
            });
        }
        Ok(())
    }
}

impl Default for SdfSleepConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

/// Outcome of the deactivation pass of one [`SdfContactCache::solve`] call.
///
/// The counters are the reportable half of sleeping: `fell_asleep` and `woke`
/// per tick form the sleep sequence that a replay must reproduce, and the
/// `woke_*` fields say which rule fired. They add up to `woke`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SdfSleepReport {
    /// Bodies sleeping after the solve.
    pub sleeping: usize,
    /// Tracked bodies still awake after the solve.
    pub awake: usize,
    /// Bodies that entered sleep during this solve.
    pub fell_asleep: usize,
    /// Bodies woken during this solve, the sum of the `woke_*` counters.
    pub woke: usize,
    /// Woken because a matched contact disappeared.
    pub woke_support_removed: usize,
    /// Woken because a movable contact partner was awake.
    pub woke_neighbor_awake: usize,
    /// Woken because their speed exceeded a wake threshold.
    pub woke_external_force: usize,
    /// Woken because they moved away from their sleep anchor.
    pub woke_displaced: usize,
    /// Longest `quiet_ticks` counter reached by an awake tracked body.
    pub quiet_ticks_max: u32,
    /// Sleep entries dropped because their body left the world or lost every contact for a tick.
    pub pruned: usize,
}

/// Stable identity of one persistent contact point.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct SdfContactKey {
    /// First body of the canonical pair.
    pub body_a: BodyHandle,
    /// Second body of the canonical pair.
    pub body_b: BodyHandle,
    /// Canonical ordinal of the sphere that produced the point.
    pub sphere: u32,
    /// Index of the point inside the source manifold.
    pub feature: u32,
}

impl SdfContactKey {
    /// Builds a key with the body pair sorted by `(index, generation)`.
    #[must_use]
    pub fn canonical(body_a: BodyHandle, body_b: BodyHandle, sphere: u32, feature: u32) -> Self {
        if body_order(body_a) <= body_order(body_b) {
            Self {
                body_a,
                body_b,
                sphere,
                feature,
            }
        } else {
            Self {
                body_a: body_b,
                body_b: body_a,
                sphere,
                feature,
            }
        }
    }

    /// Returns a comparable tuple for the full key.
    #[must_use]
    pub const fn sort_key(self) -> (u32, u32, u32, u32, u32, u32) {
        (
            self.body_a.index(),
            self.body_a.generation(),
            self.body_b.index(),
            self.body_b.generation(),
            self.sphere,
            self.feature,
        )
    }
}

impl Ord for SdfContactKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.sort_key().cmp(&other.sort_key())
    }
}

impl PartialOrd for SdfContactKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// One cached contact point with its accumulated impulses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfPersistentContact {
    key: SdfContactKey,
    point_a: Vec3,
    point_b: Vec3,
    normal: Vec3,
    penetration: f32,
    material: SdfContactMaterial,
    normal_impulse: f32,
    tangent_impulse: [f32; 2],
    rolling_impulse: [f32; 2],
    basis: [Vec3; 2],
    /// Lever from the centre of body A to the anchored material point, in the
    /// local frame of body A.
    anchor_a: Vec3,
    /// Lever from the centre of body B to the anchored material point, in the
    /// local frame of body B.
    anchor_b: Vec3,
    /// Whether [`Self::anchor_a`] and [`Self::anchor_b`] hold a usable anchor.
    ///
    /// A freshly inserted record has none yet: the anchor is written by the first
    /// solve that visits the contact, which is also the only place that has both
    /// the pose and the witness of the tick.
    anchored: bool,
    unmatched_ticks: u32,
    matched: bool,
}

impl SdfPersistentContact {
    fn new(staged: StagedContact) -> Self {
        Self {
            key: staged.key,
            point_a: staged.point_a,
            point_b: staged.point_b,
            normal: staged.normal,
            penetration: staged.penetration,
            material: staged.material,
            normal_impulse: 0.0,
            tangent_impulse: [0.0, 0.0],
            rolling_impulse: [0.0, 0.0],
            basis: tangent_basis(staged.normal),
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            anchored: false,
            unmatched_ticks: 0,
            matched: false,
        }
    }

    fn to_manifold(self) -> ContactManifold {
        let mut manifold = ContactManifold::new(self.key.body_a, self.key.body_b, self.normal);
        // One persistent record is one point, and a fresh manifold has four
        // slots, so the first push always succeeds.
        let _ = manifold.push(ContactPoint::new(
            self.point_a,
            self.point_b,
            self.penetration,
        ));
        manifold
    }

    /// Returns the contact identity.
    #[must_use]
    pub const fn key(self) -> SdfContactKey {
        self.key
    }

    /// Returns the witness point on body `a`, in metres.
    #[must_use]
    pub const fn point_a(self) -> Vec3 {
        self.point_a
    }

    /// Returns the witness point on body `b`, in metres.
    #[must_use]
    pub const fn point_b(self) -> Vec3 {
        self.point_b
    }

    /// Returns the unit normal pointing from body `a` to body `b`.
    #[must_use]
    pub const fn normal(self) -> Vec3 {
        self.normal
    }

    /// Returns the penetration depth in metres.
    #[must_use]
    pub const fn penetration(self) -> f32 {
        self.penetration
    }

    /// Returns the merged material used by the last solve.
    #[must_use]
    pub const fn material(self) -> SdfContactMaterial {
        self.material
    }

    /// Returns the accumulated normal impulse in newton-seconds.
    #[must_use]
    pub const fn normal_impulse(self) -> f32 {
        self.normal_impulse
    }

    /// Returns the accumulated tangential impulses in newton-seconds.
    #[must_use]
    pub const fn tangent_impulse(self) -> [f32; 2] {
        self.tangent_impulse
    }

    /// Returns the accumulated rolling-resistance angular impulses.
    ///
    /// The two components are angular impulses about the two tangent axes of
    /// [`Self::normal`], in newton-metre-seconds. They are zero while
    /// [`SdfRollingConfig::enabled`] is `false`.
    #[must_use]
    pub const fn rolling_impulse(self) -> [f32; 2] {
        self.rolling_impulse
    }

    /// Returns the friction anchor lever of body A, in the local frame of body A.
    ///
    /// It is zero until the first solve of the contact writes it; see
    /// [`Self::is_anchored`].
    #[must_use]
    pub const fn anchor_a(self) -> Vec3 {
        self.anchor_a
    }

    /// Returns the friction anchor lever of body B, in the local frame of body B.
    #[must_use]
    pub const fn anchor_b(self) -> Vec3 {
        self.anchor_b
    }

    /// Returns `true` once the contact carries a persisted friction anchor.
    #[must_use]
    pub const fn is_anchored(self) -> bool {
        self.anchored
    }

    /// Returns `true` when the contact matched a manifold during the open tick.
    #[must_use]
    pub const fn is_active(self) -> bool {
        self.matched
    }

    /// Returns how many consecutive ticks the contact has been unmatched.
    #[must_use]
    pub const fn unmatched_ticks(self) -> u32 {
        self.unmatched_ticks
    }
}

/// Result of one [`SdfContactCache::generate`] call.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SdfContactGenerateReport {
    /// SDF contacts emitted by the sphere batch.
    pub contacts: usize,
    /// Cached contacts that matched a generated manifold.
    pub matched: usize,
    /// Newly inserted contacts.
    pub inserted: usize,
    /// Resident contacts after the call.
    pub resident: usize,
    /// Configured resident capacity.
    pub capacity: usize,
}

/// Result of one broad-phase-admitted narrow-phase pass.
///
/// The counters make the culling gain measurable: [`Self::cell_probes`] is the
/// number of bricks actually visited, which is the quantity the gate is
/// supposed to reduce. [`Self::generate`] carries the same fields a plain
/// [`SdfContactCache::generate`] call would have reported, so both paths can be
/// compared without recomputing anything.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SdfBroadPhaseGenerateReport {
    /// Spheres supplied by the batch.
    pub spheres: usize,
    /// Spheres that had at least one admitted `(sphere, cell)` pair.
    pub spheres_admitted: usize,
    /// Spheres skipped entirely because no candidate covered them.
    pub spheres_skipped: usize,
    /// Spheres whose bracket left the resident field, matching the plain path.
    pub spheres_unknown: usize,
    /// Admitted `(sphere, cell)` pairs; equal to [`Self::cell_probes`] on the exhaustive path.
    pub candidates: usize,
    /// Brick visits performed during the narrow phase.
    pub cell_probes: usize,
    /// Brick slice reads performed; one per visit plus one per unsatisfied corner check.
    pub sample_fetches: usize,
    /// Persistent-contact outcome of the pass.
    pub generate: SdfContactGenerateReport,
}

/// Result of one [`SdfContactCache::solve`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SdfContactSolveReport {
    /// Active contacts considered by the solver.
    pub contacts: usize,
    /// Active contacts skipped because one of their bodies is sleeping.
    pub skipped_sleeping: usize,
    /// Contacts that received a warm-start impulse.
    pub warm_started: usize,
    /// Contacts that ended with a positive normal impulse.
    pub solved: usize,
    /// Contacts without a movable body, which received no impulse.
    pub immovable: usize,
    /// Deepest penetration seen this tick, in metres.
    pub max_penetration_m: f32,
    /// Largest position-correction speed applied this tick, in metres per second.
    pub max_correction_speed_m_s: f32,
    /// Sum of the final normal impulses in newton-seconds.
    pub total_normal_impulse: f32,
    /// Contacts whose rolling channel was active this tick.
    pub rolling_contacts: usize,
    /// Contacts that received a warm-start rolling impulse.
    pub rolling_started: usize,
    /// Sum of the final rolling angular-impulse magnitudes, in newton-metre-seconds.
    pub total_rolling_impulse: f32,
    /// Distinct movable bodies whose orientation was advanced this tick.
    ///
    /// This is the body count the orientation budget is checked against, not the
    /// contact count: a body with twenty witnesses is still one rotation.
    pub orientation_bodies: usize,
    /// Largest orientation step applied this tick, in radians.
    ///
    /// It covers both halves of the channel, the velocity integration and the
    /// rotational position correction, so it is the single number that says how
    /// far any body turned during the tick.
    pub max_rotation_rad: f32,
    /// Sum of the rotation magnitudes the velocity level applied this tick, in radians.
    ///
    /// [`Self::max_rotation_rad`] is the maximum over both halves; these two sums
    /// are the attribution. They add up to the total turn every body received, so
    /// a stack that leans can be read as "how much of the lean came from the
    /// angular velocity the impulses produced" versus "how much came from the
    /// positional correction turning the body to remove overlap".
    pub orientation_velocity_rad: f32,
    /// Sum of the rotation magnitudes the position passes applied this tick, in radians.
    ///
    /// See [`Self::orientation_velocity_rad`].
    pub orientation_position_rad: f32,
    /// Per-witness positional rotations applied this tick.
    ///
    /// One position pass turns a body at each movable witness side it resolves, so
    /// this counts writes rather than bodies: a body with four witnesses that all
    /// needed correcting contributes four, and it is the quantity
    /// [`SdfOrientationConfig::max_position_rotations`] bounds.
    pub position_rotations: usize,
    /// Witnesses of a manifold whose residual overlap was recomputed after a
    /// sibling was corrected, summed over the position passes of this solve.
    ///
    /// Zero when [`SdfContactSolverConfig::manifold_residual_decay`] is off, when
    /// every manifold of the tick carries a single witness, or when nothing was
    /// corrected. This is the counter the
    /// [`SdfContactSolverConfig::max_manifold_corrections`] bound prices.
    pub manifold_corrections: u64,
    /// Witness visits of the manifold wedge scan, summed over the position passes
    /// of this solve.
    ///
    /// Zero when [`SdfContactSolverConfig::manifold_wedge_correction`] is off. This
    /// is the counter the [`SdfContactSolverConfig::max_manifold_corrections`] bound
    /// prices on top of the sibling residual writes.
    pub manifold_wedge_witnesses: u64,
    /// Contacts that reused the anchor persisted by an earlier tick.
    ///
    /// With [`SdfAnchorConfig::enabled`] every solved contact is either anchored
    /// or re-anchored, so `anchored_contacts + reanchored_contacts == contacts`.
    pub anchored_contacts: usize,
    /// Contacts whose anchor snapped back onto this tick's witness.
    ///
    /// A contact that is solved for the first time has no anchor yet and counts
    /// here: the counter measures "anchors written or rewritten", which is the
    /// quantity the reuse rate `anchored_contacts / (anchored_contacts +
    /// reanchored_contacts)` is built from.
    pub reanchored_contacts: usize,
    /// Velocity sweeps actually run, at most [`SdfContactSolverConfig::max_iterations`].
    pub iterations_run: u32,
    /// Position rounds actually run, at most [`SdfContactSolverConfig::position_rounds`].
    pub position_rounds_run: u32,
    /// Largest per-contact impulse change of the last sweep, in newton-seconds.
    pub max_impulse_delta: f32,
    /// Whether the last sweep moved no contact by more than the convergence tolerance.
    pub converged: bool,
    /// Whether the solve stopped because it ran out of iteration budget while
    /// still unconverged.
    ///
    /// `true` is the explicit "exhausted" state: the tick is a legal,
    /// deterministic result, but the contact set did not reach the convergence
    /// criterion within [`SdfContactSolverConfig::max_iterations`]. Callers that
    /// need a guarantee rather than a best effort can assert this is `false`,
    /// and callers that need a bounded cost can assert it never reports more
    /// work than the budget.
    pub iteration_budget_exhausted: bool,
    /// Largest closing speed still present at a contact after the solve, in
    /// metres per second.
    ///
    /// This is the residual of the normal constraint: it is measured on the
    /// relative velocity along the contact normal of every solved point after
    /// the last position pass, so a converged stack reports a value at the noise
    /// floor instead of the pre-solve approach speed.
    pub max_residual_normal_speed_m_s: f32,
    /// Largest tangential relative speed still present at a contact after the
    /// solve, in metres per second.
    ///
    /// Together with [`Self::max_residual_normal_speed_m_s`] it is the residual
    /// velocity check of the convergence criterion: a resting stack reports
    /// millimetre-per-second values, while a sliding contact reports its slip
    /// speed because Coulomb friction is a cone, not an equality.
    pub max_residual_tangent_speed_m_s: f32,
    /// Whether every contact was settled by the residual criterion.
    ///
    /// True when both [`Self::max_residual_normal_speed_m_s`] and
    /// [`Self::max_residual_tangent_speed_m_s`] are within
    /// [`SdfContactSolverConfig::residual_tolerance_m_s`]. Together with
    /// [`Self::converged`] and [`Self::iteration_budget_exhausted`] it names the
    /// state of one solve exactly: `converged` or `residual_settled` means the
    /// tick converged, `iteration_budget_exhausted` means it ran out of sweeps
    /// first. A sliding contact reports `residual_settled == false` because
    /// Coulomb friction is a cone, not an equality.
    pub residual_settled: bool,
    /// Constraint evaluations spent this tick: one per point per sweep and per position pass.
    pub work: u64,
    /// Deactivation outcome of this tick.
    pub sleep: SdfSleepReport,
    /// Parallel joint channel counters.
    ///
    /// Joints are a separate channel: they have their own keys, their own
    /// impulse cache, their own iteration and work accounting, and their own
    /// budget. Nothing here is charged against the contact counters above, so a
    /// report can always tell how much of the tick was contact work and how much
    /// was joint work.
    pub joints: SdfJointSolveReport,
}

/// Result of one [`SdfContactCache::end_tick`] call.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SdfContactEndTickReport {
    /// Contacts matched during the closed tick.
    pub matched: usize,
    /// Contacts evicted by the TTL.
    pub expired: usize,
    /// Resident contacts after pruning.
    pub resident: usize,
    /// Configured resident capacity.
    pub capacity: usize,
    /// Number of completed ticks.
    pub tick: u64,
}

/// Failure of the oriented-box path: generation, solving, or its own budgets.
///
/// The enum is separate from [`SdfContactCacheError`] on purpose. Shape
/// authoring and the box batch carry their own diagnostics, and a caller that
/// only drives boxes can match on one type without a wildcard arm over every
/// cache variant. The two wrapped variants convert with `From`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SdfOrientedContactError {
    /// The persistent cache rejected the call.
    Cache(SdfContactCacheError),
    /// The box narrow phase rejected the call.
    Box(super::SdfBoxBatchError),
    /// The realised or worst-case contact count exceeded the per-tick budget.
    ContactBudgetExceeded {
        /// Points the batch needs.
        required: usize,
        /// Points the cache accepts per tick.
        limit: usize,
    },
    /// A resident rolling impulse exceeded the configured cap before a solve.
    RollingImpulseBudgetExceeded {
        /// Largest resident rolling impulse magnitude, in newton-metre-seconds.
        required: f32,
        /// Configured cap, in newton-metre-seconds.
        limit: f32,
    },
    /// A generated manifold named a body that is not in the batch.
    UnknownBox(BodyHandle),
}

impl fmt::Display for SdfOrientedContactError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cache(error) => write!(formatter, "oriented contact cache error: {error}"),
            Self::Box(error) => write!(formatter, "oriented box narrow phase error: {error}"),
            Self::ContactBudgetExceeded { required, limit } => write!(
                formatter,
                "oriented contact budget exceeded: required {required}, limit {limit}"
            ),
            Self::RollingImpulseBudgetExceeded { required, limit } => write!(
                formatter,
                "rolling impulse budget exceeded: required {required}, limit {limit}"
            ),
            Self::UnknownBox(body) => write!(
                formatter,
                "oriented manifold named a body outside the batch: {body:?}"
            ),
        }
    }
}

impl std::error::Error for SdfOrientedContactError {}

impl From<SdfContactCacheError> for SdfOrientedContactError {
    fn from(error: SdfContactCacheError) -> Self {
        Self::Cache(error)
    }
}

impl From<super::SdfBoxBatchError> for SdfOrientedContactError {
    fn from(error: super::SdfBoxBatchError) -> Self {
        Self::Box(error)
    }
}

/// Result of one [`SdfContactCache::generate_boxes`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SdfBoxGenerateReport {
    /// Boxes supplied by the batch.
    pub boxes: usize,
    /// SDF queries the narrow phase performed.
    pub queries: usize,
    /// Contact points emitted by the narrow phase.
    pub contacts: usize,
    /// Points that matched a resident contact.
    pub matched: usize,
    /// Points inserted as new resident contacts.
    pub inserted: usize,
    /// Resident contacts after the merge.
    pub resident: usize,
    /// Configured resident capacity.
    pub capacity: usize,
    /// Deepest penetration emitted by the narrow phase, in metres.
    pub max_penetration_m: f32,
}

/// Result of one [`SdfContactCache::generate_pairs`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SdfPairGenerateReport {
    /// Pairs supplied by the batch.
    pub pairs: usize,
    /// Contact points emitted by the narrow phase.
    pub contacts: usize,
    /// Pairs that emitted at least one contact point.
    pub pairs_with_contacts: usize,
    /// Support-function evaluations the pair probe spent this tick.
    pub support_evaluations: usize,
    /// Points that matched a resident contact.
    pub matched: usize,
    /// Points inserted as new resident contacts.
    pub inserted: usize,
    /// Resident contacts after the merge.
    pub resident: usize,
    /// Configured resident capacity.
    pub capacity: usize,
    /// Deepest penetration emitted by the narrow phase, in metres.
    pub max_penetration_m: f32,
}

/// Result of one [`SdfContactCache::generate_terrain`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SdfTerrainGenerateReport {
    /// Bodies queried against the triangle set.
    pub bodies: usize,
    /// Triangles in the batch.
    pub triangles: usize,
    /// Manifolds published by the narrow phase.
    pub manifolds: usize,
    /// Contact points published by the narrow phase.
    pub contacts: usize,
    /// Bodies that produced at least one manifold.
    pub bodies_with_contacts: usize,
    /// Triangles whose bounds the pre-filter tested.
    pub triangles_tested: usize,
    /// Triangles that reached the narrow phase.
    pub queries: usize,
    /// Work units the narrow phase spent.
    pub work: usize,
    /// Points merged into a neighbouring duplicate.
    pub deduped: usize,
    /// Points that matched a resident contact.
    pub matched: usize,
    /// Points inserted as new resident contacts.
    pub inserted: usize,
    /// Resident contacts after the merge.
    pub resident: usize,
    /// Configured resident capacity.
    pub capacity: usize,
    /// Deepest penetration published, in metres.
    pub max_penetration_m: f32,
}

/// Failure of one [`SdfContactCache::generate_terrain`] call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfTerrainCacheError {
    /// The cache lifecycle rejected the call.
    Cache(SdfContactCacheError),
    /// The terrain narrow phase rejected the call.
    Terrain(SdfTerrainContactError),
    /// The batch worst case exceeds the per-tick contact budget.
    ContactBudgetExceeded {
        /// Points implied by the batch.
        required: usize,
        /// Maximum accepted points per tick.
        limit: usize,
    },
    /// A staged manifold named a body the batch does not own.
    UnknownBody(BodyHandle),
}

impl fmt::Display for SdfTerrainCacheError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "SDF terrain cache error: {self:?}")
    }
}

impl std::error::Error for SdfTerrainCacheError {}

impl From<SdfContactCacheError> for SdfTerrainCacheError {
    fn from(error: SdfContactCacheError) -> Self {
        Self::Cache(error)
    }
}

impl From<SdfTerrainContactError> for SdfTerrainCacheError {
    fn from(error: SdfTerrainContactError) -> Self {
        Self::Terrain(error)
    }
}

/// Persistent contact cache and minimal sequential-impulse solver.
///
/// The cache owns every allocation; the hot path reuses reserved buffers.
/// Records stay sorted by [`SdfContactKey`] so reports and outputs are
/// deterministic.
pub struct SdfContactCache {
    limits: SdfContactCacheLimits,
    solver: SdfContactSolverConfig,
    default_material: SdfContactMaterial,
    materials: Vec<(BodyHandle, SdfContactMaterial)>,
    records: Vec<SdfPersistentContact>,
    staged: Vec<StagedContact>,
    query: Vec<ContactManifold>,
    /// Terrain manifolds of the current tick, staged before commit.
    terrain_query: Vec<SdfTerrainContact>,
    manifolds: Vec<ContactManifold>,
    solve_points: Vec<SolvePoint>,
    sleep_config: SdfSleepConfig,
    sleep_entries: Vec<SleepEntry>,
    sleep_links: Vec<SleepLink>,
    sleep_parents: Vec<usize>,
    sleep_component: Vec<u32>,
    body_stats: Vec<BodyContactStat>,
    sleep_report: SdfSleepReport,
    order: Vec<usize>,
    /// Distinct movable bodies of the current solve, deduplicated for the
    /// orientation integration. Reserved with the solve buffers so a tick never
    /// allocates.
    rotation_bodies: Vec<BodyHandle>,
    /// Distinct bodies the positional rotation touched in the current round, and
    /// the rotation accumulated for each of them.
    ///
    /// The positional correction is accumulated per body and applied once per
    /// round, not per witness. A rigid body has a single orientation for all the
    /// witnesses of a manifold, so applying each witness's rotation as it is
    /// walked makes the two ends of a capsule pivot in opposite senses and fight;
    /// summing first lets a symmetric manifold cancel to nothing and leaves one
    /// rotation for the asymmetric case, which is the only case that has to turn.
    position_bodies: Vec<BodyHandle>,
    position_rotations: Vec<Vec3>,
    /// Distinct bodies the wedge couple turns in the current pass, and the
    /// rotation accumulated for each of them.
    ///
    /// The couple is summed per body before anything turns. One body can be the
    /// upper or lower side of several manifolds at once -- a box of the pyramid rests
    /// on the ground and touches its neighbours -- and turning it once per manifold
    /// applies the flattening rotation of each of those patches in full, which
    /// multiplies the correction by the number of contacts the body has and rocks the
    /// scene sideways. Summing first is the same choice the sweep documents for the
    /// witnesses of one manifold, one level up.
    wedge_bodies: Vec<BodyHandle>,
    wedge_rotations: Vec<Vec3>,
    /// Translation accumulated per body of [`Self::position_bodies`] in the
    /// current position pass.
    ///
    /// The rotation alone is not enough to know how far a witness moved: the
    /// translational half of the share moves it too, and the manifold channel has to
    /// measure the separation it leaves behind. Both buffers are in lockstep with
    /// `position_bodies`.
    position_translations: Vec<Vec3>,
    /// Manifold groups of the current solve, in the order
    /// [`Self::assign_correction_shares`] built them.
    manifold_ranges: Vec<ManifoldRange>,
    /// Solve-point indices of the current solve, grouped by manifold.
    ///
    /// The slice `start..start + len` of a [`ManifoldRange`] names the witnesses of
    /// one manifold, so the residual decay walks a group without allocating and
    /// without scanning the contact set.
    manifold_points: Vec<u32>,
    /// Mean overlap of every manifold, in metres, in lockstep with
    /// [`Self::manifold_ranges`].
    ///
    /// The mean is what separates a wedge from a resting overlap: a face whose
    /// witnesses all sit at the mean is parallel to its support and needs no
    /// rotation, while a witness that is deeper than the mean is a corner the pair
    /// is leaning on. It is read by the
    /// [`SdfContactSolverConfig::manifold_wedge_correction`] channel.
    manifold_means: Vec<f32>,
    /// Pass counter that stamps [`SolvePoint::baseline_penetration`].
    ///
    /// A point refreshes its baseline the first time a pass touches it, so the
    /// per-pass reset costs nothing for points nothing corrects.
    pass_stamp: u32,
    manifolds_dirty: bool,
    tick: u64,
    open: bool,
    /// Bit mask of the generation channels that already ran this tick.
    ///
    /// One bit per channel (`CHANNEL_FIELD`, `CHANNEL_BOX`, `CHANNEL_PAIR`,
    /// `CHANNEL_TERRAIN`) means each channel runs at most once per tick while
    /// all of them may run in the same tick. Their key spaces are disjoint, so
    /// mixing them cannot alias a warm-start slot.
    generated: u8,
    solved: bool,
    /// Report of the most recent successful [`Self::solve`] call.
    ///
    /// [`Self::solve`] returns the report by value, so a caller that drops the
    /// value loses every counter of the tick it just solved -- a test harness or
    /// a debug overlay cannot observe, for instance,
    /// [`SdfContactSolveReport::position_rotations`] on a capsule scene. The
    /// cache therefore keeps the last report as a read-only snapshot. It is
    /// written only after a solve succeeds, so a rejected tick leaves the
    /// previous tick's report in place, exactly like every other counter a
    /// rejected tick leaves untouched.
    last_solve_report: SdfContactSolveReport,
    /// Parallel rigid-body joint channel.
    ///
    /// Joints are not contacts: they carry their own keys, their own impulse
    /// cache, their own iteration and work accounting, and their own budget. The
    /// channel is driven from [`Self::solve`] so joint rows alternate with
    /// contact rows inside the same velocity loop and the same position rounds,
    /// which is what keeps a jointed stack from fighting the contact solver.
    joints: SdfJointChannel,
}

impl SdfContactCache {
    /// Builds an empty cache and reserves every reusable buffer.
    ///
    /// Fails when a limit is inconsistent or a buffer cannot be reserved.
    pub fn new(
        limits: SdfContactCacheLimits,
        solver: SdfContactSolverConfig,
        default_material: SdfContactMaterial,
    ) -> Result<Self, SdfContactCacheError> {
        if limits.max_contacts_per_tick > limits.max_contacts {
            return Err(SdfContactCacheError::InvalidLimits {
                field: "max_contacts_per_tick",
            });
        }
        solver.validate()?;
        let sleep_config = SdfSleepConfig::default();
        sleep_config.validate()?;
        // Price the whole reservation before the first `try_reserve_exact`, so a
        // configuration that would exceed the ceiling allocates nothing at all.
        // The price already includes the anchor bytes of every record, which is
        // what makes the anchor channel impossible to enable past the budget.
        let required = limits.footprint_bytes(sleep_config)?;
        if required > limits.max_memory_bytes {
            return Err(SdfContactCacheError::MemoryBudgetExceeded {
                required,
                limit: limits.max_memory_bytes,
            });
        }
        let mut records = Vec::new();
        records
            .try_reserve_exact(limits.max_contacts)
            .map_err(|_| SdfContactCacheError::AllocationFailed)?;
        let mut solve_points = Vec::new();
        solve_points
            .try_reserve_exact(limits.max_contacts)
            .map_err(|_| SdfContactCacheError::AllocationFailed)?;
        let mut manifolds = Vec::new();
        manifolds
            .try_reserve_exact(limits.max_contacts)
            .map_err(|_| SdfContactCacheError::AllocationFailed)?;
        // One generated manifold carries one point, but an ingested manifold
        // can carry `MAX_MANIFOLD_POINTS`, so the staging buffer must hold that
        // many even when the per-tick contact budget is smaller.
        let staged_capacity = limits.max_contacts_per_tick.max(MAX_MANIFOLD_POINTS);
        let mut staged = Vec::new();
        staged
            .try_reserve_exact(staged_capacity)
            .map_err(|_| SdfContactCacheError::AllocationFailed)?;
        let mut query = Vec::new();
        query
            .try_reserve_exact(limits.max_contacts_per_tick)
            .map_err(|_| SdfContactCacheError::AllocationFailed)?;
        let mut terrain_query = Vec::new();
        terrain_query
            .try_reserve_exact(limits.max_contacts_per_tick)
            .map_err(|_| SdfContactCacheError::AllocationFailed)?;
        let mut materials = Vec::new();
        materials
            .try_reserve_exact(limits.max_materials)
            .map_err(|_| SdfContactCacheError::AllocationFailed)?;
        let mut sleep_entries = Vec::new();
        sleep_entries
            .try_reserve_exact(sleep_config.max_sleeping_bodies)
            .map_err(|_| SdfContactCacheError::AllocationFailed)?;
        let mut sleep_links = Vec::new();
        sleep_links
            .try_reserve_exact(limits.max_contacts.saturating_mul(2))
            .map_err(|_| SdfContactCacheError::AllocationFailed)?;
        let mut body_stats = Vec::new();
        body_stats
            .try_reserve_exact(limits.max_contacts.saturating_mul(2))
            .map_err(|_| SdfContactCacheError::AllocationFailed)?;
        let mut sleep_parents = Vec::new();
        sleep_parents
            .try_reserve_exact(sleep_config.max_sleeping_bodies)
            .map_err(|_| SdfContactCacheError::AllocationFailed)?;
        let mut sleep_component = Vec::new();
        sleep_component
            .try_reserve_exact(sleep_config.max_sleeping_bodies)
            .map_err(|_| SdfContactCacheError::AllocationFailed)?;
        let mut order = Vec::new();
        order
            .try_reserve_exact(limits.max_contacts)
            .map_err(|_| SdfContactCacheError::AllocationFailed)?;
        let mut rotation_bodies = Vec::new();
        rotation_bodies
            .try_reserve_exact(limits.max_contacts.saturating_mul(2))
            .map_err(|_| SdfContactCacheError::AllocationFailed)?;
        let mut position_bodies = Vec::new();
        position_bodies
            .try_reserve_exact(limits.max_contacts.saturating_mul(2))
            .map_err(|_| SdfContactCacheError::AllocationFailed)?;
        let mut position_rotations = Vec::new();
        position_rotations
            .try_reserve_exact(limits.max_contacts.saturating_mul(2))
            .map_err(|_| SdfContactCacheError::AllocationFailed)?;
        let mut position_translations = Vec::new();
        position_translations
            .try_reserve_exact(limits.max_contacts.saturating_mul(2))
            .map_err(|_| SdfContactCacheError::AllocationFailed)?;
        let mut manifold_ranges = Vec::new();
        manifold_ranges
            .try_reserve_exact(limits.max_contacts)
            .map_err(|_| SdfContactCacheError::AllocationFailed)?;
        let mut manifold_points = Vec::new();
        manifold_points
            .try_reserve_exact(limits.max_contacts)
            .map_err(|_| SdfContactCacheError::AllocationFailed)?;
        let mut manifold_means = Vec::new();
        manifold_means
            .try_reserve_exact(limits.max_contacts)
            .map_err(|_| SdfContactCacheError::AllocationFailed)?;
        // The joint channel prices its own buffers against its own capacity and
        // keeps them out of `footprint_bytes`, so enabling joints cannot change
        // the contact memory price an existing caller already fits inside.
        let joints =
            SdfJointChannel::new(SdfJointLimits::default(), SdfJointSolverConfig::default())?;
        Ok(Self {
            limits,
            solver,
            default_material,
            materials,
            records,
            staged,
            query,
            terrain_query,
            manifolds,
            solve_points,
            sleep_config,
            sleep_entries,
            sleep_links,
            sleep_parents,
            sleep_component,
            body_stats,
            sleep_report: SdfSleepReport::default(),
            order,
            rotation_bodies,
            position_bodies,
            position_rotations,
            position_translations,
            wedge_bodies: Vec::new(),
            wedge_rotations: Vec::new(),
            manifold_ranges,
            manifold_points,
            manifold_means,
            pass_stamp: 1,
            manifolds_dirty: false,
            tick: 0,
            open: false,
            generated: 0,
            solved: false,
            last_solve_report: SdfContactSolveReport::default(),
            joints,
        })
    }

    /// Returns the configured limits.
    #[must_use]
    pub const fn limits(&self) -> SdfContactCacheLimits {
        self.limits
    }

    /// Returns the solver configuration.
    #[must_use]
    pub const fn solver_config(&self) -> SdfContactSolverConfig {
        self.solver
    }

    /// Returns the deactivation configuration.
    #[must_use]
    pub const fn sleep_config(&self) -> SdfSleepConfig {
        self.sleep_config
    }

    /// Replaces the deactivation configuration.
    ///
    /// Disabling sleeping wakes every tracked body, because a disabled pass
    /// would otherwise leave stale sleepers behind. Enabling it makes the next
    /// [`Self::solve`] start counting quiet ticks.
    pub fn set_sleep_config(&mut self, config: SdfSleepConfig) -> Result<(), SdfContactCacheError> {
        config.validate()?;
        // A larger sleeping registry changes the footprint, so the ceiling is
        // re-priced before a single byte is reserved. A rejected config leaves
        // both the buffers and the current sleep state untouched.
        let required = self.limits.footprint_bytes(config)?;
        if required > self.limits.max_memory_bytes {
            return Err(SdfContactCacheError::MemoryBudgetExceeded {
                required,
                limit: self.limits.max_memory_bytes,
            });
        }
        let shortfall = config
            .max_sleeping_bodies
            .saturating_sub(self.sleep_entries.capacity());
        if shortfall > 0 {
            self.sleep_entries
                .try_reserve_exact(shortfall)
                .map_err(|_| SdfContactCacheError::AllocationFailed)?;
        }
        self.sleep_config = config;
        if !config.enabled {
            self.sleep_entries.clear();
            self.sleep_report = SdfSleepReport::default();
        }
        Ok(())
    }

    /// Returns the deactivation state of `body`.
    ///
    /// Bodies that were never tracked report [`SdfBodySleep::Awake`].
    #[must_use]
    pub fn sleep_state(&self, body: BodyHandle) -> SdfBodySleep {
        match self.sleep_slot(body) {
            Ok(index) => self.sleep_entries[index].state,
            Err(_) => SdfBodySleep::Awake,
        }
    }

    /// Returns `true` while `body` is asleep and therefore skipped by the solver.
    #[must_use]
    pub fn is_sleeping(&self, body: BodyHandle) -> bool {
        self.sleep_state(body).is_sleeping()
    }

    /// Returns how many bodies are asleep after the last solve.
    #[must_use]
    pub fn sleeping_bodies(&self) -> usize {
        self.sleep_report.sleeping
    }

    /// Returns the deactivation outcome of the last [`Self::solve`] call.
    #[must_use]
    pub const fn sleep_report(&self) -> SdfSleepReport {
        self.sleep_report
    }

    /// Wakes `body` immediately.
    ///
    /// Returns `true` when the body had been asleep. Velocities are not
    /// restored: the caller's next impulse or gravity step starts the motion.
    pub fn wake(&mut self, body: BodyHandle) -> bool {
        match self.sleep_slot(body) {
            Ok(index) if self.sleep_entries[index].state.is_sleeping() => {
                self.sleep_entries[index].state = SdfBodySleep::Awake;
                self.sleep_entries[index].quiet_ticks = 0;
                true
            }
            _ => false,
        }
    }

    /// Wakes every sleeping body and returns how many were woken.
    pub fn wake_all(&mut self) -> usize {
        let mut woken = 0usize;
        for entry in &mut self.sleep_entries {
            if entry.state.is_sleeping() {
                entry.state = SdfBodySleep::Awake;
                entry.quiet_ticks = 0;
                woken = woken.saturating_add(1);
            }
        }
        woken
    }

    /// Returns the number of completed ticks.
    #[must_use]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Returns `true` while a tick is open.
    #[must_use]
    pub const fn is_tick_open(&self) -> bool {
        self.open
    }

    /// Returns every resident contact, sorted by key.
    #[must_use]
    pub fn contacts(&self) -> &[SdfPersistentContact] {
        &self.records
    }

    /// Returns the report of the most recent successful [`Self::solve`] call.
    ///
    /// The report is a plain copy, so the counters of the previous tick stay
    /// observable after [`Self::end_tick`] closed it: a caller can read
    /// [`SdfContactSolveReport::position_rotations`], the impulse totals, or the
    /// convergence flags without having kept the value [`Self::solve`] returned.
    /// Before the first successful solve the snapshot is
    /// [`SdfContactSolveReport::default`], whose counters are all zero, and a
    /// rejected solve leaves the previous snapshot unchanged.
    #[must_use]
    pub const fn last_solve_report(&self) -> SdfContactSolveReport {
        self.last_solve_report
    }

    /// Returns the resident contact with `key`, if present.
    #[must_use]
    pub fn contact(&self, key: SdfContactKey) -> Option<&SdfPersistentContact> {
        self.records
            .binary_search_by_key(&key, |record| record.key)
            .ok()
            .map(|index| &self.records[index])
    }

    /// Returns the per-body material override for `body`, if one is stored.
    #[must_use]
    pub fn material(&self, body: BodyHandle) -> Option<SdfContactMaterial> {
        self.materials
            .binary_search_by_key(&body_order(body), |(handle, _)| body_order(*handle))
            .ok()
            .map(|index| self.materials[index].1)
    }

    /// Stores a per-body material override.
    /// Replaces the solver configuration for subsequent ticks.
    ///
    /// The configuration is validated first, so an invalid replacement is
    /// rejected without changing the cache. Contacts generated afterwards use
    /// the new setting; impulses already accumulated keep their values until
    /// the next solve refreshes them.
    pub fn set_solver_config(
        &mut self,
        config: SdfContactSolverConfig,
    ) -> Result<(), SdfContactCacheError> {
        config.validate()?;
        self.solver = config;
        Ok(())
    }

    /// Publishes the rigid-body joint set for the coming tick.
    ///
    /// Joints are a parallel channel: they keep their own keys (a canonical body
    /// pair plus a slot, never an entity id), their own cached impulses, and
    /// their own work budget. The set is validated and merged before anything is
    /// stored, so a rejected registration leaves the previous set and every
    /// cached joint impulse untouched.
    ///
    /// Registration is setup-time state like the material table: a caller that
    /// needs reproducibility must publish the set in a fixed order before the
    /// first tick of a frame.
    pub fn set_joints(&mut self, joints: &[SdfJoint]) -> Result<(), SdfContactCacheError> {
        self.joints.set_joints(joints)?;
        Ok(())
    }

    /// Replaces the joint solver configuration for subsequent ticks.
    pub fn set_joint_config(
        &mut self,
        config: SdfJointSolverConfig,
    ) -> Result<(), SdfContactCacheError> {
        self.joints.set_config(config)?;
        Ok(())
    }

    /// Returns the joint registration limits.
    #[must_use]
    pub const fn joint_limits(&self) -> SdfJointLimits {
        self.joints.limits()
    }

    /// Returns the joint solver configuration.
    #[must_use]
    pub const fn joint_config(&self) -> SdfJointSolverConfig {
        self.joints.config()
    }

    /// Returns the read-only joint channel.
    ///
    /// A reader can inspect the registered set, the cached impulse of a joint,
    /// and the joint report of the last solve without being able to mutate them,
    /// which keeps the tick lifecycle owned by the cache.
    #[must_use]
    pub const fn joint_channel(&self) -> &SdfJointChannel {
        &self.joints
    }

    /// Replaces the joint registration limits, dropping every resident joint.
    ///
    /// The channel reserves its buffers at the new capacity, so this is a
    /// setup-time call: it discards the warm-start cache on purpose instead of
    /// silently resizing underneath a running tick.
    pub fn set_joint_limits(&mut self, limits: SdfJointLimits) -> Result<(), SdfContactCacheError> {
        let config = self.joints.config();
        self.joints = SdfJointChannel::new(limits, config)?;
        Ok(())
    }

    /// Stores a per-body material override.
    ///
    /// Overrides are setup-time state: changing one affects contacts created
    /// afterwards, so callers that need reproducibility must set materials in a
    /// fixed order before the first tick.
    pub fn set_material(
        &mut self,
        body: BodyHandle,
        material: SdfContactMaterial,
    ) -> Result<(), SdfContactCacheError> {
        if body == BodyHandle::INVALID {
            return Err(SdfContactCacheError::InvalidBodyHandle);
        }
        let key = body_order(body);
        match self
            .materials
            .binary_search_by_key(&key, |(handle, _)| body_order(*handle))
        {
            Ok(index) => {
                self.materials[index].1 = material;
                Ok(())
            }
            Err(index) => {
                let required = self.materials.len().saturating_add(1);
                if required > self.limits.max_materials {
                    return Err(SdfContactCacheError::MaterialLimitExceeded {
                        required,
                        limit: self.limits.max_materials,
                    });
                }
                self.materials
                    .try_reserve(1)
                    .map_err(|_| SdfContactCacheError::AllocationFailed)?;
                self.materials.insert(index, (body, material));
                Ok(())
            }
        }
    }

    /// Opens a tick, allowing one `generate` and any number of ingests.
    pub fn begin_tick(&mut self) -> Result<(), SdfContactCacheError> {
        if self.open {
            return Err(SdfContactCacheError::TickAlreadyOpen);
        }
        self.staged.clear();
        self.open = true;
        self.generated = 0;
        self.solved = false;
        Ok(())
    }

    /// Generates SDF sphere contacts and folds them into the persistent cache.
    ///
    /// May run once per tick. The batch must use the same world body that owns
    /// the SDF snapshot. An error leaves the resident cache unchanged.
    pub fn generate(
        &mut self,
        batch: &mut SdfSphereContactBatch,
        snapshot: &SdfPhysicsSnapshot,
        world: &PhysicsWorld,
    ) -> Result<SdfContactGenerateReport, SdfContactCacheError> {
        if !self.open {
            return Err(SdfContactCacheError::TickNotOpen);
        }
        if self.generated & CHANNEL_FIELD != 0 {
            return Err(SdfContactCacheError::GenerateAlreadyPerformed);
        }
        let possible = batch.spheres().len();
        if possible > self.limits.max_contacts_per_tick {
            return Err(SdfContactCacheError::GenerateBudgetExceeded {
                required: possible,
                limit: self.limits.max_contacts_per_tick,
            });
        }
        self.query.clear();
        batch.generate(snapshot, world, &mut self.query)?;
        if self.query.len() > self.limits.max_contacts_per_tick {
            return Err(SdfContactCacheError::GenerateBudgetExceeded {
                required: self.query.len(),
                limit: self.limits.max_contacts_per_tick,
            });
        }

        self.stage_generated(batch, world)?;
        self.generated |= CHANNEL_FIELD;
        let committed = self.commit_staged()?;
        Ok(SdfContactGenerateReport {
            contacts: self.query.len(),
            matched: committed.matched,
            inserted: committed.inserted,
            resident: self.records.len(),
            capacity: self.limits.max_contacts,
        })
    }

    /// Generates SDF sphere contacts through a broad-phase candidate gate.
    ///
    /// `broad` must have been updated with exactly the resident brick set of
    /// `snapshot` (one cell per brick, bounds equal to that brick's world
    /// extent) and queried with the batch's sphere ordinals. The narrow phase
    /// then visits only the `(sphere, cell)` pairs that query published, so a
    /// cell-driven consumer stops paying for the sphere-by-cell cross product.
    ///
    /// The emitted manifolds are bit-identical to [`Self::generate`]: the gate
    /// selects bricks, never a different interpolation, a different point, or a
    /// different order. Sphere ordinals stay the batch ordinals, so a culled
    /// pair can never renumber a [`SdfContactKey`] and cross-tick identity is
    /// preserved.
    ///
    /// Fails closed. A resident brick that the trilinear bracket needs but the
    /// candidate set did not publish is reported as
    /// [`SdfContactCacheError::BroadPhaseCandidateMissing`] instead of silently
    /// dropping a contact; a stale, misaligned, or under-covering candidate set
    /// is rejected before any narrow-phase work starts. May run once per tick.
    pub fn generate_with_broad_phase(
        &mut self,
        broad: &SdfBroadPhase,
        batch: &SdfSphereContactBatch,
        snapshot: &SdfPhysicsSnapshot,
        world: &PhysicsWorld,
    ) -> Result<SdfBroadPhaseGenerateReport, SdfContactCacheError> {
        self.generate_admitted(Admission::Candidates(broad), batch, snapshot, world)
    }

    /// Generates the same contacts by probing every sphere against every cell.
    ///
    /// This is the reference side of [`Self::generate_with_broad_phase`]: it
    /// performs the full sphere-by-cell cross product over `broad`'s declared
    /// cells, so the admitted path can be compared against a real full path
    /// rather than an estimate. Both paths must emit bit-identical manifolds;
    /// only [`SdfBroadPhaseGenerateReport::cell_probes`] differs.
    pub fn generate_exhaustive_cells(
        &mut self,
        broad: &SdfBroadPhase,
        batch: &SdfSphereContactBatch,
        snapshot: &SdfPhysicsSnapshot,
        world: &PhysicsWorld,
    ) -> Result<SdfBroadPhaseGenerateReport, SdfContactCacheError> {
        self.generate_admitted(Admission::Exhaustive(broad), batch, snapshot, world)
    }

    /// Shared narrow phase for both admission strategies.
    ///
    /// The two paths run the same per-sphere code and differ only in which
    /// bricks they visit, which is what makes their outputs comparable.
    fn generate_admitted(
        &mut self,
        admission: Admission<'_>,
        batch: &SdfSphereContactBatch,
        snapshot: &SdfPhysicsSnapshot,
        world: &PhysicsWorld,
    ) -> Result<SdfBroadPhaseGenerateReport, SdfContactCacheError> {
        if !self.open {
            return Err(SdfContactCacheError::TickNotOpen);
        }
        if self.generated & CHANNEL_FIELD != 0 {
            return Err(SdfContactCacheError::GenerateAlreadyPerformed);
        }
        let spheres = batch.spheres();
        if spheres.len() > self.limits.max_contacts_per_tick {
            return Err(SdfContactCacheError::GenerateBudgetExceeded {
                required: spheres.len(),
                limit: self.limits.max_contacts_per_tick,
            });
        }

        let broad = admission.phase();
        let transform = snapshot.transform();
        let mip = batch.mip();
        let spacing = transform
            .mip_voxel_size_mm(mip)
            .map_err(SdfContactCacheError::Bridge)?;
        let grid = snapshot.grid();
        let edge_voxels = i32::from(grid.brick_size());
        verify_admission(broad, batch, snapshot, spacing, edge_voxels)?;
        let scale = f64::from(transform.distance_scale_mm());
        let derivative_scale = scale / spacing as f64;

        // Validate the world body before the narrow phase so a movable or
        // missing body fails before it can stage a partial contact set.
        let Some(properties) = world.bodies.mass_properties(batch.world_body()) else {
            return Err(SdfContactCacheError::Batch(
                SdfSphereBatchError::InvalidWorldBody,
            ));
        };
        if properties.inv_mass != 0.0 || properties.inv_inertia != Vec3::ZERO {
            return Err(SdfContactCacheError::Batch(
                SdfSphereBatchError::WorldBodyMovable,
            ));
        }

        self.query.clear();
        let mut report = SdfBroadPhaseGenerateReport {
            spheres: spheres.len(),
            ..SdfBroadPhaseGenerateReport::default()
        };

        for (ordinal, sphere) in spheres.iter().enumerate() {
            let Some(position) = world.bodies.position(sphere.body) else {
                return Err(SdfContactCacheError::Batch(
                    SdfSphereBatchError::InvalidSphereBody(sphere.body),
                ));
            };
            if !position.is_finite() {
                return Err(SdfContactCacheError::Batch(
                    SdfSphereBatchError::InvalidPosition(sphere.body),
                ));
            }
            let Some(center) = position_to_world_mm(position, batch.physics_origin_mm()) else {
                return Err(SdfContactCacheError::Batch(
                    SdfSphereBatchError::PositionOutOfRange(sphere.body),
                ));
            };
            let Ok(ordinal) = u32::try_from(ordinal) else {
                return Err(SdfContactCacheError::ArithmeticOverflow);
            };

            let bracket = bracket_corners(center, transform, spacing, mip, edge_voxels)?;
            let mut samples = [0.0_f64; BRACKET_CORNERS];
            let mut filled = [false; BRACKET_CORNERS];
            let mut visited = 0usize;

            if admission.exhaustive() {
                for cell in broad.cells() {
                    report.cell_probes += 1;
                    report.sample_fetches += 1;
                    collect_brick(
                        snapshot,
                        cell.brick,
                        ordinal,
                        &bracket,
                        &mut samples,
                        &mut filled,
                    )?;
                    visited += 1;
                }
            } else {
                let rows = broad.candidates_for(ordinal);
                if rows.is_empty() {
                    report.spheres_skipped += 1;
                    continue;
                }
                for candidate in rows {
                    report.cell_probes += 1;
                    report.sample_fetches += 1;
                    collect_brick(
                        snapshot,
                        candidate.brick,
                        ordinal,
                        &bracket,
                        &mut samples,
                        &mut filled,
                    )?;
                    visited += 1;
                }
            }
            report.candidates += visited;

            // A corner the gate never delivered is either resident (the gate
            // admitted too little: fail closed) or absent (the field is
            // unknown, which the plain path also reports as missing).
            let mut unknown = false;
            for (&brick, &is_filled) in bracket.bricks.iter().zip(filled.iter()) {
                if is_filled {
                    continue;
                }
                report.sample_fetches += 1;
                let resident = grid
                    .brick_samples(brick)
                    .map_err(|error| {
                        SdfContactCacheError::Bridge(SdfBridgeError::GridQuery(error))
                    })?
                    .is_some();
                if resident {
                    return Err(SdfContactCacheError::BroadPhaseCandidateMissing {
                        sphere: ordinal,
                        brick,
                    });
                }
                unknown = true;
            }
            if unknown {
                report.spheres_unknown += 1;
                continue;
            }
            report.spheres_admitted += 1;

            let gradient =
                interpolate_gradient(&samples, bracket.fractions, scale, derivative_scale);
            let Some(manifold) = manifold_from_gradient(batch, sphere, center, gradient)? else {
                continue;
            };
            self.query.push(manifold);
        }

        if self.query.len() > self.limits.max_contacts_per_tick {
            return Err(SdfContactCacheError::GenerateBudgetExceeded {
                required: self.query.len(),
                limit: self.limits.max_contacts_per_tick,
            });
        }

        self.stage_generated(batch, world)?;
        self.generated |= CHANNEL_FIELD;
        let committed = self.commit_staged()?;
        report.generate = SdfContactGenerateReport {
            contacts: self.query.len(),
            matched: committed.matched,
            inserted: committed.inserted,
            resident: self.records.len(),
            capacity: self.limits.max_contacts,
        };
        Ok(report)
    }

    /// Folds the staged manifold list into persistent contacts.
    ///
    /// Sphere ordinals are recovered from the batch's sorted sphere list, so
    /// the caching path reuses exactly the ordinals the narrow phase used.
    fn stage_generated(
        &mut self,
        batch: &SdfSphereContactBatch,
        world: &PhysicsWorld,
    ) -> Result<(), SdfContactCacheError> {
        let spheres = batch.spheres();
        stage_query(
            &self.query,
            world,
            &self.materials,
            self.default_material,
            |body| {
                let ordinal = spheres
                    .binary_search_by_key(&body_order(body), |sphere| body_order(sphere.body))
                    .map_err(|_| SdfContactCacheError::UnknownSphere(body))?;
                u32::try_from(ordinal).map_err(|_| SdfContactCacheError::ArithmeticOverflow)
            },
            &mut self.staged,
        )
    }

    /// Generates box-vs-SDF contacts and folds them into the persistent cache.
    ///
    /// May run once per tick and is mutually exclusive with
    /// [`Self::generate`]. The worst-case point count of the batch is checked
    /// against [`SdfContactCacheLimits::max_contacts_per_tick`] *before* the
    /// narrow phase runs, and the realised point count is checked again before
    /// any contact is staged, so a rejected call leaves the resident cache, the
    /// tick state, and the world untouched.
    pub fn generate_boxes(
        &mut self,
        batch: &mut SdfBoxContactBatch,
        snapshot: &SdfPhysicsSnapshot,
        world: &PhysicsWorld,
    ) -> Result<SdfBoxGenerateReport, SdfOrientedContactError> {
        if !self.open {
            return Err(SdfContactCacheError::TickNotOpen.into());
        }
        if self.generated & CHANNEL_BOX != 0 {
            return Err(SdfContactCacheError::GenerateAlreadyPerformed.into());
        }
        let worst = batch.worst_case_contacts();
        if worst > self.limits.max_contacts_per_tick {
            return Err(SdfOrientedContactError::ContactBudgetExceeded {
                required: worst,
                limit: self.limits.max_contacts_per_tick,
            });
        }
        self.query.clear();
        let narrow = batch.generate(snapshot, world, &mut self.query)?;
        if self.query.len() > self.limits.max_contacts_per_tick {
            return Err(SdfOrientedContactError::ContactBudgetExceeded {
                required: self.query.len(),
                limit: self.limits.max_contacts_per_tick,
            });
        }
        self.stage_generated_boxes(batch, world)?;
        self.generated |= CHANNEL_BOX;
        let committed = self.commit_staged()?;
        Ok(SdfBoxGenerateReport {
            boxes: narrow.boxes,
            queries: narrow.queries,
            contacts: self.query.len(),
            matched: committed.matched,
            inserted: committed.inserted,
            resident: self.records.len(),
            capacity: self.limits.max_contacts,
            max_penetration_m: narrow.max_penetration_m,
        })
    }

    /// Folds staged box manifolds into persistent contacts.
    ///
    /// Box ordinals are recovered from the batch's sorted descriptor list, so
    /// each box keeps a stable ordinal across ticks exactly like a sphere.
    fn stage_generated_boxes(
        &mut self,
        batch: &SdfBoxContactBatch,
        world: &PhysicsWorld,
    ) -> Result<(), SdfOrientedContactError> {
        let boxes = batch.boxes();
        stage_query(
            &self.query,
            world,
            &self.materials,
            self.default_material,
            |body| {
                let ordinal = boxes
                    .binary_search_by_key(&body_order(body), |box_body| body_order(box_body.body))
                    .map_err(|_| SdfOrientedContactError::UnknownBox(body))?;
                u32::try_from(ordinal).map_err(|_| SdfContactCacheError::ArithmeticOverflow.into())
            },
            &mut self.staged,
        )
    }

    /// Generates rigid body pair contacts and folds them into the persistent
    /// cache.
    ///
    /// May run once per tick and is mutually exclusive with [`Self::generate`]
    /// and [`Self::generate_boxes`], exactly like those two are with each other.
    /// Staged contacts go through the same [`stage_manifold`] pipeline as the
    /// sphere and box paths, so warm starting, friction, sleeping and the
    /// impulse solver are reused verbatim.
    ///
    /// # Key space
    ///
    /// A pair contact is keyed by the canonical body pair plus the pair ordinal
    /// in the batch's sorted descriptor list (stored in the `sphere` slot of
    /// [`SdfContactKey`]) and the point index (the `feature` slot). Every field
    /// contact, by contrast, has the SDF world body on one side: both batches
    /// reject a descriptor that names it, and this path re-checks it while
    /// staging. The two key spaces are therefore disjoint, so reusing the slot
    /// cannot alias a field contact.
    ///
    /// # Budgets
    ///
    /// The worst-case point count is checked against
    /// [`SdfContactCacheLimits::max_contacts_per_tick`] *before* the narrow
    /// phase runs, and the realised count is checked again before anything is
    /// staged, so a rejected call leaves the cache, the tick state and the world
    /// untouched.
    ///
    /// # Errors
    ///
    /// Returns [`SdfPairCacheError`] for a lifecycle violation, a narrow-phase
    /// failure, or an exceeded contact budget.
    pub fn generate_pairs(
        &mut self,
        batch: &mut SdfPairContactBatch,
        world: &PhysicsWorld,
    ) -> Result<SdfPairGenerateReport, SdfPairCacheError> {
        if !self.open {
            return Err(SdfContactCacheError::TickNotOpen.into());
        }
        if self.generated & CHANNEL_PAIR != 0 {
            return Err(SdfContactCacheError::GenerateAlreadyPerformed.into());
        }
        let worst = batch.worst_case_contacts();
        if worst > self.limits.max_contacts_per_tick {
            return Err(SdfPairCacheError::ContactBudgetExceeded {
                required: worst,
                limit: self.limits.max_contacts_per_tick,
            });
        }
        self.query.clear();
        let narrow = batch.generate(world, &mut self.query)?;
        if self.query.len() > self.limits.max_contacts_per_tick {
            return Err(SdfPairCacheError::ContactBudgetExceeded {
                required: self.query.len(),
                limit: self.limits.max_contacts_per_tick,
            });
        }
        self.stage_generated_pairs(batch, world)?;
        self.generated |= CHANNEL_PAIR;
        let committed = self.commit_staged()?;
        Ok(SdfPairGenerateReport {
            pairs: narrow.pairs,
            contacts: narrow.contacts,
            pairs_with_contacts: narrow.pairs_with_contacts,
            support_evaluations: narrow.support_evaluations,
            matched: committed.matched,
            inserted: committed.inserted,
            resident: self.records.len(),
            capacity: self.limits.max_contacts,
            max_penetration_m: narrow.max_penetration_m,
        })
    }

    /// Generates terrain triangle contacts and folds them into the persistent
    /// cache.
    ///
    /// May run once per tick, and may run in the *same* tick as
    /// [`Self::generate`], [`Self::generate_boxes`] and [`Self::generate_pairs`],
    /// because each channel guards its own bit of the per-tick generation mask.
    /// Staged contacts go through the same [`stage_manifold`] pipeline as the
    /// field, box and pair paths, so warm starting, Coulomb and rolling
    /// friction, sleeping and the impulse solver are reused verbatim; the only
    /// difference is that the triangle's own material, when supplied, replaces
    /// the per-body material combination.
    ///
    /// # Key space
    ///
    /// A terrain contact is keyed by the canonical body pair, the triangle
    /// ordinal in the batch's triangle list offset by
    /// `SDF_TERRAIN_ORDINAL_BASE` (in the `sphere` slot of
    /// [`SdfContactKey`]) and the point index (the `feature` slot). The offset
    /// keeps the space disjoint from the pair ordinals, which start at zero and
    /// count a handful of descriptors, so a body touching terrain and another
    /// rigid body in the same tick cannot alias a warm-start slot.
    ///
    /// # Budgets
    ///
    /// The batch enforces its own triangle, query, work and contact budgets
    /// before publishing anything, and the realised point count is checked
    /// against [`SdfContactCacheLimits::max_contacts_per_tick`] before a single
    /// contact is staged, so a rejected call leaves the resident cache, the
    /// tick state and the world untouched.
    ///
    /// # Errors
    ///
    /// Returns [`SdfTerrainCacheError`] for a lifecycle violation, a
    /// narrow-phase failure, an unknown body in a staged manifold, or an
    /// exceeded contact budget.
    pub fn generate_terrain(
        &mut self,
        batch: &mut SdfTerrainContactBatch,
        world: &PhysicsWorld,
    ) -> Result<SdfTerrainGenerateReport, SdfTerrainCacheError> {
        self.generate_terrain_impl(batch, world, true)
    }

    /// [`Self::generate_terrain`] with the AABB pre-filter disabled.
    ///
    /// Every triangle of the batch reaches the narrow phase, which is only
    /// useful as an oracle: the conservative pre-filter must produce exactly the
    /// same contacts, so a caller can compare the two runs bit for bit.
    ///
    /// # Errors
    ///
    /// Same as [`Self::generate_terrain`].
    pub fn generate_terrain_exhaustive(
        &mut self,
        batch: &mut SdfTerrainContactBatch,
        world: &PhysicsWorld,
    ) -> Result<SdfTerrainGenerateReport, SdfTerrainCacheError> {
        self.generate_terrain_impl(batch, world, false)
    }

    /// Shared body of the terrain generation channel.
    fn generate_terrain_impl(
        &mut self,
        batch: &mut SdfTerrainContactBatch,
        world: &PhysicsWorld,
        cull: bool,
    ) -> Result<SdfTerrainGenerateReport, SdfTerrainCacheError> {
        if !self.open {
            return Err(SdfContactCacheError::TickNotOpen.into());
        }
        if self.generated & CHANNEL_TERRAIN != 0 {
            return Err(SdfContactCacheError::GenerateAlreadyPerformed.into());
        }
        self.terrain_query.clear();
        let narrow = if cull {
            batch.generate(world, &mut self.terrain_query)?
        } else {
            batch.generate_exhaustive(world, &mut self.terrain_query)?
        };
        let points = self
            .terrain_query
            .iter()
            .map(|contact| contact.manifold().len())
            .sum::<usize>();
        if points > self.limits.max_contacts_per_tick {
            return Err(SdfTerrainCacheError::ContactBudgetExceeded {
                required: points,
                limit: self.limits.max_contacts_per_tick,
            });
        }
        self.stage_terrain(batch, world)?;
        self.generated |= CHANNEL_TERRAIN;
        let committed = self.commit_staged()?;
        Ok(SdfTerrainGenerateReport {
            bodies: narrow.bodies,
            triangles: narrow.triangles,
            manifolds: narrow.manifolds,
            contacts: narrow.contacts,
            bodies_with_contacts: narrow.bodies_with_contacts,
            triangles_tested: narrow.triangles_tested,
            queries: narrow.queries,
            work: narrow.work,
            deduped: narrow.deduped,
            matched: committed.matched,
            inserted: committed.inserted,
            resident: self.records.len(),
            capacity: self.limits.max_contacts,
            max_penetration_m: narrow.max_penetration_m,
        })
    }

    /// Stages the terrain manifolds, validating each body against the batch.
    fn stage_terrain(
        &mut self,
        batch: &SdfTerrainContactBatch,
        world: &PhysicsWorld,
    ) -> Result<(), SdfTerrainCacheError> {
        for contact in &self.terrain_query {
            let manifold = contact.manifold();
            if !batch.contains_body(manifold.body_b) {
                return Err(SdfTerrainCacheError::UnknownBody(manifold.body_b));
            }
            stage_manifold(
                manifold,
                contact.ordinal(),
                world,
                &self.materials,
                self.default_material,
                contact.material(),
                &mut self.staged,
            )?;
        }
        Ok(())
    }

    /// Stages the pair manifolds, validating both endpoints against the batch.
    fn stage_generated_pairs(
        &mut self,
        batch: &SdfPairContactBatch,
        world: &PhysicsWorld,
    ) -> Result<(), SdfPairCacheError> {
        let pairs = batch.pairs();
        let world_body = batch.world_body();
        self.staged.clear();
        for manifold in &self.query {
            if let Some(field) =
                world_body.filter(|field| manifold.body_a == *field || manifold.body_b == *field)
            {
                return Err(SdfPairCacheError::PairIsWorldBody(field));
            }
            let ordinal =
                super::contract_pair::pair_ordinal(pairs, manifold.body_a, manifold.body_b)?;
            stage_manifold(
                manifold,
                ordinal,
                world,
                &self.materials,
                self.default_material,
                None,
                &mut self.staged,
            )?;
        }
        Ok(())
    }

    /// Ingests one narrow-phase manifold, folding its points into the cache.
    ///
    /// `sphere` is the caller's stable sphere identifier; it participates in
    /// the contact key. May run any number of times per tick.
    pub fn ingest_manifold(
        &mut self,
        manifold: &ContactManifold,
        sphere: u32,
        world: &PhysicsWorld,
    ) -> Result<(), SdfContactCacheError> {
        if !self.open {
            return Err(SdfContactCacheError::TickNotOpen);
        }
        self.staged.clear();
        stage_manifold(
            manifold,
            sphere,
            world,
            &self.materials,
            self.default_material,
            None,
            &mut self.staged,
        )?;
        self.commit_staged()?;
        Ok(())
    }

    /// Solves the active contacts and writes impulses into the world.
    ///
    /// Runs at most once per tick. Warm starting reuses the previous
    /// accumulated impulse projected onto the current contact basis, then
    /// projected sequential impulses solve the normal and Coulomb friction
    /// constraints. Penetration beyond the slop is removed with a bounded
    /// position correction that translates the bodies apart by inverse mass.
    ///
    /// The velocity work is `position_rounds` rounds of `velocity_iterations`
    /// sweeps, each followed by one position pass. A stack needs the repetition
    /// because each pass exposes the overlap that the neighbouring contact was
    /// holding back, so the residual shrinks by `1 - (1 - baumgarte)^rounds`
    /// instead of `baumgarte`. The loop is bounded on both ends: the
    /// configuration is rejected when `velocity_iterations * position_rounds`
    /// exceeds `max_iterations`, and the sweeps stop as soon as no contact
    /// receives more than `convergence_impulse_tolerance`.
    ///
    /// When [`SdfSleepConfig`] is enabled, the contacts of a sleeping body are
    /// skipped ([`SdfContactSolveReport::skipped_sleeping`]) and the contacts
    /// themselves stay cached and queryable. A sleeping body never supports an
    /// awake one, because an awake movable partner wakes it first.
    ///
    /// The caller owns gravity, integration, and every other external force;
    /// this method only changes velocities through contacts and positions
    /// through penetration recovery, plus the two velocity writes that put a
    /// body to sleep.
    pub fn solve(
        &mut self,
        world: &mut PhysicsWorld,
        dt: f32,
    ) -> Result<SdfContactSolveReport, SdfContactCacheError> {
        if !self.open {
            return Err(SdfContactCacheError::TickNotOpen);
        }
        if self.solved {
            return Err(SdfContactCacheError::SolveAlreadyPerformed);
        }
        if !dt.is_finite() || dt <= 0.0 {
            return Err(SdfContactCacheError::InvalidTimeStep);
        }
        self.solver.validate()?;
        self.prepare_sleep(world)?;
        let active = self.records.iter().filter(|record| record.matched).count();
        if active > self.solve_points.capacity() {
            return Err(SdfContactCacheError::ContactCapacityExceeded {
                required: active,
                limit: self.solve_points.capacity(),
            });
        }
        // The anchor preflight shares the position of the orientation preflight:
        // after the wake pass selected the participants, before any impulse. The
        // solved contact set is a subset of the matched records, so bounding the
        // matched count bounds every anchor the tick can write.
        if self.solver.anchor.enabled && active > self.solver.anchor.max_anchors {
            return Err(SdfContactCacheError::AnchorBudgetExceeded {
                required: active,
                limit: self.solver.anchor.max_anchors,
            });
        }
        let planned_work = planned_work(active, self.solver)?;
        if planned_work > self.solver.max_work {
            return Err(SdfContactCacheError::WorkBudgetExceeded {
                required: planned_work,
                limit: self.solver.max_work,
            });
        }
        // The positional rotation is now a per-witness write instead of a per-body
        // one, so it has a budget of its own. The bound is the exact upper limit of
        // that cost, computed from the contact set like `planned_work`, and it is
        // checked here -- after the participants are known and before the wake pass
        // touches a pose -- so an over-budget tick changes nothing.
        let planned_rotations = planned_position_rotations(active, self.solver)?;
        if planned_rotations > self.solver.orientation.max_position_rotations {
            return Err(SdfContactCacheError::PositionRotationBudgetExceeded {
                required: planned_rotations,
                limit: self.solver.orientation.max_position_rotations,
            });
        }
        // The manifold channel rewrites the residual of every witness of a manifold
        // after one of them is corrected, so it has a budget of its own. Like the two
        // above, the bound is computed from the contact set and checked before the
        // wake pass, so an over-budget tick changes nothing.
        let planned_manifold = planned_manifold_corrections(active, self.solver)?;
        if planned_manifold > self.solver.max_manifold_corrections {
            return Err(SdfContactCacheError::ManifoldCorrectionBudgetExceeded {
                required: planned_manifold,
                limit: self.solver.max_manifold_corrections,
            });
        }

        // The joint channel is planned here for the same reason the contact
        // budgets are: after the participants are known and before the wake pass
        // touches a pose. It validates its bodies, rebuilds the integer geometry,
        // counts its rows, and charges the planned joint work against its own
        // budget, so an over-budget or inconsistent joint tick leaves every pose
        // and every velocity bit-identical. Joint work is never added to
        // `report.work`; it is reported under `report.joints`.
        self.joints.begin_solve(
            world,
            dt,
            self.solver
                .velocity_iterations
                .saturating_mul(self.solver.position_rounds.max(1)),
            self.solver.position_rounds,
        )?;

        self.wake_pass(world)?;
        // The orientation ceiling is checked here, after the wake pass has decided
        // which bodies take part and before the first impulse is applied, so an
        // over-budget tick leaves every pose and every velocity bit-identical.
        // `integrate_orientations` derives the same set again for the rotation
        // itself; the two can never disagree because both skip sleeping contacts
        // and immovable bodies with the same predicate.
        if self.solver.orientation.enabled {
            self.check_orientation_budget(world)?;
        }
        self.solve_points.clear();
        let mut report = SdfContactSolveReport::default();
        for (index, record) in self.records.iter().enumerate() {
            if !record.matched {
                continue;
            }
            if self.is_sleeping(record.key.body_a) || self.is_sleeping(record.key.body_b) {
                report.skipped_sleeping = report.skipped_sleeping.saturating_add(1);
                continue;
            }
            let mut point = build_solve_point(world, record, self.solver)?;
            point.record = index;
            report.contacts += 1;
            if self.solver.anchor.enabled {
                if point.reanchored {
                    report.reanchored_contacts = report.reanchored_contacts.saturating_add(1);
                } else {
                    report.anchored_contacts = report.anchored_contacts.saturating_add(1);
                }
            }
            report.max_penetration_m = report.max_penetration_m.max(record.penetration);
            if !point.movable_a && !point.movable_b {
                report.immovable += 1;
            }
            let warm_normal = point.normal_impulse;
            let warm_tangent = point.tangent_impulse;
            if warm_normal > 0.0 || warm_tangent != [0.0, 0.0] {
                apply_solve_impulse(world, &point, warm_normal, warm_tangent)?;
                report.warm_started += 1;
            }
            if point.rolling_impulse != [0.0, 0.0] {
                apply_rolling_impulse(world, &point, point.rolling_impulse)?;
                report.rolling_started = report.rolling_started.saturating_add(1);
            }
            if point.rolling_ceiling > 0.0
                && point.rolling_coefficient > 0.0
                && point.rolling_lever > 0.0
            {
                report.rolling_contacts = report.rolling_contacts.saturating_add(1);
            }
            self.solve_points.push(point);
        }
        self.solved = true;
        self.assign_correction_shares();

        self.build_order();
        // Joint impulses are warm started after the contact impulses of the tick
        // and before the first velocity sweep, so both channels start from the
        // same cached state they ended the previous tick with. The warm start also
        // wakes the two ends of every active joint: a joint is a kinematic link,
        // so its bodies cannot sleep independently.
        self.joints.warm_start(world)?;
        let dt_ns = self.joints.time_step_ns();
        let early_exit = self.solver.convergence_impulse_tolerance > 0.0;
        let evaluations = u64::try_from(self.solve_points.len())
            .map_err(|_| SdfContactCacheError::ArithmeticOverflow)?;
        for round in 0..self.solver.position_rounds {
            let mut converged = true;
            for _ in 0..self.solver.velocity_iterations {
                if report.iterations_run >= self.solver.max_iterations {
                    break;
                }
                // Contact rows, then joint rows, in the same sweep. A joint row owns
                // the degrees of freedom the contact rows cannot see, so running it
                // second gives the joint the last word inside one iteration instead
                // of leaving the two channels to fight across ticks.
                let delta = self.velocity_sweep(world)?;
                let joint_delta = self.joints.step_velocity(world, dt_ns)?;
                let delta = delta.max(joint_delta);
                report.iterations_run = report.iterations_run.saturating_add(1);
                report.work = report.work.saturating_add(evaluations);
                report.max_impulse_delta = report.max_impulse_delta.max(delta);
                if delta > self.solver.convergence_impulse_tolerance {
                    converged = false;
                }
                if early_exit && converged {
                    break;
                }
            }
            report.converged = converged;
            let corrected = self.position_pass(world, dt, &mut report)?;
            let joint_corrected = self.joints.step_position(world)?;
            report.position_rounds_run = round.saturating_add(1);
            report.work = report.work.saturating_add(evaluations);
            if early_exit && converged && !corrected && !joint_corrected {
                break;
            }
        }
        report.iteration_budget_exhausted =
            !report.converged && report.iterations_run >= self.solver.max_iterations;
        self.integrate_orientations(world, dt, &mut report)?;
        report.joints = self.joints.last_report();

        for point in &self.solve_points {
            let velocity = relative_velocity(world, point);
            let normal_speed = velocity.dot(point.normal);
            report.max_residual_normal_speed_m_s = report
                .max_residual_normal_speed_m_s
                .max((-normal_speed).max(0.0));
            report.max_residual_tangent_speed_m_s = report
                .max_residual_tangent_speed_m_s
                .max((velocity - point.normal * normal_speed).length());
            let record = &mut self.records[point.record];
            record.normal_impulse = point.normal_impulse;
            record.tangent_impulse = point.tangent_impulse;
            record.rolling_impulse = point.rolling_impulse;
            record.basis = point.basis;
            if point.reanchored {
                record.anchor_a = point.anchor_a;
                record.anchor_b = point.anchor_b;
                record.anchored = true;
            }
            report.total_normal_impulse += point.normal_impulse;
            report.total_rolling_impulse += (point.rolling_impulse[0] * point.rolling_impulse[0]
                + point.rolling_impulse[1] * point.rolling_impulse[1])
                .sqrt();
            if point.normal_impulse > 0.0 {
                report.solved += 1;
            }
        }

        report.residual_settled = report.max_residual_normal_speed_m_s
            <= self.solver.residual_tolerance_m_s
            && report.max_residual_tangent_speed_m_s <= self.solver.residual_tolerance_m_s;
        self.sleep_pass(world)?;
        report.sleep = self.sleep_report;
        self.manifolds_dirty = true;
        // Publish the snapshot before the value escapes: the report is `Copy`, so
        // the caller still owns the value it receives and the cache keeps its own.
        self.last_solve_report = report;
        Ok(report)
    }

    /// Solves one tick of the oriented-box path with its impulse budget checked first.
    ///
    /// A rolling impulse is clamped to
    /// [`SdfRollingConfig::max_angular_impulse_ns`] when it is produced, so a
    /// resident impulse can only exceed the cap after the configuration was
    /// lowered between ticks. That case is rejected here, before the solver
    /// writes a single velocity or position, so a failed call leaves the world
    /// bit-identical.
    pub fn solve_boxes(
        &mut self,
        world: &mut PhysicsWorld,
        dt: f32,
    ) -> Result<SdfContactSolveReport, SdfOrientedContactError> {
        if self.solver.rolling.enabled {
            let limit = self.solver.rolling.max_angular_impulse_ns;
            let mut required = 0.0f32;
            for record in &self.records {
                let magnitude = (record.rolling_impulse[0] * record.rolling_impulse[0]
                    + record.rolling_impulse[1] * record.rolling_impulse[1])
                    .sqrt();
                required = required.max(magnitude);
            }
            if required > limit {
                return Err(SdfOrientedContactError::RollingImpulseBudgetExceeded {
                    required,
                    limit,
                });
            }
        }
        Ok(self.solve(world, dt)?)
    }

    /// Closes the tick, evicts contacts that exceeded the TTL, and advances time.
    ///
    /// Accumulated impulses were already committed by [`Self::solve`]. Only
    /// records that matched a manifold during the tick keep their impulses and
    /// reset their age. Unmatched contacts age by one tick; a contact is evicted once its
    /// unmatched age exceeds `ttl_ticks`, so `ttl_ticks == 0` evicts it in the
    /// first tick it is missing.
    pub fn end_tick(&mut self) -> Result<SdfContactEndTickReport, SdfContactCacheError> {
        if !self.open {
            return Err(SdfContactCacheError::TickNotOpen);
        }
        let matched = self.records.iter().filter(|record| record.matched).count();
        let before = self.records.len();
        let ttl = self.limits.ttl_ticks;
        let mut write = 0usize;
        for read in 0..self.records.len() {
            let keep = if self.records[read].matched {
                true
            } else {
                let age = self.records[read].unmatched_ticks.saturating_add(1);
                self.records[read].unmatched_ticks = age;
                age <= ttl
            };
            if keep {
                if write != read {
                    self.records[write] = self.records[read];
                }
                write = write.saturating_add(1);
            }
        }
        self.records.truncate(write);
        for record in &mut self.records {
            record.matched = false;
        }
        let expired = before - self.records.len();
        // The joint cache ages on the same boundary: a joint that was not
        // registered this tick keeps its impulse for `ttl_ticks` ticks so it can
        // warm start when it comes back, and is then evicted. `end_tick` is the
        // only place that ages it, so a joint set published between ticks cannot
        // lose its warm start to a second aging pass.
        self.joints.end_tick();
        self.manifolds.clear();
        self.manifolds_dirty = true;
        self.staged.clear();
        self.tick = self.tick.saturating_add(1);
        self.open = false;
        self.generated = 0;
        self.solved = false;
        Ok(SdfContactEndTickReport {
            matched,
            expired,
            resident: self.records.len(),
            capacity: self.limits.max_contacts,
            tick: self.tick,
        })
    }

    /// Returns the persistent manifolds of the active contacts, sorted by key.
    ///
    /// Rebuilds the output only after the cache changed.
    pub fn manifolds(&mut self) -> &[ContactManifold] {
        if self.manifolds_dirty {
            self.manifolds.clear();
            for record in &self.records {
                if record.matched {
                    self.manifolds.push(record.to_manifold());
                }
            }
            self.manifolds_dirty = false;
        }
        &self.manifolds
    }

    /// Fills [`Self::order`] with the visit order of the current points.
    fn build_order(&mut self) {
        self.order.clear();
        self.order.extend(0..self.solve_points.len());
        match self.solver.solve_order {
            SdfSolveOrder::Key => {}
            SdfSolveOrder::Depth => {
                let points = &self.solve_points;
                self.order.sort_unstable_by(|left, right| {
                    let first = &points[*left];
                    let second = &points[*right];
                    second
                        .penetration
                        .total_cmp(&first.penetration)
                        .then_with(|| first.key.cmp(&second.key))
                });
            }
            SdfSolveOrder::Support => {
                let points = &self.solve_points;
                self.order.sort_unstable_by(|left, right| {
                    let first = &points[*left];
                    let second = &points[*right];
                    support_height(first)
                        .total_cmp(&support_height(second))
                        .then_with(|| first.key.cmp(&second.key))
                });
            }
        }
    }

    /// Assigns every solve point its share of the positional correction.
    ///
    /// Points are grouped by the body pair they constrain, because all witnesses
    /// of one manifold share that pair and all of them describe the same
    /// separation. The groups are found by sorting the point indices, so the
    /// shares are a pure function of the contact set and do not depend on
    /// iteration order anywhere else.
    fn assign_correction_shares(&mut self) {
        self.manifold_ranges.clear();
        self.manifold_points.clear();
        self.manifold_means.clear();
        self.manifold_points
            .extend(0..u32::try_from(self.solve_points.len()).unwrap_or(u32::MAX));
        {
            let points = &self.solve_points;
            self.manifold_points.sort_unstable_by(|left, right| {
                let a = &points[*left as usize];
                let b = &points[*right as usize];
                (body_order(a.body_a), body_order(a.body_b))
                    .cmp(&(body_order(b.body_a), body_order(b.body_b)))
                    .then_with(|| left.cmp(right))
            });
        }
        let mut start = 0usize;
        let mut group = 0u32;
        while start < self.manifold_points.len() {
            let first = self.manifold_points[start] as usize;
            let key_a = body_order(self.solve_points[first].body_a);
            let key_b = body_order(self.solve_points[first].body_b);
            let mut end = start + 1;
            while end < self.manifold_points.len() {
                let point = &self.solve_points[self.manifold_points[end] as usize];
                if body_order(point.body_a) != key_a || body_order(point.body_b) != key_b {
                    break;
                }
                end += 1;
            }
            let share = 1.0 / (end - start) as f32;
            for slot in start..end {
                let index = self.manifold_points[slot] as usize;
                self.solve_points[index].correction_share = share;
                self.solve_points[index].manifold = group;
            }
            self.manifold_ranges.push(ManifoldRange {
                start: u32::try_from(start).unwrap_or(u32::MAX),
                len: u32::try_from(end - start).unwrap_or(u32::MAX),
            });
            // The bare slop is the disabled reading of the reference, so a pass that
            // does not refresh the table behaves exactly as it did before the channel
            // existed.
            self.manifold_means.push(self.solver.penetration_slop_m);
            group = group.saturating_add(1);
            start = end;
        }
    }

    /// Pass-local displacement of one body.
    ///
    /// Returns the translation and the rotation the current position pass has
    /// already applied to `body`, or zeros when the pass has not moved it.
    fn body_displacement(&self, body: BodyHandle) -> (Vec3, Vec3) {
        match self
            .position_bodies
            .iter()
            .position(|candidate| *candidate == body)
        {
            Some(index) => (
                self.position_translations[index],
                self.position_rotations[index],
            ),
            None => (Vec3::ZERO, Vec3::ZERO),
        }
    }

    /// Recomputes the overlap still open at every witness of one manifold.
    ///
    /// The pass walks the witnesses of a manifold one after another, and moving the
    /// pair for one of them changes the separation the others measure. Without this
    /// step a later witness is corrected for travel the pair has already made, so
    /// the manifold is closed once per witness instead of once. The residual is
    /// recomputed from each witness's pass-start baseline and the displacement the
    /// pair has made since -- never from the previous residual -- so the arithmetic
    /// conserves: the same displacement always yields the same residual, a second
    /// walk over the group changes nothing, and the value is floored at zero so a
    /// witness is never asked to open a gap that is already there.
    ///
    /// Cost is one write per witness of the group per correction, which is the
    /// quantity [`SdfContactSolverConfig::max_manifold_corrections`] bounds.
    fn apply_manifold_closure(&mut self, index: usize, report: &mut SdfContactSolveReport) {
        let range = match self
            .manifold_ranges
            .get(self.solve_points[index].manifold as usize)
        {
            Some(range) => *range,
            None => return,
        };
        // A lone witness has nothing to share the pair with; its residual already is
        // its own travel and `applied_correction` accounts for it exactly.
        if range.len <= 1 {
            return;
        }
        let start = range.start as usize;
        let end = start.saturating_add(range.len as usize);
        let head = match self.manifold_points.get(start) {
            Some(slot) => *slot as usize,
            None => return,
        };
        let (body_a, body_b) = (
            self.solve_points[head].body_a,
            self.solve_points[head].body_b,
        );
        let (translation_a, rotation_a) = self.body_displacement(body_a);
        let (translation_b, rotation_b) = self.body_displacement(body_b);
        let stamp = self.pass_stamp;
        for slot in start..end {
            let sibling = match self.manifold_points.get(slot) {
                Some(index) => *index as usize,
                None => break,
            };
            let point = &mut self.solve_points[sibling];
            if point.pass_stamp != stamp {
                point.pass_stamp = stamp;
                let baseline = (point.penetration - point.applied_correction).max(0.0);
                point.baseline_penetration = baseline;
                point.residual_penetration = baseline;
            }
            // The witness material point rides with its body: the translation moves
            // it and the rotation carries it around the centre of mass by its own
            // lever. Projecting that displacement onto the witness normal gives the
            // gap this correction opened.
            let approach = (translation_a + rotation_a.cross(point.r_a))
                - (translation_b + rotation_b.cross(point.r_b));
            let closed = approach.dot(-point.normal);
            // Clamped into `[0, baseline]`: a correction that pushes this witness
            // further into the surface does not make the pass ask for more travel
            // than the overlap it started with, which would oscillate instead of
            // settling.
            point.residual_penetration =
                (point.baseline_penetration - closed).clamp(0.0, point.baseline_penetration);
        }
        report.manifold_corrections = report
            .manifold_corrections
            .saturating_add(u64::from(range.len));
    }

    /// Runs one sequential-impulse sweep and returns the largest impulse change.
    ///
    /// The order is [`Self::order`], which is either key order or deepest-first,
    /// so the sweep is a deterministic function of the contact set.
    fn velocity_sweep(&mut self, world: &mut PhysicsWorld) -> Result<f32, SdfContactCacheError> {
        let mut max_delta = 0.0f32;
        for slot in 0..self.order.len() {
            let index = self.order[slot];
            let point = &mut self.solve_points[index];
            let velocity = relative_velocity(world, point);
            let normal_velocity = velocity.dot(point.normal);
            // The restitution target is a *separating* velocity.
            let lambda = -point.mass_normal * (normal_velocity - point.restitution_target);
            let previous = point.normal_impulse;
            let updated = (previous + lambda).max(0.0);
            let delta = updated - previous;
            point.normal_impulse = updated;
            if delta != 0.0 {
                apply_solve_impulse(world, point, delta, [0.0, 0.0])?;
                max_delta = max_delta.max(delta.abs());
            }

            let velocity = relative_velocity(world, point);
            let tangent_velocity = [velocity.dot(point.basis[0]), velocity.dot(point.basis[1])];
            let candidate = [
                point.tangent_impulse[0] - point.mass_tangent[0] * tangent_velocity[0],
                point.tangent_impulse[1] - point.mass_tangent[1] * tangent_velocity[1],
            ];
            let magnitude = (candidate[0] * candidate[0] + candidate[1] * candidate[1]).sqrt();
            let static_limit = point.material.static_friction * point.normal_impulse;
            let limited = if magnitude <= static_limit {
                candidate
            } else {
                let dynamic_limit = point.material.dynamic_friction * point.normal_impulse;
                if magnitude > 0.0 {
                    let scale = dynamic_limit / magnitude;
                    [candidate[0] * scale, candidate[1] * scale]
                } else {
                    [0.0, 0.0]
                }
            };
            let delta = [
                limited[0] - point.tangent_impulse[0],
                limited[1] - point.tangent_impulse[1],
            ];
            point.tangent_impulse = limited;
            if delta != [0.0, 0.0] {
                apply_solve_impulse(world, point, 0.0, delta)?;
                max_delta = max_delta.max(delta[0].abs()).max(delta[1].abs());
            }

            // Rolling resistance: a pure torque couple about the contact plane.
            // It shares the disk-projection shape of the tangential channel but
            // never feeds back into the normal or tangential impulses.
            if point.rolling_coefficient > 0.0 && point.rolling_ceiling > 0.0 {
                let spin = relative_angular_velocity(world, point);
                let spin = [
                    spin.dot(point.rolling_axis[0]),
                    spin.dot(point.rolling_axis[1]),
                ];
                let candidate = [
                    point.rolling_impulse[0] - point.rolling_gain_inverse[0] * spin[0],
                    point.rolling_impulse[1] - point.rolling_gain_inverse[1] * spin[1],
                ];
                let magnitude = (candidate[0] * candidate[0] + candidate[1] * candidate[1]).sqrt();
                let moment = finite_or_zero(
                    point.rolling_coefficient * point.normal_impulse * point.rolling_lever,
                );
                let limit = moment.max(0.0).min(point.rolling_ceiling);
                let limited = if magnitude <= limit {
                    candidate
                } else if magnitude > 0.0 {
                    let scale = limit / magnitude;
                    [candidate[0] * scale, candidate[1] * scale]
                } else {
                    [0.0, 0.0]
                };
                let delta = [
                    limited[0] - point.rolling_impulse[0],
                    limited[1] - point.rolling_impulse[1],
                ];
                point.rolling_impulse = limited;
                if delta != [0.0, 0.0] {
                    apply_rolling_impulse(world, point, delta)?;
                    max_delta = max_delta.max(delta[0].abs()).max(delta[1].abs());
                }
            }
        }
        Ok(max_delta)
    }

    /// Freezes the pass baseline and the mean overlap of every manifold.
    ///
    /// The mean is the depth a witness would have if its manifold were a face
    /// parallel to its support. The dead band of the position pass belongs on that
    /// mean and not on every witness separately: a resting face tolerates the slop of
    /// sink, while a face whose corners sit at different depths is a misalignment and
    /// not a tolerance. Referencing it as a *couple* rather than as the slop leaves a
    /// flat manifold alone -- its mean is its own depth, so every wedge is zero and
    /// nothing turns -- while a wedge whose mean is inside the dead band is still
    /// straightened.
    ///
    /// The scan also freezes [`SolvePoint::baseline_penetration`] for every witness
    /// of the manifold, which the sweep below would otherwise do on its first touch
    /// of each point. Doing it here is what makes the mean and the wedge one reading
    /// of one pose: a pass cannot measure half its witnesses at the pose the pass
    /// started from and half at the pose the sweep already left behind.
    ///
    /// Returns the number of witness visits, which is the quantity
    /// [`SdfContactSolverConfig::max_manifold_corrections`] prices.
    fn freeze_manifold_means(&mut self) -> usize {
        let decay = self.solver.manifold_residual_decay;
        let stamp = self.pass_stamp;
        let mut visited = 0usize;
        for group in 0..self.manifold_ranges.len() {
            let range = self.manifold_ranges[group];
            let start = usize::try_from(range.start).unwrap_or(usize::MAX);
            let len = usize::try_from(range.len).unwrap_or(usize::MAX);
            let mut total = 0.0_f32;
            let mut count = 0usize;
            for slot in start..start.saturating_add(len) {
                let Some(index) = self.manifold_points.get(slot).copied() else {
                    break;
                };
                let Some(point) = self.solve_points.get_mut(index as usize) else {
                    break;
                };
                // The scan freezes the pass baseline for every witness, exactly like
                // the sweep below does on its first touch of a point, so the mean and
                // the per-witness reading are the same numbers and a manifold can
                // never be measured against a pose half of its witnesses already
                // left.
                if point.pass_stamp != stamp {
                    point.pass_stamp = stamp;
                    let baseline = (point.penetration - point.applied_correction).max(0.0);
                    point.baseline_penetration = baseline;
                    point.residual_penetration = baseline;
                }
                // With the decay channel on the residual already carries the
                // siblings' travel, so both channels read the same quantity and the
                // two never disagree about where the manifold surface is.
                let residual = if decay {
                    point.residual_penetration
                } else {
                    (point.penetration - point.applied_correction).max(0.0)
                };
                visited = visited.saturating_add(1);
                total += residual;
                count = count.saturating_add(1);
            }
            if count > 0
                && let Some(slot) = self.manifold_means.get_mut(group)
            {
                *slot = total / count as f32;
            }
        }
        visited
    }

    /// Runs one bounded position pass and returns whether it moved anything.
    ///
    /// The correction is the v0.1.0 formula applied to the *residual* overlap,
    /// so the first round of a solve is bit-identical to the single pass the
    /// module shipped with. `max_correction_speed_m_s` caps the *total* travel
    /// of one tick, not the travel of one round, so extra rounds refine the
    /// shape of the recovery without ever exceeding the configured speed.
    ///
    /// Both channels of one witness are applied as soon as they are computed, so
    /// the pass is a Gauss-Seidel sweep over witnesses and not a batched sum: the
    /// rotation a body receives at one witness is already part of the pose and the
    /// lever the next witness of that body is resolved against. See
    /// [`apply_position_share`]. The wedge couple of
    /// [`SdfContactSolverConfig::manifold_wedge_correction`] runs after the sweep,
    /// so the translation of a pass is exactly the one the shipped solver applies.
    fn position_pass(
        &mut self,
        world: &mut PhysicsWorld,
        dt: f32,
        report: &mut SdfContactSolveReport,
    ) -> Result<bool, SdfContactCacheError> {
        let slop = self.solver.penetration_slop_m;
        let baumgarte = self.solver.baumgarte;
        let budget = self.solver.max_correction_speed_m_s * dt;
        // `max_position_angle_rad == 0` is documented as pure translation, so the
        // rotational half must be off with it: otherwise the compliance of the
        // angular channel still splits the share and the pass translates less than
        // the caller asked for.
        let max_angle = self.solver.orientation.max_position_angle_rad;
        let spinning = self.solver.orientation.enabled && max_angle > 0.0;
        let mut corrected = false;
        // The bodies this pass has already turned, and the rotation it turned them
        // by. This is no longer a batch to apply once at the end: it is the state
        // the loop reads to know how far each body has moved since the pass began.
        let decay = self.solver.manifold_residual_decay;
        let wedge = self.solver.manifold_wedge_correction && spinning;
        self.position_bodies.clear();
        self.position_rotations.clear();
        self.position_translations.clear();
        self.pass_stamp = self.pass_stamp.wrapping_add(1);
        if wedge {
            // The mean is the pose this pass starts from, exactly like the
            // per-witness baseline below: every correction of the pass is measured
            // against one reading of the manifold, so a later witness never chases a
            // reference the earlier ones already moved.
            let visited = self.freeze_manifold_means();
            report.manifold_wedge_witnesses = report
                .manifold_wedge_witnesses
                .saturating_add(u64::try_from(visited).unwrap_or(u64::MAX));
        }
        for slot in 0..self.order.len() {
            let index = self.order[slot];
            // The rotation of one witness is applied to its body immediately, so
            // the next witness of that body is resolved against the pose the
            // earlier ones produced. Summing the rotations of a whole manifold and
            // turning the body once was a Jacobi step: the four corner rotations of
            // a resting box cancel exactly only while the box is still flat, and a
            // witness corrected against a pose that is several witnesses out of
            // date asks for travel the body no longer needs.
            //
            // The body budget is not re-checked here. `check_orientation_budget`
            // already rejected the tick when the movable bodies the solve may turn
            // exceed `max_bodies`, and the bodies this pass can touch are a subset
            // of those, so the list below can never grow past the ceiling.
            let (
                correction,
                share_a,
                share_b,
                body_a,
                body_b,
                r_a,
                r_b,
                normal,
                inertia_a,
                inertia_b,
            ) = {
                // The baseline is frozen on the first touch of a pass so every decay
                // of this pass recomputes from the same starting overlap.
                let stamp = self.pass_stamp;
                let point = &mut self.solve_points[index];
                if point.pass_stamp != stamp {
                    point.pass_stamp = stamp;
                    let baseline = (point.penetration - point.applied_correction).max(0.0);
                    point.baseline_penetration = baseline;
                    point.residual_penetration = baseline;
                }
                let point = &self.solve_points[index];
                // With the manifold channel on, the residual already carries what the
                // siblings of this manifold closed; subtracting this witness's own
                // travel again would charge the same overlap twice.
                let residual = if decay {
                    point.residual_penetration
                } else {
                    (point.penetration - point.applied_correction).max(0.0)
                };
                // The dead band stays the bare slop even when the wedge couple runs:
                // re-referencing the lift to the manifold was measured and rejected
                // (the lift is what balances gravity), so the translation of every
                // pass is bit-identical to the shipped solver and the couple is the
                // only thing the channel adds.
                let depth = (residual - slop).max(0.0);
                let remaining = (budget - point.applied_correction).max(0.0);
                let correction = (baumgarte * depth * point.correction_share).min(remaining);
                if correction <= 0.0 {
                    continue;
                }
                let inv_a = if point.movable_a {
                    point.inv_mass_a
                } else {
                    0.0
                };
                let inv_b = if point.movable_b {
                    point.inv_mass_b
                } else {
                    0.0
                };
                let rotational_a = point.rotational_a.max(0.0) * if spinning { 1.0 } else { 0.0 };
                let rotational_b = point.rotational_b.max(0.0) * if spinning { 1.0 } else { 0.0 };
                let compliance_a = inv_a + rotational_a;
                let compliance_b = inv_b + rotational_b;
                let total = compliance_a + compliance_b;
                if total <= 0.0 {
                    continue;
                }
                (
                    correction,
                    correction * compliance_a / total,
                    correction * compliance_b / total,
                    point.body_a,
                    point.body_b,
                    point.r_a,
                    point.r_b,
                    point.normal,
                    point.inertia_a,
                    point.inertia_b,
                )
            };
            // One body owns one displacement, so the pair of channel effects at
            // its witness must add up to its share -- not up to 1.5x it. The first
            // cut charged the whole share to the translation and then *also*
            // rotated, which pushes a manifold apart by up to 1.5x the overlap it
            // was asked to remove; gravity re-closes it and the residue is the lean
            // and the creep the stack test measures.
            //
            // So the rotation is asked for first, whatever it actually delivers at
            // the witness is measured, and the translation carries only the
            // remainder. That is exact under the position clamp: an angular channel
            // that carries most of the correction leaves a small translation, and
            // one the clamp chokes leaves it all.
            if share_a > 0.0 {
                apply_position_share(
                    world,
                    &mut self.position_bodies,
                    &mut self.position_translations,
                    &mut self.position_rotations,
                    report,
                    body_a,
                    inertia_a,
                    r_a,
                    -normal,
                    share_a,
                    spinning,
                    max_angle,
                )?;
            }
            if share_b > 0.0 {
                apply_position_share(
                    world,
                    &mut self.position_bodies,
                    &mut self.position_translations,
                    &mut self.position_rotations,
                    report,
                    body_b,
                    inertia_b,
                    r_b,
                    normal,
                    share_b,
                    spinning,
                    max_angle,
                )?;
            }
            // The pair has moved, so the separation every other witness of this
            // manifold measures has changed too. Recomputing the group here is what
            // makes the sweep over the witnesses a Gauss-Seidel step and not a
            // sequence of independent corrections.
            if decay {
                self.apply_manifold_closure(index, report);
            }
            let point = &mut self.solve_points[index];
            point.applied_correction += correction;
            corrected = true;
            report.max_correction_speed_m_s = report
                .max_correction_speed_m_s
                .max(point.applied_correction / dt);
        }
        if wedge && self.apply_manifold_wedges(world, report, max_angle, slop)? {
            corrected = true;
        }
        Ok(corrected)
    }

    /// Straightens every manifold by a pure couple.
    ///
    /// A witness that is deeper than the mean of its own manifold is a corner the
    /// pair is leaning on. The rotation that would flatten the patch is the least
    /// squares solution of `delta . (r x n) = -wedge` over the witnesses, which for a
    /// rotation `delta` and the levers `r` of one side is
    /// `delta = -gain * (sum (r x n) * wedge) / sum |r x n|^2`. Turning each movable
    /// side by its share of that solution moves every deep corner out of the contact
    /// plane and every shallow corner into it by the same amount: the two halves are
    /// opposite, so they cancel about the centroid, and the couple changes the
    /// *shape* of the contact without touching its height. The lift the translational
    /// pass produced therefore survives exactly.
    ///
    /// The normalisation is the geometric one and not `I^-1`. The inverse inertia of
    /// the body is the wrong metric here: it is an upper bound on how far a lever of
    /// that length can be turned by a unit torque, while the flattening rotation is
    /// measured against the witness levers themselves, which are several and lie at
    /// the patch radius. Using `I^-1` asks for roughly the patch radius squared over
    /// the body's radius of gyration squared -- five to ten times -- more rotation
    /// than the wedge needs, and a stack driven that way overshoots into the opposite
    /// wedge every pass and falls over.
    ///
    /// The wedge is read against the pass baseline frozen by
    /// [`Self::freeze_manifold_means`], never against the pose the sweep left
    /// behind: a reference that moves while it is measured against turns the pass
    /// into a chase, and a chase is what makes a re-referenced lift chatter.
    ///
    /// Every turn goes through [`turn_body_by`], so it shares the pass's cumulative
    /// angle cap with the sweep and is counted in
    /// [`SdfContactSolveReport::position_rotations`].
    ///
    /// Returns whether anything turned.
    fn apply_manifold_wedges(
        &mut self,
        world: &mut PhysicsWorld,
        report: &mut SdfContactSolveReport,
        max_angle: f32,
        slop: f32,
    ) -> Result<bool, SdfContactCacheError> {
        let gain = MANIFOLD_WEDGE_GAIN;
        self.wedge_bodies.clear();
        self.wedge_rotations.clear();
        let mut turned = false;
        for group in 0..self.manifold_ranges.len() {
            let range = self.manifold_ranges[group];
            let start = usize::try_from(range.start).unwrap_or(usize::MAX);
            let len = usize::try_from(range.len).unwrap_or(usize::MAX);
            // A single witness cannot encode a wedge: its mean is its own depth, so
            // its wedge is zero and the pair has no shape to straighten.
            if len < 2 {
                continue;
            }
            let Some(mean) = self.manifold_means.get(group).copied() else {
                continue;
            };
            let mut body_a = BodyHandle::INVALID;
            let mut body_b = BodyHandle::INVALID;
            let mut inv_a = 0.0_f32;
            let mut inv_b = 0.0_f32;
            let mut moment_a = Vec3::ZERO;
            let mut moment_b = Vec3::ZERO;
            let mut lever_a = 0.0_f32;
            let mut lever_b = 0.0_f32;
            let mut shallowest = f32::INFINITY;
            let mut deepest = f32::NEG_INFINITY;
            for slot in start..start.saturating_add(len) {
                let Some(index) = self.manifold_points.get(slot).copied() else {
                    break;
                };
                let Some(point) = self.solve_points.get(index as usize) else {
                    break;
                };
                shallowest = shallowest.min(point.baseline_penetration);
                deepest = deepest.max(point.baseline_penetration);
                let wedge = point.baseline_penetration - mean;
                if wedge == 0.0 {
                    continue;
                }
                if point.movable_a && point.body_a != BodyHandle::INVALID {
                    body_a = point.body_a;
                    inv_a = point.inv_mass_a;
                    let arm = point.r_a.cross(point.normal);
                    moment_a += arm * wedge;
                    lever_a += arm.length_squared();
                }
                if point.movable_b && point.body_b != BodyHandle::INVALID {
                    body_b = point.body_b;
                    inv_b = point.inv_mass_b;
                    let arm = point.r_b.cross(point.normal);
                    moment_b += arm * wedge;
                    lever_b += arm.length_squared();
                }
            }
            // Only a wedge the dead band can hide is the couple's business. When the
            // spread of a manifold is wider than the slop, the sweep has already
            // corrected its deep corners by different amounts and the pair is no
            // longer a face that needs flattening but a patch the translational
            // channel is actively closing; rotating it as well is a second correction
            // of the same overlap, and a stack driven that way swings. Inside the
            // dead band every witness of the pass was corrected by the same slop, so
            // the wedge is exactly what the sweep left untouched.
            if deepest - shallowest > slop {
                continue;
            }
            // The share of the flattening rotation each side takes is its share of
            // the mobility, the same split the translational channel uses, so a pair
            // of equal boxes turns half each and a box on the ground turns alone.
            let total = inv_a + inv_b;
            if total <= 0.0 {
                continue;
            }
            if lever_a > 0.0 && body_a != BodyHandle::INVALID {
                let delta = moment_a * (-gain * inv_a / total / lever_a);
                accumulate_wedge(
                    &mut self.wedge_bodies,
                    &mut self.wedge_rotations,
                    body_a,
                    delta,
                );
            }
            if lever_b > 0.0 && body_b != BodyHandle::INVALID {
                let delta = moment_b * (gain * inv_b / total / lever_b);
                accumulate_wedge(
                    &mut self.wedge_bodies,
                    &mut self.wedge_rotations,
                    body_b,
                    delta,
                );
            }
        }
        for slot in 0..self.wedge_bodies.len() {
            let body = self.wedge_bodies[slot];
            let delta = self.wedge_rotations[slot];
            if !delta.is_finite() || delta == Vec3::ZERO {
                continue;
            }
            if turn_body_by(
                world,
                &mut self.position_bodies,
                &mut self.position_rotations,
                report,
                body,
                delta,
                max_angle,
            )? {
                turned = true;
            }
        }
        Ok(turned)
    }

    /// Rejects a tick that would rotate more bodies than the channel admits.
    ///
    /// Counted exactly like the solve-point loop: a contact with a sleeping body
    /// or an immovable side contributes no rotation, and one body counts once no
    /// matter how many witnesses it has.
    fn check_orientation_budget(
        &mut self,
        world: &PhysicsWorld,
    ) -> Result<(), SdfContactCacheError> {
        let limit = self.solver.orientation.max_bodies;
        self.rotation_bodies.clear();
        for record in &self.records {
            if !record.matched {
                continue;
            }
            if self.is_sleeping(record.key.body_a) || self.is_sleeping(record.key.body_b) {
                continue;
            }
            for body in [record.key.body_a, record.key.body_b] {
                if body == BodyHandle::INVALID || self.rotation_bodies.contains(&body) {
                    continue;
                }
                let movable = world
                    .bodies
                    .mass_properties(body)
                    .map(is_movable)
                    .unwrap_or(false);
                if !movable {
                    continue;
                }
                if self.rotation_bodies.len() >= limit {
                    return Err(SdfContactCacheError::OrientationBudgetExceeded {
                        required: self.rotation_bodies.len().saturating_add(1),
                        limit,
                    });
                }
                self.rotation_bodies.push(body);
            }
        }
        Ok(())
    }

    /// Advances the orientation of every movable body with a solved contact.
    ///
    /// This is the rotational counterpart of the `position += velocity * dt` the
    /// caller runs for the linear part: the velocity level of the solve has always
    /// produced angular velocity through `r x j`, and this is the only place that
    /// turns it into a pose. Bodies are collected first, deduplicated, and checked
    /// against [`SdfOrientationConfig::max_bodies`] *before* the first write, so an
    /// over-budget tick leaves every orientation bit-identical.
    ///
    /// Sleeping bodies never appear here: their contacts are skipped when the
    /// solve points are built, so a sleeping body keeps the exact pose it slept
    /// in and can never drift by accumulating rounding of a zero spin.
    fn integrate_orientations(
        &mut self,
        world: &mut PhysicsWorld,
        dt: f32,
        report: &mut SdfContactSolveReport,
    ) -> Result<(), SdfContactCacheError> {
        // The velocity half of the channel is ablatable on its own: with it off
        // the solve still removes overlap through the position passes, but an
        // angular velocity the impulses produced no longer turns the pose. That is
        // the control which says how much of a stack's lean the velocity level
        // alone is responsible for.
        if !self.solver.orientation.enabled || !self.solver.orientation.velocity_integration {
            return Ok(());
        }
        let bodies = &mut self.rotation_bodies;
        bodies.clear();
        for index in 0..self.solve_points.len() {
            let point = self.solve_points[index];
            if point.movable_a && point.body_a != BodyHandle::INVALID {
                bodies.push(point.body_a);
            }
            if point.movable_b && point.body_b != BodyHandle::INVALID {
                bodies.push(point.body_b);
            }
        }
        bodies.sort_unstable_by_key(|body| body_order(*body));
        bodies.dedup();
        let limit = self.solver.orientation.max_bodies;
        if bodies.len() > limit {
            return Err(SdfContactCacheError::OrientationBudgetExceeded {
                required: bodies.len(),
                limit,
            });
        }
        for index in 0..bodies.len() {
            let body = bodies[index];
            let angular = world
                .bodies
                .angular_velocity(body)
                .ok_or(SdfContactCacheError::InvalidBody(body))?;
            if angular == Vec3::ZERO {
                continue;
            }
            let orientation = world
                .bodies
                .orientation(body)
                .ok_or(SdfContactCacheError::InvalidBody(body))?;
            let turned = integrate_orientation(orientation, angular, dt);
            if turned == orientation {
                continue;
            }
            if !turned.is_finite() {
                return Err(SdfContactCacheError::NonFiniteState(body));
            }
            if !world.bodies.set_orientation(body, turned) {
                return Err(SdfContactCacheError::InvalidBody(body));
            }
            report.orientation_bodies = report.orientation_bodies.saturating_add(1);
            let turn = (angular * dt).length();
            report.max_rotation_rad = report.max_rotation_rad.max(turn);
            report.orientation_velocity_rad += turn;
        }
        Ok(())
    }

    /// Returns the slot of `body` in the sleep registry.
    fn sleep_slot(&self, body: BodyHandle) -> Result<usize, usize> {
        self.sleep_entries
            .binary_search_by_key(&body_order(body), |entry| body_order(entry.body))
    }

    /// Returns the slot of `body` in the per-tick contact statistics.
    fn stat_slot(&self, body: BodyHandle) -> Result<usize, usize> {
        self.body_stats
            .binary_search_by_key(&body_order(body), |stat| body_order(stat.body))
    }

    /// Returns how many active contacts `body` has this tick.
    fn stat_contacts(&self, body: BodyHandle) -> u32 {
        self.stat_slot(body)
            .map_or(0, |index| self.body_stats[index].contacts)
    }

    /// Returns the deepest penetration among the contacts of `body` this tick.
    fn stat_max_penetration(&self, body: BodyHandle) -> f32 {
        self.stat_slot(body)
            .map_or(0.0, |index| self.body_stats[index].max_penetration)
    }

    /// Drops registry entries whose body left the world.
    fn prune_sleep_entries(&mut self, world: &PhysicsWorld) {
        let mut write = 0usize;
        for read in 0..self.sleep_entries.len() {
            let entry = self.sleep_entries[read];
            if world.bodies.mass_properties(entry.body).is_none() {
                self.sleep_report.pruned = self.sleep_report.pruned.saturating_add(1);
                continue;
            }
            if write != read {
                self.sleep_entries[write] = entry;
            }
            write = write.saturating_add(1);
        }
        self.sleep_entries.truncate(write);
    }

    /// Collects per-body contact counts and depths for the movable bodies.
    ///
    /// Static bodies are skipped: they can never sleep and waking them is
    /// meaningless, so they also never act as an awake neighbour.
    fn gather_body_stats(&mut self, world: &PhysicsWorld) {
        self.body_stats.clear();
        for index in 0..self.records.len() {
            let record = self.records[index];
            if !record.matched {
                continue;
            }
            for body in [record.key.body_a, record.key.body_b] {
                if body == BodyHandle::INVALID {
                    continue;
                }
                let movable = world.bodies.mass_properties(body).is_some_and(is_movable);
                if !movable {
                    continue;
                }
                push_body_stat(&mut self.body_stats, body, record.penetration);
            }
        }
    }

    /// Registers every movable contact body, failing closed on the sleep budget.
    fn register_sleep_entries(&mut self) -> Result<(), SdfContactCacheError> {
        for index in 0..self.body_stats.len() {
            let body = self.body_stats[index].body;
            if self.sleep_slot(body).is_ok() {
                continue;
            }
            let required = self.sleep_entries.len().saturating_add(1);
            let limit = self.sleep_config.max_sleeping_bodies;
            if required > limit {
                return Err(SdfContactCacheError::SleepBudgetExceeded { required, limit });
            }
            let slot = match self
                .sleep_entries
                .binary_search_by_key(&body_order(body), |entry| body_order(entry.body))
            {
                Ok(slot) | Err(slot) => slot,
            };
            self.sleep_entries.insert(slot, SleepEntry::awake(body));
        }
        Ok(())
    }

    /// Records every `(sleeping candidate, movable partner)` pair of this tick.
    fn build_sleep_links(&mut self) {
        self.sleep_links.clear();
        for index in 0..self.records.len() {
            let record = self.records[index];
            if !record.matched {
                continue;
            }
            let body_a = record.key.body_a;
            let body_b = record.key.body_b;
            let slot_a = self.sleep_slot(body_a);
            let slot_b = self.sleep_slot(body_b);
            if let (Ok(slot_a), Ok(slot_b)) = (slot_a, slot_b) {
                self.sleep_links.push(SleepLink {
                    entry: slot_a,
                    partner: slot_b,
                });
                self.sleep_links.push(SleepLink {
                    entry: slot_b,
                    partner: slot_a,
                });
            }
        }
    }

    /// Refreshes the registry and statistics of the tick, before any impulse.
    ///
    /// Everything here is read-only with respect to the world, so a budget
    /// rejection leaves the tick untouched.
    fn prepare_sleep(&mut self, world: &PhysicsWorld) -> Result<(), SdfContactCacheError> {
        self.sleep_report = SdfSleepReport::default();
        if !self.sleep_config.enabled {
            return Ok(());
        }
        self.prune_sleep_entries(world);
        self.gather_body_stats(world);
        self.register_sleep_entries()?;
        self.build_sleep_links();
        Ok(())
    }

    /// Wakes bodies whose support, anchor, speed, or neighbourhood changed.
    fn wake_pass(&mut self, world: &PhysicsWorld) -> Result<(), SdfContactCacheError> {
        if !self.sleep_config.enabled {
            return Ok(());
        }
        let config = self.sleep_config;
        for index in 0..self.sleep_entries.len() {
            if !self.sleep_entries[index].state.is_sleeping() {
                continue;
            }
            let entry = self.sleep_entries[index];
            if self.stat_contacts(entry.body) < entry.support_contacts {
                self.note_wake(index, WakeReason::SupportRemoved);
                continue;
            }
            let position = world
                .bodies
                .position(entry.body)
                .ok_or(SdfContactCacheError::InvalidBody(entry.body))?;
            if (position - entry.anchor).length() > config.wake_displacement_m {
                self.note_wake(index, WakeReason::Displaced);
                continue;
            }
            let linear = world.bodies.linear_velocity(entry.body).unwrap_or_default();
            let angular = world
                .bodies
                .angular_velocity(entry.body)
                .unwrap_or_default();
            if linear.length() > config.wake_speed_m_s
                || angular.length() > config.wake_angular_speed_rad_s
            {
                self.note_wake(index, WakeReason::ExternalForce);
            }
        }
        // A sleeping body may not carry an awake one, so waking propagates
        // through the contact graph until the island is consistent again. The
        // loop is bounded by the registry size, which bounds the island depth.
        let mut changed = true;
        let mut passes = 0usize;
        while changed && passes <= self.sleep_entries.len() {
            changed = false;
            passes = passes.saturating_add(1);
            for slot in 0..self.sleep_links.len() {
                let link = self.sleep_links[slot];
                if !self.sleep_entries[link.entry].state.is_sleeping() {
                    continue;
                }
                if !self.sleep_entries[link.partner].state.is_sleeping() {
                    self.note_wake(link.entry, WakeReason::NeighborAwake);
                    changed = true;
                }
            }
        }
        Ok(())
    }

    /// Wakes one registry entry and accounts for the reason.
    fn note_wake(&mut self, index: usize, reason: WakeReason) {
        let entry = &mut self.sleep_entries[index];
        if !entry.state.is_sleeping() {
            return;
        }
        entry.state = SdfBodySleep::Awake;
        entry.quiet_ticks = 0;
        self.sleep_report.woke = self.sleep_report.woke.saturating_add(1);
        match reason {
            WakeReason::SupportRemoved => {
                self.sleep_report.woke_support_removed =
                    self.sleep_report.woke_support_removed.saturating_add(1);
            }
            WakeReason::NeighborAwake => {
                self.sleep_report.woke_neighbor_awake =
                    self.sleep_report.woke_neighbor_awake.saturating_add(1);
            }
            WakeReason::ExternalForce => {
                self.sleep_report.woke_external_force =
                    self.sleep_report.woke_external_force.saturating_add(1);
            }
            WakeReason::Displaced => {
                self.sleep_report.woke_displaced =
                    self.sleep_report.woke_displaced.saturating_add(1);
            }
        }
    }

    /// Puts quiet bodies to sleep and refreshes the registry counters.
    fn sleep_pass(&mut self, world: &mut PhysicsWorld) -> Result<(), SdfContactCacheError> {
        if !self.sleep_config.enabled {
            self.sleep_report = SdfSleepReport::default();
            return Ok(());
        }
        let config = self.sleep_config;
        // Per-body quiet run: the body keeps a contact, it is slow, and its
        // deepest overlap neither grows nor recovers faster than the drift
        // bound. The counter is what makes deactivation hysteretic.
        for index in 0..self.sleep_entries.len() {
            let entry = self.sleep_entries[index];
            if entry.state.is_sleeping() {
                continue;
            }
            let contacts = self.stat_contacts(entry.body);
            let penetration = self.stat_max_penetration(entry.body);
            let linear = world.bodies.linear_velocity(entry.body).unwrap_or_default();
            let angular = world
                .bodies
                .angular_velocity(entry.body)
                .unwrap_or_default();
            let quiet = contacts > 0
                && linear.length() <= config.linear_speed_m_s
                && angular.length() <= config.angular_speed_rad_s
                && penetration <= config.penetration_tolerance_m
                && (penetration - entry.last_penetration).abs() <= config.penetration_drift_m;
            let counter = if quiet {
                entry.quiet_ticks.saturating_add(1)
            } else {
                0
            };
            self.sleep_entries[index].quiet_ticks = counter;
            self.sleep_entries[index].last_penetration = penetration;
            if quiet {
                self.sleep_report.quiet_ticks_max = self.sleep_report.quiet_ticks_max.max(counter);
            }
        }
        // An island sleeps as a unit. A body that rests on an awake neighbour
        // would otherwise be woken on the next tick, so the decision is taken
        // over the whole connected component: it sleeps once every member has
        // been quiet for `quiet_ticks`, and the component is found with a
        // smallest-index union-find so the outcome does not depend on order.
        let count = self.sleep_entries.len();
        self.sleep_parents.clear();
        self.sleep_parents.extend(0..count);
        for slot in 0..self.sleep_links.len() {
            let link = self.sleep_links[slot];
            union_sleep_roots(&mut self.sleep_parents, link.entry, link.partner);
        }
        self.sleep_component.clear();
        self.sleep_component.resize(count, u32::MAX);
        for index in 0..count {
            let root = sleep_root(&mut self.sleep_parents, index);
            let counter = self.sleep_entries[index].quiet_ticks;
            let slot = &mut self.sleep_component[root];
            if counter < *slot {
                *slot = counter;
            }
        }
        for index in 0..count {
            if self.sleep_entries[index].state.is_sleeping() {
                continue;
            }
            let root = sleep_root(&mut self.sleep_parents, index);
            if self.sleep_component[root] < config.quiet_ticks {
                continue;
            }
            let entry = self.sleep_entries[index];
            let position = world
                .bodies
                .position(entry.body)
                .ok_or(SdfContactCacheError::InvalidBody(entry.body))?;
            if !world.bodies.set_linear_velocity(entry.body, Vec3::ZERO) {
                return Err(SdfContactCacheError::InvalidBody(entry.body));
            }
            if !world.bodies.set_angular_velocity(entry.body, Vec3::ZERO) {
                return Err(SdfContactCacheError::InvalidBody(entry.body));
            }
            let slept_tick = self.tick;
            let support_contacts = self.stat_contacts(entry.body);
            let slot = &mut self.sleep_entries[index];
            slot.state = SdfBodySleep::Sleeping;
            slot.anchor = position;
            slot.support_contacts = support_contacts;
            slot.slept_tick = slept_tick;
            self.sleep_report.fell_asleep = self.sleep_report.fell_asleep.saturating_add(1);
        }
        let sleeping = self
            .sleep_entries
            .iter()
            .filter(|entry| entry.state.is_sleeping())
            .count();
        self.sleep_report.sleeping = sleeping;
        self.sleep_report.awake = count.saturating_sub(sleeping);
        Ok(())
    }

    fn commit_staged(&mut self) -> Result<CommitStats, SdfContactCacheError> {
        self.staged.sort_unstable_by_key(|contact| contact.key);
        let mut inserted = 0usize;
        for staged in &self.staged {
            if self
                .records
                .binary_search_by_key(&staged.key, |record| record.key)
                .is_err()
            {
                inserted = inserted.saturating_add(1);
            }
        }
        let required = self.records.len().saturating_add(inserted);
        if required > self.limits.max_contacts {
            return Err(SdfContactCacheError::ContactCapacityExceeded {
                required,
                limit: self.limits.max_contacts,
            });
        }
        let mut stats = CommitStats::default();
        for staged in &self.staged {
            match self
                .records
                .binary_search_by_key(&staged.key, |record| record.key)
            {
                Ok(index) => {
                    let record = &mut self.records[index];
                    record.point_a = staged.point_a;
                    record.point_b = staged.point_b;
                    record.normal = staged.normal;
                    record.penetration = staged.penetration;
                    record.material = staged.material;
                    record.unmatched_ticks = 0;
                    record.matched = true;
                    stats.matched = stats.matched.saturating_add(1);
                }
                Err(index) => {
                    let mut record = SdfPersistentContact::new(*staged);
                    record.matched = true;
                    record.unmatched_ticks = 0;
                    self.records.insert(index, record);
                    stats.inserted = stats.inserted.saturating_add(1);
                }
            }
        }
        self.manifolds_dirty = true;
        Ok(stats)
    }
}

#[derive(Clone, Copy, Debug)]
struct StagedContact {
    key: SdfContactKey,
    point_a: Vec3,
    point_b: Vec3,
    normal: Vec3,
    penetration: f32,
    material: SdfContactMaterial,
}

#[derive(Clone, Copy, Debug, Default)]
struct CommitStats {
    matched: usize,
    inserted: usize,
}

/// One manifold group of the current solve.
///
/// The witnesses of one manifold share the body pair, so they are grouped by the
/// ordered pair and stored contiguously in [`SdfContactCache::manifold_points`].
/// The residual decay walks exactly one such slice.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct ManifoldRange {
    /// First slot of the group in the point list.
    start: u32,
    /// Number of witnesses in the group, at least one.
    len: u32,
}

#[derive(Clone, Copy, Debug)]
struct SolvePoint {
    record: usize,
    key: SdfContactKey,
    body_a: BodyHandle,
    body_b: BodyHandle,
    point_a: Vec3,
    point_b: Vec3,
    r_a: Vec3,
    r_b: Vec3,
    normal: Vec3,
    basis: [Vec3; 2],
    material: SdfContactMaterial,
    /// Whether the tangential impulse must land on the anchored material point.
    ///
    /// `false` keeps the tangential impulse on [`Self::point_a`] / [`Self::point_b`]
    /// bit for bit, which is what makes the anchors-off configuration a valid
    /// control for the ablation.
    tangent_anchored: bool,
    /// Anchor lever of body A written back to the record when [`Self::reanchored`]
    /// is set, in the local frame of body A.
    anchor_a: Vec3,
    /// Anchor lever of body B, in the local frame of body B.
    anchor_b: Vec3,
    /// Whether this point's anchor was (re)written this solve.
    reanchored: bool,
    movable_a: bool,
    movable_b: bool,
    mass_normal: f32,
    mass_tangent: [f32; 2],
    penetration: f32,
    inv_mass_a: f32,
    inv_mass_b: f32,
    /// World-space inverse inertia of body A, used by the positional rotation.
    inertia_a: Mat3,
    /// World-space inverse inertia of body B, used by the positional rotation.
    inertia_b: Mat3,
    /// Rotational compliance of body A along the normal, in inverse kilograms.
    rotational_a: f32,
    /// Rotational compliance of body B along the normal, in inverse kilograms.
    rotational_b: f32,
    restitution_target: f32,
    normal_impulse: f32,
    tangent_impulse: [f32; 2],
    /// Accumulated angular impulses of the rolling channel, in newton-metre-seconds.
    rolling_impulse: [f32; 2],
    /// Couple axes of the two rolling channels, i.e. the tangent basis.
    rolling_axis: [Vec3; 2],
    /// Inverse angular gain of the two rolling channels; zero when immovable.
    rolling_gain_inverse: [f32; 2],
    /// Lever arm `max(|r_a|, |r_b|)` used to turn the normal impulse into a moment.
    rolling_lever: f32,
    /// Rolling-resistance coefficient copied from the solver configuration.
    rolling_coefficient: f32,
    /// Absolute angular-impulse ceiling copied from the solver configuration.
    rolling_ceiling: f32,
    /// Penetration already removed by the position passes of this solve.
    applied_correction: f32,
    /// Share of the manifold's positional budget this point is allowed to spend.
    ///
    /// One manifold with `k` witnesses must not correct its penetration `k`
    /// times: moving a body by the full depth once already resolves every point
    /// of that manifold. The share is `1 / k`, so the points of one manifold
    /// together spend exactly one manifold correction per pass.
    correction_share: f32,
    /// Manifold group of this point in [`SdfContactCache::manifold_ranges`].
    manifold: u32,
    /// Pass stamp that owns [`Self::baseline_penetration`].
    pass_stamp: u32,
    /// Overlap still open at this witness when the current pass started, in metres.
    ///
    /// This is `penetration - applied_correction` frozen at the first touch of the
    /// pass. Every decay recomputes from this value, never incrementally, which is
    /// what keeps the residual a pure function of the displacement the body pair
    /// has made: walking the same group twice yields the same residual and no
    /// overlap is removed twice.
    baseline_penetration: f32,
    /// Overlap still open at this witness right now, in metres.
    ///
    /// Starts at [`Self::baseline_penetration`] and is rewritten by
    /// [`SdfContactCache::apply_manifold_closure`] whenever a sibling of its
    /// manifold is corrected. Never negative.
    residual_penetration: f32,
}

/// Registry entry of one movable body for deactivation bookkeeping.
#[derive(Clone, Copy, Debug)]
struct SleepEntry {
    body: BodyHandle,
    state: SdfBodySleep,
    quiet_ticks: u32,
    last_penetration: f32,
    anchor: Vec3,
    support_contacts: u32,
    slept_tick: u64,
}

impl SleepEntry {
    const fn awake(body: BodyHandle) -> Self {
        Self {
            body,
            state: SdfBodySleep::Awake,
            quiet_ticks: 0,
            last_penetration: 0.0,
            anchor: Vec3::ZERO,
            support_contacts: 0,
            slept_tick: 0,
        }
    }
}

/// One `(sleeping body, movable contact partner)` edge of the current tick.
#[derive(Clone, Copy, Debug)]
struct SleepLink {
    entry: usize,
    partner: usize,
}

/// Per-tick contact aggregate of one movable body.
#[derive(Clone, Copy, Debug)]
struct BodyContactStat {
    body: BodyHandle,
    contacts: u32,
    max_penetration: f32,
}

/// Why a sleeping body had to wake up again.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WakeReason {
    SupportRemoved,
    NeighborAwake,
    ExternalForce,
    Displaced,
}

/// Returns the root of one sleep-island entry, compressing the path.
fn sleep_root(parents: &mut [usize], mut index: usize) -> usize {
    while parents[index] != index {
        parents[index] = parents[parents[index]];
        index = parents[index];
    }
    index
}

/// Merges two sleep-island entries, keeping the smaller root.
fn union_sleep_roots(parents: &mut [usize], first: usize, second: usize) {
    let mut left = sleep_root(parents, first);
    let mut right = sleep_root(parents, second);
    if left > right {
        core::mem::swap(&mut left, &mut right);
    }
    parents[right] = left;
}

/// Merges one contact into the per-body statistics, keeping them sorted.
fn push_body_stat(stats: &mut Vec<BodyContactStat>, body: BodyHandle, penetration: f32) {
    match stats.binary_search_by_key(&body_order(body), |stat| body_order(stat.body)) {
        Ok(index) => {
            let stat = &mut stats[index];
            stat.contacts = stat.contacts.saturating_add(1);
            stat.max_penetration = stat.max_penetration.max(penetration);
        }
        Err(index) => stats.insert(
            index,
            BodyContactStat {
                body,
                contacts: 1,
                max_penetration: penetration,
            },
        ),
    }
}

/// Stages every manifold of one narrow-phase pass with batch-resolved ordinals.
///
/// `ordinal_of` maps the movable body of a manifold to the stable ordinal the
/// batch assigned it; `E` lets the sphere path keep
/// [`SdfContactCacheError::UnknownSphere`] while the box path reports
/// [`SdfOrientedContactError::UnknownBox`].
fn stage_query<E, F>(
    query: &[ContactManifold],
    world: &PhysicsWorld,
    materials: &[(BodyHandle, SdfContactMaterial)],
    fallback: SdfContactMaterial,
    mut ordinal_of: F,
    staged: &mut Vec<StagedContact>,
) -> Result<(), E>
where
    E: From<SdfContactCacheError>,
    F: FnMut(BodyHandle) -> Result<u32, E>,
{
    staged.clear();
    for manifold in query {
        let ordinal = ordinal_of(manifold.body_b)?;
        stage_manifold(manifold, ordinal, world, materials, fallback, None, staged)?;
    }
    Ok(())
}

/// Stages one manifold under the key `(body_a, body_b, sphere, point index)`.
///
/// `material_override` replaces the per-body material combination. The terrain
/// channel uses it to hand each triangle its own material without registering a
/// per-body entry that would also leak into the field and pair channels.
fn stage_manifold(
    manifold: &ContactManifold,
    sphere: u32,
    world: &PhysicsWorld,
    materials: &[(BodyHandle, SdfContactMaterial)],
    fallback: SdfContactMaterial,
    material_override: Option<SdfContactMaterial>,
    output: &mut Vec<StagedContact>,
) -> Result<(), SdfContactCacheError> {
    if manifold.body_a == BodyHandle::INVALID || manifold.body_b == BodyHandle::INVALID {
        return Err(SdfContactCacheError::InvalidBodyHandle);
    }
    if manifold.is_empty() {
        return Err(SdfContactCacheError::EmptyManifold);
    }
    let normal = manifold.normal;
    if !normal.is_finite() {
        return Err(SdfContactCacheError::InvalidContactNormal);
    }
    let length = normal.length();
    if !(0.5..=2.0).contains(&length) {
        return Err(SdfContactCacheError::InvalidContactNormal);
    }
    let normal = normal / length;
    let flip = body_order(manifold.body_a) > body_order(manifold.body_b);
    let material = match material_override {
        Some(material) => material,
        None => {
            let material_a = resolve_material(materials, fallback, manifold.body_a, world);
            let material_b = resolve_material(materials, fallback, manifold.body_b, world);
            material_a.combine(material_b)
        }
    };
    for (feature, point) in manifold.points().iter().enumerate() {
        if !point.point_a.is_finite() || !point.point_b.is_finite() {
            return Err(SdfContactCacheError::InvalidContactPoint);
        }
        // Narrow phases can return a hair of negative overlap for a touching
        // pair because of rounding; anything deeper than that is invalid data.
        if !point.penetration.is_finite() || point.penetration < -1.0e-4 {
            return Err(SdfContactCacheError::InvalidPenetration);
        }
        let penetration = point.penetration.max(0.0);
        let feature =
            u32::try_from(feature).map_err(|_| SdfContactCacheError::ArithmeticOverflow)?;
        let staged = if flip {
            StagedContact {
                key: SdfContactKey::canonical(manifold.body_b, manifold.body_a, sphere, feature),
                point_a: point.point_b,
                point_b: point.point_a,
                normal: -normal,
                penetration,
                material,
            }
        } else {
            StagedContact {
                key: SdfContactKey::canonical(manifold.body_a, manifold.body_b, sphere, feature),
                point_a: point.point_a,
                point_b: point.point_b,
                normal,
                penetration,
                material,
            }
        };
        output.push(staged);
    }
    Ok(())
}

fn resolve_material(
    materials: &[(BodyHandle, SdfContactMaterial)],
    fallback: SdfContactMaterial,
    body: BodyHandle,
    world: &PhysicsWorld,
) -> SdfContactMaterial {
    if let Ok(index) =
        materials.binary_search_by_key(&body_order(body), |(handle, _)| body_order(*handle))
    {
        return materials[index].1;
    }
    world
        .bodies
        .material(body)
        .map_or(fallback, SdfContactMaterial::from_physics)
}

/// Worst-case constraint evaluations one solve of `active` contacts may spend.
///
/// The bound mirrors the iteration loop of [`SdfContactCache::solve`]: each of
/// the `position_rounds` rounds runs `velocity_iterations` sweeps, and every
/// sweep and every position pass visits each active point once, so the cap is
/// `active * (velocity_iterations * position_rounds + position_rounds)`. It is
/// evaluated before the solver touches the world, which makes the work budget a
/// fail-closed preflight instead of a post-hoc report.
fn planned_work(
    active: usize,
    config: SdfContactSolverConfig,
) -> Result<u64, SdfContactCacheError> {
    let per_point = u64::from(config.velocity_iterations)
        .saturating_mul(u64::from(config.position_rounds))
        .saturating_add(u64::from(config.position_rounds));
    let contacts = u64::try_from(active).map_err(|_| SdfContactCacheError::ArithmeticOverflow)?;
    contacts
        .checked_mul(per_point)
        .ok_or(SdfContactCacheError::ArithmeticOverflow)
}

/// Worst-case per-witness positional rotations of one solve.
///
/// The position pass rotates a body at the witness it resolves, so a solved
/// contact can cost two rotations (one per movable side) in each position round.
/// That is an upper bound on the writes, not a prediction of them: a witness with
/// no penetration beyond the slop, an immovable side, and a body that already
/// spent its angle budget all cost nothing. The bound is what makes the budget a
/// preflight -- it can be computed from the contact count alone, before the first
/// write of the tick.
///
/// A channel with a zero angle cap never rotates, so it plans no rotation at all
/// and a zero cap is a legal configuration there.
/// Fraction of the measured wedge one position pass removes with a couple.
///
/// The wedge couple is a positional correction, so this is a relaxation factor and
/// not a physical stiffness: the rotation it asks for is already the rotation that
/// would flatten the patch, and the pass takes a fraction of it so a manifold whose
/// depth reading is noisy cannot be over-rotated into the opposite wedge. One half
/// of the wedge is removed per pass at `0.5`, which is fast enough to close the
/// `0.05` degrees an interface of the tower hides before gravity re-closes it and
/// slow enough that the sweep's own rotation is never cancelled out.
const MANIFOLD_WEDGE_GAIN: f32 = 0.1;

fn planned_manifold_corrections(
    active: usize,
    config: SdfContactSolverConfig,
) -> Result<u64, SdfContactCacheError> {
    if !config.manifold_residual_decay && !config.manifold_wedge_correction {
        return Ok(0);
    }
    let contacts = u64::try_from(active).map_err(|_| SdfContactCacheError::ArithmeticOverflow)?;
    let rounds = u64::from(config.position_rounds);
    let mut planned = 0u64;
    if config.manifold_wedge_correction {
        // One scan visits every witness of a manifold once per position pass, and a
        // manifold never repeats a witness, so the scan is `contacts` visits a round.
        planned = planned
            .checked_add(
                contacts
                    .checked_mul(rounds)
                    .ok_or(SdfContactCacheError::ArithmeticOverflow)?,
            )
            .ok_or(SdfContactCacheError::ArithmeticOverflow)?;
    }
    if !config.manifold_residual_decay {
        return Ok(planned);
    }
    // A manifold with `k` witnesses rewrites `k` residuals per corrected witness, so
    // `k * k` per round; no manifold carries more than `MAX_MANIFOLD_POINTS`, so the
    // whole contact set costs at most `contacts * k * k` per round.
    let fan_out = u64::try_from(MAX_MANIFOLD_POINTS)
        .map_err(|_| SdfContactCacheError::ArithmeticOverflow)?
        .saturating_mul(
            u64::try_from(MAX_MANIFOLD_POINTS)
                .map_err(|_| SdfContactCacheError::ArithmeticOverflow)?,
        )
        .saturating_mul(rounds);
    planned
        .checked_add(
            contacts
                .checked_mul(fan_out)
                .ok_or(SdfContactCacheError::ArithmeticOverflow)?,
        )
        .ok_or(SdfContactCacheError::ArithmeticOverflow)
}

fn planned_position_rotations(
    active: usize,
    config: SdfContactSolverConfig,
) -> Result<usize, SdfContactCacheError> {
    let orientation = config.orientation;
    if !orientation.enabled || orientation.max_position_angle_rad <= 0.0 {
        return Ok(0);
    }
    let sides = active
        .checked_mul(2)
        .ok_or(SdfContactCacheError::ArithmeticOverflow)?;
    let rounds = usize::try_from(config.position_rounds)
        .map_err(|_| SdfContactCacheError::ArithmeticOverflow)?;
    let sides = sides
        .checked_mul(rounds)
        .ok_or(SdfContactCacheError::ArithmeticOverflow)?;
    if config.manifold_wedge_correction {
        // A manifold turns both of its bodies at most once per round, and a tick
        // never carries more manifolds than contacts, so the couple can double the
        // plan of the sweep.
        return sides
            .checked_mul(2)
            .ok_or(SdfContactCacheError::ArithmeticOverflow);
    }
    Ok(sides)
}

/// Levers one contact uses this solve, and the anchor to persist for it.
///
/// The normal channel always acts on the witness the narrow phase reported,
/// because that is the point the overlap was measured at; only the tangential
/// channel is anchored. Applying the *normal* impulse at a displaced anchor was
/// the first cut of this channel and it measurably hurt: the support line of a
/// box moves with the anchor while gravity pulls on the box, which turns the
/// stack and creeps it sideways. The friction impulse is different — it acts on a
/// material point of the real surface, and holding it in the body frame is
/// exactly the property that stops a resting stack from creeping.
#[derive(Clone, Copy, Debug)]
struct AnchorLevers {
    /// Lever from the centre of body A to the tick's witness.
    r_a: Vec3,
    /// Lever from the centre of body B to the tick's witness.
    r_b: Vec3,
    /// Lever from the centre of body A to the anchored material point.
    ///
    /// Equal to [`Self::r_a`] whenever the anchor is not in use, so the disabled
    /// path keeps the exact float value of the narrow phase and stays
    /// bit-identical to the solver without the channel.
    tangent_r_a: Vec3,
    /// Lever from the centre of body B to the anchored material point.
    tangent_r_b: Vec3,
    /// Whether the tangential channel must act on the anchored levers.
    tangent_anchored: bool,
    /// Lever of the anchor in the local frame of body A.
    anchor_a: Vec3,
    /// Lever of the anchor in the local frame of body B.
    anchor_b: Vec3,
    /// Whether the anchor must be written back to the record.
    reanchored: bool,
}

/// Resolves the levers of one contact, following the persisted anchor when it is still valid.
///
/// The witness the narrow phase reports is a *fresh* point of the contact patch
/// every tick, so a tangential impulse that anchors to it anchors to a slightly
/// different material point each time and leaves a residual torque about the
/// patch. The persisted anchor is stored in the local frame of each body, so it
/// follows translation and rotation exactly and only has to be re-derived when
/// the world-space anchor has drifted away from the witness by more than
/// [`SdfAnchorConfig::reanchor_threshold_m`].
///
/// The drift is measured in world space against the tick's witness, because that
/// is the only place the two frames can actually disagree.
fn anchor_levers(
    config: SdfAnchorConfig,
    record: &SdfPersistentContact,
    position_a: Vec3,
    position_b: Vec3,
    orientation_a: Quat,
    orientation_b: Quat,
) -> AnchorLevers {
    let witness_a = record.point_a - position_a;
    let witness_b = record.point_b - position_b;
    if !config.enabled {
        // The control: the tangential channel acts on the fresh witness, exactly
        // as before the channel existed. Nothing is written back, so a record that
        // was anchored by an earlier tick keeps its (now unused) anchor.
        return AnchorLevers {
            r_a: witness_a,
            r_b: witness_b,
            tangent_r_a: witness_a,
            tangent_r_b: witness_b,
            tangent_anchored: false,
            anchor_a: record.anchor_a,
            anchor_b: record.anchor_b,
            reanchored: false,
        };
    }
    if record.anchored {
        let tangent_r_a = orientation_a * record.anchor_a;
        let tangent_r_b = orientation_b * record.anchor_b;
        let drift = (tangent_r_a - witness_a)
            .length()
            .max((tangent_r_b - witness_b).length());
        if drift <= config.reanchor_threshold_m {
            return AnchorLevers {
                r_a: witness_a,
                r_b: witness_b,
                tangent_r_a,
                tangent_r_b,
                tangent_anchored: true,
                anchor_a: record.anchor_a,
                anchor_b: record.anchor_b,
                reanchored: false,
            };
        }
    }
    // Either the contact is new or the witness walked away from the anchor far
    // enough that the two no longer describe the same material point. Both cases
    // anchor on the witness of this tick.
    AnchorLevers {
        r_a: witness_a,
        r_b: witness_b,
        tangent_r_a: witness_a,
        tangent_r_b: witness_b,
        tangent_anchored: true,
        anchor_a: orientation_a.inverse() * witness_a,
        anchor_b: orientation_b.inverse() * witness_b,
        reanchored: true,
    }
}

fn build_solve_point(
    world: &PhysicsWorld,
    record: &SdfPersistentContact,
    config: SdfContactSolverConfig,
) -> Result<SolvePoint, SdfContactCacheError> {
    let body_a = record.key.body_a;
    let body_b = record.key.body_b;
    let properties_a = world
        .bodies
        .mass_properties(body_a)
        .ok_or(SdfContactCacheError::InvalidBody(body_a))?;
    let properties_b = world
        .bodies
        .mass_properties(body_b)
        .ok_or(SdfContactCacheError::InvalidBody(body_b))?;
    let position_a = world
        .bodies
        .position(body_a)
        .ok_or(SdfContactCacheError::InvalidBody(body_a))?;
    let position_b = world
        .bodies
        .position(body_b)
        .ok_or(SdfContactCacheError::InvalidBody(body_b))?;
    let orientation_a = world
        .bodies
        .orientation(body_a)
        .ok_or(SdfContactCacheError::InvalidBody(body_a))?;
    let orientation_b = world
        .bodies
        .orientation(body_b)
        .ok_or(SdfContactCacheError::InvalidBody(body_b))?;
    let linear_a = world
        .bodies
        .linear_velocity(body_a)
        .ok_or(SdfContactCacheError::InvalidBody(body_a))?;
    let linear_b = world
        .bodies
        .linear_velocity(body_b)
        .ok_or(SdfContactCacheError::InvalidBody(body_b))?;
    let angular_a = world
        .bodies
        .angular_velocity(body_a)
        .ok_or(SdfContactCacheError::InvalidBody(body_a))?;
    let angular_b = world
        .bodies
        .angular_velocity(body_b)
        .ok_or(SdfContactCacheError::InvalidBody(body_b))?;
    if !position_a.is_finite()
        || !position_b.is_finite()
        || !orientation_a.is_finite()
        || !orientation_b.is_finite()
    {
        return Err(SdfContactCacheError::NonFiniteState(body_a));
    }
    if !linear_a.is_finite()
        || !linear_b.is_finite()
        || !angular_a.is_finite()
        || !angular_b.is_finite()
    {
        return Err(SdfContactCacheError::NonFiniteState(body_b));
    }

    let levers = anchor_levers(
        config.anchor,
        record,
        position_a,
        position_b,
        orientation_a,
        orientation_b,
    );
    let r_a = levers.r_a;
    let r_b = levers.r_b;
    // The tangential channel solves its effective mass with the anchored lever,
    // because that is where its impulse will actually land.
    let tangent_r_a = levers.tangent_r_a;
    let tangent_r_b = levers.tangent_r_b;
    let inertia_a = inverse_inertia_world(orientation_a, properties_a.inv_inertia);
    let inertia_b = inverse_inertia_world(orientation_b, properties_b.inv_inertia);
    let basis = tangent_basis(record.normal);
    let mass_normal = effective_mass(
        properties_a.inv_mass,
        properties_b.inv_mass,
        inertia_a,
        inertia_b,
        r_a,
        r_b,
        record.normal,
    );
    let mass_tangent = [
        effective_mass(
            properties_a.inv_mass,
            properties_b.inv_mass,
            inertia_a,
            inertia_b,
            tangent_r_a,
            tangent_r_b,
            basis[0],
        ),
        effective_mass(
            properties_a.inv_mass,
            properties_b.inv_mass,
            inertia_a,
            inertia_b,
            tangent_r_a,
            tangent_r_b,
            basis[1],
        ),
    ];
    let relative = linear_b + angular_b.cross(r_b) - linear_a - angular_a.cross(r_a);
    let normal_velocity = relative.dot(record.normal);
    let restitution_target = if normal_velocity < -config.restitution_threshold_m_s {
        -record.material.restitution * normal_velocity
    } else {
        0.0
    };

    let previous = record.normal * record.normal_impulse
        + record.basis[0] * record.tangent_impulse[0]
        + record.basis[1] * record.tangent_impulse[1];
    let warm = config.warm_start;
    let mut normal_impulse = (previous.dot(record.normal) * warm).max(0.0);
    if !normal_impulse.is_finite() {
        normal_impulse = 0.0;
    }
    let mut tangent_impulse = [previous.dot(basis[0]) * warm, previous.dot(basis[1]) * warm];
    if !tangent_impulse[0].is_finite() {
        tangent_impulse[0] = 0.0;
    }
    if !tangent_impulse[1].is_finite() {
        tangent_impulse[1] = 0.0;
    }
    let static_limit = record.material.static_friction * normal_impulse;
    let magnitude =
        (tangent_impulse[0] * tangent_impulse[0] + tangent_impulse[1] * tangent_impulse[1]).sqrt();
    if magnitude > static_limit {
        let scale = if magnitude > 0.0 {
            static_limit / magnitude
        } else {
            0.0
        };
        tangent_impulse[0] *= scale;
        tangent_impulse[1] *= scale;
    }
    let rolling_lever = r_a.length().max(r_b.length());
    let rolling_limit = rolling_impulse_limit(normal_impulse, &config.rolling, rolling_lever);
    let rolling_impulse = if config.rolling.enabled {
        let mut rolling = [
            finite_or_zero(record.rolling_impulse[0] * warm),
            finite_or_zero(record.rolling_impulse[1] * warm),
        ];
        let magnitude = (rolling[0] * rolling[0] + rolling[1] * rolling[1]).sqrt();
        if magnitude > rolling_limit {
            let scale = if magnitude > 0.0 {
                rolling_limit / magnitude
            } else {
                0.0
            };
            rolling[0] *= scale;
            rolling[1] *= scale;
        }
        rolling
    } else {
        [0.0, 0.0]
    };

    let movable_a = is_movable(properties_a);
    let movable_b = is_movable(properties_b);

    Ok(SolvePoint {
        record: 0,
        key: record.key,
        body_a,
        body_b,
        // The normal impulse acts on the witness, which is where the overlap was
        // measured; the tangential impulse acts on the anchored material point.
        point_a: record.point_a,
        point_b: record.point_b,
        r_a,
        r_b,
        tangent_anchored: levers.tangent_anchored,
        normal: record.normal,
        basis,
        material: record.material,
        anchor_a: levers.anchor_a,
        anchor_b: levers.anchor_b,
        reanchored: levers.reanchored,
        movable_a,
        movable_b,
        mass_normal,
        mass_tangent,
        penetration: record.penetration,
        inv_mass_a: properties_a.inv_mass,
        inv_mass_b: properties_b.inv_mass,
        inertia_a,
        inertia_b,
        rotational_a: rotational_mass(inertia_a, r_a, record.normal),
        rotational_b: rotational_mass(inertia_b, r_b, record.normal),
        restitution_target,
        normal_impulse,
        tangent_impulse,
        rolling_impulse,
        rolling_axis: [basis[0], basis[1]],
        rolling_gain_inverse: rolling_gain(inertia_a, inertia_b, movable_a, movable_b, basis),
        rolling_lever,
        rolling_coefficient: if config.rolling.enabled {
            config.rolling.coefficient
        } else {
            0.0
        },
        rolling_ceiling: if config.rolling.enabled {
            config.rolling.max_angular_impulse_ns
        } else {
            0.0
        },
        applied_correction: 0.0,
        correction_share: 1.0,
        manifold: 0,
        pass_stamp: 0,
        baseline_penetration: 0.0,
        residual_penetration: 0.0,
    })
}

/// Applies one rotation vector to the orientation of `body`.
///
/// A zero or non-finite rotation is a no-op rather than an error: the positional
/// channel derives its angle from a lever arm and an inverse inertia, and a body
/// that cannot rotate (a static body, or one authored with zero inertia) simply
/// has nothing to apply. The only failures are a missing body and a state the
/// world refuses, which are the same failures the translational half reports.
fn turn_body(
    world: &mut PhysicsWorld,
    body: BodyHandle,
    rotation: Vec3,
) -> Result<(), SdfContactCacheError> {
    if rotation == Vec3::ZERO {
        return Ok(());
    }
    let orientation = world
        .bodies
        .orientation(body)
        .ok_or(SdfContactCacheError::InvalidBody(body))?;
    let turned = rotated(orientation, rotation);
    if !turned.is_finite() {
        return Err(SdfContactCacheError::NonFiniteState(body));
    }
    if !world.bodies.set_orientation(body, turned) {
        return Err(SdfContactCacheError::InvalidBody(body));
    }
    Ok(())
}

fn relative_velocity(world: &PhysicsWorld, point: &SolvePoint) -> Vec3 {
    relative_velocity_at(world, point, point.r_a, point.r_b)
}

/// Relative velocity with explicit levers, so the same formula serves the witness
/// frame of the normal channel and the anchor frame of the tangential one.
fn relative_velocity_at(world: &PhysicsWorld, point: &SolvePoint, r_a: Vec3, r_b: Vec3) -> Vec3 {
    let linear_a = world
        .bodies
        .linear_velocity(point.body_a)
        .unwrap_or_default();
    let angular_a = world
        .bodies
        .angular_velocity(point.body_a)
        .unwrap_or_default();
    let linear_b = world
        .bodies
        .linear_velocity(point.body_b)
        .unwrap_or_default();
    let angular_b = world
        .bodies
        .angular_velocity(point.body_b)
        .unwrap_or_default();
    linear_b + angular_b.cross(r_b) - linear_a - angular_a.cross(r_a)
}

fn apply_solve_impulse(
    world: &mut PhysicsWorld,
    point: &SolvePoint,
    normal_impulse: f32,
    tangent_impulse: [f32; 2],
) -> Result<(), SdfContactCacheError> {
    if !point.tangent_anchored {
        let impulse = point.normal * normal_impulse
            + point.basis[0] * tangent_impulse[0]
            + point.basis[1] * tangent_impulse[1];
        if point.movable_b && !world.apply_impulse(point.body_b, impulse, point.point_b) {
            return Err(SdfContactCacheError::SolverImpulseRejected(point.body_b));
        }
        if point.movable_a && !world.apply_impulse(point.body_a, -impulse, point.point_a) {
            return Err(SdfContactCacheError::SolverImpulseRejected(point.body_a));
        }
        return Ok(());
    }
    // The anchored point is carried in the body frame and rebuilt from the pose it
    // is applied with. That is the whole point of the channel: a position pass
    // between two velocity sweeps turns the bodies, so a world point frozen when
    // the solve points were built would no longer sit on the surface it belongs to.
    let normal = point.normal * normal_impulse;
    let tangential = point.basis[0] * tangent_impulse[0] + point.basis[1] * tangent_impulse[1];
    let Some(position_a) = world.bodies.position(point.body_a) else {
        return Err(SdfContactCacheError::InvalidBody(point.body_a));
    };
    let Some(orientation_a) = world.bodies.orientation(point.body_a) else {
        return Err(SdfContactCacheError::InvalidBody(point.body_a));
    };
    let tangent_a = position_a + orientation_a * point.anchor_a;
    if point.movable_b {
        let Some(position_b) = world.bodies.position(point.body_b) else {
            return Err(SdfContactCacheError::InvalidBody(point.body_b));
        };
        let Some(orientation_b) = world.bodies.orientation(point.body_b) else {
            return Err(SdfContactCacheError::InvalidBody(point.body_b));
        };
        let tangent_b = position_b + orientation_b * point.anchor_b;
        if !world.apply_impulse(point.body_b, normal, point.point_b)
            || !world.apply_impulse(point.body_b, tangential, tangent_b)
        {
            return Err(SdfContactCacheError::SolverImpulseRejected(point.body_b));
        }
    }
    if point.movable_a
        && (!world.apply_impulse(point.body_a, -normal, point.point_a)
            || !world.apply_impulse(point.body_a, -tangential, tangent_a))
    {
        return Err(SdfContactCacheError::SolverImpulseRejected(point.body_a));
    }
    Ok(())
}

fn relative_angular_velocity(world: &PhysicsWorld, point: &SolvePoint) -> Vec3 {
    let angular_a = world
        .bodies
        .angular_velocity(point.body_a)
        .unwrap_or_default();
    let angular_b = world
        .bodies
        .angular_velocity(point.body_b)
        .unwrap_or_default();
    angular_b - angular_a
}

fn effective_mass(
    inv_mass_a: f32,
    inv_mass_b: f32,
    inertia_a: Mat3,
    inertia_b: Mat3,
    r_a: Vec3,
    r_b: Vec3,
    direction: Vec3,
) -> f32 {
    let angular_a = rotational_mass(inertia_a, r_a, direction);
    let angular_b = rotational_mass(inertia_b, r_b, direction);
    let inverse = inv_mass_a + inv_mass_b + angular_a + angular_b;
    if inverse > 0.0 && inverse.is_finite() {
        1.0 / inverse
    } else {
        0.0
    }
}

/// Rotational part of the unit-direction compliance of one witness.
///
/// It is the inverse of the effective rotational inertia seen along `direction`
/// at the lever arm `lever`, i.e. the angular half of [`effective_mass`]. The
/// positional channel uses the ratio of this term to the whole compliance to
/// decide how much of a correction travels as rotation and how much as
/// translation, so the two halves can never double-count the same displacement.
fn rotational_mass(inertia: Mat3, lever: Vec3, direction: Vec3) -> f32 {
    direction.dot((inertia * lever.cross(direction)).cross(lever))
}

/// Rotation one witness may contribute, bounded by half of its own share.
///
/// Without the bound the angular response is unbounded per unit of overlap: an
/// inverse inertia of 5000 turns a 0.8 mm correction into 0.4 rad of raw
/// rotation, and three positional passes of that flip a capsule onto its end.
fn limited_rotation(inertia: Mat3, lever: Vec3, displacement: Vec3, share: f32) -> Vec3 {
    limit_rotation_displacement(
        raw_rotation(inertia, lever, displacement),
        lever.length(),
        0.5 * share,
    )
}

/// Moves one witness side by its whole share, turning the body on the way.
///
/// This is the per-witness half of the position pass: the body is translated and
/// rotated here, before the next witness is looked at, so every later witness of
/// the same body is resolved against the pose this call produced. `bodies` and
/// `rotations` are the pass's running record of how far each body has turned; the
/// entry is opened on the first rotation of a body and grown in place afterwards.
///
/// Three invariants make the step safe:
///
/// - The rotation applied here is the difference between the clamped *resultant*
///   turn of this body and the turn it already received, so the cap
///   [`SdfOrientationConfig::max_position_angle_rad`] bounds the whole pass and
///   not one witness: a body whose witnesses disagree turns by their clamped
///   resultant, exactly as the batched implementation ended up, while each step
///   is still a real pose the next witness is resolved against. Bounding the
///   resultant instead of each step is what keeps the cancellation a symmetric
///   manifold relies on: clamping every witness on its own let a four-corner
///   contact accumulate four times the cap (measured: the tower leaned 0.85°
///   instead of 0.49°).
/// - The translation carries only `share - delivered`, where `delivered` is the
///   normal displacement the rotation actually produced at the witness. The two
///   channels therefore add up to the share instead of up to 1.5x of it.
/// - The lever is refreshed by the rotation this body has already received in this
///   pass. Translation moves the centre of mass and the witness together, so it
///   cannot change a lever; only the rotation can. A body that has not turned yet
///   keeps the exact lever the narrow phase reported, which is what keeps a scene
///   with one witness per body bit-identical to the batched implementation.
///
/// The world-space inverse inertia is the one the tick was built with, not one
/// re-derived from the refreshed orientation: rotating it as well would make the
/// step a function of the order the witnesses happen to be visited in for a body
/// whose inertia ellipsoid is not a sphere, and the angle cap already bounds what
/// the approximation can cost. This is the documented numeric layer of the channel
/// (see [`super::orientation`]).
fn apply_position_share(
    world: &mut PhysicsWorld,
    bodies: &mut Vec<BodyHandle>,
    translations: &mut Vec<Vec3>,
    rotations: &mut Vec<Vec3>,
    report: &mut SdfContactSolveReport,
    body: BodyHandle,
    inertia: Mat3,
    lever: Vec3,
    direction: Vec3,
    share: f32,
    spinning: bool,
    max_angle: f32,
) -> Result<(), SdfContactCacheError> {
    let slot = bodies.iter().position(|candidate| *candidate == body);
    let applied = match slot {
        Some(index) => rotations[index],
        None => Vec3::ZERO,
    };
    // The lever is the one the manifold was built with, not the one the previous
    // witness left behind. Refreshing it after every witness was measured and is
    // worse on every scene: the witnesses of one manifold then each charge their
    // rotation against a lever an earlier witness already moved, which counts the
    // same overlap more than once. The visit order is still sequential -- the pose
    // and the residual the next witness is resolved against are the ones this call
    // leaves behind -- so only the linearisation point stays at the tick.
    let rotation = if spinning {
        let requested = limited_rotation(inertia, lever, direction * share, share);
        clamp_rotation(applied + requested, max_angle) - applied
    } else {
        Vec3::ZERO
    };
    let delivered = rotation.cross(lever).dot(direction).clamp(0.0, share);
    let translation = direction * (share - delivered);
    let position = world
        .bodies
        .position(body)
        .ok_or(SdfContactCacheError::InvalidBody(body))?;
    let placed = position + translation;
    if !world.bodies.set_position(body, placed) {
        return Err(SdfContactCacheError::InvalidBody(body));
    }
    if rotation != Vec3::ZERO {
        turn_body(world, body, rotation)?;
        report.position_rotations = report.position_rotations.saturating_add(1);
        report.max_rotation_rad = report.max_rotation_rad.max(rotation.length());
        report.orientation_position_rad += rotation.length();
    }
    // The translation is recorded even when the body did not turn: the manifold
    // channel needs to know how far the witness itself moved, and a purely
    // translational correction moves it just as much.
    match slot {
        Some(index) => {
            translations[index] += translation;
            rotations[index] += rotation;
        }
        None => {
            bodies.push(body);
            translations.push(translation);
            rotations.push(rotation);
        }
    }
    Ok(())
}

/// Adds one manifold's share of the flattening rotation to a body's total.
///
/// The couple is a Jacobi step at the level of the body, not of the manifold: every
/// manifold a body takes part in contributes the rotation that would flatten *that*
/// patch, and the body turns by the sum once. Skipping the duplicate would make the
/// result depend on the order the manifolds happened to be visited in.
fn accumulate_wedge(
    bodies: &mut Vec<BodyHandle>,
    rotations: &mut Vec<Vec3>,
    body: BodyHandle,
    delta: Vec3,
) {
    if !delta.is_finite() || delta == Vec3::ZERO {
        return;
    }
    match bodies.iter().position(|candidate| *candidate == body) {
        Some(index) => rotations[index] += delta,
        None => {
            bodies.push(body);
            rotations.push(delta);
        }
    }
}

/// Turns one body by a positional rotation under the pass's cumulative angle cap.
///
/// This is the rotational half of [`apply_position_share`] on its own. The wedge
/// couple is a pure rotation, so it adds no translation and leaves the translation
/// bookkeeping of the pass alone, but it still records the rotation it delivered:
/// the next turn of the same body -- the sweep of a later round included -- has to
/// be clamped against everything the pass already spent, or a body could be walked
/// past the cap one witness at a time.
///
/// Returns whether the body actually turned: a turn the cap fully chokes is not a
/// correction and must not make the pass report that it moved anything.
fn turn_body_by(
    world: &mut PhysicsWorld,
    bodies: &mut Vec<BodyHandle>,
    rotations: &mut Vec<Vec3>,
    report: &mut SdfContactSolveReport,
    body: BodyHandle,
    rotation: Vec3,
    max_angle: f32,
) -> Result<bool, SdfContactCacheError> {
    let slot = bodies.iter().position(|candidate| *candidate == body);
    let applied = match slot {
        Some(index) => rotations[index],
        None => Vec3::ZERO,
    };
    let rotation = clamp_rotation(applied + rotation, max_angle) - applied;
    if rotation == Vec3::ZERO {
        return Ok(false);
    }
    turn_body(world, body, rotation)?;
    report.position_rotations = report.position_rotations.saturating_add(1);
    report.max_rotation_rad = report.max_rotation_rad.max(rotation.length());
    report.orientation_position_rad += rotation.length();
    match slot {
        Some(index) => rotations[index] += rotation,
        None => {
            bodies.push(body);
            rotations.push(rotation);
        }
    }
    Ok(true)
}

/// Returns the inverse angular gain of the two rolling channels.
///
/// Channel `i` applies a couple about `basis[1 - i]` and is measured against
/// the relative angular velocity about `basis[i]`, so the two channels form a
/// coupled pair exactly like the two tangential directions. A body pair that
/// cannot rotate on either axis yields a zero inverse, which disables the
/// channel for that point instead of dividing by zero.
fn rolling_gain(
    inertia_a: Mat3,
    inertia_b: Mat3,
    movable_a: bool,
    movable_b: bool,
    basis: [Vec3; 2],
) -> [f32; 2] {
    let zero = Mat3::ZERO;
    let combined =
        if movable_a { inertia_a } else { zero } + if movable_b { inertia_b } else { zero };
    let mut inverse = [0.0f32; 2];
    for channel in 0..2 {
        // The channel applies its torque along the same tangent it measures, so
        // the gain is the diagonal `t · (I^-1 t)`: positive for a body with any
        // rotational mobility, and exactly the scalar that turns a measured
        // spin rate into the impulse that cancels it.
        let tangent = basis[channel];
        let gain = tangent.dot(combined * tangent);
        if gain > 0.0 && gain.is_finite() {
            inverse[channel] = 1.0 / gain;
        }
    }
    inverse
}

/// Returns the angular-impulse radius allowed for one contact.
///
/// The rolling resistance moment of a loaded contact is `μ_r * N * R`, and it
/// is additionally capped by the configured ceiling, so a huge normal load can
/// never inject an unbounded spin.
fn rolling_impulse_limit(normal_impulse: f32, config: &SdfRollingConfig, lever: f32) -> f32 {
    if !config.enabled {
        return 0.0;
    }
    let moment = finite_or_zero(config.coefficient * normal_impulse * lever);
    let ceiling = finite_or_zero(config.max_angular_impulse_ns);
    moment.max(0.0).min(ceiling.max(0.0))
}

/// Applies one rolling angular-impulse delta as a pure torque couple.
fn apply_rolling_impulse(
    world: &mut PhysicsWorld,
    point: &SolvePoint,
    delta: [f32; 2],
) -> Result<(), SdfContactCacheError> {
    if delta == [0.0, 0.0] {
        return Ok(());
    }
    let couple = point.rolling_axis[0] * delta[0] + point.rolling_axis[1] * delta[1];
    if !couple.is_finite() {
        return Err(SdfContactCacheError::SolverImpulseRejected(point.body_b));
    }
    if point.movable_b && !world.apply_torque_impulse(point.body_b, couple) {
        return Err(SdfContactCacheError::SolverImpulseRejected(point.body_b));
    }
    if point.movable_a && !world.apply_torque_impulse(point.body_a, -couple) {
        return Err(SdfContactCacheError::SolverImpulseRejected(point.body_a));
    }
    Ok(())
}

/// Builds a deterministic orthonormal tangent basis for `normal`.
fn tangent_basis(normal: Vec3) -> [Vec3; 2] {
    let reference = if normal.x.abs() <= normal.y.abs() && normal.x.abs() <= normal.z.abs() {
        Vec3::X
    } else if normal.y.abs() <= normal.z.abs() {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let tangent = normal.cross(reference).normalize_or_zero();
    [tangent, normal.cross(tangent)]
}

fn inverse_inertia_world(orientation: Quat, inv_inertia: Vec3) -> Mat3 {
    let rotation = Mat3::from_quat(orientation);
    rotation * Mat3::from_diagonal(inv_inertia.max(Vec3::ZERO)) * rotation.transpose()
}

fn is_movable(properties: MassProperties) -> bool {
    properties.inv_mass != 0.0 || properties.inv_inertia != Vec3::ZERO
}

/// Height of a contact point used by [`SdfSolveOrder::Support`], in metres.
fn support_height(point: &SolvePoint) -> f32 {
    let a = point.point_a.y;
    let b = point.point_b.y;
    if a < b {
        a
    } else {
        b
    }
}

const fn body_order(body: BodyHandle) -> (u32, u32) {
    (body.index(), body.generation())
}

fn finite_or_zero(value: f32) -> f32 {
    if value.is_finite() {
        value
    } else {
        0.0
    }
}

/// Number of trilinear bracket corners.
const BRACKET_CORNERS: usize = 8;

/// Admission strategy for one narrow-phase pass.
///
/// The two variants exist so both sides of the culling comparison run the same
/// code: only the set of visited bricks differs.
#[derive(Clone, Copy, Debug)]
enum Admission<'a> {
    /// Visit only the pairs the broad phase published.
    Candidates(&'a SdfBroadPhase),
    /// Visit every sphere against every declared cell.
    Exhaustive(&'a SdfBroadPhase),
}

impl<'a> Admission<'a> {
    /// Returns the broad phase that supplies the cells.
    const fn phase(self) -> &'a SdfBroadPhase {
        match self {
            Self::Candidates(phase) | Self::Exhaustive(phase) => phase,
        }
    }

    /// Reports whether this strategy ignores the candidate set.
    const fn exhaustive(self) -> bool {
        matches!(self, Self::Exhaustive(_))
    }
}

/// Lattice address of the eight samples around one sphere centre.
///
/// The brick and in-brick offset of every corner are precomputed once, so
/// visiting a brick and filling the bracket are both `O(1)` and the sampling
/// order is fixed by corner index rather than by brick order.
struct Bracket {
    fractions: [f64; 3],
    bricks: [BrickCoord; BRACKET_CORNERS],
    offsets: [usize; BRACKET_CORNERS],
}

/// Rejects a candidate set that could silently under-report contacts.
///
/// Checks, in order: the broad phase was queried with this batch's sphere
/// count, it declares exactly the resident brick set, and every declared cell
/// bounds equals its brick's world extent. A mismatch means the gate cannot
/// stand in for the full path, so it is refused before any sampling happens.
fn verify_admission(
    broad: &SdfBroadPhase,
    batch: &SdfSphereContactBatch,
    snapshot: &SdfPhysicsSnapshot,
    spacing: i128,
    edge_voxels: i32,
) -> Result<i128, SdfContactCacheError> {
    let report = broad.report();
    let spheres = batch.spheres().len();
    if report.spheres != spheres {
        return Err(SdfContactCacheError::BroadPhaseSphereCountMismatch {
            queried: report.spheres,
            batch: spheres,
        });
    }
    let bricks = snapshot.grid().brick_count();
    if report.cells != bricks {
        return Err(SdfContactCacheError::BroadPhaseCoverageMismatch {
            cells: report.cells,
            bricks,
        });
    }
    let edge_mm = spacing
        .checked_mul(i128::from(edge_voxels))
        .ok_or(SdfContactCacheError::ArithmeticOverflow)?;
    let transform = snapshot.transform();
    let mip = batch.mip();
    for cell in broad.cells() {
        if cell.brick.mip != mip {
            return Err(SdfContactCacheError::BroadPhaseCellBoundsMismatch { cell: cell.cell });
        }
        let origin = brick_origin_mm(transform, cell.brick, edge_mm)?;
        for ((&lattice, &min), &max) in origin
            .iter()
            .zip(cell.min_mm.iter())
            .zip(cell.max_mm.iter())
        {
            let expected_min = i128::from(lattice);
            let expected_max = expected_min + edge_mm - 1;
            let matches = i128::from(min) == expected_min && i128::from(max) == expected_max;
            if !matches {
                return Err(SdfContactCacheError::BroadPhaseCellBoundsMismatch { cell: cell.cell });
            }
        }
    }
    Ok(edge_mm)
}

/// Maps a brick's lattice origin to world millimetres.
fn brick_origin_mm(
    transform: WorldSdfTransform,
    brick: BrickCoord,
    edge_mm: i128,
) -> Result<[i64; 3], SdfContactCacheError> {
    let coordinates = [
        i128::from(brick.x),
        i128::from(brick.y),
        i128::from(brick.z),
    ];
    let mut origin = [0_i64; 3];
    for axis in 0..3 {
        let offset = coordinates[axis]
            .checked_mul(edge_mm)
            .ok_or(SdfContactCacheError::ArithmeticOverflow)?;
        let value = i128::from(transform.origin_mm()[axis])
            .checked_add(offset)
            .ok_or(SdfContactCacheError::ArithmeticOverflow)?;
        origin[axis] =
            i64::try_from(value).map_err(|_| SdfContactCacheError::ArithmeticOverflow)?;
    }
    Ok(origin)
}

/// Derives the eight bracket corners of one sphere centre.
///
/// This mirrors the private narrow-phase lattice decomposition exactly, so the
/// admitted path interpolates the identical eight samples.
fn bracket_corners(
    center: [i64; 3],
    transform: WorldSdfTransform,
    spacing: i128,
    mip: u8,
    edge_voxels: i32,
) -> Result<Bracket, SdfContactCacheError> {
    let mut fractions = [0.0_f64; 3];
    let mut corners = [[0_i32; 2]; 3];
    for axis in 0..3 {
        let delta = i128::from(center[axis]) - i128::from(transform.origin_mm()[axis]);
        let lower = i32::try_from(delta.div_euclid(spacing))
            .map_err(|_| SdfContactCacheError::Bridge(SdfBridgeError::VoxelCoordinateOutOfRange))?;
        let upper = lower
            .checked_add(1)
            .ok_or(SdfContactCacheError::ArithmeticOverflow)?;
        fractions[axis] = delta.rem_euclid(spacing) as f64 / spacing as f64;
        corners[axis] = [lower, upper];
    }
    let width =
        usize::try_from(edge_voxels).map_err(|_| SdfContactCacheError::ArithmeticOverflow)?;
    let mut bricks = [BrickCoord::new(0, 0, 0, 0); BRACKET_CORNERS];
    let mut offsets = [0_usize; BRACKET_CORNERS];
    for index in 0..BRACKET_CORNERS {
        let voxel = [
            corners[0][index & 1],
            corners[1][(index >> 1) & 1],
            corners[2][index >> 2],
        ];
        let mut coordinates = [0_i32; 3];
        let mut local = [0_usize; 3];
        for axis in 0..3 {
            coordinates[axis] = voxel[axis].div_euclid(edge_voxels);
            local[axis] = usize::try_from(voxel[axis].rem_euclid(edge_voxels))
                .map_err(|_| SdfContactCacheError::ArithmeticOverflow)?;
        }
        bricks[index] = BrickCoord::new(coordinates[0], coordinates[1], coordinates[2], mip);
        let offset = local[2]
            .checked_mul(width)
            .and_then(|row| row.checked_add(local[1]))
            .and_then(|row| row.checked_mul(width))
            .and_then(|row| row.checked_add(local[0]))
            .ok_or(SdfContactCacheError::ArithmeticOverflow)?;
        offsets[index] = offset;
    }
    Ok(Bracket {
        fractions,
        bricks,
        offsets,
    })
}

/// Fills every bracket corner that this brick owns.
///
/// A candidate whose brick is not resident is a stale gate and fails closed:
/// the plain path would have read that brick, so skipping it would change the
/// result.
fn collect_brick(
    snapshot: &SdfPhysicsSnapshot,
    brick: BrickCoord,
    sphere: u32,
    bracket: &Bracket,
    samples: &mut [f64; BRACKET_CORNERS],
    filled: &mut [bool; BRACKET_CORNERS],
) -> Result<(), SdfContactCacheError> {
    let values = snapshot
        .grid()
        .brick_samples(brick)
        .map_err(|error| SdfContactCacheError::Bridge(SdfBridgeError::GridQuery(error)))?
        .ok_or(SdfContactCacheError::BroadPhaseCandidateNotResident { sphere, brick })?;
    for index in 0..BRACKET_CORNERS {
        if filled[index] || bracket.bricks[index] != brick {
            continue;
        }
        let value = values
            .get(bracket.offsets[index])
            .ok_or(SdfContactCacheError::GridSampleOutOfRange { brick })?;
        samples[index] = f64::from(*value);
        filled[index] = true;
    }
    Ok(())
}

/// Trilinear distance and derivative from eight ordered corner samples.
///
/// Corner index is `x | y << 1 | z << 2`, matching the narrow-phase sampling.
fn interpolate_gradient(
    samples: &[f64; BRACKET_CORNERS],
    fractions: [f64; 3],
    scale: f64,
    derivative_scale: f64,
) -> SdfDistanceGradient {
    let [x, y, z] = fractions;
    let [a, b, c, d, e, f, g, h] = *samples;
    let lower = lerp(lerp(a, b, x), lerp(c, d, x), y);
    let upper = lerp(lerp(e, f, x), lerp(g, h, x), y);
    let gradient = [
        lerp(lerp(b - a, d - c, y), lerp(f - e, h - g, y), z),
        lerp(lerp(c - a, d - b, x), lerp(g - e, h - f, x), z),
        lerp(lerp(e - a, f - b, x), lerp(g - c, h - d, x), y),
    ];
    SdfDistanceGradient {
        distance_mm: lerp(lower, upper, z) * scale,
        gradient: gradient.map(|value| value * derivative_scale),
    }
}

/// Turns one interpolated bracket into a manifold, or `None` when separated.
///
/// This is the narrow-phase manifold construction verbatim: the admitted path
/// must not introduce a second, subtly different, assembly.
fn manifold_from_gradient(
    batch: &SdfSphereContactBatch,
    sphere: &SdfSphereBody,
    center_mm: [i64; 3],
    gradient: SdfDistanceGradient,
) -> Result<Option<ContactManifold>, SdfContactCacheError> {
    let radius_m = f64::from(sphere.radius_mm) / 1_000.0;
    let distance_m = gradient.distance_mm / 1_000.0;
    if distance_m > radius_m {
        return Ok(None);
    }
    let normal = gradient.unit_normal().ok_or(SdfContactCacheError::Bridge(
        SdfBridgeError::InvalidContactData,
    ))?;
    let origin_mm = batch.physics_origin_mm();
    let mut local_center_m = [0.0_f32; 3];
    let mut normal_m = [0.0_f32; 3];
    for axis in 0..3 {
        let local = (i128::from(center_mm[axis]) - i128::from(origin_mm[axis])) as f64 / 1_000.0;
        local_center_m[axis] = local as f32;
        normal_m[axis] = normal[axis] as f32;
    }
    let position = Vec3::new(local_center_m[0], local_center_m[1], local_center_m[2]);
    let normal = Vec3::new(normal_m[0], normal_m[1], normal_m[2]);
    let distance = distance_m as f32;
    let radius = radius_m as f32;
    let penetration = radius - distance;
    let point_a = position - normal * distance;
    let point_b = position - normal * radius;
    let usable = penetration.is_finite()
        && normal.is_finite()
        && point_a.is_finite()
        && point_b.is_finite()
        && penetration >= 0.0;
    if !usable {
        return Err(SdfContactCacheError::Bridge(
            SdfBridgeError::InvalidContactData,
        ));
    }
    let mut manifold = ContactManifold::new(batch.world_body(), sphere.body, normal);
    let pushed = manifold.push(ContactPoint::new(point_a, point_b, penetration));
    if !pushed {
        return Err(SdfContactCacheError::Bridge(
            SdfBridgeError::InvalidContactData,
        ));
    }
    Ok(Some(manifold))
}

/// Converts a body position in metres to world millimetres.
///
/// Mirrors the narrow-phase conversion so both paths derive the same centre.
pub(super) fn position_to_world_mm(position: Vec3, origin_mm: [i64; 3]) -> Option<[i64; 3]> {
    if !position.is_finite() {
        return None;
    }
    let mut result = [0_i64; 3];
    for axis in 0..3 {
        let local_mm = (f64::from(position[axis]) * 1_000.0).round();
        if !local_mm.is_finite() || local_mm < i128::MIN as f64 || local_mm >= i128::MAX as f64 {
            return None;
        }
        let global = i128::from(origin_mm[axis]).checked_add(local_mm as i128)?;
        result[axis] = i64::try_from(global).ok()?;
    }
    Some(result)
}

fn lerp(lower: f64, upper: f64, fraction: f64) -> f64 {
    lower + (upper - lower) * fraction
}
