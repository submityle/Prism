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

use core::cmp::Ordering;
use std::fmt;
use std::vec::Vec;

use glam::{Mat3, Quat, Vec3};
use prism_physics_core::{
    BodyHandle, ContactManifold, ContactPoint, MassProperties, PhysicsMaterial, PhysicsWorld,
    MAX_MANIFOLD_POINTS,
};
use prism_world_residency::BrickCoord;

use super::{
    SdfBridgeError, SdfBroadPhase, SdfDistanceGradient, SdfPhysicsSnapshot, SdfSphereBatchError,
    SdfSphereBody, SdfSphereContactBatch, WorldSdfTransform,
};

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
}

impl SdfContactCacheLimits {
    /// Creates explicit limits. Values are validated when a cache is built.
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
        }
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
}

impl fmt::Display for SdfContactCacheError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLimits { field } => {
                write!(formatter, "invalid contact cache limit: {field}")
            }
            Self::AllocationFailed => write!(formatter, "contact cache allocation failed"),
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
        }
    }
}

impl std::error::Error for SdfContactCacheError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Batch(error) => Some(error),
            Self::Bridge(error) => Some(error),
            _ => None,
        }
    }
}

impl From<SdfSphereBatchError> for SdfContactCacheError {
    fn from(error: SdfSphereBatchError) -> Self {
        Self::Batch(error)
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
    /// Sequential-impulse sweeps per solve, in `1..=64`.
    pub velocity_iterations: u32,
}

impl SdfContactSolverConfig {
    /// Creates a validated solver configuration.
    pub fn new(
        baumgarte: f32,
        penetration_slop_m: f32,
        max_correction_speed_m_s: f32,
        restitution_threshold_m_s: f32,
        warm_start: f32,
        velocity_iterations: u32,
    ) -> Result<Self, SdfContactCacheError> {
        if !baumgarte.is_finite() || !(0.0..=1.0).contains(&baumgarte) {
            return Err(SdfContactCacheError::InvalidSolverConfig { field: "baumgarte" });
        }
        if !penetration_slop_m.is_finite() || penetration_slop_m < 0.0 {
            return Err(SdfContactCacheError::InvalidSolverConfig {
                field: "penetration_slop_m",
            });
        }
        if !max_correction_speed_m_s.is_finite() || max_correction_speed_m_s < 0.0 {
            return Err(SdfContactCacheError::InvalidSolverConfig {
                field: "max_correction_speed_m_s",
            });
        }
        if !restitution_threshold_m_s.is_finite() || restitution_threshold_m_s < 0.0 {
            return Err(SdfContactCacheError::InvalidSolverConfig {
                field: "restitution_threshold_m_s",
            });
        }
        if !warm_start.is_finite() || !(0.0..=1.0).contains(&warm_start) {
            return Err(SdfContactCacheError::InvalidSolverConfig {
                field: "warm_start",
            });
        }
        if !(1..=64).contains(&velocity_iterations) {
            return Err(SdfContactCacheError::InvalidSolverConfig {
                field: "velocity_iterations",
            });
        }
        Ok(Self {
            baumgarte,
            penetration_slop_m,
            max_correction_speed_m_s,
            restitution_threshold_m_s,
            warm_start,
            velocity_iterations,
        })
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
            velocity_iterations: 4,
        }
    }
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
    basis: [Vec3; 2],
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
            basis: tangent_basis(staged.normal),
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
    manifolds: Vec<ContactManifold>,
    solve_points: Vec<SolvePoint>,
    manifolds_dirty: bool,
    tick: u64,
    open: bool,
    generated: bool,
    solved: bool,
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
        let mut materials = Vec::new();
        materials
            .try_reserve_exact(limits.max_materials)
            .map_err(|_| SdfContactCacheError::AllocationFailed)?;
        Ok(Self {
            limits,
            solver,
            default_material,
            materials,
            records,
            staged,
            query,
            manifolds,
            solve_points,
            manifolds_dirty: false,
            tick: 0,
            open: false,
            generated: false,
            solved: false,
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
        self.generated = false;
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
        if self.generated {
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
        self.generated = true;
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
        if self.generated {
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
        self.generated = true;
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
        self.staged.clear();
        {
            let materials = &self.materials;
            let staged = &mut self.staged;
            for manifold in &self.query {
                let sphere = batch
                    .spheres()
                    .binary_search_by_key(&body_order(manifold.body_b), |sphere| {
                        body_order(sphere.body)
                    })
                    .map_err(|_| SdfContactCacheError::UnknownSphere(manifold.body_b))?;
                let sphere =
                    u32::try_from(sphere).map_err(|_| SdfContactCacheError::ArithmeticOverflow)?;
                stage_manifold(
                    manifold,
                    sphere,
                    world,
                    materials,
                    self.default_material,
                    staged,
                )?;
            }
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
    /// constraints. Penetration beyond the slop is then removed with a bounded
    /// position correction that translates the bodies apart by inverse mass.
    ///
    /// The caller owns gravity, integration, and every other external force;
    /// this method only changes velocities through contacts and positions
    /// through penetration recovery.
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
        let active = self.records.iter().filter(|record| record.matched).count();
        if active > self.solve_points.capacity() {
            return Err(SdfContactCacheError::ContactCapacityExceeded {
                required: active,
                limit: self.solve_points.capacity(),
            });
        }

        self.solve_points.clear();
        let mut report = SdfContactSolveReport::default();
        for (index, record) in self.records.iter().enumerate() {
            if !record.matched {
                continue;
            }
            let mut point = build_solve_point(world, record, self.solver)?;
            point.record = index;
            report.contacts += 1;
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
            self.solve_points.push(point);
        }
        self.solved = true;

        for _ in 0..self.solver.velocity_iterations {
            for point in &mut self.solve_points {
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
                }
            }
        }

        for point in &self.solve_points {
            let record = &mut self.records[point.record];
            record.normal_impulse = point.normal_impulse;
            record.tangent_impulse = point.tangent_impulse;
            record.basis = point.basis;
            report.total_normal_impulse += point.normal_impulse;
            if point.normal_impulse > 0.0 {
                report.solved += 1;
            }
        }

        for point in &self.solve_points {
            let depth = (point.penetration - self.solver.penetration_slop_m).max(0.0);
            let limit = self.solver.max_correction_speed_m_s * dt;
            let correction = (self.solver.baumgarte * depth).min(limit);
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
            let total = inv_a + inv_b;
            if total <= 0.0 {
                continue;
            }
            if inv_a > 0.0 {
                let position = world
                    .bodies
                    .position(point.body_a)
                    .ok_or(SdfContactCacheError::InvalidBody(point.body_a))?;
                let moved = position - point.normal * (correction * inv_a / total);
                if !world.bodies.set_position(point.body_a, moved) {
                    return Err(SdfContactCacheError::InvalidBody(point.body_a));
                }
            }
            if inv_b > 0.0 {
                let position = world
                    .bodies
                    .position(point.body_b)
                    .ok_or(SdfContactCacheError::InvalidBody(point.body_b))?;
                let moved = position + point.normal * (correction * inv_b / total);
                if !world.bodies.set_position(point.body_b, moved) {
                    return Err(SdfContactCacheError::InvalidBody(point.body_b));
                }
            }
            report.max_correction_speed_m_s = report.max_correction_speed_m_s.max(correction / dt);
        }
        self.manifolds_dirty = true;
        Ok(report)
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
        self.manifolds.clear();
        self.manifolds_dirty = true;
        self.staged.clear();
        self.tick = self.tick.saturating_add(1);
        self.open = false;
        self.generated = false;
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

#[derive(Clone, Copy, Debug)]
struct SolvePoint {
    record: usize,
    body_a: BodyHandle,
    body_b: BodyHandle,
    point_a: Vec3,
    point_b: Vec3,
    r_a: Vec3,
    r_b: Vec3,
    normal: Vec3,
    basis: [Vec3; 2],
    material: SdfContactMaterial,
    movable_a: bool,
    movable_b: bool,
    mass_normal: f32,
    mass_tangent: [f32; 2],
    penetration: f32,
    inv_mass_a: f32,
    inv_mass_b: f32,
    restitution_target: f32,
    normal_impulse: f32,
    tangent_impulse: [f32; 2],
}

fn stage_manifold(
    manifold: &ContactManifold,
    sphere: u32,
    world: &PhysicsWorld,
    materials: &[(BodyHandle, SdfContactMaterial)],
    fallback: SdfContactMaterial,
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
    let material_a = resolve_material(materials, fallback, manifold.body_a, world);
    let material_b = resolve_material(materials, fallback, manifold.body_b, world);
    let material = material_a.combine(material_b);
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

    let r_a = record.point_a - position_a;
    let r_b = record.point_b - position_b;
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
            r_a,
            r_b,
            basis[0],
        ),
        effective_mass(
            properties_a.inv_mass,
            properties_b.inv_mass,
            inertia_a,
            inertia_b,
            r_a,
            r_b,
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

    Ok(SolvePoint {
        record: 0,
        body_a,
        body_b,
        point_a: record.point_a,
        point_b: record.point_b,
        r_a,
        r_b,
        normal: record.normal,
        basis,
        material: record.material,
        movable_a: is_movable(properties_a),
        movable_b: is_movable(properties_b),
        mass_normal,
        mass_tangent,
        penetration: record.penetration,
        inv_mass_a: properties_a.inv_mass,
        inv_mass_b: properties_b.inv_mass,
        restitution_target,
        normal_impulse,
        tangent_impulse,
    })
}

fn relative_velocity(world: &PhysicsWorld, point: &SolvePoint) -> Vec3 {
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
    linear_b + angular_b.cross(point.r_b) - linear_a - angular_a.cross(point.r_a)
}

fn apply_solve_impulse(
    world: &mut PhysicsWorld,
    point: &SolvePoint,
    normal_impulse: f32,
    tangent_impulse: [f32; 2],
) -> Result<(), SdfContactCacheError> {
    let impulse = point.normal * normal_impulse
        + point.basis[0] * tangent_impulse[0]
        + point.basis[1] * tangent_impulse[1];
    if point.movable_b && !world.apply_impulse(point.body_b, impulse, point.point_b) {
        return Err(SdfContactCacheError::SolverImpulseRejected(point.body_b));
    }
    if point.movable_a && !world.apply_impulse(point.body_a, -impulse, point.point_a) {
        return Err(SdfContactCacheError::SolverImpulseRejected(point.body_a));
    }
    Ok(())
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
    let angular_a = direction.dot((inertia_a * r_a.cross(direction)).cross(r_a));
    let angular_b = direction.dot((inertia_b * r_b.cross(direction)).cross(r_b));
    let inverse = inv_mass_a + inv_mass_b + angular_a + angular_b;
    if inverse > 0.0 && inverse.is_finite() {
        1.0 / inverse
    } else {
        0.0
    }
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
fn position_to_world_mm(position: Vec3, origin_mm: [i64; 3]) -> Option<[i64; 3]> {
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
