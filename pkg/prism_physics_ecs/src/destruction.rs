//! ECS-side destruction: turning a recorded impact into simulated fragments.
//!
//! This module is the consumer of the analytic fracture machinery in
//! [`prism_physics_core::fracture`]. It owns the ECS half of the feature:
//!
//! * authoring — [`Breakable`] marks a body as fragile and names its material,
//!   impact threshold, fragment count and density;
//! * a request queue — [`FractureRequestQueue`] carries [`FractureRequest`]s
//!   (target entity, [`Impact`], optional [`FracturePattern`]/seed override)
//!   from gameplay or tests into the simulation stage;
//! * a deterministic fracture pass — every request that passes validation
//!   replaces the target body with convex-hull fragments whose masses sum to
//!   the original mass and whose combined linear momentum equals the original
//!   momentum plus the applied impulse;
//! * typed failure — every request either produces a [`FractureReport`] or a
//!   [`FractureRefusal`], and a refused request leaves the world byte-identical
//!   (no body, collider, shape or entity is touched);
//! * observability — [`DestructionDiagnostics`] carries per-tick outcomes and a
//!   bounded ring of [`DestructionEvent`]s.
//!
//! Determinism is a hard requirement: the seed sites are derived from a hash of
//! the target handle and the impact (or from [`FractureRequest::with_seed`]),
//! the fracture core is deterministic, and fragments are spawned in cell order,
//! so replaying the same request on the same world produces the identical set
//! of bodies (and an identical world fingerprint).
//!
//! # Provenance
//!
//! This module contains no Unreal Engine source or derived code. Voronoi
//! decomposition and convex-hull generation live in `prism_physics_core`; this
//! file only maps ECS authoring onto them and conserves mass and momentum.

use std::collections::{BTreeSet, VecDeque};

use glam::{Quat, Vec3};
use prism_ecs::prelude::{Component, Entity, Resource, World};
use prism_physics_core::BodyKind;
use prism_physics_core::collider::{ColliderShape, ConvexMeshData};
use prism_physics_core::fracture::{
    FractureConfig, MAX_FRACTURE_SEEDS, fracture_aabb, scatter_impact,
};
use prism_physics_core::{BodyDesc, BodyHandle, ColliderHandle, PhysicsMaterial, PhysicsWorld};
use prism_transform::Transform;

use crate::{
    BodyBinding, Collider, CollisionShape, PhysicsBindings, PhysicsDiagnostics, PhysicsWorldResource,
    RigidBody, Velocity, assembly, sync,
};

/// How many recent [`DestructionEvent`]s [`DestructionDiagnostics`] retains.
pub const RECENT_EVENT_CAPACITY: usize = 32;

/// The brittle behaviour of a material: how seeds cluster around an impact and
/// how much of the impact energy becomes fragment separation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FractureMaterial {
    /// Thin, brittle material: many small shards clustered tightly at the impact.
    Glass,
    /// Coarse rubble: a moderate impact cluster and moderate scatter.
    Concrete,
    /// Fibrous material: wide, sparse splitting with little separation speed.
    Wood,
}

impl FractureMaterial {
    /// Fraction of seeds placed in the impact cluster.
    #[must_use]
    pub const fn impact_cluster_fraction(self) -> f32 {
        match self {
            FractureMaterial::Glass => 0.75,
            FractureMaterial::Concrete => 0.5,
            FractureMaterial::Wood => 0.3,
        }
    }

    /// Impact-cluster radius as a fraction of the body's smallest extent.
    ///
    /// Scaling by the body size keeps the pattern usable from a centimetre
    /// shard to a metre-thick wall with the same authored material.
    #[must_use]
    pub const fn impact_cluster_radius_fraction(self) -> f32 {
        match self {
            FractureMaterial::Glass => 0.35,
            FractureMaterial::Concrete => 0.25,
            FractureMaterial::Wood => 0.5,
        }
    }

    /// Symbolic seed-perturbation magnitude as a fraction of the body extent.
    #[must_use]
    pub const fn seed_jitter_fraction(self) -> f32 {
        match self {
            FractureMaterial::Glass => 1.0e-4,
            FractureMaterial::Concrete => 2.0e-4,
            FractureMaterial::Wood => 8.0e-4,
        }
    }

    /// Fraction of the impact-induced speed that becomes outward separation.
    ///
    /// Applied as a per-fragment radial kick and then removed in the mean by the
    /// momentum correction, so it changes the spread without changing the total
    /// momentum.
    #[must_use]
    pub const fn separation_fraction(self) -> f32 {
        match self {
            FractureMaterial::Glass => 0.35,
            FractureMaterial::Concrete => 0.2,
            FractureMaterial::Wood => 0.15,
        }
    }
}

/// Marks a body as breakable and holds its authored fracture parameters.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct Breakable {
    /// Brittle behaviour used when a request does not override the pattern.
    pub material: FractureMaterial,
    /// Minimum impulse magnitude (N·s) that breaks the body. A weaker impact is
    /// still consumed as a request but reported as
    /// [`FractureRefusal::BelowThreshold`].
    pub threshold: f32,
    /// Requested fragment count (seeds). Clamped by [`DestructionBudget`].
    pub seed_count: usize,
    /// Density used only when the parent body carries no finite dynamic mass
    /// (static or kinematic authoring). Dynamic bodies keep their authored mass.
    pub density: f32,
}

impl Breakable {
    /// A breakable body of `material` with a 16-fragment pattern and 1 N·s
    /// threshold. `density` defaults to [`Breakable::DEFAULT_DENSITY`].
    #[must_use]
    pub const fn new(material: FractureMaterial) -> Breakable {
        Breakable {
            material,
            threshold: 1.0,
            seed_count: FractureConfig::DEFAULT_SEED_COUNT,
            density: Breakable::DEFAULT_DENSITY,
        }
    }

    /// Default density (kg/m³) used for parents without authored dynamic mass.
    pub const DEFAULT_DENSITY: f32 = 1000.0;

    /// Sets the break threshold in N·s.
    #[must_use]
    pub const fn with_threshold(mut self, threshold: f32) -> Breakable {
        self.threshold = threshold;
        self
    }

    /// Sets the requested fragment count.
    #[must_use]
    pub const fn with_fragments(mut self, seed_count: usize) -> Breakable {
        self.seed_count = seed_count;
        self
    }

    /// Sets the fallback density used for static/kinematic parents.
    #[must_use]
    pub const fn with_density(mut self, density: f32) -> Breakable {
        self.density = density;
        self
    }
}

/// Per-request override of the authored fracture pattern.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FracturePattern {
    /// Brittle behaviour for this request.
    pub material: FractureMaterial,
    /// Requested fragment count for this request.
    pub seed_count: usize,
}

impl FracturePattern {
    /// A pattern of `seed_count` fragments using `material`'s clustering.
    #[must_use]
    pub const fn new(material: FractureMaterial, seed_count: usize) -> FracturePattern {
        FracturePattern {
            material,
            seed_count,
        }
    }
}

/// A single impact: where it lands, which way it pushes and how hard.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Impact {
    /// World-space contact point.
    pub point: Vec3,
    /// World-space push direction. Normalised internally; a zero vector is an
    /// [`FractureRefusal::InvalidImpact`].
    pub direction: Vec3,
    /// Impulse magnitude in N·s. Must be finite and non-negative.
    pub impulse: f32,
}

impl Impact {
    /// An impact at `point` pushing along `direction` with `impulse` N·s.
    #[must_use]
    pub const fn new(point: Vec3, direction: Vec3, impulse: f32) -> Impact {
        Impact {
            point,
            direction,
            impulse,
        }
    }
}

/// A request to fracture one entity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FractureRequest {
    /// Entity that should break. Must carry [`Breakable`].
    pub target: Entity,
    /// The impact that breaks it.
    pub impact: Impact,
    /// Pattern override; `None` uses the target's [`Breakable`] parameters.
    pub pattern: Option<FracturePattern>,
    /// Explicit seed; `None` derives one from the target and impact so that the
    /// same scenario always produces the same fragments.
    pub seed: Option<u64>,
}

impl FractureRequest {
    /// A request using the target's authored pattern and a derived seed.
    #[must_use]
    pub const fn new(target: Entity, impact: Impact) -> FractureRequest {
        FractureRequest {
            target,
            impact,
            pattern: None,
            seed: None,
        }
    }

    /// Overrides the fracture pattern for this request.
    #[must_use]
    pub const fn with_pattern(mut self, pattern: FracturePattern) -> FractureRequest {
        self.pattern = Some(pattern);
        self
    }

    /// Pins the fracture seed for this request.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> FractureRequest {
        self.seed = Some(seed);
        self
    }
}

/// Requests consumed by [`process`] during [`crate::SyncStage::Merge`].
///
/// A request is always consumed: it produces exactly one [`FractureOutcome`],
/// whether that outcome is a fracture or a typed refusal.
#[derive(Resource, Default, Debug)]
pub struct FractureRequestQueue {
    requests: Vec<FractureRequest>,
}

impl FractureRequestQueue {
    /// An empty queue.
    #[must_use]
    pub const fn new() -> FractureRequestQueue {
        FractureRequestQueue {
            requests: Vec::new(),
        }
    }

    /// Queues one request.
    pub fn push(&mut self, request: FractureRequest) {
        self.requests.push(request);
    }

    /// Queues a fracture of `target` by `impact` using the authored pattern.
    pub fn fracture(&mut self, target: Entity, impact: Impact) {
        self.requests.push(FractureRequest::new(target, impact));
    }

    /// Number of queued requests.
    #[must_use]
    pub fn len(&self) -> usize {
        self.requests.len()
    }

    /// `true` when nothing is queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.requests.is_empty()
    }

    /// Drops every queued request without processing it.
    pub fn clear(&mut self) {
        self.requests.clear();
    }

    /// Takes the queued requests, leaving the queue empty.
    fn take(&mut self) -> Vec<FractureRequest> {
        std::mem::take(&mut self.requests)
    }
}

/// Hard caps on how much a single step may fracture.
///
/// Every cap is a refusal rather than a silent degradation: when a request
/// cannot be honoured within budget the body stays intact and the request
/// reports the specific [`FractureRefusal`].
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq)]
pub struct DestructionBudget {
    /// Maximum requested fragments for one body.
    pub max_fragments_per_body: usize,
    /// Maximum fragments created by all requests in one step.
    pub max_fragments_per_step: usize,
    /// Maximum live core bodies after a fracture.
    pub max_bodies: usize,
    /// Maximum entries in the core shape registry after a fracture.
    pub max_collider_shapes: usize,
}

impl DestructionBudget {
    /// Default per-body fragment cap.
    pub const DEFAULT_FRAGMENTS_PER_BODY: usize = 32;
    /// Default per-step fragment cap.
    pub const DEFAULT_FRAGMENTS_PER_STEP: usize = 128;
    /// Default live-body cap.
    pub const DEFAULT_BODIES: usize = 16_384;
    /// Default shape-registry cap.
    pub const DEFAULT_COLLIDER_SHAPES: usize = 65_536;
}

impl Default for DestructionBudget {
    fn default() -> Self {
        DestructionBudget {
            max_fragments_per_body: DestructionBudget::DEFAULT_FRAGMENTS_PER_BODY,
            max_fragments_per_step: DestructionBudget::DEFAULT_FRAGMENTS_PER_STEP,
            max_bodies: DestructionBudget::DEFAULT_BODIES,
            max_collider_shapes: DestructionBudget::DEFAULT_COLLIDER_SHAPES,
        }
    }
}

/// Why a [`FractureRequest`] did not produce fragments.
///
/// Every variant leaves the world untouched: the target body, its collider and
/// the core shape registry are byte-identical to before the request.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FractureRefusal {
    /// The target has no [`Breakable`] component.
    NotBreakable,
    /// The impact is weaker than the authored threshold.
    BelowThreshold {
        /// Impact impulse magnitude (N·s).
        impulse: f32,
        /// Authored threshold (N·s).
        threshold: f32,
    },
    /// The impact point/direction is non-finite, the direction is degenerate, or
    /// the impulse is negative or non-finite.
    InvalidImpact,
    /// The effective fragment count is zero.
    NoPattern,
    /// The effective fragment count exceeds [`MAX_FRACTURE_SEEDS`].
    InvalidPattern {
        /// Requested fragment count.
        seed_count: usize,
        /// Allowed maximum.
        max: usize,
    },
    /// The target entity no longer exists or has no live core body.
    MissingTarget,
    /// The target has no collision shape to bound the fracture pattern.
    MissingCollider,
    /// The target collider is not a box or convex hull, so it has no authored
    /// convex bound to decompose.
    UnsupportedShape,
    /// The target is owned by an assembly and cannot be removed directly.
    AssemblyManaged,
    /// The same target was already fractured earlier in this step.
    AlreadyConsumedThisStep,
    /// A generated cell had no usable convex volume, so the whole request is
    /// refused rather than spawning a partial, mass-losing result.
    DegenerateFragment {
        /// Index of the offending cell in generation order.
        index: usize,
    },
    /// The requested fragment count exceeds the per-body cap.
    FragmentBudgetPerBody {
        /// Requested fragment count.
        seed_count: usize,
        /// Configured cap.
        limit: usize,
    },
    /// Creating these fragments would exceed the per-step cap.
    FragmentBudgetPerStep {
        /// Fragments already created plus this request's.
        requested: usize,
        /// Configured cap.
        limit: usize,
    },
    /// Creating these fragments would exceed the live-body cap.
    BodyBudget {
        /// Live bodies after the fracture.
        current: usize,
        /// Configured cap.
        limit: usize,
    },
    /// Creating these colliders would exceed the shape-registry cap.
    ColliderBudget {
        /// Registered shapes after the fracture.
        current: usize,
        /// Configured cap.
        limit: usize,
    },
    /// The core refused to remove the original body.
    RemovalRefused,
}

/// One spawned fragment as reported by [`FractureReport`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FragmentSpawn {
    /// New ECS entity carrying the fragment.
    pub entity: Entity,
    /// Core body handle of the fragment.
    pub handle: BodyHandle,
    /// Registry collider handle of the fragment hull.
    pub collider: ColliderHandle,
    /// Authored mass (kg).
    pub mass: f32,
    /// Hull volume (m³).
    pub volume: f32,
    /// World-space centre of mass.
    pub centroid: Vec3,
}

/// The measured outcome of one successful fracture.
#[derive(Clone, Debug, PartialEq)]
pub struct FractureReport {
    /// Entity that was replaced.
    pub parent: Entity,
    /// Core handle that was removed.
    pub parent_handle: BodyHandle,
    /// Fragments in deterministic cell order.
    pub fragments: Vec<FragmentSpawn>,
    /// `|sum(fragment mass) - parent mass|` measured after spawning, in kg.
    pub mass_sum_error: f32,
    /// `|sum(fragment momentum) - (parent momentum + impulse)|` measured after
    /// spawning, in kg·m/s.
    pub momentum_error: Vec3,
    /// Seed used for the seed-site scatter.
    pub seed: u64,
}

impl FractureReport {
    /// Number of fragments created.
    #[must_use]
    pub fn fragment_count(&self) -> usize {
        self.fragments.len()
    }
}

/// The result of processing one [`FractureRequest`].
#[derive(Clone, Debug, PartialEq)]
pub enum FractureOutcome {
    /// The body was replaced by fragments.
    Fragmented(FractureReport),
    /// The request was refused and the world was left untouched.
    Refused(FractureRefusal),
}

impl FractureOutcome {
    /// The report when the body fractured.
    #[must_use]
    pub fn report(&self) -> Option<&FractureReport> {
        match self {
            FractureOutcome::Fragmented(report) => Some(report),
            FractureOutcome::Refused(_) => None,
        }
    }

    /// The refusal when the request was rejected.
    #[must_use]
    pub fn refusal(&self) -> Option<FractureRefusal> {
        match self {
            FractureOutcome::Fragmented(_) => None,
            FractureOutcome::Refused(reason) => Some(*reason),
        }
    }
}

/// What happened to one request, recorded in the bounded event ring.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DestructionEventKind {
    /// The body was replaced by this many fragments.
    Fragmented {
        /// Number of fragments created.
        fragments: usize,
    },
    /// The request was refused for this reason.
    Refused {
        /// Typed refusal reason.
        reason: FractureRefusal,
    },
}

/// One entry of the recent-destruction log.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DestructionEvent {
    /// Simulation tick the request was processed on.
    pub tick: u64,
    /// Entity the request named.
    pub target: Entity,
    /// What happened.
    pub kind: DestructionEventKind,
}

/// Per-tick destruction observability.
#[derive(Resource, Default, Debug)]
pub struct DestructionDiagnostics {
    /// Tick of the latest processed batch.
    pub tick: u64,
    /// Fragments created since the resource was initialised.
    pub fragments_created: u64,
    /// Refused requests since the resource was initialised.
    pub requests_refused: u64,
    /// Refusals caused by a budget cap since the resource was initialised.
    pub budget_refusals: u64,
    /// Outcomes of the latest processed tick, in request order.
    outcomes: Vec<FractureOutcome>,
    /// Bounded ring of the most recent events (newest last).
    events: VecDeque<DestructionEvent>,
}

impl DestructionDiagnostics {
    /// Outcomes of the latest processed tick, in request order.
    #[must_use]
    pub fn outcomes(&self) -> &[FractureOutcome] {
        &self.outcomes
    }

    /// The most recent destruction events, oldest first.
    pub fn recent_events(&self) -> impl DoubleEndedIterator<Item = &DestructionEvent> {
        self.events.iter()
    }

    /// Fragments created by the latest processed tick.
    #[must_use]
    pub fn fragments_this_tick(&self) -> usize {
        self.outcomes
            .iter()
            .filter_map(FractureOutcome::report)
            .map(FractureReport::fragment_count)
            .sum()
    }

    fn begin_tick(&mut self, tick: u64) {
        self.tick = tick;
        self.outcomes.clear();
    }

    fn record(&mut self, target: Entity, outcome: &FractureOutcome) {
        let kind = match outcome {
            FractureOutcome::Fragmented(report) => {
                self.fragments_created = self
                    .fragments_created
                    .saturating_add(report.fragment_count() as u64);
                DestructionEventKind::Fragmented {
                    fragments: report.fragment_count(),
                }
            }
            FractureOutcome::Refused(reason) => {
                self.requests_refused = self.requests_refused.saturating_add(1);
                if is_budget_refusal(*reason) {
                    self.budget_refusals = self.budget_refusals.saturating_add(1);
                }
                DestructionEventKind::Refused { reason: *reason }
            }
        };
        if self.events.len() == RECENT_EVENT_CAPACITY {
            self.events.pop_front();
        }
        self.events.push_back(DestructionEvent {
            tick: self.tick,
            target,
            kind,
        });
        self.outcomes.push(outcome.clone());
    }
}

const fn is_budget_refusal(reason: FractureRefusal) -> bool {
    matches!(
        reason,
        FractureRefusal::FragmentBudgetPerBody { .. }
            | FractureRefusal::FragmentBudgetPerStep { .. }
            | FractureRefusal::BodyBudget { .. }
            | FractureRefusal::ColliderBudget { .. }
    )
}

/// Marks a fragment and names the body it came from.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct FracturedFrom {
    /// The entity that was fractured.
    pub parent: Entity,
    /// Tick the fracture happened on.
    pub tick: u64,
}

/// The validated, not-yet-committed plan for one fragment.
struct FragmentPlan {
    centroid_world: Vec3,
    mesh: ConvexMeshData,
    mass: f32,
    velocity: Vec3,
}

/// A validated fracture, ready for the infallible commit phase.
struct FracturePlan {
    seed: u64,
    parent_mass: f32,
    parent_angular: Vec3,
    planned_momentum: Vec3,
    fragments: Vec<FragmentPlan>,
}

/// Processes every queued fracture request for this step.
///
/// Runs in [`crate::SyncStage::Merge`] immediately after
/// [`crate::assembly::process`], so assembly-owned entities and merged proxies
/// have already been resolved and can be refused as
/// [`FractureRefusal::AssemblyManaged`].
pub(crate) fn process(world: &mut World) {
    let Some(mut queue) = world.remove_resource::<FractureRequestQueue>() else {
        return;
    };
    let Some(mut diagnostics) = world.remove_resource::<DestructionDiagnostics>() else {
        world.insert_resource(queue);
        return;
    };
    let Some(budget) = world.remove_resource::<DestructionBudget>() else {
        world.insert_resource(queue);
        world.insert_resource(diagnostics);
        return;
    };
    let tick = match world.get_resource::<PhysicsDiagnostics>() {
        Some(diagnostics) => diagnostics.tick,
        None => 0,
    };
    diagnostics.begin_tick(tick);
    if queue.is_empty() {
        world.insert_resource(queue);
        world.insert_resource(diagnostics);
        world.insert_resource(budget);
        return;
    }
    let Some(mut physics) = world.remove_resource::<PhysicsWorldResource>() else {
        world.insert_resource(queue);
        world.insert_resource(diagnostics);
        world.insert_resource(budget);
        return;
    };
    let Some(mut bindings) = world.remove_resource::<PhysicsBindings>() else {
        world.insert_resource(physics);
        world.insert_resource(queue);
        world.insert_resource(diagnostics);
        world.insert_resource(budget);
        return;
    };

    let requests = queue.take();
    let mut consumed: BTreeSet<Entity> = BTreeSet::new();
    let mut step_fragments = 0usize;
    for request in requests {
        let outcome = handle_request(
            world,
            &mut physics,
            &mut bindings,
            &budget,
            tick,
            request,
            &mut consumed,
            &mut step_fragments,
        );
        diagnostics.record(request.target, &outcome);
    }

    world.insert_resource(physics);
    world.insert_resource(bindings);
    world.insert_resource(queue);
    world.insert_resource(diagnostics);
    world.insert_resource(budget);
}

fn handle_request(
    world: &mut World,
    physics: &mut PhysicsWorld,
    bindings: &mut PhysicsBindings,
    budget: &DestructionBudget,
    tick: u64,
    request: FractureRequest,
    consumed: &mut BTreeSet<Entity>,
    step_fragments: &mut usize,
) -> FractureOutcome {
    let target = request.target;
    if consumed.contains(&target) {
        return refuse(FractureRefusal::AlreadyConsumedThisStep);
    }
    let Some(breakable) = world.get::<Breakable>(target).copied() else {
        return refuse(FractureRefusal::NotBreakable);
    };
    let pattern = request.pattern.unwrap_or(FracturePattern {
        material: breakable.material,
        seed_count: breakable.seed_count,
    });
    if pattern.seed_count == 0 {
        return refuse(FractureRefusal::NoPattern);
    }
    if pattern.seed_count > MAX_FRACTURE_SEEDS {
        return refuse(FractureRefusal::InvalidPattern {
            seed_count: pattern.seed_count,
            max: MAX_FRACTURE_SEEDS,
        });
    }
    if pattern.seed_count > budget.max_fragments_per_body {
        return refuse(FractureRefusal::FragmentBudgetPerBody {
            seed_count: pattern.seed_count,
            limit: budget.max_fragments_per_body,
        });
    }
    let Some(direction) = sanitized_direction(request.impact) else {
        return refuse(FractureRefusal::InvalidImpact);
    };
    if request.impact.impulse < breakable.threshold {
        return refuse(FractureRefusal::BelowThreshold {
            impulse: request.impact.impulse,
            threshold: breakable.threshold,
        });
    }
    if assembly::rigid::contains(world, target) || bindings.assembly_bodies.contains_key(&target) {
        return refuse(FractureRefusal::AssemblyManaged);
    }
    let Some(binding) = bindings.bodies.get(&target) else {
        return refuse(FractureRefusal::MissingTarget);
    };
    let handle = binding.handle;
    if !binding.active || !physics.bodies.contains(handle) {
        return refuse(FractureRefusal::MissingTarget);
    }
    let (min, max) = match convex_bounds(physics, handle) {
        Ok(bounds) => bounds,
        Err(refusal) => return refuse(refusal),
    };
    let Some(position) = physics.bodies.position(handle) else {
        return refuse(FractureRefusal::MissingTarget);
    };
    let orientation = physics
        .bodies
        .orientation(handle)
        .unwrap_or(Quat::IDENTITY);
    let parent_velocity = physics
        .bodies
        .linear_velocity(handle)
        .unwrap_or(Vec3::ZERO);
    let parent_angular = physics
        .bodies
        .angular_velocity(handle)
        .unwrap_or(Vec3::ZERO);
    // A static/kinematic parent carries zero inverse mass, so its authored
    // density fills in the mass the fragments must split.
    let authored_mass = match physics.bodies.mass_properties(handle) {
        Some(properties) => properties.mass(),
        None => 0.0,
    };
    let extents = max - min;
    let min_extent = extents.min_element().max(1.0e-4);
    // Cluster size scales with the body's average extent: a wall gets a cluster
    // that spreads across its face instead of collapsing into a point, while a
    // thin plate still gets an impact-local cluster.
    let mean_extent = (extents.element_sum() / 3.0).max(min_extent);
    let seed = request.seed.unwrap_or_else(|| derive_seed(target, &request.impact));
    let box_volume = (extents.x * extents.y * extents.z).abs();
    let config = FractureConfig {
        seed_count: pattern.seed_count,
        impact_cluster_fraction: pattern.material.impact_cluster_fraction(),
        impact_cluster_radius: pattern.material.impact_cluster_radius_fraction() * mean_extent,
        min_fragment_volume: (box_volume * 1.0e-4).max(FractureConfig::DEFAULT_MIN_FRAGMENT_VOLUME),
        seed_jitter: pattern.material.seed_jitter_fraction() * min_extent,
        rng_seed: seed,
    };
    if config.validate().is_err() {
        return refuse(FractureRefusal::InvalidPattern {
            seed_count: pattern.seed_count,
            max: MAX_FRACTURE_SEEDS,
        });
    }
    let local_impact = orientation.inverse() * (request.impact.point - position);
    let sites = scatter_impact(min, max, local_impact, &config);
    let cells = fracture_aabb(min, max, &sites, &config);
    if cells.is_empty() {
        return refuse(FractureRefusal::DegenerateFragment { index: 0 });
    }
    let total_volume: f32 = cells.iter().map(prism_physics_core::Fragment::volume).sum();
    if !total_volume.is_finite() || total_volume <= 0.0 {
        return refuse(FractureRefusal::DegenerateFragment { index: 0 });
    }
    let fragment_count = cells.len();
    let requested_step = step_fragments.saturating_add(fragment_count);
    if requested_step > budget.max_fragments_per_step {
        return refuse(FractureRefusal::FragmentBudgetPerStep {
            requested: requested_step,
            limit: budget.max_fragments_per_step,
        });
    }
    if physics.bodies.len().saturating_add(fragment_count) > budget.max_bodies {
        return refuse(FractureRefusal::BodyBudget {
            current: physics.bodies.len().saturating_add(fragment_count),
            limit: budget.max_bodies,
        });
    }
    if physics.shapes.len().saturating_add(fragment_count) > budget.max_collider_shapes {
        return refuse(FractureRefusal::ColliderBudget {
            current: physics.shapes.len().saturating_add(fragment_count),
            limit: budget.max_collider_shapes,
        });
    }
    // The core default density is 1 kg/m³; scale it so the fragments carry the
    // parent's mass. A static parent has no dynamic mass, so its authored
    // density supplies one.
    let parent_mass = if authored_mass.is_finite() && authored_mass > 0.0 {
        authored_mass
    } else {
        breakable.density.max(0.0) * total_volume
    };
    if !parent_mass.is_finite() || parent_mass <= 0.0 {
        return refuse(FractureRefusal::DegenerateFragment { index: 0 });
    }
    let density = parent_mass / total_volume;
    let impulse_vec = direction * request.impact.impulse;
    let base_velocity = parent_velocity + impulse_vec / parent_mass;
    let separation = pattern.material.separation_fraction() * request.impact.impulse / parent_mass;
    let mut fragments = Vec::with_capacity(fragment_count);
    for (index, cell) in cells.iter().enumerate() {
        let volume = cell.volume();
        if !volume.is_finite() || volume <= 0.0 {
            return refuse(FractureRefusal::DegenerateFragment { index });
        }
        let centroid_local = cell.centroid();
        if !centroid_local.is_finite() {
            return refuse(FractureRefusal::DegenerateFragment { index });
        }
        let recentered: Vec<Vec3> = cell
            .cell()
            .vertices()
            .iter()
            .map(|v| *v - centroid_local)
            .collect();
        let Some(mesh) = ConvexMeshData::from_points(&recentered) else {
            return refuse(FractureRefusal::DegenerateFragment { index });
        };
        if !mesh.volume().is_finite() || mesh.volume() <= 0.0 {
            return refuse(FractureRefusal::DegenerateFragment { index });
        }
        let mass = parent_mass * (volume / total_volume);
        if !mass.is_finite() || mass <= 0.0 {
            return refuse(FractureRefusal::DegenerateFragment { index });
        }
        let centroid_world = position + orientation * centroid_local;
        let radial = (centroid_world - request.impact.point).normalize_or_zero();
        let radial = if radial == Vec3::ZERO { direction } else { radial };
        fragments.push(FragmentPlan {
            centroid_world,
            mesh,
            mass,
            velocity: base_velocity + radial * separation,
        });
    }
    // Exact linear-momentum correction: the radial separation kick is not
    // momentum free, so remove its mean from every fragment. Relative spread is
    // preserved and the total equals parent momentum + impulse.
    let expected_momentum = parent_velocity * parent_mass + impulse_vec;
    let mut planned_momentum = Vec3::ZERO;
    for fragment in &fragments {
        planned_momentum += fragment.velocity * fragment.mass;
    }
    let correction = (planned_momentum - expected_momentum) / parent_mass;
    for fragment in &mut fragments {
        fragment.velocity -= correction;
    }
    let plan = FracturePlan {
        seed,
        parent_mass,
        parent_angular,
        planned_momentum: expected_momentum,
        fragments,
    };
    let parent_material = world
        .get::<Collider>(target)
        .map_or_else(PhysicsMaterial::default, |c| c.material);
    let fragment_breakable = world.get::<Breakable>(target).copied().map(|mut b| {
        b.seed_count = (b.seed_count / 2).max(1);
        b
    });
    if !sync::detach_core_body(physics, handle) {
        return refuse(FractureRefusal::RemovalRefused);
    }
    consumed.insert(target);
    let key = (handle.index(), handle.generation());
    bindings.bodies.remove(&target);
    bindings.entities.remove(&key);
    bindings.retired.insert(key, target);
    let _removed = world.despawn(target);
    let report = commit(
        world,
        physics,
        bindings,
        target,
        handle,
        orientation,
        tick,
        density,
        parent_material,
        fragment_breakable,
        &plan,
    );
    *step_fragments = step_fragments.saturating_add(report.fragment_count());
    FractureOutcome::Fragmented(report)
}

/// Installs the fragments of an already validated plan.
///
/// Infallible by construction: the mesh arena and shape registry are append-only,
/// so the only failures left (a missing handle) cannot happen after a successful
/// insert.
fn commit(
    world: &mut World,
    physics: &mut PhysicsWorld,
    bindings: &mut PhysicsBindings,
    parent: Entity,
    parent_handle: BodyHandle,
    orientation: Quat,
    tick: u64,
    density: f32,
    parent_material: PhysicsMaterial,
    fragment_breakable: Option<Breakable>,
    plan: &FracturePlan,
) -> FractureReport {
    let mut spawns = Vec::with_capacity(plan.fragments.len());
    for fragment in &plan.fragments {
        let mesh_handle = physics.shapes.insert_convex_mesh(fragment.mesh.clone());
        let (local_aabb_min, local_aabb_max) = fragment.mesh.local_aabb();
        let shape = physics
            .shapes
            .convex_hull_shape(mesh_handle)
            .unwrap_or_else(|| ColliderShape::ConvexHull {
                mesh: mesh_handle,
                local_aabb_min,
                local_aabb_max,
                volume: fragment.mesh.volume(),
                unit_density_inertia: fragment.mesh.unit_density_inertia(),
            });
        let collider = physics.shapes.insert(shape);
        let mass = fragment.mesh.mass_properties(density);
        let desc = BodyDesc {
            kind: BodyKind::Dynamic,
            position: fragment.centroid_world,
            orientation,
            linear_velocity: fragment.velocity,
            angular_velocity: plan.parent_angular,
            mass_properties: mass,
            linear_damping: 0.05,
            angular_damping: 0.1,
            collider: Some(collider),
            material: parent_material,
            is_sensor: false,
            ccd: false,
        };
        let handle = physics.spawn(desc);
        let authored = RigidBody {
            kind: BodyKind::Dynamic,
            mass,
            linear_damping: desc.linear_damping,
            angular_damping: desc.angular_damping,
            ccd: false,
        };
        let pose = native_pose(fragment.centroid_world, orientation);
        let velocity = Velocity {
            linear: fragment.velocity,
            angular: plan.parent_angular,
        };
        let entity = world.spawn((
            pose,
            authored,
            velocity,
            Collider {
                shape: CollisionShape::Registered(collider),
                material: parent_material,
                sensor: false,
            },
            FracturedFrom { parent, tick },
        ));
        if let Some(breakable) = fragment_breakable {
            let _inserted = world.insert(entity, breakable);
        }
        bindings
            .entities
            .insert((handle.index(), handle.generation()), entity);
        bindings.bodies.insert(
            entity,
            BodyBinding {
                handle,
                authored,
                pose,
                velocity: Some(velocity),
                active: true,
            },
        );
        spawns.push(FragmentSpawn {
            entity,
            handle,
            collider,
            mass: fragment.mass,
            volume: fragment.mesh.volume(),
            centroid: fragment.centroid_world,
        });
    }
    let mut mass_sum = 0.0f32;
    let mut momentum = Vec3::ZERO;
    for spawn in &spawns {
        let (mass, velocity) = match physics.bodies.mass_properties(spawn.handle) {
            Some(props) => (
                props.mass(),
                physics
                    .bodies
                    .linear_velocity(spawn.handle)
                    .unwrap_or(Vec3::ZERO),
            ),
            None => (spawn.mass, Vec3::ZERO),
        };
        mass_sum += mass;
        momentum += velocity * mass;
    }
    FractureReport {
        parent,
        parent_handle,
        fragments: spawns,
        mass_sum_error: (mass_sum - plan.parent_mass).abs(),
        momentum_error: momentum - plan.planned_momentum,
        seed: plan.seed,
    }
}

fn refuse(reason: FractureRefusal) -> FractureOutcome {
    FractureOutcome::Refused(reason)
}

fn sanitized_direction(impact: Impact) -> Option<Vec3> {
    if !impact.point.is_finite() || !impact.direction.is_finite() || !impact.impulse.is_finite() {
        return None;
    }
    if impact.impulse < 0.0 {
        return None;
    }
    let length = impact.direction.length();
    if !length.is_finite() || length <= 1.0e-6 {
        return None;
    }
    let unit = impact.direction / length;
    if unit.is_finite() { Some(unit) } else { None }
}

/// Local-space convex bounds of the body's collider, used to bound the pattern.
fn convex_bounds(
    physics: &PhysicsWorld,
    handle: BodyHandle,
) -> Result<(Vec3, Vec3), FractureRefusal> {
    let collider = physics
        .bodies
        .collider(handle)
        .ok_or(FractureRefusal::MissingCollider)?;
    let shape = physics
        .shapes
        .get(collider)
        .ok_or(FractureRefusal::MissingCollider)?;
    let (min, max) = match shape {
        ColliderShape::Cuboid { half_extents } => {
            if !half_extents.is_finite() || half_extents.min_element() <= 0.0 {
                return Err(FractureRefusal::UnsupportedShape);
            }
            (-*half_extents, *half_extents)
        }
        ColliderShape::ConvexHull {
            local_aabb_min,
            local_aabb_max,
            ..
        } => (*local_aabb_min, *local_aabb_max),
        _ => return Err(FractureRefusal::UnsupportedShape),
    };
    if !min.is_finite() || !max.is_finite() || (max - min).min_element() <= 0.0 {
        return Err(FractureRefusal::UnsupportedShape);
    }
    Ok((min, max))
}

/// Converts a core (glam) pose into the ECS transform space.
fn native_pose(position: Vec3, rotation: Quat) -> Transform {
    Transform {
        translation: prism_math::Vec3::new(position.x, position.y, position.z),
        rotation: prism_math::Quat::from_xyzw(rotation.x, rotation.y, rotation.z, rotation.w),
        scale: prism_math::Vec3::ONE,
    }
}

/// `FNV-1a` over the target handle and the impact bits.
///
/// Everything fed in is bit-exact f32 data, so the seed (and therefore the whole
/// pattern) is reproducible from the request alone.
fn derive_seed(target: Entity, impact: &Impact) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET;
    let mut mix = |bits: u32| {
        hash ^= u64::from(bits);
        hash = hash.wrapping_mul(PRIME);
    };
    let bits = target.to_bits();
    mix(bits as u32);
    mix((bits >> 32) as u32);
    for value in [impact.point, impact.direction] {
        for axis in [value.x, value.y, value.z] {
            mix(axis.to_bits());
        }
    }
    mix(impact.impulse.to_bits());
    if hash == 0 { OFFSET } else { hash }
}
