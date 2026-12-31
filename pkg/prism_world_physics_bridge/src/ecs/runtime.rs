//! The physics tick as a reusable ECS resource: mirror world, contact cache,
//! tick buffers, and the write-back table.
//!
//! The runtime owns everything the tick touches, so the tick itself is one
//! function with an explicit sequence and a single place where it can fail:
//! `extract → budget → mirror sync → begin_tick → generate(pairs, terrain) →
//!  budget → solve → budget → build write-back table → end_tick`.
//!
//! Nothing in that sequence writes to a component. The write-back table is
//! built from the post-solve mirror and applied later by
//! [`sdf_physics_writeback_system`](super::sdf_physics_writeback_system), which
//! is the only component writer and cannot fail: a value it needs but cannot
//! read is skipped and counted, never reported as an error.

use glam::{Quat, Vec3};
use prism_ecs::entity::Entity;
use prism_ecs::query::QueryState;
use prism_ecs::resource::Resource;
use prism_ecs::world::{World, WorldId};
use prism_physics_core::{BodyDesc, BodyHandle, MassProperties, PhysicsWorld, WorldConfig};

use crate::sdf::{
    worst_case_support_evaluations, SdfContactCache, SdfContactCacheError, SdfContactCacheLimits,
    SdfContactMaterial, SdfContactSolverConfig, SdfJoint as SdfJointSpec, SdfJointError,
    SdfJointKey, SdfPairBatchLimits, SdfPairCacheError, SdfPairContactBatch, SdfPairContactError,
    SdfPairDescriptor, SdfPairShape, SdfSleepConfig, SdfTerrainBatchLimits, SdfTerrainBody,
    SdfTerrainCacheError, SdfTerrainContactBatch, SdfTerrainContactError, SdfTerrainTriangles,
};

use super::component::{SdfBodyState, SdfColliderShape, SdfJoint};
use super::extract::{
    signature_of, SdfBodySignature, SdfExtractError, SdfExtractPass, SdfExtractedBody,
};
use super::systems::{SdfBarrierError, SdfSubStepId, SdfSubStepTicket};

/// One of the five fail-closed budgets.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfPhysicsBudgetKind {
    /// Sub-steps one frame may plan.
    SubSteps,
    /// Bodies admitted by one tick.
    Bodies,
    /// Resident contacts admitted by one tick.
    Contacts,
    /// Narrow-phase queries admitted by one tick.
    Queries,
    /// Solver and narrow-phase work units admitted by one tick.
    Work,
}

impl SdfPhysicsBudgetKind {
    /// Stable lower-case name, used in diagnostics.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::SubSteps => "substeps",
            Self::Bodies => "bodies",
            Self::Contacts => "contacts",
            Self::Queries => "queries",
            Self::Work => "work",
        }
    }
}

/// The five hard ceilings of one frame.
///
/// Each ceiling is checked against a *measured* count and rejected before any
/// component is written, so an over-budget tick is fully observable and leaves
/// the ECS world untouched. The defaults are generous but finite on purpose: a
/// scene that cannot fit them is a bug in the scene, not a reason to stall.
///
/// [`Self::max_substeps_per_frame`] is checked once per frame against the frame
/// the barrier published; the other four are checked per sub-step, against the
/// counts of that single sub-step, so a frame of N steps is never mistaken for
/// one step of N times the work.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfPhysicsBudget {
    /// Maximum sub-steps one frame may plan.
    pub max_substeps_per_frame: u32,
    /// Maximum bodies extracted in one tick.
    pub max_bodies: u64,
    /// Maximum resident contacts admitted by one tick.
    pub max_contacts: u64,
    /// Maximum narrow-phase queries admitted by one tick.
    pub max_queries: u64,
    /// Maximum work units admitted by one tick.
    pub max_work: u64,
}

impl SdfPhysicsBudget {
    /// Creates explicit ceilings.
    #[must_use]
    pub const fn new(
        max_bodies: u64,
        max_contacts: u64,
        max_queries: u64,
        max_work: u64,
        max_substeps_per_frame: u32,
    ) -> Self {
        Self {
            max_substeps_per_frame,
            max_bodies,
            max_contacts,
            max_queries,
            max_work,
        }
    }

    /// Ceilings that accept any scene the contact cache itself can hold.
    #[must_use]
    pub const fn unlimited() -> Self {
        Self {
            max_substeps_per_frame: u32::MAX,
            max_bodies: u64::MAX,
            max_contacts: u64::MAX,
            max_queries: u64::MAX,
            max_work: u64::MAX,
        }
    }
}

impl Default for SdfPhysicsBudget {
    fn default() -> Self {
        Self::new(4_096, 65_536, 1 << 20, 1 << 24, 8)
    }
}

/// Configuration of one physics tick.
///
/// The `dt` is the fixed step the tick integrates with, so the caller must
/// author the schedule on the same fixed timestep; running the tick at a
/// variable rate would make the result depend on wall-clock timing, which the
/// determinism guarantees exclude.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfPhysicsConfig {
    /// Fixed timestep, in seconds.
    pub dt: f32,
    /// Gravity acceleration applied to every awake movable body, in metres per second squared.
    pub gravity: [f32; 3],
    /// Resident contact capacity of the persistent cache.
    pub limits: SdfContactCacheLimits,
    /// Sequential-impulse solver settings.
    pub solver: SdfContactSolverConfig,
    /// Default contact material.
    pub material: SdfContactMaterial,
    /// Deactivation thresholds; [`SdfSleepConfig::enabled`] is the default.
    pub sleep: SdfSleepConfig,
    /// The five fail-closed ceilings.
    pub budget: SdfPhysicsBudget,
}

impl SdfPhysicsConfig {
    /// [`Self::dt`] as whole nanoseconds, for sub-step tickets.
    ///
    /// The physics work itself integrates [`Self::dt`] and not this value: the
    /// nanosecond figure names the step interval on the ticket and in the
    /// report, so a host whose scheduler derived `dt` from a step interval can
    /// check that the two agree. Deriving both from one field is what keeps
    /// "N steps in one frame" bit-identical to "N frames of one step".
    #[must_use]
    pub fn dt_nanos(&self) -> u64 {
        let nanos = f64::from(self.dt) * 1.0e9;
        if nanos.is_finite() && nanos >= 0.0 {
            nanos.round() as u64
        } else {
            0
        }
    }
}

impl Default for SdfPhysicsConfig {
    fn default() -> Self {
        Self {
            dt: 1.0 / 60.0,
            gravity: [0.0, -9.81, 0.0],
            limits: SdfContactCacheLimits::new(65_536, 8_192, 4, 64),
            solver: SdfContactSolverConfig::default(),
            material: SdfContactMaterial::default(),
            sleep: SdfSleepConfig::enabled(),
            budget: SdfPhysicsBudget::default(),
        }
    }
}

/// Why the configuration was rejected at construction time.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfPhysicsError {
    /// A configuration value is outside its valid domain.
    InvalidConfig {
        /// Offending field.
        field: &'static str,
    },
    /// The persistent contact cache rejected its own limits or solver settings.
    Cache(SdfContactCacheError),
}

impl core::fmt::Display for SdfPhysicsError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidConfig { field } => write!(formatter, "invalid physics config: {field}"),
            Self::Cache(error) => write!(formatter, "contact cache rejected the config: {error:?}"),
        }
    }
}

impl std::error::Error for SdfPhysicsError {}

/// Why one physics tick stopped.
///
/// Every variant is a *report*, not a panic: the tick returns, the report
/// resource carries the reason, and the ECS world keeps its previous component
/// values.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfPhysicsFailure {
    /// No [`SdfPhysicsRuntime`] resource exists, so there is nothing to step.
    NotInitialized,
    /// No [`SdfPhysicsCommitBarrier`](super::SdfPhysicsCommitBarrier) resource
    /// exists, so the tick cannot prove it runs after the commit.
    MissingCommitBarrier,
    /// The barrier shows the commit for this frame has not happened yet, which
    /// means the system ran before the commit it must observe.
    OrderingViolation {
        /// Frame the tick tried to run.
        frame: u64,
        /// Frame the barrier reports as committed.
        committed: Option<u64>,
    },
    /// Extraction rejected a body.
    Extract(SdfExtractError),
    /// A ceiling was exceeded; nothing was written.
    BudgetExceeded {
        /// Which ceiling.
        kind: SdfPhysicsBudgetKind,
        /// Measured value.
        required: u64,
        /// Configured ceiling.
        limit: u64,
    },
    /// The contact cache rejected a lifecycle call.
    Cache(SdfContactCacheError),
    /// The body-pair channel rejected its batch or generation.
    Pair(SdfPairCacheError),
    /// A pair descriptor was rejected while building the batch.
    PairBatch(SdfPairContactError),
    /// The terrain channel rejected its batch or generation.
    Terrain(SdfTerrainCacheError),
    /// The terrain triangle view or batch was rejected.
    TerrainBatch(SdfTerrainContactError),
    /// The terrain resource names a body that was not extracted this tick.
    TerrainBodyMissing {
        /// The missing entity.
        entity: Entity,
    },
    /// A joint names an entity that was not extracted this tick.
    ///
    /// Rejected rather than skipped: dropping a constraint silently would let the
    /// two bodies separate with no diagnostic.
    JointBodyMissing {
        /// The missing entity.
        entity: Entity,
    },
    /// The joint channel rejected a joint or its budget.
    Joint(SdfJointError),
    /// The sub-step ledger refused a commit or a step.
    ///
    /// This is the failure a frame reports when its own step accounting is
    /// wrong — a duplicate step, a skipped id, a frame that planned more steps
    /// than it ran — as opposed to a physics-domain error.
    Barrier(SdfBarrierError),
}

impl core::fmt::Display for SdfPhysicsFailure {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            Self::NotInitialized => formatter.write_str("no physics runtime resource"),
            Self::MissingCommitBarrier => formatter.write_str("no commit barrier resource"),
            Self::OrderingViolation { frame, committed } => write!(
                formatter,
                "physics ran before the commit of frame {frame} (committed {committed:?})"
            ),
            Self::Extract(error) => write!(formatter, "extraction rejected a body: {error}"),
            Self::BudgetExceeded {
                kind,
                required,
                limit,
            } => write!(
                formatter,
                "{} budget exceeded: {required} > {limit}",
                kind.name()
            ),
            Self::Cache(error) => write!(formatter, "contact cache error: {error:?}"),
            Self::Pair(error) => write!(formatter, "pair channel error: {error:?}"),
            Self::PairBatch(error) => write!(formatter, "pair batch error: {error:?}"),
            Self::Terrain(error) => write!(formatter, "terrain channel error: {error:?}"),
            Self::TerrainBatch(error) => write!(formatter, "terrain batch error: {error:?}"),
            Self::TerrainBodyMissing { entity } => {
                write!(formatter, "terrain body {entity:?} is not a physics body")
            }
            Self::JointBodyMissing { entity } => {
                write!(formatter, "joint body {entity:?} is not a physics body")
            }
            Self::Joint(error) => write!(formatter, "joint channel error: {error}"),
            Self::Barrier(error) => write!(formatter, "sub-step ledger error: {error}"),
        }
    }
}

impl std::error::Error for SdfPhysicsFailure {}

/// The observable outcome of one physics tick.
///
/// Installed as a resource by [`sdf_physics_step_system`](super::sdf_physics_step_system)
/// and updated by [`sdf_physics_writeback_system`](super::sdf_physics_writeback_system)
/// with the applied/skipped counts. An upper layer therefore reads one
/// resource to decide whether the tick ran, what it cost, and whether it failed.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SdfPhysicsTickReport {
    /// Whether the contact pipeline ran. `false` means the scene held no
    /// physics bodies, in which case no work was done at all.
    pub ran: bool,
    /// Frame the tick ran for.
    pub frame: u64,
    /// Sub-steps the frame planned, as published by the commit barrier.
    pub steps_planned: u32,
    /// Sub-steps of the frame that ran to completion.
    pub steps_executed: u32,
    /// Sub-steps of the frame that were abandoned unexecuted.
    pub steps_abandoned: u32,
    /// Zero-based position of the last completed sub-step.
    pub substep: u32,
    /// Ledger id of the first sub-step completed in this frame (`0` = none).
    pub first_step_id: u64,
    /// Ledger id of the last sub-step completed in this frame (`0` = none).
    pub last_step_id: u64,
    /// Bodies extracted.
    pub bodies: usize,
    /// Body pairs sent to the narrow phase.
    pub pairs: usize,
    /// Resident contacts after generation.
    pub contacts: usize,
    /// Joints registered with the joint channel on the last sub-step.
    pub joints: usize,
    /// Narrow-phase queries spent in this frame, summed over its sub-steps.
    pub queries: u64,
    /// Support-function evaluations the pair probe spent.
    pub support_evaluations: u64,
    /// Work units spent in this frame, summed over its sub-steps.
    pub work: u64,
    /// Bodies asleep after this tick.
    pub sleeping: usize,
    /// Bodies that entered sleep during this tick.
    pub fell_asleep: usize,
    /// Bodies woken during this tick.
    pub woke: usize,
    /// Longest quiet-tick counter reached by an awake body.
    pub quiet_ticks_max: u32,
    /// Bodies whose components were written back.
    pub applied: usize,
    /// Bodies skipped by the write-back because their components vanished.
    pub skipped: usize,
    /// Mirror rebuilds performed so far, including this tick.
    pub rebuilds: u64,
    /// The failure that stopped the tick, if any.
    pub failure: Option<SdfPhysicsFailure>,
}

impl SdfPhysicsTickReport {
    /// Returns `true` when the tick completed without a failure.
    #[must_use]
    pub const fn is_ok(&self) -> bool {
        self.failure.is_none()
    }

    /// Returns `true` when every planned sub-step ran and none was abandoned.
    #[must_use]
    pub const fn covers_all_steps(&self) -> bool {
        self.steps_executed == self.steps_planned && self.steps_abandoned == 0
    }
}

impl Resource for SdfPhysicsTickReport {}

/// Terrain triangle set the tick queries against.
///
/// `body` must be an entity that also carries the three physics components; it
/// becomes the static body the terrain contacts are reported against, so the
/// terrain surface itself is a body of the mirror world rather than a special
/// case.
#[derive(Clone, Debug, PartialEq)]
pub struct SdfPhysicsTerrain {
    /// Entity that owns the terrain surface.
    pub body: Entity,
    /// Vertex positions, in metres.
    pub positions: Vec<[f32; 3]>,
    /// Per-vertex normals, in metres; empty means "derive geometric normals".
    pub normals: Vec<[f32; 3]>,
    /// Triangle indices, three per triangle.
    pub indices: Vec<[u32; 3]>,
}

impl SdfPhysicsTerrain {
    /// Builds a terrain set.
    #[must_use]
    pub fn new(
        body: Entity,
        positions: Vec<[f32; 3]>,
        normals: Vec<[f32; 3]>,
        indices: Vec<[u32; 3]>,
    ) -> Self {
        Self {
            body,
            positions,
            normals,
            indices,
        }
    }

    /// Number of triangles in the set.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len()
    }
}

impl Resource for SdfPhysicsTerrain {}

/// One row of the write-back table.
///
/// The row is fully resolved before the write-back system runs: it holds
/// plain arrays, so applying it cannot fail and needs no borrow of the mirror
/// world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfBodyWriteback {
    /// Entity to write.
    pub entity: Entity,
    /// Solved position.
    pub position: [f32; 3],
    /// Solved orientation.
    pub orientation: [f32; 4],
    /// Solved linear velocity.
    pub linear_velocity: [f32; 3],
    /// Solved angular velocity.
    pub angular_velocity: [f32; 3],
    /// Whether the body is asleep after the solve.
    pub sleeping: bool,
}

/// Capacities of every buffer the runtime owns.
///
/// This is the observable form of the "an empty tick allocates nothing" claim:
/// all runtime scratch lives in these vectors, so comparing the tuple before
/// and after a tick shows whether the tick grew any of them.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SdfPhysicsCapacities {
    /// Capacity of the extracted-body buffer.
    pub bodies: usize,
    /// Capacity of the mirror body-handle buffer.
    pub handles: usize,
    /// Capacity of the pair-descriptor buffer.
    pub pairs: usize,
    /// Capacity of the terrain-body buffer.
    pub terrain_bodies: usize,
    /// Capacity of the write-back table.
    pub writeback: usize,
    /// Capacity of the body-signature buffer.
    pub signature: usize,
    /// Capacity of the joint-descriptor buffer.
    pub joints: usize,
}

/// The ECS-side physics runtime.
///
/// Stored as a resource between ticks and taken out for the duration of the
/// tick, so the systems can hand it `&mut World` without aliasing.
pub struct SdfPhysicsRuntime {
    config: SdfPhysicsConfig,
    world: PhysicsWorld,
    cache: SdfContactCache,
    bodies: Vec<SdfExtractedBody>,
    signature: Vec<(Entity, SdfBodySignature)>,
    handles: Vec<BodyHandle>,
    pairs: Vec<SdfPairDescriptor>,
    terrain_bodies: Vec<SdfTerrainBody>,
    /// Joint descriptors handed to the joint channel, in canonical key order.
    joints: Vec<SdfJointSpec>,
    /// Authoring joints collected from the world, before handle mapping.
    joint_rows: Vec<(Entity, SdfJoint)>,
    /// `(entity, rank handle)` pairs of the current extraction, sorted by entity.
    joint_lookup: Vec<(Entity, BodyHandle)>,
    joint_query: Option<QueryState<(Entity, &'static SdfJoint)>>,
    joint_world: Option<WorldId>,
    writeback: Vec<SdfBodyWriteback>,
    extract: SdfExtractPass,
    report: SdfPhysicsTickReport,
    rebuilds: u64,
    /// Work units of the sub-step in flight, so the work ceiling stays a
    /// per-sub-step ceiling while the report accumulates the frame total.
    step_work: u64,
    /// Whether the driver applied the write-back table of this frame inline.
    inline_writeback: bool,
    /// Id the next accepted sub-step must carry.
    next_step_id: u64,
}

impl Resource for SdfPhysicsRuntime {}

impl SdfPhysicsRuntime {
    /// Builds an empty runtime.
    ///
    /// # Errors
    ///
    /// Rejects a non-finite or non-positive timestep, a non-finite gravity, and
    /// any limit or solver setting the contact cache refuses.
    pub fn new(config: SdfPhysicsConfig) -> Result<Self, SdfPhysicsError> {
        if !config.dt.is_finite() || config.dt <= 0.0 {
            return Err(SdfPhysicsError::InvalidConfig { field: "dt" });
        }
        if config.gravity.iter().any(|value| !value.is_finite()) {
            return Err(SdfPhysicsError::InvalidConfig { field: "gravity" });
        }
        if config.budget.max_substeps_per_frame == 0 {
            return Err(SdfPhysicsError::InvalidConfig {
                field: "budget.max_substeps_per_frame",
            });
        }
        let mut cache = SdfContactCache::new(config.limits, config.solver, config.material)
            .map_err(SdfPhysicsError::Cache)?;
        cache
            .set_sleep_config(config.sleep)
            .map_err(SdfPhysicsError::Cache)?;
        Ok(Self {
            world: PhysicsWorld::new(WorldConfig::with_gravity(Vec3::from_array(config.gravity))),
            config,
            cache,
            bodies: Vec::new(),
            signature: Vec::new(),
            handles: Vec::new(),
            pairs: Vec::new(),
            terrain_bodies: Vec::new(),
            joints: Vec::new(),
            joint_rows: Vec::new(),
            joint_lookup: Vec::new(),
            joint_query: None,
            joint_world: None,
            writeback: Vec::new(),
            extract: SdfExtractPass::new(),
            report: SdfPhysicsTickReport::default(),
            rebuilds: 0,
            step_work: 0,
            inline_writeback: false,
            next_step_id: 1,
        })
    }

    /// The active configuration.
    #[must_use]
    pub const fn config(&self) -> &SdfPhysicsConfig {
        &self.config
    }

    /// The report of the most recent tick.
    #[must_use]
    pub const fn report(&self) -> &SdfPhysicsTickReport {
        &self.report
    }

    /// The write-back table produced by the most recent successful tick.
    ///
    /// Empty when the tick failed, which is what makes the write-back
    /// all-or-nothing.
    #[must_use]
    pub fn writeback(&self) -> &[SdfBodyWriteback] {
        &self.writeback
    }

    /// The mirror world the solver operated on.
    #[must_use]
    pub const fn world(&self) -> &PhysicsWorld {
        &self.world
    }

    /// Number of mirror rebuilds performed so far.
    #[must_use]
    pub const fn rebuilds(&self) -> u64 {
        self.rebuilds
    }

    /// Number of bodies the runtime tracks.
    #[must_use]
    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    /// Capacities of the runtime's own buffers.
    ///
    /// See [`SdfPhysicsCapacities`] for why this exists.
    #[must_use]
    pub fn capacities(&self) -> SdfPhysicsCapacities {
        SdfPhysicsCapacities {
            bodies: self.bodies.capacity(),
            handles: self.handles.capacity(),
            pairs: self.pairs.capacity(),
            terrain_bodies: self.terrain_bodies.capacity(),
            writeback: self.writeback.capacity(),
            signature: self.signature.capacity(),
            joints: self.joints.capacity(),
        }
    }

    /// Starts a frame: clears the report and the write-back table.
    ///
    /// `frame` and `steps_planned` come from the commit barrier, so the report
    /// of a frame that fails before its first sub-step still names the frame it
    /// was asked to run.
    pub(crate) fn begin_frame(&mut self, frame: u64, steps_planned: u32) {
        self.report = SdfPhysicsTickReport {
            frame,
            steps_planned,
            ..SdfPhysicsTickReport::default()
        };
        self.writeback.clear();
        self.step_work = 0;
        self.inline_writeback = false;
    }

    /// Runs one complete physics sub-step against `world`.
    ///
    /// The sub-step is the historical whole tick: extraction, budgets, mirror
    /// sync, contact generation, solve, and the write-back table. Returns
    /// `false` when it failed; the failure is already in the report and the
    /// write-back table is empty, so the caller applies nothing.
    ///
    /// The ticket's id is checked against the runtime's own ledger before any
    /// work happens, so a duplicated or skipped id is rejected even if the
    /// barrier that produced it is bypassed.
    pub(crate) fn step_substep(
        &mut self,
        world: &mut World,
        ticket: SdfSubStepTicket,
        terrain: Option<&SdfPhysicsTerrain>,
    ) -> bool {
        if ticket.step_id.get() != self.next_step_id {
            let failure = SdfPhysicsFailure::Barrier(SdfBarrierError::StepOutOfOrder {
                expected: SdfSubStepId::new(self.next_step_id),
                got: ticket.step_id,
            });
            self.fail(failure);
            return false;
        }
        self.next_step_id = self.next_step_id.saturating_add(1);
        self.step_work = 0;

        if let Err(error) = self.extract.run(world, &mut self.bodies) {
            self.fail(SdfPhysicsFailure::Extract(error));
            return false;
        }
        let bodies = self.bodies.len();
        if bodies == 0 {
            // Zero-cost early exit: no mirror sync, no cache tick, no
            // allocation, and `ran == false` distinguishes it from a tick that
            // ran with an empty contact set.
            self.complete_substep(ticket);
            return true;
        }
        self.report.bodies = bodies;
        if let Err(failure) = self.check_budget(SdfPhysicsBudgetKind::Bodies, bodies as u64) {
            self.fail(failure);
            return false;
        }
        if let Err(error) = self.rebuild_if_needed() {
            self.fail(error);
            return false;
        }
        self.sync_mirror();

        match self.collect_joints(world) {
            Ok(joints) => self.report.joints = joints,
            Err(failure) => {
                self.fail(failure);
                return false;
            }
        }

        if let Err(failure) = self.generate(terrain) {
            self.fail(failure);
            return false;
        }
        if let Err(failure) = self.solve() {
            self.abort_tick();
            self.fail(failure);
            return false;
        }
        self.build_writeback();
        if let Err(error) = self.cache.end_tick() {
            self.writeback.clear();
            self.fail(SdfPhysicsFailure::Cache(error));
            return false;
        }
        self.report.ran = true;
        self.report.rebuilds = self.rebuilds;
        self.report.applied = 0;
        self.report.skipped = 0;
        self.complete_substep(ticket);
        true
    }

    /// Records one completed sub-step in the frame report.
    fn complete_substep(&mut self, ticket: SdfSubStepTicket) {
        if self.report.first_step_id == 0 {
            self.report.first_step_id = ticket.step_id.get();
        }
        self.report.last_step_id = ticket.step_id.get();
        self.report.substep = ticket.substep;
        self.report.steps_executed = self.report.steps_executed.saturating_add(1);
    }

    /// Records the component writes the driver applied for the last sub-step.
    pub(crate) fn record_writeback(&mut self, applied: usize, skipped: usize) {
        self.report.applied = applied;
        self.report.skipped = skipped;
        self.inline_writeback = true;
    }

    /// Whether the driver already applied this frame's write-back table.
    #[must_use]
    pub(crate) const fn writeback_applied(&self) -> bool {
        self.inline_writeback
    }

    /// Records how many planned sub-steps the frame abandoned.
    pub(crate) fn record_abandoned(&mut self, steps: u32) {
        self.report.steps_abandoned = steps;
    }

    /// Records a failure and stops the tick.
    pub(crate) fn fail(&mut self, failure: SdfPhysicsFailure) {
        self.report.failure = Some(failure);
        self.report.ran = false;
        self.writeback.clear();
    }

    /// Rejects a measured count above its ceiling.
    pub(crate) fn check_budget(
        &self,
        kind: SdfPhysicsBudgetKind,
        required: u64,
    ) -> Result<(), SdfPhysicsFailure> {
        let limit = match kind {
            SdfPhysicsBudgetKind::SubSteps => u64::from(self.config.budget.max_substeps_per_frame),
            SdfPhysicsBudgetKind::Bodies => self.config.budget.max_bodies,
            SdfPhysicsBudgetKind::Contacts => self.config.budget.max_contacts,
            SdfPhysicsBudgetKind::Queries => self.config.budget.max_queries,
            SdfPhysicsBudgetKind::Work => self.config.budget.max_work,
        };
        if required > limit {
            return Err(SdfPhysicsFailure::BudgetExceeded {
                kind,
                required,
                limit,
            });
        }
        Ok(())
    }

    /// Rebuilds the mirror world when the extracted body set changed.
    ///
    /// The mirror is only rebuilt on a scene change, so a steady scene keeps
    /// its warm-start impulses and its sleep timers across ticks. A rebuild
    /// resets both, which is the honest outcome: body handles are rank-based,
    /// so a changed body set invalidates every cached contact key anyway.
    fn rebuild_if_needed(&mut self) -> Result<(), SdfPhysicsFailure> {
        let unchanged =
            self.signature.len() == self.bodies.len()
                && self.signature.iter().zip(self.bodies.iter()).all(
                    |((entity, signature), body)| {
                        *entity == body.entity && *signature == signature_of(body)
                    },
                );
        if unchanged {
            return Ok(());
        }
        let mut cache =
            SdfContactCache::new(self.config.limits, self.config.solver, self.config.material)
                .map_err(SdfPhysicsFailure::Cache)?;
        cache
            .set_sleep_config(self.config.sleep)
            .map_err(SdfPhysicsFailure::Cache)?;
        let mut mirror = PhysicsWorld::new(WorldConfig::with_gravity(Vec3::from_array(
            self.config.gravity,
        )));
        self.handles.clear();
        self.handles.reserve(self.bodies.len());
        for body in &self.bodies {
            let position = Vec3::from_array(body.state.position);
            let mut description = if body.rigid.is_immovable() {
                BodyDesc::static_at(position)
            } else {
                BodyDesc::dynamic_at(position).with_mass_properties(MassProperties {
                    inv_mass: body.rigid.inv_mass,
                    inv_inertia: Vec3::from_array(body.rigid.inv_inertia),
                })
            };
            description.orientation = Quat::from_xyzw(
                body.state.orientation[0],
                body.state.orientation[1],
                body.state.orientation[2],
                body.state.orientation[3],
            );
            description.linear_velocity = Vec3::from_array(body.state.linear_velocity);
            description.angular_velocity = Vec3::from_array(body.state.angular_velocity);
            description.linear_damping = body.rigid.linear_damping;
            description.angular_damping = body.rigid.angular_damping;
            self.handles.push(mirror.spawn(description));
        }
        self.signature.clear();
        self.signature.extend(
            self.bodies
                .iter()
                .map(|body| (body.entity, signature_of(body))),
        );
        self.world = mirror;
        self.cache = cache;
        self.rebuilds = self.rebuilds.saturating_add(1);
        Ok(())
    }

    /// Integrates one fixed step of gravity and copies the result into the mirror.
    ///
    /// Sleeping bodies and immovable bodies are not integrated: freezing a
    /// sleeping body is what keeps it from sinking while the solver skips it.
    /// Their authored pose and velocity are still copied, so a host that wakes
    /// one by setting a velocity, or by teleporting it, is observed by the
    /// wake pass of the very same tick.
    fn sync_mirror(&mut self) {
        let gravity = Vec3::from_array(self.config.gravity);
        let dt = self.config.dt;
        for (index, body) in self.bodies.iter().enumerate() {
            let Some(handle) = self.handles.get(index).copied() else {
                continue;
            };
            let state: SdfBodyState = body.state;
            self.world.bodies.set_orientation(
                handle,
                Quat::from_xyzw(
                    state.orientation[0],
                    state.orientation[1],
                    state.orientation[2],
                    state.orientation[3],
                ),
            );
            self.world
                .bodies
                .set_angular_velocity(handle, Vec3::from_array(state.angular_velocity));
            let authored_position = Vec3::from_array(state.position);
            let authored_velocity = Vec3::from_array(state.linear_velocity);
            if body.rigid.is_immovable() || self.cache.is_sleeping(handle) {
                self.world.bodies.set_position(handle, authored_position);
                self.world
                    .bodies
                    .set_linear_velocity(handle, authored_velocity);
            } else {
                let velocity = authored_velocity + gravity * dt;
                self.world.bodies.set_linear_velocity(handle, velocity);
                self.world
                    .bodies
                    .set_position(handle, authored_position + velocity * dt);
            }
        }
    }

    /// Builds the pair descriptors and runs both narrow-phase channels.
    fn generate(&mut self, terrain: Option<&SdfPhysicsTerrain>) -> Result<(), SdfPhysicsFailure> {
        if let Err(error) = self.cache.begin_tick() {
            return Err(SdfPhysicsFailure::Cache(error));
        }
        match self.generate_channels(terrain) {
            Ok(()) => Ok(()),
            Err(failure) => {
                self.abort_tick();
                Err(failure)
            }
        }
    }

    /// Runs pair generation, terrain generation, and the pre-solve ceilings.
    fn generate_channels(
        &mut self,
        terrain: Option<&SdfPhysicsTerrain>,
    ) -> Result<(), SdfPhysicsFailure> {
        let terrain_rank = match terrain {
            Some(set) => match self.bodies.iter().position(|body| body.entity == set.body) {
                Some(rank) => Some(rank),
                None => return Err(SdfPhysicsFailure::TerrainBodyMissing { entity: set.body }),
            },
            None => None,
        };
        self.build_pairs(terrain_rank)?;
        let mut queries = 0u64;
        let mut work = 0u64;
        if !self.pairs.is_empty() {
            let support = self.pairs.iter().fold(0usize, |total, pair| {
                total.saturating_add(worst_case_support_evaluations(pair.shape_a, pair.shape_b))
            });
            let limits = SdfPairBatchLimits::new(
                self.pairs.len(),
                4,
                self.config.limits.max_contacts,
                support,
                usize::MAX,
            );
            let mut batch = SdfPairContactBatch::new(&self.pairs, None, limits)
                .map_err(SdfPhysicsFailure::PairBatch)?;
            let report = self
                .cache
                .generate_pairs(&mut batch, &self.world)
                .map_err(SdfPhysicsFailure::Pair)?;
            self.report.pairs = report.pairs;
            self.report.support_evaluations = self
                .report
                .support_evaluations
                .saturating_add(report.support_evaluations as u64);
            queries = queries.saturating_add(report.pairs as u64);
        }
        if let (Some(set), Some(rank)) = (terrain, terrain_rank) {
            let Some(body_a) = self.handles.get(rank).copied() else {
                return Err(SdfPhysicsFailure::TerrainBodyMissing { entity: set.body });
            };
            self.terrain_bodies.clear();
            for (index, body) in self.bodies.iter().enumerate() {
                if index == rank {
                    continue;
                }
                let Some(handle) = self.handles.get(index).copied() else {
                    continue;
                };
                self.terrain_bodies
                    .push(SdfTerrainBody::new(handle, pair_shape(body.shape)));
            }
            if !self.terrain_bodies.is_empty() && !set.indices.is_empty() {
                let triangles =
                    SdfTerrainTriangles::new(&set.positions, &set.normals, &set.indices)
                        .map_err(SdfPhysicsFailure::TerrainBatch)?;
                let limits = SdfTerrainBatchLimits::new(
                    self.terrain_bodies.len(),
                    set.indices.len(),
                    4,
                    self.config.limits.max_contacts,
                    usize::MAX,
                    set.positions.len(),
                    usize::MAX,
                );
                let mut batch = SdfTerrainContactBatch::new(
                    body_a,
                    triangles,
                    &[],
                    self.terrain_bodies.clone(),
                    limits,
                )
                .map_err(SdfPhysicsFailure::TerrainBatch)?;
                let report = self
                    .cache
                    .generate_terrain(&mut batch, &self.world)
                    .map_err(SdfPhysicsFailure::Terrain)?;
                queries = queries.saturating_add(report.queries as u64);
                work = work.saturating_add(report.work as u64);
            }
        }
        let contacts = self.cache.contacts().len();
        self.report.contacts = contacts;
        self.report.queries = self.report.queries.saturating_add(queries);
        self.check_budget(SdfPhysicsBudgetKind::Contacts, contacts as u64)?;
        self.check_budget(SdfPhysicsBudgetKind::Queries, queries)?;
        self.check_budget(SdfPhysicsBudgetKind::Work, work)?;
        self.step_work = work;
        self.report.work = self.report.work.saturating_add(work);
        Ok(())
    }

    /// Builds one descriptor per unordered body pair, skipping wasted pairs.
    fn build_pairs(&mut self, terrain_rank: Option<usize>) -> Result<(), SdfPhysicsFailure> {
        self.pairs.clear();
        for left in 0..self.bodies.len() {
            if Some(left) == terrain_rank {
                continue;
            }
            for right in (left + 1)..self.bodies.len() {
                if Some(right) == terrain_rank {
                    continue;
                }
                let first = &self.bodies[left];
                let second = &self.bodies[right];
                if first.rigid.is_immovable() && second.rigid.is_immovable() {
                    continue;
                }
                let Some(body_a) = self.handles.get(left).copied() else {
                    continue;
                };
                let Some(body_b) = self.handles.get(right).copied() else {
                    continue;
                };
                let required = self.pairs.len() as u64 + 1;
                self.check_budget(SdfPhysicsBudgetKind::Queries, required)?;
                self.pairs.push(SdfPairDescriptor {
                    body_a,
                    body_b,
                    shape_a: pair_shape(first.shape),
                    shape_b: pair_shape(second.shape),
                });
            }
        }
        Ok(())
    }

    /// Closes a tick that failed part-way so the cache stays usable.
    /// Maps the authored joint components onto mirror body handles and hands them
    /// to the joint channel.
    ///
    /// The authoring order is canonicalised on `(first entity, second entity,
    /// slot)` so a scene that spawns the same entities in a different order
    /// registers the same sequence. The pair is then normalized by
    /// [`BodyHandle`] rank inside [`SdfJointKey`], and that pair — never an
    /// [`Entity`] — is the cache key, so the solve's arithmetic cannot depend on
    /// entity ids.
    ///
    /// An endpoint that was not extracted this tick is an error: silently
    /// dropping a constraint would let the two bodies separate with no
    /// diagnostic.
    fn collect_joints(&mut self, world: &mut World) -> Result<usize, SdfPhysicsFailure> {
        self.joint_rows.clear();
        if self.joint_world != Some(world.id()) {
            self.joint_query = None;
            self.joint_world = Some(world.id());
        }
        let query = self
            .joint_query
            .get_or_insert_with(|| world.query_filtered::<(Entity, &'static SdfJoint), ()>());
        for (entity, joint) in query.iter(world) {
            self.joint_rows.push((entity, *joint));
        }
        if self.joint_rows.is_empty() {
            self.joints.clear();
            self.cache.set_joints(&[]).map_err(map_joint_error)?;
            return Ok(0);
        }
        self.joint_rows.sort_unstable_by(|left, right| {
            (left.1.first, left.1.second, left.1.slot).cmp(&(
                right.1.first,
                right.1.second,
                right.1.slot,
            ))
        });
        self.joint_lookup.clear();
        for index in 0..self.bodies.len() {
            self.joint_lookup
                .push((self.bodies[index].entity, self.handles[index]));
        }
        self.joint_lookup.sort_unstable_by_key(|entry| entry.0);
        self.joints.clear();
        for index in 0..self.joint_rows.len() {
            let record = self.joint_rows[index].1;
            let first = self.handle_of(record.first)?;
            let second = self.handle_of(record.second)?;
            let key = SdfJointKey::new(first, second, record.slot);
            let joint = SdfJointSpec::new(key, record.kind, record.anchor_a, record.anchor_b)
                .map_err(SdfPhysicsFailure::Joint)?;
            self.joints.push(joint);
        }
        self.cache
            .set_joints(&self.joints)
            .map_err(map_joint_error)?;
        Ok(self.joints.len())
    }

    /// Resolves one authored entity to the mirror handle of this tick's rank.
    fn handle_of(&self, entity: Entity) -> Result<BodyHandle, SdfPhysicsFailure> {
        self.joint_lookup
            .binary_search_by_key(&entity, |entry| entry.0)
            .map(|index| self.joint_lookup[index].1)
            .map_err(|_| SdfPhysicsFailure::JointBodyMissing { entity })
    }

    fn abort_tick(&mut self) {
        if self.cache.is_tick_open() {
            let _ = self.cache.end_tick();
        }
    }

    /// Runs the solver and enforces the work ceiling before any write-back.
    fn solve(&mut self) -> Result<(), SdfPhysicsFailure> {
        let report = self
            .cache
            .solve(&mut self.world, self.config.dt)
            .map_err(SdfPhysicsFailure::Cache)?;
        let step_work = self.step_work.saturating_add(report.work);
        self.check_budget(SdfPhysicsBudgetKind::Work, step_work)?;
        self.step_work = step_work;
        self.report.work = self.report.work.saturating_add(report.work);
        self.report.contacts = self.cache.contacts().len();
        self.report.sleeping = report.sleep.sleeping;
        self.report.fell_asleep = report.sleep.fell_asleep;
        self.report.woke = report.sleep.woke;
        self.report.quiet_ticks_max = report.sleep.quiet_ticks_max;
        Ok(())
    }

    /// Resolves the whole write-back table from the post-solve mirror.
    fn build_writeback(&mut self) {
        self.writeback.clear();
        for (index, body) in self.bodies.iter().enumerate() {
            let Some(handle) = self.handles.get(index).copied() else {
                continue;
            };
            let (Some(position), Some(orientation), Some(linear), Some(angular)) = (
                self.world.bodies.position(handle),
                self.world.bodies.orientation(handle),
                self.world.bodies.linear_velocity(handle),
                self.world.bodies.angular_velocity(handle),
            ) else {
                continue;
            };
            self.writeback.push(SdfBodyWriteback {
                entity: body.entity,
                position: position.to_array(),
                orientation: orientation.to_array(),
                linear_velocity: linear.to_array(),
                angular_velocity: angular.to_array(),
                sleeping: self.cache.is_sleeping(handle),
            });
        }
    }
}

/// Maps an ECS collision shape onto the bridge's pair shape.
fn pair_shape(shape: SdfColliderShape) -> SdfPairShape {
    match shape {
        SdfColliderShape::OrientedBox { half_extents_mm } => SdfPairShape::Box { half_extents_mm },
        SdfColliderShape::SphereBatch { radius_mm } => SdfPairShape::Sphere { radius_mm },
        SdfColliderShape::Capsule {
            half_segment_mm,
            radius_mm,
        } => SdfPairShape::Capsule {
            half_segment_mm,
            radius_mm,
        },
    }
}

/// Unwraps the joint error the contact cache wraps, so a joint failure names the
/// joint channel instead of the cache.
fn map_joint_error(error: SdfContactCacheError) -> SdfPhysicsFailure {
    match error {
        SdfContactCacheError::Joint(joint) => SdfPhysicsFailure::Joint(joint),
        other => SdfPhysicsFailure::Cache(other),
    }
}
