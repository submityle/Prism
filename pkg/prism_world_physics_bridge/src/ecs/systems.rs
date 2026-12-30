//! Schedule wiring for the physics tick.
//!
//! The tick is split into two exclusive systems so the frame order is explicit
//! in the schedule graph rather than implied by one monolith:
//!
//! * [`sdf_physics_step_system`] — in [`SdfPhysicsSet::Step`], after
//!   [`SdfPhysicsSet::Commit`]: extraction, budgets, mirror sync, contact
//!   generation, solve, and the write-back table;
//! * [`sdf_physics_writeback_system`] — in [`SdfPhysicsSet::Writeback`], after
//!   `Step`: the only component writer.
//!
//! # Why a commit barrier exists
//!
//! The streaming tick runs physics as its fifth phase, *after* the atomic
//! commit of phase four (`StreamingTickPhase::Physics` in `prism_world`), so a
//! physics tick must be able to prove it observed a commit. Graph edges alone
//! cannot prove that at run time: a host can forget the edge, or add physics to
//! a schedule that never commits. [`SdfPhysicsCommitBarrier`] therefore carries
//! the frame the commit published, and the step system refuses to run when the
//! barrier does not report that exact frame. A misordered schedule thus
//! produces [`SdfPhysicsFailure::OrderingViolation`] instead of silently
//! simulating stale world data.

use prism_ecs::resource::Resource;
use prism_ecs::schedule::set::SystemSetId;
use prism_ecs::schedule::{IntoSystemConfigs, Phase, Schedule, SetConfig, SystemSet};
use prism_ecs::world::World;

use super::component::{SdfBodyState, SdfSleepFlag};
use super::runtime::{
    SdfBodyWriteback, SdfPhysicsFailure, SdfPhysicsRuntime, SdfPhysicsTerrain, SdfPhysicsTickReport,
};

/// Frame counter published by the commit that physics must run after.
///
/// The host owns one of these as a resource, advances it exactly once per frame
/// from the commit system it registers in [`SdfPhysicsSet::Commit`], and the
/// step system compares it against [`Self::frame`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SdfPhysicsCommitBarrier {
    frame: u64,
    committed: Option<u64>,
}

impl SdfPhysicsCommitBarrier {
    /// Creates a barrier with no committed frame.
    ///
    /// A fresh barrier is deliberately *not* ready, so a schedule that runs
    /// physics without ever committing fails on its first tick instead of
    /// passing on an accidental default.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            frame: 0,
            committed: None,
        }
    }

    /// The frame the next physics tick will run for.
    #[must_use]
    pub const fn frame(&self) -> u64 {
        self.frame
    }

    /// The frame the most recent commit published, if any.
    #[must_use]
    pub const fn committed(&self) -> Option<u64> {
        self.committed
    }

    /// Advances to the next frame and marks it committed, returning it.
    ///
    /// This is what a commit system calls after its atomic commit succeeded.
    pub fn advance(&mut self) -> u64 {
        self.frame = self.frame.saturating_add(1);
        self.committed = Some(self.frame);
        self.frame
    }

    /// Returns `true` when the current frame has been committed.
    #[must_use]
    pub const fn is_ready(&self) -> bool {
        matches!(self.committed, Some(frame) if frame == self.frame)
    }
}

impl Resource for SdfPhysicsCommitBarrier {}

/// The three sets the physics tick occupies in a schedule.
///
/// `Commit` holds no system of this crate: it is the anchor a host puts its own
/// commit system into, so the ordering edge `Commit → Step → Writeback` is
/// expressed once, in [`configure_physics_schedule`], instead of being repeated
/// by every host.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum SdfPhysicsSet {
    /// Host commit systems; physics observes their result.
    Commit,
    /// Extraction through solve.
    Step,
    /// Component write-back.
    Writeback,
}

impl SystemSet for SdfPhysicsSet {
    fn set_id(&self) -> SystemSetId {
        SystemSetId::with::<Self>(*self as u64)
    }
}

/// Orders the physics sets and installs the two tick systems.
///
/// The systems are placed in [`Phase::FixedUpdate`] because the tick is a fixed
/// timestep step; the phase chain already orders every `FixedUpdate` system
/// after `Update`, and the explicit `Commit → Step` edge orders it after the
/// commit inside whichever phase the host chose.
pub fn install_physics_schedule(schedule: &mut Schedule) -> &mut Schedule {
    schedule
        .configure_set(SdfPhysicsSet::Commit, SetConfig::new())
        .configure_set(
            SdfPhysicsSet::Step,
            SetConfig::new().after(SdfPhysicsSet::Commit),
        )
        .configure_set(
            SdfPhysicsSet::Writeback,
            SetConfig::new().after(SdfPhysicsSet::Step),
        )
        .add_systems(
            (
                sdf_physics_step_system.in_set(SdfPhysicsSet::Step),
                sdf_physics_writeback_system.in_set(SdfPhysicsSet::Writeback),
            )
                .chain()
                .in_phase(Phase::FixedUpdate),
        )
}

/// Marks the current frame as committed.
///
/// A host registers this (or its own equivalent) in [`SdfPhysicsSet::Commit`]
/// at the end of its streaming commit. Keeping it here means the evidence tests
/// exercise the same barrier the production path uses.
pub fn sdf_physics_commit_system(world: &mut World) {
    if let Some(barrier) = world.get_resource_mut::<SdfPhysicsCommitBarrier>() {
        barrier.advance();
    }
}

/// Runs one physics tick and publishes its report.
///
/// The runtime is taken out of the world for the duration of the tick so the
/// systems can pass `&mut World` to extraction and to the write-back without
/// aliasing a resource.
pub fn sdf_physics_step_system(world: &mut World) {
    let Some(mut runtime) = world.remove_resource::<SdfPhysicsRuntime>() else {
        world.insert_resource(SdfPhysicsTickReport {
            failure: Some(SdfPhysicsFailure::NotInitialized),
            ..SdfPhysicsTickReport::default()
        });
        return;
    };
    let barrier = world.get_resource::<SdfPhysicsCommitBarrier>().copied();
    let terrain = world.remove_resource::<SdfPhysicsTerrain>();
    runtime.step(world, barrier, terrain.as_ref());
    let report = *runtime.report();
    world.insert_resource(report);
    world.insert_resource(runtime);
    if let Some(terrain) = terrain {
        world.insert_resource(terrain);
    }
}

/// Applies the write-back table to the components.
///
/// This is the single component-writing step and it cannot fail: every row was
/// fully resolved before the step system finished, so all that is left is a
/// per-entity store. A row whose entity or component disappeared between
/// extraction and here is skipped and counted, never reported as an error.
pub fn sdf_physics_writeback_system(world: &mut World) {
    let Some(runtime) = world.remove_resource::<SdfPhysicsRuntime>() else {
        return;
    };
    let mut applied = 0usize;
    let mut skipped = 0usize;
    for row in runtime.writeback() {
        let row: SdfBodyWriteback = *row;
        let mut wrote = false;
        if let Some(mut state) = world.get_mut::<SdfBodyState>(row.entity) {
            state.position = row.position;
            state.orientation = row.orientation;
            state.linear_velocity = row.linear_velocity;
            state.angular_velocity = row.angular_velocity;
            wrote = true;
        }
        if let Some(mut flag) = world.get_mut::<SdfSleepFlag>(row.entity) {
            flag.sleeping = row.sleeping;
        }
        if wrote {
            applied = applied.saturating_add(1);
        } else {
            skipped = skipped.saturating_add(1);
        }
    }
    let mut report = *runtime.report();
    report.applied = applied;
    report.skipped = skipped;
    world.insert_resource(report);
    world.insert_resource(runtime);
}
