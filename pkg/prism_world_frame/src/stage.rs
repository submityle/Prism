//! Canonical world frame stages and their fixed execution order.
//!
//! The order is the entire value of this crate: it is the one place that states
//! which subsystem observes which. Every position in it is derived from a rule
//! that already existed inside a subsystem, and those rules — not this module —
//! are the authority. The citations sit on [`WorldFrameStage::ORDER`].

use core::fmt;

/// One stage of a world frame.
///
/// The variants are ordered exactly as a frame runs them, so the derived
/// [`Ord`] implementation agrees with [`WorldFrameStage::ORDER`].
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum WorldFrameStage {
    /// Admit the timestamp into the fixed-step clock.
    Clock,
    /// Open the frame on every stateful stage and reserve its sub-step budget.
    Prepare,
    /// Run one physics sub-step of the current fixed step.
    Physics,
    /// Run one world simulation tick of the current fixed step.
    Simulate,
    /// Write this frame's terrain erosion back and rebuild the touched regions.
    Region,
    /// Run one streaming pass at a fixed-step boundary.
    Stream,
    /// Select and request residency work once the streaming truth is published.
    Residency,
    /// Seal the frame on every stateful stage.
    Seal,
}

impl WorldFrameStage {
    /// Every stage, in execution order.
    ///
    /// Each position is pinned to an existing contract:
    ///
    /// 1. [`Self::Clock`] — the clock decides how many sub-steps this frame may
    ///    run before anything else is allowed to act
    ///    (`pkg/prism_world/src/fixed_step.rs`, `SubStepScheduler::advance`).
    /// 2. [`Self::Prepare`] — physics requires a commit before any step may be
    ///    admitted (`SdfPhysicsCommitBarrier::commit_frame`;
    ///    `pkg/prism_world_physics_bridge/docs/prism_world_sdf_substep_barrier_design_zh.md`
    ///    §2.2 requires `commit_frame` to precede `commit_step`). Streaming
    ///    requires its demand and I/O admission phases to precede any commit
    ///    (`StreamingTickPhase::ORDER`).
    /// 3. [`Self::Physics`] — the scheduler runs the physics body before the
    ///    simulation body so physics never observes a simulation result of its
    ///    own step (`fixed_step_substep_contract_zh.md` §2).
    /// 4. [`Self::Simulate`] — the world simulation stays downstream of physics
    ///    for the same reason, and because a simulation tick may consume the
    ///    physics result of the step it belongs to.
    /// 5. [`Self::Region`] — the terrain write-back of a frame is a function of
    ///    that frame's simulation output and a precondition of the geometry the
    ///    streaming commit publishes. The edit republishes tile payloads and
    ///    names the bricks, seams, collision tiles and nav tiles it invalidated;
    ///    `rebuild_regions` is the consumer of exactly those lists, and a
    ///    streaming commit that published a pre-edit brick would weld pre-edit
    ///    vertices (`pkg/prism_world_terrain/src/region_rebuild.rs`, "the order is
    ///    a contract"; `pkg/prism_world_runtime/src/carve_bridge.rs` produces the
    ///    lists). Nothing downstream of the rebuild may run first, and nothing
    ///    upstream of it can supply this frame's erosion.
    /// 6. [`Self::Stream`] — streaming may only publish once, atomically, at a
    ///    fixed-step boundary (`reload_cells_and_trees_atomic`, phase ④ of
    ///    `StreamingTickPhase::ORDER`); the boundary itself is chosen by
    ///    `SubStepScheduler::runs_streaming`.
    /// 7. [`Self::Residency`] — residency and HLOD selection must observe the
    ///    committed world, so they run after the streaming commit
    ///    (`HlodStreamingSelector::plan` derives from the committed view).
    /// 8. [`Self::Seal`] — the barrier has to be sealed after its last sub-step
    ///    (`SdfPhysicsCommitBarrier::finish_frame` rejects
    ///    `MissingSubSteps`), and the scheduler seals the frame after its last
    ///    body callback (`SubStepBody::end_frame`).
    pub const ORDER: [Self; 8] = [
        Self::Clock,
        Self::Prepare,
        Self::Physics,
        Self::Simulate,
        Self::Region,
        Self::Stream,
        Self::Residency,
        Self::Seal,
    ];

    /// Stable, machine-readable label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Clock => "clock",
            Self::Prepare => "prepare",
            Self::Physics => "physics",
            Self::Simulate => "simulate",
            Self::Region => "region",
            Self::Stream => "stream",
            Self::Residency => "residency",
            Self::Seal => "seal",
        }
    }

    /// Zero-based position in [`WorldFrameStage::ORDER`].
    pub const fn position(self) -> u8 {
        match self {
            Self::Clock => 0,
            Self::Prepare => 1,
            Self::Physics => 2,
            Self::Simulate => 3,
            Self::Region => 4,
            Self::Stream => 5,
            Self::Residency => 6,
            Self::Seal => 7,
        }
    }
}

impl fmt::Display for WorldFrameStage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.label())
    }
}
