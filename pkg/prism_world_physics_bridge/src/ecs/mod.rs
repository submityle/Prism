//! ECS integration: physics components, deterministic extraction, and the
//! schedule systems that run one contact tick per frame.
//!
//! The layering is deliberate:
//!
//! 1. [`component`] holds the authored state (mass, shape, pose) plus the sleep
//!    flag. It owns no physics objects and no engine state.
//! 2. [`extract`] turns those components into a canonically ordered snapshot.
//!    The ordering is derived from the component *values*, not from entity ids or
//!    archetype order, so two worlds that registered the same bodies in a
//!    different order extract byte-identical snapshots.
//! 3. [`runtime`] owns the mirror [`PhysicsWorld`](prism_physics_core::PhysicsWorld)
//!    and the [`SdfContactCache`](crate::SdfContactCache). It is the only place
//!    that knows about body handles and budgets.
//! 4. [`systems`] is the schedule wiring: one system that steps and one that
//!    writes back, ordered by [`SdfPhysicsSet`].
//!
//! # Why the split matters
//!
//! The components are the source of truth for what the *host* wants a body to
//! be; the mirror world is the source of truth for *contacts and impulses*. A
//! tick copies host state into the mirror, solves, and produces a write-back
//! table. Nothing in the solve path writes a component, so a budget rejection or
//! a library error leaves every component exactly as the host set it.

pub mod component;
pub mod extract;
pub mod runtime;
pub mod systems;

pub use component::{SdfBodyState, SdfColliderShape, SdfJoint, SdfRigidBody, SdfSleepFlag};
pub use extract::{SdfBodySignature, SdfExtractError, SdfExtractPass, SdfExtractedBody};
pub use runtime::{
    SdfBodyWriteback, SdfPhysicsBudget, SdfPhysicsBudgetKind, SdfPhysicsCapacities,
    SdfPhysicsConfig, SdfPhysicsError, SdfPhysicsFailure, SdfPhysicsRuntime, SdfPhysicsTerrain,
    SdfPhysicsTickReport,
};
pub use systems::{
    apply_writeback, install_physics_schedule, sdf_physics_commit_frame, sdf_physics_commit_system,
    sdf_physics_step_system, sdf_physics_writeback_system, SdfBarrierError,
    SdfPhysicsCommitBarrier, SdfPhysicsCommitFrameError, SdfPhysicsSet, SdfSubStepId,
    SdfSubStepTicket,
};
