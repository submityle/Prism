//! # `prism_world_frame` — the world frame orchestrator
//!
//! The engine's world subsystems each have a correct internal contract, and each
//! of them ends at a boundary someone else has to cross:
//!
//! - the fixed-step clock (`prism_world::fixed_step`) decides how many sub-steps
//!   a frame may run, and then hands the frame to a [`SubStepBody`];
//! - the streaming tick publishes world truth exactly once per tick, through a
//!   single atomic commit;
//! - the physics bridge admits sub-steps through a `commit → step → seal`
//!   ledger that refuses to be reopened;
//! - the world simulation and the residency/HLOD selector are both pure
//!   functions of a tick number and a view.
//!
//! Nothing in the engine composed them. A host had to decide who runs first,
//! which work to drop when a frame runs long, and what state survives when one
//! subsystem fails — and every host answered differently. This crate answers
//! once, in one place, and makes the answer inspectable.
//!
//! [`SubStepBody`]: prism_world::fixed_step::SubStepBody
//!
//! ## What a frame is
//!
//! [`WorldFrameDriver::advance`] runs one frame in [`WorldFrameStage::ORDER`]:
//!
//! 1. [`WorldFrameStage::Clock`] — admit the timestamp. A refusal ends the frame
//!    before any stage runs and consumes no state.
//! 2. [`WorldFrameStage::Prepare`] — open the frame on the physics ledger, which
//!    commits the sub-step count, and charge the frame's sub-step budget.
//! 3. per sub-step: [`WorldFrameStage::Physics`], then
//!    [`WorldFrameStage::Simulate`], then [`WorldFrameStage::Stream`] wherever the
//!    scheduler opens a boundary.
//! 4. [`WorldFrameStage::Region`] — the frame's last simulation step is written
//!    back to the terrain and the regions it invalidated are rebuilt, so the
//!    streaming commit publishes post-edit geometry (feature `region`; see
//!    [`region_stage`]).
//! 5. [`WorldFrameStage::Residency`] — the frame's last streaming pass publishes,
//!    and residency plans against the committed world.
//! 6. [`WorldFrameStage::Seal`] — seal the physics ledger and the frame.
//!
//! ## What the driver does not do
//!
//! It does not step physics, run a simulation tick, publish a cell or select an
//! HLOD level. It reaches every subsystem through [`WorldFrameSimulator`],
//! [`WorldFramePhysics`], [`WorldFrameStreaming`], [`WorldFrameResidency`] and
//! [`WorldFrameRegionRebuild`], and it calls every existing API behind them. If
//! this crate compiles, the existing subsystem APIs are sufficient to compose a
//! frame.
//!
//! ## Determinism
//!
//! A frame reads time only from [`WorldFrameDriver::advance`]'s `now_nanos`. The
//! driver keeps no hashed container, reads no clock, draws no random number, and
//! performs no floating-point arithmetic; its report is assembled from the
//! clock's report and the stages' receipts in a fixed order. Two runs over the
//! same timestamp sequence produce identical reports, field for field.
//!
//! ## Failure
//!
//! A frame never swallows an error. [`WorldFrameError`] carries the failing stage,
//! its cause, an explicit [`WorldFrameRollback`] describing what was kept, and the
//! [`WorldFrameRecovery`] the host should take before the next frame. See
//! `docs/world_frame_driver_zh.md` §4 for the full policy.
//!
//! ## Example
//!
//! ```
//! use prism_world::fixed_step::{FixedStepBudget, FixedStepClock};
//! use prism_world_frame::{WorldFrameBudget, WorldFrameDriver};
//!
//! let clock = FixedStepClock::new(16_666_667, FixedStepBudget::DEFAULT)?;
//! let mut driver = WorldFrameDriver::new(
//!     clock,
//!     WorldFrameBudget::UNLIMITED,
//!     (),
//!     (),
//!     (),
//!     (),
//! );
//! // The first timestamp only establishes the origin: nothing is due yet.
//! let origin = driver.advance(16_666_667, &(), &())?;
//! assert_eq!(origin.steps_planned, 0);
//! // One step later the frame runs exactly one fixed sub-step.
//! let report = driver.advance(33_333_334, &(), &())?;
//! assert_eq!(report.steps_planned, 1);
//! assert_eq!(report.frame, 2);
//! # Ok::<(), Box<dyn core::error::Error>>(())
//! ```

#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

extern crate alloc;

pub mod adapters;
mod budget;
mod driver;
mod error;
#[cfg(feature = "region")]
pub mod region_stage;
mod report;
pub mod residency_stage;
mod stage;
mod traits;

pub use budget::{
    WorldFrameBudget, WorldFrameBudgetExceeded, WorldFrameWorkDimension, WorldFrameWorkLedger,
    WorldFrameWorkRow, WorldFrameWorkSnapshot,
};
pub use driver::{
    advance_empty_frame, WorldFrameConfigError, WorldFrameConfigRule, WorldFrameDriver,
    WorldFrameDriverConfig,
};
pub use error::{
    WorldFrameCause, WorldFrameContractRule, WorldFrameError, WorldFrameFailure,
    WorldFrameRecovery, WorldFrameRollback,
};
#[cfg(feature = "region")]
pub use region_stage::{
    ErosionWriteback, PreparedWriteback, RegionStageError, WorldFrameErosionSource,
    WorldFrameTerrainWriteback,
};
pub use report::{
    WorldFramePhysicsSummary, WorldFrameReport, WorldFrameResidencySummary,
    WorldFrameSimulationSummary, WorldFrameStreamingSummary, WorldFrameSubStep, WorldFrameTail,
    WorldFrameTailSkip,
};
pub use residency_stage::{
    ResidencyBackend, ResidencyDemand, ResidencyDimension, ResidencyHandle, ResidencyKey,
    ResidencyLimits, ResidencyPhase, ResidencyRequest, ResidencySnapshot, ResidencySpend,
    ResidencyStage, ResidencyStageError, ResidencyStageReport, ResidencySwitch, ResidencyUsage,
};
pub use stage::WorldFrameStage;
pub use traits::{
    PhysicsFrameReceipt, PhysicsSealReceipt, PhysicsStepReceipt, RegionRebuildReceipt,
    ResidencyReceipt, SimulationStepReceipt, StreamingPassReceipt, WorldFramePassKind,
    WorldFramePhysics, WorldFramePublished, WorldFrameRegionRebuild, WorldFrameRegionStage,
    WorldFrameResidency, WorldFrameSimulator, WorldFrameStageError, WorldFrameStreaming,
    WorldFrameStreamingPhase,
};
