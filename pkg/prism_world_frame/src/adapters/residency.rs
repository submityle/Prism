//! The residency stage: the frame's HLOD selection and request plan.
//!
//! Selection is owned by `HlodStreamingSelector`, whose derivation phase is
//! fallible *before* it mutates the residency state, so a rejected plan leaves
//! the state byte-for-byte untouched. The frame therefore runs it once per
//! frame, after the streaming commit, and reports the plan's own digest so two
//! runs of the same input can be compared field by field.

use alloc::vec::Vec;
use core::fmt;

use prism_world_residency::{
    HlodStreamingCluster, HlodStreamingError, HlodStreamingPlan, HlodStreamingSelector,
    HlodStreamingState, HlodView,
};

use crate::traits::{ResidencyReceipt, WorldFrameResidency, WorldFrameStageError};

/// Binds an HLOD selector and its cluster set to the frame's residency stage.
///
/// The adapter owns the cluster set because a frame's plan is derived against a
/// stable, ordered cluster list: the host refreshes it between frames with
/// [`set_clusters`](Self::set_clusters) and the adapter never reorders it.
pub struct HlodResidencyStage {
    selector: HlodStreamingSelector,
    state: HlodStreamingState,
    clusters: Vec<HlodStreamingCluster>,
}

impl HlodResidencyStage {
    /// Binds `selector` and the ordered cluster set it selects over.
    pub fn new(selector: HlodStreamingSelector, clusters: Vec<HlodStreamingCluster>) -> Self {
        Self {
            selector,
            state: HlodStreamingState::new(),
            clusters,
        }
    }

    /// The bound selector.
    pub const fn selector(&self) -> &HlodStreamingSelector {
        &self.selector
    }

    /// The residency state carried across frames.
    pub const fn state(&self) -> &HlodStreamingState {
        &self.state
    }

    /// The ordered cluster set the next plan is derived over.
    pub fn clusters(&self) -> &[HlodStreamingCluster] {
        &self.clusters
    }

    /// Replaces the cluster set, keeping the given order.
    pub fn set_clusters(&mut self, clusters: Vec<HlodStreamingCluster>) {
        self.clusters = clusters;
    }

    /// The cluster set the next plan is derived over, for host-side refresh.
    pub const fn clusters_mut(&mut self) -> &mut Vec<HlodStreamingCluster> {
        &mut self.clusters
    }
}

impl WorldFrameResidency for HlodResidencyStage {
    type Error = HlodStageError;
    type View = HlodView;

    /// Declares the selector's own per-pass work ceiling as the frame charge.
    ///
    /// The plan never admits more than this, so the charge is a true upper
    /// bound; the receipt still reports the work actually used.
    fn plan_work(&self, _view: &HlodView) -> u64 {
        self.selector.config().budget.max_work
    }

    fn plan(&mut self, frame: u64, view: &HlodView) -> Result<ResidencyReceipt, Self::Error> {
        let clusters = &self.clusters;
        let state = &mut self.state;
        let outcome = self.selector.plan(frame, *view, clusters, state);
        match outcome {
            Ok(plan) => Ok(receipt_of(&plan)),
            Err(cause) => Err(HlodStageError { cause }),
        }
    }
}

/// The receipt of one selection pass.
///
/// `switches` counts the decisions that changed a displayed level, which is the
/// quantity a frame's residency cost actually scales with.
fn receipt_of(plan: &HlodStreamingPlan) -> ResidencyReceipt {
    ResidencyReceipt {
        clusters: u32::try_from(plan.selections.len()).unwrap_or(u32::MAX),
        switches: u32::try_from(plan.switches().count()).unwrap_or(u32::MAX),
        requests: u32::try_from(plan.requests.len()).unwrap_or(u32::MAX),
        work_units: plan.work_used,
        digest: plan.digest(),
    }
}

/// A selection pass the frame must react to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodStageError {
    cause: HlodStreamingError,
}

impl HlodStageError {
    /// The selector's own error.
    pub const fn cause(self) -> HlodStreamingError {
        self.cause
    }
}

impl From<HlodStreamingError> for HlodStageError {
    fn from(cause: HlodStreamingError) -> Self {
        Self { cause }
    }
}

impl WorldFrameStageError for HlodStageError {
    /// One stable code for the whole class: every selector rejection is raised
    /// by the same derivation phase, before any state changes, so the frame's
    /// reaction does not depend on which field the selector objected to.
    fn code(&self) -> &'static str {
        "residency_rejected"
    }
}

impl fmt::Display for HlodStageError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "residency plan rejected: {}", self.cause)
    }
}

impl core::error::Error for HlodStageError {}
