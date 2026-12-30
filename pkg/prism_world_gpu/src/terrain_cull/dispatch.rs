//! Route selection: GPU when the adapter can run the kernel, otherwise an
//! explicit counted CPU fallback that still carries a correct plan.
//!
//! The fallback is a *typed answer*, not a silent substitution, and it is not
//! empty: [`TerrainCullOutcome::CpuFallback`] carries the host-side integer plan
//! computed by
//! [`terrain_cull_plan_from_packed`](super::terrain_cull_plan_from_packed), so a
//! caller that receives it draws the correct direct path instead of silently
//! drawing the wrong thing. [`TerrainCullCounters`] makes the substitution
//! observable, so a test or a stats surface can assert it happened.
//!
//! Nothing here ever falls back on a caller mistake: a budget breach, an invalid
//! configuration or an unpacksable candidate is a hard error on every route,
//! because absorbing it into the CPU path would hide the bug behind a plausible
//! frame.

use super::{
    terrain_cull_plan_from_packed, GpuTerrainCull, TerrainCullBudget, TerrainCullCandidate,
    TerrainCullConfig, TerrainCullError, TerrainCullPacked, TerrainCullPlan,
};
use crate::gpu::GpuContext;

/// Why a cull was routed to the CPU.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TerrainCullFallbackReason {
    /// No GPU context was available at all.
    NoAdapter,
    /// The adapter is not a hardware device, so the fixed-point kernel is not a
    /// faithful execution target.
    SoftwareAdapter,
    /// The device failed while running the kernel.
    DeviceFault {
        /// What failed.
        stage: &'static str,
    },
}

impl core::fmt::Display for TerrainCullFallbackReason {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoAdapter => formatter.write_str("no GPU adapter is available"),
            Self::SoftwareAdapter => formatter.write_str("the only adapter is a software device"),
            Self::DeviceFault { stage } => write!(formatter, "the device faulted during {stage}"),
        }
    }
}

impl core::error::Error for TerrainCullFallbackReason {}

/// Where a cull ran, and the plan to draw either way.
#[derive(Clone, Debug, PartialEq)]
pub enum TerrainCullOutcome {
    /// The device culled the batch and wrote the indirect records.
    Gpu {
        /// The compacted draw list the device produced.
        plan: TerrainCullPlan,
    },
    /// The caller must draw the host plan; the device produced nothing.
    CpuFallback {
        /// Why the GPU was not used.
        reason: TerrainCullFallbackReason,
        /// The host-side integer plan, carrying the correct direct draws.
        plan: TerrainCullPlan,
    },
}

impl TerrainCullOutcome {
    /// The draw list, whichever route produced it.
    #[must_use]
    pub fn plan(&self) -> &TerrainCullPlan {
        match self {
            Self::Gpu { plan } | Self::CpuFallback { plan, .. } => plan,
        }
    }

    /// Whether the cull was routed to the CPU.
    #[must_use]
    pub fn is_fallback(&self) -> bool {
        matches!(self, Self::CpuFallback { .. })
    }
}

/// Running counts of GPU culls and CPU fallbacks.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TerrainCullCounters {
    /// Culls the GPU completed.
    pub gpu_culls: u64,
    /// Culls that were routed to the CPU.
    pub cpu_fallbacks: u64,
}

impl TerrainCullCounters {
    /// Records one outcome.
    pub fn record(&mut self, outcome: &TerrainCullOutcome) {
        match outcome {
            TerrainCullOutcome::Gpu { .. } => {
                self.gpu_culls = self.gpu_culls.saturating_add(1);
            }
            TerrainCullOutcome::CpuFallback { .. } => {
                self.cpu_fallbacks = self.cpu_fallbacks.saturating_add(1);
            }
        }
    }

    /// Every cull this counter has seen.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.gpu_culls.saturating_add(self.cpu_fallbacks)
    }
}

/// Culls one batch on the GPU, or reports that the CPU must draw it.
///
/// The three budgets are checked first, before the adapter is even inspected, so
/// an oversized batch fails the same way whether or not a GPU exists. Packing
/// follows, for the same reason: a batch the kernel would mis-read is a caller
/// bug on both routes.
///
/// # Errors
///
/// Returns the budget variants of [`TerrainCullBudget::admit`] and every packing
/// variant of [`TerrainCullConfig::pack`]. None of those fall back.
pub fn terrain_cull_routed(
    context: Option<&GpuContext>,
    config: &TerrainCullConfig,
    candidates: &[TerrainCullCandidate],
    occluders: &[u32],
    budget: &TerrainCullBudget,
    counters: &mut TerrainCullCounters,
) -> Result<TerrainCullOutcome, TerrainCullError> {
    let count =
        u32::try_from(candidates.len()).map_err(|_| TerrainCullError::ArithmeticOverflow)?;
    if count > i32::MAX as u32 {
        return Err(TerrainCullError::ArithmeticOverflow);
    }
    let occluder_cells = occluders.len() as u64;
    budget.admit(count, count, occluder_cells)?;
    let packed = config.pack(candidates, occluders)?;
    let Some(context) = context else {
        return Ok(fallback(
            counters,
            TerrainCullFallbackReason::NoAdapter,
            &packed,
        ));
    };
    if !context.evidence().is_hardware() {
        return Ok(fallback(
            counters,
            TerrainCullFallbackReason::SoftwareAdapter,
            &packed,
        ));
    }
    if count == 0 {
        // An empty frame still needs a plan, and the count is zero by
        // construction, so no stage is built and no draw is issued.
        let outcome = TerrainCullOutcome::Gpu {
            plan: TerrainCullPlan::default(),
        };
        counters.record(&outcome);
        return Ok(outcome);
    }
    let stage = GpuTerrainCull::new(context, count, occluder_cells, budget)?;
    match stage.dispatch_packed(context, &packed) {
        Ok(plan) => {
            let outcome = TerrainCullOutcome::Gpu { plan };
            counters.record(&outcome);
            Ok(outcome)
        }
        Err(TerrainCullError::DeviceFault { stage, .. }) => Ok(fallback(
            counters,
            TerrainCullFallbackReason::DeviceFault { stage },
            &packed,
        )),
        Err(error) => Err(error),
    }
}

fn fallback(
    counters: &mut TerrainCullCounters,
    reason: TerrainCullFallbackReason,
    packed: &TerrainCullPacked,
) -> TerrainCullOutcome {
    let outcome = TerrainCullOutcome::CpuFallback {
        reason,
        plan: terrain_cull_plan_from_packed(packed),
    };
    counters.record(&outcome);
    outcome
}
