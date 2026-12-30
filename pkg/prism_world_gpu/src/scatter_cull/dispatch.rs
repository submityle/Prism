//! Route selection: GPU when the adapter can run the kernel, otherwise an
//! explicit counted CPU fallback that still carries a correct plan.
//!
//! The fallback is a *typed answer*, not a silent substitution, and it is not
//! empty: [`ScatterCullOutcome::CpuFallback`] carries the host-side integer plan
//! computed by
//! [`scatter_cull_plan_from_packed`](super::scatter_cull_plan_from_packed), so a
//! caller that receives it draws the correct direct path instead of silently
//! drawing the wrong thing. [`ScatterCullCounters`] makes the substitution
//! observable, so a test or a stats surface can assert it happened.
//!
//! Nothing here ever falls back on a caller mistake: a budget breach, an invalid
//! configuration or an unpacksable instance is a hard error on every route,
//! because absorbing it into the CPU path would hide the bug behind a plausible
//! frame.

use super::{
    scatter_cull_plan_from_packed, GpuScatterCull, ScatterCullBudget, ScatterCullConfig,
    ScatterCullError, ScatterCullGroup, ScatterCullInstance, ScatterCullPacked, ScatterCullPlan,
};
use crate::gpu::GpuContext;

/// Why a cull was routed to the CPU.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScatterCullFallbackReason {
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

impl core::fmt::Display for ScatterCullFallbackReason {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoAdapter => formatter.write_str("no GPU adapter is available"),
            Self::SoftwareAdapter => formatter.write_str("the only adapter is a software device"),
            Self::DeviceFault { stage } => write!(formatter, "the device faulted during {stage}"),
        }
    }
}

impl core::error::Error for ScatterCullFallbackReason {}

/// Where a cull ran, and the plan to draw either way.
#[derive(Clone, Debug, PartialEq)]
pub enum ScatterCullOutcome {
    /// The device culled the batch and wrote the indirect records.
    Gpu {
        /// The compacted instance runs and indirect records the device produced.
        plan: ScatterCullPlan,
    },
    /// The caller must draw the host plan; the device produced nothing.
    CpuFallback {
        /// Why the GPU was not used.
        reason: ScatterCullFallbackReason,
        /// The host-side integer plan, carrying the correct direct draws.
        plan: ScatterCullPlan,
    },
}

impl ScatterCullOutcome {
    /// The draw list, whichever route produced it.
    #[must_use]
    pub fn plan(&self) -> &ScatterCullPlan {
        match self {
            Self::Gpu { plan } | Self::CpuFallback { plan, .. } => plan,
        }
    }

    /// Whether the cull was routed to the CPU.
    #[must_use]
    pub fn is_fallback(&self) -> bool {
        matches!(self, Self::CpuFallback { .. })
    }

    /// Why the cull was routed to the CPU, or `None` when it ran on the device.
    #[must_use]
    pub fn fallback_reason(&self) -> Option<ScatterCullFallbackReason> {
        match self {
            Self::Gpu { .. } => None,
            Self::CpuFallback { reason, .. } => Some(*reason),
        }
    }
}

/// Running counts of GPU culls and CPU fallbacks.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ScatterCullCounters {
    /// Culls the GPU completed.
    pub gpu_culls: u64,
    /// Culls that were routed to the CPU.
    pub cpu_fallbacks: u64,
}

impl ScatterCullCounters {
    /// Records one outcome.
    pub fn record(&mut self, outcome: &ScatterCullOutcome) {
        match outcome {
            ScatterCullOutcome::Gpu { .. } => {
                self.gpu_culls = self.gpu_culls.saturating_add(1);
            }
            ScatterCullOutcome::CpuFallback { .. } => {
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
/// The four budgets are checked first, before the adapter is even inspected, so
/// an oversized batch fails the same way whether or not a GPU exists. Packing
/// follows, for the same reason: a batch the kernel would mis-read is a caller
/// bug on both routes.
///
/// # Errors
///
/// Returns the budget variants of [`ScatterCullBudget::admit`] and every packing
/// variant of [`ScatterCullConfig::pack`]. None of those fall back.
pub fn scatter_cull_routed(
    context: Option<&GpuContext>,
    config: &ScatterCullConfig,
    instances: &[ScatterCullInstance],
    groups: &[ScatterCullGroup],
    occluders: &[u32],
    budget: &ScatterCullBudget,
    counters: &mut ScatterCullCounters,
) -> Result<ScatterCullOutcome, ScatterCullError> {
    let count = u32::try_from(instances.len()).map_err(|_| ScatterCullError::ArithmeticOverflow)?;
    let group_count =
        u32::try_from(groups.len()).map_err(|_| ScatterCullError::ArithmeticOverflow)?;
    // The uniform row carries both counts as `i32`, so a count past `i32::MAX`
    // would wrap into a negative and make the kernel skip work it was asked for.
    if count > i32::MAX as u32 || group_count > i32::MAX as u32 {
        return Err(ScatterCullError::ArithmeticOverflow);
    }
    let occluder_cells =
        u64::try_from(occluders.len()).map_err(|_| ScatterCullError::ArithmeticOverflow)?;
    budget.admit(count, group_count, occluder_cells)?;
    let packed = config.pack(instances, groups, occluders)?;
    let Some(context) = context else {
        return Ok(fallback(
            counters,
            ScatterCullFallbackReason::NoAdapter,
            &packed,
        ));
    };
    if !context.evidence().is_hardware() {
        return Ok(fallback(
            counters,
            ScatterCullFallbackReason::SoftwareAdapter,
            &packed,
        ));
    }
    if count == 0 {
        // An empty frame still needs a plan: every group keeps its record with a
        // zero instance count, so a renderer that draws the record array draws
        // nothing, and the answer is identical to what the device would write.
        let outcome = ScatterCullOutcome::Gpu {
            plan: scatter_cull_plan_from_packed(&packed),
        };
        counters.record(&outcome);
        return Ok(outcome);
    }
    let stage = GpuScatterCull::new(context, count, group_count, occluder_cells, budget)?;
    match stage.dispatch_packed(context, &packed) {
        Ok(plan) => {
            let outcome = ScatterCullOutcome::Gpu { plan };
            counters.record(&outcome);
            Ok(outcome)
        }
        Err(ScatterCullError::DeviceFault { stage, .. }) => Ok(fallback(
            counters,
            ScatterCullFallbackReason::DeviceFault { stage },
            &packed,
        )),
        Err(error) => Err(error),
    }
}

fn fallback(
    counters: &mut ScatterCullCounters,
    reason: ScatterCullFallbackReason,
    packed: &ScatterCullPacked,
) -> ScatterCullOutcome {
    let outcome = ScatterCullOutcome::CpuFallback {
        reason,
        plan: scatter_cull_plan_from_packed(packed),
    };
    counters.record(&outcome);
    outcome
}
