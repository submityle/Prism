//! Routing between the merged device stage and the host twin.
//!
//! A caller that asks for a frame plan may or may not have a hardware device. The
//! routed entry point resolves that once: it checks the four budget limits, packs
//! the frame, and then either dispatches the requested classes on the device or
//! returns the host plan with a [`FrameDrawFallbackReason`] and a bumped counter.
//! The returned plan has the same shape either way, so the caller's draw code does
//! not branch.
//!
//! A device that faults mid-dispatch also falls back, because that is a device
//! verdict. A capacity mistake or a shared-input mismatch is a caller bug and is
//! returned as the error it is instead of being turned into a silent fallback.

use super::{
    frame_draw_plan_from_packed_classes, FrameDrawClasses, FrameDrawFrame, FrameDrawLayout,
    FrameDrawPlan, FrameDrawPlanBudget, FrameDrawPlanError, GpuFrameDrawPlan,
};
use crate::gpu::GpuContext;

/// Why a frame fell back to the host plan.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FrameDrawFallbackReason {
    /// No adapter was available, so no stage could exist.
    NoAdapter,
    /// The selected adapter is software, whose arithmetic this module does not
    /// model.
    SoftwareAdapter,
    /// The device refused a step of the dispatch.
    DeviceFault {
        /// Which step refused.
        stage: &'static str,
    },
}

impl core::fmt::Display for FrameDrawFallbackReason {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoAdapter => formatter.write_str("no adapter was available"),
            Self::SoftwareAdapter => formatter.write_str("the adapter is software"),
            Self::DeviceFault { stage } => write!(formatter, "the device refused {stage}"),
        }
    }
}

/// One frame plan, and whether a device produced it.
#[derive(Clone, Debug, PartialEq)]
pub enum FrameDrawPlanOutcome {
    /// The device computed the record sets.
    Gpu {
        /// The plan the device staged back.
        plan: FrameDrawPlan,
    },
    /// The host twin computed the plan instead.
    CpuFallback {
        /// Why the device was not used.
        reason: FrameDrawFallbackReason,
        /// The plan the twin produced.
        plan: FrameDrawPlan,
    },
}

impl FrameDrawPlanOutcome {
    /// The plan, whichever path produced it.
    #[must_use]
    pub fn plan(&self) -> &FrameDrawPlan {
        match self {
            Self::Gpu { plan } | Self::CpuFallback { plan, .. } => plan,
        }
    }

    /// The plan, consumed.
    #[must_use]
    pub fn into_plan(self) -> FrameDrawPlan {
        match self {
            Self::Gpu { plan } | Self::CpuFallback { plan, .. } => plan,
        }
    }

    /// Whether the plan came from the host twin.
    #[must_use]
    pub fn is_fallback(&self) -> bool {
        matches!(self, Self::CpuFallback { .. })
    }

    /// Why the plan fell back, if it did.
    #[must_use]
    pub fn fallback_reason(&self) -> Option<FrameDrawFallbackReason> {
        match self {
            Self::Gpu { .. } => None,
            Self::CpuFallback { reason, .. } => Some(*reason),
        }
    }
}

/// How many frames went to the device and how many fell back.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FrameDrawPlanCounters {
    /// Frames the device computed.
    pub gpu_frames: u64,
    /// Frames the host twin computed.
    pub cpu_fallbacks: u64,
}

impl FrameDrawPlanCounters {
    /// Counts one outcome.
    pub fn record(&mut self, outcome: &FrameDrawPlanOutcome) {
        if outcome.is_fallback() {
            self.cpu_fallbacks = self.cpu_fallbacks.saturating_add(1);
        } else {
            self.gpu_frames = self.gpu_frames.saturating_add(1);
        }
    }

    /// Frames counted at all.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.gpu_frames.saturating_add(self.cpu_fallbacks)
    }
}

/// Packs one frame and plans it on the device when one is usable.
///
/// The order is fixed so a refusal is predictable: the four budget limits are
/// checked against the input lengths before anything is packed, then the frame is
/// packed, and only then is the device consulted. A frame with no tile, no
/// instance and no group produces the empty plan without touching the device,
/// which is the shortcut the single-class routers take too.
///
/// # Errors
///
/// Propagates [`FrameDrawFrame::pack`] and the budget refusal. A fault the device
/// is to blame for becomes a [`FrameDrawFallbackReason::DeviceFault`] fallback; a
/// capacity or shared-input mistake is returned as the error it is, because a
/// fallback there would hide a caller bug behind correct-looking draws.
pub fn frame_draw_plan_routed(
    context: Option<&GpuContext>,
    frame: &FrameDrawFrame<'_>,
    layout: FrameDrawLayout,
    classes: FrameDrawClasses,
    budget: &FrameDrawPlanBudget,
) -> Result<FrameDrawPlanOutcome, FrameDrawPlanError> {
    let tile_count = frame.tile_count()?;
    let instance_count = frame.instance_count()?;
    let group_count = frame.group_count()?;
    // Fail closed before anything is packed or uploaded.
    budget.admit(
        tile_count,
        instance_count,
        group_count,
        frame.view.occluder_cells(),
    )?;
    let packed = frame.pack(layout)?;
    let host_plan = || frame_draw_plan_from_packed_classes(&packed, classes);

    let Some(context) = context else {
        return Ok(FrameDrawPlanOutcome::CpuFallback {
            reason: FrameDrawFallbackReason::NoAdapter,
            plan: host_plan(),
        });
    };
    if !context.evidence().is_hardware() {
        return Ok(FrameDrawPlanOutcome::CpuFallback {
            reason: FrameDrawFallbackReason::SoftwareAdapter,
            plan: host_plan(),
        });
    }
    if tile_count == 0 && instance_count == 0 && group_count == 0 {
        // Nothing to dispatch: the host twin produces the all-zero plan the clear
        // pass would have produced, and no buffer is touched.
        return Ok(FrameDrawPlanOutcome::Gpu { plan: host_plan() });
    }

    let stage = GpuFrameDrawPlan::new(context, layout, frame.view.occluder_cells(), budget)?;
    match stage.dispatch_packed(context, &packed, classes) {
        Ok(plan) => Ok(FrameDrawPlanOutcome::Gpu { plan }),
        Err(FrameDrawPlanError::DeviceFault { .. }) => Ok(FrameDrawPlanOutcome::CpuFallback {
            reason: FrameDrawFallbackReason::DeviceFault { stage: "dispatch" },
            plan: host_plan(),
        }),
        Err(error) => Err(error),
    }
}
