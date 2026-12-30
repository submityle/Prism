//! Route selection: GPU when the adapter can run the kernel, otherwise an
//! explicit counted CPU fallback.
//!
//! The fallback is a *typed answer*, not a silent substitution. A caller that
//! receives [`SdfSphereSolveOutcome::CpuFallback`] must run the CPU solve; the
//! counters make the substitution observable so a test or a stats surface can
//! assert it happened. Nothing here ever returns an empty or partial result set
//! on a fallback, and nothing here ever falls back on a caller mistake: a
//! budget breach, an invalid configuration or a bad input record is a hard
//! error on every route, because silently solving on the CPU after a caller
//! asked for an oversized batch would hide the bug.

use super::{
    encode_contacts, GpuSdfSphereSolve, SdfSphereSolveBudget, SdfSphereSolveConfig,
    SdfSphereSolveContact, SdfSphereSolveError, SdfSphereSolveResult,
};
use crate::gpu::GpuContext;

/// Why a solve was routed to the CPU.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfSphereSolveFallbackReason {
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

impl core::fmt::Display for SdfSphereSolveFallbackReason {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoAdapter => formatter.write_str("no GPU adapter is available"),
            Self::SoftwareAdapter => formatter.write_str("the only adapter is a software device"),
            Self::DeviceFault { stage } => write!(formatter, "the device faulted during {stage}"),
        }
    }
}

impl core::error::Error for SdfSphereSolveFallbackReason {}

/// Where a solve ran.
#[derive(Clone, Debug, PartialEq)]
pub enum SdfSphereSolveOutcome {
    /// The GPU solved the batch; `results` holds one record per contact.
    Gpu {
        /// One result per input contact, in input order.
        results: Vec<SdfSphereSolveResult>,
    },
    /// The caller must run its CPU solve; no result was produced.
    CpuFallback {
        /// Why the GPU was not used.
        reason: SdfSphereSolveFallbackReason,
    },
}

impl SdfSphereSolveOutcome {
    /// The GPU results, or an empty slice on a fallback.
    #[must_use]
    pub fn results(&self) -> &[SdfSphereSolveResult] {
        match self {
            Self::Gpu { results } => results,
            Self::CpuFallback { .. } => &[],
        }
    }

    /// Whether the solve was routed to the CPU.
    #[must_use]
    pub fn is_fallback(&self) -> bool {
        matches!(self, Self::CpuFallback { .. })
    }
}

/// Running counts of GPU solves and CPU fallbacks.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SdfSphereSolveCounters {
    /// Solves the GPU completed.
    pub gpu_solves: u64,
    /// Solves that were routed to the CPU.
    pub cpu_fallbacks: u64,
}

impl SdfSphereSolveCounters {
    /// Records one outcome.
    pub fn record(&mut self, outcome: &SdfSphereSolveOutcome) {
        match outcome {
            SdfSphereSolveOutcome::Gpu { .. } => {
                self.gpu_solves = self.gpu_solves.saturating_add(1);
            }
            SdfSphereSolveOutcome::CpuFallback { .. } => {
                self.cpu_fallbacks = self.cpu_fallbacks.saturating_add(1);
            }
        }
    }

    /// Every solve this counter has seen.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.gpu_solves.saturating_add(self.cpu_fallbacks)
    }
}

/// Solves one batch on the GPU, or reports that the CPU must solve it.
///
/// The four budgets are checked first, before the adapter is even inspected, so
/// an oversized batch fails the same way whether or not a GPU exists.
///
/// # Errors
///
/// Returns the budget variants of [`SdfSphereSolveBudget::admit`], and every
/// caller-mistake variant of [`SdfSphereSolveContact::encode`] and
/// [`GpuSdfSphereSolve::dispatch`]. None of those fall back.
pub fn solve_routed(
    context: Option<&GpuContext>,
    sphere_count: u32,
    contacts: &[SdfSphereSolveContact],
    config: &SdfSphereSolveConfig,
    budget: &SdfSphereSolveBudget,
    counters: &mut SdfSphereSolveCounters,
) -> Result<SdfSphereSolveOutcome, SdfSphereSolveError> {
    let contact_count =
        u32::try_from(contacts.len()).map_err(|_| SdfSphereSolveError::ArithmeticOverflow)?;
    budget.admit(sphere_count, contact_count)?;
    config
        .validate()
        .map_err(SdfSphereSolveError::InvalidConfig)?;
    // Validate and pack before choosing a route: a batch the kernel would
    // mis-solve is a caller bug on both routes, so it must not be absorbed by
    // the CPU path merely because no adapter is present.
    let records = encode_contacts(contacts)?;
    let Some(context) = context else {
        return Ok(fallback(counters, SdfSphereSolveFallbackReason::NoAdapter));
    };
    if !context.evidence().is_hardware() {
        return Ok(fallback(
            counters,
            SdfSphereSolveFallbackReason::SoftwareAdapter,
        ));
    }
    if contact_count == 0 {
        let outcome = SdfSphereSolveOutcome::Gpu {
            results: Vec::new(),
        };
        counters.record(&outcome);
        return Ok(outcome);
    }
    let stage = GpuSdfSphereSolve::new(context, contact_count, budget)?;
    match stage.dispatch_records(context, &records, config) {
        Ok(results) => {
            let outcome = SdfSphereSolveOutcome::Gpu { results };
            counters.record(&outcome);
            Ok(outcome)
        }
        Err(SdfSphereSolveError::DeviceFault { stage, .. }) => Ok(fallback(
            counters,
            SdfSphereSolveFallbackReason::DeviceFault { stage },
        )),
        Err(error) => Err(error),
    }
}

fn fallback(
    counters: &mut SdfSphereSolveCounters,
    reason: SdfSphereSolveFallbackReason,
) -> SdfSphereSolveOutcome {
    let outcome = SdfSphereSolveOutcome::CpuFallback { reason };
    counters.record(&outcome);
    outcome
}
