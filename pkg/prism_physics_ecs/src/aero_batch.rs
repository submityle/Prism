//! Caller-owned batched aero authority for the fixed-step schedule.
//!
//! # What this resource changes
//!
//! Inserting [`AeroBatchResource`] makes [`crate::sync::step`] drive the aero
//! pass with one [`prism_physics_core::aero::step_aero_batch`] call per XPBD
//! substep instead of the core's per-body scalar pass. The core stepper sets
//! [`prism_physics_core::aero::AeroPassAuthority::Batched`], which turns the
//! scalar pass into a no-op for that substep, so a body is never injected
//! twice. Removing the resource restores the scalar pass on the next tick: one
//! code path, one authority switch, no duplicate wiring.
//!
//! # Schedule placement (load-bearing)
//!
//! The batch runs inside [`crate::PhysicsSystems::Step`], in the substep loop
//! of [`crate::sync::step`], at these boundaries:
//!
//! * **after** [`crate::SyncStage::Composition`] (`field::reconcile`) has
//!   published every authored aero model and its composition epoch, and after
//!   [`crate::SyncStage::Merge`] has reduced assembled proxies,
//! * **after** the persistent ECS [`crate::ExternalForce`] components and grab
//!   drives for that substep are queued, so the aero added-mass term sees the
//!   same pending load the scalar pass sees,
//! * **before** the solver's `prepare_external_substep`, which is what
//!   consumes the queued loads and integrates them exactly once.
//!
//! The placement is pinned by three mechanisms rather than by this comment:
//!
//! 1. `PhysicsSystems::SYNC_PRECEDES_STEP`, a compile-time rank assertion
//!    (mirroring [`crate::SyncStage::COMPOSITION_PRECEDES_MERGE`]).
//! 2. `crate::sync::step` verifies the composition epoch published by
//!    `field::reconcile` equals the tick it is about to simulate, and refuses
//!    that tick when it does not. Reordering the schedule therefore fails the
//!    first tick it runs instead of sampling models from another tick.
//! 3. The integration tests in `tests/aero_batch.rs` step through the real
//!    fixed-step schedule.
//!
//! The runtime check runs **before** `sync::step` takes ownership of any
//! resource, and it never panics. A violated epoch therefore cannot lose
//! [`AeroBatchResource`] or its wakes: the tick is refused with
//! [`AeroBatchIssue::StaleComposition`] and
//! [`crate::PhysicsIssue::AeroCompositionMismatch`],
//! [`crate::PhysicsWorldResource`] keeps every bit it had, and the next tick
//! runs again. The compile-time
//! assertion is the tripwire for a statically wrong schedule; this check is the
//! backstop for one that is only wrong at run time, such as a system that
//! re-publishes diagnostics after composition.
//!
//! # No silent fallback
//!
//! A sampler error, a device-acquisition failure or a refused scene install
//! never degrades to scalar sampling for that tick. The rejected substep is
//! rolled back through [`crate::sync::StepScratch`], the typed reason is
//! published in [`AeroBatchDiagnostics::error`] and in
//! [`crate::PhysicsDiagnostics::issues`], and the remaining substeps of the
//! tick do not run.
//!
//! # Host-sync accounting
//!
//! The batched shape lets a device sampler serve the whole world with one
//! dispatch and one readback, so [`AeroBatchDiagnostics::host_syncs`] is
//! `O(1)` in body count. The reference CPU sampler reports zero by
//! construction. Both the per-tick and the cumulative counters are published.

use std::fmt;

use prism_ecs::prelude::Resource;
use prism_physics_core::aero::{AeroBatchError, AeroFlowBatch, SampledFlow, WakeSource, WindField};

use crate::Vec3;

/// The one reason a batched aero substep was refused, with the sampler error
/// erased into a stable, comparable shape.
///
/// A boxed `dyn Error` cannot be stored here: [`AeroBatchDiagnostics`] stays
/// `Clone + PartialEq + Eq` like the other physics diagnostics, and the core
/// GPU error types implement `Debug` but not `Display`/`Error`. The sampler
/// name plus the `Debug` rendering of its error keeps the diagnostic typed,
/// attributable and comparable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AeroSamplerError {
    /// Stable label of the sampler that failed (its type name).
    pub sampler: &'static str,
    /// `Debug` rendering of the sampler's own error.
    pub detail: String,
}

impl fmt::Display for AeroSamplerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "aero sampler `{}` failed: {}", self.sampler, self.detail)
    }
}

/// Type-erased, object-safe view over one batched flow sampler.
///
/// Implemented for every [`AeroFlowBatch`] whose error implements `Debug` via
/// [`AeroBatchResource::new`], and for a boxed trait object through
/// [`AeroBatchResource::from_boxed`]. The blanket adapter stays private so the
/// public surface is one trait instead of a generic wrapper users must name.
pub trait AeroBatchSampler: Send + Sync + 'static {
    /// Stable label used by diagnostics and by [`AeroSamplerError`].
    fn label(&self) -> &'static str;

    /// Samples every probe against one immutable flow snapshot.
    ///
    /// # Errors
    ///
    /// Returns the sampler's own failure, unchanged except for the label.
    fn sample_batch(
        &mut self,
        flow: &WindField,
        time: f32,
        probes: &[Vec3],
    ) -> Result<Vec<SampledFlow>, AeroSamplerError>;

    /// Cumulative host synchronizations (device wait plus readback).
    fn host_syncs(&self) -> u64;

    /// Cumulative device dispatches.
    fn dispatches(&self) -> u64;
}

/// One sampler failed; kept for adapters that only have an error value.
struct SamplerAdapter<S>(S);

impl<S> AeroBatchSampler for SamplerAdapter<S>
where
    S: AeroFlowBatch + Send + Sync + 'static,
    S::Error: fmt::Debug,
{
    fn label(&self) -> &'static str {
        sampler_label::<S>()
    }

    fn sample_batch(
        &mut self,
        flow: &WindField,
        time: f32,
        probes: &[Vec3],
    ) -> Result<Vec<SampledFlow>, AeroSamplerError> {
        self.0
            .sample(flow, time, probes)
            .map_err(|error| AeroSamplerError {
                sampler: sampler_label::<S>(),
                detail: format!("{error:?}"),
            })
    }

    fn host_syncs(&self) -> u64 {
        self.0.host_syncs()
    }

    fn dispatches(&self) -> u64 {
        self.0.dispatches()
    }
}

/// The core stepper accepts any [`AeroFlowBatch`], including this erased one.
impl AeroFlowBatch for dyn AeroBatchSampler {
    type Error = AeroSamplerError;

    fn sample(
        &mut self,
        flow: &WindField,
        time: f32,
        probes: &[Vec3],
    ) -> Result<Vec<SampledFlow>, Self::Error> {
        self.sample_batch(flow, time, probes)
    }

    fn host_syncs(&self) -> u64 {
        AeroBatchSampler::host_syncs(self)
    }

    fn dispatches(&self) -> u64 {
        AeroBatchSampler::dispatches(self)
    }
}

fn sampler_label<S>() -> &'static str {
    let name = core::any::type_name::<S>();
    match name.rsplit("::").next() {
        Some(short) if !short.is_empty() => short,
        // `type_name` is always a path; the fallback keeps the label static.
        _ => "aero-sampler",
    }
}

/// Caller-owned batched aero authority.
///
/// Insert it before a fixed tick to sample aero through `sampler` on every
/// XPBD substep; remove it to return to the core scalar pass. The physics
/// plugin never installs it, never acquires a device for it, and never
/// substitutes a CPU sampler for a failed one.
///
/// # Example
///
/// ```
/// # use prism_physics_ecs::aero_batch::AeroBatchResource;
/// # use prism_physics_ecs::core::aero::CpuFlowBatch;
/// let resource = AeroBatchResource::new(CpuFlowBatch::new());
/// assert_eq!(resource.label(), "CpuFlowBatch");
/// ```
#[derive(Resource)]
pub struct AeroBatchResource {
    sampler: Box<dyn AeroBatchSampler>,
    wakes: Vec<WakeSource>,
}

impl AeroBatchResource {
    /// Wraps one batched sampler. The sampler's error only needs `Debug`.
    #[must_use]
    pub fn new<S>(sampler: S) -> Self
    where
        S: AeroFlowBatch + Send + Sync + 'static,
        S::Error: fmt::Debug,
    {
        Self::from_boxed(Box::new(SamplerAdapter(sampler)))
    }

    /// Wraps an already-erased sampler.
    #[must_use]
    pub fn from_boxed(sampler: Box<dyn AeroBatchSampler>) -> Self {
        Self {
            sampler,
            wakes: Vec::new(),
        }
    }

    /// Adds the scene-level wake sources sampled with every batch.
    ///
    /// [`WakeSource::Fixed`] entries are already part of the world field and
    /// are ignored by the core stepper; [`WakeSource::Trailing`] emitters are
    /// evaluated per step, exactly like [`prism_physics_core::aero::AeroScene`].
    #[must_use]
    pub fn with_wakes(mut self, wakes: impl Into<Vec<WakeSource>>) -> Self {
        self.wakes = wakes.into();
        self
    }

    /// Replaces the wake list without rebuilding the resource.
    pub fn set_wakes(&mut self, wakes: impl Into<Vec<WakeSource>>) {
        self.wakes = wakes.into();
    }

    /// The scene-level wake sources driven through this resource.
    #[must_use]
    pub fn wakes(&self) -> &[WakeSource] {
        &self.wakes
    }

    /// Stable label of the installed sampler.
    #[must_use]
    pub fn label(&self) -> &'static str {
        self.sampler.label()
    }

    /// Read-only view of the sampler, for counters and device queries.
    #[must_use]
    pub fn sampler(&self) -> &dyn AeroBatchSampler {
        &*self.sampler
    }

    /// Mutable view of the sampler, for external reconfiguration.
    #[must_use]
    pub fn sampler_mut(&mut self) -> &mut dyn AeroBatchSampler {
        &mut *self.sampler
    }

    /// Wakes and sampler as disjoint borrows, for one stepper call.
    #[must_use]
    pub fn parts_mut(&mut self) -> (&[WakeSource], &mut dyn AeroBatchSampler) {
        (&self.wakes, &mut *self.sampler)
    }

    /// Cumulative host synchronizations reported by the sampler.
    #[must_use]
    pub fn host_syncs(&self) -> u64 {
        self.sampler.host_syncs()
    }

    /// Cumulative device dispatches reported by the sampler.
    #[must_use]
    pub fn dispatches(&self) -> u64 {
        self.sampler.dispatches()
    }

    /// Consumes the resource and returns the sampler, e.g. to reuse a device.
    #[must_use]
    pub fn into_sampler(self) -> Box<dyn AeroBatchSampler> {
        self.sampler
    }
}

/// Typed reason a batched aero substep was refused, independent of the
/// sampler's error type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AeroBatchIssue {
    /// The substep duration was non-finite or non-positive.
    InvalidTimeStep,
    /// The sampler did not return one record per probe.
    SampleCountMismatch {
        /// Probes submitted.
        expected: usize,
        /// Records returned.
        actual: usize,
    },
    /// The sampler returned a non-finite sample.
    NonFiniteSample {
        /// Probe index of the first non-finite record.
        probe: usize,
    },
    /// The sampler reported its own failure.
    Sampler {
        /// Label of the sampler that failed.
        sampler: &'static str,
        /// `Debug` rendering of its error.
        detail: String,
    },
    /// The aero composition the batch would sample was published for a
    /// different fixed tick, so the tick never reached the substep loop.
    StaleComposition {
        /// Epoch published by `field::reconcile`, `None` when composition never
        /// ran this tick.
        published: Option<u64>,
        /// Tick the step was about to simulate.
        tick: u64,
    },
}

impl AeroBatchIssue {
    /// Erases the core stepper's error type into this diagnostic enum.
    #[must_use]
    pub fn from_batch_error(error: AeroBatchError<AeroSamplerError>) -> Self {
        match error {
            AeroBatchError::InvalidTimeStep => Self::InvalidTimeStep,
            AeroBatchError::SampleCountMismatch { expected, actual } => {
                Self::SampleCountMismatch { expected, actual }
            }
            AeroBatchError::NonFiniteSample { probe } => Self::NonFiniteSample { probe },
            AeroBatchError::Sampler(error) => Self::Sampler {
                sampler: error.sampler,
                detail: error.detail,
            },
        }
    }
}

/// One refused batched aero substep.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AeroBatchFailure {
    /// Successfully committed substeps of the tick before the refusal.
    pub completed_substeps: u32,
    /// Why the substep was refused.
    pub issue: AeroBatchIssue,
}

/// Latest fixed tick's batched aero status.
///
/// Reset on every attempted tick, including ticks without a sampler and
/// invalid-configuration ticks, so the counters never describe a stale
/// authority. Accepted time is published in
/// [`crate::PhysicsDiagnostics::simulated_dt`].
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub struct AeroBatchDiagnostics {
    /// Same attempted fixed tick as [`crate::PhysicsDiagnostics::tick`].
    pub tick: u64,
    /// Whether a batched sampler was installed for this tick.
    pub active: bool,
    /// Label of the installed sampler, if any.
    pub sampler: Option<&'static str>,
    /// Configured number of substeps requested for this tick.
    pub requested_substeps: u32,
    /// Substeps whose batched sample committed before integration.
    pub completed_substeps: u32,
    /// Batched sampler passes performed on this tick (one per committed
    /// substep with at least one registered aero body).
    pub batches: u32,
    /// Registered aero bodies visited across this tick's passes.
    pub bodies: u64,
    /// Probes sampled across this tick's passes.
    pub probes: u64,
    /// Host synchronizations performed on this tick. `O(1)` in body count.
    pub host_syncs: u64,
    /// Device dispatches performed on this tick.
    pub dispatches: u64,
    /// Cumulative host synchronizations reported by the installed sampler.
    /// Zero when no sampler is installed.
    pub cumulative_host_syncs: u64,
    /// Cumulative device dispatches reported by the installed sampler.
    pub cumulative_dispatches: u64,
    /// Whether the world is left with
    /// [`prism_physics_core::aero::AeroPassAuthority::Batched`].
    pub batched_authority: bool,
    /// Refusal reason, absent when every requested substep committed.
    pub error: Option<AeroBatchFailure>,
}

/// Typed refusal when the composition the batch would sample does not belong to
/// `tick`, or `None` when it does.
///
/// Called by [`crate::sync::step`] *before* it takes [`AeroBatchResource`] out
/// of the world, so a reordered schedule refuses the tick with the sampler and
/// its wakes still installed. Refusing is deliberate instead of panicking: a
/// diagnostic that damages state is not acceptable, and the panic-free form
/// keeps [`crate::PhysicsSystems::SYNC_PRECEDES_STEP`] as the single tripwire
/// for a statically wrong schedule.
pub(crate) fn stale_composition(published: Option<u64>, tick: u64) -> Option<AeroBatchIssue> {
    match published {
        Some(published) if published == tick => None,
        published => Some(AeroBatchIssue::StaleComposition { published, tick }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composition_epoch_guard_accepts_the_same_tick() {
        assert_eq!(stale_composition(Some(7), 7), None);
    }

    #[test]
    fn composition_epoch_guard_refuses_an_older_epoch() {
        assert_eq!(
            stale_composition(Some(6), 7),
            Some(AeroBatchIssue::StaleComposition {
                published: Some(6),
                tick: 7,
            })
        );
    }

    #[test]
    fn composition_epoch_guard_refuses_an_unpublished_composition() {
        assert_eq!(
            stale_composition(None, 7),
            Some(AeroBatchIssue::StaleComposition {
                published: None,
                tick: 7,
            })
        );
    }

    #[test]
    fn sampler_adapter_labels_and_forwards_counters() {
        let mut resource = AeroBatchResource::new(prism_physics_core::aero::CpuFlowBatch::new());
        assert_eq!(resource.label(), "CpuFlowBatch");
        resource.set_wakes(Vec::new());
        assert!(resource.wakes().is_empty());
        assert_eq!(resource.sampler_mut().label(), "CpuFlowBatch");
        let (wakes, sampler) = resource.parts_mut();
        assert!(wakes.is_empty(), "the default resource publishes no wakes");
        sampler
            .sample_batch(&WindField::default(), 0.0, &[Vec3::ZERO])
            .expect("CPU sampler is infallible");
        assert_eq!(resource.host_syncs(), 0);
        assert_eq!(resource.dispatches(), 0);
        // The sampler survives a resource round trip, so an owner can swap the
        // backend between ticks without losing its counters.
        let swapped = AeroBatchResource::from_boxed(resource.into_sampler());
        assert_eq!(swapped.label(), "CpuFlowBatch");
    }

    #[test]
    fn batch_issue_erases_the_sampler_error() {
        let issue = AeroBatchIssue::from_batch_error(AeroBatchError::Sampler(
            AeroSamplerError {
                sampler: "Device",
                detail: "lost".to_owned(),
            },
        ));
        assert_eq!(
            issue,
            AeroBatchIssue::Sampler {
                sampler: "Device",
                detail: "lost".to_owned(),
            }
        );
    }
}
