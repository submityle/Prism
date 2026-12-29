//! Per-view GI trace lifetime, budget and diagnostics.
//!
//! GI is a *per-view* quantity: each lighting camera traces the receiver
//! surface set its own visibility pass produced, owns its reservoir output, and
//! its composite reads only that output. Two cameras therefore cannot share one
//! hit stream: `LightingReceiverFootprints::NativeView` resolves exactly one
//! reference camera and the `surface_material_indices` contract admits one
//! material slot at most once per list, so the surface list is a single-view
//! visible set by construction. Sharing it would let a camera read indirect
//! light from geometry it cannot see, which is a different (and wrong)
//! lighting answer, not an optimisation.
//!
//! What is camera independent stays frame-global and is *not* duplicated:
//! the trace/candidate/evaluator pipelines, the resident packed BVH, and the
//! material snapshot proofs. The per-view split is exactly three things:
//!
//! * [`TraceViewSlot`] — hit output, host scratch, receiver footprints and the
//!   material proof cache for one `(camera, view revision)` key;
//! * one [`TraceUploadState`] inside [`LightingTraceGpu`] per view, holding that
//!   view's ray upload, bind groups and leased material resources;
//! * [`GiDiagnostics`] — what was requested, traced, reused, skipped by the
//!   budget, carried over from the previous frame and retired this frame.
//!
//! Lifetime answers, in the order the questions are asked:
//!
//! * **appear** — a new key allocates a slot and takes the first upload slot no
//!   live view owns; the hit output comes from the shared capacity pool.
//! * **disappear** — the slot is dropped this frame, its hit output returns to
//!   the pool (never destroyed while a recorded graph still pins it) and its
//!   upload slot becomes claimable again. `retired_this_frame` counts it.
//! * **revision change** — the key changes, so the old slot retires and the new
//!   one starts cold: a resized or reprojected view must not read the previous
//!   frame's hit stream.
//! * **reuse** — an unchanged key keeps its slot and its upload state, so no
//!   buffer, bind group or material lease is rebuilt.
//!
//! Why a key and not a pool generation: the caller already has a stable camera
//! entity, and the view revision is the only other input that changes the
//! meaning of a hit stream. A generation counter with no external key would
//! have to be guessed from buffer identity, which cannot express "the same
//! camera was resized".

use super::*;
use prism_ecs::prelude::Entity;

/// Bounded identity of one traced view.
///
/// `camera` is the camera entity whose view produced the receiver surface set;
/// `None` is the implicit single-view frame used by callers that have no camera
/// identity. `revision` is the host-visible view revision (target extent,
/// projection or hazard generation): any change invalidates the previous hit
/// stream and reservoir output for that camera.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct GiViewKey {
    /// Camera entity this view belongs to, or `None` for an implicit view.
    pub camera: Option<Entity>,
    /// Host-visible revision of that camera's view.
    pub revision: u64,
}

impl GiViewKey {
    /// The implicit single-view key used by the legacy one-view callers.
    pub const IMPLICIT: Self = Self {
        camera: None,
        revision: 0,
    };

    /// Builds a key for one camera at one view revision.
    #[must_use]
    pub const fn new(camera: Entity, revision: u64) -> Self {
        Self {
            camera: Some(camera),
            revision,
        }
    }
}

/// How many views one frame may trace, and how many rays they may spend.
///
/// The default view ceiling is four because that is the widest split-screen
/// arrangement the frame graph composes today (one window camera per target
/// region); a fifth view is skipped with an explicit diagnostic rather than
/// silently multiplying the trace cost. The ray ceiling is the per-view host
/// budget ([`MAX_HOST_TRACE_RAYS`]) times the view ceiling, so a degenerate
/// frame cannot spend more trace work than the same four views each running at
/// their full individual bound. Hit-output residency follows the same bound:
/// each view reserves at most [`HOST_TRACE_OUTPUT_BYTES`] (11.5 MB at 65 536
/// rays), so the ceiling also caps per-frame trace memory at four times that.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GiViewBudget {
    /// Maximum number of views that may record a trace dispatch this frame.
    pub max_views: usize,
    /// Maximum total rays (`surfaces * rays_per_surface`) across all views.
    pub max_rays: u32,
}

impl Default for GiViewBudget {
    fn default() -> Self {
        Self {
            max_views: MAX_TRACED_VIEWS,
            max_rays: MAX_TRACED_RAYS_PER_FRAME,
        }
    }
}

/// Default view ceiling; see [`GiViewBudget`].
pub const MAX_TRACED_VIEWS: usize = 4;

/// Default per-frame ray ceiling; see [`GiViewBudget`].
pub const MAX_TRACED_RAYS_PER_FRAME: u32 = MAX_HOST_TRACE_RAYS as u32 * MAX_TRACED_VIEWS as u32;

/// Which budget bound refused a view.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GiViewBudgetLimit {
    /// The frame already traced [`GiViewBudget::max_views`] views.
    ViewCount,
    /// The frame's next trace would exceed [`GiViewBudget::max_rays`].
    RayCount,
}

/// What happened to one requested view this frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GiViewOutcome {
    /// The view recorded its own trace dispatch.
    Traced {
        /// Rays generated for this view.
        rays: u32,
        /// Whether the per-view slot was carried over from an earlier frame.
        slot_reused: bool,
    },
    /// An earlier view in the same frame had the same key, so this view must
    /// read the same hit stream instead of paying for a second dispatch.
    Reused,
    /// The budget refused this view; the reason names the exhausted bound.
    SkippedBudget(GiViewBudgetLimit),
    /// The view was admitted but preparation failed; nothing was dispatched.
    Failed(TracePreparationError),
    /// The view was admitted but had no work (no scene, no surfaces).
    Idle(TracePreparationStatus),
}

/// One requested view and its outcome.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GiViewDiagnostic {
    /// Key of the requested view.
    pub key: GiViewKey,
    /// What happened to it.
    pub outcome: GiViewOutcome,
}

/// Per-frame GI view counters.
///
/// The invariants the diagnostics promise (and the tests pin):
///
/// ```text
/// views_requested = views_traced + views_reused + views_skipped_budget
///                   + failed + idle
/// ```
///
/// `views_slot_reused` and `retired_this_frame` describe resource lifetime, not
/// dispatch count: a traced view may also have reused its previous slot.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct GiDiagnostics {
    /// Views the frame asked for.
    pub views_requested: u32,
    /// Views that recorded their own trace dispatch.
    pub views_traced: u32,
    /// Views that read an earlier same-key view's trace instead of dispatching.
    pub views_reused: u32,
    /// Views refused by [`GiViewBudget`].
    pub views_skipped_budget: u32,
    /// Traced views whose slot survived from a previous frame.
    pub views_slot_reused: u32,
    /// Views whose key was absent from this frame and were released.
    pub retired_this_frame: u32,
    /// Total rays generated across traced views.
    pub traced_rays: u32,
    /// Budget this frame ran under.
    pub budget: GiViewBudget,
    /// Per-view detail in request order.
    pub views: Vec<GiViewDiagnostic>,
}

impl GiDiagnostics {
    fn push(&mut self, key: GiViewKey, outcome: GiViewOutcome) {
        self.views.push(GiViewDiagnostic { key, outcome });
    }

    /// Number of requested views that neither traced nor reused a trace.
    #[must_use]
    pub fn views_without_trace(&self) -> u32 {
        self.views_skipped_budget
            + self
                .views
                .iter()
                .filter(|view| {
                    matches!(
                        view.outcome,
                        GiViewOutcome::Failed(_) | GiViewOutcome::Idle(_)
                    )
                })
                .count() as u32
    }

    /// The first view that was refused or failed, for one-line frame reports.
    #[must_use]
    pub fn first_degradation(&self) -> Option<GiViewDiagnostic> {
        self.views.iter().copied().find(|view| {
            !matches!(
                view.outcome,
                GiViewOutcome::Traced { .. } | GiViewOutcome::Reused
            )
        })
    }
}

/// One view's trace request for the current frame.
pub struct GiViewRequest<'a> {
    /// Stable identity of this view.
    pub key: GiViewKey,
    /// Packed scene and receiver contract for this view, if the host supplied
    /// one. `None` keeps the frame on the direct-only path for this view.
    pub input: Option<&'a crate::LightingTraceSceneInput>,
    /// Receiver surfaces this view's visibility pass produced, in canonical
    /// order.
    pub surfaces: &'a [crate::LightingSurfaceInput],
    /// This view's GI candidate/reservoir target, when the plan runs the
    /// candidate build.
    pub candidate_target: Option<LightingGiCandidateTarget>,
    /// Receiver-view resolution for this view's own camera.
    pub receiver_context: Option<LightingReceiverContext<'a>>,
}

/// One frame of per-view trace work.
pub struct GiFrameInput<'a> {
    /// Views in composition order.
    pub views: &'a [GiViewRequest<'a>],
    /// Monotonic frame index used by ray selection hashing.
    pub frame_index: u64,
    /// Render device generation; a change retires every view slot.
    pub device_generation: u64,
    /// Device that owns this frame's trace resources.
    pub device: Arc<dyn RenderDevice + Send + Sync>,
    /// Queue the caller will submit the recorded graph on.
    pub queue: &'a dyn RenderQueue,
    /// Material snapshot evaluator shared by every view.
    pub material_evaluator: Option<NativeGiMaterialEvaluatorInput<'a>>,
    /// Explicit budget; [`GiViewBudget::default`] when the caller has no
    /// reason to narrow it.
    pub budget: GiViewBudget,
}

/// One view's recorded trace, in request order.
pub struct GiViewTrace {
    /// Key of the view.
    pub key: GiViewKey,
    /// Outcome, including budget/validation refusals.
    pub outcome: GiViewOutcome,
    /// Recorded trace graph for this view, present only for
    /// [`GiViewOutcome::Traced`].
    pub recorder: Option<TraceGraphRecorder>,
}

/// One frame's per-view traces plus their diagnostics.
pub struct GiFrameTrace {
    /// One entry per requested view, in request order.
    pub views: Vec<GiViewTrace>,
    /// Counters describing the same frame.
    pub diagnostics: GiDiagnostics,
}

impl GiFrameTrace {
    /// The recorded trace for `key`, if that view traced this frame.
    #[must_use]
    pub fn recorder(&self, key: GiViewKey) -> Option<&TraceGraphRecorder> {
        self.views
            .iter()
            .find(|view| view.key == key)
            .and_then(|view| view.recorder.as_ref())
    }
}

/// Per-view hit output, host scratch and receiver/material caches.
///
/// One slot per `(camera, view revision)`; the pipelines, packed BVH and
/// material snapshot it uses are frame-global. A slot outlives frames and is
/// only retired when its key disappears or the device generation changes.
#[derive(Default)]
pub(super) struct TraceViewSlot {
    /// Identity of the view this slot serves.
    pub(super) key: GiViewKey,
    /// Hit output stream the recorded trace writes and the GI composite reads.
    pub(super) output: Option<Arc<TraceOutputBuffer>>,
    /// Which upload slot inside [`LightingTraceGpu`] this view owns.
    pub(super) upload_slot: usize,
    /// Whether this slot has ever completed a preparation.
    pub(super) prepared: bool,
    /// Last frame index this slot prepared, for diagnostics and reuse tests.
    pub(super) last_frame: Option<u64>,
    pub(super) surface_id_scratch: Vec<u64>,
    pub(super) ray_scratch: Vec<TraceRay>,
    pub(super) raygen_scratch: Vec<GiRay>,
    pub(super) receiver_footprints: ReceiverFootprintCache,
    pub(super) material_proof_scratch: Vec<LightingMaterialProof>,
    pub(super) material_proof_identity: Option<(usize, usize, usize, u64)>,
}

impl LightingTraceState {
    /// Per-frame GI view counters for the most recent [`Self::prepare_views`].
    #[must_use]
    pub fn gi_diagnostics(&self) -> &GiDiagnostics {
        &self.diagnostics
    }

    /// Number of live per-view trace slots.
    #[must_use]
    pub fn trace_view_slots(&self) -> usize {
        self.views.len()
    }

    /// Prepares one trace batch for every requested view.
    ///
    /// Views are prepared in request order so that a deterministic budget cut
    /// always refuses the last composed views first. Every requested view gets
    /// exactly one [`GiViewOutcome`]; nothing is skipped silently.
    pub fn prepare_views(&mut self, frame: GiFrameInput<'_>) -> GiFrameTrace {
        // A device-generation change invalidates every trace/candidate object,
        // even when this frame has no trace input, so it runs before any early
        // return: recovery must not retain the previous device's resources.
        self.gi_feedback = None;
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.retire_idle_input_leases();
        }
        if self.generation != Some(frame.device_generation) {
            self.gpu = None;
            self.views.clear();
            self.output_pool.clear();
            self.generation = Some(frame.device_generation);
        }

        let mut diagnostics = GiDiagnostics {
            budget: frame.budget,
            ..GiDiagnostics::default()
        };
        diagnostics.views_requested = u32::try_from(frame.views.len()).unwrap_or(u32::MAX);
        diagnostics.views.reserve(frame.views.len());

        let requested: Vec<GiViewKey> = frame.views.iter().map(|view| view.key).collect();
        diagnostics.retired_this_frame = self.retire_absent_views(&requested);

        let mut traces = Vec::with_capacity(frame.views.len());
        let mut traced_views = 0usize;
        let mut traced_rays = 0u32;
        // A frame with no views leaves the previous status alone: the trace
        // state must keep reporting the last real failure instead of decaying
        // to Disabled just because nothing was requested.
        let mut last_status = self.status;

        for request in frame.views {
            let key = request.key;
            // A duplicate key in the same frame already produced this hit
            // stream: read it instead of paying a second dispatch.
            if traces
                .iter()
                .any(|view: &GiViewTrace| view.key == key && view.recorder.is_some())
            {
                diagnostics.views_reused += 1;
                diagnostics.push(key, GiViewOutcome::Reused);
                traces.push(GiViewTrace {
                    key,
                    outcome: GiViewOutcome::Reused,
                    recorder: None,
                });
                continue;
            }
            let rays = request
                .surfaces
                .len()
                .saturating_mul(request.input.map_or(0, |input| input.rays_per_surface as usize));
            let rays = u32::try_from(rays).unwrap_or(u32::MAX);
            if traced_views >= frame.budget.max_views {
                diagnostics.views_skipped_budget += 1;
                diagnostics.push(key, GiViewOutcome::SkippedBudget(GiViewBudgetLimit::ViewCount));
                traces.push(GiViewTrace {
                    key,
                    outcome: GiViewOutcome::SkippedBudget(GiViewBudgetLimit::ViewCount),
                    recorder: None,
                });
                continue;
            }
            if traced_rays.saturating_add(rays) > frame.budget.max_rays {
                diagnostics.views_skipped_budget += 1;
                diagnostics.push(key, GiViewOutcome::SkippedBudget(GiViewBudgetLimit::RayCount));
                traces.push(GiViewTrace {
                    key,
                    outcome: GiViewOutcome::SkippedBudget(GiViewBudgetLimit::RayCount),
                    recorder: None,
                });
                continue;
            }

            let (index, slot_reused) = match self.view_index(key) {
                Some(index) => (index, true),
                None => {
                    let slot = TraceViewSlot {
                        key,
                        upload_slot: self.free_upload_slot(),
                        ..TraceViewSlot::default()
                    };
                    self.views.push(slot);
                    (self.views.len() - 1, false)
                }
            };
            let mut slot = core::mem::take(&mut self.views[index]);
            let recorder = self.prepare_view(
                &mut slot,
                request.input,
                request.surfaces,
                frame.frame_index,
                frame.device_generation,
                Arc::clone(&frame.device),
                frame.queue,
                request.candidate_target,
                frame.material_evaluator.clone(),
                request.receiver_context,
            );
            slot.last_frame = Some(frame.frame_index);
            self.views[index] = slot;
            last_status = self.status;

            // The budget counts attempted work, not successes, so a frame of
            // failing views cannot spin through an unbounded surface set.
            traced_views += 1;
            let (outcome, recorder) = if let Some(recorder) = recorder {
                traced_rays = traced_rays.saturating_add(rays);
                diagnostics.views_traced += 1;
                diagnostics.traced_rays = traced_rays;
                if slot_reused {
                    diagnostics.views_slot_reused += 1;
                }
                (GiViewOutcome::Traced { rays, slot_reused }, Some(recorder))
            } else {
                let outcome = match self.status {
                    TracePreparationStatus::Failed(error) => GiViewOutcome::Failed(error),
                    status => GiViewOutcome::Idle(status),
                };
                (outcome, None)
            };
            diagnostics.push(key, outcome);
            traces.push(GiViewTrace {
                key,
                outcome,
                recorder,
            });
        }
        self.status = if diagnostics.views_traced != 0 {
            TracePreparationStatus::Prepared {
                rays: diagnostics.traced_rays,
                frame_index: frame.frame_index,
            }
        } else if let Some(GiViewDiagnostic {
            outcome: GiViewOutcome::Failed(error),
            ..
        }) = diagnostics.first_degradation()
        {
            TracePreparationStatus::Failed(error)
        } else {
            last_status
        };
        // GI viewport feedback is a single frame-global region: every traced
        // view samples the same secondary table, so the first admitted trace
        // publishes it. Without this the VT fine page demand never sees a GI
        // sample and the frame silently stalls on coarse residency.
        self.gi_feedback = traces.iter().find_map(|view| {
            view.recorder.as_ref().and_then(|recorder| {
                gi_feedback::GiFeedbackPublication::new(
                    recorder.clone(),
                    Arc::clone(&frame.device),
                    frame.frame_index,
                    frame.device_generation,
                )
                .map(Arc::new)
            })
        });
        self.diagnostics = diagnostics;
        GiFrameTrace {
            diagnostics: self.diagnostics.clone(),
            views: traces,
        }
    }

    pub(super) fn view_index(&self, key: GiViewKey) -> Option<usize> {
        self.views.iter().position(|slot| slot.key == key)
    }

    pub(super) fn free_upload_slot(&self) -> usize {
        let mut index = 0;
        while self.views.iter().any(|slot| slot.upload_slot == index) {
            index += 1;
        }
        index
    }

    /// Releases every slot whose key this frame did not request.
    ///
    /// A hit output still pinned by a recorded or submitted graph returns to
    /// the shared capacity pool instead of being destroyed, exactly like the
    /// single-view recycling path.
    fn retire_absent_views(&mut self, requested: &[GiViewKey]) -> u32 {
        let mut retired = 0;
        let mut index = 0;
        while index < self.views.len() {
            if requested.contains(&self.views[index].key) {
                index += 1;
                continue;
            }
            let slot = self.views.swap_remove(index);
            if let Some(output) = slot.output {
                if Arc::strong_count(&output) > 1 {
                    self.output_pool.push(output);
                }
            }
            retired += 1;
        }
        retired
    }
}
