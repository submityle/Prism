//! Per-view froxel storage volumes for the volumetric-fog passes and the
//! per-frame immediate blocks the passes upload.
//!
//! The fog runs three chained compute passes over a view-frustum-fitted 3D grid:
//! **scatter** writes each froxel's source radiance + slice thickness and its
//! extinction, **integrate** reads those back and marches each column
//! front-to-back into the integrated in-scattering + transmittance volumes, then
//! **apply** resolves the fog per screen pixel and composites it over the lit
//! scene colour into a full-res target the dispatch blits back over
//! `scene_color`. That needs four `rgba16float` 3D storage textures plus one
//! `rgba16float` full-res 2D composite target per view:
//!
//! * `froxel_scattering` — rgb = source radiance (`in_scatter + emissive`),
//!   a = slice thickness (scatter writes, integrate reads);
//! * `froxel_extinction` — rgb = `sigma_t` (scatter writes, integrate reads);
//! * `integrated_scattering` — rgb = camera-to-slice accumulated in-scattering
//!   (integrate writes, apply samples);
//! * `integrated_transmittance` — rgb = camera-to-slice transmittance
//!   (integrate writes, apply samples); and
//! * `fog_applied` — rgb = the lit scene colour with the fog composited over it
//!   (apply writes, the dispatch copies back over `scene_color`).
//!
//! The four 3D volumes carry `STORAGE_BINDING | TEXTURE_BINDING` (the scatter
//! volumes are written as storage by scatter and read as textures by integrate;
//! the integrated volumes are written by integrate and sampled by apply). The
//! 2D `fog_applied` target carries `STORAGE_BINDING | COPY_SRC` (apply writes it
//! as storage, then the dispatch copies it back over `scene_color`). Everything
//! is cached across frames keyed by [`RetainedViewEntity`], reallocated only
//! when the froxel grid dimensions or the framebuffer size change, so a
//! steady-state camera never churns GPU allocations — mirroring
//! [`super::super::virtual_shadow`]'s per-view receiver-buffer cache.

use bevy_ecs::prelude::*;
use bevy_math::{UVec2, UVec3};
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::{
    camera::ExtractedCamera,
    render_resource::{
        Extent3d, Texture, TextureDescriptor, TextureDimension, TextureUsages, TextureView,
        TextureViewDescriptor,
    },
    renderer::RenderDevice,
    view::{ExtractedView, RetainedViewEntity},
};

use super::super::resources::SCENE_COLOR_FORMAT;
use super::abi::{
    GpuVolumetricsApplyParams, GpuVolumetricsIntegrateParams, GpuVolumetricsScatterParams,
};
use super::pipeline::VOLUMETRICS_FROXEL_FORMAT;
use super::settings::PrismVolumetricsSettings;

use crate::completion::GpuCompletionTracker;

/// Coarse result of the current view's volumetric pass attempt.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum VolumetricsPassPhase {
    #[default]
    Idle,
    Skipped,
    Recorded,
    Failed,
}

/// Why a volumetric pass did not record a complete SceneFabric slice.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum VolumetricsPassFailure {
    PipelineUnavailable,
    InvalidGrid,
    MissingSceneInputs,
    MissingSceneRhi,
    SceneFabricPrepare,
}

/// Queue/lifecycle evidence for the most recently recorded volumetric frame.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum VolumetricsQueueState {
    #[default]
    Idle,
    PendingHostSubmission,
    SubmittedPendingCompletion,
    Completed,
}

/// Queryable status for volumetrics preparation, recording, submission, and
/// completion. The expected submission value is the next host-queue tracking
/// value at record time; it becomes evidence only when the existing Finish
/// schedule advances the tracker and later observes its completion callback.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct VolumetricsPassStatus {
    frame: u64,
    phase: VolumetricsPassPhase,
    queue: VolumetricsQueueState,
    attempted_views: u32,
    recorded_views: u32,
    skipped_views: u32,
    failed_views: u32,
    failure: Option<VolumetricsPassFailure>,
    error: Option<String>,
    expected_submission: Option<u64>,
    submitted_frame: Option<u64>,
    completed_frame: Option<u64>,
    submissions: Vec<VolumetricsSubmission>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct VolumetricsSubmission {
    frame: u64,
    predicted: u64,
    actual: Option<u64>,
    completed: bool,
}

impl VolumetricsPassStatus {
    pub(crate) const fn frame(&self) -> u64 {
        self.frame
    }

    pub(crate) const fn phase(&self) -> VolumetricsPassPhase {
        self.phase
    }

    pub(crate) const fn queue_state(&self) -> VolumetricsQueueState {
        self.queue
    }

    pub(crate) const fn attempted_views(&self) -> u32 {
        self.attempted_views
    }

    pub(crate) const fn recorded_views(&self) -> u32 {
        self.recorded_views
    }

    pub(crate) const fn skipped_views(&self) -> u32 {
        self.skipped_views
    }

    pub(crate) const fn failed_views(&self) -> u32 {
        self.failed_views
    }

    pub(crate) const fn failure(&self) -> Option<VolumetricsPassFailure> {
        self.failure
    }

    pub(crate) fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    pub(crate) const fn expected_submission(&self) -> Option<u64> {
        self.expected_submission
    }

    pub(crate) const fn submitted_frame(&self) -> Option<u64> {
        self.submitted_frame
    }

    pub(crate) const fn completed_frame(&self) -> Option<u64> {
        self.completed_frame
    }

    /// Returns the latest token that still protects volumetrics resources.
    ///
    /// Before `RenderGraphSystems::Finish` runs this is the render-stage
    /// prediction. The cache must retain resources for that prediction, but
    /// must not reclaim them until [`Self::mark_host_submitted`] replaces it
    /// with the exact host submission token.
    pub(crate) fn pending_submission_watermark(&self) -> Option<u64> {
        self.submissions
            .iter()
            .filter(|submission| !submission.completed)
            .map(|submission| submission.actual.unwrap_or(submission.predicted))
            .max()
    }

    pub(crate) fn begin_view(&mut self, frame: u64, tracker: &GpuCompletionTracker) {
        self.observe_completion(tracker);
        if self.frame != frame {
            self.frame = frame;
            self.phase = VolumetricsPassPhase::Idle;
            self.queue = VolumetricsQueueState::Idle;
            self.attempted_views = 0;
            self.recorded_views = 0;
            self.skipped_views = 0;
            self.failed_views = 0;
            self.failure = None;
            self.error = None;
            self.expected_submission = None;
            self.submitted_frame = None;
            self.completed_frame = None;
        }
        self.attempted_views = self.attempted_views.saturating_add(1);
    }

    fn observe_completion(&mut self, tracker: &GpuCompletionTracker) {
        let completed = tracker.completed_value().0;
        for submission in &mut self.submissions {
            if submission.actual.is_some_and(|actual| actual <= completed) {
                submission.completed = true;
            }
        }

        let current = self
            .submissions
            .iter()
            .rev()
            .find(|submission| submission.frame == self.frame);
        if let Some(submission) = current {
            self.expected_submission = Some(submission.actual.unwrap_or(submission.predicted));
            if submission.completed {
                self.queue = VolumetricsQueueState::Completed;
                self.completed_frame = Some(submission.frame);
            } else if submission.actual.is_some() {
                self.queue = VolumetricsQueueState::SubmittedPendingCompletion;
                self.submitted_frame = Some(submission.frame);
            } else {
                self.queue = VolumetricsQueueState::PendingHostSubmission;
            }
        }
        self.submissions.retain(|submission| !submission.completed);
    }

    pub(crate) fn mark_host_submitted(&mut self, submission: u64) -> Option<u64> {
        let pending = self
            .submissions
            .iter_mut()
            .rev()
            .find(|entry| entry.actual.is_none() && !entry.completed)?;
        let predicted = pending.predicted;
        pending.actual = Some(submission);
        if pending.frame == self.frame {
            self.expected_submission = Some(submission);
            self.queue = VolumetricsQueueState::SubmittedPendingCompletion;
            self.submitted_frame = Some(self.frame);
        }
        Some(predicted)
    }

    pub(crate) fn skip(&mut self) {
        self.skipped_views = self.skipped_views.saturating_add(1);
        if self.recorded_views == 0 && self.failed_views == 0 {
            self.phase = VolumetricsPassPhase::Skipped;
        }
    }

    pub(crate) fn fail(&mut self, failure: VolumetricsPassFailure, error: Option<String>) {
        self.failed_views = self.failed_views.saturating_add(1);
        self.phase = VolumetricsPassPhase::Failed;
        self.failure = Some(failure);
        self.error = error;
    }

    pub(crate) fn record(&mut self, tracker: &GpuCompletionTracker) {
        self.recorded_views = self.recorded_views.saturating_add(1);
        if self.phase != VolumetricsPassPhase::Failed {
            self.phase = VolumetricsPassPhase::Recorded;
        }
        let submission = self
            .submissions
            .iter()
            .rev()
            .find(|entry| entry.frame == self.frame && !entry.completed)
            .copied()
            .unwrap_or_else(|| {
                let submission = VolumetricsSubmission {
                    frame: self.frame,
                    predicted: tracker.next_submission_value().0,
                    actual: None,
                    completed: false,
                };
                self.submissions.push(submission);
                submission
            });
        self.queue = if submission.actual.is_some() {
            VolumetricsQueueState::SubmittedPendingCompletion
        } else {
            VolumetricsQueueState::PendingHostSubmission
        };
        self.expected_submission = Some(submission.actual.unwrap_or(submission.predicted));
    }
}

/// Per-view froxel state resolved each frame: the four `rgba16float` 3D volumes
/// the scatter/integrate passes bind, the full-res `fog_applied` composite the
/// apply pass writes and the dispatch copies back over `scene_color`, the grid
/// dimensions the dispatch derives its workgroup counts from, the framebuffer
/// extent the apply pass dispatches over, and the three immediate blocks the
/// passes upload.
///
/// Present only on views the prepare step ran this frame (fog enabled, a
/// non-degenerate view and a sized camera viewport).
#[derive(Component)]
pub(crate) struct ViewVolumetrics {
    froxel_scattering_texture: Texture,
    /// Scatter output / integrate input: rgb = source radiance, a = thickness.
    froxel_scattering: TextureView,
    froxel_extinction_texture: Texture,
    /// Scatter output / integrate input: rgb = `sigma_t` extinction.
    froxel_extinction: TextureView,
    integrated_scattering_texture: Texture,
    /// Integrate output / apply input: rgb = camera-to-slice in-scattering.
    integrated_scattering: TextureView,
    integrated_transmittance_texture: Texture,
    /// Integrate output / apply input: rgb = camera-to-slice transmittance.
    integrated_transmittance: TextureView,
    /// Apply output: the lit scene colour with the fog composited over it,
    /// copied back over `scene_color` by the dispatch.
    fog_applied_view: TextureView,
    /// The `fog_applied` GPU texture itself, for the `copy_texture_to_texture`
    /// that writes it back over `scene_color`.
    fog_applied: Texture,
    /// Froxel grid dimensions; the dispatch derives its scatter/integrate
    /// workgroup counts here.
    pub(crate) grid: UVec3,
    /// Full-resolution framebuffer extent; the apply dispatch derives its pixel
    /// workgroup counts here and the copy-back uses it as the blit extent.
    pub(crate) size: UVec2,
    /// Scatter-pass immediate block, rebuilt from the settings + this view's
    /// reconstructed frustum half-tangents each frame.
    pub(crate) scatter_params: GpuVolumetricsScatterParams,
    /// Integrate-pass immediate block (the grid dimensions).
    pub(crate) integrate_params: GpuVolumetricsIntegrateParams,
    /// Apply-pass immediate block (inverse projection + framebuffer extent +
    /// grid + the grid's view-space depth range and slice power).
    pub(crate) apply_params: GpuVolumetricsApplyParams,
}

impl ViewVolumetrics {
    pub(crate) fn scattering_texture(&self) -> &Texture {
        &self.froxel_scattering_texture
    }

    pub(crate) fn extinction_texture(&self) -> &Texture {
        &self.froxel_extinction_texture
    }

    pub(crate) fn integrated_scattering_texture(&self) -> &Texture {
        &self.integrated_scattering_texture
    }

    pub(crate) fn integrated_transmittance_texture(&self) -> &Texture {
        &self.integrated_transmittance_texture
    }

    pub(crate) fn scattering_view(&self) -> &TextureView {
        &self.froxel_scattering
    }

    pub(crate) fn extinction_view(&self) -> &TextureView {
        &self.froxel_extinction
    }

    pub(crate) fn integrated_scattering_view(&self) -> &TextureView {
        &self.integrated_scattering
    }

    pub(crate) fn integrated_transmittance_view(&self) -> &TextureView {
        &self.integrated_transmittance
    }

    pub(crate) fn grid_size(&self) -> UVec3 {
        self.grid
    }

    /// Scatter output / integrate input volume (source radiance + thickness).
    pub(crate) fn froxel_scattering(&self) -> &TextureView {
        &self.froxel_scattering
    }

    /// Scatter output / integrate input volume (extinction).
    pub(crate) fn froxel_extinction(&self) -> &TextureView {
        &self.froxel_extinction
    }

    /// Integrate output / apply input volume (accumulated in-scattering).
    pub(crate) fn integrated_scattering(&self) -> &TextureView {
        &self.integrated_scattering
    }

    /// Integrate output / apply input volume (accumulated transmittance).
    pub(crate) fn integrated_transmittance(&self) -> &TextureView {
        &self.integrated_transmittance
    }

    /// Apply output view (the fog-composited scene colour), the storage target
    /// the apply pass writes.
    pub(crate) fn fog_applied_view(&self) -> &TextureView {
        &self.fog_applied_view
    }

    /// The `fog_applied` GPU texture itself, for the `copy_texture_to_texture`
    /// that writes it back over `scene_color`.
    pub(crate) fn fog_applied_texture(&self) -> &Texture {
        &self.fog_applied
    }
}

/// The four cached froxel volumes and the full-res composite target plus the
/// grid extent and framebuffer size they were sized for, so a grid resize or
/// window resize can detect the mismatch and reallocate.
struct CachedVolumetrics {
    froxel_scattering_texture: Texture,
    froxel_scattering: TextureView,
    froxel_extinction_texture: Texture,
    froxel_extinction: TextureView,
    integrated_scattering_texture: Texture,
    integrated_scattering: TextureView,
    integrated_transmittance_texture: Texture,
    integrated_transmittance: TextureView,
    fog_applied_view: TextureView,
    fog_applied: Texture,
    grid: UVec3,
    size: UVec2,
}

/// Render-world cache of each view's persistent froxel volumes + composite
/// target, keyed by its stable [`RetainedViewEntity`]. A view that persists
/// across frames with an unchanged grid and framebuffer size reuses the same
/// allocations; a grid or size change rebuilds them and a vanished (or
/// fog-disabled) view is dropped so textures never leak.
#[derive(Resource, Default)]
pub(crate) struct VolumetricsTextureCache {
    views: HashMap<RetainedViewEntity, CachedVolumetrics>,
    retired: Vec<RetiredVolumetrics>,
    status: VolumetricsPassStatus,
}

struct RetiredVolumetrics {
    _resources: CachedVolumetrics,
    predicted_submission: u64,
    actual_submission: Option<u64>,
}

impl VolumetricsTextureCache {
    #[cfg(all(test, feature = "legacy-bevy"))]
    pub(super) fn cached_view_count(&self) -> usize {
        self.views.len()
    }

    #[cfg(all(test, feature = "legacy-bevy"))]
    pub(super) fn pending_retirement_count(&self) -> usize {
        self.retired.len()
    }

    pub(crate) fn status(&self) -> &VolumetricsPassStatus {
        &self.status
    }

    pub(crate) fn status_mut(&mut self) -> &mut VolumetricsPassStatus {
        &mut self.status
    }

    /// Binds Render-stage retirement predictions to the exact host submission
    /// registered by the Finish stage. A view may be resized or disappear
    /// after recording but before Bevy submits its command buffers; in that
    /// window the cache only has the tracker's prediction. Rebinding every
    /// entry with that unique prediction prevents an earlier unrelated host
    /// callback from reclaiming resources still referenced by the volume pass.
    pub(crate) fn mark_host_submitted(&mut self, submission: u64) {
        let Some(predicted) = self.status.mark_host_submitted(submission) else {
            return;
        };
        for retired in &mut self.retired {
            if retired.predicted_submission == predicted && retired.actual_submission.is_none() {
                retired.actual_submission = Some(submission);
            }
        }
    }

    /// Drops every cached volume (used when the feature is disabled, so nothing
    /// lingers resident).
    fn clear(&mut self, retire_after: Option<u64>) {
        self.retire_all(retire_after);
    }

    fn reclaim_completed(&mut self, completed: u64) {
        self.retired.retain(|retired| {
            retired
                .actual_submission
                .is_none_or(|submission| submission > completed)
        });
    }

    fn retire_all(&mut self, retire_after: Option<u64>) {
        self.retired
            .extend(self.views.drain().filter_map(|(_, resources)| {
                retire_after.map(|predicted_submission| RetiredVolumetrics {
                    _resources: resources,
                    predicted_submission,
                    actual_submission: None,
                })
            }));
    }

    fn retire(&mut self, resources: CachedVolumetrics, retire_after: Option<u64>) {
        if let Some(predicted_submission) = retire_after {
            self.retired.push(RetiredVolumetrics {
                _resources: resources,
                predicted_submission,
                actual_submission: None,
            });
        }
    }

    /// Returns the cached volumes + composite target for `retained`,
    /// (re)allocating them when absent or sized for a different froxel grid or
    /// framebuffer extent.
    fn get_or_create(
        &mut self,
        device: &RenderDevice,
        retained: RetainedViewEntity,
        grid: UVec3,
        size: UVec2,
        retire_after: Option<u64>,
    ) -> &CachedVolumetrics {
        let needs_new = self
            .views
            .get(&retained)
            .is_none_or(|cached| cached.grid != grid || cached.size != size);
        if needs_new {
            if let Some(resources) = self.views.remove(&retained) {
                self.retire(resources, retire_after);
            }
            let (fog_applied, fog_applied_view) = create_fog_target(device, size);
            let (froxel_scattering_texture, froxel_scattering) =
                create_volume(device, grid, "prism volumetrics froxel scattering");
            let (froxel_extinction_texture, froxel_extinction) =
                create_volume(device, grid, "prism volumetrics froxel extinction");
            let (integrated_scattering_texture, integrated_scattering) =
                create_volume(device, grid, "prism volumetrics integrated scattering");
            let (integrated_transmittance_texture, integrated_transmittance) =
                create_volume(device, grid, "prism volumetrics integrated transmittance");
            self.views.insert(
                retained,
                CachedVolumetrics {
                    froxel_scattering_texture,
                    froxel_scattering,
                    froxel_extinction_texture,
                    froxel_extinction,
                    integrated_scattering_texture,
                    integrated_scattering,
                    integrated_transmittance_texture,
                    integrated_transmittance,
                    fog_applied_view,
                    fog_applied,
                    grid,
                    size,
                },
            );
        }
        self.views
            .get(&retained)
            .expect("froxel volumes present after the is_none_or check")
    }

    /// Drops any cached volume whose view was not seen this frame.
    fn retain_seen(&mut self, seen: &HashSet<RetainedViewEntity>, retire_after: Option<u64>) {
        let stale: Vec<_> = self
            .views
            .keys()
            .copied()
            .filter(|retained| !seen.contains(retained))
            .collect();
        for retained in stale {
            if let Some(resources) = self.views.remove(&retained) {
                self.retire(resources, retire_after);
            }
        }
    }
}

/// Allocates one `rgba16float` 3D froxel volume at `grid`, with both storage and
/// texture binding so it can be written as storage by one pass and read as a
/// sampled `texture_3d` by the next.
fn create_volume(
    device: &RenderDevice,
    grid: UVec3,
    label: &'static str,
) -> (Texture, TextureView) {
    let texture: Texture = device.create_texture(&TextureDescriptor {
        label: Some(label),
        size: Extent3d {
            width: grid.x,
            height: grid.y,
            depth_or_array_layers: grid.z,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D3,
        format: VOLUMETRICS_FROXEL_FORMAT,
        usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&TextureViewDescriptor {
        label: Some(label),
        ..Default::default()
    });
    (texture, view)
}

/// Allocates the full-resolution `fog_applied` composite target: a
/// `SCENE_COLOR_FORMAT` 2D texture the apply pass writes as storage and the
/// dispatch copies back over `scene_color` (`STORAGE_BINDING | COPY_SRC`, framebuffer sized).
fn create_fog_target(device: &RenderDevice, size: UVec2) -> (Texture, TextureView) {
    let texture: Texture = device.create_texture(&TextureDescriptor {
        label: Some("prism volumetrics fog applied"),
        size: Extent3d {
            width: size.x.max(1),
            height: size.y.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: SCENE_COLOR_FORMAT,
        // STORAGE_BINDING: written by `volumetrics_apply`. COPY_SRC: copied back
        // over `scene_color` after the pass so the downstream composite reads
        // the fog-composited image.
        usage: TextureUsages::STORAGE_BINDING | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&TextureViewDescriptor {
        label: Some("prism volumetrics fog applied"),
        ..Default::default()
    });
    (texture, view)
}

/// Reconstructs the camera frustum half-tangents `[tan(fov_x/2), tan(fov_y/2)]`
/// from the perspective `clip_from_view` matrix. For a standard perspective
/// projection the diagonal terms are the reciprocals of the half-tangents
/// (`clip_from_view.x_axis.x = 1 / tan(fov_x/2)`), so the fog reconstructs each
/// froxel's view ray on device from these. Degenerate (zero) terms fall back to
/// a 90-degree square frustum so the reconstruction never divides by zero.
fn frustum_half_tangents(view: &ExtractedView) -> [f32; 2] {
    let clip_from_view = view.clip_from_view;
    let sx = clip_from_view.x_axis.x.abs();
    let sy = clip_from_view.y_axis.y.abs();
    let tan_x = if sx > 1.0e-6 { 1.0 / sx } else { 1.0 };
    let tan_y = if sy > 1.0e-6 { 1.0 / sy } else { 1.0 };
    [tan_x, tan_y]
}

/// `PrepareResources` system: for every sized view, ensure the four
/// correctly-sized froxel volumes and the full-res composite target are
/// resident, build all three immediate blocks (folding in the view's
/// reconstructed frustum half-tangents and inverse projection) and attach them
/// as a [`ViewVolumetrics`] component.
///
/// Gated on [`PrismVolumetricsSettings::enabled`]; when disabled the cache is
/// cleared and no component is inserted, so the dispatch is a no-op that frame.
/// A view without a sized camera viewport is skipped (fog needs the framebuffer
/// extent for the composite target and the apply dispatch).
pub(crate) fn prepare_volumetrics_resources(
    mut commands: Commands,
    settings: Res<PrismVolumetricsSettings>,
    device: Res<RenderDevice>,
    mut cache: ResMut<VolumetricsTextureCache>,
    tracker: Res<GpuCompletionTracker>,
    pipeline: Option<Res<super::pipeline::VolumetricsPipeline>>,
    views: Query<(
        Entity,
        &ExtractedView,
        &ExtractedCamera,
        Option<&ViewVolumetrics>,
    )>,
) {
    cache.reclaim_completed(tracker.completed_value().0);
    cache.status_mut().observe_completion(&tracker);
    let retire_after = cache.status().pending_submission_watermark();
    if !settings.enabled || pipeline.is_none() {
        cache.clear(retire_after);
        for (entity, _, _, current) in &views {
            if current.is_some() {
                commands
                    .entity(entity)
                    .remove::<ViewVolumetrics>()
                    .remove::<super::bind_groups::ViewVolumetricsBindGroups>();
            }
        }
        return;
    }

    let grid = settings.grid();
    let mut seen: HashSet<RetainedViewEntity> = HashSet::default();
    for (entity, view, camera, _) in &views {
        let Some(size) = camera
            .physical_viewport_size
            .filter(|size| size.x != 0 && size.y != 0)
        else {
            commands
                .entity(entity)
                .remove::<ViewVolumetrics>()
                .remove::<super::bind_groups::ViewVolumetricsBindGroups>();
            continue;
        };
        let retained = view.retained_view_entity;
        seen.insert(retained);

        let tan_half_fov = frustum_half_tangents(view);
        let scatter_params = settings.scatter_params(tan_half_fov);
        let integrate_params = settings.integrate_params();
        let apply_params = settings.apply_params(view.clip_from_view.inverse(), size);

        let cached = cache.get_or_create(&device, retained, grid, size, retire_after);
        commands.entity(entity).insert(ViewVolumetrics {
            froxel_scattering_texture: cached.froxel_scattering_texture.clone(),
            froxel_scattering: cached.froxel_scattering.clone(),
            froxel_extinction_texture: cached.froxel_extinction_texture.clone(),
            froxel_extinction: cached.froxel_extinction.clone(),
            integrated_scattering_texture: cached.integrated_scattering_texture.clone(),
            integrated_scattering: cached.integrated_scattering.clone(),
            integrated_transmittance_texture: cached.integrated_transmittance_texture.clone(),
            integrated_transmittance: cached.integrated_transmittance.clone(),
            fog_applied_view: cached.fog_applied_view.clone(),
            fog_applied: cached.fog_applied.clone(),
            grid,
            size,
            scatter_params,
            integrate_params,
            apply_params,
        });
    }
    cache.retain_seen(&seen, retire_after);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_status_exposes_failure_and_pending_submission() {
        let tracker = GpuCompletionTracker::default();
        let mut status = VolumetricsPassStatus::default();

        status.begin_view(7, &tracker);
        status.fail(
            VolumetricsPassFailure::SceneFabricPrepare,
            Some("prepare failed".to_owned()),
        );
        assert_eq!(status.phase(), VolumetricsPassPhase::Failed);
        assert_eq!(
            status.failure(),
            Some(VolumetricsPassFailure::SceneFabricPrepare)
        );
        assert_eq!(status.error(), Some("prepare failed"));
        assert_eq!(status.failed_views(), 1);

        status.begin_view(8, &tracker);
        status.record(&tracker);
        assert_eq!(status.phase(), VolumetricsPassPhase::Recorded);
        assert_eq!(
            status.queue_state(),
            VolumetricsQueueState::PendingHostSubmission
        );
        assert_eq!(status.expected_submission(), Some(1));
        assert_eq!(status.completed_frame(), None);

        status.mark_host_submitted(4);
        assert_eq!(status.expected_submission(), Some(4));
        assert_eq!(
            status.queue_state(),
            VolumetricsQueueState::SubmittedPendingCompletion
        );
        assert_eq!(status.submitted_frame(), Some(8));

        status.begin_view(9, &tracker);
        assert_eq!(status.submitted_frame(), None);
        assert_eq!(status.completed_frame(), None);
    }

    #[test]
    fn pending_watermark_survives_a_new_render_frame_until_real_completion() {
        let tracker = GpuCompletionTracker::default();
        let mut status = VolumetricsPassStatus::default();

        status.begin_view(1, &tracker);
        status.record(&tracker);
        assert_eq!(status.pending_submission_watermark(), Some(1));

        status.begin_view(2, &tracker);
        assert_eq!(status.pending_submission_watermark(), Some(1));

        status.mark_host_submitted(4);
        assert_eq!(status.pending_submission_watermark(), Some(4));

        let mut callbacks = Vec::new();
        for _ in 0..4 {
            tracker.track_with(|callback| callbacks.push(callback));
        }
        callbacks.pop().unwrap()();
        status.begin_view(3, &tracker);
        assert_eq!(status.pending_submission_watermark(), None);
    }

    #[test]
    fn recorded_work_keeps_submission_evidence_when_another_view_fails() {
        let tracker = GpuCompletionTracker::default();
        let mut status = VolumetricsPassStatus::default();

        status.begin_view(11, &tracker);
        status.record(&tracker);
        status.begin_view(11, &tracker);
        status.fail(
            VolumetricsPassFailure::MissingSceneInputs,
            Some("missing depth".to_owned()),
        );

        assert_eq!(status.phase(), VolumetricsPassPhase::Failed);
        assert_eq!(status.recorded_views(), 1);
        assert_eq!(status.failed_views(), 1);
        assert_eq!(status.mark_host_submitted(7), Some(1));
        assert_eq!(
            status.queue_state(),
            VolumetricsQueueState::SubmittedPendingCompletion
        );
        assert_eq!(status.expected_submission(), Some(7));
    }
}
