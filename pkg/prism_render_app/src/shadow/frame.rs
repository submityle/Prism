//! Frame-scoped ownership of the directional shadow resources.
//!
//! Three lifetimes meet here, and the point of this module is to keep them
//! apart:
//!
//! * the **device** owns the map texture, the uniform/matrix buffers and the
//!   comparison sampler. They are created once per device and recreated by
//!   [`ShadowGpuResources::recover`] when the device generation changes, so a
//!   lost device never leaves a bind group pointing at freed resources;
//! * the **frame** owns the plan: which cascades this camera needs, their
//!   splits, and the bias derived from each cascade's texel size. It is
//!   recomputed every frame and uploaded with `RenderQueue::write_buffer`, i.e.
//!   before the graph is submitted;
//! * the **view** owns the bind group the composite reads. Per-view bind
//!   groups are the existing pattern in `lighting_gpu` (see
//!   `CompositeTargetCache`), so nothing here is a fixed-size global singleton.
//!
//! # One shadow view per frame
//!
//! The uniform and matrix buffers are single-buffered because the caster passes
//! of every view in one graph would otherwise fight over the same bytes: the
//! graph is recorded first and submitted later, so whichever view uploaded last
//! would win for *all* of them. The first camera in a frame claims the shadow
//! set; a second camera gets a disabled plan with
//! [`ShadowFallback::Unbound`] naming the reason, which makes the composite
//! sample the documented unshadowed `1.0` instead of shadows projected through
//! the wrong camera. That is a fail-closed degradation with a diagnosis, not a
//! silent wrong image.
//!
//! # Nothing here may make the composite inadmissible
//!
//! [`ShadowGpuResources::prepare`] never fails: every error path returns a
//! disabled plan together with the pool's 1×1 fallback bind group. The
//! composite keeps its four-group pipeline layout either way, so a missing
//! shadow map can never turn into a validation error and never turns the frame
//! black.

use alloc::vec::Vec;
use std::sync::{Mutex, MutexGuard};

use prism_math::Vec3;
use prism_render_driver::{
    BindGroupId, RenderDevice, RenderQueue, SamplerId, TextureId, TextureViewId,
};

use super::caster::{
    ShadowCasterBatch, ShadowCasterLayouts, ShadowCasterStats, ShadowCasters,
    batch_shadow_casters, record_shadow_casters,
};
use super::composite::{
    ShadowAreaLight, ShadowDiagnostics, ShadowDirectional, ShadowFallback, ShadowFramePlan,
    ShadowFramePolicy, ShadowPointLight, ShadowSpotLight,
};
use super::composite::{SHADOW_AREA_LAYER_BASE, SHADOW_CASCADE_SLOTS, SHADOW_TOTAL_SLOTS};
use super::map::ShadowMapPool;
use crate::draw::MeshRecorder;
use crate::{RenderPhase, RenderQueues};

/// Everything one view needs to render and sample this frame's shadow set.
#[derive(Clone, Copy, Debug)]
pub struct ShadowPrepared {
    /// The plan the pool and the composite agree on.
    pub plan: ShadowFramePlan,
    /// Group 3 of the composite: the live map, or the fallback.
    pub bind_group: BindGroupId,
    /// The depth array, when a live map exists.
    pub texture: Option<TextureId>,
    /// Per-cascade edge length in texels (`0` when inactive).
    pub resolution: u32,
    /// Single-layer views, indexed by `set * CASCADE_COUNT + cascade`.
    pub layer_views: [Option<TextureViewId>; SHADOW_TOTAL_SLOTS],
    /// Structured state for `explain` and telemetry.
    pub diagnostics: ShadowDiagnostics,
}

impl ShadowPrepared {
    /// Whether the caster pass has layers to render this frame.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.plan.is_active()
    }

    /// Number of raster passes the caster side must insert.
    ///
    /// One per layer view that was actually published, so an area-only frame
    /// pays for its area layers and not for the twelve reserved cascade layers
    /// underneath an empty cascade reserve.
    #[must_use]
    pub fn pass_count(&self) -> u32 {
        self.layer_views.iter().filter(|view| view.is_some()).count() as u32
    }

    /// The `ordinal`-th published layer, ascending — the layer the `ordinal`-th
    /// caster pass renders.
    #[must_use]
    pub fn layer_of(&self, ordinal: u32) -> Option<u32> {
        let mut seen = 0_u32;
        for (layer, view) in self.layer_views.iter().enumerate() {
            if view.is_none() {
                continue;
            }
            if seen == ordinal {
                return Some(layer as u32);
            }
            seen += 1;
        }
        None
    }

    /// The single-layer view for `layer`, when it exists.
    #[must_use]
    pub fn layer_view(&self, layer: u32) -> Option<TextureViewId> {
        self.layer_views
            .get(layer as usize)
            .copied()
            .flatten()
    }
}

/// Per-generation pool plus the pipeline cache that draws into it.
#[derive(Default)]
struct ShadowGpuState {
    generation: u64,
    /// Monotonic frame counter used to scope the one-view-per-frame claim.
    epoch: u64,
    /// `(epoch, camera bits)` of the view that owns this frame's shadow set.
    claim: Option<(u64, [f32; 3])>,
    pool: Option<ShadowMapPool>,
    casters: Option<ShadowCasters>,
    draws: u32,
    skipped: u32,
    last: ShadowDiagnostics,
}

/// Owns the directional shadow GPU resources for one renderer.
pub struct ShadowGpuResources {
    state: Mutex<ShadowGpuState>,
}

impl Default for ShadowGpuResources {
    fn default() -> Self {
        Self::new()
    }
}

impl ShadowGpuResources {
    /// Creates the owner. No GPU resources exist until the first
    /// [`Self::prepare`], so this cannot fail and needs no device.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Mutex::new(ShadowGpuState::default()),
        }
    }

    fn lock(&self) -> MutexGuard<'_, ShadowGpuState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Starts a frame: clears the previous frame's claim.
    ///
    /// Called once per frame, before any target pass, so a second camera can be
    /// told apart from the previous frame's first camera.
    pub fn begin_frame(&self, epoch: u64) {
        let mut state = self.lock();
        if state.epoch != epoch {
            state.epoch = epoch;
            state.claim = None;
            state.draws = 0;
            state.skipped = 0;
        }
    }

    /// Plans, uploads and binds this view's shadow set.
    ///
    /// `directionals` are the frame's directional lights in the same order the
    /// composite indexes them, because set `n` addresses light `n`. `cast_shadows`
    /// is the caller's policy decision (an artist-disabled or non-illuminating
    /// light should not pay for a cascade set).
    ///
    /// `points` are the frame's punctual lights with no cone, in the same order
    /// the composite indexes them, for the same reason: the cube slots are looked
    /// up by light index, so a permuted table would sample another light's cube.
    ///
    /// Never fails: any unavailability is reported through
    /// [`ShadowPrepared::diagnostics`] and the returned bind group is the
    /// no-shadow fallback.
    pub fn prepare(
        &self,
        device: &dyn RenderDevice,
        queue: &dyn RenderQueue,
        generation: u64,
        camera_position: Vec3,
        directionals: &[ShadowDirectional],
        spots: &[ShadowSpotLight],
        areas: &[ShadowAreaLight],
        points: &[ShadowPointLight],
        policy: &ShadowFramePolicy,
    ) -> ShadowPrepared {
        let mut state = self.lock();
        self.recover_locked(&mut state, device, generation);

        let camera = [camera_position.x, camera_position.y, camera_position.z];
        let epoch = state.epoch;
        let claimed_elsewhere = matches!(
            state.claim,
            Some((claimed, other)) if claimed == epoch && other != camera
        );

        // The state is behind a mutex guard, so every field access borrows the
        // whole guard: take the pool and the caster cache out, use them as
        // locals, and put them back. Holding two `&mut` field borrows at once
        // is rejected precisely because the guard derefs to one place.
        let mut pool = match state.pool.take() {
            Some(pool) => pool,
            None => ShadowMapPool::create(device, generation),
        };

        if claimed_elsewhere {
            // Fail closed *without* touching the map. Calling `ensure` with an
            // inactive plan would release (destroy) the textures and the bind
            // group that the first view already recorded into its own graph,
            // leaving that view sampling freed handles. The second view binds
            // its own fallback group and leaves the live map alone.
            let plan = ShadowFramePlan::empty(ShadowFallback::Unbound {
                reason: "shadow set already claimed by another view this frame",
            });
            let prepared = ShadowPrepared {
                plan,
                bind_group: pool.bind_group(&plan),
                texture: pool.texture(),
                resolution: pool.resolution(),
                layer_views: [None; SHADOW_TOTAL_SLOTS],
                diagnostics: *pool.diagnostics(),
            };
            state.pool = Some(pool);
            state.last = prepared.diagnostics;
            return prepared;
        }
        state.claim = Some((epoch, camera));
        let mut plan =
            policy.plan_with_punctuals(camera_position, directionals, spots, areas, points);

        // `ensure` recreates the map when the shape changed and releases it when
        // the plan is inactive; either way the buffers stay resident so the
        // composite always has a uniform block to read.
        if let Err(_error) = pool.ensure(device, &plan) {
            plan = ShadowFramePlan::empty(ShadowFallback::Unbound {
                reason: "shadow map shape was rejected by the pool",
            });
            // The pool is now inconsistent with `plan`; re-ensure the empty
            // plan so the uniform block and the bound group agree.
            let _ = pool.ensure(device, &plan);
        }
        pool.upload(queue, &plan);

        let mut casters = match state.casters.take() {
            Some(casters) => casters,
            None => ShadowCasters::create(device, generation),
        };
        casters.upload(queue, &plan);

        let mut layer_views = [None; SHADOW_TOTAL_SLOTS];
        for layer in 0..plan.layer_count.min(SHADOW_TOTAL_SLOTS as u32) {
            if !plan.layer_occupied(layer) {
                continue;
            }
            layer_views[layer as usize] = pool.layer_view(layer);
        }
        let prepared = ShadowPrepared {
            plan,
            bind_group: pool.bind_group(&plan),
            texture: pool.texture(),
            resolution: pool.resolution(),
            layer_views,
            diagnostics: *pool.diagnostics(),
        };
        state.pool = Some(pool);
        state.casters = Some(casters);
        state.last = prepared.diagnostics;
        prepared
    }

    /// Selects one cascade layer's casters without recording them.
    ///
    /// The frame graph resolves this while it builds the pass, because its
    /// recorder closures must be `'static` and therefore cannot hold the device
    /// or the scene registry.
    pub fn batch_layer(
        &self,
        device: &dyn RenderDevice,
        queues: &RenderQueues,
        phase: RenderPhase,
        layouts: &dyn ShadowCasterLayouts,
        layer: u32,
    ) -> ShadowCasterBatch {
        let mut state = self.lock();
        let Some(casters) = state.casters.as_mut() else {
            return ShadowCasterBatch::default();
        };
        let batch = batch_shadow_casters(device, queues, phase, layouts, casters, layer);
        let stats = batch.stats();
        state.draws = state.draws.saturating_add(stats.drawn);
        state.skipped = state
            .skipped
            .saturating_add(stats.skipped_unknown_layout + stats.skipped_invalid_ranges);
        state.last.caster_draws = state.draws;
        state.last.caster_skipped = state.skipped;
        batch
    }

    /// Records this cascade layer's casters from the frame's opaque queue.
    pub fn record_layer(
        &self,
        ctx: &mut dyn MeshRecorder,
        queues: &RenderQueues,
        phase: RenderPhase,
        layouts: &dyn ShadowCasterLayouts,
        device: &dyn RenderDevice,
        layer: u32,
    ) -> ShadowCasterStats {
        let mut state = self.lock();
        let Some(casters) = state.casters.as_mut() else {
            return ShadowCasterStats::default();
        };
        let stats = record_shadow_casters(ctx, queues, phase, layouts, casters, device, layer);
        state.draws = state.draws.saturating_add(stats.drawn);
        state.skipped = state
            .skipped
            .saturating_add(stats.skipped_unknown_layout + stats.skipped_invalid_ranges);
        if let Some(pool) = state.pool.as_mut() {
            pool.record_caster(stats.drawn, stats.skipped_unknown_layout);
            state.last = *pool.diagnostics();
        }
        stats
    }

    /// The last prepared diagnostics, including caster draw counts.
    #[must_use]
    pub fn diagnostics(&self) -> ShadowDiagnostics {
        self.lock().last
    }

    /// The live map's bind group for `plan`, when a map exists.
    ///
    /// The frame graph binds this only after it has inserted the caster
    /// passes that clear and fill the map for the current frame. A composite
    /// recorded outside the graph (headless readback, direct compute
    /// submission) has no such passes and must keep the pool's neutral
    /// fallback group instead.
    #[must_use]
    pub(crate) fn live_bind_group(&self, plan: &ShadowFramePlan) -> Option<BindGroupId> {
        let state = self.lock();
        let pool = state.pool.as_ref()?;
        (plan.is_active() && pool.texture().is_some()).then(|| pool.bind_group(plan))
    }

    /// The live atlas view and the comparison sampler that reads it, when a map
    /// exists.
    ///
    /// GI hit-point shadows need both as *objects* rather than as a bind group:
    /// the evaluator's layout already owns its bind-group slots, so the trace
    /// binds these two next to its own tables instead of reusing the
    /// composite's group.
    #[must_use]
    pub(crate) fn atlas_view_and_sampler(&self) -> Option<(TextureViewId, SamplerId)> {
        let state = self.lock();
        let pool = state.pool.as_ref()?;
        Some((pool.array_view()?, pool.sampler()))
    }

    /// Rebuilds every GPU object for `generation`, dropping pipeline handles for
    /// the old device.
    ///
    /// [`Self::prepare`] calls this automatically; it is public so a recovery
    /// path can free the old generation's objects eagerly.
    pub fn recover(&self, device: &dyn RenderDevice, generation: u64) {
        let mut state = self.lock();
        self.recover_locked(&mut state, device, generation);
    }

    fn recover_locked(
        &self,
        state: &mut ShadowGpuState,
        device: &dyn RenderDevice,
        generation: u64,
    ) {
        if state.generation == generation {
            return;
        }
        if let Some(pool) = state.pool.as_mut() {
            pool.recover(device, generation);
        }
        if let Some(casters) = state.casters.as_mut() {
            casters.recover(device, generation);
        }
        state.generation = generation;
        state.claim = None;
        state.draws = 0;
        state.skipped = 0;
        state.last = ShadowDiagnostics {
            fallback: ShadowFallback::ResourcesLost,
            ..ShadowDiagnostics::default()
        };
    }

    /// Releases every GPU object. The owner stays usable: the next
    /// [`Self::prepare`] recreates them on the current device.
    pub fn release(&self, device: &dyn RenderDevice) {
        let mut state = self.lock();
        if let Some(pool) = state.pool.as_mut() {
            pool.destroy(device);
        }
        if let Some(casters) = state.casters.as_mut() {
            casters.release(device);
        }
        state.pool = None;
        state.casters = None;
        state.generation = 0;
        state.claim = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    use prism_render_driver::{DeviceDescriptor, Instance};
    use prism_render_driver_null::NullInstance;

    use crate::{DrawFunctions, RenderQueues};

    fn device() -> prism_render_driver_null::NullDevice {
        device_and_queue().0
    }

    /// A detached queue for tests that only need somewhere to write bytes.
    ///
    /// The null backend drops the data, so pairing a fresh queue with the
    /// device keeps the upload path exercised without inventing a queue handle
    /// the device does not expose.
    fn queue() -> prism_render_driver_null::NullQueue {
        device_and_queue().1
    }

    fn device_and_queue() -> (prism_render_driver_null::NullDevice, prism_render_driver_null::NullQueue)
    {
        let instance = NullInstance::new();
        let adapter = instance
            .enumerate_adapters()
            .into_iter()
            .next()
            .expect("null adapter is always present");
        instance
            .create_device(&adapter, &DeviceDescriptor::default())
            .expect("null device is always created")
    }

    fn directional() -> Vec<ShadowDirectional> {
        vec![ShadowDirectional {
            direction_to_light: Vec3::new(0.2, 1.0, 0.4).normalize(),
            cast_shadows: true,
        }]
    }

    #[test]
    fn a_first_prepare_claims_the_frame_and_returns_a_live_plan() {
        let device = device();
        let queue = queue();
        let resources = ShadowGpuResources::new();
        resources.begin_frame(1);
        let prepared = resources.prepare(
            &device,
            &queue,
            7,
            Vec3::new(0.0, 1.0, 0.0),
            &directional(),
            &[],
            &[],
            &[],
            &ShadowFramePolicy::default(),
        );
        assert!(prepared.is_active());
        // One set of four cascades occupies the first four reserved layers; the
        // twelve unused cascade layers above them cost no pass.
        assert_eq!(prepared.pass_count(), 4);
        assert_eq!(prepared.layer_of(0), Some(0));
        assert_eq!(prepared.layer_of(3), Some(3));
        assert_eq!(prepared.layer_of(4), None);
        assert_eq!(prepared.resolution, 1024);
        assert!(prepared.texture.is_some());
        for layer in 0..4 {
            assert!(
                prepared.layer_view(layer).is_some(),
                "cascade {layer} needs its own renderable view"
            );
        }
        assert_eq!(prepared.diagnostics.cascades, 4);
        assert!(!prepared.diagnostics.composite_bound_to_fallback);
    }

    #[test]
    fn an_area_only_frame_publishes_the_reserved_layer_not_layer_zero() {
        let device = device();
        let queue = queue();
        let resources = ShadowGpuResources::new();
        resources.begin_frame(1);
        let prepared = resources.prepare(
            &device,
            &queue,
            7,
            Vec3::new(0.0, 1.0, 0.0),
            &[],
            &[],
            &[ShadowAreaLight {
                center: Vec3::new(0.0, 3.0, 0.0),
                emission_normal: Vec3::NEG_Y,
                emitter_radius: 0.5,
                penumbra_radius: 0.5,
                importance: 1.0,
                cast_shadows: true,
            }],
            &[],
            &ShadowFramePolicy::default(),
        );
        assert!(prepared.is_active(), "an area light is a reason to render");
        // The regression this guards: an area-only frame used to report a
        // layer count of one, so the caster pass rendered layer zero and left
        // the reserved area layer uncleared.
        assert_eq!(prepared.pass_count(), 1);
        assert_eq!(prepared.layer_of(0), Some(SHADOW_AREA_LAYER_BASE));
        assert!(
            prepared.layer_view(0).is_none(),
            "no cascade layer is drawn on an area-only frame"
        );
        assert!(prepared.layer_view(SHADOW_AREA_LAYER_BASE).is_some());
        assert_eq!(prepared.plan.layer_count, SHADOW_AREA_LAYER_BASE + 1);
        assert_eq!(prepared.diagnostics.area_slots, 1);
    }

    #[test]
    fn a_second_camera_in_the_same_frame_gets_the_unshadowed_fallback() {
        let device = device();
        let queue = queue();
        let resources = ShadowGpuResources::new();
        resources.begin_frame(1);
        let first = resources.prepare(
            &device,
            &queue,
            7,
            Vec3::ZERO,
            &directional(),
            &[],
            &[],
            &[],
            &ShadowFramePolicy::default(),
        );
        assert!(first.is_active());
        let second = resources.prepare(
            &device,
            &queue,
            7,
            Vec3::new(5.0, 1.0, 0.0),
            &directional(),
            &[],
            &[],
            &[],
            &ShadowFramePolicy::default(),
        );
        assert!(!second.is_active(), "one shadow set per frame");
        assert_eq!(second.pass_count(), 0);
        assert!(second.layer_view(0).is_none());
        assert_eq!(
            second.plan.fallback,
            ShadowFallback::Unbound {
                reason: "shadow set already claimed by another view this frame"
            }
        );
        // The second view binds the 1x1 fallback, not the live map: its group
        // differs, and that difference is the point.
        assert_ne!(second.bind_group, first.bind_group);
        // The live map must survive the second view, otherwise the first view's
        // already-recorded pass would sample destroyed handles.
        assert_eq!(second.texture, first.texture);
        assert!(second.texture.is_some());
    }

    #[test]
    fn the_next_frame_reclaims_the_shadow_set_for_a_new_camera() {
        let device = device();
        let queue = queue();
        let resources = ShadowGpuResources::new();
        resources.begin_frame(1);
        let _first = resources.prepare(
            &device,
            &queue,
            7,
            Vec3::ZERO,
            &directional(),
            &[],
            &[],
            &[],
            &ShadowFramePolicy::default(),
        );
        resources.begin_frame(2);
        let second = resources.prepare(
            &device,
            &queue,
            7,
            Vec3::new(5.0, 1.0, 0.0),
            &directional(),
            &[],
            &[],
            &[],
            &ShadowFramePolicy::default(),
        );
        assert!(second.is_active(), "a new frame re-plans for its own camera");
    }

    #[test]
    fn a_light_without_a_shadow_set_leaves_the_composite_unshadowed() {
        let device = device();
        let queue = queue();
        let resources = ShadowGpuResources::new();
        resources.begin_frame(1);
        let prepared = resources.prepare(
            &device,
            &queue,
            7,
            Vec3::ZERO,
            &[ShadowDirectional {
                direction_to_light: Vec3::Y,
                cast_shadows: false,
            }],
            &[],
            &[],
            &[],
            &ShadowFramePolicy::default(),
        );
        assert!(!prepared.is_active());
        assert!(prepared.diagnostics.composite_bound_to_fallback);
        assert_eq!(prepared.pass_count(), 0);
    }

    #[test]
    fn a_new_device_generation_rebuilds_and_names_the_loss() {
        let device = device();
        let queue = queue();
        let resources = ShadowGpuResources::new();
        resources.begin_frame(1);
        let first = resources.prepare(
            &device,
            &queue,
            7,
            Vec3::ZERO,
            &directional(),
            &[],
            &[],
            &[],
            &ShadowFramePolicy::default(),
        );
        assert!(first.is_active());
        // Same device, recorded generation: the pool's own recover is a no-op.
        resources.recover(&device, 7);
        assert!(resources
            .prepare(
                &device,
                &queue,
                7,
                Vec3::ZERO,
                &directional(),
                &[],
                &[],
                &[],
                &ShadowFramePolicy::default(),
            )
            .is_active());
        // Device replacement invalidates every id the old generation owned.
        resources.recover(&device, 8);
        assert_eq!(
            resources.diagnostics().fallback,
            ShadowFallback::ResourcesLost
        );
        let rebuilt = resources.prepare(
            &device,
            &queue,
            8,
            Vec3::ZERO,
            &directional(),
            &[],
            &[],
            &[],
            &ShadowFramePolicy::default(),
        );
        assert!(rebuilt.is_active(), "recovery must rebuild, not latch off");
    }

    #[test]
    fn recording_without_a_pool_reports_nothing_instead_of_panicking() {
        let device = device();
        let resources = ShadowGpuResources::new();
        let queues = RenderQueues::new();
        struct Empty;
        impl ShadowCasterLayouts for Empty {
            fn caster_layout(
                &self,
                _geometry: prism_render_architecture::gpu_scene::GeometryHandle,
            ) -> Option<(
                &[prism_render_driver::VertexBufferLayout],
                prism_render_driver::PrimitiveTopology,
            )> {
                None
            }
        }
        struct Recorder;
        impl MeshRecorder for Recorder {
            fn set_pipeline(&mut self, _pipeline: prism_render_driver::RenderPipelineId) {}
            fn set_render_bind_group(
                &mut self,
                _index: u32,
                _bind_group: prism_render_driver::BindGroupId,
                _dynamic_offsets: alloc::vec::Vec<u32>,
            ) {
            }
            fn set_vertex_buffer(
                &mut self,
                _slot: u32,
                _buffer: prism_render_driver::BufferId,
                _offset: u64,
                _size: Option<core::num::NonZeroU64>,
            ) {
            }
            fn set_index_buffer(
                &mut self,
                _buffer: prism_render_driver::BufferId,
                _format: prism_render_driver::IndexFormat,
                _offset: u64,
                _size: Option<core::num::NonZeroU64>,
            ) {
            }
            fn draw(&mut self, _vertices: core::ops::Range<u32>, _instances: core::ops::Range<u32>) {
            }
            fn draw_indexed(
                &mut self,
                _indices: core::ops::Range<u32>,
                _base_vertex: i32,
                _instances: core::ops::Range<u32>,
            ) {
            }
            fn draw_indexed_indirect(
                &mut self,
                _args: prism_render_graph::BufferHandle,
                _offset: u64,
            ) {
            }
            fn multi_draw_indirect(
                &mut self,
                _args: prism_render_graph::BufferHandle,
                _offset: u64,
                _count: u32,
                _stride: u32,
            ) {
            }
        }
        let stats = resources.record_layer(
            &mut Recorder,
            &queues,
            RenderPhase::Opaque,
            &Empty,
            &device,
            0,
        );
        assert_eq!(stats.drawn, 0);
        let _ = DrawFunctions::default();
    }
}
