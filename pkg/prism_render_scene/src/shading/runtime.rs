use std::collections::BTreeMap;

use bevy_ecs::prelude::*;
use prism_render_shading::{
    classify_material_header_with_context, response_bucket_key_for_header, ResponseBucketKey,
};

use super::post_graph::{PostExecutionBinding, POST_EXECUTION_BINDINGS};

#[derive(Resource, Clone, Copy, Debug)]
pub struct PrismShadingSettings {
    pub max_visible_pixels: u32,
    /// §17.4 (P3-e) quality tier driving the single-lobe sampling budget. `High`
    /// (the default) evaluates every expensive lobe, i.e. the exact path.
    pub shading_quality: prism_render_shading::ShadingQuality,
    /// Continuous host-side multiplier for the expensive-lobe sample budget.
    /// It is clamped to `(0, 1]`; lowering it changes sample counts without a
    /// shader permutation or per-pixel lobe removal.
    pub lobe_budget_scale: f32,
    /// Frame index fed to the single-lobe sampler's blue-noise sequence; the
    /// caller advances it once per frame so TAA can accumulate the estimator.
    pub frame_index: u32,
    pub enable_visibility_buffer: bool,
    pub enable_compute_resolve: bool,
    /// Enables the GTAO ambient-occlusion prepass + compute pass. Requires the
    /// visibility buffer; the resolve stage multiplies indirect light by the
    /// resulting per-pixel visibility.
    pub enable_gtao: bool,
    /// GTAO sampling radius in world units; larger gathers more distant
    /// occluders. Clamped to a small positive minimum by the kernel.
    pub gtao_world_radius: f32,
    /// Fraction of the radius (`0..=1`) at which GTAO distance falloff begins.
    pub gtao_falloff: f32,
    /// GTAO occlusion contrast exponent; `> 1` darkens contact shadows.
    pub gtao_power: f32,
    /// GTAO slice directions swept per pixel (clamped `>= 1`). More slices
    /// reduce banding at proportional cost.
    pub gtao_slice_count: u32,
    /// GTAO marched samples per side per slice (clamped `>= 1`). More steps
    /// catch thinner horizons.
    pub gtao_steps_per_slice: u32,
    /// GTAO spatial-denoise bilateral kernel half-width in pixels (`0` disables
    /// the blur). The denoise covers `(2 * radius + 1)^2` taps.
    pub gtao_denoise_radius: u32,
    /// GTAO denoise Gaussian spatial falloff in pixels; larger smooths harder.
    pub gtao_denoise_spatial_sigma: f32,
    /// GTAO denoise depth edge-stop tolerance as a fraction of the centre
    /// pixel's view depth; smaller preserves silhouettes more aggressively.
    pub gtao_denoise_depth_sigma: f32,
    /// GTAO denoise normal edge-stop sharpness; higher rejects tilted
    /// neighbours faster, preserving occlusion contrast along curved edges.
    pub gtao_denoise_normal_power: f32,
    /// Enables the GTAO temporal accumulation pass. Requires `enable_gtao`;
    /// the pass reprojects last frame's converged AO through the previous
    /// frame's camera transform, variance-clips it to the current
    /// neighbourhood, and exponentially blends the fresh estimate to kill the
    /// under-motion boil. Off by default.
    pub enable_gtao_temporal: bool,
    /// Fraction of the reprojected GTAO history kept when it agrees with the
    /// current neighbourhood (`0..=1`); higher integrates more frames.
    pub gtao_temporal_history_weight: f32,
    /// Floor the GTAO temporal blend weight decays toward on a disocclusion
    /// (`0..=history_weight`); higher keeps a touch of smoothing through it.
    pub gtao_temporal_min_history_weight: f32,
    /// Stddev multiplier for the GTAO temporal variance clip band
    /// (`mean ± gamma·σ`); higher accepts more history before rejecting it.
    pub gtao_temporal_variance_gamma: f32,
    /// Enables image-based lighting: precomputes the split-sum environment
    /// BRDF ("DFG") table so the resolve stage can reconstruct specular
    /// reflectance from prefiltered radiance. Off by default.
    pub enable_ibl: bool,
    /// GGX importance samples integrated per DFG-table texel (clamped `>= 1`).
    /// More samples reduce the table's high-roughness noise at one-time cost.
    pub ibl_dfg_sample_count: u32,
    /// GGX importance samples convolved per prefiltered-radiance texel
    /// (clamped `>= 1`). More samples reduce speckle in glossy reflections
    /// at one-time cost; the convolution reruns only when the probe changes.
    pub ibl_prefilter_sample_count: u32,
    /// Enables the screen-space reflection (SSR) geometry prepass. Requires the
    /// visibility buffer; the prepass rebuilds the reverse-Z device depth and
    /// view-space normal the SSR trace consumes (there is no G-buffer). Off by
    /// default.
    pub enable_ssr: bool,
    /// Enables the production per-view RT dispatch. The dispatch is bounded to
    /// one center-camera probe until a shading consumer requests a larger ray
    /// batch, so enabling it never creates an implicit full-resolution budget.
    pub enable_ray_tracing: bool,
    /// Enables the glossy-specular ReSTIR *reuse* pass. Requires `enable_ssr`
    /// and the visibility buffer: it reconstructs each pixel's view-space glossy
    /// point from the SSR prepass reverse-Z depth and packed `normal_roughness`,
    /// streams the current-frame screen-space GGX candidate into a per-pixel
    /// reservoir, temporally merges the reprojected prior-frame reservoir under
    /// a roughness-tightened confidence cap, and resolves a low-variance
    /// specular estimate (+ confidence) the `spec_denoise` passes and the
    /// energy-conserving composite consume. Off by default.
    pub enable_spec_gi: bool,
    /// Temporal confidence cap `M` the glossy-specular reuse pass clamps the
    /// reprojected prior-frame reservoir to before merging this frame's
    /// candidate (the ReSTIR history clamp; feeds `GpuSpecGiReuseConfig::m_cap`
    /// and the golden `glossy_reservoir` M-cap). Higher values trust more
    /// history (less noise, slower to react); lower values react faster at more
    /// variance. Mirrors the golden base M-cap of `32.0`.
    pub spec_gi_temporal_m_cap: f32,
    /// Base confidence cap fed to the golden `roughness_confidence_cap(roughness,
    /// base_cap)` the reuse merge applies: sharp (low-roughness) surfaces have
    /// their effective cap tightened below this so stale glossy history is
    /// dropped faster where it would smear a crisp reflection, while rough
    /// surfaces keep the full base cap. Mirrors the golden base of `32.0`.
    pub spec_gi_roughness_cap_base: f32,
    /// Roughness reuse tolerance `sigma` the golden `merge_glossy` divides the
    /// roughness delta by when deciding whether two reservoirs describe a
    /// compatible lobe: a smaller sigma rejects neighbours/history whose
    /// roughness differs even slightly (sharper, noisier), a larger one reuses
    /// across a wider roughness band (smoother, risks over-blur). Feeds
    /// `GpuSpecGiReuseConfig::sigma_roughness`.
    pub spec_gi_sigma_roughness: f32,
    /// Enables the glossy-specular ReSTIR **spatial** reuse pass. When the
    /// `spec_gi` subsystem is on, this second screen-space dispatch reads the
    /// completed post-temporal reservoir table (read-only snapshot behind a
    /// render-graph barrier) and pools a frame-jittered disc of neighbour
    /// reservoirs onto each pixel's GGX lobe through the golden
    /// `merge_glossy`, overwriting only the resolved specular+confidence target
    /// (the reservoir history is left pure so spatial correlation never feeds
    /// back into next frame's temporal reuse). This is the standard
    /// screen-space ReSTIR temporal/spatial split (matches UE); it drives the
    /// resolve towards its low-variance estimate before the `spec_denoise`
    /// passes run. On by default whenever `enable_spec_gi` holds.
    pub enable_spec_gi_spatial: bool,
    /// Neighbour-sampling disc radius (framebuffer texels) for the spatial reuse
    /// pass. Taps are drawn on a Fibonacci spiral of this radius; larger values
    /// pool a wider neighbourhood (lower variance, risks cross-surface bleed the
    /// roughness/normal gate must reject), smaller values stay local (sharper,
    /// noisier). Feeds `GpuSpecGiSpatialParams::radius`.
    pub spec_gi_spatial_radius: f32,
    /// Number of spatial neighbour taps pooled per pixel each frame. More taps
    /// converge faster per frame at linear cost; the temporal pass and the
    /// `spec_denoise` filter resolve the residual of a small count across
    /// frames. Feeds `GpuSpecGiSpatialParams::sample_count`.
    pub spec_gi_spatial_sample_count: u32,
    /// Enables the temporal anti-aliasing (TAA) resolve compute pass. Requires
    /// the visibility buffer (for the composited `scene_color` and the
    /// motion-vector G-buffer); the pass motion-reprojects and YCoCg-variance
    /// blends the previous frame into the current one. Off by default. With no
    /// camera jitter yet injected it is a conservative temporal denoise on a
    /// static camera and a mild smoother under motion; the sub-pixel jitter
    /// that turns it into full supersampling lands in a follow-up.
    pub enable_taa: bool,
    /// Enables the screen-space global illumination (SSGI) gather. Requires the
    /// visibility buffer and SSR (it reuses SSR's rebuilt reverse-Z Hi-Z pyramid,
    /// packed `normal_roughness` and current-frame colour pyramid); the gather
    /// casts cosine-weighted hemisphere rays that pick up one indirect diffuse
    /// bounce of on-screen radiance, blended over the resolve's IBL/SH ambient
    /// under a confidence. Off by default.
    /// Enables the UE5-style virtual-shadow-map receiver-generation pass: a
    /// compute pass that reads the camera device depth (currently the SSR
    /// geometry prepass's `R32Float` reverse-Z `scene_depth`, so it also
    /// requires `enable_ssr` until a shared depth prepass is factored out),
    /// reconstructs each pixel's world position, projects it onto the primary
    /// directional light's clipmap plane and writes a per-pixel
    /// `VsmReceiver` the downstream page-request / allocation / sample stages
    /// consume. Off by default; the page-mark, allocation and sample stages
    /// land in follow-up slices and require on-device parity validation.
    pub enable_virtual_shadow: bool,
    pub enable_ssgi: bool,
    /// Cosine-weighted hemisphere rays cast per pixel by the SSGI gather
    /// (clamped `>= 1`). More rays reduce the gather's noise at a linear march
    /// cost ahead of the dedicated denoise stage.
    pub ssgi_sample_count: u32,
    /// View-space march length (view units) for each SSGI hemisphere ray. A
    /// fixed budget keeps the gather bounded independent of scene scale; the
    /// confidence distance-fade tapers the tail so an over-long ray never
    /// hard-cuts.
    pub ssgi_max_distance: f32,
    /// Bilateral SSGI denoise kernel half-width in pixels: each output pixel is
    /// a weighted average of its `(2 * radius + 1)^2` neighbours. Larger radii
    /// smooth more Monte-Carlo noise at a quadratic tap cost. Mirrors the golden
    /// `SsgiDenoiseConfig::radius`.
    pub ssgi_denoise_radius: u32,
    /// Spatial Gaussian sigma (pixels) for the SSGI denoise: how quickly a
    /// neighbour's spatial weight falls off with distance from the centre.
    pub ssgi_denoise_spatial_sigma: f32,
    /// Relative depth edge-stop sigma for the SSGI denoise, scaled by the centre
    /// pixel's linear view depth so the stop stays perspective-correct. Smaller
    /// values hug depth discontinuities tighter (less bleed across seams).
    pub ssgi_denoise_depth_sigma: f32,
    /// Normal edge-stop exponent for the SSGI denoise, applied to
    /// `max(dot(n_centre, n_sample), 0)`. Higher powers reject off-normal
    /// neighbours more aggressively, keeping indirect radiance from creeping
    /// across creases.
    pub ssgi_denoise_normal_power: f32,
    /// Enables the water-surface projected-caustics term: the fragment stage
    /// samples the light-space caustic-intensity texture the
    /// `water_caustics_project` kernel fills and adds the focused-sunlight
    /// contribution onto the underwater refraction (the `Frostbite` / `Crest`
    /// caustic-compositing path). Off by default; a disabled or zero-strength
    /// body samples nothing and keeps the raw refraction.
    pub enable_caustics: bool,
    /// Scalar gain multiplied onto the sampled water caustic intensity before it
    /// is added to the underwater refraction. `1.0` composites the kernel's
    /// physically-folded intensity at face value; higher values exaggerate the
    /// focused light for art direction. Non-positive values disable the term.
    pub caustics_strength: f32,
    /// Enables the histogram auto-exposure + eye-adaptation compute passes.
    /// Requires the visibility buffer (it meters the resolved HDR `scene_color`).
    /// The per-view exposure state buffer is always created and always bound by
    /// the composite, so when this is `false` the composite multiplies by a
    /// stationary `1.0` and the metering/adaptation passes are skipped. Off by
    /// default.
    pub enable_exposure: bool,
    /// Enables the physically based bloom pass. When `false` the whole
    /// dual-filter pyramid (allocation, prefilter/downsample/upsample and the
    /// combine back into `scene_color`) is skipped. Off by default.
    pub enable_bloom: bool,
    /// Luminance above which a pixel starts to bloom (pre-exposed HDR units).
    pub bloom_threshold: f32,
    /// Soft-threshold knee width around `bloom_threshold` (`>= 0`; `0` is a
    /// hard cutoff). Widens the roll-off so bright features fade in smoothly.
    pub bloom_knee: f32,
    /// Blend weight of the accumulated bloom over the scene in the combine.
    pub bloom_intensity: f32,
    /// Tent-upsample spread radius (`0..=1`); widens the halo without changing
    /// its total energy.
    pub bloom_radius: f32,
    /// Lowest EV100 the auto-exposure metering may settle to (bright-scene
    /// clamp). Fed to the resolve pass's [`AutoExposureSettings`].
    pub exposure_min_ev100: f32,
    /// Highest EV100 the auto-exposure metering may settle to (dark-scene
    /// clamp).
    pub exposure_max_ev100: f32,
    /// Exposure compensation in stops added to the metered EV100 (positive
    /// darkens, photographic convention).
    pub exposure_compensation_stops: f32,
    /// Eye-adaptation speed when brightening (target brighter than current), in
    /// 1/seconds. Higher adapts faster.
    pub exposure_speed_up: f32,
    /// Eye-adaptation speed when darkening (target darker than current), in
    /// 1/seconds. Higher adapts faster.
    pub exposure_speed_down: f32,
    /// Lowest log2 luminance the metering histogram resolves (bin 0's lower
    /// edge). Shared by the histogram build and the resolve reduction; they
    /// must agree or bin mapping is wrong.
    pub exposure_histogram_min_log2: f32,
    /// Highest log2 luminance the metering histogram resolves (last bin's upper
    /// edge).
    pub exposure_histogram_max_log2: f32,
    /// Fraction of the darkest pixels discarded before averaging, in `[0, 1)`
    /// (rejects dark background).
    pub exposure_low_percent: f32,
    /// Fraction of the brightest pixels discarded before averaging, in `[0, 1)`
    /// (rejects pinprick highlights).
    pub exposure_high_percent: f32,
}

impl PrismShadingSettings {
    /// Effective, model-preserving sample budget shared by pass consumers.
    #[inline]
    pub fn lobe_sample_budget(&self) -> prism_render_shading::LobeSampleBudget {
        self.shading_quality
            .budget()
            .with_global_scale(self.lobe_budget_scale)
    }
}

impl Default for PrismShadingSettings {
    fn default() -> Self {
        Self {
            max_visible_pixels: 3840 * 2160,
            shading_quality: prism_render_shading::ShadingQuality::High,
            lobe_budget_scale: 1.0,
            frame_index: 0,
            enable_visibility_buffer: false,
            enable_compute_resolve: false,
            enable_gtao: false,
            gtao_world_radius: 1.0,
            gtao_falloff: 0.6,
            gtao_power: 1.0,
            gtao_slice_count: 4,
            gtao_steps_per_slice: 8,
            gtao_denoise_radius: 2,
            gtao_denoise_spatial_sigma: 2.0,
            gtao_denoise_depth_sigma: 0.05,
            gtao_denoise_normal_power: 8.0,
            enable_gtao_temporal: false,
            gtao_temporal_history_weight: 0.9,
            gtao_temporal_min_history_weight: 0.0,
            gtao_temporal_variance_gamma: 1.0,
            enable_ibl: false,
            ibl_dfg_sample_count: 1024,
            ibl_prefilter_sample_count: 256,
            enable_ssr: false,
            enable_ray_tracing: false,
            enable_spec_gi: false,
            spec_gi_temporal_m_cap: 32.0,
            spec_gi_roughness_cap_base: 32.0,
            spec_gi_sigma_roughness: 0.25,
            enable_spec_gi_spatial: true,
            spec_gi_spatial_radius: 16.0,
            spec_gi_spatial_sample_count: 4,
            enable_taa: false,
            enable_virtual_shadow: false,
            enable_ssgi: false,
            ssgi_sample_count: 8,
            ssgi_max_distance: 8.0,
            // Mirror the golden `SsgiDenoiseConfig::default()` bilateral tunables.
            ssgi_denoise_radius: 2,
            ssgi_denoise_spatial_sigma: 2.0,
            ssgi_denoise_depth_sigma: 0.05,
            ssgi_denoise_normal_power: 8.0,
            enable_caustics: false,
            caustics_strength: 1.0,
            enable_exposure: false,
            enable_bloom: false,
            bloom_threshold: 1.0,
            bloom_knee: 0.5,
            bloom_intensity: 0.04,
            bloom_radius: 1.0,
            exposure_min_ev100: -8.0,
            exposure_max_ev100: 16.0,
            exposure_compensation_stops: 0.0,
            exposure_speed_up: 3.0,
            exposure_speed_down: 1.0,
            exposure_histogram_min_log2: -10.0,
            exposure_histogram_max_log2: 12.0,
            exposure_low_percent: 0.5,
            exposure_high_percent: 0.1,
        }
    }
}

#[derive(Resource, Clone, Debug, Default, Eq, PartialEq)]
pub struct PrismShadingDiagnostics {
    pub visible_work_items: u32,
    pub classified_materials: u32,
    pub bucket_counts: BTreeMap<ResponseBucketKey, u32>,
    pub stale_materials: u32,
    pub unsupported_materials: u32,
    pub visibility_buffer_active: bool,
    pub compute_resolve_active: bool,
    pub native_barycentrics: bool,
    /// GPU-observed classification fault counters read back one frame late from
    /// the per-view `diagnostics` buffer the `classify_count` / `scatter_work`
    /// passes populate. Distinct from the CPU-mirror `stale_materials` /
    /// `unsupported_materials` (which count registry work items, not shaded
    /// pixels); this is the ground truth of what the device actually classified.
    pub gpu_classification: GpuClassificationCounters,
}

/// GPU-observed material-classification fault counters, decoded from the
/// per-view `diagnostics` storage buffer (`shaders/material_classification.wesl`).
///
/// Slot semantics (atomic counters, per shaded pixel):
/// - `background_pixels`: uncovered / no-geometry pixels (`diagnostics[0]`); a
///   normal, non-error condition kept for coverage accounting.
/// - `stale_pixels`: pixels whose material index was out of range, or whose
///   material was inactive / had a mismatched generation (`diagnostics[1]`).
/// - `unsupported_pixels`: pixels whose material resolved to a shading class
///   outside the supported range (`diagnostics[2]`).
/// - `overflow_pixels`: pixels dropped because the compacted work list exceeded
///   its capacity during scatter (`diagnostics[3]`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GpuClassificationCounters {
    pub background_pixels: u32,
    pub stale_pixels: u32,
    pub unsupported_pixels: u32,
    pub overflow_pixels: u32,
}

impl GpuClassificationCounters {
    /// Saturating element-wise sum, used to aggregate multiple views' counters
    /// into the single global [`PrismShadingDiagnostics`] resource.
    pub fn saturating_add(self, other: Self) -> Self {
        Self {
            background_pixels: self
                .background_pixels
                .saturating_add(other.background_pixels),
            stale_pixels: self.stale_pixels.saturating_add(other.stale_pixels),
            unsupported_pixels: self
                .unsupported_pixels
                .saturating_add(other.unsupported_pixels),
            overflow_pixels: self.overflow_pixels.saturating_add(other.overflow_pixels),
        }
    }

    /// True when the device reported a real fault (stale material, unsupported
    /// shading class, or work-list overflow). Background pixels are not faults.
    pub fn has_faults(self) -> bool {
        self.stale_pixels != 0 || self.unsupported_pixels != 0 || self.overflow_pixels != 0
    }
}

pub(crate) fn detect_shading_capabilities(
    device: Res<bevy_render::renderer::RenderDevice>,
    mut diagnostics: ResMut<PrismShadingDiagnostics>,
) {
    diagnostics.native_barycentrics = device
        .features()
        .contains(bevy_render::render_resource::WgpuFeatures::SHADER_BARYCENTRICS);
}

#[derive(Resource)]
pub(crate) struct ShadingFrameGraph {
    pub(crate) compiled: prism_render_graph::ExecutionPlan,
    pub(crate) post_execution_bindings: &'static [PostExecutionBinding],
}

pub(crate) fn prepare_shading_work(
    settings: Res<PrismShadingSettings>,
    frame_graph: Res<ShadingFrameGraph>,
    visibility: Res<super::super::visibility::runtime::UnifiedVisibilityState>,
    materials: Res<super::super::material::runtime::RenderMaterialRegistry>,
    mut diagnostics: ResMut<PrismShadingDiagnostics>,
) {
    debug_assert_eq!(
        frame_graph.compiled.order.len(),
        frame_graph.compiled.pass_count(),
    );
    debug_assert_eq!(
        frame_graph.compiled.position_by_pass.len(),
        frame_graph.compiled.declared_pass_count,
    );
    debug_assert_eq!(frame_graph.post_execution_bindings, POST_EXECUTION_BINDINGS);
    // The GPU-observed counters are owned by the classification readback bridge
    // (populated at RenderGraph `Begin`); preserve them across this full-struct
    // CPU recompute so the one-frame-late device data is not clobbered.
    let gpu_classification = diagnostics.gpu_classification;
    *diagnostics = shading_diagnostics(
        &settings,
        diagnostics.native_barycentrics,
        materials.registry.execution_tables(),
        visibility.frame.work_items.iter().map(|work| {
            materials
                .registry
                .get(work.material)
                .map(|record| record.header(0, 0, 0))
        }),
    );
    diagnostics.gpu_classification = gpu_classification;
}

fn shading_diagnostics(
    settings: &PrismShadingSettings,
    native_barycentrics: bool,
    execution: Option<&prism_render_material::MaterialExecutionTables>,
    materials: impl IntoIterator<Item = Option<prism_render_material::GpuMaterialHeader>>,
) -> PrismShadingDiagnostics {
    let mut diagnostics = PrismShadingDiagnostics {
        visibility_buffer_active: settings.enable_visibility_buffer,
        compute_resolve_active: settings.enable_visibility_buffer
            && settings.enable_compute_resolve,
        native_barycentrics,
        ..Default::default()
    };
    for header in materials {
        diagnostics.visible_work_items = diagnostics.visible_work_items.saturating_add(1);
        let Some(header) = header else {
            diagnostics.stale_materials = diagnostics.stale_materials.saturating_add(1);
            continue;
        };
        let classification = classify_material_header_with_context(&header, execution, u32::MAX)
            .and_then(|_| response_bucket_key_for_header(&header, execution, u32::MAX));
        match classification {
            Ok(key) => {
                diagnostics.classified_materials =
                    diagnostics.classified_materials.saturating_add(1);
                let count = diagnostics.bucket_counts.entry(key).or_default();
                *count = count.saturating_add(1);
            }
            Err(_) => {
                diagnostics.unsupported_materials =
                    diagnostics.unsupported_materials.saturating_add(1);
            }
        }
    }
    diagnostics
}

#[cfg(test)]
mod tests {
    use super::*;

    // Execute the real ECS system twice: the compiled declaration, not a
    // separately maintained literal, owns the runtime pass-count invariant.
    #[test]
    fn prepare_shading_work_uses_declared_count_and_preserves_readback() {
        let mut world = World::new();
        let graph = super::super::graph::shading_frame_graph();
        let declared = graph.passes().len();
        let compiled = graph.compile().unwrap();
        assert_eq!(compiled.declared_pass_count, declared);
        world.insert_resource(ShadingFrameGraph {
            compiled,
            post_execution_bindings: POST_EXECUTION_BINDINGS,
        });
        world.insert_resource(PrismShadingSettings::default());
        world.insert_resource(
            super::super::super::visibility::runtime::UnifiedVisibilityState::default(),
        );
        world.insert_resource(
            super::super::super::material::runtime::RenderMaterialRegistry::default(),
        );
        let counters = GpuClassificationCounters {
            background_pixels: 7,
            stale_pixels: 3,
            unsupported_pixels: 2,
            overflow_pixels: 1,
        };
        world.insert_resource(PrismShadingDiagnostics {
            native_barycentrics: true,
            gpu_classification: counters,
            ..Default::default()
        });
        let mut schedule = Schedule::default();
        schedule.add_systems(prepare_shading_work);
        for _ in 0..2 {
            schedule.run(&mut world);
            let diagnostics = world.resource::<PrismShadingDiagnostics>();
            assert!(diagnostics.native_barycentrics);
            assert_eq!(diagnostics.gpu_classification, counters);
        }
    }

    #[test]
    fn settings_require_visibility_before_compute_resolve() {
        let settings = PrismShadingSettings {
            enable_visibility_buffer: false,
            enable_compute_resolve: true,
            ..Default::default()
        };
        let diagnostics = PrismShadingDiagnostics {
            visibility_buffer_active: settings.enable_visibility_buffer,
            compute_resolve_active: settings.enable_visibility_buffer
                && settings.enable_compute_resolve,
            ..Default::default()
        };
        assert!(!diagnostics.compute_resolve_active);
    }

    #[test]
    fn default_lobe_budget_preserves_the_sky_multiscatter_baseline() {
        let budget = PrismShadingSettings::default().lobe_sample_budget();
        assert_eq!(budget.multiscatter_dir_samples, 64);
        assert_eq!(budget.multiscatter_march_samples, 16);
    }

    #[test]
    fn lobe_budget_scale_is_clamped_without_breaking_model_floors() {
        let minimum = PrismShadingSettings {
            lobe_budget_scale: 0.0,
            ..Default::default()
        }
        .lobe_sample_budget();
        assert_eq!(
            minimum.multiscatter_dir_samples,
            prism_render_shading::LobeSampleBudget::MIN_MULTISCATTER_DIR
        );
        assert_eq!(
            minimum.multiscatter_march_samples,
            prism_render_shading::LobeSampleBudget::MIN_MULTISCATTER_MARCH
        );

        for scale in [f32::NAN, f32::INFINITY, 2.0] {
            let settings = PrismShadingSettings {
                lobe_budget_scale: scale,
                ..Default::default()
            };
            assert_eq!(
                settings.lobe_sample_budget(),
                prism_render_shading::ShadingQuality::High.budget()
            );
        }
    }

    #[test]
    fn diagnostics_classify_models_and_reject_stale_or_non_surface_work() {
        let mut principled = prism_render_material::fallback_material_header(1);
        principled.generation = 2;
        let npr = prism_render_material::fallback_material_header(1);
        let mut transparent = prism_render_material::fallback_material_header(1);
        transparent.render_class = prism_render_material::MaterialRenderClass::Transparent as u32;
        let diagnostics = shading_diagnostics(
            &PrismShadingSettings::default(),
            true,
            None,
            [Some(principled), Some(npr), Some(transparent), None],
        );

        assert_eq!(diagnostics.visible_work_items, 4);
        assert_eq!(diagnostics.classified_materials, 2);
        assert_eq!(
            diagnostics.bucket_counts
                [&response_bucket_key_for_header(&principled, None, u32::MAX).unwrap()],
            2
        );
        assert_eq!(diagnostics.unsupported_materials, 1);
        assert_eq!(diagnostics.stale_materials, 1);
        assert!(diagnostics.native_barycentrics);
    }
}
