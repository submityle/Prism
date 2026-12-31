//! Bounded, standalone GPU software-BVH trace pass.
//!
//! The packed geometry ABI is the architecture crate's `GpuBvhBuffers` ABI:
//! 12 `u32` words per node and triangle. This module consumes those words
//! directly and performs a bounded stack traversal in WGSL.

use std::{borrow::Cow, sync::Arc};

use crate::lighting::{
    ExtractedLightingInputs, LightingAreaInput, LightingGiCandidateInput,
    LightingMaterialProof, LightingSurfaceInput,
};
use crate::lighting_gpu::LightingGiCandidateTarget;
use crate::material::DEFAULT_TEXTURE_HEAP_CAPACITY as MATERIAL_TEXTURE_HEAP_CAPACITY;
use crate::material::{
    MaterialFrameSnapshotBundle, MaterialVtLeaseSnapshot, NativeMaterialTextureBindingOwner,
};
use prism_ecs::prelude::Resource;
use prism_render_architecture::lighting::raygen::{
    append_surface_gi_rays, GiRay, SurfaceRayGenInput,
};
use prism_render_architecture::ray_scene::ray_differential::PathRayDifferential;
use prism_render_architecture::ray_scene::{
    native_material_evaluator::native_gi_texture_row_is_valid, GpuBvhBuffers,
    NativeGiMaterialEvaluationRecord, NativeGiMaterialEvaluatorConfig, RayHitAttributeRecord,
    RayHitMaterialSnapshot, NATIVE_GI_MATERIAL_EVALUATOR_ABI_VERSION,
    NATIVE_GI_EXECUTION_TABLE_BINDING, NATIVE_GI_LIGHT_TREE_BINDING,
    NATIVE_GI_MATERIAL_EVALUATOR_CONFIG_WORDS, NODE_WORDS, TRIANGLE_WORDS,
};
use prism_render_driver as rhi;
use rhi::{RenderDevice, RenderQueue};

const EXECUTION_PLAN_ROW_WORDS: usize = prism_render_material::EXECUTION_PLAN_ROW_WORDS;
const EXECUTION_PROGRAM_ROW_WORDS: usize = 5;

mod incident_lighting;
pub use incident_lighting::NativeGiIncidentLighting;
mod covered_gpu;
mod covered_reference;
pub use covered_reference::{trace_covered_reference, CoveredTraceHit, TraceMaterialCoverage};
mod scene_layout;
use scene_layout::PackedSceneLayout;
pub(crate) mod gi_feedback;
mod ray_footprint;
pub use gi_feedback::{TraceGiFeedbackConfig, TraceGiFeedbackRegion, GI_FEEDBACK_SAMPLE_WORDS};
mod receiver_footprint;
use receiver_footprint::ReceiverFootprintCache;
pub use receiver_footprint::{
    LightingReceiverContext, LightingReceiverView, ReceiverFootprintReport,
    ReceiverFootprintUnavailable, ReceiverViewRejection,
};
mod resource_lifetime;
use resource_lifetime::TraceResourceLifetime;
mod upload_state;
use upload_state::TraceUploadState;
mod light_tree_upload;
mod scene_snapshot;
use scene_snapshot::NativeSceneCache;
mod gi_views;
pub use gi_views::{
    GiDiagnostics, GiFrameInput, GiFrameTrace, GiViewBudget, GiViewBudgetLimit, GiViewDiagnostic,
    GiViewKey, GiViewOutcome, GiViewRequest, GiViewTrace,
};
use gi_views::TraceViewSlot;

const WORKGROUP_SIZE: u32 = 64;
const MAX_STACK: usize = 64;
const MAX_NODE_COUNT: usize = 1_000_000;
const MAX_TRIANGLE_COUNT: usize = 2_000_000;
const MAX_RAY_COUNT: usize = 1_000_000;
pub(crate) const RAY_WORDS: usize =
    prism_render_architecture::ray_scene::native_material_evaluator::NATIVE_GI_TRACE_RAY_WORDS;
const HIT_WORDS: usize =
    prism_render_architecture::ray_scene::native_material_evaluator::NATIVE_GI_TRACE_HIT_WORDS;
/// Host GI trace work is explicitly bounded to 64 rays for each of 1024
/// extracted surfaces; a following GPU pass builds surface-major candidates.
pub const MAX_HOST_TRACE_RAYS: usize = 65_536;
/// Bound matching the architecture lighting surface budget and sample policy.
pub const MAX_HOST_TRACE_RAYS_PER_SURFACE: u32 = 64;
pub(crate) const HOST_TRACE_OUTPUT_BYTES: u64 = (MAX_HOST_TRACE_RAYS * HIT_WORDS * 4) as u64;

/// Input ray, with a closed lower and upper parameter interval.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TraceRay {
    /// World-space ray origin.
    pub origin: [f32; 3],
    /// Inclusive lower ray parameter.
    pub t_min: f32,
    /// World-space ray direction; it need not be normalized.
    pub direction: [f32; 3],
    /// Inclusive upper ray parameter.
    pub t_max: f32,
    /// Solid-angle density of the sampled direction.
    pub direction_pdf: f32,
    /// Deterministic reservoir-selection variate, shared by CPU and GPU paths.
    pub selection_u01: f32,
    /// Checked unit ray and derivatives in the producer's two sample axes.
    /// When present its base origin/direction must exactly match this ray.
    /// Unknown footprints remain explicit and cannot shade authored textures.
    pub differentials: Option<PathRayDifferential>,
}

/// Stable result. A miss has `hit == false`, `primitive == u32::MAX`, and zero
/// `t/u/v`; traversal faults are returned as errors, never disguised as misses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TraceHit {
    /// Whether the ray intersects a triangle in the interval.
    pub hit: bool,
    /// Stable primitive identifier, or `u32::MAX` for a miss.
    pub primitive: u32,
    /// Packed triangle record index, or `u32::MAX` for a miss.
    pub triangle_index: u32,
    /// Stable instance identity carried by the hit payload.
    pub instance_id: u32,
    /// Stable geometry identity carried by the hit payload.
    pub geometry_id: u32,
    /// Material content generation carried by the hit payload.
    pub material_index: u32,
    /// Material content generation carried by the hit payload.
    pub material_generation: u32,
    /// Published material-record revision carried by the hit payload.
    pub material_revision: u32,
    /// Material snapshot epoch carried by the hit payload.
    pub material_epoch: u64,
    /// Verified plan/program/package/permutation proof carried by the hit.
    pub execution_binding: [u32; 5],
    /// Interpolated texture coordinate carried by the hit payload.
    pub uv: [f32; 2],
    /// Interpolated shading normal carried by the hit payload.
    pub shading_normal: [f32; 3],
    /// World-space intersection, independent of authored or normal-map frames.
    pub position: [f32; 3],
    /// Unit world-space winding normal from the intersected triangle edges.
    pub geometry_normal: [f32; 3],
    /// Known UV derivatives in the producer's sample axes, or explicitly unknown.
    pub uv_differentials: Option<[[f32; 2]; 2]>,
    /// Interpolated tangent and handedness carried by the hit payload.
    pub tangent: [f32; 4],
    /// Ray parameter of the nearest hit; zero for a miss.
    pub t: f32,
    /// First barycentric coordinate; zero for a miss.
    pub u: f32,
    /// Second barycentric coordinate; zero for a miss.
    pub v: f32,
}

impl TraceHit {
    const MISS: Self = Self {
        hit: false,
        primitive: u32::MAX,
        triangle_index: u32::MAX,
        instance_id: u32::MAX,
        geometry_id: u32::MAX,
        material_index: u32::MAX,
        material_generation: u32::MAX,
        material_revision: u32::MAX,
        material_epoch: u64::MAX,
        execution_binding: [u32::MAX; 5],
        uv: [0.0; 2],
        shading_normal: [0.0; 3],
        position: [0.0; 3],
        geometry_normal: [0.0; 3],
        uv_differentials: None,
        tangent: [0.0; 4],
        t: 0.0,
        u: 0.0,
        v: 0.0,
    };

    /// Returns the material snapshot identity committed with this hit.
    #[must_use]
    pub const fn material_snapshot(self) -> RayHitMaterialSnapshot {
        RayHitMaterialSnapshot {
            material_index: self.material_index,
            material_generation: self.material_generation,
            material_revision: self.material_revision,
            material_epoch: self.material_epoch,
            execution_binding: self.execution_binding,
        }
    }
}

/// Invalid input to [`build_gi_candidates_reference`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GiCandidateReferenceError {
    /// A surface batch is empty or ray count is not divisible by surface count.
    InvalidBatchShape,
    /// A surface position, normal, or albedo is non-finite or outside its domain.
    InvalidSurface(usize),
    /// A ray is invalid, including a non-positive/non-finite direction PDF.
    InvalidRay(usize),
    /// The hit record is internally inconsistent or contains invalid values.
    InvalidHit(usize),
    /// A hit refers to a triangle outside the packed scene or disagrees with its primitive.
    InvalidTriangleIndex(usize),
    /// A committed hit has no validated instance/geometry/material identity
    /// and surface attributes, so secondary shading is rejected.
    MissingHitAttributes(usize),
    /// The hit payload disagrees with the packed triangle's authoritative
    /// attributes or contains an invalid interpolated normal/UV.
    InvalidHitAttributes(usize),
    /// The outgoing-radiance table does not cover every packed triangle.
    RadianceCountMismatch { expected: usize, actual: usize },
    /// Outgoing radiance contains a negative or non-finite channel.
    InvalidRadiance(usize),
    /// The incident-light publication is unavailable or fails its own validation.
    InvalidIncidentLighting(TraceGpuError),
    /// The hit-albedo table does not cover every packed triangle.
    IncidentAlbedoCountMismatch { expected: usize, actual: usize },
    /// A hit albedo contains a negative or non-finite channel.
    InvalidIncidentAlbedo(usize),
    /// The packed BVH failed validation.
    InvalidScene(TraceGpuError),
}

/// Analytic incident light sampled at secondary hit points, plus the diffuse
/// albedo of the surfaces those hit points belong to.
///
/// `albedo` is indexed by packed triangle record index, matching
/// `outgoing_radiance`: a scene without a material table can still exercise the
/// incident term by giving one diffuse albedo per packed triangle.
#[derive(Clone, Copy, Debug)]
pub struct GiHitIncident<'a> {
    /// Diffuse albedo of the hit surface, one entry per packed triangle.
    pub albedo: &'a [[f32; 3]],
    /// Published analytic scene lights, sampled at the hit point.
    pub lighting: NativeGiIncidentLighting<'a>,
}

/// Builds one solid-angle-measure RIS proposal batch per surface from trace results.
///
/// Rays and hits are surface-major: all rays for surface 0, then surface 1, etc.
/// The per-surface batch length is the proposal count `N`; misses and zero-target
/// hits remain present, preserving the estimator denominator. `outgoing_radiance`
/// is indexed by packed triangle record index. The target is the luminance of
/// `albedo * Le * max(n_primary·direction, 0) / π` (Lambert integrand in solid
/// angle); `source_pdf` is exactly the sampled direction density.
pub fn build_gi_candidates_reference(
    scene: &PackedTraceScene,
    rays: &[TraceRay],
    hits: &[TraceHit],
    surfaces: &[LightingSurfaceInput],
    stable_surface_ids: &[u64],
    frame_index: u64,
    outgoing_radiance: &[[f32; 3]],
) -> Result<Vec<Vec<LightingGiCandidateInput>>, GiCandidateReferenceError> {
    build_gi_candidates_reference_inner(
        scene,
        rays,
        hits,
        surfaces,
        stable_surface_ids,
        frame_index,
        outgoing_radiance,
        None,
    )
}

/// [`build_gi_candidates_reference`] with the analytic incident term at every
/// secondary hit included in the candidate radiance.
///
/// The candidate radiance becomes the hit point's one-bounce outgoing radiance
/// `Le + albedo_hit/π · Σ_i E_i · max(N_hit·L_i, 0) · visibility_i`, where `Le`
/// is the same `outgoing_radiance` table the emission-only reference takes and
/// the sum is [`gi_incident_diffuse_radiance`]. Without `incident`, the emission
/// -only reference stays bit-identical: it measures "light leaving the hit
/// triangle on its own", never the light arriving at it.
pub fn build_gi_candidates_reference_with_incident(
    scene: &PackedTraceScene,
    rays: &[TraceRay],
    hits: &[TraceHit],
    surfaces: &[LightingSurfaceInput],
    stable_surface_ids: &[u64],
    frame_index: u64,
    outgoing_radiance: &[[f32; 3]],
    incident: &GiHitIncident<'_>,
) -> Result<Vec<Vec<LightingGiCandidateInput>>, GiCandidateReferenceError> {
    build_gi_candidates_reference_inner(
        scene,
        rays,
        hits,
        surfaces,
        stable_surface_ids,
        frame_index,
        outgoing_radiance,
        Some(incident),
    )
}

/// One-bounce diffuse response of a secondary hit point to the published
/// analytic scene lights.
///
/// `albedo/π · Σ_i E_i · max(N_hit·L_i, 0) · visibility_i`, evaluated in the
/// same order and with the same constants as the GPU evaluator and the direct
/// lane: directionals contribute `illuminance` along their normalized
/// `direction_to_light`; punctuals/spots contribute
/// `intensity / max(d², 1e-4)` scaled by the range window
/// `(1 - min(d²/range², 1)²)²` and, for spots, by `cone²` of
/// `clamp(dot(spot_direction, -L), 0, 1)` scaled by `spot_scale` and offset.
/// Areas contribute the four-sample quadrature the composite lane uses
/// (`composite_evaluate_program`, `lighting_gpu.rs:1868` and `:2024`):
/// `E = radiance · measure · 0.25 · cos_source / d²` per sample, then
/// `E · max(N_hit·L, 0) · visibility`.
pub fn gi_incident_diffuse_radiance(
    albedo: [f32; 3],
    position: [f32; 3],
    normal: [f32; 3],
    lighting: &NativeGiIncidentLighting<'_>,
) -> Result<[f32; 3], TraceGpuError> {
    if !albedo.into_iter().all(|v| v.is_finite() && v >= 0.0) {
        return Err(TraceGpuError::InvalidIncidentLighting);
    }
    let inputs = match lighting {
        NativeGiIncidentLighting::Analytic(inputs) => *inputs,
        NativeGiIncidentLighting::Unavailable => {
            return Err(TraceGpuError::IncidentLightingUnavailable);
        }
        #[cfg(test)]
        NativeGiIncidentLighting::UnitNormalProbe => {
            return Err(TraceGpuError::IncidentLightingUnavailable);
        }
    };
    lighting.validate()?;
    let mut irradiance = [0.0_f32; 3];
    for light in &inputs.directionals {
        let length = dot(light.direction_to_light, light.direction_to_light).sqrt();
        let direction = mul(light.direction_to_light, length.recip());
        let cosine = dot(normal, direction).max(0.0);
        // `E = illuminance * visibility` first, then `E * cos`: the composite
        // lane publishes `E` and multiplies the cosine inside the BSDF, and
        // regrouping that product moves the last bits.
        let illuminance = mul(light.illuminance, light.visibility);
        for channel in 0..3 {
            irradiance[channel] += illuminance[channel] * cosine;
        }
    }
    for light in &inputs.punctuals {
        let delta = [
            light.position[0] - position[0],
            light.position[1] - position[1],
            light.position[2] - position[2],
        ];
        let distance_squared = dot(delta, delta);
        if distance_squared <= 1.0e-8 {
            // Coincident light and hit point: no defined direction.
            return Err(TraceGpuError::InvalidIncidentLighting);
        }
        let direction = mul(delta, distance_squared.sqrt().recip());
        let mut attenuation = distance_squared.max(1.0e-4).recip();
        if light.range > 0.0 {
            let ratio = (distance_squared / (light.range * light.range)).min(1.0);
            let window = (1.0 - ratio * ratio).max(0.0);
            attenuation *= window * window;
        }
        if light.spot_scale != 0.0 {
            let cone = (dot(light.direction, [-direction[0], -direction[1], -direction[2]])
                * light.spot_scale
                + light.spot_offset)
                .clamp(0.0, 1.0);
            attenuation *= cone * cone;
        }
        let cosine = dot(normal, direction).max(0.0);
        // Same grouping as `punctual_attenuation` in `lighting_gpu.rs`, which
        // folds visibility into the attenuation before the BSDF sees `E`.
        let attenuation = attenuation * light.visibility;
        for channel in 0..3 {
            irradiance[channel] += light.intensity[channel] * attenuation * cosine;
        }
    }
    for light in &inputs.areas {
        let measure = incident_area_measure(light);
        if !measure.is_finite() || measure <= 0.0 {
            continue;
        }
        let visibility = (light.shape_kind[1] as f32).clamp(0.0, 1.0);
        for sample_index in 0..4_u32 {
            let point = incident_area_sample(light, sample_index);
            let to_light = sub(point, position);
            let distance_squared = dot(to_light, to_light);
            if !distance_squared.is_finite() || distance_squared <= 1.0e-8 {
                continue;
            }
            let direction = mul(to_light, distance_squared.sqrt().recip());
            let cosine = dot(normal, direction).max(0.0);
            let cosine_source = incident_area_source_cosine(light, point, direction);
            // Same grouping as the composite loop: the quadrature weight and
            // the four-sample average are folded into `E`, and visibility is
            // applied with the cosine afterwards.
            let illuminance = mul(
                truncate3(light.radiance),
                measure * 0.25 * cosine_source / distance_squared,
            );
            for channel in 0..3 {
                irradiance[channel] += illuminance[channel] * cosine * visibility;
            }
        }
    }
    let pi = core::f32::consts::PI;
    Ok([
        albedo[0] * irradiance[0] / pi,
        albedo[1] * irradiance[1] / pi,
        albedo[2] * irradiance[2] / pi,
    ])
}

// The helpers below duplicate `crate::lighting::{area_sample, area_measure,
// basis_tangent, basis_bitangent}` (`lighting.rs:1581`, `:1626`, `:1642`,
// `:1652`), which are private to that module. They are reproduced verbatim in
// sample order and constants so the oracle cannot drift from
// `evaluate_area_direct`; delete them once those functions are shared.

/// Mirrors `crate::lighting::area_sample` (`lighting.rs:1581`).
fn incident_area_sample(light: &LightingAreaInput, sample_index: u32) -> [f32; 3] {
    let index = sample_index as usize;
    let origin = truncate3(light.origin);
    let vector_a = truncate3(light.vector_a);
    if light.shape_kind[0] == 0 {
        let uv = [
            [-0.57735026, -0.57735026],
            [0.57735026, -0.57735026],
            [-0.57735026, 0.57735026],
            [0.57735026, 0.57735026],
        ][index];
        return add(
            add(
                origin,
                mul(truncate3(light.vector_b), light.shape[0] * uv[0]),
            ),
            mul(truncate3(light.vector_c), light.shape[1] * uv[1]),
        );
    }
    if light.shape_kind[0] == 1 {
        let offsets = [[0.5, 0.0], [-0.5, 0.0], [0.0, 0.5], [0.0, -0.5]][index];
        return add(
            add(
                origin,
                mul(
                    incident_basis_tangent(vector_a),
                    light.shape[0] * offsets[0],
                ),
            ),
            mul(
                incident_basis_bitangent(vector_a),
                light.shape[0] * offsets[1],
            ),
        );
    }
    let axis = normalize_or(sub(vector_a, origin), [0.0, 1.0, 0.0]);
    let t = [0.125, 0.375, 0.625, 0.875][index];
    let angle: f32 = [0.0, 1.5707963, 3.1415927, 4.712389][index];
    let center = add(origin, mul(sub(vector_a, origin), t));
    let radial = add(
        mul(incident_basis_tangent(axis), angle.cos()),
        mul(incident_basis_bitangent(axis), angle.sin()),
    );
    add(center, mul(radial, light.shape[0]))
}

/// Mirrors `crate::lighting::area_measure` (`lighting.rs:1626`).
fn incident_area_measure(light: &LightingAreaInput) -> f32 {
    let pi = core::f32::consts::PI;
    if light.shape_kind[0] == 0 {
        return 4.0 * light.shape[0] * light.shape[1];
    }
    if light.shape_kind[0] == 1 {
        return pi * light.shape[0] * light.shape[0];
    }
    let span = sub(truncate3(light.vector_a), truncate3(light.origin));
    let length = dot(span, span).sqrt();
    2.0 * pi * light.shape[0] * length + 4.0 * pi * light.shape[0] * light.shape[0]
}

/// Mirrors `composite_area_source_cosine` (`lighting_gpu.rs:1568`).
fn incident_area_source_cosine(
    light: &LightingAreaInput,
    point: [f32; 3],
    direction: [f32; 3],
) -> f32 {
    let towards_light = mul(direction, -1.0);
    if light.shape_kind[0] == 0 || light.shape_kind[0] == 1 {
        return dot(
            normalize_or(truncate3(light.vector_a), [0.0, -1.0, 0.0]),
            towards_light,
        )
        .max(0.0);
    }
    let axis = normalize_or(
        sub(truncate3(light.vector_a), truncate3(light.origin)),
        [0.0, 1.0, 0.0],
    );
    let center = mul(add(truncate3(light.origin), truncate3(light.vector_a)), 0.5);
    let radial = normalize_or(sub(point, center), incident_basis_tangent(axis));
    dot(radial, towards_light).max(0.0)
}

/// Mirrors `crate::lighting::basis_tangent` (`lighting.rs:1642`).
fn incident_basis_tangent(direction: [f32; 3]) -> [f32; 3] {
    let n = normalize_or(direction, [0.0, 1.0, 0.0]);
    let reference = if n[1].abs() > 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    normalize_or(cross(reference, n), [1.0, 0.0, 0.0])
}

/// Mirrors `crate::lighting::basis_bitangent` (`lighting.rs:1652`).
fn incident_basis_bitangent(direction: [f32; 3]) -> [f32; 3] {
    let n = normalize_or(direction, [0.0, 1.0, 0.0]);
    normalize_or(cross(n, incident_basis_tangent(n)), [0.0, 0.0, 1.0])
}

/// First three lanes of a packed light row.
fn truncate3(value: [f32; 4]) -> [f32; 3] {
    [value[0], value[1], value[2]]
}

/// Mirrors `crate::lighting::normalize_or` (`lighting.rs:1741`).
fn normalize_or(value: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let length_squared = dot(value, value);
    if length_squared.is_finite() && length_squared > 1.0e-12 {
        mul(value, length_squared.sqrt().recip())
    } else {
        fallback
    }
}

#[allow(clippy::too_many_arguments)]
fn build_gi_candidates_reference_inner(
    scene: &PackedTraceScene,
    rays: &[TraceRay],
    hits: &[TraceHit],
    surfaces: &[LightingSurfaceInput],
    stable_surface_ids: &[u64],
    frame_index: u64,
    outgoing_radiance: &[[f32; 3]],
    incident: Option<&GiHitIncident<'_>>,
) -> Result<Vec<Vec<LightingGiCandidateInput>>, GiCandidateReferenceError> {
    scene
        .validate()
        .map_err(GiCandidateReferenceError::InvalidScene)?;
    scene
        .validate_secondary_attributes()
        .map_err(GiCandidateReferenceError::InvalidScene)?;
    let triangle_count = scene.triangles.len() / TRIANGLE_WORDS;
    if outgoing_radiance.len() != triangle_count {
        return Err(GiCandidateReferenceError::RadianceCountMismatch {
            expected: triangle_count,
            actual: outgoing_radiance.len(),
        });
    }
    if let Some(incident) = incident {
        incident
            .lighting
            .validate()
            .map_err(GiCandidateReferenceError::InvalidIncidentLighting)?;
        if incident.albedo.len() != triangle_count {
            return Err(GiCandidateReferenceError::IncidentAlbedoCountMismatch {
                expected: triangle_count,
                actual: incident.albedo.len(),
            });
        }
        for (index, albedo) in incident.albedo.iter().enumerate() {
            if !albedo.iter().all(|v| v.is_finite() && *v >= 0.0) {
                return Err(GiCandidateReferenceError::InvalidIncidentAlbedo(index));
            }
        }
    }
    if surfaces.is_empty()
        || surfaces.len() != stable_surface_ids.len()
        || rays.is_empty()
        || rays.len() != hits.len()
        || rays.len() % surfaces.len() != 0
    {
        return Err(GiCandidateReferenceError::InvalidBatchShape);
    }
    let samples_per_surface = rays.len() / surfaces.len();
    let pi = core::f32::consts::PI;
    for (index, surface) in surfaces.iter().enumerate() {
        if !surface.position.into_iter().all(f32::is_finite)
            || !surface.normal.into_iter().all(f32::is_finite)
            || !surface
                .albedo
                .into_iter()
                .all(|v| v.is_finite() && v >= 0.0)
            || dot(surface.normal, surface.normal) <= 1.0e-20
        {
            return Err(GiCandidateReferenceError::InvalidSurface(index));
        }
    }
    for (index, radiance) in outgoing_radiance.iter().enumerate() {
        if !radiance.into_iter().all(|v| v.is_finite() && *v >= 0.0) {
            return Err(GiCandidateReferenceError::InvalidRadiance(index));
        }
    }

    let mut result = Vec::with_capacity(surfaces.len());
    for (surface_index, (surface, &stable_id)) in
        surfaces.iter().zip(stable_surface_ids).enumerate()
    {
        let mut batch = Vec::with_capacity(samples_per_surface);
        for local_ray_index in 0..samples_per_surface {
            let ray_index = surface_index * samples_per_surface + local_ray_index;
            let ray = rays[ray_index];
            let hit = hits[ray_index];
            let direction_length_squared = dot(ray.direction, ray.direction);
            if !ray.origin.into_iter().all(f32::is_finite)
                || !ray.direction.into_iter().all(f32::is_finite)
                || !ray.t_min.is_finite()
                || !ray.t_max.is_finite()
                || ray.t_min < 0.0
                || ray.t_max < ray.t_min
                || !direction_length_squared.is_finite()
                || direction_length_squared <= 1.0e-20
                || !ray.direction_pdf.is_finite()
                || ray.direction_pdf <= 0.0
                || !ray.selection_u01.is_finite()
                || !(0.0..1.0).contains(&ray.selection_u01)
                || ray
                    .differentials
                    .is_some_and(|d| d.origin() != ray.origin || d.direction() != ray.direction)
            {
                return Err(GiCandidateReferenceError::InvalidRay(ray_index));
            }
            let dir = normalize(ray.direction);
            let mut candidate = LightingGiCandidateInput {
                position: [0.0; 3],
                source_pdf: ray.direction_pdf,
                normal: [0.0, 1.0, 0.0],
                target_pdf: 0.0,
                radiance: [0.0; 3],
                selection_u01: selection_hash(frame_index, stable_id, local_ray_index as u64),
                visibility: 0.0,
                _padding: [0.0; 3],
            };
            if hit.hit {
                if !hit.t.is_finite()
                    || hit.t < ray.t_min
                    || hit.t > ray.t_max
                    || !hit.u.is_finite()
                    || !hit.v.is_finite()
                    || hit.u < 0.0
                    || hit.v < 0.0
                    || hit.u + hit.v > 1.0 + 1.0e-5
                {
                    return Err(GiCandidateReferenceError::InvalidHit(ray_index));
                }
                if hit.triangle_index as usize >= triangle_count {
                    return Err(GiCandidateReferenceError::InvalidTriangleIndex(ray_index));
                }
                let triangle = hit.triangle_index as usize;
                let base = triangle * TRIANGLE_WORDS;
                if scene.triangles[base + 9] != hit.primitive {
                    return Err(GiCandidateReferenceError::InvalidTriangleIndex(ray_index));
                }
                if hit.instance_id == u32::MAX
                    || hit.geometry_id == u32::MAX
                    || hit.material_index == u32::MAX
                    || hit.material_generation == u32::MAX
                    || hit.material_revision == u32::MAX
                    || hit.material_epoch == u64::MAX
                    || hit.execution_binding.contains(&u32::MAX)
                {
                    return Err(GiCandidateReferenceError::MissingHitAttributes(ray_index));
                }
                let attributes = scene
                    .hit_attributes()
                    .and_then(|records| records.get(triangle))
                    .and_then(|record| record.interpolate(hit.u, hit.v).ok())
                    .ok_or(GiCandidateReferenceError::InvalidHitAttributes(ray_index))?;
                if attributes.identity.instance_id != hit.instance_id
                    || attributes.identity.geometry_id != hit.geometry_id
                    || attributes.identity.material_index != hit.material_index
                    || attributes.identity.material_generation != hit.material_generation
                    || attributes.identity.material_revision != hit.material_revision
                    || attributes.identity.material_epoch != hit.material_epoch
                    || attributes.identity.execution_binding != hit.execution_binding
                    || attributes
                        .uv
                        .into_iter()
                        .zip(hit.uv)
                        .any(|(expected, actual)| expected.to_bits() != actual.to_bits())
                    || attributes
                        .shading_normal
                        .into_iter()
                        .zip(hit.shading_normal)
                        .any(|(expected, actual)| expected.to_bits() != actual.to_bits())
                    || attributes
                        .tangent
                        .into_iter()
                        .zip(hit.tangent)
                        .any(|(expected, actual)| expected.to_bits() != actual.to_bits())
                {
                    return Err(GiCandidateReferenceError::InvalidHitAttributes(ray_index));
                }
                let a = vec3(&scene.triangles, base);
                let b = vec3(&scene.triangles, base + 3);
                let c = vec3(&scene.triangles, base + 6);
                let unnormalized_normal = cross(sub(b, a), sub(c, a));
                let normal_length_squared = dot(unnormalized_normal, unnormalized_normal);
                if !normal_length_squared.is_finite() || normal_length_squared <= 1.0e-20 {
                    return Err(GiCandidateReferenceError::InvalidTriangleIndex(ray_index));
                }
                let geometric_normal = normalize(unnormalized_normal);
                if dot(attributes.shading_normal, geometric_normal) < -1.0e-5 {
                    return Err(GiCandidateReferenceError::InvalidHitAttributes(ray_index));
                }
                let position = add(ray.origin, mul(ray.direction, hit.t));
                if !position.into_iter().all(f32::is_finite) {
                    return Err(GiCandidateReferenceError::InvalidHit(ray_index));
                }
                if !unit_vector(hit.geometry_normal)
                    || ray_footprint::hit_footprint(
                        &BorrowedPackedTraceScene::from(scene),
                        ray,
                        hit,
                    )
                    .map_err(|_| GiCandidateReferenceError::InvalidHitAttributes(ray_index))?
                        != hit.uv_differentials
                    || hit
                        .geometry_normal
                        .into_iter()
                        .zip(geometric_normal)
                        .any(|(actual, expected)| (actual - expected).abs() > 1.0e-5)
                    || hit
                        .position
                        .into_iter()
                        .zip(position)
                        .any(|(actual, expected)| {
                            !actual.is_finite()
                                || (actual - expected).abs() > 1.0e-5 * expected.abs().max(1.0)
                        })
                {
                    return Err(GiCandidateReferenceError::InvalidHitAttributes(ray_index));
                }
                let barycentric_position = add(
                    add(mul(a, 1.0 - hit.u - hit.v), mul(b, hit.u)),
                    mul(c, hit.v),
                );
                let scale = position
                    .into_iter()
                    .chain(barycentric_position)
                    .map(f32::abs)
                    .fold(1.0_f32, f32::max);
                let delta = sub(position, barycentric_position);
                if dot(delta, delta) > (1.0e-4 * scale).powi(2) {
                    return Err(GiCandidateReferenceError::InvalidHit(ray_index));
                }
                candidate.position = position;
                candidate.normal = attributes.shading_normal;
                if !attributes.tangent.into_iter().all(f32::is_finite) {
                    return Err(GiCandidateReferenceError::InvalidHitAttributes(ray_index));
                }
                let mut radiance = outgoing_radiance[triangle];
                if let Some(incident) = incident {
                    let term = gi_incident_diffuse_radiance(
                        incident.albedo[triangle],
                        position,
                        attributes.shading_normal,
                        &incident.lighting,
                    )
                    .map_err(GiCandidateReferenceError::InvalidIncidentLighting)?;
                    radiance = add(radiance, term);
                    if !radiance.into_iter().all(|v| v.is_finite() && v >= 0.0) {
                        return Err(GiCandidateReferenceError::InvalidRadiance(triangle));
                    }
                }
                candidate.radiance = radiance;
                candidate.visibility = 1.0;
                let primary_normal = normalize(surface.normal);
                let cos_primary = dot(primary_normal, dir).max(0.0);
                if cos_primary > 0.0 {
                    let contribution = [
                        surface.albedo[0] * radiance[0] * cos_primary / pi,
                        surface.albedo[1] * radiance[1] * cos_primary / pi,
                        surface.albedo[2] * radiance[2] * cos_primary / pi,
                    ];
                    let target = luminance(contribution);
                    if !target.is_finite() {
                        return Err(GiCandidateReferenceError::InvalidRadiance(triangle));
                    }
                    candidate.target_pdf = target;
                }
            } else if hit.primitive != u32::MAX
                || hit.triangle_index != u32::MAX
                || hit.t != 0.0
                || hit.u != 0.0
                || hit.v != 0.0
            {
                return Err(GiCandidateReferenceError::InvalidHit(ray_index));
            }
            batch.push(candidate);
        }
        result.push(batch);
    }
    Ok(result)
}

fn unit_vector(v: [f32; 3]) -> bool {
    let length_squared = dot(v, v);
    length_squared.is_finite() && (length_squared - 1.0).abs() <= 1.0e-3
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let inv_len = dot(v, v).sqrt().recip();
    mul(v, inv_len)
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn mul(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

fn luminance(rgb: [f32; 3]) -> f32 {
    rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722
}

fn selection_hash(frame: u64, surface: u64, ray: u64) -> f32 {
    fn mix(mut x: u64) -> u64 {
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
    let bits = mix(frame
        ^ mix(surface.wrapping_add(0x9e3779b97f4a7c15))
        ^ mix(ray.wrapping_add(0xd1b54a32d192ed03)));
    (bits >> 40) as f32 * (1.0 / 16_777_216.0)
}

/// Explicit limits and malformed-input errors for this bounded slice.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TraceGpuError {
    /// No nodes or triangles were supplied.
    EmptyGeometry,
    /// Packed arrays do not match the frozen ABI strides.
    MalformedPackedLength,
    /// Node or triangle count exceeds the bounded slice's limit.
    GeometryLimit,
    /// Ray count exceeds the bounded slice's limit.
    RayLimit,
    /// A node has invalid bounds, children, or primitive range.
    InvalidNode(usize),
    /// A triangle is non-finite or degenerate.
    InvalidTriangle(usize),
    /// The trace scene has no per-triangle identity/attribute payload.
    MissingHitAttributePayload,
    /// A per-triangle identity/attribute payload is malformed.
    InvalidHitAttributePayload(usize),
    /// A ray is non-finite or has an invalid interval/direction.
    InvalidRay(usize),
    /// A committed hit cannot produce finite world geometry or a unit normal.
    InvalidHitGeometry(usize),
    /// The node records do not form one valid reachable tree.
    InvalidTree,
    /// The tree exceeds the bounded WGSL traversal stack.
    StackDepthExceeded,
    /// A zero-length ray batch cannot be dispatched.
    EmptyRays,
    /// A GI candidate dispatch was requested without a Native material
    /// snapshot/texture/VT evaluator seam.
    MaterialEvaluatorUnavailable,
    /// The typed Native evaluator seam is malformed or incomplete.
    InvalidMaterialEvaluator,
    /// The evaluator was not paired with an explicit incident-light source.
    IncidentLightingUnavailable,
    /// The incident-light data contain malformed physical values or padding.
    InvalidIncidentLighting,
    /// The scene requests an incident-light capability not yet implemented.
    UnsupportedIncidentLighting,
    /// A bindless evaluator was requested without a coherent authored image
    /// heap owner and generation table.
    InvalidMaterialTextureHeap,
    /// The material texture-row snapshot cannot cover the configured rows.
    InvalidMaterialTextureRows,
    /// The material-VT lease is absent or does not match the snapshot.
    InvalidMaterialVtResources,
    /// A Native evaluator result buffer cannot cover every traced hit.
    MaterialEvaluatorBufferTooSmall,
    /// A storage binding exceeds the device's declared limit.
    StorageBindingLimit,
    /// A packed input byte size cannot be represented without overflow.
    BufferSizeOverflow,
    /// The dispatch exceeds the device's workgroup limit.
    DispatchLimit,
    /// The caller-provided hit buffer is smaller than the packed hit output.
    OutputBufferTooSmall,
    /// A candidate-build storage binding exceeds the device limit.
    CandidateStorageBindingLimit,
    /// A candidate-build buffer cannot cover this frame's indexed accesses.
    CandidateBufferTooSmall,
    /// Trace ray count does not match the candidate surface-major batch shape.
    CandidateBatchShape,
    /// The GPU detected a traversal safety-bound violation.
    TraversalFault(usize),
}

/// The immutable Material-VT resources paired with one material snapshot.
#[derive(Clone)]
pub struct NativeGiMaterialEvaluatorVtInput {
    /// Page-table storage buffer from the published VT slice.
    pub page_table: rhi::BufferId,
    /// VT configuration storage buffer from the published VT slice.
    pub config: rhi::BufferId,
    /// Physical atlas view from the published VT slice.
    pub atlas_view: rhi::TextureViewId,
    /// Physical atlas sampler from the published VT slice.
    pub sampler: rhi::SamplerId,
    /// Publication generation represented by the lease.
    pub publication_generation: u64,
    /// Retains the creator-device allocation until the evaluator bind group is
    /// retired. Numeric IDs alone do not protect an inactive VT slice.
    lease: MaterialVtLeaseSnapshot,
}

impl NativeGiMaterialEvaluatorVtInput {
    fn from_lease(lease: &MaterialVtLeaseSnapshot) -> Self {
        Self {
            page_table: lease.page_table(),
            config: lease.config(),
            atlas_view: lease.atlas_view(),
            sampler: lease.sampler(),
            publication_generation: lease.publication_generation(),
            lease: lease.clone(),
        }
    }
}

/// The direct authored-image bindings for one immutable material frame.
#[derive(Clone)]
pub struct NativeGiMaterialTextureInput {
    owner: Arc<NativeMaterialTextureBindingOwner>,
}

impl NativeGiMaterialTextureInput {
    /// Creates a frame input from the published texture-heap owner.
    #[must_use]
    pub fn new(owner: Arc<NativeMaterialTextureBindingOwner>) -> Self {
        Self { owner }
    }

    fn owner(&self) -> &NativeMaterialTextureBindingOwner {
        &self.owner
    }
}

/// The material resources consumed by the linked Native evaluator.
///
/// The production slice consumes the canonical texture-row buffer, an optional
/// same-generation bindless image heap, and the source-backed/VT atlas path.
/// Non-bindless devices intentionally leave the direct heap absent.
#[derive(Clone)]
pub struct NativeGiMaterialEvaluatorInput<'a> {
    /// Exact immutable material publication retained by graph recorders.
    /// Low-level callers supplying bare buffers retain those buffers themselves.
    pub frame_owner: Option<Arc<MaterialFrameSnapshotBundle>>,
    /// Borrowed frame lighting, explicitly selected before dispatch admission.
    pub incident_lighting: NativeGiIncidentLighting<'a>,
    /// Snapshot/configuration proof for the material frame.
    pub config: NativeGiMaterialEvaluatorConfig,
    /// Material header storage buffer and logical byte range.
    pub material_headers: TraceGraphBuffer,
    /// Packed material parameter storage buffer and logical byte range.
    pub material_parameters: TraceGraphBuffer,
    /// Material texture-row storage buffer and logical byte range.
    pub material_texture_rows: TraceGraphBuffer,
    /// Execution-plan table storage buffer and logical byte range.
    pub execution_plans: TraceGraphBuffer,
    /// Response-program table storage buffer and logical byte range.
    pub execution_programs: TraceGraphBuffer,
    /// CPU mirror used to repack the two execution tables into one storage
    /// buffer for devices with a combined storage-buffer stage limit.
    pub execution_plan_rows: Arc<Vec<[u32; EXECUTION_PLAN_ROW_WORDS]>>,
    /// CPU mirror of the response-program table paired with the plan rows.
    pub execution_program_rows: Arc<Vec<[u32; EXECUTION_PROGRAM_ROW_WORDS]>>,
    /// Exact validated registered-response link section for this execution
    /// table. Builtin-only tables still carry the empty finite dispatch.
    pub registered_response_wgsl: Arc<str>,
    /// The exact VT lease, when the material snapshot names one.
    pub vt: Option<NativeGiMaterialEvaluatorVtInput>,
    /// Same-device authored image heap, when bindless is supported.
    pub direct_textures: Option<NativeGiMaterialTextureInput>,
    /// Native shading-quality budget consumed by the linked BRDF evaluator.
    /// The evaluator uses the same uniform block as the composite pass.
    pub lobe_sample_budget: Option<TraceGraphBuffer>,
    /// The primary frame's camera block (`GpuCameraView`, `16` bytes), the only
    /// input the cascade band cannot read out of the suffix.
    ///
    /// A cascade is a shell around the camera, and the composite selects one by
    /// `length(world_position - camera_position)`, so a hit point reproduces the
    /// choice only with the composite's own block — the same `BufferId` the
    /// composite pass binds, never a re-derived position. `None` (the default)
    /// leaves the suffix camera flag clear, and the directional band refuses
    /// before reading anything, which is what keeps such a frame bit-identical.
    pub camera_view: Option<rhi::BufferId>,
    /// This frame's shadow tables, published in the execution suffix so a hit
    /// point can be tested against the same atlas the composite samples.
    ///
    /// `None` keeps the historical suffix word for word. When a plan is
    /// published, the shadow bands in the block are read by
    /// `native_incident_shadow_punctual_visibility` (spot/cube) and by
    /// `native_incident_shadow_directional_visibility` (cascades, which also
    /// need [`Self::camera_view`]).
    pub frame_shadow: Option<crate::shadow::ShadowFramePlan>,
    /// This frame's shadow atlas, viewed as one layer per caster face/slot.
    ///
    /// The evaluator's group-1 layout always carries the depth texture and the
    /// comparison sampler (bindings 10 and 11), because the pipeline layout is
    /// fixed at device creation while the suffix block is per frame. A frame
    /// without a plan therefore binds a 1x1 neutral atlas and every read is
    /// gated on the suffix flag, which keeps such a frame bit-identical.
    pub shadow_atlas: Option<rhi::TextureViewId>,
    /// Comparison sampler paired with `shadow_atlas`.
    pub shadow_sampler: Option<rhi::SamplerId>,
}

impl<'a> NativeGiMaterialEvaluatorInput<'a> {
    /// Captures the exact resources of one coherent material frame.
    #[must_use]
    pub fn from_material_bundle(bundle: &Arc<MaterialFrameSnapshotBundle>) -> Self {
        let material = bundle.material();
        let execution = bundle.execution();
        let epoch = material.material_epoch();
        let vt_generation = material.vt_publication_generation();
        let vt = bundle
            .vt()
            .map(NativeGiMaterialEvaluatorVtInput::from_lease);
        Self {
            frame_owner: Some(bundle.clone()),
            incident_lighting: NativeGiIncidentLighting::Unavailable,
            config: NativeGiMaterialEvaluatorConfig {
                abi_version: NATIVE_GI_MATERIAL_EVALUATOR_ABI_VERSION,
                material_epoch_low: epoch as u32,
                material_epoch_high: (epoch >> 32) as u32,
                execution_table_version: execution.version(),
                vt_generation_low: vt_generation as u32,
                vt_generation_high: (vt_generation >> 32) as u32,
                material_header_count: material.header_capacity(),
                parameter_word_count: material.parameter_capacity_words(),
                texture_row_count: material.texture_capacity_rows(),
                execution_plan_count: execution.plan_rows().len() as u32,
                execution_program_count: execution.program_rows().len() as u32,
                texture_slot_count: 0,
                // The page table is bound as the whole storage allocation. The
                // shader clips its binary search to config.entry_count and the
                // runtime-array length, so this field is only the ABI's
                // non-empty VT proof rather than a binding-size clamp.
                vt_page_table_word_count: vt.as_ref().map_or(0, |_| 4),
                lighting_mode: 0,
                _padding: [0; 2],
            },
            material_headers: TraceGraphBuffer {
                id: material.headers(),
                size_bytes: u64::from(material.header_capacity())
                    * core::mem::size_of::<prism_render_material::GpuMaterialHeader>() as u64,
            },
            material_parameters: TraceGraphBuffer {
                id: material.parameters(),
                size_bytes: u64::from(material.parameter_capacity_words()) * 4,
            },
            material_texture_rows: TraceGraphBuffer {
                id: material.textures(),
                size_bytes: u64::from(material.texture_capacity_rows())
                    * core::mem::size_of::<prism_render_material::GpuMaterialTexture>() as u64,
            },
            execution_plans: TraceGraphBuffer {
                id: execution.plan_buffer(),
                size_bytes: execution.plan_rows().len() as u64
                    * (prism_render_material::EXECUTION_PLAN_ROW_WORDS * 4) as u64,
            },
            execution_programs: TraceGraphBuffer {
                id: execution.program_buffer(),
                size_bytes: execution.program_rows().len() as u64 * 20,
            },
            execution_plan_rows: Arc::new(execution.plan_rows().to_vec()),
            execution_program_rows: Arc::new(execution.program_rows().to_vec()),
            registered_response_wgsl: Arc::<str>::from(execution.registered_response_wgsl()),
            vt,
            direct_textures: None,
            lobe_sample_budget: None,
            camera_view: None,
            frame_shadow: None,
            shadow_atlas: None,
            shadow_sampler: None,
        }
    }

    /// Pair the captured material with the exact scene inputs prepared by the
    /// current lighting owner. Empty scenes remain dark except for emission.
    #[must_use]
    pub fn with_scene_lighting(
        mut self,
        inputs: &'a crate::lighting::ExtractedLightingInputs,
    ) -> Self {
        self.incident_lighting = NativeGiIncidentLighting::Analytic(inputs);
        // The config names the exact publication class, including the class
        // that carries area emitters, so the shader can require the header and
        // the config to agree instead of inferring capability from a coarse
        // `analytic` bucket.
        self.config.lighting_mode = self.incident_lighting.mode();
        self
    }

    /// Adds the immutable direct image heap for this frame, updating the ABI
    /// proof that the shader may index it.
    #[must_use]
    pub fn with_direct_textures(
        mut self,
        owner: Option<Arc<NativeMaterialTextureBindingOwner>>,
    ) -> Self {
        self.direct_textures = owner.map(NativeGiMaterialTextureInput::new);
        self.config.texture_slot_count = self
            .direct_textures
            .as_ref()
            .map_or(0, |textures| textures.owner().slot_count());
        self
    }

    /// Adds the exact device-local lobe budget used by the native lighting
    /// bundle. The evaluator and composite must observe the same block.
    #[must_use]
    pub fn with_lobe_sample_budget(mut self, buffer: rhi::BufferId) -> Self {
        self.lobe_sample_budget = Some(TraceGraphBuffer {
            id: buffer,
            size_bytes: 8 * core::mem::size_of::<u32>() as u64,
        });
        self
    }

    /// Binds the primary frame's camera for the directional cascade band.
    ///
    /// Pass `LightingGpuPass::camera_view`: the cascade band has to measure from
    /// the exact block the composite pass samples, and a position re-derived
    /// anywhere else would be a second implementation of the frame's camera.
    /// The buffer is `GpuCameraView` (`position` at offset 0, `16` bytes).
    ///
    /// Omitting this keeps the directional band refusing, so a caller that
    /// cannot prove the camera (or a capture replayed without one) keeps the
    /// light it had rather than sampling a cascade around the world origin.
    #[must_use]
    pub fn with_camera_view(mut self, buffer: rhi::BufferId) -> Self {
        self.camera_view = Some(buffer);
        self
    }

    /// Publishes this frame's shadow tables into the execution suffix.
    ///
    /// The plan is copied rather than borrowed: the suffix is packed when the
    /// trace is prepared, which is after the lighting owner that built the plan
    /// has been dropped from the borrow chain.
    #[must_use]
    pub fn with_frame_shadow(mut self, plan: crate::shadow::ShadowFramePlan) -> Self {
        self.frame_shadow = Some(plan);
        self
    }

    /// Binds the atlas the plan's matrices project into.
    ///
    /// Passed separately from the plan because the plan is pure CPU data: the
    /// caller proves the atlas and sampler belong to the same device as the
    /// trace. Both must be supplied together; a half-bound pair is rejected by
    /// `validate` rather than silently sampling the neutral dummy.
    #[must_use]
    pub fn with_shadow_atlas(
        mut self,
        atlas: rhi::TextureViewId,
        sampler: rhi::SamplerId,
    ) -> Self {
        self.shadow_atlas = Some(atlas);
        self.shadow_sampler = Some(sampler);
        self
    }

    fn validate(self, bindless: bool) -> Result<(), TraceGpuError> {
        self.incident_lighting.validate()?;
        if self.shadow_atlas.is_some() != self.shadow_sampler.is_some() {
            return Err(TraceGpuError::InvalidMaterialEvaluator);
        }
        if let Some(owner) = &self.frame_owner {
            let material = owner.material();
            let execution = owner.execution();
            if self.material_headers.id != material.headers()
                || self.material_parameters.id != material.parameters()
                || self.material_texture_rows.id != material.textures()
                || self.execution_plans.id != execution.plan_buffer()
                || self.execution_programs.id != execution.program_buffer()
                || self.config.execution_table_version != execution.version()
                || self.config.material_epoch_low != material.material_epoch() as u32
                || self.config.material_epoch_high != (material.material_epoch() >> 32) as u32
            {
                return Err(TraceGpuError::InvalidMaterialEvaluator);
            }
        }
        // Common metadata admission is followed by the actual resource/owner
        // checks below; a logical heap count alone never proves a binding.
        if self.config.validate().is_err()
            || self.config.lighting_mode != self.incident_lighting.mode()
        {
            return Err(TraceGpuError::InvalidMaterialEvaluator);
        }
        let required_header_bytes = u64::from(self.config.material_header_count)
            .checked_mul(core::mem::size_of::<prism_render_material::GpuMaterialHeader>() as u64)
            .ok_or(TraceGpuError::BufferSizeOverflow)?;
        let required_parameter_bytes = u64::from(self.config.parameter_word_count)
            .checked_mul(4)
            .ok_or(TraceGpuError::BufferSizeOverflow)?;
        let required_texture_bytes = u64::from(self.config.texture_row_count)
            .checked_mul(core::mem::size_of::<prism_render_material::GpuMaterialTexture>() as u64)
            .ok_or(TraceGpuError::BufferSizeOverflow)?;
        let required_plan_bytes = u64::from(self.config.execution_plan_count)
            .checked_mul(prism_render_material::EXECUTION_PLAN_ROW_WORDS as u64 * 4)
            .ok_or(TraceGpuError::BufferSizeOverflow)?;
        let required_program_bytes = u64::from(self.config.execution_program_count)
            .checked_mul(5 * 4)
            .ok_or(TraceGpuError::BufferSizeOverflow)?;
        if self.material_headers.size_bytes < required_header_bytes
            || self.material_parameters.size_bytes < required_parameter_bytes
            || self.execution_plans.size_bytes < required_plan_bytes
            || self.execution_programs.size_bytes < required_program_bytes
        {
            return Err(TraceGpuError::InvalidMaterialEvaluator);
        }
        if self.material_texture_rows.size_bytes < required_texture_bytes {
            return Err(TraceGpuError::InvalidMaterialTextureRows);
        }
        let texture_row_stride =
            core::mem::size_of::<prism_render_material::GpuMaterialTexture>() as u64;
        if self.material_texture_rows.size_bytes % texture_row_stride != 0
            || u64::from(self.config.texture_row_count)
                > self.material_texture_rows.size_bytes / texture_row_stride
        {
            return Err(TraceGpuError::InvalidMaterialTextureRows);
        }
        if self
            .lobe_sample_budget
            .is_none_or(|budget| budget.size_bytes < 32)
        {
            return Err(TraceGpuError::InvalidMaterialEvaluator);
        }
        if self.execution_plan_rows.len() != self.config.execution_plan_count as usize
            || self.execution_program_rows.len() != self.config.execution_program_count as usize
        {
            return Err(TraceGpuError::InvalidMaterialEvaluator);
        }
        if bindless {
            let Some(textures) = self.direct_textures.as_ref() else {
                return Err(TraceGpuError::InvalidMaterialTextureHeap);
            };
            if self.config.texture_slot_count != MATERIAL_TEXTURE_HEAP_CAPACITY
                || textures.owner().slot_count() != self.config.texture_slot_count
                || textures.owner().generation_buffer().is_none()
                || textures.owner().views().len() != self.config.texture_slot_count as usize
                || textures.owner().samplers().len() != self.config.texture_slot_count as usize
            {
                return Err(TraceGpuError::InvalidMaterialTextureHeap);
            }
        } else if self.config.texture_slot_count != 0 || self.direct_textures.is_some() {
            return Err(TraceGpuError::InvalidMaterialTextureHeap);
        }
        match self.vt {
            Some(vt) => {
                let generation = (self.config.vt_generation_low as u64)
                    | ((self.config.vt_generation_high as u64) << 32);
                if self.config.vt_page_table_word_count < 4
                    || (self.config.vt_page_table_word_count & 3) != 0
                    || generation == 0
                    || vt.publication_generation != generation
                    || vt.page_table != vt.lease.page_table()
                    || vt.config != vt.lease.config()
                    || vt.atlas_view != vt.lease.atlas_view()
                    || vt.sampler != vt.lease.sampler()
                    || vt.publication_generation != vt.lease.publication_generation()
                {
                    return Err(TraceGpuError::InvalidMaterialVtResources);
                }
            }
            None if self.config.vt_page_table_word_count != 0
                || self.config.vt_generation_low != 0
                || self.config.vt_generation_high != 0 =>
            {
                return Err(TraceGpuError::InvalidMaterialVtResources);
            }
            None => {}
        }
        Ok(())
    }
}

/// Host-side validation outcome for preparing the optional frame trace pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TracePreparationError {
    /// No trace scene was supplied by the host.
    NoScene,
    /// The current frame has no surfaces to trace.
    NoSurfaces,
    /// Stable IDs are not one-to-one with the extracted surfaces.
    SurfaceIdCountMismatch {
        /// Number of extracted surface samples.
        surfaces: usize,
        /// Number of provided stable surface IDs.
        ids: usize,
    },
    /// Receiver differential publication is not aligned with surface samples.
    SurfaceDifferentialCountMismatch {
        /// Number of extracted surface samples.
        surfaces: usize,
        /// Number of known/unknown differential entries.
        differentials: usize,
    },
    /// Automatic receiver projection has no unambiguous current native view.
    ReceiverView(ReceiverViewRejection),
    /// Canonical material slots must align with the receiver batch.
    SurfaceMaterialCountMismatch {
        /// Number of receiver samples.
        surfaces: usize,
        /// Number of canonical material slots.
        materials: usize,
    },
    /// Per-surface samples are zero or exceed the bounded frame capacity.
    RayCapacity,
    /// Two surfaces claim the same stable identity.
    DuplicateSurfaceId(u64),
    /// The outgoing-radiance table must have exactly one entry per packed triangle.
    RadianceCountMismatch {
        /// Packed BVH triangle count.
        triangles: usize,
        /// Supplied radiance-record count.
        radiance: usize,
    },
    /// Two radiance records claim the same stable primitive ID.
    DuplicateRadiancePrimitive(u32),
    /// The packed BVH contains a primitive ID more than once.
    DuplicatePackedPrimitive(u32),
    /// The radiance table's primitive IDs do not exactly match the BVH.
    RadiancePrimitiveSetMismatch {
        /// Primitive ID from the outgoing-radiance table.
        radiance_id: u32,
        /// Primitive ID from the packed BVH at the same sorted position.
        packed_id: u32,
    },
    /// A packed triangle has no matching stable radiance record.
    MissingRadiancePrimitive {
        /// Index of the triangle in packed BVH order.
        packed_index: usize,
        /// Stable primitive ID stored in that triangle.
        primitive_id: u32,
    },
    /// The radiance table exceeds the bounded resident GPU allocation.
    RadianceCapacity,
    /// An outgoing-radiance value is negative or non-finite.
    InvalidRadiance(usize),
    /// The material snapshot table does not cover every packed triangle.
    MaterialSnapshotCountMismatch {
        /// Number of packed triangles in the trace scene.
        triangles: usize,
        /// Number of material proofs in the snapshot.
        proofs: usize,
    },
    /// A packed triangle has no proof for its stable primitive identity.
    MissingMaterialSnapshot(u32),
    /// A hit attribute identity disagrees with the published material proof.
    MaterialSnapshotMismatch(u32),
    /// Scene validation or GPU preparation rejected the packed input.
    Trace(TraceGpuError),
    /// Architecture ray generation rejected a surface or allocation.
    RayGeneration(prism_render_architecture::lighting::raygen::RayGenError),
}

/// Observable status of the latest host trace preparation attempt.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TracePreparationStatus {
    /// The trace feature is not configured by the host.
    Disabled,
    /// No eligible surface batch was available.
    NoSurfaces,
    /// Input validation or device preparation failed.
    Failed(TracePreparationError),
    /// Trace dispatch was prepared; hits remain an intermediate output.
    Prepared { rays: u32, frame_index: u64 },
}

/// Render-world owner for trace resources and the most recent preparation result.
///
/// Trace resources are split per view: [`LightingTraceState::views`] holds one
/// [`TraceViewSlot`] per `(camera, view revision)` with that view's hit output,
/// host scratch and receiver/material caches, while the pipelines, packed BVH
/// and material snapshots stay frame-global. See the `gi_views` module for why
/// GI cannot share one hit stream between cameras.
#[derive(Resource, Default)]
pub struct LightingTraceState {
    generation: Option<u64>,
    gpu: Option<LightingTraceGpu>,
    views: Vec<TraceViewSlot>,
    output_pool: Vec<Arc<TraceOutputBuffer>>,
    status: TracePreparationStatus,
    diagnostics: GiDiagnostics,
    validated_scene: Option<Arc<GpuBvhBuffers>>,
    gi_feedback: Option<Arc<gi_feedback::GiFeedbackPublication>>,
}

impl Default for TracePreparationStatus {
    fn default() -> Self {
        Self::Disabled
    }
}

impl LightingTraceState {
    /// Last prepared stream; capture must authenticate its exact native frame
    /// and successful writer submission before using it.
    pub(crate) fn feedback_publication(&self) -> Option<&Arc<gi_feedback::GiFeedbackPublication>> {
        self.gi_feedback.as_ref()
    }

    /// Release the producer's prior-frame handoff and external leases from
    /// reader-free slots. Runtime graphs/readbacks retain independent pins.
    pub(crate) fn retire_feedback_inputs(&mut self, frame: u64, generation: u64) {
        if self.gi_feedback.as_ref().is_some_and(|publication| {
            publication.frame_index != frame || publication.device_generation != generation
        }) {
            self.gi_feedback = None;
        }
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.retire_idle_input_leases();
        }
    }

    /// Receiver footprint availability and cumulative geometric query counters.
    pub fn receiver_footprint_report(&self) -> ReceiverFootprintReport {
        self.views
            .iter()
            .fold(ReceiverFootprintReport::default(), |mut total, slot| {
                let report = slot.receiver_footprints.report();
                total.explicit += report.explicit;
                total.projected += report.projected;
                total.unknown += report.unknown;
                total.first_unavailable = total.first_unavailable.or(report.first_unavailable);
                total.geometry_queries += report.geometry_queries;
                total.triangle_projections += report.triangle_projections;
                total
            })
    }

    /// Latest trace preparation status, suitable for diagnostics and tests.
    pub const fn status(&self) -> TracePreparationStatus {
        self.status
    }

    /// Cached hit-output allocations and their logical resident bytes, including
    /// snapshots still pinned by recorded or submitted graphs.
    pub fn output_snapshot_capacity(&self) -> (usize, u64) {
        let mut snapshots = self.output_pool.len();
        let mut bytes: u64 = self.output_pool.iter().map(|o| o.capacity_bytes).sum();
        for output in self.views.iter().filter_map(|slot| slot.output.as_ref()) {
            snapshots += 1;
            bytes += output.capacity_bytes;
        }
        (snapshots, bytes)
    }

    /// The implicit (camera-less) view slot.
    ///
    /// The single-view compatibility entry point always traces through this
    /// slot; tests that pin the retained per-frame ray scratch read it here.
    pub(crate) fn implicit_slot(&self) -> &TraceViewSlot {
        let index = self
            .views
            .iter()
            .position(|slot| slot.key == GiViewKey::IMPLICIT)
            .expect("the implicit view slot exists after a single-view prepare");
        &self.views[index]
    }

    /// Prepares a deterministic per-surface trace batch for this frame.
    pub fn prepare(
        &mut self,
        input: Option<&crate::LightingTraceSceneInput>,
        surfaces: &[crate::LightingSurfaceInput],
        frame_index: u64,
        device_generation: u64,
        device: Arc<dyn RenderDevice + Send + Sync>,
        queue: &dyn RenderQueue,
        candidate_target: Option<LightingGiCandidateTarget>,
    ) -> Option<TraceGraphRecorder> {
        self.prepare_with_material_evaluator(
            input,
            surfaces,
            frame_index,
            device_generation,
            device,
            queue,
            candidate_target,
            None,
            None,
        )
    }

    /// Prepares trace, material evaluation, and candidate passes for the
    /// frame's single implicit view.
    ///
    /// Compatibility entry point for callers without a camera identity: the
    /// frame records exactly one view under [`GiViewKey::IMPLICIT`], so a
    /// single-camera frame produces the same dispatch, the same hit output and
    /// the same publication as before per-view traces existed. Multi-view
    /// frames use [`Self::prepare_views`].
    ///
    /// The evaluator is required by the production GI path and is intentionally
    /// optional only for trace-only callers.
    pub fn prepare_with_material_evaluator(
        &mut self,
        input: Option<&crate::LightingTraceSceneInput>,
        surfaces: &[crate::LightingSurfaceInput],
        frame_index: u64,
        device_generation: u64,
        device: Arc<dyn RenderDevice + Send + Sync>,
        queue: &dyn RenderQueue,
        candidate_target: Option<LightingGiCandidateTarget>,
        material_evaluator: Option<NativeGiMaterialEvaluatorInput<'_>>,
        receiver_context: Option<LightingReceiverContext<'_>>,
    ) -> Option<TraceGraphRecorder> {
        // A device-generation change invalidates every trace/candidate object,
        // even when this frame has no trace input.  Do this before the early
        // returns below so recovery cannot leave the previous device's GPU
        // resources retained indefinitely during an input-free frame.
        self.gi_feedback = None;
        if let Some(gpu) = self.gpu.as_mut() { gpu.retire_idle_input_leases(); }
        if self.generation != Some(device_generation) {
            self.gpu = None;
            self.views.clear();
            self.output_pool.clear();
            self.generation = Some(device_generation);
        }
        let key = GiViewKey::IMPLICIT;
        let (index, slot_reused) = match self.view_index(key) {
            Some(index) => (index, true),
            None => {
                self.views.push(TraceViewSlot {
                    key,
                    upload_slot: self.free_upload_slot(),
                    ..TraceViewSlot::default()
                });
                (self.views.len() - 1, false)
            }
        };
        let mut slot = core::mem::take(&mut self.views[index]);
        let recorder = self.prepare_view(
            &mut slot,
            input,
            surfaces,
            frame_index,
            device_generation,
            Arc::clone(&device),
            queue,
            candidate_target,
            material_evaluator,
            receiver_context,
        );
        slot.last_frame = Some(frame_index);
        slot.prepared |= recorder.is_some();
        self.views[index] = slot;
        self.gi_feedback = match recorder.as_ref() {
            Some(recorder) => gi_feedback::GiFeedbackPublication::new(
                recorder.clone(),
                device,
                frame_index,
                device_generation,
            )
            .map(Arc::new),
            None => None,
        };
        self.diagnostics = GiDiagnostics {
            views_requested: 1,
            views_traced: u32::from(recorder.is_some()),
            views_slot_reused: u32::from(slot_reused && recorder.is_some()),
            traced_rays: match self.status {
                TracePreparationStatus::Prepared { rays, .. } => rays,
                _ => 0,
            },
            budget: GiViewBudget::default(),
            views: vec![GiViewDiagnostic {
                key,
                outcome: match self.status {
                    TracePreparationStatus::Prepared { rays, .. } => GiViewOutcome::Traced {
                        rays,
                        slot_reused,
                    },
                    TracePreparationStatus::Failed(error) => GiViewOutcome::Failed(error),
                    status => GiViewOutcome::Idle(status),
                },
            }],
            ..GiDiagnostics::default()
        };
        recorder
    }

    /// Prepares one view's trace, material evaluation and candidate passes.
    ///
    /// `slot` supplies this view's hit output, host scratch, receiver
    /// footprints and material proof cache; `self` still owns the frame-global
    /// GPU pass, validated BVH and output pool. The caller owns publishing,
    /// slot bookkeeping and diagnostics so that the multi-view path can report
    /// one outcome per view.
    #[allow(clippy::too_many_arguments)]
    fn prepare_view(
        &mut self,
        slot: &mut TraceViewSlot,
        input: Option<&crate::LightingTraceSceneInput>,
        surfaces: &[crate::LightingSurfaceInput],
        frame_index: u64,
        device_generation: u64,
        device: Arc<dyn RenderDevice + Send + Sync>,
        queue: &dyn RenderQueue,
        candidate_target: Option<LightingGiCandidateTarget>,
        material_evaluator: Option<NativeGiMaterialEvaluatorInput<'_>>,
        receiver_context: Option<LightingReceiverContext<'_>>,
    ) -> Option<TraceGraphRecorder> {
        let Some(input) = input else {
            self.status = TracePreparationStatus::Disabled;
            return None;
        };
        if input.outgoing_radiance.len() > MAX_TRIANGLE_COUNT {
            self.status = TracePreparationStatus::Failed(TracePreparationError::RadianceCapacity);
            return None;
        }
        if let Err(error) = input.packed_outgoing_radiance() {
            self.status = TracePreparationStatus::Failed(error);
            return None;
        }
        if surfaces.is_empty() {
            self.status = TracePreparationStatus::NoSurfaces;
            return None;
        }
        if input.surface_ids.len() != surfaces.len() {
            self.status =
                TracePreparationStatus::Failed(TracePreparationError::SurfaceIdCountMismatch {
                    surfaces: surfaces.len(),
                    ids: input.surface_ids.len(),
                });
            return None;
        }
        let ray_count = surfaces.len().checked_mul(input.rays_per_surface as usize);
        if input.rays_per_surface == 0
            || input.rays_per_surface > MAX_HOST_TRACE_RAYS_PER_SURFACE
            || ray_count.is_none_or(|n| n > MAX_HOST_TRACE_RAYS)
        {
            self.status = TracePreparationStatus::Failed(TracePreparationError::RayCapacity);
            return None;
        }
        let ray_count = ray_count.expect("checked above");
        if ray_count == 0 {
            self.status = TracePreparationStatus::NoSurfaces;
            return None;
        }
        slot.surface_id_scratch.clear();
        if slot.surface_id_scratch.capacity() < input.surface_ids.len()
            && slot
                .surface_id_scratch
                .try_reserve_exact(input.surface_ids.len())
                .is_err()
        {
            self.status = TracePreparationStatus::Failed(TracePreparationError::RayCapacity);
            return None;
        }
        slot.surface_id_scratch
            .extend_from_slice(&input.surface_ids);
        slot.surface_id_scratch.sort_unstable();
        if let Some(pair) = slot
            .surface_id_scratch
            .windows(2)
            .find(|pair| pair[0] == pair[1])
        {
            let id = pair[0];
            self.status =
                TracePreparationStatus::Failed(TracePreparationError::DuplicateSurfaceId(id));
            return None;
        }
        if self.gpu.is_none() {
            self.gpu = Some(LightingTraceGpu::new(Arc::clone(&device)));
        }
        let feedback_config = material_evaluator
            .as_ref()
            .filter(|evaluator| {
                evaluator
                    .frame_owner
                    .as_ref()
                    .map_or(evaluator.config.texture_row_count != 0, |owner| {
                        owner.material().used_texture_rows() != 0
                    })
                    && evaluator.vt.is_some()
            })
            .map(|_| TraceGiFeedbackConfig { phase: frame_index });
        // A small live batch uses spare space in the existing allocation.
        // Only near the full host ray budget does the ancillary tail grow it.
        let output_capacity = HOST_TRACE_OUTPUT_BYTES.max(
            (ray_count
                * (HIT_WORDS
                    + if feedback_config.is_some() {
                        GI_FEEDBACK_SAMPLE_WORDS
                    } else {
                        0
                    })
                * 4) as u64,
        );
        if slot.output.as_ref().is_some_and(|output| {
            Arc::strong_count(output) > 1 || output.capacity_bytes < output_capacity
        }) {
            let previous = slot.output.take().expect("output was present");
            slot.output = self
                .output_pool
                .iter()
                .position(|output| {
                    Arc::strong_count(output) == 1 && output.capacity_bytes >= output_capacity
                })
                .map(|index| self.output_pool.swap_remove(index));
            self.output_pool.push(previous);
        }
        if slot.output.is_none() {
            let limits = device.capabilities().limits;
            if output_capacity > limits.max_storage_buffer_binding_size
                || output_capacity > limits.max_buffer_size
            {
                self.status = TracePreparationStatus::Failed(TracePreparationError::Trace(
                    TraceGpuError::StorageBindingLimit,
                ));
                return None;
            }
            let id = device.create_buffer(&rhi::BufferDescriptor::new(
                output_capacity,
                rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_SRC,
            ));
            slot.output = Some(Arc::new(TraceOutputBuffer {
                id,
                capacity_bytes: output_capacity,
                device: Arc::clone(&device),
            }));
        }

        if slot.ray_scratch.capacity() < ray_count
            && slot
                .ray_scratch
                .try_reserve_exact(ray_count - slot.ray_scratch.len())
                .is_err()
        {
            self.status = TracePreparationStatus::Failed(TracePreparationError::RayCapacity);
            return None;
        }
        if slot.raygen_scratch.capacity() < ray_count
            && slot
                .raygen_scratch
                .try_reserve_exact(ray_count - slot.raygen_scratch.len())
                .is_err()
        {
            self.status = TracePreparationStatus::Failed(TracePreparationError::RayCapacity);
            return None;
        }
        slot.ray_scratch.clear();
        slot.raygen_scratch.clear();
        let scene = BorrowedPackedTraceScene::from(&input.bvh);
        if self
            .validated_scene
            .as_ref()
            .is_none_or(|scene| !Arc::ptr_eq(scene, &input.bvh))
        {
            if let Err(error) = scene.validate() {
                self.status = TracePreparationStatus::Failed(TracePreparationError::Trace(error));
                return None;
            }
            self.validated_scene = Some(Arc::clone(&input.bvh));
        }
        if candidate_target.is_some() {
            let proof_identity = (
                Arc::as_ptr(&input.bvh) as usize,
                input.material_proofs.as_ptr() as usize,
                input.material_proofs.len(),
                input.radiance_revision,
            );
            if slot.material_proof_identity != Some(proof_identity) {
                slot.material_proof_scratch.clear();
                if slot.material_proof_scratch.capacity() < input.material_proofs.len()
                    && slot
                        .material_proof_scratch
                        .try_reserve_exact(input.material_proofs.len())
                        .is_err()
                {
                    self.status = TracePreparationStatus::Failed(
                        TracePreparationError::MaterialSnapshotCountMismatch {
                            triangles: scene.triangles.len() / TRIANGLE_WORDS,
                            proofs: input.material_proofs.len(),
                        },
                    );
                    return None;
                }
                slot.material_proof_scratch
                    .extend_from_slice(&input.material_proofs);
                slot.material_proof_scratch
                    .sort_unstable_by_key(|proof| proof.primitive_id);
                slot.material_proof_identity = Some(proof_identity);
            }
            if let Err(error) = validate_material_snapshots(&scene, &slot.material_proof_scratch) {
                self.status = TracePreparationStatus::Failed(error);
                return None;
            }
        }
        if let Err(error) = slot.receiver_footprints.prepare(
            input,
            surfaces,
            frame_index,
            device_generation,
            receiver_context,
        ) {
            self.status = TracePreparationStatus::Failed(error);
            return None;
        }
        for (surface_index, (surface, &stable_id)) in
            surfaces.iter().zip(&input.surface_ids).enumerate()
        {
            if let Err(error) = append_surface_gi_rays(
                SurfaceRayGenInput {
                    differentials: slot.receiver_footprints.get(surface_index),
                    position: prism_math::Vec3::new(
                        surface.position[0],
                        surface.position[1],
                        surface.position[2],
                    ),
                    normal: prism_math::Vec3::new(
                        surface.normal[0],
                        surface.normal[1],
                        surface.normal[2],
                    ),
                    surface_stable_id: stable_id,
                    frame_index,
                    sample_index: 0,
                    ray_count: input.rays_per_surface,
                    epsilon: input.ray_epsilon,
                    tmax: input.ray_tmax,
                },
                &mut slot.raygen_scratch,
            ) {
                self.status =
                    TracePreparationStatus::Failed(TracePreparationError::RayGeneration(error));
                return None;
            }
        }
        for (surface_index, rays) in slot
            .raygen_scratch
            .chunks(input.rays_per_surface as usize)
            .enumerate()
        {
            let stable_id = input.surface_ids[surface_index];
            slot.ray_scratch
                .extend(rays.iter().enumerate().map(|(sample_index, ray)| TraceRay {
                    origin: ray.origin.to_array(),
                    t_min: ray.tmin,
                    direction: ray.direction.to_array(),
                    t_max: ray.tmax,
                    direction_pdf: ray.pdf,
                    selection_u01: selection_hash(frame_index, stable_id, sample_index as u64),
                    differentials: ray.differentials,
                }));
        }
        let output = slot.output.as_ref().expect("output allocated above");
        // Bind groups, ray upload and leased material resources are per view.
        self.gpu
            .as_mut()
            .expect("GPU pass created above")
            .activate_view(slot.upload_slot);
        let recorder = match material_evaluator {
            Some(evaluator) => self
                .gpu
                .as_mut()
                .expect("GPU pass created above")
                .prepare_graph_with_material_evaluator(
                    queue,
                    &scene,
                    &slot.ray_scratch,
                    output.id,
                    output.capacity_bytes,
                    candidate_target,
                    Some(evaluator),
                    feedback_config,
                ),
            None => self
                .gpu
                .as_mut()
                .expect("GPU pass created above")
                .prepare_graph(
                    queue,
                    &scene,
                    &slot.ray_scratch,
                    output.id,
                    output.capacity_bytes,
                    candidate_target,
                ),
        };
        match recorder {
            Ok(mut recorder) => {
                recorder.output_owner = slot.output.clone();
                self.status = TracePreparationStatus::Prepared {
                    rays: ray_count as u32,
                    frame_index,
                };
                Some(recorder)
            }
            Err(error) => {
                self.status = TracePreparationStatus::Failed(TracePreparationError::Trace(error));
                None
            }
        }
    }
}

/// Validated packed scene. Words use the architecture crate's frozen ABI.
#[derive(Clone, Debug, PartialEq)]
pub struct PackedTraceScene {
    /// Flat `NODE_WORDS` records in depth-first order.
    pub nodes: Vec<u32>,
    /// Flat `TRIANGLE_WORDS` records indexed by leaf ranges.
    pub triangles: Vec<u32>,
    /// Optional per-triangle secondary-shading identity and attributes.
    pub hit_attributes: Option<Vec<RayHitAttributeRecord>>,
}

impl From<&GpuBvhBuffers> for PackedTraceScene {
    fn from(value: &GpuBvhBuffers) -> Self {
        Self {
            nodes: value.nodes.clone(),
            triangles: value.triangles.clone(),
            hit_attributes: value.hit_attributes.clone(),
        }
    }
}

/// Borrowed packed geometry view; validation and upload do not clone the BVH.
#[derive(Clone, Copy, Debug)]
pub struct BorrowedPackedTraceScene<'a> {
    /// Flat node ABI words.
    pub nodes: &'a [u32],
    /// Flat triangle ABI words.
    pub triangles: &'a [u32],
    /// Optional borrowed per-triangle secondary-shading payload.
    pub hit_attributes: Option<&'a [RayHitAttributeRecord]>,
    publication: Option<&'a Arc<GpuBvhBuffers>>,
}

impl<'a> From<&'a GpuBvhBuffers> for BorrowedPackedTraceScene<'a> {
    fn from(value: &'a GpuBvhBuffers) -> Self {
        Self {
            nodes: &value.nodes,
            triangles: &value.triangles,
            hit_attributes: value.hit_attributes.as_deref(),
            publication: None,
        }
    }
}

impl<'a> From<&'a PackedTraceScene> for BorrowedPackedTraceScene<'a> {
    fn from(value: &'a PackedTraceScene) -> Self {
        Self {
            nodes: &value.nodes,
            triangles: &value.triangles,
            hit_attributes: value.hit_attributes.as_deref(),
            publication: None,
        }
    }
}

impl<'a> From<&'a Arc<GpuBvhBuffers>> for BorrowedPackedTraceScene<'a> {
    fn from(value: &'a Arc<GpuBvhBuffers>) -> Self {
        Self {
            publication: Some(value),
            ..Self::from(value.as_ref())
        }
    }
}

impl BorrowedPackedTraceScene<'_> {
    fn immutable_publication(&self) -> Option<&Arc<GpuBvhBuffers>> {
        self.publication.filter(|owner| {
            core::ptr::eq(self.nodes, owner.nodes.as_slice())
                && core::ptr::eq(self.triangles, owner.triangles.as_slice())
                && match (self.hit_attributes, owner.hit_attributes.as_deref()) {
                    (Some(current), Some(original)) => core::ptr::eq(current, original),
                    (None, None) => true,
                    _ => false,
                }
        })
    }
}

trait PackedSceneWords {
    fn nodes(&self) -> &[u32];
    fn triangles(&self) -> &[u32];
    fn hit_attributes(&self) -> Option<&[RayHitAttributeRecord]>;
}

impl PackedSceneWords for PackedTraceScene {
    fn nodes(&self) -> &[u32] {
        &self.nodes
    }
    fn triangles(&self) -> &[u32] {
        &self.triangles
    }
    fn hit_attributes(&self) -> Option<&[RayHitAttributeRecord]> {
        self.hit_attributes.as_deref()
    }
}

impl PackedSceneWords for BorrowedPackedTraceScene<'_> {
    fn nodes(&self) -> &[u32] {
        self.nodes
    }
    fn triangles(&self) -> &[u32] {
        self.triangles
    }
    fn hit_attributes(&self) -> Option<&[RayHitAttributeRecord]> {
        self.hit_attributes
    }
}

impl PackedTraceScene {
    /// Checks ABI lengths, finite ordered bounds, leaf ranges, triangle data,
    /// reachability, cycles, and the exact maximum traversal stack occupancy.
    pub fn validate(&self) -> Result<(), TraceGpuError> {
        validate_packed_scene(self)
    }

    /// Validates the material-facing payload required by GI shading.
    pub fn validate_secondary_attributes(&self) -> Result<(), TraceGpuError> {
        validate_secondary_attributes(self)
    }
}

impl BorrowedPackedTraceScene<'_> {
    /// Validates the packed ABI without copying either backing array.
    pub fn validate(&self) -> Result<(), TraceGpuError> {
        validate_packed_scene(self)
    }

    /// Validates the optional material-facing payload required by GI shading.
    pub fn validate_secondary_attributes(&self) -> Result<(), TraceGpuError> {
        validate_secondary_attributes(self)
    }
}

fn validate_packed_scene(scene: &impl PackedSceneWords) -> Result<(), TraceGpuError> {
    let nodes = scene.nodes();
    let triangles = scene.triangles();
    if nodes.is_empty() || triangles.is_empty() {
        return Err(TraceGpuError::EmptyGeometry);
    }
    if nodes.len() % NODE_WORDS != 0 || triangles.len() % TRIANGLE_WORDS != 0 {
        return Err(TraceGpuError::MalformedPackedLength);
    }
    let node_count = nodes.len() / NODE_WORDS;
    let triangle_count = triangles.len() / TRIANGLE_WORDS;
    if node_count > MAX_NODE_COUNT || triangle_count > MAX_TRIANGLE_COUNT {
        return Err(TraceGpuError::GeometryLimit);
    }
    for n in 0..node_count {
        let b = n * NODE_WORDS;
        for a in 0..3 {
            let lo = f32::from_bits(nodes[b + a]);
            let hi = f32::from_bits(nodes[b + 3 + a]);
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err(TraceGpuError::InvalidNode(n));
            }
        }
        let count = nodes[b + 8];
        if count == 0 {
            let second = nodes[b + 7] as usize;
            if second <= n + 1 || second >= node_count || nodes[b + 9] > 2 || n + 1 >= node_count {
                return Err(TraceGpuError::InvalidNode(n));
            }
        } else {
            let start = nodes[b + 6] as usize;
            if start
                .checked_add(count as usize)
                .is_none_or(|end| end > triangle_count)
            {
                return Err(TraceGpuError::InvalidNode(n));
            }
        }
    }
    for t in 0..triangle_count {
        let b = t * TRIANGLE_WORDS;
        let v = (0..9).all(|i| f32::from_bits(triangles[b + i]).is_finite());
        let a = vec3(triangles, b);
        let e1 = sub(vec3(triangles, b + 3), a);
        let e2 = sub(vec3(triangles, b + 6), a);
        if !v || dot(cross(e1, e2), cross(e1, e2)) <= 1.0e-20 {
            return Err(TraceGpuError::InvalidTriangle(t));
        }
    }
    let mut seen = vec![false; node_count];
    let mut stack = vec![(0usize, 0usize)];
    let mut max_stack = 0;
    while let Some((n, depth)) = stack.pop() {
        if n >= node_count || seen[n] {
            return Err(TraceGpuError::InvalidTree);
        }
        seen[n] = true;
        max_stack = max_stack.max(depth);
        let b = n * NODE_WORDS;
        if nodes[b + 8] == 0 {
            max_stack = max_stack.max(depth + 1);
            stack.push((nodes[b + 7] as usize, depth + 1));
            stack.push((n + 1, depth + 1));
        }
    }
    if seen.iter().any(|v| !v) {
        return Err(TraceGpuError::InvalidTree);
    }
    if max_stack > MAX_STACK {
        return Err(TraceGpuError::StackDepthExceeded);
    }
    Ok(())
}

fn validate_secondary_attributes(scene: &impl PackedSceneWords) -> Result<(), TraceGpuError> {
    let Some(attributes) = scene.hit_attributes() else {
        return Err(TraceGpuError::MissingHitAttributePayload);
    };
    let triangle_count = scene.triangles().len() / TRIANGLE_WORDS;
    if attributes.len() != triangle_count {
        return Err(TraceGpuError::InvalidHitAttributePayload(attributes.len()));
    }
    for (index, record) in attributes.iter().enumerate() {
        record
            .validate_secondary()
            .map_err(|_| TraceGpuError::InvalidHitAttributePayload(index))?;
    }
    Ok(())
}

/// Proves that each packed triangle's hit ABI and its evaluated radiance use
/// the same immutable material snapshot.  The proof is done once per scene /
/// radiance revision before the candidate pass; the GPU then repeats the
/// identity checks from the hit attributes before consuming the radiance row.
fn validate_material_snapshots(
    scene: &BorrowedPackedTraceScene<'_>,
    proofs: &[LightingMaterialProof],
) -> Result<(), TracePreparationError> {
    scene.validate().map_err(TracePreparationError::Trace)?;
    scene
        .validate_secondary_attributes()
        .map_err(TracePreparationError::Trace)?;
    let triangle_count = scene.triangles.len() / TRIANGLE_WORDS;
    if proofs.len() != triangle_count {
        return Err(TracePreparationError::MaterialSnapshotCountMismatch {
            triangles: triangle_count,
            proofs: proofs.len(),
        });
    }
    if proofs
        .windows(2)
        .any(|pair| pair[0].primitive_id == pair[1].primitive_id)
    {
        let duplicate = proofs
            .windows(2)
            .find(|pair| pair[0].primitive_id == pair[1].primitive_id)
            .map_or(u32::MAX, |pair| pair[0].primitive_id);
        return Err(TracePreparationError::MaterialSnapshotMismatch(duplicate));
    }
    for triangle in 0..triangle_count {
        let primitive_id = scene.triangles[triangle * TRIANGLE_WORDS + 9];
        let proof = proofs
            .binary_search_by_key(&primitive_id, |proof| proof.primitive_id)
            .ok()
            .and_then(|index| proofs.get(index))
            .ok_or(TracePreparationError::MissingMaterialSnapshot(primitive_id))?;
        let identity = scene
            .hit_attributes
            .and_then(|attributes| attributes.get(triangle))
            .map(|record| record.hit_identity())
            .ok_or(TracePreparationError::MissingMaterialSnapshot(primitive_id))?;
        let expected = RayHitMaterialSnapshot {
            material_index: proof.material_handle.index,
            material_generation: proof.material_handle.generation,
            material_revision: proof.material_revision,
            material_epoch: proof.material_epoch,
            execution_binding: proof.execution_binding,
        };
        if !expected.is_complete()
            || identity.instance_id == u32::MAX
            || identity.geometry_id == u32::MAX
            || identity.material_snapshot() != expected
        {
            return Err(TracePreparationError::MaterialSnapshotMismatch(
                primitive_id,
            ));
        }
    }
    Ok(())
}

/// Geometry-only CPU oracle over the packed input accepted by the GPU component.
/// Material-aware visibility uses [`trace_covered_reference`] instead.
pub fn trace_reference(
    scene: &PackedTraceScene,
    rays: &[TraceRay],
) -> Result<Vec<TraceHit>, TraceGpuError> {
    scene.validate()?;
    validate_rays(rays)?;
    let borrowed = BorrowedPackedTraceScene::from(scene);
    rays.iter()
        .enumerate()
        .map(|(index, ray)| {
            let hit = trace_one(&borrowed, *ray);
            if hit.hit
                && (!hit.position.iter().all(|v| v.is_finite())
                    || !unit_vector(hit.geometry_normal)
                    || (ray.differentials.is_some() && hit.uv_differentials.is_none()))
            {
                return Err(TraceGpuError::InvalidHitGeometry(index));
            }
            Ok(hit)
        })
        .collect()
}

/// Real resident upload-buffer capacities owned by a trace pass.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TraceBufferCapacityStats {
    /// Physical capacity of the single packed scene allocation, including
    /// prefix, region padding and retained slack. Region fields below overlap
    /// this allocation and must not be added to this value.
    pub scene_bytes: u64,
    /// Capacity of the node region within `scene_bytes`, in bytes.
    pub nodes_bytes: u64,
    /// Capacity of the triangle region within `scene_bytes`, in bytes.
    pub triangles_bytes: u64,
    /// Capacity of the attribute region within `scene_bytes`, in bytes.
    pub attributes_bytes: u64,
    /// Capacity of the packed ray upload buffer, in bytes.
    pub rays_bytes: u64,
    /// Number of cached mutable upload slots, including prepared/in-flight slots.
    pub upload_snapshots: usize,
    /// Current reusable buffers in the active slot, including evaluator/counts.
    /// Does not include replaced growth buffers, geometry or external inputs.
    pub upload_bytes: u64,
    /// Same capacities for other cached upload slots; disjoint from upload_bytes.
    pub pooled_upload_bytes: u64,
    /// Other immutable packed-scene allocations, disjoint from scene_bytes.
    pub pooled_scene_bytes: u64,
    /// Number of replaced buffers across all upload slots, retired when idle.
    pub retired_buffers: usize,
    /// Number of upload-buffer allocations performed by this pass.
    pub allocations: u64,
    /// Number of times the packed BVH node and triangle data was uploaded.
    /// A stable scene should increment this once for the lifetime of the pass.
    pub scene_uploads: u64,
    /// Integer scene texture payload, in addition to `scene_bytes`.
    pub covered_texture_bytes: u64,
    /// Other integer scene payloads, retained while pinned or cached for reuse.
    pub retired_covered_texture_bytes: u64,
    /// CPU padding scratch capacity; bounded by one geometry texture row.
    pub covered_upload_scratch_bytes: usize,
    /// Complete immutable scene generations uploaded to integer textures.
    pub covered_scene_uploads: u64,
    /// Full immutable scene validation passes; stable Arc frames reuse proof.
    pub scene_validations: u64,
}

/// A buffer that the render graph must import before recording a trace pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TraceGraphBuffer {
    /// Backend buffer identity.
    pub id: rhi::BufferId,
    /// Minimum byte range used by this trace dispatch.
    pub size_bytes: u64,
}

/// Exact sampled geometry resource imported by material-aware traversal.
#[derive(Clone, Copy, Debug)]
pub struct TraceGraphTexture {
    /// Native allocation with exact integer geometry words.
    pub texture: rhi::TextureId,
    /// Sampled array view bound by the covered traversal.
    pub view: rhi::TextureViewId,
    /// Physical dimensions used for graph import and logical bounds checking.
    pub extent: rhi::Extent3d,
}

/// Persistent input resources and dispatch recorder for one graph trace pass.
///
/// Clones retain the creating pass's resources independently of the mutable
/// producer. Call `retain_in_graph` before adding its commands so pins survive
/// recording until actual queue completion. Native appenders do so. Import
/// `nodes`, `triangles`, `attributes`, and `rays` as storage reads and `hits`
/// as a storage write. When present, the evaluator pass must also import and
/// read the four material buffers and its config uniform, then write
/// `material_evaluations`. The material texture rows and VT bindings are also
/// retained by the evaluator group; the evaluator dispatch uses a second
/// material group for the VT page table/atlas. The three geometry imports alias
/// one physical allocation and must be deduplicated by native buffer identity.
/// Trace-owned uploads and geometry are immutable while this recorder or its
/// graph pins them. Multiple preparations may precede recording/submission.
/// External hit/candidate/quality/material/VT buffers must independently retain
/// their exact contents and owners until completion; low-level output aliases
/// are not made private by cloning a recorder. Host-owned hit outputs are pooled.
#[derive(Clone)]
pub struct TraceGraphRecorder {
    snapshot_owner: Arc<upload_state::TraceSnapshotPin>,
    resource_owner: Arc<TraceResourceLifetime>,
    output_owner: Option<Arc<TraceOutputBuffer>>,
    frame_owner: Option<Arc<MaterialFrameSnapshotBundle>>,
    /// Exact integer geometry resources read by material-aware traversal.
    pub covered_scene_textures: Option<[TraceGraphTexture; 3]>,
    /// Live node/triangle/attribute word counts and the admitted ray count.
    pub covered_counts: Option<TraceGraphBuffer>,
    pub nodes: TraceGraphBuffer,
    pub triangles: TraceGraphBuffer,
    /// Per-triangle material-facing hit attributes.
    pub attributes: TraceGraphBuffer,
    pub rays: TraceGraphBuffer,
    pub hits: TraceGraphBuffer,
    /// Optional pre-coverage material/UV samples in the hit allocation's tail.
    pub gi_feedback: Option<TraceGiFeedbackRegion>,
    /// Candidate buffer written by the post-trace candidate-build dispatch.
    pub candidates: Option<TraceGraphBuffer>,
    /// Radiance buffer consumed by candidate build.
    pub radiance: Option<TraceGraphBuffer>,
    /// Surface buffer consumed by candidate build.
    pub surfaces: Option<TraceGraphBuffer>,
    /// Lighting parameters consumed by candidate build.
    pub params: Option<TraceGraphBuffer>,
    /// Material header snapshot read by the evaluator.
    pub material_headers: Option<TraceGraphBuffer>,
    /// Packed material parameter snapshot read by the evaluator.
    pub material_parameters: Option<TraceGraphBuffer>,
    /// Material texture-row snapshot read by the evaluator.
    pub material_texture_rows: Option<TraceGraphBuffer>,
    /// Packed execution-plan/program table read by the evaluator.
    pub execution_table: Option<TraceGraphBuffer>,
    /// Evaluator configuration uniform read by the evaluator.
    pub evaluator_config: Option<TraceGraphBuffer>,
    /// Shading-quality budget uniform shared with the composite pass.
    pub lobe_sample_budget: Option<TraceGraphBuffer>,
    /// VT page table read by the evaluator, when a published lease is bound.
    pub vt_page_table: Option<TraceGraphBuffer>,
    /// VT configuration read by the evaluator, when a published lease is bound.
    pub vt_config: Option<TraceGraphBuffer>,
    /// VT atlas view bound by the evaluator, when a published lease is bound.
    pub vt_atlas_view: Option<rhi::TextureViewId>,
    /// VT sampler bound by the evaluator, when a published lease is bound.
    pub vt_sampler: Option<rhi::SamplerId>,
    /// Material evaluator dispatch output, when the candidate path uses the
    /// authoritative material snapshot instead of the trace-only candidate.
    pub material_evaluations: Option<TraceGraphBuffer>,
    pipeline: rhi::ComputePipelineId,
    bind_group: rhi::BindGroupId,
    workgroups: u32,
    evaluator_pipeline: Option<rhi::ComputePipelineId>,
    evaluator_bind_groups: Option<[rhi::BindGroupId; 3]>,
    evaluator_workgroups: u32,
    candidate_pipeline: Option<rhi::ComputePipelineId>,
    candidate_bind_group: Option<rhi::BindGroupId>,
    material_candidate_pipeline: Option<rhi::ComputePipelineId>,
    material_candidate_bind_group: Option<rhi::BindGroupId>,
    candidate_workgroups: u32,
    covered_dispatch: Option<(rhi::ComputePipelineId, [rhi::BindGroupId; 3])>,
}

impl TraceGraphRecorder {
    /// Pins trace-owned objects and the captured material publication to a graph.
    /// The graph transfers these pins to its completion-owned allocations.
    /// External candidate/quality buffers remain owned by their caller.
    pub fn retain_in_graph(&self, graph: &mut prism_render_graph::RenderGraph) {
        graph.retain_external_owner(self.snapshot_owner.clone());
        graph.retain_external_owner(self.resource_owner.clone());
        if let Some(output) = &self.output_owner {
            graph.retain_external_owner(output.clone());
        }
        if let Some(material) = &self.frame_owner {
            graph.retain_external_owner(material.clone());
        }
    }

    /// Appends geometry traversal, or material-aware covered traversal when a
    /// snapshot is bound, to a caller-owned encoder; never submits it.
    pub fn record(&self, encoder: &mut rhi::CommandEncoder) {
        if let Some(region) = &self.gi_feedback {
            region.mark_recorded();
        }
        if let Some((pipeline, groups)) = self.covered_dispatch {
            let mut commands = vec![rhi::ComputeCommand::SetPipeline(pipeline)];
            for (index, bind_group) in groups.into_iter().enumerate() {
                commands.push(rhi::ComputeCommand::SetBindGroup {
                    index: index as u32,
                    bind_group,
                    dynamic_offsets: vec![],
                });
            }
            commands.push(rhi::ComputeCommand::Dispatch {
                x: self.workgroups,
                y: 1,
                z: 1,
            });
            encoder.push_compute_pass(Some("native-covered-bvh-trace".into()), commands);
            return;
        }
        encoder.push_compute_pass(
            Some("lighting-software-bvh-trace".into()),
            vec![
                rhi::ComputeCommand::SetPipeline(self.pipeline),
                rhi::ComputeCommand::SetBindGroup {
                    index: 0,
                    bind_group: self.bind_group,
                    dynamic_offsets: vec![],
                },
                rhi::ComputeCommand::Dispatch {
                    x: self.workgroups,
                    y: 1,
                    z: 1,
                },
            ],
        );
    }

    /// Records this dispatch into the render graph's compute execute context.
    pub fn record_graph(&self, context: &mut prism_render_graph::ExecuteContext<'_>) {
        if let Some(region) = &self.gi_feedback {
            region.mark_recorded();
        }
        if let Some((pipeline, groups)) = self.covered_dispatch {
            context
                .set_compute_pipeline(pipeline)
                .set_compute_bind_group(0, groups[0], vec![])
                .set_compute_bind_group(1, groups[1], vec![])
                .set_compute_bind_group(2, groups[2], vec![])
                .dispatch(self.workgroups, 1, 1);
            return;
        }
        context
            .set_compute_pipeline(self.pipeline)
            .set_compute_bind_group(0, self.bind_group, vec![])
            .dispatch(self.workgroups, 1, 1);
    }

    /// Records the authoritative material evaluator after trace hits exist.
    pub fn record_evaluator_graph(&self, context: &mut prism_render_graph::ExecuteContext<'_>) {
        if let (Some(pipeline), Some(bind_groups)) =
            (self.evaluator_pipeline, self.evaluator_bind_groups)
        {
            context
                .set_compute_pipeline(pipeline)
                .set_compute_bind_group(0, bind_groups[0], vec![])
                .set_compute_bind_group(1, bind_groups[1], vec![])
                .set_compute_bind_group(2, bind_groups[2], vec![])
                .dispatch(self.evaluator_workgroups, 1, 1);
        }
    }

    /// Records the candidate-build dispatch after trace hits are available.
    pub fn record_candidate_graph(&self, context: &mut prism_render_graph::ExecuteContext<'_>) {
        let selected = self
            .material_candidate_pipeline
            .zip(self.material_candidate_bind_group)
            .or_else(|| self.candidate_pipeline.zip(self.candidate_bind_group));
        if let Some((pipeline, bind_group)) = selected {
            context
                .set_compute_pipeline(pipeline)
                .set_compute_bind_group(0, bind_group, vec![])
                .dispatch(self.candidate_workgroups, 1, 1);
        }
    }
}

#[derive(Clone, Copy)]
struct ResidentBuffer {
    id: rhi::BufferId,
    capacity_bytes: u64,
}

struct TraceOutputBuffer {
    id: rhi::BufferId,
    capacity_bytes: u64,
    device: Arc<dyn RenderDevice + Send + Sync>,
}

impl Drop for TraceOutputBuffer {
    fn drop(&mut self) {
        self.device.destroy_buffer(self.id);
    }
}

/// What the published light-tree header asks the evaluator to do, and why.
///
/// Every variant leaves the frame exact; this only says whether the shader was
/// given the chance to skip lights. It exists because "this scene did not get
/// faster" has several very different causes, and the pass should be able to
/// answer which one applied without a GPU capture.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LightTreeBudget {
    /// No punctual lights, so there is no hierarchy to bind.
    #[default]
    NoLights,
    /// A hierarchy was wanted but could not be packed (too deep for the layout,
    /// or a record the packer rejects). The zeroed dummy is bound instead.
    Unavailable,
    /// A punctual light has no range window, so it attenuates at every distance
    /// and reachability cannot bound its contribution. Publishing a budget would
    /// let the traversal drop a light that still contributes, so none is
    /// published and every point keeps the full loop.
    UnboundedReach,
    /// Every published light already fits one candidate array, so the unpruned
    /// loop is exhaustive and a traversal would only add work.
    WithinCapacity {
        /// Number of punctual lights the header publishes for that comparison.
        lights: u32,
    },
    /// The header allows a traversal; the shader decides per shading point.
    Pruning {
        /// Candidate slots the shader may fill at one point.
        capacity: u32,
        /// Nodes the shader may pop at one point before giving up.
        visit_budget: u32,
    },
}

impl LightTreeBudget {
    /// Whether the pass binds the packed hierarchy rather than the dummy.
    ///
    /// A bound tree with no budget is not wasteful: the header is what the
    /// shader reads to decide, and re-packing per frame would cost more than the
    /// buffer it saves.
    #[must_use]
    pub fn binds_tree(self) -> bool {
        !matches!(self, Self::NoLights | Self::Unavailable)
    }
}

/// Owned compute pipeline and capacity-managed upload buffers.
///
/// A pass is device-affine: use only the queue belonging to the device passed
/// to [`Self::new`]. Calls require exclusive mutable access and are intended
/// for sequential render-thread dispatches. Grown-out buffers remain resident
/// until this pass is dropped because the RHI exposes ordered submissions but
/// no completion token for safe earlier retirement. Producer teardown transfers
/// its objects to the recorder lifetime; its final owner retires them through
/// the creating device after the graph's caller proves completion/cancellation.
pub struct LightingTraceGpu {
    scene_cache: NativeSceneCache,
    upload: TraceUploadState,
    upload_pool: Vec<TraceUploadState>,
    /// Parked upload/bind-group state per view slot; the active view's state is
    /// in `upload`. Pipelines, geometry and material snapshots stay shared.
    view_uploads: Vec<Option<TraceUploadState>>,
    /// View slot whose state is currently active in `upload`.
    active_view: Option<usize>,
    resource_owner: Arc<TraceResourceLifetime>,
    covered: Option<covered_gpu::CoveredTraceGpu>,
    validated_scene: Option<Arc<GpuBvhBuffers>>,
    validated_secondary: bool,
    scene_validations: u64,
    device: Arc<dyn RenderDevice + Send + Sync>,
    layout: rhi::BindGroupLayoutId,
    pipeline_layout: rhi::PipelineLayoutId,
    shader: rhi::ShaderModuleId,
    pipeline: rhi::ComputePipelineId,
    packed_layout: rhi::BindGroupLayoutId,
    packed_pipeline_layout: rhi::PipelineLayoutId,
    packed_shader: rhi::ShaderModuleId,
    packed_pipeline: rhi::ComputePipelineId,
    candidate_layout: rhi::BindGroupLayoutId,
    candidate_pipeline_layout: rhi::PipelineLayoutId,
    candidate_shader: rhi::ShaderModuleId,
    candidate_pipeline: rhi::ComputePipelineId,
    evaluator_layout: rhi::BindGroupLayoutId,
    evaluator_vt_layout: rhi::BindGroupLayoutId,
    evaluator_execution_layout: rhi::BindGroupLayoutId,
    evaluator_pipeline_layout: rhi::PipelineLayoutId,
    evaluator_shader: rhi::ShaderModuleId,
    evaluator_pipeline: rhi::ComputePipelineId,
    evaluator_link_source: Arc<str>,
    retired_evaluator_shaders: Vec<rhi::ShaderModuleId>,
    retired_evaluator_pipelines: Vec<rhi::ComputePipelineId>,
    material_candidate_layout: rhi::BindGroupLayoutId,
    material_candidate_pipeline_layout: rhi::PipelineLayoutId,
    material_candidate_shader: rhi::ShaderModuleId,
    material_candidate_pipeline: rhi::ComputePipelineId,
    scene_buffer: Option<ResidentBuffer>,
    scene_layout: Option<PackedSceneLayout>,
    evaluator_dummy_vt_page_table: rhi::BufferId,
    evaluator_dummy_vt_config: rhi::BufferId,
    evaluator_dummy_light_tree: rhi::BufferId,
    /// Zeroed 16-byte `GpuCameraView` bound when the frame names no camera.
    evaluator_dummy_camera_view: rhi::BufferId,
    /// Whether the evaluator's pipeline layout carries the light-tree binding.
    ///
    /// The tree costs a ninth storage buffer against a portable floor of eight,
    /// so the binding only exists on adapters that can afford it. Everything
    /// downstream (bind group, uploads, header writes) has to agree with this
    /// flag or the group and its layout stop matching.
    evaluator_light_tree_admitted: bool,
    evaluator_dummy_vt_atlas: rhi::TextureId,
    evaluator_dummy_vt_atlas_view: rhi::TextureViewId,
    evaluator_dummy_vt_sampler: rhi::SamplerId,
    /// Neutral stand-in for `shadow_atlas`: one layer, cleared depth of 1.0 by
    /// the default clear, so a gated read that somehow reached it would compare
    /// as fully lit rather than as fully shadowed.
    evaluator_dummy_shadow_atlas: rhi::TextureId,
    evaluator_dummy_shadow_atlas_view: rhi::TextureViewId,
    evaluator_dummy_shadow_sampler: rhi::SamplerId,
    bindless: bool,
    packed_execution_table: Vec<u32>,
    /// Latest packed light tree for `light_tree_epoch`'s publication.
    ///
    /// The words include the header the shader reads first, so this buffer is
    /// both the hierarchy and the budget that decides whether a point prunes.
    packed_light_tree: Vec<u32>,
    /// Publication epoch `packed_light_tree` was built from.
    light_tree_epoch: Option<u64>,
    /// Whether `packed_light_tree` is a publishable hierarchy.
    light_tree_available: bool,
    /// What the current publication's header asks for, and why.
    light_tree_budget: LightTreeBudget,
    packed_rays: Vec<u32>,
    allocations: u64,
    scene_uploads: u64,
}

impl LightingTraceGpu {
    fn retire_idle_input_leases(&mut self) {
        self.upload.clear_idle_scene_pins();
        for slot in &mut self.upload_pool { slot.clear_idle_scene_pins(); }
        for slot in self.parked_view_uploads_mut() { slot.clear_idle_scene_pins(); }
    }

    fn parked_view_uploads(&self) -> impl Iterator<Item = &TraceUploadState> {
        self.view_uploads.iter().filter_map(Option::as_ref)
    }

    fn parked_view_uploads_mut(&mut self) -> impl Iterator<Item = &mut TraceUploadState> {
        self.view_uploads.iter_mut().filter_map(Option::as_mut)
    }

    /// Makes `slot`'s upload state active, parking the previously active one.
    ///
    /// A single-view frame keeps one slot active for its whole life, so this is
    /// a no-op after the first frame and the warm bind groups are retained.
    fn activate_view(&mut self, slot: usize) {
        if self.active_view == Some(slot) {
            return;
        }
        while self.view_uploads.len() <= slot {
            self.view_uploads.push(None);
        }
        // Park the state of the view that was active. The first activation has
        // nothing to park: the initial `upload` was never used for a dispatch.
        if let Some(current) = self.active_view {
            let active = core::mem::replace(
                &mut self.upload,
                TraceUploadState::new(self.device.clone()),
            );
            if let Some(previous) = self.view_uploads[current].replace(active) {
                // Unreachable while callers keep one slot per view; recycle
                // rather than drop so its buffers still reach the lifetime owner.
                self.upload_pool.push(previous);
            }
        }
        self.upload = self.view_uploads[slot]
            .take()
            .unwrap_or_else(|| TraceUploadState::new(self.device.clone()));
        self.active_view = Some(slot);
    }

    // A slot can be reused only after all recorders and completion-owned graphs
    // have released it. Pipelines and geometry are cached separately.
    fn select_upload_snapshot(&mut self) {
        for slot in &mut self.upload_pool {
            slot.clear_idle_scene_pins();
        }
        if !self.upload.is_idle() {
            let mut next = self
                .upload_pool
                .iter()
                .position(TraceUploadState::is_idle)
                .map(|index| self.upload_pool.swap_remove(index))
                .unwrap_or_else(|| TraceUploadState::new(self.device.clone()));
            core::mem::swap(&mut self.upload, &mut next);
            self.upload_pool.push(next);
        }
        self.upload.clear_idle_scene_pins();
    }

    pub fn new(device: Arc<dyn RenderDevice + Send + Sync>) -> Self {
        let layout = device.create_bind_group_layout(&rhi::BindGroupLayoutDescriptor {
            label: Some("lighting-trace-gpu-layout".into()),
            entries: (0..5)
                .map(|binding| rhi::BindGroupLayoutEntry {
                    binding,
                    visibility: rhi::ShaderStages::COMPUTE,
                    ty: rhi::BindingType::Buffer {
                        ty: rhi::BufferBindingType::Storage {
                            read_only: binding != 4,
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect(),
        });
        let pipeline_layout = device.create_pipeline_layout(&rhi::PipelineLayoutDescriptor {
            label: Some("lighting-trace-gpu-pipeline-layout".into()),
            bind_group_layouts: vec![layout],
            push_constant_ranges: vec![],
        });
        let shader = device.create_shader_module(&rhi::ShaderModuleDescriptor::wgsl(TRACE_WGSL));
        let pipeline = device.create_compute_pipeline(&rhi::ComputePipelineDescriptor {
            label: Some("lighting-software-bvh-trace".into()),
            layout: Some(pipeline_layout),
            module: shader,
            entry_point: "main".into(),
        });
        let candidate_layout = device.create_bind_group_layout(&rhi::BindGroupLayoutDescriptor {
            label: Some("lighting-gi-candidate-build-layout".into()),
            entries: (0..8)
                .map(|binding| rhi::BindGroupLayoutEntry {
                    binding,
                    visibility: rhi::ShaderStages::COMPUTE,
                    ty: if binding == 6 {
                        rhi::BindingType::Buffer {
                            ty: rhi::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: Some(32),
                        }
                    } else {
                        rhi::BindingType::Buffer {
                            ty: rhi::BufferBindingType::Storage {
                                read_only: binding != 7,
                            },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        }
                    },
                    count: None,
                })
                .collect(),
        });
        let candidate_pipeline_layout =
            device.create_pipeline_layout(&rhi::PipelineLayoutDescriptor {
                label: Some("lighting-gi-candidate-build-pipeline-layout".into()),
                bind_group_layouts: vec![candidate_layout],
                push_constant_ranges: vec![],
            });
        let candidate_shader =
            device.create_shader_module(&rhi::ShaderModuleDescriptor::wgsl(CANDIDATE_WGSL));
        let candidate_pipeline = device.create_compute_pipeline(&rhi::ComputePipelineDescriptor {
            label: Some("lighting-gi-candidate-build".into()),
            layout: Some(candidate_pipeline_layout),
            module: candidate_shader,
            entry_point: "main".into(),
        });
        let evaluator_entries = vec![
                rhi::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: rhi::ShaderStages::COMPUTE,
                    ty: rhi::BindingType::Buffer {
                        ty: rhi::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                rhi::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: rhi::ShaderStages::COMPUTE,
                    ty: rhi::BindingType::Buffer {
                        ty: rhi::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: Some(
                            NATIVE_GI_MATERIAL_EVALUATOR_CONFIG_WORDS as u64 * 4,
                        ),
                    },
                    count: None,
                },
                rhi::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: rhi::ShaderStages::COMPUTE,
                    ty: rhi::BindingType::Buffer {
                        ty: rhi::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // The primary frame's camera (`GpuCameraView`, 16 bytes), the
                // one input the cascade band cannot derive from the suffix: the
                // composite selects a cascade by the receiver's distance from
                // this exact position. It is not an optional binding because
                // the pipeline layout is fixed at device creation; a frame with
                // no camera binds the zero block and leaves the suffix flag
                // clear, which is what makes the band refuse.
                rhi::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: rhi::ShaderStages::COMPUTE,
                    ty: rhi::BindingType::Buffer {
                        ty: rhi::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: Some(crate::lighting_gpu::CAMERA_VIEW_BYTES),
                    },
                    count: None,
                },
                rhi::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: rhi::ShaderStages::COMPUTE,
                    ty: rhi::BindingType::Buffer {
                        ty: rhi::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: Some(8 * core::mem::size_of::<u32>() as u64),
                    },
                    count: None,
                },
        ];
        let evaluator_layout = device.create_bind_group_layout(&rhi::BindGroupLayoutDescriptor {
            label: Some("native-gi-material-evaluator-layout".into()),
            entries: evaluator_entries.clone(),
        });
        let bindless = device
            .capabilities()
            .features
            .contains(rhi::Features::BINDLESS);
        let mut evaluator_vt_entries = vec![
            rhi::BindGroupLayoutEntry {
                binding: 0,
                visibility: rhi::ShaderStages::COMPUTE,
                ty: rhi::BindingType::Buffer {
                    ty: rhi::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            rhi::BindGroupLayoutEntry {
                binding: 1,
                visibility: rhi::ShaderStages::COMPUTE,
                ty: rhi::BindingType::Buffer {
                    ty: rhi::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            rhi::BindGroupLayoutEntry {
                binding: 2,
                visibility: rhi::ShaderStages::COMPUTE,
                ty: rhi::BindingType::Buffer {
                    ty: rhi::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            rhi::BindGroupLayoutEntry {
                binding: 5,
                visibility: rhi::ShaderStages::COMPUTE,
                ty: rhi::BindingType::Buffer {
                    ty: rhi::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            rhi::BindGroupLayoutEntry {
                binding: 6,
                visibility: rhi::ShaderStages::COMPUTE,
                ty: rhi::BindingType::Buffer {
                    ty: rhi::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: Some(32),
                },
                count: None,
            },
            rhi::BindGroupLayoutEntry {
                binding: 7,
                visibility: rhi::ShaderStages::COMPUTE,
                ty: rhi::BindingType::Texture {
                    sample_type: rhi::TextureSampleType::Float,
                    view_dimension: rhi::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            rhi::BindGroupLayoutEntry {
                binding: 8,
                visibility: rhi::ShaderStages::COMPUTE,
                ty: rhi::BindingType::Sampler(rhi::SamplerBindingType::Filtering),
                count: None,
            },
            // 10 and 11: this frame's shadow atlas and its comparison sampler.
            // Unconditional in both variants: the pipeline layout is built once
            // per device while the suffix block is per frame, and the bindless
            // generation table already owns 9. A frame with no plan binds the
            // neutral dummy and never reads it.
            rhi::BindGroupLayoutEntry {
                binding: 10,
                visibility: rhi::ShaderStages::COMPUTE,
                ty: rhi::BindingType::Texture {
                    sample_type: rhi::TextureSampleType::Depth,
                    view_dimension: rhi::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            rhi::BindGroupLayoutEntry {
                binding: 11,
                visibility: rhi::ShaderStages::COMPUTE,
                ty: rhi::BindingType::Sampler(rhi::SamplerBindingType::Comparison),
                count: None,
            },
        ];
        if bindless {
            evaluator_vt_entries.extend([
                rhi::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: rhi::ShaderStages::COMPUTE,
                    ty: rhi::BindingType::TextureArray {
                        sample_type: rhi::TextureSampleType::Float,
                        view_dimension: rhi::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: Some(MATERIAL_TEXTURE_HEAP_CAPACITY),
                },
                rhi::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: rhi::ShaderStages::COMPUTE,
                    ty: rhi::BindingType::SamplerArray(rhi::SamplerBindingType::Filtering),
                    count: Some(MATERIAL_TEXTURE_HEAP_CAPACITY),
                },
                rhi::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: rhi::ShaderStages::COMPUTE,
                    ty: rhi::BindingType::Buffer {
                        ty: rhi::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ]);
        }
        let evaluator_vt_layout =
            device.create_bind_group_layout(&rhi::BindGroupLayoutDescriptor {
                label: Some("native-gi-material-evaluator-vt-layout".into()),
                entries: evaluator_vt_entries.clone(),
            });
        // The tree is the evaluator's only optional binding: it costs a ninth
        // storage buffer while the portable floor is eight, so an adapter that
        // cannot afford it must get a pipeline layout without this entry and a
        // shader without the hook. Otherwise a device that renders today would
        // fail `create_pipeline_layout` outright.
        let storage_entries = |entries: &[rhi::BindGroupLayoutEntry]| -> u32 {
            entries
                .iter()
                .filter(|entry| {
                    matches!(
                        entry.ty,
                        rhi::BindingType::Buffer {
                            ty: rhi::BufferBindingType::Storage { .. },
                            ..
                        }
                    )
                })
                .count() as u32
        };
        let evaluator_storage_without_tree =
            storage_entries(&evaluator_entries) + storage_entries(&evaluator_vt_entries) + 1;
        let max_storage_buffers = device
            .capabilities()
            .limits
            .max_storage_buffers_per_shader_stage;
        let light_tree_admitted = evaluator_storage_without_tree < max_storage_buffers;
        let execution_bindings = if light_tree_admitted {
            vec![NATIVE_GI_EXECUTION_TABLE_BINDING, NATIVE_GI_LIGHT_TREE_BINDING]
        } else {
            vec![NATIVE_GI_EXECUTION_TABLE_BINDING]
        };
        let evaluator_execution_layout =
            device.create_bind_group_layout(&rhi::BindGroupLayoutDescriptor {
                label: Some("native-gi-material-evaluator-execution-layout".into()),
                // 0 is the execution table; 1 is the packed light tree, whose
                // first four words are its own header. The tree binding only
                // has to be large enough to read that header, so an absent
                // tree is a sixteen-byte zeroed buffer rather than a missing
                // binding the pipeline layout would reject.
                entries: execution_bindings
                    .iter()
                    .map(|&binding| rhi::BindGroupLayoutEntry {
                        binding,
                        visibility: rhi::ShaderStages::COMPUTE,
                        ty: rhi::BindingType::Buffer {
                            ty: rhi::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: (binding == NATIVE_GI_LIGHT_TREE_BINDING)
                                .then_some(16),
                        },
                        count: None,
                    })
                    .collect(),
            });
        let evaluator_pipeline_layout =
            device.create_pipeline_layout(&rhi::PipelineLayoutDescriptor {
                label: Some("native-gi-material-evaluator-pipeline-layout".into()),
                bind_group_layouts: vec![
                    evaluator_layout,
                    evaluator_vt_layout,
                    evaluator_execution_layout,
                ],
                push_constant_ranges: vec![],
            });
        let evaluator_shader_source = if bindless {
            include_str!(concat!(
                env!("OUT_DIR"),
                "/native_gi_material_evaluator_bindless.wgsl"
            ))
        } else {
            include_str!(concat!(
                env!("OUT_DIR"),
                "/native_gi_material_evaluator.wgsl"
            ))
        };
        let evaluator_shader_source = if light_tree_admitted {
            Cow::Owned(light_tree_upload::with_light_tree(evaluator_shader_source))
        } else {
            Cow::Borrowed(evaluator_shader_source)
        };
        let evaluator_shader = device.create_shader_module(&rhi::ShaderModuleDescriptor {
            label: Some("native-gi-material-evaluator".into()),
            source: rhi::ShaderSource::Wgsl(evaluator_shader_source),
        });
        let evaluator_pipeline = device.create_compute_pipeline(&rhi::ComputePipelineDescriptor {
            label: Some("native-gi-material-evaluator".into()),
            layout: Some(evaluator_pipeline_layout),
            module: evaluator_shader,
            entry_point: "main".into(),
        });
        let evaluator_dummy_vt_page_table =
            device.create_buffer(&rhi::BufferDescriptor::new(16, rhi::BufferUsages::STORAGE));
        let evaluator_dummy_vt_config =
            device.create_buffer(&rhi::BufferDescriptor::new(32, rhi::BufferUsages::STORAGE));
        // "No tree" needs no extra state: a zeroed header has node_count 0 and
        // select_capacity 0, which is exactly the documented inert header.
        let evaluator_dummy_light_tree =
            device.create_buffer(&rhi::BufferDescriptor::new(16, rhi::BufferUsages::STORAGE));
        // The camera slot is unconditional because the evaluator's group-0
        // layout is fixed at device creation, but a frame that publishes no
        // camera leaves the suffix flag clear and the cascade band refuses
        // before these zeros are measured.
        let evaluator_dummy_camera_view =
            device.create_buffer(&rhi::BufferDescriptor::new(16, rhi::BufferUsages::UNIFORM));
        let evaluator_dummy_vt_atlas = device.create_texture(&rhi::TextureDescriptor {
            label: Some("native-gi-evaluator-disabled-vt-atlas".into()),
            size: rhi::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: rhi::TextureDimension::D2,
            format: rhi::TextureFormat::Rgba8Unorm,
            usage: rhi::TextureUsages::TEXTURE_BINDING,
        });
        let evaluator_dummy_vt_atlas_view = device.create_texture_view(
            evaluator_dummy_vt_atlas,
            &rhi::TextureViewDescriptor {
                dimension: rhi::TextureViewDimension::D2Array,
                ..rhi::TextureViewDescriptor::default()
            },
        );
        let evaluator_dummy_vt_sampler = device.create_sampler(&rhi::SamplerDescriptor::default());
        // The shadow pair must exist even on frames that publish no block, so
        // the group-1 layout and therefore the pipeline layout never vary. A
        // one-layer depth texture is the smallest legal D2Array target for a
        // `texture_depth_2d_array`, and `LessEqual` matches the comparison the
        // composite's sampler performs.
        let evaluator_dummy_shadow_atlas = device.create_texture(&rhi::TextureDescriptor {
            label: Some("native-gi-evaluator-disabled-shadow-atlas".into()),
            size: rhi::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: rhi::TextureDimension::D2,
            format: rhi::TextureFormat::Depth32Float,
            usage: rhi::TextureUsages::TEXTURE_BINDING,
        });
        let evaluator_dummy_shadow_atlas_view = device.create_texture_view(
            evaluator_dummy_shadow_atlas,
            &rhi::TextureViewDescriptor {
                dimension: rhi::TextureViewDimension::D2Array,
                ..rhi::TextureViewDescriptor::default()
            },
        );
        let evaluator_dummy_shadow_sampler = device.create_sampler(&rhi::SamplerDescriptor {
            compare: Some(rhi::CompareFunction::LessEqual),
            ..rhi::SamplerDescriptor::default()
        });
        let material_candidate_layout =
            device.create_bind_group_layout(&rhi::BindGroupLayoutDescriptor {
                label: Some("lighting-gi-material-candidate-build-layout".into()),
                entries: (0..8)
                    .map(|binding| rhi::BindGroupLayoutEntry {
                        binding,
                        visibility: rhi::ShaderStages::COMPUTE,
                        ty: if binding == 5 {
                            rhi::BindingType::Buffer {
                                ty: rhi::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: Some(32),
                            }
                        } else {
                            rhi::BindingType::Buffer {
                                ty: rhi::BufferBindingType::Storage {
                                    read_only: binding != 6,
                                },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            }
                        },
                        count: None,
                    })
                    .collect(),
            });
        let material_candidate_pipeline_layout =
            device.create_pipeline_layout(&rhi::PipelineLayoutDescriptor {
                label: Some("lighting-gi-material-candidate-build-pipeline-layout".into()),
                bind_group_layouts: vec![material_candidate_layout],
                push_constant_ranges: vec![],
            });
        let material_candidate_shader = device.create_shader_module(&rhi::ShaderModuleDescriptor {
            label: Some("lighting-gi-material-candidate-build".into()),
            source: rhi::ShaderSource::Wgsl(Cow::Owned(material_candidate_shader_source())),
        });
        let material_candidate_pipeline =
            device.create_compute_pipeline(&rhi::ComputePipelineDescriptor {
                label: Some("lighting-gi-material-candidate-build".into()),
                layout: Some(material_candidate_pipeline_layout),
                module: material_candidate_shader,
                entry_point: "main".into(),
            });
        let packed_layout = device.create_bind_group_layout(&rhi::BindGroupLayoutDescriptor {
            label: Some("lighting-trace-packed-scene-layout".into()),
            entries: [0, 3, 4]
                .into_iter()
                .map(|binding| rhi::BindGroupLayoutEntry {
                    binding,
                    visibility: rhi::ShaderStages::COMPUTE,
                    ty: rhi::BindingType::Buffer {
                        ty: rhi::BufferBindingType::Storage {
                            read_only: binding != 4,
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect(),
        });
        let packed_pipeline_layout =
            device.create_pipeline_layout(&rhi::PipelineLayoutDescriptor {
                label: Some("lighting-trace-packed-scene-pipeline-layout".into()),
                bind_group_layouts: vec![packed_layout],
                push_constant_ranges: vec![],
            });
        let packed_shader = device.create_shader_module(&rhi::ShaderModuleDescriptor {
            label: Some("lighting-trace-packed-scene".into()),
            source: rhi::ShaderSource::Wgsl(Cow::Owned(scene_layout::packed_trace_shader_source())),
        });
        let packed_pipeline = device.create_compute_pipeline(&rhi::ComputePipelineDescriptor {
            label: Some("lighting-trace-packed-scene".into()),
            layout: Some(packed_pipeline_layout),
            module: packed_shader,
            entry_point: "main".into(),
        });
        Self {
            scene_cache: NativeSceneCache::new(device.clone()),
            upload: TraceUploadState::new(device.clone()),
            upload_pool: Vec::new(),
            view_uploads: Vec::new(),
            active_view: None,
            covered: None,
            validated_scene: None,
            validated_secondary: false,
            scene_validations: 0,
            resource_owner: Arc::new(TraceResourceLifetime::default()),
            device,
            layout,
            pipeline_layout,
            shader,
            pipeline,
            packed_layout,
            packed_pipeline_layout,
            packed_shader,
            packed_pipeline,
            candidate_layout,
            candidate_pipeline_layout,
            candidate_shader,
            candidate_pipeline,
            evaluator_layout,
            evaluator_execution_layout,
            evaluator_pipeline_layout,
            evaluator_shader,
            evaluator_pipeline,
            evaluator_link_source: Arc::<str>::from(""),
            retired_evaluator_shaders: Vec::new(),
            retired_evaluator_pipelines: Vec::new(),
            material_candidate_layout,
            material_candidate_pipeline_layout,
            material_candidate_shader,
            material_candidate_pipeline,
            scene_buffer: None,
            scene_layout: None,
            evaluator_vt_layout,
            bindless,
            evaluator_dummy_vt_page_table,
            evaluator_dummy_vt_config,
            evaluator_dummy_light_tree,
            evaluator_dummy_camera_view,
            evaluator_light_tree_admitted: light_tree_admitted,
            evaluator_dummy_vt_atlas,
            evaluator_dummy_vt_atlas_view,
            evaluator_dummy_vt_sampler,
            evaluator_dummy_shadow_atlas,
            evaluator_dummy_shadow_atlas_view,
            evaluator_dummy_shadow_sampler,
            packed_rays: Vec::new(),
            packed_execution_table: Vec::new(),
            packed_light_tree: Vec::new(),
            light_tree_epoch: None,
            light_tree_available: false,
            light_tree_budget: LightTreeBudget::default(),
            allocations: 0,
            scene_uploads: 0,
        }
    }

    /// Repacks the published hierarchy when the light scene changes.
    ///
    /// The epoch identifies the published light set (see
    /// [`TraceUploadState::light_tree_written`]), so an unchanged epoch means
    /// the retained words already describe this publication.
    ///
    /// Returns whether `packed_light_tree` holds words worth binding. A
    /// publication the layout cannot represent (a tree too deep, a non-finite
    /// extent) binds the zeroed dummy instead: the unpruned loop needs no
    /// tree, so this degrades to today's shading rather than failing a frame.
    ///
    /// "Worth binding" is not "prunes": the packed header also carries the
    /// budget, and a publication with nothing to gain publishes a capacity at
    /// or above its own light count, which the shader reads as "keep today's
    /// loop". Both cases keep the frame exact; only the second one pays for a
    /// buffer it then does not need, which is cheaper than a per-frame
    /// re-pack.
    fn pack_light_tree(&mut self, inputs: &ExtractedLightingInputs) -> bool {
        if self.light_tree_epoch == Some(inputs.light_scene_epoch) {
            return self.light_tree_available;
        }
        self.light_tree_epoch = Some(inputs.light_scene_epoch);
        self.light_tree_budget =
            light_tree_upload::pack_scene_lighting(&mut self.packed_light_tree, inputs);
        self.light_tree_available = self.light_tree_budget.binds_tree();
        self.light_tree_available
    }

    /// What the last prepared publication asked the evaluator to do, and why.
    ///
    /// Reported values are stable across frames that reuse the packed tree: the
    /// epoch that decides re-packing is a function of the published light set.
    #[must_use]
    pub fn light_tree_budget(&self) -> LightTreeBudget {
        self.light_tree_budget
    }

    fn ensure_evaluator_pipeline(&mut self, response_link: &str) {
        // Production snapshots carry the complete canonical link. Compare the
        // borrowed bytes before making a String/Arc copy on stable frames.
        if !response_link.is_empty() && self.evaluator_link_source.as_ref() == response_link {
            return;
        }
        // Keep the evaluator ABI identical for builtin-only and linked tables.
        // The empty input is normalized to the validated fail-closed link so
        // the optical dispatcher is always present in the generated shader.
        let normalized_link = if response_link.trim().is_empty() {
            prism_render_material::response_source::linked_registered_response_wgsl(&[])
        } else {
            response_link.to_owned()
        };
        let requested = Arc::<str>::from(normalized_link.as_str());
        if self.evaluator_link_source.as_ref() == requested.as_ref() {
            return;
        }
        // The tree is only bound when the adapter can pay for its extra
        // storage buffer, so the linked pipeline must be compiled from the
        // same variant as the layout it binds to. Injecting the hooks
        // unconditionally declares `@group(2) @binding(1)` against a layout
        // that does not have it, and pipeline creation fails.
        let linked_source = native_registered_evaluator_shader_source(&normalized_link, self.bindless);
        let source = if self.evaluator_light_tree_admitted {
            light_tree_upload::with_light_tree(linked_source)
        } else {
            linked_source
        };
        let shader = self
            .device
            .create_shader_module(&rhi::ShaderModuleDescriptor {
                label: Some("native-gi-material-evaluator-linked".into()),
                source: rhi::ShaderSource::Wgsl(Cow::Owned(source)),
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&rhi::ComputePipelineDescriptor {
                label: Some("native-gi-material-evaluator-linked".into()),
                layout: Some(self.evaluator_pipeline_layout),
                module: shader,
                entry_point: "main".into(),
            });
        self.retired_evaluator_shaders.push(self.evaluator_shader);
        self.retired_evaluator_pipelines
            .push(self.evaluator_pipeline);
        self.evaluator_shader = shader;
        self.evaluator_pipeline = pipeline;
        self.evaluator_link_source = requested;
    }

    /// Reports the actual resident upload capacities and allocation count.
    pub fn buffer_capacity_stats(&self) -> TraceBufferCapacityStats {
        let (
            covered_texture_bytes,
            retired_covered_texture_bytes,
            covered_upload_scratch_bytes,
            covered_scene_uploads,
        ) = self
            .covered
            .as_ref()
            .map_or((0, 0, 0, 0), |covered| covered.metrics());
        TraceBufferCapacityStats {
            scene_validations: self.scene_validations,
            covered_texture_bytes,
            retired_covered_texture_bytes,
            covered_upload_scratch_bytes,
            covered_scene_uploads,
            scene_bytes: self.scene_buffer.map_or(0, |buffer| buffer.capacity_bytes),
            nodes_bytes: self
                .scene_layout
                .map_or(0, |layout| layout.ranges[0].capacity),
            triangles_bytes: self
                .scene_layout
                .map_or(0, |layout| layout.ranges[1].capacity),
            attributes_bytes: self
                .scene_layout
                .map_or(0, |layout| layout.ranges[2].capacity),
            rays_bytes: self.upload.rays.map_or(0, |buffer| buffer.capacity_bytes),
            // A single-view frame parks nothing, so these totals are exactly
            // the single-view numbers; extra views add their parked state.
            upload_snapshots: 1 + self.upload_pool.len() + self.parked_view_uploads().count(),
            upload_bytes: self.upload.resident_bytes()
                + self
                    .parked_view_uploads()
                    .map(TraceUploadState::resident_bytes)
                    .sum::<u64>(),
            pooled_upload_bytes: self
                .upload_pool
                .iter()
                .chain(self.parked_view_uploads())
                .map(TraceUploadState::resident_bytes)
                .sum(),
            pooled_scene_bytes: self.scene_cache.pooled_bytes(),
            retired_buffers: self.upload.retired_buffers.len()
                + self
                    .upload_pool
                    .iter()
                    .map(|slot| slot.retired_buffers.len())
                    .sum::<usize>()
                + self
                    .parked_view_uploads()
                    .map(|slot| slot.retired_buffers.len())
                    .sum::<usize>(),
            allocations: self.allocations,
            scene_uploads: self.scene_uploads,
        }
    }

    /// Uploads scene and ray inputs into persistent capacity-managed buffers,
    /// then prepares a recorder for insertion into a caller-owned graph pass.
    ///
    /// No command buffer is created and the queue is never submitted here.
    /// `output` must have storage usage and cover every current Native hit
    /// record (`NATIVE_GI_TRACE_HIT_WORDS * 4` bytes for each ray).
    /// The recorder retains this producer's resources. Pin it to a graph with
    /// `retain_in_graph` before adding callbacks; Native appenders do so. This
    /// freezes trace-owned uploads and geometry until completion/cancellation.
    /// The caller owns and versions the external output and secondary inputs.
    pub fn prepare_graph(
        &mut self,
        queue: &dyn RenderQueue,
        scene: &BorrowedPackedTraceScene<'_>,
        rays: &[TraceRay],
        output: rhi::BufferId,
        output_size_bytes: u64,
        candidate_target: Option<LightingGiCandidateTarget>,
    ) -> Result<TraceGraphRecorder, TraceGpuError> {
        self.prepare_graph_with_material_evaluator(
            queue,
            scene,
            rays,
            output,
            output_size_bytes,
            candidate_target,
            None,
            None,
        )
    }

    /// Prepares the trace graph. A Native material snapshot selects covered
    /// traversal, followed by authoritative shading and candidate evaluation.
    /// With feedback enabled, the output must additionally cover one raw
    /// `GI_FEEDBACK_SAMPLE_WORDS` record per ray after all live hit records.
    pub fn prepare_graph_with_material_evaluator(
        &mut self,
        queue: &dyn RenderQueue,
        scene: &BorrowedPackedTraceScene<'_>,
        rays: &[TraceRay],
        output: rhi::BufferId,
        output_size_bytes: u64,
        candidate_target: Option<LightingGiCandidateTarget>,
        material_evaluator: Option<NativeGiMaterialEvaluatorInput<'_>>,
        feedback: Option<TraceGiFeedbackConfig>,
    ) -> Result<TraceGraphRecorder, TraceGpuError> {
        let same_publication = scene
            .immutable_publication()
            .zip(self.validated_scene.as_ref())
            .is_some_and(|(current, previous)| Arc::ptr_eq(current, previous));
        if !same_publication {
            scene.validate()?;
            self.validated_scene = scene.immutable_publication().cloned();
            self.validated_secondary = false;
            self.scene_validations = self.scene_validations.saturating_add(1);
        }
        validate_rays(rays)?;
        if rays.is_empty() {
            return Err(TraceGpuError::EmptyRays);
        }
        if feedback.is_some() && material_evaluator.is_none() {
            return Err(TraceGpuError::InvalidMaterialEvaluator);
        }
        let sizes = [
            byte_size(scene.nodes.len(), 4)?,
            byte_size(scene.triangles.len(), 4)?,
            byte_size(
                scene
                    .hit_attributes()
                    .map_or(1, <[RayHitAttributeRecord]>::len),
                core::mem::size_of::<RayHitAttributeRecord>(),
            )?,
            byte_size(rays.len(), RAY_WORDS * 4)?,
            byte_size(
                rays.len(),
                (HIT_WORDS
                    + if feedback.is_some() {
                        GI_FEEDBACK_SAMPLE_WORDS
                    } else {
                        0
                    })
                    * 4,
            )?,
        ];
        if let Some(evaluator) = material_evaluator.as_ref() {
            if evaluator.frame_owner.as_ref().is_some_and(|owner| {
                !Arc::ptr_eq(&owner.material().device_identity(), &self.device)
            }) {
                return Err(TraceGpuError::InvalidMaterialEvaluator);
            }
            evaluator.clone().validate(self.bindless)?;
            if self.bindless
                && !evaluator.direct_textures.as_ref().is_some_and(|textures| {
                    textures.owner().slot_count() == MATERIAL_TEXTURE_HEAP_CAPACITY
                        && textures.owner().views().len() == MATERIAL_TEXTURE_HEAP_CAPACITY as usize
                        && textures.owner().samplers().len()
                            == MATERIAL_TEXTURE_HEAP_CAPACITY as usize
                        && textures.owner().generation_buffer().is_some()
                })
            {
                return Err(TraceGpuError::InvalidMaterialTextureHeap);
            }
            self.ensure_evaluator_pipeline(&evaluator.registered_response_wgsl);
        }
        if candidate_target.is_some() || material_evaluator.is_some() {
            if !same_publication || !self.validated_secondary {
                scene.validate_secondary_attributes()?;
                self.validated_secondary = scene.immutable_publication().is_some();
            }
        }
        validate_output_size(output_size_bytes, sizes[4])?;
        let caps = self.device.capabilities();
        let limit = caps.limits.max_storage_buffer_binding_size;
        if sizes.iter().any(|size| *size > limit) {
            return Err(TraceGpuError::StorageBindingLimit);
        }
        if let Some(target) = candidate_target {
            let expected_ray_count = (target.surface_count as usize)
                .checked_mul(target.rays_per_surface as usize)
                .ok_or(TraceGpuError::BufferSizeOverflow)?;
            if target.surface_count == 0
                || target.rays_per_surface == 0
                || target.rays_per_surface > MAX_HOST_TRACE_RAYS_PER_SURFACE
                || expected_ray_count != rays.len()
            {
                return Err(TraceGpuError::CandidateBatchShape);
            }
            let candidate_bytes =
                byte_size(rays.len(), core::mem::size_of::<LightingGiCandidateInput>())?;
            let radiance_bytes = byte_size(scene.triangles.len() / TRIANGLE_WORDS, 16)?;
            let surface_bytes = byte_size(target.surface_count as usize, 80)?;
            let mut candidate_binding_sizes = vec![
                sizes[3],
                sizes[4],
                sizes[1],
                sizes[2],
                target.surfaces_size_bytes,
                target.params_size_bytes,
                target.candidates_size_bytes,
            ];
            if material_evaluator.is_none() {
                candidate_binding_sizes.push(target.radiance_size_bytes);
            }
            if candidate_binding_sizes.iter().any(|size| *size > limit) {
                return Err(TraceGpuError::CandidateStorageBindingLimit);
            }
            if target.candidates_size_bytes < candidate_bytes
                || target.surfaces_size_bytes < surface_bytes
                || target.params_size_bytes < 32
            {
                return Err(TraceGpuError::CandidateBufferTooSmall);
            }
            if material_evaluator.is_none() && target.radiance_size_bytes < radiance_bytes {
                return Err(TraceGpuError::CandidateBufferTooSmall);
            }
            if target.params_size_bytes > caps.limits.max_uniform_buffer_binding_size {
                return Err(TraceGpuError::CandidateStorageBindingLimit);
            }
        }
        let workgroups = u32::try_from(rays.len())
            .map_err(|_| TraceGpuError::DispatchLimit)?
            .div_ceil(WORKGROUP_SIZE);
        if workgroups > caps.limits.max_compute_workgroups_per_dimension {
            return Err(TraceGpuError::DispatchLimit);
        }
        let scene_layout = PackedSceneLayout::new(
            [sizes[0], sizes[1], sizes[2]],
            caps.limits.min_storage_buffer_offset_alignment,
            limit,
            caps.limits.max_buffer_size,
        )?;
        self.select_upload_snapshot();
        let (snapshot, allocated, uploaded) = self.scene_cache.prepare(queue, scene, scene_layout);
        self.scene_buffer = Some(snapshot.buffer);
        self.scene_layout = Some(scene_layout);
        self.allocations = self.allocations.saturating_add(u64::from(allocated));
        self.scene_uploads = self.scene_uploads.saturating_add(u64::from(uploaded));
        let scene_buffer = snapshot.buffer.id;
        self.upload.pin_scene(snapshot);
        let [node_view, triangle_view, attribute_view] = scene_layout.ranges;
        let (node_buffer, triangle_buffer, attribute_buffer) =
            (scene_buffer, scene_buffer, scene_buffer);
        let ray_buffer = ensure_resident_buffer(
            &*self.device,
            &mut self.upload.rays,
            &mut self.upload.retired_buffers,
            &mut self.allocations,
            sizes[3],
            limit,
        );
        let (execution_table_buffer, execution_table_size_bytes) =
            if let Some(evaluator) = material_evaluator.as_ref() {
                pack_execution_table(
                    &mut self.packed_execution_table,
                    &evaluator.execution_plan_rows,
                    &evaluator.execution_program_rows,
                )?;
                match evaluator.frame_shadow.as_ref() {
                    Some(plan) => {
                        let publication = shadow_publication(plan);
                        evaluator.incident_lighting.append_with_shadow(
                            &mut self.packed_execution_table,
                            Some(&publication),
                            evaluator.camera_view.is_some(),
                        )?;
                    }
                    None => evaluator
                        .incident_lighting
                        .append(&mut self.packed_execution_table)?,
                }
                let table_size = byte_size(self.packed_execution_table.len(), 4)?;
                if table_size > limit {
                    return Err(TraceGpuError::StorageBindingLimit);
                }
                let table = ensure_resident_buffer_with_usages(
                    &*self.device,
                    &mut self.upload.execution_table,
                    &mut self.upload.retired_buffers,
                    &mut self.allocations,
                    table_size.max(16),
                    limit,
                    rhi::BufferUsages::STORAGE
                        | rhi::BufferUsages::COPY_DST
                        | rhi::BufferUsages::COPY_SRC,
                );
                queue.write_buffer(table, 0, bytemuck::cast_slice(&self.packed_execution_table));
                (Some(table), table_size)
            } else {
                (None, 0)
            };
        // The light tree is packed from the same publication the execution
        // suffix above was packed from, so one snapshot describes both. When
        // there is no hierarchy to publish the evaluator keeps its zeroed
        // dummy, whose header already means "no tree, do not prune".
        let (light_tree_buffer, light_tree_size_bytes) =
            if let Some(evaluator) = material_evaluator.as_ref() {
                let published = match evaluator.incident_lighting.analytic() {
                    Some(inputs) => self.pack_light_tree(inputs).then_some(inputs.light_scene_epoch),
                    None => None,
                };
                if let Some(epoch) = published {
                    let tree_size = byte_size(self.packed_light_tree.len(), 4)?;
                    if tree_size > limit {
                        return Err(TraceGpuError::StorageBindingLimit);
                    }
                    let tree = ensure_resident_buffer_with_usages(
                        &*self.device,
                        &mut self.upload.light_tree,
                        &mut self.upload.retired_buffers,
                        &mut self.allocations,
                        tree_size.max(16),
                        limit,
                        rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_DST,
                    );
                    // The hierarchy only changes when the publication does, so
                    // a slot that still holds this epoch's words stays warm
                    // while the execution suffix is rewritten every frame.
                    if self.upload.light_tree_written != Some((tree, epoch)) {
                        queue.write_buffer(tree, 0, bytemuck::cast_slice(&self.packed_light_tree));
                        self.upload.light_tree_written = Some((tree, epoch));
                    }
                    (tree, tree_size.max(16))
                } else {
                    self.upload.light_tree_written = None;
                    (self.evaluator_dummy_light_tree, 16)
                }
            } else {
                (self.evaluator_dummy_light_tree, 16)
            };
        let (evaluation_buffer, evaluator_config_buffer) =
            if let Some(evaluator) = material_evaluator.as_ref() {
                let evaluation_bytes = byte_size(
                    rays.len(),
                    core::mem::size_of::<NativeGiMaterialEvaluationRecord>(),
                )?;
                if evaluation_bytes > limit
                    || evaluator.material_headers.size_bytes > limit
                    || evaluator.material_parameters.size_bytes > limit
                    || evaluator.material_texture_rows.size_bytes > limit
                    || execution_table_size_bytes > limit
                {
                    return Err(TraceGpuError::StorageBindingLimit);
                }
                let evaluation_buffer = ensure_resident_buffer_with_usages(
                    &*self.device,
                    &mut self.upload.evaluations,
                    &mut self.upload.retired_buffers,
                    &mut self.allocations,
                    evaluation_bytes.max(16),
                    limit,
                    rhi::BufferUsages::STORAGE
                        | rhi::BufferUsages::COPY_DST
                        | rhi::BufferUsages::COPY_SRC,
                );
                let config_buffer = ensure_resident_buffer_with_usages(
                    &*self.device,
                    &mut self.upload.evaluator_config,
                    &mut self.upload.retired_buffers,
                    &mut self.allocations,
                    (NATIVE_GI_MATERIAL_EVALUATOR_CONFIG_WORDS * 4) as u64,
                    limit,
                    rhi::BufferUsages::UNIFORM | rhi::BufferUsages::COPY_DST,
                );
                queue.write_buffer(config_buffer, 0, bytemuck::bytes_of(&evaluator.config));
                (Some(evaluation_buffer), Some(config_buffer))
            } else {
                (None, None)
            };
        self.pack_rays(rays, sizes[3])?;
        queue.write_buffer(ray_buffer, 0, bytemuck::cast_slice(&self.packed_rays));
        let buffers = [
            node_buffer,
            triangle_buffer,
            attribute_buffer,
            ray_buffer,
            output,
        ];
        let scene_capacity = self
            .scene_buffer
            .expect("scene allocation exists")
            .capacity_bytes;
        let use_packed_scene = scene_layout.size <= limit;
        let graph_scene_views = (!use_packed_scene).then_some(scene_layout);
        let binding_sizes = [
            if use_packed_scene {
                scene_capacity.min(limit)
            } else {
                node_view.size
            },
            if use_packed_scene {
                0
            } else {
                triangle_view.size
            },
            if use_packed_scene {
                0
            } else {
                attribute_view.size
            },
            self.upload
                .rays
                .expect("ray buffer was ensured")
                .capacity_bytes,
            output_size_bytes,
        ];
        let group = if let Some((group, previous_buffers, previous_layout, previous_sizes)) =
            self.upload.graph_bind_group
        {
            if previous_buffers == buffers
                && previous_layout == graph_scene_views
                && previous_sizes == binding_sizes
            {
                group
            } else {
                self.upload.retired_bind_groups.push(group);
                let group = self.create_graph_bind_group(buffers, binding_sizes, graph_scene_views);
                self.upload.graph_bind_group =
                    Some((group, buffers, graph_scene_views, binding_sizes));
                group
            }
        } else {
            let group = self.create_graph_bind_group(buffers, binding_sizes, graph_scene_views);
            self.upload.graph_bind_group = Some((group, buffers, graph_scene_views, binding_sizes));
            group
        };
        let candidate = if let Some(target) = candidate_target {
            let candidate_buffers = [
                ray_buffer,
                output,
                triangle_buffer,
                attribute_buffer,
                target.radiance,
                target.surfaces,
                target.params,
                target.candidates,
            ];
            let candidate_sizes = [
                self.upload
                    .rays
                    .expect("ray buffer was ensured")
                    .capacity_bytes,
                output_size_bytes,
                triangle_view.size,
                attribute_view.size,
                target.radiance_size_bytes,
                target.surfaces_size_bytes,
                target.params_size_bytes,
                target.candidates_size_bytes,
            ];
            let group = if let Some((group, previous, previous_layout, previous_sizes)) =
                self.upload.candidate_bind_group
            {
                if previous == candidate_buffers
                    && previous_layout == scene_layout
                    && previous_sizes == candidate_sizes
                {
                    group
                } else {
                    self.upload.retired_candidate_bind_groups.push(group);
                    let group = self.create_candidate_bind_group(
                        candidate_buffers,
                        candidate_sizes,
                        scene_layout,
                    );
                    self.upload.candidate_bind_group =
                        Some((group, candidate_buffers, scene_layout, candidate_sizes));
                    group
                }
            } else {
                let group = self.create_candidate_bind_group(
                    candidate_buffers,
                    candidate_sizes,
                    scene_layout,
                );
                self.upload.candidate_bind_group =
                    Some((group, candidate_buffers, scene_layout, candidate_sizes));
                group
            };
            Some((group, candidate_buffers))
        } else {
            None
        };
        let evaluator_group = if let (Some(evaluator), Some(evaluations), Some(config)) = (
            material_evaluator.as_ref(),
            evaluation_buffer,
            evaluator_config_buffer,
        ) {
            let lobe_sample_budget = evaluator
                .lobe_sample_budget
                .expect("native evaluator requires the lighting lobe budget");
            // Slot 3 is the composite's own camera block: the cascade band
            // measures from it, and a frame without one binds the zeroed dummy
            // with the suffix camera flag clear (so the band refuses).
            let camera_view = evaluator
                .camera_view
                .unwrap_or(self.evaluator_dummy_camera_view);
            let buffers = [
                output,
                config,
                evaluations,
                camera_view,
                lobe_sample_budget.id,
            ];
            let sizes = [
                output_size_bytes,
                (NATIVE_GI_MATERIAL_EVALUATOR_CONFIG_WORDS * 4) as u64,
                self.upload
                    .evaluations
                    .expect("evaluation buffer was ensured")
                    .capacity_bytes,
                crate::lighting_gpu::CAMERA_VIEW_BYTES,
                lobe_sample_budget.size_bytes,
            ];
            let group =
                if let Some((group, previous, previous_sizes)) = self.upload.evaluator_bind_group {
                    if previous == buffers && previous_sizes == sizes {
                        group
                    } else {
                        self.upload.retired_evaluator_bind_groups.push(group);
                        let group = self.create_evaluator_bind_group(buffers, sizes);
                        self.upload.evaluator_bind_group = Some((group, buffers, sizes));
                        group
                    }
                } else {
                    let group = self.create_evaluator_bind_group(buffers, sizes);
                    self.upload.evaluator_bind_group = Some((group, buffers, sizes));
                    group
                };
            let material_group_buffers = [
                evaluator.material_headers.id,
                evaluator.material_parameters.id,
                evaluator.material_texture_rows.id,
                evaluator
                    .vt
                    .as_ref()
                    .map_or(self.evaluator_dummy_vt_page_table, |vt| vt.page_table),
                evaluator
                    .vt
                    .as_ref()
                    .map_or(self.evaluator_dummy_vt_config, |vt| vt.config),
            ];
            let material_group_sizes = [
                evaluator.material_headers.size_bytes,
                evaluator.material_parameters.size_bytes,
                evaluator.material_texture_rows.size_bytes,
                // Zero means `size: None` in create_evaluator_material_bind_group:
                // bind the complete published page-table allocation rather
                // than truncating it to the first entry.
                0,
                32,
            ];
            let (atlas_view, sampler) = evaluator.vt.as_ref().map_or(
                (
                    self.evaluator_dummy_vt_atlas_view,
                    self.evaluator_dummy_vt_sampler,
                ),
                |vt| (vt.atlas_view, vt.sampler),
            );
            // A frame with a plan binds the live atlas; every other frame binds
            // the neutral dummy. The pair is not an optional layout entry, so
            // both branches must supply one, and the cache key records which.
            let (shadow_view, shadow_sampler) = evaluator.shadow_atlas.zip(evaluator.shadow_sampler).unwrap_or((
                self.evaluator_dummy_shadow_atlas_view,
                self.evaluator_dummy_shadow_sampler,
            ));
            let direct_owner = evaluator
                .direct_textures
                .as_ref()
                .map(|textures| Arc::clone(&textures.owner));
            let direct_generation = direct_owner
                .as_ref()
                .and_then(|owner| owner.generation_buffer());
            let owner_changed = match (&self.upload.evaluator_texture_owner, &direct_owner) {
                (Some(previous), Some(current)) => !Arc::ptr_eq(previous, current),
                (None, None) => false,
                _ => true,
            };
            if owner_changed {
                if let Some(previous) = self.upload.evaluator_texture_owner.take() {
                    self.upload.retired_evaluator_texture_owners.push(previous);
                }
                self.upload.evaluator_texture_owner = direct_owner.clone();
            }
            let material_group = if let Some((
                group,
                previous,
                previous_view,
                previous_sampler,
                previous_shadow_view,
                previous_shadow_sampler,
                previous_generation,
                previous_sizes,
            )) = self.upload.evaluator_vt_bind_group
            {
                if previous == material_group_buffers
                    && previous_view == atlas_view
                    && previous_sampler == sampler
                    && previous_shadow_view == shadow_view
                    && previous_shadow_sampler == shadow_sampler
                    && previous_generation == direct_generation
                    && previous_sizes == material_group_sizes
                    && !owner_changed
                {
                    group
                } else {
                    self.upload.retired_evaluator_vt_bind_groups.push(group);
                    let group = self.create_evaluator_material_bind_group(
                        material_group_buffers,
                        material_group_sizes,
                        atlas_view,
                        sampler,
                        shadow_view,
                        shadow_sampler,
                        direct_owner.as_deref(),
                    );
                    self.upload.evaluator_vt_bind_group = Some((
                        group,
                        material_group_buffers,
                        atlas_view,
                        sampler,
                        shadow_view,
                        shadow_sampler,
                        direct_generation,
                        material_group_sizes,
                    ));
                    group
                }
            } else {
                let group = self.create_evaluator_material_bind_group(
                    material_group_buffers,
                    material_group_sizes,
                    atlas_view,
                    sampler,
                    shadow_view,
                    shadow_sampler,
                    direct_owner.as_deref(),
                );
                self.upload.evaluator_vt_bind_group = Some((
                    group,
                    material_group_buffers,
                    atlas_view,
                    sampler,
                    shadow_view,
                    shadow_sampler,
                    direct_generation,
                    material_group_sizes,
                ));
                group
            };
            let execution_buffer =
                execution_table_buffer.expect("execution table was ensured for the evaluator");
            let execution_buffers = [execution_buffer, light_tree_buffer];
            // Bind the retained allocation, then delimit the live suffix with
            // its checked counts. A light-count edit within capacity must not
            // create and retain another bind group every frame. The tree's
            // bound size is its live packed length, not its capacity, so a
            // grown allocation still exposes exactly one tree.
            let execution_sizes = [
                self.upload
                    .execution_table
                    .expect("execution allocation exists")
                    .capacity_bytes,
                light_tree_size_bytes,
            ];
            let execution_group = if let Some((group, previous, previous_sizes)) =
                self.upload.evaluator_execution_bind_group
            {
                if previous == execution_buffers && previous_sizes == execution_sizes {
                    group
                } else {
                    self.upload
                        .retired_evaluator_execution_bind_groups
                        .push(group);
                    let group = self
                        .create_evaluator_execution_bind_group(execution_buffers, execution_sizes);
                    self.upload.evaluator_execution_bind_group =
                        Some((group, execution_buffers, execution_sizes));
                    group
                }
            } else {
                let group =
                    self.create_evaluator_execution_bind_group(execution_buffers, execution_sizes);
                self.upload.evaluator_execution_bind_group =
                    Some((group, execution_buffers, execution_sizes));
                group
            };
            if let Some(vt) = evaluator.vt.as_ref() {
                if self
                    .upload
                    .evaluator_vt_leases
                    .as_ref()
                    .is_none_or(|current| {
                        current.publication_generation() != vt.publication_generation
                            || current.device_generation() != vt.lease.device_generation()
                            || current.page_table() != vt.page_table
                            || current.config() != vt.config
                            || current.atlas_view() != vt.atlas_view
                            || current.sampler() != vt.sampler
                    })
                {
                    if let Some(previous) = self.upload.evaluator_vt_leases.take() {
                        self.upload.retired_evaluator_vt_leases.push(previous);
                    }
                    self.upload.evaluator_vt_leases = Some(vt.lease.clone());
                }
            } else if let Some(previous) = self.upload.evaluator_vt_leases.take() {
                self.upload.retired_evaluator_vt_leases.push(previous);
            }
            Some(([group, material_group, execution_group], buffers))
        } else {
            None
        };
        let material_candidate = if let (Some(target), Some(evaluations)) =
            (candidate_target, evaluation_buffer)
        {
            let buffers = [
                ray_buffer,
                output,
                triangle_buffer,
                attribute_buffer,
                target.surfaces,
                target.params,
                target.candidates,
                evaluations,
            ];
            let sizes = [
                self.upload
                    .rays
                    .expect("ray buffer was ensured")
                    .capacity_bytes,
                output_size_bytes,
                triangle_view.size,
                attribute_view.size,
                target.surfaces_size_bytes,
                target.params_size_bytes,
                target.candidates_size_bytes,
                self.upload
                    .evaluations
                    .expect("evaluation buffer was ensured")
                    .capacity_bytes,
            ];
            let group = if let Some((group, previous, previous_layout, previous_sizes)) =
                self.upload.material_candidate_bind_group
            {
                if previous == buffers && previous_layout == scene_layout && previous_sizes == sizes
                {
                    group
                } else {
                    self.upload
                        .retired_material_candidate_bind_groups
                        .push(group);
                    let group =
                        self.create_material_candidate_bind_group(buffers, sizes, scene_layout);
                    self.upload.material_candidate_bind_group =
                        Some((group, buffers, scene_layout, sizes));
                    group
                }
            } else {
                let group = self.create_material_candidate_bind_group(buffers, sizes, scene_layout);
                self.upload.material_candidate_bind_group =
                    Some((group, buffers, scene_layout, sizes));
                group
            };
            Some((group, buffers))
        } else {
            None
        };
        let candidate_enabled = candidate.is_some();
        let covered_dispatch = if let (Some(evaluator), Some((groups, _)), Some(config)) = (
            material_evaluator.as_ref(),
            evaluator_group,
            evaluator_config_buffer,
        ) {
            let covered = self.covered.get_or_insert_with(|| {
                covered_gpu::CoveredTraceGpu::new(
                    self.device.clone(),
                    self.evaluator_vt_layout,
                    self.evaluator_execution_layout,
                )
            });
            let frame = self
                .upload
                .covered
                .get_or_insert_with(|| covered_gpu::CoveredFrameBindings::new(self.device.clone()));
            let (pipeline, group, textures, storage) = covered.prepare(
                frame,
                queue,
                scene,
                [
                    TraceGraphBuffer {
                        id: ray_buffer,
                        size_bytes: sizes[3],
                    },
                    TraceGraphBuffer {
                        id: config,
                        size_bytes: (NATIVE_GI_MATERIAL_EVALUATOR_CONFIG_WORDS * 4) as u64,
                    },
                    TraceGraphBuffer {
                        id: output,
                        size_bytes: sizes[4],
                    },
                    evaluator
                        .lobe_sample_budget
                        .expect("validated quality budget"),
                ],
                rays.len() as u32,
                feedback,
                &self.evaluator_link_source,
                self.bindless,
            )?;
            let counts = frame.counts_buffer();
            self.upload.pin_scene(storage);
            Some(((pipeline, [group, groups[1], groups[2]]), textures, counts))
        } else {
            None
        };
        Ok(TraceGraphRecorder {
            snapshot_owner: self.upload.seal.clone(),
            resource_owner: self.resource_owner.clone(),
            output_owner: None,
            frame_owner: material_evaluator
                .as_ref()
                .and_then(|evaluator| evaluator.frame_owner.clone()),
            covered_dispatch: covered_dispatch.map(|(dispatch, _, _)| dispatch),
            covered_scene_textures: covered_dispatch.map(|(_, textures, _)| textures),
            covered_counts: covered_dispatch.map(|(_, _, counts)| counts),
            nodes: TraceGraphBuffer {
                id: node_buffer,
                size_bytes: self
                    .scene_buffer
                    .expect("scene allocation exists")
                    .capacity_bytes,
            },
            triangles: TraceGraphBuffer {
                id: triangle_buffer,
                size_bytes: self
                    .scene_buffer
                    .expect("scene allocation exists")
                    .capacity_bytes,
            },
            attributes: TraceGraphBuffer {
                id: attribute_buffer,
                size_bytes: self
                    .scene_buffer
                    .expect("scene allocation exists")
                    .capacity_bytes,
            },
            rays: TraceGraphBuffer {
                id: ray_buffer,
                size_bytes: sizes[3],
            },
            hits: TraceGraphBuffer {
                id: output,
                size_bytes: sizes[4],
            },
            gi_feedback: feedback
                .map(|_| {
                    TraceGiFeedbackRegion::new(
                        TraceGraphBuffer {
                            id: output,
                            size_bytes: sizes[4],
                        },
                        rays.len(),
                    )
                })
                .transpose()?,
            pipeline: if use_packed_scene {
                self.packed_pipeline
            } else {
                self.pipeline
            },
            bind_group: group,
            workgroups,
            candidates: candidate_target.map(|target| TraceGraphBuffer {
                id: target.candidates,
                size_bytes: target.candidates_size_bytes,
            }),
            radiance: material_evaluator
                .is_none()
                .then_some(candidate_target)
                .flatten()
                .map(|target| TraceGraphBuffer {
                    id: target.radiance,
                    size_bytes: target.radiance_size_bytes,
                }),
            surfaces: candidate_target.map(|target| TraceGraphBuffer {
                id: target.surfaces,
                size_bytes: target.surfaces_size_bytes,
            }),
            params: candidate_target.map(|target| TraceGraphBuffer {
                id: target.params,
                size_bytes: target.params_size_bytes,
            }),
            material_headers: material_evaluator
                .as_ref()
                .map(|evaluator| evaluator.material_headers),
            material_parameters: material_evaluator
                .as_ref()
                .map(|evaluator| evaluator.material_parameters),
            material_texture_rows: material_evaluator
                .as_ref()
                .map(|evaluator| evaluator.material_texture_rows),
            execution_table: execution_table_buffer.map(|id| TraceGraphBuffer {
                id,
                size_bytes: self
                    .upload
                    .execution_table
                    .expect("execution allocation exists")
                    .capacity_bytes,
            }),
            evaluator_config: evaluator_config_buffer.map(|id| TraceGraphBuffer {
                id,
                size_bytes: (NATIVE_GI_MATERIAL_EVALUATOR_CONFIG_WORDS * 4) as u64,
            }),
            lobe_sample_budget: material_evaluator
                .as_ref()
                .and_then(|evaluator| evaluator.lobe_sample_budget),
            vt_page_table: material_evaluator.as_ref().and_then(|evaluator| {
                evaluator.vt.as_ref().map(|vt| TraceGraphBuffer {
                    id: vt.page_table,
                    size_bytes: 16,
                })
            }),
            vt_config: material_evaluator.as_ref().and_then(|evaluator| {
                evaluator.vt.as_ref().map(|vt| TraceGraphBuffer {
                    id: vt.config,
                    size_bytes: 32,
                })
            }),
            vt_atlas_view: material_evaluator
                .as_ref()
                .and_then(|evaluator| evaluator.vt.as_ref().map(|vt| vt.atlas_view)),
            vt_sampler: material_evaluator
                .as_ref()
                .and_then(|evaluator| evaluator.vt.as_ref().map(|vt| vt.sampler)),
            material_evaluations: evaluation_buffer.map(|id| TraceGraphBuffer {
                id,
                size_bytes: self
                    .upload
                    .evaluations
                    .expect("evaluation buffer was ensured")
                    .capacity_bytes,
            }),
            evaluator_pipeline: evaluator_group.map(|_| self.evaluator_pipeline),
            evaluator_bind_groups: evaluator_group.map(|(groups, _)| groups),
            evaluator_workgroups: workgroups,
            candidate_pipeline: candidate_enabled.then_some(self.candidate_pipeline),
            candidate_bind_group: candidate.map(|(group, _)| group),
            material_candidate_pipeline: material_candidate
                .map(|_| self.material_candidate_pipeline),
            material_candidate_bind_group: material_candidate.map(|(group, _)| group),
            candidate_workgroups: workgroups,
        })
    }

    fn create_candidate_bind_group(
        &self,
        buffers: [rhi::BufferId; 8],
        sizes: [u64; 8],
        scene: PackedSceneLayout,
    ) -> rhi::BindGroupId {
        self.device.create_bind_group(&rhi::BindGroupDescriptor {
            label: Some("lighting-gi-candidate-build-bind-group".into()),
            layout: Some(self.candidate_layout),
            entries: buffers
                .into_iter()
                .zip(sizes)
                .enumerate()
                .map(|(binding, (buffer, size))| rhi::BindGroupEntry {
                    binding: binding as u32,
                    resource: rhi::BindingResource::Buffer {
                        buffer,
                        offset: match binding {
                            2 => scene.ranges[1].offset,
                            3 => scene.ranges[2].offset,
                            _ => 0,
                        },
                        size: Some(size),
                    },
                })
                .collect(),
        })
    }

    fn create_material_candidate_bind_group(
        &self,
        buffers: [rhi::BufferId; 8],
        sizes: [u64; 8],
        scene: PackedSceneLayout,
    ) -> rhi::BindGroupId {
        self.device.create_bind_group(&rhi::BindGroupDescriptor {
            label: Some("lighting-gi-material-candidate-build-bind-group".into()),
            layout: Some(self.material_candidate_layout),
            entries: buffers
                .into_iter()
                .zip(sizes)
                .enumerate()
                .map(|(binding, (buffer, size))| rhi::BindGroupEntry {
                    binding: binding as u32,
                    resource: rhi::BindingResource::Buffer {
                        buffer,
                        offset: match binding {
                            2 => scene.ranges[1].offset,
                            3 => scene.ranges[2].offset,
                            _ => 0,
                        },
                        size: Some(size),
                    },
                })
                .collect(),
        })
    }

    fn create_evaluator_bind_group(
        &self,
        buffers: [rhi::BufferId; 5],
        sizes: [u64; 5],
    ) -> rhi::BindGroupId {
        // Slots 0..=2 keep the trace hits, the config and the evaluation records
        // at their historical bindings; slot 3 is the frame's camera block and
        // slot 4 the lobe budget, which the layout places at binding 6.
        let entries = buffers
            .iter()
            .copied()
            .zip(sizes)
            .enumerate()
            .map(|(index, (buffer, size))| rhi::BindGroupEntry {
                binding: match index {
                    0..=3 => index as u32,
                    _ => 6,
                },
                resource: rhi::BindingResource::Buffer {
                    buffer,
                    offset: 0,
                    size: Some(size),
                },
            })
            .collect::<Vec<_>>();
        self.device.create_bind_group(&rhi::BindGroupDescriptor {
            label: Some("native-gi-material-evaluator-bind-group".into()),
            layout: Some(self.evaluator_layout),
            entries,
        })
    }

    fn create_evaluator_material_bind_group(
        &self,
        buffers: [rhi::BufferId; 5],
        sizes: [u64; 5],
        atlas_view: rhi::TextureViewId,
        sampler: rhi::SamplerId,
        shadow_view: rhi::TextureViewId,
        shadow_sampler: rhi::SamplerId,
        direct_owner: Option<&NativeMaterialTextureBindingOwner>,
    ) -> rhi::BindGroupId {
        let mut entries = buffers
            .into_iter()
            .zip(sizes)
            .enumerate()
            .map(|(index, (buffer, size))| {
                let binding = match index {
                    0..=2 => index as u32,
                    3 => 5,
                    4 => 6,
                    _ => unreachable!(),
                };
                rhi::BindGroupEntry {
                    binding,
                    resource: rhi::BindingResource::Buffer {
                        buffer,
                        offset: 0,
                        size: (size != 0).then_some(size),
                    },
                }
            })
            .collect::<Vec<_>>();
        entries.extend([
            rhi::BindGroupEntry {
                binding: 7,
                resource: rhi::BindingResource::TextureView(atlas_view),
            },
            rhi::BindGroupEntry {
                binding: 8,
                resource: rhi::BindingResource::Sampler(sampler),
            },
            rhi::BindGroupEntry {
                binding: 10,
                resource: rhi::BindingResource::TextureView(shadow_view),
            },
            rhi::BindGroupEntry {
                binding: 11,
                resource: rhi::BindingResource::Sampler(shadow_sampler),
            },
        ]);
        if self.bindless {
            let owner = direct_owner.expect("bindless evaluator requires a texture owner");
            entries.extend([
                rhi::BindGroupEntry {
                    binding: 3,
                    resource: rhi::BindingResource::TextureViewArray(owner.views().to_vec()),
                },
                rhi::BindGroupEntry {
                    binding: 4,
                    resource: rhi::BindingResource::SamplerArray(owner.samplers().to_vec()),
                },
                rhi::BindGroupEntry {
                    binding: 9,
                    resource: rhi::BindingResource::Buffer {
                        buffer: owner
                            .generation_buffer()
                            .expect("bindless owner must retain its generation buffer"),
                        offset: 0,
                        size: None,
                    },
                },
            ]);
        }
        self.device.create_bind_group(&rhi::BindGroupDescriptor {
            label: Some("native-gi-material-evaluator-material-bind-group".into()),
            layout: Some(self.evaluator_vt_layout),
            entries,
        })
    }

    fn create_evaluator_execution_bind_group(
        &self,
        buffers: [rhi::BufferId; 2],
        sizes: [u64; 2],
    ) -> rhi::BindGroupId {
        self.device.create_bind_group(&rhi::BindGroupDescriptor {
            label: Some("native-gi-material-evaluator-execution-bind-group".into()),
            layout: Some(self.evaluator_execution_layout),
            entries: buffers
                .into_iter()
                .zip(sizes)
                // The tree entry only exists when the adapter could afford the
                // ninth storage buffer, so the bound entries must match the
                // layout that was actually built.
                .take(if self.evaluator_light_tree_admitted {
                    2
                } else {
                    1
                })
                .enumerate()
                .map(|(binding, (buffer, size))| rhi::BindGroupEntry {
                    binding: binding as u32,
                    resource: rhi::BindingResource::Buffer {
                        buffer,
                        offset: 0,
                        size: Some(size),
                    },
                })
                .collect(),
        })
    }

    fn create_graph_bind_group(
        &self,
        buffers: [rhi::BufferId; 5],
        sizes: [u64; 5],
        scene: Option<PackedSceneLayout>,
    ) -> rhi::BindGroupId {
        self.device.create_bind_group(&rhi::BindGroupDescriptor {
            label: Some("lighting-trace-gpu-graph-resources".into()),
            layout: Some(if scene.is_some() {
                self.layout
            } else {
                self.packed_layout
            }),
            entries: buffers
                .into_iter()
                .zip(sizes)
                .enumerate()
                .filter(|(binding, _)| scene.is_some() || (*binding != 1 && *binding != 2))
                .map(|(binding, (buffer, size))| rhi::BindGroupEntry {
                    binding: binding as u32,
                    resource: rhi::BindingResource::Buffer {
                        buffer,
                        offset: scene
                            .and_then(|scene| scene.ranges.get(binding).map(|range| range.offset))
                            .unwrap_or(0),
                        size: Some(size),
                    },
                })
                .collect(),
        })
    }

    fn pack_rays(&mut self, rays: &[TraceRay], byte_count: u64) -> Result<(), TraceGpuError> {
        self.packed_rays.clear();
        let word_count =
            usize::try_from(byte_count / 4).map_err(|_| TraceGpuError::BufferSizeOverflow)?;
        if self.packed_rays.capacity() < word_count {
            self.packed_rays.reserve(word_count);
        }
        for ray in rays {
            self.packed_rays.extend([
                ray.origin[0].to_bits(),
                ray.origin[1].to_bits(),
                ray.origin[2].to_bits(),
                ray.t_min.to_bits(),
                ray.direction[0].to_bits(),
                ray.direction[1].to_bits(),
                ray.direction[2].to_bits(),
                ray.t_max.to_bits(),
                ray.direction_pdf.to_bits(),
                ray.selection_u01.to_bits(),
                u32::from(ray.differentials.is_some()),
                0,
            ]);
            let (origin, direction) = ray
                .differentials
                .map_or(([[0.0; 3]; 2], [[0.0; 3]; 2]), |ray| {
                    (ray.origin_derivatives(), ray.direction_derivatives())
                });
            for derivative in origin.into_iter().chain(direction) {
                self.packed_rays.extend(derivative.map(f32::to_bits));
            }
            self.packed_rays.extend([0; 4]);
        }
        Ok(())
    }
}

impl Drop for LightingTraceGpu {
    fn drop(&mut self) {
        let upload =
            core::mem::replace(&mut self.upload, TraceUploadState::new(self.device.clone()));
        let upload_pool = core::mem::take(&mut self.upload_pool);
        let view_uploads = core::mem::take(&mut self.view_uploads);
        let covered = self.covered.take();
        let scene_cache = core::mem::replace(
            &mut self.scene_cache,
            NativeSceneCache::new(self.device.clone()),
        );
        let pipelines = [
            self.pipeline,
            self.packed_pipeline,
            self.candidate_pipeline,
            self.evaluator_pipeline,
            self.material_candidate_pipeline,
        ];
        let shaders = [
            self.shader,
            self.packed_shader,
            self.candidate_shader,
            self.evaluator_shader,
            self.material_candidate_shader,
        ];
        let layouts = [
            self.pipeline_layout,
            self.packed_pipeline_layout,
            self.candidate_pipeline_layout,
            self.evaluator_pipeline_layout,
            self.material_candidate_pipeline_layout,
        ];
        let groups = [
            self.layout,
            self.packed_layout,
            self.candidate_layout,
            self.evaluator_layout,
            self.evaluator_vt_layout,
            self.evaluator_execution_layout,
            self.material_candidate_layout,
        ];
        let retired_pipelines = core::mem::take(&mut self.retired_evaluator_pipelines);
        let retired_shaders = core::mem::take(&mut self.retired_evaluator_shaders);
        let buffers = [
            self.evaluator_dummy_vt_page_table,
            self.evaluator_dummy_vt_config,
            self.evaluator_dummy_light_tree,
            self.evaluator_dummy_camera_view,
        ];
        let (texture, view, sampler) = (
            self.evaluator_dummy_vt_atlas,
            self.evaluator_dummy_vt_atlas_view,
            self.evaluator_dummy_vt_sampler,
        );
        let (shadow_texture, shadow_view, shadow_sampler) = (
            self.evaluator_dummy_shadow_atlas,
            self.evaluator_dummy_shadow_atlas_view,
            self.evaluator_dummy_shadow_sampler,
        );
        let device = self.device.clone();
        self.resource_owner.retire(Box::new(move || {
            drop(upload);
            drop(upload_pool);
            drop(view_uploads);
            drop(covered);
            drop(scene_cache);
            for buffer in buffers {
                device.destroy_buffer(buffer);
            }
            device.destroy_texture_view(view);
            device.destroy_texture(texture);
            device.destroy_sampler(sampler);
            device.destroy_texture_view(shadow_view);
            device.destroy_texture(shadow_texture);
            device.destroy_sampler(shadow_sampler);
            for pipeline in pipelines.into_iter().chain(retired_pipelines) {
                device.destroy_compute_pipeline(pipeline);
            }
            for shader in shaders.into_iter().chain(retired_shaders) {
                device.destroy_shader_module(shader);
            }
            for layout in layouts {
                device.destroy_pipeline_layout(layout);
            }
            for layout in groups {
                device.destroy_bind_group_layout(layout);
            }
        }));
    }
}

fn byte_size(count: usize, stride: usize) -> Result<u64, TraceGpuError> {
    let bytes = count
        .checked_mul(stride)
        .ok_or(TraceGpuError::BufferSizeOverflow)?;
    u64::try_from(bytes).map_err(|_| TraceGpuError::BufferSizeOverflow)
}


/// This frame's shadow tables, in the shape the execution suffix publishes.
///
/// The conversion lives here rather than in `incident_lighting` so the suffix
/// module owns the byte layout while this module owns the plan's vocabulary.
/// A slot counts as published only when `enabled` is non-zero, because a slot
/// the fit refused still carries a layer number that nothing rendered into.
fn shadow_publication(
    plan: &crate::shadow::ShadowFramePlan,
) -> incident_lighting::ShadowPublication<'_> {
    let uniforms = &plan.uniforms;
    let spot_count = u32::try_from(uniforms.spots.iter().filter(|s| s.enabled > 0.0).count())
        .unwrap_or(u32::MAX);
    let area_count = u32::try_from(uniforms.areas.iter().filter(|s| s.enabled > 0.0).count())
        .unwrap_or(u32::MAX);
    let point_cubes = u32::try_from(uniforms.points.iter().filter(|s| s.enabled > 0.0).count())
        .unwrap_or(u32::MAX);
    incident_lighting::ShadowPublication {
        uniforms: plan.uniform_bytes(),
        matrices: plan.matrix_bytes(),
        layer_count: plan.layer_count,
        spot_count,
        spot_base_layer: crate::shadow::SHADOW_SPOT_LAYER_BASE,
        area_count,
        area_base_layer: crate::shadow::SHADOW_AREA_LAYER_BASE,
        point_cubes,
        point_base_layer: crate::shadow::SHADOW_POINT_LAYER_BASE,
    }
}

fn pack_execution_table(
    packed: &mut Vec<u32>,
    plan_rows: &[[u32; EXECUTION_PLAN_ROW_WORDS]],
    program_rows: &[[u32; EXECUTION_PROGRAM_ROW_WORDS]],
) -> Result<(), TraceGpuError> {
    let plan_words = plan_rows
        .len()
        .checked_mul(EXECUTION_PLAN_ROW_WORDS)
        .ok_or(TraceGpuError::BufferSizeOverflow)?;
    let total_words = plan_words
        .checked_add(
            program_rows
                .len()
                .checked_mul(EXECUTION_PROGRAM_ROW_WORDS)
                .ok_or(TraceGpuError::BufferSizeOverflow)?,
        )
        .ok_or(TraceGpuError::BufferSizeOverflow)?;
    packed.clear();
    if packed.capacity() < total_words {
        packed.reserve(total_words);
    }
    for row in plan_rows {
        packed.extend_from_slice(row);
    }
    for row in program_rows {
        packed.extend_from_slice(row);
    }
    Ok(())
}

fn validate_output_size(output_size: u64, required_size: u64) -> Result<(), TraceGpuError> {
    if output_size < required_size {
        Err(TraceGpuError::OutputBufferTooSmall)
    } else {
        Ok(())
    }
}

fn grown_capacity(current: u64, required: u64, limit: u64) -> u64 {
    let base = current.max(required).max(4);
    let rounded = base.checked_next_power_of_two().unwrap_or(base);
    if rounded <= limit {
        rounded
    } else {
        required
    }
}

fn ensure_resident_buffer(
    device: &dyn RenderDevice,
    slot: &mut Option<ResidentBuffer>,
    retired_buffers: &mut Vec<rhi::BufferId>,
    allocations: &mut u64,
    required_bytes: u64,
    binding_limit: u64,
) -> rhi::BufferId {
    ensure_resident_buffer_with_usages(
        device,
        slot,
        retired_buffers,
        allocations,
        required_bytes,
        binding_limit,
        rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_DST,
    )
}

fn ensure_resident_buffer_with_usages(
    device: &dyn RenderDevice,
    slot: &mut Option<ResidentBuffer>,
    retired_buffers: &mut Vec<rhi::BufferId>,
    allocations: &mut u64,
    required_bytes: u64,
    binding_limit: u64,
    usages: rhi::BufferUsages,
) -> rhi::BufferId {
    if let Some(buffer) = slot.filter(|buffer| buffer.capacity_bytes >= required_bytes) {
        return buffer.id;
    }
    let capacity_bytes = grown_capacity(
        slot.map_or(0, |buffer| buffer.capacity_bytes),
        required_bytes,
        binding_limit,
    );
    let id = device.create_buffer(&rhi::BufferDescriptor::new(capacity_bytes, usages));
    if let Some(previous) = slot.replace(ResidentBuffer { id, capacity_bytes }) {
        retired_buffers.push(previous.id);
    }
    *allocations = (*allocations).saturating_add(1);
    id
}

fn validate_rays(rays: &[TraceRay]) -> Result<(), TraceGpuError> {
    if rays.len() > MAX_RAY_COUNT {
        return Err(TraceGpuError::RayLimit);
    }
    for (i, r) in rays.iter().enumerate() {
        if !r
            .origin
            .iter()
            .chain(r.direction.iter())
            .all(|v| v.is_finite())
            || !r.t_min.is_finite()
            || !r.t_max.is_finite()
            || !r.direction_pdf.is_finite()
            || r.direction_pdf <= 0.0
            || !r.selection_u01.is_finite()
            || !(0.0..1.0).contains(&r.selection_u01)
            || r.t_min < 0.0
            || r.t_max < r.t_min
            || dot(r.direction, r.direction) <= 1.0e-20
            || r.differentials
                .is_some_and(|d| d.origin() != r.origin || d.direction() != r.direction)
        {
            return Err(TraceGpuError::InvalidRay(i));
        }
    }
    Ok(())
}

fn trace_one(scene: &BorrowedPackedTraceScene<'_>, ray: TraceRay) -> TraceHit {
    trace_one_classified(scene, ray, &mut |_, _| TraceMaterialCoverage::Covered).0
}

fn trace_one_classified(
    scene: &BorrowedPackedTraceScene<'_>,
    ray: TraceRay,
    coverage: &mut impl FnMut(&TraceRay, &TraceHit) -> TraceMaterialCoverage,
) -> (TraceHit, bool) {
    let mut stack = [0u32; MAX_STACK];
    let mut sp = 0usize;
    let mut node = 0usize;
    let mut closest = ray.t_max;
    let mut hit = TraceHit::MISS;
    let mut invalid = false;
    loop {
        let b = node * NODE_WORDS;
        if box_hit(&scene.nodes, b, ray, closest) {
            let count = scene.nodes[b + 8] as usize;
            if count > 0 {
                let start = scene.nodes[b + 6] as usize;
                for tri in start..start + count {
                    if let Some((t, u, v)) =
                        triangle_hit(&scene.triangles, tri * TRIANGLE_WORDS, ray, closest)
                    {
                        let mut candidate = TraceHit {
                            hit: true,
                            primitive: scene.triangles[tri * TRIANGLE_WORDS + 9],
                            triangle_index: tri as u32,
                            instance_id: u32::MAX,
                            geometry_id: u32::MAX,
                            material_index: u32::MAX,
                            material_generation: u32::MAX,
                            material_revision: u32::MAX,
                            material_epoch: u64::MAX,
                            execution_binding: [u32::MAX; 5],
                            uv: [0.0; 2],
                            shading_normal: [0.0; 3],
                            uv_differentials: None,
                            position: core::array::from_fn(|axis| {
                                ray.origin[axis] + ray.direction[axis] * t
                            }),
                            geometry_normal: {
                                let base = tri * TRIANGLE_WORDS;
                                let a = vec3(&scene.triangles, base);
                                let n = cross(
                                    sub(vec3(&scene.triangles, base + 3), a),
                                    sub(vec3(&scene.triangles, base + 6), a),
                                );
                                let length = dot(n, n).sqrt();
                                n.map(|v| v / length)
                            },
                            tangent: [0.0; 4],
                            t,
                            u,
                            v,
                        };
                        if let Some(attributes) = scene
                            .hit_attributes()
                            .and_then(|records| records.get(tri))
                            .and_then(|record| record.interpolate(u, v).ok())
                        {
                            candidate.instance_id = attributes.identity.instance_id;
                            candidate.geometry_id = attributes.identity.geometry_id;
                            candidate.material_index = attributes.identity.material_index;
                            candidate.material_generation = attributes.identity.material_generation;
                            candidate.material_revision = attributes.identity.material_revision;
                            candidate.material_epoch = attributes.identity.material_epoch;
                            candidate.execution_binding = attributes.identity.execution_binding;
                            candidate.uv = attributes.uv;
                            candidate.shading_normal = attributes.shading_normal;
                            candidate.tangent = attributes.tangent;
                        }
                        candidate.uv_differentials =
                            ray_footprint::hit_footprint(scene, ray, candidate)
                                .ok()
                                .flatten();
                        let decision = if candidate.position.iter().all(|v| v.is_finite())
                            && unit_vector(candidate.geometry_normal)
                            && (ray.differentials.is_none() || candidate.uv_differentials.is_some())
                        {
                            coverage(&ray, &candidate)
                        } else {
                            TraceMaterialCoverage::Invalid
                        };
                        match decision {
                            TraceMaterialCoverage::Hole => {}
                            TraceMaterialCoverage::Covered if !invalid || t < closest => {
                                closest = t;
                                hit = candidate;
                                invalid = false;
                            }
                            TraceMaterialCoverage::Covered => {}
                            TraceMaterialCoverage::Invalid => {
                                // Invalid material is an occluding uncertainty,
                                // never transparent. A strictly nearer accepted
                                // surface can supersede it; a coplanar one cannot.
                                closest = t;
                                hit = candidate;
                                invalid = true;
                            }
                        }
                    }
                }
                if sp == 0 {
                    break;
                }
                sp -= 1;
                node = stack[sp] as usize;
            } else {
                let axis = scene.nodes[b + 9] as usize;
                let left = node + 1;
                let right = scene.nodes[b + 7] as usize;
                let (near, far) = if ray.direction[axis] < 0.0 {
                    (right, left)
                } else {
                    (left, right)
                };
                stack[sp] = far as u32;
                sp += 1;
                node = near;
            }
        } else if sp > 0 {
            sp -= 1;
            node = stack[sp] as usize;
        } else {
            break;
        }
    }
    (hit, invalid)
}

fn vec3(w: &[u32], b: usize) -> [f32; 3] {
    [
        f32::from_bits(w[b]),
        f32::from_bits(w[b + 1]),
        f32::from_bits(w[b + 2]),
    ]
}
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn box_hit(w: &[u32], b: usize, r: TraceRay, max_t: f32) -> bool {
    let mut lo = r.t_min;
    let mut hi = max_t;
    for a in 0..3 {
        let o = r.origin[a];
        let d = r.direction[a];
        let mn = f32::from_bits(w[b + a]);
        let mx = f32::from_bits(w[b + 3 + a]);
        if d == 0.0 {
            if o < mn || o > mx {
                return false;
            }
        } else {
            let inv = 1.0 / d;
            let mut x = (mn - o) * inv;
            let mut y = (mx - o) * inv;
            if x > y {
                core::mem::swap(&mut x, &mut y);
            }
            lo = lo.max(x);
            hi = hi.min(y);
            if lo > hi {
                return false;
            }
        }
    }
    true
}
fn triangle_hit(w: &[u32], b: usize, r: TraceRay, max_t: f32) -> Option<(f32, f32, f32)> {
    let a = vec3(w, b);
    let e1 = sub(vec3(w, b + 3), a);
    let e2 = sub(vec3(w, b + 6), a);
    let p = cross(r.direction, e2);
    let det = dot(e1, p);
    if det.abs() <= 1.0e-8 {
        return None;
    }
    let inv = 1.0 / det;
    let tv = sub(r.origin, a);
    let u = dot(tv, p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = cross(tv, e1);
    let v = dot(r.direction, q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot(e2, q) * inv;
    if t < r.t_min || t > max_t {
        None
    } else {
        Some((t, u, v))
    }
}

const TRACE_WGSL: &str = concat!(
    include_str!("../../prism_render_material/src/shaders/material_ray_differential.wesl"),
    r#"
const HIT_WORDS:u32=44u;
@group(0) @binding(0) var<storage, read> nodes: array<u32>;
@group(0) @binding(1) var<storage, read> triangles: array<u32>;
@group(0) @binding(2) var<storage, read> attributes: array<u32>;
@group(0) @binding(3) var<storage, read> rays: array<u32>;
@group(0) @binding(4) var<storage, read_write> hits: array<u32>;
fn nodes_word(i:u32)->u32{return nodes[i];}
fn nodes_length()->u32{return arrayLength(&nodes);}
fn triangles_word(i:u32)->u32{return triangles[i];}
fn triangles_length()->u32{return arrayLength(&triangles);}
fn attributes_word(i:u32)->u32{return attributes[i];}
fn attributes_length()->u32{return arrayLength(&attributes);}
fn f(w:u32)->f32{return bitcast<f32>(w);}
fn vec3at(b:u32)->vec3<f32>{return vec3<f32>(f(triangles_word(b)),f(triangles_word(b+1u)),f(triangles_word(b+2u)));}
fn finite(x:f32)->bool{return ((bitcast<u32>(x)>>23u)&255u)!=255u;}
fn finite3(v:vec3<f32>)->bool{return finite(v.x)&&finite(v.y)&&finite(v.z);}
fn slab(b:u32,o:vec3<f32>,d:vec3<f32>,tmin:f32,tmax:f32)->bool{
 var lo=tmin; var hi=tmax;
 for(var a=0u;a<3u;a++){let mn=f(nodes_word(b+a));let mx=f(nodes_word(b+3u+a));let x=o[a];let v=d[a];if(v==0.0){if(x<mn||x>mx){return false;}}else{let inv=1.0/v;var t0=(mn-x)*inv;var t1=(mx-x)*inv;if(t0>t1){let tmp=t0;t0=t1;t1=tmp;}lo=max(lo,t0);hi=min(hi,t1);if(lo>hi){return false;}}} return true;
}
fn tri_hit(b:u32,o:vec3<f32>,d:vec3<f32>,tmin:f32,tmax:f32)->vec3<f32>{
 let a=vec3at(b);let e1=vec3at(b+3u)-a;let e2=vec3at(b+6u)-a;let p=cross(d,e2);let det=dot(e1,p);if(abs(det)<=1.0e-8){return vec3<f32>(-1.0);}let inv=1.0/det;let tv=o-a;let u=dot(tv,p)*inv;if(u<0.0||u>1.0){return vec3<f32>(-1.0);}let q=cross(tv,e1);let v=dot(d,q)*inv;if(v<0.0||u+v>1.0){return vec3<f32>(-1.0);}let t=dot(e2,q)*inv;if(t<tmin||t>tmax){return vec3<f32>(-1.0);}return vec3<f32>(t,u,v);
}
fn clear_hit(hb:u32,state:u32){hits[hb]=state;for(var i=1u;i<HIT_WORDS;i++){hits[hb+i]=0u;}hits[hb+1u]=0xffffffffu;hits[hb+5u]=0xffffffffu;for(var i=6u;i<16u;i++){hits[hb+i]=0xffffffffu;}}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid:vec3<u32>){
 let ri=gid.x;if(ri>=arrayLength(&rays)/28u){return;}
 let rb=ri*28u;let hb=ri*HIT_WORDS;let o=vec3<f32>(f(rays[rb]),f(rays[rb+1u]),f(rays[rb+2u]));let tmin=f(rays[rb+3u]);let d=vec3<f32>(f(rays[rb+4u]),f(rays[rb+5u]),f(rays[rb+6u]));var closest=f(rays[rb+7u]);var best_id=0xffffffffu;var best_triangle=0xffffffffu;var bu=0.0;var bv=0.0;var node=0u;var stack:array<u32,64>;var sp=0u;var steps=0u;
 if(!trace_ray_footprint_valid(rb)){clear_hit(hb,2u);return;}
 loop{if(steps>=nodes_length()/12u*2u+1u){clear_hit(hb,2u);return;}steps++;let nb=node*12u;if(slab(nb,o,d,tmin,closest)){let count=nodes_word(nb+8u);if(count>0u){let start=nodes_word(nb+6u);for(var i=0u;i<count;i++){let ti=start+i;let tb=ti*12u;let h=tri_hit(tb,o,d,tmin,closest);if(h.x>=0.0){closest=h.x;best_id=triangles_word(tb+9u);best_triangle=ti;bu=h.y;bv=h.z;}}if(sp==0u){break;}sp--;node=stack[sp];}else{let left=node+1u;let right=nodes_word(nb+7u);let axis=nodes_word(nb+9u);var near=left;var far=right;if(d[axis]<0.0){near=right;far=left;}if(sp>=64u){clear_hit(hb,2u);return;}stack[sp]=far;sp++;node=near;}}else{if(sp==0u){break;}sp--;node=stack[sp];}}
 if(best_id==0xffffffffu){clear_hit(hb,0u);return;}
 let ab=best_triangle*40u;if(ab+39u>=attributes_length()){clear_hit(hb,2u);return;}
 let material_index=attributes_word(ab+2u);let material_generation=attributes_word(ab+3u);let material_revision=attributes_word(ab+4u);let epoch_low=attributes_word(ab+5u);let epoch_high=attributes_word(ab+6u);if(attributes_word(ab)==0xffffffffu||attributes_word(ab+1u)==0xffffffffu||material_index==0xffffffffu||material_generation==0xffffffffu||material_revision==0xffffffffu||(epoch_low==0xffffffffu&&epoch_high==0xffffffffu)){clear_hit(hb,2u);return;}
 for(var proof=7u;proof<12u;proof++){if(attributes_word(ab+proof)==0xffffffffu){clear_hit(hb,2u);return;}}
 let w=1.0-bu-bv;let uv=vec2<f32>(w*f(attributes_word(ab+12u))+bu*f(attributes_word(ab+14u))+bv*f(attributes_word(ab+16u)),w*f(attributes_word(ab+13u))+bu*f(attributes_word(ab+15u))+bv*f(attributes_word(ab+17u)));let nraw=vec3<f32>(w*f(attributes_word(ab+18u))+bu*f(attributes_word(ab+21u))+bv*f(attributes_word(ab+24u)),w*f(attributes_word(ab+19u))+bu*f(attributes_word(ab+22u))+bv*f(attributes_word(ab+25u)),w*f(attributes_word(ab+20u))+bu*f(attributes_word(ab+23u))+bv*f(attributes_word(ab+26u)));let traw=vec4<f32>(w*f(attributes_word(ab+27u))+bu*f(attributes_word(ab+31u))+bv*f(attributes_word(ab+35u)),w*f(attributes_word(ab+28u))+bu*f(attributes_word(ab+32u))+bv*f(attributes_word(ab+36u)),w*f(attributes_word(ab+29u))+bu*f(attributes_word(ab+33u))+bv*f(attributes_word(ab+37u)),w*f(attributes_word(ab+30u))+bu*f(attributes_word(ab+34u))+bv*f(attributes_word(ab+38u)));let nlen=dot(nraw,nraw);let tlen=dot(traw.xyz,traw.xyz);if(!finite(uv.x)||!finite(uv.y)||!finite3(nraw)||!finite3(traw.xyz)||!finite(traw.w)||!finite(nlen)||!finite(tlen)||nlen<=1.0e-20||tlen<=1.0e-20||abs(abs(traw.w)-1.0)>1.0e-3){clear_hit(hb,2u);return;}let n=nraw*inverseSqrt(nlen);let raw_tangent=traw.xyz*inverseSqrt(tlen);let projected_tangent=raw_tangent-n*dot(raw_tangent,n);let projected_length=dot(projected_tangent,projected_tangent);if(!finite(projected_length)||projected_length<=1.0e-20){clear_hit(hb,2u);return;}let tangent=vec4<f32>(projected_tangent*inverseSqrt(projected_length),traw.w);if(!finite3(n)||!finite3(tangent.xyz)){clear_hit(hb,2u);return;}
 let tb=best_triangle*12u;
 let pa=vec3<f32>(f(triangles_word(tb)),f(triangles_word(tb+1u)),f(triangles_word(tb+2u)));
 let pb=vec3<f32>(f(triangles_word(tb+3u)),f(triangles_word(tb+4u)),f(triangles_word(tb+5u)));
 let pc=vec3<f32>(f(triangles_word(tb+6u)),f(triangles_word(tb+7u)),f(triangles_word(tb+8u)));
 let ng_raw=cross(pb-pa,pc-pa);let ng_len=dot(ng_raw,ng_raw);let hit_position=o+d*closest;
 if(!finite3(hit_position)||!finite3(ng_raw)||!finite(ng_len)||ng_len<=1.0e-20){clear_hit(hb,2u);return;}
 let ng=ng_raw*inverseSqrt(ng_len);
 hits[hb]=1u;hits[hb+1u]=best_id;hits[hb+2u]=bitcast<u32>(closest);hits[hb+3u]=bitcast<u32>(bu);hits[hb+4u]=bitcast<u32>(bv);hits[hb+5u]=best_triangle;hits[hb+6u]=attributes_word(ab);hits[hb+7u]=attributes_word(ab+1u);hits[hb+8u]=material_index;hits[hb+9u]=material_generation;hits[hb+10u]=material_revision;hits[hb+11u]=epoch_low;hits[hb+12u]=epoch_high;for(var proof=0u;proof<5u;proof++){hits[hb+13u+proof]=attributes_word(ab+7u+proof);}hits[hb+18u]=bitcast<u32>(uv.x);hits[hb+19u]=bitcast<u32>(uv.y);hits[hb+20u]=bitcast<u32>(n.x);hits[hb+21u]=bitcast<u32>(n.y);hits[hb+22u]=bitcast<u32>(n.z);hits[hb+23u]=bitcast<u32>(tangent.x);hits[hb+24u]=bitcast<u32>(tangent.y);hits[hb+25u]=bitcast<u32>(tangent.z);hits[hb+26u]=bitcast<u32>(tangent.w);hits[hb+27u]=rays[rb+4u];hits[hb+28u]=rays[rb+5u];hits[hb+29u]=rays[rb+6u];
 hits[hb+30u]=bitcast<u32>(hit_position.x);hits[hb+31u]=bitcast<u32>(hit_position.y);hits[hb+32u]=bitcast<u32>(hit_position.z);
 hits[hb+33u]=bitcast<u32>(ng.x);hits[hb+34u]=bitcast<u32>(ng.y);hits[hb+35u]=bitcast<u32>(ng.z);
 for(var i=36u;i<HIT_WORDS;i++){hits[hb+i]=0u;}
 if(!trace_ray_footprint_valid(rb)){clear_hit(hb,2u);return;}
 if(rays[rb+10u]==1u){
  let rd=prism_path_ray(o,d,array<vec3<f32>,2>(ray_vec3(rb+12u),ray_vec3(rb+15u)),array<vec3<f32>,2>(ray_vec3(rb+18u),ray_vec3(rb+21u)));
  let footprint=prism_ray_at_triangle(rd,closest,array<vec3<f32>,3>(pa,pb,pc),array<vec2<f32>,3>(attribute_uv(ab+12u),attribute_uv(ab+14u),attribute_uv(ab+16u)),array<vec3<f32>,3>(attribute_vec3(ab+18u),attribute_vec3(ab+21u),attribute_vec3(ab+24u)));
  if(footprint.status!=0u){clear_hit(hb,2u);return;}
  let dx=footprint.uv_derivatives[0];let dy=footprint.uv_derivatives[1];let area=abs(dx.x*dy.y-dx.y*dy.x);
  if(!finite(area)){clear_hit(hb,2u);return;}
  hits[hb+36u]=bitcast<u32>(dx.x);hits[hb+37u]=bitcast<u32>(dx.y);hits[hb+38u]=bitcast<u32>(dy.x);hits[hb+39u]=bitcast<u32>(dy.y);hits[hb+40u]=bitcast<u32>(area);hits[hb+41u]=1u;
 }
}
fn ray_vec3(b:u32)->vec3<f32>{return vec3<f32>(f(rays[b]),f(rays[b+1u]),f(rays[b+2u]));}
fn attribute_uv(b:u32)->vec2<f32>{return vec2<f32>(f(attributes_word(b)),f(attributes_word(b+1u)));}
fn attribute_vec3(b:u32)->vec3<f32>{return vec3<f32>(f(attributes_word(b)),f(attributes_word(b+1u)),f(attributes_word(b+2u)));}
fn trace_ray_footprint_valid(rb:u32)->bool{
 if(rays[rb+10u]>1u||rays[rb+11u]!=0u){return false;}
 for(var i=24u;i<28u;i++){if(rays[rb+i]!=0u){return false;}}
 for(var i=12u;i<24u;i++){if(!finite(f(rays[rb+i]))||(rays[rb+10u]==0u&&rays[rb+i]!=0u)){return false;}}
 if(rays[rb+10u]==1u){let d=ray_vec3(rb+4u);let n=dot(d,d);if(!finite(n)||abs(n-1.0)>1e-5){return false;}for(var axis=0u;axis<2u;axis++){let dd=ray_vec3(rb+18u+axis*3u);let scale=max(max(abs(dd.x),abs(dd.y)),abs(dd.z));if(scale>0.0&&abs(dot(d,dd/scale))>7.62939453125e-6){return false;}}}
 return true;
}
"#
);

const CANDIDATE_WGSL: &str = concat!(
    include_str!("../../prism_render_material/src/shaders/material_ray_differential.wesl"),
    r#"
const HIT_WORDS:u32=44u;
struct Params { counts: vec4<u32>, flags: vec4<u32> }
struct Surface { position: vec4<f32>, normal: vec4<f32>, albedo: vec4<f32>, ambient: vec4<f32>, candidate_range: vec4<u32> }
struct Candidate { position_source_pdf: vec4<f32>, normal_target_pdf: vec4<f32>, radiance_selection_u01: vec4<f32>, visibility_padding: vec4<f32> }
@group(0) @binding(0) var<storage, read> rays: array<u32>;
@group(0) @binding(1) var<storage, read> hits: array<u32>;
@group(0) @binding(2) var<storage, read> triangles: array<u32>;
@group(0) @binding(3) var<storage, read> attributes: array<u32>;
@group(0) @binding(4) var<storage, read> outgoing: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> surfaces: array<Surface>;
@group(0) @binding(6) var<uniform> params: Params;
@group(0) @binding(7) var<storage, read_write> candidates: array<Candidate>;
fn f(w:u32)->f32{return bitcast<f32>(w);}
fn finite(x:f32)->bool{return ((bitcast<u32>(x)>>23u)&255u)!=255u;}
fn finite3(v:vec3<f32>)->bool{return finite(v.x)&&finite(v.y)&&finite(v.z);}
fn safe_normalize(v:vec3<f32>)->vec3<f32>{let n=dot(v,v);if(n>1.0e-20&&finite(n)){return v*inverseSqrt(n);}return vec3<f32>(0.0,1.0,0.0);}
fn luminance(v:vec3<f32>)->f32{return dot(v,vec3<f32>(0.2126,0.7152,0.0722));}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid:vec3<u32>){
 let ri=gid.x; let rays_per_surface=params.counts.w; if(rays_per_surface==0u||ri>=arrayLength(&rays)/28u){return;}
 let si=ri/rays_per_surface; let local=ri%rays_per_surface; if(si>=params.counts.x||local>=64u){return;}
 let surface=surfaces[si]; let rb=ri*28u; let hb=ri*HIT_WORDS; let base=surface.candidate_range.x+local; if(base>=arrayLength(&candidates)){return;}
 var c:Candidate; c.position_source_pdf=vec4<f32>(0.0,0.0,0.0,f(rays[rb+8u])); c.normal_target_pdf=vec4<f32>(0.0,1.0,0.0,0.0); c.radiance_selection_u01=vec4<f32>(0.0,0.0,0.0,0.0); c.visibility_padding=vec4<f32>(0.0);
 c.radiance_selection_u01.w=f(rays[rb+9u]);
 if(!finite(c.radiance_selection_u01.w)||c.radiance_selection_u01.w<0.0||c.radiance_selection_u01.w>=1.0){return;}
 let hit_state=hits[hb]; if(hit_state==2u){c.visibility_padding.x=-1.0;candidates[base]=c;return;} if(hit_state==0u){candidates[base]=c;return;} if(hit_state!=1u){c.visibility_padding.x=-1.0;candidates[base]=c;return;}
 let tri=hits[hb+5u]; if(tri>=params.flags.w||tri>=arrayLength(&outgoing)||tri>=(arrayLength(&triangles)/12u)){c.visibility_padding.x=-1.0;candidates[base]=c;return;} let tc=tri*12u; let ab=tri*40u;
 if(triangles[tc+9u]!=hits[hb+1u]||ab+39u>=arrayLength(&attributes)){c.visibility_padding.x=-1.0;candidates[base]=c;return;}
 if(attributes[ab]==0xffffffffu||attributes[ab+1u]==0xffffffffu||attributes[ab+2u]==0xffffffffu||attributes[ab+3u]==0xffffffffu||attributes[ab+4u]==0xffffffffu||attributes[ab+5u]==0xffffffffu&&attributes[ab+6u]==0xffffffffu){c.visibility_padding.x=-1.0;candidates[base]=c;return;} for(var proof=7u;proof<12u;proof++){if(attributes[ab+proof]==0xffffffffu){c.visibility_padding.x=-1.0;candidates[base]=c;return;}}
 if(attributes[ab]!=hits[hb+6u]||attributes[ab+1u]!=hits[hb+7u]||attributes[ab+2u]!=hits[hb+8u]||attributes[ab+3u]!=hits[hb+9u]||attributes[ab+4u]!=hits[hb+10u]||attributes[ab+5u]!=hits[hb+11u]||attributes[ab+6u]!=hits[hb+12u]){c.visibility_padding.x=-1.0;candidates[base]=c;return;} for(var proof=0u;proof<5u;proof++){if(attributes[ab+7u+proof]!=hits[hb+13u+proof]){c.visibility_padding.x=-1.0;candidates[base]=c;return;}}
 let o=vec3<f32>(f(rays[rb]),f(rays[rb+1u]),f(rays[rb+2u])); let d=vec3<f32>(f(rays[rb+4u]),f(rays[rb+5u]),f(rays[rb+6u])); let t=f(hits[hb+2u]); let u=f(hits[hb+3u]); let v=f(hits[hb+4u]);
 if(!finite(t)||!finite(u)||!finite(v)||t<f(rays[rb+3u])||t>f(rays[rb+7u])||u<0.0||v<0.0||u+v>1.00001){c.visibility_padding.x=-1.0;candidates[base]=c;return;}
 let w=1.0-u-v;let uv=vec2<f32>(w*f(attributes[ab+12u])+u*f(attributes[ab+14u])+v*f(attributes[ab+16u]),w*f(attributes[ab+13u])+u*f(attributes[ab+15u])+v*f(attributes[ab+17u]));let nraw=vec3<f32>(w*f(attributes[ab+18u])+u*f(attributes[ab+21u])+v*f(attributes[ab+24u]),w*f(attributes[ab+19u])+u*f(attributes[ab+22u])+v*f(attributes[ab+25u]),w*f(attributes[ab+20u])+u*f(attributes[ab+23u])+v*f(attributes[ab+26u]));let traw=vec4<f32>(w*f(attributes[ab+27u])+u*f(attributes[ab+31u])+v*f(attributes[ab+35u]),w*f(attributes[ab+28u])+u*f(attributes[ab+32u])+v*f(attributes[ab+36u]),w*f(attributes[ab+29u])+u*f(attributes[ab+33u])+v*f(attributes[ab+37u]),w*f(attributes[ab+30u])+u*f(attributes[ab+34u])+v*f(attributes[ab+38u]));let nlen=dot(nraw,nraw);let tlen=dot(traw.xyz,traw.xyz);if(!finite(uv.x)||!finite(uv.y)||!finite3(nraw)||!finite3(traw.xyz)||!finite(traw.w)||!finite(nlen)||!finite(tlen)||nlen<=1.0e-20||tlen<=1.0e-20||abs(abs(traw.w)-1.0)>1.0e-3){c.visibility_padding.x=-1.0;candidates[base]=c;return;}let n=nraw*inverseSqrt(nlen);let raw_tangent=traw.xyz*inverseSqrt(tlen);let projected_tangent=raw_tangent-n*dot(raw_tangent,n);let projected_length=dot(projected_tangent,projected_tangent);if(!finite(projected_length)||projected_length<=1.0e-20){c.visibility_padding.x=-1.0;candidates[base]=c;return;}let tangent=vec4<f32>(projected_tangent*inverseSqrt(projected_length),traw.w);if(!finite3(n)||!finite3(tangent.xyz)){c.visibility_padding.x=-1.0;candidates[base]=c;return;}let hit_uv=vec2<f32>(f(hits[hb+18u]),f(hits[hb+19u]));let hit_n=vec3<f32>(f(hits[hb+20u]),f(hits[hb+21u]),f(hits[hb+22u]));let hit_t=vec4<f32>(f(hits[hb+23u]),f(hits[hb+24u]),f(hits[hb+25u]),f(hits[hb+26u]));if(any(abs(uv-hit_uv)>vec2<f32>(1.0e-5))||any(abs(n-hit_n)>vec3<f32>(1.0e-5))||any(abs(tangent-hit_t)>vec4<f32>(1.0e-5))){c.visibility_padding.x=-1.0;candidates[base]=c;return;} let p=o+d*t; let hit_p=vec3<f32>(f(hits[hb+30u]),f(hits[hb+31u]),f(hits[hb+32u]));let hit_ng=vec3<f32>(f(hits[hb+33u]),f(hits[hb+34u]),f(hits[hb+35u]));
 let pa=vec3<f32>(f(triangles[tc]),f(triangles[tc+1u]),f(triangles[tc+2u]));let pb=vec3<f32>(f(triangles[tc+3u]),f(triangles[tc+4u]),f(triangles[tc+5u]));let pc=vec3<f32>(f(triangles[tc+6u]),f(triangles[tc+7u]),f(triangles[tc+8u]));let ng_raw=cross(pb-pa,pc-pa);let ng_len=dot(ng_raw,ng_raw);
 if(!finite3(hit_p)||!finite3(hit_ng)||!finite(ng_len)||ng_len<=1.0e-20||abs(dot(hit_ng,hit_ng)-1.0)>0.001||any(abs(hit_ng-ng_raw*inverseSqrt(ng_len))>vec3<f32>(0.00001))||any(abs(hit_p-p)>vec3<f32>(0.00001)*max(abs(p),vec3<f32>(1.0)))){c.visibility_padding.x=-1.0;candidates[base]=c;return;}
 if(!candidate_footprint_valid(rb,hb,t,array<vec3<f32>,3>(pa,pb,pc),ab)){c.visibility_padding.x=-1.0;candidates[base]=c;return;}
 let wi=safe_normalize(d); let cos_primary=max(dot(safe_normalize(surface.normal.xyz),wi),0.0); let le=outgoing[tri].xyz; if(!finite3(le)||any(le<vec3<f32>(0.0))){c.visibility_padding.x=-1.0;candidates[base]=c;return;} let target_density=luminance(surface.albedo.xyz*le*(cos_primary/3.141592653589793)); if(!finite(target_density)||target_density<0.0){c.visibility_padding.x=-1.0;candidates[base]=c;return;}
 c.position_source_pdf=vec4<f32>(p,f(rays[rb+8u])); c.normal_target_pdf=vec4<f32>(n,target_density); c.radiance_selection_u01=vec4<f32>(le,c.radiance_selection_u01.w); c.visibility_padding=vec4<f32>(1.0,0.0,0.0,0.0); candidates[base]=c;
}
fn candidate_ray3(b:u32)->vec3<f32>{return vec3<f32>(f(rays[b]),f(rays[b+1u]),f(rays[b+2u]));}
fn candidate_attr3(b:u32)->vec3<f32>{return vec3<f32>(f(attributes[b]),f(attributes[b+1u]),f(attributes[b+2u]));}
fn candidate_uv(b:u32)->vec2<f32>{return vec2<f32>(f(attributes[b]),f(attributes[b+1u]));}
fn candidate_footprint_valid(rb:u32,hb:u32,t:f32,positions:array<vec3<f32>,3>,ab:u32)->bool{
 let known=rays[rb+10u];
 if(known>1u||hits[hb+41u]!=known||hits[hb+42u]!=0u||hits[hb+43u]!=0u){return false;}
 if(rays[rb+11u]!=0u){return false;}for(var i=24u;i<28u;i++){if(rays[rb+i]!=0u){return false;}}
 for(var i=12u;i<24u;i++){if(!finite(f(rays[rb+i]))||(known==0u&&rays[rb+i]!=0u)){return false;}}
 if(known==0u){for(var i=36u;i<41u;i++){if(hits[hb+i]!=0u){return false;}}return true;}
 let direction=candidate_ray3(rb+4u);if(!finite(dot(direction,direction))||abs(dot(direction,direction)-1.0)>1e-5){return false;}
 for(var axis=0u;axis<2u;axis++){let dd=candidate_ray3(rb+18u+axis*3u);let scale=max(max(abs(dd.x),abs(dd.y)),abs(dd.z));if(scale>0.0&&abs(dot(direction,dd/scale))>7.62939453125e-6){return false;}}
 let ray=prism_path_ray(candidate_ray3(rb),candidate_ray3(rb+4u),array<vec3<f32>,2>(candidate_ray3(rb+12u),candidate_ray3(rb+15u)),array<vec3<f32>,2>(candidate_ray3(rb+18u),candidate_ray3(rb+21u)));
 let surface=prism_ray_at_triangle(ray,t,positions,array<vec2<f32>,3>(candidate_uv(ab+12u),candidate_uv(ab+14u),candidate_uv(ab+16u)),array<vec3<f32>,3>(candidate_attr3(ab+18u),candidate_attr3(ab+21u),candidate_attr3(ab+24u)));
 if(surface.status!=0u){return false;}
 let expected=vec4<f32>(surface.uv_derivatives[0],surface.uv_derivatives[1]);
 let actual=vec4<f32>(f(hits[hb+36u]),f(hits[hb+37u]),f(hits[hb+38u]),f(hits[hb+39u]));
 for(var i=0u;i<4u;i++){if(!finite(actual[i])||abs(actual[i]-expected[i])>1e-5*max(abs(expected[i]),1e-20)){return false;}}
 let area=abs(expected.x*expected.w-expected.y*expected.z);let observed=f(hits[hb+40u]);
 return finite(area)&&finite(observed)&&abs(area-observed)<=1e-4*max(area,observed);
}
"#
);

fn native_registered_evaluator_shader_source(response_link: &str, bindless: bool) -> String {
    let generated = if bindless {
        include_str!(concat!(
            env!("OUT_DIR"),
            "/native_gi_material_evaluator_bindless.wgsl"
        ))
    } else {
        include_str!(concat!(
            env!("OUT_DIR"),
            "/native_gi_material_evaluator.wgsl"
        ))
    };
    let linked = response_link
        .strip_prefix(prism_render_material::response_source::RESPONSE_FUNCTION_ABI)
        .unwrap_or_else(|| {
            panic!("registered response link must use the validated response ABI prefix")
        });
    let (registered_link, optical_link) = linked
        .split_once(prism_render_material::OPTICAL_RESPONSE_ABI)
        .unwrap_or((linked, ""));
    let linked_evaluator_body =
        wgsl_function_body(registered_link, "prism_native_registered_evaluate")
            .expect("registered response link must contain its evaluator entrypoint");
    let linked_variants = remove_wgsl_function(registered_link, "prism_native_registered_evaluate")
        .expect("registered response link must contain a removable evaluator entrypoint");
    let generated = replace_wgsl_function_body(
        generated,
        "prism_native_registered_evaluate",
        linked_evaluator_body,
    )
    .expect("native evaluator must contain the fail-closed registered entrypoint");
    let terminal_coverage_body = wgsl_function_body(
        prism_render_material::OPTICAL_RESPONSE_ABI,
        "prism_layer_terminal_coverage",
    )
    .expect("canonical optical ABI must contain terminal coverage");
    let generated = replace_wgsl_function_body(
        &generated,
        "prism_layer_terminal_coverage",
        terminal_coverage_body,
    )
    .expect("native evaluator must contain the fail-closed terminal coverage helper");
    let generated = if optical_link.is_empty() {
        generated
    } else {
        let optical_body = wgsl_function_body(optical_link, "prism_native_optical_evaluate")
            .expect("optical response link must contain its evaluator entrypoint");
        replace_wgsl_function_body(&generated, "prism_native_optical_evaluate", optical_body)
            .expect("native evaluator must contain the fail-closed optical entrypoint")
    };
    let mut optical_variants = if optical_link.is_empty() {
        String::new()
    } else {
        remove_wgsl_function(optical_link, "prism_native_optical_evaluate")
            .expect("optical response link must contain a removable evaluator entrypoint")
    };
    let generated = if let Some(body) =
        wgsl_function_body(optical_link, "prism_native_optical_coverage")
    {
        optical_variants = remove_wgsl_function(&optical_variants, "prism_native_optical_coverage")
            .expect("linked coverage dispatcher");
        replace_wgsl_function_body(&generated, "prism_native_optical_coverage", body)
            .expect("native coverage dispatcher")
    } else {
        generated
    };
    format!(
        "{generated}\n{linked_variants}\n{optical_variants}\n{}",
        crate::lighting_gpu::native_layered_primitives_wgsl()
    )
}

fn wgsl_function_body<'a>(source: &'a str, name: &str) -> Option<&'a str> {
    let marker = format!("fn {name}(");
    let start = source.find(&marker)?;
    let body_start = source[start..].find('{')? + start;
    let mut depth = 0usize;
    for (offset, byte) in source.as_bytes()[body_start..].iter().enumerate() {
        match byte {
            b'{' => depth += 1,
            b'}' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return source.get(body_start + 1..body_start + offset);
                }
            }
            _ => {}
        }
    }
    None
}

fn remove_wgsl_function(source: &str, name: &str) -> Option<String> {
    let marker = format!("fn {name}(");
    let start = source.find(&marker)?;
    let body_start = source[start..].find('{')? + start;
    let mut depth = 0usize;
    let mut end = None;
    for (offset, byte) in source.as_bytes()[body_start..].iter().enumerate() {
        match byte {
            b'{' => depth += 1,
            b'}' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    end = Some(body_start + offset + 1);
                    break;
                }
            }
            _ => {}
        }
    }
    let end = end?;
    let mut output = String::with_capacity(source.len() - (end - start));
    output.push_str(&source[..start]);
    output.push_str(&source[end..]);
    Some(output)
}

fn replace_wgsl_function_body(source: &str, name: &str, body: &str) -> Option<String> {
    let marker = format!("fn {name}(");
    let start = source.find(&marker)?;
    let body_start = source[start..].find('{')? + start;
    let mut depth = 0usize;
    let mut end = None;
    for (offset, byte) in source.as_bytes()[body_start..].iter().enumerate() {
        match byte {
            b'{' => depth += 1,
            b'}' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    end = Some(body_start + offset + 1);
                    break;
                }
            }
            _ => {}
        }
    }
    let end = end?;
    let mut output = String::with_capacity(source.len() + body.len());
    output.push_str(&source[..body_start + 1]);
    output.push_str(body);
    output.push_str(&source[end - 1..]);
    Some(output)
}

fn material_candidate_shader_source() -> String {
    let mut source = CANDIDATE_WGSL
        .replace(
            "@group(0) @binding(4) var<storage, read> outgoing: array<vec4<f32>>;\n",
            "",
        )
        .replace(
            "@group(0) @binding(5) var<storage, read> surfaces: array<Surface>;",
            "@group(0) @binding(4) var<storage, read> surfaces: array<Surface>;",
        )
        .replace(
            "@group(0) @binding(6) var<uniform> params: Params;",
            "@group(0) @binding(5) var<uniform> params: Params;",
        )
        .replace(
            "@group(0) @binding(7) var<storage, read_write> candidates: array<Candidate>;",
            "@group(0) @binding(6) var<storage, read_write> candidates: array<Candidate>;\n@group(0) @binding(7) var<storage, read> evaluations: array<vec4<f32>>;",
        );
    assert!(
        source.contains("@group(0) @binding(7) var<storage, read> evaluations"),
        "material candidate shader must expose evaluator output"
    );
    let old = "let tri=hits[hb+5u]; if(tri>=params.flags.w||tri>=arrayLength(&outgoing)||tri>=(arrayLength(&triangles)/12u)){c.visibility_padding.x=-1.0;candidates[base]=c;return;} let tc=tri*12u; let ab=tri*40u;";
    let replacement = "let tri=hits[hb+5u]; if(tri>=(arrayLength(&triangles)/12u)){c.visibility_padding.x=-1.0;candidates[base]=c;return;} let tc=tri*12u; let ab=tri*40u;";
    assert!(
        source.contains(old),
        "material candidate shader must remove the trace-only radiance bounds check"
    );
    source = source.replace(old, replacement);
    let old = "let le=outgoing[tri].xyz; if(!finite3(le)||any(le<vec3<f32>(0.0))){c.visibility_padding.x=-1.0;candidates[base]=c;return;}";
    // NativeGiMaterialEvaluationRecord is 20 u32 words, or five vec4 lanes.
    let replacement = "let evaluation_base=ri*5u; if(evaluation_base+3u>=arrayLength(&evaluations)){c.visibility_padding.x=-1.0;candidates[base]=c;return;} let evaluation_head=evaluations[evaluation_base]; let evaluation_identity_a=evaluations[evaluation_base+1u]; let evaluation_identity_b=evaluations[evaluation_base+2u]; let evaluation_identity_c=evaluations[evaluation_base+3u]; if(bitcast<u32>(evaluation_head.w)!=1u || bitcast<u32>(evaluation_identity_a.x)!=hits[hb+6u] || bitcast<u32>(evaluation_identity_a.y)!=hits[hb+7u] || bitcast<u32>(evaluation_identity_a.z)!=hits[hb+8u] || bitcast<u32>(evaluation_identity_a.w)!=hits[hb+9u] || bitcast<u32>(evaluation_identity_b.x)!=hits[hb+10u] || bitcast<u32>(evaluation_identity_b.y)!=hits[hb+11u] || bitcast<u32>(evaluation_identity_b.z)!=hits[hb+12u] || bitcast<u32>(evaluation_identity_b.w)!=hits[hb+13u] || bitcast<u32>(evaluation_identity_c.x)!=hits[hb+14u] || bitcast<u32>(evaluation_identity_c.y)!=hits[hb+15u] || bitcast<u32>(evaluation_identity_c.z)!=hits[hb+16u] || bitcast<u32>(evaluation_identity_c.w)!=hits[hb+17u]){c.visibility_padding.x=-1.0;candidates[base]=c;return;} let le=evaluation_head.xyz; if(!finite3(le)||any(le<vec3<f32>(0.0))){c.visibility_padding.x=-1.0;candidates[base]=c;return;}";
    assert!(
        source.contains(old),
        "material candidate shader must replace triangle radiance consumption"
    );
    source.replace_range(
        source
            .find(old)
            .expect("candidate radiance expression exists")
            ..source
                .find(old)
                .expect("candidate radiance expression exists")
                + old.len(),
        replacement,
    );
    assert!(
        !source.contains("outgoing"),
        "material candidate shader must not retain the trace-only radiance input"
    );
    source
}

/// CPU mirror of the hit point's punctual shadow path (D1): the suffix block
/// ABI, the slot word offsets, the matrix decode, the cube face convention and
/// the gates that must reject before the atlas is read.
#[cfg(test)]
mod hit_shadow_mirror {
    use super::*;
    include!("../text/unit/gi_hit_shadow_mirror.rs");
}

#[cfg(test)]
mod hit_shadow_gpu {
    use super::*;
    include!("../text/unit/gi_hit_shadow_gpu.rs");
}

#[cfg(test)]
mod tests {
    use super::*;
    mod hit_context_tests {
        include!("../text/unit/lighting_trace_hit_context.rs");
    }
    mod incident_lighting_tests {
        include!("../text/unit/gi_incident_lighting.rs");
    }
    mod gi_incident_reference_tests {
        include!("../text/unit/gi_incident_reference.rs");
    }
    mod light_tree_gi_tests {
        include!("../text/unit/light_tree_gi.rs");
    }
    mod packed_scene_tests {
        include!("../text/unit/lighting_trace_packed_scene.rs");
    }
    mod optical_coverage_tests {
        include!("../text/unit/lighting_optical_coverage.rs");
    }
    mod covered_gpu_tests {
        include!("../text/unit/lighting_trace_covered_gpu.rs");
    }
    mod resource_lifetime_tests {
        include!("../text/unit/lighting_trace_resource_lifetime.rs");
    }
    mod ray_footprint_tests {
        include!("../text/unit/lighting_trace_ray_footprint.rs");
    }
    mod receiver_gpu_tests {
        include!("../text/unit/lighting_receiver_gpu.rs");
    }
    mod gi_views_tests {
        include!("../text/unit/lighting_trace_gi_views.rs");
    }
    use prism_render_architecture::ray_scene::{Bvh, BvhBuildConfig, Triangle};
    use prism_render_driver::{BufferDescriptor, BufferState, BufferUsages, Instance as _};
    use prism_render_driver_wgpu::{require_hardware_gpu, HardwareDeviceError, WgpuInstance};
    use prism_render_graph::{BufferDesc, ImportedBuffer, PassFlags, PassKind, RenderGraph};

    // Capture the descriptors sent by the production constructor/graph path;
    // the null backend itself intentionally does not validate storage access.
    struct DescriptorDevice {
        inner: prism_render_driver_null::NullDevice,
        capabilities: rhi::DeviceCapabilities,
        layouts: std::sync::Mutex<Vec<rhi::BindGroupLayoutDescriptor>>,
        groups: std::sync::Mutex<Vec<rhi::BindGroupDescriptor>>,
    }

    macro_rules! forward_device_calls {
        ($($name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)?;)*) => {
            $(fn $name(&self, $($arg: $ty),*) $(-> $ret)? {
                self.inner.$name($($arg),*)
            })*
        };
    }

    impl RenderDevice for DescriptorDevice {
        fn capabilities(&self) -> &rhi::DeviceCapabilities {
            &self.capabilities
        }

        fn create_bind_group_layout(
            &self,
            descriptor: &rhi::BindGroupLayoutDescriptor,
        ) -> rhi::BindGroupLayoutId {
            self.layouts.lock().unwrap().push(descriptor.clone());
            self.inner.create_bind_group_layout(descriptor)
        }

        fn create_bind_group(&self, descriptor: &rhi::BindGroupDescriptor) -> rhi::BindGroupId {
            self.groups.lock().unwrap().push(descriptor.clone());
            self.inner.create_bind_group(descriptor)
        }

        forward_device_calls! {
            create_buffer(descriptor: &rhi::BufferDescriptor) -> rhi::BufferId;
            create_texture(descriptor: &rhi::TextureDescriptor) -> rhi::TextureId;
            create_texture_view(texture: rhi::TextureId, descriptor: &rhi::TextureViewDescriptor) -> rhi::TextureViewId;
            create_sampler(descriptor: &rhi::SamplerDescriptor) -> rhi::SamplerId;
            create_shader_module(descriptor: &rhi::ShaderModuleDescriptor) -> rhi::ShaderModuleId;
            create_pipeline_layout(descriptor: &rhi::PipelineLayoutDescriptor) -> rhi::PipelineLayoutId;
            create_render_pipeline(descriptor: &rhi::RenderPipelineDescriptor) -> rhi::RenderPipelineId;
            create_compute_pipeline(descriptor: &rhi::ComputePipelineDescriptor) -> rhi::ComputePipelineId;
            destroy_buffer(id: rhi::BufferId);
            destroy_texture(id: rhi::TextureId);
            destroy_texture_view(id: rhi::TextureViewId);
            destroy_sampler(id: rhi::SamplerId);
            destroy_shader_module(id: rhi::ShaderModuleId);
            destroy_bind_group_layout(id: rhi::BindGroupLayoutId);
            destroy_bind_group(id: rhi::BindGroupId);
            destroy_pipeline_layout(id: rhi::PipelineLayoutId);
            destroy_render_pipeline(id: rhi::RenderPipelineId);
            destroy_compute_pipeline(id: rhi::ComputePipelineId);
        }
    }

    fn descriptor_device() -> (Arc<DescriptorDevice>, prism_render_driver_null::NullQueue) {
        let instance = prism_render_driver_null::NullInstance::new();
        let adapter = instance
            .request_adapter(&rhi::RequestAdapterOptions::default())
            .unwrap();
        let (inner, queue) = instance
            .create_device(&adapter, &rhi::DeviceDescriptor::default())
            .unwrap();
        (
            Arc::new(DescriptorDevice {
                capabilities: *inner.capabilities(),
                inner,
                layouts: std::sync::Mutex::new(Vec::new()),
                groups: std::sync::Mutex::new(Vec::new()),
            }),
            queue,
        )
    }

    #[test]
    fn native_material_evaluator_links_canonical_texture_and_brdf_contracts() {
        let source = include_str!("shaders/native_gi_material_evaluator.wesl");
        for required in [
            "fold_material_texel",
            "sampled_material_defaults",
            "principled_direct_channels_with",
            "principled_pre",
            "TEXTURE_SEMANTIC_METALLIC_ROUGHNESS",
            "TEXTURE_SEMANTIC_NORMAL_VARIANCE",
            "native_mask_value",
            "native_texture_mask_value",
            "native_region_mask_value",
            "if !texel_sample.valid",
            "if !left.valid",
            "if !right.valid || !mask.valid",
            "RESPONSE_PROGRAM_KIND_CUSTOM",
            "MASK_KIND_TEXTURE",
            "MASK_KIND_REGION",
            "return invalid_native_response();",
        ] {
            assert!(
                source.contains(required),
                "missing evaluator contract: {required}"
            );
        }
        assert!(
            source.contains("native_texture_binding_contract_is_valid"),
            "the evaluator must validate the selected texture binding path"
        );
        assert!(
            source.contains(
                "material_texture_generation_table_matches(evaluator_config.texture_slot_count)"
            ) && source.contains("material_texture_record_is_valid(row)"),
            "bindless evaluation must require an in-range dense heap"
        );
        assert!(
            source.contains("evaluator_config.texture_slot_count != 0u"),
            "non-bindless evaluation must reject direct heap state explicitly"
        );
        assert!(
            source
                .contains("evaluator_config.vt_page_table_word_count > vt_config.entry_count * 4u"),
            "VT evaluation must validate the published page-table range"
        );
        assert!(
            source.contains(
                "@if(!MATERIAL_BINDLESS) fn sample_texture_row(row: PrismMaterialTexture, uv: vec2<f32>, footprint: Footprint) -> TextureSample {\n    return sample_vt_row(row, uv, footprint);"
            ),
            "non-bindless rows must remain explicitly VT-backed"
        );
        assert!(
            source.contains(
                "@if(MATERIAL_BINDLESS) fn sample_texture_row(row: PrismMaterialTexture, uv: vec2<f32>, footprint: Footprint) -> TextureSample {"
            ) && source.contains("sample_layer_texture_grad(row, uv, footprint.scalar, footprint.gradients)")
                && !source.contains("if row.virtual_texture_id != NO_VIRTUAL_TEXTURE { return out; }"),
            "bindless rows must use the validated direct heap even when they retain VT metadata"
        );
        for required in [
            "native_execution_table_is_valid",
            "fn native_mask_contract_is_valid(plan: ExecutionPlanRow) -> bool",
            "fn native_blend_domain_is_valid(plan: ExecutionPlanRow) -> bool",
            "if !native_mask_contract_is_valid(plan)",
            "|| !native_blend_domain_is_valid(plan)",
            "MASK_KIND_NONE",
            "MASK_KIND_TEXTURE",
            "MASK_KIND_VERTEX_ATTRIBUTE",
            "MASK_KIND_UV_CHANNEL",
            "MASK_KIND_REGION",
            "MASK_KIND_DYNAMIC_CHANNEL",
            "BLEND_DOMAIN_FULL_RADIANCE",
            "BLEND_DOMAIN_DIRECT_ONLY",
            "BLEND_DOMAIN_CUSTOM_CHANNELS",
            "if plan.left_program != program_index && plan.right_program != program_index",
            "native_execution_arm_is_valid",
            "native_channels_are_supported(left_program.response_kind, plan.blended_channels)",
            "if !native_texture_row_binding_is_valid(row)",
            "row.generation == 0u || row.index == INVALID || row.sampler_index == INVALID",
            "header.sampler_offset != header.texture_offset",
            "header.sampler_count != header.texture_count",
            "sample_layer_texture_grad(row, uv, footprint.scalar, footprint.gradients)",
            "footprint.known != 1u",
            "if !sampled.valid { return out; }",
            "supported = PRISM_LOBE_EMISSION | PRISM_LOBE_NPR_FACE",
            "| PRISM_LOBE_SHEEN",
            "| PRISM_LOBE_SUBSURFACE",
        ] {
            assert!(
                source.contains(required),
                "missing evaluator hardening: {required}"
            );
        }
        for required in [
            "TEXTURE_SEMANTIC_TRANSMISSION_WEIGHT",
            "TEXTURE_SEMANTIC_TRANSMISSION_COLOR",
            "TEXTURE_SEMANTIC_TRANSMISSION_SCATTER",
            "TEXTURE_SEMANTIC_TRANSMISSION_SCATTER_ANISOTROPY",
            "TEXTURE_SEMANTIC_TRANSMISSION_DISPERSION_SCALE",
            "TEXTURE_SEMANTIC_TRANSMISSION_DISPERSION_ABBE_NUMBER",
            "TEXTURE_SEMANTIC_FUZZ_WEIGHT",
            "TEXTURE_SEMANTIC_FUZZ_ROUGHNESS",
            "TEXTURE_SEMANTIC_FUZZ_COLOR",
            "TEXTURE_SEMANTIC_SUBSURFACE_WEIGHT",
            "TEXTURE_SEMANTIC_SUBSURFACE_COLOR",
            "TEXTURE_SEMANTIC_SUBSURFACE_RADIUS",
            "TEXTURE_SEMANTIC_SUBSURFACE_RADIUS_SCALE",
            "TEXTURE_SEMANTIC_SUBSURFACE_SCATTER_ANISOTROPY",
            "TEXTURE_SEMANTIC_THIN_FILM_WEIGHT",
            "TEXTURE_SEMANTIC_THIN_FILM_THICKNESS",
            "TEXTURE_SEMANTIC_THIN_FILM_IOR",
            "TEXTURE_SEMANTIC_THICKNESS",
            "TEXTURE_SEMANTIC_BASE_WEIGHT",
            "TEXTURE_SEMANTIC_BASE_DIFFUSE_ROUGHNESS",
            "TEXTURE_SEMANTIC_SPECULAR_WEIGHT",
            "TEXTURE_SEMANTIC_SPECULAR_COLOR",
            "TEXTURE_SEMANTIC_SPECULAR_IOR",
            "TEXTURE_SEMANTIC_ANISOTROPY",
            "TEXTURE_SEMANTIC_ANISOTROPY_ROTATION",
            "TEXTURE_SEMANTIC_COAT_IOR",
            "TEXTURE_SEMANTIC_COAT_COLOR",
            "TEXTURE_SEMANTIC_COAT_ROUGHNESS_ANISOTROPY",
            "TEXTURE_SEMANTIC_COAT_DARKENING",
            "TEXTURE_SEMANTIC_EMISSION_LUMINANCE",
            "surface.transmission = sampled.transmission_weight",
            "surface.sheen = sampled.fuzz_weight",
            "surface.subsurface = sampled.subsurface_weight",
            "surface.iridescence = sampled.thin_film_weight",
            "surface.emissive = sampled.emissive * sampled.emission_luminance",
        ] {
            assert!(
                source.contains(required),
                "missing GI parameter-texture consumer: {required}"
            );
        }
    }

    #[test]
    fn native_material_evaluator_consumes_only_validated_registered_link_sources() {
        let body = "return RegisteredResponse(vec3<f32>(0.25, 0.5, 0.75), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 1.0);";
        let linked = prism_render_material::response_source::linked_registered_response_wgsl(&[
            prism_render_material::response_source::RegisteredResponseSource::new(
                17,
                vec![body.into()],
            ),
        ]);
        let source = native_registered_evaluator_shader_source(&linked, false);
        assert!(source.contains("fn prism_native_registered_p17_v0"));
        assert!(source.contains("fn prism_native_registered_evaluate"));
        assert!(source.contains("RegisteredSurfaceData"));
        assert!(source.contains("return native_registered_response("));
        assert!(source.contains("switch program_id"));
        assert!(!source.contains(
            "fn prism_native_registered_evaluate(\n    surface: NativeRegisteredSurfaceData"
        ));

        let no_source =
            prism_render_material::response_source::linked_registered_response_wgsl(&[]);
        let no_source_shader = native_registered_evaluator_shader_source(&no_source, false);
        assert!(!no_source_shader.contains("fn prism_native_registered_p17_v0"));
        assert!(no_source_shader.contains("let response"));
        assert!(no_source_shader.contains("prism_native_registered_evaluate("));
        assert!(no_source_shader.contains("invalid.direct"));
        assert!(no_source_shader.contains("return invalid"));
        assert!(no_source_shader.contains("fn prism_native_optical_evaluate("));
        assert!(no_source_shader.contains("invalid.valid = false;"));
    }

    #[test]
    fn native_material_evaluator_links_static_optical_response_and_never_reads_rows() {
        let optical_body =
            "return RegisteredOpticalResponse(vec3<f32>(0.5), vec3<f32>(0.25), 1.0, true, RegisteredResponse(), false);";
        let linked =
            prism_render_material::response_source::linked_registered_response_wgsl_with_optical(
                &[],
                &[
                    prism_render_material::response_source::OpticalResponseSource::new(
                        7,
                        optical_body.into(),
                        None,
                    ),
                ],
            );
        let source = native_registered_evaluator_shader_source(&linked, false);
        assert!(source.contains("fn prism_native_optical_p7"));
        assert!(source.contains("case 7u: { return prism_native_optical_p7"));
        assert!(source.contains("response.direct *= optical.reflectance"));
        assert!(source.contains("response.transmission *= optical.transmittance"));
        assert!(source.contains("response.alpha *= optical.coverage"));
        assert!(source.contains("if plan.optical_program_index != INVALID"));
        assert!(source.contains("!optical.valid"));
        assert!(!source.contains("optical_nodes"));
        assert!(!source.contains("optical_programs"));
    }

    #[test]
    fn native_material_evaluator_cpu_vt_row_admission_requires_complete_metadata() {
        const NO_VIRTUAL_TEXTURE: u32 = u32::MAX;
        const PORTABLE_TEXTURE_ATLAS: u32 = u32::MAX - 1;

        fn admitted(row: prism_render_material::GpuMaterialTexture, page_size: u32) -> bool {
            row.generation != 0
                && row.index != u32::MAX
                && row.sampler_index != u32::MAX
                && row.virtual_texture_id != NO_VIRTUAL_TEXTURE
                && row.virtual_texture_width != 0
                && row.virtual_texture_height != 0
                && row.virtual_texture_page_size == page_size
                && (row.virtual_texture_id != PORTABLE_TEXTURE_ATLAS
                    || (row.virtual_texture_width <= page_size
                        && row.virtual_texture_height <= page_size))
        }

        let row =
            prism_render_material::GpuMaterialTexture::with_portable_atlas(3, 7, 0, 4, 64, 32, 128);
        assert!(admitted(row, 128));
        assert!(!admitted(
            prism_render_material::GpuMaterialTexture::non_virtual(3, 7, 0, 4),
            128
        ));

        let mut stale = row;
        stale.generation = 0;
        assert!(!admitted(stale, 128));
        stale = row;
        stale.virtual_texture_width = 0;
        assert!(!admitted(stale, 128));
        stale = row;
        stale.virtual_texture_page_size = 64;
        assert!(!admitted(stale, 128));
        stale = row;
        stale.virtual_texture_width = 129;
        assert!(!admitted(stale, 128));

        let virtual_row = prism_render_material::GpuMaterialTexture::with_virtual_texture(
            3, 7, 0, 4, 17, 4096, 2048, 128,
        );
        assert!(admitted(virtual_row, 128));
    }

    #[test]
    fn hardware_native_registered_response_link_compiles_in_production_evaluator() {
        let (device, _) = match WgpuInstance::new().request_default_hardware_device() {
            Ok(pair) => pair,
            Err(HardwareDeviceError::NoAdapter) => {
                assert!(
                    !require_hardware_gpu(),
                    "PRISM_REQUIRE_GPU=1 but no physical adapter was found"
                );
                eprintln!("SKIPPED registered evaluator link compile: no adapter");
                return;
            }
            Err(HardwareDeviceError::NonHardware(evidence)) => {
                assert!(
                    !require_hardware_gpu(),
                    "PRISM_REQUIRE_GPU=1 requires physical GPU: {evidence}"
                );
                eprintln!("SKIPPED registered evaluator link compile: {evidence}");
                return;
            }
            Err(HardwareDeviceError::Device(error)) => {
                panic!("hardware GPU device creation failed: {error}")
            }
        };
        let device = Arc::new(device);
        let link = prism_render_material::response_source::linked_registered_response_wgsl(&[
            prism_render_material::response_source::RegisteredResponseSource::new(
                23,
                vec![
                    "return RegisteredResponse(vec3<f32>(0.25, 0.5, 0.75), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 1.0);".into(),
                ],
            ),
        ]);
        let trace_device: Arc<dyn RenderDevice + Send + Sync> = device.clone();
        let mut pass = LightingTraceGpu::new(trace_device);
        pass.ensure_evaluator_pipeline(&link);
        assert_eq!(pass.evaluator_link_source.as_ref(), link);
        assert!(pass
            .evaluator_link_source
            .contains("prism_native_registered_p23_v0"));
    }

    #[test]
    fn native_material_evaluator_admits_a_published_bindless_heap_without_the_legacy_gate() {
        let device: Arc<dyn RenderDevice + Send + Sync> = Arc::new(
            prism_render_driver_null::NullDevice::new_with_capabilities(rhi::DeviceCapabilities {
                backend: rhi::Backend::Noop,
                features: rhi::Features::BINDLESS,
                limits: rhi::Limits {
                    max_bindings_per_bind_group: MATERIAL_TEXTURE_HEAP_CAPACITY,
                    ..rhi::Limits::baseline()
                },
            }),
        );
        let queue = prism_render_driver_null::NullQueue::new();
        let images = crate::RenderAssets::<crate::GpuImage>::new();
        let heap = crate::TextureSlotHeap::new(MATERIAL_TEXTURE_HEAP_CAPACITY);
        let owner =
            NativeMaterialTextureBindingOwner::build(device.clone(), &queue, &images, &heap)
                .expect("the test device publishes the complete dense heap");
        let slot_count = owner.slot_count();
        let lobe_sample_budget = device.create_buffer(&BufferDescriptor::new(
            32,
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        ));
        let evaluator = NativeGiMaterialEvaluatorInput {
            frame_owner: None,
            incident_lighting: NativeGiIncidentLighting::UnitNormalProbe,
            config: NativeGiMaterialEvaluatorConfig {
                abi_version: NATIVE_GI_MATERIAL_EVALUATOR_ABI_VERSION,
                material_epoch_low: 1,
                material_epoch_high: 0,
                execution_table_version: 1,
                vt_generation_low: 0,
                vt_generation_high: 0,
                material_header_count: 1,
                parameter_word_count: 1,
                texture_row_count: 1,
                execution_plan_count: 1,
                execution_program_count: 1,
                texture_slot_count: 0,
                vt_page_table_word_count: 0,
                lighting_mode: 2,
                _padding: [0; 2],
            },
            material_headers: TraceGraphBuffer {
                id: rhi::BufferId::from_parts(0, 0),
                size_bytes: core::mem::size_of::<prism_render_material::GpuMaterialHeader>() as u64,
            },
            material_parameters: TraceGraphBuffer {
                id: rhi::BufferId::from_parts(0, 0),
                size_bytes: 4,
            },
            material_texture_rows: TraceGraphBuffer {
                id: rhi::BufferId::from_parts(0, 0),
                size_bytes: core::mem::size_of::<prism_render_material::GpuMaterialTexture>()
                    as u64,
            },
            execution_plans: TraceGraphBuffer {
                id: rhi::BufferId::from_parts(0, 0),
                size_bytes: (EXECUTION_PLAN_ROW_WORDS * 4) as u64,
            },
            execution_programs: TraceGraphBuffer {
                id: rhi::BufferId::from_parts(0, 0),
                size_bytes: (EXECUTION_PROGRAM_ROW_WORDS * 4) as u64,
            },
            execution_plan_rows: Arc::new(vec![[0; EXECUTION_PLAN_ROW_WORDS]]),
            execution_program_rows: Arc::new(vec![[0; EXECUTION_PROGRAM_ROW_WORDS]]),
            registered_response_wgsl: Arc::<str>::from(""),
            vt: None,
            direct_textures: None,
            lobe_sample_budget: Some(TraceGraphBuffer {
                id: lobe_sample_budget,
                size_bytes: 32,
            }),
            camera_view: None,
        frame_shadow: None,
        shadow_atlas: None,
        shadow_sampler: None,
        }
        .with_direct_textures(Some(owner));
        assert_eq!(evaluator.config.texture_slot_count, slot_count);
        assert_eq!(evaluator.clone().validate(true), Ok(()));

        let mut stale = evaluator.clone();
        stale.config.texture_slot_count = 0;
        assert_eq!(
            stale.validate(true),
            Err(TraceGpuError::InvalidMaterialTextureHeap)
        );
        device.destroy_buffer(lobe_sample_budget);

        let mut non_bindless = evaluator;
        non_bindless.config.texture_slot_count = 0;
        non_bindless.direct_textures = None;
        assert_eq!(non_bindless.validate(false), Ok(()));
    }

    #[test]
    fn native_material_evaluator_cpu_texture_row_proof_rejects_stale_resources() {
        let table = [0, 1, 1, 7, 7, 7];
        let row = prism_render_material::GpuMaterialTexture::non_virtual(3, 7, 0, 4);
        assert!(native_gi_texture_row_is_valid(
            row.index,
            row.generation,
            row.sampler_index,
            table.len() as u32,
            &table,
        ));

        let cases = [
            (
                u32::MAX,
                row.generation,
                row.sampler_index,
                table.len() as u32,
                &table[..],
            ),
            (
                row.index,
                row.generation + 1,
                row.sampler_index,
                table.len() as u32,
                &table[..],
            ),
            (
                row.index,
                row.generation,
                u32::MAX,
                table.len() as u32,
                &table[..],
            ),
            (row.index, row.generation, 2, table.len() as u32, &table[..]),
            (row.index, row.generation, row.sampler_index, 5, &table[..]),
            (
                row.index,
                row.generation,
                row.sampler_index,
                table.len() as u32,
                &table[..5],
            ),
        ];
        for (index, generation, sampler_index, slot_count, generations) in cases {
            assert!(!native_gi_texture_row_is_valid(
                index,
                generation,
                sampler_index,
                slot_count,
                generations,
            ));
        }
    }

    #[test]
    fn native_material_evaluator_rejects_misaligned_texture_row_bindings() {
        let row_bytes = core::mem::size_of::<prism_render_material::GpuMaterialTexture>() as u64;
        let evaluator = || NativeGiMaterialEvaluatorInput {
            frame_owner: None,
            incident_lighting: NativeGiIncidentLighting::UnitNormalProbe,
            config: NativeGiMaterialEvaluatorConfig {
                lighting_mode: 2,
                abi_version: NATIVE_GI_MATERIAL_EVALUATOR_ABI_VERSION,
                material_epoch_low: 1,
                execution_table_version: 1,
                material_header_count: 1,
                parameter_word_count: 1,
                texture_row_count: 2,
                execution_plan_count: 1,
                execution_program_count: 1,
                ..NativeGiMaterialEvaluatorConfig::empty()
            },
            material_headers: TraceGraphBuffer {
                id: rhi::BufferId::from_parts(0, 0),
                size_bytes: core::mem::size_of::<prism_render_material::GpuMaterialHeader>() as u64,
            },
            material_parameters: TraceGraphBuffer {
                id: rhi::BufferId::from_parts(0, 0),
                size_bytes: 4,
            },
            material_texture_rows: TraceGraphBuffer {
                id: rhi::BufferId::from_parts(0, 0),
                size_bytes: row_bytes * 2,
            },
            execution_plans: TraceGraphBuffer {
                id: rhi::BufferId::from_parts(0, 0),
                size_bytes: (EXECUTION_PLAN_ROW_WORDS * 4) as u64,
            },
            execution_programs: TraceGraphBuffer {
                id: rhi::BufferId::from_parts(0, 0),
                size_bytes: (EXECUTION_PROGRAM_ROW_WORDS * 4) as u64,
            },
            execution_plan_rows: Arc::new(vec![[0; EXECUTION_PLAN_ROW_WORDS]]),
            execution_program_rows: Arc::new(vec![[0; EXECUTION_PROGRAM_ROW_WORDS]]),
            registered_response_wgsl: Arc::<str>::from(""),
            vt: None,
            direct_textures: None,
            lobe_sample_budget: Some(TraceGraphBuffer {
                id: rhi::BufferId::from_parts(0, 0),
                size_bytes: 32,
            }),
            camera_view: None,
        frame_shadow: None,
        shadow_atlas: None,
        shadow_sampler: None,
        };

        let mut too_short = evaluator();
        too_short.material_texture_rows.size_bytes = row_bytes * 2 - 1;
        assert_eq!(
            too_short.validate(false),
            Err(TraceGpuError::InvalidMaterialTextureRows)
        );

        let mut misaligned = evaluator();
        misaligned.material_texture_rows.size_bytes = row_bytes * 2 + 1;
        assert_eq!(
            misaligned.validate(false),
            Err(TraceGpuError::InvalidMaterialTextureRows)
        );
    }

    #[test]
    fn native_material_evaluator_cpu_oracle_folds_all_supported_texture_semantics() {
        use prism_render_shading::{
            fold_material_texel, sampled_material_defaults, MaterialModulationParams,
            SEMANTIC_BASE_COLOR, SEMANTIC_CLEAR_COAT, SEMANTIC_CLEAR_COAT_NORMAL,
            SEMANTIC_CLEAR_COAT_ROUGHNESS, SEMANTIC_EMISSIVE, SEMANTIC_METALLIC_ROUGHNESS,
            SEMANTIC_NORMAL, SEMANTIC_OCCLUSION,
        };

        let parameters = MaterialModulationParams {
            base_color: [0.8, 0.7, 0.6, 0.9],
            emissive: [2.0, 1.0, 0.5],
            metallic: 0.8,
            perceptual_roughness: 0.9,
            ambient_occlusion: 0.7,
            normal_scale: 0.5,
            clearcoat: 0.6,
            clearcoat_roughness: 0.8,
            ..MaterialModulationParams::default()
        };
        let mut sampled = sampled_material_defaults(&parameters);
        sampled = fold_material_texel(
            SEMANTIC_BASE_COLOR,
            [0.5, 0.25, 0.75, 0.5],
            parameters.normal_scale,
            sampled,
        );
        sampled = fold_material_texel(
            SEMANTIC_EMISSIVE,
            [0.5, 0.25, 0.75, 1.0],
            parameters.normal_scale,
            sampled,
        );
        sampled = fold_material_texel(
            SEMANTIC_METALLIC_ROUGHNESS,
            [0.0, 0.25, 0.5, 1.0],
            parameters.normal_scale,
            sampled,
        );
        sampled = fold_material_texel(
            SEMANTIC_OCCLUSION,
            [0.5, 1.0, 1.0, 1.0],
            parameters.normal_scale,
            sampled,
        );
        sampled = fold_material_texel(
            SEMANTIC_NORMAL,
            [0.75, 0.5, 0.75, 1.0],
            parameters.normal_scale,
            sampled,
        );
        sampled = fold_material_texel(
            SEMANTIC_CLEAR_COAT,
            [0.5, 1.0, 1.0, 1.0],
            parameters.normal_scale,
            sampled,
        );
        sampled = fold_material_texel(
            SEMANTIC_CLEAR_COAT_ROUGHNESS,
            [1.0, 0.25, 1.0, 1.0],
            parameters.normal_scale,
            sampled,
        );
        sampled = fold_material_texel(
            SEMANTIC_CLEAR_COAT_NORMAL,
            [0.5, 0.75, 0.75, 1.0],
            parameters.normal_scale,
            sampled,
        );

        let base_r = prism_render_shading::srgb_channel_to_linear(0.5);
        let base_g = prism_render_shading::srgb_channel_to_linear(0.25);
        let base_b = prism_render_shading::srgb_channel_to_linear(0.75);
        assert!((sampled.base_color[0] - 0.8 * base_r).abs() < 1.0e-6);
        assert!((sampled.base_color[1] - 0.7 * base_g).abs() < 1.0e-6);
        assert!((sampled.base_color[2] - 0.6 * base_b).abs() < 1.0e-6);
        assert!((sampled.base_alpha - 0.45).abs() < 1.0e-6);
        assert!((sampled.metallic - 0.4).abs() < 1.0e-6);
        assert!((sampled.perceptual_roughness - 0.225).abs() < 1.0e-6);
        assert!((sampled.occlusion - 0.35).abs() < 1.0e-6);
        assert!(sampled.has_normal_map && sampled.has_clearcoat_normal);
        assert!((sampled.clearcoat - 0.3).abs() < 1.0e-6);
        assert!((sampled.clearcoat_roughness - 0.2).abs() < 1.0e-6);
    }

    #[test]
    fn native_material_evaluator_cpu_oracle_folds_openpbr_parameter_texture_semantics() {
        use prism_render_shading::{
            fold_material_texel, sampled_material_defaults, MaterialModulationParams,
        };

        // These appended values are the frozen material texture ABI.  The shading crate
        // intentionally does not re-export them from its root, so keep this test local.
        const SEMANTIC_TRANSMISSION_WEIGHT: u32 = 12;
        const SEMANTIC_TRANSMISSION_COLOR: u32 = 13;
        const SEMANTIC_TRANSMISSION_SCATTER: u32 = 14;
        const SEMANTIC_TRANSMISSION_SCATTER_ANISOTROPY: u32 = 15;
        const SEMANTIC_TRANSMISSION_DISPERSION_SCALE: u32 = 16;
        const SEMANTIC_TRANSMISSION_DISPERSION_ABBE_NUMBER: u32 = 17;
        const SEMANTIC_FUZZ_WEIGHT: u32 = 18;
        const SEMANTIC_FUZZ_ROUGHNESS: u32 = 19;
        const SEMANTIC_FUZZ_COLOR: u32 = 20;
        const SEMANTIC_SUBSURFACE_WEIGHT: u32 = 21;
        const SEMANTIC_SUBSURFACE_COLOR: u32 = 22;
        const SEMANTIC_SUBSURFACE_RADIUS: u32 = 23;
        const SEMANTIC_SUBSURFACE_RADIUS_SCALE: u32 = 24;
        const SEMANTIC_SUBSURFACE_SCATTER_ANISOTROPY: u32 = 25;
        const SEMANTIC_THIN_FILM_WEIGHT: u32 = 26;
        const SEMANTIC_THIN_FILM_THICKNESS: u32 = 27;
        const SEMANTIC_THIN_FILM_IOR: u32 = 28;
        const SEMANTIC_THICKNESS: u32 = 29;
        const SEMANTIC_BASE_WEIGHT: u32 = 30;
        const SEMANTIC_BASE_DIFFUSE_ROUGHNESS: u32 = 31;
        const SEMANTIC_SPECULAR_WEIGHT: u32 = 32;
        const SEMANTIC_SPECULAR_COLOR: u32 = 33;
        const SEMANTIC_SPECULAR_IOR: u32 = 34;
        const SEMANTIC_ANISOTROPY: u32 = 35;
        const SEMANTIC_ANISOTROPY_ROTATION: u32 = 36;
        const SEMANTIC_COAT_IOR: u32 = 37;
        const SEMANTIC_COAT_COLOR: u32 = 38;
        const SEMANTIC_COAT_ROUGHNESS_ANISOTROPY: u32 = 39;
        const SEMANTIC_COAT_DARKENING: u32 = 40;
        const SEMANTIC_EMISSION_LUMINANCE: u32 = 41;

        let parameters = MaterialModulationParams {
            emission_luminance: 2.0,
            base_weight: 0.8,
            base_diffuse_roughness: 0.7,
            specular_weight: 0.9,
            specular_color: [0.8, 0.7, 0.6],
            specular_ior: 1.5,
            coat_ior: 1.6,
            coat_color: [0.9, 0.8, 0.7],
            coat_roughness_anisotropy: 0.7,
            coat_darkening: 0.8,
            anisotropy: 0.6,
            anisotropy_rotation: 0.4,
            fuzz_weight: 0.9,
            fuzz_roughness: 0.8,
            fuzz_color: [0.7, 0.6, 0.5],
            subsurface_weight: 0.7,
            subsurface_color: [0.8, 0.6, 0.4],
            subsurface_radius: 0.9,
            subsurface_radius_scale: [0.9, 0.8, 0.7],
            subsurface_scatter_anisotropy: 0.3,
            transmission_weight: 0.8,
            thickness: 0.6,
            index_of_refraction: 1.5,
            transmission_dispersion_scale: 0.4,
            transmission_color: [0.8, 0.7, 0.6],
            transmission_scatter: [0.6, 0.5, 0.4],
            transmission_scatter_anisotropy: 0.2,
            transmission_dispersion_abbe_number: 20.0,
            thin_film_weight: 0.5,
            thin_film_thickness: 0.3,
            thin_film_ior: 1.4,
            ..MaterialModulationParams::default()
        };
        let mut sampled = sampled_material_defaults(&parameters);
        let normal_scale = parameters.normal_scale;
        for (semantic, texel) in [
            (SEMANTIC_TRANSMISSION_WEIGHT, [0.5, 1.0, 1.0, 1.0]),
            (SEMANTIC_TRANSMISSION_COLOR, [0.5, 0.75, 1.0, 1.0]),
            (SEMANTIC_TRANSMISSION_SCATTER, [0.75, 0.5, 0.25, 1.0]),
            (
                SEMANTIC_TRANSMISSION_SCATTER_ANISOTROPY,
                [0.75, 1.0, 1.0, 1.0],
            ),
            (SEMANTIC_TRANSMISSION_DISPERSION_SCALE, [0.5, 1.0, 1.0, 1.0]),
            (
                SEMANTIC_TRANSMISSION_DISPERSION_ABBE_NUMBER,
                [0.5, 1.0, 1.0, 1.0],
            ),
            (SEMANTIC_FUZZ_WEIGHT, [0.5, 1.0, 1.0, 1.0]),
            (SEMANTIC_FUZZ_ROUGHNESS, [0.5, 1.0, 1.0, 1.0]),
            (SEMANTIC_FUZZ_COLOR, [0.5, 0.75, 1.0, 1.0]),
            (SEMANTIC_SUBSURFACE_WEIGHT, [0.5, 1.0, 1.0, 1.0]),
            (SEMANTIC_SUBSURFACE_COLOR, [0.5, 0.75, 1.0, 1.0]),
            (SEMANTIC_SUBSURFACE_RADIUS, [0.5, 1.0, 1.0, 1.0]),
            (SEMANTIC_SUBSURFACE_RADIUS_SCALE, [0.5, 0.75, 1.0, 1.0]),
            (
                SEMANTIC_SUBSURFACE_SCATTER_ANISOTROPY,
                [0.75, 1.0, 1.0, 1.0],
            ),
            (SEMANTIC_THIN_FILM_WEIGHT, [0.5, 1.0, 1.0, 1.0]),
            (SEMANTIC_THIN_FILM_THICKNESS, [0.5, 1.0, 1.0, 1.0]),
            (SEMANTIC_THIN_FILM_IOR, [0.5, 1.0, 1.0, 1.0]),
            (SEMANTIC_THICKNESS, [0.5, 1.0, 1.0, 1.0]),
            (SEMANTIC_BASE_WEIGHT, [0.5, 1.0, 1.0, 1.0]),
            (SEMANTIC_BASE_DIFFUSE_ROUGHNESS, [0.5, 1.0, 1.0, 1.0]),
            (SEMANTIC_SPECULAR_WEIGHT, [0.5, 1.0, 1.0, 1.0]),
            (SEMANTIC_SPECULAR_COLOR, [0.5, 0.75, 1.0, 1.0]),
            (SEMANTIC_SPECULAR_IOR, [0.5, 1.0, 1.0, 1.0]),
            (SEMANTIC_ANISOTROPY, [0.5, 1.0, 1.0, 1.0]),
            (SEMANTIC_ANISOTROPY_ROTATION, [0.5, 1.0, 1.0, 1.0]),
            (SEMANTIC_COAT_IOR, [0.5, 1.0, 1.0, 1.0]),
            (SEMANTIC_COAT_COLOR, [0.5, 0.75, 1.0, 1.0]),
            (SEMANTIC_COAT_ROUGHNESS_ANISOTROPY, [0.5, 1.0, 1.0, 1.0]),
            (SEMANTIC_COAT_DARKENING, [0.5, 1.0, 1.0, 1.0]),
            (SEMANTIC_EMISSION_LUMINANCE, [0.5, 1.0, 1.0, 1.0]),
        ] {
            sampled = fold_material_texel(semantic, texel, normal_scale, sampled);
        }

        let srgb = |value: f32| prism_render_shading::srgb_channel_to_linear(value);
        assert!((sampled.transmission_weight - 0.4).abs() < 1.0e-6);
        assert!((sampled.transmission_color[0] - 0.8 * srgb(0.5)).abs() < 1.0e-6);
        assert!((sampled.transmission_scatter[1] - 0.5 * 0.5).abs() < 1.0e-6);
        assert!((sampled.transmission_scatter_anisotropy - 0.1).abs() < 1.0e-6);
        assert!((sampled.fuzz_weight - 0.45).abs() < 1.0e-6);
        assert!((sampled.subsurface_weight - 0.35).abs() < 1.0e-6);
        assert!((sampled.thin_film_weight - 0.25).abs() < 1.0e-6);
        assert!((sampled.base_weight - 0.4).abs() < 1.0e-6);
        assert!((sampled.specular_weight - 0.45).abs() < 1.0e-6);
        assert!((sampled.specular_ior - 0.75).abs() < 1.0e-6);
        assert!((sampled.anisotropy - 0.3).abs() < 1.0e-6);
        assert!((sampled.coat_ior - 0.8).abs() < 1.0e-6);
        assert!((sampled.coat_darkening - 0.4).abs() < 1.0e-6);
        assert!((sampled.emission_luminance - 1.0).abs() < 1.0e-6);
    }

    fn assert_layout_bindings(
        layout: &rhi::BindGroupLayoutDescriptor,
        shader: &str,
        expected: &[(rhi::BindingType, &str)],
    ) {
        assert!(layout.has_unique_bindings());
        assert_eq!(layout.entries.len(), expected.len());
        let declarations: Vec<_> = shader
            .lines()
            .filter(|line| line.starts_with("@group(0) @binding("))
            .collect();
        assert_eq!(declarations.len(), expected.len());
        for (binding, &(ty, declaration)) in expected.iter().enumerate() {
            assert_eq!(
                layout.entries[binding],
                rhi::BindGroupLayoutEntry {
                    binding: binding as u32,
                    visibility: rhi::ShaderStages::COMPUTE,
                    ty,
                    count: None,
                },
                "layout binding {binding}: {declaration}"
            );
            assert_eq!(
                declarations[binding],
                format!("@group(0) @binding({binding}) {declaration}")
            );
        }
    }

    #[test]
    fn trace_layout_descriptor_matches_attributes_rays_and_writable_hits() {
        use rhi::BufferBindingType::Storage;
        let (device, _) = descriptor_device();
        let _trace = LightingTraceGpu::new(device.clone());
        let layouts = device.layouts.lock().unwrap();
        assert_eq!(layouts.len(), 7);
        assert_eq!(
            layouts[0].label.as_deref(),
            Some("lighting-trace-gpu-layout")
        );
        assert_layout_bindings(
            &layouts[0],
            TRACE_WGSL,
            &[
                (
                    rhi::BindingType::Buffer {
                        ty: Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    "var<storage, read> nodes: array<u32>;",
                ),
                (
                    rhi::BindingType::Buffer {
                        ty: Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    "var<storage, read> triangles: array<u32>;",
                ),
                (
                    rhi::BindingType::Buffer {
                        ty: Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    "var<storage, read> attributes: array<u32>;",
                ),
                (
                    rhi::BindingType::Buffer {
                        ty: Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    "var<storage, read> rays: array<u32>;",
                ),
                (
                    rhi::BindingType::Buffer {
                        ty: Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    "var<storage, read_write> hits: array<u32>;",
                ),
            ],
        );
    }

    #[test]
    fn candidate_layout_descriptor_matches_uniform_params_and_writable_candidates() {
        use rhi::BufferBindingType::{Storage, Uniform};
        let (device, _) = descriptor_device();
        let _trace = LightingTraceGpu::new(device.clone());
        let layouts = device.layouts.lock().unwrap();
        assert_eq!(layouts.len(), 7);
        assert_eq!(
            layouts[1].label.as_deref(),
            Some("lighting-gi-candidate-build-layout")
        );
        assert_layout_bindings(
            &layouts[1],
            CANDIDATE_WGSL,
            &[
                (
                    rhi::BindingType::Buffer {
                        ty: Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    "var<storage, read> rays: array<u32>;",
                ),
                (
                    rhi::BindingType::Buffer {
                        ty: Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    "var<storage, read> hits: array<u32>;",
                ),
                (
                    rhi::BindingType::Buffer {
                        ty: Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    "var<storage, read> triangles: array<u32>;",
                ),
                (
                    rhi::BindingType::Buffer {
                        ty: Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    "var<storage, read> attributes: array<u32>;",
                ),
                (
                    rhi::BindingType::Buffer {
                        ty: Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    "var<storage, read> outgoing: array<vec4<f32>>;",
                ),
                (
                    rhi::BindingType::Buffer {
                        ty: Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    "var<storage, read> surfaces: array<Surface>;",
                ),
                (
                    rhi::BindingType::Buffer {
                        ty: Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: Some(32),
                    },
                    "var<uniform> params: Params;",
                ),
                (
                    rhi::BindingType::Buffer {
                        ty: Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    "var<storage, read_write> candidates: array<Candidate>;",
                ),
            ],
        );
    }

    #[test]
    fn material_candidate_layout_consumes_evaluator_output_without_trace_radiance() {
        use rhi::BufferBindingType::{Storage, Uniform};
        let (device, _) = descriptor_device();
        let _trace = LightingTraceGpu::new(device.clone());
        let layouts = device.layouts.lock().unwrap();
        let layout = layouts
            .iter()
            .find(|layout| {
                layout.label.as_deref() == Some("lighting-gi-material-candidate-build-layout")
            })
            .expect("evaluator-aware candidate layout was recorded");
        let shader = material_candidate_shader_source();
        assert_layout_bindings(
            layout,
            &shader,
            &[
                (
                    rhi::BindingType::Buffer {
                        ty: Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    "var<storage, read> rays: array<u32>;",
                ),
                (
                    rhi::BindingType::Buffer {
                        ty: Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    "var<storage, read> hits: array<u32>;",
                ),
                (
                    rhi::BindingType::Buffer {
                        ty: Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    "var<storage, read> triangles: array<u32>;",
                ),
                (
                    rhi::BindingType::Buffer {
                        ty: Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    "var<storage, read> attributes: array<u32>;",
                ),
                (
                    rhi::BindingType::Buffer {
                        ty: Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    "var<storage, read> surfaces: array<Surface>;",
                ),
                (
                    rhi::BindingType::Buffer {
                        ty: Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: Some(32),
                    },
                    "var<uniform> params: Params;",
                ),
                (
                    rhi::BindingType::Buffer {
                        ty: Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    "var<storage, read_write> candidates: array<Candidate>;",
                ),
                (
                    rhi::BindingType::Buffer {
                        ty: Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    "var<storage, read> evaluations: array<vec4<f32>>;",
                ),
            ],
        );
        assert!(shader.contains("let evaluation_base=ri*5u;"));
        assert!(!shader.contains("let evaluation_base=ri*4u;"));
        assert!(shader.contains("let evaluation_head=evaluations[evaluation_base];"));
        assert!(shader.contains("let le=evaluation_head.xyz;"));
        assert!(!shader.contains("outgoing"));
    }

    #[test]
    fn evaluator_vt_page_table_binding_uses_the_full_storage_allocation() {
        let (device, _) = descriptor_device();
        let trace = LightingTraceGpu::new(device.clone());
        let buffers: [rhi::BufferId; 7] = std::array::from_fn(|_| {
            device.create_buffer(&BufferDescriptor::new(64, BufferUsages::STORAGE))
        });
        let group = trace.create_evaluator_material_bind_group(
            [buffers[0], buffers[1], buffers[2], buffers[5], buffers[6]],
            [32, 32, 32, 0, 32],
            trace.evaluator_dummy_vt_atlas_view,
            trace.evaluator_dummy_vt_sampler,
            trace.evaluator_dummy_shadow_atlas_view,
            trace.evaluator_dummy_shadow_sampler,
            None,
        );
        let groups = device.groups.lock().unwrap();
        let descriptor = groups
            .iter()
            .find(|group| {
                group.label.as_deref() == Some("native-gi-material-evaluator-material-bind-group")
            })
            .expect("evaluator material bind group was recorded");
        let resource_for = |binding| {
            descriptor
                .entries
                .iter()
                .find(|entry| entry.binding == binding)
                .map(|entry| entry.resource.clone())
                .expect("binding must be present")
        };
        assert_eq!(
            resource_for(5),
            rhi::BindingResource::Buffer {
                buffer: buffers[5],
                offset: 0,
                size: None,
            }
        );
        assert_eq!(
            resource_for(6),
            rhi::BindingResource::Buffer {
                buffer: buffers[6],
                offset: 0,
                size: Some(32),
            }
        );
        assert_eq!(
            resource_for(7),
            rhi::BindingResource::TextureView(trace.evaluator_dummy_vt_atlas_view)
        );
        assert_eq!(
            resource_for(8),
            rhi::BindingResource::Sampler(trace.evaluator_dummy_vt_sampler)
        );
        // The shadow pair is unconditional: a frame with no plan binds the
        // neutral depth array and its comparison sampler, so the group matches
        // the layout the pipeline was built against.
        assert_eq!(
            resource_for(10),
            rhi::BindingResource::TextureView(trace.evaluator_dummy_shadow_atlas_view)
        );
        assert_eq!(
            resource_for(11),
            rhi::BindingResource::Sampler(trace.evaluator_dummy_shadow_sampler)
        );
        drop(groups);
        drop(trace);
        device.destroy_bind_group(group);
        for buffer in buffers {
            device.destroy_buffer(buffer);
        }
        assert_eq!(device.inner.live_resource_count(), 0);
    }

    #[test]
    fn hardware_material_evaluator_vt_sample_matches_cpu_oracle() {
        run_material_footprint_texture_probe(Some([[0.0; 3]; 2]), Some([0.8, 0.0, 0.0]));
    }

    #[test]
    fn hardware_material_evaluator_known_ray_footprint_selects_real_coarse_mip() {
        // The triangle's UV map sends these world axes to exactly 1/16 UV
        // per sample axis. At 64 texels that is mip2, rather than red mip0.
        run_material_footprint_texture_probe(
            Some([[0.125, 0.0, 0.0], [0.0625, 0.125, 0.0]]),
            Some([0.0, 0.0, 0.8]),
        );
    }

    #[test]
    fn hardware_material_evaluator_unknown_ray_footprint_rejects_textured_hit() {
        run_material_footprint_texture_probe(None, None);
    }

    fn run_material_footprint_texture_probe(
        derivatives: Option<[[f32; 3]; 2]>,
        expected: Option<[f32; 3]>,
    ) {
        run_material_footprint_texture_probe_extended(derivatives, expected, None);
    }

    fn run_material_footprint_texture_probe_extended(
        derivatives: Option<[[f32; 3]; 2]>,
        expected: Option<[f32; 3]>,
        automatic_extent: Option<[u32; 2]>,
    ) {
        let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
            Ok(pair) => pair,
            Err(HardwareDeviceError::NoAdapter) => {
                assert!(
                    !require_hardware_gpu(),
                    "PRISM_REQUIRE_GPU=1 but no physical adapter was found"
                );
                eprintln!("SKIPPED evaluator GPU parity: no adapter");
                return;
            }
            Err(HardwareDeviceError::NonHardware(evidence)) => {
                assert!(
                    !require_hardware_gpu(),
                    "PRISM_REQUIRE_GPU=1 requires physical GPU: {evidence}"
                );
                eprintln!("SKIPPED evaluator GPU parity: {evidence}");
                return;
            }
            Err(HardwareDeviceError::Device(error)) => {
                panic!("hardware GPU device creation failed: {error}")
            }
        };
        let device = Arc::new(device);
        let trace_device: Arc<dyn RenderDevice + Send + Sync> = device.clone();
        let bindless = device
            .capabilities()
            .features
            .contains(rhi::Features::BINDLESS);
        let mut direct_images = crate::RenderAssets::<crate::GpuImage>::new();
        let mut direct_heap = crate::TextureSlotHeap::new(MATERIAL_TEXTURE_HEAP_CAPACITY);
        let direct_texture_owner = if device
            .capabilities()
            .features
            .contains(rhi::Features::BINDLESS)
        {
            let image_id = prism_asset::AssetId::<prism_image::Image>::new(
                prism_asset::AssetIndex::from_parts(991, 1),
            );
            let levels = (0..7)
                .map(|mip| {
                    let size = 64 >> mip;
                    prism_image::ImageMipLevel::new(
                        size,
                        size,
                        if mip == 0 {
                            [255, 0, 0, 255]
                        } else {
                            [0, 0, 255, 255]
                        }
                        .repeat((size * size) as usize),
                    )
                    .unwrap()
                })
                .collect();
            let chain = prism_image::ImageMipChain::from_levels(
                levels,
                prism_image::TextureSemantic::ColorSrgb,
                prism_image::AlphaCoveragePolicy::Preserve,
                prism_image::MipGenerationSettings::default(),
            )
            .unwrap();
            let source = prism_image::Image::from_mip_chain(
                &chain,
                rhi::TextureFormat::Rgba8Unorm,
                rhi::SamplerDescriptor::default(),
            )
            .unwrap();
            direct_images.insert(
                image_id,
                crate::GpuImage::prepare(&source, image_id, &*device, &queue, None)
                    .expect("direct evaluator fixture image prepares"),
            );
            let direct_slot = direct_heap
                .acquire(image_id)
                .expect("direct evaluator fixture slot is available");
            Some(
                NativeMaterialTextureBindingOwner::build(
                    trace_device.clone(),
                    &queue,
                    &direct_images,
                    &direct_heap,
                )
                .expect("a bindless evaluator needs a device-sized authored-image heap"),
            )
        } else {
            None
        };

        let mut geometry = vec![Triangle::new(
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [0.0, 1.0, -1.0],
            19,
        )];
        if automatic_extent.is_some() {
            geometry.push(Triangle::new(
                [-1.0, -1.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, -1.0, 0.0],
                20,
            ));
        }
        let bvh = Bvh::build(&geometry);
        let packed = GpuBvhBuffers::from_bvh(&bvh)
            .with_hit_attributes(
                bvh.primitives()
                    .iter()
                    .map(|triangle| {
                        RayHitAttributeRecord::new(
                            prism_render_architecture::ray_scene::RayHitIdentity::new(
                                1,
                                triangle.primitive,
                                7,
                            )
                            .with_material_proof(
                                0,
                                11,
                                23,
                                [0, 0, 0, 0, 0],
                            ),
                            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                            [[0.0, 0.0, if triangle.primitive == 20 { -1.0 } else { 1.0 }]; 3],
                        )
                    })
                    .collect(),
            )
            .expect("evaluator fixture attributes match the triangle");
        let scene = PackedTraceScene::from(&packed);
        let rays = [TraceRay {
            origin: [0.0, 0.0, 0.0],
            t_min: 0.001,
            direction: [0.0, 0.0, -1.0],
            t_max: 10.0,
            direction_pdf: 1.0,
            selection_u01: 0.5,
            differentials: derivatives.map(|d| {
                PathRayDifferential::new([0.0; 3], [0.0, 0.0, -1.0], d, [[0.0; 3]; 2]).unwrap()
            }),
        }];

        let mut material = prism_render_material::fallback_material_record(
            prism_render_architecture::abi::GenerationalHandle::new(0, 7),
            11,
        );
        material.closure_mask = 0;
        material.textures = vec![if bindless {
            let slot = direct_heap
                .slot_of(prism_asset::AssetId::<prism_image::Image>::new(
                    prism_asset::AssetIndex::from_parts(991, 1),
                ))
                .expect("direct evaluator fixture slot remains resident");
            prism_render_material::GpuMaterialTexture::non_virtual(
                slot.index,
                slot.generation,
                0,
                slot.index,
            )
        } else {
            prism_render_material::GpuMaterialTexture::with_virtual_texture(
                0, 1, 0, 0, 8, 64, 64, 64,
            )
        }];
        let mut header = material.header(0, 0, 23);
        header.execution_plan_index = 0;
        header.execution_program_index = 0;
        header.execution_package_index = 0;
        header.execution_permutation_low = 0;
        header.execution_permutation_high = 0;
        let packed_parameters = material.packed_parameters().pack();

        let headers = device.create_buffer(&BufferDescriptor::new(
            core::mem::size_of_val(&header) as u64,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ));
        let parameters = device.create_buffer(&BufferDescriptor::new(
            (packed_parameters.len() * 4) as u64,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ));
        let texture_rows = device.create_buffer(&BufferDescriptor::new(
            core::mem::size_of_val(&material.textures[0]) as u64,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ));
        let plans = device.create_buffer(&BufferDescriptor::new(
            8 * 4,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ));
        let programs = device.create_buffer(&BufferDescriptor::new(
            5 * 4,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ));
        let page_table = device.create_buffer(&BufferDescriptor::new(
            12 * 4,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ));
        let vt_config = device.create_buffer(&BufferDescriptor::new(
            8 * 4,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ));
        queue.write_buffer(headers, 0, bytemuck::bytes_of(&header));
        queue.write_buffer(parameters, 0, bytemuck::cast_slice(&packed_parameters));
        queue.write_buffer(texture_rows, 0, bytemuck::bytes_of(&material.textures[0]));
        // The last word is the optional optical program index, not padding.
        let execution_plan_row = [0_u32, u32::MAX, 1, 0, 0, 0, 0, u32::MAX];
        queue.write_buffer(plans, 0, bytemuck::bytes_of(&execution_plan_row));
        queue.write_buffer(programs, 0, bytemuck::cast_slice(&[2_u32, 0, 1, 0, 2]));
        // Two sorted entries prove that the page-table bind is not truncated
        // to the first 16-byte record.
        queue.write_buffer(
            page_table,
            0,
            bytemuck::cast_slice(&[7_u32, 0, 0, 0, 8, 0, 0, 0, 8, 2, 0, 1]),
        );
        queue.write_buffer(
            vt_config,
            0,
            bytemuck::cast_slice(&[1_u32, 3, 64, 66, 1, 2, 1, 6]),
        );

        let atlas = device.create_texture(&rhi::TextureDescriptor {
            label: Some("native-gi-evaluator-test-atlas".into()),
            size: rhi::Extent3d {
                width: 66,
                height: 66,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: rhi::TextureDimension::D2,
            format: rhi::TextureFormat::Rgba8Unorm,
            usage: rhi::TextureUsages::TEXTURE_BINDING | rhi::TextureUsages::COPY_DST,
        });
        let atlas_view = device.create_texture_view(
            atlas,
            &rhi::TextureViewDescriptor {
                dimension: rhi::TextureViewDimension::D2Array,
                ..rhi::TextureViewDescriptor::default()
            },
        );
        let sampler = device.create_sampler(&rhi::SamplerDescriptor::default());
        queue.write_texture(
            rhi::TextureWrite {
                texture: atlas,
                mip_level: 0,
                origin: [0, 0, 0],
                size: rhi::Extent3d::new_2d(66, 66),
            },
            &vec![255_u8, 0, 0, 255]
                .into_iter()
                .cycle()
                .take(66 * 66 * 4)
                .collect::<Vec<_>>(),
            rhi::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(66 * 4),
                rows_per_image: Some(66),
            },
        );

        queue.write_texture(
            rhi::TextureWrite {
                texture: atlas,
                mip_level: 0,
                origin: [0, 0, 1],
                size: rhi::Extent3d::new_2d(66, 66),
            },
            &[0_u8, 0, 255, 255].repeat(66 * 66),
            rhi::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(66 * 4),
                rows_per_image: Some(66),
            },
        );
        let lease = MaterialVtLeaseSnapshot::for_test(
            Arc::new(()),
            trace_device.clone(),
            page_table,
            vt_config,
            atlas_view,
            sampler,
            1,
            7,
        );
        let lobe_sample_budget = device.create_buffer(&BufferDescriptor::new(
            32,
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        ));
        queue.write_buffer(lobe_sample_budget, 0, bytemuck::cast_slice(&[0u32; 8]));
        let evaluator = NativeGiMaterialEvaluatorInput {
            frame_owner: None,
            incident_lighting: NativeGiIncidentLighting::UnitNormalProbe,
            config: NativeGiMaterialEvaluatorConfig {
                abi_version: NATIVE_GI_MATERIAL_EVALUATOR_ABI_VERSION,
                material_epoch_low: 23,
                material_epoch_high: 0,
                execution_table_version: 1,
                vt_generation_low: 7,
                vt_generation_high: 0,
                material_header_count: 1,
                parameter_word_count: packed_parameters.len() as u32,
                texture_row_count: 1,
                execution_plan_count: 1,
                execution_program_count: 1,
                texture_slot_count: 0,
                vt_page_table_word_count: 12,
                lighting_mode: 2,
                _padding: [0; 2],
            },
            material_headers: TraceGraphBuffer {
                id: headers,
                size_bytes: core::mem::size_of_val(&header) as u64,
            },
            material_parameters: TraceGraphBuffer {
                id: parameters,
                size_bytes: (packed_parameters.len() * 4) as u64,
            },
            material_texture_rows: TraceGraphBuffer {
                id: texture_rows,
                size_bytes: core::mem::size_of_val(&material.textures[0]) as u64,
            },
            execution_plans: TraceGraphBuffer {
                id: plans,
                size_bytes: 8 * 4,
            },
            execution_programs: TraceGraphBuffer {
                id: programs,
                size_bytes: 5 * 4,
            },
            execution_plan_rows: Arc::new(vec![execution_plan_row]),
            execution_program_rows: Arc::new(vec![[2, 0, 1, 0, 2]]),
            registered_response_wgsl: Arc::<str>::from(""),
            vt: Some(NativeGiMaterialEvaluatorVtInput::from_lease(&lease)),
            direct_textures: None,
            lobe_sample_budget: None,
            camera_view: None,
        frame_shadow: None,
        shadow_atlas: None,
        shadow_sampler: None,
        }
        .with_direct_textures(direct_texture_owner)
        .with_lobe_sample_budget(lobe_sample_budget);

        let mut state = LightingTraceState::default();
        let mut manual_pass = None;
        let mut manual_hits = None;
        let recorder = if let Some(extent) = automatic_extent {
            assert!(
                derivatives.is_none(),
                "automatic probe supplies no footprint"
            );
            receiver_gpu_tests::prepare_automatic_probe(
                &mut state,
                extent,
                &scene,
                trace_device,
                &queue,
                evaluator,
            )
        } else {
            let hits = device.create_buffer(&BufferDescriptor::new(
                HIT_WORDS as u64 * 4,
                BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            ));
            manual_hits = Some(hits);
            let pass = manual_pass.insert(LightingTraceGpu::new(trace_device));
            pass.prepare_graph_with_material_evaluator(
                &queue,
                &BorrowedPackedTraceScene::from(&scene),
                &rays,
                hits,
                HIT_WORDS as u64 * 4,
                None,
                Some(evaluator),
                None,
            )
            .expect("valid evaluator fixture is admitted")
        };
        let evaluation_output = recorder
            .material_evaluations
            .expect("evaluator output is present");
        let mut graph = RenderGraph::new(rhi::Extent3d::new_2d(1, 1));
        let import = |graph: &mut RenderGraph, name: &str, id, size| {
            graph.import_buffer(
                name,
                BufferDesc::new(size, BufferUsages::STORAGE),
                ImportedBuffer {
                    buffer: id,
                    entry_state: BufferState::initial(),
                },
            )
        };
        let nodes = import(
            &mut graph,
            "evaluator-nodes",
            recorder.nodes.id,
            recorder.nodes.size_bytes,
        );
        let triangles = import(
            &mut graph,
            "evaluator-triangles",
            recorder.triangles.id,
            recorder.triangles.size_bytes,
        );
        let attributes = import(
            &mut graph,
            "evaluator-attributes",
            recorder.attributes.id,
            recorder.attributes.size_bytes,
        );
        let ray_buffer = import(
            &mut graph,
            "evaluator-rays",
            recorder.rays.id,
            recorder.rays.size_bytes,
        );
        let hit_buffer = import(
            &mut graph,
            "evaluator-hits",
            recorder.hits.id,
            recorder.hits.size_bytes,
        );
        let header_buffer = import(
            &mut graph,
            "evaluator-headers",
            headers,
            core::mem::size_of_val(&header) as u64,
        );
        let parameter_buffer = import(
            &mut graph,
            "evaluator-parameters",
            parameters,
            (packed_parameters.len() * 4) as u64,
        );
        let texture_buffer = import(
            &mut graph,
            "evaluator-textures",
            texture_rows,
            core::mem::size_of::<prism_render_material::GpuMaterialTexture>() as u64,
        );
        let execution_table = recorder.execution_table.expect("packed execution table");
        let execution_table_buffer = import(
            &mut graph,
            "evaluator-execution-table",
            execution_table.id,
            execution_table.size_bytes,
        );
        let page_table_buffer = import(&mut graph, "evaluator-page-table", page_table, 48);
        let vt_config_buffer = import(&mut graph, "evaluator-vt-config", vt_config, 32);
        let evaluator_config = recorder.evaluator_config.expect("evaluator config");
        let evaluator_config_buffer = graph.import_buffer(
            "evaluator-config",
            BufferDesc::new(evaluator_config.size_bytes, BufferUsages::UNIFORM),
            ImportedBuffer {
                buffer: evaluator_config.id,
                entry_state: BufferState::initial(),
            },
        );
        let lobe_budget_binding = recorder.lobe_sample_budget.expect("evaluator lobe budget");
        let lobe_sample_budget_buffer = graph.import_buffer(
            "evaluator-lobe-sample-budget",
            BufferDesc::new(lobe_budget_binding.size_bytes, BufferUsages::UNIFORM),
            ImportedBuffer {
                buffer: lobe_budget_binding.id,
                entry_state: BufferState::initial(),
            },
        );
        let mut evaluation_buffer = import(
            &mut graph,
            "evaluator-output",
            evaluation_output.id,
            evaluation_output.size_bytes,
        );
        let trace_recorder = recorder.clone();
        let trace_hit_output = std::rc::Rc::new(std::cell::Cell::new(None));
        let trace_hit_output_for_setup = std::rc::Rc::clone(&trace_hit_output);
        let trace_pass = graph
            .try_add_pass_with_dependencies(
                "evaluator-trace",
                PassKind::Compute,
                PassFlags::SIDE_EFFECT,
                Vec::new(),
                move |builder| {
                    builder.read_storage_buffer(nodes);
                    builder.read_storage_buffer(triangles);
                    builder.read_storage_buffer(attributes);
                    builder.read_storage_buffer(ray_buffer);
                    trace_hit_output_for_setup.set(Some(builder.write_storage_buffer(hit_buffer)));
                    move |context| trace_recorder.record_graph(context)
                },
            )
            .expect("trace pass fits evaluator graph");
        let hit_buffer = trace_hit_output
            .get()
            .expect("trace pass must publish the written hit version");
        let evaluator_recorder = recorder.clone();
        let evaluator_pass = graph
            .try_add_pass_with_dependencies(
                "native-gi-material-evaluator",
                PassKind::Compute,
                PassFlags::SIDE_EFFECT,
                vec![trace_pass],
                move |builder| {
                    builder.read_storage_buffer(hit_buffer);
                    builder.read_storage_buffer(execution_table_buffer);
                    builder.read_uniform(evaluator_config_buffer);
                    builder.read_uniform(lobe_sample_budget_buffer);
                    builder.read_storage_buffer(header_buffer);
                    builder.read_storage_buffer(parameter_buffer);
                    builder.read_storage_buffer(texture_buffer);
                    builder.read_storage_buffer(page_table_buffer);
                    builder.read_storage_buffer(vt_config_buffer);
                    evaluation_buffer = builder.write_storage_buffer(evaluation_buffer);
                    move |context| evaluator_recorder.record_evaluator_graph(context)
                },
            )
            .expect("evaluator pass fits evaluator graph");
        let recorded = graph.execute(device.as_ref(), &queue).unwrap();
        if let Some(extent) = automatic_extent {
            receiver_gpu_tests::assert_automatic_gpu_hit(&state, extent, &scene, &queue, &recorder);
        }
        let bytes = queue
            .read_buffer(
                evaluation_output.id,
                core::mem::size_of::<NativeGiMaterialEvaluationRecord>() as u64,
            )
            .expect("evaluator result readback must complete");
        let result = bytemuck::pod_read_unaligned::<NativeGiMaterialEvaluationRecord>(&bytes);
        if let Some(expected) = expected {
            result
                .validate()
                .expect("GPU evaluator must publish a valid record");
            // CPU oracle: the fixture is unlit, base color is the default 0.8,
            // and either the direct heap image or the resident VT tile is exact
            // sRGB red, depending on the adapter's binding model.
            for (actual, expected) in result.response_rgb.into_iter().zip(expected) {
                assert!((actual - expected).abs() < 2.0e-3, "{actual} != {expected}");
            }
            assert_eq!(result.material_index, 0);
            assert_eq!(result.material_generation, 7);
            assert_eq!(result.material_revision, 11);
            assert_eq!(result.execution_plan_index, 0);
            assert_eq!(result.execution_program_index, 0);
            assert_eq!(result.execution_package_index, 0);
            assert_eq!(result.execution_family, 1);
        } else {
            assert_eq!(result.valid, 0);
            assert_eq!(result.response_rgb, [0.0; 3]);
        }
        recorded.release(device.as_ref());
        drop(recorder);
        drop(state);
        drop(manual_pass);
        if let Some(hits) = manual_hits {
            device.destroy_buffer(hits);
        }
        for buffer in [
            headers,
            parameters,
            texture_rows,
            plans,
            programs,
            page_table,
            vt_config,
            lobe_sample_budget,
        ] {
            device.destroy_buffer(buffer);
        }
        device.destroy_texture_view(atlas_view);
        device.destroy_texture(atlas);
        device.destroy_sampler(sampler);
    }

    #[test]
    fn hardware_material_evaluator_openpbr_semantics_match_cpu_golden() {
        // Each registered variant exposes one semantic group through the real
        // evaluator output. This keeps the GPU probe independent of BRDF math:
        // the CPU golden is the authored material plus the documented unit
        // conversion for thin-film thickness.
        // Bias signed subsurface anisotropy for transport as nonnegative radiance.
        let response_bodies = vec![
            "return RegisteredResponse(vec3<f32>(surface.sample.transmission, surface.sample.thickness, surface.sample.index_of_refraction), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 1.0);".into(),
            "return RegisteredResponse(surface.sample.transmission_color, vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 1.0);".into(),
            "return RegisteredResponse(surface.sample.transmission_scatter, vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 1.0);".into(),
            "return RegisteredResponse(vec3<f32>(surface.sample.transmission_scatter_anisotropy, surface.sample.dispersion, surface.sample.transmission_dispersion_abbe_number), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 1.0);".into(),
            "return RegisteredResponse(vec3<f32>(surface.sample.sheen, surface.sample.fuzz_roughness, 0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 1.0);".into(),
            "return RegisteredResponse(surface.sample.fuzz_color, vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 1.0);".into(),
            "return RegisteredResponse(vec3<f32>(surface.sample.subsurface, surface.sample.subsurface_radius, 1.0 + surface.sample.scatter_anisotropy), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 1.0);".into(),
            "return RegisteredResponse(surface.sample.subsurface_color, vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 1.0);".into(),
            "return RegisteredResponse(surface.sample.subsurface_radius_scale, vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 1.0);".into(),
            "return RegisteredResponse(vec3<f32>(surface.sample.iridescence, surface.sample.iridescence_thickness_nm, surface.sample.iridescence_ior), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 1.0);".into(),
            "return RegisteredResponse(vec3<f32>(surface.sample.clearcoat, surface.sample.clearcoat_roughness, surface.sample.coat_ior), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 1.0);".into(),
            "return RegisteredResponse(surface.sample.coat_color, vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 1.0);".into(),
            "return RegisteredResponse(vec3<f32>(surface.sample.coat_roughness_anisotropy, surface.sample.coat_darkening, 0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 1.0);".into(),
            "return RegisteredResponse(surface.sample.emissive, vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 1.0);".into(),
        ];
        let response_link =
            prism_render_material::response_source::linked_registered_response_wgsl(&[
                prism_render_material::response_source::RegisteredResponseSource::new(
                    23,
                    response_bodies,
                ),
            ]);

        let mut surface = prism_render_material::GpuSurfaceParameters::default();
        surface.emission_color = [0.21, 0.42, 0.63, 1.0];
        surface.emission_luminance = 3.5;
        surface.base_weight = 0.73;
        surface.base_diffuse_roughness = 0.27;
        surface.specular_weight = 0.81;
        surface.specular_color = [0.91, 0.83, 0.77, 1.0];
        surface.specular_ior = 1.47;
        surface.transmission_weight = 0.64;
        surface.thickness = 0.38;
        surface.index_of_refraction = 1.52;
        surface.transmission_dispersion_scale = 0.29;
        surface.transmission_color = [0.23, 0.47, 0.71, 1.0];
        surface.transmission_scatter = [0.17, 0.31, 0.53, 1.0];
        surface.transmission_scatter_anisotropy = 0.22;
        surface.transmission_dispersion_abbe_number = 27.0;
        surface.fuzz_weight = 0.36;
        surface.fuzz_roughness = 0.58;
        surface.fuzz_color = [0.66, 0.44, 0.28, 1.0];
        surface.subsurface_weight = 0.49;
        surface.subsurface_color = [0.72, 0.38, 0.24, 1.0];
        surface.subsurface_radius = 0.83;
        surface.subsurface_radius_scale = [0.91, 0.57, 0.33, 1.0];
        surface.subsurface_scatter_anisotropy = -0.18;
        surface.thin_film_weight = 0.61;
        surface.thin_film_thickness = 0.42;
        surface.thin_film_ior = 1.38;
        surface.coat_weight = 0.55;
        surface.coat_roughness = 0.19;
        surface.coat_ior = 1.61;
        surface.coat_color = [0.88, 0.73, 0.51, 1.0];
        surface.coat_roughness_anisotropy = 0.34;
        surface.coat_darkening = 0.76;
        surface.anisotropy = 0.31;
        surface.anisotropy_rotation = 0.22;

        let closure_mask = (1 << prism_render_material::ClosureKind::Emission as u32)
            | (1 << prism_render_material::ClosureKind::ClearCoat as u32)
            | (1 << prism_render_material::ClosureKind::Sheen as u32)
            | (1 << prism_render_material::ClosureKind::Subsurface as u32)
            | (1 << prism_render_material::ClosureKind::Transmission as u32);
        let expected = [
            [
                surface.transmission_weight,
                surface.thickness,
                surface.index_of_refraction,
            ],
            [
                surface.transmission_color[0],
                surface.transmission_color[1],
                surface.transmission_color[2],
            ],
            [
                surface.transmission_scatter[0],
                surface.transmission_scatter[1],
                surface.transmission_scatter[2],
            ],
            [
                surface.transmission_scatter_anisotropy,
                surface.transmission_dispersion_scale,
                surface.transmission_dispersion_abbe_number,
            ],
            [surface.fuzz_weight, surface.fuzz_roughness, 0.0],
            [
                surface.fuzz_color[0],
                surface.fuzz_color[1],
                surface.fuzz_color[2],
            ],
            [
                surface.subsurface_weight,
                surface.subsurface_radius,
                1.0 + surface.subsurface_scatter_anisotropy,
            ],
            [
                surface.subsurface_color[0],
                surface.subsurface_color[1],
                surface.subsurface_color[2],
            ],
            [
                surface.subsurface_radius_scale[0],
                surface.subsurface_radius_scale[1],
                surface.subsurface_radius_scale[2],
            ],
            [
                surface.thin_film_weight,
                surface.thin_film_thickness * 1000.0,
                surface.thin_film_ior,
            ],
            [
                surface.coat_weight,
                surface.coat_roughness,
                surface.coat_ior,
            ],
            [
                surface.coat_color[0],
                surface.coat_color[1],
                surface.coat_color[2],
            ],
            [
                surface.coat_roughness_anisotropy,
                surface.coat_darkening,
                0.0,
            ],
            [
                surface.emission_color[0] * surface.emission_luminance,
                surface.emission_color[1] * surface.emission_luminance,
                surface.emission_color[2] * surface.emission_luminance,
            ],
        ];

        run_hardware_material_evaluator_probe(
            surface,
            closure_mask,
            response_link,
            &expected,
            false,
        );
    }

    mod directional_layered_tests {
        include!("../text/unit/lighting_trace_gpu_directional.rs");
    }

    // Exercises actual BVH hits -> material evaluator -> GI candidate on hardware.
    // Its lighting context is the evaluator's existing unit normal-incidence
    // probe, not a scene-light or full GI integration acceptance.
    fn run_hardware_material_evaluator_probe(
        surface: prism_render_material::GpuSurfaceParameters,
        closure_mask: u32,
        response_link: String,
        expected: &[[f32; 3]],
        directional_optical: bool,
    ) {
        run_hardware_material_evaluator_probe_with_parameters(
            surface,
            closure_mask,
            response_link,
            expected,
            directional_optical,
            None,
        );
    }

    fn run_hardware_material_evaluator_probe_with_parameters(
        surface: prism_render_material::GpuSurfaceParameters,
        closure_mask: u32,
        response_link: String,
        expected: &[[f32; 3]],
        directional_optical: bool,
        optical_blocks: Option<
            &[prism_render_material::directional_parameters::DirectionalParameterBlock],
        >,
    ) {
        run_hardware_material_evaluator_texture_probe(
            surface,
            closure_mask,
            response_link,
            expected,
            directional_optical,
            optical_blocks,
            None,
        );
    }

    fn run_hardware_material_evaluator_texture_probe(
        surface: prism_render_material::GpuSurfaceParameters,
        closure_mask: u32,
        response_link: String,
        expected: &[[f32; 3]],
        directional_optical: bool,
        optical_blocks: Option<
            &[prism_render_material::directional_parameters::DirectionalParameterBlock],
        >,
        texels: Option<&[[u8; 4]; 4]>,
    ) {
        run_hardware_material_evaluator_geometry_probe(
            surface,
            closure_mask,
            response_link,
            expected,
            directional_optical,
            optical_blocks,
            texels,
            None,
            None,
        );
    }

    fn run_hardware_material_evaluator_geometry_probe(
        surface: prism_render_material::GpuSurfaceParameters,
        closure_mask: u32,
        response_link: String,
        expected: &[[f32; 3]],
        directional_optical: bool,
        optical_blocks: Option<
            &[prism_render_material::directional_parameters::DirectionalParameterBlock],
        >,
        texels: Option<&[[u8; 4]; 4]>,
        hit_geometry: Option<hit_context_tests::GeometryProbe>,
        scene_probe: Option<incident_lighting_tests::SceneProbe<'_>>,
    ) -> Vec<LightingGiCandidateInput> {
        let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
            Ok(pair) => pair,
            Err(HardwareDeviceError::NoAdapter | HardwareDeviceError::NonHardware(_)) => {
                assert!(
                    !require_hardware_gpu(),
                    "physical GPU required for evaluator probe"
                );
                eprintln!("SKIPPED evaluator probe: no physical adapter");
                return Vec::new();
            }
            Err(HardwareDeviceError::Device(error)) => {
                panic!("hardware GPU device creation failed: {error}")
            }
        };
        let device = Arc::new(device);
        let trace_device: Arc<dyn RenderDevice + Send + Sync> = device.clone();
        let mut direct_images = crate::RenderAssets::<crate::GpuImage>::new();
        let mut direct_heap = crate::TextureSlotHeap::new(MATERIAL_TEXTURE_HEAP_CAPACITY);
        let bindless = device
            .capabilities()
            .features
            .contains(rhi::Features::BINDLESS);
        let mut probe_rows = Vec::new();
        if let Some(texels) = texels {
            for (i, texel) in texels.iter().enumerate() {
                let (index, generation, sampler) = if bindless {
                    let id = prism_asset::AssetId::<prism_image::Image>::new(
                        prism_asset::AssetIndex::from_parts(1200 + i as u32, 1),
                    );
                    let image = prism_image::Image::new(
                        rhi::Extent3d::new_2d(1, 1),
                        rhi::TextureFormat::Rgba8Unorm,
                        texel.to_vec(),
                    )
                    .unwrap();
                    direct_images.insert(
                        id,
                        crate::GpuImage::prepare(&image, id, &*device, &queue, None).unwrap(),
                    );
                    let slot = direct_heap.acquire(id).unwrap();
                    (slot.index, slot.generation, slot.index)
                } else {
                    (i as u32, 1, 0)
                };
                probe_rows.push(
                    prism_render_material::GpuMaterialTexture::with_virtual_texture(
                        index,
                        generation,
                        if i % 2 == 0 { 0 } else { 3 },
                        sampler,
                        100 + i as u32,
                        1,
                        1,
                        1,
                    ),
                );
            }
        }
        let direct_texture_owner = bindless.then(|| {
            NativeMaterialTextureBindingOwner::build(
                trace_device.clone(),
                &queue,
                &direct_images,
                &direct_heap,
            )
            .expect("evaluator probe needs complete empty texture heap")
        });
        let vt_resources = texels.map(|texels| {
            let pages = device.create_buffer(&BufferDescriptor::new(
                64,
                BufferUsages::STORAGE | BufferUsages::COPY_DST,
            ));
            let config = device.create_buffer(&BufferDescriptor::new(
                32,
                BufferUsages::STORAGE | BufferUsages::COPY_DST,
            ));
            queue.write_buffer(
                pages,
                0,
                bytemuck::cast_slice(&[100u32, 0, 0, 0, 101, 0, 0, 1, 102, 0, 0, 2, 103, 0, 0, 3]),
            );
            queue.write_buffer(
                config,
                0,
                bytemuck::cast_slice(&[1u32, 4, 1, 1, 2, 1, 0, 0]),
            );
            let atlas = device.create_texture(&rhi::TextureDescriptor {
                label: Some("layered-hit-texture-atlas".into()),
                size: rhi::Extent3d::new_2d(2, 2),
                mip_level_count: 1,
                sample_count: 1,
                dimension: rhi::TextureDimension::D2,
                format: rhi::TextureFormat::Rgba8Unorm,
                usage: rhi::TextureUsages::TEXTURE_BINDING | rhi::TextureUsages::COPY_DST,
            });
            let view = device.create_texture_view(
                atlas,
                &rhi::TextureViewDescriptor {
                    dimension: rhi::TextureViewDimension::D2Array,
                    ..Default::default()
                },
            );
            let sampler = device.create_sampler(&rhi::SamplerDescriptor::default());
            queue.write_texture(
                rhi::TextureWrite {
                    texture: atlas,
                    mip_level: 0,
                    origin: [0; 3],
                    size: rhi::Extent3d::new_2d(2, 2),
                },
                bytemuck::cast_slice(texels),
                rhi::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(8),
                    rows_per_image: Some(2),
                },
            );
            let lease = MaterialVtLeaseSnapshot::for_test(
                Arc::new(()),
                trace_device.clone(),
                pages,
                config,
                view,
                sampler,
                1,
                7,
            );
            (pages, config, atlas, view, sampler, lease)
        });
        let variant_count = expected.len() as u32;
        let mut materials = Vec::with_capacity(expected.len());
        let mut packed_parameters = Vec::new();
        let mut headers = Vec::with_capacity(expected.len());
        let mut parameter_offset = 0u32;
        for (index, _) in expected.iter().enumerate() {
            let mut material = prism_render_material::fallback_material_record(
                prism_render_architecture::abi::GenerationalHandle::new(
                    index as u32,
                    7 + index as u32,
                ),
                11,
            );
            material.surface = surface;
            material.closure_mask = closure_mask;
            let packed = material.packed_parameters().pack();
            let mut header = material.header(parameter_offset, 0, 23);
            if let Some(coverage) = scene_probe.and_then(|probe| probe.coverage) {
                header.render_class = coverage.render_class;
                header.dynamic_dissolve = coverage.dissolve.to_bits();
            }
            header.execution_plan_index = index as u32;
            header.execution_program_index = index as u32;
            header.execution_package_index = 0;
            header.execution_permutation_low = index as u32;
            header.execution_permutation_high = 0;
            packed_parameters.extend_from_slice(&packed);
            parameter_offset += packed.len() as u32;
            if let Some(blocks) = optical_blocks {
                let block = &blocks[index];
                header.optical_parameter_offset = parameter_offset;
                header.optical_parameter_size = block.layout().word_count();
                let data = block.pack_for_owner(
                    header.parameter_offset,
                    header.texture_offset,
                    header.generation,
                    header.revision,
                );
                parameter_offset += data.len() as u32;
                packed_parameters.extend(data);
            }
            headers.push(header);
            materials.push(material);
        }
        if !directional_optical && scene_probe.is_none() {
            assert_eq!(
                materials[0].lobe_mask(),
                prism_render_material::LobeMask::KHR_REGION
            );
        }

        let triangles: Vec<_> = (0..expected.len())
            .map(|index| {
                let x = index as f32 * 3.0;
                let depth = hit_geometry.map_or(-1.0, |g| g.depth);
                let slope = hit_geometry.map_or(0.0, |g| g.slope);
                Triangle::new(
                    [x - 0.8, -0.8, depth - 0.8 * slope],
                    [x + 0.8, -0.8, depth + 0.8 * slope],
                    [x, 0.8, depth],
                    100 + index as u32,
                )
            })
            .collect();
        let bvh = Bvh::build(&triangles);
        let packed = GpuBvhBuffers::from_bvh(&bvh);
        let attributes: Vec<_> = bvh
            .primitives()
            .iter()
            .map(|triangle| {
                let index = (triangle.primitive - 100) as usize;
                RayHitAttributeRecord::new(
                    prism_render_architecture::ray_scene::RayHitIdentity::new(
                        1,
                        triangle.primitive,
                        7 + index as u32,
                    )
                    .with_material_proof(
                        index as u32,
                        11,
                        23,
                        [index as u32, index as u32, 0, index as u32, 0],
                    ),
                    [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                    [hit_geometry.map_or([0.0, 0.0, 1.0], |g| g.smooth_normal); 3],
                )
            })
            .collect();
        let packed = packed
            .with_hit_attributes(attributes)
            .expect("semantic probe attributes match packed triangles");
        let scene = PackedTraceScene::from(&packed);
        let rays: Vec<_> = (0..expected.len())
            .map(|index| TraceRay {
                origin: [
                    index as f32 * 3.0,
                    0.0,
                    hit_geometry.map_or(0.0, |g| g.observer_z),
                ],
                t_min: 0.001,
                direction: [0.0, 0.0, -hit_geometry.map_or(1.0, |g| g.direction_scale)],
                t_max: 10.0,
                direction_pdf: 1.0,
                selection_u01: 0.5,
                differentials: None,
            })
            .map(|mut ray| {
                // These 1x1 texture fixtures are explicit point probes. They
                // claim a known zero patch; geometry-only fixtures stay unknown.
                if texels.is_some() {
                    let differential = PathRayDifferential::new(
                        ray.origin,
                        ray.direction,
                        [[0.0; 3]; 2],
                        [[0.0; 3]; 2],
                    )
                    .unwrap();
                    ray.direction = differential.direction();
                    ray.differentials = Some(differential);
                }
                ray
            })
            .collect();

        let headers_buffer = device.create_buffer(&BufferDescriptor::new(
            (headers.len() * core::mem::size_of::<prism_render_material::GpuMaterialHeader>())
                as u64,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ));
        let parameters_buffer = device.create_buffer(&BufferDescriptor::new(
            (packed_parameters.len() * 4) as u64,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ));
        let texture_rows_buffer = device.create_buffer(&BufferDescriptor::new(
            (core::mem::size_of::<prism_render_material::GpuMaterialTexture>()
                * probe_rows.len().max(1)) as u64,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ));
        let plans_buffer = device.create_buffer(&BufferDescriptor::new(
            (expected.len() * EXECUTION_PLAN_ROW_WORDS * 4) as u64,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ));
        let programs_buffer = device.create_buffer(&BufferDescriptor::new(
            (expected.len() * EXECUTION_PROGRAM_ROW_WORDS * 4) as u64,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ));
        let lobe_sample_budget = device.create_buffer(&BufferDescriptor::new(
            32,
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        ));
        queue.write_buffer(headers_buffer, 0, bytemuck::cast_slice(&headers));
        queue.write_buffer(
            parameters_buffer,
            0,
            bytemuck::cast_slice(&packed_parameters),
        );
        if probe_rows.is_empty() {
            queue.write_buffer(
                texture_rows_buffer,
                0,
                bytemuck::bytes_of(&prism_render_material::GpuMaterialTexture::default()),
            );
        } else {
            queue.write_buffer(texture_rows_buffer, 0, bytemuck::cast_slice(&probe_rows));
        }
        queue.write_buffer(lobe_sample_budget, 0, bytemuck::cast_slice(&[0u32; 8]));

        let mut surface_words = Vec::with_capacity(expected.len() * 20);
        for index in 0..expected.len() {
            surface_words.extend_from_slice(&[
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                (-1.0f32).to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                1.0f32.to_bits(),
                1.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                index as u32,
                0,
                0,
                0,
            ]);
        }
        let surfaces_buffer = device.create_buffer(&BufferDescriptor::new(
            (surface_words.len() * 4) as u64,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ));
        queue.write_buffer(surfaces_buffer, 0, bytemuck::cast_slice(&surface_words));
        let params_buffer = device.create_buffer(&BufferDescriptor::new(
            32,
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        ));
        queue.write_buffer(
            params_buffer,
            0,
            bytemuck::cast_slice(&[expected.len() as u32, 0, 0, 1, 0, 0, 0, 0]),
        );
        let radiance_buffer =
            device.create_buffer(&BufferDescriptor::new(16, BufferUsages::STORAGE));
        let candidates_buffer = device.create_buffer(&BufferDescriptor::new(
            (expected.len() * core::mem::size_of::<LightingGiCandidateInput>()) as u64,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        ));

        let evaluator = NativeGiMaterialEvaluatorInput {
            frame_owner: None,
            incident_lighting: NativeGiIncidentLighting::UnitNormalProbe,
            config: NativeGiMaterialEvaluatorConfig {
                abi_version: NATIVE_GI_MATERIAL_EVALUATOR_ABI_VERSION,
                material_epoch_low: 23,
                material_epoch_high: 0,
                execution_table_version: 1,
                vt_generation_low: if texels.is_some() { 7 } else { 0 },
                vt_generation_high: 0,
                material_header_count: headers.len() as u32,
                parameter_word_count: packed_parameters.len() as u32,
                texture_row_count: probe_rows.len().max(1) as u32,
                execution_plan_count: expected.len() as u32,
                execution_program_count: expected.len() as u32,
                texture_slot_count: 0,
                vt_page_table_word_count: if texels.is_some() { 16 } else { 0 },
                lighting_mode: 2,
                _padding: [0; 2],
            },
            material_headers: TraceGraphBuffer {
                id: headers_buffer,
                size_bytes: (headers.len()
                    * core::mem::size_of::<prism_render_material::GpuMaterialHeader>())
                    as u64,
            },
            material_parameters: TraceGraphBuffer {
                id: parameters_buffer,
                size_bytes: (packed_parameters.len() * 4) as u64,
            },
            material_texture_rows: TraceGraphBuffer {
                id: texture_rows_buffer,
                size_bytes: (core::mem::size_of::<prism_render_material::GpuMaterialTexture>()
                    * probe_rows.len().max(1)) as u64,
            },
            execution_plans: TraceGraphBuffer {
                id: plans_buffer,
                size_bytes: (expected.len() * EXECUTION_PLAN_ROW_WORDS * 4) as u64,
            },
            execution_programs: TraceGraphBuffer {
                id: programs_buffer,
                size_bytes: (expected.len() * EXECUTION_PROGRAM_ROW_WORDS * 4) as u64,
            },
            execution_plan_rows: Arc::new(
                (0..expected.len())
                    .map(|index| {
                        [
                            index as u32,
                            u32::MAX,
                            if scene_probe
                                .is_some_and(|probe| probe.arm == incident_lighting_tests::Arm::Lit)
                            {
                                0
                            } else {
                                1
                            },
                            0,
                            0,
                            0,
                            0,
                            if optical_blocks.is_some() {
                                0
                            } else if directional_optical {
                                index as u32
                            } else {
                                u32::MAX
                            },
                        ]
                    })
                    .collect(),
            ),
            execution_program_rows: Arc::new(
                (0..expected.len())
                    .map(|_| match scene_probe.map(|probe| probe.arm) {
                        Some(incident_lighting_tests::Arm::Lit) => [0, 0, variant_count, 0, 0],
                        Some(incident_lighting_tests::Arm::Npr) => [1, 0, variant_count, 0, 1],
                        _ => [3, 0, variant_count, 0, 23],
                    })
                    .collect(),
            ),
            registered_response_wgsl: Arc::<str>::from(response_link),
            vt: vt_resources
                .as_ref()
                .map(|r| NativeGiMaterialEvaluatorVtInput::from_lease(&r.5)),
            direct_textures: None,
            lobe_sample_budget: Some(TraceGraphBuffer {
                id: lobe_sample_budget,
                size_bytes: 32,
            }),
            camera_view: None,
        frame_shadow: None,
        shadow_atlas: None,
        shadow_sampler: None,
        }
        .with_direct_textures(direct_texture_owner);
        let evaluator = if let Some(probe) = scene_probe {
            evaluator.with_scene_lighting(probe.inputs)
        } else {
            evaluator
        };

        let hits = device.create_buffer(&BufferDescriptor::new(
            rays.len() as u64 * HIT_WORDS as u64 * 4,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        ));
        let mut pass = LightingTraceGpu::new(trace_device);
        let recorder = pass
            .prepare_graph_with_material_evaluator(
                &queue,
                &BorrowedPackedTraceScene::from(&scene),
                &rays,
                hits,
                rays.len() as u64 * HIT_WORDS as u64 * 4,
                Some(LightingGiCandidateTarget {
                    candidates: candidates_buffer,
                    candidates_size_bytes: (expected.len()
                        * core::mem::size_of::<LightingGiCandidateInput>())
                        as u64,
                    radiance: radiance_buffer,
                    radiance_size_bytes: 16,
                    surfaces: surfaces_buffer,
                    surfaces_size_bytes: (expected.len() * 80) as u64,
                    params: params_buffer,
                    params_size_bytes: 32,
                    surface_count: expected.len() as u32,
                    rays_per_surface: 1,
                }),
                Some(evaluator),
                None,
            )
            .expect("OpenPBR semantic evaluator fixture is admitted");
        if let Some((offset, value)) = scene_probe.and_then(|probe| probe.corruption) {
            let table = recorder.execution_table.unwrap();
            let base = expected.len() as u64
                * (EXECUTION_PLAN_ROW_WORDS + EXECUTION_PROGRAM_ROW_WORDS) as u64;
            queue.write_buffer(
                table.id,
                (base + u64::from(offset)) * 4,
                bytemuck::bytes_of(&value),
            );
        }
        let evaluation_output = recorder
            .material_evaluations
            .expect("semantic evaluator output is present");
        let mut graph = RenderGraph::new(rhi::Extent3d::new_2d(1, 1));
        let import = |graph: &mut RenderGraph, name: &str, id, size| {
            graph.import_buffer(
                name,
                BufferDesc::new(size, BufferUsages::STORAGE),
                ImportedBuffer {
                    buffer: id,
                    entry_state: BufferState::initial(),
                },
            )
        };
        let nodes = import(
            &mut graph,
            "openpbr-nodes",
            recorder.nodes.id,
            recorder.nodes.size_bytes,
        );
        let triangles = import(
            &mut graph,
            "openpbr-triangles",
            recorder.triangles.id,
            recorder.triangles.size_bytes,
        );
        let attributes = import(
            &mut graph,
            "openpbr-attributes",
            recorder.attributes.id,
            recorder.attributes.size_bytes,
        );
        let ray_buffer = import(
            &mut graph,
            "openpbr-rays",
            recorder.rays.id,
            recorder.rays.size_bytes,
        );
        let hit_buffer = import(
            &mut graph,
            "openpbr-hits",
            hits,
            rays.len() as u64 * HIT_WORDS as u64 * 4,
        );
        let header_buffer = import(
            &mut graph,
            "openpbr-headers",
            headers_buffer,
            (headers.len() * core::mem::size_of::<prism_render_material::GpuMaterialHeader>())
                as u64,
        );
        let parameter_buffer = import(
            &mut graph,
            "openpbr-parameters",
            parameters_buffer,
            (packed_parameters.len() * 4) as u64,
        );
        let texture_buffer = import(
            &mut graph,
            "openpbr-textures",
            texture_rows_buffer,
            (core::mem::size_of::<prism_render_material::GpuMaterialTexture>()
                * probe_rows.len().max(1)) as u64,
        );
        let layer_vt_buffers = vt_resources.as_ref().map(|r| {
            (
                import(&mut graph, "layer-vt-pages", r.0, 64),
                import(&mut graph, "layer-vt-config", r.1, 32),
            )
        });
        let layer_atlas = vt_resources.as_ref().map(|r| {
            graph.import_texture(
                "layer-vt-atlas",
                prism_render_graph::TextureDesc::color(rhi::TextureFormat::Rgba8Unorm)
                    .with_size(prism_render_graph::SizeClass::absolute_2d(2, 2))
                    .with_usage(rhi::TextureUsages::TEXTURE_BINDING),
                prism_render_graph::ImportedTexture {
                    texture: r.2,
                    default_view: r.3,
                    entry_state: rhi::TextureState::initial(),
                    exit_state: rhi::TextureState::initial(),
                    mip_levels: 1,
                    array_layers: 1,
                },
            )
        });
        let execution_table = recorder.execution_table.expect("semantic execution table");
        let execution_table_buffer = import(
            &mut graph,
            "openpbr-execution-table",
            execution_table.id,
            execution_table.size_bytes,
        );
        let evaluator_config = recorder
            .evaluator_config
            .expect("semantic evaluator config");
        let evaluator_config_buffer = graph.import_buffer(
            "openpbr-config",
            BufferDesc::new(evaluator_config.size_bytes, BufferUsages::UNIFORM),
            ImportedBuffer {
                buffer: evaluator_config.id,
                entry_state: BufferState::initial(),
            },
        );
        let lobe_budget_binding = recorder.lobe_sample_budget.expect("semantic lobe budget");
        let lobe_sample_budget_buffer = graph.import_buffer(
            "openpbr-lobe-budget",
            BufferDesc::new(lobe_budget_binding.size_bytes, BufferUsages::UNIFORM),
            ImportedBuffer {
                buffer: lobe_budget_binding.id,
                entry_state: BufferState::initial(),
            },
        );
        let evaluation_buffer = import(
            &mut graph,
            "openpbr-output",
            evaluation_output.id,
            evaluation_output.size_bytes,
        );
        let surface_buffer = import(
            &mut graph,
            "openpbr-surfaces",
            surfaces_buffer,
            (expected.len() * 80) as u64,
        );
        let candidate_params_buffer = graph.import_buffer(
            "openpbr-candidate-params",
            BufferDesc::new(32, BufferUsages::UNIFORM),
            ImportedBuffer {
                buffer: params_buffer,
                entry_state: BufferState::initial(),
            },
        );
        let mut candidate_buffer = import(
            &mut graph,
            "openpbr-candidates",
            candidates_buffer,
            (expected.len() * core::mem::size_of::<LightingGiCandidateInput>()) as u64,
        );
        let trace_recorder = recorder.clone();
        let trace_hit_output = std::rc::Rc::new(std::cell::Cell::new(None));
        let trace_hit_output_for_setup = std::rc::Rc::clone(&trace_hit_output);
        let trace_pass = graph
            .try_add_pass_with_dependencies(
                "openpbr-trace",
                PassKind::Compute,
                PassFlags::SIDE_EFFECT,
                Vec::new(),
                move |builder| {
                    builder.read_storage_buffer(nodes);
                    builder.read_storage_buffer(triangles);
                    builder.read_storage_buffer(attributes);
                    builder.read_storage_buffer(ray_buffer);
                    trace_hit_output_for_setup.set(Some(builder.write_storage_buffer(hit_buffer)));
                    move |context| trace_recorder.record_graph(context)
                },
            )
            .expect("semantic trace pass fits evaluator graph");
        let hit_buffer = trace_hit_output.get().expect("semantic trace output");
        let evaluator_recorder = recorder.clone();
        let evaluated_output = std::rc::Rc::new(std::cell::Cell::new(None));
        let evaluated_output_for_setup = std::rc::Rc::clone(&evaluated_output);
        let evaluator_pass = graph
            .try_add_pass_with_dependencies(
                "openpbr-evaluator",
                PassKind::Compute,
                PassFlags::SIDE_EFFECT,
                vec![trace_pass],
                move |builder| {
                    builder.read_storage_buffer(hit_buffer);
                    builder.read_storage_buffer(execution_table_buffer);
                    builder.read_uniform(evaluator_config_buffer);
                    builder.read_uniform(lobe_sample_budget_buffer);
                    builder.read_storage_buffer(header_buffer);
                    builder.read_storage_buffer(parameter_buffer);
                    builder.read_storage_buffer(texture_buffer);
                    if let Some((pages, config)) = layer_vt_buffers {
                        builder.read_storage_buffer(pages);
                        builder.read_storage_buffer(config);
                    }
                    if let Some(atlas) = layer_atlas {
                        builder.read_texture(atlas);
                    }
                    evaluated_output_for_setup
                        .set(Some(builder.write_storage_buffer(evaluation_buffer)));
                    move |context| evaluator_recorder.record_evaluator_graph(context)
                },
            )
            .expect("semantic evaluator pass fits graph");
        let evaluation_buffer = evaluated_output.get().expect("semantic evaluator output");
        let candidate_recorder = recorder;
        graph
            .try_add_pass_with_dependencies(
                "openpbr-candidate-build",
                PassKind::Compute,
                PassFlags::SIDE_EFFECT,
                vec![evaluator_pass],
                move |builder| {
                    builder.read_storage_buffer(ray_buffer);
                    builder.read_storage_buffer(hit_buffer);
                    builder.read_storage_buffer(triangles);
                    builder.read_storage_buffer(attributes);
                    builder.read_storage_buffer(surface_buffer);
                    builder.read_uniform(candidate_params_buffer);
                    builder.read_storage_buffer(evaluation_buffer);
                    candidate_buffer = builder.write_storage_buffer(candidate_buffer);
                    move |context| candidate_recorder.record_candidate_graph(context)
                },
            )
            .expect("semantic candidate pass fits graph");
        let recorded = graph.execute(device.as_ref(), &queue).unwrap();
        let bytes = queue
            .read_buffer(
                evaluation_output.id,
                expected.len() as u64
                    * core::mem::size_of::<NativeGiMaterialEvaluationRecord>() as u64,
            )
            .expect("OpenPBR evaluator readback must complete");
        let results = bytemuck::cast_slice::<u8, NativeGiMaterialEvaluationRecord>(&bytes);
        assert_eq!(results.len(), expected.len());
        if hit_geometry.is_some() {
            let hit_bytes = queue
                .read_buffer(hits, (rays.len() * HIT_WORDS * 4) as u64)
                .unwrap();
            let hit_words: &[u32] = bytemuck::cast_slice(&hit_bytes);
            let reference = trace_reference(&scene, &rays).unwrap();
            for (index, hit) in reference.iter().enumerate() {
                assert!(hit.hit);
                let base = index * HIT_WORDS;
                assert_eq!(hit_words[base], 1, "geometry probe trace {index} must hit");
                for (offset, expected) in [(30, hit.position), (33, hit.geometry_normal)] {
                    for (axis, expected) in expected.into_iter().enumerate() {
                        let actual = f32::from_bits(hit_words[base + offset + axis]);
                        assert!(
                            (actual - expected).abs() < 1.0e-5,
                            "geometry probe {index}/{offset}/{axis}: {actual} != {expected}"
                        );
                    }
                }
            }
        }
        for (index, (result, expected)) in results.iter().zip(expected.iter()).enumerate() {
            if scene_probe.is_some_and(|probe| {
                probe.corruption.is_some() || probe.coverage.is_some_and(|c| c.visibility != 1.0)
            }) {
                assert_eq!(
                    result.valid, 0,
                    "invalid or uncovered hit must not evaluate"
                );
                assert_eq!(result.response_rgb, [0.0; 3]);
                continue;
            }
            result.validate().unwrap_or_else(|error| {
                panic!("GPU semantic variant {index} must be valid: {error:?}, {result:?}")
            });
            assert_eq!(result.material_index, index as u32);
            assert_eq!(result.execution_permutation_low, index as u32);
            for (actual, expected) in result.response_rgb.into_iter().zip(expected) {
                assert!(
                    (actual - expected).abs() < 2.0e-3,
                    "variant {index}: {actual} != {expected}"
                );
            }
        }
        let candidate_bytes = queue
            .read_buffer(
                candidates_buffer,
                expected.len() as u64 * core::mem::size_of::<LightingGiCandidateInput>() as u64,
            )
            .expect("OpenPBR evaluator-to-candidate readback must complete");
        let readback = bytemuck::cast_slice::<u8, LightingGiCandidateInput>(&candidate_bytes);
        assert_eq!(readback.len(), expected.len());
        let candidates = readback.to_vec();
        for (index, (candidate, expected)) in candidates.iter().zip(expected.iter()).enumerate() {
            if scene_probe.is_some_and(|probe| {
                probe.corruption.is_some() || probe.coverage.is_some_and(|c| c.visibility != 1.0)
            }) {
                assert_eq!(
                    candidate.visibility,
                    scene_probe
                        .and_then(|probe| probe.coverage)
                        .map_or(-1.0, |c| c.visibility),
                    "uncovered geometry is a miss; invalid material remains blocking"
                );
                assert_eq!(candidate.radiance, [0.0; 3]);
                continue;
            }
            assert_eq!(candidate.visibility, 1.0, "candidate {index} must be valid");
            for (actual, expected) in candidate.radiance.into_iter().zip(expected) {
                assert!(
                    (actual - expected).abs() < 2.0e-3,
                    "candidate {index}: {actual} != {expected}"
                );
            }
        }
        recorded.release(device.as_ref());
        drop(pass);
        device.destroy_buffer(hits);
        for buffer in [
            headers_buffer,
            parameters_buffer,
            texture_rows_buffer,
            plans_buffer,
            programs_buffer,
            lobe_sample_budget,
            surfaces_buffer,
            params_buffer,
            radiance_buffer,
            candidates_buffer,
        ] {
            device.destroy_buffer(buffer);
        }
        if let Some((pages, config, atlas, view, sampler, lease)) = vt_resources {
            drop(lease);
            device.destroy_buffer(pages);
            device.destroy_buffer(config);
            device.destroy_texture_view(view);
            device.destroy_texture(atlas);
            device.destroy_sampler(sampler);
        }
        candidates
    }

    #[test]
    fn graph_bind_group_descriptors_preserve_ray_hit_abi_resource_order_and_ranges() {
        let (device, queue) = descriptor_device();
        let mut trace = LightingTraceGpu::new(device.clone());
        let (scene, ray, _) = candidate_fixture();
        // Distinct, padded ranges expose swapped resources and size indices.
        let sizes = [192, 144, 176, 224, 208];
        let buffers = sizes.map(|size| {
            device.create_buffer(&BufferDescriptor::new(
                size,
                BufferUsages::STORAGE | BufferUsages::UNIFORM,
            ))
        });
        let [hits, radiance, surfaces, params, candidates] = buffers;
        let recorder = trace
            .prepare_graph(
                &queue,
                &BorrowedPackedTraceScene::from(&scene),
                &[ray],
                hits,
                sizes[0],
                Some(LightingGiCandidateTarget {
                    candidates,
                    candidates_size_bytes: sizes[4],
                    radiance,
                    radiance_size_bytes: sizes[1],
                    surfaces,
                    surfaces_size_bytes: sizes[2],
                    params,
                    params_size_bytes: sizes[3],
                    surface_count: 1,
                    rays_per_surface: 1,
                }),
            )
            .unwrap();
        let scene_buffer = trace.scene_buffer.unwrap();
        let scene_layout = trace.scene_layout.unwrap();
        let [_, triangles, attributes] = scene_layout.ranges;
        let rays = trace.upload.rays.unwrap();
        let groups = device.groups.lock().unwrap();
        assert_eq!(groups.len(), 2);
        for (group, layout, label, expected) in [
            (
                &groups[0],
                trace.packed_layout,
                "lighting-trace-gpu-graph-resources",
                vec![
                    (0, scene_buffer.id, 0, scene_buffer.capacity_bytes),
                    (3, rays.id, 0, rays.capacity_bytes),
                    (4, hits, 0, sizes[0]),
                ],
            ),
            (
                &groups[1],
                trace.candidate_layout,
                "lighting-gi-candidate-build-bind-group",
                vec![
                    (0, rays.id, 0, rays.capacity_bytes),
                    (1, hits, 0, sizes[0]),
                    (2, scene_buffer.id, triangles.offset, triangles.size),
                    (3, scene_buffer.id, attributes.offset, attributes.size),
                    (4, radiance, 0, sizes[1]),
                    (5, surfaces, 0, sizes[2]),
                    (6, params, 0, sizes[3]),
                    (7, candidates, 0, sizes[4]),
                ],
            ),
        ] {
            assert_eq!(group.label.as_deref(), Some(label));
            assert_eq!(group.layout, Some(layout));
            assert!(group.has_unique_bindings());
            let entries: Vec<_> = expected
                .into_iter()
                .map(|(binding, buffer, offset, size)| rhi::BindGroupEntry {
                    binding,
                    resource: rhi::BindingResource::Buffer {
                        buffer,
                        offset,
                        size: Some(size),
                    },
                })
                .collect();
            assert_eq!(group.entries, entries);
        }
        drop(groups);
        drop(recorder);
        drop(trace);
        for buffer in buffers {
            device.destroy_buffer(buffer);
        }
        assert_eq!(device.inner.live_resource_count(), 0);
    }

    fn candidate_fixture() -> (PackedTraceScene, TraceRay, TraceHit) {
        use prism_render_architecture::ray_scene::{
            Bvh, RayHitAttributeRecord, RayHitIdentity, Triangle,
        };
        let bvh = Bvh::build(&[Triangle::new(
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [0.0, 1.0, -1.0],
            19,
        )]);
        let packed_bvh = GpuBvhBuffers::from_bvh(&bvh)
            .with_hit_attributes(vec![RayHitAttributeRecord::new(
                RayHitIdentity::new(3, 19, 7).with_material_proof(5, 17, 23, [1, 2, 3, 4, 5]),
                [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                [[0.0, 0.0, 1.0]; 3],
            )])
            .expect("valid hit attributes");
        let packed = PackedTraceScene::from(&packed_bvh);
        let ray = TraceRay {
            origin: [0.0, 0.0, 0.0],
            t_min: 0.0,
            direction: [0.0, 0.0, -1.0],
            t_max: 10.0,
            direction_pdf: 0.25,
            selection_u01: 0.5,
            differentials: None,
        };
        let hit = TraceHit {
            hit: true,
            primitive: 19,
            triangle_index: 0,
            instance_id: 3,
            geometry_id: 19,
            material_index: 5,
            material_generation: 7,
            material_revision: 17,
            material_epoch: 23,
            execution_binding: [1, 2, 3, 4, 5],
            uv: [0.25, 0.5],
            shading_normal: [0.0, 0.0, 1.0],
            position: [0.0, 0.0, -1.0],
            geometry_normal: [0.0, 0.0, 1.0],
            uv_differentials: None,
            tangent: [1.0, 0.0, 0.0, 1.0],
            t: 1.0,
            u: 0.25,
            v: 0.5,
        };
        (packed, ray, hit)
    }

    fn candidate_inputs() -> (Vec<LightingSurfaceInput>, Vec<u64>, Vec<[f32; 3]>) {
        (
            vec![LightingSurfaceInput {
                position: [0.0; 3],
                normal: [0.0, 0.0, -1.0],
                albedo: [0.8, 0.5, 0.25],
                ambient: [0.0; 3],
            }],
            vec![42],
            vec![[4.0, 2.0, 1.0]],
        )
    }

    fn packed_scene_with_attributes(packed: &GpuBvhBuffers) -> PackedTraceScene {
        let attributes = packed
            .triangles
            .chunks_exact(TRIANGLE_WORDS)
            .map(|triangle| {
                let a = vec3(triangle, 0);
                let b = vec3(triangle, 3);
                let c = vec3(triangle, 6);
                let normal = normalize(cross(sub(b, a), sub(c, a)));
                RayHitAttributeRecord::new(
                    prism_render_architecture::ray_scene::RayHitIdentity::new(1, triangle[9], 7)
                        .with_material_proof(5, 17, 23, [1, 2, 3, 4, 5]),
                    [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                    [normal; 3],
                )
            })
            .collect();
        PackedTraceScene::from(
            &packed
                .clone()
                .with_hit_attributes(attributes)
                .expect("test attributes match packed triangles"),
        )
    }

    #[test]
    fn gi_candidate_reference_hit_uses_solid_angle_lambert_integrand_and_geometric_normal() {
        let (scene, ray, hit) = candidate_fixture();
        let (surfaces, ids, radiance) = candidate_inputs();
        let batches =
            build_gi_candidates_reference(&scene, &[ray], &[hit], &surfaces, &ids, 7, &radiance)
                .unwrap();
        let candidate = batches[0][0];
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].len(), 1);
        assert_eq!(candidate.source_pdf, 0.25);
        assert_eq!(candidate.position, [0.0, 0.0, -1.0]);
        assert_eq!(candidate.normal, [0.0, 0.0, 1.0]);
        assert_eq!(candidate.radiance, radiance[0]);
        let expected =
            (0.8 * 4.0 * 0.2126 + 0.5 * 2.0 * 0.7152 + 0.25 * 1.0 * 0.0722) / core::f32::consts::PI;
        assert!((candidate.target_pdf - expected).abs() < 1.0e-6);
        assert_eq!(candidate.visibility, 1.0);
    }

    #[test]
    fn gi_candidate_reference_miss_remains_a_zero_target_proposal() {
        let (scene, ray, _) = candidate_fixture();
        let (surfaces, ids, radiance) = candidate_inputs();
        let batches = build_gi_candidates_reference(
            &scene,
            &[ray],
            &[TraceHit::MISS],
            &surfaces,
            &ids,
            7,
            &radiance,
        )
        .unwrap();
        assert_eq!(batches[0].len(), 1, "N includes missed proposals");
        assert_eq!(batches[0][0].source_pdf, ray.direction_pdf);
        assert_eq!(batches[0][0].target_pdf, 0.0);
        assert_eq!(batches[0][0].visibility, 0.0);
    }

    #[test]
    fn gi_candidate_reference_zero_contribution_hit_remains_in_the_proposal_batch() {
        let (scene, ray, hit) = candidate_fixture();
        let (mut surfaces, ids, radiance) = candidate_inputs();
        surfaces[0].albedo = [0.0; 3];
        let batches =
            build_gi_candidates_reference(&scene, &[ray], &[hit], &surfaces, &ids, 7, &radiance)
                .unwrap();
        assert_eq!(batches[0].len(), 1, "N includes zero-contribution hits");
        assert_eq!(batches[0][0].source_pdf, ray.direction_pdf);
        assert_eq!(batches[0][0].target_pdf, 0.0);
        assert_eq!(batches[0][0].radiance, radiance[0]);
    }

    #[test]
    fn gi_candidate_reference_hash_is_deterministic_and_keyed_by_frame_surface_ray() {
        let (scene, ray, hit) = candidate_fixture();
        let (surfaces, ids, radiance) = candidate_inputs();
        let run = |frame| {
            build_gi_candidates_reference(&scene, &[ray], &[hit], &surfaces, &ids, frame, &radiance)
                .unwrap()[0][0]
                .selection_u01
        };
        let a = run(7);
        assert_eq!(a, run(7));
        assert!((0.0..1.0).contains(&a));
        assert_ne!(a, run(8));
        let other_surface =
            build_gi_candidates_reference(&scene, &[ray], &[hit], &surfaces, &[43], 7, &radiance)
                .unwrap()[0][0]
                .selection_u01;
        assert_ne!(a, other_surface);
        let mut second_ray = ray;
        second_ray.origin[0] = -0.2;
        let mut second_hit = hit;
        second_hit.u = 0.15;
        second_hit.uv = [second_hit.u, second_hit.v];
        second_hit.position[0] = second_ray.origin[0];
        let ray_indexed = build_gi_candidates_reference(
            &scene,
            &[ray, second_ray],
            &[hit, second_hit],
            &surfaces,
            &ids,
            7,
            &radiance,
        )
        .unwrap();
        assert_ne!(
            ray_indexed[0][0].selection_u01,
            ray_indexed[0][1].selection_u01
        );
    }

    #[test]
    fn gi_candidate_reference_rejects_malformed_batches_pdf_indices_and_radiance() {
        let (scene, ray, hit) = candidate_fixture();
        let (surfaces, ids, radiance) = candidate_inputs();
        assert_eq!(
            build_gi_candidates_reference(&scene, &[], &[], &surfaces, &ids, 0, &radiance),
            Err(GiCandidateReferenceError::InvalidBatchShape)
        );
        let mut bad_ray = ray;
        bad_ray.direction_pdf = f32::NAN;
        assert_eq!(
            build_gi_candidates_reference(
                &scene,
                &[bad_ray],
                &[hit],
                &surfaces,
                &ids,
                0,
                &radiance
            ),
            Err(GiCandidateReferenceError::InvalidRay(0))
        );
        let mut bad_hit = hit;
        bad_hit.triangle_index = 3;
        assert_eq!(
            build_gi_candidates_reference(
                &scene,
                &[ray],
                &[bad_hit],
                &surfaces,
                &ids,
                0,
                &radiance
            ),
            Err(GiCandidateReferenceError::InvalidTriangleIndex(0))
        );
        assert_eq!(
            build_gi_candidates_reference(
                &scene,
                &[ray],
                &[hit],
                &surfaces,
                &ids,
                0,
                &[[f32::INFINITY, 0.0, 0.0]]
            ),
            Err(GiCandidateReferenceError::InvalidRadiance(0))
        );
    }

    fn fixture() -> (PackedTraceScene, Vec<TraceRay>) {
        // The production builder defaults to four primitives per leaf, so the
        // fixture explicitly forces a tree. These slanted triangles have
        // overlapping Z bounds across the split branches, and the center ray
        // intersects every triangle. Thus traversal must consider both
        // children while retaining the nearest result (primitive 17).
        let tris: Vec<_> = (0..8)
            .map(|i| {
                let z = -(i as f32);
                Triangle::new(
                    [-1.0, -1.0, z - 5.0],
                    [1.0, -1.0, z - 5.0],
                    [0.0, 1.0, z + 1.0],
                    if i == 0 { 17 } else { 29 + i as u32 },
                )
            })
            .collect();
        let bvh = Bvh::build_with(
            &tris,
            BvhBuildConfig {
                max_leaf_primitives: 1,
                ..BvhBuildConfig::default()
            },
        );
        let packed = prism_render_architecture::ray_scene::GpuBvhBuffers::from_bvh(&bvh);
        let rays = (0..65)
            .map(|i| TraceRay {
                origin: if i == 63 {
                    [10.0, 0.0, 2.0]
                } else {
                    [0.0, 0.0, 2.0]
                },
                t_min: 0.0,
                direction: [0.0, 0.0, -1.0],
                t_max: 10.0,
                direction_pdf: 1.0 / core::f32::consts::PI,
                selection_u01: 0.5,
                differentials: None,
            })
            .collect();
        (packed_scene_with_attributes(&packed), rays)
    }

    #[test]
    fn host_trace_preparation_generates_bounded_rays_and_rejects_duplicate_surface_ids() {
        use prism_render_architecture::ray_scene::{Bvh, Triangle};

        let instance = prism_render_driver_null::NullInstance::new();
        let adapter = instance
            .request_adapter(&rhi::RequestAdapterOptions::default())
            .unwrap();
        let (device, queue) = instance
            .create_device(&adapter, &rhi::DeviceDescriptor::default())
            .unwrap();
        let device = Arc::new(device);
        let trace_device: Arc<dyn RenderDevice + Send + Sync> = device.clone();
        let bvh = Bvh::build(&[Triangle::new(
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [0.0, 1.0, -1.0],
            7,
        )]);
        let input = crate::LightingTraceSceneInput::new(
            Arc::new(GpuBvhBuffers::from_bvh(&bvh)),
            vec![42],
            crate::LightingReceiverFootprints::Explicit(Arc::from([None])),
            2,
            0.001,
            10.0,
            Arc::from([crate::LightingTriangleRadiance {
                primitive_id: 7,
                rgb: [1.0, 1.0, 1.0],
            }]),
            1,
        );
        let surfaces = [crate::LightingSurfaceInput::default()];
        let mut state = LightingTraceState::default();
        let bad_radiance = crate::LightingTraceSceneInput::new(
            Arc::clone(&input.bvh),
            input.surface_ids.clone(),
            input.receiver_footprints.clone(),
            input.rays_per_surface,
            input.ray_epsilon,
            input.ray_tmax,
            Arc::from([]),
            input.radiance_revision,
        );
        assert!(state
            .prepare(
                Some(&bad_radiance),
                &surfaces,
                3,
                1,
                Arc::clone(&trace_device),
                &queue,
                None,
            )
            .is_none());
        assert_eq!(
            state.status(),
            TracePreparationStatus::Failed(TracePreparationError::RadianceCountMismatch {
                triangles: 1,
                radiance: 0,
            })
        );
        let recorder = state.prepare(
            Some(&input),
            &surfaces,
            3,
            1,
            Arc::clone(&trace_device),
            &queue,
            None,
        );
        assert!(recorder.is_some());
        assert_eq!(
            state.status(),
            TracePreparationStatus::Prepared {
                rays: 2,
                frame_index: 3
            }
        );
        let surface_id_capacity = state.implicit_slot().surface_id_scratch.capacity();
        assert!(state
            .prepare(
                Some(&input),
                &surfaces,
                4,
                1,
                Arc::clone(&trace_device),
                &queue,
                None,
            )
            .is_some());
        assert_eq!(state.implicit_slot().surface_id_scratch.capacity(), surface_id_capacity);

        let duplicate_ids = crate::LightingTraceSceneInput::new(
            Arc::clone(&input.bvh),
            vec![42, 42],
            crate::LightingReceiverFootprints::Explicit(Arc::from([None, None])),
            input.rays_per_surface,
            input.ray_epsilon,
            input.ray_tmax,
            Arc::clone(&input.outgoing_radiance),
            input.radiance_revision,
        );
        let two_surfaces = [
            crate::LightingSurfaceInput::default(),
            crate::LightingSurfaceInput::default(),
        ];
        assert!(state
            .prepare(
                Some(&duplicate_ids),
                &two_surfaces,
                4,
                1,
                trace_device,
                &queue,
                None,
            )
            .is_none());
        assert_eq!(
            state.status(),
            TracePreparationStatus::Failed(TracePreparationError::DuplicateSurfaceId(42))
        );
    }

    #[test]
    fn stable_arc_bvh_uploads_once_replacement_reuploads_and_device_generation_rebuilds() {
        use prism_render_architecture::ray_scene::{Bvh, Triangle};

        let instance = prism_render_driver_null::NullInstance::new();
        let adapter = instance
            .request_adapter(&rhi::RequestAdapterOptions::default())
            .unwrap();
        let (device, queue) = instance
            .create_device(&adapter, &rhi::DeviceDescriptor::default())
            .unwrap();
        let device = Arc::new(device);
        let trace_device: Arc<dyn RenderDevice + Send + Sync> = device.clone();
        let make_scene = |z: f32| {
            let bvh = Bvh::build(&[Triangle::new(
                [-1.0, -1.0, z],
                [1.0, -1.0, z],
                [0.0, 1.0, z],
                7,
            )]);
            crate::LightingTraceSceneInput::new(
                Arc::new(GpuBvhBuffers::from_bvh(&bvh)),
                vec![42],
                crate::LightingReceiverFootprints::Explicit(Arc::from([None])),
                1,
                0.001,
                10.0,
                Arc::from([crate::LightingTriangleRadiance {
                    primitive_id: 7,
                    rgb: [1.0, 1.0, 1.0],
                }]),
                1,
            )
        };
        let surface = [crate::LightingSurfaceInput::default()];
        let first_scene = make_scene(-1.0);
        let mut state = LightingTraceState::default();

        for frame_index in 0..3 {
            assert!(state
                .prepare(
                    Some(&first_scene),
                    &surface,
                    frame_index,
                    1,
                    Arc::clone(&trace_device),
                    &queue,
                    None,
                )
                .is_some());
        }
        assert_eq!(
            state
                .gpu
                .as_ref()
                .unwrap()
                .buffer_capacity_stats()
                .scene_uploads,
            1,
            "the same retained Arc scene must not be uploaded again each frame"
        );

        let replacement_scene = make_scene(-2.0);
        assert!(state
            .prepare(
                Some(&replacement_scene),
                &surface,
                3,
                1,
                Arc::clone(&trace_device),
                &queue,
                None,
            )
            .is_some());
        assert_eq!(
            state
                .gpu
                .as_ref()
                .unwrap()
                .buffer_capacity_stats()
                .scene_uploads,
            2,
            "a different Arc with different BVH contents must be uploaded"
        );

        assert!(state
            .prepare(
                Some(&replacement_scene),
                &surface,
                4,
                2,
                trace_device,
                &queue,
                None,
            )
            .is_some());
        assert_eq!(
            state
                .gpu
                .as_ref()
                .unwrap()
                .buffer_capacity_stats()
                .scene_uploads,
            1,
            "device-generation replacement creates fresh buffers and uploads the scene once"
        );
    }

    #[test]
    fn device_generation_change_reclaims_trace_resources_before_input_validation() {
        use prism_render_architecture::ray_scene::{Bvh, Triangle};

        let make_device = || {
            let instance = prism_render_driver_null::NullInstance::new();
            let adapter = instance
                .request_adapter(&rhi::RequestAdapterOptions::default())
                .unwrap();
            instance
                .create_device(&adapter, &rhi::DeviceDescriptor::default())
                .unwrap()
        };

        let (old_device, old_queue) = make_device();
        let old_device = Arc::new(old_device);
        let old_trace_device: Arc<dyn RenderDevice + Send + Sync> = old_device.clone();
        let bvh = Bvh::build(&[Triangle::new(
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [0.0, 1.0, -1.0],
            7,
        )]);
        let input = crate::LightingTraceSceneInput::new(
            Arc::new(GpuBvhBuffers::from_bvh(&bvh)),
            vec![42],
            crate::LightingReceiverFootprints::Explicit(Arc::from([None])),
            1,
            0.001,
            10.0,
            Arc::from([crate::LightingTriangleRadiance {
                primitive_id: 7,
                rgb: [1.0, 1.0, 1.0],
            }]),
            1,
        );
        let surfaces = [crate::LightingSurfaceInput::default()];
        let mut state = LightingTraceState::default();
        assert!(state
            .prepare(
                Some(&input),
                &surfaces,
                0,
                1,
                old_trace_device,
                &old_queue,
                None,
            )
            .is_some());
        assert!(old_device.live_resource_count() > 0);

        let (new_device, new_queue) = make_device();
        let new_device = Arc::new(new_device);
        let new_trace_device: Arc<dyn RenderDevice + Send + Sync> = new_device.clone();
        assert!(state
            .prepare(None, &[], 1, 2, new_trace_device, &new_queue, None)
            .is_none());
        assert_eq!(
            old_device.live_resource_count(),
            0,
            "device recovery must release the previous trace/candidate generation even when the current frame has no input"
        );
        assert_eq!(new_device.live_resource_count(), 0);
    }

    #[test]
    fn packed_reference_reports_stable_nearest_hits_and_misses() {
        let (scene, rays) = fixture();
        let node_count = scene.nodes.len() / NODE_WORDS;
        assert!(node_count >= 7, "fixture must contain internal BVH nodes");
        assert!(
            (0..node_count).any(|node| scene.nodes[node * NODE_WORDS + 8] == 0),
            "fixture must exercise internal-node traversal"
        );
        let result = trace_reference(&scene, &rays).unwrap();
        assert_eq!(result.len(), 65);
        assert!(result[..63]
            .iter()
            .all(|h| h.hit && h.primitive == 17 && h.t == 4.0));
        assert!(
            !result[63].hit,
            "misses remain explicit in the stable ray slot"
        );
        assert!(result[64].hit && result[64].primitive == 17 && result[64].t == 4.0);
    }

    #[test]
    fn malformed_packed_ranges_and_rays_are_rejected() {
        let (mut scene, _rays) = fixture();
        scene.nodes[7] = u32::MAX;
        assert_eq!(scene.validate(), Err(TraceGpuError::InvalidNode(0)));
        let (scene, mut rays) = fixture();
        rays[0].direction = [0.0; 3];
        assert_eq!(
            trace_reference(&scene, &rays),
            Err(TraceGpuError::InvalidRay(0))
        );
    }

    #[test]
    fn resident_capacity_growth_is_geometric_bounded_and_never_shrinks() {
        assert_eq!(grown_capacity(0, 12, 1024), 16);
        assert_eq!(grown_capacity(16, 16, 1024), 16);
        assert_eq!(grown_capacity(16, 17, 1024), 32);
        assert_eq!(grown_capacity(64, 32, 1024), 64);
        assert_eq!(grown_capacity(0, 65, 100), 65);
    }

    #[test]
    fn upload_byte_size_rejects_integer_overflow() {
        assert_eq!(
            byte_size(usize::MAX, 4),
            Err(TraceGpuError::BufferSizeOverflow)
        );
        assert_eq!(byte_size(16, 4), Ok(64));
    }

    #[test]
    fn graph_output_range_must_hold_every_packed_hit() {
        assert_eq!(
            validate_output_size(255, 256),
            Err(TraceGpuError::OutputBufferTooSmall)
        );
        assert_eq!(validate_output_size(256, 256), Ok(()));
        assert_eq!(validate_output_size(512, 256), Ok(()));
    }

    #[test]
    fn graph_dispatch_count_rounds_up_without_empty_dispatches() {
        assert_eq!(1_u32.div_ceil(WORKGROUP_SIZE), 1);
        assert_eq!(64_u32.div_ceil(WORKGROUP_SIZE), 1);
        assert_eq!(65_u32.div_ceil(WORKGROUP_SIZE), 2);
    }

    #[test]
    fn graph_prepare_rejects_short_output_and_records_on_null_graph() {
        let instance = prism_render_driver_null::NullInstance::new();
        let adapter = instance
            .request_adapter(&rhi::RequestAdapterOptions::default())
            .unwrap();
        let (device, queue) = instance
            .create_device(&adapter, &rhi::DeviceDescriptor::default())
            .unwrap();
        let device = Arc::new(device);
        let trace_device: Arc<dyn RenderDevice + Send + Sync> = device.clone();
        let (scene, rays) = fixture();
        let borrowed_scene = BorrowedPackedTraceScene::from(&scene);
        let required = (rays.len() * HIT_WORDS * 4) as u64;
        let output = device.create_buffer(&BufferDescriptor::new(
            required,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        ));
        let mut trace = LightingTraceGpu::new(trace_device);
        assert!(matches!(
            trace.prepare_graph(&queue, &borrowed_scene, &rays, output, required - 1, None),
            Err(TraceGpuError::OutputBufferTooSmall)
        ));
        let recorder = trace
            .prepare_graph(&queue, &borrowed_scene, &rays, output, required, None)
            .unwrap();
        let mut graph = RenderGraph::new(rhi::Extent3d::new_2d(1, 1));
        let nodes = graph.import_buffer(
            "trace-nodes",
            BufferDesc::new(recorder.nodes.size_bytes, BufferUsages::STORAGE),
            ImportedBuffer {
                buffer: recorder.nodes.id,
                entry_state: BufferState::initial(),
            },
        );
        let triangles = graph.import_buffer(
            "trace-triangles",
            BufferDesc::new(recorder.triangles.size_bytes, BufferUsages::STORAGE),
            ImportedBuffer {
                buffer: recorder.triangles.id,
                entry_state: BufferState::initial(),
            },
        );
        let attributes = graph.import_buffer(
            "trace-attributes",
            BufferDesc::new(recorder.attributes.size_bytes, BufferUsages::STORAGE),
            ImportedBuffer {
                buffer: recorder.attributes.id,
                entry_state: BufferState::initial(),
            },
        );
        let ray_buffer = graph.import_buffer(
            "trace-rays",
            BufferDesc::new(recorder.rays.size_bytes, BufferUsages::STORAGE),
            ImportedBuffer {
                buffer: recorder.rays.id,
                entry_state: BufferState::initial(),
            },
        );
        let hits = graph.import_buffer(
            "trace-hits",
            BufferDesc::new(required, BufferUsages::STORAGE | BufferUsages::COPY_SRC),
            ImportedBuffer {
                buffer: output,
                entry_state: BufferState::initial(),
            },
        );
        let graph_recorder = recorder.clone();
        graph.add_compute_pass("trace", PassFlags::SIDE_EFFECT, |builder| {
            builder.read_storage_buffer(nodes);
            builder.read_storage_buffer(triangles);
            builder.read_storage_buffer(attributes);
            builder.read_storage_buffer(ray_buffer);
            builder.write_storage_buffer(hits);
            move |context| graph_recorder.record_graph(context)
        });
        let recorded = graph.execute(device.as_ref(), &queue).unwrap();
        recorded.release(device.as_ref());
        drop(recorder);
        drop(trace);
        device.destroy_buffer(output);
    }

    #[test]
    fn hardware_candidate_build_matches_cpu_reference_for_hit_and_miss() {
        let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
            Ok(pair) => pair,
            Err(HardwareDeviceError::NoAdapter) => {
                assert!(
                    !require_hardware_gpu(),
                    "PRISM_REQUIRE_GPU=1 but no physical adapter was found"
                );
                eprintln!("SKIPPED candidate GPU parity: no adapter");
                return;
            }
            Err(HardwareDeviceError::NonHardware(evidence)) => {
                assert!(
                    !require_hardware_gpu(),
                    "PRISM_REQUIRE_GPU=1 requires physical GPU: {evidence}"
                );
                eprintln!("SKIPPED candidate GPU parity: {evidence}");
                return;
            }
            Err(HardwareDeviceError::Device(error)) => {
                panic!("hardware GPU device creation failed: {error}")
            }
        };
        let device = Arc::new(device);
        let trace_device: Arc<dyn RenderDevice + Send + Sync> = device.clone();
        let bvh = Bvh::build(&[Triangle::new(
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [0.0, 1.0, -1.0],
            19,
        )]);
        let scene = packed_scene_with_attributes(&GpuBvhBuffers::from_bvh(&bvh));
        let stable_id = 42_u64;
        let frame_index = 7_u64;
        let rays = [
            TraceRay {
                origin: [0.0, 0.0, 0.0],
                t_min: 0.001,
                direction: [0.0, 0.0, -1.0],
                t_max: 10.0,
                direction_pdf: 1.0 / core::f32::consts::PI,
                selection_u01: selection_hash(frame_index, stable_id, 0),
                differentials: None,
            },
            TraceRay {
                origin: [10.0, 0.0, 0.0],
                t_min: 0.001,
                direction: [0.0, 0.0, -1.0],
                t_max: 10.0,
                direction_pdf: 1.0 / core::f32::consts::PI,
                selection_u01: selection_hash(frame_index, stable_id, 1),
                differentials: None,
            },
        ];
        let surfaces = [LightingSurfaceInput {
            position: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, -1.0],
            albedo: [0.8, 0.5, 0.25],
            ambient: [0.0; 3],
        }];
        let outgoing = [[4.0, 2.0, 1.0]];
        let cpu_hits = trace_reference(&scene, &rays).unwrap();
        let expected = build_gi_candidates_reference(
            &scene,
            &rays,
            &cpu_hits,
            &surfaces,
            &[stable_id],
            frame_index,
            &outgoing,
        )
        .unwrap();
        let make_buffer = |size, usage| device.create_buffer(&BufferDescriptor::new(size, usage));
        let hits = make_buffer(
            2 * HIT_WORDS as u64 * 4,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let radiance = make_buffer(16, BufferUsages::STORAGE | BufferUsages::COPY_DST);
        let gpu_surfaces = make_buffer(80, BufferUsages::STORAGE | BufferUsages::COPY_DST);
        let params = make_buffer(32, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        let candidates = make_buffer(
            2 * core::mem::size_of::<LightingGiCandidateInput>() as u64,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        queue.write_buffer(
            radiance,
            0,
            bytemuck::cast_slice(&[[4.0_f32, 2.0, 1.0, 0.0]]),
        );
        let packed_surface = [
            [0.0_f32, 0.0, 0.0, 0.0],
            [0.0_f32, 0.0, -1.0, 0.0],
            [0.8_f32, 0.5, 0.25, 0.0],
            [0.0_f32; 4],
        ];
        let mut surface_words = bytemuck::cast_slice::<[f32; 4], u32>(&packed_surface).to_vec();
        surface_words.extend([0, 2, stable_id as u32, (stable_id >> 32) as u32]);
        queue.write_buffer(gpu_surfaces, 0, bytemuck::cast_slice(&surface_words));
        let params_words = [
            1_u32,
            0,
            0,
            2,
            0,
            frame_index as u32,
            (frame_index >> 32) as u32,
            1,
        ];
        queue.write_buffer(params, 0, bytemuck::cast_slice(&params_words));
        let target = LightingGiCandidateTarget {
            candidates,
            candidates_size_bytes: 2 * core::mem::size_of::<LightingGiCandidateInput>() as u64,
            surface_count: 1,
            rays_per_surface: 2,
            surfaces: gpu_surfaces,
            surfaces_size_bytes: 80,
            params,
            params_size_bytes: 32,
            radiance,
            radiance_size_bytes: 16,
        };
        let mut pass = LightingTraceGpu::new(trace_device);
        let undersized_target = LightingGiCandidateTarget {
            candidates_size_bytes: 0,
            ..target
        };
        assert!(matches!(
            pass.prepare_graph(
                &queue,
                &BorrowedPackedTraceScene::from(&scene),
                &rays,
                hits,
                2 * HIT_WORDS as u64 * 4,
                Some(undersized_target),
            ),
            Err(TraceGpuError::CandidateBufferTooSmall)
        ));
        let recorder = pass
            .prepare_graph(
                &queue,
                &BorrowedPackedTraceScene::from(&scene),
                &rays,
                hits,
                2 * HIT_WORDS as u64 * 4,
                Some(target),
            )
            .unwrap();
        let mut graph = RenderGraph::new(rhi::Extent3d::new_2d(1, 1));
        let nodes = graph.import_buffer(
            "trace-nodes",
            BufferDesc::new(recorder.nodes.size_bytes, BufferUsages::STORAGE),
            ImportedBuffer {
                buffer: recorder.nodes.id,
                entry_state: BufferState::initial(),
            },
        );
        let triangles = graph.import_buffer(
            "trace-triangles",
            BufferDesc::new(recorder.triangles.size_bytes, BufferUsages::STORAGE),
            ImportedBuffer {
                buffer: recorder.triangles.id,
                entry_state: BufferState::initial(),
            },
        );
        let attributes = graph.import_buffer(
            "trace-attributes",
            BufferDesc::new(recorder.attributes.size_bytes, BufferUsages::STORAGE),
            ImportedBuffer {
                buffer: recorder.attributes.id,
                entry_state: BufferState::initial(),
            },
        );
        let ray_buffer = graph.import_buffer(
            "trace-rays",
            BufferDesc::new(recorder.rays.size_bytes, BufferUsages::STORAGE),
            ImportedBuffer {
                buffer: recorder.rays.id,
                entry_state: BufferState::initial(),
            },
        );
        let mut hit_buffer = graph.import_buffer(
            "trace-hits",
            BufferDesc::new(recorder.hits.size_bytes, BufferUsages::STORAGE),
            ImportedBuffer {
                buffer: recorder.hits.id,
                entry_state: BufferState::initial(),
            },
        );
        let mut candidate_buffer = graph.import_buffer(
            "gi-candidates",
            BufferDesc::new(
                target.candidates_size_bytes,
                BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            ),
            ImportedBuffer {
                buffer: candidates,
                entry_state: BufferState::initial(),
            },
        );
        let radiance_buffer = graph.import_buffer(
            "gi-radiance",
            BufferDesc::new(16, BufferUsages::STORAGE),
            ImportedBuffer {
                buffer: radiance,
                entry_state: BufferState::initial(),
            },
        );
        let surface_buffer = graph.import_buffer(
            "gi-surfaces",
            BufferDesc::new(80, BufferUsages::STORAGE),
            ImportedBuffer {
                buffer: gpu_surfaces,
                entry_state: BufferState::initial(),
            },
        );
        let params_buffer = graph.import_buffer(
            "gi-params",
            BufferDesc::new(32, BufferUsages::UNIFORM),
            ImportedBuffer {
                buffer: params,
                entry_state: BufferState::initial(),
            },
        );
        let trace_recorder = recorder.clone();
        let trace_pass = graph
            .try_add_pass_with_dependencies(
                "trace",
                PassKind::Compute,
                PassFlags::SIDE_EFFECT,
                Vec::new(),
                |builder| {
                    builder.read_storage_buffer(nodes);
                    builder.read_storage_buffer(triangles);
                    builder.read_storage_buffer(attributes);
                    builder.read_storage_buffer(ray_buffer);
                    hit_buffer = builder.write_storage_buffer(hit_buffer);
                    move |context| trace_recorder.record_graph(context)
                },
            )
            .expect("trace pass fits the parity graph");
        let trace_hit_output = hit_buffer;
        graph
            .try_add_pass_with_dependencies(
                "candidate-build",
                PassKind::Compute,
                PassFlags::SIDE_EFFECT,
                vec![trace_pass],
                |builder| {
                    builder.read_storage_buffer(ray_buffer);
                    builder.read_storage_buffer(trace_hit_output);
                    builder.read_storage_buffer(triangles);
                    builder.read_storage_buffer(attributes);
                    builder.read_storage_buffer(radiance_buffer);
                    builder.read_storage_buffer(surface_buffer);
                    builder.read_uniform(params_buffer);
                    candidate_buffer = builder.write_storage_buffer(candidate_buffer);
                    let candidate_recorder = recorder.clone();
                    move |context| candidate_recorder.record_candidate_graph(context)
                },
            )
            .expect("candidate pass fits the parity graph");
        let recorded = graph.execute(device.as_ref(), &queue).unwrap();
        let hit_bytes = queue
            .read_buffer(hits, 2 * HIT_WORDS as u64 * 4)
            .expect("lighting candidate hit readback must complete");
        let hit_words: &[u32] = bytemuck::try_cast_slice(&hit_bytes).unwrap();
        assert_eq!(hit_words[0], 1, "first candidate ray must hit");
        assert_eq!(hit_words[HIT_WORDS], 0, "second candidate ray must miss");
        let bytes = queue
            .read_buffer(candidates, target.candidates_size_bytes)
            .expect("lighting candidate input readback must complete");
        let actual: &[LightingGiCandidateInput] = bytemuck::try_cast_slice(&bytes).unwrap();
        for (candidate_index, (actual, expected)) in actual.iter().zip(&expected[0]).enumerate() {
            let float_fields = actual
                .position
                .into_iter()
                .chain([actual.source_pdf])
                .chain(actual.normal)
                .chain([actual.target_pdf])
                .chain(actual.radiance)
                .chain([actual.selection_u01, actual.visibility]);
            let expected_fields = expected
                .position
                .into_iter()
                .chain([expected.source_pdf])
                .chain(expected.normal)
                .chain([expected.target_pdf])
                .chain(expected.radiance)
                .chain([expected.selection_u01, expected.visibility]);
            for (actual, expected) in float_fields.zip(expected_fields) {
                assert!(
                    (actual - expected).abs() <= 2.0e-5,
                    "candidate {candidate_index}: {actual} != {expected}; gpu={:?}, cpu={:?}",
                    actual,
                    expected
                );
            }
        }
        recorded.release(device.as_ref());
        drop(recorder);
        drop(pass);
        for buffer in [hits, radiance, gpu_surfaces, params, candidates] {
            device.destroy_buffer(buffer);
        }
    }

    #[test]
    fn hardware_wgsl_traversal_matches_cpu_across_workgroups() {
        let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
            Ok(pair) => pair,
            Err(HardwareDeviceError::NoAdapter) => {
                assert!(
                    !require_hardware_gpu(),
                    "PRISM_REQUIRE_GPU=1 but no physical adapter was found"
                );
                eprintln!("SKIPPED trace GPU parity: no adapter");
                return;
            }
            Err(HardwareDeviceError::NonHardware(evidence)) => {
                assert!(
                    !require_hardware_gpu(),
                    "PRISM_REQUIRE_GPU=1 requires physical GPU: {evidence}"
                );
                eprintln!("SKIPPED trace GPU parity: {evidence}");
                return;
            }
            Err(HardwareDeviceError::Device(e)) => {
                panic!("hardware GPU device creation failed: {e}")
            }
        };
        let device = Arc::new(device);
        let trace_device: Arc<dyn RenderDevice + Send + Sync> = device.clone();
        let (scene, rays) = fixture();
        let borrowed_scene = BorrowedPackedTraceScene::from(&scene);
        let expected = trace_reference(&scene, &rays).unwrap();
        let node_count = scene.nodes.len() / NODE_WORDS;
        assert!(node_count >= 7, "fixture must contain internal BVH nodes");
        assert!(
            (0..node_count).any(|node| scene.nodes[node * NODE_WORDS + 8] == 0),
            "fixture must exercise internal-node traversal"
        );
        let output = device.create_buffer(&BufferDescriptor::new(
            (rays.len() * HIT_WORDS * 4) as u64,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        ));
        let mut pass = LightingTraceGpu::new(trace_device);
        let recorder = pass
            .prepare_graph(
                &queue,
                &borrowed_scene,
                &rays,
                output,
                (rays.len() * HIT_WORDS * 4) as u64,
                None,
            )
            .unwrap();
        assert_eq!(
            recorder.hits.size_bytes,
            (rays.len() * HIT_WORDS * 4) as u64
        );
        let mut graph = RenderGraph::new(rhi::Extent3d::new_2d(1, 1));
        let nodes = graph.import_buffer(
            "trace-nodes",
            BufferDesc::new(recorder.nodes.size_bytes, BufferUsages::STORAGE),
            ImportedBuffer {
                buffer: recorder.nodes.id,
                entry_state: BufferState::initial(),
            },
        );
        let triangles = graph.import_buffer(
            "trace-triangles",
            BufferDesc::new(recorder.triangles.size_bytes, BufferUsages::STORAGE),
            ImportedBuffer {
                buffer: recorder.triangles.id,
                entry_state: BufferState::initial(),
            },
        );
        let attributes = graph.import_buffer(
            "trace-attributes",
            BufferDesc::new(recorder.attributes.size_bytes, BufferUsages::STORAGE),
            ImportedBuffer {
                buffer: recorder.attributes.id,
                entry_state: BufferState::initial(),
            },
        );
        let ray_buffer = graph.import_buffer(
            "trace-rays",
            BufferDesc::new(recorder.rays.size_bytes, BufferUsages::STORAGE),
            ImportedBuffer {
                buffer: recorder.rays.id,
                entry_state: BufferState::initial(),
            },
        );
        let hits = graph.import_buffer(
            "trace-hits",
            BufferDesc::new(
                recorder.hits.size_bytes,
                BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            ),
            ImportedBuffer {
                buffer: recorder.hits.id,
                entry_state: BufferState::initial(),
            },
        );
        let graph_recorder = recorder.clone();
        graph.add_compute_pass(
            "software-bvh-trace",
            PassFlags::SIDE_EFFECT,
            move |builder| {
                builder.read_storage_buffer(nodes);
                builder.read_storage_buffer(triangles);
                builder.read_storage_buffer(attributes);
                builder.read_storage_buffer(ray_buffer);
                builder.write_storage_buffer(hits);
                move |context| graph_recorder.record_graph(context)
            },
        );
        let recorded = graph.execute(device.as_ref(), &queue).unwrap();
        let bytes = queue
            .read_buffer(output, (rays.len() * HIT_WORDS * 4) as u64)
            .expect("lighting trace output readback must complete");
        let words: &[u32] = bytemuck::try_cast_slice(&bytes).unwrap();
        for (i, hit) in expected.iter().enumerate() {
            let b = i * HIT_WORDS;
            assert_eq!(words[b], u32::from(hit.hit), "ray {i} hit flag");
            assert_eq!(words[b + 1], hit.primitive, "ray {i} primitive");
            let expected_tuv = [hit.t, hit.u, hit.v];
            for (offset, expected_value) in expected_tuv.into_iter().enumerate() {
                assert!(
                    (f32::from_bits(words[b + 2 + offset]) - expected_value).abs() < 1e-5,
                    "ray {i} t/u/v word {}",
                    offset + 2
                );
            }
            assert_eq!(words[b + 5], hit.triangle_index, "ray {i} triangle index");
            if !hit.hit {
                assert_eq!(
                    &words[b + 30..b + HIT_WORDS],
                    &[0; HIT_WORDS - 30],
                    "ray {i} miss geometry must clear"
                );
                continue;
            }
            assert_eq!(words[b + 6], hit.instance_id, "ray {i} instance identity");
            assert_eq!(words[b + 7], hit.geometry_id, "ray {i} geometry identity");
            assert_eq!(words[b + 8], hit.material_index, "ray {i} material index");
            assert_eq!(
                words[b + 9],
                hit.material_generation,
                "ray {i} material generation"
            );
            assert_eq!(
                words[b + 10],
                hit.material_revision,
                "ray {i} material revision"
            );
            assert_eq!(
                words[b + 11],
                hit.material_epoch as u32,
                "ray {i} material epoch low"
            );
            assert_eq!(
                words[b + 12],
                (hit.material_epoch >> 32) as u32,
                "ray {i} material epoch high"
            );
            for (offset, expected_value) in hit.execution_binding.into_iter().enumerate() {
                assert_eq!(
                    words[b + 13 + offset],
                    expected_value,
                    "ray {i} execution binding word {offset}"
                );
            }
            for (offset, expected_value) in hit.uv.into_iter().enumerate() {
                assert!(
                    (f32::from_bits(words[b + 18 + offset]) - expected_value).abs() < 1e-5,
                    "ray {i} uv word {offset}"
                );
            }
            for (offset, expected_value) in hit.shading_normal.into_iter().enumerate() {
                assert!(
                    (f32::from_bits(words[b + 20 + offset]) - expected_value).abs() < 1e-5,
                    "ray {i} shading normal word {offset}"
                );
            }
            for (offset, expected_value) in hit.tangent.into_iter().enumerate() {
                assert!(
                    (f32::from_bits(words[b + 23 + offset]) - expected_value).abs() < 1e-5,
                    "ray {i} tangent word {offset}"
                );
            }
            for (start, expected) in [(30, hit.position), (33, hit.geometry_normal)] {
                for (offset, expected_value) in expected.into_iter().enumerate() {
                    assert!(
                        (f32::from_bits(words[b + start + offset]) - expected_value).abs() < 1e-5,
                        "ray {i} geometry word {}",
                        start + offset
                    );
                }
            }
        }
        recorded.release(device.as_ref());
        drop(recorder);
        drop(pass);
        device.destroy_buffer(output);
    }
}

#[cfg(test)]
mod light_tree_gpu_parity {
    //! The light-tree candidate traversal on a physical GPU, held against the
    //! CPU mirror in `prism_render_architecture::lighting::light_tree_gpu`.
    include!("../text/unit/light_tree_gpu_parity.rs");
}

/// The execution suffix carries this frame's shadow tables, so the producer
/// and the shader have to agree on the flag word and the block's size. These
/// pin that agreement without a GPU: the shader still skips the block, so the
/// only thing worth asserting today is that publishing one cannot be rejected.
#[cfg(test)]
mod shadow_suffix_tests {
    use super::*;
    use crate::lighting::ExtractedLightingInputs;
    use crate::shadow::{
        SHADOW_AREA_LAYER_BASE, SHADOW_POINT_LAYER_BASE, SHADOW_SPOT_LAYER_BASE,
        SHADOW_UNIFORM_BYTES, ShadowDirectional, ShadowFramePolicy,
    };

    fn active_plan() -> crate::shadow::ShadowFramePlan {
        ShadowFramePolicy::default().plan(
            [0.0, 0.0, 0.0].into(),
            &[ShadowDirectional {
                direction_to_light: [0.0, 1.0, 0.0].into(),
                cast_shadows: true,
            }],
        )
    }

    #[test]
    fn an_active_plan_publishes_the_block_after_the_area_rows() {
        let plan = active_plan();
        assert!(plan.is_active(), "fixture must fit one shadowed directional");
        let publication = shadow_publication(&plan);
        assert_eq!(publication.uniforms.len(), SHADOW_UNIFORM_BYTES);
        assert_eq!(publication.matrices.len(), super::incident_lighting::SHADOW_MATRIX_BYTES);
        assert_eq!(publication.layer_count, plan.layer_count);
        assert_eq!(publication.spot_base_layer, SHADOW_SPOT_LAYER_BASE);
        assert_eq!(publication.area_base_layer, SHADOW_AREA_LAYER_BASE);
        assert_eq!(publication.point_base_layer, SHADOW_POINT_LAYER_BASE);

        let inputs = ExtractedLightingInputs::default();
        let mut plain = Vec::new();
        NativeGiIncidentLighting::Analytic(&inputs)
            .append(&mut plain)
            .expect("the empty analytic publication is valid");
        let mut shadowed = Vec::new();
        NativeGiIncidentLighting::Analytic(&inputs)
            .append_with_shadow(&mut shadowed, Some(&publication), false)
            .expect("an active plan publishes a valid block");

        let rows = super::incident_lighting::suffix_words(0, 0, 0);
        assert_eq!(plain.len(), rows);
        assert_eq!(shadowed.len(), rows + super::incident_lighting::SHADOW_BLOCK_WORDS);
        // Everything before the flag word is shared, the flag is the only word
        // that differs, and the light rows are untouched.
        assert!(plain[..5] == shadowed[..5]);
        assert_eq!(plain[5], 0);
        assert_eq!(shadowed[5], 1);
        assert!(plain[6..] == shadowed[6..rows]);

        let block = super::incident_lighting::read_shadow_block(&shadowed)
            .expect("the published block reads back");
        assert_eq!(block.layer_count, plan.layer_count);
        assert_eq!(block.uniform_bytes(), publication.uniforms.to_vec());
        assert_eq!(block.matrix_bytes(), publication.matrices.to_vec());
    }

    #[test]
    fn the_evaluator_accepts_the_flag_and_sizes_the_block_like_the_host() {
        let source = include_str!("shaders/native_gi_material_evaluator.wesl");
        let sizing = format!(
            "select(0u,{}u,(flags&1u)==1u)",
            super::incident_lighting::SHADOW_BLOCK_WORDS
        );
        assert!(
            source.contains(&sizing),
            "the shader must size the shadow block with the host's own word count ({sizing})"
        );
        assert!(
            source.contains("(flags&0xfffffffcu)!=0u"),
            "bit 0 (shadow block) and bit 1 (camera block) are announced; every bit above them stays reserved"
        );
        assert!(
            source.contains("words-base<24u+dc*8u+pc*20u+ac*28u+block_words"),
            "a publication that claims a block must actually carry it"
        );
    }
}
