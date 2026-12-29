//! GPU shading *resolve* compute entry point.
//!
//! This is the terminal stage of the visibility -> classify -> shade chain.
//! `material_classification.wesl` has already bucketed every covered pixel into
//! a per-response-bucket worklist (`work[class_offsets[class] + local]`)
//! and written the per-class indirect dispatch arguments.  This shader is
//! dispatched once per class with those indirect args; each invocation drains
//! one work item, reconstructs the surface, evaluates the lighting for its
//! class and stores linear HDR radiance into the `scene_color` storage texture.
//!
//! The heavy lifting lives in cohesive imported libraries so this entry point
//! stays a thin orchestrator that mirrors the CPU golden reference
//! `prism_render_shading::resolve::resolve_pixel` branch-for-branch:
//!
//! * `surface.wesl`  - vertex fetch interpolation + barycentric decode.
//! * `brdf.wesl`     - GGX principled / clearcoat / toon / image-based lobes.
//! * `lighting.wesl` - analytic light ABI + sampling + SH probe helpers.
//! * `material.wesl` - material header + surface-parameter ABI.
//! * `gpu_scene.wesl`- stable per-instance scene record.
//!
//! Every table read is guarded twice: once against the logical count carried by
//! the owning header, and once against the physical `arrayLength` of the bound
//! storage buffer, so a stale or malformed id can never sample a neighbour's
//! rows.  Generations are validated end-to-end (scene -> geometry -> material)
//! exactly like the CPU reference before any shading math runs.

import prism_render_scene::shaders::surface::{
    RenderShadingGeometryHeader,
    GpuShadingVertex,
    GpuShadingPrimitive,
    SurfaceSampleGeometry,
    SHADING_GEOMETRY_FLAG_ACTIVE,
    surface_decode_barycentrics,
    interpolate_surface,
};
import prism_render_scene::shaders::brdf::{
    SurfaceSample,
    ShadingFrame,
    DirectLightSample,
    brdf_normalize_or,
    dielectric_f0,
    principled_direct,
    principled_direct_with,
    principled_direct_channels_with,
    principled_pre,
    stylized_direct,
    face_shadow_light_cosines,
    face_shadow_flip_u,
    evaluate_face_shadow,
};
import prism_render_scene::shaders::cloth::{
    cloth_direct,
};
import prism_render_scene::shaders::subsurface::{
    subsurface_direct,
};
import prism_render_scene::shaders::hair::{
    hair_direct,
};
import prism_render_scene::shaders::water::{
    water_direct,
};
import prism_render_scene::shaders::clearcoat::{
    clearcoat_direct,
};
import prism_render_scene::shaders::lighting::{
    DirectionalLight,
    PunctualLight,
    LightEnvironment,
    StylizedParams,
    LightSample,
    INV_PI,
    environment_has_image_based,
    sample_directional_light,
    sample_punctual_light,
    sh_irradiance,
    sh_radiance,
    env_brdf_approx,
};
import prism_render_scene::shaders::shadow::{
    directional_shadow_visibility,
    point_shadow_visibility,
    spot_shadow_visibility,
};
import prism_render_material::shaders::material::{
    PrismMaterialHeader,
    PrismMaterialTexture,
    PrismSurfaceParameters,
};
import prism_render_material::shaders::material_unpack::{
    prism_unpack_surface, prism_packed_word_count, prism_neutral_surface,
    PRISM_LOBE_SUBSURFACE, PRISM_SURFACE_MAX_WORDS
};
import prism_render_scene::shaders::gpu_scene::{
    GpuSceneInstance,
    GpuSceneTransform,
};
import prism_render_material::shaders::material_sample::{
    SampledMaterial,
    PRISM_MIN_SCREEN_AREA,
    material_is_normal_semantic,
    decode_tangent_normal,
    sampled_material_defaults,
    material_texture_record_is_valid,
    material_texture_dimensions,
    sample_texture_slot,
    fold_material_texel,
    prism_lod_in_range,
    prism_uv_gradients,
    prism_texture_lod,
};
import prism_render_scene::shaders::specular_aa::{
    SPEC_AA_SIGMA2,
    spec_aa_screen_space_variance,
};
import prism_render_scene::shaders::lobe_sampling::{
    ls_select_expensive_lobe_factors,
    LS_SEED_SALT,
};
import prism_render_scene::shaders::lobe_budget::{
    lb_expensive_lobe_limit,
};
import prism_render_scene::shaders::measured_lobe::{
    measured_direct,
    SEMANTIC_MEASURED_BRDF,
};
import prism_render_scene::shaders::dynamic::{
    apply_dynamic_channels,
};
import prism_render_scene::shaders::tangent::{
    TangentBasis,
    apply_tangent_space_normal,
};
import bevy_render::maths::affine3_to_square;

// `material_sample` folds bindless textures through a `binding_array`, so this
// merged module must enable the extension. WESL requires every `enable` to
// follow all `import`s.
@if(MATERIAL_BINDLESS) enable wgpu_binding_array;

// Scene-local adapter state. This deliberately stays outside the canonical
// material ABI: it describes how the current scene geometry addresses maps.
struct PrismMaterialSurfaceContext {
    generation: u32,
    uv_channel_mask: u32,
    padding: vec2<u32>,
    uv_matrix_x: vec4<f32>,
    uv_matrix_y: vec4<f32>,
    uv_translation: vec4<f32>,
}

@group(1) @binding(13) var<storage, read> material_surface_contexts: array<PrismMaterialSurfaceContext>;

fn shading_resolve_transform_uv(
    context: PrismMaterialSurfaceContext,
    uv: vec2<f32>,
) -> vec2<f32> {
    return vec2<f32>(
        dot(context.uv_matrix_x.xy, uv) + context.uv_translation.x,
        dot(context.uv_matrix_y.xy, uv) + context.uv_translation.y,
    );
}

fn shading_resolve_transform_gradient(
    context: PrismMaterialSurfaceContext,
    gradient: vec2<f32>,
) -> vec2<f32> {
    return vec2<f32>(
        dot(context.uv_matrix_x.xy, gradient),
        dot(context.uv_matrix_y.xy, gradient),
    );
}

fn shading_resolve_uses_uv1(
    context: PrismMaterialSurfaceContext,
    semantic: u32,
) -> bool {
    if semantic >= 32u {
        return true;
    }
    return (context.uv_channel_mask & (1u << semantic)) != 0u;
}

fn shading_resolve_vec3_is_finite(value: vec3<f32>) -> bool {
    return prism_lod_in_range(value.x)
        && prism_lod_in_range(value.y)
        && prism_lod_in_range(value.z);
}

fn shading_resolve_normal_footprint_is_finite(
    center: vec3<f32>,
    forward_x: vec3<f32>,
    forward_y: vec3<f32>,
    normal_scale: f32,
) -> bool {
    return shading_resolve_vec3_is_finite(center)
        && shading_resolve_vec3_is_finite(forward_x)
        && shading_resolve_vec3_is_finite(forward_y)
        && prism_lod_in_range(normal_scale);
}

// Zero gradients can mean either a constant UV on a valid triangle or the LOD
// helper's invalid-input fallback. Only the former is a valid zero footprint.
fn shading_resolve_normal_uv_footprint_is_valid(
    uv: array<vec2<f32>, 3>,
    screen: array<vec2<f32>, 3>,
    gradients: array<vec2<f32>, 2>,
) -> bool {
    for (var vertex = 0u; vertex < 3u; vertex = vertex + 1u) {
        if !prism_lod_in_range(uv[vertex].x)
            || !prism_lod_in_range(uv[vertex].y)
            || !prism_lod_in_range(screen[vertex].x)
            || !prism_lod_in_range(screen[vertex].y) {
            return false;
        }
    }
    let e1 = screen[1] - screen[0];
    let e2 = screen[2] - screen[0];
    let det = e1.x * e2.y - e1.y * e2.x;
    return prism_lod_in_range(det) && abs(det) > PRISM_MIN_SCREEN_AREA
        && prism_lod_in_range(gradients[0].x)
        && prism_lod_in_range(gradients[0].y)
        && prism_lod_in_range(gradients[1].x)
        && prism_lod_in_range(gradients[1].y);
}

// Offline alpha is already projected variance sigma^2 for this exact normal
// record/UV/LOD/scale. It is a fallback, never an extra term. In particular a
// valid flat realtime footprint must replace nonzero offline variance by zero.
fn shading_resolve_normal_variance(
    sampled: SampledMaterial,
    basis: TangentBasis,
    geometry_normal: vec3<f32>,
    normal_center_valid: bool,
    normal_footprint_valid: bool,
    normal_forward_x_tangent: vec3<f32>,
    normal_forward_y_tangent: vec3<f32>,
) -> f32 {
    if !sampled.has_normal_map || !normal_center_valid
        || !shading_resolve_vec3_is_finite(sampled.normal_tangent)
        || !shading_resolve_vec3_is_finite(basis.tangent)
        || !shading_resolve_vec3_is_finite(basis.bitangent)
        || !shading_resolve_vec3_is_finite(geometry_normal) {
        return 0.0;
    }
    let center = apply_tangent_space_normal(basis, geometry_normal, sampled.normal_tangent);
    if !shading_resolve_vec3_is_finite(center) {
        return 0.0;
    }
    let fallback = sampled.offline_normal_variance;
    if !normal_footprint_valid
        || !shading_resolve_vec3_is_finite(normal_forward_x_tangent)
        || !shading_resolve_vec3_is_finite(normal_forward_y_tangent) {
        return fallback;
    }
    let forward_x = apply_tangent_space_normal(basis, geometry_normal, normal_forward_x_tangent);
    let forward_y = apply_tangent_space_normal(basis, geometry_normal, normal_forward_y_tangent);
    if !shading_resolve_vec3_is_finite(forward_x)
        || !shading_resolve_vec3_is_finite(forward_y) {
        return fallback;
    }
    return spec_aa_screen_space_variance(forward_x - center, forward_y - center, SPEC_AA_SIGMA2);
}

// The render-startup linker replaces this exact seam with the finite registered
// response ABI and switch table. The embedded source keeps a type-correct,
// unreachable invalid implementation so shader/import tests can compile the
// builtin-only pipeline before any user package is installed.
// PRISM_REGISTERED_RESPONSE_BEGIN
fn registered_response(
    surface: SurfaceSample,
    frame: ShadingFrame,
    geometry: SurfaceSampleGeometry,
    parameters: PrismSurfaceParameters,
    header: PrismMaterialHeader,
    indirect: IndirectResult,
    view_position: vec3<f32>,
    pixel: vec2<u32>,
    screen_size: vec2<u32>,
    frame_index: u32,
    program_id: u32,
    permutation_low: u32,
    permutation_high: u32,
) -> ResponseOutput {
    var invalid: ResponseOutput;
    // Encode the unlinked seam as a quiet NaN. The response admission guard
    // below rejects it before any response plane or scene output is published.
    invalid.words = array<f32, 16>(
        bitcast<f32>(0x7fc00000u), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    );
    return invalid;
}
// PRISM_REGISTERED_RESPONSE_END

// Sentinel packed into the visibility targets for uncovered pixels. Matches
// `VisibilityPixel::is_valid` on the CPU side.
const VISIBILITY_BACKGROUND: u32 = 0xffffffffu;

// Response kinds mirror the generated execution program rows.
const RESPONSE_LIT: u32 = 0u;
const RESPONSE_NPR: u32 = 1u;
const RESPONSE_UNLIT: u32 = 2u;
const RESPONSE_REGISTERED: u32 = 3u;

// Semantic tag (mirrors `material_sample.wesl`) marking the baked face
// shadow SDF map so the toon integrator can find it by scanning the
// material's texture rows.
const SEMANTIC_FACE_SDF: u32 = 8u;
// `GpuMaterialHeader.feature_flags` bit (mirrors
// `MaterialFeatureFlags::FACE_SHADOW`, 1 << 6) gating the face-shadow lobe.
const MATERIAL_FEATURE_FACE_SHADOW: u32 = 64u;

// Immediate (push-constant) block. Mirrors `GpuShadingResolveParams` in
// `shading/resolve/abi.rs` (32 bytes; the trailing vec4 is 16-byte aligned).
struct ResolveParams {
    shading_class: u32,
    width: u32,
    height: u32,
    // Packed feature bits; see the `RESOLVE_FLAG_*` masks. Bit 0 folds the
    // screen-space GTAO multiply below; bit 1 selects the prefiltered
    // image-based specular path over the low-frequency SH-radiance fallback.
    flags: u32,
    view_position: vec4<f32>,
    // §17.4 single-lobe sampling: the tier's deterministic lobe budget
    // (`LOBE_SAMPLING_NO_LOBE` = evaluate everything) and the frame index that
    // decorrelates the blue-noise draw across frames for TAA.
    max_full_lobes: u32,
    frame_index: u32,
}

// `ResolveParams.flags` masks, mirroring `RESOLVE_FLAG_*` in `resolve/abi.rs`.
// Bit 0 gates the screen-space GTAO fold; bit 1 signals that the prefiltered
// environment cube plus DFG table are resident so the resolve can sample the
// real specular reflection instead of the SH-radiance approximation.
const RESOLVE_FLAG_GTAO: u32 = 1u;
const RESOLVE_FLAG_IBL_SPECULAR: u32 = 2u;

// One compacted work item. Mirrors `ShadingWorkItem` (32 bytes) and the
// `WorkItem` produced by `material_classification.wesl`.
struct WorkItem {
    pixel_index: u32,
    material_index: u32,
    shading_class: u32,
    response_kind: u32,
    flags: u32,
    right_shading_class: u32,
    right_response_kind: u32,
    response_meta: u32,
}

struct CompositionControl {
    mask: f32,
    channels: u32,
    shared_alpha: f32,
    alpha_rule: u32,
}

struct ResponseBucket {
    execution_family: u32,
    program_id: u32,
    render_phase: u32,
    reserved: u32,
}

// Structured response ABI. The CPU/GPU composition path stores five RGB
// channels consecutively followed by shared alpha in a 64-byte record.
struct ResponseOutput {
    words: array<f32, 16>,
}

// Current + previous frame view-projection matrices for motion-vector output.
// Mirrors `MotionMatrices` in `resolve/motion.rs` (128 bytes: two column-major
// mat4x4<f32>).
struct MotionMatrices {
    clip_from_world: mat4x4<f32>,
    previous_clip_from_world: mat4x4<f32>,
}

// --- group 0: visibility inputs + HDR output ---
@group(0) @binding(0) var visibility_ids: texture_2d<u32>;
@group(0) @binding(1) var visibility_metadata: texture_2d<u32>;
@group(0) @binding(2) var scene_color: texture_storage_2d<rgba16float, write>;
// Screen-space GTAO visibility (1 = unoccluded) in `.x`; a 1x1 white fallback
// is bound when GTAO is disabled so this multiply is a no-op.
@group(0) @binding(3) var gtao_ao: texture_2d<f32>;
// GGX-prefiltered environment radiance cube (one mip per roughness level) plus
// its trilinear clamp sampler. Sampled along the reflection vector at a
// roughness-selected LOD when `RESOLVE_FLAG_IBL_SPECULAR` is set. When no probe
// is resident the global fallback cube is bound and the flag stays clear, so
// these are never read on that path.
@group(0) @binding(4) var prefiltered_env: texture_cube<f32>;
@group(0) @binding(5) var prefiltered_sampler: sampler;
// Split-sum environment BRDF ("DFG") table indexed by `(n_dot_v, roughness)`
// in `.xy` = `(scale, bias)`, plus its linear clamp sampler.
@group(0) @binding(6) var dfg_lut: texture_2d<f32>;
@group(0) @binding(7) var dfg_sampler: sampler;
// SSR energy-conservation exports (always bound; written every covered pixel).
// ssr_env_specular = the IBL specular radiance this resolve folded into
// scene_color at this pixel, so the SSR composite can subtract it before
// substituting the screen-space reflection. ssr_spec_weight = the split-sum
// environment-BRDF weight (f0 * dfg.x + dfg.y) * occlusion used for that
// specular, so the composite weights the SSR reflection by the identical
// Fresnel/DFG factor. Both are full-resolution rgba16float; .a is unused.
@group(0) @binding(8) var ssr_env_specular: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var ssr_spec_weight: texture_storage_2d<rgba16float, write>;
// Per-pixel motion-vector G-buffer (rg16float): this frame's screen-space
// displacement `cur_uv - prev_uv` in [0,1] UV, capturing *both* camera and
// per-object motion (object motion enters through `scene_previous_transforms`).
// Consumed by `ssr_temporal.wesl` (and later TAA) to reproject history along
// true surface motion instead of camera-only reprojection, which kills the
// ghosting dynamic geometry otherwise leaves in the accumulated reflection.
@group(0) @binding(10) var motion_vectors: texture_storage_2d<rg16float, write>;
// Current + previous view-projection used to project `world_cur`/`world_prev`
// into clip space for the motion vector. A 128-byte uniform block (two mat4x4)
// rather than the 32-byte `var<immediate>` push-constant, which has no room.
@group(0) @binding(11) var<uniform> motion_matrices: MotionMatrices;
// Screen-space GI exports written every covered pixel, consumed by the SSGI
// trace + composite. ssgi_ambient = the pre-albedo diffuse *irradiance* the
// hemisphere gather blends misses toward (so SSGI never darkens the ambient).
// ssgi_albedo = the Lambertian albedo (`base_color * (1 - metallic)`) the
// composite multiplies the pre-albedo SSGI radiance by before blending it over
// the IBL diffuse under the pass's confidence.
@group(0) @binding(12) var ssgi_ambient: texture_storage_2d<rgba16float, write>;
@group(0) @binding(13) var ssgi_albedo: texture_storage_2d<rgba16float, write>;
// 14: world-space ReSTIR direct-light export (write-only rgba16float). The
// raw cosine-weighted punctual *irradiance* this pixel received from its
// froxel's clustered punctual lights (no 1/pi, Fresnel or albedo), in the
// same units as the ReSTIR resolve's `gi_out`. The world_restir composite
// SUBTRACTS it before folding in the reservoir estimate, an
// energy-conserving substitution rather than a double-counting add. Always
// bound because the resolve writes it every pixel.
@group(0) @binding(14) var world_restir_direct: texture_storage_2d<rgba16float, write>;
// 15: structured left response written by the resolve producer. A one-element
// fallback is bound when the resident per-view allocation is not ready; the
// producer checks the array length before writing.
@group(0) @binding(15) var<storage, read_write> response_left: array<ResponseOutput>;
// 16: optional right response for a continuous two-arm plan.
@group(0) @binding(16) var<storage, read_write> response_right: array<ResponseOutput>;
// 17: per-pixel resident composition control. Single-arm work writes a neutral
// control so a stale split control can never survive a material change.
@group(0) @binding(17) var<storage, read_write> response_controls: array<CompositionControl>;

// --- group 1: material tables (shared MaterialBindGroup layout) ---
@group(1) @binding(0) var<storage, read> material_headers: array<PrismMaterialHeader>;
@group(1) @binding(1) var<storage, read> material_parameters: array<u32>;

// See opaque.wesl: gather a material's packed block out of the shared u32 heap
// and expand it, returning the neutral surface if the declared range overruns.
fn load_surface_parameters(word_offset: u32, lobe_mask: u32) -> PrismSurfaceParameters {
    let n = prism_packed_word_count(lobe_mask);
    let heap_words = arrayLength(&material_parameters);
    if n > PRISM_SURFACE_MAX_WORDS || word_offset > heap_words || n > heap_words - word_offset {
        return prism_neutral_surface();
    }
    var words: array<u32, PRISM_SURFACE_MAX_WORDS>;
    for (var i = 0u; i < n; i = i + 1u) {
        words[i] = material_parameters[word_offset + i];
    }
    return prism_unpack_surface(words, lobe_mask);
}
@group(1) @binding(2) var<storage, read> material_textures: array<PrismMaterialTexture>;

// --- group 2: compacted worklist + scene/geometry tables ---
@group(2) @binding(0) var<storage, read> work: array<WorkItem>;
@group(2) @binding(1) var<storage, read> class_offsets: array<u32>;
@group(2) @binding(2) var<storage, read> class_counts: array<u32>;
@group(2) @binding(3) var<storage, read> scene_instances: array<GpuSceneInstance>;
@group(2) @binding(4) var<storage, read> geometry_headers: array<RenderShadingGeometryHeader>;
@group(2) @binding(5) var<storage, read> geometry_vertices: array<GpuShadingVertex>;
@group(2) @binding(6) var<storage, read> geometry_primitives: array<GpuShadingPrimitive>;
// Per-instance affine `world_from_local` (indexed by `scene_index`), matching
// `GpuSceneTransform` in `gpu_scene.wesl` and the transform buffer bound by the
// visibility/opaque passes. The reconstructed local-space surface is lifted
// into world space with it before any lighting, mirroring the CPU golden
// `resolve_pixel`; guarded against a short/stale buffer below.
@group(2) @binding(7) var<storage, read> scene_current_transforms: array<GpuSceneTransform>;
// Per-instance affine `world_from_local` from the *previous* frame (same layout
// and `scene_index` indexing as `scene_current_transforms`). Used only to place
// the surface's local position in last frame's world space for the motion
// vector; never touches shading. Guarded against a short/stale buffer below.
@group(2) @binding(8) var<storage, read> scene_previous_transforms: array<GpuSceneTransform>;
// Light-routing channel-gated visibility mask: one `u32` per 32-light cluster
// word, written by the light-routing cull pass (`light_routing.wesl`). Bit `i`
// of word `w` is 1 when punctual light `w * 32 + i` survives the receiving
// primitive's Lighting Channels gate. A view without the opt-in routing
// subsystem binds a pipeline-owned all-ones dummy, so every light stays
// visible and shading is byte-for-byte unchanged. Indices past the mask's
// length are treated as visible (fewer routing records than scene lights).
@group(2) @binding(9) var<storage, read> visible_lights: array<u32>;
@group(2) @binding(10) var<storage, read> response_buckets: array<ResponseBucket>;

// --- group 3: analytic lights (shared LightBindGroup layout) ---
@group(3) @binding(0) var<storage, read> directional_lights: array<DirectionalLight>;
@group(3) @binding(1) var<storage, read> punctual_lights: array<PunctualLight>;
@group(3) @binding(2) var<storage, read> light_env: array<LightEnvironment>;

// --- group 5: clustered-light tables (shared ClusterBindGroup layout) ---
//
// Mirrors `GpuClusterGrid` (`lighting/cluster/abi.rs`, 128 bytes) with scalar
// fields so the std430 layout matches the `#[repr(C)]` record byte-for-byte.
// `cluster_offsets[c]` is the `[offset, count]` slice into `cluster_indices`
// for cluster `c`; each index addresses `punctual_lights` in extraction order.
struct ClusterGrid {
    dim_x: u32,
    dim_y: u32,
    dim_z: u32,
    cluster_count: u32,
    tile_x: u32,
    tile_y: u32,
    screen_x: u32,
    screen_y: u32,
    near: f32,
    far: f32,
    depth_scale: f32,
    depth_bias: f32,
    max_lights_per_cluster: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    view_from_world: mat4x4<f32>,
}

@group(5) @binding(0) var<storage, read> cluster_grid: array<ClusterGrid>;
@group(5) @binding(1) var<storage, read> cluster_offsets: array<vec2<u32>>;
@group(5) @binding(2) var<storage, read> cluster_indices: array<u32>;

// --- group 6: virtual-shadow-map (VSM) sample bindings ---
//
// The shading-resolve pass consumes the demand-paged virtual shadow map for the
// primary directional light. `vsm_page_table` maps each resident-window virtual
// page slot to its backing physical page (or `VSM_PAGE_UNMAPPED`), and
// `vsm_physical_atlas` packs those physical pages into a square depth grid whose
// `.r` channel stores the wgpu NDC depth. This is an inline twin of
// `shaders/vsm_sample.wesl`: the standalone shader hard-codes its bindings at
// `@group(0)`, which collides with this pass's 14-entry group 0, so the
// addressing math is duplicated here byte-for-byte instead of imported. The one
// intentional divergence is the miss return: this twin returns the sentinel
// `VSM_MISS = -1.0` on an out-of-window page or an unmapped slot so the caller
// can fall back to the cascaded-shadow path, whereas the standalone shader
// returns `SHADOW_LIT = 1.0`.
@group(6) @binding(0) var<storage, read> vsm_page_table: array<u32>;
@group(6) @binding(1) var vsm_physical_atlas: texture_2d<f32>;
@group(6) @binding(2) var vsm_physical_sampler: sampler;

// Mirrors `GpuVsmResolveParams` in `shading/resolve/abi.rs` (96 bytes). The
// three leading 16-byte scalar rows are followed by three `vec3<f32>` axes, each
// on its 16-byte boundary with the trailing `f32` filling the fourth column, so
// the std140 uniform layout is byte-identical to the `#[repr(C)]` record.
struct VsmResolveParams {
    // --- clipmap layout (mirrors ClipmapConfig / GpuVsmSampleParams) ---
    levels: u32,
    page_size: u32,
    pages_per_level_edge: u32,
    page_coord_bias: i32,
    level0_texel_world_size: f32,
    level0_max_distance: f32,
    // --- physical atlas geometry ---
    physical_pages: u32,
    physical_pages_per_edge: u32,
    pcf_radius: i32,
    // 1 when the resolve should sample the VSM for the primary directional
    // light, 0 to skip the branch entirely and always use the cascaded path.
    // (`enable` is a WESL reserved word, so the field is `sample_enable`.)
    sample_enable: u32,
    pad0: u32,
    pad1: u32,
    // Orthonormal clipmap basis of the light (see ReceiverProjection): the
    // world receiver is projected onto (right, up) for page addressing and onto
    // forward for the along-light reference depth.
    light_right: vec3<f32>,
    depth_scale: f32,
    light_up: vec3<f32>,
    depth_bias: f32,
    light_forward: vec3<f32>,
    pad2: f32,
}

@group(6) @binding(3) var<uniform> vsm_params: VsmResolveParams;

// Sentinel physical index for a virtual page that is not resident this frame;
// the twin of VirtualPageTable::get returning None (a cache miss). Mirrors
// `VSM_PAGE_UNMAPPED` in `vsm_sample.wesl` and `resolve/pipeline.rs`.
const VSM_PAGE_UNMAPPED: u32 = 0xffffffffu;
// Returned by the twin when the receiver has no resident page, signalling the
// caller to fall back to the cascaded-shadow path. Distinct from any lit
// fraction in [0, 1].
const VSM_MISS: f32 = -1.0;

// Number of clipmap levels, always >= 1 (mirrors level_count).
fn vsm_level_count() -> u32 {
    return max(vsm_params.levels, 1u);
}

// Pages along one edge of a level's resident window, always >= 1.
fn vsm_window_edge() -> i32 {
    return i32(max(vsm_params.pages_per_level_edge, 1u));
}

// World-space edge length of one texel at level (doubles each level).
fn vsm_texel_world_size(level: u32) -> f32 {
    let clamped = min(level, vsm_level_count() - 1u);
    return max(vsm_params.level0_texel_world_size, 1.0e-6) * exp2(f32(clamped));
}

// World-space edge length of one page at level (texel * page_size).
fn vsm_page_world_size(level: u32) -> f32 {
    return vsm_texel_world_size(level) * f32(max(vsm_params.page_size, 1u));
}

// Finest clip level whose texels are still dense enough for a receiver at
// view_distance. Twin of clipmap.rs's select_level.
fn vsm_select_level(view_distance: f32) -> u32 {
    let distance = max(view_distance, 0.0);
    let reference = max(vsm_params.level0_max_distance, 1.0e-6);
    let ratio = distance / reference;
    var level_i: i32;
    if (ratio <= 1.0) {
        level_i = 0;
    } else {
        level_i = i32(ceil(log2(ratio)));
    }
    let max_level = i32(vsm_level_count()) - 1;
    return u32(clamp(level_i, 0, max_level));
}

// Absolute world page a point lands on at level (camera independent).
fn vsm_world_page_coords(level: u32, world_xy: vec2<f32>) -> vec2<i32> {
    let pws = vsm_page_world_size(level);
    return vec2<i32>(
        i32(floor(world_xy.x / pws)),
        i32(floor(world_xy.y / pws)),
    );
}

// Bottom-left page of level's resident window, snapped to whole pages around
// the camera. Twin of ClipmapConfig::build_level's origin_page.
fn vsm_window_origin(level: u32, camera_xy: vec2<f32>) -> vec2<i32> {
    let pws = vsm_page_world_size(level);
    let center = vec2<i32>(
        i32(floor(camera_xy.x / pws)),
        i32(floor(camera_xy.y / pws)),
    );
    let half = vsm_window_edge() / 2;
    return center - vec2<i32>(half, half);
}

// Flat slot index of a window-local page at level, or -1 when the page lies
// outside the level's resident window. Identical addressing to
// vsm_page_mark.wesl so the physical index read corresponds to the flag marked.
fn vsm_window_slot(level: u32, world_page: vec2<i32>, camera_xy: vec2<f32>) -> i32 {
    let edge = vsm_window_edge();
    let local = world_page - vsm_window_origin(level, camera_xy);
    if (local.x < 0 || local.y < 0 || local.x >= edge || local.y >= edge) {
        return -1;
    }
    return i32(level) * edge * edge + local.y * edge + local.x;
}

// Physical pages along one edge of the square atlas grid, always >= 1.
fn vsm_physical_edge() -> u32 {
    return max(vsm_params.physical_pages_per_edge, 1u);
}

// The resolved per-fragment punctual-light iteration range. When
// `use_clusters` is 0 the integrators fall back to scanning every punctual
// light (the neutral single-cluster grid, or a non-perspective view); otherwise
// they walk `cluster_indices[offset .. offset + count]`.
struct ClusterSlice {
    use_clusters: u32,
    offset: u32,
    count: u32,
}

// Inverse-transpose of a linear 3x3, carrying normals correctly under a
// non-uniform scale. Copied verbatim from `opaque.wesl`/`visibility_raster.wesl`
// (cofactor columns over the determinant); returns identity for a singular
// matrix so a degenerate transform is a no-op. Mirrors the CPU golden
// `resolve::normal_matrix`.
fn inverse_transpose_3x3(value: mat3x3<f32>) -> mat3x3<f32> {
    let x = cross(value[1], value[2]);
    let y = cross(value[2], value[0]);
    let z = cross(value[0], value[1]);
    let determinant = dot(value[2], z);
    if abs(determinant) <= 1.0e-8 {
        return mat3x3<f32>(
            vec3<f32>(1.0, 0.0, 0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0, 0.0, 1.0),
        );
    }
    let inverse_determinant = 1.0 / determinant;
    return mat3x3<f32>(x * inverse_determinant, y * inverse_determinant, z * inverse_determinant);
}

// Projects a world-space point through `clip_from_world` and returns the
// reverse-Z, top-left screen UV in `.xy` with the clip-space `w` in `.z`. A
// non-positive `w` (point behind the eye) is reported through `.z` so the
// caller can drop the sample; the UV convention matches the golden
// `project_world_to_screen` in `prism_render_shading::screen_space::motion` and
// `ssr_temporal.wesl`: `(ndc.x * 0.5 + 0.5, ndc.y * -0.5 + 0.5)`.
fn project_world_to_uv(clip_from_world: mat4x4<f32>, world: vec3<f32>) -> vec3<f32> {
    let clip = clip_from_world * vec4<f32>(world, 1.0);
    if clip.w <= 0.0 {
        return vec3<f32>(0.0, 0.0, clip.w);
    }
    let ndc = clip.xyz / clip.w;
    return vec3<f32>(ndc.x * 0.5 + 0.5, ndc.y * -0.5 + 0.5, clip.w);
}

// Locates the froxel a fragment falls in and returns its light-index slice.
//
// Mirrors the CPU golden addressing exactly: `ClusterGrid::xy_tile` (floor of
// pixel / tile, clamped), `z_slice` (the precomputed `depth_scale/bias` log,
// identical to `GpuClusterGrid::depth_slice`), and `linear_index`
// (`x + dim_x * (y + dim_y * z)`, x fastest).  A grid with no per-cluster
// capacity (the neutral fallback) reports `use_clusters = 0`.
fn resolve_cluster_slice(world_position: vec3<f32>, px: u32, py: u32) -> ClusterSlice {
    var slice: ClusterSlice;
    slice.use_clusters = 0u;
    slice.offset = 0u;
    slice.count = 0u;

    if arrayLength(&cluster_grid) == 0u {
        return slice;
    }
    let grid = cluster_grid[0];
    // The neutral single-cluster fallback carries no capacity; scan all lights.
    if grid.max_lights_per_cluster == 0u || grid.cluster_count <= 1u {
        return slice;
    }
    if grid.dim_x == 0u || grid.dim_y == 0u || grid.dim_z == 0u {
        return slice;
    }

    let tile_x = max(grid.tile_x, 1u);
    let tile_y = max(grid.tile_y, 1u);
    let cx = min(px / tile_x, grid.dim_x - 1u);
    let cy = min(py / tile_y, grid.dim_y - 1u);

    let view_pos = grid.view_from_world * vec4<f32>(world_position, 1.0);
    let depth = max(-view_pos.z, grid.near);
    let raw = grid.depth_scale * log(depth) + grid.depth_bias;
    let cz = min(u32(max(raw, 0.0)), grid.dim_z - 1u);

    let cluster = cx + grid.dim_x * (cy + grid.dim_y * cz);
    if cluster >= arrayLength(&cluster_offsets) || cluster >= grid.cluster_count {
        return slice;
    }

    let oc = cluster_offsets[cluster];
    slice.use_clusters = 1u;
    slice.offset = oc.x;
    slice.count = oc.y;
    return slice;
}

var<immediate> params: ResolveParams;

// Converts a `LightSample` (lighting.wesl) into the reduced `DirectLightSample`
// consumed by the BRDF lobes (brdf.wesl).
fn to_direct_sample(sample: LightSample) -> DirectLightSample {
    var direct: DirectLightSample;
    direct.direction = sample.direction;
    direct.illuminance = sample.illuminance;
    direct.visibility = sample.visibility;
    return direct;
}

// Samples the virtual shadow map for a world receiver, returning the lit
// fraction in [0, 1], or `VSM_MISS` (-1.0) when the receiver's page is outside
// the resident window or not yet resident. Inline twin of
// `vsm_sample.wesl::sample_virtual_shadow`; the algorithm is identical (clip
// level from view distance -> absolute world page -> camera-snapped window slot
// -> page-table lookup -> PCF box filter clamped to the page's own texels) but
// the two miss points return `VSM_MISS` so the caller falls back to the
// cascaded-shadow path instead of treating the miss as fully lit.
//
// The receiver is projected onto the light's clipmap basis: `world_xy`/`camera_xy`
// span the (right, up) plane for page addressing, and `reference_depth` maps the
// receiver's along-`forward` distance from the world-origin plane into the
// atlas's stored NDC depth range via `depth_scale`/`depth_bias` -- the exact
// encoding the caster-depth raster writes (see abi.rs / atlas::projection).
fn vsm_sample_directional(world_position: vec3<f32>) -> f32 {
    let camera_world = params.view_position.xyz;
    let right = vsm_params.light_right;
    let up = vsm_params.light_up;
    let forward = vsm_params.light_forward;

    let world_xy = vec2<f32>(dot(world_position, right), dot(world_position, up));
    let camera_xy = vec2<f32>(dot(camera_world, right), dot(camera_world, up));
    let view_distance = length(world_position - camera_world);
    // Reproduce the caster-depth projection's NDC encoding exactly (abi.rs /
    // atlas::projection): clip.z = (world . forward) * depth_scale + depth_bias,
    // measured from the world-origin plane (depth_bias = 0.5), so the compare
    // against the stored depth is meaningful. `reference_depth <= stored => lit`.
    let reference_depth = clamp(
        dot(world_position, forward) * vsm_params.depth_scale + vsm_params.depth_bias,
        0.0,
        1.0,
    );

    let level = vsm_select_level(view_distance);
    let pws = vsm_page_world_size(level);
    let world_page = vsm_world_page_coords(level, world_xy);

    let slot = vsm_window_slot(level, world_page, camera_xy);
    if (slot < 0) {
        return VSM_MISS;
    }
    let physical = vsm_page_table[u32(slot)];
    if (physical == VSM_PAGE_UNMAPPED) {
        return VSM_MISS;
    }

    // Fraction of the sampled point within its virtual page, in [0, 1).
    let page_origin_world = vec2<f32>(f32(world_page.x), f32(world_page.y)) * pws;
    let in_page_frac = clamp((world_xy - page_origin_world) / pws, vec2<f32>(0.0), vec2<f32>(1.0));

    // The physical page's tile in the square atlas grid.
    let edge_phys = vsm_physical_edge();
    let tile = vec2<f32>(
        f32(physical % edge_phys),
        f32(physical / edge_phys),
    );
    let inv_edge_phys = 1.0 / f32(edge_phys);
    let page_size = f32(max(vsm_params.page_size, 1u));
    // Half a physical texel, in page-local fraction units; the PCF step and the
    // clamp that keeps taps inside this page so the filter cannot bleed across a
    // seam into the unrelated pages packed beside it in the atlas.
    let texel_frac = 1.0 / page_size;
    let half_texel = 0.5 * texel_frac;

    let r = max(vsm_params.pcf_radius, 0);
    var lit = 0.0;
    var taps = 0.0;
    for (var y: i32 = -r; y <= r; y = y + 1) {
        for (var x: i32 = -r; x <= r; x = x + 1) {
            let offset = vec2<f32>(f32(x), f32(y)) * texel_frac;
            let tap_frac = clamp(
                in_page_frac + offset,
                vec2<f32>(half_texel),
                vec2<f32>(1.0 - half_texel),
            );
            let atlas_uv = (tile + tap_frac) * inv_edge_phys;
            let stored = textureSampleLevel(vsm_physical_atlas, vsm_physical_sampler, atlas_uv, 0.0).r;
            if (reference_depth <= stored) {
                lit = lit + 1.0;
            }
            taps = taps + 1.0;
        }
    }
    return lit / taps;
}

// Samples the directional light at `index` and folds its shadow visibility into
// the sample's `visibility` term.  `n_dot_l` (against the world-space shading
// normal) drives the slope/normal-offset bias, and the view depth is
// approximated by the camera-to-fragment distance so cascade selection needs no
// view matrix here.  When the virtual shadow map is enabled for the primary
// directional light (index 0) and the receiver's page is resident, its filtered
// visibility replaces the cascaded value; otherwise (VSM off, non-primary light,
// or a page miss) the cascaded-shadow path stands.  On-device parity of both the
// cascade choice and the VSM addressing still requires hardware verification.
fn sample_directional_shadowed(index: u32, frame: ShadingFrame, world_position: vec3<f32>) -> LightSample {
    var sample = sample_directional_light(directional_lights[index]);
    let n_dot_l = max(dot(frame.normal, sample.direction), 0.0);
    let view_depth = length(world_position - params.view_position.xyz);
    var visibility = directional_shadow_visibility(index, world_position, frame.normal, n_dot_l, view_depth);
    if (vsm_params.sample_enable != 0u && index == 0u) {
        let vsm_visibility = vsm_sample_directional(world_position);
        if (vsm_visibility >= 0.0) {
            visibility = vsm_visibility;
        }
    }
    sample.visibility = sample.visibility * visibility;
    return sample;
}

// Samples the punctual light at `index` and folds its shadow into the
// visibility term.  Spot lights (non-zero `spot_scale`) sample their single
// perspective map; point lights sample the distance cube map.  Invalid samples
// (out of range / outside a spot cone) are left untouched so the caller's
// `valid == 0.0` skip still fires.
fn sample_punctual_shadowed(index: u32, frame: ShadingFrame, world_position: vec3<f32>) -> LightSample {
    let light = punctual_lights[index];
    var sample = sample_punctual_light(light, world_position);
    // Lighting Channels gate: drop the light when the routing cull cleared its
    // visibility bit for the receiving primitive. `sample` is built first and
    // its `valid` flag cleared (rather than hand-constructing a `LightSample`)
    // so the gate composes with every other punctual path. Words past the
    // mask's length are treated as visible, so a disabled subsystem (all-ones
    // dummy) or fewer routing records than lights never changes shading.
    let routing_word = index / 32u;
    if routing_word < arrayLength(&visible_lights)
        && ((visible_lights[routing_word] >> (index % 32u)) & 1u) == 0u {
        sample.valid = 0.0;
        return sample;
    }
    if sample.valid != 0.0 {
        let n_dot_l = max(dot(frame.normal, sample.direction), 0.0);
        var visibility = 1.0;
        if light.spot_scale != 0.0 {
            visibility = spot_shadow_visibility(index, world_position, frame.normal, n_dot_l);
        } else {
            visibility = point_shadow_visibility(index, world_position, n_dot_l);
        }
        sample.visibility = sample.visibility * visibility;
    }
    return sample;
}

// World-space ReSTIR direct-light export helper: the raw cosine-weighted
// punctual *irradiance* this pixel receives from its froxel's clustered
// punctual lights, `sum max(dot(n, l), 0) * illuminance * visibility`,
// *without* the 1/pi, Fresnel `(1 - f)` or Lambert albedo the shading
// already folded into scene_color. It mirrors the punctual arm of every
// `shade_*` integrator (same cluster walk, same `sample_punctual_shadowed`
// gate) so the world_restir composite can subtract exactly the clustered
// punctual *diffuse* already in scene_color (up to the dropped Fresnel the
// engine's GI substitution standard omits) before adding the reservoir
// estimate `gi_out`, which carries the same cosine-weighted-irradiance
// units. Directional and area lights stay in scene_color untouched; the
// ReSTIR cache seeds punctual lights only.
fn clustered_punctual_direct_irradiance(
    frame: ShadingFrame,
    world_position: vec3<f32>,
    slice: ClusterSlice,
    env: LightEnvironment,
) -> vec3<f32> {
    var irradiance = vec3<f32>(0.0);
    let punctual_total = min(env.punctual_count, arrayLength(&punctual_lights));
    let punctual_loop = select(punctual_total, slice.count, slice.use_clusters != 0u);
    for (var s = 0u; s < punctual_loop; s = s + 1u) {
        var punctual_i = s;
        if slice.use_clusters != 0u {
            let idx_pos = slice.offset + s;
            if idx_pos >= arrayLength(&cluster_indices) { break; }
            punctual_i = cluster_indices[idx_pos];
        }
        if punctual_i >= arrayLength(&punctual_lights) { continue; }
        let sample = sample_punctual_shadowed(punctual_i, frame, world_position);
        if sample.valid == 0.0 {
            continue;
        }
        let n_dot_l = max(dot(frame.normal, sample.direction), 0.0);
        irradiance = irradiance
            + sample.illuminance * (n_dot_l * clamp(sample.visibility, 0.0, 1.0));
    }
    return irradiance;
}

// Constant-ambient indirect fallback used when no image-based probe is bound.
// Mirrors `ambient_term` in the CPU reference: Lambertian albedo weighted by
// occlusion and (1 - metallic).
// Split indirect result shared by every ambient/image-based path so the SSR
// composite can conserve energy. total = the full indirect radiance folded
// into scene_color (diffuse + specular). env_specular = the specular half
// alone, which the composite subtracts before substituting the screen-space
// reflection. spec_weight = the environment-BRDF factor (f0 * dfg + bias) *
// occlusion the composite reuses to weight the SSR reflection identically.
struct IndirectResult {
    total: vec3<f32>,
    diffuse: vec3<f32>,
    env_specular: vec3<f32>,
    spec_weight: vec3<f32>,
    // Pre-albedo diffuse *irradiance* term (the diffuse half of `total` divided
    // out by the surface albedo), exported so screen-space GI can gather over
    // the same ambient a missed ray would otherwise receive and the composite
    // can subtract the IBL diffuse before substituting the SSGI bounce. Holds
    // `env.ambient * occlusion` for the constant path and
    // `irradiance * INV_PI * occlusion` for the image-based paths.
    ambient_irradiance: vec3<f32>,
}

// Grazing-angle F0 for the surface, shared by every indirect path.
fn indirect_f0(surface: SurfaceSample) -> vec3<f32> {
    let metallic = clamp(surface.metallic, 0.0, 1.0);
    return mix(dielectric_f0(surface), surface.base_color, metallic);
}

// Constant-ambient indirect fallback used when no image-based probe is bound.
// Mirrors ambient_term in the CPU reference: Lambertian albedo weighted by
// occlusion and (1 - metallic). Carries no environment specular, but still
// exports the analytic environment-BRDF weight so the SSR composite can add a
// Fresnel-correct screen-space reflection even without a probe.
fn ambient_indirect(surface: SurfaceSample, frame: ShadingFrame, env: LightEnvironment) -> IndirectResult {
    let occlusion = clamp(surface.ambient_occlusion, 0.0, 1.0);
    let diffuse_weight = 1.0 - clamp(surface.metallic, 0.0, 1.0);
    let diffuse = surface.base_color * env.ambient * (occlusion * diffuse_weight);

    let normal = brdf_normalize_or(frame.normal, vec3<f32>(0.0, 1.0, 0.0));
    let view = brdf_normalize_or(frame.view, normal);
    let n_dot_v = max(dot(normal, view), 1.0e-4);
    let roughness = clamp(surface.perceptual_roughness, 0.0, 1.0);
    let dfg = env_brdf_approx(n_dot_v, roughness);
    let spec_weight = (indirect_f0(surface) * dfg.x + dfg.y) * occlusion;

    var out: IndirectResult;
    out.total = diffuse;
    out.diffuse = diffuse;
    out.env_specular = vec3<f32>(0.0);
    out.spec_weight = spec_weight;
    // Pre-albedo ambient the SSGI gather blends misses toward: `env.ambient`
    // weighted by occlusion (the `diffuse_weight`/base_color that make up the
    // albedo are re-applied at composite, so they are left out here).
    out.ambient_irradiance = env.ambient * occlusion;
    return out;
}

// Low-frequency SH-radiance image-based path (used when the prefiltered cube
// and DFG table are not resident). Mirrors brdf.wesl::image_based, but returns
// the diffuse+specular split so the SSR composite can replace the SH specular
// with the screen-space reflection under the same environment-BRDF weight.
fn image_based_sh(surface: SurfaceSample, frame: ShadingFrame, env: LightEnvironment) -> IndirectResult {
    let normal = brdf_normalize_or(frame.normal, vec3<f32>(0.0, 1.0, 0.0));
    let view = brdf_normalize_or(frame.view, normal);
    let n_dot_v = max(dot(normal, view), 1.0e-4);
    let roughness = clamp(surface.perceptual_roughness, 0.0, 1.0);
    let occlusion = clamp(surface.ambient_occlusion, 0.0, 1.0);
    let f0 = indirect_f0(surface);

    let irradiance = max(sh_irradiance(env, normal), vec3<f32>(0.0));
    let diffuse_weight = 1.0 - clamp(surface.metallic, 0.0, 1.0);
    let diffuse = surface.base_color * diffuse_weight * irradiance * INV_PI;

    let reflection = reflect(-view, normal);
    let prefiltered = max(sh_radiance(env, reflection), vec3<f32>(0.0));
    let dfg = env_brdf_approx(n_dot_v, roughness);
    let spec_weight = (f0 * dfg.x + dfg.y) * occlusion;
    let env_specular = prefiltered * spec_weight;

    var out: IndirectResult;
    out.total = diffuse * occlusion + env_specular;
    out.diffuse = diffuse * occlusion;
    out.env_specular = env_specular;
    out.spec_weight = spec_weight;
    // Pre-albedo ambient: the cosine-convolved SH irradiance over PI, occluded.
    // `diffuse = base_color * diffuse_weight * irradiance * INV_PI`, so dividing
    // the albedo back out leaves `irradiance * INV_PI` (times occlusion).
    out.ambient_irradiance = irradiance * INV_PI * occlusion;
    return out;
}

// Prefiltered image-based indirect term. Mirrors the CPU golden
// `evaluate_image_based_light_specular`: the diffuse half is the SH-irradiance
// Lambertian lobe (identical to `image_based` in `brdf.wesl`), while the
// specular half samples the GGX-prefiltered radiance cube along the reflection
// vector at a roughness-selected mip (`lod = roughness * (mip_count - 1)`) and
// weights it by the integrated DFG table (`F0 * scale + bias`). This replaces
// the low-frequency `sh_radiance` specular approximation so glossy surfaces
// read a sharp mip and rough surfaces read a pre-blurred one. Bound only when
// `RESOLVE_FLAG_IBL_SPECULAR` guarantees both textures are resident; the GPU
// probe carries no independent intensity, so intensity is 1.0 as in the SH
// path, and both halves clamp to non-negative to match the golden guards.
fn image_based_prefiltered(
    surface: SurfaceSample,
    frame: ShadingFrame,
    env: LightEnvironment,
) -> IndirectResult {
    let normal = brdf_normalize_or(frame.normal, vec3<f32>(0.0, 1.0, 0.0));
    let view = brdf_normalize_or(frame.view, normal);
    let n_dot_v = max(dot(normal, view), 1.0e-4);

    let metallic = clamp(surface.metallic, 0.0, 1.0);
    let roughness = clamp(surface.perceptual_roughness, 0.0, 1.0);
    let occlusion = clamp(surface.ambient_occlusion, 0.0, 1.0);
    let f0 = mix(dielectric_f0(surface), surface.base_color, metallic);

    // Diffuse: Lambertian albedo lit by cosine-convolved SH irradiance.
    let irradiance = max(sh_irradiance(env, normal), vec3<f32>(0.0));
    let diffuse_weight = 1.0 - metallic;
    let diffuse = surface.base_color * diffuse_weight * irradiance * INV_PI;

    // Specular: sample the prefiltered cube at the roughness LOD, then weight by
    // the integrated split-sum DFG term. `textureNumLevels` returns the mip
    // count baked into the bound cube view so the LOD scale never drifts from
    // `PREFILTERED_ENV_MIP_COUNT`.
    let reflection = reflect(-view, normal);
    let mip_max = f32(max(textureNumLevels(prefiltered_env), 1u) - 1u);
    let lod = roughness * mip_max;
    let prefiltered = max(
        textureSampleLevel(prefiltered_env, prefiltered_sampler, reflection, lod).rgb,
        vec3<f32>(0.0),
    );
    let dfg = textureSampleLevel(dfg_lut, dfg_sampler, vec2<f32>(n_dot_v, roughness), 0.0).xy;
    let spec_weight = (f0 * dfg.x + dfg.y) * occlusion;
    let env_specular = prefiltered * spec_weight;

    var out: IndirectResult;
    out.total = diffuse * occlusion + env_specular;
    out.diffuse = diffuse * occlusion;
    out.env_specular = env_specular;
    out.spec_weight = spec_weight;
    // Pre-albedo ambient: identical diffuse lobe to the SH path.
    out.ambient_irradiance = irradiance * INV_PI * occlusion;
    return out;
}


// --- group 7: polygonal area lights (Linearly Transformed Cosines) ---
//
// `area_lights` is the pass-owned storage array of `GpuAreaLight` records
// (mirrors `shading/area_light/abi.rs`); the two `Rgba32Float` LUTs carry the
// baked `LTC` inverse-transform coefficients fit by the CPU golden
// `prism_render_shading::gi::area_light::ltc_lut`. The `al_*` maths below is a
// byte-exact inline twin of `shaders/area_light_ltc.wesl` (re-parameterised to
// take the coefficients as arguments instead of an immediate block), pinned to
// the golden by `shading/area_light/shader_tests.rs`.
//
// The device lacks `FLOAT32_FILTERABLE`, so the LUT is sampled with a manual
// bilinear fetch through `textureLoad` (no sampler). When the subsystem is off
// the pass binds a one-element degenerate light (`half_width == 0`, skipped)
// plus a 1x1 dummy LUT, so this group is always valid and contributes nothing.
struct AreaLight {
    pos_x: f32,
    pos_y: f32,
    pos_z: f32,
    range: f32,
    color_x: f32,
    color_y: f32,
    color_z: f32,
    intensity: f32,
    axis_u_x: f32,
    axis_u_y: f32,
    axis_u_z: f32,
    half_width: f32,
    axis_v_x: f32,
    axis_v_y: f32,
    axis_v_z: f32,
    half_height: f32,
    shape: u32,
    two_sided: u32,
    radius: f32,
    pad0: u32,
}

@group(7) @binding(0) var<storage, read> area_lights: array<AreaLight>;
@group(7) @binding(1) var area_light_ltc_coeffs: texture_2d<f32>;
@group(7) @binding(2) var area_light_ltc_amp: texture_2d<f32>;

// --- group 7, bindings 3..8: independent P3 object/texture-space shade cache ---
//
// This ABI is intentionally separate from Material-VT. The page lookup is
// key-sorted, the writer page table carries generation/epoch proof, chart rows
// derive logical page coordinates from the actual visibility UV, and the
// per-page rows carry the chart transform used for atlas sampling.
struct ShadePageLookup {
    object_id: u32,
    material_id: u32,
    material_epoch_low: u32,
    material_epoch_high: u32,
    face_mip_channel: u32,
    page_x: u32,
    page_y: u32,
    page_index: u32,
}

struct ShadePageEntry {
    atlas_x: u32,
    atlas_y: u32,
    generation: u32,
    epoch: u32,
}

struct ShadeResolvePage {
    atlas_origin: vec2<u32>,
    chart_extent: vec2<u32>,
    uv_min: vec2<f32>,
    uv_max: vec2<f32>,
    generation: u32,
    epoch: u32,
    page_size: u32,
    channel: u32,
    mip: u32,
    reserved: u32,
}

// Scalar fields after the five-word identity keep this declaration byte-
// identical to GpuShadeChartInfo's repr(C) storage row (no implicit vec2
// alignment gap between face_channel and chart_extent).
struct ShadeChartInfo {
    object_id: u32,
    material_id: u32,
    material_epoch_low: u32,
    material_epoch_high: u32,
    face_channel: u32,
    chart_extent_x: u32,
    chart_extent_y: u32,
    page_size: u32,
    uv_min_x: f32,
    uv_min_y: f32,
    uv_max_x: f32,
    uv_max_y: f32,
}

struct ShadeCacheResolveParams {
    enabled: u32,
    page_count: u32,
    chart_count: u32,
    atlas_width: u32,
    atlas_height: u32,
    padding0: u32,
    padding1: u32,
    padding2: u32,
}

@group(7) @binding(3) var<storage, read> shade_page_lookup: array<ShadePageLookup>;
@group(7) @binding(4) var<storage, read> shade_page_table: array<ShadePageEntry>;
@group(7) @binding(5) var<storage, read> shade_resolve_pages: array<ShadeResolvePage>;
@group(7) @binding(6) var<storage, read> shade_chart_infos: array<ShadeChartInfo>;
@group(7) @binding(7) var shade_atlas: texture_2d<f32>;
@group(7) @binding(8) var<uniform> shade_cache_params: ShadeCacheResolveParams;

// Near-parallel edge directions span zero solid angle (golden `MIN_SIN`).
const AL_MIN_SIN: f32 = 1.0e-7;
// Vertices this close to the shaded point are dropped (golden `MIN_LEN_SQ`).
const AL_MIN_LEN_SQ: f32 = 1.0e-18;
const AL_TWO_PI: f32 = 6.28318530717958648;
const AL_F32_FINITE_MAX: f32 = 3.40282347e38;
// Shape tag for a planar rectangle (quad); mirrors `AREA_LIGHT_SHAPE_RECT`.
const AL_SHAPE_RECT: u32 = 0u;
const AL_SHAPE_DISK: u32 = 1u;
const AL_SHAPE_TUBE: u32 = 2u;

// The two packed `LTC` inverse-matrix rows sampled from the LUT:
// `coeffs0 = (a00, a02, a11, a20)`, `coeffs1 = (a22, amplitude, 0, 0)`.
struct AlCoeffs {
    coeffs0: vec4<f32>,
    coeffs1: vec4<f32>,
}

fn al_is_finite(x: f32) -> bool {
    return x == x && abs(x) <= AL_F32_FINITE_MAX;
}

fn al_vec_is_finite(v: vec3<f32>) -> bool {
    return al_is_finite(v.x) && al_is_finite(v.y) && al_is_finite(v.z);
}

fn al_area_light_is_valid(light: AreaLight) -> bool {
    let center = vec3<f32>(light.pos_x, light.pos_y, light.pos_z);
    let color = vec3<f32>(light.color_x, light.color_y, light.color_z);
    let axis_u = vec3<f32>(light.axis_u_x, light.axis_u_y, light.axis_u_z);
    let axis_v = vec3<f32>(light.axis_v_x, light.axis_v_y, light.axis_v_z);
    let axis_cross = cross(axis_u, axis_v);
    if (!al_vec_is_finite(center) || !al_vec_is_finite(color)
        || !al_vec_is_finite(axis_u) || !al_vec_is_finite(axis_v)
        || !al_vec_is_finite(axis_cross)
        || !al_is_finite(light.intensity) || light.intensity < 0.0
        || !al_is_finite(light.range)
        || !al_is_finite(light.half_width) || !al_is_finite(light.half_height)
        || !al_is_finite(light.radius)
        || dot(axis_cross, axis_cross) <= 1.0e-12) {
        return false;
    }
    if (light.shape == AL_SHAPE_RECT) {
        return light.half_width > 0.0 && light.half_height > 0.0;
    }
    if (light.shape == AL_SHAPE_DISK) {
        return light.radius > 0.0;
    }
    if (light.shape == AL_SHAPE_TUBE) {
        return light.radius > 0.0 && light.half_width >= 0.0;
    }
    return false;
}

// Vector edge integral of a clamped-cosine distribution (golden
// `integrate_edge_vec`): `(acos(v1.v2) / |v1 x v2|) * (v1 x v2)`.
fn al_integrate_edge_vec(v1: vec3<f32>, v2: vec3<f32>) -> vec3<f32> {
    let cos_theta = clamp(dot(v1, v2), -1.0, 1.0);
    let theta = acos(cos_theta);
    let cross_v = cross(v1, v2);
    let sin_theta = length(cross_v);
    if (sin_theta < AL_MIN_SIN) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let result = cross_v * (theta / sin_theta);
    if (al_vec_is_finite(result)) {
        return result;
    }
    return vec3<f32>(0.0, 0.0, 0.0);
}

fn al_integrate_edge(v1: vec3<f32>, v2: vec3<f32>) -> f32 {
    return al_integrate_edge_vec(v1, v2).z;
}

// Intersection of segment `a -> b` with the `z = 0` plane (golden
// `intersect_horizon`); `w = 1` marks a valid finite hit, `w = 0` none.
fn al_intersect_horizon(a: vec3<f32>, b: vec3<f32>) -> vec4<f32> {
    let dz = a.z - b.z;
    if (abs(dz) < 1.0e-12) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let t = a.z / dz;
    if (!(t >= 0.0 && t <= 1.0)) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let p = a + (b - a) * t;
    if (al_vec_is_finite(p)) {
        return vec4<f32>(p, 1.0);
    }
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}

// Normalised clamped-cosine form factor `F` in `[0, 1]` of the quad (golden
// `polygon_form_factor`): Sutherland-Hodgman horizon clip against `z = 0`,
// project survivors onto the unit sphere, sum the edge integrals, `/ 2*pi`.
fn al_polygon_form_factor(input: array<vec3<f32>, 16>, n: u32) -> f32 {
    var clipped: array<vec3<f32>, 16>;
    var cc = 0u;
    for (var i = 0u; i < n; i = i + 1u) {
        let cur = input[i];
        let prev = input[(i + n - 1u) % n];
        let cur_in = cur.z >= 0.0;
        let prev_in = prev.z >= 0.0;
        if (cur_in) {
            if (!prev_in) {
                let hit = al_intersect_horizon(prev, cur);
                if (hit.w > 0.5) {
                    clipped[cc] = hit.xyz;
                    cc = cc + 1u;
                }
            }
            clipped[cc] = cur;
            cc = cc + 1u;
        } else if (prev_in) {
            let hit = al_intersect_horizon(prev, cur);
            if (hit.w > 0.5) {
                clipped[cc] = hit.xyz;
                cc = cc + 1u;
            }
        }
    }
    if (cc < 3u) {
        return 0.0;
    }
    var dirs: array<vec3<f32>, 16>;
    var k = 0u;
    for (var i = 0u; i < cc; i = i + 1u) {
        let p = clipped[i];
        let len_sq = dot(p, p);
        if (len_sq <= AL_MIN_LEN_SQ) {
            continue;
        }
        let d = p / sqrt(len_sq);
        if (dot(d, d) > 0.5) {
            dirs[k] = d;
            k = k + 1u;
        }
    }
    if (k < 3u) {
        return 0.0;
    }
    var sum = 0.0;
    for (var i = 0u; i < k; i = i + 1u) {
        let v1 = dirs[i];
        let v2 = dirs[(i + 1u) % k];
        sum = sum + al_integrate_edge(v1, v2);
    }
    let f = sum / AL_TWO_PI;
    if (al_is_finite(f)) {
        return clamp(f, 0.0, 1.0);
    }
    return 0.0;
}

fn al_polygon_form_factor_quad(input: array<vec3<f32>, 4>) -> f32 {
    var polygon: array<vec3<f32>, 16>;
    for (var i = 0u; i < 4u; i = i + 1u) {
        polygon[i] = input[i];
    }
    return al_polygon_form_factor(polygon, 4u);
}

// Applies the `LTC` inverse transform `M-inverse` to a direction (golden
// `LtcCoeffs::apply`), re-parameterised to take the sampled coefficients.
fn al_apply(c: AlCoeffs, d: vec3<f32>) -> vec3<f32> {
    let a00 = c.coeffs0.x;
    let a02 = c.coeffs0.y;
    let a11 = c.coeffs0.z;
    let a20 = c.coeffs0.w;
    let a22 = c.coeffs1.x;
    return vec3<f32>(
        a00 * d.x + a02 * d.z,
        a11 * d.y,
        a20 * d.x + a22 * d.z,
    );
}

// `LTC` specular response of the quad (golden `quad_ltc_evaluate`): transform
// each corner by `M-inverse`, evaluate the form factor, scale by amplitude.
fn al_ltc_evaluate_quad(c: AlCoeffs, p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>, p3: vec3<f32>) -> f32 {
    var pts: array<vec3<f32>, 4>;
    pts[0] = al_apply(c, p0);
    pts[1] = al_apply(c, p1);
    pts[2] = al_apply(c, p2);
    pts[3] = al_apply(c, p3);
    for (var i = 0u; i < 4u; i = i + 1u) {
        if (!al_vec_is_finite(pts[i])) {
            pts[i] = vec3<f32>(0.0, 0.0, 0.0);
        }
    }
    let f = al_polygon_form_factor_quad(pts);
    let amplitude = clamp(c.coeffs1.y, 0.0, 1.0);
    let r = amplitude * f;
    if (al_is_finite(r)) {
        return max(r, 0.0);
    }
    return 0.0;
}

fn al_ltc_evaluate_polygon(c: AlCoeffs, input: array<vec3<f32>, 16>, n: u32) -> f32 {
    var transformed: array<vec3<f32>, 16>;
    for (var i = 0u; i < n; i = i + 1u) {
        transformed[i] = al_apply(c, input[i]);
        if (!al_vec_is_finite(transformed[i])) {
            transformed[i] = vec3<f32>(0.0, 0.0, 0.0);
        }
    }
    let form_factor = al_polygon_form_factor(transformed, n);
    let result = clamp(c.coeffs1.y, 0.0, 1.0) * form_factor;
    if (al_is_finite(result)) {
        return max(result, 0.0);
    }
    return 0.0;
}

// Manual bilinear fetch of the `LTC` LUT (the device lacks `FLOAT32_FILTERABLE`
// so no sampler is bound): column (x) indexes `n.v`, row (y) indexes roughness,
// matching the row-major bake in `shading/area_light/resources.rs`. The result
// is sanitised to the identity transform if any channel is non-finite.
fn al_sample_lut(n_dot_v: f32, roughness: f32) -> AlCoeffs {
    let dims = textureDimensions(area_light_ltc_coeffs);
    let w = f32(dims.x);
    let h = f32(dims.y);
    let nv = clamp(n_dot_v, 0.0, 1.0);
    let rough = clamp(roughness, 0.0, 1.0);
    let fx = clamp(nv * w - 0.5, 0.0, w - 1.0);
    let fy = clamp(rough * h - 0.5, 0.0, h - 1.0);
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, dims.x - 1u);
    let y1 = min(y0 + 1u, dims.y - 1u);
    let tx = fx - floor(fx);
    let ty = fy - floor(fy);

    let c00 = textureLoad(area_light_ltc_coeffs, vec2<u32>(x0, y0), 0);
    let c10 = textureLoad(area_light_ltc_coeffs, vec2<u32>(x1, y0), 0);
    let c01 = textureLoad(area_light_ltc_coeffs, vec2<u32>(x0, y1), 0);
    let c11 = textureLoad(area_light_ltc_coeffs, vec2<u32>(x1, y1), 0);
    let coeffs0 = mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);

    let a00 = textureLoad(area_light_ltc_amp, vec2<u32>(x0, y0), 0);
    let a10 = textureLoad(area_light_ltc_amp, vec2<u32>(x1, y0), 0);
    let a01 = textureLoad(area_light_ltc_amp, vec2<u32>(x0, y1), 0);
    let a11v = textureLoad(area_light_ltc_amp, vec2<u32>(x1, y1), 0);
    let amp = mix(mix(a00, a10, tx), mix(a01, a11v, tx), ty);

    var out: AlCoeffs;
    if (al_vec_is_finite(coeffs0.xyz) && al_is_finite(coeffs0.w) && al_is_finite(amp.x) && al_is_finite(amp.y)) {
        out.coeffs0 = coeffs0;
        out.coeffs1 = vec4<f32>(amp.x, clamp(amp.y, 0.0, 1.0), 0.0, 0.0);
    } else {
        out.coeffs0 = vec4<f32>(1.0, 0.0, 1.0, 0.0);
        out.coeffs1 = vec4<f32>(1.0, 1.0, 0.0, 0.0);
    }
    return out;
}

// Projects a world-space offset into the orthonormal shading frame whose
// normal is `+Z` (the LTC convention).
fn al_to_frame(w: vec3<f32>, t1: vec3<f32>, t2: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(t1, w), dot(t2, w), dot(n, w));
}

// Returns `vec2(specular_form_factor, diffuse_form_factor)` for one rectangle
// light at shaded point `p` with normal `n`, view `v` and sampled coefficients.
fn al_evaluate(n: vec3<f32>, v: vec3<f32>, p: vec3<f32>, light: AreaLight, coeffs: AlCoeffs) -> vec2<f32> {
    // The usual tangent `normalize(v - n * dot(n, v))` degenerates to zero when
    // the view is parallel to the normal (perpendicular viewing), collapsing
    // every quad corner onto `+Z` and yielding a spurious zero form factor.
    // Fall back to any stable axis perpendicular to the normal: at normal
    // incidence the lobe is rotationally symmetric about `+Z`, so the in-plane
    // choice is immaterial. Byte-exact twin of the CPU golden
    // `principled_area_contribution`.
    let projected = v - n * dot(n, v);
    var t1: vec3<f32>;
    if (dot(projected, projected) > 1.0e-12) {
        t1 = normalize(projected);
    } else {
        var helper = vec3<f32>(0.0, 1.0, 0.0);
        if (abs(n.y) >= 0.999) {
            helper = vec3<f32>(1.0, 0.0, 0.0);
        }
        t1 = normalize(cross(helper, n));
    }
    let t2 = cross(n, t1);
    let center = vec3<f32>(light.pos_x, light.pos_y, light.pos_z);
    let axis_u = vec3<f32>(light.axis_u_x, light.axis_u_y, light.axis_u_z);
    let axis_v = vec3<f32>(light.axis_v_x, light.axis_v_y, light.axis_v_z);
    let eu = axis_u * light.half_width;
    let ev = axis_v * light.half_height;
    // Counter-clockwise corners: c-u-v, c+u-v, c+u+v, c-u+v.
    let p0 = al_to_frame(center - eu - ev - p, t1, t2, n);
    let p1 = al_to_frame(center + eu - ev - p, t1, t2, n);
    let p2 = al_to_frame(center + eu + ev - p, t1, t2, n);
    let p3 = al_to_frame(center - eu + ev - p, t1, t2, n);
    let spec = al_ltc_evaluate_quad(coeffs, p0, p1, p2, p3);
    var dpts: array<vec3<f32>, 4>;
    dpts[0] = p0;
    dpts[1] = p1;
    dpts[2] = p2;
    dpts[3] = p3;
    let diff = al_polygon_form_factor_quad(dpts);
    return vec2<f32>(spec, diff);
}

// Disk and tube emitters use bounded deterministic polygon estimators. The
// disk is an octagon and the tube is a convex capsule hull; both share the
// same LTC transform and horizon clipping as the rectangle path.
fn al_evaluate_shape(n: vec3<f32>, v: vec3<f32>, p: vec3<f32>, light: AreaLight, coeffs: AlCoeffs) -> vec2<f32> {
    if (light.shape == AL_SHAPE_RECT) {
        return al_evaluate(n, v, p, light, coeffs);
    }

    let projected = v - n * dot(n, v);
    var t1: vec3<f32>;
    if (dot(projected, projected) > 1.0e-12) {
        t1 = normalize(projected);
    } else {
        var helper = vec3<f32>(0.0, 1.0, 0.0);
        if (abs(n.y) >= 0.999) {
            helper = vec3<f32>(1.0, 0.0, 0.0);
        }
        t1 = normalize(cross(helper, n));
    }
    let t2 = cross(n, t1);
    let center = vec3<f32>(light.pos_x, light.pos_y, light.pos_z);
    let axis_u = brdf_normalize_or(vec3<f32>(light.axis_u_x, light.axis_u_y, light.axis_u_z), vec3<f32>(1.0, 0.0, 0.0));
    let axis_v = brdf_normalize_or(vec3<f32>(light.axis_v_x, light.axis_v_y, light.axis_v_z), vec3<f32>(0.0, 1.0, 0.0));
    let q = 0.70710678118;
    var points: array<vec3<f32>, 16>;
    var count = 0u;

    if (light.shape == AL_SHAPE_DISK) {
        let radius = max(light.radius, 0.0);
        points[0] = center + axis_u * radius - p;
        points[1] = center + (axis_u + axis_v) * q * radius - p;
        points[2] = center + axis_v * radius - p;
        points[3] = center + (-axis_u + axis_v) * q * radius - p;
        points[4] = center - axis_u * radius - p;
        points[5] = center + (-axis_u - axis_v) * q * radius - p;
        points[6] = center - axis_v * radius - p;
        points[7] = center + (axis_u - axis_v) * q * radius - p;
        count = 8u;
    } else {
        let half_length = max(light.half_width, 0.0);
        let radius = light.radius;
        // Ordered ten-vertex convex capsule hull in the segment/perpendicular
        // plane. The CPU oracle uses the identical constants and winding.
        points[0] = center - axis_u * half_length - axis_v * radius - p;
        points[1] = center + axis_u * half_length - axis_v * radius - p;
        points[2] = center + axis_u * (half_length + q * radius) - axis_v * (q * radius) - p;
        points[3] = center + axis_u * (half_length + radius) - p;
        points[4] = center + axis_u * (half_length + q * radius) + axis_v * (q * radius) - p;
        points[5] = center + axis_u * half_length + axis_v * radius - p;
        points[6] = center - axis_u * half_length + axis_v * radius - p;
        points[7] = center - axis_u * (half_length + q * radius) + axis_v * (q * radius) - p;
        points[8] = center - axis_u * (half_length + radius) - p;
        points[9] = center - axis_u * (half_length + q * radius) - axis_v * (q * radius) - p;
        count = 10u;
    }

    var frame_points: array<vec3<f32>, 16>;
    for (var i = 0u; i < count; i = i + 1u) {
        frame_points[i] = al_to_frame(points[i], t1, t2, n);
    }
    let diffuse = al_polygon_form_factor(frame_points, count);
    let specular = al_ltc_evaluate_polygon(coeffs, frame_points, count);
    return vec2<f32>(specular, diffuse);
}

// Accumulates every resident extended area light at the shaded surface. The
// specular lobe uses the `LTC`-fit transform (so it tracks roughness), the
// diffuse lobe the identity clamped-cosine form factor; disk and tube records
// use bounded polygon estimators. No `env_brdf` factor is applied so this never
// double-counts the image-based specular already folded into the indirect term.
fn accumulate_area_lights(lit: SurfaceSample, frame: ShadingFrame, world_position: vec3<f32>) -> vec3<f32> {
    let count = arrayLength(&area_lights);
    let n = brdf_normalize_or(frame.normal, vec3<f32>(0.0, 1.0, 0.0));
    let v = brdf_normalize_or(frame.view, n);
    let n_dot_v = max(dot(n, v), 1.0e-4);
    let roughness = clamp(lit.perceptual_roughness, 0.0, 1.0);
    let f0 = indirect_f0(lit);
    let diffuse_color = lit.base_color * (1.0 - clamp(lit.metallic, 0.0, 1.0));
    let coeffs = al_sample_lut(n_dot_v, roughness);

    var total = vec3<f32>(0.0, 0.0, 0.0);
    for (var i = 0u; i < count; i = i + 1u) {
        let light = area_lights[i];
        if (!al_area_light_is_valid(light)) {
            continue;
        }
        let center = vec3<f32>(light.pos_x, light.pos_y, light.pos_z);
        let axis_u = vec3<f32>(light.axis_u_x, light.axis_u_y, light.axis_u_z);
        let axis_v = vec3<f32>(light.axis_v_x, light.axis_v_y, light.axis_v_z);
        // One-sided emitters cull receivers behind the emitter plane.
        let lnormal = brdf_normalize_or(cross(axis_u, axis_v), vec3<f32>(0.0, 0.0, 1.0));
        if (light.two_sided == 0u && light.shape != AL_SHAPE_TUBE && dot(world_position - center, lnormal) < 0.0) {
            continue;
        }
        // Optional smooth range window (`range <= 0` disables it).
        var atten = 1.0;
        if (light.range > 0.0) {
            let dist = length(center - world_position);
            if (dist >= light.range) {
                continue;
            }
            let x = clamp(1.0 - dist / light.range, 0.0, 1.0);
            atten = x * x;
        }
        let ff = al_evaluate_shape(n, v, world_position, light, coeffs);
        let radiance = vec3<f32>(light.color_x, light.color_y, light.color_z) * light.intensity;
        let contribution = radiance * (f0 * ff.x + diffuse_color * ff.y) * atten;
        if (al_vec_is_finite(contribution)) {
            total = total + contribution;
        }
    }
    if (!al_vec_is_finite(total)) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    return total;
}

// Converts a Rect/Disk/Capsule area light into an equivalent `DirectLightSample`
// for the specialized toon / hair / water lobes using the
// Most-Representative-Point technique (Karis 2013). The GGX-family closures
// take the full LTC `accumulate_area_lights` term instead; these lobes use
// specialized BRDFs for which the raw LTC specular transform is meaningless.
// `visibility < 0` signals a non-contributing light the caller must skip. This
// is the byte-exact twin of the CPU `area_representative_sample` oracle.
fn rect_representative_sample(world_position: vec3<f32>, normal_in: vec3<f32>, light: AreaLight) -> DirectLightSample {
    var out: DirectLightSample;
    out.direction = vec3<f32>(0.0, 1.0, 0.0);
    out.illuminance = vec3<f32>(0.0, 0.0, 0.0);
    out.visibility = -1.0;

    // Unknown shapes and degenerate / disabled records contribute nothing.
    if (!al_area_light_is_valid(light)) {
        return out;
    }

    let center = vec3<f32>(light.pos_x, light.pos_y, light.pos_z);
    let axis_u = vec3<f32>(light.axis_u_x, light.axis_u_y, light.axis_u_z);
    let axis_v = vec3<f32>(light.axis_v_x, light.axis_v_y, light.axis_v_z);
    let n = brdf_normalize_or(normal_in, vec3<f32>(0.0, 1.0, 0.0));

    // Planar emitters cull receivers strictly behind their front face. A
    // capsule is volumetric and therefore always contributes from both sides.
    if (light.shape != AL_SHAPE_TUBE && light.two_sided == 0u) {
        let lnormal = brdf_normalize_or(cross(axis_u, axis_v), vec3<f32>(0.0, 0.0, 1.0));
        if (dot(world_position - center, lnormal) < 0.0) {
            return out;
        }
    }

    if (light.shape != AL_SHAPE_RECT) {
        let au = brdf_normalize_or(axis_u, vec3<f32>(1.0, 0.0, 0.0));
        let av = brdf_normalize_or(axis_v, vec3<f32>(0.0, 1.0, 0.0));
        let to_receiver = world_position - center;
        var closest = center;
        if (light.shape == AL_SHAPE_DISK) {
            let u = dot(to_receiver, au);
            let v = dot(to_receiver, av);
            let radial = au * u + av * v;
            let radial_len = length(radial);
            closest = center + radial;
            if (radial_len > light.radius) {
                closest = center + radial * (light.radius / max(radial_len, 1.0e-5));
            }
        } else {
            let half_length = max(light.half_width, 0.0);
            let segment_point = center + au * clamp(dot(to_receiver, au), -half_length, half_length);
            let radial = world_position - segment_point;
            let radial_len = length(radial);
            closest = segment_point;
            if (radial_len > light.radius) {
                closest = segment_point + radial * (light.radius / max(radial_len, 1.0e-5));
            }
        }
        let direction = brdf_normalize_or(closest - world_position, n);
        let n_dot_l = max(dot(n, direction), 1.0e-3);
        var identity: AlCoeffs;
        identity.coeffs0 = vec4<f32>(1.0, 0.0, 1.0, 0.0);
        identity.coeffs1 = vec4<f32>(1.0, 1.0, 0.0, 0.0);
        let ff = al_evaluate_shape(n, n, world_position, light, identity).y;
        var atten = 1.0;
        if (light.range > 0.0) {
            let dist = length(center - world_position);
            if (dist >= light.range) {
                return out;
            }
            let x = clamp(1.0 - dist / light.range, 0.0, 1.0);
            atten = x * x;
        }
        let radiance = vec3<f32>(light.color_x, light.color_y, light.color_z) * light.intensity;
        out.direction = direction;
        out.illuminance = radiance * (ff / n_dot_l) * atten;
        if (al_vec_is_finite(out.illuminance) && ff > 0.0) {
            out.visibility = 1.0;
        } else {
            out.visibility = 0.0;
        }
        return out;
    }

    // Optional smooth range window (`range <= 0` disables it).
    var atten = 1.0;
    if (light.range > 0.0) {
        let dist = length(center - world_position);
        if (dist >= light.range) {
            return out;
        }
        let x = clamp(1.0 - dist / light.range, 0.0, 1.0);
        atten = x * x;
    }

    // Clamped-cosine form factor in an orthonormal LTC frame about the normal.
    // The clamped cosine only reads the +Z (normal) component, so any stable
    // in-plane axis works; this is view-independent.
    var helper = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(n.y) >= 0.999) {
        helper = vec3<f32>(1.0, 0.0, 0.0);
    }
    let tangent = normalize(cross(helper, n));
    let bitangent = cross(n, tangent);
    let eu = axis_u * light.half_width;
    let ev = axis_v * light.half_height;
    // Counter-clockwise corners: c-u-v, c+u-v, c+u+v, c-u+v.
    var corners: array<vec3<f32>, 4>;
    corners[0] = al_to_frame(center - eu - ev - world_position, tangent, bitangent, n);
    corners[1] = al_to_frame(center + eu - ev - world_position, tangent, bitangent, n);
    corners[2] = al_to_frame(center + eu + ev - world_position, tangent, bitangent, n);
    corners[3] = al_to_frame(center - eu + ev - world_position, tangent, bitangent, n);
    let form_factor = al_polygon_form_factor_quad(corners);
    if (form_factor <= 0.0 || !al_is_finite(form_factor)) {
        return out;
    }

    // Representative direction: toward the point on the rectangle nearest the
    // receiver (places the specialized specular highlight). Axes are
    // renormalized defensively so a mildly non-unit axis still clamps against
    // true world distances.
    let au = brdf_normalize_or(axis_u, vec3<f32>(1.0, 0.0, 0.0));
    let av = brdf_normalize_or(axis_v, vec3<f32>(0.0, 1.0, 0.0));
    let d = world_position - center;
    let cu = clamp(dot(d, au), -light.half_width, light.half_width);
    let cv = clamp(dot(d, av), -light.half_height, light.half_height);
    let closest = center + au * cu + av * cv;
    let direction = brdf_normalize_or(closest - world_position, n);
    let n_dot_l = max(dot(n, direction), 1.0e-3);

    // `illuminance = radiance * F_diff / NdotL * atten`, so a lobe's own
    // trailing `* NdotL` reproduces the analytic Lambert area result.
    let radiance = vec3<f32>(light.color_x, light.color_y, light.color_z) * light.intensity;
    let illuminance = radiance * (form_factor / n_dot_l * atten);
    if (!al_vec_is_finite(illuminance)) {
        return out;
    }

    out.direction = direction;
    out.illuminance = illuminance;
    out.visibility = 1.0;
    return out;
}

struct DirectResponse {
    radiance: vec3<f32>,
    direct: vec3<f32>,
    transmission: vec3<f32>,
}

// Physically based integrator shared by every lit closure. Accumulates the
// principled GGX lobe over all analytic lights, then adds the indirect and
// emissive terms exactly once. Mirrors the CPU `_ =>` principled branch.
fn shade_principled(
    lit: SurfaceSample,
    frame: ShadingFrame,
    world_position: vec3<f32>,
    indirect: vec3<f32>,
    emissive: vec3<f32>,
    env: LightEnvironment,
    slice: ClusterSlice,
    // §17.6 measured lobe: the bound table's heap slot (`u32::MAX` when the
    // material binds none) and its authored (weight, phi_d, scale).
    measured_slot: u32,
    measured_params: vec4<f32>,
) -> DirectResponse {
    var accumulated = vec3<f32>(0.0);
    var reflected = vec3<f32>(0.0);
    var transmitted = vec3<f32>(0.0);
    // The view- and material-only albedo terms are identical for every light, so
    // they are computed **once per pixel** and threaded into each per-light
    // evaluation instead of being recomputed per light. Mirrors
    // `resolve.rs::shade_principled`.
    let pre = principled_pre(lit, frame);

    let directional_total = min(env.directional_count, arrayLength(&directional_lights));
    for (var i = 0u; i < directional_total; i = i + 1u) {
        let sample = sample_directional_shadowed(i, frame, world_position);
        let direct = to_direct_sample(sample);
        let channels = principled_direct_channels_with(lit, frame, direct, pre);
        accumulated = accumulated + channels.radiance;
        reflected = reflected + channels.direct;
        transmitted = transmitted + channels.transmission;
        if measured_slot != 0xFFFFFFFFu && measured_params.x > 0.0 {
            let measured = measured_params.w * measured_direct(
                measured_slot,
                measured_params.y,
                measured_params.z,
                measured_params.x,
                frame,
                direct,
            );
            accumulated = accumulated + measured;
            reflected = reflected + measured;
        }
    }

    let punctual_total = min(env.punctual_count, arrayLength(&punctual_lights));
    let punctual_loop = select(punctual_total, slice.count, slice.use_clusters != 0u);
    for (var s = 0u; s < punctual_loop; s = s + 1u) {
        var punctual_i = s;
        if slice.use_clusters != 0u {
            let idx_pos = slice.offset + s;
            if idx_pos >= arrayLength(&cluster_indices) { break; }
            punctual_i = cluster_indices[idx_pos];
        }
        if punctual_i >= arrayLength(&punctual_lights) { continue; }
        let sample = sample_punctual_shadowed(punctual_i, frame, world_position);
        if sample.valid == 0.0 {
            continue;
        }
        let direct = to_direct_sample(sample);
        let channels = principled_direct_channels_with(lit, frame, direct, pre);
        accumulated = accumulated + channels.radiance;
        reflected = reflected + channels.direct;
        transmitted = transmitted + channels.transmission;
        if measured_slot != 0xFFFFFFFFu && measured_params.x > 0.0 {
            let measured = measured_params.w * measured_direct(
                measured_slot,
                measured_params.y,
                measured_params.z,
                measured_params.x,
                frame,
                direct,
            );
            accumulated = accumulated + measured;
            reflected = reflected + measured;
        }
    }

    let area = accumulate_area_lights(lit, frame, world_position);
    accumulated = accumulated + area;
    reflected = reflected + area;
    return DirectResponse(accumulated + indirect + emissive, reflected, transmitted);
}

// Head-frame face-shadow inputs threaded into the toon integrator. `active`
// `enabled` gates the whole feature; the (forward, right, up) axes are the
// world-space local X/Y/Z (see the transform block in the entry point), and
// `tex_offset`/`tex_count`/`uv` locate the baked SDF map row in the shared
// material texture table.
struct FaceShadow {
    enabled: u32,
    softness: f32,
    forward: vec3<f32>,
    right: vec3<f32>,
    up: vec3<f32>,
    tex_offset: u32,
    tex_count: u32,
    uv: vec2<f32>,
}

// Neutral value: the feature is off and the axes are the canonical head frame,
// so any accidental evaluation degrades to a fully lit face.
fn face_shadow_disabled() -> FaceShadow {
    var f: FaceShadow;
    f.enabled = 0u;
    f.softness = 0.1;
    f.forward = vec3<f32>(0.0, 0.0, 1.0);
    f.right = vec3<f32>(1.0, 0.0, 0.0);
    f.up = vec3<f32>(0.0, 1.0, 0.0);
    f.tex_offset = 0u;
    f.tex_count = 0u;
    f.uv = vec2<f32>(0.0, 0.0);
    return f;
}

// Scans the material's texture rows for the measured-BRDF table (§17.6) and
// returns its bindless heap slot, or `u32::MAX` when the material binds none.
// The scan lives here (not in the lobe module) because this is where the
// material texture table is declared — the same reason the face-SDF scan above
// does.
fn measured_table_slot_of(tex_offset: u32, tex_count: u32) -> u32 {
    let tex_physical = arrayLength(&material_textures);
    for (var i = tex_offset;
        i < tex_physical && i - tex_offset < tex_count;
        i = i + 1u) {
        let record = material_textures[i];
        if record.semantic == SEMANTIC_MEASURED_BRDF {
            if material_texture_record_is_valid(record) {
                return record.index;
            }
            break;
        }
    }
    return 0xFFFFFFFFu;
}

// Scans the material's texture rows for the `SEMANTIC_FACE_SDF` map and returns
// its `.x` channel at `uv`. Returns 1.0 (fully lit) when no such row is bound,
// so a mis-authored material never darkens the face. Mirrors the resolve
// texture-fold loop's bounds (logical count + physical table length).
fn face_shadow_sample_sdf(tex_offset: u32, tex_count: u32, uv: vec2<f32>) -> f32 {
    let tex_physical = arrayLength(&material_textures);
    for (var i = tex_offset;
        i < tex_physical && i - tex_offset < tex_count;
        i = i + 1u) {
        let record = material_textures[i];
        if record.semantic == SEMANTIC_FACE_SDF {
            // The face-shadow SDF is an authored *mask*, not a filtered albedo:
            // it is evaluated as a geometric term against the surface frame, so
            // it stays on the base level (a mip-blurred mask would be a
            // differently-shaped term, not a smoother one).
            return sample_texture_slot(record, uv, 0.0).x;
        }
    }
    return 1.0;
}

// Non-photoreal integrator: the quantized toon lobe over every analytic light,
// plus indirect and emissive. Mirrors the CPU builtin Npr arm.
fn stylized_for_material(base: StylizedParams, parameters: PrismSurfaceParameters) -> StylizedParams {
    var result = base;
    result.ramp_softness = result.ramp_softness * parameters.npr_stylized_ramp_softness;
    result.specular_intensity = result.specular_intensity * parameters.npr_stylized_specular_scale;
    result.rim_intensity = result.rim_intensity * parameters.npr_stylized_rim_scale;
    return result;
}

fn shade_toon(
    lit: SurfaceSample,
    frame: ShadingFrame,
    world_position: vec3<f32>,
    indirect: vec3<f32>,
    emissive: vec3<f32>,
    env: LightEnvironment,
    slice: ClusterSlice,
    parameters: PrismSurfaceParameters,
    face: FaceShadow,
) -> DirectResponse {
    var accumulated = vec3<f32>(0.0);
    let stylized = stylized_for_material(env.stylized, parameters);

    let directional_total = min(env.directional_count, arrayLength(&directional_lights));
    for (var i = 0u; i < directional_total; i = i + 1u) {
        var sample = sample_directional_shadowed(i, frame, world_position);
        // Stylized face shadow: the key (index 0) directional light drives a
        // baked SDF map in the head frame instead of the geometric N.L. The map
        // is authored for the light on the character's right and mirrored across
        // u for the left; the forward cosine sets the SDF threshold. This
        // multiplies the shadow visibility so it composes with cascaded/virtual
        // shadow occlusion already folded into `sample.visibility`.
        if face.enabled != 0u && i == 0u {
            let cosines = face_shadow_light_cosines(face.forward, face.right, face.up, sample.direction);
            var uv = face.uv;
            if face_shadow_flip_u(cosines.y) {
                uv = vec2<f32>(1.0 - uv.x, uv.y);
            }
            let sdf = face_shadow_sample_sdf(face.tex_offset, face.tex_count, uv);
            sample.visibility = sample.visibility * evaluate_face_shadow(sdf, cosines.x, face.softness);
        }
        accumulated = accumulated + stylized_direct(lit, frame, to_direct_sample(sample), stylized);
    }

    let punctual_total = min(env.punctual_count, arrayLength(&punctual_lights));
    let punctual_loop = select(punctual_total, slice.count, slice.use_clusters != 0u);
    for (var s = 0u; s < punctual_loop; s = s + 1u) {
        var punctual_i = s;
        if slice.use_clusters != 0u {
            let idx_pos = slice.offset + s;
            if idx_pos >= arrayLength(&cluster_indices) { break; }
            punctual_i = cluster_indices[idx_pos];
        }
        if punctual_i >= arrayLength(&punctual_lights) { continue; }
        let sample = sample_punctual_shadowed(punctual_i, frame, world_position);
        if sample.valid == 0.0 {
            continue;
        }
        accumulated = accumulated + stylized_direct(lit, frame, to_direct_sample(sample), stylized);
    }

    let area_count = arrayLength(&area_lights);
    for (var a = 0u; a < area_count; a = a + 1u) {
        let area_sample = rect_representative_sample(world_position, frame.normal, area_lights[a]);
        if (area_sample.visibility < 0.0) {
            continue;
        }
        accumulated = accumulated + stylized_direct(lit, frame, area_sample, stylized);
    }

    return DirectResponse(accumulated + indirect + emissive, accumulated, vec3<f32>(0.0));
}

// Cloth integrator: the fabric lobe over every analytic light, plus indirect
// and emissive. Mirrors the CPU Lit fuzz lobe arm.
fn shade_cloth(
    lit: SurfaceSample,
    frame: ShadingFrame,
    world_position: vec3<f32>,
    indirect: vec3<f32>,
    emissive: vec3<f32>,
    env: LightEnvironment,
    slice: ClusterSlice,
) -> vec3<f32> {
    var accumulated = vec3<f32>(0.0);
    // The view- and material-only albedo terms are identical for every light, so
    // they are computed **once per pixel** and threaded into each per-light
    // evaluation instead of being recomputed per light. Mirrors
    // `resolve.rs::shade_principled`.
    let pre = principled_pre(lit, frame);

    let directional_total = min(env.directional_count, arrayLength(&directional_lights));
    for (var i = 0u; i < directional_total; i = i + 1u) {
        let sample = sample_directional_shadowed(i, frame, world_position);
        accumulated = accumulated + cloth_direct(lit, frame, to_direct_sample(sample));
    }

    let punctual_total = min(env.punctual_count, arrayLength(&punctual_lights));
    let punctual_loop = select(punctual_total, slice.count, slice.use_clusters != 0u);
    for (var s = 0u; s < punctual_loop; s = s + 1u) {
        var punctual_i = s;
        if slice.use_clusters != 0u {
            let idx_pos = slice.offset + s;
            if idx_pos >= arrayLength(&cluster_indices) { break; }
            punctual_i = cluster_indices[idx_pos];
        }
        if punctual_i >= arrayLength(&punctual_lights) { continue; }
        let sample = sample_punctual_shadowed(punctual_i, frame, world_position);
        if sample.valid == 0.0 {
            continue;
        }
        accumulated = accumulated + cloth_direct(lit, frame, to_direct_sample(sample));
    }

    accumulated = accumulated + accumulate_area_lights(lit, frame, world_position);
    return accumulated + indirect + emissive;
}

// Integrates the subsurface (SSS) lobe over every analytic light. Mirrors the
// CPU `shade_subsurface` closure; the lobe accepts back-facing lights so
// radiance can transmit through thin geometry.
fn shade_subsurface(
    lit: SurfaceSample,
    frame: ShadingFrame,
    world_position: vec3<f32>,
    indirect: vec3<f32>,
    emissive: vec3<f32>,
    env: LightEnvironment,
    slice: ClusterSlice,
) -> vec3<f32> {
    var accumulated = vec3<f32>(0.0);
    // The view- and material-only albedo terms are identical for every light, so
    // they are computed **once per pixel** and threaded into each per-light
    // evaluation instead of being recomputed per light. Mirrors
    // `resolve.rs::shade_principled`.
    let pre = principled_pre(lit, frame);

    let directional_total = min(env.directional_count, arrayLength(&directional_lights));
    for (var i = 0u; i < directional_total; i = i + 1u) {
        let sample = sample_directional_shadowed(i, frame, world_position);
        accumulated = accumulated + subsurface_direct(lit, frame, to_direct_sample(sample));
    }

    let punctual_total = min(env.punctual_count, arrayLength(&punctual_lights));
    let punctual_loop = select(punctual_total, slice.count, slice.use_clusters != 0u);
    for (var s = 0u; s < punctual_loop; s = s + 1u) {
        var punctual_i = s;
        if slice.use_clusters != 0u {
            let idx_pos = slice.offset + s;
            if idx_pos >= arrayLength(&cluster_indices) { break; }
            punctual_i = cluster_indices[idx_pos];
        }
        if punctual_i >= arrayLength(&punctual_lights) { continue; }
        let sample = sample_punctual_shadowed(punctual_i, frame, world_position);
        if sample.valid == 0.0 {
            continue;
        }
        accumulated = accumulated + subsurface_direct(lit, frame, to_direct_sample(sample));
    }

    accumulated = accumulated + accumulate_area_lights(lit, frame, world_position);
    return accumulated + indirect + emissive;
}

// Integrates the hair (strand) lobe over every analytic light. Mirrors the CPU
// `shade_hair` closure: the Kajiya-Kay diffuse survives backward grazing light
// so the fibre keeps its translucent rim, while the two shifted Scheuermann
// highlights ride the strand tangent. Emissive is folded back exactly once.
fn shade_hair(
    lit: SurfaceSample,
    frame: ShadingFrame,
    world_position: vec3<f32>,
    indirect: vec3<f32>,
    emissive: vec3<f32>,
    env: LightEnvironment,
    slice: ClusterSlice,
) -> DirectResponse {
    var accumulated = vec3<f32>(0.0);
    // The view- and material-only albedo terms are identical for every light, so
    // they are computed **once per pixel** and threaded into each per-light
    // evaluation instead of being recomputed per light. Mirrors
    // `resolve.rs::shade_principled`.
    let pre = principled_pre(lit, frame);

    let directional_total = min(env.directional_count, arrayLength(&directional_lights));
    for (var i = 0u; i < directional_total; i = i + 1u) {
        let sample = sample_directional_shadowed(i, frame, world_position);
        accumulated = accumulated + hair_direct(lit, frame, to_direct_sample(sample));
    }

    let punctual_total = min(env.punctual_count, arrayLength(&punctual_lights));
    let punctual_loop = select(punctual_total, slice.count, slice.use_clusters != 0u);
    for (var s = 0u; s < punctual_loop; s = s + 1u) {
        var punctual_i = s;
        if slice.use_clusters != 0u {
            let idx_pos = slice.offset + s;
            if idx_pos >= arrayLength(&cluster_indices) { break; }
            punctual_i = cluster_indices[idx_pos];
        }
        if punctual_i >= arrayLength(&punctual_lights) { continue; }
        let sample = sample_punctual_shadowed(punctual_i, frame, world_position);
        if sample.valid == 0.0 {
            continue;
        }
        accumulated = accumulated + hair_direct(lit, frame, to_direct_sample(sample));
    }

    let area_count = arrayLength(&area_lights);
    for (var a = 0u; a < area_count; a = a + 1u) {
        let area_sample = rect_representative_sample(world_position, frame.normal, area_lights[a]);
        if (area_sample.visibility < 0.0) {
            continue;
        }
        accumulated = accumulated + hair_direct(lit, frame, area_sample);
    }

    return DirectResponse(accumulated + indirect + emissive, accumulated, vec3<f32>(0.0));
}

// Water integrator: the single-layer water lobe over every analytic light,
// plus indirect and emissive. Mirrors the CPU Lit water feature
// arm; the Fresnel split routes energy between the surface glint and the
// Beer-Lambert-absorbed refracted body.
fn shade_water(
    lit: SurfaceSample,
    frame: ShadingFrame,
    world_position: vec3<f32>,
    indirect: vec3<f32>,
    emissive: vec3<f32>,
    env: LightEnvironment,
    slice: ClusterSlice,
) -> DirectResponse {
    var accumulated = vec3<f32>(0.0);
    // The view- and material-only albedo terms are identical for every light, so
    // they are computed **once per pixel** and threaded into each per-light
    // evaluation instead of being recomputed per light. Mirrors
    // `resolve.rs::shade_principled`.
    let pre = principled_pre(lit, frame);

    let directional_total = min(env.directional_count, arrayLength(&directional_lights));
    for (var i = 0u; i < directional_total; i = i + 1u) {
        let sample = sample_directional_shadowed(i, frame, world_position);
        accumulated = accumulated + water_direct(lit, frame, to_direct_sample(sample));
    }

    let punctual_total = min(env.punctual_count, arrayLength(&punctual_lights));
    let punctual_loop = select(punctual_total, slice.count, slice.use_clusters != 0u);
    for (var s = 0u; s < punctual_loop; s = s + 1u) {
        var punctual_i = s;
        if slice.use_clusters != 0u {
            let idx_pos = slice.offset + s;
            if idx_pos >= arrayLength(&cluster_indices) { break; }
            punctual_i = cluster_indices[idx_pos];
        }
        if punctual_i >= arrayLength(&punctual_lights) { continue; }
        let sample = sample_punctual_shadowed(punctual_i, frame, world_position);
        if sample.valid == 0.0 {
            continue;
        }
        accumulated = accumulated + water_direct(lit, frame, to_direct_sample(sample));
    }

    let area_count = arrayLength(&area_lights);
    for (var a = 0u; a < area_count; a = a + 1u) {
        let area_sample = rect_representative_sample(world_position, frame.normal, area_lights[a]);
        if (area_sample.visibility < 0.0) {
            continue;
        }
        accumulated = accumulated + water_direct(lit, frame, area_sample);
    }

    return DirectResponse(accumulated + indirect + emissive, accumulated, vec3<f32>(0.0));
}

fn shade_clearcoat(
    lit: SurfaceSample,
    frame: ShadingFrame,
    world_position: vec3<f32>,
    indirect: vec3<f32>,
    emissive: vec3<f32>,
    env: LightEnvironment,
    slice: ClusterSlice,
) -> vec3<f32> {
    var accumulated = vec3<f32>(0.0);
    // The view- and material-only albedo terms are identical for every light, so
    // they are computed **once per pixel** and threaded into each per-light
    // evaluation instead of being recomputed per light. Mirrors
    // `resolve.rs::shade_principled`.
    let pre = principled_pre(lit, frame);

    let directional_total = min(env.directional_count, arrayLength(&directional_lights));
    for (var i = 0u; i < directional_total; i = i + 1u) {
        let sample = sample_directional_shadowed(i, frame, world_position);
        accumulated = accumulated + clearcoat_direct(lit, frame, to_direct_sample(sample));
    }

    let punctual_total = min(env.punctual_count, arrayLength(&punctual_lights));
    let punctual_loop = select(punctual_total, slice.count, slice.use_clusters != 0u);
    for (var s = 0u; s < punctual_loop; s = s + 1u) {
        var punctual_i = s;
        if slice.use_clusters != 0u {
            let idx_pos = slice.offset + s;
            if idx_pos >= arrayLength(&cluster_indices) { break; }
            punctual_i = cluster_indices[idx_pos];
        }
        if punctual_i >= arrayLength(&punctual_lights) { continue; }
        let sample = sample_punctual_shadowed(punctual_i, frame, world_position);
        if sample.valid == 0.0 {
            continue;
        }
        accumulated = accumulated + clearcoat_direct(lit, frame, to_direct_sample(sample));
    }

    accumulated = accumulated + accumulate_area_lights(lit, frame, world_position);
    return accumulated + indirect + emissive;
}

fn shade_cache_channel_for_response(response_kind: u32, lobe_mask: u32) -> u32 {
    if response_kind == RESPONSE_NPR { return 1u; }
    // Cache content is a lobe concern, never an execution/bucket identity.
    if response_kind == RESPONSE_LIT {
        if (lobe_mask & PRISM_LOBE_SUBSURFACE) != 0u { return 2u; }
        return 0u;
    }
    return 0xffffffffu;
}

fn shade_chart_key_less(
    row: ShadeChartInfo,
    object_id: u32,
    material_id: u32,
    epoch_low: u32,
    epoch_high: u32,
    face_channel: u32,
) -> bool {
    if row.object_id != object_id { return row.object_id < object_id; }
    if row.material_id != material_id { return row.material_id < material_id; }
    if row.material_epoch_high != epoch_high { return row.material_epoch_high < epoch_high; }
    if row.material_epoch_low != epoch_low { return row.material_epoch_low < epoch_low; }
    let row_face = row.face_channel & 0xffffu;
    let wanted_face = face_channel & 0xffffu;
    if row_face != wanted_face { return row_face < wanted_face; }
    let row_channel = row.face_channel >> 24u;
    let wanted_channel = face_channel >> 24u;
    return row_channel < wanted_channel;
}

fn shade_find_chart(
    object_id: u32,
    material_id: u32,
    epoch_low: u32,
    epoch_high: u32,
    face_channel: u32,
) -> u32 {
    let count = min(shade_cache_params.chart_count, arrayLength(&shade_chart_infos));
    var low = 0u;
    var high = count;
    for (var iteration = 0u; iteration < 32u && low < high; iteration = iteration + 1u) {
        let middle = (low + high) / 2u;
        if shade_chart_key_less(
            shade_chart_infos[middle],
            object_id,
            material_id,
            epoch_low,
            epoch_high,
            face_channel,
        ) {
            low = middle + 1u;
        } else {
            high = middle;
        }
    }
    if low >= count { return 0xffffffffu; }
    let row = shade_chart_infos[low];
    if row.object_id != object_id
        || row.material_id != material_id
        || row.material_epoch_low != epoch_low
        || row.material_epoch_high != epoch_high
        || row.face_channel != face_channel {
        return 0xffffffffu;
    }
    return low;
}

fn shade_page_key_less(
    row: ShadePageLookup,
    object_id: u32,
    material_id: u32,
    epoch_low: u32,
    epoch_high: u32,
    face_mip_channel: u32,
    page_x: u32,
    page_y: u32,
) -> bool {
    if row.object_id != object_id { return row.object_id < object_id; }
    if row.material_id != material_id { return row.material_id < material_id; }
    if row.material_epoch_high != epoch_high { return row.material_epoch_high < epoch_high; }
    if row.material_epoch_low != epoch_low { return row.material_epoch_low < epoch_low; }
    let row_face = row.face_mip_channel & 0xffffu;
    let wanted_face = face_mip_channel & 0xffffu;
    if row_face != wanted_face { return row_face < wanted_face; }
    let row_mip = (row.face_mip_channel >> 16u) & 0xffu;
    let wanted_mip = (face_mip_channel >> 16u) & 0xffu;
    if row_mip != wanted_mip { return row_mip < wanted_mip; }
    let row_channel = row.face_mip_channel >> 24u;
    let wanted_channel = face_mip_channel >> 24u;
    if row_channel != wanted_channel { return row_channel < wanted_channel; }
    if row.page_x != page_x { return row.page_x < page_x; }
    return row.page_y < page_y;
}

fn shade_find_page(
    object_id: u32,
    material_id: u32,
    epoch_low: u32,
    epoch_high: u32,
    face_mip_channel: u32,
    page_x: u32,
    page_y: u32,
) -> u32 {
    let count = min(shade_cache_params.page_count, arrayLength(&shade_page_lookup));
    var low = 0u;
    var high = count;
    for (var iteration = 0u; iteration < 32u && low < high; iteration = iteration + 1u) {
        let middle = (low + high) / 2u;
        if shade_page_key_less(
            shade_page_lookup[middle],
            object_id,
            material_id,
            epoch_low,
            epoch_high,
            face_mip_channel,
            page_x,
            page_y,
        ) {
            low = middle + 1u;
        } else {
            high = middle;
        }
    }
    if low >= count { return 0xffffffffu; }
    let row = shade_page_lookup[low];
    if row.object_id != object_id
        || row.material_id != material_id
        || row.material_epoch_low != epoch_low
        || row.material_epoch_high != epoch_high
        || row.face_mip_channel != face_mip_channel
        || row.page_x != page_x
        || row.page_y != page_y {
        return 0xffffffffu;
    }
    return low;
}

// Returns cached incoming irradiance in the RGB lanes and a hit bit in `.w`.
// The lookup is chart-aware: the visible triangle's real UV is lowered through
// the published chart transform, then exact mip zero and a bounded coarse-mip
// fallback are searched without crossing object/material/face/channel identity.
fn shade_cache_sample(
    object_id: u32,
    material_id: u32,
    material_epoch_low: u32,
    material_epoch_high: u32,
    face: u32,
    uv: vec2<f32>,
    response_kind: u32,
    lobe_mask: u32,
) -> vec4<f32> {
    if shade_cache_params.enabled == 0u || shade_cache_params.page_count == 0u {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let channel = shade_cache_channel_for_response(response_kind, lobe_mask);
    if channel == 0xffffffffu || face > 0xffffu {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let face_channel = face | (channel << 24u);
    let chart_index = shade_find_chart(
        object_id,
        material_id,
        material_epoch_low,
        material_epoch_high,
        face_channel,
    );
    if chart_index == 0xffffffffu { return vec4<f32>(0.0, 0.0, 0.0, 0.0); }
    let chart = shade_chart_infos[chart_index];
    if chart.page_size == 0u
        || chart.chart_extent_x == 0u
        || chart.chart_extent_y == 0u
        || chart.uv_max_x <= chart.uv_min_x
        || chart.uv_max_y <= chart.uv_min_y {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let normalized = clamp(
        vec2<f32>(
            (uv.x - chart.uv_min_x) / (chart.uv_max_x - chart.uv_min_x),
            (uv.y - chart.uv_min_y) / (chart.uv_max_y - chart.uv_min_y),
        ),
        vec2<f32>(0.0),
        vec2<f32>(1.0),
    );

    // Four levels are enough to cover the current producer's fine/coarse
    // fallback contract while keeping the per-pixel search bounded.
    for (var mip = 0u; mip <= 4u; mip = mip + 1u) {
        let extent_x = max(chart.chart_extent_x >> mip, 1u);
        let extent_y = max(chart.chart_extent_y >> mip, 1u);
        let texel_x = min(u32(floor(normalized.x * f32(extent_x))), extent_x - 1u);
        let texel_y = min(u32(floor(normalized.y * f32(extent_y))), extent_y - 1u);
        let page_x = texel_x / chart.page_size;
        let page_y = texel_y / chart.page_size;
        let face_mip_channel = face | (mip << 16u) | (channel << 24u);
        let lookup_index = shade_find_page(
            object_id,
            material_id,
            material_epoch_low,
            material_epoch_high,
            face_mip_channel,
            page_x,
            page_y,
        );
        if lookup_index == 0xffffffffu { continue; }
        let lookup = shade_page_lookup[lookup_index];
        if lookup.page_index >= shade_cache_params.page_count
            || lookup.page_index >= arrayLength(&shade_page_table)
            || lookup.page_index >= arrayLength(&shade_resolve_pages) {
            continue;
        }
        let physical = shade_page_table[lookup.page_index];
        let page = shade_resolve_pages[lookup.page_index];
        if physical.atlas_x != page.atlas_origin.x
            || physical.atlas_y != page.atlas_origin.y
            || physical.generation != page.generation
            || physical.epoch != page.epoch
            || page.channel != channel
            || page.mip != mip
            || page.page_size == 0u {
            continue;
        }
        let page_extent_x = max(page.chart_extent.x, 1u);
        let page_extent_y = max(page.chart_extent.y, 1u);
        let sample_x = min(u32(floor(normalized.x * f32(page_extent_x))), page_extent_x - 1u);
        let sample_y = min(u32(floor(normalized.y * f32(page_extent_y))), page_extent_y - 1u);
        let page_base_x = lookup.page_x * page.page_size;
        let page_base_y = lookup.page_y * page.page_size;
        if sample_x < page_base_x || sample_y < page_base_y {
            continue;
        }
        let local_x = sample_x - page_base_x;
        let local_y = sample_y - page_base_y;
        let atlas_x = page.atlas_origin.x + local_x;
        let atlas_y = page.atlas_origin.y + local_y;
        if atlas_x >= shade_cache_params.atlas_width
            || atlas_y >= shade_cache_params.atlas_height {
            continue;
        }
        let value = textureLoad(shade_atlas, vec2<i32>(i32(atlas_x), i32(atlas_y)), 0);
        return vec4<f32>(max(value.rgb, vec3<f32>(0.0)), 1.0);
    }
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}

struct ResponseArm {
    valid: u32,
    registered: u32,
    evaluated: DirectResponse,
    indirect_diffuse: vec3<f32>,
    reflection: vec3<f32>,
    output: ResponseOutput,
}

fn neutral_response_output() -> ResponseOutput {
    var output: ResponseOutput;
    output.words = array<f32, 16>(
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    );
    return output;
}

// Registered programs are an untrusted shader-package boundary. Validate the
// complete packed record before publishing it; a single NaN/Inf must not enter
// the response planes or be mistaken for a successful evaluator invocation.
fn response_output_is_finite(output: ResponseOutput) -> bool {
    for (var word = 0u; word < 16u; word = word + 1u) {
        if !prism_lod_in_range(output.words[word]) {
            return false;
        }
    }
    return true;
}

fn evaluate_response_arm(
    response_kind: u32,
    response_program_id: u32,
    surface: SurfaceSample,
    lit: SurfaceSample,
    frame: ShadingFrame,
    geometry: SurfaceSampleGeometry,
    parameters: PrismSurfaceParameters,
    material_header: PrismMaterialHeader,
    indirect_result: IndirectResult,
    indirect: vec3<f32>,
    emissive: vec3<f32>,
    env: LightEnvironment,
    slice: ClusterSlice,
    measured_slot: u32,
    measured_params: vec4<f32>,
    face_forward: vec3<f32>,
    face_right: vec3<f32>,
    face_up: vec3<f32>,
    view_position: vec3<f32>,
    coord: vec2<u32>,
    width: u32,
    height: u32,
    frame_index: u32,
) -> ResponseArm {
    var arm = ResponseArm(
        0u,
        0u,
        DirectResponse(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0)),
        vec3<f32>(0.0),
        vec3<f32>(0.0),
        neutral_response_output(),
    );
    if response_kind > RESPONSE_REGISTERED {
        return arm;
    }
    if response_kind == RESPONSE_REGISTERED {
        // The all-ones id is reserved by the CPU execution table for an
        // invalid program. Never invoke the linker seam as a successful
        // registered material when dispatch metadata is unresolved.
        if response_program_id == 0xffffffffu {
            return arm;
        }
        arm.output = registered_response(
            surface,
            frame,
            geometry,
            parameters,
            material_header,
            indirect_result,
            view_position,
            coord,
            vec2<u32>(width, height),
            frame_index,
            response_program_id,
            material_header.execution_permutation_low,
            material_header.execution_permutation_high,
        );
        if !response_output_is_finite(arm.output) {
            return arm;
        }
        arm.valid = 1u;
        arm.registered = 1u;
        return arm;
    }

    var face = face_shadow_disabled();
    if response_kind == RESPONSE_NPR
        && (material_header.feature_flags & MATERIAL_FEATURE_FACE_SHADOW) != 0u {
        face.enabled = 1u;
        face.softness = parameters.npr_face_softness;
        face.forward = face_forward;
        face.right = face_right;
        face.up = face_up;
        face.tex_offset = material_header.texture_offset;
        face.tex_count = material_header.texture_count;
        face.uv = geometry.uv;
    }

    var evaluated: DirectResponse;
    var response_indirect_diffuse = indirect_result.diffuse;
    var response_reflection = indirect_result.env_specular;
    switch response_kind {
        case RESPONSE_LIT: {
            if material_header.render_domain == 3u {
                evaluated = shade_hair(lit, frame, geometry.position, indirect, emissive, env, slice);
            } else if (material_header.feature_flags & (1u << 8u)) != 0u {
                evaluated = shade_water(lit, frame, geometry.position, indirect, emissive, env, slice);
            } else {
                evaluated = shade_principled(
                    lit,
                    frame,
                    geometry.position,
                    indirect,
                    emissive,
                    env,
                    slice,
                    measured_slot,
                    measured_params,
                );
            }
        }
        case RESPONSE_UNLIT: {
            evaluated = DirectResponse(surface.base_color + emissive, surface.base_color, vec3<f32>(0.0));
            response_indirect_diffuse = vec3<f32>(0.0);
            response_reflection = vec3<f32>(0.0);
        }
        case RESPONSE_NPR: {
            evaluated = shade_toon(
                lit,
                frame,
                geometry.position,
                indirect,
                emissive,
                env,
                slice,
                parameters,
                face,
            );
        }
        default: { return arm; }
    }
    arm.evaluated = evaluated;
    arm.indirect_diffuse = response_indirect_diffuse;
    arm.reflection = response_reflection;
    // SurfaceSample is the dynamically evaluated BSDF/radiance sample, not
    // PrismSurfaceParameters: it has no geometry_opacity member. Builtin
    // response alpha carries the authored geometry opacity independently of
    // radiance; base alpha and dissolve coverage belong to raster coverage.
    // The dissolve arm of apply_dynamic_channels only adds an emission rim.
    arm.output = ResponseOutput(array<f32, 16>(
        evaluated.direct.x,
        evaluated.direct.y,
        evaluated.direct.z,
        response_indirect_diffuse.x,
        response_indirect_diffuse.y,
        response_indirect_diffuse.z,
        response_reflection.x,
        response_reflection.y,
        response_reflection.z,
        evaluated.transmission.x,
        evaluated.transmission.y,
        evaluated.transmission.z,
        emissive.x,
        emissive.y,
        emissive.z,
        clamp(parameters.geometry_opacity, 0.0, 1.0),
    ));
    arm.valid = 1u;
    return arm;
}

@compute @workgroup_size(64)
fn shading_resolve(@builtin(global_invocation_id) id: vec3<u32>) {
    let local = id.x;

    // Drain this dispatch's slice of the compacted worklist. `class_counts`
    // and `class_offsets` were produced by the classification prefix scan.
    if params.shading_class >= arrayLength(&class_counts)
        || params.shading_class >= arrayLength(&class_offsets) {
        return;
    }
    if local >= class_counts[params.shading_class] {
        return;
    }
    let work_index = class_offsets[params.shading_class] + local;
    if work_index >= arrayLength(&work) {
        return;
    }
    let item = work[work_index];
    if item.shading_class != params.shading_class {
        return;
    }
    let response_kind = item.response_kind;
    if response_kind > RESPONSE_REGISTERED {
        return;
    }
    let split_response = item.right_shading_class != 0xffffffffu
        && item.response_meta != 0xffffffffu;
    if split_response
        && (item.right_shading_class >= arrayLength(&response_buckets)
            || item.right_response_kind > RESPONSE_REGISTERED) {
        return;
    }

    // Unflatten the pixel index and reject uncovered background samples.
    if params.width == 0u {
        return;
    }
    let coord = vec2<i32>(
        i32(item.pixel_index % params.width),
        i32(item.pixel_index / params.width),
    );
    let ids = textureLoad(visibility_ids, coord, 0);
    let metadata = textureLoad(visibility_metadata, coord, 0);
    if ids.x == VISIBILITY_BACKGROUND || metadata.x == VISIBILITY_BACKGROUND {
        return;
    }

    // ids = [scene_index, scene_generation, primitive_index, geometry_lod].
    let scene_index = ids.x;
    if scene_index >= arrayLength(&scene_instances) {
        return;
    }
    let instance = scene_instances[scene_index];
    if instance.is_active == 0u || instance.generation != ids.y {
        return;
    }

    let geometry_index = instance.geometry_index;
    if geometry_index >= arrayLength(&geometry_headers) {
        return;
    }
    let header = geometry_headers[geometry_index];
    if (header.flags & SHADING_GEOMETRY_FLAG_ACTIVE) == 0u {
        return;
    }
    if header.generation != instance.geometry_generation {
        return;
    }

    // Resolve the primitive row: bounded by the header's logical count and by
    // the physical primitive-buffer length.
    let primitive_index = ids.z;
    if primitive_index >= header.primitive_count {
        return;
    }
    let primitive_row = header.primitive_offset + primitive_index;
    if primitive_row >= arrayLength(&geometry_primitives) {
        return;
    }
    let primitive = geometry_primitives[primitive_row];

    // Resolve the three vertex rows: local indices bounded by the header's
    // vertex count, absolute rows bounded by the physical vertex-buffer length.
    let index_a = primitive.indices[0];
    let index_b = primitive.indices[1];
    let index_c = primitive.indices[2];
    if index_a >= header.vertex_count
        || index_b >= header.vertex_count
        || index_c >= header.vertex_count {
        return;
    }
    let row_a = header.vertex_offset + index_a;
    let row_b = header.vertex_offset + index_b;
    let row_c = header.vertex_offset + index_c;
    if row_a >= arrayLength(&geometry_vertices)
        || row_b >= arrayLength(&geometry_vertices)
        || row_c >= arrayLength(&geometry_vertices) {
        return;
    }
    let vertex_a = geometry_vertices[row_a];
    let vertex_b = geometry_vertices[row_b];
    let vertex_c = geometry_vertices[row_c];

    let weights = surface_decode_barycentrics(metadata.w);
    var geometry: SurfaceSampleGeometry =
        interpolate_surface(vertex_a, vertex_b, vertex_c, primitive.flags, weights);

    // Lift the reconstructed *local-space* surface into world space with the
    // instance's `world_from_local` before any lighting runs, mirroring the CPU
    // golden `resolve_pixel`: the position by the full affine, the normal by its
    // inverse-transpose (correct under a non-uniform scale) and the
    // tangent/bitangent by the linear part. The UV stays local. Guarded against
    // a short/stale transform buffer; the identity transform leaves every field
    // untouched so an untransformed instance shades exactly as before.
    // Keep the reconstructed *local* position: the current transform overwrites
    // `geometry.position` in place below, but the motion vector also needs the
    // same local point placed in the *previous* frame's world space.
    let local_position = geometry.position;
    var world_cur = local_position;
    var world_prev = local_position;
    // Head frame for the optional face-shadow lobe: the instance's world-space
    // local X/Y/Z axes (columns 0/1/2 of the linear part below). Defaults to the
    // identity frame so an untransformed instance still resolves a sane frame.
    var face_right = vec3<f32>(1.0, 0.0, 0.0);
    var face_up = vec3<f32>(0.0, 1.0, 0.0);
    var face_forward = vec3<f32>(0.0, 0.0, 1.0);
    if scene_index < arrayLength(&scene_current_transforms) {
        let world_from_local =
            affine3_to_square(scene_current_transforms[scene_index].world_from_local);
        let linear = mat3x3<f32>(
            world_from_local[0].xyz,
            world_from_local[1].xyz,
            world_from_local[2].xyz,
        );
        face_right = brdf_normalize_or(linear[0], face_right);
        face_up = brdf_normalize_or(linear[1], face_up);
        face_forward = brdf_normalize_or(linear[2], face_forward);
        geometry.position = (world_from_local * vec4<f32>(local_position, 1.0)).xyz;
        geometry.normal =
            brdf_normalize_or(inverse_transpose_3x3(linear) * geometry.normal, geometry.normal);
        geometry.tangent = brdf_normalize_or(linear * geometry.tangent, geometry.tangent);
        geometry.bitangent = brdf_normalize_or(linear * geometry.bitangent, geometry.bitangent);
        world_cur = geometry.position;
        // Place the same local point in last frame's world space for the motion
        // vector. Fall back to the current world position (zero object motion)
        // when the previous-transform buffer is short/stale, so a freshly
        // spawned instance never reprojects to garbage.
        if scene_index < arrayLength(&scene_previous_transforms) {
            let prev_from_local =
                affine3_to_square(scene_previous_transforms[scene_index].world_from_local);
            world_prev = (prev_from_local * vec4<f32>(local_position, 1.0)).xyz;
        } else {
            world_prev = world_cur;
        }
    }

    // Resolve and generation-validate the material record.
    let material_index = metadata.x;
    if material_index >= arrayLength(&material_headers) {
        return;
    }
    let material_header = material_headers[material_index];
    if material_header.is_active == 0u || material_header.generation != metadata.y {
        return;
    }
    if material_index >= arrayLength(&material_surface_contexts) {
        return;
    }
    let surface_context = material_surface_contexts[material_index];
    if surface_context.generation != material_header.generation {
        return;
    }

    let material_uv = shading_resolve_transform_uv(surface_context, geometry.uv);
    // Analytic per-pixel texture footprint (§7.1 distance LOD, roadmap P1-a).
    // The affine material transform is applied to the triangle vertices before
    // differentiation, so LOD, VT page selection, and normal forward taps all
    // observe the same transformed footprint.
    var uv_gradients = array<vec2<f32>, 2>(vec2<f32>(0.0, 0.0), vec2<f32>(0.0, 0.0));
    var normal_uv_footprint_valid = false;
    if scene_index < arrayLength(&scene_current_transforms) {
        let world_from_local =
            affine3_to_square(scene_current_transforms[scene_index].world_from_local);
        let clip_from_world = motion_matrices.clip_from_world;
        let projected_a = project_world_to_uv(
            clip_from_world,
            (world_from_local * vec4<f32>(vertex_a.position, 1.0)).xyz,
        );
        let projected_b = project_world_to_uv(
            clip_from_world,
            (world_from_local * vec4<f32>(vertex_b.position, 1.0)).xyz,
        );
        let projected_c = project_world_to_uv(
            clip_from_world,
            (world_from_local * vec4<f32>(vertex_c.position, 1.0)).xyz,
        );
        if projected_a.z > 0.0 && projected_b.z > 0.0 && projected_c.z > 0.0 {
            let resolution = vec2<f32>(f32(params.width), f32(params.height));
            let normal_uv = array<vec2<f32>, 3>(
                shading_resolve_transform_uv(surface_context, vertex_a.uv),
                shading_resolve_transform_uv(surface_context, vertex_b.uv),
                shading_resolve_transform_uv(surface_context, vertex_c.uv),
            );
            let normal_screen = array<vec2<f32>, 3>(
                projected_a.xy * resolution,
                projected_b.xy * resolution,
                projected_c.xy * resolution,
            );
            uv_gradients = prism_uv_gradients(normal_uv, normal_screen);
            normal_uv_footprint_valid = shading_resolve_normal_uv_footprint_is_valid(
                normal_uv, normal_screen, uv_gradients,
            );
        }
    }
    geometry.uv_footprint=max(length(uv_gradients[0]),length(uv_gradients[1]));
    geometry.footprint_valid=select(0u,1u,normal_uv_footprint_valid);
    geometry.uv_gradients=vec4<f32>(uv_gradients[0],uv_gradients[1]);
    geometry.gradients_valid=select(0u,1u,normal_uv_footprint_valid);
    let parameter_words = prism_packed_word_count(material_header.lobe_mask);
    let parameter_heap_words = arrayLength(&material_parameters);
    if material_header.parameter_size != parameter_words * 4u
        || parameter_words > PRISM_SURFACE_MAX_WORDS
        || material_header.parameter_offset > parameter_heap_words
        || parameter_words > parameter_heap_words - material_header.parameter_offset {
        return;
    }
    let parameters = load_surface_parameters(material_header.parameter_offset, material_header.lobe_mask);

    // Fold every bound texture over the authored factors *before* assembling
    // the BSDF sample, so the indirect/ambient terms below observe the
    // texture-modulated base color, emissive and occlusion. Guarded twice: by
    // the header's logical `texture_count` and by the physical table length.
    // Mirrors `resolve_pixel`'s texture fold in the CPU golden arm-for-arm.
    // Initialise the shade-time variance before texture folding so the
    // response path always observes a defined identity value, even when the
    // material has no normal-map record or its footprint is invalid.
    var surface: SurfaceSample;
    surface.normal_variance = 0.0;
    var sampled = sampled_material_defaults(parameters);
    var normal_center_valid = false;
    var normal_forward_x_tangent = vec3<f32>(0.0, 0.0, 1.0);
    var normal_forward_y_tangent = vec3<f32>(0.0, 0.0, 1.0);
    var normal_footprint_valid = false;
    let tex_physical = arrayLength(&material_textures);
    for (var i = material_header.texture_offset;
        i < tex_physical && i - material_header.texture_offset < material_header.texture_count;
        i = i + 1u) {
        let record = material_textures[i];
        // The current geometry ABI has no UV1 stream. Do not silently sample
        // UV0 for a UV1-authored map; neutral fallback is the safe result.
        if shading_resolve_uses_uv1(surface_context, record.semantic) {
            continue;
        }
        // Per-record mip: the footprint is shared (one pixel), the texel count
        // is not, so each map converts the same UV gradients with its own size.
        var texel_dimensions = vec2<f32>(1.0, 1.0);
        if material_texture_record_is_valid(record) {
            texel_dimensions = vec2<f32>(material_texture_dimensions(record.index));
        }
        let lod = prism_texture_lod(uv_gradients, texel_dimensions);
        let texel = sample_texture_slot(record, material_uv, lod);
        if material_is_normal_semantic(record.semantic) {
            // Both kinds replace all normal state, even when the new record's
            // footprint is invalid. Never retain a previous record's estimate.
            normal_center_valid = shading_resolve_vec3_is_finite(texel.xyz)
                && prism_lod_in_range(parameters.normal_scale);
            let forward_x_texel = sample_texture_slot(record, material_uv + uv_gradients[0], lod);
            let forward_y_texel = sample_texture_slot(record, material_uv + uv_gradients[1], lod);
            normal_footprint_valid = normal_uv_footprint_valid && shading_resolve_normal_footprint_is_finite(
                texel.xyz,
                forward_x_texel.xyz,
                forward_y_texel.xyz,
                parameters.normal_scale,
            );
            if normal_footprint_valid {
                normal_forward_x_tangent = decode_tangent_normal(
                    forward_x_texel.xyz,
                    parameters.normal_scale,
                );
                normal_forward_y_tangent = decode_tangent_normal(
                    forward_y_texel.xyz,
                    parameters.normal_scale,
                );
                normal_footprint_valid = shading_resolve_vec3_is_finite(normal_forward_x_tangent)
                    && shading_resolve_vec3_is_finite(normal_forward_y_tangent);
            }
        }
        sampled = fold_material_texel(record, texel, parameters.normal_scale, sampled);
    }

    // Assemble the analytic BSDF sample from the stable surface parameters.
    surface.base_color = sampled.base_color;
    surface.base_weight = sampled.base_weight;
    surface.diffuse_roughness = sampled.base_diffuse_roughness;
    surface.metallic = sampled.metallic;
    surface.perceptual_roughness = sampled.perceptual_roughness;
    surface.specular_weight = sampled.specular_weight;
    surface.specular_color = sampled.specular_color;
    surface.specular_ior = sampled.specular_ior;
    surface.transmission = sampled.transmission_weight;
    surface.index_of_refraction = sampled.index_of_refraction;
    surface.dispersion = sampled.transmission_dispersion_scale;
    surface.thin_walled = parameters.thin_walled;
    surface.transmission_color = sampled.transmission_color;
    surface.transmission_scatter = sampled.transmission_scatter;
    surface.transmission_scatter_anisotropy = sampled.transmission_scatter_anisotropy;
    surface.transmission_dispersion_abbe_number = sampled.transmission_dispersion_abbe_number;
    surface.coat_darkening = sampled.coat_darkening;
    surface.scatter_anisotropy = sampled.subsurface_scatter_anisotropy;
    // `OpenPBR` thin-film lobe -> Airy BSDF. The ABI stores micrometres (the
    // specification unit) and the shader evaluates nanometres, so convert here.
    // Weight 0 (the default) keeps the term inert.
    surface.iridescence = sampled.thin_film_weight;
    surface.iridescence_thickness_nm = sampled.thin_film_thickness * 1000.0;
    surface.iridescence_ior = sampled.thin_film_ior;
    // Fold the screen-space GTAO visibility into the material occlusion so the
    // indirect/ambient term is darkened in geometric creases, mirroring
    // `resolve_pixel` in the CPU golden. The fallback texture and the disabled
    // flag both leave this a no-op (visibility 1).
    var screen_space_ao = 1.0;
    if (params.flags & RESOLVE_FLAG_GTAO) != 0u {
        screen_space_ao = textureLoad(gtao_ao, coord, 0).x;
    }
    surface.ambient_occlusion = clamp(sampled.occlusion * screen_space_ao, 0.0, 1.0);
    // `OpenPBR` emission: radiance = emission_color * emission_luminance.
    surface.emissive = sampled.emissive * sampled.emission_luminance;
    surface.clearcoat = sampled.clearcoat;
    surface.clearcoat_roughness = sampled.clearcoat_roughness;
    surface.coat_ior = sampled.coat_ior;
    surface.coat_color = sampled.coat_color;
    surface.coat_roughness_anisotropy = sampled.coat_roughness_anisotropy;
    surface.sheen = sampled.fuzz_weight;
    surface.fuzz_roughness = sampled.fuzz_roughness;
    surface.fuzz_color = sampled.fuzz_color;
    surface.subsurface = sampled.subsurface_weight;
    surface.subsurface_color = sampled.subsurface_color;
    surface.subsurface_radius = sampled.subsurface_radius;
    surface.subsurface_radius_scale = sampled.subsurface_radius_scale;
    surface.thickness = sampled.thickness;
    surface.anisotropy = sampled.anisotropy;
    surface.anisotropy_rotation = sampled.anisotropy_rotation;
    // Prism glint lobe (§17.6): the authored block plus the two shade-time
    // quantities the discrete estimator needs — the surface cell the seed
    // quantises, and the pixel's footprint area in that cell space, which is
    // exactly the determinant of the UV Jacobian derived above for the mip LOD.
    surface.glint_weight = parameters.glint_weight;
    surface.glint_roughness = parameters.glint_roughness;
    surface.glint_density = parameters.glint_density;
    surface.glint_bin_half_width = parameters.glint_bin_half_width;
    surface.glint_cell = geometry.uv;
    surface.glint_footprint_area = abs(
        uv_gradients[0].x * uv_gradients[1].y - uv_gradients[0].y * uv_gradients[1].x,
    );
    // `geometry_coat_tangent` is a shade-time input, so the coat inherits the
    // base frame tangent by default.
    surface.coat_tangent = vec3<f32>(0.0);
    surface.sheen = parameters.fuzz_weight;
    surface.fuzz_roughness = parameters.fuzz_roughness;
    surface.fuzz_color = parameters.fuzz_color.xyz;
    surface.subsurface = parameters.subsurface_weight;
    surface.subsurface_color = parameters.subsurface_color.xyz;
    surface.subsurface_radius = parameters.subsurface_radius;
    surface.subsurface_radius_scale = parameters.subsurface_radius_scale.xyz;
    surface.thickness = parameters.thickness;
    surface.anisotropy = parameters.anisotropy;
    surface.anisotropy_rotation = parameters.anisotropy_rotation;
    // The lobe sampler replaces this authored-mixture sentinel later. Keep the
    // complete surface valid for the earlier indirect-response copy as well.
    surface.glint_state = -1.0;

    var frame: ShadingFrame;
    // The interpolated tangent basis reused by both normal maps.
    var basis: TangentBasis;
    basis.tangent = geometry.tangent;
    basis.bitangent = geometry.bitangent;
    basis.degenerate = false;
    // A bound normal map rotates its tangent-space sample into world space
    // against the interpolated basis; otherwise the geometric normal stands.
    if sampled.has_normal_map {
        frame.normal = apply_tangent_space_normal(basis, geometry.normal, sampled.normal_tangent);
    } else {
        frame.normal = geometry.normal;
    }
    surface.normal_variance = shading_resolve_normal_variance(
        sampled, basis, geometry.normal, normal_center_valid, normal_footprint_valid,
        normal_forward_x_tangent, normal_forward_y_tangent,
    );
    // `OpenPBR` `coat_normal`: the coat layer's own interface normal, taken from
    // the clearcoat normal map when one is bound. Without a map it stays the
    // zero sentinel, so the coat uses the base shading normal exactly as before.
    if sampled.has_clearcoat_normal {
        surface.coat_normal = apply_tangent_space_normal(
            basis,
            geometry.normal,
            sampled.clearcoat_normal_tangent,
        );
    } else {
        surface.coat_normal = vec3<f32>(0.0);
    }
    // Runtime dynamic channels (§17.1): apply the live state to the complete
    // frozen über surface before any indirect, direct, or response consumer.
    // In particular, this must follow authored sheen initialization so wetness
    // and snow modulation are preserved for every lighting path.
    surface = apply_dynamic_channels(
        surface,
        vec4<f32>(
            bitcast<f32>(material_header.dynamic_wetness),
            bitcast<f32>(material_header.dynamic_snow),
            bitcast<f32>(material_header.dynamic_damage),
            bitcast<f32>(material_header.dynamic_dissolve),
        ),
        geometry.uv,
    );
    frame.view = brdf_normalize_or(params.view_position.xyz - geometry.position, geometry.normal);
    frame.tangent = geometry.tangent;
    frame.bitangent = geometry.bitangent;

    // Per-light evaluation runs against an emissive-free copy so accumulation
    // over many lights never multiplies self-illumination; emissive is folded
    // back in exactly once by the integrators / Unlit arm.
    let emissive = surface.emissive;
    var lit = surface;
    lit.emissive = vec3<f32>(0.0);

    let env = light_env[0];
    var indirect_result: IndirectResult;
    if environment_has_image_based(env) {
        // A resident prefiltered cube + DFG table takes the real split-sum
        // specular path; otherwise fall back to the low-frequency SH-radiance
        // approximation (image_based_sh, a local twin of brdf.wesl::image_based).
        if (params.flags & RESOLVE_FLAG_IBL_SPECULAR) != 0u {
            indirect_result = image_based_prefiltered(lit, frame, env);
        } else {
            indirect_result = image_based_sh(lit, frame, env);
        }
    } else {
        indirect_result = ambient_indirect(lit, frame, env);
    }
    // The independent shade cache replaces the diffuse source of the
    // view-independent indirect term only after the full identity, chart,
    // generation, epoch and atlas proof succeeds. Specular and all analytic
    // view-dependent lobes remain on the ordinary resolve path.
    var indirect = indirect_result.total;
    let cached_irradiance = shade_cache_sample(
        scene_index,
        material_index,
        material_header.material_epoch_low,
        material_header.material_epoch_high,
        primitive_index,
        geometry.uv,
        response_kind,
        material_header.lobe_mask,
    );
    if cached_irradiance.w > 0.5 {
        let occlusion = clamp(lit.ambient_occlusion, 0.0, 1.0);
        let diffuse_albedo = lit.base_color * (1.0 - clamp(lit.metallic, 0.0, 1.0));
        let cached_ambient = cached_irradiance.xyz * INV_PI * occlusion;
        let current_diffuse = diffuse_albedo * indirect_result.ambient_irradiance;
        let cached_diffuse = diffuse_albedo * cached_ambient;
        indirect = indirect - current_diffuse + cached_diffuse;
        indirect_result.diffuse = indirect_result.diffuse - current_diffuse + cached_diffuse;
        indirect_result.ambient_irradiance = cached_ambient;
    }

    // Program dispatch is independent of active lobe combinations. Builtin
    // Lit evaluates the full layered response; domain implementations remain
    // internal to that response rather than creating runtime material classes.
    let slice = resolve_cluster_slice(geometry.position, u32(coord.x), u32(coord.y));
    // §17.6 measured lobe: resolve the table row once per pixel and hand the
    // integrator its slot plus the authored (weight, phi_d, scale). An unbound
    // table or a zero weight keeps the integrator on the analytic path.
    let measured_slot = measured_table_slot_of(
        material_header.texture_offset,
        material_header.texture_count,
    );
    // §17.4 single-lobe sampling: one draw per pixel decides the glint mixture
    // state and (with more than one additive heavy lobe) which one is evaluated.
    // The immediate is the quality-tier ceiling; the uploaded effective budget
    // can lower it at runtime when sample shedding scales that tier down.
    let max_full_lobes = min(params.max_full_lobes, lb_expensive_lobe_limit());
    let lobe_factors = ls_select_expensive_lobe_factors(
        vec2<f32>(parameters.glint_weight, parameters.measured_weight),
        max_full_lobes,
        vec2<u32>(u32(coord.x), u32(coord.y)),
        params.frame_index,
        0u,
        LS_SEED_SALT,
    );
    lit.glint_state = lobe_factors.x;
    let measured_params = vec4<f32>(
        parameters.measured_weight,
        parameters.measured_phi_d,
        parameters.measured_scale,
        lobe_factors.y,
    );
    var response_program_id = 0u;
    if params.shading_class < arrayLength(&response_buckets) {
        response_program_id = response_buckets[params.shading_class].program_id;
    } else {
        return;
    }
    var right_program_id = 0u;
    if split_response {
        right_program_id = response_buckets[item.right_shading_class].program_id;
    }
    let left_arm = evaluate_response_arm(
        response_kind,
        response_program_id,
        surface,
        lit,
        frame,
        geometry,
        parameters,
        material_header,
        indirect_result,
        indirect,
        emissive,
        env,
        slice,
        measured_slot,
        measured_params,
        face_forward,
        face_right,
        face_up,
        params.view_position.xyz,
        vec2<u32>(u32(coord.x), u32(coord.y)),
        params.width,
        params.height,
        params.frame_index,
    );
    if left_arm.valid == 0u {
        return;
    }
    var right_arm = ResponseArm(
        1u,
        0u,
        left_arm.evaluated,
        left_arm.indirect_diffuse,
        left_arm.reflection,
        left_arm.output,
    );
    if split_response {
        right_arm = evaluate_response_arm(
            item.right_response_kind,
            right_program_id,
            surface,
            lit,
            frame,
            geometry,
            parameters,
            material_header,
            indirect_result,
            indirect,
            emissive,
            env,
            slice,
            measured_slot,
            measured_params,
            face_forward,
            face_right,
            face_up,
            params.view_position.xyz,
            vec2<u32>(u32(coord.x), u32(coord.y)),
            params.width,
            params.height,
            params.frame_index,
        );
        if right_arm.valid == 0u {
            return;
        }
    }

    if item.pixel_index < arrayLength(&response_left) {
        response_left[item.pixel_index] = left_arm.output;
    }
    if item.pixel_index < arrayLength(&response_right) {
        response_right[item.pixel_index] = right_arm.output;
    }
    if item.pixel_index < arrayLength(&response_controls) {
        var control = CompositionControl(
            0.0,
            0u,
            left_arm.output.words[15],
            1u,
        );
        if split_response {
            let mask_word = item.response_meta & 0xffffu;
            control.mask = f32(mask_word) / 65535.0;
            control.channels = item.response_meta >> 16u;
        }
        response_controls[item.pixel_index] = control;
    }

    // Each contribution is accumulated at its source. In particular Unlit
    // exports no lighting channels and transmission is not folded into direct.
    var color = left_arm.evaluated.radiance;
    if left_arm.registered != 0u {
        color = vec3<f32>(
            left_arm.output.words[12],
            left_arm.output.words[13],
            left_arm.output.words[14],
        );
    }
    textureStore(scene_color, coord, vec4<f32>(color, 1.0));
    // SSR energy-conservation exports: the IBL specular this pixel already
    // received and the environment-BRDF weight it was scaled by. The SSR
    // composite subtracts env_specular and re-adds the screen-space
    // reflection under spec_weight, so a confident hit swaps IBL specular for
    // SSR without double-counting energy (a miss leaves scene_color intact).
    textureStore(ssr_env_specular, coord, vec4<f32>(indirect_result.env_specular, 0.0));
    textureStore(ssr_spec_weight, coord, vec4<f32>(indirect_result.spec_weight, 0.0));

    // Motion vector: this pixel's screen-space displacement between frames,
    // `cur_uv - prev_uv`, capturing camera *and* per-object motion. Both ends
    // are projected with their own frame's view-projection; a point that lands
    // behind either eye (w <= 0) yields zero motion so the temporal reprojection
    // simply falls back to the current sample instead of chasing garbage.
    let cur = project_world_to_uv(motion_matrices.clip_from_world, world_cur);
    let prev = project_world_to_uv(motion_matrices.previous_clip_from_world, world_prev);
    var motion = vec2<f32>(0.0, 0.0);
    if cur.z > 0.0 && prev.z > 0.0 {
        motion = cur.xy - prev.xy;
    }
    textureStore(motion_vectors, coord, vec4<f32>(motion, 0.0, 0.0));

    // Screen-space GI exports. The albedo is the diffuse Lambertian reflectance
    // (`base_color * (1 - metallic)`), and `ambient_irradiance` is the diffuse
    // half of the indirect term with that albedo divided out, so their product
    // reconstructs exactly the IBL diffuse folded into `scene_color`. The SSGI
    // trace gathers over `ssgi_ambient`; the composite multiplies its result by
    // `ssgi_albedo` and blends it over `ssgi_albedo * ssgi_ambient` under the
    // per-pixel confidence, leaving covered pixels energy-consistent on a miss.
    let ssgi_diffuse_weight = 1.0 - clamp(lit.metallic, 0.0, 1.0);
    let ssgi_lambert_albedo = lit.base_color * ssgi_diffuse_weight;
    textureStore(ssgi_albedo, coord, vec4<f32>(ssgi_lambert_albedo, 0.0));
    textureStore(ssgi_ambient, coord, vec4<f32>(indirect_result.ambient_irradiance, 0.0));

    // World-space ReSTIR direct export: the raw cosine-weighted punctual
    // irradiance this pixel received (no 1/pi, Fresnel or albedo), in the
    // same units as the ReSTIR resolve's `gi_out`. The world_restir composite
    // subtracts `ssgi_albedo * INV_PI * world_restir_direct` (the clustered
    // punctual diffuse already folded into scene_color) before adding the
    // reservoir estimate under confidence, so the substitution never
    // double-counts the direct lighting the cache reused.
    let world_restir_direct_irradiance =
        clustered_punctual_direct_irradiance(frame, geometry.position, slice, env);
    textureStore(
        world_restir_direct,
        coord,
        vec4<f32>(world_restir_direct_irradiance, 0.0),
    );
}
