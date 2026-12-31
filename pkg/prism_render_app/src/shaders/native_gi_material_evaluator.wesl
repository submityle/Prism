import prism_render_material::shaders::material::{
    PrismMaterialHeader,
    PrismMaterialTexture,
    PrismSurfaceParameters,
};
import prism_render_material::shaders::material_unpack::{
    PRISM_LOBE_ALL,
    PRISM_SURFACE_MAX_WORDS,
    prism_packed_word_count,
    prism_unpack_surface,
};
import prism_render_material::shaders::material_sample::{
    SampledMaterial,
    fold_material_texel,
    material_texture_record_is_valid,
    material_texture_generation_table_matches,
    sample_layer_texture_grad,
    material_vt_config,
    sampled_material_defaults,
    material_folded_parameters,
    material_layer_tangent,
};
import prism_render_app::shaders::brdf::{
    DirectLightSample,
    ShadingFrame,
    SurfaceSample,
    principled_direct_channels_with,
    principled_pre,
    stylized_direct,
};
import prism_render_app::shaders::lighting::StylizedParams;
import prism_render_material::shaders::material_coverage::{
    PrismMaterialCoverage,
    prism_material_coverage,
};
import prism_render_material::shaders::material_virtual_texture::{
    material_vt_geometry_is_valid,
    material_sampler_is_valid,
};
import prism_render_material::shaders::material_texture_footprint::prism_texture_footprint_length;

const INVALID: u32 = 0xffffffffu;
const HIT_WORDS: u32 = 44u;
const HIT_ATTRIBUTE_WORDS: u32 = 40u;
const MATERIAL_EVALUATOR_ABI_VERSION: u32 = 4u;
const RESPONSE_PROGRAM_KIND_UNLIT: u32 = 2u;
const RESPONSE_PROGRAM_KIND_NPR: u32 = 1u;
const RESPONSE_PROGRAM_KIND_LIT: u32 = 0u;
const RESPONSE_PROGRAM_KIND_CUSTOM: u32 = 3u;
const BUILTIN_UNLIT_PROGRAM_ID: u32 = 2u;
const BUILTIN_NPR_PROGRAM_ID: u32 = 1u;
const BUILTIN_LIT_PROGRAM_ID: u32 = 0u;
const TEXTURE_SEMANTIC_BASE_COLOR: u32 = 0u;
const TEXTURE_SEMANTIC_EMISSIVE: u32 = 1u;
const TEXTURE_SEMANTIC_METALLIC_ROUGHNESS: u32 = 2u;
const TEXTURE_SEMANTIC_NORMAL: u32 = 3u;
const TEXTURE_SEMANTIC_OCCLUSION: u32 = 4u;
const TEXTURE_SEMANTIC_CLEAR_COAT: u32 = 5u;
const TEXTURE_SEMANTIC_CLEAR_COAT_ROUGHNESS: u32 = 6u;
const TEXTURE_SEMANTIC_CLEAR_COAT_NORMAL: u32 = 7u;
const TEXTURE_SEMANTIC_TRANSMISSION_WEIGHT: u32 = 12u;
const TEXTURE_SEMANTIC_TRANSMISSION_COLOR: u32 = 13u;
const TEXTURE_SEMANTIC_TRANSMISSION_SCATTER: u32 = 14u;
const TEXTURE_SEMANTIC_TRANSMISSION_SCATTER_ANISOTROPY: u32 = 15u;
const TEXTURE_SEMANTIC_TRANSMISSION_DISPERSION_SCALE: u32 = 16u;
const TEXTURE_SEMANTIC_TRANSMISSION_DISPERSION_ABBE_NUMBER: u32 = 17u;
const TEXTURE_SEMANTIC_FUZZ_WEIGHT: u32 = 18u;
const TEXTURE_SEMANTIC_FUZZ_ROUGHNESS: u32 = 19u;
const TEXTURE_SEMANTIC_FUZZ_COLOR: u32 = 20u;
const TEXTURE_SEMANTIC_SUBSURFACE_WEIGHT: u32 = 21u;
const TEXTURE_SEMANTIC_SUBSURFACE_COLOR: u32 = 22u;
const TEXTURE_SEMANTIC_SUBSURFACE_RADIUS: u32 = 23u;
const TEXTURE_SEMANTIC_SUBSURFACE_RADIUS_SCALE: u32 = 24u;
const TEXTURE_SEMANTIC_SUBSURFACE_SCATTER_ANISOTROPY: u32 = 25u;
const TEXTURE_SEMANTIC_THIN_FILM_WEIGHT: u32 = 26u;
const TEXTURE_SEMANTIC_THIN_FILM_THICKNESS: u32 = 27u;
const TEXTURE_SEMANTIC_THIN_FILM_IOR: u32 = 28u;
const TEXTURE_SEMANTIC_THICKNESS: u32 = 29u;
const TEXTURE_SEMANTIC_BASE_WEIGHT: u32 = 30u;
const TEXTURE_SEMANTIC_BASE_DIFFUSE_ROUGHNESS: u32 = 31u;
const TEXTURE_SEMANTIC_SPECULAR_WEIGHT: u32 = 32u;
const TEXTURE_SEMANTIC_SPECULAR_COLOR: u32 = 33u;
const TEXTURE_SEMANTIC_SPECULAR_IOR: u32 = 34u;
const TEXTURE_SEMANTIC_ANISOTROPY: u32 = 35u;
const TEXTURE_SEMANTIC_ANISOTROPY_ROTATION: u32 = 36u;
const TEXTURE_SEMANTIC_COAT_IOR: u32 = 37u;
const TEXTURE_SEMANTIC_COAT_COLOR: u32 = 38u;
const TEXTURE_SEMANTIC_COAT_ROUGHNESS_ANISOTROPY: u32 = 39u;
const TEXTURE_SEMANTIC_COAT_DARKENING: u32 = 40u;
const TEXTURE_SEMANTIC_EMISSION_LUMINANCE: u32 = 41u;
const TEXTURE_SEMANTIC_ILLUMINATION_MASK: u32 = 10u;
const TEXTURE_SEMANTIC_NORMAL_VARIANCE: u32 = 11u;
const NO_VIRTUAL_TEXTURE: u32 = 0xffffffffu;
const PORTABLE_TEXTURE_ATLAS: u32 = 0xfffffffeu;
const EXECUTION_FAMILY_FUSED_BUILTIN: u32 = 0u;
const EXECUTION_FAMILY_SPLIT_RESPONSE: u32 = 1u;
const EXECUTION_FAMILY_COMPOSITION: u32 = 2u;
const MASK_KIND_NONE: u32 = 0u;
const MASK_KIND_TEXTURE: u32 = 1u;
const MASK_KIND_VERTEX_ATTRIBUTE: u32 = 2u;
const MASK_KIND_UV_CHANNEL: u32 = 3u;
const MASK_KIND_REGION: u32 = 4u;
const MASK_KIND_DYNAMIC_CHANNEL: u32 = 5u;
const BLEND_DOMAIN_FULL_RADIANCE: u32 = 0u;
const BLEND_DOMAIN_DIRECT_ONLY: u32 = 1u;
const BLEND_DOMAIN_CUSTOM_CHANNELS: u32 = 2u;
const RESPONSE_CHANNEL_DIRECT: u32 = 1u;
const RESPONSE_CHANNEL_INDIRECT_DIFFUSE: u32 = 2u;
const RESPONSE_CHANNEL_REFLECTION: u32 = 4u;
const RESPONSE_CHANNEL_TRANSMISSION: u32 = 8u;
const RESPONSE_CHANNEL_EMISSION: u32 = 16u;
const RESPONSE_CHANNEL_RADIANCE: u32 = RESPONSE_CHANNEL_DIRECT
    | RESPONSE_CHANNEL_INDIRECT_DIFFUSE
    | RESPONSE_CHANNEL_REFLECTION
    | RESPONSE_CHANNEL_TRANSMISSION
    | RESPONSE_CHANNEL_EMISSION;
const PRISM_LOBE_EMISSION: u32 = 1u;
const PRISM_LOBE_CLEARCOAT: u32 = 2u;
const PRISM_LOBE_ANISOTROPY: u32 = 4u;
const PRISM_LOBE_SHEEN: u32 = 8u;
const PRISM_LOBE_SUBSURFACE: u32 = 16u;
const PRISM_LOBE_TRANSMISSION: u32 = 32u;
const PRISM_LOBE_THIN_FILM: u32 = 64u;
const PRISM_LOBE_NPR_FACE: u32 = 65536u;
const PRISM_LOBE_GLINT: u32 = 131072u;
const PRISM_LOBE_MEASURED_BRDF: u32 = 262144u;

fn finite(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

struct NativeGiMaterialEvaluatorConfig {
    abi_version: u32,
    material_epoch_low: u32,
    material_epoch_high: u32,
    execution_table_version: u32,
    vt_generation_low: u32,
    vt_generation_high: u32,
    material_header_count: u32,
    parameter_word_count: u32,
    texture_row_count: u32,
    execution_plan_count: u32,
    execution_program_count: u32,
    texture_slot_count: u32,
    vt_page_table_word_count: u32,
    lighting_mode: u32,
    padding: vec2<u32>,
};

struct ExecutionPlanRow {
    left_program: u32,
    right_program: u32,
    execution_family: u32,
    blended_channels: u32,
    mask_kind: u32,
    mask_index: u32,
    blend_domain: u32,
    optical_program_index: u32,
};

struct ExecutionProgramRow {
    response_kind: u32,
    package_index: u32,
    permutation_count_low: u32,
    permutation_count_high: u32,
    program_id: u32,
};

struct NativeGiMaterialEvaluationRecord {
    response_rgb: vec3<f32>,
    valid: u32,
    instance_id: u32,
    geometry_id: u32,
    material_index: u32,
    material_generation: u32,
    material_revision: u32,
    material_epoch_low: u32,
    material_epoch_high: u32,
    execution_plan_index: u32,
    execution_program_index: u32,
    execution_package_index: u32,
    execution_permutation_low: u32,
    execution_permutation_high: u32,
    response_kind: u32,
    execution_family: u32,
    blended_channels: u32,
    response_program_id: u32,
};

// This is the same function-link ABI used by registered response packages.
// Keeping it in the fixed evaluator lets the runtime append only the already
// validated function bodies; the adapter below still owns all resource access.
struct RegisteredSurface {
    base_color: vec3<f32>, base_weight: f32, diffuse_roughness: f32,
    metallic: f32, perceptual_roughness: f32, specular_weight: f32,
    specular_color: vec3<f32>, specular_ior: f32, transmission: f32,
    index_of_refraction: f32, dispersion: f32, thin_walled: f32,
    transmission_color: vec3<f32>, transmission_scatter: vec3<f32>,
    transmission_scatter_anisotropy: f32, transmission_dispersion_abbe_number: f32,
    coat_darkening: f32, scatter_anisotropy: f32, ambient_occlusion: f32,
    emissive: vec3<f32>, clearcoat: f32, clearcoat_roughness: f32,
    coat_ior: f32, coat_color: vec3<f32>, coat_normal: vec3<f32>,
    coat_roughness_anisotropy: f32, coat_tangent: vec3<f32>, sheen: f32,
    fuzz_roughness: f32, fuzz_color: vec3<f32>, subsurface: f32,
    subsurface_color: vec3<f32>, subsurface_radius: f32,
    subsurface_radius_scale: vec3<f32>, thickness: f32, anisotropy: f32,
    anisotropy_rotation: f32, normal_variance: f32, iridescence: f32,
    iridescence_thickness_nm: f32, iridescence_ior: f32, glint_weight: f32,
    glint_roughness: f32, glint_density: f32, glint_bin_half_width: f32,
    glint_state: f32, glint_cell: vec2<f32>, glint_footprint_area: f32,
};
struct RegisteredFrame { normal: vec3<f32>, view: vec3<f32>, tangent: vec3<f32>, bitangent: vec3<f32> };
struct RegisteredGeometry {
    position: vec3<f32>, normal: vec3<f32>, tangent: vec3<f32>, bitangent: vec3<f32>,
    uv: vec2<f32>, flags: u32,
    uv_footprint: f32, footprint_valid: u32,
    uv_gradients: vec4<f32>, gradients_valid: u32,
};
struct RegisteredParameters {
    base_color: vec4<f32>, emission_color: vec4<f32>, emission_luminance: f32,
    base_metalness: f32, specular_roughness: f32, specular_weight: f32,
    specular_color: vec4<f32>, specular_ior: f32, thin_walled: f32,
    geometry_opacity: f32, ambient_occlusion: f32, normal_scale: f32,
    alpha_cutoff: f32, base_weight: f32, base_diffuse_roughness: f32,
    transmission_weight: f32, thickness: f32, coat_weight: f32,
    coat_roughness: f32, coat_roughness_anisotropy: f32, coat_ior: f32,
    coat_color: vec4<f32>, anisotropy: f32, anisotropy_rotation: f32,
    fuzz_weight: f32, fuzz_roughness: f32, fuzz_color: vec4<f32>,
    subsurface_weight: f32, subsurface_color: vec4<f32>, subsurface_radius: f32,
    subsurface_radius_scale: vec4<f32>, index_of_refraction: f32,
    transmission_dispersion_scale: f32, transmission_color: vec4<f32>,
    transmission_scatter: vec4<f32>, thin_film_weight: f32,
    thin_film_thickness: f32, thin_film_ior: f32,
    transmission_scatter_anisotropy: f32, transmission_dispersion_abbe_number: f32,
    coat_darkening: f32, subsurface_scatter_anisotropy: f32,
    npr_face_softness: f32, npr_stylized_ramp_softness: f32,
    npr_stylized_specular_scale: f32, npr_stylized_rim_scale: f32,
    glint_weight: f32, glint_roughness: f32, glint_density: f32,
    glint_bin_half_width: f32, measured_weight: f32, measured_phi_d: f32,
    measured_scale: f32,
};
struct RegisteredHeader {
    generation: u32, revision: u32, render_class: u32, render_domain: u32,
    feature_flags: u32, closure_mask: u32, parameter_offset: u32, parameter_size: u32,
    texture_offset: u32, texture_count: u32, sampler_offset: u32, sampler_count: u32,
    is_active: u32, material_epoch_low: u32, material_epoch_high: u32, lobe_mask: u32,
    extensions_used_low: u32, extensions_used_high: u32,
    extensions_required_low: u32, extensions_required_high: u32,
    dynamic_wetness: u32, dynamic_snow: u32, dynamic_damage: u32, dynamic_dissolve: u32,
    execution_plan_index: u32, execution_program_index: u32, execution_package_index: u32,
    execution_permutation_low: u32, execution_permutation_high: u32,
    optical_parameter_offset: u32,
    optical_parameter_size: u32,
};
struct RegisteredStylizedParams {
    bands: u32, wrap: f32, ramp_softness: f32, shadow_threshold: f32,
    shadow_softness: f32, specular_intensity: f32, specular_threshold: f32,
    specular_softness: f32, specular_color: vec3<f32>, rim_intensity: f32,
    rim_color: vec3<f32>, rim_power: f32,
};
struct RegisteredEnvironment {
    ambient: vec3<f32>, directional_count: u32, sh: array<vec4<f32>, 9>,
    punctual_count: u32, reserved0: u32, exposure: f32, flags: u32,
    stylized: RegisteredStylizedParams,
};
struct RegisteredLight { direction: vec3<f32>, illuminance: vec3<f32>, visibility: f32, valid: f32 };
struct RegisteredArea {
    pos_x: f32, pos_y: f32, pos_z: f32, range: f32,
    color_x: f32, color_y: f32, color_z: f32, intensity: f32,
    axis_u_x: f32, axis_u_y: f32, axis_u_z: f32, half_width: f32,
    axis_v_x: f32, axis_v_y: f32, axis_v_z: f32, half_height: f32,
    shape: u32, two_sided: u32, radius: f32, pad0: u32,
};
struct RegisteredResponse {
    direct: vec3<f32>, indirect_diffuse: vec3<f32>, reflection: vec3<f32>,
    transmission: vec3<f32>, emission: vec3<f32>, alpha: f32,
};
struct RegisteredSurfaceData { sample: RegisteredSurface, frame: RegisteredFrame, geometry: RegisteredGeometry, parameters: RegisteredParameters };
struct RegisteredLightingContext {
    environment: RegisteredEnvironment, frame: RegisteredFrame, world_position: vec3<f32>,
    directional_count: u32, punctual_count: u32, area_count: u32, clustered: u32,
    cluster_offset: u32, indirect_total: vec3<f32>, diffuse_irradiance: vec3<f32>,
    environment_radiance: vec3<f32>, specular_weight: vec3<f32>,
};
struct RegisteredView {
    position: vec3<f32>, pixel: vec2<u32>, size: vec2<u32>, frame_index: u32,
    clip_from_world: mat4x4<f32>, previous_clip_from_world: mat4x4<f32>,
};
struct RegisteredCustomData { header: RegisteredHeader, permutation_low: u32, permutation_high: u32 };

// The build-time WESL source needs a complete declaration before the linked
// response package is appended. The linker replaces this fail-closed body with
// the exact static optical dispatcher from the execution snapshot.
struct RegisteredOpticalCoverage {
    coverage: f32,
    valid: bool,
};
struct RegisteredOpticalResponse {
    reflectance: vec3<f32>,
    transmittance: vec3<f32>,
    coverage: f32,
    valid: bool,
    response: RegisteredResponse,
    directional: bool,
};
struct RegisteredLayerSample {
    sample: RegisteredSurface,
    frame: RegisteredFrame,
    coverage: f32,
    valid: bool,
    parameters: RegisteredParameters,
};
fn prism_optical_finite(value: f32) -> bool {
    return ((bitcast<u32>(value) >> 23u) & 255u) != 255u;
}
// The runtime linker installs the canonical resource-free material helper.
fn prism_layer_terminal_coverage(opacity: f32, alpha: f32) -> RegisteredOpticalCoverage {
    return RegisteredOpticalCoverage();
}
fn prism_native_optical_evaluate(
    surface: RegisteredSurfaceData,
    lighting: RegisteredLightingContext,
    view: RegisteredView,
    custom: RegisteredCustomData,
    optical_program_index: u32,
) -> RegisteredOpticalResponse {
    return RegisteredOpticalResponse(
        vec3<f32>(0.0), vec3<f32>(0.0), 0.0, false, RegisteredResponse(), false,
    );
}

// Static-link ABI entry. The runtime replaces this body with the coverage-only
// dispatcher from the exact optical package; absent coverage source is invalid.
fn prism_native_optical_coverage(
    surface: RegisteredSurfaceData,
    custom: RegisteredCustomData,
    optical_program_index: u32,
) -> RegisteredOpticalCoverage {
    return RegisteredOpticalCoverage(0.0, false);
}

fn prism_native_registered_evaluate(
    surface: RegisteredSurfaceData,
    lighting: RegisteredLightingContext,
    view: RegisteredView,
    custom: RegisteredCustomData,
    program_id: u32,
    permutation_low: u32,
    permutation_high: u32,
) -> RegisteredResponse {
    // Replaced by the exact validated link section when a registered program
    // is present. The static body is deliberately invalid, never a fallback.
    var invalid: RegisteredResponse;
    invalid.direct = vec3<f32>(bitcast<f32>(0x7fc00000u), 0.0, 0.0);
    invalid.indirect_diffuse = vec3<f32>(0.0);
    invalid.reflection = vec3<f32>(0.0);
    invalid.transmission = vec3<f32>(0.0);
    invalid.emission = vec3<f32>(0.0);
    invalid.alpha = bitcast<f32>(0x7fc00000u);
    return invalid;
}

// The primary frame's camera, the same 16-byte block the composite binds
// (`lighting_gpu` `GpuCameraView`: `position` at offset 0, one pad word). A
// cascade is a shell measured from the camera, so a hit point can only pick the
// cascade the composite picked if it measures from the same position:
// `shadow_visibility` in `shadow/composite.rs` selects with
// `length(world_position - camera_position)`.
//
// The parent frame always binds this slot, but only fills it when it publishes
// the camera: a frame that publishes no camera gets the zero block *and* leaves
// the suffix flag `NATIVE_INCIDENT_FLAG_CAMERA_VIEW` clear, so the directional
// band refuses before reading either the position or the atlas.
struct NativeIncidentCameraView {
    position: vec3<f32>,
    _padding: f32,
};

@group(0) @binding(0) var<storage, read> trace_hits: array<u32>;
@group(0) @binding(1) var<uniform> evaluator_config: NativeGiMaterialEvaluatorConfig;
@group(0) @binding(2) var<storage, read_write> evaluations: array<NativeGiMaterialEvaluationRecord>;
@group(0) @binding(3) var<uniform> native_camera_view: NativeIncidentCameraView;

@group(1) @binding(0) var<storage, read> material_headers: array<PrismMaterialHeader>;
@group(1) @binding(1) var<storage, read> material_parameters: array<u32>;
@group(1) @binding(2) var<storage, read> material_texture_rows: array<PrismMaterialTexture>;
// Plans and programs are packed consecutively into one storage buffer. This
// keeps the evaluator below Metal's combined storage-buffer stage limit while
// preserving both validated tables as real GPU data.
@group(2) @binding(0) var<storage, read> execution_table: array<u32>;
// This frame's shadow atlas, sampled with a comparison sampler at explicit LOD
// 0. The slot tables and the per-layer matrices do *not* arrive here: the
// evaluator already spends the portable eight storage slots, so they travel as
// words in the execution suffix (see `native_incident_shadow_block_base`).
// Bindings 10 and 11: the material contract beneath already owns 0..9 in both
// variants (9 is the bindless generation table), so the shadow pair starts at
// 10.
@group(1) @binding(10) var native_shadow_atlas: texture_depth_2d_array;
@group(1) @binding(11) var native_shadow_sampler: sampler_comparison;
// The shared strict sampler owns the existing material bindings 5..8, including
// the runtime page table clipped against its published entry_count.

// Invocation-local data only: linked layer calls receive the same hit gradients
// through RegisteredGeometry, never through mutable module state.
struct Footprint {
    valid: bool,
    known: u32,
    gradients: vec4<f32>,
    scalar: f32,
    area: f32,
}

fn native_footprint(gradients: vec4<f32>, area: f32, known: u32) -> Footprint {
    var out: Footprint;
    if known > 1u { return out; }
    if known == 0u {
        // Unknown is canonical positive zero, not a known LOD0 footprint.
        if any(bitcast<vec4<u32>>(gradients) != vec4<u32>(0u))
            || bitcast<u32>(area) != 0u { return out; }
        out.valid = true;
        return out;
    }
    if any((bitcast<vec4<u32>>(gradients) & vec4<u32>(0x7f800000u)) == vec4<u32>(0x7f800000u))
        || !finite(area) || area < 0.0 { return out; }
    // Reject overflowing products as well as an overflowing determinant. A
    // cancellation of unrepresentable intermediates cannot validate the hit.
    let positive = gradients.x * gradients.w;
    let negative = gradients.y * gradients.z;
    if !finite(positive) || !finite(negative) { return out; }
    let determinant = positive - negative;
    if !finite(determinant) { return out; }
    let expected_area = abs(determinant);
    // Relative tolerance only; zero area and rank-deficient gradients are
    // legal, but a fabricated positive area must not pass an absolute floor.
    if abs(area - expected_area) > 1.0e-4 * max(area, expected_area) { return out; }
    let dx_length = prism_texture_footprint_length(gradients.xy);
    let dy_length = prism_texture_footprint_length(gradients.zw);
    if !finite(dx_length) || !finite(dy_length)
        || dx_length < 0.0 || dy_length < 0.0 { return out; }
    out.gradients = gradients;
    out.scalar = max(dx_length, dy_length);
    out.area = area;
    out.known = 1u;
    out.valid = true;
    return out;
}

fn native_hit_footprint(hit: array<u32, 44>) -> Footprint {
    var invalid: Footprint;
    if hit[42u] != 0u || hit[43u] != 0u { return invalid; }
    return native_footprint(
        vec4<f32>(
            bitcast<f32>(hit[36u]),
            bitcast<f32>(hit[37u]),
            bitcast<f32>(hit[38u]),
            bitcast<f32>(hit[39u]),
        ),
        bitcast<f32>(hit[40u]), hit[41u],
    );
}

fn native_geometry_footprint(geometry: RegisteredGeometry) -> Footprint {
    let g = geometry.uv_gradients;
    var out = native_footprint(g, abs(g.x * g.w - g.y * g.z), geometry.gradients_valid);
    if geometry.footprint_valid != out.known
        || !finite(geometry.uv_footprint) || geometry.uv_footprint != out.scalar {
        out.valid = false;
    }
    return out;
}

fn invalid_evaluation() -> NativeGiMaterialEvaluationRecord {
    return NativeGiMaterialEvaluationRecord(
        vec3<f32>(0.0),
        0u,
        INVALID,
        INVALID,
        INVALID,
        INVALID,
        INVALID,
        INVALID,
        INVALID,
        INVALID,
        INVALID,
        INVALID,
        INVALID,
        INVALID,
        INVALID,
        INVALID,
        INVALID,
        INVALID,
    );
}

fn execution_plan_at(index: u32) -> ExecutionPlanRow {
    let base = index * 8u;
    return ExecutionPlanRow(
        execution_table[base], execution_table[base + 1u],
        execution_table[base + 2u], execution_table[base + 3u],
        execution_table[base + 4u], execution_table[base + 5u],
        execution_table[base + 6u], execution_table[base + 7u],
    );
}

fn execution_program_at(index: u32) -> ExecutionProgramRow {
    let base = evaluator_config.execution_plan_count * 8u + index * 5u;
    return ExecutionProgramRow(
        execution_table[base], execution_table[base + 1u],
        execution_table[base + 2u], execution_table[base + 3u],
        execution_table[base + 4u],
    );
}

fn native_execution_table_is_valid() -> bool {
    let table_words = arrayLength(&execution_table);
    let plan_count = evaluator_config.execution_plan_count;
    let program_count = evaluator_config.execution_program_count;
    if plan_count > table_words / 8u {
        return false;
    }
    let plan_words = plan_count * 8u;
    let remaining_words = table_words - plan_words;
    return program_count <= remaining_words / 5u;
}

struct TextureSample {
    valid: bool,
    value: vec4<f32>,
}

struct NativeResponse {
    direct: vec3<f32>,
    indirect_diffuse: vec3<f32>,
    reflection: vec3<f32>,
    transmission: vec3<f32>,
    emission: vec3<f32>,
    alpha: f32,
    valid: bool,
}

fn invalid_native_response() -> NativeResponse {
    return NativeResponse(
        vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0),
        vec3<f32>(0.0), vec3<f32>(0.0), 0.0, false,
    );
}

@if(!MATERIAL_BINDLESS) fn sample_vt_row(row: PrismMaterialTexture, uv: vec2<f32>, footprint: Footprint) -> TextureSample {
    var out: TextureSample;
    out.valid = false;
    out.value = vec4<f32>(0.0);
    let vt_config = material_vt_config();
    if !footprint.valid || footprint.known != 1u || !native_texture_row_binding_is_valid(row)
        || evaluator_config.vt_page_table_word_count == 0u
        || vt_config.entry_count > 0x3fffffffu
        || evaluator_config.vt_page_table_word_count > vt_config.entry_count * 4u
        || !(evaluator_config.vt_generation_low != 0u
            || evaluator_config.vt_generation_high != 0u)
        || vt_config.enabled == 0u
        || !material_vt_geometry_is_valid(vt_config)
        || row.virtual_texture_width == 0u
        || row.virtual_texture_height == 0u
        || row.virtual_texture_page_size != vt_config.page_size {
        return out;
    }

    let sampled = sample_layer_texture_grad(row, uv, footprint.scalar, footprint.gradients);
    if !sampled.valid { return out; }
    out.value = sampled.value;
    out.valid = finite(out.value.x)
        && finite(out.value.y)
        && finite(out.value.z)
        && finite(out.value.w);
    return out;
}

@if(!MATERIAL_BINDLESS) fn sample_texture_row(row: PrismMaterialTexture, uv: vec2<f32>, footprint: Footprint) -> TextureSample {
    return sample_vt_row(row, uv, footprint);
}

@if(MATERIAL_BINDLESS) fn sample_texture_row(row: PrismMaterialTexture, uv: vec2<f32>, footprint: Footprint) -> TextureSample {
    var out: TextureSample;
    out.valid = footprint.valid && footprint.known == 1u && native_texture_row_binding_is_valid(row);
    out.value = vec4<f32>(0.0);
    if (!out.valid) { return out; }
    // Portable/VT metadata never bypasses heap generation validation on the
    // bindless path. The shared strict sampler selects the VT/direct route.
    let sampled = sample_layer_texture_grad(row, uv, footprint.scalar, footprint.gradients);
    out.value = sampled.value;
    out.valid = sampled.valid && finite(out.value.x)
        && finite(out.value.y)
        && finite(out.value.z)
        && finite(out.value.w);
    return out;
}

fn native_mask_contract_is_valid(plan: ExecutionPlanRow) -> bool {
    if plan.right_program == INVALID {
        return plan.mask_kind == MASK_KIND_NONE
            && plan.mask_index == 0u
            && plan.blended_channels == 0u
            && plan.blend_domain == BLEND_DOMAIN_FULL_RADIANCE;
    }
    if (plan.mask_kind == MASK_KIND_DYNAMIC_CHANNEL) {
        return plan.mask_index <= 3u;
    }
    // Texture masks are material-local texture-row indices. Region masks use
    // the canonical illumination-mask semantic and therefore keep index zero.
    return (plan.mask_kind == MASK_KIND_TEXTURE)
        || (plan.mask_kind == MASK_KIND_REGION && plan.mask_index == 0u);
}

fn native_blend_domain_is_valid(plan: ExecutionPlanRow) -> bool {
    if plan.right_program == INVALID {
        return plan.blend_domain == BLEND_DOMAIN_FULL_RADIANCE;
    }
    if plan.blend_domain == BLEND_DOMAIN_FULL_RADIANCE {
        return plan.blended_channels == RESPONSE_CHANNEL_RADIANCE;
    }
    if plan.blend_domain == BLEND_DOMAIN_DIRECT_ONLY {
        return plan.blended_channels == RESPONSE_CHANNEL_DIRECT;
    }
    return plan.blend_domain == BLEND_DOMAIN_CUSTOM_CHANNELS
        && plan.blended_channels != 0u
        && (plan.blended_channels & ~RESPONSE_CHANNEL_RADIANCE) == 0u;
}

fn native_texture_binding_contract_is_valid() -> bool {
    @if(MATERIAL_BINDLESS) {
        // Require the host to publish a dense generation table covering the
        // advertised heap before any row can be consumed.
        if !material_texture_generation_table_matches(evaluator_config.texture_slot_count) {
            return false;
        }
    }
    @if(!MATERIAL_BINDLESS) {
        // Non-bindless devices have no authored-image arrays. Every authored
        // row must therefore resolve through the published VT resources.
        if evaluator_config.texture_slot_count != 0u {
            return false;
        }
    }
    return true;
}

fn native_texture_row_binding_is_valid(row: PrismMaterialTexture) -> bool {
    if row.generation == 0u || row.index == INVALID || row.sampler_index == INVALID || !material_sampler_is_valid(row) {
        return false;
    }
    @if(MATERIAL_BINDLESS) {
        if row.index >= evaluator_config.texture_slot_count
            || row.sampler_index >= evaluator_config.texture_slot_count
            || !material_texture_record_is_valid(row) {
            return false;
        }
    }
    @if(!MATERIAL_BINDLESS) {
        // The portable evaluator has no authored-image heap. A non-VT row or
        // incomplete VT metadata would otherwise be folded through an
        // identity semantic fallback by the shared sampler.
        if row.virtual_texture_id == NO_VIRTUAL_TEXTURE
            || row.virtual_texture_width == 0u
            || row.virtual_texture_height == 0u
            || row.virtual_texture_page_size == 0u {
            return false;
        }
    }
    return true;
}

fn native_registered_light_count(lighting: RegisteredLightingContext) -> u32 {
    return lighting.directional_count + lighting.punctual_count;
}

fn native_incident_base() -> u32 {
    return evaluator_config.execution_plan_count*8u+evaluator_config.execution_program_count*5u;
}
fn native_incident_f32(index:u32) -> f32 { return bitcast<f32>(execution_table[index]); }
fn native_incident_vec3(index:u32) -> vec3<f32> {
    return vec3<f32>(native_incident_f32(index),native_incident_f32(index+1u),native_incident_f32(index+2u));
}
fn native_incident_directional_count() -> u32 {
    if evaluator_config.lighting_mode==2u {return 1u;}
    return execution_table[native_incident_base()+2u];
}
fn native_incident_punctual_count() -> u32 {
    if evaluator_config.lighting_mode==2u {return 0u;}
    return execution_table[native_incident_base()+3u];
}
fn native_incident_area_count() -> u32 {
    if evaluator_config.lighting_mode==2u {return 0u;}
    return execution_table[native_incident_base()+4u];
}
// Row bases are rebuilt from the header counts, not from
// `native_incident_directional_count`, because the oracle branch overrides
// those counts while the packed rows stay empty.
fn native_incident_directional_base() -> u32 {
    return native_incident_base()+24u;
}
fn native_incident_punctual_base() -> u32 {
    return native_incident_directional_base()+execution_table[native_incident_base()+2u]*8u;
}
fn native_incident_area_base() -> u32 {
    return native_incident_punctual_base()+execution_table[native_incident_base()+3u]*20u;
}

// ---------------------------------------------------------------------------
// This frame's shadow tables, decoded out of the execution suffix.
//
// The suffix header's word 5 is a flags word; bit 0 announces a
// self-describing block that starts right after the area rows
// (`lighting_trace_gpu/incident_lighting.rs`). The block is
// `16` header words, then the `308` words of the composite's `ShadowUniforms`,
// then `608` words of column-major `mat4x4<f32>`, one matrix per atlas layer in
// the same order the caster pass wrote them (`world-to-light-clip`, so a hit
// point is projected directly and never inverted).
//
// Decoding by word rather than declaring a second uniform block keeps one
// publication for both lanes and costs no extra binding size. Every accessor
// below is bounds-clipped and returns a neutral value when the block is absent,
// so a frame published before the block existed reads exactly the words it read
// then.
// ---------------------------------------------------------------------------
const NATIVE_SHADOW_BLOCK_HEADER_WORDS: u32 = 16u;
const NATIVE_SHADOW_UNIFORM_WORDS: u32 = 308u;
const NATIVE_SHADOW_MATRIX_WORDS: u32 = 608u;
const NATIVE_SHADOW_MATRIX_WORDS_PER_LAYER: u32 = 16u;
const NATIVE_SHADOW_BLOCK_WORDS: u32 = 16u + 308u + 608u;
const NATIVE_SHADOW_MATRIX_COUNT: u32 = 38u;
// Word offsets inside the `308`-word uniform block (`shadow/composite.rs`
// `ShadowUniforms`): a `4`-word header, then `16` cascade, `8` spot, `8` area
// and `6` point slots of eight words each. All three consumed bands — cascade,
// spot, point — read the same words the composite reads, so an occluder cannot
// shadow the primary frame and spare the indirect term at the same point.
const NATIVE_SHADOW_WORD_DIRECTIONAL_COUNT: u32 = 0u;
const NATIVE_SHADOW_WORD_CASCADE_COUNT: u32 = 1u;
const NATIVE_SHADOW_WORD_RESOLUTION: u32 = 2u;
const NATIVE_SHADOW_WORD_FLAGS: u32 = 3u;
// First cascade slot. The directional count and the cascade count are the two
// words in front of the sixteen slots (`SHADOW_CASCADE_SLOTS`).
const NATIVE_SHADOW_WORD_CASCADES: u32 = 4u;
const NATIVE_SHADOW_WORD_SPOTS: u32 = 132u;
const NATIVE_SHADOW_WORD_POINTS: u32 = 260u;
// One cascade set is one directional light's chain: `CASCADE_COUNT` slots, so a
// light's first slot is `light_index * 4`. The composite's `shadow_visibility`
// spells that as the literal `light_index * 4u` rather than as `CASCADE_COUNT`,
// and the two sides are pinned against `SHADOW_CASCADE_SLOTS` in
// `text/unit/gi_hit_shadow_mirror.rs`.
const NATIVE_SHADOW_CASCADES_PER_SET: u32 = 4u;
const NATIVE_SHADOW_CASCADE_CAPACITY: u32 = 16u;
// `ShadowCascadeSlot` word offsets: near split, far split, texel size, depth
// bias, normal bias, enabled, first layer, pad. The selection reads `split_far`
// and `enabled`, the sample reads the biases and `layer_base`; `split_near` and
// `texel_world_size` are the producer's business in both lanes.
const NATIVE_SHADOW_CASCADE_SPLIT_FAR: u32 = 1u;
const NATIVE_SHADOW_CASCADE_DEPTH_BIAS: u32 = 3u;
const NATIVE_SHADOW_CASCADE_NORMAL_BIAS: u32 = 4u;
const NATIVE_SHADOW_CASCADE_ENABLED: u32 = 5u;
const NATIVE_SHADOW_CASCADE_LAYER_BASE: u32 = 6u;
const NATIVE_SHADOW_CASCADE_SLOT_WORDS: u32 = 8u;
const NATIVE_SHADOW_SPOT_CAPACITY: u32 = 8u;
// One cube per frame: the composite publishes at most `SHADOW_POINT_CUBES`
// point slot, and its band's six rows are future headroom, not scanned here.
const NATIVE_SHADOW_POINT_CAPACITY: u32 = 1u;
const NATIVE_SHADOW_SLOT_WORDS: u32 = 8u;
// The uniform block's own flag bits, spelled like the composite's so a frame
// that sets `normal offset` moves the receiver the same way in both lanes.
const NATIVE_SHADOW_FLAG_PCF: u32 = 1u;
const NATIVE_SHADOW_FLAG_NORMAL_OFFSET: u32 = 2u;
// Suffix header flag (word 5, `lighting_trace_gpu/incident_lighting.rs`): the
// frame also published the camera the composite selected its cascades from. The
// bit is clear whenever the publication carries no camera, which keeps such a
// frame's suffix word for word what it was before the directional band existed.
const NATIVE_INCIDENT_FLAG_CAMERA_VIEW: u32 = 2u;
const NATIVE_SHADOW_SPOT_COUNT_SHIFT: u32 = 12u;
const NATIVE_SHADOW_SPOT_COUNT_MASK: u32 = 0xfu << 12u;
const NATIVE_SHADOW_POINT_COUNT_SHIFT: u32 = 16u;
const NATIVE_SHADOW_POINT_COUNT_MASK: u32 = 0xfu << 16u;
// One 3x3 comparison kernel, the composite's tap count and radius. A different
// tap count here would move every penumbra edge by whole texels relative to the
// primary frame.
const NATIVE_SHADOW_PCF_RADIUS: i32 = 1;
const NATIVE_SHADOW_PCF_TAPS: f32 = 9.0;
// A cube's six faces in `CubeFace::ALL` order (+X, -X, +Y, -Y, +Z, -Z).
const NATIVE_SHADOW_FACE_POSITIVE_X: u32 = 0u;
const NATIVE_SHADOW_FACE_NEGATIVE_X: u32 = 1u;
const NATIVE_SHADOW_FACE_POSITIVE_Y: u32 = 2u;
const NATIVE_SHADOW_FACE_NEGATIVE_Y: u32 = 3u;
const NATIVE_SHADOW_FACE_POSITIVE_Z: u32 = 4u;
const NATIVE_SHADOW_FACE_NEGATIVE_Z: u32 = 5u;

// First word of this frame's shadow block, or `INVALID` when the frame
// published none.
//
// The oracle branch (mode 2) publishes no rows and no block, so it is refused
// before the header is read: its suffix is only the two execution tables.
fn native_incident_shadow_block_base() -> u32 {
    if evaluator_config.lighting_mode==2u {return INVALID;}
    let base=native_incident_base();
    let words=arrayLength(&execution_table);
    if base>=words {return INVALID;}
    if (execution_table[base+5u]&1u)==0u {return INVALID;}
    let block=native_incident_area_base()+execution_table[base+4u]*28u;
    // Header plus both tables must fit: a truncated block is a malformed
    // publication, and reading past it would borrow the next frame's words.
    if block>words||words-block<NATIVE_SHADOW_BLOCK_WORDS {return INVALID;}
    // The block is self-describing, so a publisher from a different ABI is
    // refused instead of being reinterpreted: word 0 is the whole extent, 2 the
    // uniform words, 3 the matrix count and 4 the matrix words.
    if execution_table[block]!=NATIVE_SHADOW_BLOCK_WORDS
        ||execution_table[block+2u]!=NATIVE_SHADOW_UNIFORM_WORDS
        ||execution_table[block+3u]!=NATIVE_SHADOW_MATRIX_COUNT
        ||execution_table[block+4u]!=NATIVE_SHADOW_MATRIX_WORDS {return INVALID;}
    return block;
}

fn native_incident_shadow_block_word(index:u32) -> u32 {
    let block=native_incident_shadow_block_base();
    if block==INVALID {return 0u;}
    let word=block+NATIVE_SHADOW_BLOCK_HEADER_WORDS+index;
    if word>=arrayLength(&execution_table) {return 0u;}
    return execution_table[word];
}

// One word of the composite's `ShadowUniforms` block, or `0` outside it.
fn native_incident_shadow_uniform_word(index:u32) -> u32 {
    if index>=NATIVE_SHADOW_UNIFORM_WORDS {return 0u;}
    return native_incident_shadow_block_word(index);
}

// One word of the `608`-word matrix table, or `0` outside it.
fn native_incident_shadow_matrix_word(index:u32) -> u32 {
    if index>=NATIVE_SHADOW_MATRIX_WORDS {return 0u;}
    return native_incident_shadow_block_word(NATIVE_SHADOW_UNIFORM_WORDS+index);
}

// One atlas layer's `world-to-light-clip` matrix.
//
// Column-major: word `column*4 + row`, the order `to_cols_array` wrote
// (`shadow_point::point_face_matrix`) and the order the caster pass uploads.
// `bitcast<f32>` rather than an aligned load, because the table starts at an
// arbitrary word offset inside a `u32` array.
fn native_incident_shadow_matrix(layer:u32) -> mat4x4<f32> {
    var matrix:mat4x4<f32>;
    for (var column=0u;column<4u;column+=1u) {
        for (var row=0u;row<4u;row+=1u) {
            matrix[column][row]=bitcast<f32>(native_incident_shadow_matrix_word(
                layer*NATIVE_SHADOW_MATRIX_WORDS_PER_LAYER+column*4u+row));
        }
    }
    return matrix;
}

fn native_incident_shadow_uniform_f32(index:u32) -> f32 {
    return bitcast<f32>(native_incident_shadow_uniform_word(index));
}
fn native_incident_lighting_is_valid() -> bool {
    let base=native_incident_base();let words=arrayLength(&execution_table);
    if base>words || words-base<24u {return false;}
    let mode=execution_table[base+1u];let dc=execution_table[base+2u];let pc=execution_table[base+3u];
    let ac=execution_table[base+4u];
    // Mode 1 is the analytic publication without areas, mode 3 is the same
    // publication carrying area emitters, and mode 2 is the oracle. The config
    // names that same class, so a producer that publishes area rows behind a
    // class which cannot express them is malformed instead of degraded.
    let abi_mode=evaluator_config.lighting_mode;
    // Word 5 is a flags word: bit 0 announces a self-describing shadow block
    // after the area rows and bit 1 announces that the frame bound the camera
    // block the cascade band measures from; every other bit is still reserved
    // and must be zero. Both bits are skipped here — parsing the block and
    // reading the camera are the shadow sampler's job — so a publication that
    // carries either is not rejected for having it. Rejecting bit 1 here used to
    // read as "the whole lighting publication is malformed", which is why the
    // mask names both bits instead of clearing only bit 0.
    let flags=execution_table[base+5u];
    let block_words=select(0u,932u,(flags&1u)==1u);
    if execution_table[base]!=0x50474931u || dc>1024u || pc>1024u || ac>1024u
        || (mode!=1u && mode!=2u && mode!=3u) || ((mode==3u)!=(ac!=0u))
        || abi_mode!=mode
        || (mode==2u && (dc!=0u || pc!=0u || ac!=0u))
        || (flags&0xfffffffcu)!=0u || execution_table[base+6u]!=0u || execution_table[base+7u]!=0u
        || words-base<24u+dc*8u+pc*20u+ac*28u+block_words {return false;}
    if execution_table[base+8u]==0u {return false;}
    for(var i=5u;i<24u+dc*8u+pc*20u+ac*28u;i++) {if !finite(native_incident_f32(base+i)) {return false;}}
    let style=native_incident_stylized();
    if style.wrap<0.0||style.wrap>1.0||style.ramp_softness<0.0||style.ramp_softness>1.0
        ||style.shadow_threshold<0.0||style.shadow_threshold>1.0||style.shadow_softness<0.0||style.shadow_softness>1.0
        ||style.specular_intensity<0.0||style.specular_threshold<0.0||style.specular_threshold>1.0
        ||style.specular_softness<0.0||style.specular_softness>1.0||any(style.specular_color<vec3<f32>(0.0))
        ||style.rim_intensity<0.0||any(style.rim_color<vec3<f32>(0.0))||style.rim_power<0.0 {return false;}
    for(var i=0u;i<dc;i++) {
        let b=base+24u+i*8u;let d=native_incident_vec3(b);let energy=native_incident_vec3(b+4u);
        let len=dot(d,d);let visibility=native_incident_f32(b+3u);
        if !finite(len)||len<=1e-12||any(energy<vec3<f32>(0.0))||visibility<0.0||visibility>1.0||execution_table[b+7u]!=0u {return false;}
    }
    for(var i=0u;i<pc;i++) {
        let b=base+24u+dc*8u+i*20u;let scale=native_incident_f32(b+7u);
        let d=native_incident_vec3(b+8u);let len=dot(d,d);let visibility=native_incident_f32(b+12u);
        if native_incident_f32(b+3u)<0.0||scale<0.0||any(native_incident_vec3(b+4u)<vec3<f32>(0.0))||visibility<0.0||visibility>1.0
            || (scale!=0.0 && (!finite(len)||abs(len-1.0)>0.001)) {return false;}
        for(var pad=13u;pad<20u;pad++) {if execution_table[b+pad]!=0u {return false;}}
    }
    for(var i=0u;i<ac;i++) {
        let b=base+24u+dc*8u+pc*20u+i*28u;let kind=execution_table[b+24u];
        let visibility=f32(execution_table[b+25u]);
        if kind>2u||visibility<0.0||visibility>1.0
            || execution_table[b+26u]!=0u || execution_table[b+27u]!=0u
            || any(native_incident_vec3(b+16u)<vec3<f32>(0.0))
            || native_incident_f32(b+20u)<0.0 || native_incident_f32(b+21u)<0.0 {return false;}
        if kind!=2u {
            let d=native_incident_vec3(b+4u);let len=dot(d,d);
            if !finite(len)||abs(len-1.0)>0.001 {return false;}
        }
    }
    return true;
}
fn native_incident_stylized() -> RegisteredStylizedParams {
    let b=native_incident_base()+8u;
    return RegisteredStylizedParams(execution_table[b],native_incident_f32(b+1u),native_incident_f32(b+2u),native_incident_f32(b+3u),
        native_incident_f32(b+4u),native_incident_f32(b+5u),native_incident_f32(b+6u),native_incident_f32(b+7u),
        native_incident_vec3(b+8u),native_incident_f32(b+11u),native_incident_vec3(b+12u),native_incident_f32(b+15u));
}

// Area emitters reach the secondary hit as a four-sample quadrature. These
// five functions and the accumulation loop below are copies of the composite
// lane's inline WGSL (`lighting_gpu.rs` `area_sample`:888, `area_measure`:919,
// `composite_area_source_cosine`:1568, `basis_tangent`:873, sample loop in
// `composite_evaluate_program`:1868); they exist here because the composite
// lane reads its own storage binding. Delete the copies when the quadrature
// moves into a shared module.
const NATIVE_INCIDENT_PI: f32 = 3.141592653589793;

fn native_incident_area_uv(sample:u32) -> vec2<f32> {
    if sample==1u {return vec2<f32>(0.57735026,-0.57735026);}
    if sample==2u {return vec2<f32>(-0.57735026,0.57735026);}
    if sample==3u {return vec2<f32>(0.57735026,0.57735026);}
    return vec2<f32>(-0.57735026,-0.57735026);
}
fn native_incident_area_disk_offset(sample:u32) -> vec2<f32> {
    if sample==1u {return vec2<f32>(-0.5,0.0);}
    if sample==2u {return vec2<f32>(0.0,0.5);}
    if sample==3u {return vec2<f32>(0.0,-0.5);}
    return vec2<f32>(0.5,0.0);
}
fn native_incident_area_capsule_t(sample:u32) -> f32 {
    if sample==1u {return 0.375;}
    if sample==2u {return 0.625;}
    if sample==3u {return 0.875;}
    return 0.125;
}
fn native_incident_area_capsule_angle(sample:u32) -> f32 {
    if sample==1u {return 1.5707963;}
    if sample==2u {return 3.1415927;}
    if sample==3u {return 4.712389;}
    return 0.0;
}
fn native_incident_area_tangent(direction:vec3<f32>) -> vec3<f32> {
    let n=native_normalize_or(direction,vec3<f32>(0.0,1.0,0.0));
    let reference=select(vec3<f32>(0.0,1.0,0.0),vec3<f32>(1.0,0.0,0.0),abs(n.y)>0.9);
    return native_normalize_or(cross(reference,n),vec3<f32>(1.0,0.0,0.0));
}
fn native_incident_area_bitangent(direction:vec3<f32>) -> vec3<f32> {
    let n=native_normalize_or(direction,vec3<f32>(0.0,1.0,0.0));
    return native_normalize_or(cross(n,native_incident_area_tangent(n)),vec3<f32>(0.0,0.0,1.0));
}
fn native_incident_area_sample(row:u32,sample:u32) -> vec3<f32> {
    let kind=execution_table[row+24u];
    let origin=native_incident_vec3(row);
    let radius=native_incident_f32(row+20u);
    if kind==0u {
        let uv=native_incident_area_uv(sample);
        return origin+native_incident_vec3(row+8u)*(radius*uv.x)
            +native_incident_vec3(row+12u)*(native_incident_f32(row+21u)*uv.y);
    }
    let vector_a=native_incident_vec3(row+4u);
    if kind==1u {
        let offset=native_incident_area_disk_offset(sample);
        return origin+native_incident_area_tangent(vector_a)*(radius*offset.x)
            +native_incident_area_bitangent(vector_a)*(radius*offset.y);
    }
    let span=vector_a-origin;
    let axis=native_normalize_or(span,vec3<f32>(0.0,1.0,0.0));
    let center=origin+span*native_incident_area_capsule_t(sample);
    let angle=native_incident_area_capsule_angle(sample);
    let radial=native_incident_area_tangent(axis)*cos(angle)+native_incident_area_bitangent(axis)*sin(angle);
    return center+radial*radius;
}
fn native_incident_area_measure(row:u32) -> f32 {
    let kind=execution_table[row+24u];
    if kind==0u {return 4.0*native_incident_f32(row+20u)*native_incident_f32(row+21u);}
    let radius=native_incident_f32(row+20u);
    if kind==1u {return NATIVE_INCIDENT_PI*radius*radius;}
    let span=native_incident_vec3(row+4u)-native_incident_vec3(row);
    return 2.0*NATIVE_INCIDENT_PI*radius*sqrt(dot(span,span))
        +4.0*NATIVE_INCIDENT_PI*radius*radius;
}
fn native_incident_area_source_cosine(row:u32,point:vec3<f32>,direction:vec3<f32>) -> f32 {
    let kind=execution_table[row+24u];
    let towards_light=-direction;
    if kind==0u || kind==1u {
        return max(dot(native_normalize_or(native_incident_vec3(row+4u),vec3<f32>(0.0,-1.0,0.0)),towards_light),0.0);
    }
    let origin=native_incident_vec3(row);
    let axis=native_normalize_or(native_incident_vec3(row+4u)-origin,vec3<f32>(0.0,1.0,0.0));
    let center=(origin+native_incident_vec3(row+4u))*0.5;
    let radial=native_normalize_or(point-center,native_incident_area_tangent(axis));
    return max(dot(radial,towards_light),0.0);
}

// One quadrature sample of one area row, spelled exactly like the composite
// lane's per-sample irradiance (`measure*0.25*cos_source/d²`). A zero
// illuminance means "no contribution", so degenerate geometry, a zero measure
// or a back-facing source can never leak a NaN or a negative lobe into a
// response.
fn native_incident_area_direct_sample(
    row:u32,
    sample:u32,
    measure:f32,
    energy:vec3<f32>,
    visibility:f32,
    point:vec3<f32>,
) -> DirectLightSample {
    var out: DirectLightSample;
    out.direction=vec3<f32>(0.0,1.0,0.0);
    out.illuminance=vec3<f32>(0.0);
    out.visibility=0.0;
    if !finite(measure)||measure<=0.0 {return out;}
    let position=native_incident_area_sample(row,sample);
    let delta=position-point;let d2=dot(delta,delta);
    if !finite(d2)||d2<=1e-8 {return out;}
    let direction=delta*inverseSqrt(d2);
    let source_cosine=native_incident_area_source_cosine(row,position,direction);
    if source_cosine<=0.0 {return out;}
    out.direction=direction;
    out.illuminance=energy*(measure*0.25*source_cosine/d2);
    out.visibility=visibility;
    return out;
}
const NATIVE_INCIDENT_NO_PUNCTUAL: u32 = 0xFFFFFFFFu;

// The light-tree seam. A build that binds a hierarchy replaces both bodies
// below with the pruning traversal; a build without one keeps these
// pass-throughs, which report exactly the unpruned counts and indices.
fn native_incident_selection_count(lighting: RegisteredLightingContext) -> u32 {
    return lighting.punctual_count;
}
fn native_incident_selection_punctual(lighting: RegisteredLightingContext, local: u32) -> u32 {
    return local;
}

fn native_incident_context(frame:RegisteredFrame,position:vec3<f32>) -> RegisteredLightingContext {
    var lighting:RegisteredLightingContext;
    lighting.frame=frame;lighting.world_position=position;
    lighting.directional_count=native_incident_directional_count();lighting.punctual_count=native_incident_punctual_count();
    lighting.punctual_count=native_incident_selection_count(lighting);
    // Area emitters are published as their own rows, so a registered program
    // reads them through `registered_area` instead of having them folded into
    // the directional/punctual counts it already loops over.
    lighting.area_count=native_incident_area_count();
    lighting.specular_weight=vec3<f32>(1.0);lighting.environment.exposure=1.0;
    lighting.environment.directional_count=lighting.directional_count;
    lighting.environment.punctual_count=lighting.punctual_count;
    lighting.environment.stylized=native_incident_stylized();
    return lighting;
}

fn registered_light(lighting: RegisteredLightingContext, index: u32) -> RegisteredLight {
    var invalid: RegisteredLight;
    invalid.direction = vec3<f32>(0.0, 1.0, 0.0);
    invalid.illuminance = vec3<f32>(0.0);
    invalid.visibility = 0.0;
    invalid.valid = 0.0;
    if index >= native_registered_light_count(lighting) { return invalid; }
    if evaluator_config.lighting_mode==2u {
        return RegisteredLight(native_normalize_or(lighting.frame.normal,vec3<f32>(0.0,1.0,0.0)),vec3<f32>(1.0),1.0,1.0);
    }
    let base=native_incident_directional_base();
    if index<lighting.directional_count {
        let b=base+index*8u;
        let direction=normalize(native_incident_vec3(b));
        // The primary frame attenuates this same light with the frame's cascade
        // band, so a hit point has to see the same occlusion — a receiver the
        // composite shadows must not keep a bright indirect bounce through it.
        // The multiplier is scalar and applied to the published illuminance,
        // like the punctual branch's; `index` is the composite's directional
        // table index, which is what a cascade set names.
        let shadow=native_incident_shadow_directional_visibility(
            index,lighting.world_position,lighting.frame.normal,direction);
        return RegisteredLight(
            direction,native_incident_vec3(b+4u)*shadow,native_incident_f32(b+3u),1.0);
    }
    let local=native_incident_selection_punctual(lighting,index-lighting.directional_count);
    if local==NATIVE_INCIDENT_NO_PUNCTUAL {return invalid;}
    let b=base+lighting.directional_count*8u+local*20u;
    let delta=native_incident_vec3(b)-lighting.world_position;let d2=dot(delta,delta);
    if !finite(d2)||d2<=1e-8 {return invalid;}
    let direction=delta*inverseSqrt(d2);var attenuation=1.0/max(d2,1e-4);
    let range=native_incident_f32(b+3u);
    if range>0.0 {
        let ratio=min(d2/(range*range),1.0);let window=max(1.0-ratio*ratio,0.0);attenuation*=window*window;
    }
    let scale=native_incident_f32(b+7u);
    if scale!=0.0 {
        let cone=clamp(dot(native_incident_vec3(b+8u),-direction)*scale+native_incident_f32(b+11u),0.0,1.0);
        attenuation*=cone*cone;
    }
    // Match Native's punctual convention: the published emitter visibility
    // is part of attenuation. It is not a newly traced per-hit shadow sample.
    let illuminance=native_incident_vec3(b+4u)*attenuation*native_incident_f32(b+12u);
    // The primary frame attenuates this same light with this frame's own shadow
    // map, so the hit point has to see the same occlusion: a receiver the
    // composite shadows must not keep a bright indirect bounce through it. The
    // multiplier is applied to the emitter's illuminance like the published
    // visibility is — scalar, never weighted into a sum — and `local` is the
    // composite's punctual table index, which is what a shadow slot names.
    let shadow=native_incident_shadow_punctual_visibility(lighting,local,b);
    return RegisteredLight(direction,illuminance*shadow,1.0,1.0);
}

// ---------------------------------------------------------------------------
// Punctual shadow sampling.
//
// The arithmetic below is the composite's `shadow_spot_visibility` and
// `shadow_point_visibility` (`shadow/composite.rs`), evaluated against a hit
// point instead of a pixel: same cone gate, same range window, same normal
// offset, the same `world-to-light-clip` projection with the y axis flipped, the
// same slope-scaled depth bias and the same 3x3 comparison kernel. Any
// divergence would make a shadow edge visible exactly where the indirect term
// disagrees with the direct one.
//
// The directional band is the composite's `shadow_visibility`: same cascade
// selection over `split_far`, same `layer_base + cascade` layer, same matrix
// table index (`light_index * 4 + cascade`, which the producer makes equal to
// the layer), same y flip, same slope-scaled bias and the same PCF gate.
//
// Every rejection returns 1.0 *before* the comparison sampler is touched, so a
// hit point outside the emitter's cone, range or fit keeps the light it had
// before this pass existed — and a frame with no shadow block never reads the
// atlas at all.
// ---------------------------------------------------------------------------
fn native_incident_shadow_project(world_position:vec3<f32>,view_proj:mat4x4<f32>) -> vec3<f32> {
    let clip=view_proj*vec4<f32>(world_position,1.0);
    let ndc=clip.xyz*(1.0/clip.w);
    // Clip-space y grows upward, shadow-map rows grow downward.
    return vec3<f32>(ndc.x*0.5+0.5,0.5-ndc.y*0.5,ndc.z);
}

fn native_incident_shadow_compare(uv:vec2<f32>,layer:u32,depth:f32) -> f32 {
    // `textureSampleCompareLevel` compares at mip 0 and needs no derivatives,
    // which is what a compute pass requires; the implicit-level form is not
    // allowed here.
    return textureSampleCompareLevel(native_shadow_atlas,native_shadow_sampler,uv,i32(layer),depth);
}

fn native_incident_shadow_pcf(uv:vec2<f32>,layer:u32,depth:f32) -> f32 {
    let resolution=max(native_incident_shadow_uniform_word(NATIVE_SHADOW_WORD_RESOLUTION),1u);
    let texel=1.0/f32(resolution);
    var sum=0.0;
    for (var y=-NATIVE_SHADOW_PCF_RADIUS;y<=NATIVE_SHADOW_PCF_RADIUS;y+=1) {
        for (var x=-NATIVE_SHADOW_PCF_RADIUS;x<=NATIVE_SHADOW_PCF_RADIUS;x+=1) {
            sum=sum+native_incident_shadow_compare(
                uv+vec2<f32>(f32(x),f32(y))*texel,layer,depth);
        }
    }
    return sum/NATIVE_SHADOW_PCF_TAPS;
}

// Slope-scaled depth bias, in normalised depth like the composite's: a receiver
// lit at grazing incidence spans more depth per texel. The floor on the cosine
// is the composite's, so the two lanes cannot disagree by a bias step.
fn native_incident_shadow_slope(ndotl_input:f32) -> f32 {
    let ndotl=clamp(ndotl_input,0.0,1.0);
    return sqrt(max(1.0-ndotl*ndotl,0.0))/max(ndotl,0.15);
}

fn native_incident_shadow_normal_offset(
    world_position:vec3<f32>,
    normal:vec3<f32>,
    normal_bias:f32,
) -> vec3<f32> {
    if (native_incident_shadow_uniform_word(NATIVE_SHADOW_WORD_FLAGS)
        &NATIVE_SHADOW_FLAG_NORMAL_OFFSET)==0u {return world_position;}
    return world_position+normal*normal_bias;
}

fn native_incident_shadow_spot_slot(light_index:u32) -> i32 {
    let flags=native_incident_shadow_uniform_word(NATIVE_SHADOW_WORD_FLAGS);
    let count=(flags&NATIVE_SHADOW_SPOT_COUNT_MASK)>>NATIVE_SHADOW_SPOT_COUNT_SHIFT;
    var slot=0u;
    loop {
        if slot>=count||slot>=NATIVE_SHADOW_SPOT_CAPACITY {return -1;}
        let row=NATIVE_SHADOW_WORD_SPOTS+slot*NATIVE_SHADOW_SLOT_WORDS;
        let enabled=native_incident_shadow_uniform_f32(row+2u);
        if enabled>0.5&&native_incident_shadow_uniform_word(row)==light_index {return i32(slot);}
        slot=slot+1u;
    }
    return -1;
}

fn native_incident_shadow_point_slot(light_index:u32) -> i32 {
    let flags=native_incident_shadow_uniform_word(NATIVE_SHADOW_WORD_FLAGS);
    let count=(flags&NATIVE_SHADOW_POINT_COUNT_MASK)>>NATIVE_SHADOW_POINT_COUNT_SHIFT;
    var slot=0u;
    loop {
        if slot>=count||slot>=NATIVE_SHADOW_POINT_CAPACITY {return -1;}
        let row=NATIVE_SHADOW_WORD_POINTS+slot*NATIVE_SHADOW_SLOT_WORDS;
        let enabled=native_incident_shadow_uniform_f32(row+2u);
        if enabled>0.5&&native_incident_shadow_uniform_word(row)==light_index {return i32(slot);}
        slot=slot+1u;
    }
    return -1;
}

// The cube face that owns `offset`, the light-to-receiver vector.
//
// This is `CubeFace::of_direction` spelled out: the largest absolute component
// wins and ties go to the earlier face in `CubeFace::ALL` order, which is why
// every test is `>=` against the axis that precedes it. The composite picks the
// face from the *biased* receiver for the same reason — the six faces partition
// the sphere, so a receiver within one normal-bias of an edge stays inside the
// face it is compared against.
fn native_incident_shadow_face(offset:vec3<f32>) -> u32 {
    let magnitude=abs(offset);
    if magnitude.x>=magnitude.y&&magnitude.x>=magnitude.z {
        return select(NATIVE_SHADOW_FACE_POSITIVE_X,NATIVE_SHADOW_FACE_NEGATIVE_X,offset.x<0.0);
    }
    if magnitude.y>=magnitude.z {
        return select(NATIVE_SHADOW_FACE_POSITIVE_Y,NATIVE_SHADOW_FACE_NEGATIVE_Y,offset.y<0.0);
    }
    return select(NATIVE_SHADOW_FACE_POSITIVE_Z,NATIVE_SHADOW_FACE_NEGATIVE_Z,offset.z<0.0);
}

fn native_incident_shadow_spot_visibility(
    light_index:u32,
    world_position:vec3<f32>,
    normal:vec3<f32>,
    light_position:vec3<f32>,
    light_range:f32,
    spot_axis:vec3<f32>,
) -> f32 {
    let slot_index=native_incident_shadow_spot_slot(light_index);
    if slot_index<0 {return 1.0;}
    let row=NATIVE_SHADOW_WORD_SPOTS+u32(slot_index)*NATIVE_SHADOW_SLOT_WORDS;
    let to_light=light_position-world_position;
    let distance_squared=dot(to_light,to_light);
    if !finite(distance_squared)||distance_squared<=1.0e-8 {return 1.0;}
    let to_light_direction=to_light*inverseSqrt(distance_squared);
    // The cone test is the emitter's own: outside the outer cone the light
    // delivers exactly zero, so its map must not participate at all.
    if dot(spot_axis,-to_light_direction)<native_incident_shadow_uniform_f32(row+3u) {return 1.0;}
    if light_range>0.0&&distance_squared>=light_range*light_range {return 1.0;}
    let layer=native_incident_shadow_uniform_word(row+1u);
    let offset_position=native_incident_shadow_normal_offset(
        world_position,normal,native_incident_shadow_uniform_f32(row+7u));
    let uv_depth=native_incident_shadow_project(
        offset_position,native_incident_shadow_matrix(layer));
    if any(uv_depth<vec3<f32>(0.0))||any(uv_depth>vec3<f32>(1.0)) {
        // Behind the near plane, past the far plane, or outside the fit's uv
        // square: nothing was rendered there, so nothing is known.
        return 1.0;
    }
    let depth=uv_depth.z-native_incident_shadow_uniform_f32(row+6u)
        *(1.0+native_incident_shadow_slope(dot(normal,to_light_direction)));
    return native_incident_shadow_pcf(uv_depth.xy,layer,depth);
}

fn native_incident_shadow_point_visibility(
    light_index:u32,
    world_position:vec3<f32>,
    normal:vec3<f32>,
    light_position:vec3<f32>,
    light_range:f32,
) -> f32 {
    let slot_index=native_incident_shadow_point_slot(light_index);
    if slot_index<0 {return 1.0;}
    let row=NATIVE_SHADOW_WORD_POINTS+u32(slot_index)*NATIVE_SHADOW_SLOT_WORDS;
    let to_light=light_position-world_position;
    let distance_squared=dot(to_light,to_light);
    if !finite(distance_squared)||distance_squared<=1.0e-8 {return 1.0;}
    let to_light_direction=to_light*inverseSqrt(distance_squared);
    // Past the range window the attenuation is exactly zero, so the map must not
    // participate: return before any texel is read.
    if light_range>0.0&&distance_squared>=light_range*light_range {return 1.0;}
    let layer_base=native_incident_shadow_uniform_word(row+1u);
    // Point slots are `light_index, layer_base, enabled, far, texel, depth_bias,
    // normal_bias, reserved` — one word earlier for the last two than a spot
    // slot, which spends a word on `cos_outer`.
    let offset_position=native_incident_shadow_normal_offset(
        world_position,normal,native_incident_shadow_uniform_f32(row+6u));
    let face=native_incident_shadow_face(offset_position-light_position);
    let layer=layer_base+face;
    let uv_depth=native_incident_shadow_project(
        offset_position,native_incident_shadow_matrix(layer));
    if any(uv_depth<vec3<f32>(0.0))||any(uv_depth>vec3<f32>(1.0)) {return 1.0;}
    let depth=uv_depth.z-native_incident_shadow_uniform_f32(row+5u)
        *(1.0+native_incident_shadow_slope(dot(normal,to_light_direction)));
    return native_incident_shadow_pcf(uv_depth.xy,layer,depth);
}

// Visibility of one punctual row's light at this hit point.
//
// `light_index` is the composite's punctual table index the row was packed
// from and `row` is the row's first suffix word, so the emitter's position,
// range, cone and axis are read from the same record the illuminance came from.
fn native_incident_shadow_punctual_visibility(
    lighting:RegisteredLightingContext,
    light_index:u32,
    row:u32,
) -> f32 {
    if native_incident_shadow_block_base()==INVALID {return 1.0;}
    let light_position=native_incident_vec3(row);
    let light_range=native_incident_f32(row+3u);
    // The same word the composite branches on: a cone means a spot layer, a
    // point light means a cube, and a light may own at most one of them.
    if native_incident_f32(row+7u)!=0.0 {
        return native_incident_shadow_spot_visibility(
            light_index,lighting.world_position,lighting.frame.normal,
            light_position,light_range,native_incident_vec3(row+8u));
    }
    return native_incident_shadow_point_visibility(
        light_index,lighting.world_position,lighting.frame.normal,
        light_position,light_range);
}

// The composite's directional visibility, evaluated at a hit point.
//
// `shadow_visibility` in `shadow/composite.rs` walks the set in published order
// and stops at the *first* enabled cascade whose `split_far` still covers the
// receiver's distance from the camera — on the producer's ascending ladder that
// is the tightest resident map, the one fitted for this distance. It projects
// with the matrix that slot names, biases by the slot's own depth bias and
// samples `layer_base + cascade`. Every branch below is that function's branch,
// in its order. The composite used to scan past the first match, which left the
// *widest* cascade of the set selected and made this mirror wrong in the same
// way; the loop here breaks for that reason and not for speed.
fn native_incident_shadow_directional_visibility(
    light_index:u32,
    world_position:vec3<f32>,
    normal:vec3<f32>,
    to_light:vec3<f32>,
) -> f32 {
    // The block, the camera flag and the light's own band are all refusals that
    // predate any sampling: a frame without a plan, a frame that could not name
    // its camera, and an index outside the published directional count all keep
    // the light at the value it had. The camera bit lives in the publication's
    // own header (word 5 of the suffix), not in the shadow block's header, so it
    // is read through `native_incident_base()` and not through the block offset.
    let block=native_incident_shadow_block_base();
    if block==INVALID {return 1.0;}
    if (execution_table[native_incident_base()+5u]&NATIVE_INCIDENT_FLAG_CAMERA_VIEW)==0u {
        return 1.0;
    }
    let cascade_count=native_incident_shadow_uniform_word(NATIVE_SHADOW_WORD_CASCADE_COUNT);
    if cascade_count==0u {return 1.0;}
    if light_index>=native_incident_shadow_uniform_word(NATIVE_SHADOW_WORD_DIRECTIONAL_COUNT) {
        return 1.0;
    }
    // The one quantity the composite measures that a hit point cannot infer: the
    // receiver's distance from the primary frame's camera.
    let distance=length(world_position-native_camera_view.position);
    let first=NATIVE_SHADOW_WORD_CASCADES
        +light_index*NATIVE_SHADOW_CASCADES_PER_SET*NATIVE_SHADOW_CASCADE_SLOT_WORDS;
    // A set holds `NATIVE_SHADOW_CASCADES_PER_SET` slots, so a publication that
    // claims more than that is malformed and the surplus slots belong to another
    // light: reading them would shadow this light with a stranger's cascade.
    let published=min(cascade_count,NATIVE_SHADOW_CASCADES_PER_SET);
    // The first cascade whose split still contains the receiver wins, matching
    // `shadow_visibility` in `shadow/composite.rs`: ascending splits make that
    // the tightest resident map, which is the one fitted for this distance. The
    // composite used to keep scanning and land on the widest cascade of the set;
    // the mirror copies the break so the two lanes cannot drift apart again.
    var chosen=-1;
    for (var index=0u;index<published;index+=1u) {
        let row=first+index*NATIVE_SHADOW_CASCADE_SLOT_WORDS;
        let enabled=native_incident_shadow_uniform_f32(row+NATIVE_SHADOW_CASCADE_ENABLED);
        let split_far=native_incident_shadow_uniform_f32(row+NATIVE_SHADOW_CASCADE_SPLIT_FAR);
        if enabled>0.5&&distance<=split_far {chosen=i32(index);break;}
    }
    if chosen<0 {return 1.0;}
    let row=first+u32(chosen)*NATIVE_SHADOW_CASCADE_SLOT_WORDS;
    let offset_position=native_incident_shadow_normal_offset(
        world_position,normal,
        native_incident_shadow_uniform_f32(row+NATIVE_SHADOW_CASCADE_NORMAL_BIAS));
    // The composite indexes the matrix table by `light_index * 4 + cascade` and
    // the atlas layer by `slot.layer_base + cascade`; the producer writes both
    // from `index * CASCADE_COUNT + cascade`, so they agree, and both are read
    // here from the words the composite itself reads.
    let matrix_index=light_index*NATIVE_SHADOW_CASCADES_PER_SET+u32(chosen);
    let layer_base=native_incident_shadow_uniform_f32(row+NATIVE_SHADOW_CASCADE_LAYER_BASE);
    let layer=i32(layer_base)+chosen;
    if layer<0||layer>=i32(NATIVE_SHADOW_MATRIX_COUNT) {return 1.0;}
    let uv_depth=native_incident_shadow_project(
        offset_position,native_incident_shadow_matrix(matrix_index));
    if any(uv_depth<vec3<f32>(0.0))||any(uv_depth>vec3<f32>(1.0)) {return 1.0;}
    let depth=uv_depth.z-native_incident_shadow_uniform_f32(row+NATIVE_SHADOW_CASCADE_DEPTH_BIAS)
        *(1.0+native_incident_shadow_slope(dot(normal,to_light)));
    // The composite gates every band on the uniform block's PCF flag; the
    // punctual helpers above predate that gate and always run the 3x3 kernel, so
    // this branch spells the flag out rather than reusing them blindly.
    if (native_incident_shadow_uniform_word(NATIVE_SHADOW_WORD_FLAGS)
        &NATIVE_SHADOW_FLAG_PCF)==0u {
        return native_incident_shadow_compare(uv_depth.xy,u32(layer),depth);
    }
    return native_incident_shadow_pcf(uv_depth.xy,u32(layer),depth);
}

fn registered_area(lighting: RegisteredLightingContext, index: u32) -> RegisteredArea {
    var invalid: RegisteredArea;
    invalid.shape = 0xffffffffu;
    invalid.two_sided = 0u;
    invalid.pad0 = 0u;
    // Areas are published as their own rows directly after the punctual rows.
    // An index past the published count, or a row that does not fit the packed
    // suffix, yields the invalid record rather than an out-of-bounds read.
    if index >= lighting.area_count { return invalid; }
    let row = native_incident_area_base() + index * 28u;
    if row + 28u > arrayLength(&execution_table) { return invalid; }
    // Field-for-field the same record the composite lane publishes
    // (`lighting_gpu.rs` `registered_area`): origin, range, radiance with its
    // intensity, the rectangle axes and half extents, and the kind/visibility
    // words. `radius`/`pad0` stay zero in both lanes.
    return RegisteredArea(
        native_incident_f32(row), native_incident_f32(row + 1u), native_incident_f32(row + 2u),
        native_incident_f32(row + 23u),
        native_incident_f32(row + 16u), native_incident_f32(row + 17u), native_incident_f32(row + 18u),
        native_incident_f32(row + 19u),
        native_incident_f32(row + 8u), native_incident_f32(row + 9u), native_incident_f32(row + 10u),
        native_incident_f32(row + 20u),
        native_incident_f32(row + 12u), native_incident_f32(row + 13u), native_incident_f32(row + 14u),
        native_incident_f32(row + 21u),
        execution_table[row + 24u], execution_table[row + 25u], 0.0, 0u,
    );
}

fn registered_custom_word(custom: RegisteredCustomData, index: u32) -> u32 {
    if index >= custom.header.parameter_size / 4u
        || custom.header.parameter_offset >= arrayLength(&material_parameters)
        || index >= arrayLength(&material_parameters) - custom.header.parameter_offset {
        return 0u;
    }
    return material_parameters[custom.header.parameter_offset + index];
}

fn native_registered_surface(
    surface: PrismSurfaceParameters,
    sampled: SampledMaterial,
    frame: ShadingFrame,
    footprint_area: f32,
) -> RegisteredSurface {
    return RegisteredSurface(
        surface.base_color.xyz, surface.base_weight, surface.base_diffuse_roughness,
        surface.base_metalness, surface.specular_roughness, surface.specular_weight,
        surface.specular_color.xyz, surface.specular_ior, surface.transmission_weight,
        surface.index_of_refraction, surface.transmission_dispersion_scale, surface.thin_walled,
        surface.transmission_color.xyz, surface.transmission_scatter.xyz,
        surface.transmission_scatter_anisotropy, surface.transmission_dispersion_abbe_number,
        surface.coat_darkening, surface.subsurface_scatter_anisotropy, surface.ambient_occlusion,
        surface.emission_color.xyz * surface.emission_luminance, surface.coat_weight,
        surface.coat_roughness, surface.coat_ior, surface.coat_color.xyz,
        select(
            vec3<f32>(0.0),
            native_apply_tangent_normal(sampled.clearcoat_normal_tangent, frame, frame.normal),
            sampled.has_clearcoat_normal,
        ),
        surface.coat_roughness_anisotropy, frame.tangent,
        surface.fuzz_weight, surface.fuzz_roughness, surface.fuzz_color.xyz,
        surface.subsurface_weight, surface.subsurface_color.xyz, surface.subsurface_radius,
        surface.subsurface_radius_scale.xyz, surface.thickness, surface.anisotropy,
        surface.anisotropy_rotation, sampled.offline_normal_variance, surface.thin_film_weight,
        surface.thin_film_thickness * 1000.0, surface.thin_film_ior, surface.glint_weight,
        surface.glint_roughness, surface.glint_density, surface.glint_bin_half_width,
        -1.0, vec2<f32>(0.0), footprint_area,
    );
}

fn native_folded_surface(surface: PrismSurfaceParameters, sampled: SampledMaterial) -> PrismSurfaceParameters {
    return material_folded_parameters(surface,sampled);
}
fn native_registered_parameters(surface: PrismSurfaceParameters) -> RegisteredParameters {
    return RegisteredParameters(
        surface.base_color, surface.emission_color, surface.emission_luminance,
        surface.base_metalness, surface.specular_roughness, surface.specular_weight,
        surface.specular_color, surface.specular_ior, surface.thin_walled,
        surface.geometry_opacity, surface.ambient_occlusion, surface.normal_scale,
        surface.alpha_cutoff, surface.base_weight, surface.base_diffuse_roughness,
        surface.transmission_weight, surface.thickness, surface.coat_weight,
        surface.coat_roughness, surface.coat_roughness_anisotropy, surface.coat_ior,
        surface.coat_color, surface.anisotropy, surface.anisotropy_rotation,
        surface.fuzz_weight, surface.fuzz_roughness, surface.fuzz_color,
        surface.subsurface_weight, surface.subsurface_color, surface.subsurface_radius,
        surface.subsurface_radius_scale, surface.index_of_refraction,
        surface.transmission_dispersion_scale, surface.transmission_color,
        surface.transmission_scatter, surface.thin_film_weight, surface.thin_film_thickness,
        surface.thin_film_ior, surface.transmission_scatter_anisotropy,
        surface.transmission_dispersion_abbe_number, surface.coat_darkening,
        surface.subsurface_scatter_anisotropy, surface.npr_face_softness,
        surface.npr_stylized_ramp_softness, surface.npr_stylized_specular_scale,
        surface.npr_stylized_rim_scale, surface.glint_weight, surface.glint_roughness,
        surface.glint_density, surface.glint_bin_half_width, surface.measured_weight,
        surface.measured_phi_d, surface.measured_scale,
    );
}

fn native_registered_header(header: PrismMaterialHeader) -> RegisteredHeader {
    return RegisteredHeader(
        header.generation, header.revision, header.render_class, header.render_domain,
        header.feature_flags, header.closure_mask, header.parameter_offset, header.parameter_size,
        header.texture_offset, header.texture_count, header.sampler_offset, header.sampler_count,
        header.is_active, header.material_epoch_low, header.material_epoch_high, header.lobe_mask,
        header.extensions_used_low, header.extensions_used_high,
        header.extensions_required_low, header.extensions_required_high,
        header.dynamic_wetness, header.dynamic_snow, header.dynamic_damage, header.dynamic_dissolve,
        header.execution_plan_index, header.execution_program_index,
        header.execution_package_index, header.execution_permutation_low,
        header.execution_permutation_high,
        header.optical_parameter_offset, header.optical_parameter_size,
    );
}

fn prism_layer_parameter_length(custom: RegisteredCustomData) -> u32 {
    let h=custom.header;
    let length=min(arrayLength(&material_parameters),evaluator_config.parameter_word_count);
    if h.optical_parameter_offset>length || h.optical_parameter_size>length-h.optical_parameter_offset { return 0u; }
    if h.parameter_offset>h.optical_parameter_offset || h.parameter_size/4u>h.optical_parameter_offset-h.parameter_offset { return 0u; }
    return h.optical_parameter_size;
}
fn prism_layer_parameter_word(custom: RegisteredCustomData, index: u32) -> u32 {
    if index>=prism_layer_parameter_length(custom) { return 0u; }
    return material_parameters[custom.header.optical_parameter_offset+index];
}
fn prism_layer_decode_surface(words: array<u32, PRISM_SURFACE_MAX_WORDS>, mask: u32) -> PrismSurfaceParameters {
    return prism_unpack_surface(words, mask);
}
fn prism_layer_surface(parameters: PrismSurfaceParameters, frame: RegisteredFrame) -> RegisteredSurface {
    let f=ShadingFrame(frame.normal,frame.view,frame.tangent,frame.bitangent);
    return native_registered_surface(parameters,sampled_material_defaults(parameters),f,0.0);
}
fn prism_layer_registered_parameters(parameters: PrismSurfaceParameters) -> RegisteredParameters {
    return native_registered_parameters(parameters);
}
fn prism_layer_sample(parameters:PrismSurfaceParameters,frame:RegisteredFrame,geometry:RegisteredGeometry,custom:RegisteredCustomData,start:u32,count:u32) -> RegisteredLayerSample {
    var out:RegisteredLayerSample;
    let footprint=native_geometry_footprint(geometry);
    if !footprint.valid {return out;}
    let total=prism_layer_parameter_word(custom,9u);
    let length=min(arrayLength(&material_texture_rows),evaluator_config.texture_row_count);
    if count>32u || start>total || count>total-start || custom.header.texture_offset>length || total>length-custom.header.texture_offset {return out;}
    var sampled=sampled_material_defaults(parameters);
    for(var i=0u;i<count;i+=1u) {
        let row=material_texture_rows[custom.header.texture_offset+start+i];
        if !native_texture_row_binding_is_valid(row) || !native_texture_semantic_is_supported(row.semantic) {return out;}
        let texel=sample_texture_row(row,geometry.uv,footprint);
        if !texel.valid {return out;}
        sampled=fold_material_texel(row,texel.value,parameters.normal_scale,sampled);
    }
    let folded=material_folded_parameters(parameters,sampled);
    let coverage=prism_layer_terminal_coverage(folded.geometry_opacity,sampled.base_alpha);
    if !coverage.valid {return out;}
    let base=ShadingFrame(frame.normal,frame.view,frame.tangent,frame.bitangent);
    var n=frame.normal;
    if sampled.has_normal_map {n=native_apply_tangent_normal(sampled.normal_tangent,base,frame.normal);}
    let t=material_layer_tangent(n,frame.tangent);
    let f=RegisteredFrame(n,frame.view,t,native_normalize_or(cross(n,t),frame.bitangent));
    let sampled_frame=ShadingFrame(n,frame.view,t,f.bitangent);
    out.sample=native_registered_surface(folded,sampled,sampled_frame,footprint.area);
    if sampled.has_clearcoat_normal {out.sample.coat_normal=native_apply_tangent_normal(sampled.clearcoat_normal_tangent,base,base.normal);}
    out.frame=f;out.coverage=coverage.coverage;
    out.parameters=native_registered_parameters(folded);
    out.valid=sampled.texture_contract_valid && folded.specular_ior>0.0 && folded.index_of_refraction>0.0;
    return out;
}

fn native_registered_response(
    surface: PrismSurfaceParameters,
    sampled: SampledMaterial,
    frame_input: ShadingFrame,
    header: PrismMaterialHeader,
    geometry: RegisteredGeometry,
    observer: vec3<f32>,
    program_id: u32,
    permutation_low: u32,
    permutation_high: u32,
) -> NativeResponse {
    var out = invalid_native_response();
    let folded = native_folded_surface(surface, sampled);
    let frame = RegisteredFrame(
        frame_input.normal, frame_input.view, frame_input.tangent, frame_input.bitangent,
    );
    let lighting = native_incident_context(frame, geometry.position);
    let view = RegisteredView(
        observer, vec2<u32>(0u), vec2<u32>(0u), 0u,
        mat4x4<f32>(vec4<f32>(1.0, 0.0, 0.0, 0.0), vec4<f32>(0.0, 1.0, 0.0, 0.0), vec4<f32>(0.0, 0.0, 1.0, 0.0), vec4<f32>(0.0, 0.0, 0.0, 1.0)),
        mat4x4<f32>(vec4<f32>(1.0, 0.0, 0.0, 0.0), vec4<f32>(0.0, 1.0, 0.0, 0.0), vec4<f32>(0.0, 0.0, 1.0, 0.0), vec4<f32>(0.0, 0.0, 0.0, 1.0)),
    );
    let custom = RegisteredCustomData(native_registered_header(header), permutation_low, permutation_high);
    let response = prism_native_registered_evaluate(
        RegisteredSurfaceData(
            native_registered_surface(folded, sampled, frame_input, native_geometry_footprint(geometry).area), frame, geometry,
            native_registered_parameters(folded),
        ),
        lighting, view, custom, program_id, permutation_low, permutation_high,
    );
    let value = response.direct + response.indirect_diffuse + response.reflection
        + response.transmission + response.emission;
    out.direct = response.direct;
    out.indirect_diffuse = response.indirect_diffuse;
    out.reflection = response.reflection;
    out.transmission = response.transmission;
    out.emission = response.emission;
    out.alpha = response.alpha;
    out.valid = finite(value.x) && finite(value.y) && finite(value.z)
        && finite(response.alpha) && response.alpha >= 0.0 && response.alpha <= 1.0
        && all(value >= vec3<f32>(0.0));
    return out;
}

// Optical transport is a static response package, not a runtime row
// interpreter.  Keep the evaluator adapter identical to the registered
// response ABI so a single immutable execution snapshot serves both passes.
fn native_optical_response(
    surface: PrismSurfaceParameters,
    sampled: SampledMaterial,
    frame_input: ShadingFrame,
    header: PrismMaterialHeader,
    geometry: RegisteredGeometry,
    observer: vec3<f32>,
    optical_program_index: u32,
) -> RegisteredOpticalResponse {
    let folded = native_folded_surface(surface, sampled);
    let frame = RegisteredFrame(
        frame_input.normal, frame_input.view, frame_input.tangent, frame_input.bitangent,
    );
    let lighting = native_incident_context(frame, geometry.position);
    let view = RegisteredView(
        observer, vec2<u32>(0u), vec2<u32>(0u), 0u,
        mat4x4<f32>(
            vec4<f32>(1.0, 0.0, 0.0, 0.0), vec4<f32>(0.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 1.0, 0.0), vec4<f32>(0.0, 0.0, 0.0, 1.0),
        ),
        mat4x4<f32>(
            vec4<f32>(1.0, 0.0, 0.0, 0.0), vec4<f32>(0.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 1.0, 0.0), vec4<f32>(0.0, 0.0, 0.0, 1.0),
        ),
    );
    let custom = RegisteredCustomData(native_registered_header(header), 0u, 0u);
    return prism_native_optical_evaluate(
        RegisteredSurfaceData(
            native_registered_surface(folded, sampled, frame_input, native_geometry_footprint(geometry).area), frame, geometry,
            native_registered_parameters(folded),
        ),
        lighting, view, custom, optical_program_index,
    );
}

fn native_normalize_or(value: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let length_squared = dot(value, value);
    if finite(length_squared) && length_squared > 1.0e-12 {
        return value * inverseSqrt(length_squared);
    }
    return fallback;
}

fn finite3(value: vec3<f32>) -> bool {
    return finite(value.x) && finite(value.y) && finite(value.z);
}

fn native_texture_semantic_is_supported(semantic: u32) -> bool {
    return semantic == TEXTURE_SEMANTIC_BASE_COLOR
        || semantic == TEXTURE_SEMANTIC_EMISSIVE
        || semantic == TEXTURE_SEMANTIC_METALLIC_ROUGHNESS
        || semantic == TEXTURE_SEMANTIC_NORMAL
        || semantic == TEXTURE_SEMANTIC_OCCLUSION
        || semantic == TEXTURE_SEMANTIC_CLEAR_COAT
        || semantic == TEXTURE_SEMANTIC_CLEAR_COAT_ROUGHNESS
        || semantic == TEXTURE_SEMANTIC_CLEAR_COAT_NORMAL
        || semantic == TEXTURE_SEMANTIC_NORMAL_VARIANCE
        || (semantic >= TEXTURE_SEMANTIC_TRANSMISSION_WEIGHT
            && semantic <= TEXTURE_SEMANTIC_EMISSION_LUMINANCE);
}

fn native_tangent_frame(
    normal: vec3<f32>,
    tangent_input: vec4<f32>,
) -> ShadingFrame {
    let n = native_normalize_or(normal, vec3<f32>(0.0, 1.0, 0.0));
    let projected = tangent_input.xyz - n * dot(n, tangent_input.xyz);
    let t = native_normalize_or(projected, vec3<f32>(1.0, 0.0, 0.0));
    let handedness = select(1.0, -1.0, tangent_input.w < 0.0);
    let b = native_normalize_or(cross(n, t) * handedness, vec3<f32>(0.0, 0.0, 1.0));
    return ShadingFrame(n, vec3<f32>(0.0), t, b);
}

fn native_apply_tangent_normal(
    tangent_normal: vec3<f32>,
    frame: ShadingFrame,
    fallback: vec3<f32>,
) -> vec3<f32> {
    return native_normalize_or(
        frame.tangent * tangent_normal.x
            + frame.bitangent * tangent_normal.y
            + frame.normal * tangent_normal.z,
        fallback,
    );
}

fn native_surface_sample(
    parameters: PrismSurfaceParameters,
    sampled: SampledMaterial,
    frame: ShadingFrame,
    footprint: Footprint,
) -> SurfaceSample {
    var surface: SurfaceSample;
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
    surface.ambient_occlusion = sampled.occlusion;
    surface.emissive = sampled.emissive * sampled.emission_luminance;
    surface.clearcoat = sampled.clearcoat;
    surface.clearcoat_roughness = sampled.clearcoat_roughness;
    surface.coat_ior = sampled.coat_ior;
    surface.coat_color = sampled.coat_color;
    surface.coat_normal = select(
        vec3<f32>(0.0),
        native_apply_tangent_normal(sampled.clearcoat_normal_tangent, frame, frame.normal),
        sampled.has_clearcoat_normal,
    );
    surface.coat_roughness_anisotropy = sampled.coat_roughness_anisotropy;
    surface.coat_tangent = vec3<f32>(0.0);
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
    surface.normal_variance = sampled.offline_normal_variance;
    surface.iridescence = sampled.thin_film_weight;
    surface.iridescence_thickness_nm = sampled.thin_film_thickness * 1000.0;
    surface.iridescence_ior = sampled.thin_film_ior;
    surface.glint_weight = parameters.glint_weight;
    surface.glint_roughness = parameters.glint_roughness;
    surface.glint_density = parameters.glint_density;
    surface.glint_bin_half_width = parameters.glint_bin_half_width;
    surface.glint_state = -1.0;
    surface.glint_cell = vec2<f32>(0.0);
    // Area publication alone does not initialize the stochastic glint state.
    surface.glint_footprint_area = footprint.area;
    return surface;
}

fn native_lobe_mask_is_supported(response_kind: u32, lobe_mask: u32) -> bool {
    var supported = 0u;
    if response_kind == RESPONSE_PROGRAM_KIND_UNLIT {
        supported = PRISM_LOBE_EMISSION;
    } else if response_kind == RESPONSE_PROGRAM_KIND_NPR {
        supported = PRISM_LOBE_EMISSION | PRISM_LOBE_NPR_FACE;
    } else if response_kind == RESPONSE_PROGRAM_KIND_LIT {
        supported = PRISM_LOBE_EMISSION
            | PRISM_LOBE_CLEARCOAT
            | PRISM_LOBE_ANISOTROPY
            | PRISM_LOBE_SHEEN
            | PRISM_LOBE_SUBSURFACE
            | PRISM_LOBE_TRANSMISSION
            | PRISM_LOBE_THIN_FILM
            | PRISM_LOBE_GLINT;
    } else if response_kind == RESPONSE_PROGRAM_KIND_CUSTOM {
        supported = PRISM_LOBE_ALL;
    }
    return (lobe_mask & ~supported) == 0u;
}

fn native_response_channels(response_kind: u32) -> u32 {
    if response_kind == RESPONSE_PROGRAM_KIND_LIT {
        return RESPONSE_CHANNEL_RADIANCE;
    }
    if response_kind == RESPONSE_PROGRAM_KIND_NPR
        || response_kind == RESPONSE_PROGRAM_KIND_UNLIT {
        return RESPONSE_CHANNEL_DIRECT | RESPONSE_CHANNEL_EMISSION;
    }
    if response_kind == RESPONSE_PROGRAM_KIND_CUSTOM {
        return RESPONSE_CHANNEL_RADIANCE;
    }
    return 0u;
}

fn native_channels_are_supported(response_kind: u32, channels: u32) -> bool {
    return channels != 0u
        && (channels & ~RESPONSE_CHANNEL_RADIANCE) == 0u
        && (channels & ~native_response_channels(response_kind)) == 0u;
}

fn native_builtin_response(
    parameters: PrismSurfaceParameters,
    surface: SurfaceSample,
    alpha: f32,
    frame: ShadingFrame,
    world_position: vec3<f32>,
    response_kind: u32,
) -> NativeResponse {
    var out = invalid_native_response();
    if response_kind == RESPONSE_PROGRAM_KIND_UNLIT {
        out.direct = surface.base_color;
        out.emission = surface.emissive;
        out.alpha = alpha;
        out.valid = finite3(surface.base_color + surface.emissive)
            && out.alpha >= 0.0 && out.alpha <= 1.0;
        return out;
    }
    let lighting=native_incident_context(RegisteredFrame(frame.normal,frame.view,frame.tangent,frame.bitangent),world_position);
    if response_kind == RESPONSE_PROGRAM_KIND_NPR {
        let p=lighting.environment.stylized;
        var stylized = StylizedParams(p.bands,p.wrap,p.ramp_softness,p.shadow_threshold,p.shadow_softness,p.specular_intensity,
            p.specular_threshold,p.specular_softness,p.specular_color,p.rim_intensity,p.rim_color,p.rim_power);
        stylized.ramp_softness = stylized.ramp_softness
            * clamp(parameters.npr_stylized_ramp_softness, 0.0, 1.0);
        stylized.specular_intensity = stylized.specular_intensity
            * max(parameters.npr_stylized_specular_scale, 0.0);
        stylized.rim_intensity = stylized.rim_intensity
            * max(parameters.npr_stylized_rim_scale, 0.0);
        var direct_surface = surface;
        direct_surface.emissive = vec3<f32>(0.0);
        out.direct=vec3<f32>(0.0);
        for(var i=0u;i<native_registered_light_count(lighting);i++) {
            let incident=registered_light(lighting,i);if incident.valid==0.0 {continue;}
            out.direct+=stylized_direct(direct_surface,frame,DirectLightSample(incident.direction,incident.illuminance,incident.visibility),stylized);
        }
        // Area emitters reach the stylized branch as the same quadrature
        // samples the OpenPBR branch below consumes. Skipping them would make
        // the stylized response darker than the physical one on the exact same
        // publication, which is the energy hole this branch used to have.
        for(var i=0u;i<native_incident_area_count();i++) {
            let row=native_incident_area_base()+i*28u;
            let measure=native_incident_area_measure(row);
            if !finite(measure)||measure<=0.0 {continue;}
            let visibility=clamp(f32(execution_table[row+25u]),0.0,1.0);
            let energy=native_incident_vec3(row+16u);
            for(var s=0u;s<4u;s++) {
                let sample=native_incident_area_direct_sample(row,s,measure,energy,visibility,world_position);
                if all(sample.illuminance==vec3<f32>(0.0)) {continue;}
                out.direct+=stylized_direct(direct_surface,frame,sample,stylized);
            }
        }
        out.emission = surface.emissive;
        out.alpha = alpha;
        let response = out.direct + out.emission;
        out.valid = finite3(response) && all(response >= vec3<f32>(0.0))
            && finite(out.alpha) && out.alpha >= 0.0 && out.alpha <= 1.0;
        return out;
    }
    if response_kind != RESPONSE_PROGRAM_KIND_LIT {
        return out;
    }
    let pre=principled_pre(surface,frame);
    out.direct=vec3<f32>(0.0);out.transmission=vec3<f32>(0.0);
    for(var i=0u;i<native_registered_light_count(lighting);i++) {
        let incident=registered_light(lighting,i);if incident.valid==0.0 {continue;}
        let channels=principled_direct_channels_with(surface,frame,DirectLightSample(incident.direction,incident.illuminance,incident.visibility),pre);
        out.direct+=channels.direct;out.transmission+=channels.transmission;
    }
    // Area emitters are not registered lights, but each quadrature sample is
    // exactly one `DirectLightSample`: the composite lane multiplies the same
    // `measure*0.25*cos_source/d²` irradiance by the same OpenPBR response, so
    // the hit point must not fall back to plain Lambert here.
    for(var i=0u;i<native_incident_area_count();i++) {
        let row=native_incident_area_base()+i*28u;
        let measure=native_incident_area_measure(row);
        if !finite(measure)||measure<=0.0 {continue;}
        let visibility=clamp(f32(execution_table[row+25u]),0.0,1.0);
        let energy=native_incident_vec3(row+16u);
        for(var s=0u;s<4u;s++) {
            let sample=native_incident_area_direct_sample(row,s,measure,energy,visibility,world_position);
            if all(sample.illuminance==vec3<f32>(0.0)) {continue;}
            let channels=principled_direct_channels_with(
                surface,frame,sample,pre);
            out.direct+=channels.direct;out.transmission+=channels.transmission;
        }
    }
    out.emission = surface.emissive;
    out.alpha = alpha;
    let response = out.direct + out.transmission + out.emission;
    out.valid = finite3(response) && all(response >= vec3<f32>(0.0))
        && finite(out.alpha) && out.alpha >= 0.0 && out.alpha <= 1.0;
    return out;
}

fn native_dynamic_mask_value(header: PrismMaterialHeader, index: u32) -> TextureSample {
    var out: TextureSample;
    out.value = vec4<f32>(0.0);
    out.valid = false;
    if (index <= 3u) {
        let raw = select(
            select(select(header.dynamic_wetness, header.dynamic_snow, index == 1u), header.dynamic_damage, index == 2u),
            header.dynamic_dissolve, index == 3u,
        );
        let value = bitcast<f32>(raw);
        out.valid = finite(value) && value >= 0.0 && value <= 1.0;
        out.value = vec4<f32>(clamp(value, 0.0, 1.0));
    }
    return out;
}

fn native_texture_mask_value(
    header: PrismMaterialHeader,
    index: u32,
    uv: vec2<f32>,
    footprint: Footprint,
) -> TextureSample {
    var out: TextureSample;
    out.valid = false;
    out.value = vec4<f32>(0.0);
    if (index >= header.texture_count
        || header.texture_offset > arrayLength(&material_texture_rows)
        || index >= arrayLength(&material_texture_rows) - header.texture_offset) {
        return out;
    }
    let row = material_texture_rows[header.texture_offset + index];
    if (!material_texture_record_is_valid(row)) {
        return out;
    }
    let sampled = sample_texture_row(row, uv, footprint);
    out.valid = sampled.valid && finite(sampled.value.x)
        && sampled.value.x >= 0.0 && sampled.value.x <= 1.0;
    out.value = vec4<f32>(clamp(sampled.value.x, 0.0, 1.0));
    return out;
}

fn native_region_mask_value(
    header: PrismMaterialHeader,
    uv: vec2<f32>,
    footprint: Footprint,
) -> TextureSample {
    var out: TextureSample;
    out.valid = false;
    out.value = vec4<f32>(0.0);
    for (var index = 0u; index < header.texture_count; index += 1u) {
        if (header.texture_offset > arrayLength(&material_texture_rows)
            || index >= arrayLength(&material_texture_rows) - header.texture_offset) {
            return out;
        }
        let row = material_texture_rows[header.texture_offset + index];
        if (row.semantic != TEXTURE_SEMANTIC_ILLUMINATION_MASK) {
            continue;
        }
        if (!material_texture_record_is_valid(row)) {
            return out;
        }
        let sampled = sample_texture_row(row, uv, footprint);
        out.valid = sampled.valid && finite(sampled.value.x)
            && sampled.value.x >= 0.0 && sampled.value.x <= 1.0;
        out.value = vec4<f32>(clamp(sampled.value.x, 0.0, 1.0));
        return out;
    }
    return out;
}

fn native_mask_value(
    header: PrismMaterialHeader,
    kind: u32,
    index: u32,
    uv: vec2<f32>,
    footprint: Footprint,
) -> TextureSample {
    if (kind == MASK_KIND_DYNAMIC_CHANNEL) {
        return native_dynamic_mask_value(header, index);
    }
    if (kind == MASK_KIND_TEXTURE) {
        return native_texture_mask_value(header, index, uv, footprint);
    }
    if (kind == MASK_KIND_REGION) {
        return native_region_mask_value(header, uv, footprint);
    }
    var out: TextureSample;
    out.valid = false;
    out.value = vec4<f32>(0.0);
    return out;
}

fn native_execution_program_is_valid(
    program: ExecutionProgramRow,
    package_index: u32,
    permutation_low: u32,
    permutation_high: u32,
) -> bool {
    if program.response_kind > RESPONSE_PROGRAM_KIND_CUSTOM
        || (program.response_kind == RESPONSE_PROGRAM_KIND_LIT
            && program.program_id != BUILTIN_LIT_PROGRAM_ID)
        || (program.response_kind == RESPONSE_PROGRAM_KIND_UNLIT
            && program.program_id != BUILTIN_UNLIT_PROGRAM_ID)
        || program.package_index != package_index
        || permutation_high > program.permutation_count_high
        || (permutation_high == program.permutation_count_high
            && permutation_low >= program.permutation_count_low) {
        return false;
    }
    return true;
}

fn native_execution_arm_is_valid(
    program: ExecutionProgramRow,
    permutation_low: u32,
    permutation_high: u32,
) -> bool {
    if program.package_index == INVALID {
        return false;
    }
    return native_execution_program_is_valid(
        program, program.package_index, permutation_low, permutation_high,
    );
}

fn native_arm_response(
    parameters: PrismSurfaceParameters,
    sampled: SampledMaterial,
    sampled_surface: SurfaceSample,
    header: PrismMaterialHeader,
    program: ExecutionProgramRow,
    frame: ShadingFrame,
    geometry: RegisteredGeometry,
    observer: vec3<f32>,
    alpha: f32,
    permutation_low: u32,
    permutation_high: u32,
) -> NativeResponse {
    if program.response_kind == RESPONSE_PROGRAM_KIND_CUSTOM {
        return native_registered_response(
            parameters, sampled, frame, header, geometry, observer, program.program_id,
            permutation_low, permutation_high,
        );
    }
    if program.response_kind == RESPONSE_PROGRAM_KIND_LIT && program.program_id != BUILTIN_LIT_PROGRAM_ID {
        return invalid_native_response();
    }
    if program.response_kind == RESPONSE_PROGRAM_KIND_NPR && program.program_id != BUILTIN_NPR_PROGRAM_ID {
        return invalid_native_response();
    }
    if program.response_kind == RESPONSE_PROGRAM_KIND_UNLIT && program.program_id != BUILTIN_UNLIT_PROGRAM_ID {
        return invalid_native_response();
    }
    return native_builtin_response(
        parameters, sampled_surface, alpha, frame, geometry.position, program.response_kind,
    );
}

// Shared admission for full response evaluation and fused traversal. All fields
// are invocation-local; valid is published only after the entire hit is checked.
// Lighting mode and incident records belong exclusively to the response entry;
// visibility must remain callable with only the published plans/programs.
struct NativeHitContext {
    valid: bool,
    header: PrismMaterialHeader,
    plan: ExecutionPlanRow,
    program: ExecutionProgramRow,
    left_program: ExecutionProgramRow,
    surface: PrismSurfaceParameters,
    sampled: SampledMaterial,
    footprint: Footprint,
    geometry: RegisteredGeometry,
    observer: vec3<f32>,
    sampled_frame: ShadingFrame,
    geometry_coverage: PrismMaterialCoverage,
    mask: TextureSample,
}

fn native_prepare_hit_context(hit: array<u32, 44>) -> NativeHitContext {
    var context: NativeHitContext;
    let triangle_index = hit[5u];
    if (hit[0u] != 1u || triangle_index == INVALID) {
        return context;
    }
    let footprint = native_hit_footprint(hit);
    if !footprint.valid {
        return context;
    }

    if (evaluator_config.abi_version != MATERIAL_EVALUATOR_ABI_VERSION
        || evaluator_config.execution_table_version == 0u
        || evaluator_config.material_header_count == 0u
        || evaluator_config.parameter_word_count == 0u
        || evaluator_config.execution_plan_count == 0u
        || evaluator_config.execution_program_count == 0u
        || evaluator_config.material_header_count > arrayLength(&material_headers)
        || evaluator_config.parameter_word_count > arrayLength(&material_parameters)
        || evaluator_config.texture_row_count > arrayLength(&material_texture_rows)
        || (evaluator_config.vt_page_table_word_count != 0u)
            != (evaluator_config.vt_generation_low != 0u
                || evaluator_config.vt_generation_high != 0u)
        || (evaluator_config.vt_page_table_word_count != 0u
            && (evaluator_config.vt_page_table_word_count < 4u
                || (evaluator_config.vt_page_table_word_count & 3u) != 0u))
        || any(evaluator_config.padding != vec2<u32>(0u))) {
        return context;
    }
    if !native_texture_binding_contract_is_valid() {
        return context;
    }
    if !native_execution_table_is_valid() {
        return context;
    }

    let instance_id = hit[6u];
    let geometry_id = hit[7u];
    let material_index = hit[8u];
    let material_generation = hit[9u];
    let material_revision = hit[10u];
    let material_epoch_low = hit[11u];
    let material_epoch_high = hit[12u];
    let plan_index = hit[13u];
    let program_index = hit[14u];
    let package_index = hit[15u];
    let permutation_low = hit[16u];
    let permutation_high = hit[17u];
    if (instance_id == INVALID || geometry_id == INVALID || material_index == INVALID
        || material_generation == INVALID
        || material_revision == INVALID
        || (material_epoch_low == INVALID && material_epoch_high == INVALID)
        || plan_index == INVALID
        || program_index == INVALID
        || package_index == INVALID
        || permutation_low == INVALID
        || permutation_high == INVALID
        || material_index >= evaluator_config.material_header_count
        || material_index >= arrayLength(&material_headers)
        || plan_index >= evaluator_config.execution_plan_count
        || program_index >= evaluator_config.execution_program_count
        || plan_index >= evaluator_config.execution_plan_count) {
        return context;
    }

    let header = material_headers[material_index];
    if (header.is_active == 0u
        || header.generation != material_generation
        || header.revision != material_revision
        || header.material_epoch_low != material_epoch_low
        || header.material_epoch_high != material_epoch_high
        || material_epoch_low != evaluator_config.material_epoch_low
        || material_epoch_high != evaluator_config.material_epoch_high
        || header.execution_plan_index != plan_index
        || header.execution_program_index != program_index
        || header.execution_package_index != package_index
        || header.execution_permutation_low != permutation_low
        || header.execution_permutation_high != permutation_high
        || (header.lobe_mask & ~PRISM_LOBE_ALL) != 0u
        || header.parameter_size == 0u
        || (header.parameter_size & 3u) != 0u
        || header.texture_offset > evaluator_config.texture_row_count
        || header.texture_count > evaluator_config.texture_row_count - header.texture_offset
        || header.texture_offset + header.texture_count > arrayLength(&material_texture_rows)
        || header.sampler_offset != header.texture_offset
        || header.sampler_count != header.texture_count
        || header.sampler_offset > evaluator_config.texture_row_count
        || header.sampler_count > evaluator_config.texture_row_count - header.sampler_offset
        || header.sampler_offset + header.sampler_count > arrayLength(&material_texture_rows)) {
        return context;
    }

    let plan = execution_plan_at(plan_index);
    if plan.optical_program_index != INVALID && header.optical_parameter_size != 0u {
        // Optical offsets/sizes are words. Validate the published logical
        // span as well as the physical buffer, including a zero-coverage root.
        // Static optical packages legitimately have no runtime parameter span.
        let length = evaluator_config.parameter_word_count;
        if header.optical_parameter_offset > length
            || header.optical_parameter_size > length - header.optical_parameter_offset
            || header.parameter_offset > header.optical_parameter_offset
            || header.parameter_size / 4u > header.optical_parameter_offset - header.parameter_offset {
            return context;
        }
    }
    // Optical graphs are selected by the immutable static response link below;
    // the evaluator never reads optical instruction rows.
    if (plan.execution_family > EXECUTION_FAMILY_COMPOSITION
        || plan.left_program >= evaluator_config.execution_program_count
        || (plan.right_program != INVALID && (plan.right_program >= evaluator_config.execution_program_count)
        )
        || (plan.right_program == INVALID && (plan.execution_family == EXECUTION_FAMILY_COMPOSITION
            || plan.blended_channels != 0u || plan.mask_kind != 0u
            || plan.mask_index != 0u || plan.blend_domain != 0u))
        ) {
        return context;
    }
    if !native_mask_contract_is_valid(plan)
        || !native_blend_domain_is_valid(plan) {
        return context;
    }
    if plan.left_program != program_index && plan.right_program != program_index {
        return context;
    }

    let program = execution_program_at(program_index);
    if !native_execution_program_is_valid(program, package_index, permutation_low, permutation_high)
        || !native_lobe_mask_is_supported(program.response_kind, header.lobe_mask) {
        return context;
    }
    let left_program = execution_program_at(plan.left_program);
    if !native_execution_arm_is_valid(left_program, permutation_low, permutation_high)
        || !native_lobe_mask_is_supported(left_program.response_kind, header.lobe_mask) {
        return context;
    }
    if plan.right_program == INVALID {
        if plan.execution_family == EXECUTION_FAMILY_COMPOSITION
            || plan.blended_channels != 0u
            || plan.mask_kind != 0u
            || plan.mask_index != 0u
            || plan.blend_domain != 0u
            || (left_program.response_kind == RESPONSE_PROGRAM_KIND_LIT
                && plan.execution_family != EXECUTION_FAMILY_FUSED_BUILTIN)
            || ((left_program.response_kind == RESPONSE_PROGRAM_KIND_NPR
                || left_program.response_kind == RESPONSE_PROGRAM_KIND_UNLIT
                || left_program.response_kind == RESPONSE_PROGRAM_KIND_CUSTOM)
                && plan.execution_family != EXECUTION_FAMILY_SPLIT_RESPONSE) {
            return context;
        }
    } else {
        let right_program = execution_program_at(plan.right_program);
        if !native_execution_arm_is_valid(right_program, permutation_low, permutation_high)
            || !native_lobe_mask_is_supported(right_program.response_kind, header.lobe_mask)
            || plan.blended_channels == 0u
            || (plan.blended_channels & ~RESPONSE_CHANNEL_RADIANCE) != 0u
            || !native_channels_are_supported(left_program.response_kind, plan.blended_channels)
            || !native_channels_are_supported(right_program.response_kind, plan.blended_channels)
            || plan.blend_domain > BLEND_DOMAIN_CUSTOM_CHANNELS
            || plan.execution_family == EXECUTION_FAMILY_SPLIT_RESPONSE {
            return context;
        }
        let builtin_pair = left_program.response_kind != RESPONSE_PROGRAM_KIND_CUSTOM
            && right_program.response_kind != RESPONSE_PROGRAM_KIND_CUSTOM;
        let both_lit = left_program.response_kind == RESPONSE_PROGRAM_KIND_LIT
            && right_program.response_kind == RESPONSE_PROGRAM_KIND_LIT;
        if (plan.execution_family == EXECUTION_FAMILY_FUSED_BUILTIN
            && (!builtin_pair || !both_lit))
            || (plan.execution_family == EXECUTION_FAMILY_COMPOSITION
                && (builtin_pair && both_lit))
            || (plan.execution_family != EXECUTION_FAMILY_FUSED_BUILTIN
                && plan.execution_family != EXECUTION_FAMILY_COMPOSITION) {
            return context;
        }
    }

    let parameter_words = header.parameter_size / 4u;
    if (parameter_words != prism_packed_word_count(header.lobe_mask)
        || parameter_words > PRISM_SURFACE_MAX_WORDS
        || header.parameter_offset > evaluator_config.parameter_word_count
        || parameter_words > evaluator_config.parameter_word_count - header.parameter_offset
        || evaluator_config.parameter_word_count > arrayLength(&material_parameters)) {
        return context;
    }
    var packed_words: array<u32, PRISM_SURFACE_MAX_WORDS>;
    for (var word = 0u; word < parameter_words; word += 1u) {
        packed_words[word] = material_parameters[header.parameter_offset + word];
    }
    let surface = prism_unpack_surface(packed_words, header.lobe_mask);
    let uv = vec2<f32>(
        bitcast<f32>(hit[18u]),
        bitcast<f32>(hit[19u]),
    );
    if !finite(uv.x) || !finite(uv.y) {
        return context;
    }
    var sampled = sampled_material_defaults(surface);
    for (var row_index = 0u; row_index < header.texture_count; row_index += 1u) {
        let row = material_texture_rows[header.texture_offset + row_index];
        // A response mask row is consumed by the composition branch below,
        // not folded into the OpenPBR surface parameters.
        let is_mask_row = (plan.mask_kind == MASK_KIND_TEXTURE
            && plan.mask_index == row_index)
            || (plan.mask_kind == MASK_KIND_REGION
                && row.semantic == TEXTURE_SEMANTIC_ILLUMINATION_MASK);
        if !native_texture_row_binding_is_valid(row) { return context; }
        if (is_mask_row) {
            continue;
        }
        if !native_texture_semantic_is_supported(row.semantic) {
            // A semantic that this evaluator cannot fold is a missing material
            // input, never an identity/white texture.
            return context;
        }
        let texel_sample = sample_texture_row(row, uv, footprint);
        if !texel_sample.valid {
            // Direct authored images and stale texture generations are not
            // silently replaced by a fallback in this portable evaluator.
            return context;
        }
        sampled = fold_material_texel(row, texel_sample.value, surface.normal_scale, sampled);
    }
    let geometry_coverage = prism_material_coverage(header.render_class, sampled.base_alpha,
        surface.geometry_opacity, 1.0, surface.alpha_cutoff,
        bitcast<f32>(header.dynamic_dissolve), uv);
    if !geometry_coverage.valid {
        return context;
    }
    let vertex_normal = vec3<f32>(
        bitcast<f32>(hit[20u]),
        bitcast<f32>(hit[21u]),
        bitcast<f32>(hit[22u]),
    );
    let tangent_input = vec4<f32>(
        bitcast<f32>(hit[23u]),
        bitcast<f32>(hit[24u]),
        bitcast<f32>(hit[25u]),
        bitcast<f32>(hit[26u]),
    );
    let view_direction = -vec3<f32>(
        bitcast<f32>(hit[27u]),
        bitcast<f32>(hit[28u]),
        bitcast<f32>(hit[29u]),
    );
    let position = vec3<f32>(
        bitcast<f32>(hit[30u]),
        bitcast<f32>(hit[31u]),
        bitcast<f32>(hit[32u]),
    );
    let geometry_normal = vec3<f32>(
        bitcast<f32>(hit[33u]),
        bitcast<f32>(hit[34u]),
        bitcast<f32>(hit[35u]),
    );
    let distance = bitcast<f32>(hit[2u]);
    let observer = position + view_direction * distance;
    let geometry_length = dot(geometry_normal, geometry_normal);
    let vertex_length = dot(vertex_normal, vertex_normal);
    let view_length = dot(view_direction, view_direction);
    if !finite3(position) || !finite3(observer) || !finite(distance) || distance < 0.0
        || !finite3(geometry_normal) || !finite(geometry_length)
        || abs(geometry_length - 1.0) > 1.0e-3
        || !finite(vertex_length) || abs(vertex_length - 1.0) > 1.0e-3
        || !finite(view_length) || view_length <= 1.0e-20
        || !finite3(vertex_normal) || !finite3(tangent_input.xyz)
        || !finite(tangent_input.w) || abs(abs(tangent_input.w) - 1.0) > 1.0e-3
        || !finite3(view_direction) {
        return context;
    }
    // The interpolated/normal-mapped shading frame must not redefine the
    // geometric boundary consumed by layered transport or custom programs.
    let geometry_frame = native_tangent_frame(geometry_normal, tangent_input);
    let vertex_frame = native_tangent_frame(vertex_normal, tangent_input);
    let geometry = RegisteredGeometry(
        position, geometry_normal, geometry_frame.tangent, geometry_frame.bitangent,
        uv, 0u, footprint.scalar, footprint.known, footprint.gradients, footprint.known,
    );
    let sampled_normal = select(
        vertex_frame.normal,
        native_apply_tangent_normal(sampled.normal_tangent, vertex_frame, vertex_frame.normal),
        sampled.has_normal_map,
    );
    let sampled_frame = ShadingFrame(
        sampled_normal,
        native_normalize_or(view_direction, sampled_normal),
        vertex_frame.tangent,
        vertex_frame.bitangent,
    );
    // A composition mask is part of material admission even when its root
    // coverage is zero. Validate and sample it once for both consumers.
    if plan.right_program != INVALID {
        context.mask = native_mask_value(header, plan.mask_kind, plan.mask_index, uv, footprint);
        if !context.mask.valid { return context; }
    }
    context.header = header;
    context.plan = plan;
    context.program = program;
    context.left_program = left_program;
    context.surface = surface;
    context.sampled = sampled;
    context.footprint = footprint;
    context.geometry = geometry;
    context.observer = observer;
    context.sampled_frame = sampled_frame;
    context.geometry_coverage = geometry_coverage;
    context.valid = true;
    return context;
}

// Returns valid zero for a genuine hole, invalid for malformed/stale inputs.
// The optical dispatcher has no lighting argument and never evaluates response.
// Do not short-circuit zero geometric coverage: its optical snapshot, layer
// parameters, rows and footprint still require full coverage-program admission.
fn native_query_hit_coverage(hit: array<u32, 44>) -> RegisteredOpticalCoverage {
    let context = native_prepare_hit_context(hit);
    if !context.valid { return RegisteredOpticalCoverage(0.0, false); }
    let header = context.header;
    let surface = context.surface;
    var optical_coverage = 1.0;
    if context.plan.optical_program_index != INVALID {
        let folded = native_folded_surface(surface, context.sampled);
        let frame = context.sampled_frame;
        let registered_frame = RegisteredFrame(frame.normal, frame.view, frame.tangent, frame.bitangent);
        let optical = prism_native_optical_coverage(
            RegisteredSurfaceData(
                native_registered_surface(folded, context.sampled, frame, context.footprint.area),
                registered_frame, context.geometry, native_registered_parameters(folded),
            ),
            RegisteredCustomData(native_registered_header(header), 0u, 0u),
            context.plan.optical_program_index,
        );
        if !optical.valid || !finite(optical.coverage)
            || optical.coverage < 0.0 || optical.coverage > 1.0 {
            return RegisteredOpticalCoverage(0.0, false);
        }
        optical_coverage = optical.coverage;
    }
    let coverage = prism_material_coverage(
        header.render_class, context.sampled.base_alpha, surface.geometry_opacity,
        optical_coverage, surface.alpha_cutoff, bitcast<f32>(header.dynamic_dissolve),
        context.geometry.uv,
    );
    return RegisteredOpticalCoverage(coverage.coverage, coverage.valid);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let ray_index = global_id.x;
    if (ray_index >= arrayLength(&evaluations)) { return; }
    var result = invalid_evaluation();
    if ray_index >= arrayLength(&trace_hits) / HIT_WORDS {
        evaluations[ray_index] = result;
        return;
    }
    let hit_base = ray_index * HIT_WORDS;
    // Preserve the full evaluator's cheap miss/invalid path before copying
    // the hit packet. Fused traversal supplies its packet directly to context.
    if trace_hits[hit_base] != 1u || trace_hits[hit_base + 5u] == INVALID {
        evaluations[ray_index] = result;
        return;
    }
    var hit: array<u32, 44>;
    for (var word = 0u; word < HIT_WORDS; word += 1u) {
        hit[word] = trace_hits[hit_base + word];
    }
    let context = native_prepare_hit_context(hit);
    if !context.valid || context.geometry_coverage.coverage == 0.0
        || !native_incident_lighting_is_valid() {
        evaluations[ray_index] = result;
        return;
    }
    let header = context.header;
    let plan = context.plan;
    let program = context.program;
    let left_program = context.left_program;
    let surface = context.surface;
    let sampled = context.sampled;
    let footprint = context.footprint;
    let geometry = context.geometry;
    let observer = context.observer;
    let sampled_frame = context.sampled_frame;
    var geometry_coverage = context.geometry_coverage;
    let uv = geometry.uv;
    let instance_id = hit[6u];
    let geometry_id = hit[7u];
    let material_index = hit[8u];
    let material_generation = hit[9u];
    let material_revision = hit[10u];
    let material_epoch_low = hit[11u];
    let material_epoch_high = hit[12u];
    let plan_index = hit[13u];
    let program_index = hit[14u];
    let package_index = hit[15u];
    let permutation_low = hit[16u];
    let permutation_high = hit[17u];
    let sampled_surface = native_surface_sample(surface, sampled, sampled_frame, footprint);
    let alpha = clamp(sampled.base_alpha * surface.geometry_opacity, 0.0, 1.0);
    var optical: RegisteredOpticalResponse;
    if plan.optical_program_index != INVALID {
        optical = native_optical_response(
            surface, sampled, sampled_frame, header, geometry, observer, plan.optical_program_index,
        );
        if (!optical.valid
            || !finite3(optical.reflectance)
            || !finite3(optical.transmittance)
            || !finite(optical.coverage)
            || any(optical.reflectance < vec3<f32>(0.0))
            || any(optical.transmittance < vec3<f32>(0.0))
            || any(optical.reflectance + optical.transmittance > vec3<f32>(1.00001))
            || optical.coverage <= 0.0 || optical.coverage > 1.0
            || (optical.directional && plan.right_program != INVALID)) {
            evaluations[ray_index] = result;
            return;
        }
    }
    var response = invalid_native_response();
    if optical.directional {
        let r = optical.response;
        response = NativeResponse(r.direct, r.indirect_diffuse, r.reflection,
            r.transmission, r.emission, r.alpha * alpha, true);
    } else {
        let left = native_arm_response(
            surface, sampled, sampled_surface, header, left_program, sampled_frame, geometry, observer, alpha,
            permutation_low, permutation_high,
        );
        if !left.valid {
            evaluations[ray_index] = result;
            return;
        }
        response = left;
        if plan.right_program != INVALID {
            let right_program = execution_program_at(plan.right_program);
            let right = native_arm_response(
                surface, sampled, sampled_surface, header, right_program, sampled_frame, geometry, observer, alpha,
                permutation_low, permutation_high,
            );
            let mask = context.mask;
            if !right.valid || !mask.valid {
                evaluations[ray_index] = result;
                return;
            }
            let blend_mask = mask.value.x;
            if (plan.blended_channels & 1u) != 0u {
                response.direct = mix(left.direct, right.direct, blend_mask);
            }
            if (plan.blended_channels & 2u) != 0u {
                response.indirect_diffuse = mix(left.indirect_diffuse, right.indirect_diffuse, blend_mask);
            }
            if (plan.blended_channels & 4u) != 0u {
                response.reflection = mix(left.reflection, right.reflection, blend_mask);
            }
            if (plan.blended_channels & 8u) != 0u {
                response.transmission = mix(left.transmission, right.transmission, blend_mask);
            }
            if (plan.blended_channels & 16u) != 0u {
                response.emission = mix(left.emission, right.emission, blend_mask);
            }
            // Alpha is a shared coverage contract, not a response channel.
            response.alpha = left.alpha;
        }
        if plan.optical_program_index != INVALID {
            response.direct *= optical.reflectance;
            response.indirect_diffuse *= optical.reflectance;
            response.reflection *= optical.reflectance;
            response.transmission *= optical.transmittance;
            // Emission is an independent source term and is not passively
            // attenuated by optical transport. Coverage affects evaluator
            // validity because this record has no separate alpha output.
            response.alpha *= optical.coverage;
        }
    }
    let response_rgb = response.direct + response.indirect_diffuse + response.reflection
        + response.transmission + response.emission;
    if plan.optical_program_index != INVALID {
        geometry_coverage = prism_material_coverage(header.render_class, sampled.base_alpha,
            surface.geometry_opacity, optical.coverage, surface.alpha_cutoff,
            bitcast<f32>(header.dynamic_dissolve), uv);
    }
    if !finite3(response_rgb) || any(response_rgb < vec3<f32>(0.0))
        || !finite(response.alpha) || response.alpha < 0.0 || response.alpha > 1.0
        || !geometry_coverage.valid || geometry_coverage.coverage == 0.0 {
        evaluations[ray_index] = result;
        return;
    }

    result.response_rgb = response_rgb;
    result.valid = 1u;
    result.instance_id = instance_id;
    result.geometry_id = geometry_id;
    result.material_index = material_index;
    result.material_generation = material_generation;
    result.material_revision = material_revision;
    result.material_epoch_low = material_epoch_low;
    result.material_epoch_high = material_epoch_high;
    result.execution_plan_index = plan_index;
    result.execution_program_index = program_index;
    result.execution_package_index = package_index;
    result.execution_permutation_low = permutation_low;
    result.execution_permutation_high = permutation_high;
    result.response_kind = program.response_kind;
    result.execution_family = plan.execution_family;
    result.blended_channels = plan.blended_channels;
    result.response_program_id = program.program_id;
    evaluations[ray_index] = result;
}
