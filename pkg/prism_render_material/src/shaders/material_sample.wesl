//! Bindless material texture sampling for the compute shading resolve.
//!
//! This is the GPU twin of the CPU golden `prism_render_shading::texture_sample`.
//! `shading_resolve.wesl` reconstructs the surface and its interpolated UV, then
//! folds every texture bound by the material's `PrismMaterialHeader` into a
//! `SampledMaterial` before running the analytic BSDF.  The textures live in a
//! bindless `binding_array` indexed by the slot the CPU `BindlessTextureHeap`
//! assigned (`PrismMaterialTexture.index`); the samplers live in a parallel
//! `binding_array<sampler>` indexed by `PrismMaterialTexture.sampler_index`.
//!
//! Reserved slots 0/1/2 are the heap's default white / flat-normal / black
//! fallbacks, so a semantic with no authored texture still resolves to an
//! identity modulation without any per-pixel branch.
//!
//! Color-space conventions match glTF 2.0 / `StandardMaterial`: base-color and
//! emissive are sRGB (decoded to linear here); metallic-roughness is linear with
//! roughness in G, metallic in B; occlusion is linear in R; normal maps are
//! linear, `[0, 1]`-remapped tangent-space normals.
//!
//! Scalar entry points use an explicit LOD. Gradient entry points walk a shared
//! directional footprint, sampling each tap through the same VT/direct route.

@publish import prism_render_material::shaders::material::{
    PrismMaterialHeader,
    PrismMaterialTexture,
    PrismSurfaceParameters,
};
import prism_render_material::shaders::material_virtual_texture::{
    MaterialVirtualTextureConfig,
    material_sampler_border,
    material_sampler_index,
    material_sampler_is_valid,
    material_sampler_uv,
    material_texel_from_linear,
    material_texel_is_srgb,
    material_texel_to_linear,
    material_vt_sample_texture_linear,
    srgb_to_linear,
};
import prism_render_material::shaders::material_texture_footprint::{
    PrismTextureFootprint,
    prism_texture_footprint,
    prism_texture_footprint_uv,
};

@if(MATERIAL_BINDLESS) enable wgpu_binding_array;

// Texture semantics, mirroring `TextureSemantic` (`#[repr(u32)]`) in
// `prism_render_material::bevy_bridge` and `SEMANTIC_*` on the CPU golden.
const SEMANTIC_BASE_COLOR: u32 = 0u;
const SEMANTIC_EMISSIVE: u32 = 1u;
const SEMANTIC_METALLIC_ROUGHNESS: u32 = 2u;
const SEMANTIC_NORMAL: u32 = 3u;
// Explicit linear RGB normal + alpha projected variance σ². Ordinary NORMAL
// alpha is ignored. Mirrors specular_aa::normal_variance on the CPU; not a heap
// slot or a new texture-row member. The producer bakes for the actual normal
// scale; runtime must use that scale and must not also roughness-bake the input.
const SEMANTIC_NORMAL_VARIANCE: u32 = 11u;
const SEMANTIC_OCCLUSION: u32 = 4u;
const SEMANTIC_CLEAR_COAT: u32 = 5u;
const SEMANTIC_CLEAR_COAT_ROUGHNESS: u32 = 6u;
const SEMANTIC_CLEAR_COAT_NORMAL: u32 = 7u;
const SEMANTIC_FACE_SDF: u32 = 8u;
const SEMANTIC_MEASURED_BRDF: u32 = 9u;
const SEMANTIC_ILLUMINATION_MASK: u32 = 10u;
const SEMANTIC_TRANSMISSION_WEIGHT: u32 = 12u;
const SEMANTIC_TRANSMISSION_COLOR: u32 = 13u;
const SEMANTIC_TRANSMISSION_SCATTER: u32 = 14u;
const SEMANTIC_TRANSMISSION_SCATTER_ANISOTROPY: u32 = 15u;
const SEMANTIC_TRANSMISSION_DISPERSION_SCALE: u32 = 16u;
const SEMANTIC_TRANSMISSION_DISPERSION_ABBE_NUMBER: u32 = 17u;
const SEMANTIC_FUZZ_WEIGHT: u32 = 18u;
const SEMANTIC_FUZZ_ROUGHNESS: u32 = 19u;
const SEMANTIC_FUZZ_COLOR: u32 = 20u;
const SEMANTIC_SUBSURFACE_WEIGHT: u32 = 21u;
const SEMANTIC_SUBSURFACE_COLOR: u32 = 22u;
const SEMANTIC_SUBSURFACE_RADIUS: u32 = 23u;
const SEMANTIC_SUBSURFACE_RADIUS_SCALE: u32 = 24u;
const SEMANTIC_SUBSURFACE_SCATTER_ANISOTROPY: u32 = 25u;
const SEMANTIC_THIN_FILM_WEIGHT: u32 = 26u;
const SEMANTIC_THIN_FILM_THICKNESS: u32 = 27u;
const SEMANTIC_THIN_FILM_IOR: u32 = 28u;
const SEMANTIC_THICKNESS: u32 = 29u;
const SEMANTIC_BASE_WEIGHT: u32 = 30u;
const SEMANTIC_BASE_DIFFUSE_ROUGHNESS: u32 = 31u;
const SEMANTIC_SPECULAR_WEIGHT: u32 = 32u;
const SEMANTIC_SPECULAR_COLOR: u32 = 33u;
const SEMANTIC_SPECULAR_IOR: u32 = 34u;
const SEMANTIC_ANISOTROPY: u32 = 35u;
const SEMANTIC_ANISOTROPY_ROTATION: u32 = 36u;
const SEMANTIC_COAT_IOR: u32 = 37u;
const SEMANTIC_COAT_COLOR: u32 = 38u;
const SEMANTIC_COAT_ROUGHNESS_ANISOTROPY: u32 = 39u;
const SEMANTIC_COAT_DARKENING: u32 = 40u;
const SEMANTIC_EMISSION_LUMINANCE: u32 = 41u;

// Squared-length floor for a decoded normal before it collapses to +Z. Mirrors
// `NORMAL_EPSILON` on the CPU golden and `normalize_or` across the reference.
const NORMAL_EPSILON: f32 = 1e-12;

// --- group 1: optional bindless material texture heap ---
// Bindings 0/1/2 are the material header / parameter / texture storage tables
// declared by each consumer. The two heap arrays are emitted only for the
// bindless specialization. This is important: a non-bindless device has no
// binding-array entries in MaterialBindGroup, so merely leaving the arrays
// unused would still make its pipeline layout invalid.
@if(MATERIAL_BINDLESS) {
    @if(MATERIAL_GROUP_2) {
        @group(2) @binding(3) var material_texture_heap: binding_array<texture_2d<f32>>;
        @group(2) @binding(4) var material_sampler_heap: binding_array<sampler>;
    }
    @if(!MATERIAL_GROUP_2) {
        @group(1) @binding(3) var material_texture_heap: binding_array<texture_2d<f32>>;
        @group(1) @binding(4) var material_sampler_heap: binding_array<sampler>;
    }
}
// Bindless-only slot generation publication. The CPU bind-group owner supplies
// this dense table at binding 9; keeping it behind the same specialization is
// what makes the non-bindless layout free of both arrays and binding 9.
@if(MATERIAL_BINDLESS) {
    @if(MATERIAL_GROUP_2) {
        @group(2) @binding(9) var<storage, read> material_texture_generation_table: array<u32>;
    }
    @if(!MATERIAL_GROUP_2) {
        @group(1) @binding(9) var<storage, read> material_texture_generation_table: array<u32>;
    }
}

// The host publishes the advertised heap size together with this dense table.
// Keep the check in the module that owns the binding so linked consumers do
// not depend on an unqualified global name after WESL namespace mangling.
@if(MATERIAL_BINDLESS) fn material_texture_generation_table_matches(slot_count: u32) -> bool {
    return slot_count != 0u && slot_count == arrayLength(&material_texture_generation_table);
}

// Material-VT production ABI. Bindings 5-8 deliberately extend the existing
// material group without moving the bindless arrays: the parent integration
// supplies these resources, including valid dummy resources when disabled.
// The page-table declaration lives in material_virtual_texture.wesl because the
// lookup helpers in that module read the runtime array directly.
@if(MATERIAL_GROUP_2) {
    // The Native composite already has eight storage-buffer bindings on
    // Metal-class devices. Keep the fixed-size VT config in uniform memory
    // for this consumer; the page table remains the storage-buffer ABI.
    @group(2) @binding(6) var<uniform> material_vt_config_uniform: MaterialVirtualTextureConfig;
    @group(2) @binding(7) var material_vt_atlas: texture_2d_array<f32>;
    @group(2) @binding(8) var material_vt_sampler: sampler;
}
@if(!MATERIAL_GROUP_2) {
    @group(1) @binding(6) var<storage, read> material_vt_config_words: array<u32>;
    @group(1) @binding(7) var material_vt_atlas: texture_2d_array<f32>;
    @group(1) @binding(8) var material_vt_sampler: sampler;
}

@if(MATERIAL_GROUP_2) fn material_vt_config() -> MaterialVirtualTextureConfig {
    return material_vt_config_uniform;
}

@if(!MATERIAL_GROUP_2) fn material_vt_config() -> MaterialVirtualTextureConfig {
    var out: MaterialVirtualTextureConfig;
    if arrayLength(&material_vt_config_words) < 8u {
        out.enabled = 0u;
        out.entry_count = 0u;
        out.page_size = 0u;
        out.tile_extent_px = 0u;
        out.tiles_per_row = 0u;
        out.atlas_layers = 0u;
        out.gutter_px = 0u;
        out.coarsest_mip = 0u;
        return out;
    }
    out.enabled = material_vt_config_words[0];
    out.entry_count = material_vt_config_words[1];
    out.page_size = material_vt_config_words[2];
    out.tile_extent_px = material_vt_config_words[3];
    out.tiles_per_row = material_vt_config_words[4];
    out.atlas_layers = material_vt_config_words[5];
    out.gutter_px = material_vt_config_words[6];
    out.coarsest_mip = material_vt_config_words[7];
    return out;
}

// Texture-modulated surface inputs handed to the analytic BSDF. Mirrors
// `SampledMaterial` on the CPU golden field for field.
struct SampledMaterial {
    base_color: vec3<f32>,
    base_alpha: f32,
    emissive: vec3<f32>,
    metallic: f32,
    perceptual_roughness: f32,
    occlusion: f32,
    normal_tangent: vec3<f32>,
    has_normal_map: bool,
    texture_contract_valid: bool,
    offline_normal_variance: f32,
    clearcoat: f32,
    clearcoat_roughness: f32,
    clearcoat_normal_tangent: vec3<f32>,
    has_clearcoat_normal: bool,
    emission_luminance: f32,
    base_weight: f32,
    base_diffuse_roughness: f32,
    specular_weight: f32,
    specular_color: vec3<f32>,
    specular_ior: f32,
    coat_ior: f32,
    coat_color: vec3<f32>,
    coat_roughness_anisotropy: f32,
    coat_darkening: f32,
    anisotropy: f32,
    anisotropy_rotation: f32,
    fuzz_weight: f32,
    fuzz_roughness: f32,
    fuzz_color: vec3<f32>,
    subsurface_weight: f32,
    subsurface_color: vec3<f32>,
    subsurface_radius: f32,
    subsurface_radius_scale: vec3<f32>,
    subsurface_scatter_anisotropy: f32,
    transmission_weight: f32,
    thickness: f32,
    index_of_refraction: f32,
    transmission_dispersion_scale: f32,
    transmission_color: vec3<f32>,
    transmission_scatter: vec3<f32>,
    transmission_scatter_anisotropy: f32,
    transmission_dispersion_abbe_number: f32,
    thin_film_weight: f32,
    thin_film_thickness: f32,
    thin_film_ior: f32,
}

// Decodes a `[0, 1]`-remapped tangent-space normal, scaling XY by
// `normal_scale`, renormalizing, and collapsing a degenerate result to +Z.
// Mirrors `decode_tangent_normal`.
fn decode_tangent_normal(texel: vec3<f32>, normal_scale: f32) -> vec3<f32> {
    let xy = (texel.xy * 2.0 - 1.0) * normal_scale;
    let z = texel.z * 2.0 - 1.0;
    let n = vec3<f32>(xy.x, xy.y, z);
    let len_sq = dot(n, n);
    if len_sq > NORMAL_EPSILON {
        return n * inverseSqrt(len_sq);
    }
    return vec3<f32>(0.0, 0.0, 1.0);
}

// Seeds a `SampledMaterial` from the authored factors alone, before any texture
// is folded in. Mirrors `sampled_material_defaults`.
fn material_layer_tangent(normal:vec3<f32>,tangent:vec3<f32>) -> vec3<f32> {
    let projected=tangent-normal*dot(tangent,normal);
    if dot(projected,projected)>1e-12 {return normalize(projected);}
    let axis=select(vec3<f32>(0.0,0.0,1.0),vec3<f32>(0.0,1.0,0.0),abs(normal.z)>0.99);
    return normalize(cross(axis,normal));
}

fn material_folded_parameters(
    surface: PrismSurfaceParameters,
    sampled: SampledMaterial,
) -> PrismSurfaceParameters {
    var folded = surface;
    folded.base_color = vec4<f32>(sampled.base_color, sampled.base_alpha);
    folded.emission_color = vec4<f32>(sampled.emissive, surface.emission_color.w);
    folded.base_metalness = sampled.metallic;
    folded.specular_roughness = sampled.perceptual_roughness;
    folded.ambient_occlusion = sampled.occlusion;
    folded.coat_weight = sampled.clearcoat;
    folded.coat_roughness = sampled.clearcoat_roughness;
    folded.emission_luminance = sampled.emission_luminance;
    folded.base_weight = sampled.base_weight;
    folded.base_diffuse_roughness = sampled.base_diffuse_roughness;
    folded.specular_weight = sampled.specular_weight;
    folded.specular_color = vec4<f32>(sampled.specular_color, surface.specular_color.w);
    folded.specular_ior = sampled.specular_ior;
    folded.coat_ior = sampled.coat_ior;
    folded.coat_color = vec4<f32>(sampled.coat_color, surface.coat_color.w);
    folded.coat_roughness_anisotropy = sampled.coat_roughness_anisotropy;
    folded.coat_darkening = sampled.coat_darkening;
    folded.anisotropy = sampled.anisotropy;
    folded.anisotropy_rotation = sampled.anisotropy_rotation;
    folded.fuzz_weight = sampled.fuzz_weight;
    folded.fuzz_roughness = sampled.fuzz_roughness;
    folded.fuzz_color = vec4<f32>(sampled.fuzz_color, surface.fuzz_color.w);
    folded.subsurface_weight = sampled.subsurface_weight;
    folded.subsurface_color = vec4<f32>(sampled.subsurface_color, surface.subsurface_color.w);
    folded.subsurface_radius = sampled.subsurface_radius;
    folded.subsurface_radius_scale = vec4<f32>(
        sampled.subsurface_radius_scale,
        surface.subsurface_radius_scale.w,
    );
    folded.subsurface_scatter_anisotropy = sampled.subsurface_scatter_anisotropy;
    folded.transmission_weight = sampled.transmission_weight;
    folded.thickness = sampled.thickness;
    folded.index_of_refraction = sampled.index_of_refraction;
    folded.transmission_dispersion_scale = sampled.transmission_dispersion_scale;
    folded.transmission_color = vec4<f32>(sampled.transmission_color, surface.transmission_color.w);
    folded.transmission_scatter = vec4<f32>(
        sampled.transmission_scatter,
        surface.transmission_scatter.w,
    );
    folded.transmission_scatter_anisotropy = sampled.transmission_scatter_anisotropy;
    folded.transmission_dispersion_abbe_number = sampled.transmission_dispersion_abbe_number;
    folded.thin_film_weight = sampled.thin_film_weight;
    folded.thin_film_thickness = sampled.thin_film_thickness;
    folded.thin_film_ior = sampled.thin_film_ior;
    return folded;
}


fn sampled_material_defaults(parameters: PrismSurfaceParameters) -> SampledMaterial {
    var out: SampledMaterial;
    out.base_color = parameters.base_color.xyz;
    out.base_alpha = parameters.base_color.w;
    out.emissive = parameters.emission_color.xyz;
    out.metallic = parameters.base_metalness;
    out.perceptual_roughness = parameters.specular_roughness;
    out.occlusion = parameters.ambient_occlusion;
    out.normal_tangent = vec3<f32>(0.0, 0.0, 1.0);
    out.has_normal_map = false;
    out.texture_contract_valid = true;
    out.offline_normal_variance = 0.0;
    out.clearcoat = parameters.coat_weight;
    out.clearcoat_roughness = parameters.coat_roughness;
    out.clearcoat_normal_tangent = vec3<f32>(0.0, 0.0, 1.0);
    out.has_clearcoat_normal = false;
    out.emission_luminance = parameters.emission_luminance;
    out.base_weight = parameters.base_weight;
    out.base_diffuse_roughness = parameters.base_diffuse_roughness;
    out.specular_weight = parameters.specular_weight;
    out.specular_color = parameters.specular_color.xyz;
    out.specular_ior = parameters.specular_ior;
    out.coat_ior = parameters.coat_ior;
    out.coat_color = parameters.coat_color.xyz;
    out.coat_roughness_anisotropy = parameters.coat_roughness_anisotropy;
    out.coat_darkening = parameters.coat_darkening;
    out.anisotropy = parameters.anisotropy;
    out.anisotropy_rotation = parameters.anisotropy_rotation;
    out.fuzz_weight = parameters.fuzz_weight;
    out.fuzz_roughness = parameters.fuzz_roughness;
    out.fuzz_color = parameters.fuzz_color.xyz;
    out.subsurface_weight = parameters.subsurface_weight;
    out.subsurface_color = parameters.subsurface_color.xyz;
    out.subsurface_radius = parameters.subsurface_radius;
    out.subsurface_radius_scale = parameters.subsurface_radius_scale.xyz;
    out.subsurface_scatter_anisotropy = parameters.subsurface_scatter_anisotropy;
    out.transmission_weight = parameters.transmission_weight;
    out.thickness = parameters.thickness;
    out.index_of_refraction = parameters.index_of_refraction;
    out.transmission_dispersion_scale = parameters.transmission_dispersion_scale;
    out.transmission_color = parameters.transmission_color.xyz;
    out.transmission_scatter = parameters.transmission_scatter.xyz;
    out.transmission_scatter_anisotropy = parameters.transmission_scatter_anisotropy;
    out.transmission_dispersion_abbe_number = parameters.transmission_dispersion_abbe_number;
    out.thin_film_weight = parameters.thin_film_weight;
    out.thin_film_thickness = parameters.thin_film_thickness;
    out.thin_film_ior = parameters.thin_film_ior;
    return out;
}

// A material row is valid when it carries a published generation. In the
// bindless specialization the index, sampler, and generation are additionally
// checked against the resources published for the current heap epoch before
// either array can be indexed.
fn material_texture_record_is_valid(record: PrismMaterialTexture) -> bool {
    if record.generation == 0u || !material_sampler_is_valid(record) {
        return false;
    }
    @if(MATERIAL_BINDLESS) {
        // The generation table is allocated with the same device-clamped
        // capacity as both bindless arrays, so it is the portable runtime
        // bounds source; naga cannot take `arrayLength` of a binding array.
        if record.index >= arrayLength(&material_texture_generation_table)
            || record.sampler_index >= arrayLength(&material_texture_generation_table)
            || material_texture_generation_table[record.index] != record.generation
            || material_texture_generation_table[record.sampler_index] != record.generation {
            return false;
        }
    }
    return true;
}

fn material_default_texture_texel(semantic: u32) -> vec4<f32> {
    if semantic == SEMANTIC_NORMAL_VARIANCE {
        // Generation mismatch, absent resource and missing VT pages must never
        // turn the legacy flat-normal alpha=1 into a variance payload.
        return vec4<f32>(0.5, 0.5, 1.0, 0.0);
    }
    if semantic == SEMANTIC_NORMAL || semantic == SEMANTIC_CLEAR_COAT_NORMAL {
        return vec4<f32>(0.5, 0.5, 1.0, 1.0);
    }
    return vec4<f32>(1.0, 1.0, 1.0, 1.0);
}

// Direct images expose encoded UNORM texels through GpuImage::material_view.
// Decode each color texel before interpolation; alpha and data stay linear.
fn material_direct_fetch_texel_linear(
    image: texture_2d<f32>,
    record: PrismMaterialTexture,
    coordinate: vec2<i32>,
    extent: vec2<u32>,
    mip: u32,
) -> vec4<f32> {
    let x = material_sampler_index(coordinate.x, i32(extent.x), record.sampler_flags & 3u);
    let y = material_sampler_index(coordinate.y, i32(extent.y), (record.sampler_flags >> 2u) & 3u);
    if x < 0 || y < 0 { return material_sampler_border(record.sampler_flags); }
    return material_texel_to_linear(record.semantic, textureLoad(image, vec2<i32>(x, y), i32(mip)));
}

fn material_direct_sample_level_linear(
    image: texture_2d<f32>,
    image_sampler: sampler,
    record: PrismMaterialTexture,
    uv: vec2<f32>,
    mip: u32,
    linear: bool,
) -> vec4<f32> {
    // Select mip interpolation explicitly for every semantic. An integer LOD
    // may still be changed by a fractional hardware sampler clamp, so retain
    // hardware within-mip filtering only when the selected level is admitted
    // unchanged and min/mag cannot disagree about this level's filter.
    let hardware_filter_matches = ((record.sampler_flags & 16u) != 0u)
        == ((record.sampler_flags & 32u) != 0u);
    if !material_texel_is_srgb(record.semantic) && hardware_filter_matches
        && f32(mip) >= bitcast<f32>(record.sampler_lod_min)
        && f32(mip) <= bitcast<f32>(record.sampler_lod_max) {
        return textureSampleLevel(image, image_sampler, uv, f32(mip));
    }
    let extent = textureDimensions(image, i32(mip));
    let position = uv * vec2<f32>(extent);
    if !linear {
        return material_direct_fetch_texel_linear(image, record, vec2<i32>(floor(position)), extent, mip);
    }
    let low = vec2<i32>(floor(position - vec2<f32>(0.5)));
    let weight = fract(position - vec2<f32>(0.5));
    let a = material_direct_fetch_texel_linear(image, record, low, extent, mip);
    let b = material_direct_fetch_texel_linear(image, record, low + vec2<i32>(1, 0), extent, mip);
    let c = material_direct_fetch_texel_linear(image, record, low + vec2<i32>(0, 1), extent, mip);
    let d = material_direct_fetch_texel_linear(image, record, low + vec2<i32>(1), extent, mip);
    return mix(mix(a, b, weight.x), mix(c, d, weight.x), weight.y);
}

// Canonical direct sampler shared by heap consumers and single-image bindings.
// The caller owns the image/sampler publication and validates heap generation.
// Compute consumers supply an explicit LOD instead of hardware derivatives.
fn material_direct_sample_linear(
    image: texture_2d<f32>,
    image_sampler: sampler,
    record: PrismMaterialTexture,
    uv: vec2<f32>,
    lod: f32,
) -> vec4<f32> {
    if !material_sampler_is_valid(record) || !material_texture_gradient_uv_valid(uv)
        || (bitcast<u32>(lod) & 0x7f800000u) == 0x7f800000u {
        return material_default_texture_texel(record.semantic);
    }
    let addressed_uv = vec2<f32>(material_sampler_uv(uv.x, record.sampler_flags & 3u),
        material_sampler_uv(uv.y, (record.sampler_flags >> 2u) & 3u));
    let last_mip = textureNumLevels(image) - 1u;
    let sampler_lod = clamp(lod, bitcast<f32>(record.sampler_lod_min), bitcast<f32>(record.sampler_lod_max));
    let level = clamp(sampler_lod, 0.0, f32(last_mip));
    let linear = select((record.sampler_flags & 32u) != 0u, (record.sampler_flags & 16u) != 0u, sampler_lod <= 0.0);
    let mip_linear = (record.sampler_flags & 64u) != 0u;
    let mip = u32(select(floor(level + 0.5), floor(level), mip_linear));
    let first = material_direct_sample_level_linear(image, image_sampler, record, addressed_uv, mip, linear);
    let fraction = fract(level);
    if !mip_linear || fraction == 0.0 || mip >= last_mip { return first; }
    let second = material_direct_sample_level_linear(image, image_sampler, record, addressed_uv, mip + 1u, linear);
    return mix(first, second, fraction);
}

fn sample_texture_slot_direct_linear(
    record: PrismMaterialTexture,
    uv: vec2<f32>,
    lod: f32,
) -> vec4<f32> {
    if !material_texture_record_is_valid(record) {
        return material_default_texture_texel(record.semantic);
    }
    @if(MATERIAL_BINDLESS) {
        return material_direct_sample_linear(
            material_texture_heap[record.index],
            material_sampler_heap[record.sampler_index],
            record,
            uv,
            lod,
        );
    }
    @if(!MATERIAL_BINDLESS) {
        return material_default_texture_texel(record.semantic);
    }
}

// Measured BRDF tables share the material heap, but the lobe module must also
// compile for the non-bindless pipeline. Keep that consumer's symbol stable
// while making the non-bindless variant a true identity path: it has no
// binding-array declaration and cannot touch an absent array.
fn material_texture_load(slot: u32, coord: vec2<i32>) -> vec4<f32> {
    @if(MATERIAL_BINDLESS) {
        return textureLoad(material_texture_heap[slot], coord, 0);
    }
    @if(!MATERIAL_BINDLESS) {
        return vec4<f32>(0.0);
    }
}

fn material_texture_dimensions(slot: u32) -> vec2<u32> {
    @if(MATERIAL_BINDLESS) {
        return textureDimensions(material_texture_heap[slot]);
    }
    @if(!MATERIAL_BINDLESS) {
        return vec2<u32>(1u, 1u);
    }
}

// Material-VT consumer used by the production resolve. Bindless pipelines use
// their direct image only for non-VT rows and VT misses. A non-bindless
// pipeline has no direct image/sampler bindings by contract, so its only
// authored-texture route is a valid, resident source-backed VT row; every
// non-VT, malformed, unavailable, or non-resident row keeps the semantic
// fallback below.
struct MaterialLayerTexel {
    valid: bool,
    value: vec4<f32>,
}

// Layer resources are explicit authored inputs. Missing binding/publication
// cannot silently become a white or flat-normal texel. Resolve VT once and
// reuse its physical address for sampling; direct heaps retain generation checks.
fn sample_layer_texture_linear(record: PrismMaterialTexture, uv: vec2<f32>, lod: f32) -> MaterialLayerTexel {
    var out: MaterialLayerTexel;
    if !material_texture_record_is_valid(record) { return out; }
    @if(MATERIAL_BINDLESS) {
        out.value = sample_texture_slot_linear(record, uv, lod);
        out.valid = all(abs(out.value) <= vec4<f32>(3.402823e38));
        return out;
    }
    @if(!MATERIAL_BINDLESS) {
        let sampled = material_vt_sample_texture_linear(material_vt_atlas, material_vt_sampler, material_vt_config(), record, uv, lod);
        out.value = sampled.value;
        out.valid = sampled.valid && all(abs(sampled.value) <= vec4<f32>(3.402823e38));
        return out;
    }
}

fn sample_layer_texture(record: PrismMaterialTexture, uv: vec2<f32>, lod: f32) -> MaterialLayerTexel {
    var out = sample_layer_texture_linear(record, uv, lod);
    if out.valid { out.value = material_texel_from_linear(record.semantic, out.value); }
    return out;
}

fn sample_texture_slot_linear(
    record: PrismMaterialTexture,
    uv: vec2<f32>,
    lod: f32,
) -> vec4<f32> {
    if !material_texture_record_is_valid(record) {
        return material_default_texture_texel(record.semantic);
    }
    let sampled = material_vt_sample_texture_linear(material_vt_atlas, material_vt_sampler, material_vt_config(), record, uv, lod);
    if sampled.valid { return sampled.value; }
    @if(MATERIAL_BINDLESS) {
        return sample_texture_slot_direct_linear(record, uv, lod);
    }
    @if(!MATERIAL_BINDLESS) {
        return material_default_texture_texel(record.semantic);
    }
}

fn sample_texture_slot(record: PrismMaterialTexture, uv: vec2<f32>, lod: f32) -> vec4<f32> {
    return material_texel_from_linear(record.semantic, sample_texture_slot_linear(record, uv, lod));
}

// A direct bindless row need not carry VT metadata. Query its real image only
// after checking both heap bounds and generation; zero dimensions must never
// be substituted with an invented directional footprint.
fn material_texture_footprint_plan(
    record: PrismMaterialTexture,
    scalar_footprint: f32,
    gradients: vec4<f32>,
) -> PrismTextureFootprint {
    var invalid: PrismTextureFootprint;
    if !material_texture_record_is_valid(record) { return invalid; }
    var dimensions = vec2<u32>(record.virtual_texture_width, record.virtual_texture_height);
    @if(MATERIAL_BINDLESS) {
        if record.virtual_texture_id == 0xffffffffu {
            dimensions = textureDimensions(material_texture_heap[record.index]);
        }
    }
    return prism_texture_footprint(dimensions, record.sampler_anisotropy, scalar_footprint, gradients);
}

fn material_texture_gradient_uv_valid(uv: vec2<f32>) -> bool {
    return all(abs(uv) <= vec2<f32>(1.0e30))
        && all((bitcast<vec2<u32>>(uv) & vec2<u32>(0x7f800000u)) != vec2<u32>(0x7f800000u));
}

fn sample_texture_slot_grad(
    record: PrismMaterialTexture,
    uv: vec2<f32>,
    scalar_footprint: f32,
    gradients: vec4<f32>,
) -> vec4<f32> {
    let fallback = material_default_texture_texel(record.semantic);
    let plan = material_texture_footprint_plan(record, scalar_footprint, gradients);
    if !plan.valid || !material_texture_gradient_uv_valid(uv) { return fallback; }
    // Preserve the cap-one arithmetic and single lookup, including rounding.
    if plan.tap_count == 1u { return sample_texture_slot(record, uv, plan.lod); }
    var value = vec4<f32>(0.0);
    var minimum = vec4<f32>(3.402823e38);
    var maximum = vec4<f32>(-3.402823e38);
    let weight = 1.0 / f32(plan.tap_count);
    for (var index = 0u; index < 16u; index = index + 1u) {
        if index >= plan.tap_count { break; }
        let tap_uv = prism_texture_footprint_uv(plan, uv, index);
        if !material_texture_gradient_uv_valid(tap_uv) { return fallback; }
        let tap = sample_texture_slot_linear(record, tap_uv, plan.lod);
        if !all(abs(tap) <= vec4<f32>(3.402823e38)) { return fallback; }
        minimum = min(minimum, tap);
        maximum = max(maximum, tap);
        // Weight before summing so large finite texels cannot overflow merely
        // because the directional plan contains multiple taps.
        value = value + tap * weight;
    }
    // Rounding 1/N for odd N can push an average of alpha=1 above one.
    // The convex hull of validated texels bounds the true mean; this bounds
    // arithmetic error without clamping malformed authored data into range.
    value = clamp(value, minimum, maximum);
    if !all(abs(value) <= vec4<f32>(3.402823e38)) { return fallback; }
    return material_texel_from_linear(record.semantic, value);
}

fn sample_layer_texture_grad(
    record: PrismMaterialTexture,
    uv: vec2<f32>,
    scalar_footprint: f32,
    gradients: vec4<f32>,
) -> MaterialLayerTexel {
    var invalid: MaterialLayerTexel;
    var out: MaterialLayerTexel;
    let plan = material_texture_footprint_plan(record, scalar_footprint, gradients);
    if !plan.valid || !material_texture_gradient_uv_valid(uv) { return out; }
    if plan.tap_count == 1u { return sample_layer_texture(record, uv, plan.lod); }
    var minimum = vec4<f32>(3.402823e38);
    var maximum = vec4<f32>(-3.402823e38);
    let weight = 1.0 / f32(plan.tap_count);
    for (var index = 0u; index < 16u; index = index + 1u) {
        if index >= plan.tap_count { break; }
        let tap_uv = prism_texture_footprint_uv(plan, uv, index);
        if !material_texture_gradient_uv_valid(tap_uv) { return invalid; }
        let tap = sample_layer_texture_linear(record, tap_uv, plan.lod);
        // An authored layer is indivisible: never accept a partial average
        // when any addressed page or direct generation is unavailable.
        if !tap.valid { return invalid; }
        minimum = min(minimum, tap.value);
        maximum = max(maximum, tap.value);
        out.value = out.value + tap.value * weight;
    }
    out.value = clamp(out.value, minimum, maximum);
    if !all(abs(out.value) <= vec4<f32>(3.402823e38)) { return invalid; }
    out.value = material_texel_from_linear(record.semantic, out.value);
    out.valid = true;
    return out;
}

// Screen-space triangles at or below this area (px²) are treated as degenerate
// and fall back to the base level. Mirrors `MIN_SCREEN_AREA` in
// `prism_render_shading::texture_lod`.
const PRISM_MIN_SCREEN_AREA: f32 = 1.0e-6;

// Inputs outside ±`PRISM_FINITE_RANGE` are treated as non-finite and keep the
// base level. Expressed as range comparisons rather than a `(x - x) == 0`
// finiteness idiom because Metal's fast-math folds the latter to a constant
// (measured: an infinite UV then sampled at an infinite LOD). Mirrors
// `FINITE_RANGE` in `prism_render_shading::texture_lod`.
const PRISM_FINITE_RANGE: f32 = 1.0e37;

fn prism_lod_in_range(value: f32) -> bool {
    return value > -PRISM_FINITE_RANGE && value < PRISM_FINITE_RANGE;
}

/// Per-pixel UV gradients `[dUV/dx, dUV/dy]` of the reconstructed triangle, in
/// UV units per pixel.
///
/// Barycentric coordinates are affine over a triangle, so their gradients are
/// constant across it and come from the inverse of the 2x2 screen-space edge
/// matrix; differentiating the UV interpolation then gives the exact per-pixel
/// texture footprint without any derivative hardware. A degenerate triangle
/// (|det| <= `PRISM_MIN_SCREEN_AREA`) yields zero gradients, which maps to the
/// base level — the resolve's behaviour before this existed.
///
/// Mirrors `prism_render_shading::texture_lod::uv_gradients` operation for
/// operation, so the CPU golden and the GPU twin stay within 1 ULP.
fn prism_uv_gradients(
    uv: array<vec2<f32>, 3>,
    screen: array<vec2<f32>, 3>,
) -> array<vec2<f32>, 2> {
    // Guard the inputs before any arithmetic can turn a malformed vertex into
    // an infinite level.
    for (var vertex = 0u; vertex < 3u; vertex = vertex + 1u) {
        if !prism_lod_in_range(uv[vertex].x)
            || !prism_lod_in_range(uv[vertex].y)
            || !prism_lod_in_range(screen[vertex].x)
            || !prism_lod_in_range(screen[vertex].y) {
            return array<vec2<f32>, 2>(vec2<f32>(0.0, 0.0), vec2<f32>(0.0, 0.0));
        }
    }
    let e1 = screen[1] - screen[0];
    let e2 = screen[2] - screen[0];
    let det = e1.x * e2.y - e1.y * e2.x;
    if !(abs(det) > PRISM_MIN_SCREEN_AREA) {
        return array<vec2<f32>, 2>(vec2<f32>(0.0, 0.0), vec2<f32>(0.0, 0.0));
    }
    let inv_det = 1.0 / det;
    let d_lambda_b_dx = e2.y * inv_det;
    let d_lambda_c_dx = -e1.y * inv_det;
    let d_lambda_b_dy = -e2.x * inv_det;
    let d_lambda_c_dy = e1.x * inv_det;
    let d_uv_b = uv[1] - uv[0];
    let d_uv_c = uv[2] - uv[0];
    return array<vec2<f32>, 2>(
        d_uv_b * d_lambda_b_dx + d_uv_c * d_lambda_c_dx,
        d_uv_b * d_lambda_b_dy + d_uv_c * d_lambda_c_dy,
    );
}

/// Isotropic mip level for a `dimensions`-texel map sampled with `gradients`.
///
/// The standard GPU rule — the longer texel-space gradient axis wins — so the
/// level tracks distance continuously instead of snapping. Magnified or exactly
/// 1:1 footprints stay on the base level. Mirrors
/// `prism_render_shading::texture_lod::texture_lod`.
fn prism_texture_lod(gradients: array<vec2<f32>, 2>, dimensions: vec2<f32>) -> f32 {
    if !prism_lod_in_range(dimensions.x)
        || !prism_lod_in_range(dimensions.y)
        || !prism_lod_in_range(gradients[0].x)
        || !prism_lod_in_range(gradients[0].y)
        || !prism_lod_in_range(gradients[1].x)
        || !prism_lod_in_range(gradients[1].y) {
        return 0.0;
    }
    let d_x = gradients[0] * dimensions;
    let d_y = gradients[1] * dimensions;
    let len_x = length(d_x);
    let len_y = length(d_y);
    let extent = max(len_x, len_y);
    // Magnified / exactly 1:1: the base level is already correct, and log2 of a
    // sub-unit extent would be negative.
    if !(extent > 1.0) {
        return 0.0;
    }
    return log2(extent);
}

// Folds a single sampled texel into `sampled` according to its semantic,
// returning the updated accumulator. Mirrors `fold_material_texel` arm-for-arm.
fn material_is_normal_semantic(semantic: u32) -> bool {
    return semantic == SEMANTIC_NORMAL || semantic == SEMANTIC_NORMAL_VARIANCE;
}

fn material_offline_normal_variance(semantic: u32, texel: vec4<f32>) -> f32 {
    if semantic == SEMANTIC_NORMAL_VARIANCE && texel.w >= 0.0 && texel.w < 1.0e37 {
        return texel.w;
    }
    return 0.0;
}

fn fail_closed_sampled_material(sampled: SampledMaterial) -> SampledMaterial {
    var out = sampled;
    out.base_color = vec3<f32>(0.0);
    out.base_alpha = 0.0;
    out.emissive = vec3<f32>(0.0);
    out.metallic = 0.0;
    out.perceptual_roughness = 1.0;
    out.occlusion = 0.0;
    out.normal_tangent = vec3<f32>(0.0, 0.0, 1.0);
    out.has_normal_map = false;
    out.offline_normal_variance = 0.0;
    out.clearcoat = 0.0;
    out.clearcoat_roughness = 1.0;
    out.clearcoat_normal_tangent = vec3<f32>(0.0, 0.0, 1.0);
    out.has_clearcoat_normal = false;
    out.emission_luminance = 0.0;
    out.base_weight = 0.0;
    out.base_diffuse_roughness = 1.0;
    out.specular_weight = 0.0;
    out.specular_color = vec3<f32>(0.0);
    out.specular_ior = 1.0;
    out.coat_ior = 1.0;
    out.coat_color = vec3<f32>(0.0);
    out.coat_roughness_anisotropy = 0.0;
    out.coat_darkening = 0.0;
    out.anisotropy = 0.0;
    out.anisotropy_rotation = 0.0;
    out.fuzz_weight = 0.0;
    out.fuzz_roughness = 1.0;
    out.fuzz_color = vec3<f32>(0.0);
    out.subsurface_weight = 0.0;
    out.subsurface_color = vec3<f32>(0.0);
    out.subsurface_radius = 0.0;
    out.subsurface_radius_scale = vec3<f32>(0.0);
    out.subsurface_scatter_anisotropy = 0.0;
    out.transmission_weight = 0.0;
    out.thickness = 0.0;
    out.index_of_refraction = 1.0;
    out.transmission_dispersion_scale = 0.0;
    out.transmission_color = vec3<f32>(0.0);
    out.transmission_scatter = vec3<f32>(0.0);
    out.transmission_scatter_anisotropy = 0.0;
    out.transmission_dispersion_abbe_number = 1.0;
    out.thin_film_weight = 0.0;
    out.thin_film_thickness = 0.0;
    out.thin_film_ior = 1.0;
    out.texture_contract_valid = false;
    return out;
}

fn fold_material_texel(
    record: PrismMaterialTexture,
    texel: vec4<f32>,
    normal_scale: f32,
    sampled: SampledMaterial,
) -> SampledMaterial {
    if !sampled.texture_contract_valid {
        return sampled;
    }
    var out = sampled;
    let rgb = texel.xyz;
    switch record.semantic {
        case SEMANTIC_BASE_COLOR: {
            out.base_color = out.base_color * srgb_to_linear(rgb);
            out.base_alpha = out.base_alpha * texel.w;
        }
        case SEMANTIC_EMISSIVE: {
            out.emissive = out.emissive * srgb_to_linear(rgb);
        }
        case SEMANTIC_METALLIC_ROUGHNESS: {
            out.perceptual_roughness = out.perceptual_roughness * texel.y;
            out.metallic = out.metallic * texel.z;
        }
        case SEMANTIC_OCCLUSION: {
            out.occlusion = out.occlusion * texel.x;
        }
        case SEMANTIC_NORMAL, SEMANTIC_NORMAL_VARIANCE: {
            out.normal_tangent = decode_tangent_normal(rgb, normal_scale);
            out.has_normal_map = true;
            // Last normal record wins, including clearing an earlier payload
            // when an ordinary normal record replaces it.
            out.offline_normal_variance = material_offline_normal_variance(record.semantic, texel);
        }
        case SEMANTIC_CLEAR_COAT: {
            out.clearcoat = out.clearcoat * texel.x;
        }
        case SEMANTIC_CLEAR_COAT_ROUGHNESS: {
            out.clearcoat_roughness = out.clearcoat_roughness * texel.y;
        }
        case SEMANTIC_CLEAR_COAT_NORMAL: {
            out.clearcoat_normal_tangent = decode_tangent_normal(rgb, normal_scale);
            out.has_clearcoat_normal = true;
        }
        case SEMANTIC_TRANSMISSION_WEIGHT: { out.transmission_weight = out.transmission_weight * texel.x; }
        case SEMANTIC_TRANSMISSION_COLOR: { out.transmission_color = out.transmission_color * srgb_to_linear(rgb); }
        case SEMANTIC_TRANSMISSION_SCATTER: { out.transmission_scatter = out.transmission_scatter * rgb; }
        case SEMANTIC_TRANSMISSION_SCATTER_ANISOTROPY: { out.transmission_scatter_anisotropy = out.transmission_scatter_anisotropy * (texel.x * 2.0 - 1.0); }
        case SEMANTIC_TRANSMISSION_DISPERSION_SCALE: { out.transmission_dispersion_scale = out.transmission_dispersion_scale * texel.x; }
        case SEMANTIC_TRANSMISSION_DISPERSION_ABBE_NUMBER: { out.transmission_dispersion_abbe_number = out.transmission_dispersion_abbe_number * texel.x; }
        case SEMANTIC_FUZZ_WEIGHT: { out.fuzz_weight = out.fuzz_weight * texel.x; }
        case SEMANTIC_FUZZ_ROUGHNESS: { out.fuzz_roughness = out.fuzz_roughness * texel.x; }
        case SEMANTIC_FUZZ_COLOR: { out.fuzz_color = out.fuzz_color * srgb_to_linear(rgb); }
        case SEMANTIC_SUBSURFACE_WEIGHT: { out.subsurface_weight = out.subsurface_weight * texel.x; }
        case SEMANTIC_SUBSURFACE_COLOR: { out.subsurface_color = out.subsurface_color * srgb_to_linear(rgb); }
        case SEMANTIC_SUBSURFACE_RADIUS: { out.subsurface_radius = out.subsurface_radius * texel.x; }
        case SEMANTIC_SUBSURFACE_RADIUS_SCALE: { out.subsurface_radius_scale = out.subsurface_radius_scale * rgb; }
        case SEMANTIC_SUBSURFACE_SCATTER_ANISOTROPY: { out.subsurface_scatter_anisotropy = out.subsurface_scatter_anisotropy * (texel.x * 2.0 - 1.0); }
        case SEMANTIC_THIN_FILM_WEIGHT: { out.thin_film_weight = out.thin_film_weight * texel.x; }
        case SEMANTIC_THIN_FILM_THICKNESS: { out.thin_film_thickness = out.thin_film_thickness * texel.x; }
        case SEMANTIC_THIN_FILM_IOR: { out.thin_film_ior = out.thin_film_ior * texel.x; }
        case SEMANTIC_THICKNESS: { out.thickness = out.thickness * texel.x; }
        case SEMANTIC_BASE_WEIGHT: { out.base_weight = out.base_weight * texel.x; }
        case SEMANTIC_BASE_DIFFUSE_ROUGHNESS: { out.base_diffuse_roughness = out.base_diffuse_roughness * texel.x; }
        case SEMANTIC_SPECULAR_WEIGHT: { out.specular_weight = out.specular_weight * texel.x; }
        case SEMANTIC_SPECULAR_COLOR: { out.specular_color = out.specular_color * srgb_to_linear(rgb); }
        case SEMANTIC_SPECULAR_IOR: { out.specular_ior = out.specular_ior * texel.x; }
        case SEMANTIC_ANISOTROPY: { out.anisotropy = out.anisotropy * texel.x; }
        case SEMANTIC_ANISOTROPY_ROTATION: { out.anisotropy_rotation = out.anisotropy_rotation * texel.x; }
        case SEMANTIC_COAT_IOR: { out.coat_ior = out.coat_ior * texel.x; }
        case SEMANTIC_COAT_COLOR: { out.coat_color = out.coat_color * srgb_to_linear(rgb); }
        case SEMANTIC_COAT_ROUGHNESS_ANISOTROPY: { out.coat_roughness_anisotropy = out.coat_roughness_anisotropy * texel.x; }
        case SEMANTIC_COAT_DARKENING: { out.coat_darkening = out.coat_darkening * texel.x; }
        case SEMANTIC_EMISSION_LUMINANCE: { out.emission_luminance = out.emission_luminance * texel.x; }
        case SEMANTIC_FACE_SDF, SEMANTIC_MEASURED_BRDF, SEMANTIC_ILLUMINATION_MASK: {}
        default: {
            return fail_closed_sampled_material(out);
        }
    }
    return out;
}
