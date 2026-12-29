//! Transparent forward pass feeding the weighted-blended OIT (WBOIT) targets.
//!
//! Transparent geometry cannot live in the visibility buffer (one opaque
//! surface per pixel), so it is drawn here in a separate forward pass that
//! accumulates each fragment into the two MRT targets prepared by
//! `shading::transparent::targets` with McGuire & Bavoil blending (JCGT 2013):
//!
//! * `@location(0)` -> accumulation target (`Rgba16Float`, hardware blend
//!   `One`/`One` add): weighted premultiplied colour in `rgb`, summed weighted
//!   alpha in `a`;
//! * `@location(1)` -> revealage target (`R16Float`, hardware blend
//!   `Zero`/`Src`): the running product of `1 - alpha`.
//!
//! The per-fragment arithmetic is `oit_accumulate`, imported from the GPU twin
//! `shaders/oit.wesl` which is kept bit-aligned with the CPU golden
//! `prism_render_shading::oit`. The vertex stage mirrors `opaque.wesl` (GPU
//! Scene instance addressing + optional compressed positions), and additionally
//! derives the positive view-space depth the OIT weight needs.
//!
//! Shading here is the honest unlit baseline (base colour + emissive), matching
//! the opaque forward convention: the real lit resolve chain only owns opaque
//! surfaces via the visibility buffer, so inventing a light here would mislead.
//! Lit transparency (clustered light consumption in this pass) is a documented
//! follow-up, not silently faked.

import bevy_pbr::render::{
    mesh_view_bindings::view,
    view_transformations::{position_world_to_clip, position_world_to_view}
};
import bevy_render::maths::affine3_to_square;
import prism_render_scene::shaders::oit::{OitTargets, oit_accumulate};
import prism_render_material::shaders::material::PrismSurfaceParameters;
import prism_render_scene::shaders::dynamic_mask::{
    dyn_dissolve_coverage,
};
import prism_render_material::shaders::material_unpack::{
    prism_unpack_surface, prism_packed_word_count, prism_neutral_surface
};

struct GpuSceneInstance {
    generation: u32, flags: u32,
    geometry_index: u32, geometry_generation: u32,
    material_index: u32, material_generation: u32,
    render_layers: u32, is_active: u32,
}
struct GpuSceneTransform { world_from_local: mat3x4<f32> }
struct GpuSceneBounds { center_radius: vec4<f32>, half_extents: vec4<f32> }
struct MaterialHeader {
    generation: u32, revision: u32, render_class: u32, render_domain: u32,
    feature_flags: u32, closure_mask: u32, parameter_offset: u32, parameter_size: u32,
    texture_offset: u32, texture_count: u32, sampler_offset: u32, sampler_count: u32,
    is_active: u32, material_epoch_low: u32, material_epoch_high: u32,
    lobe_mask: u32,
    // PCM extension digest (§5.3): used/required, each split low/high.
    extensions_used_low: u32, extensions_used_high: u32,
    extensions_required_low: u32, extensions_required_high: u32,
    // Runtime dynamic channels (§17.1): wetness / snow / damage / dissolve,
    // each an `f32` bitcast into the word (`0.0` = exact identity).
    dynamic_wetness: u32, dynamic_snow: u32,
    dynamic_damage: u32, dynamic_dissolve: u32,
    // ABI v8 execution binding; all five words use 0xffffffff when unbound.
    execution_plan_index: u32, execution_program_index: u32,
    execution_package_index: u32, execution_permutation_low: u32,
    execution_permutation_high: u32,
    optical_parameter_offset: u32,
    optical_parameter_size: u32,
}
struct MaterialTexture {
    index: u32,
    generation: u32,
    semantic: u32,
    sampler_index: u32,
    virtual_texture_id: u32,
    virtual_texture_width: u32,
    virtual_texture_height: u32,
    virtual_texture_page_size: u32,
    sampler_flags: u32,
    sampler_lod_min: u32,
    sampler_lod_max: u32,
    sampler_anisotropy: u32,
}

@group(2) @binding(0) var<storage, read> scene_instances: array<GpuSceneInstance>;
@group(2) @binding(1) var<storage, read> scene_current_transforms: array<GpuSceneTransform>;
@group(2) @binding(2) var<storage, read> scene_previous_transforms: array<GpuSceneTransform>;
@group(2) @binding(3) var<storage, read> scene_bounds: array<GpuSceneBounds>;
@group(3) @binding(0) var<storage, read> material_headers: array<MaterialHeader>;
@group(3) @binding(1) var<storage, read> material_parameters: array<u32>;
@group(3) @binding(2) var<storage, read> material_textures: array<MaterialTexture>;

// See opaque.wesl: gather a material's packed block out of the shared u32 heap
// and expand it, returning the neutral surface if the declared range overruns.
fn load_surface_parameters(word_offset: u32, lobe_mask: u32) -> PrismSurfaceParameters {
    let n = min(prism_packed_word_count(lobe_mask), 40u);
    let heap_words = arrayLength(&material_parameters);
    if word_offset > heap_words || n > heap_words - word_offset {
        return prism_neutral_surface();
    }
    var words: array<u32, 40>;
    for (var i = 0u; i < n; i = i + 1u) {
        words[i] = material_parameters[word_offset + i];
    }
    return prism_unpack_surface(words, lobe_mask);
}

struct Vertex {
    @builtin(instance_index) instance_index: u32,
    @if(VERTEX_POSITIONS_COMPRESSED)
    @location(0) compressed_position: vec4<f32>,
    @else
    @location(0) position: vec3<f32>,
    @if(VERTEX_NORMALS)
    @location(1) normal: vec3<f32>,
    @if(VERTEX_UVS)
    @location(2) uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) @interpolate(flat) valid: u32,
    @location(1) @interpolate(flat) material_index: u32,
    @location(2) world_position: vec3<f32>,
    // Positive view-space distance from the camera, consumed by the OIT weight.
    @location(3) view_depth: f32,
    // Surface cell for the procedural dissolve mask (§17.1). Inter-stage only:
    // it does not change the mesh's vertex-buffer layout.
    @location(4) uv: vec2<f32>,
};

@vertex
fn vertex(vertex: Vertex) -> VertexOutput {
    let scene_index = vertex.instance_index;
    let scene_in_bounds = scene_index < arrayLength(&scene_instances);
    let safe_scene_index = select(0u, scene_index, scene_in_bounds);
    let instance = scene_instances[safe_scene_index];
    let valid = scene_in_bounds && instance.is_active != 0u && instance.generation != 0u;
    @if(VERTEX_POSITIONS_COMPRESSED) {
        let bounds = scene_bounds[safe_scene_index];
        let position = bevy_render::utils::decompress_vertex_position(
            vertex.compressed_position,
            bounds.center_radius.xyz,
            bounds.half_extents.xyz,
        );
    } @else {
        let position = vertex.position;
    }
    let world_from_local = affine3_to_square(
        scene_current_transforms[safe_scene_index].world_from_local
    );
    var out: VertexOutput;
    let world_position = (world_from_local * vec4(position, 1.0)).xyz;
    out.clip_position = select(
        vec4<f32>(2.0, 2.0, 2.0, 1.0),
        position_world_to_clip(world_position),
        valid,
    );
    out.world_position = world_position;
    // View space looks down -z, so negating the view-space z gives the positive
    // linear distance from the camera the McGuire/Bavoil weight expects.
    out.view_depth = max(-position_world_to_view(world_position).z, 0.0);
    // Surface cell for the procedural dissolve mask (§17.1). A mesh without
    // UVs falls back to a constant cell, which makes the cut read as a
    // per-material fade rather than a ragged edge — never as garbage.
    @if(VERTEX_UVS) { out.uv = vertex.uv; }
    @else { out.uv = vec2<f32>(0.0); }
    out.valid = u32(valid);
    let material_in_bounds = instance.material_index < arrayLength(&material_headers);
    out.material_index = select(0u, instance.material_index, material_in_bounds);
    return out;
}

// MRT contribution the transparent forward pass writes. The hardware blend then
// combines it with the accumulation (additive) and revealage (multiplicative)
// targets, exactly reproducing OitAccumulation::accumulate on the CPU golden.
struct FragmentOutput {
    // location(0): weighted premultiplied colour (rgb) + weighted alpha (a),
    // blended One/One (additive) into the Rgba16Float accumulation target.
    @location(0) accum: vec4<f32>,
    // location(1): the (1 - alpha) factor, blended Zero/Src (multiplicative)
    // into the R16Float revealage target so it becomes the running product.
    @location(1) revealage: f32,
}

@fragment
fn fragment(in: VertexOutput) -> FragmentOutput {
    if in.valid == 0u { discard; }
    // Honest unlit baseline: base colour + emissive, straight (non-premultiplied)
    // linear RGB. The alpha drives coverage. oit_accumulate premultiplies and
    // applies the depth weight, matching the golden bit-for-bit.
    let material_header = material_headers[in.material_index];
    let surface = load_surface_parameters(material_header.parameter_offset, material_header.lobe_mask);
    let color = surface.base_color.rgb + surface.emissive.rgb;
    // `OpenPBR` `geometry_opacity` scales the coverage the blend path reads, and
    // the runtime dissolve channel (§17.1) cuts it against the procedural mask
    // (the same mask the shading resolve lights its rim with).
    let dissolve = bitcast<f32>(material_header.dynamic_dissolve);
    let alpha = clamp(
        surface.base_color.a * surface.geometry_opacity * dyn_dissolve_coverage(dissolve, in.uv),
        0.0,
        1.0,
    );
    let targets: OitTargets = oit_accumulate(color, alpha, in.view_depth);
    var out: FragmentOutput;
    out.accum = targets.accum;
    out.revealage = targets.revealage;
    return out;
}
