// Depth-only directional cascade caster.
//
// One draw of this pipeline writes the light-space depth of every mesh vertex
// into a single cascade layer of the shadow map. It consumes exactly one
// vertex attribute — the mesh position at `@location(0)`, which
// `validate_mesh_layout` guarantees for every mesh class — so a single shader
// serves every mesh layout; the pipeline is still specialized per layout,
// because the vertex buffer layout is part of the pipeline state.
//
// The view matrix is a dynamic-offset uniform: one 64-byte slice per cascade
// layer, selected by the dynamic offset the caster records, so a frame binds
// one group and draws all cascades.

struct ShadowCasterView {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> caster_view: ShadowCasterView;

struct CasterVertexInput {
    @location(0) position: vec3<f32>,
};

@vertex
fn vs_main(input: CasterVertexInput) -> @builtin(position) vec4<f32> {
    return caster_view.view_proj * vec4<f32>(input.position, 1.0);
}

// The depth-only pipeline declares no color target, so this entry point writes
// nothing; it exists so the pipeline stays valid on backends that require a
// fragment stage for every raster pipeline.
@fragment
fn fs_main() {
}
