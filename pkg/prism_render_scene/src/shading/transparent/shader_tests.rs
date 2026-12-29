//! WESL compile coverage for `shaders/transparent.wesl`.
//!
//! No GPU is available in CI, so - exactly like the opaque path - the shader is
//! stripped of its `import` block (the imported symbols are stubbed instead) and
//! compiled through [`bevy_shader::ShaderCache`] for every combination of the
//! optional vertex shader defs (`VERTEX_POSITIONS_COMPRESSED`, `VERTEX_NORMALS`,
//! `VERTEX_UVS`). This proves the vertex/fragment source stays syntactically and
//! type-valid under specialization without needing a device.

use bevy_asset::{uuid::Uuid, AssetId};
use bevy_shader::{Shader, ShaderCache, ShaderCacheSource};

fn load_source(
    _: &(),
    source: ShaderCacheSource,
    _: &bevy_shader::ValidateShader,
) -> Result<String, bevy_shader::ShaderCacheError> {
    match source {
        ShaderCacheSource::Wgsl(source) => Ok(source),
        ShaderCacheSource::SpirV(_) => unreachable!("transparent shader is WESL"),
    }
}

#[test]
fn transparent_wesl_compiles_for_every_specialization() {
    let shader_id = AssetId::Uuid {
        uuid: Uuid::from_u128(0x5052_4953_4d5f_5452_414e_5350_4152_454e),
    };
    let mut cache = ShaderCache::new((), load_source);
    let source = include_str!("../../shaders/transparent.wesl");
    // Drop the `import` block; everything the imports provide is stubbed below.
    let source = source[source.find("struct GpuSceneInstance").unwrap()..].replace(
        "bevy_render::utils::decompress_vertex_position",
        "decompress_vertex_position",
    );
    // `transparent.wesl` decodes surface parameters through the shared
    // variable-length word-heap (`material_unpack.wesl`). The test slices from the
    // first `struct` (dropping imports), so inject the imported surface type plus
    // the *real* unpack functions rather than a hand-written twin.
    // The runtime dissolve coverage (§17.1) is real code as well.
    let dynamic_mask = include_str!("../../shaders/dynamic_mask.wesl");
    let dynamic_mask = &dynamic_mask[dynamic_mask
        .find("fn dyn_dissolve_mask")
        .expect("dynamic mask delegate entry")..];
    let coverage = include_str!("../../../../prism_render_material/src/shaders/material_coverage.wesl");
    let lobe_sampling = include_str!("../../shaders/lobe_sampling.wesl");
    let lobe_sampling = &lobe_sampling[lobe_sampling
        .find("const LS_SEED_SALT")
        .expect("lobe_sampling.wesl must define LS_SEED_SALT")..];
    let unpack = prism_render_material::shaders::MATERIAL_UNPACK_SHADER_SOURCE;
    let unpack = &unpack[unpack
        .find("const PRISM_LOBE_EMISSION")
        .expect("material_unpack.wesl must define PRISM_LOBE_EMISSION")..];
    let surface_type = r#"
struct PrismSurfaceParameters {
    base_color: vec4<f32>, emissive: vec4<f32>,
    metallic: f32, perceptual_roughness: f32, reflectance: f32, ambient_occlusion: f32,
    normal_scale: f32, alpha_cutoff: f32, transmission: f32, thickness: f32,
    clearcoat: f32, clearcoat_roughness: f32, anisotropy: f32, anisotropy_rotation: f32,
    sheen: f32, subsurface: f32, index_of_refraction: f32, dispersion: f32,
}
"#;
    let stubs = r#"
struct TestView { world_position: vec3<f32> }
var<private> view: TestView;
fn affine3_to_square(value: mat3x4<f32>) -> mat4x4<f32> {
    return mat4x4<f32>(
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 1.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 1.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, 1.0),
    );
}
fn position_world_to_clip(position: vec3<f32>) -> vec4<f32> {
    return vec4<f32>(position, 1.0);
}
fn position_world_to_view(position: vec3<f32>) -> vec3<f32> {
    return position;
}
fn decompress_vertex_position(
    position: vec4<f32>,
    center: vec3<f32>,
    half_extents: vec3<f32>,
) -> vec3<f32> {
    return position.xyz;
}
struct OitTargets {
    accum: vec4<f32>,
    revealage: f32,
}
fn oit_accumulate(color: vec3<f32>, alpha: f32, view_depth: f32) -> OitTargets {
    var targets: OitTargets;
    targets.accum = vec4<f32>(color * alpha, alpha);
    targets.revealage = 1.0 - alpha;
    return targets;
}
"#;
    cache.set_shader(
        shader_id,
        Shader::from_wesl(
            format!("{stubs}{lobe_sampling}{coverage}{dynamic_mask}\n{surface_type}{unpack}\n{source}"),
            "shaders/prism_transparent.wesl",
        ),
    );
    for compressed in [false, true] {
        for normals in [false, true] {
            for uvs in [false, true] {
                let mut defs = Vec::new();
                if compressed {
                    defs.push("VERTEX_POSITIONS_COMPRESSED".into());
                }
                if normals {
                    defs.push("VERTEX_NORMALS".into());
                }
                if uvs {
                    defs.push("VERTEX_UVS".into());
                }
                cache
                    .get(0, shader_id, &defs)
                    .unwrap_or_else(|error| panic!("transparent specialization failed: {error}"));
            }
        }
    }
}
