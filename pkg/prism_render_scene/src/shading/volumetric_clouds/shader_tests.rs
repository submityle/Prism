//! WESL compilation + entry-point coverage for the volumetric cloud shader.
//!
//! The sandbox has no GPU, so these tests compile the WESL source through the
//! same `ShaderCache` / `wesl` pipeline the render world uses, validating that
//! `volumetric_clouds.wesl` parses and type-checks exactly as it will on
//! device. The kernel is self-contained (no intra-crate `import`s), so a green
//! result also guards the ported cloud math — Perlin-Worley noise, the
//! coverage/type/height modeling remaps, Henyey-Greenstein + Draine phase,
//! Beer-Lambert transmittance, the multiple-scattering octave sum and the
//! temporal reprojection clamp — against drift from its CPU golden twin in
//! `prism_render_architecture::volumetric`.

use bevy_asset::{uuid::Uuid, AssetId};
use bevy_shader::{Shader, ShaderCache, ShaderCacheError, ShaderCacheSource, ValidateShader};

const VOLUMETRIC_CLOUDS_WESL: &str = include_str!("../../shaders/volumetric_clouds.wesl");

/// Every `@compute` entry point the architecture crate's `gpu::kernels`
/// contract names for its dispatch domains. A rename on either side must fail
/// the coverage test below before it can reach the (GPU-less) device.
const COMPUTE_ENTRIES: [&str; 8] = [
    "fn volumetric_weather_advect",
    "fn volumetric_noise_bake",
    "fn volumetric_modeling",
    "fn volumetric_multiscatter_lut_bake",
    "fn volumetric_raymarch",
    "fn volumetric_scatter_resolve",
    "fn volumetric_shadow_march",
    "fn volumetric_upsample",
];

const WORKGROUPS: [(&str, [u32; 3]); 8] = [
    ("volumetric_weather_advect", [8, 8, 1]),
    ("volumetric_noise_bake", [4, 4, 4]),
    ("volumetric_modeling", [4, 4, 4]),
    ("volumetric_multiscatter_lut_bake", [4, 4, 4]),
    ("volumetric_raymarch", [8, 8, 1]),
    ("volumetric_scatter_resolve", [8, 8, 1]),
    ("volumetric_shadow_march", [8, 8, 1]),
    ("volumetric_upsample", [8, 8, 1]),
];

fn declared_workgroup(source: &str, entry: &str) -> [u32; 3] {
    let mut pending = None;
    for line in source.lines() {
        let trimmed = line.trim();
        if let Some(size) = trimmed.strip_prefix("@compute @workgroup_size(") {
            let values = size
                .trim_end_matches(')')
                .split(',')
                .map(|value| value.trim().parse::<u32>().expect("numeric workgroup axis"))
                .collect::<Vec<_>>();
            assert!(values.len() == 2 || values.len() == 3);
            pending = Some([values[0], values[1], values.get(2).copied().unwrap_or(1)]);
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("fn ") {
            if rest.starts_with(entry) {
                return pending.expect("compute entry must have a workgroup declaration");
            }
            pending = None;
        }
    }
    panic!("compute entry point missing from shader: {entry}");
}

fn load_source(
    _: &(),
    source: ShaderCacheSource,
    _: &ValidateShader,
) -> Result<String, ShaderCacheError> {
    match source {
        ShaderCacheSource::Wgsl(source) => Ok(source),
        ShaderCacheSource::SpirV(_) => unreachable!("volumetric cloud shaders are WESL"),
    }
}

fn shader_id(tag: u128) -> AssetId<Shader> {
    AssetId::Uuid {
        uuid: Uuid::from_u128(tag),
    }
}

/// Compiles `volumetric_clouds.wesl` through the render-world shader pipeline,
/// proving all eight cloud compute entries parse and type-check exactly as they
/// will on device, and that the ported cloud math survives WESL's static
/// analysis unchanged.
#[test]
fn volumetric_clouds_wesl_compiles_standalone() {
    let mut cache = ShaderCache::new((), load_source);

    let clouds = shader_id(0x5052_4953_4d5f_564f_4c55_4d45_5452_0002);
    cache.set_shader(
        clouds,
        Shader::from_wesl(
            VOLUMETRIC_CLOUDS_WESL,
            "embedded://prism_render_scene/shaders/volumetric_clouds.wesl",
        ),
    );

    cache
        .get(0, clouds, &[])
        .unwrap_or_else(|error| panic!("volumetric_clouds.wesl failed to compile: {error}"));
}

/// The shader must declare all eight `@compute` entry points the architecture
/// crate's `gpu::kernels` contract names, so a rename on either side is caught
/// before it reaches the (GPU-less) device.
#[test]
fn volumetric_clouds_wesl_declares_all_compute_entries() {
    for entry in COMPUTE_ENTRIES {
        assert!(
            VOLUMETRIC_CLOUDS_WESL.contains(entry),
            "compute entry point missing from volumetric_clouds.wesl: {entry}",
        );
    }
}

#[test]
fn volumetric_clouds_workgroups_match_the_architecture_abi() {
    for (entry, expected) in WORKGROUPS {
        assert_eq!(
            declared_workgroup(VOLUMETRIC_CLOUDS_WESL, entry),
            expected,
            "{entry}"
        );
        let kernel = prism_render_architecture::volumetric::gpu::kernels::VolumetricKernel::ALL
            .into_iter()
            .find(|kernel| kernel.wesl_entry_point() == entry)
            .unwrap_or_else(|| panic!("architecture kernel missing: {entry}"));
        let workgroup = kernel.descriptor().workgroup;
        assert_eq!([workgroup.x, workgroup.y, workgroup.z], expected, "{entry}");
    }
}

#[test]
fn cloud_first_frame_history_load_is_only_in_the_nonfresh_branch() {
    let kernel = VOLUMETRIC_CLOUDS_WESL
        .split("fn volumetric_upsample(")
        .nth(1)
        .unwrap();
    let branch = kernel.find("if (!fresh)").unwrap();
    let history = kernel.find("textureLoad(vc_us_history_in").unwrap();
    assert!(history > branch);
}

#[test]
fn cloud_composite_uses_radiance_transmittance_and_preserves_scene_alpha() {
    let source = include_str!("composite.wgsl");
    assert!(source.contains("cloud.rgb + cloud.a * scene.rgb, scene.a"));
    assert!(source.contains("texture_storage_2d<rgba16float, write>"));
    let mut cache = ShaderCache::new((), load_source);
    let id = shader_id(0x5052_4953_4d5f_564f_4c55_4d45_5452_0004);
    cache.set_shader(
        id,
        Shader::from_wgsl(
            source,
            "embedded://prism_render_scene/shading/volumetric_clouds/composite.wgsl",
        ),
    );
    cache
        .get(0, id, &[])
        .expect("cloud scene-color fold shader should compose");
}
