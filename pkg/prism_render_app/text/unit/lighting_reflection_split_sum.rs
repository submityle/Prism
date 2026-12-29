use super::*;

use prism_render_architecture::lighting::contract::RecipeId;
use prism_render_architecture::lighting::recipe_backend::{
    execute_probe_split_sum, PrefilteredEnvironmentCube, ProbeSplitSumWork,
};
use prism_render_architecture::particle::env_brdf_split_sum::{
    prefilter_mip_lod, DfgLut, EnvBrdfTerms,
};
use prism_render_architecture::particle::ggx_energy_compensation::{
    average_albedo as oracle_average_albedo, average_fresnel as oracle_average_fresnel,
    multiscatter_directional_albedo, multiscatter_fresnel_scale, single_scatter_directional_albedo,
};

use super::composite::{
    mirror, ReflectionUniforms, REFLECTION_FLAG_DFG, REFLECTION_FLAG_ENVIRONMENT,
    REFLECTION_FLAG_MULTISCATTER, REFLECTION_SAMPLING_WGSL,
};
use super::env::{EnvironmentUploadError, IrradianceCube};

/// Perceptual roughness values that straddle every regime of the fits: mirror,
/// the `alpha` knee, and the fully rough endpoint.
const ROUGHNESS_GRID: [f32; 9] = [0.0, 0.08, 0.15, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0];

/// View cosines from grazing to head-on, plus the clamped out-of-range probes.
const COSINE_GRID: [f32; 9] = [-0.5, 0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0, 1.5];

/// Reflectance-at-normal-incidence values covering dielectrics and metals.
const F0_GRID: [f32; 7] = [-0.25, 0.0, 0.04, 0.2, 0.5, 0.9, 1.25];

/// The oracle's `normalize3`, restated so the test can predict the `NoV` the
/// reference computes from the same inputs.
fn normalize_oracle_style(value: [f32; 3]) -> [f32; 3] {
    let length_squared = dot3(value, value);
    if !length_squared.is_finite() || length_squared <= f32::MIN_POSITIVE {
        [0.0; 3]
    } else {
        let inverse = 1.0 / length_squared.sqrt();
        [value[0] * inverse, value[1] * inverse, value[2] * inverse]
    }
}

/// Dot product of two `[f32; 3]` vectors.
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The hardware cube convention, copied from `recipe_backend.rs:525`.
///
/// The test states the convention independently of `env.rs` so a divergence
/// between the two face maps shows up as a value mismatch rather than both
/// sides agreeing on the same error.
fn test_face_direction(face: usize, u: f32, v: f32) -> [f32; 3] {
    match face {
        0 => [1.0, -v, -u],
        1 => [-1.0, -v, u],
        2 => [u, 1.0, v],
        3 => [u, -1.0, -v],
        4 => [u, -v, 1.0],
        _ => [-u, -v, -1.0],
    }
}

/// A smooth, strictly positive environment whose radiance varies with the face
/// and with the in-face coordinates.
fn gradient_faces(edge: u32) -> [Vec<[f32; 3]>; 6] {
    let texel_count = (edge * edge) as usize;
    core::array::from_fn(|face| {
        (0..texel_count)
            .map(|index| {
                let x = (index as u32 % edge) as f32 / edge as f32;
                let y = (index as u32 / edge) as f32 / edge as f32;
                let face_scale = face as f32 * 0.05;
                [
                    0.20 + 0.50 * x + face_scale,
                    0.30 + 0.40 * y,
                    0.25 + 0.35 * (1.0 - x) + face_scale,
                ]
            })
            .collect()
    })
}

/// Recovers `E(N)/π` from the oracle's multiple-scattering term.
///
/// `multiple_scatter[c] = E(N)/π[c] · F_ms · (1 - E_ss)`, and the trailing
/// factor is a known scalar for the fixed `NoV`, roughness and `F0` used here,
/// so dividing it out recovers the irradiance the reference integrated. This is
/// the only way to reach `cosine_irradiance_over_pi` from outside the
/// architecture crate, where it is private.
fn reference_irradiance(cube: &PrefilteredEnvironmentCube, raw_normal: [f32; 3]) -> [f32; 3] {
    let output = execute_probe_split_sum(
        RecipeId::ProbeSplitSum,
        ProbeSplitSumWork {
            environment: cube,
            dfg: None,
            normal: raw_normal,
            view_direction: raw_normal,
            f0: [1.0; 3],
            roughness: 1.0,
        },
    )
    .expect("the oracle accepts a finite non-negative environment");
    let normal = normalize_oracle_style(raw_normal);
    let no_v = dot3(normal, normal).clamp(0.0, 1.0);
    let albedo = multiscatter_directional_albedo(no_v, 1.0, 1.0);
    assert!(
        albedo > 0.0,
        "the multiple-scattering albedo must stay positive for NoV {no_v}"
    );
    [
        output.multiple_scatter[0] / albedo,
        output.multiple_scatter[1] / albedo,
        output.multiple_scatter[2] / albedo,
    ]
}

#[test]
fn mirror_single_scatter_albedo_matches_the_energy_oracle() {
    for roughness in ROUGHNESS_GRID {
        for mu in COSINE_GRID {
            let expected = single_scatter_directional_albedo(mu, roughness);
            let actual = mirror::single_scatter_albedo(mu, roughness);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "E_ss drifted at mu={mu}, roughness={roughness}: mirror {actual} vs oracle {expected}"
            );
        }
    }
}

#[test]
fn mirror_average_albedo_matches_the_energy_oracle() {
    for roughness in ROUGHNESS_GRID {
        let expected = oracle_average_albedo(roughness);
        let actual = mirror::average_albedo(roughness);
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "E_avg drifted at roughness={roughness}: mirror {actual} vs oracle {expected}"
        );
    }
    for out_of_range in [-0.75_f32, 2.0] {
        assert_eq!(
            mirror::average_albedo(out_of_range).to_bits(),
            oracle_average_albedo(out_of_range).to_bits(),
            "E_avg clamping drifted at roughness={out_of_range}"
        );
    }
}

#[test]
fn mirror_average_fresnel_matches_the_energy_oracle() {
    for f0 in F0_GRID {
        let expected = oracle_average_fresnel(f0);
        let actual = mirror::average_fresnel(f0);
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "F_avg drifted at f0={f0}: mirror {actual} vs oracle {expected}"
        );
    }
}

#[test]
fn mirror_fresnel_energy_scale_matches_the_energy_oracle() {
    for energy in COSINE_GRID {
        for fresnel in F0_GRID {
            let expected = multiscatter_fresnel_scale(energy, fresnel);
            let actual = mirror::fresnel_energy_scale(energy, fresnel);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "F_ms drifted at E_avg={energy}, F_avg={fresnel}: mirror {actual} vs oracle {expected}"
            );
        }
    }
}

#[test]
fn mirror_multiscatter_albedo_matches_the_energy_oracle() {
    for roughness in ROUGHNESS_GRID {
        for mu in COSINE_GRID {
            for f0 in F0_GRID {
                let expected = multiscatter_directional_albedo(mu, roughness, f0);
                let actual = mirror::multiscatter_albedo(mu, roughness, f0);
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "the multiple-scattering albedo drifted at mu={mu}, roughness={roughness}, f0={f0}: mirror {actual} vs oracle {expected}"
                );
            }
        }
    }
}

#[test]
fn mirror_mip_lod_matches_the_roughness_mapping() {
    for mip_count in [0_u32, 1, 2, 5, REFLECTION_ENV_MIP_COUNT] {
        for roughness in ROUGHNESS_GRID {
            let expected = prefilter_mip_lod(roughness, mip_count as usize);
            let actual = mirror::mip_lod(roughness, mip_count);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "the roughness-to-lod mapping drifted at roughness={roughness}, mip_count={mip_count}"
            );
        }
    }
    for out_of_range in [-0.75_f32, 2.0] {
        assert_eq!(
            mirror::mip_lod(out_of_range, REFLECTION_ENV_MIP_COUNT).to_bits(),
            prefilter_mip_lod(out_of_range, REFLECTION_ENV_MIP_COUNT as usize).to_bits(),
            "the roughness clamp drifted at roughness={out_of_range}"
        );
    }
    assert_eq!(
        mirror::mip_lod(1.0, REFLECTION_ENV_MIP_COUNT),
        (REFLECTION_ENV_MIP_COUNT - 1) as f32,
        "fully rough must select the coarsest uploaded level"
    );
}

#[test]
fn mirror_dfg_lattice_matches_the_lut_sample() {
    let size = REFLECTION_DFG_SIZE as usize;
    let texel = |ix: usize, iy: usize| {
        let x = ix as f32;
        let y = iy as f32;
        EnvBrdfTerms::new(
            0.25 + 0.5 * x + 0.125 * y,
            0.75 - 0.25 * x + 0.031_25 * y * y,
        )
    };
    let data: Vec<EnvBrdfTerms> = (0..size * size)
        .map(|index| texel(index % size, index / size))
        .collect();
    let lut = DfgLut::new(size, data).expect("a 32x32 table is valid");
    for roughness in ROUGHNESS_GRID {
        for no_v in COSINE_GRID {
            let expected = lut.sample(no_v, roughness);
            let (ix0, iy0, ix1, iy1, tx, ty) = mirror::dfg_lattice(no_v, roughness, size);
            let corner00 = lut.texel(ix0, iy0);
            let corner10 = lut.texel(ix1, iy0);
            let corner01 = lut.texel(ix0, iy1);
            let corner11 = lut.texel(ix1, iy1);
            let scale = mirror::bilerp(
                corner00.scale,
                corner10.scale,
                corner01.scale,
                corner11.scale,
                tx,
                ty,
            );
            let bias = mirror::bilerp(
                corner00.bias,
                corner10.bias,
                corner01.bias,
                corner11.bias,
                tx,
                ty,
            );
            assert_eq!(
                scale.to_bits(),
                expected.scale.to_bits(),
                "the DFG scale lattice drifted at NoV={no_v}, roughness={roughness}"
            );
            assert_eq!(
                bias.to_bits(),
                expected.bias.to_bits(),
                "the DFG bias lattice drifted at NoV={no_v}, roughness={roughness}"
            );
        }
    }
}

#[test]
fn irradiance_projection_reproduces_the_reference_convolution() {
    let source_edge = 8;
    let output_edge = 6;
    let faces = gradient_faces(source_edge);
    let cube = PrefilteredEnvironmentCube::new(vec![(source_edge as usize, faces.clone())])
        .expect("the gradient environment is finite and non-negative");
    let baked = IrradianceCube::project(output_edge, source_edge, &faces)
        .expect("the gradient environment bakes");
    let mut worst = 0.0_f32;
    for face in 0..6 {
        for y in 0..output_edge {
            for x in 0..output_edge {
                let u = 2.0 * (x as f32 + 0.5) / output_edge as f32 - 1.0;
                let v = 2.0 * (y as f32 + 0.5) / output_edge as f32 - 1.0;
                let raw_normal = test_face_direction(face, u, v);
                let expected = reference_irradiance(&cube, raw_normal);
                let actual = baked.texel(face, x, y);
                for channel in 0..3 {
                    let error = (actual[channel] - expected[channel]).abs()
                        / expected[channel].abs().max(1.0);
                    worst = worst.max(error);
                    assert!(
                        error <= 1.0e-4,
                        "baked irradiance drifted at face {face} texel ({x}, {y}) channel {channel}: \
                         baked {} vs oracle {} (worst relative error {worst})",
                        actual[channel],
                        expected[channel]
                    );
                }
            }
        }
    }
    assert!(
        worst <= 1.0e-4,
        "the whole bake must stay inside the oracle tolerance, worst relative error {worst}"
    );
}

#[test]
fn irradiance_projection_preserves_a_constant_environment() {
    let edge = 4;
    let radiance = 0.25;
    let texel_count = (edge * edge) as usize;
    let faces: [Vec<[f32; 3]>; 6] = core::array::from_fn(|_| vec![[radiance; 3]; texel_count]);
    let baked = IrradianceCube::project(edge, edge, &faces).expect("a constant environment bakes");
    for face in 0..6 {
        for y in 0..edge {
            for x in 0..edge {
                let texel = baked.texel(face, x, y);
                for channel in 0..3 {
                    assert!(
                        (texel[channel] - radiance).abs() <= 1.0e-6,
                        "a constant environment must convolve to itself, got {texel:?} at face {face} texel ({x}, {y})"
                    );
                }
            }
        }
    }
    let sampled = baked.sample([0.0, 0.0, 1.0]);
    for channel in 0..3 {
        assert!(
            (sampled[channel] - radiance).abs() <= 1.0e-6,
            "sampling a constant cube must return the constant, got {sampled:?}"
        );
    }
}

#[test]
fn irradiance_cube_selects_faces_by_the_hardware_axis_convention() {
    // A thirty-two texel face is dense enough that the discrete cosine sum is
    // within a thousandth of the analytic value, so the face convention can be
    // checked against real numbers instead of a coarse-grid artefact.
    let edge = 32;
    let texel_count = (edge * edge) as usize;
    // Only the `+X` face carries radiance.
    let faces: [Vec<[f32; 3]>; 6] = core::array::from_fn(|face| {
        let value = if face == 0 { 1.0 } else { 0.0 };
        vec![[value; 3]; texel_count]
    });
    let baked = IrradianceCube::project(edge, edge, &faces).expect("the masked environment bakes");
    let cube =
        PrefilteredEnvironmentCube::new(vec![(edge as usize, faces.clone())]).expect("valid mask");
    let expected_head_on = reference_irradiance(&cube, [1.0, 0.0, 0.0]);
    let head_on = baked.sample([1.0, 0.0, 0.0]);
    // `(1/pi) * integral over the +X face of cos(theta) d omega`
    // = 1.7408396... / pi = 0.5541264..., the independent analytic anchor.
    const ANALYTIC_HEAD_ON: f32 = 0.554_126_5;
    for channel in 0..3 {
        assert!(
            (head_on[channel] - expected_head_on[channel]).abs() <= 5.0e-4,
            "looking down +X must reproduce the whole +X face: baked {head_on:?} vs oracle {expected_head_on:?}"
        );
        assert!(
            (head_on[channel] - ANALYTIC_HEAD_ON).abs() <= 2.0e-3,
            "the bake must land on the analytic cosine lobe of one cube face, got {head_on:?}"
        );
        assert!(
            head_on[channel] < 0.75,
            "one face never covers the whole cosine-weighted hemisphere, got {head_on:?}"
        );
    }
    assert_eq!(
        baked.sample([-1.0, 0.0, 0.0]),
        [0.0; 3],
        "no +X texel faces -X, so the irradiance there must be exactly zero"
    );
    let sideways = baked.sample([0.0, 0.0, 1.0]);
    for channel in 0..3 {
        assert!(
            sideways[channel] > 0.0 && sideways[channel] < head_on[channel],
            "+Z sees exactly half of the +X face, so the irradiance must be strictly interior, got {sideways:?}"
        );
    }
    assert_eq!(
        baked.sample([0.0, 0.0, 0.0]),
        [0.0; 3],
        "a degenerate normal must not sample a face"
    );
}

#[test]
fn reflection_uniforms_pack_a_sixteen_byte_block() {
    assert_eq!(
        core::mem::size_of::<ReflectionUniforms>(),
        REFLECTION_UNIFORM_BYTES as usize,
        "the uniform block must match the WGSL std140 size"
    );
    let absent = ReflectionUniforms::absent();
    assert_eq!(
        absent.flags, 0,
        "an absent environment must clear every flag"
    );
    assert_eq!(absent.to_bytes(), [0_u8; 16]);

    let uploaded =
        ReflectionUniforms::uploaded(REFLECTION_ENV_MIP_COUNT, REFLECTION_IRRADIANCE_EDGE);
    assert_eq!(
        uploaded.flags,
        REFLECTION_FLAG_ENVIRONMENT | REFLECTION_FLAG_MULTISCATTER | REFLECTION_FLAG_DFG,
        "a fully uploaded environment must enable every term"
    );
    assert_eq!(
        uploaded.lod_bias, 0.0,
        "the reserved lod bias must stay zero or the roughness mapping drifts"
    );
    let bytes = uploaded.to_bytes();
    assert_eq!(
        &bytes[0..4],
        &REFLECTION_ENV_MIP_COUNT.to_le_bytes(),
        "mip_count must be little-endian at offset 0"
    );
    assert_eq!(
        &bytes[4..8],
        &REFLECTION_IRRADIANCE_EDGE.to_le_bytes(),
        "irradiance_edge must be little-endian at offset 4"
    );
    assert_eq!(
        &bytes[8..12],
        &uploaded.flags.to_le_bytes(),
        "flags must be little-endian at offset 8"
    );
}

#[test]
fn environment_projection_rejects_malformed_input() {
    let valid: [Vec<[f32; 3]>; 6] = core::array::from_fn(|_| vec![[0.5; 3]; 4]);
    assert_eq!(
        IrradianceCube::project(0, 2, &valid),
        Err(EnvironmentUploadError::InvalidEdge { edge: 0 }),
        "a zero face edge must be rejected"
    );
    assert_eq!(
        IrradianceCube::zero(0),
        Err(EnvironmentUploadError::InvalidEdge { edge: 0 }),
        "an all-zero cube still needs a usable edge"
    );

    let mut short: [Vec<[f32; 3]>; 6] = core::array::from_fn(|_| vec![[0.5; 3]; 4]);
    short[3].pop();
    assert_eq!(
        IrradianceCube::project(2, 2, &short),
        Err(EnvironmentUploadError::FaceLength {
            face: 3,
            expected: 4,
            actual: 3,
        }),
        "a face with the wrong texel count must be rejected"
    );

    let mut not_finite: [Vec<[f32; 3]>; 6] = core::array::from_fn(|_| vec![[0.5; 3]; 4]);
    not_finite[1][2] = [0.5, f32::NAN, 0.5];
    assert_eq!(
        IrradianceCube::project(2, 2, &not_finite),
        Err(EnvironmentUploadError::NonFiniteRadiance { face: 1, index: 2 }),
        "a non-finite source texel must be rejected"
    );

    let mut negative: [Vec<[f32; 3]>; 6] = core::array::from_fn(|_| vec![[0.5; 3]; 4]);
    negative[5][0] = [-0.25, 0.5, 0.5];
    assert_eq!(
        IrradianceCube::project(2, 2, &negative),
        Err(EnvironmentUploadError::NegativeRadiance { face: 5, index: 0 }),
        "a negative source texel must be rejected"
    );
}

#[test]
fn reflection_wgsl_declares_the_bindings_and_constants_it_mirrors() {
    // Bindings are built from the module constants, so moving a binding without
    // moving the shader fails here instead of at pipeline creation.
    let bindings = [
        (
            ENV_CUBE_BINDING,
            "var reflection_environment_cube: texture_cube<f32>;",
        ),
        (
            IRRADIANCE_CUBE_BINDING,
            "var reflection_irradiance_cube: texture_cube<f32>;",
        ),
        (
            ENV_SAMPLER_BINDING,
            "var reflection_environment_sampler: sampler;",
        ),
        (DFG_LUT_BINDING, "var reflection_dfg_lut: texture_2d<f32>;"),
        (
            REFLECTION_UNIFORM_BINDING,
            "var<uniform> reflection_uniforms: ReflectionUniforms;",
        ),
    ];
    for (binding, declaration) in bindings {
        let expected = format!("@group(0) @binding({binding}) {declaration}");
        assert!(
            REFLECTION_SAMPLING_WGSL.contains(&expected),
            "the shader snippet must declare `{expected}`"
        );
    }

    let scalars = [
        "const REFLECTION_DEFICIT_BASE: f32 = 0.35;",
        "const REFLECTION_DEFICIT_GRAZING: f32 = 0.25;",
        "const REFLECTION_MIN_DENOM: f32 = 1.0e-6;",
        "const REFLECTION_FRESNEL_TAIL: f32 = 21.0;",
        "const REFLECTION_FLAG_ENVIRONMENT: u32 = 1u;",
        "const REFLECTION_FLAG_MULTISCATTER: u32 = 2u;",
        "const REFLECTION_FLAG_DFG: u32 = 4u;",
    ];
    for literal in scalars {
        assert!(
            REFLECTION_SAMPLING_WGSL.contains(literal),
            "the shader snippet must pin `{literal}`"
        );
    }
    assert!(
        REFLECTION_SAMPLING_WGSL.contains("fn composite_environment_reflection("),
        "the snippet must export the reflection lane helper"
    );
    assert!(
        REFLECTION_SAMPLING_WGSL.contains("reflection_bilerp("),
        "the DFG fetch must use the same bilinear form as the oracle"
    );
    assert_eq!(
        REFLECTION_ENV_MIP_COUNT,
        mirror::mip_lod(1.0, REFLECTION_ENV_MIP_COUNT) as u32 + 1,
        "the roughness endpoint must land on the last uploaded level"
    );
}
