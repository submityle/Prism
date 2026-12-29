// CPU gates for [`super::bake`]: chain shape, white furnace, upload geometry.
//
// These are the parts of the reflection lane that can be wrong without a GPU:
// a mis-sized mip chain, a `DFG` table whose `scale + bias` is not the
// single-scatter energy (which makes the white furnace read dark or bright),
// and a bake that silently disagrees with the fixed `128`/`8`/`16`/`32` upload
// allocation. The GPU readback gate lives in
// `text/unit/lighting_reflection_gpu.rs`.

use super::bake::{BakedEnvironment, DfgTable, EnvironmentBakeError, PrefilteredLevel};
use super::env::{EnvironmentUploadError, IrradianceCube};
use super::{
    REFLECTION_DFG_SIZE, REFLECTION_ENV_CUBE_EDGE, REFLECTION_ENV_MIP_COUNT,
    REFLECTION_IRRADIANCE_EDGE,
};
use prism_render_architecture::particle::ggx_energy_compensation::single_scatter_directional_albedo;

/// The furnace identity: `scale + bias == E_ss` at every lattice texel.
///
/// This is the CPU half of acceptance (b). If it broke, a white environment at
/// `F0 = 1` would return `E_ss * 1 + (1 - E_ss) * 1` with the *baked* `E_ss`
/// replaced by the analytic fit's energy, which is not the same curve.
#[test]
fn dfg_lattice_is_furnace_consistent() {
    let dfg = DfgTable::bake(REFLECTION_DFG_SIZE).expect("bake a production lattice");
    assert_eq!(dfg.size(), REFLECTION_DFG_SIZE);
    let last = (REFLECTION_DFG_SIZE - 1) as f32;
    for y in 0..REFLECTION_DFG_SIZE {
        let roughness = y as f32 / last;
        for x in 0..REFLECTION_DFG_SIZE {
            let no_v = x as f32 / last;
            let [scale, bias] = dfg.texel(x, y);
            let energy = single_scatter_directional_albedo(no_v, roughness).clamp(0.0, 1.0);
            assert!(
                ((scale + bias) - energy).abs() <= 1.0e-6,
                "scale + bias at NoV={no_v} roughness={roughness} is {}, expected {energy}",
                scale + bias
            );
            assert!(bias >= 0.0 && scale >= 0.0, "the lattice is non-negative");
        }
    }
}

/// `DfgTable::sample` must agree with the lattice corners and clamp out of range.
#[test]
fn dfg_sample_mirrors_the_lattice_lattice_convention() {
    let dfg = DfgTable::bake(REFLECTION_DFG_SIZE).expect("bake a production lattice");
    assert_eq!(dfg.sample(0.0, 0.0), dfg.texel(0, 0));
    assert_eq!(
        dfg.sample(1.0, 1.0),
        dfg.texel(REFLECTION_DFG_SIZE - 1, REFLECTION_DFG_SIZE - 1)
    );
    assert_eq!(dfg.sample(-3.0, 4.0), dfg.texel(0, REFLECTION_DFG_SIZE - 1));
    let bytes = dfg.to_rg16f_bytes();
    assert_eq!(
        bytes.len(),
        REFLECTION_DFG_SIZE as usize * REFLECTION_DFG_SIZE as usize * 4,
        "Rg16Float packs two f16 channels per texel"
    );
}

/// A constant radiance cube keeps its value through the whole box chain, and the
/// chain has exactly the production geometry.
#[test]
fn uniform_chain_preserves_energy_and_shape() {
    let environment = BakedEnvironment::uniform([0.25, 0.5, 0.75]).expect("bake a uniform cube");
    assert_eq!(environment.mip_count(), REFLECTION_ENV_MIP_COUNT);
    assert_eq!(
        environment.levels()[0].edge(),
        REFLECTION_ENV_CUBE_EDGE,
        "the chain starts at the upload allocation"
    );
    for (index, level) in environment.levels().iter().enumerate() {
        let edge = level.edge();
        for (face, texels) in level.faces().iter().enumerate() {
            assert_eq!(texels.len(), edge as usize * edge as usize);
            for (texel_index, texel) in texels.iter().enumerate() {
                assert_eq!(
                    *texel,
                    [0.25, 0.5, 0.75],
                    "box filtering must preserve constant radiance (level {index}, face {face}, texel {texel_index})"
                );
            }
        }
    }
    assert_eq!(
        environment.levels().last().map(PrefilteredLevel::edge),
        Some(1)
    );
    assert!(environment.matches_upload_geometry());
}

/// A cosine-convolved constant environment is exactly the constant: the
/// projection normalises by its own solid-angle weights.
#[test]
fn uniform_irradiance_is_the_constant() {
    let environment = BakedEnvironment::uniform([0.25, 0.5, 0.75]).expect("bake a uniform cube");
    let irradiance = environment.irradiance();
    assert_eq!(irradiance.edge(), REFLECTION_IRRADIANCE_EDGE);
    for (face, texels) in irradiance.faces().iter().enumerate() {
        for (index, texel) in texels.iter().enumerate() {
            for channel in 0..3 {
                let expected = [0.25, 0.5, 0.75][channel];
                assert!(
                    (texel[channel] - expected).abs() <= 1.0e-5,
                    "irradiance face {face} texel {index} channel {channel} is {}, expected {expected}",
                    texel[channel]
                );
            }
        }
    }
}

/// A bake at the wrong geometry is rejected by the upload admission, not resized
/// into the fixed textures.
#[test]
fn a_non_production_bake_is_rejected() {
    let edge = 8;
    let texels = (edge * edge) as usize;
    let faces: [Vec<[f32; 3]>; 6] = core::array::from_fn(|_| vec![[1.0; 3]; texels]);
    let environment =
        BakedEnvironment::from_radiance_cube(edge, faces, 4, 4).expect("a small test bake");
    assert!(
        !environment.matches_upload_geometry(),
        "8/4/4 is a test geometry, not the production upload allocation"
    );
}

/// The validation surface: zero edge, non-halving chain, and a lattice below
/// two texels all fail with a structured reason.
#[test]
fn invalid_bakes_report_structured_errors() {
    assert_eq!(
        PrefilteredLevel::new(0, core::array::from_fn(|_| Vec::new())).unwrap_err(),
        EnvironmentBakeError::Upload(EnvironmentUploadError::InvalidEdge { edge: 0 })
    );
    let texels = vec![[1.0; 3]; 16];
    let faces: [Vec<[f32; 3]>; 6] = core::array::from_fn(|_| texels.clone());
    let base = PrefilteredLevel::new(4, faces).expect("a 4x4 level");
    let small =
        PrefilteredLevel::new(1, core::array::from_fn(|_| vec![[1.0; 3]; 1])).expect("a 1x1 level");
    let dfg = DfgTable::bake(4).expect("a test lattice");
    let irradiance = IrradianceCube::zero(4).expect("a 4x4 irradiance cube");
    assert_eq!(
        BakedEnvironment::from_levels(Vec::new(), irradiance.clone(), dfg.clone()).unwrap_err(),
        EnvironmentBakeError::NoLevels
    );
    assert_eq!(
        BakedEnvironment::from_levels(vec![base, small], irradiance, dfg).unwrap_err(),
        EnvironmentBakeError::MipChain {
            level: 1,
            expected_edge: 2,
            actual_edge: 1,
        }
    );
    assert_eq!(
        DfgTable::bake(1).unwrap_err(),
        EnvironmentBakeError::DfgSize { size: 1 }
    );
    let nan =
        PrefilteredLevel::new(2, core::array::from_fn(|_| vec![[f32::NAN; 3]; 4])).unwrap_err();
    assert_eq!(
        nan,
        EnvironmentBakeError::Upload(EnvironmentUploadError::NonFiniteRadiance {
            face: 0,
            index: 0
        })
    );
}
