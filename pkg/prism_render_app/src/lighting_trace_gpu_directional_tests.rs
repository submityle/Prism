use super::*;
use prism_render_material::directional_codegen::{
    compile_bound_directional_response_body, compile_directional_optical_response_body,
    DirectionalOpticalTerminal,
};
use prism_render_material::directional_parameters::{
    DirectionalParameterBlock, DirectionalParameterLayout,
};
use prism_render_material::response_source::{
    linked_registered_response_wgsl_with_optical, OpticalResponseSource,
};
use prism_render_material::{ClosureSchemaId, GpuSurfaceParameters, OpticalGraphBuilder};
use prism_render_shading::layered::{
    CompiledLayeredResponse, LayeredShadingContext, LayeredSurfaceProvider, LayeredTerminal,
};
use prism_render_shading::{
    surface_sample_from_parameters, DirectLightSample, LobeSampleBudget, ShadingFrame,
};

#[test]
fn hardware_directional_layered_hit_evaluator_and_candidate_match_cpu_probe() {
    run_layered_probe(false, false);
}

#[test]
fn hardware_bound_layers_share_one_program_across_independent_hit_materials() {
    run_layered_probe(true, false);
}

#[test]
fn hardware_bound_layers_consume_independent_texture_and_normal_resources() {
    run_layered_probe(true, true);
}

fn run_layered_probe(bound: bool, textured: bool) {
    let mut sources = Vec::new();
    let mut expected = Vec::new();
    let mut blocks = Vec::new();
    for (i, tilted) in [false, true].into_iter().enumerate() {
        let schema = ClosureSchemaId::new(71);
        let mut b = OpticalGraphBuilder::new();
        let a = b.surface_with_content_hash(schema, 1).unwrap();
        let z = b.surface_with_content_hash(schema, 2).unwrap();
        let boundary = b.interface(1.0, 1.2).unwrap();
        let medium = b.medium([0.1, 0.3, 0.7], 0.5).unwrap();
        let root = b.layer(a, z, boundary, medium).unwrap();
        let program = b.finish(root, Default::default()).unwrap();
        let mut top = DirectionalOpticalTerminal::new(
            GpuSurfaceParameters {
                base_color: [0.32, 0.24, 0.12, 1.0],
                specular_roughness: if tilted { 0.45 } else { 0.18 },
                base_weight: 0.2,
                ..Default::default()
            },
            [0.7; 3],
        )
        .unwrap();
        if tilted {
            top.normal = [0.6, 0.0, 0.8];
        }
        let bottom = DirectionalOpticalTerminal::new(
            GpuSurfaceParameters {
                base_color: [0.17, 0.38, 0.71, 1.0],
                base_metalness: 1.0,
                specular_roughness: 0.6,
                anisotropy: 0.35,
                emission_color: [0.2, 0.1, 0.3, 1.0],
                emission_luminance: 0.5,
                ..Default::default()
            },
            [0.0; 3],
        )
        .unwrap();
        let resolver = |s, h| {
            if s == schema {
                match h {
                    1 => Some(top),
                    2 => Some(bottom),
                    _ => None,
                }
            } else {
                None
            }
        };
        if bound {
            let layout = Arc::new(DirectionalParameterLayout::compile(&program).unwrap());
            if i == 0 {
                sources.push(OpticalResponseSource::new(
                    0,
                    compile_bound_directional_response_body(&program, &layout).unwrap(),
                ));
            }
            let mut block = DirectionalParameterBlock::new(layout, vec![top, bottom]).unwrap();
            if textured {
                block.set_texture_partition(0, &[2, 2]).unwrap();
            }
            blocks.push(block);
        } else {
            let source = compile_directional_optical_response_body(&program, &resolver).unwrap();
            sources.push(OpticalResponseSource::new(i as u32, source));
        }
        struct Provider([DirectionalOpticalTerminal; 2], bool);
        impl LayeredSurfaceProvider for Provider {
            fn terminal(
                &self,
                _: ClosureSchemaId,
                hash: u64,
                _: &LayeredShadingContext,
            ) -> Option<LayeredTerminal> {
                let t = *self.0.get(hash.checked_sub(1)? as usize)?;
                let mut surface = surface_sample_from_parameters(&t.parameters);
                let mut normal = t.normal;
                if self.1 {
                    let texels = texture_probe_texels();
                    let index = if hash == 1 { 0 } else { 2 };
                    for c in 0..3 {
                        surface.base_color[c] *= prism_render_shading::srgb_channel_to_linear(
                            f32::from(texels[index][c]) / 255.0,
                        );
                    }
                    normal = texture_probe_normal(t.normal, [1.0, 0.0, 0.0], texels[index + 1]);
                }
                Some(LayeredTerminal {
                    surface,
                    normal,
                    tangent: [1.0, 0.0, 0.0],
                    beam_transmittance: t.beam_transmittance,
                })
            }
            fn parameter_blend(
                &self,
                _: &prism_render_material::OpticalProgram,
                _: prism_render_material::OpticalNodeId,
                _: &LayeredShadingContext,
            ) -> Option<LayeredTerminal> {
                None
            }
        }
        let cpu = CompiledLayeredResponse::compile(program).unwrap();
        let mut workspace = cpu.workspace();
        let context = LayeredShadingContext {
            position: [i as f32 * 3.0, 0.0, -1.0],
            geometry_normal: [0.0, 0.0, 1.0],
            frame: ShadingFrame {
                normal: [0.0, 0.0, 1.0],
                view: [0.0, 0.0, 1.0],
                tangent: [1.0, 0.0, 0.0],
                bitangent: [0.0, 1.0, 0.0],
            },
            uv: [0.25, 0.5],
            uv_footprint: None,
            uv_footprint_area: None,
        };
        cpu.prepare(&mut workspace, &Provider([top, bottom], textured), &context)
            .unwrap();
        expected.push(
            cpu.integrate_direct_samples(
                &mut workspace,
                [DirectLightSample {
                    direction: [0.0, 0.0, 1.0],
                    illuminance: [1.0; 3],
                    visibility: 1.0,
                }],
                1,
                &LobeSampleBudget::default(),
            )
            .unwrap()
            .radiance(),
        );
    }
    // No registered single-surface body is installed. A successful evaluation
    // proves the directional path skips the invalid compatibility arm.
    let link = linked_registered_response_wgsl_with_optical(&[], &sources);
    let texels = texture_probe_texels();
    run_hardware_material_evaluator_texture_probe(
        GpuSurfaceParameters::default(),
        0,
        link,
        &expected,
        true,
        if bound { Some(&blocks) } else { None },
        if textured { Some(&texels) } else { None },
    );
}

fn texture_probe_texels() -> [[u8; 4]; 4] {
    [
        [128, 170, 80, 255],
        [191, 128, 238, 255],
        [90, 210, 240, 255],
        [128, 166, 249, 255],
    ]
}
fn texture_probe_normal(n: [f32; 3], t: [f32; 3], texel: [u8; 4]) -> [f32; 3] {
    let normalize = |v: [f32; 3]| {
        let len = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.map(|x| x / len)
    };
    let n = normalize(n);
    let d = (0..3).map(|c| t[c] * n[c]).sum::<f32>();
    let t = normalize(core::array::from_fn(|c| t[c] - d * n[c]));
    let b = [
        n[1] * t[2] - n[2] * t[1],
        n[2] * t[0] - n[0] * t[2],
        n[0] * t[1] - n[1] * t[0],
    ];
    let map = normalize(core::array::from_fn(|c| {
        f32::from(texel[c]) / 255.0 * 2.0 - 1.0
    }));
    normalize(core::array::from_fn(|c| {
        t[c] * map[0] + b[c] * map[1] + n[c] * map[2]
    }))
}
