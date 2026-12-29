use super::*;
mod parameter_blend_oracle {
    include!("parameter_blend_oracle.rs");
}
use prism_render_material::directional_codegen::{
    compile_bound_directional_coverage_body, compile_bound_directional_response_body,
    compile_directional_optical_coverage_body, compile_directional_optical_response_body,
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
use prism_render_shading::{DirectLightSample, LobeSampleBudget, ShadingFrame};

#[test]
fn hardware_directional_layered_hit_evaluator_and_candidate_match_cpu_probe() {
    run_layered_probe(false, false, false, false, false);
}

#[test]
fn hardware_bound_layers_share_one_program_across_independent_hit_materials() {
    run_layered_probe(true, false, false, false, false);
}

#[test]
fn hardware_bound_layers_consume_independent_texture_and_normal_resources() {
    run_layered_probe(true, true, false, false, false);
}

// Real independent BVH hits share one program, while physical source values,
// terminal parameters and sampled layer resources all remain material-local.
#[test]
fn hardware_bound_optical_inputs_and_textures_are_independent_across_hits() {
    run_layered_probe(true, true, true, false, false);
}

#[test]
fn hardware_bound_optical_inputs_match_cpu_for_independent_hit_controls() {
    run_layered_probe(true, false, true, false, false);
}

// Independently admitted authored materials share one catalog source. Real
// hit reconstruction still selects their own optical parameter/resource spans.
#[test]
fn hardware_layered_catalog_aliases_keep_independent_hit_materials() {
    run_layered_probe(true, true, false, true, false);
}

// Actual independent BVH hits interpolate live parameters after layer texture
// sampling. A response-space lerp cannot reproduce the nonlinear emission.
#[test]
fn hardware_runtime_parameter_blend_consumes_live_hit_parameters_and_textures() {
    run_layered_probe(true, true, true, false, true);
}

fn run_layered_probe(
    bound: bool,
    textured: bool,
    controls: bool,
    shared_catalog: bool,
    parameter_blend: bool,
) {
    run_layered_probe_with_scene(
        bound,
        textured,
        controls,
        shared_catalog,
        parameter_blend,
        None,
    );
}

pub(super) fn run_layered_probe_with_scene(
    bound: bool,
    textured: bool,
    controls: bool,
    shared_catalog: bool,
    parameter_blend: bool,
    scene: Option<&crate::lighting::ExtractedLightingInputs>,
) {
    let mut sources = Vec::new();
    let mut expected = Vec::new();
    let mut blocks = Vec::new();
    let mut catalog = prism_render_material::MaterialExecutionTables::builtin();
    let mut first_link = None;
    let variants = if controls {
        // Isolate each source with identical terminal parameters, then retain
        // the combined edit with an independent frame/resource sample.
        vec![
            false, false, false, false, false, false, false, false, true, false,
        ]
    } else {
        vec![false, true]
    };
    for (i, tilted) in variants.into_iter().enumerate() {
        let schema = ClosureSchemaId::new(71);
        let mut b = OpticalGraphBuilder::new();
        let a = b.surface_with_content_hash(schema, 1).unwrap();
        let z = b.surface_with_content_hash(schema, 2).unwrap();
        let boundary = b.interface(1.0, 1.2).unwrap();
        let medium = b.medium([0.1, 0.3, 0.7], 0.5).unwrap();
        let mut blend_weight = None;
        let top_node = if parameter_blend {
            let w = b.scalar(0.25).unwrap();
            blend_weight = Some(w);
            b.parameter_blend(a, z, w).unwrap()
        } else {
            a
        };
        let root = b.layer(top_node, z, boundary, medium).unwrap();
        let mut control_nodes = None;
        let root = if controls {
            let weight = if let Some(w) = blend_weight {
                w
            } else {
                b.scalar(0.15).unwrap()
            };
            let mixed = if parameter_blend {
                root
            } else {
                b.mix(root, z, weight).unwrap()
            };
            let mask = b.coverage_mask(1.0).unwrap();
            control_nodes = Some([
                boundary.node_id(),
                medium.node_id(),
                weight.node_id(),
                mask.node_id(),
            ]);
            b.coverage(mixed, mask).unwrap()
        } else {
            root
        };
        let program = b.finish(root, Default::default()).unwrap();
        let mut reference_program = program.clone();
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
        let mut bottom = DirectionalOpticalTerminal::new(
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
        if parameter_blend {
            top.parameters.emission_color = [1.0, 0.0, 0.0, 1.0];
            top.parameters.emission_luminance = 1.0;
            bottom.parameters.emission_color = [0.0, 1.0, 0.0, 1.0];
            bottom.parameters.emission_luminance = 4.0;
        }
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
            let catalog_program = if shared_catalog {
                let mut nodes = program.nodes().to_vec();
                for node in &mut nodes {
                    if let prism_render_material::OpticalOp::SurfaceClosure {
                        content_hash, ..
                    } = &mut node.op
                    {
                        *content_hash += i as u64 * 1000;
                    }
                }
                prism_render_material::OpticalGraph::new(nodes, program.root())
                    .unwrap()
                    .admit(Default::default())
                    .unwrap()
            } else {
                program.clone()
            };
            let layout = Arc::new(if parameter_blend {
                DirectionalParameterLayout::compile_with_blend_schemas(&catalog_program, &[schema])
                    .unwrap()
            } else {
                DirectionalParameterLayout::compile(&catalog_program).unwrap()
            });
            if shared_catalog {
                use prism_render_architecture::shader_package::ExecutionFamily;
                use prism_render_material::{BuiltinProgram, ChannelMask, ShadingPlan};
                let index = catalog
                    .register_optical_program_with_sources(
                        catalog_program.clone(),
                        compile_bound_directional_response_body(&catalog_program, &layout).unwrap(),
                        Some(
                            compile_bound_directional_coverage_body(&catalog_program, &layout)
                                .unwrap(),
                        ),
                    )
                    .unwrap();
                assert_eq!(index.get(), i as u32);
                let plan = ShadingPlan::single_builtin(BuiltinProgram::Lit);
                let left = catalog
                    .binding_for_plan(&plan)
                    .unwrap()
                    .response_program_index;
                let plan_index = catalog
                    .register_plan_with_optical_program(
                        plan,
                        left,
                        None,
                        ExecutionFamily::FusedBuiltin,
                        ChannelMask::default(),
                        Some(index),
                    )
                    .unwrap();
                assert_eq!(catalog.gpu_plan_rows()[plan_index.get() as usize][7], 0);
                assert_eq!(catalog.optical_executables(), 1);
                let linked = catalog.registered_response_wgsl();
                if let Some(first) = &first_link {
                    assert_eq!(&linked, first);
                } else {
                    first_link = Some(linked);
                }
            }
            if i == 0 {
                sources.push(OpticalResponseSource::new(
                    0,
                    compile_bound_directional_response_body(&catalog_program, &layout).unwrap(),
                    Some(
                        compile_bound_directional_coverage_body(&catalog_program, &layout).unwrap(),
                    ),
                ));
            }
            let mut block = DirectionalParameterBlock::new(layout, vec![top, bottom]).unwrap();
            if let Some([interface, medium, weight, coverage]) = control_nodes {
                use prism_render_material::directional_parameters::DirectionalInputValue as Input;
                match i {
                    1 => block
                        .set_input(
                            interface,
                            Input::Interface {
                                eta_a: 1.0,
                                eta_b: 1.65,
                                                            roughness: 0.0,
                                                            normal_variance: 0.0,
                            },
                        )
                        .unwrap(),
                    2 => block
                        .set_input(
                            interface,
                            Input::Interface {
                                eta_a: 1.15,
                                eta_b: 1.2,
                                                            roughness: 0.0,
                                                            normal_variance: 0.0,
                            },
                        )
                        .unwrap(),
                    3 => block
                        .set_input(
                            medium,
                            Input::Medium {
                                absorption: [0.1, 0.3, 0.7],
                                thickness: 1.5,
                            },
                        )
                        .unwrap(),
                    4 => block
                        .set_input(
                            medium,
                            Input::Medium {
                                absorption: [0.8, 0.15, 0.25],
                                thickness: 0.5,
                            },
                        )
                        .unwrap(),
                    5 => block.set_input(weight, Input::Scalar(0.0)).unwrap(),
                    6 => block.set_input(weight, Input::Scalar(1.0)).unwrap(),
                    7 => block.set_input(coverage, Input::Coverage(0.25)).unwrap(),
                    9 => {
                        // Explicitly undo a prior edit on the same data block.
                        block.set_input(weight, Input::Scalar(0.9)).unwrap();
                        for slot in block.layout().inputs().to_vec() {
                            block.set_input(slot.node, slot.default).unwrap();
                        }
                    }
                    _ => {}
                }
                if tilted {
                    block
                        .set_input(
                            interface,
                            Input::Interface {
                                eta_a: 1.1,
                                eta_b: 1.6,
                                                            roughness: 0.0,
                                                            normal_variance: 0.0,
                            },
                        )
                        .unwrap();
                    block
                        .set_input(
                            medium,
                            Input::Medium {
                                absorption: [0.6, 0.1, 0.3],
                                thickness: 1.2,
                            },
                        )
                        .unwrap();
                    block.set_input(weight, Input::Scalar(0.8)).unwrap();
                    block.set_input(coverage, Input::Coverage(0.4)).unwrap();
                }
                let mut nodes = program.nodes().to_vec();
                for (slot, input) in block.layout().inputs().iter().zip(block.inputs()) {
                    nodes.iter_mut().find(|n| n.id == slot.node).unwrap().op = match *input {
                        Input::Scalar(value) => {
                            prism_render_material::OpticalOp::ScalarConstant { value }
                        }
                        Input::Coverage(value) => {
                            prism_render_material::OpticalOp::CoverageConstant { value }
                        }
                        Input::Interface { eta_a, eta_b, .. } => {
                            prism_render_material::OpticalOp::Interface { eta_a, eta_b }
                        }
                        Input::Medium {
                            absorption,
                            thickness,
                        } => prism_render_material::OpticalOp::Medium {
                            absorption,
                            thickness,
                        },
                    };
                }
                reference_program = prism_render_material::OpticalGraph::new(nodes, program.root())
                    .unwrap()
                    .admit(Default::default())
                    .unwrap();
            }
            if textured {
                block.set_texture_partition(0, &[2, 2]).unwrap();
            }
            blocks.push(block);
        } else {
            let source = compile_directional_optical_response_body(&program, &resolver).unwrap();
            let coverage = compile_directional_optical_coverage_body(&program, &resolver).unwrap();
            sources.push(OpticalResponseSource::new(i as u32, source, Some(coverage)));
        }
        struct Provider([DirectionalOpticalTerminal; 2], bool);
        impl Provider {
            fn sampled(&self, hash: u64) -> Option<DirectionalOpticalTerminal> {
                let mut t = *self.0.get(hash.checked_sub(1)? as usize)?;
                if self.1 {
                    let texels = texture_probe_texels();
                    let index = if hash == 1 { 0 } else { 2 };
                    for c in 0..3 {
                        t.parameters.base_color[c] *= prism_render_shading::srgb_channel_to_linear(
                            f32::from(texels[index][c]) / 255.0,
                        );
                    }
                    t.parameters.base_color[3] *= f32::from(texels[index][3]) / 255.0;
                    t.normal = texture_probe_normal(t.normal, [1.0, 0.0, 0.0], texels[index + 1]);
                }
                t.tangent = [1.0, 0.0, 0.0];
                Some(t)
            }
        }
        impl LayeredSurfaceProvider for Provider {
            fn terminal(
                &self,
                _: ClosureSchemaId,
                hash: u64,
                _: &LayeredShadingContext,
            ) -> Option<LayeredTerminal> {
                let t = self.sampled(hash)?;
                LayeredTerminal::from_sampled_parameters(
                    &t.parameters, t.normal, t.tangent, t.beam_transmittance,
                ).ok()
            }
            fn parameter_blend(
                &self,
                program: &prism_render_material::OpticalProgram,
                node: prism_render_material::OpticalNodeId,
                _: Option<&DirectionalParameterBlock>,
                _: &LayeredShadingContext,
            ) -> Option<LayeredTerminal> {
                let (raw, variance) =
                    parameter_blend_oracle::resolve(program, node, None, &|_, hash| {
                        let mut raw = self.sampled(hash)?;
                        let n = raw.normal;
                        let t = raw.tangent;
                        let dot = (0..3).map(|i| n[i] * t[i]).sum::<f32>();
                        let projected: [f32; 3] = core::array::from_fn(|i| t[i] - n[i] * dot);
                        let length = projected.iter().map(|v| v * v).sum::<f32>().sqrt();
                        if length <= 1e-6 {
                            return None;
                        }
                        raw.tangent = projected.map(|v| v / length);
                        Some((raw, 0.0))
                    })?;
                let mut terminal = LayeredTerminal::from_sampled_parameters(
                    &raw.parameters, raw.normal, raw.tangent, raw.beam_transmittance,
                ).ok()?;
                terminal.surface.normal_variance = variance;
                Some(terminal)
            }
        }
        let cpu = CompiledLayeredResponse::compile(reference_program).unwrap();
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
        let samples = if let Some(scene) = scene {
            super::incident_lighting_tests::cpu_samples(scene, context.position)
        } else {
            vec![DirectLightSample {
                direction: [0.0, 0.0, 1.0],
                illuminance: [1.0; 3],
                visibility: 1.0,
            }]
        };
        expected.push(
            cpu.integrate_direct_samples(
                &mut workspace,
                samples.iter().copied(),
                samples.len(),
                &LobeSampleBudget::default(),
            )
            .unwrap()
            .radiance(),
        );
    }
    if controls {
        assert_eq!(
            sources.len(),
            1,
            "all hit materials must use one bound shader body"
        );
        for index in 1..=6 {
            assert!(
                (0..3).any(|c| (expected[index][c] - expected[0][c]).abs() > 1.0e-5),
                "variant {index}: isolated optical edit must affect the CPU oracle"
            );
        }
        // Coverage is separate from unpremultiplied response RGB. Native
        // response/HDR tests check alpha; this hit evaluator exports RGB only.
        assert_eq!(expected[7], expected[0]);
        assert_eq!(expected[9], expected[0]);
        let baseline = blocks[0].pack();
        for (index, block) in blocks.iter().enumerate() {
            assert_eq!(block.layout().hash(), blocks[0].layout().hash());
            let packed = block.pack();
            assert_eq!(
                &packed[..12],
                &baseline[..12],
                "variant {index}: input edits must preserve layout/owner words"
            );
            if matches!(index, 1..=7) {
                assert_ne!(
                    packed, baseline,
                    "variant {index}: runtime input data must differ"
                );
            }
        }
    }
    // No registered single-surface body is installed. A successful evaluation
    // proves the directional path skips the invalid compatibility arm.
    let link = if shared_catalog {
        catalog.registered_response_wgsl()
    } else {
        linked_registered_response_wgsl_with_optical(&[], &sources)
    };
    let texels = texture_probe_texels();
    run_hardware_material_evaluator_geometry_probe(
        GpuSurfaceParameters::default(),
        0,
        link,
        &expected,
        true,
        if bound { Some(&blocks) } else { None },
        if textured { Some(&texels) } else { None },
        None,
        scene.map(|inputs| super::incident_lighting_tests::SceneProbe {
            inputs,
            arm: super::incident_lighting_tests::Arm::Registered,
            corruption: None,
            coverage: None,
        }),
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
