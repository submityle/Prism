use super::*;
mod parameter_blend_oracle {
    include!("parameter_blend_oracle.rs");
}
use prism_render_material::directional_codegen::{
    compile_bound_directional_response_body, compile_bound_directional_response_body_with,
    compile_directional_optical_response_body, compile_directional_optical_response_body_with,
    DirectionalCodegenOptions, DirectionalOpticalTerminal,
};
use prism_render_material::directional_parameters::{
    DirectionalParameterBlock, DirectionalParameterLayout,
};
use prism_render_material::directional_transport::{
    linear_layer_stack, DirectionalTransportPlan, MAX_EXPANDED_SCOPES, MAX_LEAF_BRANCHES,
    MAX_STATIC_EXPANDED_NODES,
};
use prism_render_material::rough_transport::ROUGH_LOBE_COUNTS;
use prism_render_material::{ClosureSchemaId, OpticalGraphBuilder};
use prism_render_shading::layered::{
    CompiledLayeredResponse, LayeredShadingContext, LayeredSurfaceProvider, LayeredTerminal,
};

#[test]
fn physical_gpu_directional_layered_response_matches_cpu_with_independent_normals() {
    run_directional_layered_response(false, false, false, false, false);
}

#[test]
fn physical_gpu_bound_layers_update_without_rebuilding_the_pipeline() {
    run_directional_layered_response(true, false, false, false, false);
}

#[test]
fn physical_gpu_layers_sample_independent_portable_textures_and_normal_maps() {
    run_directional_layered_response(true, true, false, false, false);
}

// One compiled pipeline must consume changed physical sources and reject bad
// lanes, types, padding and versions before publishing either response or HDR.
#[test]
fn physical_gpu_optical_inputs_update_without_recompiling_and_reject_corruption() {
    run_directional_layered_response(true, false, true, false, false);
}

// Distinct authored identities must keep one link/pipeline while their real
// GPU plan rows select a shared function and independent runtime spans.
#[test]
fn physical_gpu_layered_catalog_aliases_keep_one_shader_and_independent_data() {
    run_directional_layered_response(true, false, false, true, false);
}

// Dynamic weights and edited leaf payloads must interpolate authored fields,
// including nonlinear source terms, after independent texture/normal sampling.
#[test]
fn physical_gpu_runtime_parameter_blend_uses_live_fields_textures_and_nested_payloads() {
    run_directional_layered_response(true, true, true, false, true);
}

fn layered_catalog_alias(
    program: &prism_render_material::OpticalProgram,
) -> prism_render_material::OpticalProgram {
    let mut nodes = program.nodes().to_vec();
    for node in &mut nodes {
        if let prism_render_material::OpticalOp::SurfaceClosure { content_hash, .. } = &mut node.op
        {
            *content_hash += 1000;
        }
    }
    prism_render_material::OpticalGraph::new(nodes, program.root())
        .unwrap()
        .admit(Default::default())
        .unwrap()
}

fn run_directional_layered_response(
    bound: bool,
    textured: bool,
    controls: bool,
    shared_catalog: bool,
    parameter_blend: bool,
) {
    let mut baselines = Vec::new();
    for (tilted, nested, swapped, density) in [
        (false, false, false, 1.0),
        (true, false, false, 1.0),
        (true, true, false, 1.0),
        (true, true, true, 1.0),
        (true, true, false, 0.0),
    ] {
        let mut b = OpticalGraphBuilder::new();
        let schema = ClosureSchemaId::new(71);
        let top = b.surface_with_content_hash(schema, 1).unwrap();
        let bottom = b.surface_with_content_hash(schema, 2).unwrap();
        let upper = b.surface_with_content_hash(schema, 3).unwrap();
        let boundary = b.interface(1.0, 1.2).unwrap();
        let medium = b
            .medium([0.1 * density, 0.3 * density, 0.7 * density], 0.5)
            .unwrap();
        let mut blend_weight = None;
        let root = if parameter_blend {
            let w = b.scalar(0.25).unwrap();
            blend_weight = Some(w);
            let (a, z) = if swapped { (upper, top) } else { (top, upper) };
            let mixed = b.parameter_blend(a, z, w).unwrap();
            let mixed = if nested {
                b.parameter_blend(mixed, bottom, w).unwrap()
            } else {
                mixed
            };
            b.layer(mixed, bottom, boundary, medium).unwrap()
        } else if nested {
            let (first, second) = if swapped { (top, upper) } else { (upper, top) };
            let lower = b.layer(second, bottom, boundary, medium).unwrap();
            b.layer(first, lower, boundary, medium).unwrap()
        } else {
            b.layer(top, bottom, boundary, medium).unwrap()
        };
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
                b.mix(root, bottom, weight).unwrap()
            };
            let mask = b.coverage_mask(0.85).unwrap();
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
        let mut upper = DirectionalOpticalTerminal::new(
            GpuSurfaceParameters {
                base_color: [0.05, 0.15, 0.25, 1.0],
                specular_roughness: 0.29,
                base_weight: 0.12,
                ..Default::default()
            },
            [0.85, 0.75, 0.6],
        )
        .unwrap();
        upper.normal = [-0.3, 0.4, 0.8660254];
        if parameter_blend {
            top.parameters.emission_color = [1.0, 0.0, 0.0, 1.0];
            top.parameters.emission_luminance = 1.0;
            bottom.parameters.emission_color = [0.0, 1.0, 0.0, 1.0];
            bottom.parameters.emission_luminance = 4.0;
            upper.parameters.emission_color = [0.0, 0.0, 1.0, 1.0];
            upper.parameters.emission_luminance = 2.0;
        }
        let resolver = |s, h| {
            if s != schema {
                None
            } else {
                match h {
                    1 => Some(top),
                    2 => Some(bottom),
                    3 => Some(upper),
                    _ => None,
                }
            }
        };
        let layout = std::sync::Arc::new(if parameter_blend {
            DirectionalParameterLayout::compile_with_blend_schemas(&program, &[schema]).unwrap()
        } else {
            DirectionalParameterLayout::compile(&program).unwrap()
        });
        let body = if bound {
            compile_bound_directional_response_body(&program, &layout).unwrap()
        } else {
            compile_directional_optical_response_body(&program, &resolver).unwrap()
        };
        let mut tables = prism_render_material::MaterialExecutionTables::builtin();
        if shared_catalog && !tilted {
            // Reserve descriptor zero without executable code. Its later
            // publication must keep the live nonzero owner and shader stable.
            tables
                .register_optical_program(layered_catalog_alias(&program))
                .unwrap();
        }
        let first = tables
            .register_optical_program_with_sources(program.clone(), body, None)
            .unwrap();
        let link = tables.registered_response_wgsl();
        let mut alias_layout = None;
        let mut shared_plans = None;
        if shared_catalog {
            use prism_render_architecture::shader_package::ExecutionFamily;
            use prism_render_material::{BuiltinProgram, ChannelMask, ShadingPlan};
            let alias = layered_catalog_alias(&program);
            let alias_data_layout =
                std::sync::Arc::new(DirectionalParameterLayout::compile(&alias).unwrap());
            let second = tables
                .register_optical_program_with_sources(
                    alias.clone(),
                    compile_bound_directional_response_body(&alias, &alias_data_layout).unwrap(),
                    None,
                )
                .unwrap();
            assert_ne!(first, second);
            assert_eq!(tables.optical_source_owner(second), Some(first));
            assert_eq!(tables.optical_executables(), 1);
            assert_eq!(link, tables.registered_response_wgsl());
            let plan = ShadingPlan::single_builtin(BuiltinProgram::Lit);
            let left = tables
                .binding_for_plan(&plan)
                .unwrap()
                .response_program_index;
            let mut plans = Vec::new();
            for optical in [first, second] {
                plans.push(
                    tables
                        .register_plan_with_optical_program(
                            plan.clone(),
                            left,
                            None,
                            ExecutionFamily::FusedBuiltin,
                            ChannelMask::default(),
                            Some(optical),
                        )
                        .unwrap(),
                );
            }
            assert_eq!(tables.plan_optical_program(plans[1]).unwrap(), Some(second));
            shared_plans = Some(plans);
            alias_layout = Some(alias_data_layout);
        }
        let Some(f) = fixture_with_layer_texture_capacity(
            Some(&link),
            Some(&tables),
            if bound { 1024 } else { 0 },
            if textured { 4 } else { 2 },
            if textured { 2 } else { 1 },
        ) else {
            return;
        };
        let queue = f.runtime.queue();
        let target = f.target;
        let mutations: Vec<u32> = if controls {
            let mut cases = vec![0, 1, 14, 15, 16, 17, 18, 19, 20, 32, 33, 34, 35, 36, 37];
            // Seed a live response before every corrupt upload and prove that
            // restoring only the parameter data recovers the same pipeline.
            for bad in (2..14).chain(21..32).chain(38..70) {
                cases.extend([0, bad]);
            }
            cases.push(0);
            if parameter_blend {
                cases.extend([70, 71, 72, 73, 74]);
            }
            cases
        } else {
            (0..if textured {
                14
            } else if bound {
                8
            } else {
                1
            })
                .collect()
        };
        let mut baseline_recorded = false;
        let mut input_baseline = None::<[f32; 16]>;
        let mut dynamic_block = None::<DirectionalParameterBlock>;
        for mutation in mutations {
            if parameter_blend && mutation == 72 {
                upper.parameters.thin_walled = 1.0;
                dynamic_block = None;
            }
            if parameter_blend && mutation == 70 {
                top.parameters.specular_roughness = 0.91;
                top.parameters.emission_color = [0.7, 0.1, 0.3, 1.0];
                top.parameters.emission_luminance = 3.0;
                dynamic_block = None;
            }
            if parameter_blend && mutation == 71 {
                bottom.parameters.specular_roughness = 0.32;
                bottom.parameters.emission_luminance = 0.75;
                dynamic_block = None;
            }
            if mutation == 1 && !controls {
                top.parameters.base_color = [0.52, 0.11, 0.34, 1.0];
                top.parameters.specular_roughness = 0.67;
                top.normal = [0.0, 0.6, 0.8];
            }
            let (mut header, mut heap) = canonical_surface([1.0; 4], 1.0);
            let mut reference_program = program.clone();
            let mut reference_terminals = [top, bottom, upper];
            if !controls {
                header.revision += mutation;
            }
            if bound {
                let terminals = layout
                    .slots()
                    .iter()
                    .map(|slot| {
                        let node = program.nodes().iter().find(|n| n.id == slot.node).unwrap();
                        match node.op {
                            prism_render_material::OpticalOp::SurfaceClosure {
                                content_hash: 1,
                                ..
                            } => top,
                            prism_render_material::OpticalOp::SurfaceClosure {
                                content_hash: 2,
                                ..
                            } => bottom,
                            prism_render_material::OpticalOp::SurfaceClosure {
                                content_hash: 3,
                                ..
                            } => upper,
                            _ => unreachable!(),
                        }
                    })
                    .collect();
                let payload_layout = if shared_catalog && mutation == 1 {
                    alias_layout.as_ref().unwrap().clone()
                } else {
                    layout.clone()
                };
                let mut block = dynamic_block.take().unwrap_or_else(|| {
                    DirectionalParameterBlock::new(payload_layout, terminals).unwrap()
                });
                if let Some([interface, medium, weight, coverage]) = control_nodes {
                    use prism_render_material::directional_parameters::DirectionalInputValue as Input;
                    for slot in layout.inputs() {
                        block.set_input(slot.node, slot.default).unwrap();
                    }
                    if mutation == 1 {
                        block
                            .set_input(
                                interface,
                                Input::Interface {
                                    eta_a: 1.0,
                                    eta_b: 1.5,
                                                                    roughness: 0.0,
                                                                    normal_variance: 0.0,
                                },
                            )
                            .unwrap();
                        block
                            .set_input(
                                medium,
                                Input::Medium {
                                    absorption: [0.5, 0.1, 0.02],
                                    thickness: 1.1,
                                },
                            )
                            .unwrap();
                        block.set_input(weight, Input::Scalar(0.65)).unwrap();
                        block.set_input(coverage, Input::Coverage(0.4)).unwrap();
                    }
                    match mutation {
                        14 => block.set_input(weight, Input::Scalar(0.0)).unwrap(),
                        15 => block.set_input(weight, Input::Scalar(1.0)).unwrap(),
                        16 => block.set_input(coverage, Input::Coverage(0.25)).unwrap(),
                        17 => block.set_input(coverage, Input::Coverage(1.0)).unwrap(),
                        18 => block
                            .set_input(
                                interface,
                                Input::Interface {
                                    eta_a: 1.4,
                                    eta_b: 1.1,
                                                                    roughness: 0.0,
                                                                    normal_variance: 0.0,
                                },
                            )
                            .unwrap(),
                        19 => block
                            .set_input(
                                medium,
                                Input::Medium {
                                    absorption: [0.1; 3],
                                    thickness: 0.0,
                                },
                            )
                            .unwrap(),
                        20 => block
                            .set_input(
                                medium,
                                Input::Medium {
                                    absorption: [0.0; 3],
                                    thickness: 0.5,
                                },
                            )
                            .unwrap(),
                        73 => block.set_input(weight, Input::Scalar(0.0)).unwrap(),
                        74 => block.set_input(weight, Input::Scalar(1.0)).unwrap(),
                        32 => block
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
                        33 => block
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
                        34 => block
                            .set_input(
                                medium,
                                Input::Medium {
                                    absorption: [0.1 * density, 0.3 * density, 0.7 * density],
                                    thickness: 1.5,
                                },
                            )
                            .unwrap(),
                        35 => block
                            .set_input(
                                medium,
                                Input::Medium {
                                    absorption: [0.8, 0.15, 0.25],
                                    thickness: 0.5,
                                },
                            )
                            .unwrap(),
                        37 => {
                            let mut terminal = block.terminals()[0];
                            terminal.normal = [0.0, 0.0, 1.4e19];
                            terminal.tangent = [1.4e19, 0.0, 0.0];
                            block.set_terminal(0, terminal).unwrap();
                            let hash = match program
                                .nodes()
                                .iter()
                                .find(|n| n.id == layout.slots()[0].node)
                                .unwrap()
                                .op
                            {
                                prism_render_material::OpticalOp::SurfaceClosure {
                                    content_hash,
                                    ..
                                } => content_hash,
                                _ => unreachable!(),
                            };
                            reference_terminals[hash as usize - 1].normal = [0.0, 0.0, 1.0];
                            reference_terminals[hash as usize - 1].tangent = [1.0, 0.0, 0.0];
                        }
                        _ => {}
                    }
                    // The large frame is legal runtime data. Its CPU oracle
                    // uses the equivalent unit frame to avoid a shared test
                    // normalization overflow hiding a GPU regression.
                    if mutation != 37 {
                        for (index, slot) in layout.slots().iter().enumerate() {
                            let hash = match program
                                .nodes()
                                .iter()
                                .find(|n| n.id == slot.node)
                                .unwrap()
                                .op
                            {
                                prism_render_material::OpticalOp::SurfaceClosure {
                                    content_hash,
                                    ..
                                } => content_hash,
                                _ => unreachable!(),
                            };
                            block
                                .set_terminal(
                                    index,
                                    match hash {
                                        1 => top,
                                        2 => bottom,
                                        3 => upper,
                                        _ => unreachable!(),
                                    },
                                )
                                .unwrap();
                        }
                    }
                    let mut nodes = program.nodes().to_vec();
                    for (slot, input) in layout.inputs().iter().zip(block.inputs()) {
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
                    reference_program =
                        prism_render_material::OpticalGraph::new(nodes, program.root())
                            .unwrap()
                            .admit(Default::default())
                            .unwrap();
                }
                if textured {
                    let counts = layout
                        .slots()
                        .iter()
                        .map(|slot| {
                            match program
                                .nodes()
                                .iter()
                                .find(|n| n.id == slot.node)
                                .unwrap()
                                .op
                            {
                                prism_render_material::OpticalOp::SurfaceClosure {
                                    content_hash: 1 | 2,
                                    ..
                                } => 2,
                                _ => 0,
                            }
                        })
                        .collect::<Vec<_>>();
                    block.set_texture_partition(0, &counts).unwrap();
                    header.texture_offset = 0;
                    header.texture_count = 0;
                    let mut rows = Vec::new();
                    for slot in layout.slots() {
                        let hash = match program
                            .nodes()
                            .iter()
                            .find(|n| n.id == slot.node)
                            .unwrap()
                            .op
                        {
                            prism_render_material::OpticalOp::SurfaceClosure {
                                content_hash,
                                ..
                            } => content_hash,
                            _ => 0,
                        };
                        if matches!(hash, 1 | 2) {
                            for (slot, semantic) in [
                                (if hash == 1 { 0 } else { 2 }, 0),
                                (if hash == 1 { 1 } else { 3 }, 3),
                            ] {
                                let semantic = if mutation == 1 && semantic == 3 {
                                    11
                                } else {
                                    semantic
                                };
                                rows.push(if mutation == 1 {
                                    GpuMaterialTexture::with_virtual_texture(
                                        slot,
                                        1,
                                        semantic,
                                        0,
                                        100 + slot,
                                        1,
                                        1,
                                        1,
                                    )
                                } else {
                                    GpuMaterialTexture::with_portable_atlas(
                                        slot, 1, semantic, 0, 1, 1, 1,
                                    )
                                });
                            }
                        }
                    }
                    if mutation == 10 {
                        rows[0].semantic = u32::MAX;
                    }
                    if mutation == 11 {
                        rows[0].generation = 0;
                    }
                    queue.write_buffer(f.texture_rows, 0, cast_slice(&rows));
                    queue.write_buffer(f.vt_config, 0, cast_slice(&[1u32, 4, 1, 1, 2, 1, 0, 0]));
                    queue.write_buffer(
                        f.vt_page_table,
                        0,
                        cast_slice(&[100u32, 0, 0, 0, 101, 0, 0, 1, 102, 0, 0, 2, 103, 0, 0, 3]),
                    );
                    let texels = layer_test_texels(mutation == 1)
                        .into_iter()
                        .flatten()
                        .collect::<Vec<u8>>();
                    queue.write_texture(
                        rhi::TextureWrite {
                            texture: f.vt_atlas,
                            mip_level: 0,
                            origin: [0, 0, 0],
                            size: Extent3d::new_2d(2, 2),
                        },
                        &texels,
                        rhi::ImageDataLayout {
                            offset: 0,
                            bytes_per_row: Some(8),
                            rows_per_image: Some(2),
                        },
                    );
                }
                header.optical_parameter_offset = heap.len() as u32;
                header.optical_parameter_size = layout.word_count();
                heap.extend(block.pack_for_owner(
                    header.parameter_offset,
                    header.texture_offset,
                    header.generation,
                    header.revision,
                ));
                if controls {
                    dynamic_block = Some(block);
                }
                let base = header.optical_parameter_offset as usize;
                match mutation {
                    2 => heap[base + 1] ^= 1,
                    3 => heap[base + 5] ^= 1,
                    4 => header.optical_parameter_size += 1,
                    5 => header.optical_parameter_offset = u32::MAX - 1,
                    6 => {
                        heap[base + layout.slots()[0].offset_words as usize + 16] =
                            0.0_f32.to_bits()
                    }
                    7 => {
                        heap[base + layout.slots()[0].offset_words as usize + 17] =
                            0.5_f32.to_bits()
                    }
                    8 if textured => {
                        heap[base
                            + layout.slots()[1].offset_words as usize
                            + layout.slots()[1].surface_words as usize
                            + 9] = u32::MAX
                    }
                    9 if textured => {
                        heap[base
                            + layout.slots()[0].offset_words as usize
                            + layout.slots()[0].surface_words as usize
                            + 10] = u32::MAX
                    }
                    12 => heap[base + 10] ^= 1,
                    13 => header.texture_offset = 1,
                    _ => {}
                }
                if let Some([interface, medium, weight, coverage]) = control_nodes {
                    let address = |node| {
                        base + layout
                            .inputs()
                            .iter()
                            .find(|s| s.node == node)
                            .unwrap()
                            .offset_words as usize
                    };
                    match mutation {
                        8 | 21 => heap[address(interface)] = (-1.0f32).to_bits(),
                        9 | 22 => heap[address(interface) + 1] = f32::NAN.to_bits(),
                        10 | 23 => heap[address(interface) + 2] = 1,
                        11 | 24 => heap[address(medium)] = (-0.1f32).to_bits(),
                        25 => {
                            heap[address(medium)] = f32::MAX.to_bits();
                            heap[address(medium) + 3] = 2f32.to_bits();
                        }
                        26 => heap[address(weight)] = 1.1f32.to_bits(),
                        27 => heap[address(coverage)] = f32::NAN.to_bits(),
                        28 => heap[base] = 2,
                        29 => heap[address(weight) + 1] = 1,
                        30 => heap[address(interface) + 1] = f32::MAX.to_bits(),
                        31 => heap[address(interface) + 1] = 1,
                        38 => heap[base + 6] ^= 1, // Wrong owner revision.
                        39 => heap[base + 4] ^= 1, // Wrong owner surface offset.
                        40 => heap[address(weight)] = f32::NAN.to_bits(),
                        41 => heap[address(weight)] = f32::INFINITY.to_bits(),
                        42 => heap[address(weight)] = (-0.1f32).to_bits(),
                        43 => heap[address(coverage)] = f32::INFINITY.to_bits(),
                        44 => heap[address(coverage)] = (-0.1f32).to_bits(),
                        45 => heap[address(coverage)] = 1.1f32.to_bits(),
                        46 => heap[address(interface)] = f32::INFINITY.to_bits(),
                        47 => heap[address(interface) + 1] = f32::INFINITY.to_bits(),
                        48 => heap[address(interface)] = f32::NAN.to_bits(),
                        49 => heap[address(medium)] = f32::NAN.to_bits(),
                        50 => heap[address(medium) + 1] = f32::INFINITY.to_bits(),
                        51 => heap[address(medium) + 3] = f32::NAN.to_bits(),
                        52 => heap[address(medium) + 3] = f32::INFINITY.to_bits(),
                        53 => heap[address(medium) + 3] = (-0.1f32).to_bits(),
                        // Both IORs and their ratio are finite and normal;
                        // only squaring the ratio overflows/underflows.
                        54 => heap[address(interface) + 1] = 1.0e20f32.to_bits(),
                        55 => heap[address(interface) + 1] = 1.0e-20f32.to_bits(),
                        56 => {
                            heap[address(interface)] = f32::MIN_POSITIVE.to_bits();
                            heap[address(interface) + 1] = f32::MAX.to_bits();
                        }
                        57 => {
                            heap[address(interface)] = f32::MAX.to_bits();
                            heap[address(interface) + 1] = f32::MIN_POSITIVE.to_bits();
                        }
                        58 => heap[address(weight) + 2] = 1,
                        59 => heap[address(weight) + 3] = 1,
                        60..=62 => heap[address(coverage) + (mutation - 59) as usize] = 1,
                        63 => heap[address(interface) + 3] = 1,
                        64 => heap[address(medium) + 2] = f32::NAN.to_bits(),
                        65 => heap[address(medium)] = f32::INFINITY.to_bits(),
                        66 => heap[address(weight)] = f32::NEG_INFINITY.to_bits(),
                        67 => heap[address(coverage)] = f32::NEG_INFINITY.to_bits(),
                        68 => heap[address(interface)] = 0,
                        69 => heap[address(interface) + 1] = 0,
                        _ => {}
                    }
                }
            }
            header.execution_plan_index = 0;
            header.execution_program_index = 0;
            queue.write_buffer(f.headers, 0, cast_slice(&[header; 4]));
            queue.write_buffer(f.parameters, 0, cast_slice(&heap));
            let plan_row = if let Some(plans) = &shared_plans {
                let row = tables.gpu_plan_rows()[plans[usize::from(mutation == 1)].get() as usize];
                assert_eq!(row[7], first.get());
                row
            } else {
                [0u32, u32::MAX, 0, 0, 0, 0, 0, 0]
            };
            queue.write_buffer(f.execution_plans, 0, cast_slice(&plan_row));
            let write = |texture, bytes: &[u8]| {
                queue.write_texture(
                    rhi::TextureWrite {
                        texture,
                        mip_level: 0,
                        origin: [0, 0, 0],
                        size: Extent3d::new_2d(1, 1),
                    },
                    bytes,
                    rhi::ImageDataLayout {
                        offset: 0,
                        bytes_per_row: Some(bytes.len() as u32),
                        rows_per_image: Some(1),
                    },
                )
            };
            for t in [
                target.position_x_texture(),
                target.position_y_texture(),
                target.position_z_texture(),
            ] {
                write(t, &0.0f32.to_le_bytes());
            }
            write(
                target.normal_texture(),
                &half_rgba_bytes([0.0, 1.0, 0.0, 1.0]),
            );
            write(target.albedo_texture(), &[255; 4]);
            write(target.surface_id_texture(), &1u32.to_le_bytes());
            write(
                target.surface_data_texture(),
                &half_rgba_bytes([0.0, 0.0, 0.0, 1.0]),
            );
            write(
                target.surface_material_a_texture(),
                &half_rgba_bytes([1.0, 0.0, 0.0, -1.0]),
            );
            write(
                target.surface_material_b_texture(),
                &half_rgba_bytes([0.3, 1.0, 0.0, 0.0]),
            );
            write(
                target.surface_material_c_texture(),
                &0x13008080u32.to_le_bytes(),
            );
            let mut encoder = CommandEncoder::new();
            encoder.push_compute_pass(None, composite_commands(f.pass));
            queue.submit(&[encoder.finish()]);
            assert!(queue.wait_idle());
            let hdr = queue
                .read_texture_rgba16f(target.texture(), WIDTH, HEIGHT)
                .unwrap();
            let words = queue
                .read_buffer(f.pass.response_output, f.pass.response_output_size_bytes)
                .unwrap();
            let words = bytemuck::cast_slice::<u8, f32>(&words);
            if mutation >= 2
                && !(parameter_blend && matches!(mutation, 70 | 71 | 73 | 74))
                && !(controls && ((14..=20).contains(&mutation) || (32..=37).contains(&mutation)))
            {
                assert!(
                    words[..16].iter().all(|value| *value == 0.0),
                    "mutation={mutation}: invalid span/layout/owner must clear response"
                );
                assert_eq!(
                    hdr[0], [0.0; 4],
                    "invalid runtime optical data must clear HDR"
                );
                continue;
            }
            struct Provider([DirectionalOpticalTerminal; 3], Option<[[u8; 4]; 4]>, bool);
            impl Provider {
                // Retain sampled alpha separately from opacity until after
                // parameter interpolation, including zero-opacity endpoints.
                fn sampled(&self, h: u64) -> Option<(DirectionalOpticalTerminal, f32)> {
                    let mut t = *self.0.get(h.checked_sub(1)? as usize)?;
                    let mut normal = [t.normal[1], t.normal[2], t.normal[0]];
                    let tangent = [t.tangent[1], t.tangent[2], t.tangent[0]];
                    let mut variance = 0.0;
                    if let Some(texels) = self.1 {
                        if matches!(h, 1 | 2) {
                            let index = if h == 1 { 0 } else { 2 };
                            for c in 0..3 {
                                t.parameters.base_color[c] *=
                                    prism_render_shading::srgb_channel_to_linear(
                                        f32::from(texels[index][c]) / 255.0,
                                    );
                            }
                            t.parameters.base_color[3] *= f32::from(texels[index][3]) / 255.0;
                            normal = layer_test_normal(normal, tangent, texels[index + 1]);
                            if self.2 {
                                variance = f32::from(texels[index + 1][3]) / 255.0;
                            }
                        }
                    }
                    t.normal = normal;
                    t.tangent = tangent;
                    Some((t, variance))
                }
            }
            impl LayeredSurfaceProvider for Provider {
                fn terminal(
                    &self,
                    _: ClosureSchemaId,
                    h: u64,
                    _: &LayeredShadingContext,
                ) -> Option<LayeredTerminal> {
                    let (t, variance) = self.sampled(h)?;
                    let mut terminal = LayeredTerminal::from_sampled_parameters(
                        &t.parameters, t.normal, t.tangent, t.beam_transmittance,
                    ).ok()?;
                    terminal.surface.normal_variance = variance;
                    Some(terminal)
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
                            let (mut raw, variance) = self.sampled(hash)?;
                            let n = raw.normal;
                            let t = raw.tangent;
                            let dot = (0..3).map(|i| n[i] * t[i]).sum::<f32>();
                            let projected: [f32; 3] = core::array::from_fn(|i| t[i] - n[i] * dot);
                            let length = projected.iter().map(|v| v * v).sum::<f32>().sqrt();
                            if length <= 1e-6 {
                                return None;
                            }
                            raw.tangent = projected.map(|v| v / length);
                            Some((raw, variance))
                        })?;
                    let mut terminal = LayeredTerminal::from_sampled_parameters(
                        &raw.parameters, raw.normal, raw.tangent, raw.beam_transmittance,
                    ).ok()?;
                    terminal.surface.normal_variance = variance;
                    Some(terminal)
                }
            }
            let cpu = CompiledLayeredResponse::compile(reference_program).unwrap();
            let mut work = cpu.workspace();
            let ctx = LayeredShadingContext {
                frame: ShadingFrame {
                    normal: [0.0, 1.0, 0.0],
                    view: [0.0, 1.0, 0.0],
                    tangent: [0.0, 0.0, 1.0],
                    bitangent: [1.0, 0.0, 0.0],
                },
                geometry_normal: [0.0, 1.0, 0.0],
                position: [0.0; 3],
                uv: [0.0; 2],
                uv_footprint: None,
                uv_footprint_area: None,
            };
            cpu.prepare(
                &mut work,
                &Provider(
                    reference_terminals,
                    textured.then(|| layer_test_texels(mutation == 1)),
                    textured && mutation == 1,
                ),
                &ctx,
            )
            .unwrap();
            let expected = cpu
                .integrate_direct_samples(
                    &mut work,
                    [DirectLightSample {
                        direction: [0.0, 1.0, 0.0],
                        illuminance: [4.0, 2.0, 1.0],
                        visibility: 1.0,
                    }],
                    1,
                    &ShadingQuality::High.budget(),
                )
                .unwrap();
            for (group, values) in [
                (0, expected.direct),
                (9, expected.transmission),
                (12, expected.emission),
            ] {
                for c in 0..3 {
                    assert!(
                        (words[group + c] - values[c]).abs() < 0.003,
                        "tilted={tilted}, mutation={mutation}, response[{}]: GPU {} CPU {}",
                        group + c,
                        words[group + c],
                        values[c]
                    );
                }
            }
            for c in 0..3 {
                assert!(
                    (hdr[0][c] - expected.radiance()[c]).abs() < 0.004,
                    "tilted={tilted}, HDR {c}: {:?} != {:?}",
                    hdr[0],
                    expected.radiance()
                );
            }
            if controls {
                assert!((words[15] - expected.alpha).abs() < 0.00001);
            } else {
                assert_eq!(words[15], 1.0);
            }
            assert!((hdr[0][3] - expected.alpha).abs() < 0.001);
            if controls {
                if mutation == 0 {
                    if let Some(baseline) = input_baseline {
                        assert_eq!(
                            &words[..16],
                            &baseline,
                            "restoring valid input must recover the response"
                        );
                    } else {
                        input_baseline = Some(words[..16].try_into().unwrap());
                    }
                } else if matches!(mutation, 14 | 15 | 32 | 33 | 34 | 35) && density != 0.0 {
                    let baseline = input_baseline.unwrap();
                    assert!(
                        (0..15).any(|c| (words[c] - baseline[c]).abs() > 1.0e-5),
                        "mutation={mutation}: isolated optical input must change GPU response"
                    );
                } else if matches!(mutation, 16 | 17) {
                    let baseline = input_baseline.unwrap();
                    assert_ne!(
                        words[15], baseline[15],
                        "coverage must update response alpha"
                    );
                    for c in 0..15 {
                        assert!(
                            (words[c] - baseline[c]).abs() < 1.0e-5,
                            "coverage must leave unpremultiplied radiance unchanged"
                        );
                    }
                } else if mutation == 37 && !tilted {
                    let baseline = input_baseline.unwrap();
                    for c in 0..16 {
                        assert!(
                            (words[c] - baseline[c]).abs() < 0.003,
                            "large legal frame must match the equivalent unit frame"
                        );
                    }
                }
            }
            if mutation == 0 && !baseline_recorded {
                baselines.push(hdr[0]);
                baseline_recorded = true;
            }
        }
    }
    for (a, b) in [(0, 1), (2, 3), (2, 4)] {
        assert!(
            (0..3).any(|c| (baselines[a][c] - baselines[b][c]).abs() > 0.001),
            "independent normal, layer order and absorption must affect actual GPU output"
        );
    }
}

fn layer_test_texels(changed: bool) -> [[u8; 4]; 4] {
    [
        [if changed { 220 } else { 128 }, 170, 80, 255],
        [191, 128, 238, 255],
        [90, if changed { 110 } else { 210 }, 240, 255],
        [128, 166, 249, 255],
    ]
}

fn layer_test_normal(n: [f32; 3], t: [f32; 3], texel: [u8; 4]) -> [f32; 3] {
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

// ---------------------------------------------------------------------------
// L6: rough-capable linear layer stacks execute runtime nested GGX lobe loops.
// ---------------------------------------------------------------------------

use prism_render_material::directional_parameters::DirectionalInputValue as RoughInput;
use prism_render_material::{OpticalNodeId, OpticalProgram};

const ROUGH_STACK_SCHEMA: u64 = 71;
const ROUGH_LIGHT: [f32; 3] = [4.0, 2.0, 1.0];
const ROUGH_LIGHT_DIRECTION: [f32; 3] = [0.0, 1.0, 0.0];
// f32 GPU vs CPU tolerance: response words are compared with the same bound
// as the existing layered response contract (0.003), HDR RGBA16F with 0.004.
const ROUGH_RESPONSE_TOLERANCE: f32 = 0.003;
const ROUGH_HDR_TOLERANCE: f32 = 0.004;

fn rough_surface_pair(white: bool) -> (GpuSurfaceParameters, GpuSurfaceParameters) {
    if white {
        let white_surface = GpuSurfaceParameters {
            base_color: [1.0; 4],
            base_weight: 1.0,
            specular_weight: 0.0,
            specular_roughness: 0.5,
            ..Default::default()
        };
        (white_surface, white_surface)
    } else {
        (
            GpuSurfaceParameters {
                base_color: [0.32, 0.24, 0.12, 1.0],
                specular_roughness: 0.45,
                base_weight: 0.2,
                ..Default::default()
            },
            GpuSurfaceParameters {
                base_color: [0.17, 0.38, 0.71, 1.0],
                base_metalness: 1.0,
                specular_roughness: 0.6,
                anisotropy: 0.35,
                emission_color: [0.2, 0.1, 0.3, 1.0],
                emission_luminance: 0.5,
                ..Default::default()
            },
        )
    }
}

struct RoughStack {
    program: OpticalProgram,
    interfaces: Vec<OpticalNodeId>,
    terminals: Vec<DirectionalOpticalTerminal>,
}

fn build_rough_stack(
    roughness: &[f32],
    eta: &[(f32, f32)],
    smooth: bool,
    surfaces: &[GpuSurfaceParameters],
    beams: &[[f32; 3]],
    absorption: &[[f32; 3]],
    thickness: &[f32],
    tilted: Option<[f32; 3]>,
) -> RoughStack {
    let layers = roughness.len();
    assert_eq!(eta.len(), layers);
    assert_eq!(surfaces.len(), layers + 1);
    assert_eq!(beams.len(), layers + 1);
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(ROUGH_STACK_SCHEMA);
    let handles: Vec<_> = (1..=(layers + 1) as u64)
        .map(|hash| b.surface_with_content_hash(schema, hash).unwrap())
        .collect();
    let top = handles[0];
    let substrate = handles[1];
    let mids = handles[2..].to_vec();
    let mut interfaces = vec![None; layers];
    let mut root = substrate;
    for k in (0..layers).rev() {
        let top_node = if k == 0 { top } else { mids[k - 1] };
        let interface = if smooth {
            b.interface(eta[k].0, eta[k].1).unwrap()
        } else {
            b.rough_interface(eta[k].0, eta[k].1, roughness[k]).unwrap()
        };
        interfaces[k] = Some(interface.node_id());
        let medium = b.medium(absorption[k], thickness[k]).unwrap();
        root = b.layer(top_node, root, interface, medium).unwrap();
    }
    let program = b.finish(root, Default::default()).unwrap();
    let mut terminals: Vec<_> = surfaces
        .iter()
        .zip(beams)
        .map(|(surface, beam)| DirectionalOpticalTerminal::new(*surface, *beam).unwrap())
        .collect();
    if let Some(world_normal) = tilted {
        // The surface frame reconstructs world = [stored[1], stored[2], stored[0]].
        terminals[0].normal = [world_normal[2], world_normal[0], world_normal[1]];
    }
    RoughStack {
        program,
        interfaces: interfaces.into_iter().map(Option::unwrap).collect(),
        terminals,
    }
}

/// [`build_rough_stack`] with an isotropic scattering coefficient per medium.
///
/// A zero entry keeps the plain `medium` constructor, so a mixed stack exercises
/// the legacy and the scattering emission side by side in one program.
fn build_scattering_stack(
    roughness: &[f32],
    eta: &[(f32, f32)],
    smooth: bool,
    surfaces: &[GpuSurfaceParameters],
    beams: &[[f32; 3]],
    absorption: &[[f32; 3]],
    scattering: &[f32],
    thickness: &[f32],
    anisotropy: &[f32],
    tilted: Option<[f32; 3]>,
) -> RoughStack {
    let layers = roughness.len();
    assert_eq!(eta.len(), layers);
    assert_eq!(scattering.len(), layers);
    assert_eq!(anisotropy.len(), layers);
    assert_eq!(surfaces.len(), layers + 1);
    assert_eq!(beams.len(), layers + 1);
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(ROUGH_STACK_SCHEMA);
    let handles: Vec<_> = (1..=(layers + 1) as u64)
        .map(|hash| b.surface_with_content_hash(schema, hash).unwrap())
        .collect();
    let top = handles[0];
    let substrate = handles[1];
    let mids = handles[2..].to_vec();
    let mut interfaces = vec![None; layers];
    let mut root = substrate;
    for k in (0..layers).rev() {
        let top_node = if k == 0 { top } else { mids[k - 1] };
        let interface = if smooth {
            b.interface(eta[k].0, eta[k].1).unwrap()
        } else {
            b.rough_interface(eta[k].0, eta[k].1, roughness[k]).unwrap()
        };
        interfaces[k] = Some(interface.node_id());
        let medium = if scattering[k] > 0.0 {
            let payload =
                prism_render_material::optical::MediumScattering::new(scattering[k], anisotropy[k])
                    .unwrap();
            b.medium_with_scattering(absorption[k], thickness[k], Some(payload))
                .unwrap()
        } else {
            b.medium(absorption[k], thickness[k]).unwrap()
        };
        root = b.layer(top_node, root, interface, medium).unwrap();
    }
    let program = b.finish(root, Default::default()).unwrap();
    let mut terminals: Vec<_> = surfaces
        .iter()
        .zip(beams)
        .map(|(surface, beam)| DirectionalOpticalTerminal::new(*surface, *beam).unwrap())
        .collect();
    if let Some(world_normal) = tilted {
        terminals[0].normal = [world_normal[2], world_normal[0], world_normal[1]];
    }
    RoughStack {
        program,
        interfaces: interfaces.into_iter().map(Option::unwrap).collect(),
        terminals,
    }
}

/// [`build_rough_stack`] with an interface-glint mixture on every interface.
fn build_glint_stack(
    roughness: &[f32],
    eta: &[(f32, f32)],
    glints: &[prism_render_material::InterfaceGlint],
    surfaces: &[GpuSurfaceParameters],
    beams: &[[f32; 3]],
    absorption: &[[f32; 3]],
    thickness: &[f32],
) -> RoughStack {
    let layers = roughness.len();
    assert_eq!(eta.len(), layers);
    assert_eq!(glints.len(), layers);
    assert_eq!(surfaces.len(), layers + 1);
    assert_eq!(beams.len(), layers + 1);
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(ROUGH_STACK_SCHEMA);
    let handles: Vec<_> = (1..=(layers + 1) as u64)
        .map(|hash| b.surface_with_content_hash(schema, hash).unwrap())
        .collect();
    let top = handles[0];
    let substrate = handles[1];
    let mids = handles[2..].to_vec();
    let mut interfaces = vec![None; layers];
    let mut root = substrate;
    for k in (0..layers).rev() {
        let top_node = if k == 0 { top } else { mids[k - 1] };
        let interface = b
            .glint_rough_interface(eta[k].0, eta[k].1, roughness[k], glints[k])
            .unwrap();
        interfaces[k] = Some(interface.node_id());
        let medium = b.medium(absorption[k], thickness[k]).unwrap();
        root = b.layer(top_node, root, interface, medium).unwrap();
    }
    let program = b.finish(root, Default::default()).unwrap();
    let terminals: Vec<_> = surfaces
        .iter()
        .zip(beams)
        .map(|(surface, beam)| DirectionalOpticalTerminal::new(*surface, *beam).unwrap())
        .collect();
    RoughStack {
        program,
        interfaces: interfaces.into_iter().map(Option::unwrap).collect(),
        terminals,
    }
}

// The GPU must reproduce the CPU two-scale mixture: both evaluate one
// convex combination `(1-d)*D_base*G_base + d*D_glint*G_glint` at the sampled
// half-vector, so glint may only move the response by that bounded blend.
//
// A previous revision dropped the glinted specular lobe on the GPU direct lane
// (GPU pinned to `1.2732395 = ROUGH_LIGHT[0] / pi` for every density/scale while
// the oracle swept 1.308..28.245). Instrumenting the emitted body showed the
// guards were all true (8/8 bits) and the gate opened, but the Smith visibility
// lambdas `layer_rplv`/`layer_rqlv` came back as `1e6` even at normal incidence
// where `cos <= 1e-6` is false. `emit_glint_reflection_lobe` (and the
// anisotropic lobe) wrote `select(1.0e6, <lambda>, cos <= 1e-6)`, but WGSL
// `select(f, t, cond)` returns `t` when `cond` holds, so the arms were inverted:
// the 1e6 backstop applied in the ordinary case and collapsed the lobe to zero.
// They now use `select(<lambda>, 1.0e6, cos <= 1e-6)` like `layer_lv/layer_ll`.
//
// Tolerance: both sides evaluate the same two-scale GGX expression over the
// same 8-lobe half-vector quadrature (the branch split is shared, not a source
// of disagreement); what differs is the GPU's f32 evaluation order through the
// NDF/Smith/Fresnel terms. Measured on this fixture: max_abs = 1.330e-3,
// max_rel = 6.62e-4 on responses up to 28.2, so the shared
// `ROUGH_RESPONSE_TOLERANCE` (3.0e-3) leaves a 2.3x margin over the observed
// worst lane and stays the same contract bound as the other layered tests.
#[test]
fn physical_gpu_glinted_layers_match_cpu_across_density_and_scale() {
    use prism_render_material::InterfaceGlint;
    let surfaces = [
        GpuSurfaceParameters {
            base_color: [1.0; 4],
            base_weight: 1.0,
            specular_weight: 0.0,
            specular_roughness: 0.0,
            ..Default::default()
        },
        GpuSurfaceParameters {
            base_color: [0.0, 0.0, 0.0, 1.0],
            base_weight: 1.0,
            specular_weight: 0.0,
            specular_roughness: 0.0,
            ..Default::default()
        },
        GpuSurfaceParameters {
            base_color: [0.0, 0.0, 0.0, 1.0],
            base_weight: 1.0,
            specular_weight: 0.0,
            specular_roughness: 0.0,
            ..Default::default()
        },
    ];
    let beams = [[1.0f32; 3], [0.0; 3], [1.0; 3]];
    let absorption = [[0.0f32; 3]; 2];
    let thickness = [0.0f32; 2];
    let roughness = [0.8f32, 0.8];
    let eta = [(1.0f32, 1.5f32), (1.5, 1.2)];
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    // The glint-free interface is the reference the mixture must stay near.
    let plain = build_rough_stack(
        &roughness,
        &eta,
        false,
        &surfaces,
        &beams,
        &absorption,
        &thickness,
        None,
    );
    let plain_expected = rough_cpu_response(&plain.program, &plain.terminals);
    for (density, scale, bound) in [(0.5f32, 0.5f32, false), (1.0, 0.1, false), (0.5, 0.5, true)]
    {
        let glints = [InterfaceGlint::new(scale, density).unwrap(); 2];
        let stack = build_glint_stack(
            &roughness,
            &eta,
            &glints,
            &surfaces,
            &beams,
            &absorption,
            &thickness,
        );
        let Some((f, layout)) = rough_gpu_fixture(&stack.program, bound, &stack.terminals) else {
            return;
        };
        // A bound fixture reads its interface parameters from the parameter
        // heap, so it has to be run with the compiled layout; passing `None`
        // leaves the block unwritten and the shader's validation returns the
        // invalid zero response.
        let gpu = rough_gpu_run(
            &f,
            layout.as_ref(),
            &stack.program,
            &stack.terminals,
            &[],
            None,
        );
        let expected = rough_cpu_response(&stack.program, &stack.terminals);
        let label = format!("glint_d{density}_s{scale}_bound{bound}");
        compare_rough_output(&label, &gpu, &expected, &mut max_abs, &mut max_rel);
        // A narrowed lobe at density one is a real change, not a no-op: the
        // CPU oracle itself must move away from the single-lobe interface.
        let mut moved = 0.0f32;
        for channel in 0..3 {
            moved = moved.max((expected.direct[channel] - plain_expected.direct[channel]).abs());
        }
        assert!(
            moved > 1.0e-5,
            "{label}: the mixture did not change the CPU response ({moved})"
        );
    }
    assert!(
        max_abs < ROUGH_RESPONSE_TOLERANCE,
        "glint GPU vs CPU: max_abs={max_abs:e} max_rel={max_rel:e} tolerance={ROUGH_RESPONSE_TOLERANCE:e}"
    );
    eprintln!("[glint-gpu] max_abs={max_abs:e} max_rel={max_rel:e}");
}

struct RoughGpuOutput {
    response: [f32; 16],
    hdr: [f32; 4],
}

fn rough_gpu_fixture(
    program: &OpticalProgram,
    bound: bool,
    terminals: &[DirectionalOpticalTerminal],
) -> Option<(Fixture, Option<Arc<DirectionalParameterLayout>>)> {
    rough_gpu_fixture_with(program, bound, terminals, DirectionalCodegenOptions::default())
}

/// [`rough_gpu_fixture`] with explicit compile options, so a test can build the
/// same stack in three-channel and spectral film mode.
fn rough_gpu_fixture_with(
    program: &OpticalProgram,
    bound: bool,
    terminals: &[DirectionalOpticalTerminal],
    options: DirectionalCodegenOptions,
) -> Option<(Fixture, Option<Arc<DirectionalParameterLayout>>)> {
    let layout = if bound {
        Some(Arc::new(
            DirectionalParameterLayout::compile(program).unwrap(),
        ))
    } else {
        None
    };
    let body = if let Some(layout) = &layout {
        compile_bound_directional_response_body_with(program, layout, options).unwrap()
    } else {
        let schema = ClosureSchemaId::new(ROUGH_STACK_SCHEMA);
        let resolver = |s: ClosureSchemaId, h: u64| {
            if s == schema {
                terminals.get(h.checked_sub(1)? as usize).copied()
            } else {
                None
            }
        };
        compile_directional_optical_response_body_with(program, &resolver, options).unwrap()
    };
    let mut tables = prism_render_material::MaterialExecutionTables::builtin();
    tables
        .register_optical_program_with_sources(program.clone(), body, None)
        .unwrap();
    let link = tables.registered_response_wgsl();
    let f = fixture_with_layer_texture_capacity(Some(&link), Some(&tables), 2048, 2, 1)?;
    Some((f, layout))
}

fn rough_slot_terminals(
    layout: &DirectionalParameterLayout,
    program: &OpticalProgram,
    terminals: &[DirectionalOpticalTerminal],
) -> Vec<DirectionalOpticalTerminal> {
    layout
        .slots()
        .iter()
        .map(|slot| {
            let hash = match program
                .nodes()
                .iter()
                .find(|n| n.id == slot.node)
                .unwrap()
                .op
            {
                prism_render_material::OpticalOp::SurfaceClosure { content_hash, .. } => {
                    content_hash
                }
                _ => unreachable!(),
            };
            terminals[hash as usize - 1]
        })
        .collect()
}

fn rough_gpu_run(
    f: &Fixture,
    layout: Option<&Arc<DirectionalParameterLayout>>,
    program: &OpticalProgram,
    terminals: &[DirectionalOpticalTerminal],
    overrides: &[(OpticalNodeId, RoughInput)],
    raw_patch: Option<(OpticalNodeId, usize, u32)>,
) -> RoughGpuOutput {
    let queue = f.runtime.queue();
    let target = f.target;
    let (mut header, mut heap) = canonical_surface([1.0; 4], 1.0);
    if let Some(layout) = layout {
        let slot_terminals = rough_slot_terminals(layout, program, terminals);
        let mut block = DirectionalParameterBlock::new(layout.clone(), slot_terminals).unwrap();
        for slot in layout.inputs() {
            let value = overrides
                .iter()
                .find(|(node, _)| *node == slot.node)
                .map(|(_, value)| *value)
                .unwrap_or(slot.default);
            block.set_input(slot.node, value).unwrap();
        }
        header.optical_parameter_offset = heap.len() as u32;
        header.optical_parameter_size = layout.word_count();
        heap.extend(block.pack_for_owner(
            header.parameter_offset,
            header.texture_offset,
            header.generation,
            header.revision,
        ));
        if let Some((node, word, bits)) = raw_patch {
            let base = header.optical_parameter_offset as usize;
            let slot = layout
                .inputs()
                .iter()
                .find(|slot| slot.node == node)
                .unwrap();
            heap[base + slot.offset_words as usize + word] = bits;
        }
    } else {
        assert!(raw_patch.is_none(), "raw lane patches require the bound path");
    }
    header.execution_plan_index = 0;
    header.execution_program_index = 0;
    queue.write_buffer(f.headers, 0, cast_slice(&[header; 4]));
    queue.write_buffer(f.parameters, 0, cast_slice(&heap));
    queue.write_buffer(
        f.execution_plans,
        0,
        cast_slice(&[0u32, u32::MAX, 0, 0, 0, 0, 0, 0]),
    );
    let write = |texture, bytes: &[u8]| {
        queue.write_texture(
            rhi::TextureWrite {
                texture,
                mip_level: 0,
                origin: [0, 0, 0],
                size: Extent3d::new_2d(1, 1),
            },
            bytes,
            rhi::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(bytes.len() as u32),
                rows_per_image: Some(1),
            },
        )
    };
    for t in [
        target.position_x_texture(),
        target.position_y_texture(),
        target.position_z_texture(),
    ] {
        write(t, &0.0f32.to_le_bytes());
    }
    write(
        target.normal_texture(),
        &half_rgba_bytes([0.0, 1.0, 0.0, 1.0]),
    );
    write(target.albedo_texture(), &[255; 4]);
    write(target.surface_id_texture(), &1u32.to_le_bytes());
    write(
        target.surface_data_texture(),
        &half_rgba_bytes([0.0, 0.0, 0.0, 1.0]),
    );
    write(
        target.surface_material_a_texture(),
        &half_rgba_bytes([1.0, 0.0, 0.0, -1.0]),
    );
    write(
        target.surface_material_b_texture(),
        &half_rgba_bytes([0.3, 1.0, 0.0, 0.0]),
    );
    write(
        target.surface_material_c_texture(),
        &0x13008080u32.to_le_bytes(),
    );
    let mut encoder = CommandEncoder::new();
    encoder.push_compute_pass(None, composite_commands(f.pass));
    queue.submit(&[encoder.finish()]);
    assert!(queue.wait_idle());
    let hdr = queue
        .read_texture_rgba16f(target.texture(), WIDTH, HEIGHT)
        .unwrap();
    let words = queue
        .read_buffer(f.pass.response_output, f.pass.response_output_size_bytes)
        .unwrap();
    let words = cast_slice::<u8, f32>(&words);
    let mut response = [0.0f32; 16];
    response.copy_from_slice(&words[..16]);
    RoughGpuOutput {
        response,
        hdr: hdr[0],
    }
}

struct RoughProvider(Vec<DirectionalOpticalTerminal>);

impl LayeredSurfaceProvider for RoughProvider {
    fn terminal(
        &self,
        _: ClosureSchemaId,
        h: u64,
        _: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        let mut t = *self.0.get(h.checked_sub(1)? as usize)?;
        t.normal = [t.normal[1], t.normal[2], t.normal[0]];
        t.tangent = [t.tangent[1], t.tangent[2], t.tangent[0]];
        LayeredTerminal::from_sampled_parameters(
            &t.parameters,
            t.normal,
            t.tangent,
            t.beam_transmittance,
        )
        .ok()
    }

    fn parameter_blend(
        &self,
        _: &OpticalProgram,
        _: OpticalNodeId,
        _: Option<&DirectionalParameterBlock>,
        _: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        None
    }
}

fn rough_cpu_response(
    program: &OpticalProgram,
    terminals: &[DirectionalOpticalTerminal],
) -> prism_render_shading::ResponseOutput {
    rough_cpu_response_with(
        program,
        terminals,
        prism_render_material::FilmSpectrum::ThreeChannel,
    )
}

/// [`rough_cpu_response`] with an explicit film evaluation mode: the CPU oracle
/// of the spectral GPU path.
fn rough_cpu_response_with(
    program: &OpticalProgram,
    terminals: &[DirectionalOpticalTerminal],
    spectrum: prism_render_material::FilmSpectrum,
) -> prism_render_shading::ResponseOutput {
    let cpu = CompiledLayeredResponse::compile(program.clone())
        .unwrap()
        .with_film_spectrum(spectrum);
    let mut work = cpu.workspace();
    let ctx = LayeredShadingContext {
        frame: ShadingFrame {
            normal: [0.0, 1.0, 0.0],
            view: [0.0, 1.0, 0.0],
            tangent: [0.0, 0.0, 1.0],
            bitangent: [1.0, 0.0, 0.0],
        },
        geometry_normal: [0.0, 1.0, 0.0],
        position: [0.0; 3],
        uv: [0.0; 2],
        uv_footprint: None,
        uv_footprint_area: None,
    };
    cpu.prepare(&mut work, &RoughProvider(terminals.to_vec()), &ctx)
        .unwrap();
    cpu.integrate_direct_samples(
        &mut work,
        [DirectLightSample {
            direction: ROUGH_LIGHT_DIRECTION,
            illuminance: ROUGH_LIGHT,
            visibility: 1.0,
        }],
        1,
        &ShadingQuality::High.budget(),
    )
    .unwrap()
}

fn compare_rough_output(
    label: &str,
    gpu: &RoughGpuOutput,
    expected: &prism_render_shading::ResponseOutput,
    max_abs: &mut f32,
    max_rel: &mut f32,
) {
    let groups = [
        (0usize, expected.direct),
        (9usize, expected.transmission),
        (12usize, expected.emission),
    ];
    for (offset, values) in groups {
        for channel in 0..3 {
            let actual = gpu.response[offset + channel];
            let target = values[channel];
            let error = (actual - target).abs();
            *max_abs = max_abs.max(error);
            *max_rel = max_rel.max(error / target.abs().max(1.0e-3));
            assert!(
                actual.is_finite(),
                "{label}: response lane {} is not finite",
                offset + channel
            );
            assert!(
                error < ROUGH_RESPONSE_TOLERANCE,
                "{label}: response lane {} GPU {actual} CPU {target} abs error {error}",
                offset + channel
            );
        }
    }
    let radiance = expected.radiance();
    for channel in 0..3 {
        let actual = gpu.hdr[channel];
        let target = radiance[channel];
        let error = (actual - target).abs();
        *max_abs = max_abs.max(error);
        *max_rel = max_rel.max(error / target.abs().max(1.0e-3));
        assert!(
            actual.is_finite(),
            "{label}: HDR channel {channel} is not finite"
        );
        // HDR radiance is attached as rgba16float, so the stored value carries
        // half-precision rounding (~1e-3 relative) on top of shader arithmetic
        // differences. The physical reflection lobe raises the peak radiance,
        // so the absolute floor scales with the target magnitude.
        let tolerance = ROUGH_HDR_TOLERANCE.max(target.abs() * 1.0e-3);
        assert!(
            error < tolerance,
            "{label}: HDR channel {channel} GPU {actual} CPU {target} abs error {error}"
        );
    }
    assert_eq!(
        gpu.response[15], expected.alpha,
        "{label}: response alpha must match the expected coverage"
    );
    assert!(
        (gpu.hdr[3] - expected.alpha).abs() < 0.001,
        "{label}: HDR alpha {} CPU {}",
        gpu.hdr[3],
        expected.alpha
    );
}

#[derive(Clone, Copy, Debug)]
enum RoughDagTopology {
    MixedLayers,
    CoverageStack,
    LayerOverMix,
}

impl RoughDagTopology {
    fn interfaces(self) -> usize {
        match self {
            Self::MixedLayers | Self::CoverageStack => 2,
            Self::LayerOverMix => 1,
        }
    }

    fn surfaces(self) -> usize {
        match self {
            Self::MixedLayers => 4,
            Self::CoverageStack | Self::LayerOverMix => 3,
        }
    }
}

struct RoughDag {
    program: OpticalProgram,
    interfaces: Vec<OpticalNodeId>,
    terminals: Vec<DirectionalOpticalTerminal>,
}

fn build_rough_dag(
    topology: RoughDagTopology,
    roughness: &[f32],
    eta: &[(f32, f32)],
    surfaces: &[GpuSurfaceParameters],
    beams: &[[f32; 3]],
    absorption: &[[f32; 3]],
    thickness: &[f32],
    tilted: Option<[f32; 3]>,
) -> RoughDag {
    assert_eq!(eta.len(), topology.interfaces());
    assert_eq!(roughness.len(), topology.interfaces());
    assert_eq!(surfaces.len(), topology.surfaces());
    assert_eq!(beams.len(), surfaces.len());
    assert_eq!(absorption.len(), topology.interfaces());
    assert_eq!(thickness.len(), topology.interfaces());
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(ROUGH_STACK_SCHEMA);
    let handles: Vec<_> = (1..=surfaces.len() as u64)
        .map(|hash| b.surface_with_content_hash(schema, hash).unwrap())
        .collect();
    let mut interfaces = Vec::new();
    let root = match topology {
        RoughDagTopology::MixedLayers => {
            let interface_a = b.rough_interface(eta[0].0, eta[0].1, roughness[0]).unwrap();
            let interface_b = b.rough_interface(eta[1].0, eta[1].1, roughness[1]).unwrap();
            interfaces = vec![interface_a.node_id(), interface_b.node_id()];
            let medium_a = b.medium(absorption[0], thickness[0]).unwrap();
            let medium_b = b.medium(absorption[1], thickness[1]).unwrap();
            let layer_a = b
                .layer(handles[0], handles[1], interface_a, medium_a)
                .unwrap();
            let layer_b = b
                .layer(handles[2], handles[3], interface_b, medium_b)
                .unwrap();
            let weight = b.scalar(0.35).unwrap();
            b.mix(layer_a, layer_b, weight).unwrap()
        }
        RoughDagTopology::CoverageStack => {
            let outer = b.rough_interface(eta[0].0, eta[0].1, roughness[0]).unwrap();
            let inner = b.rough_interface(eta[1].0, eta[1].1, roughness[1]).unwrap();
            interfaces = vec![outer.node_id(), inner.node_id()];
            let outer_medium = b.medium(absorption[0], thickness[0]).unwrap();
            let inner_medium = b.medium(absorption[1], thickness[1]).unwrap();
            let inner_layer = b
                .layer(handles[1], handles[2], inner, inner_medium)
                .unwrap();
            let outer_layer = b
                .layer(handles[0], inner_layer, outer, outer_medium)
                .unwrap();
            let mask = b.coverage_mask(0.85).unwrap();
            b.coverage(outer_layer, mask).unwrap()
        }
        RoughDagTopology::LayerOverMix => {
            let interface = b.rough_interface(eta[0].0, eta[0].1, roughness[0]).unwrap();
            interfaces = vec![interface.node_id()];
            let medium = b.medium(absorption[0], thickness[0]).unwrap();
            let weight = b.scalar(0.4).unwrap();
            let bottom = b.mix(handles[1], handles[2], weight).unwrap();
            b.layer(handles[0], bottom, interface, medium).unwrap()
        }
    };
    let program = b.finish(root, Default::default()).unwrap();
    let mut terminals: Vec<_> = surfaces
        .iter()
        .zip(beams)
        .map(|(surface, beam)| DirectionalOpticalTerminal::new(*surface, *beam).unwrap())
        .collect();
    if let Some(world_normal) = tilted {
        // The surface frame reconstructs world = [stored[1], stored[2], stored[0]].
        terminals[0].normal = [world_normal[2], world_normal[0], world_normal[1]];
    }
    RoughDag {
        program,
        interfaces,
        terminals,
    }
}

fn rough_dag_inputs(
    topology: RoughDagTopology,
) -> (
    Vec<GpuSurfaceParameters>,
    Vec<[f32; 3]>,
    Vec<[f32; 3]>,
    Vec<f32>,
) {
    match topology {
        RoughDagTopology::MixedLayers => {
            let (top_a, bottom_a) = rough_surface_pair(false);
            let top_b = GpuSurfaceParameters {
                base_color: [0.12, 0.18, 0.3, 1.0],
                specular_roughness: 0.35,
                base_weight: 0.4,
                ..Default::default()
            };
            let bottom_b = GpuSurfaceParameters {
                base_color: [0.5, 0.3, 0.2, 1.0],
                base_metalness: 0.8,
                specular_roughness: 0.5,
                ..Default::default()
            };
            (
                vec![top_a, bottom_a, top_b, bottom_b],
                vec![[0.7; 3], [0.0; 3], [0.85, 0.75, 0.6], [0.0; 3]],
                vec![[0.1, 0.3, 0.7], [0.05, 0.1, 0.2]],
                vec![0.5, 0.25],
            )
        }
        RoughDagTopology::CoverageStack => {
            let (top, substrate) = rough_surface_pair(false);
            let middle = GpuSurfaceParameters {
                base_color: [0.05, 0.15, 0.25, 1.0],
                specular_roughness: 0.29,
                base_weight: 0.12,
                ..Default::default()
            };
            (
                vec![top, middle, substrate],
                vec![[0.7; 3], [0.85, 0.75, 0.6], [0.0; 3]],
                vec![[0.08, 0.12, 0.16], [0.04, 0.06, 0.08]],
                vec![0.2, 0.1],
            )
        }
        RoughDagTopology::LayerOverMix => {
            let (top, substrate) = rough_surface_pair(false);
            let other = GpuSurfaceParameters {
                base_color: [0.6, 0.2, 0.15, 1.0],
                base_metalness: 0.6,
                specular_roughness: 0.55,
                emission_color: [0.1, 0.2, 0.3, 1.0],
                emission_luminance: 0.2,
                ..Default::default()
            };
            (
                vec![top, substrate, other],
                vec![[0.7; 3], [0.0; 3], [0.6; 3]],
                vec![[0.06, 0.09, 0.12]],
                vec![0.18],
            )
        }
    }
}

#[test]
fn physical_gpu_rough_linear_stack_matches_cpu_across_roughness_and_ior() {
    struct Case {
        label: &'static str,
        roughness: &'static [f32],
        eta: &'static [(f32, f32)],
        tilted: Option<[f32; 3]>,
    }
    let cases = [
        Case {
            label: "2l_r0_eta1.2",
            roughness: &[0.0, 0.0],
            eta: &[(1.0, 1.2), (1.5, 1.2)],
            tilted: None,
        },
        Case {
            label: "2l_r0_eta1.0",
            roughness: &[0.0, 0.0],
            eta: &[(1.5, 1.2), (1.0, 1.2)],
            tilted: None,
        },
        Case {
            label: "2l_r0.1_0.3",
            roughness: &[0.1, 0.3],
            eta: &[(1.0, 1.2), (1.5, 1.2)],
            tilted: None,
        },
        Case {
            label: "2l_r0.4_0.2",
            roughness: &[0.4, 0.2],
            eta: &[(1.0, 1.5), (1.5, 1.2)],
            tilted: None,
        },
        Case {
            label: "2l_r0.8_0.8",
            roughness: &[0.8, 0.8],
            eta: &[(1.0, 1.5), (1.5, 1.2)],
            tilted: None,
        },
        Case {
            label: "2l_low_eta",
            roughness: &[0.4, 0.6],
            eta: &[(1.0, 1.05), (1.5, 1.2)],
            tilted: None,
        },
        Case {
            label: "2l_high_eta",
            roughness: &[0.4, 0.6],
            eta: &[(1.0, 2.4), (1.5, 1.2)],
            tilted: None,
        },
        Case {
            label: "2l_tilted_transmit",
            roughness: &[0.4, 0.6],
            eta: &[(1.5, 1.0), (1.5, 1.2)],
            tilted: Some([0.5, 0.8660254, 0.0]),
        },
        Case {
            label: "2l_tilted_tir",
            roughness: &[0.4, 0.6],
            eta: &[(1.5, 1.0), (1.5, 1.2)],
            tilted: Some([0.9, 0.4358899, 0.0]),
        },
        Case {
            label: "2l_grazing_facing",
            roughness: &[0.4, 0.6],
            eta: &[(1.5, 1.0), (1.5, 1.2)],
            tilted: Some([0.999999, 0.0014, 0.0]),
        },
        Case {
            label: "3l_r0.2_0.5_0.8",
            roughness: &[0.2, 0.5, 0.8],
            eta: &[(1.0, 1.2), (1.5, 1.2), (1.0, 1.4)],
            tilted: None,
        },
    ];
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut tested = 0usize;
    for case in &cases {
        let layers = case.roughness.len();
        let (top_surface, bottom_surface) = rough_surface_pair(false);
        let mut surfaces = vec![top_surface, bottom_surface];
        for _ in 0..layers.saturating_sub(1) {
            surfaces.push(GpuSurfaceParameters {
                base_color: [0.05, 0.15, 0.25, 1.0],
                specular_roughness: 0.29,
                base_weight: 0.12,
                ..Default::default()
            });
        }
        let mut beams = vec![[0.85, 0.75, 0.6]; layers + 1];
        beams[0] = [0.7; 3];
        beams[1] = [0.0; 3];
        let absorption = vec![[0.1, 0.3, 0.7]; layers];
        let thickness = vec![0.5; layers];
        let stack = build_rough_stack(
            case.roughness,
            case.eta,
            false,
            &surfaces,
            &beams,
            &absorption,
            &thickness,
            case.tilted,
        );
        let Some((f, _)) = rough_gpu_fixture(&stack.program, false, &stack.terminals) else {
            return;
        };
        let gpu = rough_gpu_run(&f, None, &stack.program, &stack.terminals, &[], None);
        let expected = rough_cpu_response(&stack.program, &stack.terminals);
        compare_rough_output(case.label, &gpu, &expected, &mut max_abs, &mut max_rel);
        if case.roughness.iter().all(|roughness| *roughness == 0.0) {
            // r=0 on the rough-capable path must match an equivalent smooth stack.
            let smooth = build_rough_stack(
                case.roughness,
                case.eta,
                true,
                &surfaces,
                &beams,
                &absorption,
                &thickness,
                case.tilted,
            );
            let smooth_expected = rough_cpu_response(&smooth.program, &smooth.terminals);
            compare_rough_output(
                &format!("{}_vs_smooth", case.label),
                &gpu,
                &smooth_expected,
                &mut max_abs,
                &mut max_rel,
            );
        }
        tested += 1;
        eprintln!("[rough-static] {} ok", case.label);
    }
    eprintln!("[rough-static] tested={tested} max_abs={max_abs:.6} max_rel={max_rel:.6}");
}

#[test]
fn physical_gpu_scattering_media_match_cpu_two_flux_media() {
    // The shader twins (`prism_layer_medium_beam`, `prism_layer_medium_reflection`)
    // split the scattered share between the forward beam and a back-scatter lobe
    // over the two-flux slab; both the static and the bound dispatch path must
    // reproduce the CPU pair exactly, and a scattering medium must move the
    // response away from the absorption-only stack.
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let cases: [(&str, &[f32], &[(f32, f32)], &[f32], &[f32]); 4] = [
        ("2l_mixed", &[0.2, 0.5], &[(1.0, 1.4), (1.5, 1.2)], &[0.0, 0.5], &[0.0, 0.0]),
        ("2l_both", &[0.1, 0.3], &[(1.0, 1.5), (1.5, 1.2)], &[0.4, 0.4], &[0.0, 0.0]),
        (
            "3l_middle",
            &[0.3, 0.2, 0.4],
            &[(1.0, 1.4), (1.4, 1.2), (1.2, 1.6)],
            &[0.0, 0.6, 0.0],
            &[0.0, 0.0, 0.0],
        ),
        // Forward anisotropy only delta-scales the baked coefficient
        // (`0.5 * (1 - 0.6) = 0.2`), so both dispatches must stay on the CPU
        // pair while the emitted register differs from the isotropic stack.
        (
            "2l_forward",
            &[0.2, 0.5],
            &[(1.0, 1.4), (1.5, 1.2)],
            &[0.0, 0.5],
            &[0.0, 0.6],
        ),
    ];
    for (label, roughness, eta, scattering, anisotropy) in cases {
        let layers = roughness.len();
        let (top_surface, bottom_surface) = rough_surface_pair(false);
        let mut surfaces = vec![top_surface, bottom_surface];
        for _ in 1..layers {
            surfaces.push(GpuSurfaceParameters {
                base_color: [0.05, 0.15, 0.25, 1.0],
                specular_roughness: 0.29,
                base_weight: 0.12,
                ..Default::default()
            });
        }
        let mut beams = vec![[0.85, 0.75, 0.6]; layers + 1];
        beams[0] = [0.7; 3];
        beams[1] = [0.0; 3];
        let absorption = vec![[0.1, 0.3, 0.7]; layers];
        let thickness = vec![0.5; layers];
        let stack = build_scattering_stack(
            roughness,
            eta,
            false,
            &surfaces,
            &beams,
            &absorption,
            scattering,
            &thickness,
            anisotropy,
            None,
        );
        let plain = build_rough_stack(
            roughness,
            eta,
            false,
            &surfaces,
            &beams,
            &absorption,
            &thickness,
            None,
        );
        let expected = rough_cpu_response(&stack.program, &stack.terminals);
        if label == "2l_forward" {
            // Forward anisotropy only delta-scales the baked coefficient, so the
            // whole response must equal an isotropic stack authored at the scaled
            // value (`0.5 * (1 - 0.6) = 0.2`) while the program hash still moves
            // because `g` itself is hashed.
            let scaled = build_scattering_stack(
                roughness,
                eta,
                false,
                &surfaces,
                &beams,
                &absorption,
                &[0.0, 0.2],
                &thickness,
                &[0.0, 0.0],
                None,
            );
            let scaled_expected = rough_cpu_response(&scaled.program, &scaled.terminals);
            for channel in 0..3 {
                assert!(
                    (scaled_expected.direct[channel] - expected.direct[channel]).abs() < 1.0e-6,
                    "delta-scaled twin differs on channel {channel}: {} against {}",
                    scaled_expected.direct[channel],
                    expected.direct[channel]
                );
            }
            assert_ne!(
                scaled.program.hash().get(),
                stack.program.hash().get(),
                "the anisotropy itself must stay in the hash"
            );
        }
        let plain_expected = rough_cpu_response(&plain.program, &plain.terminals);
        let mut moved = 0.0f32;
        for channel in 0..3 {
            moved = moved.max((expected.direct[channel] - plain_expected.direct[channel]).abs());
        }
        assert!(
            moved > 1.0e-5,
            "{label}: scattering did not move the CPU response ({moved:e})"
        );
        for bound in [false, true] {
            let Some((f, layout)) = rough_gpu_fixture(&stack.program, bound, &stack.terminals) else {
                return;
            };
            let gpu = rough_gpu_run(
                &f,
                layout.as_ref(),
                &stack.program,
                &stack.terminals,
                &[],
                None,
            );
            let name = format!("{label}_bound{bound}");
            compare_rough_output(&name, &gpu, &expected, &mut max_abs, &mut max_rel);
            eprintln!("[scatter-gpu] {name} ok moved={moved:e}");
        }
    }
    // `compare_rough_output` already holds every response lane to
    // ROUGH_RESPONSE_TOLERANCE absolute and every HDR channel to a magnitude
    // scaled half-precision bound. The aggregate here is therefore relative: an
    // absolute aggregate would be dominated by the rgba16float quantisation of
    // the HDR target, which the scattering stacks raise above the magnitude the
    // absolute floor was calibrated for.
    assert!(
        max_rel < 1.0e-3,
        "scattering GPU vs CPU: max_rel={max_rel:e} max_abs={max_abs:e}"
    );
    eprintln!("[scatter-gpu] max_rel={max_rel:e} max_abs={max_abs:e}");
}

#[test]
fn physical_gpu_rough_roughness_updates_at_runtime_without_rebuilding_the_pipeline() {
    let eta = [(1.0, 1.5), (1.5, 1.2)];
    let (top_surface, bottom_surface) = rough_surface_pair(false);
    let mid_surface = GpuSurfaceParameters {
        base_color: [0.05, 0.15, 0.25, 1.0],
        specular_roughness: 0.29,
        base_weight: 0.12,
        ..Default::default()
    };
    let surfaces = vec![top_surface, bottom_surface, mid_surface];
    let beams = [[0.7; 3], [0.0; 3], [0.85, 0.75, 0.6]];
    let absorption = [[0.1, 0.3, 0.7], [0.05, 0.1, 0.2]];
    let thickness = [0.5, 0.25];
    let initial = build_rough_stack(
        &[0.4, 0.3],
        &eta,
        false,
        &surfaces,
        &beams,
        &absorption,
        &thickness,
        None,
    );
    let Some((f, layout)) = rough_gpu_fixture(&initial.program, true, &initial.terminals) else {
        return;
    };
    let layout = layout.unwrap();
    for interface in &initial.interfaces {
        let slot = layout
            .inputs()
            .iter()
            .find(|slot| slot.node == *interface)
            .unwrap();
        assert!(slot.rough_capable, "rough interface must expose roughness");
    }
    // One compiled pipeline consumes a sequence of runtime lane-2 roughness
    // overrides; only the parameter heap is rewritten between runs.
    let sequence = [
        (0.05f32, 0.3f32),
        (0.5, 0.3),
        (0.9, 0.3),
        (0.5, 0.05),
        (0.5, 0.9),
        (0.0, 0.0),
    ];
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut previous: Option<[f32; 16]> = None;
    for (roughness_top, roughness_bottom) in sequence {
        let overrides = [
            (
                initial.interfaces[0],
                RoughInput::Interface {
                    eta_a: eta[0].0,
                    eta_b: eta[0].1,
                    roughness: roughness_top,
                    normal_variance: 0.0,
                },
            ),
            (
                initial.interfaces[1],
                RoughInput::Interface {
                    eta_a: eta[1].0,
                    eta_b: eta[1].1,
                    roughness: roughness_bottom,
                    normal_variance: 0.0,
                },
            ),
        ];
        let gpu = rough_gpu_run(
            &f,
            Some(&layout),
            &initial.program,
            &initial.terminals,
            &overrides,
            None,
        );
        // The CPU oracle bakes the same runtime values into static defaults of
        // an identically shaped graph; node identities must be unchanged.
        let reference = build_rough_stack(
            &[roughness_top, roughness_bottom],
            &eta,
            false,
            &surfaces,
            &beams,
            &absorption,
            &thickness,
            None,
        );
        assert_eq!(reference.program.nodes(), initial.program.nodes());
        assert_eq!(reference.program.root(), initial.program.root());
        let expected = rough_cpu_response(&reference.program, &reference.terminals);
        let label = format!("runtime r=({roughness_top},{roughness_bottom})");
        compare_rough_output(&label, &gpu, &expected, &mut max_abs, &mut max_rel);
        if let Some(previous) = previous {
            assert!(
                (0..15).any(|c| (gpu.response[c] - previous[c]).abs() > 1.0e-3),
                "{label}: changing runtime roughness must change the GPU response"
            );
        }
        previous = Some(gpu.response);
        eprintln!("[rough-runtime] {label} ok");
    }
    // Static defaults are untouched by runtime overrides.
    assert_eq!(initial.program.interface_roughness(initial.interfaces[0]), 0.4);
    assert_eq!(initial.program.interface_roughness(initial.interfaces[1]), 0.3);
    // Out-of-range runtime roughness must be rejected by the GPU validator.
    let invalid = rough_gpu_run(
        &f,
        Some(&layout),
        &initial.program,
        &initial.terminals,
        &[],
        Some((initial.interfaces[0], 2, 1.5f32.to_bits())),
    );
    assert!(
        invalid.response.iter().all(|value| *value == 0.0),
        "roughness > 1 must clear the response"
    );
    assert_eq!(invalid.hdr, [0.0; 4], "roughness > 1 must clear the HDR");
    // Smooth interfaces still reject lane 2: the layout exposes no roughness
    // and the GPU validator clears a nonzero lane-2 word.
    let smooth = build_rough_stack(
        &[0.0, 0.0],
        &eta,
        true,
        &surfaces,
        &beams,
        &absorption,
        &thickness,
        None,
    );
    let Some((smooth_f, smooth_layout)) = rough_gpu_fixture(&smooth.program, true, &smooth.terminals)
    else {
        return;
    };
    let smooth_layout = smooth_layout.unwrap();
    for interface in &smooth.interfaces {
        let slot = smooth_layout
            .inputs()
            .iter()
            .find(|slot| slot.node == *interface)
            .unwrap();
        assert!(!slot.rough_capable, "smooth interface must not expose roughness");
    }
    let mut smooth_block = DirectionalParameterBlock::new(
        smooth_layout.clone(),
        rough_slot_terminals(&smooth_layout, &smooth.program, &smooth.terminals),
    )
    .unwrap();
    assert!(
        smooth_block
            .set_input(
                smooth.interfaces[0],
                RoughInput::Interface {
                    eta_a: eta[0].0,
                    eta_b: eta[0].1,
                    roughness: 0.5,
                    normal_variance: 0.0,
                },
            )
            .is_err(),
        "smooth interface must reject runtime roughness"
    );
    let rejected = rough_gpu_run(
        &smooth_f,
        Some(&smooth_layout),
        &smooth.program,
        &smooth.terminals,
        &[],
        Some((smooth.interfaces[0], 2, 0.5f32.to_bits())),
    );
    assert!(
        rejected.response.iter().all(|value| *value == 0.0),
        "smooth interface must reject lane-2 roughness bits on GPU"
    );
    assert_eq!(rejected.hdr, [0.0; 4], "smooth lane-2 rejection must clear HDR");
    eprintln!(
        "[rough-runtime] tested={} max_abs={max_abs:.6} max_rel={max_rel:.6}",
        sequence.len()
    );
}

#[test]
fn physical_gpu_rough_linear_stack_energy_and_weight_semantics() {
    let pi = core::f32::consts::PI;
    let expected_lambert = [
        ROUGH_LIGHT[0] / pi,
        ROUGH_LIGHT[1] / pi,
        ROUGH_LIGHT[2] / pi,
    ];
    // `specular_roughness = 0` removes the residual Kulla-Conty multiscatter
    // floor that `f_avg(f0)` leaves even at `specular_weight = 0` (its
    // hemispherical average floors at 1/21): at roughness 0 the baked GGX
    // albedo saturates at 1, so the floor drops from ~2e-4 to ~2e-7. That
    // isolates the diffuse/interface energy this test is about.
    let black = GpuSurfaceParameters {
        base_color: [0.0, 0.0, 0.0, 1.0],
        base_weight: 1.0,
        specular_weight: 0.0,
        specular_roughness: 0.0,
        ..Default::default()
    };
    let white = GpuSurfaceParameters {
        base_color: [1.0; 4],
        base_weight: 1.0,
        specular_weight: 0.0,
        specular_roughness: 0.0,
        ..Default::default()
    };
    // Same materials at the default specular roughness, used to show what the
    // residual closed-interface direct actually is.
    let black_floor = GpuSurfaceParameters {
        specular_roughness: 0.5,
        ..black
    };
    let white_floor = GpuSurfaceParameters {
        specular_roughness: 0.5,
        ..white
    };
    let beams = [[1.0f32; 3], [0.0; 3], [1.0; 3]];
    let absorption = [[0.0f32; 3]; 2];
    let thickness = [0.0f32; 2];
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    // (a) Black top, white Lambertian substrate, lossless eta=1: the eight
    // equal lobe weights must sum to one on the round trip and the light entry
    // must not be weighted, so the stack returns exactly L/pi.
    {
        let surfaces = [black, white, black];
        let stack = build_rough_stack(
            &[0.4, 0.6],
            &[(1.0, 1.0), (1.0, 1.0)],
            false,
            &surfaces,
            &beams,
            &absorption,
            &thickness,
            None,
        );
        let Some((f, _)) = rough_gpu_fixture(&stack.program, false, &stack.terminals) else {
            return;
        };
        let gpu = rough_gpu_run(&f, None, &stack.program, &stack.terminals, &[], None);
        let expected = rough_cpu_response(&stack.program, &stack.terminals);
        compare_rough_output("energy_lossless", &gpu, &expected, &mut max_abs, &mut max_rel);
        for channel in 0..3 {
            let tolerance = expected_lambert[channel] * 1.0e-3;
            assert!(
                (gpu.response[channel] - expected_lambert[channel]).abs() < tolerance,
                "lossless white substrate channel {channel}: GPU {} expected {} (tolerance {tolerance})",
                gpu.response[channel],
                expected_lambert[channel]
            );
            assert!(
                gpu.response[9 + channel].abs() < 1.0e-5,
                "opaque stack must not transmit"
            );
            assert!(
                gpu.response[12 + channel].abs() < 1.0e-5,
                "emission-free stack must not emit"
            );
        }
        eprintln!(
            "[rough-energy] lossless direct={:?} expected={expected_lambert:?}",
            &gpu.response[..3]
        );
    }
    // (b) White Lambertian top, black substrate, rough interfaces, eta=1.5:
    // the top terminal's own lobe is unweighted by the lobe count and must
    // keep returning L/pi. The rough interfaces now additionally contribute
    // their bounded continuous Fresnel reflection lobe (F0 = 4% at 1.5) once
    // per interface, so the total direct is L/pi plus that reflection; GPU
    // and CPU must agree on both parts.
    {
        let surfaces = [white, black, black];
        let stack = build_rough_stack(
            &[0.8, 0.8],
            &[(1.0, 1.5), (1.5, 1.2)],
            false,
            &surfaces,
            &beams,
            &absorption,
            &thickness,
            None,
        );
        let Some((f, _)) = rough_gpu_fixture(&stack.program, false, &stack.terminals) else {
            return;
        };
        let gpu = rough_gpu_run(&f, None, &stack.program, &stack.terminals, &[], None);
        let expected = rough_cpu_response(&stack.program, &stack.terminals);
        compare_rough_output("energy_top_only", &gpu, &expected, &mut max_abs, &mut max_rel);
        for channel in 0..3 {
            let tolerance = expected_lambert[channel] * 1.0e-3;
            // The top Lambertian lobe itself must not be scaled by the branch
            // weight: the response can only be larger by the interface
            // reflection lobe (at most a few percent at eta = 1.5, r = 0.8).
            assert!(
                gpu.response[channel] >= expected_lambert[channel] - tolerance,
                "top Lambertian channel {channel}: GPU {} lost the top lobe (expected at least {})",
                gpu.response[channel],
                expected_lambert[channel]
            );
            assert!(
                gpu.response[channel] <= expected_lambert[channel] * 1.05 + tolerance,
                "top Lambertian channel {channel}: GPU {} exceeded the top lobe plus bounded interface reflection ({})",
                gpu.response[channel],
                expected_lambert[channel]
            );
            assert!(
                gpu.response[9 + channel].abs() < 1.0e-5,
                "black substrate must not transmit"
            );
            assert!(
                gpu.response[12 + channel].abs() < 1.0e-5,
                "emission-free stack must not emit"
            );
        }
        eprintln!("[rough-energy] top_only direct={:?}", &gpu.response[..3]);
    }
    // (c) Black top, white substrate, eta 1.5 -> 1.0 with a macro normal above
    // the critical angle: TIR closes the interface and no direct light reaches
    // the substrate. The residual direct at the default specular roughness is
    // the top terminal's own Kulla-Conty multiscatter floor (`f_avg(f0)` floors
    // at 1/21 even at `f0 = 0`), not rough-lobe leakage: a one-layer top-only
    // stack and the smooth interface (which never perturbs the normal) must
    // return exactly the same direct, and transmission/emission stay zero.
    {
        let surfaces = [black_floor, white_floor, black_floor];
        let tilted = Some([0.9, 0.4358899, 0.0]);
        let stack = build_rough_stack(
            &[0.0, 0.0],
            &[(1.5, 1.0), (1.5, 1.2)],
            false,
            &surfaces,
            &beams,
            &absorption,
            &thickness,
            tilted,
        );
        let Some((f, _)) = rough_gpu_fixture(&stack.program, false, &stack.terminals) else {
            return;
        };
        let gpu = rough_gpu_run(&f, None, &stack.program, &stack.terminals, &[], None);
        let expected = rough_cpu_response(&stack.program, &stack.terminals);
        compare_rough_output("energy_tir", &gpu, &expected, &mut max_abs, &mut max_rel);
        let top_only = build_rough_stack(
            &[0.0],
            &[(1.5, 1.0)],
            false,
            &[black_floor, black_floor],
            &beams[..2],
            &absorption[..1],
            &thickness[..1],
            tilted,
        );
        let top_only_expected = rough_cpu_response(&top_only.program, &top_only.terminals);
        let smooth = build_rough_stack(
            &[0.0, 0.0],
            &[(1.5, 1.0), (1.5, 1.2)],
            true,
            &surfaces,
            &beams,
            &absorption,
            &thickness,
            tilted,
        );
        let smooth_expected = rough_cpu_response(&smooth.program, &smooth.terminals);
        for channel in 0..3 {
            assert!(
                (gpu.response[channel] - expected.direct[channel]).abs() < 1.0e-5,
                "TIR GPU/CPU must agree within f32 error: GPU {:?} CPU {:?}",
                &gpu.response[..3],
                expected.direct
            );
            assert!(
                (expected.direct[channel] - top_only_expected.direct[channel]).abs() < 1.0e-5,
                "closed interface must only return the top terminal's own direct: stack {:?} top-only {:?}",
                expected.direct,
                top_only_expected.direct
            );
            assert!(
                (expected.direct[channel] - smooth_expected.direct[channel]).abs() < 1.0e-5,
                "rough r=0 and smooth TIR must agree (no rough-lobe leakage): rough {:?} smooth {:?}",
                expected.direct,
                smooth_expected.direct
            );
            assert!(
                gpu.response[channel].abs() < 1.0e-3,
                "TIR direct must stay at the top terminal's multiscatter floor: {:?}",
                &gpu.response[..3]
            );
            assert!(
                gpu.response[9 + channel].abs() < 1.0e-5,
                "TIR must not transmit"
            );
            assert!(
                gpu.response[12 + channel].abs() < 1.0e-5,
                "TIR must not emit"
            );
        }
        eprintln!(
            "[rough-energy] tir gpu_direct={:?} cpu_direct={:?} top_only={:?} smooth={:?} cpu_tr={:?} cpu_em={:?}",
            &gpu.response[..3],
            expected.direct,
            top_only_expected.direct,
            smooth_expected.direct,
            expected.transmission,
            expected.emission
        );
    }
    // (c2) Same TIR geometry with the specular multiscatter floor removed
    // (`specular_roughness = 0`): the closed interface then returns ~2e-7, so
    // the strict closure bound applies to both GPU and CPU.
    {
        let surfaces = [black, white, black];
        let tilted = Some([0.9, 0.4358899, 0.0]);
        let stack = build_rough_stack(
            &[0.0, 0.0],
            &[(1.5, 1.0), (1.5, 1.2)],
            false,
            &surfaces,
            &beams,
            &absorption,
            &thickness,
            tilted,
        );
        let Some((f, _)) = rough_gpu_fixture(&stack.program, false, &stack.terminals) else {
            return;
        };
        let gpu = rough_gpu_run(&f, None, &stack.program, &stack.terminals, &[], None);
        let expected = rough_cpu_response(&stack.program, &stack.terminals);
        compare_rough_output("energy_tir_closed", &gpu, &expected, &mut max_abs, &mut max_rel);
        assert!(
            gpu.response[..3].iter().all(|value| value.abs() < 1.0e-5),
            "TIR must close the interface once the specular floor is removed: GPU {:?} CPU {:?}",
            &gpu.response[..3],
            expected.direct
        );
        assert!(
            expected.direct.iter().all(|value| value.abs() < 1.0e-5),
            "CPU TIR must also close: {:?}",
            expected.direct
        );
        eprintln!("[rough-energy] tir_closed direct={:?}", &gpu.response[..3]);
    }
    eprintln!("[rough-energy] max_abs={max_abs:.6} max_rel={max_rel:.6}");
}

#[test]
fn physical_gpu_nonlinear_rough_dag_static_fallback_matches_cpu() {
    struct Case {
        label: &'static str,
        topology: RoughDagTopology,
        roughness: &'static [f32],
        eta: &'static [(f32, f32)],
        tilted: Option<[f32; 3]>,
    }
    let cases = [
        Case {
            label: "mix_head_on",
            topology: RoughDagTopology::MixedLayers,
            roughness: &[0.45, 0.65],
            eta: &[(1.0, 1.5), (1.5, 1.2)],
            tilted: None,
        },
        Case {
            label: "mix_low_eta",
            topology: RoughDagTopology::MixedLayers,
            roughness: &[0.3, 0.5],
            eta: &[(1.0, 1.05), (1.0, 1.2)],
            tilted: None,
        },
        Case {
            label: "mix_tilted_transmit",
            topology: RoughDagTopology::MixedLayers,
            roughness: &[0.4, 0.6],
            eta: &[(1.5, 1.0), (1.5, 1.2)],
            tilted: Some([0.5, 0.8660254, 0.0]),
        },
        Case {
            label: "mix_tilted_tir",
            topology: RoughDagTopology::MixedLayers,
            roughness: &[0.4, 0.6],
            eta: &[(1.5, 1.0), (1.5, 1.2)],
            tilted: Some([0.9, 0.4358899, 0.0]),
        },
        Case {
            label: "coverage_head_on",
            topology: RoughDagTopology::CoverageStack,
            roughness: &[0.3, 0.7],
            eta: &[(1.0, 1.5), (1.5, 1.0)],
            tilted: None,
        },
        Case {
            label: "coverage_high_eta",
            topology: RoughDagTopology::CoverageStack,
            roughness: &[0.8, 0.8],
            eta: &[(1.0, 2.4), (1.5, 1.2)],
            tilted: None,
        },
        Case {
            label: "coverage_tilted_transmit",
            topology: RoughDagTopology::CoverageStack,
            roughness: &[0.4, 0.6],
            eta: &[(1.5, 1.0), (1.5, 1.2)],
            tilted: Some([0.5, 0.8660254, 0.0]),
        },
        Case {
            label: "coverage_tilted_tir",
            topology: RoughDagTopology::CoverageStack,
            roughness: &[0.4, 0.6],
            eta: &[(1.5, 1.0), (1.5, 1.2)],
            tilted: Some([0.9, 0.4358899, 0.0]),
        },
        Case {
            label: "layer_over_mix_head_on",
            topology: RoughDagTopology::LayerOverMix,
            roughness: &[0.5],
            eta: &[(1.5, 1.0)],
            tilted: None,
        },
        Case {
            label: "layer_over_mix_low_eta",
            topology: RoughDagTopology::LayerOverMix,
            roughness: &[0.05],
            eta: &[(1.0, 1.05)],
            tilted: None,
        },
        Case {
            label: "layer_over_mix_tilted_transmit",
            topology: RoughDagTopology::LayerOverMix,
            roughness: &[0.4],
            eta: &[(1.5, 1.0)],
            tilted: Some([0.5, 0.8660254, 0.0]),
        },
        Case {
            label: "layer_over_mix_tilted_tir",
            topology: RoughDagTopology::LayerOverMix,
            roughness: &[0.4],
            eta: &[(1.5, 1.0)],
            tilted: Some([0.9, 0.4358899, 0.0]),
        },
    ];
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut tested = 0usize;
    for case in &cases {
        let (surfaces, beams, absorption, thickness) = rough_dag_inputs(case.topology);
        let stack = build_rough_dag(
            case.topology,
            case.roughness,
            case.eta,
            &surfaces,
            &beams,
            &absorption,
            &thickness,
            case.tilted,
        );
        assert!(
            linear_layer_stack(&stack.program).is_none(),
            "{}: nonlinear rough DAG must use the static fallback path",
            case.label
        );
        let plan = DirectionalTransportPlan::compile(
            &stack.program,
            prism_render_material::response_source::MAX_RESPONSE_BODY_BYTES,
        )
        .unwrap();
        assert!(plan.nodes.len() <= MAX_STATIC_EXPANDED_NODES);
        assert!(plan.scopes.len() <= MAX_EXPANDED_SCOPES);
        let mut path_branches = vec![1u64; plan.scopes.len()];
        for (index, scope) in plan.scopes.iter().enumerate().skip(1) {
            assert!(scope.parent < index);
            assert!(ROUGH_LOBE_COUNTS.contains(&scope.branch_count));
            assert!(scope.branch < scope.branch_count);
            path_branches[index] = path_branches[scope.parent] * scope.branch_count as u64;
            assert!(path_branches[index] <= MAX_LEAF_BRANCHES);
        }
        assert!(path_branches.iter().any(|branches| *branches > 1));
        assert!(plan.interface_lobes.values().any(|lobes| *lobes > 1));
        let Some((f, _)) = rough_gpu_fixture(&stack.program, false, &stack.terminals) else {
            return;
        };
        let gpu = rough_gpu_run(&f, None, &stack.program, &stack.terminals, &[], None);
        let expected = rough_cpu_response(&stack.program, &stack.terminals);
        compare_rough_output(case.label, &gpu, &expected, &mut max_abs, &mut max_rel);
        assert!(
            gpu.response[..16].iter().all(|value| value.is_finite())
                && gpu.hdr.iter().all(|value| value.is_finite()),
            "{}: GPU output must stay finite",
            case.label
        );
        assert!(
            gpu.response[..13].iter().all(|value| *value >= -1.0e-5),
            "{}: GPU response channels must stay non-negative: {:?}",
            case.label,
            &gpu.response[..13]
        );
        if case.tilted.is_none() {
            assert!(
                expected
                    .direct
                    .iter()
                    .chain(expected.transmission.iter())
                    .chain(expected.emission.iter())
                    .any(|value| *value > 1.0e-4),
                "{}: head-on case must carry a non-zero response",
                case.label
            );
        }
        tested += 1;
        eprintln!(
            "[rough-dag] {} nodes={} scopes={} branches={} max_abs={max_abs:.6} max_rel={max_rel:.6} ok",
            case.label,
            plan.nodes.len(),
            plan.scopes.len(),
            path_branches.iter().copied().max().unwrap_or(1),
        );
    }
    eprintln!("[rough-dag] tested={tested} max_abs={max_abs:.6} max_rel={max_rel:.6}");
}

#[test]
fn physical_gpu_nonlinear_rough_dag_runtime_roughness_updates_match_cpu() {
    let topology = RoughDagTopology::MixedLayers;
    let eta = [(1.0, 1.5), (1.5, 1.2)];
    let (surfaces, beams, absorption, thickness) = rough_dag_inputs(topology);
    let initial = build_rough_dag(
        topology,
        &[0.4, 0.3],
        &eta,
        &surfaces,
        &beams,
        &absorption,
        &thickness,
        None,
    );
    assert!(linear_layer_stack(&initial.program).is_none());
    let Some((f, layout)) = rough_gpu_fixture(&initial.program, true, &initial.terminals) else {
        return;
    };
    let layout = layout.unwrap();
    for interface in &initial.interfaces {
        let slot = layout
            .inputs()
            .iter()
            .find(|slot| slot.node == *interface)
            .unwrap();
        assert!(slot.rough_capable, "rough interface must expose roughness");
    }
    let sequence = [
        (0.05f32, 0.3f32),
        (0.5, 0.3),
        (0.9, 0.3),
        (0.5, 0.05),
        (0.5, 0.9),
        (0.0, 0.0),
    ];
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut previous: Option<[f32; 16]> = None;
    for (roughness_top, roughness_bottom) in sequence {
        let overrides = [
            (
                initial.interfaces[0],
                RoughInput::Interface {
                    eta_a: eta[0].0,
                    eta_b: eta[0].1,
                    roughness: roughness_top,
                    normal_variance: 0.0,
                },
            ),
            (
                initial.interfaces[1],
                RoughInput::Interface {
                    eta_a: eta[1].0,
                    eta_b: eta[1].1,
                    roughness: roughness_bottom,
                    normal_variance: 0.0,
                },
            ),
        ];
        let gpu = rough_gpu_run(
            &f,
            Some(&layout),
            &initial.program,
            &initial.terminals,
            &overrides,
            None,
        );
        // The CPU oracle bakes the same runtime values into static defaults of
        // an identically shaped graph; node identities must be unchanged.
        let reference = build_rough_dag(
            topology,
            &[roughness_top, roughness_bottom],
            &eta,
            &surfaces,
            &beams,
            &absorption,
            &thickness,
            None,
        );
        assert_eq!(reference.program.nodes(), initial.program.nodes());
        assert_eq!(reference.program.root(), initial.program.root());
        assert_eq!(reference.interfaces, initial.interfaces);
        let expected = rough_cpu_response(&reference.program, &reference.terminals);
        let label = format!("mix runtime r=({roughness_top},{roughness_bottom})");
        compare_rough_output(&label, &gpu, &expected, &mut max_abs, &mut max_rel);
        if let Some(previous) = previous {
            assert!(
                (0..15).any(|c| (gpu.response[c] - previous[c]).abs() > 1.0e-4),
                "{label}: changing runtime roughness must change the GPU response"
            );
        }
        previous = Some(gpu.response);
        eprintln!("[rough-dag-runtime] {label} ok");
    }
    // Static defaults are untouched by runtime overrides.
    assert_eq!(initial.program.interface_roughness(initial.interfaces[0]), 0.4);
    assert_eq!(initial.program.interface_roughness(initial.interfaces[1]), 0.3);
    // Out-of-range runtime roughness must be rejected by the GPU validator.
    let invalid = rough_gpu_run(
        &f,
        Some(&layout),
        &initial.program,
        &initial.terminals,
        &[],
        Some((initial.interfaces[0], 2, 1.5f32.to_bits())),
    );
    assert!(
        invalid.response.iter().all(|value| *value == 0.0),
        "roughness > 1 must clear the response"
    );
    assert_eq!(invalid.hdr, [0.0; 4], "roughness > 1 must clear the HDR");
    eprintln!(
        "[rough-dag-runtime] tested={} max_abs={max_abs:.6} max_rel={max_rel:.6}",
        sequence.len()
    );
}

mod layered_surface_matrix {
    include!("lighting_gpu_layered_matrix.rs");
}

/// Builds a linear layer stack whose interfaces may carry a thin film.
///
/// `films[k]` is the film on interface `k`, counted from the top of the stack.
fn build_filmed_stack(
    roughness: &[f32],
    eta: &[(f32, f32)],
    films: &[Option<(f32, f32)>],
    surfaces: &[GpuSurfaceParameters],
    beams: &[[f32; 3]],
    absorption: &[[f32; 3]],
    thickness: &[f32],
) -> RoughStack {
    let layers = roughness.len();
    assert_eq!(eta.len(), layers);
    assert_eq!(films.len(), layers);
    assert_eq!(surfaces.len(), layers + 1);
    assert_eq!(beams.len(), layers + 1);
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(ROUGH_STACK_SCHEMA);
    let handles: Vec<_> = (1..=(layers + 1) as u64)
        .map(|hash| b.surface_with_content_hash(schema, hash).unwrap())
        .collect();
    let top = handles[0];
    let substrate = handles[1];
    let mids = handles[2..].to_vec();
    let mut interfaces = vec![None; layers];
    let mut root = substrate;
    for k in (0..layers).rev() {
        let top_node = if k == 0 { top } else { mids[k - 1] };
        let film = films[k].map(|(ior, thickness_nm)| {
            prism_render_material::ThinFilm::new(ior, thickness_nm).unwrap()
        });
        let interface = b
            .layered_rough_interface(eta[k].0, eta[k].1, roughness[k], 0.0, None, film, None)
            .unwrap();
        interfaces[k] = Some(interface.node_id());
        let medium = b.medium(absorption[k], thickness[k]).unwrap();
        root = b.layer(top_node, root, interface, medium).unwrap();
    }
    let program = b.finish(root, Default::default()).unwrap();
    let terminals: Vec<_> = surfaces
        .iter()
        .zip(beams)
        .map(|(surface, beam)| DirectionalOpticalTerminal::new(*surface, *beam).unwrap())
        .collect();
    RoughStack {
        program,
        interfaces: interfaces.into_iter().map(Option::unwrap).collect(),
        terminals,
    }
}

#[test]
fn physical_gpu_filmed_layers_match_cpu_interference_response() {
    struct Case {
        label: &'static str,
        roughness: [f32; 2],
        eta: [(f32, f32); 2],
        films: [Option<(f32, f32)>; 2],
    }
    let cases = [
        Case {
            label: "smooth_thin_film",
            roughness: [0.0, 0.0],
            eta: [(1.0, 1.5), (1.5, 1.2)],
            films: [Some((1.38, 180.0)), None],
        },
        Case {
            label: "smooth_thick_film",
            roughness: [0.0, 0.0],
            eta: [(1.0, 1.5), (1.5, 1.2)],
            films: [Some((1.38, 520.0)), None],
        },
        Case {
            label: "rough_film",
            roughness: [0.35, 0.2],
            eta: [(1.0, 1.5), (1.5, 1.2)],
            films: [Some((1.38, 275.0)), None],
        },
        Case {
            label: "two_films",
            roughness: [0.25, 0.15],
            eta: [(1.0, 1.4), (1.4, 1.2)],
            films: [Some((2.05, 120.0)), Some((1.32, 240.0))],
        },
        Case {
            label: "film_tir",
            roughness: [0.3, 0.3],
            eta: [(1.5, 1.0), (1.5, 1.2)],
            films: [Some((1.38, 300.0)), None],
        },
        Case {
            label: "no_film_baseline",
            roughness: [0.35, 0.2],
            eta: [(1.0, 1.5), (1.5, 1.2)],
            films: [None, None],
        },
    ];
    let (top_surface, lower_surface) = rough_surface_pair(false);
    let surfaces = [top_surface, lower_surface, lower_surface];
    let beams = [[0.7; 3], [0.0; 3], [0.0; 3]];
    let absorption = [[0.0; 3], [0.12, 0.05, 0.02]];
    let thickness = [0.0, 0.4];
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut tested = 0;
    for case in &cases {
        let base = build_filmed_stack(
            &case.roughness,
            &case.eta,
            &[None, None],
            &surfaces,
            &beams,
            &absorption,
            &thickness,
        );
        let filmed = build_filmed_stack(
            &case.roughness,
            &case.eta,
            &case.films,
            &surfaces,
            &beams,
            &absorption,
            &thickness,
        );
        if case.label == "no_film_baseline" {
            assert_eq!(
                filmed.program.hash(),
                base.program.hash(),
                "a stack without an authored film must keep its program"
            );
        }
        for bound in [false, true] {
            let Some((f, layout)) = rough_gpu_fixture(&filmed.program, bound, &filmed.terminals)
            else {
                return;
            };
            let gpu = rough_gpu_run(
                &f,
                layout.as_ref(),
                &filmed.program,
                &filmed.terminals,
                &[],
                None,
            );
            let expected = rough_cpu_response(&filmed.program, &filmed.terminals);
            compare_rough_output(
                &format!("{}-{}", case.label, if bound { "bound" } else { "static" }),
                &gpu,
                &expected,
                &mut max_abs,
                &mut max_rel,
            );
            if case.films != [None, None] {
                let plain = rough_cpu_response(&base.program, &base.terminals);
                let shift = (0..3)
                    .map(|channel| (expected.direct[channel] - plain.direct[channel]).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    shift > 1.0e-3,
                    "{}: the authored film must change the response, shift {shift}",
                    case.label
                );
            }
            tested += 1;
        }
    }
    assert!(tested >= cases.len() * 2);
    eprintln!("[film] tested={tested} max_abs={max_abs:.6} max_rel={max_rel:.6}");
}


/// Spectral film mode against the CPU oracle: the generated sampler must match
/// the CPU spectral evaluation on both a coarse and a strong dispersion film,
/// statically and with a bound parameter layout, and the strong film must
/// actually move the response away from the three-channel path.
#[test]
fn physical_gpu_spectral_filmed_layers_match_cpu_sampler() {
    let spectral = DirectionalCodegenOptions {
        film_spectrum: prism_render_material::FilmSpectrum::Spectral,
    };
    let (top_surface, lower_surface) = rough_surface_pair(false);
    let surfaces = [top_surface, lower_surface, lower_surface];
    let beams = [[0.7; 3], [0.0; 3], [0.0; 3]];
    let absorption = [[0.0; 3], [0.12, 0.05, 0.02]];
    let thickness = [0.0, 0.4];
    let roughness = [0.35f32, 0.2];
    let eta = [(1.0f32, 1.5f32), (1.5, 1.2)];
    // One coarse film (small spectral error) and one strong dispersion film
    // (the case the three-channel path cannot represent).
    let stacks = [
        ("coarse_film", (1.38f32, 275.0f32), false),
        ("strong_dispersion_film", (2.35, 700.0), true),
    ];
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut tested = 0;
    for (label, film, must_separate) in stacks {
        let filmed = build_filmed_stack(
            &roughness,
            &eta,
            &[Some(film), None],
            &surfaces,
            &beams,
            &absorption,
            &thickness,
        );
        let expected = rough_cpu_response_with(
            &filmed.program,
            &filmed.terminals,
            prism_render_material::FilmSpectrum::Spectral,
        );
        let legacy = rough_cpu_response(&filmed.program, &filmed.terminals);
        let separation = (0..3)
            .map(|channel| (expected.direct[channel] - legacy.direct[channel]).abs())
            .fold(0.0f32, f32::max);
        if must_separate {
            assert!(
                separation > 1.0e-2,
                "{label}: the spectral mode must move the response, worst channel difference {separation}"
            );
        }
        for bound in [false, true] {
            let Some((f, layout)) =
                rough_gpu_fixture_with(&filmed.program, bound, &filmed.terminals, spectral)
            else {
                return;
            };
            let gpu = rough_gpu_run(
                &f,
                layout.as_ref(),
                &filmed.program,
                &filmed.terminals,
                &[],
                None,
            );
            compare_rough_output(
                &format!(
                    "{label}-{}",
                    if bound {
                        "spectral/bound"
                    } else {
                        "spectral/static"
                    }
                ),
                &gpu,
                &expected,
                &mut max_abs,
                &mut max_rel,
            );
            // The same stack in three-channel mode must still match the
            // three-channel oracle, so the separation above is the mode, not a
            // broken fixture.
            let Some((legacy_fixture, legacy_layout)) =
                rough_gpu_fixture(&filmed.program, bound, &filmed.terminals)
            else {
                return;
            };
            let legacy_gpu = rough_gpu_run(
                &legacy_fixture,
                legacy_layout.as_ref(),
                &filmed.program,
                &filmed.terminals,
                &[],
                None,
            );
            compare_rough_output(
                &format!(
                    "{label}-{}",
                    if bound {
                        "three-channel/bound"
                    } else {
                        "three-channel/static"
                    }
                ),
                &legacy_gpu,
                &legacy,
                &mut max_abs,
                &mut max_rel,
            );
            tested += 1;
            eprintln!(
                "[spectral-film] {label} {}: separation={separation:.6} gpu_direct={:?} cpu_direct={:?}",
                if bound { "bound" } else { "static" },
                [gpu.response[0], gpu.response[1], gpu.response[2]],
                expected.direct,
            );
        }
    }
    assert_eq!(tested, 4);
    eprintln!("[spectral-film] tested={tested} max_abs={max_abs:.6} max_rel={max_rel:.6}");
}
