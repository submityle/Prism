use super::*;
mod parameter_blend_oracle {
    include!("parameter_blend_oracle.rs");
}
use prism_render_material::directional_codegen::{
    compile_bound_directional_response_body, compile_directional_optical_response_body,
    DirectionalOpticalTerminal,
};
use prism_render_material::directional_parameters::{
    DirectionalParameterBlock, DirectionalParameterLayout,
};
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
                                },
                            )
                            .unwrap(),
                        33 => block
                            .set_input(
                                interface,
                                Input::Interface {
                                    eta_a: 1.15,
                                    eta_b: 1.2,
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
                            Input::Interface { eta_a, eta_b } => {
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
