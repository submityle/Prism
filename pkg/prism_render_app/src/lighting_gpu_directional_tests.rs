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
use prism_render_material::{ClosureSchemaId, OpticalGraphBuilder};
use prism_render_shading::layered::{
    CompiledLayeredResponse, LayeredShadingContext, LayeredSurfaceProvider, LayeredTerminal,
};

#[test]
fn physical_gpu_directional_layered_response_matches_cpu_with_independent_normals() {
    run_directional_layered_response(false);
}

#[test]
fn physical_gpu_bound_layers_update_without_rebuilding_the_pipeline() {
    run_directional_layered_response(true);
}

fn run_directional_layered_response(bound: bool) {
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
        let root = if nested {
            let (first, second) = if swapped { (top, upper) } else { (upper, top) };
            let lower = b.layer(second, bottom, boundary, medium).unwrap();
            b.layer(first, lower, boundary, medium).unwrap()
        } else {
            b.layer(top, bottom, boundary, medium).unwrap()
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
        let layout = std::sync::Arc::new(DirectionalParameterLayout::compile(&program).unwrap());
        let body = if bound {
            compile_bound_directional_response_body(&program, &layout).unwrap()
        } else {
            compile_directional_optical_response_body(&program, &resolver).unwrap()
        };
        let link = linked_registered_response_wgsl_with_optical(
            &[],
            &[OpticalResponseSource::new(0, body.clone())],
        );
        let mut tables = prism_render_material::MaterialExecutionTables::builtin();
        tables
            .register_optical_program_with_source(program.clone(), body)
            .unwrap();
        let Some(f) = fixture_with_parameter_capacity(
            Some(&link),
            Some(&tables),
            if bound { 1024 } else { 0 },
        ) else {
            return;
        };
        let queue = f.runtime.queue();
        let target = f.target;
        for mutation in 0..if bound { 8 } else { 1 } {
            if mutation == 1 {
                top.parameters.base_color = [0.52, 0.11, 0.34, 1.0];
                top.parameters.specular_roughness = 0.67;
                top.normal = [0.0, 0.6, 0.8];
            }
            let (mut header, mut heap) = canonical_surface([1.0; 4], 1.0);
            header.revision += mutation;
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
                let block = DirectionalParameterBlock::new(layout.clone(), terminals).unwrap();
                header.optical_parameter_offset = heap.len() as u32;
                header.optical_parameter_size = layout.word_count();
                heap.extend(block.pack_for_owner(
                    header.parameter_offset,
                    header.generation,
                    header.revision,
                ));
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
                    _ => {}
                }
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
                &half_rgba_bytes([0.0; 4]),
            );
            write(
                target.surface_material_b_texture(),
                &half_rgba_bytes([0.3, 1.0, 0.0, 0.0]),
            );
            write(
                target.surface_material_c_texture(),
                &0xff008080u32.to_le_bytes(),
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
            if mutation >= 2 {
                assert!(
                    words[..16].iter().all(|value| *value == 0.0),
                    "invalid span/layout/owner must clear response"
                );
                assert_eq!(
                    hdr[0], [0.0; 4],
                    "invalid runtime optical data must clear HDR"
                );
                continue;
            }
            struct Provider([DirectionalOpticalTerminal; 3]);
            impl LayeredSurfaceProvider for Provider {
                fn terminal(
                    &self,
                    _: ClosureSchemaId,
                    h: u64,
                    _: &LayeredShadingContext,
                ) -> Option<LayeredTerminal> {
                    let t = *self.0.get(h.checked_sub(1)? as usize)?;
                    // Actual tangent basis of the seeded Y-up surface: T=Z, B=X.
                    Some(LayeredTerminal {
                        surface: surface_sample_from_parameters(&t.parameters),
                        normal: [t.normal[1], t.normal[2], t.normal[0]],
                        tangent: [t.tangent[1], t.tangent[2], t.tangent[0]],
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
            let cpu = CompiledLayeredResponse::compile(program.clone()).unwrap();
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
            cpu.prepare(&mut work, &Provider([top, bottom, upper]), &ctx)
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
                        "tilted={tilted}, response[{}]: GPU {} CPU {}",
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
            assert_eq!(words[15], 1.0);
            if mutation == 0 {
                baselines.push(hdr[0]);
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
