use super::*;

use prism_render_architecture::ray_scene::triangle_mesh::{TriangleMesh, TriangleMeshBvh};
use prism_render_architecture::reference_pt::{
    bsdf::Bsdf,
    camera::PinholeCamera,
    estimator::Light,
    integrator::{Material, PathIntegrator, Scene},
    sampler::{Rng, Sample2},
    Vec3,
};
use prism_render_driver::{self as rhi, CommandEncoder};
use prism_render_material::{
    GpuMaterialHeader, GpuMaterialTexture, GpuSurfaceParameters, LobeMask, SurfaceParameterBlock,
};
use prism_render_shading::reference_pt_adapter::ReferencePtMaterialAdapter;

use crate::forward_lit::{
    SurfaceEncodeProvider, SurfaceFrame, SurfaceMaterial, SurfaceResourceSet,
};
use crate::mesh_pipeline::{MeshPipelineKey, MeshPipelineProvider};

const PARITY_WIDTH: u32 = WIDTH;
const PARITY_HEIGHT: u32 = HEIGHT;
const PARITY_SEED: u64 = 0x52_4546_5054_4750;
const PARITY_ALBEDO_SRGB8: [u8; 4] = [223, 153, 80, 255];
// Nearest binary16 value to 0.32, the precision of the material B plane.
const PARITY_ROUGHNESS: f32 = 0.320_068_36;

fn parity_surface() -> GpuSurfaceParameters {
    // Author the same linear color for both renderers on the sRGB8 grid, so
    // GBuffer quantization does not shift the reference's sharp highlight.
    let [r, g, b, _] = PARITY_ALBEDO_SRGB8.map(srgb8_to_linear);
    GpuSurfaceParameters {
        // A nonzero metallic OpenPBR slice makes the adapter select its
        // independent OpenPbrMaterial oracle instead of ClearcoatDiffuse.
        base_color: [r, g, b, 1.0],
        base_metalness: 1.0,
        specular_weight: 0.5,
        base_weight: 0.82,
        base_diffuse_roughness: 0.0,
        specular_roughness: PARITY_ROUGHNESS,
        ..GpuSurfaceParameters::default()
    }
}

fn parity_header(surface: GpuSurfaceParameters) -> (GpuMaterialHeader, Vec<u32>) {
    let lobe_mask = LobeMask::EMISSION;
    let packed = SurfaceParameterBlock::from_full(&surface, lobe_mask).pack();
    let mut heap = vec![0x7fc0_0000; 7];
    let header = GpuMaterialHeader {
        generation: 0x8123_4567,
        revision: 0x9234_5678,
        is_active: 1,
        lobe_mask: lobe_mask.bits(),
        parameter_offset: heap.len() as u32,
        parameter_size: (packed.len() * 4) as u32,
        execution_plan_index: 0,
        execution_program_index: 0,
        execution_package_index: 0,
        ..GpuMaterialHeader::default()
    };
    heap.extend(packed);
    (header, heap)
}

fn parity_scene() -> (Scene, PinholeCamera) {
    let mesh = TriangleMesh::new(
        vec![
            [-10.0, -5.0, -10.0],
            [10.0, -5.0, -10.0],
            [10.0, -5.0, 10.0],
            [-10.0, -5.0, 10.0],
        ],
        vec![],
        vec![],
        vec![[0, 2, 1], [0, 3, 2]],
    )
    .expect("path-traced parity floor mesh is valid");
    let geometry = TriangleMeshBvh::build(mesh);
    let camera = PinholeCamera::look_at(
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, -5.0, 0.0),
        Vec3::new(0.0, 0.0, -1.0),
        0.42,
        PARITY_WIDTH as f32 / PARITY_HEIGHT as f32,
    )
    .expect("path-traced parity camera is valid");
    let adapter = ReferencePtMaterialAdapter::from_gpu_parameters(parity_surface())
        .expect("parity material must be accepted by the reference adapter");
    assert!(matches!(adapter.bsdf(), Bsdf::OpenPbr { .. }));
    let scene = Scene::new(
        geometry,
        vec![Material::new(adapter.bsdf()); 2],
        vec![Light::Directional {
            to_light: Vec3::new(0.0, 1.0, 0.0),
            radiance: Vec3::new(4.0, 2.0, 1.0),
        }],
        Vec3::ZERO,
    )
    .expect("path-traced parity scene is valid");
    (scene, camera)
}

/// Run the production two-pass Native surface encoder. The parity test must
/// consume these attachments; writing a synthetic GBuffer would only test the
/// downstream composite and could hide extraction or packing drift.
fn encode_native_surface(f: &Fixture, header: GpuMaterialHeader) {
    let device = f.runtime.device();
    let queue = f.runtime.queue();
    let target = f.target;
    let provider = SurfaceEncodeProvider::new(device);
    let vertex_layout = rhi::VertexBufferLayout {
        array_stride: 40,
        step_mode: rhi::VertexStepMode::Vertex,
        attributes: vec![
            rhi::VertexAttribute {
                format: rhi::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            rhi::VertexAttribute {
                format: rhi::VertexFormat::Float32x3,
                offset: 12,
                shader_location: 1,
            },
            rhi::VertexAttribute {
                format: rhi::VertexFormat::Float32x2,
                offset: 24,
                shader_location: 2,
            },
            rhi::VertexAttribute {
                format: rhi::VertexFormat::Float32x2,
                offset: 32,
                shader_location: 4,
            },
        ],
    };
    let key = MeshPipelineKey {
        execution_family: prism_render_architecture::shader_package::ExecutionFamily::FusedBuiltin,
        response_module_id: prism_render_architecture::shader_package::ModuleId::SPINE,
        permutation_index: prism_render_architecture::shader_package::PermutationIndex::ZERO,
        fallback_permutation: None,
        color_format: Some(target.normal_format()),
        depth_format: None,
        sample_count: 1,
        topology: rhi::PrimitiveTopology::TriangleList,
    };
    let mut geometry_descriptor = provider
        .try_descriptor(&key, &[vertex_layout.clone()])
        .expect("Native geometry surface descriptor is valid");
    geometry_descriptor.vertex.buffers = vec![vertex_layout.clone()];
    let geometry_pipeline = device.create_render_pipeline(&geometry_descriptor);
    let mut material_descriptor = provider
        .secondary_descriptor(&key)
        .expect("Native material surface descriptor is published");
    material_descriptor.vertex.buffers = vec![vertex_layout];
    let material_pipeline = device.create_render_pipeline(&material_descriptor);

    // The reference camera looks down -Y with +X right and -Z up. At y=-5,
    // its perspective projection maps the floor linearly to NDC, so this
    // orthographic clip transform produces the same world hit per pixel.
    let depth = 5.0_f32;
    let tan_half_fov_y = 0.42_f32;
    let tan_half_fov_x = tan_half_fov_y * PARITY_WIDTH as f32 / PARITY_HEIGHT as f32;
    let extent_x = depth * tan_half_fov_x;
    let extent_z = depth * tan_half_fov_y;
    // Match the reference mesh's +Y winding. The -Z projection makes these
    // triangles counterclockwise in clip space, as production culling expects.
    let vertices: Vec<[f32; 10]> = [
        ([-extent_x, -extent_z], [0.0, 0.0]),
        ([extent_x, extent_z], [1.0, 1.0]),
        ([extent_x, -extent_z], [1.0, 0.0]),
        ([-extent_x, -extent_z], [0.0, 0.0]),
        ([-extent_x, extent_z], [0.0, 1.0]),
        ([extent_x, extent_z], [1.0, 1.0]),
    ]
    .into_iter()
    .map(|([x, z], [u, v])| [x, -depth, z, 0.0, 1.0, 0.0, u, v, u, v])
    .collect();
    let vertex = device.create_buffer(&rhi::BufferDescriptor::new(
        core::mem::size_of_val(vertices.as_slice()) as u64,
        rhi::BufferUsages::VERTEX | rhi::BufferUsages::COPY_DST,
    ));
    queue.write_buffer(vertex, 0, bytemuck::cast_slice(&vertices));

    let frame = device.create_buffer(&rhi::BufferDescriptor::new(
        SurfaceFrame::SIZE_BYTES,
        rhi::BufferUsages::UNIFORM | rhi::BufferUsages::COPY_DST,
    ));
    queue.write_buffer(
        frame,
        0,
        bytemuck::bytes_of(&SurfaceFrame {
            clip_from_world: [
                [1.0 / extent_x, 0.0, 0.0, 0.0],
                [0.0; 4],
                [0.0, -1.0 / extent_z, 0.0, 0.0],
                // Keep the parity plane inside the clip depth range, as the
                // production surface raster test does, not on its near plane.
                [0.0, 0.0, 0.5, 1.0],
            ],
            previous_clip_from_world: [[0.0; 4]; 4],
            exposure_stops: 0.0,
            camera_history_valid: 0,
            _padding: [0.0; 2],
        }),
    );
    let material = device.create_buffer(&rhi::BufferDescriptor::new(
        SurfaceMaterial::SIZE_BYTES,
        rhi::BufferUsages::UNIFORM | rhi::BufferUsages::COPY_DST,
    ));
    queue.write_buffer(
        material,
        0,
        bytemuck::bytes_of(&SurfaceMaterial {
            index: 1,
            generation: header.generation,
            revision: header.revision,
            execution_plan_index: header.execution_plan_index,
        }),
    );
    queue.write_buffer(
        f.texture_rows,
        0,
        bytemuck::bytes_of(&GpuMaterialTexture::non_virtual(0, 1, 0, 0)),
    );

    let vt_page_table = device.create_buffer(&rhi::BufferDescriptor::new(
        16,
        rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_DST,
    ));
    let vt_config = device.create_buffer(&rhi::BufferDescriptor::new(
        32,
        rhi::BufferUsages::STORAGE
            | rhi::BufferUsages::UNIFORM
            | rhi::BufferUsages::COPY_DST,
    ));
    queue.write_buffer(vt_page_table, 0, &[0; 16]);
    queue.write_buffer(vt_config, 0, &[0; 32]);
    let vt_atlas = device.create_texture(&rhi::TextureDescriptor {
        label: Some("reference-pt-parity-vt-atlas".into()),
        size: rhi::Extent3d::new_2d(1, 1),
        mip_level_count: 1,
        sample_count: 1,
        dimension: rhi::TextureDimension::D2,
        format: rhi::TextureFormat::Rgba8Unorm,
        usage: rhi::TextureUsages::TEXTURE_BINDING,
    });
    let vt_atlas_view = device.create_texture_view(
        vt_atlas,
        &rhi::TextureViewDescriptor {
            dimension: rhi::TextureViewDimension::D2Array,
            ..rhi::TextureViewDescriptor::default()
        },
    );
    let vt_sampler = device.create_sampler(&rhi::SamplerDescriptor::default());
    let group = device.create_bind_group(
        &provider
            .bind_group_descriptor(SurfaceResourceSet {
                frame: Some(frame),
                material: Some(material),
                headers: Some(f.headers),
                parameters: Some(f.parameters),
                textures: Some(f.texture_rows),
            })
            .expect("Native surface group has complete canonical resources"),
    );
    let vt_group = device.create_bind_group(&provider.vt_bind_group_descriptor(
        vt_page_table,
        vt_config,
        vt_atlas_view,
        vt_sampler,
    ));

    let color_attachments = |views: [rhi::TextureViewId; 5]| {
        views
            .into_iter()
            .map(|view| {
                Some(rhi::ColorAttachment {
                    view,
                    resolve_target: None,
                    load: rhi::LoadOp::Clear(rhi::Color::TRANSPARENT),
                    store: rhi::StoreOp::Store,
                })
            })
            .collect()
    };
    let mut encoder = CommandEncoder::new();
    encoder.push_render_pass(
        rhi::RenderPassDescriptor {
            label: Some("reference-pt-parity-native-geometry".into()),
            color_attachments: color_attachments([
                target.position_x_view(),
                target.position_y_view(),
                target.position_z_view(),
                target.normal_view(),
                target.albedo_view(),
            ]),
            depth_stencil_attachment: None,
        },
        vec![
            rhi::RenderCommand::SetPipeline(geometry_pipeline),
            rhi::RenderCommand::SetBindGroup {
                index: 0,
                bind_group: group,
                dynamic_offsets: vec![0, 0],
            },
            rhi::RenderCommand::SetBindGroup {
                index: 1,
                bind_group: vt_group,
                dynamic_offsets: vec![],
            },
            rhi::RenderCommand::SetVertexBuffer {
                slot: 0,
                buffer: vertex,
                offset: 0,
                size: None,
            },
            rhi::RenderCommand::Draw {
                vertices: 0..6,
                instances: 0..1,
            },
        ],
    );
    encoder.push_render_pass(
        rhi::RenderPassDescriptor {
            label: Some("reference-pt-parity-native-material".into()),
            color_attachments: color_attachments([
                target.surface_id_view(),
                target.surface_data_view(),
                target.surface_material_a_view(),
                target.surface_material_b_view(),
                target.surface_material_c_view(),
            ]),
            depth_stencil_attachment: None,
        },
        vec![
            rhi::RenderCommand::SetPipeline(material_pipeline),
            rhi::RenderCommand::SetBindGroup {
                index: 0,
                bind_group: group,
                dynamic_offsets: vec![0, 0],
            },
            rhi::RenderCommand::SetBindGroup {
                index: 1,
                bind_group: vt_group,
                dynamic_offsets: vec![],
            },
            rhi::RenderCommand::SetVertexBuffer {
                slot: 0,
                buffer: vertex,
                offset: 0,
                size: None,
            },
            rhi::RenderCommand::Draw {
                vertices: 0..6,
                instances: 0..1,
            },
        ],
    );
    queue.submit(&[encoder.finish()]);
    assert!(queue.wait_idle(), "Native surface encode passes complete");

    let normal = queue
        .read_texture_rgba16f(target.normal_texture(), PARITY_WIDTH, PARITY_HEIGHT)
        .expect("Native surface normal readback must complete");
    let albedo = queue
        .read_texture_rgba8(target.albedo_texture(), PARITY_WIDTH, PARITY_HEIGHT)
        .expect("Native surface albedo readback must complete");
    let material_b = queue
        .read_texture_rgba16f(
            target.surface_material_b_texture(),
            PARITY_WIDTH,
            PARITY_HEIGHT,
        )
        .expect("Native surface material readback must complete");
    let surface_data = queue
        .read_texture_rgba16f(target.surface_data_texture(), PARITY_WIDTH, PARITY_HEIGHT)
        .expect("Native surface coordinate readback must complete");
    let covered = normal.iter().filter(|pixel| pixel[3] == 1.0).count();
    assert_eq!(
        covered,
        (PARITY_WIDTH * PARITY_HEIGHT) as usize,
        "Native raster must cover the full parity image; first row: {:?}",
        &normal[..PARITY_WIDTH as usize],
    );
    for index in 0..(PARITY_WIDTH * PARITY_HEIGHT) as usize {
        assert_eq!(
            normal[index],
            [0.0, 1.0, 0.0, 1.0],
            "Native normal at {index}"
        );
        assert_eq!(
            &albedo[index * 4..index * 4 + 4],
            PARITY_ALBEDO_SRGB8,
            "Native albedo at {index}"
        );
        assert_eq!(
            material_b[index][0], PARITY_ROUGHNESS,
            "Native roughness at {index}"
        );
        assert!((material_b[index][1] - 1.0).abs() <= 0.001);
        assert!(material_b[index][2].abs() <= 0.001);
        assert!(
            surface_data[index][3] > 0.0,
            "Native UV footprint at {index}"
        );
    }
}

#[test]
fn physical_gpu_native_openpbr_matches_path_traced_reference_image() {
    let Some(f) = fixture() else {
        return;
    };
    let queue = f.runtime.queue();
    let target = f.target;
    let surface = parity_surface();
    let (header, heap) = parity_header(surface);

    queue.write_buffer(
        f.headers,
        core::mem::size_of::<GpuMaterialHeader>() as u64,
        bytemuck::bytes_of(&header),
    );
    queue.write_buffer(f.parameters, 0, cast_slice(&heap));
    encode_native_surface(&f, header);
    let (scene, camera) = parity_scene();

    let mut encoder = CommandEncoder::new();
    encoder.push_compute_pass(None, composite_commands(f.pass));
    queue.submit(&[encoder.finish()]);
    assert!(
        queue.wait_idle(),
        "Native parity composite dispatch completes"
    );

    let hdr = queue
        .read_texture_rgba16f(target.texture(), PARITY_WIDTH, PARITY_HEIGHT)
        .expect("Native parity HDR readback must complete");
    let response_bytes = queue
        .read_buffer(f.pass.response_output, f.pass.response_output_size_bytes)
        .expect("Native parity ResponseOutput readback must complete");
    let response_words = response_bytes
        .chunks_exact(core::mem::size_of::<f32>())
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("response word")))
        .collect::<Vec<_>>();

    let adapter = ReferencePtMaterialAdapter::from_gpu_parameters(surface)
        .expect("same canonical surface must remain reference-admissible");
    let integrator = PathIntegrator::new(1, 1);
    let mut expected = Vec::with_capacity((PARITY_WIDTH * PARITY_HEIGHT) as usize);
    for y in 0..PARITY_HEIGHT {
        for x in 0..PARITY_WIDTH {
            let index = (y * PARITY_WIDTH + x) as usize;
            let ray = camera.primary_ray(
                x,
                y,
                PARITY_WIDTH,
                PARITY_HEIGHT,
                Sample2 { x: 0.5, y: 0.5 },
            );
            let mut rng = Rng::with_stream(PARITY_SEED, index as u64 + 1);
            expected.push(integrator.radiance(&scene, ray, &mut rng));
        }
    }

    assert_eq!(hdr.len(), expected.len(), "Native HDR pixel count");
    assert_eq!(
        response_words.len(),
        expected.len() * 16,
        "Native response word count"
    );
    let center = ((PARITY_HEIGHT / 2) * PARITY_WIDTH + PARITY_WIDTH / 2) as usize;
    assert!(
        expected[center].x > 1.0,
        "reference must resolve the metallic highlight"
    );

    let mut max_abs = 0.0_f32;
    let mut sum_squared = 0.0_f32;
    let mut samples = 0_u32;
    for (index, (actual, reference)) in hdr.iter().zip(expected.iter()).enumerate() {
        for channel in 0..3 {
            let error = (actual[channel] - reference.to_array()[channel]).abs();
            max_abs = max_abs.max(error);
            sum_squared += error * error;
            samples += 1;
            assert!(
                error <= 0.006,
                "Native/reference HDR drift at pixel {index}, channel {channel}: GPU {} != PT {}",
                actual[channel],
                reference.to_array()[channel]
            );
        }
        assert_eq!(actual[3], 1.0, "Native/reference coverage at pixel {index}");
        let response = &response_words[index * 16..(index + 1) * 16];
        for channel in 0..3 {
            assert!(
                (response[channel] - reference.to_array()[channel]).abs() <= 0.006,
                "Native/reference ResponseOutput drift at pixel {index}, channel {channel}"
            );
        }
        assert!(
            response[3..15].iter().all(|value| value.abs() <= 0.0001),
            "OpenPBR direct parity must not populate non-direct response lanes at pixel {index}"
        );
        assert_eq!(
            response[15], 1.0,
            "Native/reference response coverage at pixel {index}"
        );
    }
    eprintln!(
        "Native/OpenPBR reference image parity: max_abs={max_abs}, rmse={}",
        (sum_squared / samples as f32).sqrt()
    );
    assert!(adapter.coverage_alpha() > 0.0);
}
