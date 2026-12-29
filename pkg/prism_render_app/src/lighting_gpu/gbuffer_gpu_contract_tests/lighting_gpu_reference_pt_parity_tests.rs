use super::*;

use prism_render_architecture::ray_scene::triangle_mesh::{TriangleMesh, TriangleMeshBvh};
use prism_render_architecture::reference_pt::{
    camera::PinholeCamera,
    estimator::Light,
    integrator::{Material, PathIntegrator, Scene},
    sampler::{Rng, Sample2},
    Vec3,
};
use prism_render_driver::{self as rhi, CommandEncoder, Extent3d, TextureWrite};
use prism_render_material::{
    GpuMaterialHeader, GpuSurfaceParameters, LobeMask, SurfaceParameterBlock,
};
use prism_render_shading::reference_pt_adapter::ReferencePtMaterialAdapter;

const PARITY_WIDTH: u32 = WIDTH;
const PARITY_HEIGHT: u32 = HEIGHT;
const PARITY_SEED: u64 = 0x52_4546_5054_4750;

fn parity_surface() -> GpuSurfaceParameters {
    GpuSurfaceParameters {
        base_color: [1.0; 4],
        specular_weight: 0.0,
        base_weight: 0.82,
        base_diffuse_roughness: 0.17,
        coat_weight: 0.58,
        coat_roughness: 0.2,
        coat_ior: 1.6,
        coat_color: [1.0; 4],
        coat_darkening: 0.35,
        ..GpuSurfaceParameters::default()
    }
}

fn parity_header(surface: GpuSurfaceParameters) -> (GpuMaterialHeader, Vec<u32>) {
    let lobe_mask = LobeMask::EMISSION.union(LobeMask::CLEARCOAT);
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

fn write_plane(
    queue: &impl rhi::RenderQueue,
    texture: rhi::TextureId,
    bytes: &[u8],
    bytes_per_pixel: u32,
) {
    queue.write_texture(
        TextureWrite {
            texture,
            mip_level: 0,
            origin: [0, 0, 0],
            size: Extent3d::new_2d(PARITY_WIDTH, PARITY_HEIGHT),
        },
        bytes,
        rhi::ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(PARITY_WIDTH * bytes_per_pixel),
            rows_per_image: Some(PARITY_HEIGHT),
        },
    );
}

fn parity_scene() -> (Scene, PinholeCamera, Vec<[f32; 3]>) {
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
    let mut positions = Vec::with_capacity((PARITY_WIDTH * PARITY_HEIGHT) as usize);
    for y in 0..PARITY_HEIGHT {
        for x in 0..PARITY_WIDTH {
            let ray = camera.primary_ray(
                x,
                y,
                PARITY_WIDTH,
                PARITY_HEIGHT,
                Sample2 { x: 0.5, y: 0.5 },
            );
            let hit = geometry
                .closest_hit(&ray)
                .expect("parity camera ray must hit the floor");
            positions.push(hit.position);
        }
    }
    let adapter = ReferencePtMaterialAdapter::from_gpu_parameters(parity_surface())
        .expect("parity material must be accepted by the reference adapter");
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
    (scene, camera, positions)
}

#[test]
fn cpu_reference_oracle_keeps_emission_and_coverage_outside_openpbr_response() {
    let surface = GpuSurfaceParameters {
        base_color: [0.6, 0.4, 0.2, 0.65],
        emission_color: [0.2, 0.3, 0.4, 1.0],
        emission_luminance: 3.0,
        base_weight: 1.0,
        base_diffuse_roughness: 0.0,
        base_metalness: 0.0,
        specular_weight: 0.0,
        transmission_weight: 0.0,
        coat_weight: 0.0,
        fuzz_weight: 0.0,
        subsurface_weight: 0.0,
        thin_film_weight: 0.0,
        geometry_opacity: 0.4,
        ..GpuSurfaceParameters::default()
    };
    let adapter = ReferencePtMaterialAdapter::from_gpu_parameters(surface)
        .expect("smooth diffuse reference fixture must be representable");

    // This is the fixed smooth EON/Lambert oracle: emission and alpha are
    // separate response lanes and must not alter the BRDF value.
    let response = adapter.evaluate([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]);
    let expected = [
        0.6 * core::f32::consts::FRAC_1_PI,
        0.4 * core::f32::consts::FRAC_1_PI,
        0.2 * core::f32::consts::FRAC_1_PI,
    ];
    for (actual, expected) in response.into_iter().zip(expected) {
        assert!(
            (actual - expected).abs() <= 1.0e-6,
            "OpenPBR oracle drift: {actual} != {expected}"
        );
    }
    assert_eq!(adapter.emission().to_array(), [0.6, 0.9, 1.2]);
    assert_eq!(adapter.coverage_alpha(), 0.65);
    assert_eq!(adapter.geometry_opacity(), 0.4);
}

#[test]
fn physical_gpu_native_lit_matches_path_traced_reference_image_for_clearcoat_diffuse_slice() {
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

    let (scene, camera, positions) = parity_scene();
    let mut position_x = Vec::with_capacity(positions.len() * 4);
    let mut position_y = Vec::with_capacity(positions.len() * 4);
    let mut position_z = Vec::with_capacity(positions.len() * 4);
    for [x, y, z] in positions {
        position_x.extend_from_slice(&x.to_le_bytes());
        position_y.extend_from_slice(&y.to_le_bytes());
        position_z.extend_from_slice(&z.to_le_bytes());
    }
    write_plane(queue, target.position_x_texture(), &position_x, 4);
    write_plane(queue, target.position_y_texture(), &position_y, 4);
    write_plane(queue, target.position_z_texture(), &position_z, 4);

    let normal = half_rgba_bytes([0.0, 1.0, 0.0, 1.0]);
    let normals = normal.repeat((PARITY_WIDTH * PARITY_HEIGHT) as usize);
    write_plane(queue, target.normal_texture(), &normals, 8);
    let albedo = vec![255_u8; (PARITY_WIDTH * PARITY_HEIGHT * 4) as usize];
    write_plane(queue, target.albedo_texture(), &albedo, 4);
    let surface_ids = vec![1_u32; (PARITY_WIDTH * PARITY_HEIGHT) as usize];
    write_plane(
        queue,
        target.surface_id_texture(),
        cast_slice(&surface_ids),
        4,
    );
    let surface_data =
        half_rgba_bytes([0.0, 0.0, 0.0, 1.0]).repeat((PARITY_WIDTH * PARITY_HEIGHT) as usize);
    write_plane(queue, target.surface_data_texture(), &surface_data, 8);
    let material_a =
        half_rgba_bytes([1.0, 0.0, 0.0, -1.0]).repeat((PARITY_WIDTH * PARITY_HEIGHT) as usize);
    write_plane(queue, target.surface_material_a_texture(), &material_a, 8);
    let material_b = half_rgba_bytes([
        surface.specular_roughness,
        surface.ambient_occlusion,
        surface.coat_weight,
        0.0,
    ])
    .repeat((PARITY_WIDTH * PARITY_HEIGHT) as usize);
    write_plane(queue, target.surface_material_b_texture(), &material_b, 8);
    let coat_roughness = (surface.coat_roughness * 255.0).round() as u32;
    let material_c = 127_u32 | (127_u32 << 8) | (coat_roughness << 16) | (19_u32 << 24);
    write_plane(
        queue,
        target.surface_material_c_texture(),
        cast_slice(&vec![material_c; (PARITY_WIDTH * PARITY_HEIGHT) as usize]),
        4,
    );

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
            "clearcoat-diffuse parity must not populate non-direct response lanes at pixel {index}"
        );
        assert_eq!(
            response[15], 1.0,
            "Native/reference response coverage at pixel {index}"
        );
    }
    eprintln!(
        "Native/reference clearcoat-diffuse image parity: max_abs={max_abs}, rmse={}",
        (sum_squared / samples as f32).sqrt()
    );
    assert!(adapter.coverage_alpha() > 0.0);
}
