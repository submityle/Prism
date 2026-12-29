use super::*;

const FRAME_INDEX: u64 = 41;
const DEVICE_GENERATION: u64 = 7;

#[test]
fn hardware_native_view_receiver_footprint_reaches_material_gradient_sampler() {
    // Identical world receiver, cosine sample, target UVs and real 64x64
    // red-mip0/blue-coarse texture. The 16x16 view selects mip2 (blue),
    // while 1024x1024 selects mip0 (red).
    for (extent, expected) in [([16, 16], [0.0, 0.0, 0.8]), ([1024, 1024], [0.8, 0.0, 0.0])] {
        run_material_footprint_texture_probe_extended(None, Some(expected), Some(extent));
    }
}

pub(super) fn prepare_automatic_probe(
    state: &mut LightingTraceState,
    extent: [u32; 2],
    scene: &PackedTraceScene,
    device: Arc<dyn RenderDevice + Send + Sync>,
    queue: &dyn RenderQueue,
    evaluator: NativeGiMaterialEvaluatorInput<'_>,
) -> TraceGraphRecorder {
    let surfaces = [crate::LightingSurfaceInput {
        position: [0.0; 3],
        normal: [0.0, 0.0, -1.0],
        ..Default::default()
    }];
    // Search at most 256 deterministic CPU samples for a strict interior
    // intersection. The host then regenerates that cosine ray itself; no hit,
    // ray or receiver differential is injected into the GPU path.
    let mut scratch = Vec::with_capacity(1);
    let (stable_id, expected_ray) = (0..256_u64)
        .find_map(|stable_id| {
            scratch.clear();
            append_surface_gi_rays(
                SurfaceRayGenInput {
                    position: prism_math::Vec3::ZERO,
                    normal: prism_math::Vec3::new(0.0, 0.0, -1.0),
                    differentials: None,
                    surface_stable_id: stable_id,
                    frame_index: FRAME_INDEX,
                    sample_index: 0,
                    ray_count: 1,
                    epsilon: 0.001,
                    tmax: 10.0,
                },
                &mut scratch,
            )
            .expect("bounded cosine search generates a ray");
            let generated = scratch[0];
            let ray = TraceRay {
                origin: generated.origin.to_array(),
                t_min: generated.tmin,
                direction: generated.direction.to_array(),
                t_max: generated.tmax,
                direction_pdf: generated.pdf,
                selection_u01: selection_hash(FRAME_INDEX, stable_id, 0),
                differentials: None,
            };
            let hit = trace_reference(scene, &[ray]).expect("fixture CPU BVH traces")[0];
            (hit.hit && hit.primitive == 19 && hit.u > 0.1 && hit.v > 0.1 && hit.u + hit.v < 0.9)
                .then_some((stable_id, ray))
        })
        .expect("one of 256 stable IDs must hit the target interior");
    let packed = GpuBvhBuffers {
        nodes: scene.nodes.clone(),
        triangles: scene.triangles.clone(),
        hit_attributes: scene.hit_attributes.clone(),
    };
    let radiance = scene
        .triangles
        .chunks_exact(TRIANGLE_WORDS)
        .map(|triangle| crate::LightingTriangleRadiance {
            primitive_id: triangle[9],
            rgb: [0.0; 3],
        })
        .collect::<Vec<_>>();
    let camera = prism_ecs::prelude::Entity::from_bits((2_u64 << 32) | 1).unwrap();
    let input = crate::LightingTraceSceneInput::new(
        Arc::new(packed),
        vec![stable_id],
        crate::LightingReceiverFootprints::NativeView {
            reference_camera: Some(camera),
        },
        1,
        0.001,
        10.0,
        radiance.into(),
        1,
    );
    let recorder = state
        .prepare_with_material_evaluator(
            Some(&input),
            &surfaces,
            FRAME_INDEX,
            DEVICE_GENERATION,
            device,
            queue,
            None,
            Some(evaluator),
            Some(LightingReceiverContext {
                view: Ok(LightingReceiverView {
                    camera,
                    clip_from_world: [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    extent,
                    frame_index: FRAME_INDEX,
                    device_generation: DEVICE_GENERATION,
                }),
                material_indices: &[0],
            }),
        )
        .unwrap_or_else(|| {
            panic!(
                "automatic receiver preparation failed: {:?}",
                state.status()
            )
        });
    assert_eq!(
        state.status(),
        TracePreparationStatus::Prepared {
            rays: 1,
            frame_index: FRAME_INDEX,
        }
    );
    let report = state.receiver_footprint_report();
    assert_eq!(
        (report.projected, report.explicit, report.unknown),
        (1, 0, 0)
    );
    assert_eq!(report.first_unavailable, None);
    assert_eq!(report.geometry_queries, 1);
    assert_eq!(state.implicit_slot().ray_scratch.len(), 1);
    let ray = state.implicit_slot().ray_scratch[0];
    assert_eq!(ray.origin, expected_ray.origin);
    assert_eq!(ray.direction, expected_ray.direction);
    assert_eq!(ray.direction_pdf, expected_ray.direction_pdf);
    assert!(ray.direction_pdf > 0.0);
    assert_eq!(ray.selection_u01, expected_ray.selection_u01);
    let differential = ray
        .differentials
        .expect("host must generate a known footprint");
    assert_eq!(differential.origin(), ray.origin);
    assert_eq!(differential.direction(), ray.direction);
    assert_eq!(
        differential.origin_derivatives(),
        [
            [2.0 / extent[0] as f32, 0.0, 0.0],
            [0.0, -2.0 / extent[1] as f32, 0.0],
        ]
    );
    assert_eq!(differential.direction_derivatives(), [[0.0; 3]; 2]);
    recorder
}

pub(super) fn assert_automatic_gpu_hit(
    state: &LightingTraceState,
    extent: [u32; 2],
    scene: &PackedTraceScene,
    queue: &prism_render_driver_wgpu::WgpuQueue,
    recorder: &TraceGraphRecorder,
) {
    let bytes = queue
        .read_buffer(recorder.hits.id, (HIT_WORDS * 4) as u64)
        .expect("real automatic trace hit readback completes");
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(bytemuck::pod_read_unaligned::<u32>)
        .collect();
    assert_eq!(words.len(), HIT_WORDS);
    let cpu = trace_reference(scene, &state.implicit_slot().ray_scratch).unwrap()[0];
    assert!(cpu.hit);
    assert_eq!(cpu.primitive, 19);
    assert_eq!(words[0], 1, "the real GPU BVH must commit an intersection");
    assert_eq!(words[1], 19, "the ray must leave the z=0 receiver for z=-1");
    assert_eq!(words[5], cpu.triangle_index);
    assert_eq!(&words[6..13], &[1, 19, 0, 7, 11, 23, 0]);
    assert_eq!(&words[13..18], &[0; 5]);
    for (word, expected) in [words[2], words[3], words[4], words[18], words[19]]
        .into_iter()
        .zip([cpu.t, cpu.u, cpu.v, cpu.uv[0], cpu.uv[1]])
    {
        assert!((f32::from_bits(word) - expected).abs() < 2.0e-5);
    }
    assert_eq!(words[41], 1, "GPU hit retains the generated UV footprint");
    // The original target UV map is u=x/2-y/4+1/4, v=y/2+1/2.
    // Parallel planar receivers/targets and constant normals give dD=0.
    let expected_uv = [
        [1.0 / extent[0] as f32, 0.0],
        [0.5 / extent[1] as f32, -1.0 / extent[1] as f32],
    ];
    let rho = expected_uv
        .iter()
        .map(|axis| 64.0 * (axis[0] * axis[0] + axis[1] * axis[1]).sqrt())
        .fold(1.0_f32, f32::max);
    assert_eq!(
        rho.log2().floor() as u32,
        if extent == [16, 16] { 2 } else { 0 }
    );
    let cpu_uv = cpu.uv_differentials.expect("CPU hit has a known gradient");
    for (index, expected) in expected_uv.into_iter().flatten().enumerate() {
        let gpu = f32::from_bits(words[36 + index]);
        assert!((gpu - expected).abs() < 2.0e-6, "gradient {index}");
        assert!((gpu - cpu_uv[index / 2][index % 2]).abs() < 2.0e-6);
    }
    let expected_area = 1.0 / (extent[0] as f32 * extent[1] as f32);
    assert!((f32::from_bits(words[40]) - expected_area).abs() < expected_area * 1.0e-4);
    assert_eq!(&words[42..44], &[0; 2]);
}
