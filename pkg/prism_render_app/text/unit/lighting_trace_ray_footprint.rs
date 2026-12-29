use crate::lighting::LightingReceiverFootprints;
use super::*;

fn with_footprint(ray: TraceRay, zero: bool) -> TraceRay {
    let differentials = PathRayDifferential::from_unit_ray(
        ray.origin,
        ray.direction,
        if zero {
            [[0.0; 3]; 2]
        } else {
            [[0.02, -0.01, 0.0], [0.01, 0.03, 0.0]]
        },
        [[0.0; 3]; 2],
    )
    .unwrap();
    TraceRay {
        differentials: Some(differentials),
        ..ray
    }
}

fn host_footprint_input(scene: &PackedTraceScene) -> crate::LightingTraceSceneInput {
    let bvh = GpuBvhBuffers {
        nodes: scene.nodes.clone(),
        triangles: scene.triangles.clone(),
        hit_attributes: scene.hit_attributes.clone(),
    };
    let radiance = scene
        .triangles
        .chunks_exact(TRIANGLE_WORDS)
        .map(|triangle| crate::LightingTriangleRadiance {
            primitive_id: triangle[9],
            rgb: [1.0; 3],
        })
        .collect::<Vec<_>>();
    crate::LightingTraceSceneInput::new(
        Arc::new(bvh),
        vec![101],
        LightingReceiverFootprints::Explicit(Arc::from([None])),
        32,
        0.001,
        20.0,
        radiance.into(),
        1,
    )
}

#[test]
fn host_differential_publication_rejects_misalignment_and_nonfinite_input() {
    let scene = footprint_scene();
    let input = host_footprint_input(&scene);
    assert!(matches!(
        input
            .clone()
            .with_receiver_footprints(LightingReceiverFootprints::Explicit(Arc::from([]))),
        Err(TracePreparationError::SurfaceDifferentialCountMismatch {
            surfaces: 1,
            differentials: 0
        })
    ));
    assert!(matches!(
        input.clone().with_receiver_footprints(
            LightingReceiverFootprints::Explicit(Arc::from([None, None]))
        ),
        Err(TracePreparationError::SurfaceDifferentialCountMismatch {
            surfaces: 1,
            differentials: 2
        })
    ));
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for normal in [false, true] {
            for axis in 0..2 {
                for component in 0..3 {
                    let mut differential =
                        prism_render_architecture::lighting::raygen::SurfaceRayGenDifferential {
                            position_derivatives: [[0.0; 3]; 2],
                            normal_derivatives: [[0.0; 3]; 2],
                        };
                    if normal {
                        differential.normal_derivatives[axis][component] = bad;
                    } else {
                        differential.position_derivatives[axis][component] = bad;
                    }
                    assert!(matches!(
                        input.clone().with_receiver_footprints(
                            LightingReceiverFootprints::Explicit(Arc::from([Some(differential)]))
                        ),
                        Err(TracePreparationError::RayGeneration(
                            prism_render_architecture::lighting::raygen::RayGenError::NonFiniteDifferential
                        ))
                    ));
                }
            }
        }
    }
    assert_eq!(
        input.receiver_footprints,
        LightingReceiverFootprints::Explicit(Arc::from([None]))
    );
}

#[test]
fn host_receiver_footprint_publication_preserves_known_zero_and_unknown() {
    let input = host_footprint_input(&footprint_scene());
    let zero = prism_render_architecture::lighting::raygen::SurfaceRayGenDifferential {
        position_derivatives: [[0.0; 3]; 2],
        normal_derivatives: [[0.0; 3]; 2],
    };
    let producer = LightingReceiverFootprints::Explicit(Arc::from([Some(zero)]));
    let changed = input
        .clone()
        .with_receiver_footprints(producer.clone())
        .unwrap();
    assert_eq!(changed.receiver_footprints, producer);
    assert_ne!(changed.receiver_footprints, input.receiver_footprints);
    let unknown = changed
        .with_receiver_footprints(input.receiver_footprints.clone())
        .unwrap();
    assert_eq!(unknown.receiver_footprints, input.receiver_footprints);
}

#[test]
fn hardware_host_raygen_publication_reaches_trace_footprints_and_reuses_capacity() {
    let Some((hardware, queue)) = hardware_footprint_device() else {
        return;
    };
    let device = footprint_device(hardware, false);
    let erased: Arc<dyn RenderDevice + Send + Sync> = device.clone();
    let scene = footprint_scene();
    let differential = prism_render_architecture::lighting::raygen::SurfaceRayGenDifferential {
        position_derivatives: [[0.02, 0.0, 0.0], [0.0, 0.03, 0.0]],
        normal_derivatives: [[0.0; 3]; 2],
    };
    let input = host_footprint_input(&scene)
        .with_receiver_footprints(LightingReceiverFootprints::Explicit(Arc::from([Some(
            differential,
        )])))
        .unwrap();
    let surfaces = [crate::LightingSurfaceInput {
        normal: [0.0, 0.0, -1.0],
        ..Default::default()
    }];
    let mut state = LightingTraceState::default();
    let mut capacities: Option<(usize, usize, TraceBufferCapacityStats)> = None;
    for frame in [9, 10] {
        let recorder = state
            .prepare(
                Some(&input),
                &surfaces,
                frame,
                1,
                erased.clone(),
                &queue,
                None,
            )
            .unwrap();
        assert_eq!(state.implicit_slot().ray_scratch.len(), 32);
        assert!(state.implicit_slot().ray_scratch.iter().all(|r| r.differentials.is_some()));
        assert!(trace_reference(&scene, &state.implicit_slot().ray_scratch)
            .unwrap()
            .iter()
            .any(|h| h.hit));
        let current = (
            state.implicit_slot().ray_scratch.capacity(),
            state.implicit_slot().raygen_scratch.capacity(),
            state.gpu.as_ref().unwrap().buffer_capacity_stats(),
        );
        if let Some((ray_capacity, generator_capacity, ref gpu)) = capacities {
            assert_eq!(current.0, ray_capacity);
            assert_eq!(current.1, generator_capacity);
            assert_eq!(current.2.allocations, gpu.allocations);
            assert_eq!(current.2.scene_uploads, gpu.scene_uploads);
        }
        capacities = Some(current);
        let words = run_footprint_graph(device.as_ref(), &queue, recorder);
        assert_gpu_footprints(&scene, &state.implicit_slot().ray_scratch, &words);
    }
}

#[test]
fn validate_rejects_differential_base_origin_or_direction_mismatch() {
    let (scene, ray, _) = candidate_fixture();
    let ray = with_footprint(ray, false);
    assert_eq!(validate_rays(&[ray]), Ok(()));
    for axis in 0..3 {
        for change_origin in [true, false] {
            let mut bad = ray;
            if change_origin {
                bad.origin[axis] += 0.0001;
            } else {
                bad.direction[axis] += 0.0001;
            }
            assert_eq!(
                validate_rays(&[ray, bad]),
                Err(TraceGpuError::InvalidRay(1))
            );
            assert_eq!(
                trace_reference(&scene, &[bad]),
                Err(TraceGpuError::InvalidRay(0))
            );
        }
    }
}

#[test]
fn cpu_trace_distinguishes_known_zero_from_unknown_footprint() {
    let (scene, unknown, _) = candidate_fixture();
    let zero = with_footprint(unknown, true);
    let finite = with_footprint(unknown, false);
    let hits = trace_reference(&scene, &[finite, zero, unknown]).unwrap();
    assert!(hits.iter().all(|hit| hit.hit));
    assert!(hits[0]
        .uv_differentials
        .unwrap()
        .iter()
        .flatten()
        .any(|v| *v != 0.0));
    assert_eq!(hits[1].uv_differentials, Some([[0.0; 2]; 2]));
    assert_eq!(hits[2].uv_differentials, None);
    assert_eq!(hits[0].uv, hits[1].uv);
    assert_eq!(hits[1].uv, hits[2].uv);
}

#[test]
fn cpu_candidate_rejects_forged_uv_derivatives_and_known_state() {
    let (scene, ray, _) = candidate_fixture();
    let (surfaces, ids, radiance) = candidate_inputs();
    for ray in [with_footprint(ray, false), with_footprint(ray, true), ray] {
        // Obtain the authoritative hit from traversal, never the fixture's seed.
        let hit = trace_reference(&scene, &[ray]).unwrap()[0];
        assert!(build_gi_candidates_reference(
            &scene,
            &[ray],
            &[hit],
            &surfaces,
            &ids,
            7,
            &radiance
        )
        .is_ok());
        let mut forged = hit;
        forged.uv_differentials = if hit.uv_differentials.is_some() {
            None
        } else {
            Some([[0.0; 2]; 2])
        };
        assert_eq!(
            build_gi_candidates_reference(&scene, &[ray], &[forged], &surfaces, &ids, 7, &radiance),
            Err(GiCandidateReferenceError::InvalidHitAttributes(0))
        );
        for axis in 0..2 {
            for channel in 0..2 {
                let mut forged = hit;
                let mut derivatives = hit.uv_differentials.unwrap_or([[0.0; 2]; 2]);
                derivatives[axis][channel] += 0.125;
                forged.uv_differentials = Some(derivatives);
                assert_eq!(
                    build_gi_candidates_reference(
                        &scene,
                        &[ray],
                        &[forged],
                        &surfaces,
                        &ids,
                        7,
                        &radiance
                    ),
                    Err(GiCandidateReferenceError::InvalidHitAttributes(0))
                );
            }
        }
    }
}

// Four primary surfaces exercise a flat plane, a tilted plane, a vertical
// plane, and constant UVs; a fifth receives reflection. Distant geometry
// makes the scene exceed one 32 KiB
// binding while each region and a 130-ray batch remain below that limit.
fn footprint_scene() -> PackedTraceScene {
    use prism_render_architecture::ray_scene::RayHitIdentity;
    let triangles: Vec<_> = (0..192)
        .map(|i| {
            let x = if i < 4 {
                i as f32 * 8.0
            } else {
                100.0 + i as f32 * 6.0
            };
            let positions = match i {
                1 => [
                    [x - 2.0, -2.0, -2.25],
                    [x + 2.0, -2.0, -1.25],
                    [x, 2.0, -2.25],
                ],
                2 => [[x, -2.0, -2.0], [x, 2.0, -2.0], [x, 0.0, 2.0]],
                4 => [[-2.0, -2.0, 2.0], [2.0, -2.0, 2.0], [0.0, 2.0, 2.0]],
                _ => [[x - 2.0, -2.0, -2.0], [x + 2.0, -2.0, -2.0], [x, 2.0, -2.0]],
            };
            Triangle::new(positions[0], positions[1], positions[2], 100 + i)
        })
        .collect();
    let mut packed = GpuBvhBuffers::from_bvh(&Bvh::build(&triangles));
    // BVH building reorders triangles; attributes must follow packed order.
    let attributes = packed
        .triangles
        .chunks_exact(TRIANGLE_WORDS)
        .map(|triangle| {
            let primitive = triangle[9];
            let uvs = match primitive {
                101 => [[0.2, 0.4], [0.5, 2.4], [1.9, -0.2]],
                103 => [[0.375, -0.625]; 3],
                _ => [[0.1, -0.3], [2.1, 0.2], [-0.6, 1.7]],
            };
            let normal = normalize(cross(
                sub(vec3(triangle, 3), vec3(triangle, 0)),
                sub(vec3(triangle, 6), vec3(triangle, 0)),
            ));
            let tangent = normalize(sub(vec3(triangle, 3), vec3(triangle, 0)));
            RayHitAttributeRecord::new_with_tangents(
                RayHitIdentity::new(3 + primitive, primitive, 7).with_material_proof(
                    5,
                    17,
                    (2u64 << 32) | 23,
                    [1, 2, 3, 4, 5],
                ),
                uvs,
                [normal; 3],
                [[tangent[0], tangent[1], tangent[2], 1.0]; 3],
            )
        })
        .collect();
    packed = packed.with_hit_attributes(attributes).unwrap();
    let scene = PackedTraceScene::from(&packed);
    scene.validate().unwrap();
    scene.validate_secondary_attributes().unwrap();
    scene
}

fn footprint_rays() -> Vec<TraceRay> {
    (0..130)
        .map(|i| {
            let kind = i % 8;
            let target = match kind {
                1 | 6 => [8.0, 0.0, -2.0],
                2 => [16.0, 0.0, 0.0],
                3 => [24.0, 0.0, -2.0],
                _ => [0.0, 0.0, -2.0],
            };
            let direction = match kind {
                1 | 6 => [0.3, -0.2, -1.0],
                2 => [-1.0, 0.2, -0.1],
                _ => [0.0, 0.0, -1.0],
            };
            let base_direction = normalize(direction);
            let origin = core::array::from_fn(|c| target[c] - 3.0 * base_direction[c]);
            let scale = 1.0 + i as f32 * 0.01;
            let differential = PathRayDifferential::new(
                origin,
                direction,
                [[0.02 * scale, -0.01, 0.003], [0.01, 0.03 * scale, -0.004]],
                [
                    [0.004, -0.002 * scale, 0.001],
                    [-0.003 * scale, 0.006, -0.002],
                ],
            )
            .unwrap();
            let mut ray = TraceRay {
                origin: differential.origin(),
                direction: differential.direction(),
                t_min: 0.001,
                t_max: 20.0,
                direction_pdf: 0.25,
                selection_u01: 0.5,
                differentials: Some(differential),
            };
            match kind {
                4 => ray = with_footprint(ray, true),
                5 | 6 => ray.differentials = None,
                7 => {
                    ray.origin = [-100.0, 0.0, 0.0];
                    ray.direction = [0.0, 0.0, -1.0];
                    ray = with_footprint(ray, false);
                }
                _ => {}
            }
            ray
        })
        .collect()
}

fn dot64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(a, b)| a * b).sum()
}

fn sub64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    core::array::from_fn(|c| a[c] - b[c])
}

// Independent plane intersection and Gram-system UV affine mapping. This
// oracle neither calls at_triangle/the WGSL kernel nor consumes CPU hit t/u/v.
fn affine_footprint(
    scene: &PackedTraceScene,
    ray: TraceRay,
    triangle_index: usize,
) -> (f64, [f64; 2], Option<[[f64; 2]; 2]>) {
    let triangle = &scene.triangles[triangle_index * TRIANGLE_WORDS..];
    let a = vec3(triangle, 0).map(f64::from);
    let e1 = sub64(vec3(triangle, 3).map(f64::from), a);
    let e2 = sub64(vec3(triangle, 6).map(f64::from), a);
    let n = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    let o = ray.origin.map(f64::from);
    let d = ray.direction.map(f64::from);
    let denominator = dot64(n, d);
    assert!(denominator.abs() > 1e-9);
    let t = dot64(n, sub64(a, o)) / denominator;
    let g11 = dot64(e1, e1);
    let g12 = dot64(e1, e2);
    let g22 = dot64(e2, e2);
    let determinant = g11 * g22 - g12 * g12;
    assert!(determinant > 0.0);
    let record = scene.hit_attributes.as_ref().unwrap()[triangle_index];
    let uv0 = record.uv0.map(f64::from);
    let du: [f64; 2] = core::array::from_fn(|c| f64::from(record.uv1[c]) - uv0[c]);
    let dv: [f64; 2] = core::array::from_fn(|c| f64::from(record.uv2[c]) - uv0[c]);
    let affine = |delta| {
        let b1 = dot64(delta, e1);
        let b2 = dot64(delta, e2);
        let u = (b1 * g22 - b2 * g12) / determinant;
        let v = (b2 * g11 - b1 * g12) / determinant;
        [du[0] * u + dv[0] * v, du[1] * u + dv[1] * v]
    };
    let p = core::array::from_fn(|c| o[c] + t * d[c]);
    let delta_uv = affine(sub64(p, a));
    let uv = core::array::from_fn(|c| uv0[c] + delta_uv[c]);
    let derivatives = ray.differentials.map(|differential| {
        core::array::from_fn(|axis| {
            let do_ds = differential.origin_derivatives()[axis].map(f64::from);
            let dd_ds = differential.direction_derivatives()[axis].map(f64::from);
            let q = core::array::from_fn(|c| do_ds[c] + t * dd_ds[c]);
            let dt_ds = -dot64(n, q) / denominator;
            affine(core::array::from_fn(|c| q[c] + d[c] * dt_ds))
        })
    });
    (t, uv, derivatives)
}

fn close(actual: f32, expected: f64, context: &str) {
    let tolerance = 2e-6 + expected.abs() * 2e-4;
    assert!(
        actual.is_finite()
            && expected.is_finite()
            && (f64::from(actual) - expected).abs() <= tolerance,
        "{context}: got {actual}, expected {expected}, tolerance {tolerance}"
    );
}

#[test]
fn cpu_footprints_match_independent_affine_oracle_on_tilted_and_sheared_geometry() {
    let scene = footprint_scene();
    let rays = footprint_rays();
    let hits = trace_reference(&scene, &rays).unwrap();
    for (i, (ray, hit)) in rays.iter().zip(&hits).enumerate() {
        assert_eq!(hit.hit, i % 8 != 7, "ray {i}");
        if !hit.hit {
            continue;
        }
        let (t, uv, derivatives) = affine_footprint(&scene, *ray, hit.triangle_index as usize);
        close(hit.t, t, "independent intersection distance");
        for c in 0..2 {
            close(hit.uv[c], uv[c], "independent UV");
        }
        assert_eq!(hit.uv_differentials.is_some(), derivatives.is_some());
        if let (Some(actual), Some(expected)) = (hit.uv_differentials, derivatives) {
            for axis in 0..2 {
                for c in 0..2 {
                    close(
                        actual[axis][c],
                        expected[axis][c],
                        "independent UV derivative",
                    );
                }
            }
        }
        if matches!(i % 8, 3 | 4) {
            assert_eq!(hit.uv_differentials, Some([[0.0; 2]; 2]));
        }
    }
}

fn reflected_trace_ray(scene: &PackedTraceScene, incoming: TraceRay) -> TraceRay {
    let first = trace_reference(scene, &[incoming]).unwrap()[0];
    assert!(first.hit);
    assert_eq!(first.primitive, 100);
    let base = first.triangle_index as usize * TRIANGLE_WORDS;
    let triangle = &scene.triangles[base..];
    let attribute = scene.hit_attributes.as_ref().unwrap()[first.triangle_index as usize];
    let reflected = incoming
        .differentials
        .unwrap()
        .at_triangle(
            first.t,
            [vec3(triangle, 0), vec3(triangle, 3), vec3(triangle, 6)],
            [attribute.uv0, attribute.uv1, attribute.uv2],
            [attribute.normal0, attribute.normal1, attribute.normal2],
        )
        .unwrap()
        .reflected()
        .unwrap();
    TraceRay {
        origin: reflected.origin(),
        direction: reflected.direction(),
        differentials: Some(reflected),
        ..incoming
    }
}

#[test]
fn cpu_reflected_second_trace_keeps_the_original_sample_axes() {
    let scene = footprint_scene();
    let incoming = footprint_rays()[0];
    let reflected = reflected_trace_ray(&scene, incoming);
    let second = trace_reference(&scene, &[reflected]).unwrap()[0];
    assert!(second.hit);
    assert_eq!(second.primitive, 104);
    let (t, _, expected) = affine_footprint(&scene, reflected, second.triangle_index as usize);
    close(second.t, t, "second bounce distance");
    assert!(
        t > 3.0,
        "must hit the upper receiver, not the reflecting triangle"
    );
    let derivatives = second.uv_differentials.unwrap();
    let expected = expected.unwrap();
    for axis in 0..2 {
        for c in 0..2 {
            close(
                derivatives[axis][c],
                expected[axis][c],
                "second bounce UV derivatives",
            );
        }
    }
    let first = trace_reference(&scene, &[incoming]).unwrap()[0];
    assert_ne!(
        first.uv_differentials, second.uv_differentials,
        "travel after reflection must propagate, not copy the first footprint"
    );
}

// Only the advertised binding limit changes. Every resource and command still
// goes to the same physical wgpu device; the split test has no null GPU path.
struct FootprintDevice {
    inner: Arc<prism_render_driver_wgpu::WgpuDevice>,
    capabilities: rhi::DeviceCapabilities,
}

macro_rules! footprint_forward_device_calls {
    ($($name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)?;)*) => {
        $(fn $name(&self, $($arg: $ty),*) $(-> $ret)? {
            self.inner.$name($($arg),*)
        })*
    };
}

impl RenderDevice for FootprintDevice {
    fn capabilities(&self) -> &rhi::DeviceCapabilities {
        &self.capabilities
    }

    footprint_forward_device_calls! {
        create_buffer(descriptor: &rhi::BufferDescriptor) -> rhi::BufferId;
        create_texture(descriptor: &rhi::TextureDescriptor) -> rhi::TextureId;
        create_texture_view(texture: rhi::TextureId, descriptor: &rhi::TextureViewDescriptor) -> rhi::TextureViewId;
        create_sampler(descriptor: &rhi::SamplerDescriptor) -> rhi::SamplerId;
        create_shader_module(descriptor: &rhi::ShaderModuleDescriptor) -> rhi::ShaderModuleId;
        create_bind_group_layout(descriptor: &rhi::BindGroupLayoutDescriptor) -> rhi::BindGroupLayoutId;
        create_bind_group(descriptor: &rhi::BindGroupDescriptor) -> rhi::BindGroupId;
        create_pipeline_layout(descriptor: &rhi::PipelineLayoutDescriptor) -> rhi::PipelineLayoutId;
        create_render_pipeline(descriptor: &rhi::RenderPipelineDescriptor) -> rhi::RenderPipelineId;
        create_compute_pipeline(descriptor: &rhi::ComputePipelineDescriptor) -> rhi::ComputePipelineId;
        destroy_buffer(id: rhi::BufferId);
        destroy_texture(id: rhi::TextureId);
        destroy_texture_view(id: rhi::TextureViewId);
        destroy_sampler(id: rhi::SamplerId);
        destroy_shader_module(id: rhi::ShaderModuleId);
        destroy_bind_group_layout(id: rhi::BindGroupLayoutId);
        destroy_bind_group(id: rhi::BindGroupId);
        destroy_pipeline_layout(id: rhi::PipelineLayoutId);
        destroy_render_pipeline(id: rhi::RenderPipelineId);
        destroy_compute_pipeline(id: rhi::ComputePipelineId);
    }
}

fn hardware_footprint_device() -> Option<(
    Arc<prism_render_driver_wgpu::WgpuDevice>,
    prism_render_driver_wgpu::WgpuQueue,
)> {
    match WgpuInstance::new().request_default_hardware_device() {
        Ok((device, queue)) => Some((Arc::new(device), queue)),
        Err(HardwareDeviceError::NoAdapter) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1 requires a physical footprint GPU"
            );
            eprintln!("SKIPPED physical trace footprint test: no adapter");
            None
        }
        Err(HardwareDeviceError::NonHardware(evidence)) => {
            assert!(
                !require_hardware_gpu(),
                "physical footprint GPU required: {evidence}"
            );
            eprintln!("SKIPPED physical trace footprint test: {evidence}");
            None
        }
        Err(HardwareDeviceError::Device(error)) => {
            panic!("physical footprint device creation failed: {error}")
        }
    }
}

fn footprint_device(
    inner: Arc<prism_render_driver_wgpu::WgpuDevice>,
    split: bool,
) -> Arc<FootprintDevice> {
    let mut capabilities = *inner.capabilities();
    if split {
        assert!(capabilities.limits.max_storage_buffer_binding_size >= 32_768);
        capabilities.limits.max_storage_buffer_binding_size = 32_768;
    }
    Arc::new(FootprintDevice {
        inner,
        capabilities,
    })
}

fn assert_footprint_pipeline(trace: &LightingTraceGpu, recorder: TraceGraphRecorder, split: bool) {
    let layout = trace.scene_layout.unwrap();
    let limit = trace
        .device
        .capabilities()
        .limits
        .max_storage_buffer_binding_size;
    assert!(layout.ranges.iter().all(|region| region.size <= limit));
    assert_eq!(
        layout.size > limit,
        split,
        "fixture must select the requested binding path"
    );
    assert_eq!(
        recorder.pipeline,
        if split {
            trace.pipeline
        } else {
            trace.packed_pipeline
        }
    );
    assert_eq!(recorder.nodes.id, recorder.triangles.id);
    assert_eq!(recorder.nodes.id, recorder.attributes.id);
}

fn run_footprint_graph<D: RenderDevice>(
    device: &D,
    queue: &prism_render_driver_wgpu::WgpuQueue,
    recorder: TraceGraphRecorder,
) -> Vec<u32> {
    let mut graph = RenderGraph::new(rhi::Extent3d::new_2d(1, 1));
    let import = |graph: &mut RenderGraph, label, buffer: TraceGraphBuffer, usage| {
        graph.import_buffer(
            label,
            BufferDesc::new(buffer.size_bytes, usage),
            ImportedBuffer {
                buffer: buffer.id,
                entry_state: BufferState::initial(),
            },
        )
    };
    // All three scene views alias one allocation. Import its native identity
    // once so graph ownership and barriers describe the actual storage read.
    assert_eq!(recorder.nodes, recorder.triangles);
    assert_eq!(recorder.nodes, recorder.attributes);
    let scene = import(
        &mut graph,
        "footprint-scene",
        recorder.nodes,
        BufferUsages::STORAGE,
    );
    let rays = import(
        &mut graph,
        "footprint-rays",
        recorder.rays,
        BufferUsages::STORAGE,
    );
    let hits = import(
        &mut graph,
        "footprint-hits",
        recorder.hits,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC,
    );
    graph.add_compute_pass(
        "physical-trace-footprint",
        PassFlags::SIDE_EFFECT,
        {
            let recorder = recorder.clone();
            move |builder| {
            builder.read_storage_buffer(scene);
            builder.read_storage_buffer(rays);
            builder.write_storage_buffer(hits);
            move |context| recorder.record_graph(context)
            }
        },
    );
    let recorded = graph
        .execute(device, queue)
        .expect("physical trace footprint graph must execute");
    let bytes = queue
        .read_buffer(recorder.hits.id, recorder.hits.size_bytes)
        .expect("physical trace hit readback must finish");
    let words = bytemuck::try_cast_slice::<u8, u32>(&bytes)
        .unwrap()
        .to_vec();
    recorded.release(device);
    words
}

fn assert_gpu_footprints(scene: &PackedTraceScene, rays: &[TraceRay], words: &[u32]) {
    assert_eq!((RAY_WORDS, HIT_WORDS), (28, 44));
    let expected = trace_reference(scene, rays).unwrap();
    assert!(words.len() >= rays.len() * 44);
    for (index, (ray, hit)) in rays.iter().zip(expected).enumerate() {
        let row = &words[index * 44..(index + 1) * 44];
        assert_eq!(row[0], u32::from(hit.hit), "ray {index}: hit state");
        assert_eq!(row[1], hit.primitive, "ray {index}: primitive");
        assert_eq!(row[5], hit.triangle_index, "ray {index}: packed triangle");
        if !hit.hit {
            assert_eq!(
                &row[18..44],
                &[0; 26],
                "ray {index}: miss must clear attributes and footprint"
            );
            continue;
        }
        for (offset, value) in [hit.t, hit.u, hit.v].into_iter().enumerate() {
            close(
                f32::from_bits(row[2 + offset]),
                f64::from(value),
                "CPU t/u/v",
            );
        }
        assert_eq!(
            &row[6..13],
            &[
                hit.instance_id,
                hit.geometry_id,
                hit.material_index,
                hit.material_generation,
                hit.material_revision,
                hit.material_epoch as u32,
                (hit.material_epoch >> 32) as u32,
            ],
            "ray {index}: authoritative material identity"
        );
        assert_eq!(
            &row[13..18],
            &hit.execution_binding,
            "ray {index}: execution proof"
        );
        for (start, values) in [
            (18, hit.uv.as_slice()),
            (20, hit.shading_normal.as_slice()),
            (23, hit.tangent.as_slice()),
            (30, hit.position.as_slice()),
            (33, hit.geometry_normal.as_slice()),
        ] {
            for (c, value) in values.iter().enumerate() {
                close(
                    f32::from_bits(row[start + c]),
                    f64::from(*value),
                    "CPU hit attribute",
                );
            }
        }
        assert_eq!(&row[27..30], &ray.direction.map(f32::to_bits));
        let (t, uv, independent) = affine_footprint(scene, *ray, hit.triangle_index as usize);
        close(f32::from_bits(row[2]), t, "independent hit t");
        for c in 0..2 {
            close(f32::from_bits(row[18 + c]), uv[c], "independent hit UV");
        }
        assert_eq!(
            row[41],
            u32::from(independent.is_some()),
            "ray {index}: known flag"
        );
        assert_eq!(&row[42..44], &[0, 0], "ray {index}: reserved hit words");
        if let Some(derivatives) = independent {
            let cpu = hit
                .uv_differentials
                .expect("CPU must preserve known footprint");
            for axis in 0..2 {
                for c in 0..2 {
                    let value = f32::from_bits(row[36 + 2 * axis + c]);
                    close(value, derivatives[axis][c], "independent GPU UV derivative");
                    close(value, f64::from(cpu[axis][c]), "CPU/GPU UV derivative");
                }
            }
            let area = (derivatives[0][0] * derivatives[1][1]
                - derivatives[0][1] * derivatives[1][0])
                .abs();
            close(f32::from_bits(row[40]), area, "absolute UV determinant");
            let gpu_dx = [f32::from_bits(row[36]), f32::from_bits(row[37])];
            let gpu_dy = [f32::from_bits(row[38]), f32::from_bits(row[39])];
            close(
                f32::from_bits(row[40]),
                f64::from((gpu_dx[0] * gpu_dy[1] - gpu_dx[1] * gpu_dy[0]).abs()),
                "GPU gradient determinant",
            );
            if derivatives == [[0.0; 2]; 2] {
                assert!(row[36..41].iter().all(|word| f32::from_bits(*word) == 0.0));
                assert_eq!(row[41], 1, "point footprint remains known");
            }
        } else {
            assert_eq!(hit.uv_differentials, None);
            assert_eq!(
                &row[36..44],
                &[0; 8],
                "unknown must have no derivative/area payload"
            );
        }
    }
}

#[test]
fn hardware_trace_footprints_match_affine_oracle_across_workgroups_packed_and_split() {
    let Some((hardware, queue)) = hardware_footprint_device() else {
        return;
    };
    let scene = footprint_scene();
    let mut rays = footprint_rays();
    rays.push(reflected_trace_ray(&scene, rays[0]));
    assert!(rays.len() > 2 * WORKGROUP_SIZE as usize);
    let batches = [
        rays.clone(),
        rays.iter().rev().take(7).copied().collect(),
        rays.iter().rev().copied().collect(),
    ];
    let output_bytes = (rays.len() * 44 * 4) as u64;
    let mut packed_readbacks = Vec::new();
    for split in [false, true] {
        let device = footprint_device(hardware.clone(), split);
        let output = device.create_buffer(&BufferDescriptor::new(
            output_bytes,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        ));
        let mut trace = LightingTraceGpu::new(device.clone());
        for (batch, rays) in batches.iter().enumerate() {
            let recorder = trace
                .prepare_graph(
                    &queue,
                    &BorrowedPackedTraceScene::from(&scene),
                    rays,
                    output,
                    output_bytes,
                    None,
                )
                .unwrap();
            assert_eq!(
                recorder.workgroups,
                (rays.len() as u32).div_ceil(WORKGROUP_SIZE)
            );
            assert_footprint_pipeline(&trace, recorder.clone(), split);
            let words = run_footprint_graph(device.as_ref(), &queue, recorder);
            assert_gpu_footprints(&scene, rays, &words);
            if split {
                let packed: &Vec<u32> = &packed_readbacks[batch];
                for (a, b) in words[..rays.len() * 44]
                    .chunks_exact(44)
                    .zip(packed.chunks_exact(44))
                {
                    assert_eq!(a[0], b[0]);
                    assert_eq!(a[41], b[41]);
                    for word in 36..41 {
                        close(
                            f32::from_bits(a[word]),
                            f64::from(f32::from_bits(b[word])),
                            "packed/split footprint",
                        );
                    }
                }
            } else {
                packed_readbacks.push(words[..rays.len() * 44].to_vec());
            }
        }
        drop(trace);
        device.destroy_buffer(output);
    }
}

#[test]
fn hardware_trace_rejects_reserved_and_unknown_ray_payload_pollution_packed_and_split() {
    let Some((hardware, queue)) = hardware_footprint_device() else {
        return;
    };
    let scene = footprint_scene();
    let finite = footprint_rays()[0];
    let unknown = TraceRay {
        differentials: None,
        ..finite
    };
    let zero = with_footprint(finite, true);
    let mut mutations = Vec::new();
    for word in [11, 24, 25, 26, 27] {
        mutations.push((finite, word, 1u32));
        mutations.push((unknown, word, 1u32));
    }
    for value in [2, u32::MAX] {
        mutations.push((finite, 10, value));
    }
    // Unit-direction derivatives must be tangent to the direction sphere.
    // A finite radial component cannot be silently projected away by a reader.
    mutations.push((finite, 20, 0.125_f32.to_bits()));
    mutations.push((finite, 23, 0.125_f32.to_bits()));
    mutations.push((finite, 4, 0.5_f32.to_bits()));
    // Even finite or negative-zero bits are illegal when the producer says
    // unknown. Check every origin/direction differential component.
    for word in 12..24 {
        mutations.push((unknown, word, 0.5f32.to_bits()));
        mutations.push((unknown, word, (-0.0f32).to_bits()));
        mutations.push((finite, word, f32::NAN.to_bits()));
        mutations.push((finite, word, f32::INFINITY.to_bits()));
    }
    let mut rays: Vec<_> = mutations.iter().map(|(ray, _, _)| *ray).collect();
    // Untouched controls prove the mutation's scope and flag distinction.
    rays.extend([finite, zero, unknown]);
    let output_bytes = (rays.len() * 44 * 4) as u64;
    for split in [false, true] {
        let device = footprint_device(hardware.clone(), split);
        let output = device.create_buffer(&BufferDescriptor::new(
            output_bytes,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        ));
        let mut trace = LightingTraceGpu::new(device.clone());
        let recorder = trace
            .prepare_graph(
                &queue,
                &BorrowedPackedTraceScene::from(&scene),
                &rays,
                output,
                output_bytes,
                None,
            )
            .unwrap();
        assert_footprint_pipeline(&trace, recorder.clone(), split);
        // First populate every output with a real hit. A subsequent error must
        // clear a prior footprint, not accidentally pass on zero-filled memory.
        let clean = run_footprint_graph(device.as_ref(), &queue, recorder.clone());
        assert_gpu_footprints(&scene, &rays, &clean);
        let ray_buffer = trace.upload.rays.unwrap().id;
        assert_eq!(ray_buffer, recorder.rays.id);
        for (index, (_, word, value)) in mutations.iter().enumerate() {
            queue.write_buffer(
                ray_buffer,
                ((index * 28 + word) * 4) as u64,
                bytemuck::bytes_of(value),
            );
        }
        // No prepare/upload here: it would replace the deliberately bad GPU
        // bytes with the validated CPU rays and defeat the rejection test.
        let corrupted = run_footprint_graph(device.as_ref(), &queue, recorder);
        for (index, (_, word, value)) in mutations.iter().enumerate() {
            let row = &corrupted[index * 44..(index + 1) * 44];
            assert_eq!(
                row[0], 2,
                "split={split} ray={index} word={word} value={value:#x}: malformed is an error"
            );
            assert_eq!(row[1], u32::MAX);
            assert_eq!(row[5], u32::MAX);
            assert_eq!(&row[2..5], &[0; 3]);
            assert_eq!(
                &row[18..44],
                &[0; 26],
                "error must clear prior hit attributes and footprint"
            );
        }
        let start = mutations.len() * 44;
        assert_gpu_footprints(&scene, &[finite, zero, unknown], &corrupted[start..]);
        drop(trace);
        device.destroy_buffer(output);
    }
}
