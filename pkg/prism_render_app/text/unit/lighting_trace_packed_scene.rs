use super::*;

#[test]
fn descriptor_cache_rebinds_same_ids_when_external_ranges_change() {
    let (device, queue) = descriptor_device();
    let mut trace = LightingTraceGpu::new(device.clone());
    let (scene, ray, _) = candidate_fixture();
    let hits = device.create_buffer(&BufferDescriptor::new(4096, BufferUsages::STORAGE));
    let mut previous = None;
    for size in [(HIT_WORDS * 4) as u64, 4096, 4096] {
        let recorder = trace
            .prepare_graph(
                &queue,
                &BorrowedPackedTraceScene::from(&scene),
                &[ray],
                hits,
                size,
                None,
            )
            .unwrap();
        if let Some((old_size, old_group)) = previous {
            assert_eq!(old_group == recorder.bind_group, old_size == size);
        }
        let descriptors = device.groups.lock().unwrap();
        assert_eq!(
            descriptors.last().unwrap().entries.last().unwrap().resource,
            rhi::BindingResource::Buffer {
                buffer: hits,
                offset: 0,
                size: Some(size)
            }
        );
        previous = Some((size, recorder.bind_group));
    }
    assert_eq!(device.groups.lock().unwrap().len(), 2);
    drop(trace);
    device.destroy_buffer(hits);
    assert_eq!(device.inner.live_resource_count(), 0);
}

fn repeated_scene(count: usize) -> PackedTraceScene {
    let (mut scene, _, _) = candidate_fixture();
    let triangle = scene.triangles.clone();
    let attribute = scene.hit_attributes.as_ref().unwrap()[0];
    scene.triangles.clear();
    scene.hit_attributes.as_mut().unwrap().clear();
    for i in 0..count {
        scene.triangles.extend_from_slice(&triangle);
        scene.triangles[i * TRIANGLE_WORDS + 9] = 19 + i as u32;
        scene.hit_attributes.as_mut().unwrap().push(attribute);
    }
    assert_eq!(scene.nodes.len(), NODE_WORDS);
    scene.nodes[8] = count as u32;
    scene.validate().unwrap();
    scene.validate_secondary_attributes().unwrap();
    scene
}

#[test]
fn packed_scene_relocation_and_live_range_changes_rebind_without_gpu_allocation_growth() {
    let (device, queue) = descriptor_device();
    let mut trace = LightingTraceGpu::new(device.clone());
    let (_, ray, _) = candidate_fixture();
    let buffers = [(HIT_WORDS * 4) as u64, 128, 80, 32, 64].map(|size| {
        device.create_buffer(&BufferDescriptor::new(
            size,
            BufferUsages::STORAGE | BufferUsages::UNIFORM,
        ))
    });
    let [hits, radiance, surfaces, params, candidates] = buffers;
    let target = LightingGiCandidateTarget {
        candidates,
        candidates_size_bytes: 64,
        radiance,
        radiance_size_bytes: 128,
        surfaces,
        surfaces_size_bytes: 80,
        params,
        params_size_bytes: 32,
        surface_count: 1,
        rays_per_surface: 1,
    };
    let large = repeated_scene(8);
    let small = repeated_scene(1);
    let medium = repeated_scene(7);
    let mut previous: Option<(TraceGraphBuffer, (rhi::BindGroupId, rhi::BindGroupId))> = None;
    let mut layouts = Vec::new();
    for (frame, scene) in [&large, &small, &medium, &medium].into_iter().enumerate() {
        let recorder = trace
            .prepare_graph(
                &queue,
                &BorrowedPackedTraceScene::from(scene),
                &[ray],
                hits,
                (HIT_WORDS * 4) as u64,
                Some(target),
            )
            .unwrap();
        let stats = trace.buffer_capacity_stats();
        assert_eq!(
            stats.allocations, 2,
            "one scene allocation plus one ray allocation"
        );
        assert_eq!(stats.scene_uploads, (frame + 1).min(3) as u64);
        assert_eq!(stats.retired_buffers, 0);
        assert_eq!(recorder.nodes, recorder.triangles);
        assert_eq!(recorder.nodes, recorder.attributes);
        assert_eq!(recorder.nodes.size_bytes, stats.scene_bytes);
        let layout = trace.scene_layout.unwrap();
        let groups = (recorder.bind_group, recorder.candidate_bind_group.unwrap());
        if let Some((previous_scene, previous_groups)) = previous {
            assert_eq!(previous_scene, recorder.nodes);
            if frame == 3 {
                assert_eq!(
                    previous_groups, groups,
                    "stable views must reuse bind groups"
                );
            } else {
                assert_eq!(
                    previous_groups.0, groups.0,
                    "the packed whole-allocation binding stays stable"
                );
                assert_ne!(previous_groups.1, groups.1);
            }
        }
        let descriptors = device.groups.lock().unwrap();
        let trace_group = &descriptors[0];
        assert_eq!(trace_group.entries.len(), 3);
        assert_eq!(
            trace_group.entries[0].resource,
            rhi::BindingResource::Buffer {
                buffer: recorder.nodes.id,
                offset: 0,
                size: Some(stats.scene_bytes),
            }
        );
        let candidate_group = &descriptors[frame.min(2) + 1];
        for (binding, region) in [(2, layout.ranges[1]), (3, layout.ranges[2])] {
            assert_eq!(
                candidate_group.entries[binding].resource,
                rhi::BindingResource::Buffer {
                    buffer: recorder.nodes.id,
                    offset: region.offset,
                    size: Some(region.size),
                }
            );
        }
        drop(descriptors);
        layouts.push(layout);
        previous = Some((recorder.nodes, groups));
    }
    assert_ne!(layouts[0].ranges[2].offset, layouts[1].ranges[2].offset);
    assert_ne!(layouts[1].ranges[2].offset, layouts[2].ranges[2].offset);
    assert_eq!(device.groups.lock().unwrap().len(), 4);
    drop(trace);
    for buffer in buffers {
        device.destroy_buffer(buffer);
    }
    assert_eq!(device.inner.live_resource_count(), 0);
}

#[test]
fn packed_scene_exceeding_one_binding_keeps_exact_separate_views() {
    let (mut device, queue) = descriptor_device();
    let caps = &mut Arc::get_mut(&mut device).unwrap().capabilities;
    caps.limits.max_storage_buffer_binding_size = 1024;
    caps.limits.max_buffer_size = 4096;
    let mut trace = LightingTraceGpu::new(device.clone());
    let (_, ray, _) = candidate_fixture();
    let scene = repeated_scene(3);
    let output = device.create_buffer(&BufferDescriptor::new(
        (HIT_WORDS * 4) as u64,
        BufferUsages::STORAGE,
    ));
    let recorder = trace
        .prepare_graph(
            &queue,
            &BorrowedPackedTraceScene::from(&scene),
            &[ray],
            output,
            (HIT_WORDS * 4) as u64,
            None,
        )
        .unwrap();
    assert_eq!(recorder.pipeline, trace.pipeline);
    assert!(recorder.nodes.size_bytes > 1024);
    let layout = trace.scene_layout.unwrap();
    let groups = device.groups.lock().unwrap();
    assert_eq!(groups[0].layout, Some(trace.layout));
    assert_eq!(groups[0].entries.len(), 5);
    for (binding, region) in layout.ranges.into_iter().enumerate() {
        assert!(region.size <= 1024);
        assert_eq!(
            groups[0].entries[binding].resource,
            rhi::BindingResource::Buffer {
                buffer: recorder.nodes.id,
                offset: region.offset,
                size: Some(region.size),
            }
        );
    }
    drop(groups);
    let small = repeated_scene(1);
    let compact = trace
        .prepare_graph(
            &queue,
            &BorrowedPackedTraceScene::from(&small),
            &[ray],
            output,
            (HIT_WORDS * 4) as u64,
            None,
        )
        .unwrap();
    assert_ne!(
        compact.nodes.id, recorder.nodes.id,
        "a live earlier recorder freezes its scene even when the new scene shrinks"
    );
    assert_eq!(compact.pipeline, trace.packed_pipeline);
    let groups = device.groups.lock().unwrap();
    assert_eq!(groups[1].layout, Some(trace.packed_layout));
    assert_eq!(groups[1].entries.len(), 3);
    assert_eq!(
        groups[1].entries[0].resource,
        rhi::BindingResource::Buffer {
            buffer: compact.nodes.id,
            offset: 0,
            size: Some(1024),
        }
    );
    drop(groups);
    assert_eq!(trace.buffer_capacity_stats().allocations, 4);
    let retained = device.inner.live_resource_count();
    drop(trace);
    assert_eq!(
        device.inner.live_resource_count(),
        retained,
        "both recorders retain the original device objects after producer teardown"
    );
    drop(compact);
    drop(recorder);
    device.destroy_buffer(output);
    assert_eq!(device.inner.live_resource_count(), 0);
}

#[test]
fn hardware_packed_scene_relocation_keeps_exact_geometry_and_attribute_views() {
    let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => pair,
        Err(error) => {
            assert!(
                !require_hardware_gpu(),
                "physical packed scene validation required: {error:?}"
            );
            eprintln!("SKIPPED packed scene GPU parity: {error:?}");
            return;
        }
    };
    let device = Arc::new(device);
    let mut trace = LightingTraceGpu::new(device.clone());
    let (_, ray, _) = candidate_fixture();
    let hits = device.create_buffer(&BufferDescriptor::new(
        HIT_WORDS as u64 * 4,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC,
    ));
    let large = repeated_scene(8);
    let small = repeated_scene(1);
    let medium = repeated_scene(7);
    let mut allocation = None;
    for scene in [&large, &small, &medium, &medium] {
        let recorder = trace
            .prepare_graph(
                &queue,
                &BorrowedPackedTraceScene::from(scene),
                &[ray],
                hits,
                HIT_WORDS as u64 * 4,
                None,
            )
            .unwrap();
        assert_eq!(recorder.pipeline, trace.packed_pipeline);
        if let Some(previous) = allocation {
            assert_eq!(previous, recorder.nodes);
        }
        allocation = Some(recorder.nodes);
        let mut encoder = rhi::CommandEncoder::new();
        recorder.record(&mut encoder);
        queue.submit(&[encoder.finish()]);
        let bytes = queue.read_buffer(hits, HIT_WORDS as u64 * 4).unwrap();
        let words: &[u32] = bytemuck::cast_slice(&bytes);
        let expected = trace_reference(scene, &[ray]).unwrap()[0];
        assert_eq!(words[0], 1);
        assert_eq!(
            words[1], expected.primitive,
            "must not read a stale trailing triangle"
        );
        assert_eq!(words[5], expected.triangle_index);
        assert_eq!(
            &words[6..11],
            &[
                expected.instance_id,
                expected.geometry_id,
                expected.material_index,
                expected.material_generation,
                expected.material_revision,
            ]
        );
        for (offset, value) in [expected.t, expected.u, expected.v].into_iter().enumerate() {
            assert!((f32::from_bits(words[2 + offset]) - value).abs() < 1e-5);
        }
        if scene.triangles.len() == TRIANGLE_WORDS {
            let prefix = trace.scene_layout.unwrap().prefix(true);
            for index in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
                let mut corrupt = prefix;
                corrupt[index] = u32::MAX;
                queue.write_buffer(recorder.nodes.id, 0, bytemuck::cast_slice(&corrupt));
                let mut encoder = rhi::CommandEncoder::new();
                recorder.record(&mut encoder);
                queue.submit(&[encoder.finish()]);
                let bytes = queue.read_buffer(hits, HIT_WORDS as u64 * 4).unwrap();
                let words: &[u32] = bytemuck::cast_slice(&bytes);
                assert_eq!(
                    words[0], 2,
                    "corrupt prefix word {index} must be invalid, not a miss"
                );
                assert_eq!(words[1], u32::MAX);
            }
            queue.write_buffer(recorder.nodes.id, 0, bytemuck::cast_slice(&prefix));
        }
        assert_eq!(trace.buffer_capacity_stats().allocations, 2);
    }
    assert_eq!(trace.buffer_capacity_stats().scene_uploads, 3);
    drop(trace);
    device.destroy_buffer(hits);
}
