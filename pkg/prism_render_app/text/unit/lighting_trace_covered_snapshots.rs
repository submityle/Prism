// Real commands execute in reverse order after all mutable preparations.
// External buffers deliberately have separate owners; only trace-owned state
// is covered by this producer's COW contract.
fn snapshot_target(
    gpu: &mut CoveredGpuFixture,
    rays: &[TraceRay],
) -> (TraceGraphBuffer, LightingGiCandidateTarget) {
    let mut allocate = |size, usage| {
        let id = gpu
            .device
            .create_buffer(&BufferDescriptor::new(size, usage));
        gpu.buffers.push(id);
        id
    };
    let hit_bytes = (rays.len() * HIT_WORDS * 4) as u64;
    let hits = allocate(hit_bytes, BufferUsages::STORAGE | BufferUsages::COPY_SRC);
    let surface_bytes = (rays.len() * 80) as u64;
    let surfaces = allocate(
        surface_bytes,
        BufferUsages::STORAGE | BufferUsages::COPY_DST,
    );
    let params = allocate(32, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    let candidate_bytes = (rays.len() * core::mem::size_of::<LightingGiCandidateInput>()) as u64;
    let candidates = allocate(
        candidate_bytes,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC,
    );
    let radiance = allocate(16, BufferUsages::STORAGE);
    let mut words = Vec::new();
    for (index, ray) in rays.iter().enumerate() {
        for lane in [
            [ray.origin[0], ray.origin[1], ray.origin[2], 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.8, 0.5, 0.25, 1.0],
            [0.0; 4],
        ] {
            words.extend(lane.map(f32::to_bits));
        }
        words.extend([index as u32, 1, 0, 0]);
    }
    gpu.queue
        .write_buffer(surfaces, 0, bytemuck::cast_slice(&words));
    gpu.queue.write_buffer(
        params,
        0,
        bytemuck::cast_slice(&[rays.len() as u32, 0, 0, 1, 0, 0, 0, 0]),
    );
    (
        TraceGraphBuffer {
            id: hits,
            size_bytes: hit_bytes,
        },
        LightingGiCandidateTarget {
            candidates,
            candidates_size_bytes: candidate_bytes,
            radiance,
            radiance_size_bytes: 16,
            surfaces,
            surfaces_size_bytes: surface_bytes,
            params,
            params_size_bytes: 32,
            surface_count: rays.len() as u32,
            rays_per_surface: 1,
        },
    )
}

fn scene_owner(scene: &PackedTraceScene) -> Arc<GpuBvhBuffers> {
    Arc::new(GpuBvhBuffers {
        nodes: scene.nodes.clone(),
        triangles: scene.triangles.clone(),
        hit_attributes: scene.hit_attributes.clone(),
    })
}

#[test]
fn hardware_covered_prepared_snapshots_reverse_native_graphs() {
    let Some(mut gpu) = CoveredGpuFixture::new(false) else {
        return;
    };
    let scene_a = covered_scene(&[(1.0, Boundary::Hole), (2.0, Boundary::Opaque)], false);
    let scene_b = covered_scene(&[(7.0, Boundary::Opaque)], false);
    let owner_a = scene_owner(&scene_a);
    let owner_b = scene_owner(&scene_b);
    let rays_a = covered_rays(131);
    let rays_b = covered_rays(1);
    let mut rays_c = covered_rays(130);
    for ray in &mut rays_c {
        ray.t_max = 1.5;
    }
    let empty_lighting = crate::lighting::ExtractedLightingInputs::default();
    let mut lighting = crate::lighting::ExtractedLightingInputs::default();
    lighting
        .directionals
        .push(crate::lighting::LightingDirectionalInput {
            illuminance: [0.5, 1.0, 2.0],
            ..Default::default()
        });
    let mut records = Vec::new();
    let mut expected_tables = Vec::new();
    for (index, (owner, rays)) in [
        (&owner_a, &rays_a),
        (&owner_b, &rays_b),
        (&owner_a, &rays_c),
    ]
    .into_iter()
    .enumerate()
    {
        let (hits, target) = snapshot_target(&mut gpu, rays);
        let mut input = gpu.input.clone();
        if index == 1 {
            input = input.with_scene_lighting(&empty_lighting);
            input.config.material_epoch_low += 1; // deliberate stale frame
            input.execution_program_rows = Arc::new(vec![[0, 0, 1, 0, 0]]);
        } else if index == 2 {
            input = input.with_scene_lighting(&lighting);
        }
        let mut table = Vec::new();
        pack_execution_table(
            &mut table,
            &input.execution_plan_rows,
            &input.execution_program_rows,
        )
        .unwrap();
        input.incident_lighting.append(&mut table).unwrap();
        expected_tables.push(table);
        records.push(
            gpu.trace
                .as_mut()
                .unwrap()
                .prepare_graph_with_material_evaluator(
                    &gpu.queue,
                    &BorrowedPackedTraceScene::from(owner),
                    rays,
                    hits.id,
                    hits.size_bytes,
                    Some(target),
                    Some(input),
                    None,
                )
                .unwrap(),
        );
    }
    let [a, b, c] = records.as_slice() else {
        unreachable!()
    };
    assert_eq!(
        a.nodes, c.nodes,
        "A -> B -> A shares the still-pinned immutable scene"
    );
    assert_ne!(a.nodes.id, b.nodes.id);
    assert_eq!(
        a.covered_scene_textures.unwrap().map(|t| t.texture),
        c.covered_scene_textures.unwrap().map(|t| t.texture)
    );
    assert_ne!(
        a.covered_scene_textures.unwrap()[0].texture,
        b.covered_scene_textures.unwrap()[0].texture
    );
    for (left, right) in [(a, b), (b, c), (a, c)] {
        assert_ne!(left.rays.id, right.rays.id);
        assert_ne!(
            left.covered_counts.unwrap().id,
            right.covered_counts.unwrap().id
        );
        assert_ne!(
            left.evaluator_config.unwrap().id,
            right.evaluator_config.unwrap().id
        );
        assert_ne!(
            left.execution_table.unwrap().id,
            right.execution_table.unwrap().id
        );
        assert_ne!(
            left.material_evaluations.unwrap().id,
            right.material_evaluations.unwrap().id
        );
    }
    let stats = gpu.trace.as_ref().unwrap().buffer_capacity_stats();
    assert_eq!(stats.upload_snapshots, 3);
    assert_eq!(stats.scene_uploads, 2);
    assert_eq!(stats.covered_scene_uploads, 2);
    assert!(stats.pooled_scene_bytes > 0 && stats.pooled_upload_bytes > 0);
    // Validate the immutable execution/light suffix after all three prepares.
    for (recorder, expected) in records.iter().zip(&expected_tables) {
        let bytes = gpu
            .queue
            .read_buffer(
                recorder.execution_table.unwrap().id,
                (expected.len() * 4) as u64,
            )
            .unwrap();
        assert_eq!(bytemuck::cast_slice::<u8, u32>(&bytes), expected.as_slice());
    }
    let target = crate::RenderTarget::new(gpu.device.as_ref(), rhi::Extent3d::new_2d(8, 8));
    let graphs: Vec<_> = records
        .iter()
        .map(|recorder| {
            crate::frame::target_graph_with_trace(
                &target,
                &crate::RenderQueues::new(),
                &crate::DrawFunctions::new(),
                None,
                Some(recorder.clone()),
            )
        })
        .collect();
    for (index, graph) in graphs.into_iter().enumerate().rev() {
        let recorded = graph.prepare().unwrap().record(gpu.device.as_ref());
        let (commands, _, allocations) = recorded.into_parts();
        let recorder = &records[index];
        // The Native graph without a lighting pass records trace/evaluation.
        // This fixture explicitly records the production candidate pipeline
        // afterwards; its external inputs remain owned until completion.
        let mut candidates = rhi::CommandEncoder::new();
        candidates.push_compute_pass(
            Some("snapshot-candidate-readback".into()),
            vec![
                rhi::ComputeCommand::SetPipeline(recorder.material_candidate_pipeline.unwrap()),
                rhi::ComputeCommand::SetBindGroup {
                    index: 0,
                    bind_group: recorder.material_candidate_bind_group.unwrap(),
                    dynamic_offsets: vec![],
                },
                rhi::ComputeCommand::Dispatch {
                    x: recorder.candidate_workgroups,
                    y: 1,
                    z: 1,
                },
            ],
        );
        gpu.queue.submit(&[commands, candidates.finish()]);
        allocations.mark_submitted();
        assert!(gpu.queue.wait_idle());
        let bytes = gpu
            .queue
            .read_buffer(recorder.hits.id, recorder.hits.size_bytes)
            .unwrap();
        let words = bytemuck::cast_slice::<u8, u32>(&bytes);
        if index == 0 {
            assert_covered_boundary(words, &scene_a, &rays_a, 1, 2.0, 1);
        } else if index == 1 {
            assert_covered_boundary(words, &scene_b, &rays_b, 0, 7.0, 2);
        } else {
            for row in words.chunks_exact(HIT_WORDS) {
                assert_eq!(row[0], 0);
                assert_eq!(row[1], u32::MAX);
            }
        }
        let evaluations = recorder.material_evaluations.unwrap();
        let count = [131, 1, 130][index];
        let bytes = gpu
            .queue
            .read_buffer(
                evaluations.id,
                (count * core::mem::size_of::<NativeGiMaterialEvaluationRecord>()) as u64,
            )
            .unwrap();
        let evals: &[NativeGiMaterialEvaluationRecord] = bytemuck::cast_slice(&bytes);
        let candidates = recorder.candidates.unwrap();
        let bytes = gpu
            .queue
            .read_buffer(candidates.id, candidates.size_bytes)
            .unwrap();
        let candidates: &[LightingGiCandidateInput] = bytemuck::cast_slice(&bytes);
        for (evaluation, candidate) in evals.iter().zip(candidates) {
            if index == 0 {
                evaluation
                    .validate()
                    .expect("old valid config/Unlit table must survive the stale second frame");
                let result = evaluation;
                assert_eq!(result.response_kind, 2);
                assert_eq!(result.material_index, Boundary::Opaque.slot());
                let expected = prism_render_material::GpuSurfaceParameters::default().base_color;
                for axis in 0..3 {
                    assert!((result.response_rgb[axis] - expected[axis]).abs() < 2e-5);
                    assert!((candidate.radiance[axis] - expected[axis]).abs() < 2e-5);
                }
                assert_eq!(candidate.visibility, 1.0);
            } else {
                assert!(evaluation.validate().is_err());
                assert_eq!(candidate.visibility, if index == 1 { -1.0 } else { 0.0 });
                assert_eq!(candidate.radiance, [0.0; 3]);
            }
        }
        allocations.release(gpu.device.as_ref());
    }
    drop(records);
    // Completion plus releasing the recorder returns mutable slots to the pool.
    // Repeated stable frames need no scene upload or further allocation.
    for _ in 0..8 {
        gpu.trace_borrowed(&BorrowedPackedTraceScene::from(&owner_a), &rays_a);
    }
    let after = gpu.trace.as_ref().unwrap().buffer_capacity_stats();
    assert_eq!(after.upload_snapshots, stats.upload_snapshots);
    assert_eq!(after.allocations, stats.allocations);
    assert_eq!(after.scene_uploads, stats.scene_uploads);
    assert_eq!(after.covered_scene_uploads, stats.covered_scene_uploads);
    target.destroy(gpu.device.as_ref());
}

#[test]
fn hardware_covered_borrowed_edits_preserve_unsubmitted_geometry() {
    let Some(mut gpu) = CoveredGpuFixture::new(false) else {
        return;
    };
    let mut scene = covered_scene(&[(1.0, Boundary::Hole), (2.0, Boundary::Opaque)], false);
    let original = scene.clone();
    let rays = covered_rays(129);
    let mut records = Vec::new();
    for edited in [false, true] {
        if edited {
            let front = &mut scene.hit_attributes.as_mut().unwrap()[0];
            front.material_index = Boundary::Opaque.slot();
            front.material_generation = 7 + Boundary::Opaque.slot();
        }
        let (hits, _) = snapshot_target(&mut gpu, &rays);
        records.push(
            gpu.trace
                .as_mut()
                .unwrap()
                .prepare_graph_with_material_evaluator(
                    &gpu.queue,
                    &BorrowedPackedTraceScene::from(&scene),
                    &rays,
                    hits.id,
                    hits.size_bytes,
                    None,
                    Some(gpu.input.clone()),
                    None,
                )
                .unwrap(),
        );
    }
    assert_ne!(records[0].nodes.id, records[1].nodes.id);
    assert_ne!(
        records[0].covered_scene_textures.unwrap()[2].texture,
        records[1].covered_scene_textures.unwrap()[2].texture
    );
    assert!(
        gpu.trace
            .as_ref()
            .unwrap()
            .buffer_capacity_stats()
            .retired_covered_texture_bytes
            > 0
    );
    for (index, recorder) in records.iter().enumerate().rev() {
        let mut encoder = rhi::CommandEncoder::new();
        recorder.record(&mut encoder);
        gpu.queue.submit(&[encoder.finish()]);
        let bytes = gpu
            .queue
            .read_buffer(recorder.hits.id, recorder.hits.size_bytes)
            .unwrap();
        assert_covered_boundary(
            bytemuck::cast_slice(&bytes),
            if index == 0 { &original } else { &scene },
            &rays,
            if index == 0 { 1 } else { 0 },
            if index == 0 { 2.0 } else { 1.0 },
            1,
        );
    }
}

#[test]
fn hardware_geometry_only_snapshots_reverse_recording_and_reuse_scene() {
    let Some(mut gpu) = CoveredGpuFixture::new(false) else {
        return;
    };
    let a = covered_scene(&[(2.0, Boundary::Opaque)], false);
    let b = covered_scene(
        &[(5.0, Boundary::Fractional), (8.0, Boundary::Opaque)],
        true,
    );
    let mut rays_b = covered_rays(1);
    rays_b[0].origin[0] = 10.0; // same producer, different geometry AND ray contents
    let rays_a = covered_rays(129);
    let mut records = Vec::new();
    for (scene, rays) in [(&a, &rays_a), (&b, &rays_b), (&a, &rays_a)] {
        let (hits, _) = snapshot_target(&mut gpu, rays);
        records.push(
            gpu.trace
                .as_mut()
                .unwrap()
                .prepare_graph(
                    &gpu.queue,
                    &BorrowedPackedTraceScene::from(scene),
                    rays,
                    hits.id,
                    hits.size_bytes,
                    None,
                )
                .unwrap(),
        );
    }
    assert_eq!(records[0].nodes, records[2].nodes);
    assert_ne!(records[0].nodes.id, records[1].nodes.id);
    assert_ne!(records[0].rays.id, records[2].rays.id);
    let stats = gpu.trace.as_ref().unwrap().buffer_capacity_stats();
    assert_eq!(stats.scene_uploads, 2);
    assert_eq!(stats.upload_snapshots, 3);
    for (index, recorder) in records.iter().enumerate().rev() {
        let mut encoder = rhi::CommandEncoder::new();
        recorder.record(&mut encoder);
        gpu.queue.submit(&[encoder.finish()]);
        let bytes = gpu
            .queue
            .read_buffer(recorder.hits.id, recorder.hits.size_bytes)
            .unwrap();
        let rows = bytemuck::cast_slice::<u8, u32>(&bytes);
        let expected = trace_reference(
            if index == 1 { &b } else { &a },
            if index == 1 { &rays_b } else { &rays_a },
        )
        .unwrap();
        for (row, hit) in rows.chunks_exact(HIT_WORDS).zip(expected) {
            assert_eq!(row[0], u32::from(hit.hit));
            assert_eq!(row[1], hit.primitive);
            assert_eq!(row[5], hit.triangle_index);
            if hit.hit {
                assert!((f32::from_bits(row[2]) - hit.t).abs() < 1e-6);
            }
        }
    }
}
