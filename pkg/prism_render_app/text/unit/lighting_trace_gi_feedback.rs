// Included under the physical covered-trace fixture. Only production record()
// writes hits and samples; the host supplies geometry, rays and material inputs.

// Extending the counts uniform must not rewrite identifiers inside a linked
// Registered body. Local shadowing belongs to the shader's lexical scopes.
#[test]
fn gi_feedback_uniform_extension_preserves_link_local_identifiers() {
    let mut link = prism_render_material::response_source::linked_registered_response_wgsl(&[]);
    link.push_str("\nfn prism_feedback_scope_check()->u32 { let covered_counts = 3u; let covered_feedback = vec4<u32>(4u); return covered_counts + covered_feedback.x; }\n");
    for bindless in [false, true] {
        let source = super::super::covered_gpu::shader_source(&link, bindless);
        assert!(source.contains("let covered_counts = 3u;"));
        assert!(source.contains("let covered_feedback = vec4<u32>(4u);"));
        let mut module: wesl::syntax::TranslationUnit = source.parse().unwrap();
        wesl::SyntaxUtil::retarget_idents(&mut module);
        wesl::validate_wgsl(&module).unwrap();
    }
}

fn feedback_output(gpu: &mut CoveredGpuFixture, count: usize, enabled: bool) -> TraceGraphBuffer {
    assert_eq!(HIT_WORDS, 44);
    assert_eq!(GI_FEEDBACK_SAMPLE_WORDS, 12);
    let size_bytes = (count * (44 + if enabled { 12 } else { 0 }) * 4) as u64;
    let id = gpu.device.create_buffer(&BufferDescriptor::new(
        size_bytes,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC,
    ));
    gpu.buffers.push(id);
    TraceGraphBuffer { id, size_bytes }
}

fn feedback_prepare(
    gpu: &mut CoveredGpuFixture,
    scene: &PackedTraceScene,
    rays: &[TraceRay],
    output: TraceGraphBuffer,
    phase: Option<u64>,
) -> TraceGraphRecorder {
    let recorder = gpu
        .trace
        .as_mut()
        .unwrap()
        .prepare_graph_with_material_evaluator(
            &gpu.queue,
            &BorrowedPackedTraceScene::from(scene),
            rays,
            output.id,
            output.size_bytes,
            None,
            Some(gpu.input.clone()),
            phase.map(|phase| TraceGiFeedbackConfig { phase }),
        )
        .expect("real covered traversal admits the feedback output range");
    assert!(recorder.covered_dispatch.is_some());
    assert_eq!(recorder.workgroups, (rays.len() as u32).div_ceil(64));
    assert_eq!(recorder.covered_counts.unwrap().size_bytes, 32);
    let expected_bytes = (rays.len() * (44 + if phase.is_some() { 12 } else { 0 }) * 4) as u64;
    assert_eq!(recorder.hits.id, output.id);
    assert_eq!(recorder.hits.size_bytes, expected_bytes);
    if let Some(region) = &recorder.gi_feedback {
        assert!(phase.is_some());
        assert_eq!(region.buffer, recorder.hits);
        assert_eq!(region.offset_words as usize, rays.len() * 44);
        assert_eq!(region.samples as usize, rays.len());
        assert_eq!(
            u64::from(region.offset_words + region.samples * 12) * 4,
            expected_bytes,
        );
    } else {
        assert!(phase.is_none());
    }
    recorder
}

fn feedback_read(gpu: &CoveredGpuFixture, output: TraceGraphBuffer) -> Vec<u32> {
    let bytes = gpu
        .queue
        .read_buffer(output.id, output.size_bytes)
        .expect("physical GPU feedback readback completes");
    assert_eq!(bytes.len() as u64, output.size_bytes);
    bytemuck::cast_slice::<u8, u32>(&bytes).to_vec()
}

fn feedback_run(gpu: &CoveredGpuFixture, recorder: &TraceGraphRecorder) -> Vec<u32> {
    let mut encoder = rhi::CommandEncoder::new();
    recorder.record(&mut encoder);
    gpu.queue.submit(&[encoder.finish()]);
    feedback_read(gpu, recorder.hits)
}

fn feedback_rays(count: usize, point: bool) -> Vec<TraceRay> {
    let mut rays = covered_rays(count);
    for ray in &mut rays {
        let origins = if point {
            [[0.0; 3]; 2]
        } else {
            [[0.125, 0.0, 0.0], [0.0, 0.25, 0.0]]
        };
        ray.differentials = Some(
            PathRayDifferential::from_unit_ray(ray.origin, ray.direction, origins, [[0.0; 3]; 2])
                .unwrap(),
        );
    }
    rays
}

// Unique, affine UVs identify every plane even though all holes deliberately
// share one valid material. This is geometry input, not a CPU sample selector.
fn feedback_scene(planes: &[(f32, Boundary)], internal_nodes: bool) -> PackedTraceScene {
    let mut scene = covered_scene(planes, internal_nodes);
    let attributes = scene.hit_attributes.as_mut().unwrap();
    for (triangle, attributes) in scene.triangles.chunks_exact(TRIANGLE_WORDS).zip(attributes) {
        let plane = triangle[9] - COVERED_PRIMITIVE_BASE;
        let base = plane as f32 * 2.0;
        attributes.uv0 = [base, 0.0];
        attributes.uv1 = [base + 1.0, 0.0];
        attributes.uv2 = [base, 1.0];
    }
    scene.validate().unwrap();
    scene.validate_secondary_attributes().unwrap();
    scene
}

fn feedback_sample_plane(sample: &[u32], ray: &TraceRay, planes: usize) -> usize {
    assert_eq!(sample.len(), 12);
    assert_eq!(
        sample[0], 1,
        "coverage-proven geometric candidate with a known footprint"
    );
    let u = f32::from_bits(sample[4]);
    assert!(u.is_finite());
    let plane = ((u - (0.25 + ray.origin[0] * 0.5)) * 0.5).round();
    assert!(
        plane >= 0.0 && plane < planes as f32,
        "sample UV selects an encountered plane: {u}"
    );
    plane as usize
}

fn assert_feedback_sample(sample: &[u32], ray: &TraceRay, plane: usize, boundary: Boundary) {
    assert_eq!(sample.len(), 12);
    let slot = boundary.slot();
    assert_eq!(&sample[..4], &[1, slot, 7 + slot, COVERED_REVISION]);
    let expected_uv = [plane as f32 * 2.0 + 0.25 + ray.origin[0] * 0.5, 0.5];
    for (word, expected) in sample[4..6].iter().zip(expected_uv) {
        assert!((f32::from_bits(*word) - expected).abs() <= 3e-5);
    }
    let differential = ray
        .differentials
        .expect("this assertion requires a known footprint");
    // The ray has no angular derivatives. The triangle/UV map gives these
    // gradients analytically, independently of traversal and reservoir choice.
    assert_eq!(differential.direction_derivatives(), [[0.0; 3]; 2]);
    let point = differential.origin_derivatives() == [[0.0; 3]; 2];
    let gradients: [f32; 4] = if point {
        [0.0; 4]
    } else {
        [0.0625, 0.0, -0.0625, 0.125]
    };
    let scalar = if point {
        0.0
    } else {
        (0.0625f32.powi(2) + 0.125f32.powi(2)).sqrt()
    };
    assert!((f32::from_bits(sample[6]) - scalar).abs() <= 2e-6);
    assert_eq!(sample[7], 0, "raw sample padding");
    for (word, expected) in sample[8..12].iter().zip(gradients) {
        assert!((f32::from_bits(*word) - expected).abs() <= 2e-6);
    }
}

#[test]
fn hardware_gi_feedback_opt_in_checks_exact_tail_size_and_preserves_known_zero() {
    let Some(mut gpu) = CoveredGpuFixture::new(false) else {
        return;
    };
    let scene = feedback_scene(&[(1.0, Boundary::Opaque)], false);
    let rays = feedback_rays(131, true);
    let hit_only = feedback_output(&mut gpu, rays.len(), false);
    let combined = feedback_output(&mut gpu, rays.len(), true);
    let baseline = feedback_prepare(&mut gpu, &scene, &rays, hit_only, None);
    let expected_hits = feedback_run(&gpu, &baseline);
    assert_eq!(expected_hits.len(), rays.len() * 44);
    drop(baseline);

    for short_bytes in [hit_only.size_bytes, combined.size_bytes - 4] {
        let result = gpu
            .trace
            .as_mut()
            .unwrap()
            .prepare_graph_with_material_evaluator(
                &gpu.queue,
                &BorrowedPackedTraceScene::from(&scene),
                &rays,
                combined.id,
                short_bytes,
                None,
                Some(gpu.input.clone()),
                Some(TraceGiFeedbackConfig { phase: 0 }),
            );
        assert!(matches!(result, Err(TraceGpuError::OutputBufferTooSmall)));
    }
    let result = gpu
        .trace
        .as_mut()
        .unwrap()
        .prepare_graph_with_material_evaluator(
            &gpu.queue,
            &BorrowedPackedTraceScene::from(&scene),
            &rays,
            combined.id,
            combined.size_bytes,
            None,
            None,
            Some(TraceGiFeedbackConfig { phase: 0 }),
        );
    assert!(matches!(
        result,
        Err(TraceGpuError::InvalidMaterialEvaluator)
    ));

    let recorder = feedback_prepare(&mut gpu, &scene, &rays, combined, Some(0));
    let words = feedback_run(&gpu, &recorder);
    assert_eq!(&words[..rays.len() * 44], expected_hits.as_slice());
    for (sample, ray) in words[rays.len() * 44..].chunks_exact(12).zip(&rays) {
        assert_feedback_sample(sample, ray, 0, Boundary::Opaque);
        assert_eq!(sample[6], 0, "known point scalar remains exactly zero");
        assert_eq!(sample[7], 0);
        assert!(sample[8..12]
            .iter()
            .all(|&word| f32::from_bits(word) == 0.0));
    }
    drop(recorder);

    // Disabling feedback on a larger allocation binds only live hit bytes and
    // does not overwrite the GPU-produced tail from the previous dispatch.
    let recorder = feedback_prepare(&mut gpu, &scene, &rays, combined, None);
    assert_eq!(feedback_run(&gpu, &recorder), expected_hits);
    assert_eq!(feedback_read(&gpu, combined), words);
}

#[test]
fn hardware_gi_feedback_samples_130_skipped_holes_across_131_rays() {
    let Some(mut gpu) = CoveredGpuFixture::new(true) else {
        return;
    };
    let mut planes = (1..=130)
        .map(|t| (t as f32, Boundary::Hole))
        .collect::<Vec<_>>();
    planes.push((131.0, Boundary::Opaque));
    let scene = feedback_scene(&planes, true);
    let all_holes = feedback_scene(
        &planes
            .iter()
            .map(|&(t, _)| (t, Boundary::Hole))
            .collect::<Vec<_>>(),
        true,
    );
    // Identical inputs at different ray indices also require the ray-index
    // contribution to candidate rotation, independently of UV interpolation.
    let rays = vec![feedback_rays(1, false)[0]; 131];
    let output = feedback_output(&mut gpu, rays.len(), true);
    let expected = gpu.trace(&scene, &rays);
    let recorder = feedback_prepare(&mut gpu, &scene, &rays, output, Some(7));
    assert_eq!(recorder.workgroups, 3);
    let words = feedback_run(&gpu, &recorder);
    assert_eq!(&words[..rays.len() * 44], expected.as_slice());
    let mut hole_samples = 0;
    let mut selected_planes = [false; 131];
    for ((hit, sample), ray) in words[..rays.len() * 44]
        .chunks_exact(44)
        .zip(words[rays.len() * 44..].chunks_exact(12))
        .zip(&rays)
    {
        assert_eq!(hit[0], 1);
        assert_eq!(hit[1], COVERED_PRIMITIVE_BASE + 130);
        assert_eq!(hit[2], 131.0f32.to_bits());
        let plane = feedback_sample_plane(sample, ray, planes.len());
        assert_feedback_sample(sample, ray, plane, planes[plane].1);
        hole_samples += usize::from(plane < 130);
        selected_planes[plane] = true;
    }
    assert!(
        hole_samples > 0,
        "skipped holes must publish demand before final-hit commitment"
    );
    assert!(
        selected_planes.iter().filter(|&&selected| selected).count() > 1,
        "identical input rays at different indices must not all select one triangle"
    );
    drop(recorder);

    let recorder = feedback_prepare(&mut gpu, &all_holes, &rays, output, Some(7));
    let words = feedback_run(&gpu, &recorder);
    for ((hit, sample), ray) in words[..rays.len() * 44]
        .chunks_exact(44)
        .zip(words[rays.len() * 44..].chunks_exact(12))
        .zip(&rays)
    {
        assert_eq!(hit[0], 0, "all proven holes leave final visibility a miss");
        assert_eq!(hit[1], u32::MAX);
        assert_eq!(hit[5], u32::MAX);
        assert_eq!(&hit[18..44], &[0; 26]);
        let plane = feedback_sample_plane(sample, ray, planes.len());
        assert_feedback_sample(sample, ray, plane, Boundary::Hole);
    }
}

#[test]
fn hardware_gi_feedback_same_ray_rotates_through_every_hole_in_bounded_phases() {
    let Some(mut gpu) = CoveredGpuFixture::new_with_portable(false, true) else {
        return;
    };
    // Eight holes keep the number of physical dispatch/readback rounds bounded.
    // Geometry, material, input ray, ray index and selection_u01 never change.
    let mut planes = (1..=8)
        .map(|t| (t as f32, Boundary::Hole))
        .collect::<Vec<_>>();
    planes.push((9.0, Boundary::Opaque));
    let scene = feedback_scene(&planes, false);
    let rays = feedback_rays(1, false);
    let expected = gpu.trace(&scene, &rays);
    let output = feedback_output(&mut gpu, 1, true);
    let mut visited = [false; 8];
    let mut first = None;
    for phase_high in 0..256u64 {
        // Keep the low word fixed so truncating the u64 phase fails this test.
        let phase = (phase_high << 32) | 0x3141_5926;
        let recorder = feedback_prepare(&mut gpu, &scene, &rays, output, Some(phase));
        let words = feedback_run(&gpu, &recorder);
        assert_eq!(&words[..44], expected.as_slice());
        let sample = &words[44..];
        let plane = feedback_sample_plane(sample, &rays[0], planes.len());
        assert_feedback_sample(sample, &rays[0], plane, planes[plane].1);
        if plane < visited.len() {
            visited[plane] = true;
        }
        if first.is_none() {
            first = Some(words);
        }
        if visited.iter().all(|&seen| seen) {
            break;
        }
    }
    assert!(
        visited.iter().all(|&seen| seen),
        "each of the eight holes needs eventual demand: {visited:?}"
    );
    let recorder = feedback_prepare(&mut gpu, &scene, &rays, output, Some(0x3141_5926));
    assert_eq!(
        feedback_run(&gpu, &recorder),
        first.unwrap(),
        "identical phase and ray replay deterministically"
    );
}

#[test]
fn hardware_gi_feedback_unknown_and_invalid_proofs_clear_reused_sample_slots() {
    let Some(mut gpu) = CoveredGpuFixture::new(false) else {
        return;
    };
    let scene = feedback_scene(&[(1.0, Boundary::Hole), (2.0, Boundary::Opaque)], false);
    let valid = feedback_scene(&[(1.0, Boundary::Opaque)], false);
    let invalid_generation = feedback_scene(&[(1.0, Boundary::Invalid)], false);
    let mut invalid_revision = valid.clone();
    invalid_revision.hit_attributes.as_mut().unwrap()[0].material_revision += 1;
    let mut invalid_epoch = valid.clone();
    invalid_epoch.hit_attributes.as_mut().unwrap()[0].material_epoch_low += 1;
    let mut invalid_execution = valid.clone();
    invalid_execution.hit_attributes.as_mut().unwrap()[0].execution_package_index += 1;
    let known = feedback_rays(131, false);
    let unknown = covered_rays(131);
    let output = feedback_output(&mut gpu, known.len(), true);

    for invalid in [
        &invalid_generation,
        &invalid_revision,
        &invalid_epoch,
        &invalid_execution,
    ] {
        // Restore real valid samples first: validity=0 must be a fresh write,
        // never the incidental zero initialization of a newly allocated buffer.
        let recorder = feedback_prepare(&mut gpu, &valid, &known, output, Some(19));
        let words = feedback_run(&gpu, &recorder);
        assert!(words[known.len() * 44..]
            .chunks_exact(12)
            .all(|row| row[0] == 1));
        drop(recorder);

        let expected_hits = gpu.trace(invalid, &known);
        let recorder = feedback_prepare(&mut gpu, invalid, &known, output, Some(19));
        let words = feedback_run(&gpu, &recorder);
        assert_eq!(&words[..known.len() * 44], expected_hits.as_slice());
        for hit in words[..known.len() * 44].chunks_exact(44) {
            assert_eq!(hit[0], 2, "an invalid proof stays an occluding uncertainty");
            assert_eq!(hit[1], COVERED_PRIMITIVE_BASE);
        }
        assert!(words[known.len() * 44..].iter().all(|&word| word == 0));
    }

    let recorder = feedback_prepare(&mut gpu, &scene, &known, output, Some(19));
    assert!(feedback_run(&gpu, &recorder)[known.len() * 44..]
        .chunks_exact(12)
        .all(|row| row[0] == 1));
    drop(recorder);
    let expected_hits = gpu.trace(&scene, &unknown);
    let recorder = feedback_prepare(&mut gpu, &scene, &unknown, output, Some(19));
    let words = feedback_run(&gpu, &recorder);
    assert_eq!(&words[..unknown.len() * 44], expected_hits.as_slice());
    for hit in words[..unknown.len() * 44].chunks_exact(44) {
        assert_eq!(
            hit[0], 1,
            "untextured coverage remains provable without a footprint"
        );
        assert_eq!(hit[1], COVERED_PRIMITIVE_BASE + 1);
        assert_eq!(hit[41], 0, "unknown is not a known LOD0 point");
    }
    assert!(words[unknown.len() * 44..].iter().all(|&word| word == 0));
}

#[test]
fn hardware_gi_feedback_geometric_misses_clear_tail_and_shrinking_live_offsets() {
    let Some(mut gpu) = CoveredGpuFixture::new(false) else {
        return;
    };
    let scene = feedback_scene(&[(1.0, Boundary::Opaque)], false);
    let known = feedback_rays(131, false);
    let mut misses = feedback_rays(131, false);
    for ray in &mut misses {
        ray.t_max = 0.5; // the same valid ray differential, before all geometry
    }
    let output = feedback_output(&mut gpu, known.len(), true);
    for count in [131, 1, 65, 130, 131] {
        let recorder = feedback_prepare(&mut gpu, &scene, &known, output, Some(3));
        let before = feedback_run(&gpu, &recorder);
        assert!(before[known.len() * 44..]
            .chunks_exact(12)
            .all(|row| row[0] == 1));
        drop(recorder);

        let rays = &misses[..count];
        let expected_hits = gpu.trace(&scene, rays);
        let recorder = feedback_prepare(&mut gpu, &scene, rays, output, Some(u64::MAX));
        let words = feedback_run(&gpu, &recorder);
        assert_eq!(words.len(), count * 56);
        assert_eq!(&words[..count * 44], expected_hits.as_slice());
        for hit in words[..count * 44].chunks_exact(44) {
            assert_eq!(hit[0], 0);
            assert_eq!(hit[1], u32::MAX);
            assert_eq!(hit[5], u32::MAX);
            assert_eq!(&hit[18..44], &[0; 26]);
        }
        assert!(
            words[count * 44..].iter().all(|&word| word == 0),
            "every live slot is cleared at its current tail offset"
        );
    }
}

#[test]
fn hardware_gi_feedback_holes_before_invalid_blocker_preserve_final_hit() {
    let Some(mut gpu) = CoveredGpuFixture::new(false) else {
        return;
    };
    let planes = [
        (0.5, Boundary::Hole),
        (1.0, Boundary::Invalid),
        (2.0, Boundary::Opaque),
    ];
    let scene = feedback_scene(&planes, false);
    let rays = feedback_rays(131, false);
    let expected = gpu.trace(&scene, &rays);
    let output = feedback_output(&mut gpu, rays.len(), true);
    for phase in [0, 1, 1u64 << 32, u64::MAX] {
        let recorder = feedback_prepare(&mut gpu, &scene, &rays, output, Some(phase));
        let words = feedback_run(&gpu, &recorder);
        assert_eq!(&words[..rays.len() * 44], expected.as_slice());
        for ((hit, sample), ray) in words[..rays.len() * 44]
            .chunks_exact(44)
            .zip(words[rays.len() * 44..].chunks_exact(12))
            .zip(&rays)
        {
            assert_eq!(hit[0], 2);
            assert_eq!(hit[1], COVERED_PRIMITIVE_BASE + 1);
            assert_eq!(hit[2], 1.0f32.to_bits());
            // The hole was encountered and proved before the blocker. The
            // invalid boundary and the pruned opaque plane cannot be sampled.
            assert_feedback_sample(sample, ray, 0, Boundary::Hole);
        }
    }
}

#[test]
fn hardware_gi_feedback_considers_only_encountered_covered_bvh_candidates() {
    let Some(mut gpu) = CoveredGpuFixture::new(false) else {
        return;
    };
    let rays = feedback_rays(131, false);
    let output = feedback_output(&mut gpu, rays.len(), true);
    // In this leaf the opaque is visited first. Its bound prunes every far
    // hole even though an extra feedback-only walk could intersect them.
    let front = feedback_scene(
        &[
            (1.0, Boundary::Opaque),
            (2.0, Boundary::Hole),
            (3.0, Boundary::Hole),
        ],
        false,
    );
    // Reverse the leaf order: both far holes are now genuinely encountered
    // before the closer opaque commits. They must remain sample candidates.
    let far_first = feedback_scene(
        &[
            (2.0, Boundary::Hole),
            (3.0, Boundary::Hole),
            (1.0, Boundary::Opaque),
        ],
        false,
    );
    let mut observed_far_hole = false;
    for (scene, opaque) in [(&front, 0), (&far_first, 2)] {
        let expected = gpu.trace(scene, &rays);
        for phase in [0, 1, 17, 1u64 << 32] {
            let recorder = feedback_prepare(&mut gpu, scene, &rays, output, Some(phase));
            let words = feedback_run(&gpu, &recorder);
            assert_eq!(&words[..rays.len() * 44], expected.as_slice());
            for ((hit, sample), ray) in words[..rays.len() * 44]
                .chunks_exact(44)
                .zip(words[rays.len() * 44..].chunks_exact(12))
                .zip(&rays)
            {
                assert_eq!(hit[1], COVERED_PRIMITIVE_BASE + opaque as u32);
                let plane = feedback_sample_plane(sample, ray, 3);
                if opaque == 0 {
                    assert_eq!(plane, 0, "unvisited far geometry is not feedback");
                }
                observed_far_hole |= opaque == 2 && plane < 2;
                assert_feedback_sample(
                    sample,
                    ray,
                    plane,
                    if plane == opaque {
                        Boundary::Opaque
                    } else {
                        Boundary::Hole
                    },
                );
            }
        }
    }
    assert!(
        observed_far_hole,
        "encountered holes survive a later closer-hit commitment"
    );
}

#[test]
fn hardware_gi_feedback_reverse_native_graphs_retain_distinct_phase_snapshots() {
    let Some(mut gpu) = CoveredGpuFixture::new(false) else {
        return;
    };
    let mut planes = (1..=8)
        .map(|t| (t as f32, Boundary::Hole))
        .collect::<Vec<_>>();
    planes.push((9.0, Boundary::Opaque));
    let scene = feedback_scene(&planes, true);
    let rays = feedback_rays(131, false);
    let expected_hits = gpu.trace(&scene, &rays);
    let phases = [0, 1, 0x0000_0001_3141_5926];
    let scratch = feedback_output(&mut gpu, rays.len(), true);
    let mut expected = Vec::new();
    for phase in phases {
        let recorder = feedback_prepare(&mut gpu, &scene, &rays, scratch, Some(phase));
        let words = feedback_run(&gpu, &recorder);
        assert_eq!(&words[..rays.len() * 44], expected_hits.as_slice());
        for (sample, ray) in words[rays.len() * 44..].chunks_exact(12).zip(&rays) {
            let plane = feedback_sample_plane(sample, ray, planes.len());
            assert_feedback_sample(sample, ray, plane, planes[plane].1);
        }
        expected.push(words);
    }
    for (a, b) in [(0, 1), (1, 2), (0, 2)] {
        assert_ne!(
            &expected[a][rays.len() * 44..],
            &expected[b][rays.len() * 44..]
        );
    }

    let target = crate::RenderTarget::new(gpu.device.as_ref(), rhi::Extent3d::new_2d(8, 8));
    let mut graphs = Vec::new();
    let mut outputs = Vec::new();
    let mut counts = Vec::new();
    let mut ray_uploads = Vec::new();
    let mut geometry = Vec::new();
    for phase in phases {
        // External outputs have independent owners. Graph pins must isolate
        // the producer-owned phase uniform and uploads until queue completion.
        let output = feedback_output(&mut gpu, rays.len(), true);
        let recorder = feedback_prepare(&mut gpu, &scene, &rays, output, Some(phase));
        counts.push(recorder.covered_counts.unwrap().id);
        ray_uploads.push(recorder.rays.id);
        geometry.push(
            recorder
                .covered_scene_textures
                .unwrap()
                .map(|texture| texture.texture),
        );
        outputs.push(output);
        graphs.push(crate::frame::target_graph_with_trace(
            &target,
            &crate::RenderQueues::new(),
            &crate::DrawFunctions::new(),
            None,
            Some(recorder),
        ));
    }
    for (a, b) in [(0, 1), (1, 2), (0, 2)] {
        assert_ne!(
            counts[a], counts[b],
            "retained graphs own distinct phase/count uniforms"
        );
        assert_ne!(ray_uploads[a], ray_uploads[b]);
        assert_eq!(
            geometry[a], geometry[b],
            "the immutable scene can still be shared"
        );
    }
    assert_eq!(
        gpu.trace
            .as_ref()
            .unwrap()
            .buffer_capacity_stats()
            .upload_snapshots,
        3
    );
    // No recorder remains outside its graph. Prepare every graph before any
    // execution, then submit in reverse order, as Native multi-view can do.
    let prepared = graphs
        .into_iter()
        .map(|graph| graph.prepare().unwrap())
        .collect::<Vec<_>>();
    for (index, graph) in prepared.into_iter().enumerate().rev() {
        let recorded = graph.record(gpu.device.as_ref());
        let (commands, _, allocations) = recorded.into_parts();
        gpu.queue.submit(&[commands]);
        allocations.mark_submitted();
        assert!(gpu.queue.wait_idle());
        assert_eq!(
            feedback_read(&gpu, outputs[index]),
            expected[index],
            "graph {index} retains its own phase"
        );
        allocations.release(gpu.device.as_ref());
    }
    for (output, expected) in outputs.into_iter().zip(expected) {
        assert_eq!(
            feedback_read(&gpu, output),
            expected,
            "later graph submissions cannot overwrite earlier feedback"
        );
    }
    target.destroy(gpu.device.as_ref());
}

#[test]
fn hardware_gi_feedback_cancelled_native_graph_releases_upload_slot_for_reuse() {
    let Some(mut gpu) = CoveredGpuFixture::new(false) else {
        return;
    };
    let scene = feedback_scene(
        &[
            (1.0, Boundary::Hole),
            (2.0, Boundary::Hole),
            (3.0, Boundary::Opaque),
        ],
        false,
    );
    let rays = feedback_rays(131, false);
    let output = feedback_output(&mut gpu, rays.len(), true);
    let recorder = feedback_prepare(&mut gpu, &scene, &rays, output, Some(7));
    let expected = feedback_run(&gpu, &recorder);
    drop(recorder);
    let recorder = feedback_prepare(&mut gpu, &scene, &rays, output, Some(37));
    let counts = recorder.covered_counts.unwrap();
    let ray_upload = recorder.rays;
    let before = gpu.trace.as_ref().unwrap().buffer_capacity_stats();
    let target = crate::RenderTarget::new(gpu.device.as_ref(), rhi::Extent3d::new_2d(8, 8));
    let cancelled = crate::frame::target_graph_with_trace(
        &target,
        &crate::RenderQueues::new(),
        &crate::DrawFunctions::new(),
        None,
        Some(recorder),
    );
    assert!(cancelled.external_owner_count() >= 2);
    drop(cancelled); // no commands were recorded or submitted for phase 37
    let recorder = feedback_prepare(&mut gpu, &scene, &rays, output, Some(7));
    assert_eq!(recorder.covered_counts.unwrap(), counts);
    assert_eq!(recorder.rays, ray_upload);
    let after = gpu.trace.as_ref().unwrap().buffer_capacity_stats();
    assert_eq!(after.upload_snapshots, before.upload_snapshots);
    assert_eq!(after.allocations, before.allocations);
    assert_eq!(after.scene_uploads, before.scene_uploads);
    assert_eq!(after.covered_scene_uploads, before.covered_scene_uploads);
    assert_eq!(feedback_run(&gpu, &recorder), expected);
    target.destroy(gpu.device.as_ref());
}
