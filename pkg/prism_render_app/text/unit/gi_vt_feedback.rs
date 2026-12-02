// Consumer coverage reuses the feedback parser, origin, cache and hardware
// fixtures. The hardware cases execute the production shader against the exact
// hit-tail sample layout; no CPU footprint sampler supplies expected requests.
use super::*;

#[test]
fn gi_input_checks_the_full_word_range_and_creator_limits() {
    assert_eq!(
        shader_word_constant("GI_HIT_WORDS"),
        NATIVE_GI_TRACE_HIT_WORDS
    );
    let (device, buffers, target, batch) = batch_fixture();
    let buffer = TraceGraphBuffer {
        id: batch.output.unwrap(),
        size_bytes: (3 * (44 + SAMPLE_WORDS) * 4) as u64,
    };
    let input = GiInputKey::new(2, buffer, 3 * 44, 3).unwrap();
    assert_eq!(input.mode, 2);
    assert_eq!(input.buffer, buffer);
    assert!(gi_fits_limits(&*device, buffer));
    assert!(GiInputKey::new(2, buffer, 3 * 44, 0).is_none());
    // These ranges fit the allocation but point into live hit records.
    for offset in [0, 12, 3 * 44 - 12] {
        assert!(GiInputKey::new(2, buffer, offset, 3).is_none());
    }
    assert!(GiInputKey::new(2, buffer, 3 * 44, 2).is_none());
    // Even spare allocation capacity cannot authorize a shifted sample tail.
    assert!(GiInputKey::new(
        2,
        TraceGraphBuffer {
            size_bytes: buffer.size_bytes + (SAMPLE_WORDS * 4) as u64,
            ..buffer
        },
        3 * 44 + SAMPLE_WORDS as u32,
        3
    )
    .is_none());
    assert!(GiInputKey::new(2, buffer, 3 * 44 + 1, 3).is_none());
    assert!(GiInputKey::new(2, buffer, u32::MAX, u32::MAX).is_none());
    assert!(GiInputKey::new(
        2,
        TraceGraphBuffer {
            size_bytes: buffer.size_bytes - 1,
            ..buffer
        },
        3 * 44,
        3
    )
    .is_none());
    let oversized = TraceGraphBuffer {
        size_bytes: device.capabilities().limits.max_storage_buffer_binding_size + 4,
        ..buffer
    };
    assert!(!gi_fits_limits(&*device, oversized));
    drop(batch);
    drop(buffers);
    target.destroy(&*device);
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn gi_cache_identity_tracks_mode_allocation_full_size_and_sample_range() {
    let (device, buffers, target, batch) = batch_fixture();
    let mut key = batch.key.clone();
    key.gi = GiInputKey::new(
        0,
        TraceGraphBuffer {
            id: batch.output.unwrap(),
            size_bytes: 2 * (44 + 12) * 4,
        },
        2 * 44,
        2,
    );
    let input = key.gi.unwrap();
    for changed in [
        GiInputKey { mode: 1, ..input },
        GiInputKey { view: 1, ..input },
        GiInputKey {
            buffer: TraceGraphBuffer {
                id: buffers.snapshot().unwrap().headers(),
                ..input.buffer
            },
            ..input
        },
        GiInputKey {
            buffer: TraceGraphBuffer {
                size_bytes: input.buffer.size_bytes + 4,
                ..input.buffer
            },
            ..input
        },
        GiInputKey {
            offset_words: input.offset_words + 12,
            ..input
        },
        GiInputKey {
            samples: 1,
            ..input
        },
    ] {
        let mut other = key.clone();
        other.gi = Some(changed);
        assert_ne!(key, other);
    }
    drop(batch);
    drop(buffers);
    target.destroy(&*device);
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn gi_camera_and_masked_inputs_share_disjoint_ranges_and_rotate_without_starvation() {
    for tap_budget in [1, 16] {
        let lane_budget = MAX_NATIVE_VT_FEEDBACK / (RECORDS_PER_LANE * tap_budget as usize);
        // Include more logical inputs than can fit in one frame. The final
        // input is GI; earlier inputs represent camera and masked demands.
        let mut extents = vec![[32, 1]; lane_budget + 2];
        extents[0] = [64, 64];
        let gi_view = extents.len() - 1;
        extents[gi_view] = [129, 1];
        let mut seen = vec![false; extents.len()];
        for frame in 0..extents.len() as u64 * 2 {
            let plan = plan_samples_with_tap_budget(&extents, 3, frame, tap_budget);
            let mut end = 0;
            for sample in &plan {
                assert_eq!(sample.offset, end);
                end += sample.slots;
                seen[sample.view] = true;
            }
            assert!(end as usize <= MAX_NATIVE_VT_FEEDBACK);
        }
        assert!(seen.into_iter().all(|selected| selected));
    }
    assert_eq!(MAX_PENDING, 2);
    assert_eq!(MAX_NATIVE_VT_FEEDBACK, 4096);
}

#[test]
fn gi_evidence_counts_selected_ray_positions_only_after_submission() {
    let (device, buffers, target, batch) = batch_fixture();
    let input = GiInputKey::new(
        2,
        TraceGraphBuffer {
            id: batch.output.unwrap(),
            size_bytes: 129 * (44 + 12) * 4,
        },
        129 * 44,
        129,
    )
    .unwrap();
    let plan = plan_samples_with_tap_budget(&[[64, 64], [32, 1], [129, 1]], 6, 7, 16);
    let samples = selected_gi_samples(Some(input), &plan);
    assert!(samples > 0 && samples <= 129);
    let mut status = NativeVtFeedbackStatus::default();
    assert_eq!(status.gi_submissions, 0, "planning is not submission");
    record_gi_submission(&mut status, selected_gi_samples(None, &plan));
    let cameras_only: Vec<_> = plan
        .iter()
        .copied()
        .filter(|sample| sample.view != 2)
        .collect();
    record_gi_submission(&mut status, selected_gi_samples(Some(input), &cameras_only));
    assert_eq!(status.gi_submissions, 0);
    assert_eq!(status.gi_samples, 0);
    record_gi_submission(&mut status, samples);
    assert_eq!(status.gi_submissions, 1);
    assert_eq!(status.gi_samples, u64::from(samples));
    assert!(plan.iter().find(|sample| sample.view == 2).unwrap().slots > samples);
    drop(batch);
    drop(buffers);
    target.destroy(&*device);
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn gi_pages_join_camera_and_masked_demand_without_restamping_or_replacing_them() {
    let mut fixture = OriginFixture::new();
    let origin = fixture.origin();
    let mut working = FeedbackWorkingSet::default();
    working.set_origin(Some(origin.clone()));
    assert!(working.merge(&origin, 1, 1, [working_page(0)]));
    assert!(working.merge(&origin, 2, 2, [working_page(1)]));
    assert!(working.merge(&origin, 2, 2, [working_page(2)]));
    assert_eq!(
        working.demand(),
        vec![working_page(0), working_page(1), working_page(2)]
    );
    assert!(working.expire(34));
    assert_eq!(working.demand(), vec![working_page(1), working_page(2)]);
    fixture.replace_source();
    working.set_origin(Some(fixture.origin()));
    assert!(!working.merge(&origin, 34, 34, [working_page(2)]));
    assert!(working.demand().is_empty());
}

// Owns the raw test allocation independently of bind-group recipes, just as
// production uses the publication's recorder/output/frame owners.
struct RawGiFixtureBuffer {
    device: Arc<prism_render_driver_wgpu::WgpuDevice>,
    id: rhi::BufferId,
}
impl Drop for RawGiFixtureBuffer {
    fn drop(&mut self) {
        self.device.destroy_buffer(self.id);
    }
}

fn gi_sample(uv: [f32; 2], scalar: f32, gradients: [f32; 4]) -> [u32; 12] {
    [
        1,
        2,
        7,
        9,
        uv[0].to_bits(),
        uv[1].to_bits(),
        scalar.to_bits(),
        0,
        gradients[0].to_bits(),
        gradients[1].to_bits(),
        gradients[2].to_bits(),
        gradients[3].to_bits(),
    ]
}

fn run_raw_gi_shader(
    fixture: &ShaderFixture,
    samples: &[[u32; 12]],
    offset_override: Option<u32>,
    width_override: Option<u32>,
    mode: u32,
) -> Vec<[u32; 4]> {
    let snapshot = fixture.buffers.snapshot().unwrap();
    let mut headers = [GpuMaterialHeader::default(); 4];
    headers[2].is_active = 1;
    headers[2].generation = 7;
    headers[2].revision = 9;
    headers[2].texture_offset = 3;
    headers[2].texture_count = 1;
    let mut rows = [GpuMaterialTexture::default(); 8];
    // Nearest filtering makes the explicit page golden independent of a CPU
    // footprint implementation. It still executes the full production path.
    rows[3] = feedback_row(0, 0.0, 20.0);
    fixture
        .queue
        .write_buffer(snapshot.headers(), 0, bytemuck::cast_slice(&headers));
    fixture
        .queue
        .write_buffer(snapshot.textures(), 0, bytemuck::cast_slice(&rows));
    let hit_words = samples.len() as u32 * 44;
    let offset = if mode == 1 {
        hit_words.div_ceil(12) * 12
    } else {
        hit_words
    };
    let mut words = vec![0xffff_ffff; offset as usize];
    // Valid-looking raw records in the hit prefix make overlap tests prove the
    // boundary check, rather than pass because a poison valid bit was rejected.
    for prefix in words.chunks_exact_mut(SAMPLE_WORDS) {
        prefix.copy_from_slice(&samples[0]);
    }
    words.extend(samples.iter().flatten().copied());
    let raw = Arc::new(RawGiFixtureBuffer {
        device: fixture.device.clone(),
        id: fixture.device.create_buffer(&rhi::BufferDescriptor::new(
            (words.len() * 4) as u64,
            rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_DST,
        )),
    });
    fixture
        .queue
        .write_buffer(raw.id, 0, bytemuck::cast_slice(&words));
    let mut sampling = plan_samples(&[[samples.len() as u32, 1]], 1, 0);
    // All test samples fit the global budget and each owns exactly eight slots.
    assert_eq!(sampling[0].samples as usize, samples.len());
    sampling[0].sample_phase = 0;
    let records = sampling[0].slots as usize;
    let mut key = BatchKey::new(&snapshot, &[fixture.target], &sampling);
    key.gi = GiInputKey::new(
        0,
        TraceGraphBuffer {
            id: raw.id,
            size_bytes: (words.len() * 4) as u64,
        },
        offset,
        samples.len() as u32,
    );
    let batch = Arc::new(Batch::new_mixed(
        fixture.batch.pipeline.clone(),
        snapshot,
        key,
        &[fixture.target],
        &sampling,
        records,
        &[],
    ));
    batch.write_uniforms(&[fixture.target], &sampling, &fixture.queue);
    // Deliberately corrupt only uniforms for the shader's bounds/ABI cases.
    fixture.queue.write_buffer(
        batch.uniforms[0],
        0,
        bytemuck::cast_slice(&[
            width_override.unwrap_or(samples.len() as u32),
            1,
            samples.len() as u32,
            1,
            0,
            records as u32,
            0,
            0,
            1,
            mode,
            offset_override.unwrap_or(if mode == 1 { offset / 12 } else { offset }),
            0,
        ]),
    );
    let mut graph = RenderGraph::new(rhi::Extent3d::new_2d(1, 1));
    graph.retain_external_owner(raw.clone());
    graph.retain_external_owner(batch.clone());
    let import = |graph: &mut RenderGraph, name, buffer, size, usage| {
        graph.import_buffer(
            name,
            BufferDesc::new(size, usage),
            ImportedBuffer {
                buffer,
                entry_state: rhi::BufferState::initial(),
            },
        )
    };
    let header = import(
        &mut graph,
        "gi-test-headers",
        batch.snapshot.headers(),
        u64::from(batch.snapshot.header_capacity()) * size_of::<GpuMaterialHeader>() as u64,
        rhi::BufferUsages::STORAGE,
    );
    let rows = import(
        &mut graph,
        "gi-test-rows",
        batch.snapshot.textures(),
        u64::from(batch.snapshot.texture_capacity_rows()) * size_of::<GpuMaterialTexture>() as u64,
        rhi::BufferUsages::STORAGE,
    );
    let parameters = import(
        &mut graph,
        "gi-test-parameters",
        batch.snapshot.parameters(),
        u64::from(batch.snapshot.parameter_capacity_words()) * 4,
        rhi::BufferUsages::STORAGE,
    );
    let stream = import(
        &mut graph,
        "gi-test-hit-tail",
        raw.id,
        (words.len() * 4) as u64,
        rhi::BufferUsages::STORAGE,
    );
    let uniform = import(
        &mut graph,
        "gi-test-uniform",
        batch.uniforms[0],
        PARAM_BYTES,
        rhi::BufferUsages::UNIFORM | rhi::BufferUsages::COPY_DST,
    );
    let output = import(
        &mut graph,
        "gi-test-output",
        batch.output.unwrap(),
        (records * RECORD_BYTES) as u64,
        rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_SRC,
    );
    let pipeline = batch.pipeline.pipeline.unwrap();
    let group = batch.groups[0];
    graph.add_compute_pass(
        "gi-production-feedback-shader",
        PassFlags::SIDE_EFFECT,
        |builder| {
            for handle in [header, rows, parameters, stream] {
                builder.read_storage_buffer(handle);
            }
            builder.read_uniform(uniform);
            builder.write_storage_buffer(output);
            move |ctx| {
                ctx.set_compute_pipeline(pipeline)
                    .set_compute_bind_group(0, group, Vec::new())
                    .dispatch((records as u32).div_ceil(WORKGROUP), 1, 1);
            }
        },
    );
    let recorded = graph.execute(&*fixture.device, &fixture.queue).unwrap();
    let mut ticket = fixture
        .queue
        .request_buffer_readback(
            &[rhi::BufferReadbackRange {
                buffer: batch.output.unwrap(),
                offset: 0,
                size: (records * RECORD_BYTES) as u64,
            }],
            (MAX_NATIVE_VT_FEEDBACK * RECORD_BYTES) as u64,
        )
        .unwrap();
    assert!(fixture.queue.wait_idle());
    let ranges = ticket.try_complete().unwrap().unwrap();
    let result = ranges[0]
        .chunks_exact(RECORD_BYTES)
        .map(|record| {
            core::array::from_fn(|i| {
                u32::from_le_bytes(record[i * 4..i * 4 + 4].try_into().unwrap())
            })
        })
        .collect();
    recorded.release(&*fixture.device);
    result
}

#[test]
fn hardware_gi_reads_arbitrary_ray_count_after_all_live_hits_and_accepts_known_points() {
    let Some(fixture) = ShaderFixture::new() else {
        return;
    };
    let samples = [
        gi_sample([0.125, 0.125], 0.0, [0.0; 4]),
        gi_sample([0.625, 0.125], 0.0, [0.0; 4]),
        gi_sample([0.125, 0.625], 0.0, [0.0; 4]),
    ];
    let records = run_raw_gi_shader(&fixture, &samples, None, None, 2);
    for (lane, (x, y)) in [(1, 1), (5, 1), (1, 5)].into_iter().enumerate() {
        assert_eq!(
            &records[lane * RECORDS_PER_LANE..(lane + 1) * RECORDS_PER_LANE],
            &expected_lane(&[(0, 0, x, y)])
        );
    }
    // GI's zero-footprint admission must not change masked mode's rejection.
    let masked = vec![samples[0]; SAMPLES_PER_DRAW];
    let records = run_raw_gi_shader(&fixture, &masked, None, None, 1);
    assert!(records.iter().all(|record| record[0] == NO_VIRTUAL_TEXTURE));
}

#[test]
fn hardware_gi_requires_canonical_scalar_for_known_nonzero_gradients() {
    let Some(fixture) = ShaderFixture::new() else {
        return;
    };
    let gradients = [0.125, 0.0, 0.0, 0.0625];
    let samples = [
        gi_sample([0.125, 0.125], 0.125, gradients),
        gi_sample([0.625, 0.125], 0.125, gradients),
        gi_sample([0.125, 0.125], 0.0625, gradients),
    ];
    let records = run_raw_gi_shader(&fixture, &samples, None, None, 2);
    assert_eq!(
        &records[..RECORDS_PER_LANE],
        &expected_lane(&[(0, 2, 0, 0)])
    );
    assert_eq!(
        &records[RECORDS_PER_LANE..2 * RECORDS_PER_LANE],
        &expected_lane(&[(0, 2, 1, 0)])
    );
    assert_eq!(&records[2 * RECORDS_PER_LANE..], &EMPTY_LANE);
}

#[test]
fn hardware_gi_rejects_invalid_samples_without_erasing_valid_neighbors() {
    let Some(fixture) = ShaderFixture::new() else {
        return;
    };
    let valid = gi_sample([0.125, 0.125], 0.0, [0.0; 4]);
    let mut samples = vec![valid];
    for (word, value) in [
        (0, 0),
        (0, 2),
        (2, 8),
        (3, 10),
        (7, 1),
        (6, (-1.0_f32).to_bits()),
        (6, f32::NAN.to_bits()),
        (6, f32::INFINITY.to_bits()),
        (6, 0.125_f32.to_bits()),
        (8, 0.125_f32.to_bits()),
        (8, f32::NAN.to_bits()),
        (11, f32::INFINITY.to_bits()),
    ] {
        let mut invalid = valid;
        invalid[word] = value;
        samples.push(invalid);
    }
    samples.push(valid);
    let records = run_raw_gi_shader(&fixture, &samples, None, None, 2);
    assert_eq!(
        &records[..RECORDS_PER_LANE],
        &expected_lane(&[(0, 0, 1, 1)])
    );
    for lane in 1..samples.len() - 1 {
        assert_eq!(
            &records[lane * RECORDS_PER_LANE..(lane + 1) * RECORDS_PER_LANE],
            &EMPTY_LANE
        );
    }
    assert_eq!(
        &records[records.len() - RECORDS_PER_LANE..],
        &expected_lane(&[(0, 0, 1, 1)])
    );
}

#[test]
fn hardware_gi_full_range_bounds_fail_closed_before_reading_hit_words() {
    let Some(fixture) = ShaderFixture::new() else {
        return;
    };
    let samples = [gi_sample([0.125, 0.125], 0.0, [0.0; 4]); 3];
    for (offset, width) in [
        (Some(0), None),
        (Some(12), None),
        (Some(3 * 44 - 12), None),
        (Some(u32::MAX), None),
        (Some(3 * 44 + 1), None),
        (None, Some(2)),
        (None, Some(u32::MAX)),
    ] {
        let records = run_raw_gi_shader(&fixture, &samples, offset, width, 2);
        assert!(records.iter().all(|record| record[0] == NO_VIRTUAL_TEXTURE));
    }
}
