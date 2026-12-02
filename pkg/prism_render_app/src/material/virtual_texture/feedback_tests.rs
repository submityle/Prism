use super::*;
use prism_render_driver_null::{NullDevice, NullInstance, NullQueue};
use prism_render_material::MaterialVtFormat;
use prism_render_runtime::RenderRuntime;
use std::sync::Mutex;

fn descriptor(texture: u32, width: u32, height: u32, page: u32) -> MaterialVtSourceDescriptor {
    MaterialVtSourceDescriptor::new(
        texture,
        width,
        height,
        1,
        page,
        (width.max(height).ilog2() + 1) as u8,
        MaterialVtFormat::Rgba8Unorm,
    )
    .unwrap()
}

fn bytes(records: &[[u32; 4]]) -> Vec<u8> {
    records
        .iter()
        .flat_map(|record| record.iter().flat_map(|word| word.to_le_bytes()))
        .collect()
}

#[test]
fn parser_sorts_identical_demand_independently_of_row_rotation() {
    let sources = BTreeMap::from([(7, descriptor(7, 20, 12, 4)), (9, descriptor(9, 12, 36, 4))]);
    let a = [[9, 1, 0, 2], [7, 0, 4, 2], [7, 2, 0, 0], [9, 1, 0, 2]];
    let b = [[7, 2, 0, 0], [9, 1, 0, 2], [7, 0, 4, 2], [7, 2, 0, 0]];
    let (a, rejected) = parse_feedback(&[bytes(&a)], a.len(), &sources).unwrap();
    let (b, _) = parse_feedback(&[bytes(&b)], b.len(), &sources).unwrap();
    assert_eq!(rejected, 0);
    assert_eq!(
        a, b,
        "quiet demand identity must not depend on traversal order"
    );
    assert_eq!(a.len(), 3);
    assert!(a.windows(2).all(|pair| pair[0] < pair[1]));
}

#[test]
fn parser_rejects_unknown_stale_extent_mips_and_coordinates() {
    let sources = BTreeMap::from([(7, descriptor(7, 20, 12, 4))]);
    let records = [
        [NO_VIRTUAL_TEXTURE, u32::MAX, u32::MAX, u32::MAX], // ordinary background
        [PORTABLE_TEXTURE_ATLAS, 0, 0, 0],
        [99, 0, 0, 0], // missing/replaced source
        [7, 5, 0, 0],  // past full floor mip chain
        [7, 0, 5, 0],  // x == pages_x
        [7, 0, 0, 3],  // y == pages_y
        [7, 1, 3, 0],  // correct mip-specific bound is ceil(10/4)=3
        [7, 0, 65536, 0],
        [7, 32, 0, 0], // checked before shift
        [7, 4, 0, 0],  // legitimate 1x1 tail
    ];
    let (pages, rejected) = parse_feedback(&[bytes(&records)], records.len(), &sources).unwrap();
    assert_eq!(rejected, 8);
    assert_eq!(
        pages,
        vec![TexturePageKey {
            texture: 7,
            mip: 4,
            layer: 0,
            x: 0,
            y: 0
        }]
    );
}

#[test]
fn parser_enforces_exact_payload_and_fixed_budget_before_decoding() {
    let sources = BTreeMap::new();
    assert!(parse_feedback(&[], 1, &sources).is_err());
    assert!(parse_feedback(&[vec![0; 15]], 1, &sources).is_err());
    assert!(parse_feedback(&[vec![0; 32]], 1, &sources).is_err());
    assert!(parse_feedback(&[vec![], vec![]], 1, &sources).is_err());
    assert!(parse_feedback(&[vec![]], 0, &sources).is_err());
    assert!(parse_feedback(&[vec![]], MAX_NATIVE_VT_FEEDBACK + 1, &sources).is_err());
    let background = vec![255; MAX_NATIVE_VT_FEEDBACK * RECORD_BYTES];
    assert_eq!(
        parse_feedback(&[background], MAX_NATIVE_VT_FEEDBACK, &sources).unwrap(),
        (vec![], 0)
    );
}

fn pixel_index(sample: u32, pixels: u32, samples: u32) -> u32 {
    sample * (pixels / samples) + (sample * (pixels % samples) + samples / 2) / samples
}

#[test]
fn samples_span_entire_target_without_product_overflow() {
    for (width, height) in [(8, 8), (16, 12), (32, 32), (16384, 16384), (u32::MAX, 1)] {
        let plan = plan_samples(&[[width, height]], 6, 7);
        assert_eq!(plan.len(), 1);
        let sample = plan[0];
        assert!(sample.slots as usize <= MAX_NATIVE_VT_FEEDBACK);
        assert_eq!(sample.slots, sample.samples * sample.lanes);
        let pixels = u64::from(width) * u64::from(height);
        let selected: Vec<_> = (0..sample.samples)
            .map(|i| pixel_index(i, pixels as u32, sample.samples))
            .collect();
        assert!(selected.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(u64::from(*selected.last().unwrap()) < pixels);
        assert!(u64::from(*selected.last().unwrap()) >= pixels / 2);
        if pixels * 6 <= MAX_NATIVE_VT_FEEDBACK as u64 {
            assert_eq!(
                u64::from(sample.samples),
                pixels,
                "small fixtures sample every pixel"
            );
        }
    }
}

#[test]
fn multiview_union_uses_disjoint_output_ranges_with_one_global_budget() {
    let extents = [[8, 8], [16, 12], [32, 32]];
    let plan = plan_samples(&extents, 6, 9);
    assert_eq!(plan.len(), 3);
    assert_eq!(plan[0].offset, 0);
    for pair in plan.windows(2) {
        assert_eq!(pair[0].offset + pair[0].slots, pair[1].offset);
    }
    assert!(plan.iter().map(|s| s.slots as usize).sum::<usize>() <= MAX_NATIVE_VT_FEEDBACK);
    assert!(plan.iter().all(|s| s.samples > 0 && s.lanes == 6));
    assert!(plan_samples(&[], 6, 0).is_empty());
    assert!(plan_samples(&[[1, 1]], 0, 0).is_empty());
}

#[test]
fn oversized_material_rows_and_view_counts_rotate_without_increasing_budget() {
    let rows = MAX_NATIVE_VT_FEEDBACK as u32 + 11;
    let mut seen = BTreeSet::new();
    for frame in 0..12 {
        let sample = plan_samples(&[[1, 1]], rows, frame)[0];
        assert_eq!(sample.slots as usize, MAX_NATIVE_VT_FEEDBACK);
        for lane in 0..sample.lanes {
            seen.insert((sample.row_phase % rows + lane) % rows);
        }
    }
    assert_eq!(seen.len(), rows as usize, "every row remains eligible");
    let views = vec![[1, 1]; MAX_NATIVE_VT_FEEDBACK + 1];
    let first = plan_samples(&views, 1, 0);
    let next = plan_samples(&views, 1, 1);
    assert_eq!(first.len(), MAX_NATIVE_VT_FEEDBACK);
    assert_eq!(next.len(), MAX_NATIVE_VT_FEEDBACK);
    assert_eq!(first[0].view, 0);
    assert_eq!(next.last().unwrap().view, MAX_NATIVE_VT_FEEDBACK);
}

#[test]
fn generated_shader_constants_follow_canonical_material_schema() {
    let source = feedback_shader();
    assert!(!source.contains('$'));
    for (name, expected) in [
        ("HEADER_WORDS", size_of::<GpuMaterialHeader>() / 4),
        (
            "HEADER_ACTIVE",
            offset_of!(GpuMaterialHeader, is_active) / 4,
        ),
        (
            "HEADER_OFFSET",
            offset_of!(GpuMaterialHeader, texture_offset) / 4,
        ),
        (
            "HEADER_COUNT",
            offset_of!(GpuMaterialHeader, texture_count) / 4,
        ),
        ("ROW_WORDS", size_of::<GpuMaterialTexture>() / 4),
        (
            "ROW_ID",
            offset_of!(GpuMaterialTexture, virtual_texture_id) / 4,
        ),
        (
            "ROW_WIDTH",
            offset_of!(GpuMaterialTexture, virtual_texture_width) / 4,
        ),
        (
            "ROW_HEIGHT",
            offset_of!(GpuMaterialTexture, virtual_texture_height) / 4,
        ),
        (
            "ROW_PAGE_SIZE",
            offset_of!(GpuMaterialTexture, virtual_texture_page_size) / 4,
        ),
    ] {
        assert!(
            source.contains(&format!("const {name}: u32 = {expected}u;")),
            "{name}"
        );
    }
    assert_eq!(size_of::<GpuMaterialHeader>() % 4, 0);
    assert_eq!(size_of::<GpuMaterialTexture>() % 4, 0);
    assert_eq!(source.matches("var<storage,").count(), 4);
    assert_eq!(
        shader_word_constant("OPTICAL_TEXTURE_COUNT_WORD"),
        DIRECTIONAL_PARAMETER_TEXTURE_COUNT_WORD
    );
    assert_eq!(
        shader_word_constant("HEADER_OPTICAL_OFFSET"),
        offset_of!(GpuMaterialHeader, optical_parameter_offset) / 4
    );
    assert_eq!(
        shader_word_constant("HEADER_OPTICAL_SIZE"),
        offset_of!(GpuMaterialHeader, optical_parameter_size) / 4
    );
    assert_eq!(source.matches("texture_2d<").count(), 2);
}

/// Read using the generated shader schema, rather than known numeric offsets.
fn shader_word_constant(name: &str) -> usize {
    feedback_shader()
        .lines()
        .find_map(|line| {
            line.strip_prefix(&format!("const {name}: u32 = "))?
                .strip_suffix("u;")?
                .parse()
                .ok()
        })
        .unwrap()
}

#[test]
fn raw_shader_row_addressing_tracks_nonzero_material_and_texture_offsets() {
    let mut headers = vec![GpuMaterialHeader::default(); 4];
    headers[2].is_active = 1;
    headers[2].texture_offset = 3;
    headers[2].texture_count = 2;
    let mut rows = vec![GpuMaterialTexture::default(); 6];
    rows[4].virtual_texture_id = 91;
    rows[4].virtual_texture_width = 20;
    rows[4].virtual_texture_height = 12;
    rows[4].virtual_texture_page_size = 4;
    let h: &[u32] = bytemuck::cast_slice(&headers);
    let r: &[u32] = bytemuck::cast_slice(&rows);
    let base = 2 * shader_word_constant("HEADER_WORDS");
    assert_eq!(h[base + shader_word_constant("HEADER_ACTIVE")], 1);
    let offset = h[base + shader_word_constant("HEADER_OFFSET")];
    let count = h[base + shader_word_constant("HEADER_COUNT")];
    // Phase 1, lane 0 selects the second real row of this material.
    let row = (offset + 1 % count) as usize * shader_word_constant("ROW_WORDS");
    assert_eq!(r[row + shader_word_constant("ROW_ID")], 91);
    assert_eq!(r[row + shader_word_constant("ROW_WIDTH")], 20);
    assert_eq!(r[row + shader_word_constant("ROW_HEIGHT")], 12);
    assert_eq!(r[row + shader_word_constant("ROW_PAGE_SIZE")], 4);
}

#[test]
fn footprint_mip_and_clamped_edge_requests_match_parser_floor_geometry() {
    let source = descriptor(7, 20, 12, 4);
    let sources = BTreeMap::from([(7, source)]);
    for (footprint, expected_mip) in [
        (0.0_f32, 0),
        (0.049, 0),
        (0.1, 1),
        (0.2, 2),
        (1.0, 4),
        (20.0, 4),
    ] {
        let mip = ((footprint * 20.0).max(1.0).log2().floor() as u32).min(4);
        assert_eq!(mip, expected_mip);
        let width = (20_u32 >> mip).max(1);
        let height = (12_u32 >> mip).max(1);
        for uv in [
            [-1.0_f32, -0.25],
            [0.0, 0.0],
            [0.5, 0.5],
            [1.0, 1.0],
            [2.0, 1.5],
        ] {
            let x = ((uv[0].clamp(0.0, 1.0) * width as f32 / 4.0).floor() as u32)
                .min(width.div_ceil(4) - 1);
            let y = ((uv[1].clamp(0.0, 1.0) * height as f32 / 4.0).floor() as u32)
                .min(height.div_ceil(4) - 1);
            let (pages, rejected) =
                parse_feedback(&[bytes(&[[7, mip, x, y]])], 1, &sources).unwrap();
            assert_eq!(rejected, 0);
            assert_eq!(pages.len(), 1);
        }
    }
}

fn batch_fixture() -> (
    Arc<NullDevice>,
    MaterialParameterBuffers,
    RenderTarget,
    Arc<Batch<NullDevice>>,
) {
    let runtime =
        RenderRuntime::headless(NullInstance::new(), rhi::Extent3d::new_2d(8, 8)).unwrap();
    let device = runtime.device_handle();
    let buffers =
        MaterialParameterBuffers::new_owned(device.clone(), 4, 8, 8, rhi::BufferUsages::NONE);
    let snapshot = buffers.snapshot().unwrap();
    let target = RenderTarget::new(&*device, rhi::Extent3d::new_2d(8, 8));
    let sampling = plan_samples(&[[8, 8]], 2, 1);
    let key = BatchKey::new(&snapshot, &[target], &sampling);
    let pipeline = Arc::new(Pipeline::new(device.clone(), 0));
    let batch = Arc::new(Batch::new(
        pipeline,
        snapshot,
        key,
        &[target],
        &sampling,
        sampling[0].slots as usize,
    ));
    (device, buffers, target, batch)
}

#[test]
fn cache_key_ignores_row_phase_but_tracks_allocations_and_sampling_shape() {
    let (device, buffers, target, batch) = batch_fixture();
    let snapshot = buffers.snapshot().unwrap();
    let a = plan_samples(&[[8, 8]], 2, 1);
    let b = plan_samples(&[[8, 8]], 2, 19);
    assert_eq!(
        BatchKey::new(&snapshot, &[target], &a),
        BatchKey::new(&snapshot, &[target], &b)
    );
    let c = plan_samples(&[[8, 8]], 3, 19);
    assert_ne!(
        BatchKey::new(&snapshot, &[target], &a),
        BatchKey::new(&snapshot, &[target], &c)
    );
    let other =
        MaterialParameterBuffers::new_owned(device.clone(), 4, 8, 8, rhi::BufferUsages::NONE);
    assert_ne!(
        BatchKey::new(&snapshot, &[target], &a),
        BatchKey::new(&other.snapshot().unwrap(), &[target], &a)
    );
    drop(batch);
    target.destroy(&*device);
}

#[test]
fn two_slot_cache_reuses_only_idle_owners_and_applies_backpressure() {
    let (device, buffers, target, batch) = batch_fixture();
    let key = batch.key.clone();
    let queue = DelayedCompletion::default();
    let mut cache = vec![batch];
    assert_eq!(batch_slot(&cache, &key), BatchSlot::Reuse(0));
    retain_through_completion(&queue, cache[0].clone());
    assert_eq!(batch_slot(&cache, &key), BatchSlot::Allocate);
    let sampling = plan_samples(&[[8, 8]], 2, 1);
    let snapshot = buffers.snapshot().unwrap();
    let second = Arc::new(Batch::new(
        cache[0].pipeline.clone(),
        snapshot,
        key.clone(),
        &[target],
        &sampling,
        sampling[0].slots as usize,
    ));
    cache.push(second);
    assert_eq!(batch_slot(&cache, &key), BatchSlot::Reuse(1));
    let pending_owner = cache[1].clone();
    assert_eq!(batch_slot(&cache, &key), BatchSlot::Busy);
    // A different material allocation cannot steal an in-flight slot either.
    let other =
        MaterialParameterBuffers::new_owned(device.clone(), 4, 8, 8, rhi::BufferUsages::NONE);
    let new_key = BatchKey::new(&other.snapshot().unwrap(), &[target], &sampling);
    assert_eq!(batch_slot(&cache, &new_key), BatchSlot::Busy);
    drop(pending_owner);
    assert_eq!(batch_slot(&cache, &new_key), BatchSlot::Replace(1));
    for callback in core::mem::take(&mut *queue.0.lock().unwrap()) {
        callback();
    }
    assert_eq!(batch_slot(&cache, &key), BatchSlot::Reuse(0));
    drop(cache);
    drop(buffers);
    drop(other);
    target.destroy(&*device);
    assert_eq!(device.live_resource_count(), 0);
}

#[derive(Default)]
struct DelayedCompletion(Mutex<Vec<Box<dyn FnOnce() + Send>>>);
impl FrameSync for DelayedCompletion {
    fn submit_tracked(&self, _: &[rhi::CommandBuffer]) -> rhi::CompletionToken {
        panic!("no implicit submission")
    }
    fn wait_for(&self, _: &(dyn core::any::Any + Send + Sync)) -> bool {
        panic!("feedback must never wait")
    }
    fn wait_idle(&self) -> bool {
        panic!("feedback must never wait_idle")
    }
    fn on_submitted_work_done(&self, callback: Box<dyn FnOnce() + Send + 'static>) {
        self.0.lock().unwrap().push(callback);
    }
}

#[test]
fn completion_and_graph_leases_pin_batch_and_metadata_after_cache_drop() {
    let (device, buffers, target, batch) = batch_fixture();
    let queue = DelayedCompletion::default();
    let sampling = plan_samples(&[[8, 8]], 2, 1);
    let graph = batch.graph(&[target], &sampling);
    let weak = Arc::downgrade(&batch);
    let original_count = device.live_resource_count();
    retain_through_completion(&queue, batch.clone());
    assert_eq!(
        Arc::strong_count(&batch),
        3,
        "local + graph + completion prevent idle reuse"
    );
    drop(buffers);
    drop(batch);
    assert!(weak.upgrade().is_some());
    assert_eq!(
        device.live_resource_count(),
        original_count,
        "canonical metadata must remain allocated"
    );
    drop(graph);
    assert!(
        weak.upgrade().is_some(),
        "queue callback pins resources after graph/cache drop"
    );
    for callback in core::mem::take(&mut *queue.0.lock().unwrap()) {
        callback();
    }
    assert!(weak.upgrade().is_none());
    target.destroy(&*device);
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn null_actual_async_unsupported_is_an_explicit_failure_never_a_completion() {
    let (device, buffers, target, batch) = batch_fixture();
    let queue = NullQueue::new();
    let result = queue.request_buffer_readback(
        &[rhi::BufferReadbackRange {
            buffer: batch.output.unwrap(),
            offset: 0,
            size: (batch.records * RECORD_BYTES) as u64,
        }],
        (MAX_NATIVE_VT_FEEDBACK * RECORD_BYTES) as u64,
    );
    let error = match result {
        Err(error) => error,
        Ok(_) => panic!("Null cannot deliver GPU feedback"),
    };
    assert_eq!(error, rhi::BufferReadbackError::Unsupported);
    let mut state = NativeVtFeedbackState::<NullDevice>::default();
    let mut status = NativeVtFeedbackStatus::default();
    retain_through_completion(&queue, batch.clone());
    readback_failure(&mut state, &mut status, device.clone(), 0, error);
    assert_eq!(status.supported, Some(false));
    assert_eq!(status.errors, 1);
    assert_eq!(status.completed, 0);
    assert_eq!(status.requests, 0);
    assert_eq!(status.pending, 0);
    assert!(status
        .last_error
        .as_deref()
        .unwrap()
        .contains("Unsupported"));
    assert!(state.unsupported.is_some());
    drop(batch);
    drop(buffers);
    target.destroy(&*device);
}
