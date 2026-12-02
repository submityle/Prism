// Null tables prove reclamation; Metal proves commands execute after producer
// replacement without synthetic hit uploads. Graph completion owns retirement.
use super::*;

fn null_pair() -> (
    Arc<prism_render_driver_null::NullDevice>,
    prism_render_driver_null::NullQueue,
) {
    let instance = prism_render_driver_null::NullInstance::new();
    let adapter = instance
        .request_adapter(&rhi::RequestAdapterOptions::default())
        .unwrap();
    let (device, queue) = instance
        .create_device(&adapter, &rhi::DeviceDescriptor::default())
        .unwrap();
    (Arc::new(device), queue)
}

fn prepare(
    device: Arc<dyn RenderDevice + Send + Sync>,
    queue: &dyn RenderQueue,
) -> (LightingTraceGpu, TraceGraphRecorder, rhi::BufferId) {
    let (scene, rays) = fixture();
    let size = (rays.len() * HIT_WORDS * 4) as u64;
    let output = device.create_buffer(&BufferDescriptor::new(
        size,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC,
    ));
    let mut producer = LightingTraceGpu::new(device);
    let recorder = producer
        .prepare_graph(
            queue,
            &BorrowedPackedTraceScene::from(&scene),
            &rays,
            output,
            size,
            None,
        )
        .unwrap();
    (producer, recorder, output)
}

fn graph(recorder: &TraceGraphRecorder) -> RenderGraph {
    let mut graph = RenderGraph::new(rhi::Extent3d::new_2d(1, 1));
    recorder.retain_in_graph(&mut graph);
    let mut import = |name, buffer: TraceGraphBuffer| {
        graph.import_buffer(
            name,
            BufferDesc::new(buffer.size_bytes, BufferUsages::STORAGE),
            ImportedBuffer {
                buffer: buffer.id,
                entry_state: BufferState::initial(),
            },
        )
    };
    let scene = import("scene", recorder.nodes);
    let rays = import("rays", recorder.rays);
    let hits = import("hits", recorder.hits);
    let recorder = recorder.clone();
    graph.add_compute_pass("retained-trace", PassFlags::SIDE_EFFECT, move |builder| {
        builder.read_storage_buffer(scene);
        builder.read_storage_buffer(rays);
        builder.write_storage_buffer(hits);
        move |context| recorder.record_graph(context)
    });
    graph
}

#[test]
fn recorder_clones_keep_all_trace_objects_after_producer_drop() {
    let (device, queue) = null_pair();
    let (producer, recorder, output) = prepare(device.clone(), &queue);
    let second = recorder.clone();
    let live = device.live_resource_count();
    drop(producer);
    assert_eq!(
        device.live_resource_count(),
        live,
        "producer drop must not invalidate recorder IDs"
    );
    drop(recorder);
    assert_eq!(device.live_resource_count(), live);
    drop(second);
    assert_eq!(
        device.live_resource_count(),
        1,
        "only the external hit output remains"
    );
    device.destroy_buffer(output);
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn cancelled_graphs_release_retired_trace_without_queue_completion() {
    for prepared in [false, true] {
        let (device, queue) = null_pair();
        let (producer, recorder, output) = prepare(device.clone(), &queue);
        let graph = graph(&recorder);
        drop(producer);
        drop(recorder);
        assert!(device.live_resource_count() > 1);
        if prepared {
            drop(graph.prepare().unwrap());
        } else {
            drop(graph);
        }
        assert_eq!(
            device.live_resource_count(),
            1,
            "unsubmitted cancellation can retire immediately"
        );
        device.destroy_buffer(output);
    }
}

#[test]
fn recorded_allocations_pin_trace_after_callback_captures_are_gone() {
    let (device, queue) = null_pair();
    let (producer, recorder, output) = prepare(device.clone(), &queue);
    let graph = graph(&recorder);
    drop(producer);
    drop(recorder);
    let recorded = graph.prepare().unwrap().record(device.as_ref());
    let (commands, _, allocations) = recorded.into_parts();
    assert_eq!(allocations.external_owner_count(), 2);
    assert!(
        device.live_resource_count() > 1,
        "recording is not submission or completion"
    );
    drop(commands);
    allocations.release(device.as_ref());
    assert_eq!(device.live_resource_count(), 1);
    device.destroy_buffer(output);
}

#[test]
fn host_recovery_preserves_old_output_and_trace_while_recorder_is_live() {
    let (old_device, old_queue) = null_pair();
    let (new_device, new_queue) = null_pair();
    let bvh = Bvh::build(&[Triangle::new(
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [0.0, 1.0, -1.0],
        7,
    )]);
    let input = crate::LightingTraceSceneInput::new(
        Arc::new(GpuBvhBuffers::from_bvh(&bvh)),
        vec![42],
        crate::lighting::LightingReceiverFootprints::Explicit(Arc::from([None])),
        1,
        0.001,
        10.0,
        Arc::from([crate::LightingTriangleRadiance {
            primitive_id: 7,
            rgb: [1.0; 3],
        }]),
        1,
    );
    let mut state = LightingTraceState::default();
    let recorder = state
        .prepare(
            Some(&input),
            &[crate::LightingSurfaceInput::default()],
            0,
            1,
            old_device.clone(),
            &old_queue,
            None,
        )
        .unwrap();
    let live = old_device.live_resource_count();
    assert!(state
        .prepare(None, &[], 1, 2, new_device.clone(), &new_queue, None)
        .is_none());
    assert_eq!(
        old_device.live_resource_count(),
        live,
        "old commands retain creating-device resources"
    );
    drop(state);
    assert_eq!(new_device.live_resource_count(), 0);
    drop(recorder);
    assert_eq!(
        old_device.live_resource_count(),
        0,
        "last recorder releases both output and trace"
    );
}

#[test]
fn host_outputs_and_upload_slots_reuse_only_after_graph_cancellation() {
    let (device, queue) = null_pair();
    let bvh = Bvh::build(&[Triangle::new(
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [0.0, 1.0, -1.0],
        7,
    )]);
    let input = crate::LightingTraceSceneInput::new(
        Arc::new(GpuBvhBuffers::from_bvh(&bvh)),
        vec![42],
        crate::lighting::LightingReceiverFootprints::Explicit(Arc::from([None])),
        1,
        0.001,
        10.0,
        Arc::from([crate::LightingTriangleRadiance {
            primitive_id: 7,
            rgb: [1.0; 3],
        }]),
        1,
    );
    let mut state = LightingTraceState::default();
    let surfaces = [crate::LightingSurfaceInput::default()];
    let a = state
        .prepare(Some(&input), &surfaces, 0, 1, device.clone(), &queue, None)
        .unwrap();
    let a_hits = a.hits.id;
    let a_rays = a.rays.id;
    let graph_a = graph(&a).prepare().unwrap();
    drop(a);
    let b = state
        .prepare(Some(&input), &surfaces, 1, 1, device.clone(), &queue, None)
        .unwrap();
    assert_ne!(b.hits.id, a_hits, "prepared graph retains exact old output");
    assert_ne!(b.rays.id, a_rays);
    let b_hits = b.hits.id;
    let graph_b = graph(&b);
    drop(b);
    assert_eq!(
        state.output_snapshot_capacity(),
        (2, 2 * HOST_TRACE_OUTPUT_BYTES)
    );
    assert_eq!(
        state
            .gpu
            .as_ref()
            .unwrap()
            .buffer_capacity_stats()
            .upload_snapshots,
        2
    );
    drop(graph_a); // cancellation releases A even though B is still prepared
    let c = state
        .prepare(Some(&input), &surfaces, 2, 1, device.clone(), &queue, None)
        .unwrap();
    assert_eq!(
        c.hits.id, a_hits,
        "reuse released A rather than allocate a third output"
    );
    assert_eq!(c.rays.id, a_rays);
    assert_ne!(c.hits.id, b_hits);
    drop(c);
    drop(graph_b);
    let allocations = state
        .gpu
        .as_ref()
        .unwrap()
        .buffer_capacity_stats()
        .allocations;
    for frame in 3..35 {
        let recorder = state
            .prepare(
                Some(&input),
                &surfaces,
                frame,
                1,
                device.clone(),
                &queue,
                None,
            )
            .unwrap();
        assert_eq!(recorder.hits.id, a_hits);
        drop(recorder);
    }
    assert_eq!(
        state.output_snapshot_capacity(),
        (2, 2 * HOST_TRACE_OUTPUT_BYTES)
    );
    assert_eq!(
        state
            .gpu
            .as_ref()
            .unwrap()
            .buffer_capacity_stats()
            .allocations,
        allocations
    );
    drop(state);
    assert_eq!(
        device.live_resource_count(),
        0,
        "cancelled snapshots leave no native objects"
    );
}

// Exercise the actual Native appender rather than manually attaching the pin.
#[test]
fn native_appender_retains_trace_without_caller_side_pin() {
    let (device, queue) = null_pair();
    let target = crate::RenderTarget::new(device.as_ref(), rhi::Extent3d::new_2d(8, 8));
    let baseline = device.live_resource_count();
    let (producer, recorder, output) = prepare(device.clone(), &queue);
    let graph = crate::frame::target_graph_with_trace(
        &target,
        &crate::RenderQueues::new(),
        &crate::DrawFunctions::new(),
        None,
        Some(recorder),
    );
    assert_eq!(graph.external_owner_count(), 2);
    drop(producer);
    let recorded = graph.prepare().unwrap().record(device.as_ref());
    let (commands, _, allocations) = recorded.into_parts();
    drop(commands);
    allocations.release(device.as_ref());
    assert_eq!(device.live_resource_count(), baseline + 1);
    device.destroy_buffer(output);
    target.destroy(device.as_ref());
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn hardware_trace_records_and_executes_after_producer_replacement() {
    let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => pair,
        Err(HardwareDeviceError::NoAdapter | HardwareDeviceError::NonHardware(_)) => {
            assert!(
                !require_hardware_gpu(),
                "physical GPU required for trace lifetime acceptance"
            );
            return;
        }
        Err(error) => panic!("hardware device failed: {error:?}"),
    };
    let device = Arc::new(device);
    let (scene, rays) = fixture();
    let expected = trace_reference(&scene, &rays).unwrap();
    let (producer, recorder, output) = prepare(device.clone(), &queue);
    let size = recorder.hits.size_bytes;
    let graph = graph(&recorder);
    drop(producer);
    drop(recorder);
    let recorded = graph.prepare().unwrap().record(device.as_ref());
    let (commands, _, allocations) = recorded.into_parts();
    assert_eq!(allocations.external_owner_count(), 2);
    queue.submit(&[commands]);
    allocations.mark_submitted();
    assert!(queue.wait_idle());
    let bytes = queue.read_buffer(output, size).unwrap();
    let words = bytemuck::cast_slice::<u8, u32>(&bytes);
    for (index, hit) in expected.iter().enumerate() {
        let row = &words[index * HIT_WORDS..(index + 1) * HIT_WORDS];
        assert_eq!(row[0], u32::from(hit.hit));
        assert_eq!(row[1], hit.primitive);
        assert_eq!(row[5], hit.triangle_index);
        if hit.hit {
            assert!((f32::from_bits(row[2]) - hit.t).abs() < 1e-5);
            assert_eq!(row[8], hit.material_index);
        }
    }
    allocations.release(device.as_ref());
    device.destroy_buffer(output);
}

// Native IDs are device-local: equal integer handles cannot substitute for the
// exact device that owns a pinned material publication.
#[test]
fn material_frame_owner_must_match_ids_epoch_and_creating_device() {
    use crate::material::NativeExecutionTableBuffers;
    use crate::MaterialParameterBuffers;
    use prism_render_material::{MaterialExecutionTables, MaterialRegistry};
    let (device, queue) = null_pair();
    let (foreign, foreign_queue) = null_pair();
    let mut registry = MaterialRegistry::new(1);
    registry
        .install_execution_tables(&MaterialExecutionTables::builtin())
        .unwrap();
    let mut execution = NativeExecutionTableBuffers::new();
    execution
        .sync_registry(device.clone(), &queue, &registry)
        .unwrap();
    let mut material =
        MaterialParameterBuffers::new_owned(device.clone(), 1, 64, 1, BufferUsages::NONE);
    let dirty = registry.take_dirty();
    material.sync_registry(device.as_ref(), &queue, &registry, dirty);
    let owner = Arc::new(
        MaterialFrameSnapshotBundle::new(
            material.snapshot().unwrap(),
            execution.snapshot().unwrap(),
        )
        .unwrap(),
    );
    let lighting = crate::lighting::ExtractedLightingInputs::default();
    let budget = device.create_buffer(&BufferDescriptor::new(32, BufferUsages::UNIFORM));
    let input = NativeGiMaterialEvaluatorInput::from_material_bundle(&owner)
        .with_scene_lighting(&lighting)
        .with_lobe_sample_budget(budget);
    assert!(Arc::ptr_eq(input.frame_owner.as_ref().unwrap(), &owner));
    assert!(input.clone().validate(false).is_ok());
    let mut corrupt = input.clone();
    corrupt.material_headers.id = budget;
    assert_eq!(
        corrupt.validate(false),
        Err(TraceGpuError::InvalidMaterialEvaluator)
    );
    let mut corrupt = input.clone();
    corrupt.config.material_epoch_low ^= 1;
    assert_eq!(
        corrupt.validate(false),
        Err(TraceGpuError::InvalidMaterialEvaluator)
    );
    let (scene, rays) = fixture();
    let mut trace = LightingTraceGpu::new(foreign.clone());
    let size = (rays.len() * HIT_WORDS * 4) as u64;
    let output = foreign.create_buffer(&BufferDescriptor::new(size, BufferUsages::STORAGE));
    let result = trace.prepare_graph_with_material_evaluator(
        &foreign_queue,
        &BorrowedPackedTraceScene::from(&scene),
        &rays,
        output,
        size,
        None,
        Some(input),
        None,
    );
    assert!(matches!(
        result,
        Err(TraceGpuError::InvalidMaterialEvaluator)
    ));
    assert_eq!(
        trace.buffer_capacity_stats().allocations,
        0,
        "reject a foreign publication before uploads"
    );
    drop(trace);
    foreign.destroy_buffer(output);
    device.destroy_buffer(budget);
}
