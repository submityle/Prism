// Per-view GI trace lifetime: one slot, one hit output and one recorder per
// (camera, view revision), with explicit budget, reuse and retirement
// accounting. These are D1 tests: the null backend records the graph but
// executes nothing, so they pin admission, identity and lifetime rather than
// pixel values.
use super::*;
use prism_ecs::prelude::Entity;
use crate::lighting::LightingReceiverFootprints;
use prism_render_architecture::lighting::raygen::SurfaceRayGenDifferential;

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

/// Camera identity with a distinct generation per camera so keys never alias.
fn camera(index: u32) -> Entity {
    Entity::from_bits(0x0100_0000_0000_0000 | u64::from(index)).expect("camera bits are valid")
}

fn surfaces() -> Vec<LightingSurfaceInput> {
    vec![
        LightingSurfaceInput {
            position: [0.0, 0.0, 0.5],
            normal: [0.0, 0.0, 1.0],
            albedo: [0.5; 3],
            ambient: [0.1; 3],
        },
        LightingSurfaceInput {
            position: [0.25, 0.0, 0.5],
            normal: [0.0, 0.0, 1.0],
            albedo: [0.4; 3],
            ambient: [0.1; 3],
        },
    ]
}

/// Packed scene whose radiance publication matches the packed triangle order.
fn scene(ids: Vec<u64>, rays_per_surface: u32) -> crate::LightingTraceSceneInput {
    let triangles: Vec<_> = (0..4)
        .map(|index| {
            let z = -(index as f32);
            Triangle::new(
                [-1.0, -1.0, z - 5.0],
                [1.0, -1.0, z - 5.0],
                [0.0, 1.0, z + 1.0],
                17 + index as u32,
            )
        })
        .collect();
    let bvh = Bvh::build_with(
        &triangles,
        BvhBuildConfig {
            max_leaf_primitives: 1,
            ..BvhBuildConfig::default()
        },
    );
    let packed = GpuBvhBuffers::from_bvh(&bvh);
    let radiance: Arc<[_]> = packed
        .triangles
        .chunks_exact(TRIANGLE_WORDS)
        .map(|triangle| crate::LightingTriangleRadiance {
            primitive_id: triangle[9],
            rgb: [1.0; 3],
        })
        .collect::<Vec<_>>()
        .into();
    crate::LightingTraceSceneInput::new(
        Arc::new(packed),
        ids,
        // Unknown footprints are legal and skip the receiver-view machinery,
        // which keeps these tests independent of a camera target.
        LightingReceiverFootprints::Explicit(Arc::from(vec![
            None::<SurfaceRayGenDifferential>;
            2
        ])),
        rays_per_surface,
        0.001,
        20.0,
        radiance,
        1,
    )
}

fn request<'a>(
    key: GiViewKey,
    input: &'a crate::LightingTraceSceneInput,
    surfaces: &'a [LightingSurfaceInput],
) -> GiViewRequest<'a> {
    GiViewRequest {
        key,
        input: Some(input),
        surfaces,
        candidate_target: None,
        receiver_context: None,
    }
}

#[test]
fn two_views_record_separate_traces_with_separate_hit_outputs() {
    let (device, queue) = null_pair();
    let erased: Arc<dyn RenderDevice + Send + Sync> = device.clone();
    let mut state = LightingTraceState::default();
    let input = scene(vec![101, 102], 4);
    let surfaces = surfaces();
    let views = vec![
        request(GiViewKey::new(camera(1), 1), &input, &surfaces),
        request(GiViewKey::new(camera(2), 1), &input, &surfaces),
    ];
    let trace = state.prepare_views(GiFrameInput {
        views: &views,
        frame_index: 1,
        device_generation: 7,
        device: Arc::clone(&erased),
        queue: &queue,
        material_evaluator: None,
        budget: GiViewBudget::default(),
    });

    assert_eq!(trace.diagnostics.views_requested, 2);
    assert_eq!(trace.diagnostics.views_traced, 2, "each view traces its own rays");
    assert_eq!(trace.diagnostics.views_reused, 0);
    assert_eq!(trace.diagnostics.views_skipped_budget, 0);
    assert_eq!(trace.diagnostics.views_slot_reused, 0);
    assert_eq!(trace.diagnostics.traced_rays, 16, "2 views * 2 surfaces * 4 rays");
    assert_eq!(state.trace_view_slots(), 2);

    let first = trace.views[0].recorder.as_ref().expect("first view traced");
    let second = trace.views[1].recorder.as_ref().expect("second view traced");
    assert_ne!(
        first.hits.id, second.hits.id,
        "two views must not share one hit stream"
    );
    assert_ne!(first.rays.id, second.rays.id, "each view uploads its own rays");
    assert_eq!(
        state.output_snapshot_capacity().0,
        2,
        "one hit output per view"
    );
}

#[test]
fn a_repeated_key_reuses_the_frame_trace_instead_of_dispatching_twice() {
    let (device, queue) = null_pair();
    let erased: Arc<dyn RenderDevice + Send + Sync> = device.clone();
    let mut state = LightingTraceState::default();
    let input = scene(vec![101, 102], 4);
    let surfaces = surfaces();
    let key = GiViewKey::new(camera(3), 9);
    let views = vec![request(key, &input, &surfaces), request(key, &input, &surfaces)];
    let trace = state.prepare_views(GiFrameInput {
        views: &views,
        frame_index: 2,
        device_generation: 7,
        device: Arc::clone(&erased),
        queue: &queue,
        material_evaluator: None,
        budget: GiViewBudget::default(),
    });

    assert_eq!(trace.diagnostics.views_traced, 1);
    assert_eq!(trace.diagnostics.views_reused, 1);
    assert_eq!(trace.diagnostics.traced_rays, 8);
    assert!(trace.views[0].recorder.is_some());
    assert_eq!(
        trace.views[1].outcome,
        GiViewOutcome::Reused,
        "the second request reads the first trace"
    );
    assert!(trace.views[1].recorder.is_none());
    assert_eq!(state.trace_view_slots(), 1);
}

/// A window surface is rebuilt from the swapchain every frame while its camera
/// identity and the scene radiance revision stay put. The per-view slots must
/// follow that camera, not the frame: otherwise every present reallocates the
/// upload slot and the hit output.
#[test]
fn a_stable_camera_keeps_one_slot_across_frames_like_a_rebuilt_window_surface() {
    let (device, queue) = null_pair();
    let erased: Arc<dyn RenderDevice + Send + Sync> = device.clone();
    let mut state = LightingTraceState::default();
    let input = scene(vec![101, 102], 2);
    let surfaces = surfaces();
    let keys = [GiViewKey::new(camera(1), 5), GiViewKey::new(camera(2), 5)];
    let mut capacity = None;
    for frame_index in 1..=4 {
        let views: Vec<_> = keys
            .iter()
            .map(|key| request(*key, &input, &surfaces))
            .collect();
        let trace = state.prepare_views(GiFrameInput {
            views: &views,
            frame_index,
            device_generation: 7,
            device: Arc::clone(&erased),
            queue: &queue,
            material_evaluator: None,
            budget: GiViewBudget::default(),
        });
        assert_eq!(trace.diagnostics.views_traced, 2, "frame {frame_index}");
        assert_eq!(
            trace.diagnostics.retired_this_frame, 0,
            "frame {frame_index}: a rebuilt surface must not retire a live view"
        );
        assert_eq!(state.trace_view_slots(), 2, "frame {frame_index}");
        let live = state.output_snapshot_capacity().0;
        assert_eq!(
            capacity.get_or_insert(live),
            &live,
            "frame {frame_index}: the hit output pool must not grow per frame"
        );
    }
}

#[test]
fn the_view_budget_refuses_extra_views_visibly() {
    let (device, queue) = null_pair();
    let erased: Arc<dyn RenderDevice + Send + Sync> = device.clone();
    let mut state = LightingTraceState::default();
    let input = scene(vec![101, 102], 4);
    let surfaces = surfaces();
    let views = vec![
        request(GiViewKey::new(camera(1), 1), &input, &surfaces),
        request(GiViewKey::new(camera(2), 1), &input, &surfaces),
    ];
    let trace = state.prepare_views(GiFrameInput {
        views: &views,
        frame_index: 3,
        device_generation: 7,
        device: Arc::clone(&erased),
        queue: &queue,
        material_evaluator: None,
        budget: GiViewBudget {
            max_views: 1,
            ..GiViewBudget::default()
        },
    });

    assert_eq!(trace.diagnostics.views_requested, 2);
    assert_eq!(trace.diagnostics.views_traced, 1);
    assert_eq!(trace.diagnostics.views_skipped_budget, 1);
    assert_eq!(
        trace.views[1].outcome,
        GiViewOutcome::SkippedBudget(GiViewBudgetLimit::ViewCount)
    );
    assert_eq!(
        trace.diagnostics.first_degradation().map(|view| view.outcome),
        Some(GiViewOutcome::SkippedBudget(GiViewBudgetLimit::ViewCount)),
        "a refused view is never silent"
    );
    assert_eq!(trace.diagnostics.views_without_trace(), 1);
}

#[test]
fn the_ray_budget_refuses_a_view_that_would_exceed_the_frame_ceiling() {
    let (device, queue) = null_pair();
    let erased: Arc<dyn RenderDevice + Send + Sync> = device.clone();
    let mut state = LightingTraceState::default();
    let input = scene(vec![101, 102], 4);
    let surfaces = surfaces();
    let views = vec![
        request(GiViewKey::new(camera(1), 1), &input, &surfaces),
        request(GiViewKey::new(camera(2), 1), &input, &surfaces),
    ];
    let trace = state.prepare_views(GiFrameInput {
        views: &views,
        frame_index: 4,
        device_generation: 7,
        device: Arc::clone(&erased),
        queue: &queue,
        material_evaluator: None,
        budget: GiViewBudget {
            max_views: 4,
            // The first view spends exactly the whole frame budget.
            max_rays: 8,
        },
    });

    assert_eq!(trace.diagnostics.views_traced, 1);
    assert_eq!(trace.diagnostics.views_skipped_budget, 1);
    assert_eq!(trace.diagnostics.traced_rays, 8);
    assert_eq!(
        trace.views[1].outcome,
        GiViewOutcome::SkippedBudget(GiViewBudgetLimit::RayCount)
    );
}

#[test]
fn a_view_that_disappears_retires_its_slot_and_returns_its_output() {
    let (device, queue) = null_pair();
    let erased: Arc<dyn RenderDevice + Send + Sync> = device.clone();
    let mut state = LightingTraceState::default();
    let input = scene(vec![101, 102], 4);
    let surfaces = surfaces();
    let first = vec![
        request(GiViewKey::new(camera(1), 1), &input, &surfaces),
        request(GiViewKey::new(camera(2), 1), &input, &surfaces),
    ];
    let trace = state.prepare_views(GiFrameInput {
        views: &first,
        frame_index: 5,
        device_generation: 7,
        device: Arc::clone(&erased),
        queue: &queue,
        material_evaluator: None,
        budget: GiViewBudget::default(),
    });
    assert_eq!(trace.diagnostics.views_traced, 2);
    assert_eq!(state.trace_view_slots(), 2);

    // Frame 2 keeps only camera 1; its slot and hit output survive, the
    // retired view's output returns to the shared capacity pool because the
    // previous frame's recorders still pin it.
    let second = vec![request(GiViewKey::new(camera(1), 1), &input, &surfaces)];
    let trace = state.prepare_views(GiFrameInput {
        views: &second,
        frame_index: 6,
        device_generation: 7,
        device: Arc::clone(&erased),
        queue: &queue,
        material_evaluator: None,
        budget: GiViewBudget::default(),
    });

    assert_eq!(trace.diagnostics.retired_this_frame, 1);
    assert_eq!(trace.diagnostics.views_traced, 1);
    assert_eq!(trace.diagnostics.views_slot_reused, 1, "camera 1 kept its slot");
    assert_eq!(state.trace_view_slots(), 1);
    assert_eq!(
        state.output_snapshot_capacity().0,
        3,
        "both frame-1 outputs are still pinned by that frame's traces, so the \
         retired one is pooled and camera 1 allocates a fresh unpinned output"
    );
}

#[test]
fn a_device_generation_change_retires_every_view_slot() {
    let (device, queue) = null_pair();
    let erased: Arc<dyn RenderDevice + Send + Sync> = device.clone();
    let mut state = LightingTraceState::default();
    let input = scene(vec![101, 102], 4);
    let surfaces = surfaces();
    let views = vec![
        request(GiViewKey::new(camera(1), 1), &input, &surfaces),
        request(GiViewKey::new(camera(2), 1), &input, &surfaces),
    ];
    let trace = state.prepare_views(GiFrameInput {
        views: &views,
        frame_index: 7,
        device_generation: 7,
        device: Arc::clone(&erased),
        queue: &queue,
        material_evaluator: None,
        budget: GiViewBudget::default(),
    });
    let first_hits = trace.views[0].recorder.as_ref().expect("traced").hits.id;
    assert_eq!(state.trace_view_slots(), 2);

    let trace = state.prepare_views(GiFrameInput {
        views: &views,
        frame_index: 8,
        device_generation: 8,
        device: Arc::clone(&erased),
        queue: &queue,
        material_evaluator: None,
        budget: GiViewBudget::default(),
    });
    let second_hits = trace.views[0].recorder.as_ref().expect("traced").hits.id;

    assert_eq!(
        state.trace_view_slots(),
        2,
        "the new generation keeps one slot per view"
    );
    assert_eq!(trace.diagnostics.views_slot_reused, 0, "no slot survives recovery");
    assert_ne!(
        first_hits, second_hits,
        "recovery must not reuse the previous device's hit output"
    );
}

/// A view's own clip volume decides which published receivers it may shade.
#[test]
fn a_view_selects_only_the_receivers_its_clip_volume_can_reach() {
    let view = |translation: f32| LightingReceiverView {
        camera: camera(1),
        clip_from_world: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [translation, 0.0, 0.0, 1.0],
        ],
        extent: [64, 64],
        frame_index: 1,
        device_generation: 7,
    };
    let left = view(0.0);
    let right = view(-10.0);
    assert!(left.selects_receiver([0.0, 0.0, 0.5]));
    assert!(!left.selects_receiver([10.0, 0.0, 0.5]));
    assert!(right.selects_receiver([10.0, 0.0, 0.5]));
    assert!(!right.selects_receiver([0.0, 0.0, 0.5]));
    // Receivers just outside the frustum edge stay: they can still shade
    // frontier pixels through halfspace/blur.
    assert!(left.selects_receiver([1.1, 0.0, 0.5]));
    // A receiver behind the camera makes clip w non-positive and is rejected.
    let behind = LightingReceiverView {
        clip_from_world: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -1.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        ..left
    };
    assert!(!behind.selects_receiver([0.0, 0.0, 0.5]));
    // An unknown (non-finite) receiver is kept rather than silently dropped.
    assert!(left.selects_receiver([f32::NAN, 0.0, 0.5]));
}

/// Two views with different receiver sets must trace different work: separate
/// ray streams, separate hit streams and separate ray counts.
#[test]
fn two_views_with_different_receivers_trace_different_work() {
    let (device, queue) = null_pair();
    let erased: Arc<dyn RenderDevice + Send + Sync> = device.clone();
    let mut state = LightingTraceState::default();
    let first_input = scene(vec![101, 102], 4);
    let second_input = scene(vec![201, 202], 2);
    let first_surfaces = surfaces();
    let second_surfaces = surfaces();
    let views = vec![
        request(GiViewKey::new(camera(1), 1), &first_input, &first_surfaces),
        request(GiViewKey::new(camera(2), 1), &second_input, &second_surfaces),
    ];
    let trace = state.prepare_views(GiFrameInput {
        views: &views,
        frame_index: 1,
        device_generation: 7,
        device: Arc::clone(&erased),
        queue: &queue,
        material_evaluator: None,
        budget: GiViewBudget::default(),
    });

    assert_eq!(trace.diagnostics.views_traced, 2);
    assert_eq!(
        trace.diagnostics.traced_rays, 12,
        "2 surfaces * 4 rays + 2 surfaces * 2 rays"
    );
    assert_eq!(
        trace.views[0].outcome,
        GiViewOutcome::Traced {
            rays: 8,
            slot_reused: false
        }
    );
    assert_eq!(
        trace.views[1].outcome,
        GiViewOutcome::Traced {
            rays: 4,
            slot_reused: false
        }
    );
    let first = trace.views[0].recorder.as_ref().expect("first view traced");
    let second = trace.views[1].recorder.as_ref().expect("second view traced");
    assert_ne!(first.rays.id, second.rays.id, "views must not share ray input");
    assert_ne!(first.hits.id, second.hits.id, "views must not share hit output");
}

/// Executes one view's trace + candidate-build graph on a real device and
/// returns the candidate readback.
fn execute_view_candidates<D: RenderDevice>(
    device: &D,
    queue: &prism_render_driver_wgpu::WgpuQueue,
    recorder: &TraceGraphRecorder,
    target: &LightingGiCandidateTarget,
) -> Vec<u8> {
    let mut graph = RenderGraph::new(rhi::Extent3d::new_2d(1, 1));
    let nodes = graph.import_buffer(
        "view-nodes",
        BufferDesc::new(recorder.nodes.size_bytes, BufferUsages::STORAGE),
        ImportedBuffer {
            buffer: recorder.nodes.id,
            entry_state: BufferState::initial(),
        },
    );
    let triangles = graph.import_buffer(
        "view-triangles",
        BufferDesc::new(recorder.triangles.size_bytes, BufferUsages::STORAGE),
        ImportedBuffer {
            buffer: recorder.triangles.id,
            entry_state: BufferState::initial(),
        },
    );
    let attributes = graph.import_buffer(
        "view-attributes",
        BufferDesc::new(recorder.attributes.size_bytes, BufferUsages::STORAGE),
        ImportedBuffer {
            buffer: recorder.attributes.id,
            entry_state: BufferState::initial(),
        },
    );
    let ray_buffer = graph.import_buffer(
        "view-rays",
        BufferDesc::new(recorder.rays.size_bytes, BufferUsages::STORAGE),
        ImportedBuffer {
            buffer: recorder.rays.id,
            entry_state: BufferState::initial(),
        },
    );
    let mut hit_buffer = graph.import_buffer(
        "view-hits",
        BufferDesc::new(recorder.hits.size_bytes, BufferUsages::STORAGE),
        ImportedBuffer {
            buffer: recorder.hits.id,
            entry_state: BufferState::initial(),
        },
    );
    let mut candidate_buffer = graph.import_buffer(
        "view-candidates",
        BufferDesc::new(
            target.candidates_size_bytes,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        ),
        ImportedBuffer {
            buffer: target.candidates,
            entry_state: BufferState::initial(),
        },
    );
    let radiance_buffer = graph.import_buffer(
        "view-radiance",
        BufferDesc::new(target.radiance_size_bytes, BufferUsages::STORAGE),
        ImportedBuffer {
            buffer: target.radiance,
            entry_state: BufferState::initial(),
        },
    );
    let surface_buffer = graph.import_buffer(
        "view-surfaces",
        BufferDesc::new(target.surfaces_size_bytes, BufferUsages::STORAGE),
        ImportedBuffer {
            buffer: target.surfaces,
            entry_state: BufferState::initial(),
        },
    );
    let params_buffer = graph.import_buffer(
        "view-params",
        BufferDesc::new(target.params_size_bytes, BufferUsages::UNIFORM),
        ImportedBuffer {
            buffer: target.params,
            entry_state: BufferState::initial(),
        },
    );
    let trace_recorder = recorder.clone();
    let trace_pass = graph
        .try_add_pass_with_dependencies(
            "view-trace",
            PassKind::Compute,
            PassFlags::SIDE_EFFECT,
            Vec::new(),
            |builder| {
                builder.read_storage_buffer(nodes);
                builder.read_storage_buffer(triangles);
                builder.read_storage_buffer(attributes);
                builder.read_storage_buffer(ray_buffer);
                hit_buffer = builder.write_storage_buffer(hit_buffer);
                move |context| trace_recorder.record_graph(context)
            },
        )
        .expect("trace pass fits the view graph");
    let trace_hit_output = hit_buffer;
    graph
        .try_add_pass_with_dependencies(
            "view-candidate-build",
            PassKind::Compute,
            PassFlags::SIDE_EFFECT,
            vec![trace_pass],
            |builder| {
                builder.read_storage_buffer(ray_buffer);
                builder.read_storage_buffer(trace_hit_output);
                builder.read_storage_buffer(triangles);
                builder.read_storage_buffer(attributes);
                builder.read_storage_buffer(radiance_buffer);
                builder.read_storage_buffer(surface_buffer);
                builder.read_uniform(params_buffer);
                candidate_buffer = builder.write_storage_buffer(candidate_buffer);
                let candidate_recorder = recorder.clone();
                move |context| candidate_recorder.record_candidate_graph(context)
            },
        )
        .expect("candidate pass fits the view graph");
    let recorded = graph.execute(device, queue).unwrap();
    let bytes = queue
        .read_buffer(target.candidates, target.candidates_size_bytes)
        .expect("per-view candidate readback must complete");
    recorded.release(device);
    bytes
}

fn surface_words(surface: &LightingSurfaceInput, candidate_base: u32) -> Vec<u32> {
    let mut words = bytemuck::cast_slice::<f32, u32>(&[
        surface.position[0],
        surface.position[1],
        surface.position[2],
        0.0,
        surface.normal[0],
        surface.normal[1],
        surface.normal[2],
        0.0,
        surface.albedo[0],
        surface.albedo[1],
        surface.albedo[2],
        0.0,
        surface.ambient[0],
        surface.ambient[1],
        surface.ambient[2],
        0.0,
    ])
    .to_vec();
    words.extend([candidate_base, 0, 0, 0]);
    words
}

/// D2 sweep on a physical GPU: two camera views with receivers in two disjoint
/// regions trace on their own and build GI candidates from what each camera can
/// actually see. Reading the candidate radiance back per view proves the second
/// view is not a copy of the first, and the diagnostics account for both.
#[test]
fn hardware_two_camera_views_trace_their_own_receivers() {
    let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => pair,
        Err(HardwareDeviceError::NoAdapter) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1 but no physical adapter was found"
            );
            eprintln!("SKIPPED per-view GI parity: no adapter");
            return;
        }
        Err(HardwareDeviceError::NonHardware(evidence)) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1 requires physical GPU: {evidence}"
            );
            eprintln!("SKIPPED per-view GI parity: {evidence}");
            return;
        }
        Err(HardwareDeviceError::Device(error)) => {
            panic!("hardware GPU device creation failed: {error}")
        }
    };
    let device = Arc::new(device);
    let trace_device: Arc<dyn RenderDevice + Send + Sync> = device.clone();
    let queue = Arc::new(queue);
    // Two receiver clusters a hundred units apart, each fenced on both sides of
    // z = 0 so the cosine hemisphere lands on the cluster from either facing.
    // A receiver at x = 0 can only reach the first cluster, a receiver at
    // x = 100 only the second.
    let bvh = Bvh::build(&[
        Triangle::new([-50.0, -50.0, -1.0], [50.0, -50.0, -1.0], [0.0, 50.0, -1.0], 17),
        Triangle::new([-50.0, -50.0, 1.0], [50.0, -50.0, 1.0], [0.0, 50.0, 1.0], 18),
        Triangle::new([50.0, -50.0, -1.0], [150.0, -50.0, -1.0], [100.0, 50.0, -1.0], 29),
        Triangle::new([50.0, -50.0, 1.0], [150.0, -50.0, 1.0], [100.0, 50.0, 1.0], 30),
    ]);
    let packed = GpuBvhBuffers::from_bvh(&bvh);
    // Candidate construction needs per-triangle hit attribute payloads plus
    // the matching material snapshot proofs, in packed triangle order.
    let mut attributes = Vec::new();
    let mut proofs = Vec::new();
    for triangle in packed.triangles.chunks_exact(TRIANGLE_WORDS) {
        let a = vec3(triangle, 0);
        let b = vec3(triangle, 3);
        let c = vec3(triangle, 6);
        let normal = normalize(cross(sub(b, a), sub(c, a)));
        let identity = prism_render_architecture::ray_scene::RayHitIdentity::new(1, triangle[9], 7)
            .with_material_proof(5, 17, 23, [1, 2, 3, 4, 5]);
        let snapshot = identity.material_snapshot();
        proofs.push(crate::lighting::LightingMaterialProof {
            primitive_id: triangle[9],
            material_handle: prism_render_architecture::abi::GenerationalHandle {
                index: snapshot.material_index,
                generation: snapshot.material_generation,
            },
            material_revision: snapshot.material_revision,
            material_epoch: snapshot.material_epoch,
            execution_binding: snapshot.execution_binding,
        });
        attributes.push(RayHitAttributeRecord::new(
            identity,
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            [normal; 3],
        ));
    }
    proofs.sort_by_key(|proof| proof.primitive_id);
    let packed = packed
        .with_hit_attributes(attributes)
        .expect("test attributes match packed triangles");
    // Distinct outgoing radiance per triangle depending on where it sits.
    let radiance: Arc<[crate::LightingTriangleRadiance]> = packed
        .triangles
        .chunks_exact(TRIANGLE_WORDS)
        .map(|triangle| {
            let x = f32::from_bits(triangle[0]);
            crate::LightingTriangleRadiance {
                primitive_id: triangle[9],
                rgb: if x > 50.0 { [1.0, 2.0, 4.0] } else { [4.0, 2.0, 1.0] },
            }
        })
        .collect::<Vec<_>>()
        .into();
    let mut input = crate::LightingTraceSceneInput::new(
        Arc::new(packed),
        vec![101, 102],
        LightingReceiverFootprints::Explicit(Arc::from(vec![
            None::<SurfaceRayGenDifferential>;
            2
        ])),
        2,
        0.001,
        20.0,
        radiance,
        1,
    );
    input.material_proofs = Arc::from(proofs);
    let surfaces_a = [
        LightingSurfaceInput {
            position: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, -1.0],
            albedo: [0.5; 3],
            ambient: [0.1; 3],
        },
        LightingSurfaceInput {
            position: [0.25, 0.0, 0.0],
            normal: [0.0, 0.0, -1.0],
            albedo: [0.4; 3],
            ambient: [0.1; 3],
        },
    ];
    let surfaces_b = [
        LightingSurfaceInput {
            position: [100.0, 0.0, 0.0],
            normal: [0.0, 0.0, -1.0],
            albedo: [0.5; 3],
            ambient: [0.1; 3],
        },
        LightingSurfaceInput {
            position: [100.25, 0.0, 0.0],
            normal: [0.0, 0.0, -1.0],
            albedo: [0.4; 3],
            ambient: [0.1; 3],
        },
    ];
    let candidate_size = core::mem::size_of::<LightingGiCandidateInput>();
    let surface_bytes = (20 * 4 * 2) as u64;
    let candidates = device.create_buffer(&BufferDescriptor::new(
        4 * candidate_size as u64,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC,
    ));
    let radiance_gpu = device.create_buffer(&BufferDescriptor::new(
        64,
        BufferUsages::STORAGE | BufferUsages::COPY_DST,
    ));
    let surfaces_gpu = device.create_buffer(&BufferDescriptor::new(
        surface_bytes,
        BufferUsages::STORAGE | BufferUsages::COPY_DST,
    ));
    let params = device.create_buffer(&BufferDescriptor::new(
        32,
        BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    ));
    let radiance_words: Vec<f32> = input
        .outgoing_radiance
        .iter()
        .flat_map(|entry| [entry.rgb[0], entry.rgb[1], entry.rgb[2], 1.0])
        .collect();
    queue.write_buffer(radiance_gpu, 0, bytemuck::cast_slice(&radiance_words));
    let params_words: [u32; 8] = [2, 0, 0, 2, 0, 1, 0, 4];
    queue.write_buffer(params, 0, bytemuck::cast_slice(&params_words));
    let target = LightingGiCandidateTarget {
        candidates,
        candidates_size_bytes: 4 * candidate_size as u64,
        surface_count: 2,
        rays_per_surface: 2,
        surfaces: surfaces_gpu,
        surfaces_size_bytes: surface_bytes,
        params,
        params_size_bytes: 32,
        radiance: radiance_gpu,
        radiance_size_bytes: 64,
    };
    let mut state = LightingTraceState::default();
    let views = vec![
        GiViewRequest {
            key: GiViewKey::new(camera(1), 1),
            input: Some(&input),
            surfaces: &surfaces_a,
            candidate_target: Some(target),
            receiver_context: None,
        },
        GiViewRequest {
            key: GiViewKey::new(camera(2), 1),
            input: Some(&input),
            surfaces: &surfaces_b,
            candidate_target: Some(target),
            receiver_context: None,
        },
    ];
    let trace = state.prepare_views(GiFrameInput {
        views: &views,
        frame_index: 1,
        device_generation: 3,
        device: trace_device,
        queue: queue.as_ref(),
        material_evaluator: None,
        budget: GiViewBudget::default(),
    });
    let diagnostics = state.gi_diagnostics().clone();
    assert_eq!(diagnostics.views_requested, 2);
    assert_eq!(
        diagnostics.views_traced, 2,
        "first degradation: {:?}",
        diagnostics.first_degradation()
    );
    assert_eq!(diagnostics.views_reused, 0);
    assert_eq!(diagnostics.views_skipped_budget, 0);
    assert_eq!(diagnostics.traced_rays, 8);

    // Each view traces against its own receiver set, so the primitive ids it
    // hits must come from its own cluster and never from the other view's.
    let own: [&[u32]; 2] = [&[17, 18], &[29, 30]];
    let mut seen = [Vec::new(), Vec::new()];
    for (index, surfaces) in [&surfaces_a, &surfaces_b].iter().enumerate() {
        let mut words = surface_words(&surfaces[0], 0);
        words.extend(surface_words(&surfaces[1], 2));
        queue.write_buffer(surfaces_gpu, 0, bytemuck::cast_slice(&words));
        let recorder = trace.views[index]
            .recorder
            .as_ref()
            .expect("every view traced");
        execute_view_candidates(device.as_ref(), queue.as_ref(), recorder, &target);
        let hit_bytes = queue
            .read_buffer(recorder.hits.id, recorder.hits.size_bytes)
            .expect("hit readback");
        let hit_words: &[u32] = bytemuck::try_cast_slice(&hit_bytes).unwrap();
        let rays = surfaces.len() * 2;
        let stride = hit_words.len() / rays;
        for ray in 0..rays {
            let state = hit_words[ray * stride];
            let primitive = hit_words[ray * stride + 1];
            assert_eq!(state, 1, "view {index} ray {ray} must hit its receivers");
            assert!(
                own[index].contains(&primitive),
                "view {index} ray {ray} hit primitive {primitive}, outside its own receivers"
            );
            seen[index].push(primitive);
        }
    }
    for index in 0..2 {
        let other = &own[1 - index];
        assert!(
            !seen[index].iter().any(|primitive| other.contains(primitive)),
            "view {index} borrowed the other view's receivers: {:?}",
            seen[index]
        );
    }
    // Per-view frame cost, asked for by the design review: the same questions
    // the trace/candidate lane answers for one camera, paid once or twice.
    // Run with PRISM_GI_FRAME_COST=1 to print it; the parity assertions above
    // never depend on it.
    if std::env::var_os("PRISM_GI_FRAME_COST").is_some() {
        let mut single = Vec::new();
        let mut double = Vec::new();
        for _ in 0..5 {
            let start = std::time::Instant::now();
            execute_view_candidates(
                device.as_ref(),
                queue.as_ref(),
                trace.views[0].recorder.as_ref().expect("first view traced"),
                &target,
            );
            let _ = queue
                .read_buffer(trace.views[0].recorder.as_ref().unwrap().hits.id, 64)
                .expect("single-view completion");
            single.push(start.elapsed().as_secs_f64() * 1e3);

            let start = std::time::Instant::now();
            for index in 0..2 {
                let recorder = trace.views[index].recorder.as_ref().expect("view traced");
                execute_view_candidates(device.as_ref(), queue.as_ref(), recorder, &target);
                let _ = queue
                    .read_buffer(recorder.hits.id, 64)
                    .expect("two-view completion");
            }
            double.push(start.elapsed().as_secs_f64() * 1e3);
        }
        single.sort_by(f64::total_cmp);
        double.sort_by(f64::total_cmp);
        eprintln!(
            "per-view GI frame cost: 1 view {:.3} ms, 2 views {:.3} ms (median of 5, trace+candidate build per view)",
            single[2], double[2]
        );
    }
    for buffer in [candidates, radiance_gpu, surfaces_gpu, params] {
        device.destroy_buffer(buffer);
    }
}

/// The per-view lighting accounting invariant must admit a GI view with no host
/// trace, because host-authored candidates and non-traced candidate sources
/// dispatch the GI recipe with nothing recorded by the trace lane. Zero
/// candidates are not a reason to skip the recipe either: `frame.rs` gates
/// `prism-lighting-gi-dispatch` on `lighting.run_gi` alone, so the view still
/// writes its zeroed GI output.
#[test]
fn a_gi_recipe_without_a_host_trace_is_a_legal_view() {
    crate::frame::assert_lighting_accounting(0, 0, 1, 1, 0);
    crate::frame::assert_lighting_accounting(1, 0, 1, 1, 0);
    crate::frame::assert_lighting_accounting(2, 2, 2, 2, 0);
}

/// A host-authored queue view plus one traced camera is two GI views.
#[test]
fn manual_gi_plus_one_camera_is_legal() {
    crate::frame::assert_lighting_accounting(1, 1, 2, 1, 1);
}

/// A manual recipe does not license a second recipe for the same camera view.
#[test]
#[should_panic(expected = "one GI recipe per lit view")]
fn manual_gi_does_not_license_extra_camera_recipes() {
    crate::frame::assert_lighting_accounting(0, 0, 2, 1, 0);
}

/// A traced view without its GI recipe would mean a dispatch the graph never
/// records, so the invariant still rejects it.
#[test]
#[should_panic(expected = "a traced view must have an admitted GI recipe")]
fn a_traced_view_without_a_gi_recipe_is_rejected() {
    crate::frame::assert_lighting_accounting(1, 0, 0, 1, 0);
}
