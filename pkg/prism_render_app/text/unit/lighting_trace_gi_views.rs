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
