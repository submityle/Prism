use super::*;

use prism_render_app::{
    LightingMaterialProof, LightingPlanState, LightingReceiverFootprints, LightingSceneInputs,
    LightingSurfaceInput, LightingTraceSceneInput, LightingTraceState, LightingTriangleRadiance,
    ReceiverFootprintReport, ReceiverViewRejection, TracePreparationError, TracePreparationStatus,
};
use prism_render_architecture::lighting::contract::{
    ChangeFields, GiCandidateSource, PlanCaps, RecipeId, Tier,
};
use prism_render_architecture::ray_scene::{
    Bvh, GpuBvhBuffers, RayHitAttributeRecord, RayHitIdentity, Triangle, TRIANGLE_WORDS,
};

pub(super) const RECEIVER_RAYS: u32 = 32;

pub(super) fn projection_queue(app: &App) -> &DelayedQueue {
    app.get_sub_app(RenderApp)
        .expect("native render sub-app")
        .world
        .resource::<RenderRuntimeResource<DelayedInstance>>()
        .runtime()
        .queue()
}

pub(super) fn projection_wait(app: &App) {
    assert!(
        app.get_sub_app(RenderApp)
            .expect("native render sub-app")
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime()
            .wait_idle(),
        "the real native submission must complete"
    );
}

pub(super) fn projection_frame(app: &App) -> u64 {
    app.get_sub_app(RenderApp)
        .expect("native render sub-app")
        .world
        .resource::<NativeFrameExecution>()
        .frame_index()
}

pub(super) fn projection_counters(app: &App) -> (u64, u64, u64) {
    let stats = app
        .get_sub_app(RenderApp)
        .expect("native render sub-app")
        .world
        .resource::<RenderFrameStats>();
    (
        stats.frames_submitted,
        stats.frames_failed,
        stats.trace_gpu_dispatches_recorded,
    )
}

fn projection_report(app: &App) -> ReceiverFootprintReport {
    app.get_sub_app(RenderApp)
        .expect("native render sub-app")
        .world
        .resource::<LightingTraceState>()
        .receiver_footprint_report()
}

pub(super) fn assert_projection_source(app: &App) {
    let plan = app
        .get_sub_app(RenderApp)
        .expect("native render sub-app")
        .world
        .resource::<LightingPlanState>();
    assert_eq!(
        plan.plan.candidate_source,
        GiCandidateSource::SoftwareBvhGpu,
        "native GI must use the published BVH: {}",
        plan.explain
    );
    assert!(plan.plan.recipes.contains(&RecipeId::WorldRestir));
    assert_eq!(plan.compiled_frame, projection_frame(app));
}

fn assert_projection_submitted(app: &App) -> ReceiverFootprintReport {
    assert_projection_source(app);
    let render = app.get_sub_app(RenderApp).expect("native render sub-app");
    let frame = render.world.resource::<NativeFrameExecution>();
    assert!(
        matches!(
            frame.phase(),
            NativeFramePhase::Submitted | NativeFramePhase::Completed
        ),
        "native frame failed: {:?}",
        frame.failure()
    );
    assert_eq!(frame.submissions(), 1);
    assert_eq!(frame.graph_count(), 1);
    assert!(frame.recorded_passes() > 0);
    let trace = render.world.resource::<LightingTraceState>();
    assert_eq!(
        trace.status(),
        TracePreparationStatus::Prepared {
            rays: RECEIVER_RAYS,
            frame_index: frame.frame_index(),
        }
    );
    let report = trace.receiver_footprint_report();
    assert_eq!(report.explicit, 0, "no host derivatives are supplied");
    assert_eq!(report.projected, 1, "{report:?}");
    assert_eq!(report.unknown, 0, "{report:?}");
    assert_eq!(report.first_unavailable, None);
    assert!(report.geometry_queries > 0);
    assert!(report.triangle_projections > 0);
    report
}

pub(super) fn projection_center(app: &App) -> [f32; 4] {
    let (key, target) = target_snapshot(app);
    let queue = projection_queue(app);
    let normals = queue
        .read_texture_rgba16f(target.normal_texture(), key.width, key.height)
        .expect("actual receiver GBuffer readback");
    let hdr = queue
        .read_texture_rgba16f(target.texture(), key.width, key.height)
        .expect("actual receiver HDR readback");
    let center = ((key.height / 2) * key.width + key.width / 2) as usize;
    assert_eq!(normals[center], [0.0, 0.0, 1.0, 1.0]);
    assert!(hdr[center].iter().all(|value| value.is_finite()));
    assert_eq!(hdr[center][3], 1.0);
    hdr[center]
}

fn projection_scene(app: &App, fixture: &SceneFixture) -> LightingTraceSceneInput {
    let render = app.get_sub_app(RenderApp).expect("native render sub-app");
    let registry = render.world.resource::<RenderMaterials>().registry();
    let material = registry
        .record_at(fixture.material.index)
        .expect("the main-world material was extracted");
    assert_eq!(material.handle, fixture.material);
    let identity = RayHitIdentity::new(1, 1, fixture.material.generation).with_material_proof(
        fixture.material.index,
        material.revision,
        registry.snapshot().epoch,
        registry
            .execution_binding_at(fixture.material.index)
            .expect("real extracted execution binding")
            .to_words(),
    );
    // The first two triangles exactly match the fixture's real raster mesh.
    // The canopy is secondary geometry in the explicitly published ray scene.
    // Its facing normal is -Z, toward the +Z-facing receiver on the quad.
    let triangles = [
        Triangle::new([-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], 11),
        Triangle::new([-0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0], 12),
        Triangle::new(
            [-16.0, -16.0, 1.0],
            [-16.0, 16.0, 1.0],
            [16.0, 16.0, 1.0],
            21,
        ),
        Triangle::new(
            [-16.0, -16.0, 1.0],
            [16.0, 16.0, 1.0],
            [16.0, -16.0, 1.0],
            22,
        ),
    ];
    let packed = GpuBvhBuffers::from_bvh(&Bvh::build(&triangles));
    let attributes = packed
        .triangles
        .chunks_exact(TRIANGLE_WORDS)
        .map(|triangle| {
            let (uv, normal) = match triangle[9] {
                11 => ([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], [0.0, 0.0, 1.0]),
                12 => ([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]], [0.0, 0.0, 1.0]),
                21 | 22 => ([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0]], [0.0, 0.0, -1.0]),
                id => panic!("unexpected packed primitive {id}"),
            };
            RayHitAttributeRecord::new(identity, uv, [normal; 3])
        })
        .collect();
    let bvh = Arc::new(
        packed
            .with_hit_attributes(attributes)
            .expect("real attributed ray scene"),
    );
    let mut input = LightingTraceSceneInput::new(
        bvh,
        vec![101],
        LightingReceiverFootprints::NativeView {
            reference_camera: None,
        },
        RECEIVER_RAYS,
        0.001,
        64.0,
        [11, 12, 21, 22]
            .into_iter()
            .map(|primitive_id| LightingTriangleRadiance {
                primitive_id,
                rgb: [0.25, 0.5, 0.75],
            })
            .collect::<Vec<_>>()
            .into(),
        1,
    );
    input.material_proofs = [11, 12, 21, 22]
        .into_iter()
        .map(|primitive_id| LightingMaterialProof {
            primitive_id,
            material_handle: material.handle,
            material_revision: material.revision,
            material_epoch: registry.snapshot().epoch,
            execution_binding: identity.execution_binding,
        })
        .collect::<Vec<_>>()
        .into();
    input
}

pub(super) fn projection_app() -> Option<(App, Arc<CompletionGate>, SceneFixture, [f32; 4])> {
    let (gate, instance) = require_adapter()?;
    let mut config = RenderAppConfig::new(rhi::Extent3d::new_2d(INITIAL_WIDTH, INITIAL_HEIGHT));
    config.lighting_tier = Tier::Balanced;
    config.lighting_caps = PlanCaps {
        ray_tracing: false,
        virtual_shadow: false,
        offline: false,
        deterministic_npr: false,
        prefiltered_environment: false,
    };
    // Candidate availability chooses SoftwareBvhGpu when this valid trace
    // publication exists. Reserve enough policy budget to require WorldRestir.
    config.lighting_budget.gpu_ms = 32.0;
    config.lighting_budget.bandwidth = 512 * 1024 * 1024;
    config.lighting_budget.resident_bytes = 512 * 1024 * 1024;
    config.lighting_budget.io_ops = 4096;
    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(instance, config));
    app.add_plugins(PrismVisibilityPlugin);
    let fixture = scene_fixture_with_surface(
        &mut app,
        ShadingPlan::single_builtin(BuiltinProgram::Lit),
        MaterialExecutionTables::builtin(),
        DynamicChannels::NONE,
        None,
        GpuSurfaceParameters {
            base_color: [1.0; 4],
            emission_color: [0.25, 0.5, 0.75, 1.0],
            emission_luminance: 1.0,
            ..GpuSurfaceParameters::default()
        },
        (1 << ClosureKind::Diffuse as u32) | (1 << ClosureKind::Emission as u32),
    );
    // Isolate the indirect contribution from the fixture's direct light.
    app.insert_resource(LightingLightScene::default());
    gate.release(&projection_queue(&app).inner);
    app.update();
    projection_wait(&app);
    app.update();
    projection_wait(&app);
    let baseline = projection_center(&app);
    for (actual, expected) in baseline[..3].iter().zip([0.25, 0.5, 0.75]) {
        assert!(
            (*actual - expected).abs() <= 0.003,
            "emission-only baseline: {baseline:?}"
        );
    }
    let scene = projection_scene(&app, &fixture);
    let next_frame = projection_frame(&app) + 1;
    {
        let inputs = app.world_mut().resource_mut::<LightingSceneInputs>();
        inputs.surfaces = vec![LightingSurfaceInput {
            position: [0.125, -0.125, 0.0],
            normal: [0.0, 0.0, 1.0],
            albedo: [1.0; 3],
            ambient: [0.0; 3],
        }];
        inputs.surface_material_indices = vec![fixture.material.index];
        inputs.surface_material_snapshot_epoch = 0;
        inputs.gi_candidates.clear();
        inputs.mark_changed(next_frame, ChangeFields::LIGHTING);
    }
    app.insert_resource(scene);
    Some((app, gate, fixture, baseline))
}

#[test]
fn native_default_app_projects_receivers_and_composites_real_software_bvh_gi() {
    let Some((mut app, _gate, _fixture, baseline)) = projection_app() else {
        return;
    };
    let before = projection_counters(&app);
    app.update();
    let first = assert_projection_submitted(&app);
    let after = projection_counters(&app);
    assert_eq!(after, (before.0 + 1, before.1, before.2 + 1));
    projection_wait(&app);
    let pixel = projection_center(&app);
    for channel in 0..3 {
        assert!(
            pixel[channel] > baseline[channel] + 0.03,
            "actual GPU GI must raise HDR above emission-only baseline: {pixel:?} vs {baseline:?}"
        );
    }
    app.update();
    let warm = assert_projection_submitted(&app);
    assert_eq!(
        warm.geometry_queries, first.geometry_queries,
        "an unchanged real camera/scene must reuse receiver geometry"
    );
    assert_eq!(warm.triangle_projections, first.triangle_projections);
    projection_wait(&app);
}

fn projection_reference(app: &mut App, camera: Option<Entity>) {
    app.world_mut()
        .resource_mut::<LightingTraceSceneInput>()
        .receiver_footprints = LightingReceiverFootprints::NativeView {
        reference_camera: camera,
    };
}

fn assert_projection_rejected(app: &App, reason: ReceiverViewRejection, before: (u64, u64, u64)) {
    assert_projection_source(app);
    let render = app.get_sub_app(RenderApp).expect("native render sub-app");
    let trace = render.world.resource::<LightingTraceState>();
    assert_eq!(
        trace.status(),
        TracePreparationStatus::Failed(TracePreparationError::ReceiverView(reason))
    );
    assert_eq!(projection_counters(app), (before.0, before.1 + 1, before.2));
    let frame = render.world.resource::<NativeFrameExecution>();
    assert_eq!(frame.phase(), NativeFramePhase::Failed);
    assert_eq!(frame.graph_count(), 0);
    assert_eq!(frame.submissions(), 0);
    assert_eq!(trace.receiver_footprint_report().projected, 0);
}

#[test]
fn native_default_app_receiver_camera_errors_fail_closed_and_explicit_reference_recovers() {
    let Some((mut app, _gate, fixture, _baseline)) = projection_app() else {
        return;
    };
    let missing = Entity::from_bits((99_u64 << 32) | 999).expect("valid missing camera identity");
    projection_reference(&mut app, Some(missing));
    let before = projection_counters(&app);
    app.update();
    assert_projection_rejected(&app, ReceiverViewRejection::MissingCamera(missing), before);

    let second = app.world_mut().spawn((
        PrismCamera::new(Mat4::IDENTITY, [0, 0, INITIAL_WIDTH, INITIAL_HEIGHT]),
        broad_frustum(),
        GlobalTransform::from_transform(&Transform::from_xyz(0.0, 0.0, 2.0)),
    ));
    projection_reference(&mut app, None);
    let before = projection_counters(&app);
    app.update();
    assert_projection_rejected(&app, ReceiverViewRejection::AmbiguousCameras, before);

    // Retain the established single-camera graph semantics while checking
    // explicit selection and recovery from both rejected frame snapshots.
    assert!(app.world_mut().despawn(second));
    projection_reference(&mut app, Some(fixture.camera));
    app.update();
    assert_projection_submitted(&app);
    projection_wait(&app);
    projection_center(&app);

    assert!(app.world_mut().despawn(fixture.camera));
    projection_reference(&mut app, None);
    let before = projection_counters(&app);
    app.update();
    assert_projection_rejected(&app, ReceiverViewRejection::NoEligibleView, before);
}

#[test]
fn native_default_app_receiver_resize_waits_for_completion_then_reprojects_actual_extent() {
    let Some((mut app, gate, fixture, _baseline)) = projection_app() else {
        return;
    };
    app.update();
    let first = assert_projection_submitted(&app);
    projection_wait(&app);
    gate.block();
    app.update();
    let in_flight = assert_projection_submitted(&app);
    assert_eq!(in_flight.geometry_queries, first.geometry_queries);
    assert_eq!(in_flight.triangle_projections, first.triangle_projections);
    let (old_key, old_target) = target_snapshot(&app);
    let before = projection_counters(&app);
    projection_center(&app);
    assert!(!gate.is_released());

    app.world_mut()
        .get_mut::<PrismCamera>(fixture.camera)
        .expect("fixture camera")
        .viewport = [0, 0, RESIZED_WIDTH, RESIZED_HEIGHT];
    app.update();
    let render = app.get_sub_app(RenderApp).expect("native render sub-app");
    let frame = render.world.resource::<NativeFrameExecution>();
    assert_eq!(frame.phase(), NativeFramePhase::AdmissionFailed);
    assert_eq!(frame.graph_count(), 0);
    assert_eq!(frame.submissions(), 0);
    assert_eq!(
        projection_counters(&app),
        (before.0, before.1 + 1, before.2)
    );
    assert_eq!(
        projection_report(&app),
        in_flight,
        "a rejected reconcile must not query geometry using the retained old target"
    );
    let (blocked_key, blocked_target) = target_snapshot(&app);
    assert_eq!(blocked_key, old_key);
    assert_eq!(blocked_target.texture(), old_target.texture());

    gate.release(&projection_queue(&app).inner);
    app.update();
    let resized = assert_projection_submitted(&app);
    assert_eq!(resized.geometry_queries, in_flight.geometry_queries + 1);
    assert!(resized.triangle_projections > in_flight.triangle_projections);
    let (new_key, new_target) = target_snapshot(&app);
    assert_eq!(
        [new_key.width, new_key.height],
        [RESIZED_WIDTH, RESIZED_HEIGHT]
    );
    assert_eq!(new_target.viewport(), new_key.viewport());
    assert_ne!(new_target.texture(), old_target.texture());
    assert_eq!(
        projection_counters(&app),
        (before.0 + 1, before.1 + 1, before.2 + 1)
    );
    projection_wait(&app);
    projection_center(&app);
    assert!(
        projection_queue(&app)
            .read_texture_rgba16f(old_target.normal_texture(), old_key.width, old_key.height)
            .is_err(),
        "the old creating-device target must retire after completion"
    );

    app.update();
    let warm = assert_projection_submitted(&app);
    assert_eq!(warm.geometry_queries, resized.geometry_queries);
    assert_eq!(warm.triangle_projections, resized.triangle_projections);
    projection_wait(&app);
}

#[test]
fn native_default_app_registered_texture_traces_gi_and_publishes_actual_hdr_receipt() {
    use prism_camera::{
        CameraIntent, CameraPose, JitterSequence, OrthographicProjection, Projection,
        RenderTarget as CameraTarget,
    };
    use prism_camera_ecs::{
        CameraBundle, CameraIntentComponent, CameraPlugin, CameraPoseComponent,
    };
    use prism_render_app::{
        RenderIntent, RenderViewport, TextureTargetReceipt, TextureTargetRegistry,
    };

    let Some((mut app, gate, fixture, _baseline)) = projection_app() else {
        return;
    };
    let extent = rhi::Extent3d::new_2d(INITIAL_WIDTH, INITIAL_HEIGHT);
    let handle = {
        let world = &mut app
            .sub_app_mut(RenderApp)
            .expect("native render sub-app")
            .world;
        let mut targets = world
            .remove_resource::<TextureTargetRegistry<WgpuDevice>>()
            .expect("real texture output registry");
        let handle = targets
            .register(
                world
                    .resource::<RenderRuntimeResource<DelayedInstance>>()
                    .runtime(),
                41,
                extent,
            )
            .expect("register actual texture output");
        world.insert_resource(targets);
        handle
    };
    app.add_plugins(CameraPlugin::new([extent.width, extent.height]));
    assert!(app.world_mut().insert(
        fixture.camera,
        CameraBundle {
            intent: CameraIntentComponent(CameraIntent {
                target: CameraTarget::Texture(handle.route_id()),
                projection: Projection::Orthographic(OrthographicProjection {
                    width: 2.0,
                    height: 2.0,
                    near: 0.1,
                    far: 10.0,
                    reverse_z: false,
                }),
                jitter: JitterSequence::Off,
                ..CameraIntent::default()
            }),
            pose: CameraPoseComponent(CameraPose {
                position: prism_math::DVec3::new(0.0, 0.0, 2.0),
                ..CameraPose::default()
            }),
            ..CameraBundle::default()
        },
    ));
    // Suspend only the legacy default output. The registered target retains
    // its actual extent and is driven by the normal native App schedule.
    app.world_mut().resource_mut::<RenderIntent>().viewport = RenderViewport::new(0, 0);

    let trace_scene = app
        .world_mut()
        .remove_resource::<LightingTraceSceneInput>()
        .expect("fixture's actual attributed BVH publication");
    app.world_mut()
        .resource_mut::<LightingSceneInputs>()
        .gi_candidates = vec![Vec::new()];
    gate.take_pipelines();
    gate.take_compute_passes();
    let before = projection_counters(&app);
    app.update();
    projection_wait(&app);
    let baseline_compute: Vec<_> = gate
        .take_pipelines()
        .into_iter()
        .filter_map(|pipeline| match pipeline {
            SubmittedPipeline::Compute(id) => Some(id),
            SubmittedPipeline::Render(_) => None,
        })
        .collect();
    let render = app.get_sub_app(RenderApp).expect("native render sub-app");
    assert_eq!(
        render
            .world
            .resource::<LightingPlanState>()
            .plan
            .candidate_source,
        GiCandidateSource::HostProvided,
        "empty proposals establish a real same-target baseline without a trace dispatch"
    );
    assert_eq!(
        render.world.resource::<LightingTraceState>().status(),
        TracePreparationStatus::Disabled
    );
    assert_eq!(projection_counters(&app).0, before.0 + 1);
    assert_eq!(projection_counters(&app).1, before.1);

    let output_snapshot = |app: &App| -> (TextureTargetReceipt, prism_render_app::RenderTarget) {
        let world = &app
            .get_sub_app(RenderApp)
            .expect("native render sub-app")
            .world;
        let runtime = world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime();
        let targets = world.resource::<TextureTargetRegistry<WgpuDevice>>();
        let (resolved, target) = targets
            .resolve(runtime, handle.route_id())
            .expect("the camera route resolves the registered generation");
        assert_eq!(resolved, handle);
        let receipt = targets
            .receipt(handle)
            .expect("actual target graph receipt");
        assert_eq!(receipt.handle, handle);
        assert_eq!(receipt.frame_index, projection_frame(app));
        assert!(receipt.submitted);
        assert!(receipt.submission.is_some_and(|value| value > 0));
        assert!(receipt.pass_count > 0);
        assert_eq!(receipt.texture, target.texture());
        assert_eq!(receipt.view, target.view());
        assert_eq!(receipt.extent, extent);
        assert_eq!(receipt.format, target.format());
        (receipt, *target)
    };
    let (baseline_receipt, _) = output_snapshot(&app);
    let baseline_pixels = projection_queue(&app)
        .read_texture_rgba16f(baseline_receipt.texture, extent.width, extent.height)
        .expect("registered output's real emission-only HDR");
    let center = ((extent.height / 2) * extent.width + extent.width / 2) as usize;
    for (actual, expected) in baseline_pixels[center][..3].iter().zip([0.25, 0.5, 0.75]) {
        assert!(
            (*actual - expected).abs() <= 0.003,
            "registered baseline: {:?}",
            baseline_pixels[center]
        );
    }
    assert_eq!(baseline_pixels[center][3], 1.0);

    app.world_mut()
        .resource_mut::<LightingSceneInputs>()
        .gi_candidates
        .clear();
    app.insert_resource(trace_scene);
    let before = projection_counters(&app);
    app.update();
    assert_projection_submitted(&app);
    assert_eq!(projection_counters(&app).0, before.0 + 1);
    assert_eq!(projection_counters(&app).1, before.1);
    projection_wait(&app);
    let software_compute: Vec<_> = gate
        .take_pipelines()
        .into_iter()
        .filter_map(|pipeline| match pipeline {
            SubmittedPipeline::Compute(id) if !baseline_compute.contains(&id) => Some(id),
            _ => None,
        })
        .collect();
    let dispatches: Vec<Option<String>> = gate
        .take_compute_passes()
        .into_iter()
        .filter(|(pipeline, _)| software_compute.contains(pipeline))
        .map(|(_, label)| label)
        .collect();
    // Five compute dispatches per view, not four: the registered graph still
    // traces the receiver's candidates, evaluates materials and runs the GI
    // recipe, and it now also blends that recipe's result into the view's GI
    // history (`prism-lighting-gi-temporal-blend`, one dispatch per view). The
    // dispatch order is the frame graph order, so it is asserted verbatim: a
    // dropped or reordered dispatch fails here with the actual list.
    assert_eq!(
        dispatches.len(),
        5,
        "the registered graph must submit covered trace, material evaluation, \
         candidate construction, the GI recipe and the per-view GI temporal blend, \
         got {dispatches:?}"
    );
    assert_eq!(
        dispatches,
        vec![
            Some("prism-lighting-trace-dispatch".to_string()),
            Some("prism-lighting-native-material-evaluator".to_string()),
            Some("prism-lighting-gi-candidate-build".to_string()),
            Some("prism-lighting-gi-dispatch".to_string()),
            Some("prism-lighting-gi-temporal-blend".to_string()),
        ],
        "the registered graph's per-view compute dispatches, in frame-graph order"
    );

    let render = app.get_sub_app(RenderApp).expect("native render sub-app");
    let runtime = render
        .world
        .resource::<RenderRuntimeResource<DelayedInstance>>()
        .runtime();
    let queues = render
        .world
        .resource::<prism_render_app::SurfaceViewQueues>();
    let camera = queues
        .get(fixture.camera)
        .expect("the real fixture camera was queued");
    assert_eq!(
        camera.surface.target,
        CameraTarget::Texture(handle.route_id())
    );
    assert_eq!(queues.len(), 1);
    let key = SurfaceViewTargetKey::new(
        fixture.camera,
        prism_render_app::surface_view_targets::SurfaceViewOutput::Offscreen(handle.route_id()),
        RenderViewport::from_extent(extent),
    );
    let local = render
        .world
        .resource::<SurfaceViewTargets<WgpuDevice>>()
        .get(runtime, key)
        .expect("actual camera-local registered-output target");
    let (receipt, output) = output_snapshot(&app);
    assert!(receipt.submission > baseline_receipt.submission);
    assert_ne!(local.texture(), output.texture());
    let normals = projection_queue(&app)
        .read_texture_rgba16f(local.normal_texture(), extent.width, extent.height)
        .expect("registered camera's actual GBuffer");
    assert_eq!(normals[center], [0.0, 0.0, 1.0, 1.0]);
    let pixels = projection_queue(&app)
        .read_texture_rgba16f(receipt.texture, extent.width, extent.height)
        .expect("registered output HDR after its own trace and GI composite");
    assert!(pixels[center].iter().all(|value| value.is_finite()));
    assert_eq!(pixels[center][3], 1.0);
    for channel in 0..3 {
        assert!(pixels[center][channel] > baseline_pixels[center][channel] + 0.03,
            "registered GI channel {channel} did not exceed its own emission-only baseline: {:?} vs {:?}",
            pixels[center], baseline_pixels[center]);
    }
}
