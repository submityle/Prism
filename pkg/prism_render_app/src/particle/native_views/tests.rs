//! CPU extraction tests: use the real surface snapshot producer, never GPU fixtures.

use super::{extract_particle_views, ExtractedParticleViews};
use crate::surface_views::{
    extract_surface_views, ExtractedSurfaceViews, SurfaceViewExtractError, SurfaceViewRejection,
};
use crate::visibility::{PrismCamera, PrismFrustum};
use prism_ecs::prelude::{Entity, World};
use prism_math::{Affine3, Frustum, Mat3, Mat4, Plane, Vec3, Vec4};
use prism_render_gpudriven::particle::renderer_matrix::{ParticleCamera, ParticleCameraError};
use prism_transform::GlobalTransform;

fn columns(matrix: Mat4) -> [[f32; 4]; 4] {
    [
        matrix.x_axis.to_array(),
        matrix.y_axis.to_array(),
        matrix.z_axis.to_array(),
        matrix.w_axis.to_array(),
    ]
}

fn camera(offset: f32) -> PrismCamera {
    // Off-diagonal entries and a nonzero translation expose transposition and
    // applying the global pose twice. This is an invertible orthographic clip.
    PrismCamera::new(
        Mat4::from_cols(
            Vec4::new(1.25, 0.0, 0.0, 0.0),
            Vec4::new(0.125, 1.5, 0.0, 0.0),
            Vec4::new(0.25, -0.125, 0.5, 0.0),
            Vec4::new(offset, 0.75, 0.25, 1.0),
        ),
        [3, 7, 640, 360],
    )
}

fn frustum() -> PrismFrustum {
    PrismFrustum(Frustum::from_planes([
        Plane::new(Vec3::X, 10.0),
        Plane::new(-Vec3::X, 10.0),
        Plane::new(Vec3::Y, 10.0),
        Plane::new(-Vec3::Y, 10.0),
        Plane::new(Vec3::Z, 10.0),
        Plane::new(Vec3::ZERO, 1.0),
    ]))
}

fn scaled_pose(scale: [f32; 3], translation: Vec3) -> GlobalTransform {
    // A rotated, orthogonal frame: right=+Y, up=+Z, forward=-X. Keeping
    // the axes exact makes scale-removal expectations independent of the SUT.
    GlobalTransform(Affine3::from_mat3_translation(
        Mat3::from_cols(Vec3::Y * scale[0], Vec3::Z * scale[1], Vec3::X * scale[2]),
        translation,
    ))
}

fn pose() -> GlobalTransform {
    scaled_pose([2.0, 3.0, 4.0], Vec3::new(19.0, -23.0, 11.0))
}

fn expected_camera(camera: PrismCamera, translation: Vec3) -> ParticleCamera {
    ParticleCamera::new(
        columns(camera.clip_from_world),
        translation.to_array(),
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0, 0, camera.viewport[2], camera.viewport[3]],
    )
    .expect("valid independently specified camera")
}

fn spawn(main: &mut World, offset: f32) -> Entity {
    main.spawn((camera(offset), frustum(), pose()))
}

fn extract(main: &mut World, render: &mut World) {
    extract_surface_views(main, render);
    extract_particle_views(main, render);
}

fn particles(render: &World) -> &ExtractedParticleViews {
    render.resource::<ExtractedParticleViews>()
}

fn particle_camera(render: &World, entity: Entity) -> ParticleCamera {
    *particles(render)
        .iter()
        .find_map(|(camera, value)| (camera == entity).then_some(value))
        .expect("accepted particle camera")
}

fn identities(render: &World) -> Vec<Entity> {
    particles(render).iter().map(|(entity, _)| entity).collect()
}

fn assert_empty(render: &World) {
    assert!(particles(render).is_empty());
    assert_eq!(particles(render).len(), 0);
    assert_eq!(particles(render).iter().count(), 0);
    assert!(particles(render).rejections().is_empty());
}

#[test]
fn missing_or_empty_surface_snapshot_never_falls_back_to_scene_camera() {
    for empty_snapshot in [false, true] {
        let mut main = World::new();
        let mut render = World::new();
        let entity = spawn(&mut main, 2.0);
        if empty_snapshot {
            render.insert_resource(ExtractedSurfaceViews::default());
        }
        extract_particle_views(&mut main, &mut render);
        assert_empty(&render);
        assert_eq!(*main.get::<PrismCamera>(entity).unwrap(), camera(2.0));
        assert_eq!(*main.get::<GlobalTransform>(entity).unwrap(), pose());

        // The very same scene camera becomes available only after the native
        // surface extraction explicitly accepts it.
        extract(&mut main, &mut render);
        assert_eq!(identities(&render), [entity]);
    }
}

#[test]
fn removing_surface_snapshot_revokes_previously_extracted_particle_views() {
    let mut main = World::new();
    let mut render = World::new();
    let entity = spawn(&mut main, 2.0);
    extract(&mut main, &mut render);
    assert_eq!(identities(&render), [entity]);

    assert!(render.remove_resource::<ExtractedSurfaceViews>().is_some());
    extract_particle_views(&mut main, &mut render);
    assert_empty(&render);
    assert!(main.get::<PrismCamera>(entity).is_some());

    extract(&mut main, &mut render);
    assert_eq!(identities(&render), [entity]);
    render.insert_resource(ExtractedSurfaceViews::default());
    extract_particle_views(&mut main, &mut render);
    assert_empty(&render);
}

#[test]
fn nonuniform_global_scale_is_removed_preserving_clip_pose_and_local_viewport() {
    for scale in [
        [2.0, 3.0, 4.0],
        [1.0e-30, 2.0e-30, 3.0e-30],
        [1.0e30, 2.0e30, 3.0e30],
        [1.0e-30, 2.0, 3.0e30],
    ] {
        let mut main = World::new();
        let mut render = World::new();
        let translation = Vec3::new(19.0, -23.0, 11.0);
        let global = scaled_pose(scale, translation);
        let source = camera(2.0);
        let entity = main.spawn((source, frustum(), global));
        let tick = main.change_tick();
        extract(&mut main, &mut render);

        assert_eq!(render.resource::<ExtractedSurfaceViews>().len(), 1);
        assert_eq!(identities(&render), [entity]);
        assert!(particles(&render).rejections().is_empty());
        assert_eq!(
            particle_camera(&render, entity),
            expected_camera(source, translation),
            "scale {scale:?} must not affect the normalized camera frame"
        );
        assert_eq!(
            particle_camera(&render, entity).position(),
            translation.to_array()
        );
        assert_eq!(
            particle_camera(&render, entity).viewport(),
            [0, 0, 640, 360]
        );
        assert_eq!(
            render
                .resource::<ExtractedSurfaceViews>()
                .get(entity)
                .unwrap()
                .viewport,
            source.viewport
        );
        assert_eq!(*main.get::<GlobalTransform>(entity).unwrap(), global);
        assert_eq!(main.change_tick(), tick);
    }
}

#[test]
fn shear_rejection_revokes_old_camera_preserves_sibling_and_recovers() {
    let mut main = World::new();
    let mut render = World::new();
    let changed = spawn(&mut main, 2.0);
    let sibling = spawn(&mut main, 4.0);
    extract(&mut main, &mut render);
    let before = particle_camera(&render, changed);
    let sibling_before = particle_camera(&render, sibling);

    let mut sheared = pose();
    // Up now has a right component. Its determinant remains nonzero, so the
    // surface extractor accepts it; particle basis validation must reject it.
    sheared.0.matrix3.y_axis += Vec3::Y * 0.75;
    assert!(main.insert(changed, sheared));
    extract(&mut main, &mut render);
    assert!(render
        .resource::<ExtractedSurfaceViews>()
        .get(changed)
        .is_some());
    assert_eq!(identities(&render), [sibling]);
    assert_eq!(
        particles(&render).rejections(),
        &[(changed, ParticleCameraError::InvalidBasis)]
    );
    assert_eq!(particle_camera(&render, sibling), sibling_before);

    assert!(main.insert(changed, pose()));
    extract(&mut main, &mut render);
    assert_eq!(identities(&render), [changed, sibling]);
    assert_eq!(particle_camera(&render, changed), before);
    assert!(particles(&render).rejections().is_empty());
}

#[test]
fn missing_surface_prerequisites_never_synthesize_a_particle_camera() {
    let mut main = World::new();
    let mut render = World::new();
    let entity = main.spawn(camera(2.0));
    for error in [
        SurfaceViewExtractError::MissingFrustum,
        SurfaceViewExtractError::MissingGlobalTransform,
    ] {
        extract(&mut main, &mut render);
        assert_empty(&render);
        assert_eq!(
            render.resource::<ExtractedSurfaceViews>().rejections(),
            &[SurfaceViewRejection {
                camera: entity,
                error
            }]
        );
        assert!(main.get::<GlobalTransform>(entity).is_none());
        if error == SurfaceViewExtractError::MissingFrustum {
            assert!(main.get::<PrismFrustum>(entity).is_none());
            assert!(main.insert(entity, frustum()));
        }
    }
    assert!(main.insert(entity, pose()));
    extract(&mut main, &mut render);
    assert_eq!(identities(&render), [entity]);

    assert!(main.remove::<(PrismFrustum,)>(entity));
    extract(&mut main, &mut render);
    assert_empty(&render);
    assert!(main.insert(entity, frustum()));
    assert!(main.remove::<(GlobalTransform,)>(entity));
    extract(&mut main, &mut render);
    assert_empty(&render);
}

#[test]
fn invalid_surface_camera_revokes_previous_particle_snapshot_and_recovers() {
    let mut main = World::new();
    let mut render = World::new();
    let entity = spawn(&mut main, 2.0);
    extract(&mut main, &mut render);
    main.get_mut::<PrismCamera>(entity)
        .unwrap()
        .clip_from_world
        .x_axis
        .x = f32::NAN;
    extract(&mut main, &mut render);
    assert_empty(&render);
    assert_eq!(
        render.resource::<ExtractedSurfaceViews>().rejections(),
        &[SurfaceViewRejection {
            camera: entity,
            error: SurfaceViewExtractError::NonFiniteClipFromWorld,
        }]
    );

    assert!(main.insert(entity, camera(5.0)));
    extract(&mut main, &mut render);
    assert_eq!(identities(&render), [entity]);
    assert_eq!(
        particle_camera(&render, entity),
        expected_camera(camera(5.0), pose().translation())
    );
}

#[test]
fn camera_matrix_viewport_and_global_pose_updates_replace_only_that_camera() {
    let mut main = World::new();
    let mut render = World::new();
    let changed = spawn(&mut main, 2.0);
    let sibling = spawn(&mut main, 4.0);
    extract(&mut main, &mut render);
    let old = particle_camera(&render, changed);
    let sibling_before = particle_camera(&render, sibling);
    let mut updated = camera(6.0);
    updated.viewport = [13, 17, 800, 480];
    let translation = Vec3::new(-7.0, 31.0, 43.0);
    assert!(main.insert(
        changed,
        (updated, scaled_pose([5.0, 6.0, 7.0], translation))
    ));
    extract(&mut main, &mut render);
    assert_eq!(identities(&render), [changed, sibling]);
    assert_eq!(
        particle_camera(&render, changed),
        expected_camera(updated, translation)
    );
    assert_ne!(particle_camera(&render, changed), old);
    assert_eq!(particle_camera(&render, sibling), sibling_before);
    assert!(particles(&render).rejections().is_empty());
    // Repeated extraction replaces, rather than appending a duplicate entry.
    extract(&mut main, &mut render);
    assert_eq!(identities(&render), [changed, sibling]);
    assert_eq!(
        particle_camera(&render, changed),
        expected_camera(updated, translation)
    );
}

#[test]
fn camera_component_removal_and_despawn_replace_snapshot_in_entity_order() {
    let mut main = World::new();
    let mut render = World::new();
    let first = spawn(&mut main, 2.0);
    let second = spawn(&mut main, 4.0);
    let third = spawn(&mut main, 6.0);
    // Move the first camera between archetypes to decouple ECS traversal from
    // the promised full-entity ordering of the extracted maps.
    assert!(main.remove::<(PrismFrustum,)>(first));
    assert!(main.insert(first, frustum()));
    extract(&mut main, &mut render);
    assert_eq!(identities(&render), [first, second, third]);

    assert!(main.remove::<(PrismCamera,)>(second));
    assert!(main.despawn(first));
    extract(&mut main, &mut render);
    assert_eq!(identities(&render), [third]);
    assert!(particles(&render).rejections().is_empty());
    assert!(main.insert(second, camera(8.0)));
    extract(&mut main, &mut render);
    assert_eq!(identities(&render), [second, third]);
    assert_eq!(
        particle_camera(&render, second),
        expected_camera(camera(8.0), pose().translation())
    );

    assert!(main.despawn(second));
    assert!(main.despawn(third));
    extract(&mut main, &mut render);
    assert_empty(&render);
}

#[test]
fn recycled_camera_slot_never_retains_the_previous_generation() {
    let mut main = World::new();
    let mut render = World::new();
    let old = spawn(&mut main, 2.0);
    extract(&mut main, &mut render);
    let old_camera = particle_camera(&render, old);
    assert!(main.despawn(old));
    let replacement = spawn(&mut main, 6.0);
    assert_eq!(old.index(), replacement.index());
    assert_ne!(old.generation(), replacement.generation());
    extract(&mut main, &mut render);
    assert_eq!(identities(&render), [replacement]);
    assert_ne!(particle_camera(&render, replacement), old_camera);
    assert_eq!(
        particle_camera(&render, replacement),
        expected_camera(camera(6.0), pose().translation())
    );
}

#[test]
fn missing_pose_after_surface_extraction_does_not_reuse_old_particle_camera() {
    let mut main = World::new();
    let mut render = World::new();
    let entity = spawn(&mut main, 2.0);
    extract(&mut main, &mut render);
    assert!(main.remove::<(GlobalTransform,)>(entity));
    // Intentionally retain the earlier accepted surface snapshot. The particle
    // extractor still requires a current pose and cannot recycle its old view.
    assert!(render
        .resource::<ExtractedSurfaceViews>()
        .get(entity)
        .is_some());
    extract_particle_views(&mut main, &mut render);
    assert_empty(&render);
}

#[test]
fn surface_offset_changes_preserve_particle_local_viewport_and_camera() {
    let mut main = World::new();
    let mut render = World::new();
    let entity = spawn(&mut main, 2.0);
    extract(&mut main, &mut render);
    let before = particle_camera(&render, entity);

    // Only local pixel centers enter ParticleCamera. Large surface offsets
    // remain valid and must not consume its f32 representability budget.
    for viewport in [
        [13, 17, 640, 360],
        [u32::MAX - 640, u32::MAX - 360, 640, 360],
    ] {
        main.get_mut::<PrismCamera>(entity).unwrap().viewport = viewport;
        extract(&mut main, &mut render);
        assert_eq!(particle_camera(&render, entity), before);
        assert!(particles(&render).rejections().is_empty());
        assert_eq!(
            render
                .resource::<ExtractedSurfaceViews>()
                .get(entity)
                .unwrap()
                .viewport,
            viewport
        );
        assert_eq!(main.get::<PrismCamera>(entity).unwrap().viewport, viewport);
    }
}

#[test]
fn particle_viewport_limit_reports_rejection_and_clears_it_after_recovery() {
    let mut main = World::new();
    let mut render = World::new();
    let entity = spawn(&mut main, 2.0);
    extract(&mut main, &mut render);
    // Surface rectangles need only fit u32; particle pixel centers must also
    // be representable in f32. Test the particle-only boundary on both axes.
    for viewport in [[0, 0, (1 << 23) + 1, 1], [0, 0, 1, (1 << 23) + 1]] {
        main.get_mut::<PrismCamera>(entity).unwrap().viewport = viewport;
        extract(&mut main, &mut render);
        assert!(render
            .resource::<ExtractedSurfaceViews>()
            .get(entity)
            .is_some());
        assert!(particles(&render).is_empty());
        assert_eq!(
            particles(&render).rejections(),
            &[(entity, ParticleCameraError::InvalidViewport)]
        );
    }
    main.get_mut::<PrismCamera>(entity).unwrap().viewport = [0, 0, 1 << 23, 1];
    extract(&mut main, &mut render);
    assert_eq!(identities(&render), [entity]);
    assert!(particles(&render).rejections().is_empty());
}

#[test]
fn finite_surface_matrix_with_unrepresentable_inverse_is_rejected_by_particles() {
    let mut main = World::new();
    let mut render = World::new();
    let entity = spawn(&mut main, 2.0);
    extract(&mut main, &mut render);
    let mut clip = Mat4::IDENTITY;
    clip.x_axis.x = f32::from_bits(1);
    main.get_mut::<PrismCamera>(entity).unwrap().clip_from_world = clip;
    extract(&mut main, &mut render);
    assert!(render
        .resource::<ExtractedSurfaceViews>()
        .get(entity)
        .is_some());
    assert!(particles(&render).is_empty());
    assert_eq!(
        particles(&render).rejections(),
        &[(entity, ParticleCameraError::SingularProjection)]
    );
    // Diagnostics are per extraction, not retained after camera removal.
    assert!(main.remove::<(PrismCamera,)>(entity));
    extract(&mut main, &mut render);
    assert_empty(&render);
}

fn pending_gate_fixture() -> (
    std::sync::Arc<super::ParticleCoreLease>,
    prism_render_driver_null::NullDevice,
) {
    let device = prism_render_driver_null::NullDevice::new_with_capabilities(
        prism_render_driver::DeviceCapabilities {
            backend: prism_render_driver::Backend::Noop,
            features: prism_render_driver::Features::NONE,
            limits: prism_render_driver::Limits::default(),
        },
    );
    let core = std::sync::Arc::new(super::ParticleCoreLease::new(std::sync::Arc::new(
        device.clone(),
    )));
    (core, device)
}

fn pending_graph() -> prism_render_graph::RenderGraph {
    prism_render_graph::RenderGraph::new(prism_render_driver::Extent3d::new_2d(64, 32))
}

#[test]
fn live_unsubmitted_graph_blocks_core_and_cancellation_expires_the_gate() {
    let (core, device) = pending_gate_fixture();
    assert!(!core.has_unsubmitted_graph());
    let mut graph = pending_graph();
    core.retain_for_graph(&mut graph);
    let token = graph.submission_token();
    assert!(core.has_unsubmitted_graph());
    assert!(!token.upgrade().unwrap().is_submitted());
    let prepared = graph.prepare().unwrap();
    assert!(core.has_unsubmitted_graph());
    drop(prepared);
    assert!(token.upgrade().is_none());
    assert!(!core.has_unsubmitted_graph());
    assert_eq!(std::sync::Arc::strong_count(&core), 1);
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn recorded_unsubmitted_graph_blocks_but_submit_allows_before_owner_retirement() {
    use prism_render_driver::RenderQueue;

    let (core, device) = pending_gate_fixture();
    let mut graph = pending_graph();
    core.retain_for_graph(&mut graph);
    let token = graph.submission_token();
    let recorded = graph.record(&device).unwrap();
    assert!(core.has_unsubmitted_graph());
    let (commands, _, allocations) = recorded.into_parts();
    let queue = prism_render_driver_null::NullQueue::new();
    queue.submit(core::slice::from_ref(&commands));
    assert!(
        core.has_unsubmitted_graph(),
        "actual submit still needs acknowledgement"
    );
    allocations.mark_submitted();
    assert!(!core.has_unsubmitted_graph());
    assert!(token.upgrade().unwrap().is_submitted());
    assert!(
        std::sync::Arc::strong_count(&core) > 1,
        "owner pin survives submission"
    );
    drop(commands);
    allocations.release(&device);
    assert!(token.upgrade().is_none());
    assert_eq!(std::sync::Arc::strong_count(&core), 1);
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn submitted_and_expired_tokens_cannot_hide_another_live_unsubmitted_graph() {
    let (core, device) = pending_gate_fixture();
    let mut submitted = pending_graph();
    let mut cancelled = pending_graph();
    let mut pending = pending_graph();
    core.retain_for_graph(&mut submitted);
    core.retain_for_graph(&mut cancelled);
    core.retain_for_graph(&mut pending);
    let submitted_token = submitted.submission_token();
    let recorded = submitted
        .execute(&device, &prism_render_driver_null::NullQueue::new())
        .unwrap();
    drop(cancelled);
    assert!(submitted_token.upgrade().unwrap().is_submitted());
    assert!(core.has_unsubmitted_graph());
    drop(pending);
    assert!(!core.has_unsubmitted_graph());
    assert!(
        submitted_token.upgrade().is_some(),
        "submitted graph remains pinned"
    );
    recorded.release(&device);
    assert_eq!(std::sync::Arc::strong_count(&core), 1);
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn repeated_core_retention_registers_one_pending_token_per_graph() {
    let (core, _) = pending_gate_fixture();
    let mut graph = pending_graph();
    core.retain_for_graph(&mut graph);
    core.retain_for_graph(&mut graph);
    assert_eq!(core.pending.lock().unwrap().len(), 1);
    assert!(core.has_unsubmitted_graph());
    drop(graph);
    assert!(!core.has_unsubmitted_graph());
    assert!(core.pending.lock().unwrap().is_empty());
}

#[test]
fn renderer_work_budget_counts_rounded_sort_capacity_and_detects_overflow() {
    let blueprint = |work_capacities| super::RendererBlueprint {
        registry: Vec::new(),
        work_capacities,
        authors: Vec::new(),
    };
    assert_eq!(blueprint(vec![]).work_items(), Some(0));
    assert_eq!(blueprint(vec![1, 3, 5]).work_items(), Some(13));
    assert_eq!(blueprint(vec![1 << 31]).work_items(), Some(1 << 31));
    assert_eq!(blueprint(vec![(1 << 31) + 1]).work_items(), None);
}

// Full particle setup on the Null RHI: no window, physical GPU, or readback.
// Keep this independent of the parent's production/GPU acceptance fixtures.
fn native_particle_fixture() -> (
    super::ParticleGpuState,
    super::ParticleGpuSimulationInputs,
    prism_render_driver_null::NullDevice,
    prism_render_driver_null::NullQueue,
    [Entity; 2],
) {
    use prism_app::App;
    use prism_particle_app::{
        EmitterRuntimeComponent, ParticleSimulationConfig, ParticleSimulationPlugin,
    };
    use prism_render_architecture::particle::{
        emitter::{BurstSpawn, Emitter, EmitterShape, SpawnParams},
        runtime::{EmitterRuntime, EmitterRuntimeConfig},
        EmitterHandle, Vec3 as ParticleVec3,
    };
    use std::sync::Arc;

    let mut app = App::new();
    app.add_plugins(ParticleSimulationPlugin);
    app.world_mut()
        .resource_mut::<ParticleSimulationConfig>()
        .capacity = 4;
    let mut runtime = EmitterRuntime::new(
        Emitter::new(
            EmitterHandle(0),
            EmitterShape::Point,
            SpawnParams::default(),
        ),
        EmitterRuntimeConfig {
            capacity: 1,
            bursts: vec![BurstSpawn {
                time: 0.1,
                count: 1,
            }],
            lifetime: 10.0,
            ..EmitterRuntimeConfig::default()
        },
        ParticleVec3::ZERO,
        ParticleVec3::ZERO,
    )
    .unwrap();
    runtime.step(0.1);
    app.world_mut().spawn(EmitterRuntimeComponent::new(runtime));
    let cameras = [spawn(app.world_mut(), 2.0), spawn(app.world_mut(), 4.0)];
    let mut render = World::new();
    super::extract_particle_simulation_inputs(app.world_mut(), &mut render);
    extract(app.world_mut(), &mut render);
    let mut inputs = render
        .remove_resource::<super::ParticleGpuSimulationInputs>()
        .unwrap();
    let device = prism_render_driver_null::NullDevice::new_with_capabilities(
        prism_render_driver::DeviceCapabilities {
            backend: prism_render_driver::Backend::Noop,
            features: prism_render_driver::Features::INDIRECT_DRAW,
            limits: prism_render_driver::Limits::desktop(),
        },
    );
    let queue = prism_render_driver_null::NullQueue::new();
    let mut state = super::ParticleGpuState::new(&device, Arc::new(device.clone()), 1, 4).unwrap();
    state.native_views = Some(super::NativeParticleViews {
        requested: render.remove_resource::<ExtractedParticleViews>().unwrap(),
        ..Default::default()
    });
    state
        .prepare_gpu_snapshot(&queue, &super::RenderAppConfig::default(), &mut inputs, 1)
        .unwrap();
    assert_eq!(state.fabric_gpu_views().count(), 2);
    (state, inputs, device, queue, cameras)
}

fn view_graph() -> (
    prism_render_graph::RenderGraph,
    prism_render_graph::TextureHandle,
    prism_render_graph::TextureHandle,
) {
    use prism_render_driver::{Extent3d, TextureFormat};
    use prism_render_graph::{PassFlags, SizeClass, TextureDesc};

    let mut graph = prism_render_graph::RenderGraph::new(Extent3d::new_2d(640, 360));
    let mut attachments = None;
    graph.add_raster_pass("native particle test clear", PassFlags::SIDE_EFFECT, |b| {
        let color = b.create_texture(
            "color",
            TextureDesc::color(TextureFormat::Rgba16Float)
                .with_size(SizeClass::absolute_2d(640, 360)),
        );
        let depth = b.create_texture(
            "depth",
            TextureDesc::depth(TextureFormat::Depth32Float)
                .with_size(SizeClass::absolute_2d(640, 360)),
        );
        attachments = Some((b.color_attachment(color), b.depth_attachment(depth)));
        |_| {}
    });
    let (color, depth) = attachments.unwrap();
    (graph, color, depth)
}

#[test]
fn two_views_share_one_graph_bridge_and_pin_distinct_renderers_until_release() {
    use super::super::ParticleGraphBridges;
    use std::sync::Arc;

    let (state, _, device, _, cameras) = native_particle_fixture();
    let views = &state.native_views.as_ref().unwrap().active;
    let renderers = cameras.map(|camera| Arc::downgrade(&views[&camera].renderer));
    let core = Arc::downgrade(&state.core_lease);
    let (mut graph, color, depth) = view_graph();
    let (color, depth) = state
        .append_view_gpu_to_graph(cameras[0], &mut graph, color, depth)
        .unwrap();
    let key = Arc::as_ptr(&state.core_lease) as usize;
    let first_bridge = graph.blackboard().get::<ParticleGraphBridges>().unwrap().0[&key].clone();
    state
        .append_view_gpu_to_graph(cameras[1], &mut graph, color, depth)
        .unwrap();
    let bridges = &graph.blackboard().get::<ParticleGraphBridges>().unwrap().0;
    assert_eq!(bridges.len(), 1);
    assert_eq!(bridges[&key].renderer_input, first_bridge.renderer_input);
    assert_eq!(
        bridges[&key].renderer_input_count,
        first_bridge.renderer_input_count
    );
    assert_eq!(
        bridges[&key].emitter_route_table,
        first_bridge.emitter_route_table
    );
    assert_eq!(state.core_lease.pending.lock().unwrap().len(), 1);
    assert!(!std::ptr::eq(
        views[&cameras[0]].renderer.as_ref(),
        views[&cameras[1]].renderer.as_ref()
    ));
    let recorded = graph.record(&device).unwrap();
    for expected in [
        "particle-simulation-renderer-bridge-clear",
        "particle-simulation-renderer-bridge-scatter",
    ] {
        assert_eq!(recorded.commands().passes.iter().filter(|pass| {
            matches!(pass, prism_render_driver::Pass::Compute { label, .. } if label.as_deref() == Some(expected))
        }).count(), 1, "{expected} must run once for the entire graph");
    }
    state.destroy();
    assert!(core.upgrade().is_some());
    assert!(renderers
        .iter()
        .all(|renderer| renderer.upgrade().is_some()));
    // These commands were never submitted, so cancellation needs no GPU wait.
    recorded.release(&device);
    assert!(core.upgrade().is_none());
    assert!(renderers
        .iter()
        .all(|renderer| renderer.upgrade().is_none()));
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn appended_graph_blocks_prepare_cancel_and_submit_each_permit_retry() {
    use prism_render_driver::RenderQueue;

    let (mut state, mut inputs, device, queue, cameras) = native_particle_fixture();
    let config = super::RenderAppConfig::default();
    let (mut graph, color, depth) = view_graph();
    state
        .append_view_gpu_to_graph(cameras[0], &mut graph, color, depth)
        .unwrap();
    assert_eq!(
        state.prepare_gpu_snapshot(&queue, &config, &mut inputs, 2),
        Err(super::ParticleGpuError::PendingGraphSubmission)
    );
    drop(graph);
    state
        .prepare_gpu_snapshot(&queue, &config, &mut inputs, 2)
        .unwrap();
    let (mut graph, color, depth) = view_graph();
    state
        .append_view_gpu_to_graph(cameras[0], &mut graph, color, depth)
        .unwrap();
    let token = graph.submission_token();
    let recorded = graph.record(&device).unwrap();
    assert_eq!(
        state.prepare_gpu_snapshot(&queue, &config, &mut inputs, 3),
        Err(super::ParticleGpuError::PendingGraphSubmission)
    );
    queue.submit(core::slice::from_ref(recorded.commands()));
    recorded.allocations().mark_submitted();
    assert!(token.upgrade().unwrap().is_submitted());
    state
        .prepare_gpu_snapshot(&queue, &config, &mut inputs, 3)
        .unwrap();
    assert!(
        token.upgrade().is_some(),
        "prepare must not need GPU-owner retirement"
    );
    recorded.release(&device);
    state.destroy();
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn lost_device_graph_pins_outlive_state_but_skip_stale_native_destruction() {
    use std::sync::Arc;

    let (state, _, device, _, cameras) = native_particle_fixture();
    let renderer =
        Arc::downgrade(&state.native_views.as_ref().unwrap().active[&cameras[0]].renderer);
    let core = Arc::downgrade(&state.core_lease);
    let (mut graph, color, depth) = view_graph();
    state
        .append_view_gpu_to_graph(cameras[0], &mut graph, color, depth)
        .unwrap();
    let token = graph.submission_token();
    let before_loss = device.live_resource_count();
    state.abandon();
    state.destroy();
    assert!(core.upgrade().is_some());
    assert!(renderer.upgrade().is_some());
    assert_eq!(device.live_resource_count(), before_loss);
    drop(graph);
    assert!(token.upgrade().is_none());
    assert!(core.upgrade().is_none());
    assert!(renderer.upgrade().is_none());
    assert_eq!(
        device.live_resource_count(),
        before_loss,
        "abandoned renderer/core must not destroy invalidated device handles"
    );
    // NullDevice owns these diagnostic placeholders; its final drop reclaims
    // them, modelling backend teardown rather than explicit native destruction.
}
