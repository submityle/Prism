use crate::surface_view_targets::{
    surface_view_render_extent, SurfaceViewOutput, SurfaceViewTargetKey,
};
use crate::systems::resolve_lighting_receiver_view;
use crate::{ReceiverViewRejection, RenderViewport, SurfaceView};
use prism_ecs::prelude::Entity;

fn receiver_camera(index: u32, generation: u32) -> Entity {
    Entity::from_bits((u64::from(generation) << 32) | u64::from(index)).unwrap()
}

fn receiver_surface(camera: Entity) -> SurfaceView {
    let matrix = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    SurfaceView {
        camera,
        target: prism_camera::RenderTarget::PrimaryWindow,
        clear: prism_camera::ClearMode::ColorAndDepth,
        order: 0,
        clip_from_world: matrix,
        view_position: [0.0; 3],
        previous_clip_from_world: matrix,
        viewport: [17, 23, 31, 19],
        history_epoch: 0,
        history_valid: false,
        resolution_scale: 0.375,
        history_frames: 0,
        exposure_stops: 0.0,
    }
}

fn receiver_key(surface: SurfaceView, output: u64) -> SurfaceViewTargetKey {
    SurfaceViewTargetKey::new(
        surface.camera,
        SurfaceViewOutput::Offscreen(output),
        surface_view_render_extent(surface.viewport, surface.resolution_scale),
    )
}

#[test]
fn receiver_view_without_eligible_targets_rejects_without_lookup() {
    let error = resolve_lighting_receiver_view(None, &[], 41, 7, |_| {
        panic!("empty desired set must never inspect retained targets")
    })
    .err();
    assert_eq!(error, Some(ReceiverViewRejection::NoEligibleView));

    let camera = receiver_camera(1, 2);
    let error = resolve_lighting_receiver_view(Some(camera), &[], 41, 7, |_| {
        panic!("an explicit reference must not fall back to retained targets")
    })
    .err();
    assert_eq!(error, Some(ReceiverViewRejection::MissingCamera(camera)));
}

#[test]
fn receiver_view_unique_camera_uses_scaled_local_extent_and_current_frame() {
    let surface = receiver_surface(receiver_camera(1, 2));
    let key = receiver_key(surface, 0);
    let view = resolve_lighting_receiver_view(None, &[key], 41, 7, |requested| {
        assert_eq!(requested, key);
        Some((surface, key.viewport()))
    })
    .unwrap();
    assert_eq!(view.camera, surface.camera);
    assert_eq!(view.clip_from_world, surface.clip_from_world);
    assert_eq!(view.extent, [12, 8]);
    assert_eq!(view.frame_index, 41);
    assert_eq!(view.device_generation, 7);
}

#[test]
fn receiver_view_ambiguous_cameras_require_an_explicit_generational_reference() {
    let a = receiver_surface(receiver_camera(1, 2));
    let b = receiver_surface(receiver_camera(1, 3));
    let keys = [receiver_key(a, 0), receiver_key(b, 1)];
    let error = resolve_lighting_receiver_view(None, &keys, 41, 7, |_| {
        panic!("camera ambiguity must be rejected before target lookup")
    })
    .err();
    assert_eq!(error, Some(ReceiverViewRejection::AmbiguousCameras));
    let view = resolve_lighting_receiver_view(Some(b.camera), &keys, 41, 7, |key| {
        assert_eq!(key.camera, b.camera);
        Some((b, key.viewport()))
    })
    .unwrap();
    assert_eq!(view.camera, b.camera);

    let missing = receiver_camera(1, 4);
    let error = resolve_lighting_receiver_view(Some(missing), &keys, 41, 7, |_| {
        panic!("a recycled entity index must not select another generation")
    })
    .err();
    assert_eq!(error, Some(ReceiverViewRejection::MissingCamera(missing)));
}

#[test]
fn receiver_view_same_camera_outputs_merge_only_identical_matrix_and_extent() {
    let surface = receiver_surface(receiver_camera(1, 2));
    let keys = [receiver_key(surface, 0), receiver_key(surface, 1)];
    let mut lookups = 0;
    let view = resolve_lighting_receiver_view(None, &keys, 41, 7, |key| {
        lookups += 1;
        Some((surface, key.viewport()))
    })
    .unwrap();
    assert_eq!(lookups, 2);
    assert_eq!(view.extent, [12, 8]);

    let error = resolve_lighting_receiver_view(None, &keys, 41, 7, |key| {
        let mut snapshot = surface;
        if key.output == SurfaceViewOutput::Offscreen(1) {
            snapshot.clip_from_world[3][0] = 0.25;
        }
        Some((snapshot, key.viewport()))
    })
    .err();
    assert_eq!(
        error,
        Some(ReceiverViewRejection::AmbiguousTargets(surface.camera))
    );

    let mut resized = keys[1];
    resized.width += 1;
    let error = resolve_lighting_receiver_view(None, &[keys[0], resized], 41, 7, |key| {
        Some((surface, key.viewport()))
    })
    .err();
    assert_eq!(
        error,
        Some(ReceiverViewRejection::AmbiguousTargets(surface.camera))
    );
}

#[test]
fn receiver_view_rejects_unavailable_or_stale_target_without_partial_success() {
    let surface = receiver_surface(receiver_camera(1, 2));
    let keys = [receiver_key(surface, 0), receiver_key(surface, 1)];
    let error = resolve_lighting_receiver_view(None, &keys, 41, 7, |key| {
        (key.output == SurfaceViewOutput::Offscreen(0)).then_some((surface, key.viewport()))
    })
    .err();
    assert_eq!(
        error,
        Some(ReceiverViewRejection::TargetUnavailable(surface.camera))
    );
    let error = resolve_lighting_receiver_view(None, &keys, 41, 7, |_| {
        Some((surface, RenderViewport::new(31, 19)))
    })
    .err();
    assert_eq!(
        error,
        Some(ReceiverViewRejection::TargetUnavailable(surface.camera))
    );
}

#[test]
fn receiver_view_rejects_invalid_surface_or_empty_actual_extent() {
    let surface = receiver_surface(receiver_camera(1, 2));
    let key = receiver_key(surface, 0);
    for lane in 0..16 {
        let mut invalid = surface;
        invalid.clip_from_world[lane / 4][lane % 4] = f32::NAN;
        let error = resolve_lighting_receiver_view(None, &[key], 41, 7, |_| {
            Some((invalid, key.viewport()))
        })
        .err();
        assert_eq!(error, Some(ReceiverViewRejection::InvalidView));
    }
    let error = resolve_lighting_receiver_view(None, &[key], 41, 7, |_| {
        Some((surface, RenderViewport::new(0, 8)))
    })
    .err();
    assert_eq!(error, Some(ReceiverViewRejection::InvalidView));

    let mut wrong_camera = surface;
    wrong_camera.camera = receiver_camera(1, 3);
    let error = resolve_lighting_receiver_view(None, &[key], 41, 7, |_| {
        Some((wrong_camera, key.viewport()))
    })
    .err();
    assert_eq!(error, Some(ReceiverViewRejection::InvalidView));
}
