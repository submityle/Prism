//! Published camera pose and Surface GBuffer must use the same world space.

use super::*;
use prism_app::{App, Plugin};
use prism_camera::{CameraIntent, CameraPose, OrthographicProjection, Projection};
use prism_camera_ecs::{CameraBundle, CameraIntentComponent, CameraPlugin, CameraPoseComponent};
use prism_math::{DVec3, Vec3};

fn app_with_camera(position: DVec3, origin: DVec3, relative: bool) -> (App, Entity) {
    let mut app = App::new();
    app.add_plugins(CameraPlugin::new([8, 8]));
    let camera = app.world_mut().spawn(CameraBundle {
        intent: CameraIntentComponent(CameraIntent {
            jitter: prism_camera::JitterSequence::Off,
            relative_rendering: relative,
            projection: Projection::Orthographic(OrthographicProjection {
                width: 2.0,
                height: 2.0,
                near: 0.1,
                far: 10.0,
                reverse_z: false,
            }),
            ..Default::default()
        }),
        pose: CameraPoseComponent(CameraPose {
            position,
            world_origin: origin,
            ..Default::default()
        }),
        ..Default::default()
    });
    (app, camera)
}

fn extract(app: &mut App, render: &mut World, camera: Entity) -> SurfaceView {
    app.update();
    let published = app.world().resource::<PublishedViews>();
    assert_eq!(published.len(), 1, "the real camera producer must publish");
    extract_surface_views(app.world_mut(), render);
    let views = render.resource::<ExtractedSurfaceViews>();
    assert!(views.rejections().is_empty(), "{:?}", views.rejections());
    *views.get(camera).expect("accepted published camera")
}

/// Camera intent may rebase its f32 pose; the material-facing position remains
/// absolute, including in the independently derived clip matrix.
#[test]
fn published_pose_and_clip_share_absolute_gbuffer_space() {
    let position = DVec3::new(13.25, -7.5, 2.0);
    for relative in [false, true] {
        for origin in [DVec3::ZERO, DVec3::new(64.0, -32.0, 16.0)] {
            let (mut app, camera) = app_with_camera(position, origin, relative);
            let view = extract(&mut app, &mut World::new(), camera);
            assert_eq!(view.view_position, position.as_vec3().to_array());
            let [x, y, z, w] = view.clip_from_world.map(prism_math::Vec4::from_array);
            let matrix = Mat4::from_cols(x, y, z, w);
            let on_axis = Vec3::new(13.25, -7.5, 0.0).extend(1.0);
            let clip = matrix * on_axis;
            assert!(clip.x.abs() < 1.0e-5 && clip.y.abs() < 1.0e-5, "{clip:?}");
            assert!(clip.z >= 0.0 && clip.z <= clip.w);
        }
    }
}

/// The origin and local pose must be added before f32 narrowing. Here the
/// fractional origin crosses an exact f32 rounding tie only after the sum.
#[test]
fn published_pose_adds_fractional_origin_before_rounding() {
    let origin = DVec3::new(16_777_217.0, -8_388_608.5, 32.125);
    let position = origin + DVec3::new(0.5, -0.25, 2.0);
    let (mut app, camera) = app_with_camera(position, origin, true);
    let view = extract(&mut app, &mut World::new(), camera);
    assert_eq!(view.view_position, position.as_vec3().to_array());
    assert_ne!(
        view.view_position[0],
        origin.as_vec3().x + 0.5,
        "separately rounded origin would lose this camera displacement",
    );
}

/// An origin-only update cannot move the material's physical observer. No
/// origin transform is written back into the camera producer's publication.
#[test]
fn published_rebase_preserves_physical_observer_and_source_pose() {
    let position = DVec3::new(0.25, -0.5, 2.0);
    let (mut app, camera) = app_with_camera(position, DVec3::ZERO, true);
    let mut render = World::new();
    let first = extract(&mut app, &mut render, camera);
    let origin = DVec3::new(64.0, -32.0, 16.0);
    app.world_mut()
        .get_mut::<CameraPoseComponent>(camera)
        .unwrap()
        .0
        .world_origin = origin;
    let rebased = extract(&mut app, &mut render, camera);
    assert_eq!(first.view_position, rebased.view_position);
    assert_eq!(first.clip_from_world, rebased.clip_from_world);
    let published = app
        .world()
        .resource::<PublishedViews>()
        .iter()
        .next()
        .unwrap();
    assert_eq!(
        published.data.world_from_view.translation,
        (position - origin).as_vec3(),
        "surface extraction must leave the immutable producer local",
    );
}
