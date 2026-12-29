//! The real Native material response must be invariant under camera rebasing.

use super::*;
use prism_camera::{CameraIntent, CameraPose, OrthographicProjection, Projection};
use prism_camera_ecs::{CameraBundle, CameraIntentComponent, CameraPlugin, CameraPoseComponent};
use prism_math::DVec3;

fn frame(app: &mut App) -> (Vec<[f32; 4]>, Vec<[f32; 16]>) {
    app.update();
    native_receiver_projection::projection_wait(app);
    // Publication may consume the cold first frame. Always observe the same
    // completed default graph after the real material/target have become ready.
    app.update();
    native_receiver_projection::projection_wait(app);
    let render = app.get_sub_app(RenderApp).unwrap();
    let execution = render.world.resource::<NativeFrameExecution>();
    assert!(
        matches!(
            execution.phase(),
            NativeFramePhase::Submitted | NativeFramePhase::Completed
        ),
        "{:?}",
        execution.failure(),
    );
    assert_eq!(execution.submissions(), 1);
    let (key, target) = target_snapshot(app);
    let queue = native_receiver_projection::projection_queue(app);
    let hdr = queue
        .read_texture_rgba16f(target.texture(), key.width, key.height)
        .unwrap();
    (hdr, response_readback(queue, target))
}

/// No seeded GBuffer or manual composite: CameraPlugin publishes a real
/// origin-relative view and the default App renders a fully populated OpenPBR
/// surface. Only its coordinate origin changes between submissions.
#[test]
fn native_main_world_openpbr_response_is_invariant_under_camera_origin_rebase() {
    let Some((gate, instance)) = require_adapter() else {
        return;
    };
    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(
        instance,
        RenderAppConfig::new(rhi::Extent3d::new_2d(INITIAL_WIDTH, INITIAL_HEIGHT)),
    ));
    app.add_plugins(PrismVisibilityPlugin);
    scene_fixture_with_surface(
        &mut app,
        ShadingPlan::single_builtin(BuiltinProgram::Lit),
        MaterialExecutionTables::builtin(),
        DynamicChannels::NONE,
        None,
        full_openpbr_surface(),
        full_openpbr_closure_mask(),
    );
    app.add_plugins(CameraPlugin::new([INITIAL_WIDTH, INITIAL_HEIGHT]));
    let camera = app.world_mut().spawn(CameraBundle {
        intent: CameraIntentComponent(CameraIntent {
            jitter: prism_camera::JitterSequence::Off,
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
            position: DVec3::new(0.0, 0.0, 2.0),
            ..Default::default()
        }),
        ..Default::default()
    });
    gate.release(&native_receiver_projection::projection_queue(&app).inner);
    let (baseline, baseline_response) = frame(&mut app);
    assert_eq!(baseline.len(), (INITIAL_WIDTH * INITIAL_HEIGHT) as usize);
    let covered = baseline.iter().filter(|pixel| pixel[3] > 0.0).count();
    assert_eq!(
        covered, 16,
        "the same real quad must produce visible material output"
    );
    assert!(baseline.iter().any(|pixel| pixel[0] > 0.01));

    for origin in [
        DVec3::new(64.0, -32.0, 16.0),
        DVec3::new(-32.0, 64.0, -16.0),
        DVec3::ZERO,
    ] {
        app.world_mut()
            .get_mut::<CameraPoseComponent>(camera)
            .unwrap()
            .0
            .world_origin = origin;
        let (hdr, response) = frame(&mut app);
        for (pixel, (actual, expected)) in hdr.iter().zip(&baseline).enumerate() {
            for channel in 0..4 {
                assert!((actual[channel] - expected[channel]).abs() <= 0.004,
                    "origin {origin:?}, HDR pixel {pixel}, channel {channel}: {actual:?} != {expected:?}");
            }
        }
        for (pixel, (actual, expected)) in response.iter().zip(&baseline_response).enumerate() {
            for channel in 0..16 {
                assert!((actual[channel] - expected[channel]).abs() <= 0.004,
                    "origin {origin:?}, response pixel {pixel}, channel {channel}: {actual:?} != {expected:?}");
            }
        }
    }
}
