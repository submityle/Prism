use super::*;
use prism_render_architecture::abi::GenerationalHandle;
use prism_render_visibility::{GpuViewRecord, ViewFlags};

fn view(index: u32, generation: u32) -> ExtractedVisibilityView {
    let camera = Entity::from_bits((u64::from(generation) << 32) | u64::from(index)).unwrap();
    let identity = prism_math::Mat4::IDENTITY;
    let clip = [
        identity.x_axis.to_array(),
        identity.y_axis.to_array(),
        identity.z_axis.to_array(),
        identity.w_axis.to_array(),
    ];
    let surface = SurfaceView {
        camera,
        target: prism_camera::RenderTarget::PrimaryWindow,
        clear: prism_camera::ClearMode::ColorAndDepth,
        order: 0,
        clip_from_world: clip,
        view_position: [0.0; 3],
        previous_clip_from_world: clip,
        viewport: [index, 0, 8, 8],
        history_epoch: 1,
        history_valid: false,
        resolution_scale: 1.0,
        history_frames: 0,
        exposure_stops: 0.0,
    };
    ExtractedVisibilityView {
        camera,
        surface,
        view: GpuViewRecord {
            handle: GenerationalHandle::new(index, generation),
            clip_from_world: clip,
            previous_clip_from_world: clip,
            world_position: [0.0; 3],
            lod_scale: 1.0,
            viewport: surface.viewport,
            frustum_planes: [[0.0, 0.0, 0.0, 1.0]; 6],
            layer_mask: 1,
            flags: ViewFlags::REVERSE_Z,
            history_epoch: 1,
        },
        work: Vec::new(),
    }
}

#[test]
fn admission_orders_full_camera_identity_and_retains_legal_empty_views() {
    let a = view(2, 1);
    let b = view(1, 9);
    let c = view(1, 2);
    let mut frame = SurfaceViewQueues::pending(10, 3);
    let accepted = frame.admit([&a, &b, &c], [&b.surface, &c.surface, &a.surface]);
    assert_eq!(
        accepted.iter().map(|v| v.camera).collect::<Vec<_>>(),
        [c.camera, b.camera, a.camera],
        "order is index then generation, not packed Entity bits or input traversal"
    );
    assert!(accepted.iter().all(|v| v.work.is_empty()));
    assert!(frame.rejections().is_empty());
    frame.publish(
        accepted
            .iter()
            .enumerate()
            .map(|(slot, v)| SurfaceViewQueue {
                surface: v.surface,
                frame_slot: slot as u32,
                queues: RenderQueues::new(),
            })
            .collect(),
    );
    assert!(frame.is_ready());
    assert_eq!(frame.len(), 3);
    assert_eq!(
        frame.iter().map(|v| v.frame_slot).collect::<Vec<_>>(),
        [0, 1, 2]
    );
    assert_eq!(frame.get(b.camera).unwrap().frame_slot, 1);
    assert!(frame.get(view(1, 1).camera).is_none());
    assert_eq!((frame.frame_index, frame.device_generation), (10, 3));
}

#[test]
fn admission_rejects_only_bad_camera_and_never_pairs_recycled_indices() {
    let valid = view(0, 1);
    let stale = view(1, 1);
    let replacement = view(1, 2);
    let mismatch = view(2, 1);
    let mut different = mismatch.surface;
    different.clip_from_world[3][0] = 0.5;
    let mut frame = SurfaceViewQueues::pending(11, 3);
    let accepted = frame.admit(
        [&mismatch, &stale, &valid],
        [&different, &replacement.surface, &valid.surface],
    );
    assert_eq!(accepted.len(), 1);
    assert_eq!(accepted[0].camera, valid.camera);
    assert_eq!(
        frame.rejections(),
        [
            SurfaceViewQueueRejection {
                camera: stale.camera,
                reason: SurfaceViewQueueRejectionReason::MissingSurfaceView,
            },
            SurfaceViewQueueRejection {
                camera: replacement.camera,
                reason: SurfaceViewQueueRejectionReason::MissingVisibilityView,
            },
            SurfaceViewQueueRejection {
                camera: mismatch.camera,
                reason: SurfaceViewQueueRejectionReason::SurfaceSnapshotMismatch,
            },
        ]
    );
}

#[test]
fn batch_failure_removal_and_retry_cannot_publish_previous_queues() {
    let a = view(0, 1);
    let mut frame = SurfaceViewQueues::pending(12, 3);
    frame.publish(vec![SurfaceViewQueue {
        surface: a.surface,
        frame_slot: 0,
        queues: RenderQueues::new(),
    }]);
    frame.fail(SurfaceViewQueueError::Capacity);
    assert!(!frame.is_ready());
    assert!(frame.is_empty());
    assert_eq!(frame.error(), Some(SurfaceViewQueueError::Capacity));

    let accepted = frame.admit([&a], [&a.surface]);
    assert_eq!(accepted.len(), 1);
    assert_eq!(frame.error(), None);
    assert!(
        !frame.is_ready(),
        "retry still requires preflight and queue build"
    );
    frame.publish(Vec::new());
    assert!(frame.is_ready(), "zero cameras is a valid completed batch");
    assert!(frame.is_empty());
    frame.clear();
    assert!(!frame.is_ready());
    assert_eq!(frame.error(), None);
}
