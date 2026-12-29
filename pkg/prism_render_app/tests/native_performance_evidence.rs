//! Bounded native CPU latency evidence.
//!
//! These tests exercise the public render-app statistics surface without a
//! Bevy, SceneRhi, or GPU dependency. GPU timestamp fields stay unavailable
//! until the native RHI supplies real timestamp-query results.
#![forbid(unsafe_code)]

use std::time::Duration;

use prism_app::App;
use prism_math::{Frustum, Mat4, Plane, Vec3};
use prism_render_app::prelude::{PrismRenderPlugin, RenderApp, RenderAppConfig};
use prism_render_app::visibility::{PrismCamera, PrismFrustum, PrismVisibilityPlugin};
use prism_render_app::RenderFrameStats;
use prism_render_driver_null::NullInstance;
use prism_transform::GlobalTransform;

const EXTENT: prism_render_driver::Extent3d = prism_render_driver::Extent3d::new_2d(8, 8);

fn broad_frustum() -> PrismFrustum {
    PrismFrustum(Frustum::from_planes([
        Plane::new(Vec3::X, 10.0),
        Plane::new(-Vec3::X, 10.0),
        Plane::new(Vec3::Y, 10.0),
        Plane::new(-Vec3::Y, 10.0),
        Plane::new(Vec3::Z, 10.0),
        Plane::new(-Vec3::Z, 10.0),
    ]))
}

fn native_null_app() -> App {
    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(
        NullInstance::new(),
        RenderAppConfig::new(EXTENT),
    ));
    app.add_plugins(PrismVisibilityPlugin);
    app.world_mut().spawn((
        PrismCamera::new(Mat4::IDENTITY, [0, 0, EXTENT.width, EXTENT.height]),
        broad_frustum(),
        GlobalTransform::IDENTITY,
    ));
    app
}

#[test]
fn percentile_math_is_reproducible_nearest_rank_values() {
    let mut stats = RenderFrameStats::default();
    for milliseconds in 1..=100u64 {
        let latency = Duration::from_millis(milliseconds);
        stats.record_native_latency(
            milliseconds,
            Some(latency),
            Some(latency),
            Some(latency),
            Some(latency),
        );
    }

    let latency = stats.native_latency_stats();
    for aggregate in [
        latency.cpu_wall,
        latency.cpu_record,
        latency.cpu_submit,
        latency.cpu_completion,
    ] {
        assert_eq!(aggregate.sample_count, 100);
        assert_eq!(aggregate.p50, Duration::from_millis(50));
        assert_eq!(aggregate.p95, Duration::from_millis(95));
        assert_eq!(aggregate.p99, Duration::from_millis(99));
    }
    assert_eq!(latency.cpu_wall.p95_ms(), 95.0);
}

#[test]
fn native_app_updates_feed_cpu_percentiles_from_actual_frame_records() {
    let mut app = native_null_app();
    for _ in 0..8 {
        app.update();
    }

    let render = app.get_sub_app(RenderApp).expect("native render sub-app");
    let stats = render.world.resource::<RenderFrameStats>();
    let latency = stats.native_latency_stats();

    assert_eq!(latency.cpu_wall.sample_count, 8);
    assert_eq!(stats.native_latency_window.total_recorded(), 8);
    assert!(
        stats.frames_submitted > 0,
        "native graph never reached submit"
    );
    assert!(
        latency.cpu_record.sample_count > 0,
        "submitted native frames have no CPU record samples"
    );
    assert!(
        latency.cpu_submit.sample_count > 0,
        "submitted native frames have no CPU submit samples"
    );
    assert!(latency.cpu_wall.p50 > Duration::ZERO);
    assert!(latency.cpu_wall.p50 <= latency.cpu_wall.p95);
    assert!(latency.cpu_wall.p95 <= latency.cpu_wall.p99);
    assert_eq!(latency.cpu_completion.sample_count, 0);
    assert_eq!(stats.latest_gpu_time_ms, None);
    assert_eq!(stats.gpu_resident_bytes, None);
}

#[test]
fn missing_completion_and_gpu_timestamps_are_not_reported_as_zero() {
    let mut stats = RenderFrameStats::default();
    stats.record_native_latency(
        7,
        Some(Duration::from_millis(12)),
        Some(Duration::from_millis(3)),
        Some(Duration::from_millis(1)),
        None,
    );

    let latency = stats.native_latency_stats();
    assert_eq!(latency.cpu_wall.sample_count, 1);
    assert_eq!(latency.cpu_record.sample_count, 1);
    assert_eq!(latency.cpu_submit.sample_count, 1);
    assert_eq!(latency.cpu_completion.sample_count, 0);
    assert_eq!(latency.cpu_completion.p95, Duration::ZERO);
    assert_eq!(stats.latest_gpu_time_ms, None);
    assert_eq!(stats.gpu_resident_bytes, None);
}
