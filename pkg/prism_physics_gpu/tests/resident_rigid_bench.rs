//! Ten-thousand-body frame-time measurement for the resident rigid pipeline.
//!
//! Ignored by default: it is a measurement, not an assertion, and it takes long
//! enough that the default suite should not pay for it. Run with
//!
//! ```text
//! cargo test --offline -p prism_physics_gpu --test resident_rigid_bench -- --ignored --nocapture
//! ```
//!
//! Two scenes are measured, matching the two regimes the CPU core baseline
//! reports: a resting grid (bodies asleep on the ground, the sleep path is
//! exercised) and an awake grid (bodies falling and colliding every frame).
//!
//! Each measured frame is followed by a device poll, so the reported time is a
//! complete frame -- encode, submit and device execution -- not just the host's
//! record time. That poll is a benchmark instrument: the measured loop is the
//! only place in this crate that waits on the device inside a step.


#![expect(
    clippy::print_stdout,
    reason = "this test is a measurement harness: it prints the numbers the operator audits"
)]

use std::time::Instant;

use glam::Vec3;
use prism_physics_gpu::context::GpuContext;
use prism_physics_gpu::rigid::resident::{
    GpuResidentRigidWorld, ResidentBody, ResidentWorldConfig,
};

/// Bodies in the measured scene, excluding the ground.
const BODIES: usize = 10_000;

/// Frames discarded before measuring, to reach a steady state.
const WARMUP: usize = 60;

/// Frames measured.
const FRAMES: usize = 200;

/// A resting grid: every sphere sits on the ground a hair above contact.
fn resting_bodies() -> Vec<ResidentBody> {
    let mut bodies = Vec::with_capacity(BODIES + 1);
    let side = 100_usize;
    let spacing = 1.05_f32;
    for index in 0..BODIES {
        let x = (index % side) as f32 * spacing;
        let z = (index / side) as f32 * spacing;
        bodies.push(ResidentBody::solid_sphere(
            Vec3::new(x, 0.5, z),
            0.5,
            1000.0,
        ));
    }
    bodies.push(ResidentBody::halfspace(Vec3::Y, 0.0));
    bodies
}

/// An awake grid: two stacked layers with staggered heights, so every body is
/// moving or in contact for the whole measured window.
fn awake_bodies() -> Vec<ResidentBody> {
    let mut bodies = Vec::with_capacity(BODIES + 1);
    let side = 100_usize;
    let spacing = 1.05_f32;
    for index in 0..BODIES {
        let x = (index % side) as f32 * spacing;
        let z = (index / side) as f32 * spacing;
        let layer = index / (BODIES / 2);
        let height = if layer == 0 { 1.2 } else { 2.6 };
        bodies.push(ResidentBody::solid_sphere(
            Vec3::new(x, height, z),
            0.5,
            1000.0,
        ));
    }
    bodies.push(ResidentBody::halfspace(Vec3::Y, 0.0));
    bodies
}

/// Mean, P50, P95 and P99 of `samples`, in milliseconds.
fn percentiles(samples: &mut [f64]) -> (f64, f64, f64, f64) {
    samples.sort_by(|a, b| a.partial_cmp(b).expect("finite frame times"));
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let pick = |quantile: f64| {
        let index = ((samples.len() as f64 - 1.0) * quantile).round() as usize;
        samples[index]
    };
    (mean, pick(0.50), pick(0.95), pick(0.99))
}

/// Builds, warms up and measures one scene, printing its frame-time summary.
fn measure(label: &str, ctx: &GpuContext, bodies: &[ResidentBody], config: ResidentWorldConfig) {
    let mut world = GpuResidentRigidWorld::new(ctx, bodies, config).expect("supported scene");
    println!(
        "{label}: {} bodies, pair capacity {}, incidence capacity {}, device bytes {}",
        world.body_count(),
        world.pair_capacity(),
        world.incidence_capacity(),
        world.device_bytes()
    );

    for _ in 0..WARMUP {
        world.step().expect("no fault");
    }
    ctx.wait();

    let mut samples = Vec::with_capacity(FRAMES);
    let mut last_metrics = None;
    for frame in 0..FRAMES {
        let start = Instant::now();
        world.step().expect("no fault");
        ctx.wait();
        samples.push(start.elapsed().as_secs_f64() * 1.0e3);
        if let Some(metrics) = world.poll_metrics() {
            if frame % 50 == 0 {
                println!("{label}: frame {frame} {metrics:?}");
            }
            last_metrics = Some(metrics);
        }
    }

    let (mean, p50, p95, p99) = percentiles(&mut samples);
    println!("{label}: mean {mean:.3} ms, P50 {p50:.3} ms, P95 {p95:.3} ms, P99 {p99:.3} ms");
    if let Some(metrics) = last_metrics {
        println!(
            "{label}: last metrics pairs {} points {} warm_started {} overflow {} unsupported {} \
             (frame {})",
            metrics.pairs,
            metrics.points,
            metrics.warm_started,
            metrics.overflow,
            metrics.unsupported,
            metrics.frame_index
        );
    }
    assert_eq!(
        world.host_sync_count(),
        0,
        "the measured loop must not synchronise"
    );
}

#[test]
#[ignore = "measurement; run explicitly with --ignored --nocapture"]
fn ten_thousand_bodies_frame_time() {
    let Some(ctx) = context() else {
        return;
    };
    println!("adapter: {}", ctx.adapter().get_info().name);

    measure("resting", &ctx, &resting_bodies(), ResidentWorldConfig::default());
    // The awake regime must keep every body awake for the whole window: with
    // the default sleep timer a falling grid is asleep again long before the
    // measured frames end, which would silently turn this into a second
    // sleeping measurement.
    let awake = ResidentWorldConfig {
        sleep_time: f32::MAX,
        ..ResidentWorldConfig::default()
    };
    measure("awake", &ctx, &awake_bodies(), awake);
}

/// The world's device, or `None` when this machine has no adapter.
fn context() -> Option<GpuContext> {
    match GpuContext::try_headless() {
        Some(ctx) => Some(ctx),
        None => {
            println!("no compute adapter available; skipping the resident rigid benchmark");
            None
        }
    }
}
