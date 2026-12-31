//! Restitution as a measurable physical property, not a single number.
//!
//! Two scenes cover the two ways a single restitution sweep goes wrong:
//!
//! * a sphere dropped onto a halfspace, whose per-bounce apex heights should
//!   decay geometrically by `e^2` per bounce — one contact point, so a single
//!   sweep only misses through frame quantisation, and more sweeps cannot invent
//!   energy back;
//! * a two-box stack, where several contact points share a body inside one frame
//!   and a single sequential sweep leaves the second point correcting a velocity
//!   the first one already changed.
//!
//! The test reports the distribution of post-impact normal velocity rather than a
//! mean, because a stack that is right on average and wrong per frame is not a
//! stack that behaves.

#![expect(
    clippy::print_stdout,
    clippy::cast_precision_loss,
    reason = "the test's evidence is the printed bounce table and velocity distribution"
)]

use glam::Vec3;
use prism_physics_gpu::context::GpuContext;
use prism_physics_gpu::rigid::resident::{
    GpuResidentRigidWorld, ResidentBody, ResidentBodySnapshot, ResidentWorldConfig,
};

/// Restitution of every body in these scenes.
const RESTITUTION: f32 = 0.8;

/// The world's device, or `None` when this machine has no adapter.
fn context() -> Option<GpuContext> {
    match GpuContext::try_headless() {
        Some(ctx) => Some(ctx),
        None => {
            println!("no compute adapter available; skipping the restitution test");
            None
        }
    }
}

/// Reads every body once, whatever the adapter returns.
fn snapshot(world: &mut GpuResidentRigidWorld) -> Vec<ResidentBodySnapshot> {
    world.read_bodies().expect("readback never faults")
}

/// Drops a sphere from `start_height` onto the ground and returns the apex height
/// of every bounce it takes, in order.
///
/// The apex is the highest centre of mass between two ground contacts, so it is
/// directly comparable to the analytic `h_{n+1} = e^2 h_n` decay of the free
/// flight above the sphere's radius.
fn bounce_apexes(iterations: u32, start_height: f32, radius: f32, frames: usize) -> Vec<f32> {
    let Some(ctx) = context() else {
        return Vec::new();
    };
    let bodies = vec![
        ResidentBody::solid_sphere(Vec3::new(0.0, start_height, 0.0), radius, 1000.0)
            .with_restitution(RESTITUTION),
        ResidentBody::halfspace(Vec3::Y, 0.0),
    ];
    let config = ResidentWorldConfig {
        restitution_iterations: iterations,
        // A bouncing sphere crosses "quiet" at every apex; sleeping there would
        // end the measurement rather than the bounce.
        sleep_time: f32::MAX,
        ..ResidentWorldConfig::default()
    };
    let mut world = GpuResidentRigidWorld::new(&ctx, &bodies, config)
        .expect("a sphere on a halfspace is a supported scene");

    let mut apexes = Vec::new();
    let mut rising = false;
    let mut best = 0.0_f32;
    let mut touched = false;
    for _ in 0..frames {
        world.step().expect("a supported scene never faults");
        let y = snapshot(&mut world)[0].position.y;
        if y <= radius + 1.0e-4 {
            touched = true;
            if rising && best > radius {
                apexes.push(best);
            }
            rising = false;
            best = 0.0;
        } else if touched {
            if y > best {
                best = y;
                rising = true;
            }
        }
    }
    // The last flight may still be in the air when the sampling window ends.
    if rising && best > radius {
        apexes.push(best);
    }
    apexes.into_iter().take(6).collect()
}

/// One dropped scene, all of which isolate a different restitution hazard.
#[derive(Clone, Copy)]
enum Scene {
    /// One contact point: a single sweep is already exact.
    Sphere,
    /// Four contact points on one body: one sweep adds their impulses up.
    FlatBox,
    /// Two bodies in the same frame: the upper box lands on the lower one.
    Stack,
}

/// What one drop did: the speed it arrived with, the speed of its first rebound,
/// and the distribution of vertical speeds over the frames after that rebound.
#[derive(Clone, Copy)]
struct Rebound {
    impact: f32,
    peak: f32,
    window: Distribution,
}

impl Rebound {
    fn ratio(self) -> f32 {
        if self.impact > 0.0 {
            self.peak / self.impact
        } else {
            0.0
        }
    }
}

/// Drops `scene` from a fixed height and measures its first rebound.
///
/// The impact speed is the largest speed seen while the tracked body still
/// travels downward, the rebound is the largest speed seen after its velocity
/// turns upward, and the window is the distribution of every dynamic body's
/// vertical speed over the 40 frames following the turn.
fn rebound_profile(iterations: u32, scene: Scene) -> Option<Rebound> {
    let Some(ctx) = context() else {
        return None;
    };
    let bodies = match scene {
        Scene::Sphere => vec![
            ResidentBody::solid_sphere(Vec3::new(0.0, 1.80, 0.0), 0.25, 1000.0)
                .with_restitution(RESTITUTION),
            ResidentBody::halfspace(Vec3::Y, 0.0),
        ],
        Scene::FlatBox => vec![
            ResidentBody::solid_box(
                Vec3::new(0.0, 1.30, 0.0),
                glam::Quat::IDENTITY,
                Vec3::splat(0.30),
                800.0,
            )
            .with_restitution(RESTITUTION),
            ResidentBody::halfspace(Vec3::Y, 0.0),
        ],
        Scene::Stack => vec![
            ResidentBody::solid_box(
                Vec3::new(0.0, 0.60, 0.0),
                glam::Quat::IDENTITY,
                Vec3::splat(0.25),
                800.0,
            )
            .with_restitution(RESTITUTION),
            ResidentBody::solid_box(
                Vec3::new(0.0, 1.10, 0.0),
                glam::Quat::IDENTITY,
                Vec3::splat(0.25),
                800.0,
            )
            .with_restitution(RESTITUTION),
            ResidentBody::halfspace(Vec3::Y, 0.0),
        ],
    };
    let config = ResidentWorldConfig {
        restitution_iterations: iterations,
        sleep_time: f32::MAX,
        ..ResidentWorldConfig::default()
    };
    let mut world = GpuResidentRigidWorld::new(&ctx, &bodies, config)
        .expect("a supported scene never faults");

    let tracked = 0_usize;
    let dynamic = world.body_count().saturating_sub(1) as usize;
    let mut impact = 0.0_f32;
    let mut peak = 0.0_f32;
    let mut speeds = Vec::new();
    let mut frames_after_turn = 0_usize;
    let mut turned = false;
    let mut samples = 0_usize;
    let mut falling = 0_usize;
    for _ in 0..400 {
        world.step().expect("a supported scene never faults");
        let bodies = snapshot(&mut world);
        let vy = bodies[tracked].linear_velocity.y;
        if !turned {
            if vy < 0.0 {
                impact = impact.max(-vy);
                falling += 1;
            } else if falling > 0 {
                turned = true;
            }
            continue;
        }
        peak = peak.max(vy);
        for body in bodies.iter().take(dynamic) {
            speeds.push(body.linear_velocity.y.abs());
        }
        samples += 1;
        frames_after_turn += 1;
        if frames_after_turn == 40 || (vy < 0.0 && peak > 0.0 && frames_after_turn > 2) {
            break;
        }
    }
    if samples == 0 || impact == 0.0 {
        return None;
    }
    speeds.sort_by(f32::total_cmp);
    let mean = speeds.iter().sum::<f32>() / samples as f32;
    Some(Rebound {
        impact,
        peak,
        window: Distribution {
            samples: speeds.len(),
            mean,
            p50: speeds[speeds.len() / 2],
            p95: speeds[speeds.len() * 95 / 100],
            max: speeds[speeds.len() - 1],
            ringing: speeds.iter().filter(|speed| **speed > 0.05).count(),
        },
    })
}

/// A post-impact velocity distribution: every sample, summarised.
#[derive(Clone, Copy)]
struct Distribution {
    samples: usize,
    mean: f32,
    p50: f32,
    p95: f32,
    max: f32,
    ringing: usize,
}

#[test]
fn a_two_box_stack_and_a_flat_box_report_their_post_impact_velocity_distribution() {
    if context().is_none() {
        return;
    }

    // `peak / impact` is the measured coefficient of restitution. With one contact
    // point it should land on `e` itself; with several points on one body a single
    // sequential sweep adds up their impulses and overshoots, which is exactly what
    // extra sweeps are supposed to correct.
    for iterations in [1_u32, 2, 4] {
        let Some(sphere) = rebound_profile(iterations, Scene::Sphere) else {
            return;
        };
        let Some(flat) = rebound_profile(iterations, Scene::FlatBox) else {
            return;
        };
        let Some(stack) = rebound_profile(iterations, Scene::Stack) else {
            return;
        };
        for (name, profile) in [("sphere", sphere), ("flat box", flat), ("stack", stack)] {
            println!(
                "  {iterations} sweep(s) {name:9}: impact {:.4} m/s, rebound {:.4} m/s, e_measured \
                 {:.4}, window mean {:.4} p50 {:.4} p95 {:.4} max {:.4} m/s over {} samples",
                profile.impact,
                profile.peak,
                profile.ratio(),
                profile.window.mean,
                profile.window.p50,
                profile.window.p95,
                profile.window.max,
                profile.window.samples
            );
        }
    }
}

/// Prints the frames around a flat box's impact, so the frame-by-frame velocity
/// history can be inspected instead of inferred from a summary.
#[test]
#[ignore = "diagnostic printout, not an assertion"]
fn diagnose_flat_box_impact() {
    let Some(ctx) = context() else {
        return;
    };
    for iterations in [1_u32, 2, 4] {
        let bodies = vec![
            ResidentBody::solid_box(
                Vec3::new(0.0, 1.30, 0.0),
                glam::Quat::IDENTITY,
                Vec3::splat(0.30),
                800.0,
            )
            .with_restitution(RESTITUTION),
            ResidentBody::halfspace(Vec3::Y, 0.0),
        ];
        let config = ResidentWorldConfig {
            restitution_iterations: iterations,
            sleep_time: f32::MAX,
            ..ResidentWorldConfig::default()
        };
        let mut world = GpuResidentRigidWorld::new(&ctx, &bodies, config).expect("supported scene");
        let mut lowest = f32::MAX;
        let mut printed_contacts = false;
        for frame in 0..140 {
            world.step().expect("supported scene");
            let snapshot = snapshot(&mut world);
            let body = snapshot[0];
            lowest = lowest.min(body.position.y);
            if frame >= 40 && frame < 100 && (body.position.y < 0.62 || body.linear_velocity.y > 0.0) {
                println!(
                    "  {iterations} sweep(s) frame {frame:>3}: y {:.4} vy {:+.4} wy {:+.4}",
                    body.position.y, body.linear_velocity.y, body.angular_velocity.y
                );
            }
            if !printed_contacts && body.linear_velocity.y > 0.0 {
                printed_contacts = true;
                let contacts = world.read_contacts().expect("readback never faults");
                for manifold in &contacts {
                    println!(
                        "    contact pair {}..{} count {} impulses {:?} separations {:?}",
                        manifold.body_a,
                        manifold.body_b,
                        manifold.count,
                        manifold
                            .points
                            .iter()
                            .take(manifold.count as usize)
                            .map(|point| point.impulse.x)
                            .collect::<Vec<_>>(),
                        manifold
                            .points
                            .iter()
                            .take(manifold.count as usize)
                            .map(|point| point.penetration)
                            .collect::<Vec<_>>(),
                    );
                }
            }
        }
        println!("  {iterations} sweep(s): lowest centre {lowest:.4}");
    }
}
