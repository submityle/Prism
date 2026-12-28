//! M12 cross-layer aero performance rung: N aero bodies in one composed scene
//! (wind + shear + gust + seeded turbulence + fixed wake + trailing wakes +
//! ground effect) for 600 fixed steps, with the per-step cost split into field
//! sample, aero force, and solver buckets.
//!
//! The host-sync column is the load-bearing number: a batched pass costs one
//! synchronization per fixed step no matter how many bodies the scene has.

use std::time::Instant;

use glam::Vec3;
use prism_physics_core::aero::{
    AeroBatchError, AeroBodyConfig, AeroFlowBatch, AeroScene, AeroSurface, CpuFlowBatch, FlowJet,
    GroundEffect, Gust, SampledFlow, SpatialWind, Turbulence, WakeEmitter, WakeSource, WindField,
    WindShear,
};
use prism_physics_core::solver::{Solver, XpbdSolver};
use prism_physics_core::state::body::{BodyDesc, MassProperties};
use prism_physics_core::{PhysicsWorld, WorldConfig};

const DT: f32 = 1.0 / 120.0;
const GRAVITY: Vec3 = Vec3::new(0.0, -9.81, 0.0);
const STEPS: usize = 600;
const RUNGS: [usize; 3] = [200, 400, 800];

/// Wraps the CPU batch sampler and meters the field-sample time it spends.
struct TimedBatch {
    inner: CpuFlowBatch,
    nanos: u64,
}

impl AeroFlowBatch for TimedBatch {
    type Error = core::convert::Infallible;

    fn sample(
        &mut self,
        flow: &WindField,
        time: f32,
        probes: &[Vec3],
    ) -> Result<Vec<SampledFlow>, Self::Error> {
        let start = Instant::now();
        let samples = self.inner.sample(flow, time, probes);
        self.nanos += u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        samples
    }
}

fn panel(position: Vec3) -> AeroSurface {
    let mut surface = AeroSurface::new(position, Vec3::Y, Vec3::NEG_X, 0.4);
    surface.local_span = Vec3::Z;
    surface
}

fn scene() -> AeroScene {
    AeroScene::new(GRAVITY)
        .with_wind(
            SpatialWind::new(Vec3::new(6.0, 0.0, 1.5))
                .with_shear(WindShear::new(5.0, Vec3::new(0.0, 0.2, 0.05)))
                .with_gust(Gust::new(Vec3::new(0.0, 12.0, 0.0), Vec3::X, 5.0, 9.0))
                .with_turbulence(Turbulence {
                    amplitude: Vec3::new(0.8, 0.6, 0.5),
                    cell_size: 6.0,
                    temporal_frequency: 0.3,
                    seed: 0x0BAD_C0DE,
                }),
        )
        .with_ground_effect(GroundEffect {
            plane_point: Vec3::ZERO,
            plane_normal: Vec3::Y,
            influence_height: 6.0,
            lift_gain: 0.25,
            drag_gain: -0.05,
        })
        .with_wake(WakeSource::Fixed(FlowJet::new(
            Vec3::new(-10.0, 14.0, 0.0),
            Vec3::X,
            2.5,
            24.0,
            10.0,
        )))
}

/// Spawns `count` bodies in a loose grid and installs the scene with three
/// trailing wake emitters. Emitters are separate bodies so the wake list stays
/// O(1) in the body count.
fn populated(count: usize) -> (PhysicsWorld, AeroScene) {
    let mut world = PhysicsWorld::new(WorldConfig::with_gravity(GRAVITY));
    let mut scene = scene();
    let mut handles = Vec::with_capacity(count);
    for index in 0..count {
        let position = Vec3::new(
            (index % 40) as f32 * 1.1 - 20.0,
            12.0 + (index / 40) as f32 * 1.4,
            (index % 7) as f32 * 0.9,
        );
        let body = world.spawn(
            BodyDesc::dynamic_at(position).with_mass_properties(MassProperties {
                inv_mass: 0.5,
                inv_inertia: Vec3::new(0.4, 0.6, 1.0),
            }),
        );
        world
            .bodies
            .set_linear_velocity(body, Vec3::new(10.0, -0.5, 0.4));
        let config = AeroBodyConfig::default()
            .with_surface(panel(Vec3::new(0.1, 0.0, 0.5)))
            .with_surface(panel(Vec3::new(0.1, 0.0, -0.5)));
        scene = scene.with_config(body, config);
        handles.push(body);
    }
    for emitter in handles.iter().take(3) {
        scene = scene.with_wake(WakeSource::Trailing(WakeEmitter::new(*emitter, 0.8, 12.0)));
    }
    scene
        .install(&mut world)
        .expect("the perf scene installs atomically");
    (world, scene)
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() as f64 - 1.0) * fraction).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

/// Per-bucket samples in milliseconds, sorted ascending.
struct Bucket {
    samples: Vec<f64>,
}

impl Bucket {
    fn new() -> Self {
        Self {
            samples: Vec::with_capacity(STEPS),
        }
    }

    fn push(&mut self, nanos: u64) {
        self.samples.push(nanos as f64 / 1.0e6);
    }

    fn sorted(&mut self) -> Vec<f64> {
        let mut sorted = self.samples.clone();
        sorted.sort_by(|left, right| left.partial_cmp(right).expect("finite timings"));
        sorted
    }

    fn report(&mut self) -> (f64, f64, f64, f64) {
        let sorted = self.sorted();
        (
            percentile(&sorted, 0.50),
            percentile(&sorted, 0.95),
            percentile(&sorted, 0.99),
            *sorted.last().expect("at least one step"),
        )
    }
}

fn measure(count: usize) -> (usize, [f64; 4], [f64; 4], [f64; 4], [f64; 4], u64) {
    let (mut world, scene) = populated(count);
    let mut sampler = TimedBatch {
        inner: CpuFlowBatch::default(),
        nanos: 0,
    };
    let mut solver = XpbdSolver::new();
    let mut field = Bucket::new();
    let mut force = Bucket::new();
    let mut solve = Bucket::new();
    let mut total = Bucket::new();
    let mut syncs = 0u64;

    // One warm-up step keeps first-touch page faults out of the tail.
    let _ = world.prepare_aero_batch_substep(DT, &scene.wakes, &mut sampler);
    solver.step(&mut world, DT, 1);

    for _ in 0..STEPS {
        let field_before = sampler.nanos;
        let step_start = Instant::now();
        let report = world
            .prepare_aero_batch_substep(DT, &scene.wakes, &mut sampler)
            .unwrap_or_else(|error: AeroBatchError<core::convert::Infallible>| {
                panic!("the perf scene steps: {error:?}")
            });
        let aero_nanos = u64::try_from(step_start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let field_nanos = sampler.nanos - field_before;
        let solver_start = Instant::now();
        solver.step(&mut world, DT, 1);
        let solver_nanos = u64::try_from(solver_start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        syncs += report.host_syncs;
        field.push(field_nanos);
        force.push(aero_nanos.saturating_sub(field_nanos));
        solve.push(solver_nanos);
        total.push(aero_nanos + solver_nanos);
    }
    (
        count,
        {
            let (p50, p95, p99, max) = field.report();
            [p50, p95, p99, max]
        },
        {
            let (p50, p95, p99, max) = force.report();
            [p50, p95, p99, max]
        },
        {
            let (p50, p95, p99, max) = solve.report();
            [p50, p95, p99, max]
        },
        {
            let (p50, p95, p99, max) = total.report();
            [p50, p95, p99, max]
        },
        syncs,
    )
}

#[test]
fn aero_scene_cost_scales_with_bodies_and_syncs_stay_constant() {
    eprintln!(
        "bodies | field p50/p95/p99/max ms | force p50/p95/p99/max ms | solver p50/p95/p99/max ms | total p50/p95/p99/max ms | total p99/p50 | syncs"
    );
    let mut rows = Vec::new();
    for count in RUNGS {
        let (bodies, field, force, solve, total, syncs) = measure(count);
        eprintln!(
            "{bodies:6} | {:.3}/{:.3}/{:.3}/{:.3} | {:.3}/{:.3}/{:.3}/{:.3} | {:.3}/{:.3}/{:.3}/{:.3} | {:.3}/{:.3}/{:.3}/{:.3} | {:.2} | {syncs}",
            field[0], field[1], field[2], field[3],
            force[0], force[1], force[2], force[3],
            solve[0], solve[1], solve[2], solve[3],
            total[0], total[1], total[2], total[3],
            total[2] / total[0].max(1.0e-9),
        );
        // The CPU batch never touches the device: zero host synchronizations.
        // The GPU sampler asserts exactly one per fixed step in
        // `prism_physics_gpu/tests/field_wind.rs`.
        assert_eq!(
            syncs, 0,
            "the CPU batched pass must not synchronize at all, independent of body count"
        );
        assert!(
            total[2] / total[0].max(1.0e-9) < 10.0,
            "no stall spikes: P99/P50 must stay under 10x"
        );
        assert!(total[0].is_finite() && total[0] > 0.0);
        rows.push((bodies, total[0], total[2]));
    }
    // Cost must grow with bodies, not collapse or explode: the per-body median
    // cost at the largest rung stays within a small factor of the smallest.
    let first = rows.first().expect("at least one rung");
    let last = rows.last().expect("at least one rung");
    let per_body_first = first.1 / first.0 as f64;
    let per_body_last = last.1 / last.0 as f64;
    assert!(
        per_body_last < per_body_first * 2.0,
        "per-body cost must not grow super-linearly: {per_body_first:.6} -> {per_body_last:.6} ms"
    );
}
