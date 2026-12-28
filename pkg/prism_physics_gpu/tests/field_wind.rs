//! Real-device parity and synchronization-count evidence for the M12 batched
//! wind/flow-field sampler.
//!
//! Three properties are pinned here:
//!
//! 1. `field_wind.wgsl` matches the CPU twin `CpuFlowBatch` over a randomized
//!    corpus, within the tolerance enforced below.
//! 2. The sampler is deterministic across runs on the same input.
//! 3. One call costs exactly one host synchronization and one dispatch, no
//!    matter how many probes (aero bodies) the scene has, and an empty probe
//!    list costs zero of both.
//!
//! Tests skip when no adapter is available unless `PRISM_REQUIRE_GPU=1`.

use glam::Vec3;
use prism_physics_core::aero::{
    step_aero_batch, AeroBodyConfig, AeroFlowBatch, AeroScene, AeroSurface, CpuFlowBatch,
    GroundEffect, Gust, SampledFlow, Slipstream, SpatialWind, Turbulence, WindField,
};
use prism_physics_core::state::body::{BodyDesc, MassProperties};
use prism_physics_core::{PhysicsWorld, WorldConfig};
use prism_physics_gpu::context::GpuContext;
use prism_physics_gpu::field::GpuWindSampler;

/// Maximum absolute velocity error (m/s) allowed between the device and the
/// CPU twin. The kernels are operation-for-operation identical; only `sin`,
/// `cos`, `pow` and rounding may differ, so the enforced bound is ~100x the
/// measured maximum.
const VELOCITY_TOLERANCE: f32 = 1.0e-4;
/// Same bound for the turbulence acceleration field (m/s^2).
const ACCELERATION_TOLERANCE: f32 = 5.0e-3;
/// Ground-effect scale is a dimensionless multiplier in `[0, ~2]`.
const GROUND_TOLERANCE: f32 = 1.0e-5;

fn required_headless() -> Option<GpuContext> {
    match GpuContext::try_headless() {
        Some(context) => Some(context),
        None if std::env::var("PRISM_REQUIRE_GPU").ok().as_deref() == Some("1") => {
            panic!("PRISM_REQUIRE_GPU=1 requires a usable wgpu adapter");
        }
        None => {
            eprintln!("no usable wgpu adapter; skipping wind sampler real-device parity");
            None
        }
    }
}

/// Deterministic little LCG so the corpus is reproducible without a rand crate.
struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32) / ((1u64 << 24) as f32)
    }

    fn range(&mut self, minimum: f32, maximum: f32) -> f32 {
        minimum + (maximum - minimum) * self.unit()
    }
}

/// A field that exercises every source the sampler evaluates: steady base,
/// linear shear, three overlapping gusts with oscillation, value-noise
/// turbulence, two slipstream jets, one downwash jet and ground effect.
fn corpus_flow() -> WindField {
    WindField::new(Vec3::new(5.5, 0.4, -1.2))
        .with_shear(prism_physics_core::aero::WindShear::new(
            4.0,
            Vec3::new(0.05, 0.25, -0.08),
        ))
        .with_gust(
            Gust::new(Vec3::new(2.0, 6.0, 0.0), Vec3::X, 4.5, 9.0)
                .with_time_window(0.0, 20.0, 0.75)
                .with_oscillation(1.3, 0.7),
        )
        .with_gust(Gust::new(
            Vec3::new(-3.0, 2.0, 1.5),
            Vec3::new(0.0, 1.0, 0.35),
            2.5,
            6.0,
        ))
        .with_gust(Gust::new(Vec3::new(0.0, 9.0, -2.0), Vec3::Z, 6.0, 12.0))
        .with_turbulence(Turbulence {
            amplitude: Vec3::new(1.1, 0.7, 0.9),
            cell_size: 5.5,
            temporal_frequency: 0.35,
            seed: 0x5EED_2024,
        })
        .with_slipstream(Slipstream(prism_physics_core::aero::FlowJet::new(
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::X,
            1.5,
            14.0,
            11.0,
        )))
        .with_slipstream(Slipstream(prism_physics_core::aero::FlowJet::new(
            Vec3::new(-4.0, 3.0, 2.0),
            Vec3::new(0.3, -0.2, -1.0),
            1.2,
            9.0,
            7.5,
        )))
        .with_downwash(prism_physics_core::aero::Downwash(
            prism_physics_core::aero::FlowJet::new(
                Vec3::new(1.0, 8.0, -1.0),
                Vec3::NEG_Y,
                2.0,
                6.0,
                5.0,
            ),
        ))
        .with_ground_effect(GroundEffect {
            plane_point: Vec3::ZERO,
            plane_normal: Vec3::Y,
            influence_height: 3.5,
            lift_gain: 0.4,
            drag_gain: -0.15,
        })
}

fn corpus_probes(count: usize) -> Vec<Vec3> {
    let mut lcg = Lcg(0x0DDB_A11C_0000_0001);
    (0..count)
        .map(|_| {
            Vec3::new(
                lcg.range(-14.0, 14.0),
                lcg.range(0.0, 12.0),
                lcg.range(-8.0, 8.0),
            )
        })
        .collect()
}

struct Parity {
    velocity_abs: f32,
    velocity_rel: f32,
    acceleration_abs: f32,
    acceleration_rel: f32,
    ground_abs: f32,
}

fn relative_error(reference: f32, measured: f32) -> f32 {
    (measured - reference).abs() / reference.abs().max(1.0e-3)
}

fn compare(reference: &[SampledFlow], measured: &[SampledFlow]) -> Parity {
    let mut parity = Parity {
        velocity_abs: 0.0,
        velocity_rel: 0.0,
        acceleration_abs: 0.0,
        acceleration_rel: 0.0,
        ground_abs: 0.0,
    };
    for (cpu, gpu) in reference.iter().zip(measured) {
        for axis in 0..3 {
            let cpu_velocity = cpu.wind.velocity[axis];
            let gpu_velocity = gpu.wind.velocity[axis];
            parity.velocity_abs = parity.velocity_abs.max((cpu_velocity - gpu_velocity).abs());
            parity.velocity_rel = parity
                .velocity_rel
                .max(relative_error(cpu_velocity, gpu_velocity));
            let cpu_acceleration = cpu.wind.acceleration[axis];
            let gpu_acceleration = gpu.wind.acceleration[axis];
            parity.acceleration_abs = parity
                .acceleration_abs
                .max((cpu_acceleration - gpu_acceleration).abs());
            parity.acceleration_rel = parity
                .acceleration_rel
                .max(relative_error(cpu_acceleration, gpu_acceleration));
        }
        parity.ground_abs = parity
            .ground_abs
            .max((cpu.ground_effect.lift - gpu.ground_effect.lift).abs())
            .max((cpu.ground_effect.drag - gpu.ground_effect.drag).abs());
    }
    parity
}

#[test]
fn wind_wgsl_parses_and_validates() {
    use wgpu::naga::{
        front::wgsl,
        valid::{Capabilities, ValidationFlags, Validator},
    };
    let module = wgsl::parse_str(include_str!("../src/shaders/field_wind.wgsl"))
        .expect("field_wind WGSL must parse");
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .expect("field_wind WGSL must validate");
}

#[test]
fn gpu_wind_matches_the_cpu_twin_over_a_randomized_corpus() {
    let Some(context) = required_headless() else {
        return;
    };
    eprintln!("wind sampler adapter: {:?}", context.adapter().get_info());
    let sampler = GpuWindSampler::new(context).expect("the wind sampler compiles on this device");
    let flow = corpus_flow();
    let probes = corpus_probes(4096);
    let mut cpu = CpuFlowBatch::default();

    let mut worst = Parity {
        velocity_abs: 0.0,
        velocity_rel: 0.0,
        acceleration_abs: 0.0,
        acceleration_rel: 0.0,
        ground_abs: 0.0,
    };
    // Several times of day exercise the gust window/oscillation branches and
    // the turbulence time derivative.
    for time in [0.0f32, 0.37, 1.0, 4.5, 11.75, 19.9] {
        let reference = cpu
            .sample(&flow, time, &probes)
            .expect("the CPU twin never fails");
        let measured = sampler
            .sample_probes(&flow, time, &probes)
            .expect("the device samples the corpus");
        assert_eq!(measured.len(), probes.len());
        let parity = compare(&reference, &measured);
        worst.velocity_abs = worst.velocity_abs.max(parity.velocity_abs);
        worst.velocity_rel = worst.velocity_rel.max(parity.velocity_rel);
        worst.acceleration_abs = worst.acceleration_abs.max(parity.acceleration_abs);
        worst.acceleration_rel = worst.acceleration_rel.max(parity.acceleration_rel);
        worst.ground_abs = worst.ground_abs.max(parity.ground_abs);
    }
    eprintln!(
        "wind parity over {} probes x 6 times: velocity max abs {:.3e} m/s, max rel {:.3e}; \
         acceleration max abs {:.3e} m/s^2, max rel {:.3e}; ground scale max abs {:.3e}",
        probes.len(),
        worst.velocity_abs,
        worst.velocity_rel,
        worst.acceleration_abs,
        worst.acceleration_rel,
        worst.ground_abs,
    );
    assert!(
        worst.velocity_abs <= VELOCITY_TOLERANCE,
        "velocity abs error {:.3e} exceeds tolerance {VELOCITY_TOLERANCE:.3e}",
        worst.velocity_abs
    );
    assert!(
        worst.acceleration_abs <= ACCELERATION_TOLERANCE,
        "acceleration abs error {:.3e} exceeds tolerance {ACCELERATION_TOLERANCE:.3e}",
        worst.acceleration_abs
    );
    assert!(
        worst.ground_abs <= GROUND_TOLERANCE,
        "ground scale abs error {:.3e} exceeds tolerance {GROUND_TOLERANCE:.3e}",
        worst.ground_abs
    );
}

#[test]
fn gpu_wind_is_deterministic_across_runs() {
    let Some(context) = required_headless() else {
        return;
    };
    let sampler = GpuWindSampler::new(context).expect("the wind sampler compiles on this device");
    let flow = corpus_flow();
    let probes = corpus_probes(1024);
    let first = sampler
        .sample_probes(&flow, 3.25, &probes)
        .expect("first dispatch");
    let second = sampler
        .sample_probes(&flow, 3.25, &probes)
        .expect("second dispatch");
    for (index, (left, right)) in first.iter().zip(&second).enumerate() {
        assert_eq!(
            left.wind.velocity.to_array().map(f32::to_bits),
            right.wind.velocity.to_array().map(f32::to_bits),
            "probe {index} velocity must be bit-identical across dispatches"
        );
        assert_eq!(
            left.wind.acceleration.to_array().map(f32::to_bits),
            right.wind.acceleration.to_array().map(f32::to_bits),
            "probe {index} acceleration must be bit-identical across dispatches"
        );
        assert_eq!(
            left.ground_effect.lift.to_bits(),
            right.ground_effect.lift.to_bits()
        );
    }
}

#[test]
fn host_syncs_are_one_per_step_and_constant_in_body_count() {
    let Some(context) = required_headless() else {
        return;
    };
    let sampler = GpuWindSampler::new(context).expect("the wind sampler compiles on this device");
    let flow = corpus_flow();
    let steps = 5u64;
    let mut rows = Vec::new();
    for count in [1usize, 64, 512, 4096] {
        let probes = corpus_probes(count);
        let syncs_before = sampler.host_syncs();
        let dispatches_before = sampler.dispatches();
        for step in 0..steps {
            let samples = sampler
                .sample_probes(&flow, step as f32 * 0.01, &probes)
                .expect("the device samples");
            assert_eq!(samples.len(), count);
        }
        let syncs = sampler.host_syncs() - syncs_before;
        let dispatches = sampler.dispatches() - dispatches_before;
        eprintln!("probes {count}: {syncs} host syncs / {dispatches} dispatches for {steps} steps");
        assert_eq!(
            syncs, steps,
            "exactly one host synchronization per step, independent of probe count"
        );
        assert_eq!(
            dispatches, steps,
            "exactly one dispatch per step, independent of probe count"
        );
        rows.push(count);
    }
    assert_eq!(rows.len(), 4);

    // Steady-state buffer residency: a second round that does not grow the
    // batch must not allocate.
    let probes = corpus_probes(64);
    let _ = sampler.sample_probes(&flow, 0.0, &probes);
    let before = sampler.buffer_stats().expect("stats after warm-up");
    for _ in 0..8 {
        let _ = sampler.sample_probes(&flow, 0.5, &probes);
    }
    let after = sampler.buffer_stats().expect("stats after steady state");
    eprintln!("buffer stats: warm-up {before:?}, steady {after:?}");
    assert_eq!(
        before.allocations, after.allocations,
        "a steady-state batch must not allocate"
    );
}

#[test]
fn empty_probe_list_touches_no_device_state() {
    let Some(context) = required_headless() else {
        return;
    };
    let sampler = GpuWindSampler::new(context).expect("the wind sampler compiles on this device");
    let syncs = sampler.host_syncs();
    let dispatches = sampler.dispatches();
    let allocations = sampler.buffer_stats().expect("stats").allocations;
    let samples = sampler
        .sample_probes(&corpus_flow(), 0.0, &[])
        .expect("an empty batch is free");
    assert!(samples.is_empty());
    assert_eq!(sampler.host_syncs(), syncs, "no synchronization");
    assert_eq!(sampler.dispatches(), dispatches, "no dispatch");
    assert_eq!(
        sampler.buffer_stats().expect("stats").allocations,
        allocations,
        "no allocation"
    );
}

/// The end-to-end claim: the solver consumes device-sampled flow through the
/// ordinary batched step, and the wrenches it queues match the CPU sampler path
/// closely enough that the physics is the same physics.
#[test]
fn batched_step_consumes_gpu_samples_like_the_cpu_twin() {
    let Some(context) = required_headless() else {
        return;
    };
    let sampler = GpuWindSampler::new(context).expect("the wind sampler compiles on this device");
    let (mut gpu_world, gpu_scene) = build_parity_world();
    let (mut cpu_world, cpu_scene) = build_parity_world();

    let gpu_report = step_aero_batch(&mut gpu_world, DT, &gpu_scene.wakes, &mut { sampler })
        .expect("the device batches");
    let mut cpu = CpuFlowBatch::default();
    let cpu_report = step_aero_batch(&mut cpu_world, DT, &cpu_scene.wakes, &mut cpu)
        .expect("the CPU twin batches");

    assert_eq!(gpu_report.bodies, cpu_report.bodies);
    assert_eq!(gpu_report.probes, cpu_report.probes);
    assert_eq!(gpu_report.host_syncs, 1, "one synchronization for the whole scene");
    assert_eq!(cpu_report.host_syncs, 0, "the CPU twin never synchronizes");

    let mut max_force = 0.0f32;
    let mut max_force_reference = 0.0f32;
    let mut max_torque = 0.0f32;
    for body in 0..gpu_report.bodies {
        let handle = gpu_world.aero_bodies[body].body;
        let device = gpu_world
            .external_forces
            .pending(handle)
            .expect("every aero body receives a wrench");
        let twin = cpu_world
            .external_forces
            .pending(handle)
            .expect("every aero body receives a wrench");
        for axis in 0..3 {
            max_force = max_force.max((device.force[axis] - twin.force[axis]).abs());
            max_force_reference = max_force_reference.max(twin.force[axis].abs());
            max_torque = max_torque.max((device.torque[axis] - twin.torque[axis]).abs());
        }
    }
    let relative = max_force / max_force_reference.max(1.0e-3);
    eprintln!(
        "batched wrench parity over {} bodies ({} probes): max force abs {:.3e} N \
         ({:.3e} relative to peak {:.1} N), max torque abs {:.3e} N m, host syncs {} device / 0 CPU",
        gpu_report.bodies, gpu_report.probes, max_force, relative, max_force_reference, max_torque
            , gpu_report.host_syncs
    );
    assert!(
        relative <= 1.0e-3,
        "batched wrench error {relative:.3e} exceeds the 1e-3 parity bound"
    );
}

const DT: f32 = 1.0 / 120.0;
const PARITY_BODIES: usize = 48;

fn build_parity_world() -> (PhysicsWorld, AeroScene) {
    let mut world = PhysicsWorld::new(WorldConfig::default());
    let mut scene = AeroScene::new(Vec3::new(0.0, -9.81, 0.0))
        .with_wind(
            SpatialWind::new(Vec3::new(6.0, 0.0, 1.5))
                .with_shear(prism_physics_core::aero::WindShear::new(
                    5.0,
                    Vec3::new(0.0, 0.2, 0.05),
                ))
                .with_gust(Gust::new(Vec3::new(0.0, 9.0, 0.0), Vec3::X, 3.0, 7.0))
                .with_turbulence(Turbulence {
                    amplitude: Vec3::new(0.8, 0.5, 0.6),
                    cell_size: 6.0,
                    temporal_frequency: 0.3,
                    seed: 0x0BAD_C0DE,
                }),
        )
        .with_ground_effect(GroundEffect {
            plane_point: Vec3::ZERO,
            plane_normal: Vec3::Y,
            influence_height: 6.0,
            lift_gain: 0.3,
            drag_gain: -0.1,
        });
    for index in 0..PARITY_BODIES {
        let position = Vec3::new(index as f32 * 0.6 - 14.0, 9.0, (index % 5) as f32 * 0.8);
        let body = world.spawn(
            BodyDesc::dynamic_at(position).with_mass_properties(MassProperties {
                inv_mass: 0.5,
                inv_inertia: Vec3::new(0.5, 0.8, 1.2),
            }),
        );
        world
            .bodies
            .set_linear_velocity(body, Vec3::new(8.0, -0.4, 0.3));
        let mut wing = AeroSurface::new(Vec3::new(0.1, 0.0, 0.5), Vec3::Y, Vec3::NEG_X, 0.4);
        wing.local_span = Vec3::Z;
        let mut tail = AeroSurface::new(Vec3::new(-0.9, 0.0, 0.0), Vec3::Y, Vec3::NEG_X, 0.12);
        tail.local_span = Vec3::Z;
        scene = scene.with_config(
            body,
            AeroBodyConfig::default()
                .with_surface(wing)
                .with_surface(tail),
        );
    }
    scene
        .install(&mut world)
        .expect("the parity scene installs atomically");
    (world, scene)
}
