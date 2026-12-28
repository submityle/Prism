//! M12 batched aero acceptance: bit-identical queued wrenches versus the scalar
//! pass, O(1) host synchronizations, and atomic refusal of bad sampler output.

use glam::Vec3;
use prism_physics_core::aero::{
    step_aero_batch, AeroBatchError, AeroBodyConfig, AeroFlowBatch, AeroSurface, CpuFlowBatch,
    FlowJet, Gust, SampledFlow, SpatialWind, Thruster, Turbulence, WakeEmitter, WakeSource,
    WindField, WindShear,
};
use prism_physics_core::snapshot::world_hash::hash_world;
use prism_physics_core::{BodyDesc, BodyHandle, MassProperties, PhysicsWorld, WorldConfig};

const DT: f32 = 1.0 / 240.0;

fn wind() -> WindField {
    WindField::new(Vec3::new(7.0, 0.0, 1.5))
        .with_shear(WindShear::new(2.0, Vec3::new(0.0, 0.2, 0.05)))
        .with_gust(Gust::new(Vec3::new(0.0, 5.0, 0.0), Vec3::Y, 3.0, 6.0))
        .with_turbulence(Turbulence {
            amplitude: Vec3::new(0.6, 0.9, 0.3),
            cell_size: 4.0,
            temporal_frequency: 0.5,
            seed: 0x1234_5678,
        })
}

fn wing(span_offset: f32) -> AeroSurface {
    let mut surface = AeroSurface::new(
        Vec3::new(span_offset, 0.0, 0.0),
        Vec3::Y,
        Vec3::X,
        1.2,
    );
    surface.local_span = Vec3::Z;
    surface
}

fn populate(world: &mut PhysicsWorld, count: usize) -> Vec<BodyHandle> {
    let mut bodies = Vec::new();
    for index in 0..count {
        let position = Vec3::new(index as f32 * 0.75, 8.0 + index as f32 * 0.5, 0.0);
        let body = world.spawn(
            BodyDesc::dynamic_at(position).with_mass_properties(MassProperties {
                inv_mass: 0.5,
                inv_inertia: Vec3::new(0.2, 0.4, 0.8),
            }),
        );
        let config = AeroBodyConfig::default()
            .with_surface(wing(0.6))
            .with_surface(wing(-0.6))
            .with_thruster(Thruster::new(
                Vec3::new(0.0, 0.0, -0.5),
                Vec3::Z,
                20.0,
            ));
        world
            .register_aero_body(body, config)
            .expect("live body accepts aero data");
        bodies.push(body);
    }
    bodies
}

fn queues(world: &PhysicsWorld, bodies: &[BodyHandle]) -> Vec<(u32, u32, u32, u32, u32, u32)> {
    bodies
        .iter()
        .map(|body| {
            let pending = world
                .external_forces
                .pending(*body)
                .expect("both passes queue one force");
            let force = pending.force;
            let torque = pending.torque;
            (
                force.x.to_bits(),
                force.y.to_bits(),
                force.z.to_bits(),
                torque.x.to_bits(),
                torque.y.to_bits(),
                torque.z.to_bits(),
            )
        })
        .collect()
}

#[test]
fn batched_step_queues_bit_identical_wrenches_to_the_scalar_pass() {
    let mut scalar_world = PhysicsWorld::new(WorldConfig::with_gravity(Vec3::new(0.0, -9.81, 0.0)));
    scalar_world.set_aero_field(wind());
    let scalar_bodies = populate(&mut scalar_world, 4);
    let scalar_report = scalar_world.step_aero_substep(DT);

    let mut batch_world = PhysicsWorld::new(WorldConfig::with_gravity(Vec3::new(0.0, -9.81, 0.0)));
    batch_world.set_aero_field(wind());
    let batch_bodies = populate(&mut batch_world, 4);
    let mut sampler = CpuFlowBatch::default();
    let report = step_aero_batch(&mut batch_world, DT, &[], &mut sampler).expect("valid batch");

    assert_eq!(scalar_report.applied, 4);
    assert_eq!(report.applied, 4);
    assert_eq!(report.bodies, 4);
    assert_eq!(report.sampled, 4, "four bodies were sampled in one batch");
    assert_eq!(report.panels, 8, "two panels per body");
    assert_eq!(report.probes, 4 * (2 + 1), "two panels and one body centre");
    assert_eq!(report.host_syncs, 0, "the CPU batch never synchronizes");
    assert_eq!(queues(&scalar_world, &scalar_bodies), queues(&batch_world, &batch_bodies));
    assert!((batch_world.aero_time - DT).abs() < f32::EPSILON);
    assert!((scalar_world.aero_time - DT).abs() < f32::EPSILON);
}

#[test]
fn batched_step_is_deterministic_across_runs() {
    let mut hashes = Vec::new();
    for _ in 0..2 {
        let mut world = PhysicsWorld::new(WorldConfig::with_gravity(Vec3::new(0.0, -9.81, 0.0)));
        world.set_aero_field(wind());
        populate(&mut world, 3);
        let mut sampler = CpuFlowBatch::default();
        for _ in 0..8 {
            step_aero_batch(&mut world, DT, &[], &mut sampler).expect("valid batch");
            world.consume_external_forces(DT);
        }
        hashes.push(hash_world(&world).expect("hashable world"));
    }
    assert_eq!(hashes[0], hashes[1]);
}

/// Counts sample calls and retains the last composed flow it was handed.
struct CountingBatch {
    inner: CpuFlowBatch,
    calls: u64,
    syncs: u64,
    last_slipstreams: usize,
}

impl AeroFlowBatch for CountingBatch {
    type Error = core::convert::Infallible;

    fn sample(
        &mut self,
        flow: &WindField,
        time: f32,
        probes: &[Vec3],
    ) -> Result<Vec<SampledFlow>, Self::Error> {
        self.calls += 1;
        self.syncs += 1;
        self.last_slipstreams = flow.slipstreams.len();
        self.inner.sample(flow, time, probes)
    }

    fn host_syncs(&self) -> u64 {
        self.syncs
    }

    fn dispatches(&self) -> u64 {
        self.calls
    }
}

#[test]
fn host_syncs_are_constant_in_body_count() {
    let mut counts = Vec::new();
    for bodies in [1usize, 16, 64, 200] {
        let mut world = PhysicsWorld::new(WorldConfig::with_gravity(Vec3::new(0.0, -9.81, 0.0)));
        populate(&mut world, bodies);
        let mut sampler = CountingBatch {
            inner: CpuFlowBatch::default(),
            calls: 0,
            syncs: 0,
            last_slipstreams: 0,
        };
        let report = step_aero_batch(&mut world, DT, &[], &mut sampler).expect("valid batch");
        assert_eq!(
            sampler.calls, 1,
            "one batched sample call per step regardless of body count"
        );
        assert_eq!(report.host_syncs, 1);
        assert_eq!(report.dispatches, 1);
        counts.push((bodies, report.host_syncs, report.probes));
    }
    for pair in counts.windows(2) {
        assert_eq!(pair[0].1, pair[1].1, "host syncs must not grow with bodies");
    }
    assert_eq!(counts.last().copied(), Some((200, 1, 200 * 3)));
}

#[test]
fn trailing_wakes_reach_the_sampler_and_fixed_wakes_do_not() {
    let mut world = PhysicsWorld::new(WorldConfig::with_gravity(Vec3::ZERO));
    let emitter = world.spawn(BodyDesc::dynamic_at(Vec3::new(0.0, 5.0, 0.0)));
    world
        .bodies
        .set_linear_velocity(emitter, Vec3::new(30.0, 0.0, 0.0));
    world
        .register_aero_body(emitter, AeroBodyConfig::default().with_surface(wing(0.0)))
        .expect("register");
    let wakes = [
        WakeSource::Fixed(FlowJet::new(Vec3::ZERO, Vec3::X, 1.0, 20.0, 10.0)),
        WakeSource::Trailing(WakeEmitter::new(emitter, 0.5, 6.0)),
    ];
    let mut sampler = CountingBatch {
        inner: CpuFlowBatch::default(),
        calls: 0,
        syncs: 0,
        last_slipstreams: 0,
    };
    step_aero_batch(&mut world, DT, &wakes, &mut sampler).expect("valid batch");
    // One thruster-free body publishes only the trailing wake; fixed wakes are
    // compiled into the field by a scene install, not restated per step.
    assert_eq!(sampler.last_slipstreams, 1);
}

#[test]
fn invalid_time_step_is_refused_without_mutation() {
    let mut world = PhysicsWorld::new(WorldConfig::with_gravity(Vec3::new(0.0, -9.81, 0.0)));
    populate(&mut world, 2);
    let before = hash_world(&world).expect("hashable world");
    let mut sampler = CpuFlowBatch::default();
    for dt in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            step_aero_batch(&mut world, dt, &[], &mut sampler),
            Err(AeroBatchError::InvalidTimeStep)
        ));
    }
    assert_eq!(hash_world(&world).expect("hashable world"), before);
}

struct WrongCount(CpuFlowBatch);
impl AeroFlowBatch for WrongCount {
    type Error = core::convert::Infallible;
    fn sample(
        &mut self,
        flow: &WindField,
        time: f32,
        probes: &[Vec3],
    ) -> Result<Vec<SampledFlow>, Self::Error> {
        let mut samples = self.0.sample(flow, time, probes)?;
        samples.pop();
        Ok(samples)
    }
}

struct NotFinite(CpuFlowBatch);
impl AeroFlowBatch for NotFinite {
    type Error = core::convert::Infallible;
    fn sample(
        &mut self,
        flow: &WindField,
        time: f32,
        probes: &[Vec3],
    ) -> Result<Vec<SampledFlow>, Self::Error> {
        let mut samples = self.0.sample(flow, time, probes)?;
        samples[0].wind.velocity.x = f32::NAN;
        Ok(samples)
    }
}

#[test]
fn rejected_sampler_output_queues_nothing() {
    let mut world = PhysicsWorld::new(WorldConfig::with_gravity(Vec3::new(0.0, -9.81, 0.0)));
    populate(&mut world, 2);
    let before = hash_world(&world).expect("hashable world");
    let error = step_aero_batch(&mut world, DT, &[], &mut WrongCount(CpuFlowBatch::default()))
        .expect_err("short sample vector is refused");
    assert!(matches!(
        error,
        AeroBatchError::SampleCountMismatch { expected: 6, actual: 5 }
    ));
    let error = step_aero_batch(&mut world, DT, &[], &mut NotFinite(CpuFlowBatch::default()))
        .expect_err("non-finite sample vector is refused");
    assert!(matches!(error, AeroBatchError::NonFiniteSample { .. }));
    assert_eq!(hash_world(&world).expect("hashable world"), before);
    assert_eq!(world.aero_time, 0.0);
}

#[test]
fn batched_authority_suppresses_the_scalar_injection() {
    let mut world = PhysicsWorld::new(WorldConfig::with_gravity(Vec3::new(0.0, -9.81, 0.0)));
    populate(&mut world, 2);
    let mut sampler = CpuFlowBatch::default();
    step_aero_batch(&mut world, DT, &[], &mut sampler).expect("valid batch");
    assert_eq!(
        world.aero_pass_authority(),
        prism_physics_core::aero::AeroPassAuthority::Batched
    );
    let pending_before = queues(&world, &[world.aero_bodies[0].body]);
    let report = world.step_aero_substep(DT);
    assert_eq!(report.registered, 2);
    assert_eq!(report.applied, 0, "scalar pass must not double-inject");
    assert_eq!(
        queues(&world, &[world.aero_bodies[0].body]),
        pending_before,
        "the suppressed scalar pass leaves the queued wrench untouched"
    );
    assert_eq!(world.aero_time, DT, "the suppressed pass does not advance time");
}

#[test]
fn empty_world_batch_needs_no_sampler_call() {
    let mut world = PhysicsWorld::new(WorldConfig::default());
    let mut sampler = CountingBatch {
        inner: CpuFlowBatch::default(),
        calls: 0,
        syncs: 0,
        last_slipstreams: 0,
    };
    let report = step_aero_batch(&mut world, DT, &[], &mut sampler).expect("valid batch");
    assert_eq!((report.bodies, report.probes, report.applied), (0, 0, 0));
    assert_eq!(sampler.calls, 0);
}

#[test]
fn spatial_wind_type_composes_into_a_field_the_batch_can_consume() {
    let spatial = SpatialWind::new(Vec3::new(2.0, 0.0, 0.0))
        .with_shear(WindShear::new(0.0, Vec3::Y));
    let field = spatial.flow();
    assert_eq!(field.base_velocity, Vec3::new(2.0, 0.0, 0.0));
    let mut sampler = CpuFlowBatch::default();
    let samples = sampler
        .sample(&field, 0.0, &[Vec3::new(0.0, 3.0, 0.0)])
        .expect("infallible");
    assert!((samples[0].wind.velocity.y - 3.0).abs() < 1.0e-6);
}
