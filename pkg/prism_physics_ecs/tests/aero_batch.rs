//! Batched aero authority inside the real fixed-step ECS schedule.
//!
//! Everything here steps through [`PrismPhysicsPlugin`]'s `FixedUpdate`
//! schedule rather than calling the core stepper directly, so the assertions
//! cover placement, authority switching and diagnostics at the ECS boundary.
//!
//! Covered contracts:
//!
//! * one batched sample per XPBD substep, queued before the solver consumes it
//!   and never double-injected by the scalar pass,
//! * bit-identical trajectories between the scalar authority and the CPU batch
//!   authority (same queued loads, same consume order),
//! * bit-identical repeated runs of the CPU twin at world-hash level,
//! * CPU/GPU parity inside the schedule within the stated epsilon,
//! * `O(1)` host synchronizations in body count, with the CPU sampler at zero,
//! * atomic refusal: a sampler error, an empty registration set, a refused
//!   scene install and resource removal all leave the world unchanged and
//!   deterministic, with a typed reason and no scalar fallback.
//! * a stale aero composition epoch refuses the tick before the step takes
//!   ownership of anything, so the sampler and every bit of the world survive.

use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use prism_app::{App, FixedUpdate, TimeUpdateStrategy};
use prism_ecs::prelude::{Entity, IntoSystemConfigs, ResMut, Resource};
use prism_physics_ecs::core::aero::{
    AeroBodyConfig, AeroFlowBatch, AeroPassAuthority, AeroScene, AeroSceneError, AeroSurface,
    CpuFlowBatch, FlowJet, Gust, SampledFlow, SceneBody, Thruster, Turbulence, WakeEmitter,
    WakeSource, WindField, WindShear,
};
use prism_physics_ecs::core::snapshot::world_hash::{hash_world, WorldHash};
use prism_physics_ecs::core::{BodyHandle, PhysicsWorld, WorldConfig};
use prism_physics_ecs::*;
use prism_transform::Transform;

/// Bodies in the parity scene.
const BODIES: usize = 48;
/// Fixed ticks per parity run.
const TICKS: usize = 8;
/// Substeps per fixed tick; the batch runs once inside each one.
const SUBSTEPS: u32 = 4;
/// Absolute position tolerance between the CPU and GPU batch authorities.
///
/// The GPU samples the flow within its own kernel; the resulting velocity
/// error compounds through the added-mass term across substeps. 1e-4 m is the
/// core parity bound for the same scene composition.
const POSITION_EPSILON: f32 = 1.0e-4;
/// Absolute linear-velocity tolerance, matching the core velocity bound.
const VELOCITY_EPSILON: f32 = 1.0e-4;

fn wind() -> WindField {
    // Shear, gust and turbulence force the sampler to evaluate transcendental
    // terms per probe, so GPU/CPU parity is a real assertion rather than an
    // identity on a constant field.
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
    let mut surface = AeroSurface::new(Vec3::new(span_offset, 0.0, 0.0), Vec3::Y, Vec3::X, 1.2);
    surface.local_span = Vec3::Z;
    surface
}

fn aero_config() -> AeroBodyConfig {
    AeroBodyConfig::default()
        .with_surface(wing(0.6))
        .with_surface(wing(-0.6))
        .with_thruster(Thruster::new(Vec3::new(0.0, 0.0, -0.5), Vec3::Z, 20.0))
}

/// One fresh app stepped by the real plugin schedule.
///
/// `sampler` is inserted before the plugin so the preinserted resource survives
/// installation, exactly like [`FieldRuntimeResource`].
fn build_app(sampler: Option<AeroBatchResource>, bodies: usize) -> (App, Vec<Entity>) {
    let mut app = App::new();
    if let Some(sampler) = sampler {
        app.world_mut().insert_resource(sampler);
    }
    app.set_time_update_strategy(TimeUpdateStrategy::ManualDelta(Duration::from_millis(10)))
        .set_fixed_timestep(Duration::from_millis(10))
        .add_plugins(PrismPhysicsPlugin);
    {
        let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
        physics.config.gravity = Vec3::new(0.0, -9.81, 0.0);
        physics.config.default_substeps = SUBSTEPS;
        physics.set_aero_field(wind());
    }
    let mut entities = Vec::with_capacity(bodies);
    for index in 0..bodies {
        let position = Vec3::new(index as f32 * 0.75, 8.0 + index as f32 * 0.5, 0.0);
        entities.push(app.world_mut().spawn((
            RigidBody::dynamic(),
            Transform::from_xyz(position.x, position.y, position.z),
            Velocity::default(),
            RigidBodyAero(aero_config()),
        )));
    }
    (app, entities)
}

/// Steps `ticks` fixed ticks.
fn run(app: &mut App, ticks: usize) {
    for _ in 0..ticks {
        app.update();
    }
}

fn handle(app: &App, entity: Entity) -> BodyHandle {
    app.world()
        .resource::<PhysicsBindings>()
        .body(entity)
        .expect("every spawned body is bound after the first tick")
}

fn pose(app: &App, entity: Entity) -> (Vec3, Vec3, Vec3) {
    let physics = app.world().resource::<PhysicsWorldResource>();
    let handle = handle(app, entity);
    (
        physics.bodies.position(handle).expect("live body"),
        physics.bodies.linear_velocity(handle).expect("live body"),
        physics.bodies.angular_velocity(handle).expect("live body"),
    )
}

fn world_hash(app: &App) -> WorldHash {
    hash_world(&app.world().resource::<PhysicsWorldResource>().0).expect("hashable world")
}

fn aero_time(app: &App) -> f32 {
    app.world()
        .resource::<PhysicsWorldResource>()
        .aero_time
}

fn aero(app: &App) -> AeroBatchDiagnostics {
    app.world().resource::<AeroBatchDiagnostics>().clone()
}

fn issues(app: &App) -> Vec<PhysicsIssue> {
    app.world()
        .resource::<PhysicsDiagnostics>()
        .issues
        .iter()
        .map(|diagnostic| diagnostic.issue)
        .collect()
}

/// Reference sampler that reports one host synchronization per pass, so the
/// ECS accounting is exercised without needing a device.
struct CountingBatch {
    inner: CpuFlowBatch,
    syncs: u64,
    dispatches: u64,
}

impl CountingBatch {
    fn new() -> Self {
        Self {
            inner: CpuFlowBatch::new(),
            syncs: 0,
            dispatches: 0,
        }
    }
}

impl AeroFlowBatch for CountingBatch {
    type Error = Infallible;

    fn sample(
        &mut self,
        flow: &WindField,
        time: f32,
        probes: &[Vec3],
    ) -> Result<Vec<SampledFlow>, Self::Error> {
        self.syncs += 1;
        self.dispatches += 1;
        self.inner.sample(flow, time, probes)
    }

    fn host_syncs(&self) -> u64 {
        self.syncs
    }

    fn dispatches(&self) -> u64 {
        self.dispatches
    }
}

/// CPU twin whose failure can be injected from the test.
struct FailableBatch {
    inner: CpuFlowBatch,
    fail: Arc<AtomicBool>,
    calls: Arc<AtomicU64>,
}

impl FailableBatch {
    fn new(fail: Arc<AtomicBool>, calls: Arc<AtomicU64>) -> Self {
        Self {
            inner: CpuFlowBatch::new(),
            fail,
            calls,
        }
    }
}

impl AeroFlowBatch for FailableBatch {
    type Error = &'static str;

    fn sample(
        &mut self,
        flow: &WindField,
        time: f32,
        probes: &[Vec3],
    ) -> Result<Vec<SampledFlow>, Self::Error> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if self.fail.load(Ordering::SeqCst) {
            return Err("injected device loss");
        }
        Ok(self
            .inner
            .sample(flow, time, probes)
            .expect("the CPU reference sampler is infallible"))
    }
}

#[test]
fn batched_authority_reproduces_the_scalar_authority_bit_for_bit() {
    let (mut scalar, scalar_entities) = build_app(None, BODIES);
    let (mut batched, batched_entities) =
        build_app(Some(AeroBatchResource::new(CpuFlowBatch::new())), BODIES);
    assert_eq!(scalar_entities.len(), batched_entities.len());

    run(&mut scalar, TICKS);
    run(&mut batched, TICKS);

    for (scalar_entity, batched_entity) in scalar_entities.iter().zip(&batched_entities) {
        let (scalar_position, scalar_linear, scalar_angular) = pose(&scalar, *scalar_entity);
        let (batched_position, batched_linear, batched_angular) = pose(&batched, *batched_entity);
        assert_eq!(
            bits(scalar_position),
            bits(batched_position),
            "position must be bit-identical: the batched pass queues the same loads in the same order"
        );
        assert_eq!(bits(scalar_linear), bits(batched_linear), "linear velocity");
        assert_eq!(bits(scalar_angular), bits(batched_angular), "angular velocity");
    }
    assert_eq!(bits(Vec3::splat(aero_time(&scalar))), bits(Vec3::splat(aero_time(&batched))));

    let diagnostics = aero(&batched);
    assert!(diagnostics.active);
    assert_eq!(
        diagnostics.sampler,
        Some("CpuFlowBatch"),
        "the erased sampler keeps a stable label"
    );
    assert_eq!(diagnostics.requested_substeps, SUBSTEPS);
    assert_eq!(diagnostics.completed_substeps, SUBSTEPS);
    assert_eq!(diagnostics.batches, SUBSTEPS, "one pass per substep");
    assert_eq!(diagnostics.bodies, (BODIES * SUBSTEPS as usize) as u64);
    assert_eq!(
        diagnostics.probes,
        (BODIES * SUBSTEPS as usize * 3) as u64,
        "two panels and one body centre per body"
    );
    assert_eq!(diagnostics.host_syncs, 0, "the CPU twin never synchronizes");
    assert_eq!(diagnostics.cumulative_host_syncs, 0);
    assert_eq!(diagnostics.error, None);
    assert!(diagnostics.batched_authority);

    // The scalar twin only ever ran the core scale pass.
    assert_eq!(
        batched
            .world()
            .resource::<PhysicsWorldResource>()
            .aero_pass_authority(),
        AeroPassAuthority::Batched
    );
    assert_eq!(
        scalar
            .world()
            .resource::<PhysicsWorldResource>()
            .aero_pass_authority(),
        AeroPassAuthority::Scalar
    );
}

fn bits(vector: Vec3) -> [u32; 3] {
    [vector.x.to_bits(), vector.y.to_bits(), vector.z.to_bits()]
}

#[test]
fn repeated_cpu_twin_runs_are_hash_identical() {
    let build = || {
        let (mut app, entities) = build_app(Some(AeroBatchResource::new(CpuFlowBatch::new())), BODIES);
        run(&mut app, TICKS);
        (app, entities)
    };
    let (first, first_entities) = build();
    let (second, second_entities) = build();

    assert_eq!(first_entities.len(), second_entities.len());
    assert_eq!(
        world_hash(&first),
        world_hash(&second),
        "identical batched runs must hash identically, including aero_time and authority"
    );
    assert_eq!(aero(&first), aero(&second), "counters are reproducible");

    for (first_entity, second_entity) in first_entities.iter().zip(&second_entities) {
        let (first_position, first_linear, _) = pose(&first, *first_entity);
        let (second_position, second_linear, _) = pose(&second, *second_entity);
        assert_eq!(bits(first_position), bits(second_position));
        assert_eq!(bits(first_linear), bits(second_linear));
    }
}

fn required_headless() -> Option<prism_physics_gpu::context::GpuContext> {
    let Some(context) = prism_physics_gpu::context::GpuContext::try_headless() else {
        assert!(
            std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
            "PRISM_REQUIRE_GPU is set but no usable real GPU adapter is available"
        );
        eprintln!("no usable GPU adapter; skipping batched aero ECS GPU parity");
        return None;
    };
    eprintln!(
        "batched aero ECS GPU adapter: {:?}",
        context.adapter().get_info()
    );
    Some(context)
}

#[test]
fn gpu_batch_matches_the_cpu_twin_inside_the_schedule() {
    let Some(context) = required_headless() else {
        return;
    };
    let sampler = prism_physics_gpu::field::GpuWindSampler::new(context)
        .expect("wind compute pipeline initialization");

    let (mut cpu, cpu_entities) = build_app(Some(AeroBatchResource::new(CpuFlowBatch::new())), BODIES);
    let (mut gpu, gpu_entities) = build_app(Some(AeroBatchResource::new(sampler)), BODIES);
    run(&mut cpu, TICKS);
    run(&mut gpu, TICKS);

    let mut max_position = 0.0_f32;
    let mut max_velocity = 0.0_f32;
    for (cpu_entity, gpu_entity) in cpu_entities.iter().zip(&gpu_entities) {
        let (cpu_position, cpu_linear, _) = pose(&cpu, *cpu_entity);
        let (gpu_position, gpu_linear, _) = pose(&gpu, *gpu_entity);
        max_position = max_position.max((cpu_position - gpu_position).abs().max_element());
        max_velocity = max_velocity.max((cpu_linear - gpu_linear).abs().max_element());
    }
    eprintln!(
        "GPU/CPU batched aero over ECS: {} bodies x {} ticks x {} substeps, \
         max |position| = {max_position:.3e} m, max |velocity| = {max_velocity:.3e} m/s",
        BODIES, TICKS, SUBSTEPS
    );
    assert!(
        max_position <= POSITION_EPSILON,
        "position error {max_position:.3e} exceeds {POSITION_EPSILON:.3e} m"
    );
    assert!(
        max_velocity <= VELOCITY_EPSILON,
        "velocity error {max_velocity:.3e} exceeds {VELOCITY_EPSILON:.3e} m/s"
    );

    let diagnostics = aero(&gpu);
    assert_eq!(diagnostics.sampler, Some("GpuWindSampler"));
    assert_eq!(
        diagnostics.host_syncs,
        u64::from(SUBSTEPS),
        "one synchronization per substep on the latest tick"
    );
    assert_eq!(diagnostics.dispatches, diagnostics.host_syncs);
    assert_eq!(
        diagnostics.cumulative_host_syncs,
        u64::from(SUBSTEPS) * TICKS as u64,
        "cumulative synchronizations across the run"
    );
    assert_eq!(diagnostics.completed_substeps, SUBSTEPS);
    assert_eq!(diagnostics.error, None);
}

#[test]
fn host_syncs_stay_constant_in_body_count_through_the_schedule() {
    let mut measured = Vec::new();
    for bodies in [1_usize, 64, 512] {
        let (mut app, _) = build_app(
            Some(AeroBatchResource::new(CountingBatch::new())),
            bodies,
        );
        run(&mut app, 2);
        let diagnostics = aero(&app);
        let passes = u64::from(SUBSTEPS);
        assert_eq!(
            diagnostics.host_syncs, passes,
            "{bodies} bodies must still take one synchronization per substep"
        );
        assert_eq!(diagnostics.dispatches, passes);
        assert_eq!(diagnostics.batches, passes as u32);
        assert_eq!(diagnostics.probes, passes * 3 * bodies as u64);
        assert_eq!(diagnostics.cumulative_host_syncs, passes * 2);
        measured.push((bodies, diagnostics.host_syncs));
    }
    eprintln!("scheduled batched aero host syncs by body count: {measured:?}");
    assert!(
        measured.windows(2).all(|pair| pair[0].1 == pair[1].1),
        "host synchronizations must not grow with body count: {measured:?}"
    );

    // The reference CPU sampler reports zero, in the same scheduled path.
    let (mut app, _) = build_app(
        Some(AeroBatchResource::new(CpuFlowBatch::new())),
        512,
    );
    run(&mut app, 2);
    let diagnostics = aero(&app);
    assert_eq!(diagnostics.host_syncs, 0);
    assert_eq!(diagnostics.dispatches, 0);
    assert_eq!(diagnostics.cumulative_host_syncs, 0);
    assert_eq!(diagnostics.batches, SUBSTEPS);
}

#[test]
fn empty_aero_registration_never_reaches_the_sampler() {
    let mut app = App::new();
    app.world_mut()
        .insert_resource(AeroBatchResource::new(CountingBatch::new()));
    app.set_time_update_strategy(TimeUpdateStrategy::ManualDelta(Duration::from_millis(10)))
        .set_fixed_timestep(Duration::from_millis(10))
        .add_plugins(PrismPhysicsPlugin);
    {
        let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
        physics.config.gravity = Vec3::ZERO;
        physics.config.default_substeps = 2;
    }
    let entities: Vec<_> = (0..4)
        .map(|index| {
            app.world_mut().spawn((
                RigidBody::dynamic(),
                Transform::from_xyz(index as f32, 0.0, 0.0),
                Velocity::default(),
            ))
        })
        .collect();

    run(&mut app, 3);
    let diagnostics = aero(&app);
    assert!(diagnostics.active);
    assert_eq!(diagnostics.batches, 0, "no aero body means no pass");
    assert_eq!(diagnostics.probes, 0);
    assert_eq!(diagnostics.host_syncs, 0, "no dispatch, no synchronization");
    assert_eq!(diagnostics.completed_substeps, 2);
    assert_eq!(diagnostics.error, None);
    assert!(
        diagnostics.batched_authority,
        "the stepper owns the pass even with nothing to evaluate"
    );
    assert_eq!(
        app.world()
            .resource::<PhysicsWorldResource>()
            .aero_pass_authority(),
        AeroPassAuthority::Batched
    );

    // Nothing moved: no gravity, no force, no aero registration.
    for (index, entity) in entities.iter().enumerate() {
        let (position, linear, _) = pose(&app, *entity);
        assert_eq!(bits(position), bits(Vec3::new(index as f32, 0.0, 0.0)));
        assert_eq!(bits(linear), bits(Vec3::ZERO));
    }

    // Two runs of the empty scene hash identically.
    let mut twin = App::new();
    twin.world_mut()
        .insert_resource(AeroBatchResource::new(CountingBatch::new()));
    twin.set_time_update_strategy(TimeUpdateStrategy::ManualDelta(Duration::from_millis(10)))
        .set_fixed_timestep(Duration::from_millis(10))
        .add_plugins(PrismPhysicsPlugin);
    {
        let physics = twin.world_mut().resource_mut::<PhysicsWorldResource>();
        physics.config.gravity = Vec3::ZERO;
        physics.config.default_substeps = 2;
    }
    for index in 0..4 {
        twin.world_mut().spawn((
            RigidBody::dynamic(),
            Transform::from_xyz(index as f32, 0.0, 0.0),
            Velocity::default(),
        ));
    }
    run(&mut twin, 3);
    assert_eq!(world_hash(&app), world_hash(&twin));
}

#[test]
fn failed_sample_restores_the_world_and_redrives_deterministically() {
    let fail = Arc::new(AtomicBool::new(false));
    let calls = Arc::new(AtomicU64::new(0));
    let (mut app, _) = build_app(
        Some(AeroBatchResource::new(FailableBatch::new(
            Arc::clone(&fail),
            Arc::clone(&calls),
        ))),
        8,
    );

    run(&mut app, 1);
    assert_eq!(aero(&app).error, None);
    let healthy = world_hash(&app);
    let healthy_time = aero_time(&app);
    let calls_before = calls.load(Ordering::SeqCst);

    // Inject a sampler failure mid-step.
    fail.store(true, Ordering::SeqCst);
    app.update();
    assert_eq!(
        calls.load(Ordering::SeqCst),
        calls_before + 1,
        "the failing substep is sampled exactly once, never retried on the scalar path"
    );
    assert_eq!(
        world_hash(&app),
        healthy,
        "a refused batch leaves the world bit-identical to its pre-step value"
    );
    assert_eq!(aero_time(&app), healthy_time, "no aero time advanced");
    assert_eq!(
        app.world().resource::<PhysicsDiagnostics>().simulated_dt,
        0.0,
        "the rejected substep was not committed"
    );
    assert_eq!(aero(&app).completed_substeps, 0, "substep 0 refused");
    assert_eq!(aero(&app).batches, 0, "no sample pass committed");
    let failure = aero(&app).error.expect("typed refusal");
    assert_eq!(failure.completed_substeps, 0);
    match failure.issue {
        AeroBatchIssue::Sampler { sampler, detail } => {
            assert_eq!(sampler, "FailableBatch");
            assert!(detail.contains("injected device loss"), "{detail}");
        }
        other => panic!("expected a sampler refusal, got {other:?}"),
    }
    assert!(issues(&app).contains(&PhysicsIssue::AeroSamplingFailed));
    assert!(
        !issues(&app).contains(&PhysicsIssue::FieldSamplingFailed),
        "the aero refusal is not reported as a field failure"
    );
    assert_eq!(
        app.world()
            .resource::<PhysicsWorldResource>()
            .aero_pass_authority(),
        AeroPassAuthority::Batched,
        "no silent batched-to-scalar fallback: the batched pass keeps ownership"
    );
    assert!(
        !aero(&app).batched_authority || aero(&app).batches == 0,
        "a refused tick commits no sample pass"
    );

    // Recovery: clearing the fault resumes the same trajectory as a twin that
    // never failed.
    fail.store(false, Ordering::SeqCst);
    run(&mut app, 2);

    let (mut twin, _) = build_app(
        Some(AeroBatchResource::new(FailableBatch::new(
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicU64::new(0)),
        ))),
        8,
    );
    run(&mut twin, 3);
    assert_eq!(
        world_hash(&app),
        world_hash(&twin),
        "after recovery the tick sequence is the same as an uninterrupted run"
    );
    assert_eq!(aero(&app).error, None);
    assert!(aero(&app).batched_authority);
}

#[test]
fn removing_the_resource_hands_the_pass_back_to_the_scalar_authority() {
    let (mut app, entities) = build_app(Some(AeroBatchResource::new(CpuFlowBatch::new())), 8);
    run(&mut app, 1);
    assert!(aero(&app).batched_authority);
    assert_eq!(
        app.world()
            .resource::<PhysicsWorldResource>()
            .aero_pass_authority(),
        AeroPassAuthority::Batched
    );

    app.world_mut().remove_resource::<AeroBatchResource>();
    run(&mut app, 1);
    let diagnostics = aero(&app);
    assert!(!diagnostics.active);
    assert_eq!(diagnostics.sampler, None);
    assert_eq!(diagnostics.batches, 0);
    assert_eq!(diagnostics.completed_substeps, SUBSTEPS);
    assert_eq!(diagnostics.cumulative_host_syncs, 0);
    assert_eq!(
        app.world()
            .resource::<PhysicsWorldResource>()
            .aero_pass_authority(),
        AeroPassAuthority::Scalar,
        "removing the resource restores the core scalar pass"
    );

    // The two-tick trajectory equals a pure scalar twin: one code path with an
    // authority switch, not two divergent steppers.
    let (mut scalar, scalar_entities) = build_app(None, 8);
    run(&mut scalar, 2);
    for (entity, scalar_entity) in entities.iter().zip(&scalar_entities) {
        let (position, linear, angular) = pose(&app, *entity);
        let (scalar_position, scalar_linear, scalar_angular) = pose(&scalar, *scalar_entity);
        assert_eq!(bits(position), bits(scalar_position));
        assert_eq!(bits(linear), bits(scalar_linear));
        assert_eq!(bits(angular), bits(scalar_angular));
    }
    assert_eq!(aero_time(&app), aero_time(&scalar));
}

#[test]
fn refused_scene_install_leaves_the_world_unchanged() {
    // A scene naming a body handle that does not exist in the world is refused
    // before any mutation.
    let mut scratch = PhysicsWorld::new(WorldConfig::default());
    let foreign = scratch.spawn(core::BodyDesc::dynamic_at(Vec3::ZERO));
    let scene = AeroScene::new(Vec3::new(0.0, -9.81, 0.0))
        .with_body(SceneBody::new(foreign, aero_config()))
        .with_wake(WakeSource::Fixed(FlowJet::new(Vec3::ZERO, Vec3::Y, 0.5, 2.0, 3.0)));

    let (mut app, _) = build_app(Some(AeroBatchResource::new(CpuFlowBatch::new())), 4);
    let before = world_hash(&app);
    {
        let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
        let error = scene
            .install(&mut physics.0)
            .expect_err("a foreign body handle must be refused");
        assert!(matches!(error, AeroSceneError::MissingBody { .. }), "{error:?}");
    }
    assert_eq!(
        world_hash(&app),
        before,
        "a refused scene install must not mutate the world"
    );

    // The schedule keeps running deterministically afterwards.
    run(&mut app, 2);
    let after_first = world_hash(&app);
    let (mut twin, _) = build_app(Some(AeroBatchResource::new(CpuFlowBatch::new())), 4);
    run(&mut twin, 2);
    assert_eq!(after_first, world_hash(&twin));
    assert_eq!(aero(&app).error, None);
    assert_eq!(aero(&app).batches, SUBSTEPS);
}

#[test]
fn invalid_configuration_skips_the_batch_with_a_typed_tick() {
    let (mut app, entities) = build_app(Some(AeroBatchResource::new(CountingBatch::new())), 4);
    // The `Sync` stage publishes the first-tick binding of every spawned entity
    // into the world. That is committed work of the tick, not part of the
    // `Step` refusal pinned here, so settle it on a valid tick first and then
    // measure the refusal on a world that is already published.
    run(&mut app, 1);
    // The invalid configuration is the test's own input and lives in the world,
    // so it must be part of the pre-tick snapshot.
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .config
        .default_substeps = 9;
    let settled = world_hash(&app);
    let settled_aero_time = aero_time(&app);
    let settled_pose: Vec<_> = entities.iter().map(|&entity| pose(&app, entity)).collect();

    app.update();

    assert_eq!(
        world_hash(&app),
        settled,
        "a refused tick must leave the world bit-identical"
    );
    assert_eq!(
        aero_time(&app),
        settled_aero_time,
        "the aero clock must not advance on a refused tick"
    );
    assert_eq!(
        app.world().resource::<PhysicsDiagnostics>().simulated_dt,
        0.0
    );
    for (&entity, expected) in entities.iter().zip(&settled_pose) {
        let actual = pose(&app, entity);
        assert_eq!(bits(actual.0), bits(expected.0), "position moved");
        assert_eq!(bits(actual.1), bits(expected.1), "linear velocity moved");
        assert_eq!(bits(actual.2), bits(expected.2), "angular velocity moved");
    }
    assert!(issues(&app).contains(&PhysicsIssue::InvalidConfiguration));
    let diagnostics = aero(&app);
    assert!(diagnostics.active, "the authority is still installed");
    assert_eq!(diagnostics.batches, 0, "no batch on an invalid tick");
    assert_eq!(diagnostics.completed_substeps, 0);
    assert_eq!(diagnostics.error, None, "no sampler refusal was claimed");

    // A refused tick is inert: repairing the configuration must reproduce the
    // trajectory of a twin that never saw an invalid tick.
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .config
        .default_substeps = SUBSTEPS;
    run(&mut app, 3);
    let (mut twin, _) = build_app(Some(AeroBatchResource::new(CountingBatch::new())), 4);
    run(&mut twin, 4);
    assert_eq!(
        world_hash(&app),
        world_hash(&twin),
        "the refused tick changed the trajectory"
    );
}

#[test]
fn a_stale_composition_epoch_refuses_the_tick_and_keeps_the_sampler() {
    #[derive(Resource, Default)]
    struct Desync(bool);

    /// Publishes composition for one tick and lets `Step` run on another, which
    /// is exactly the schedule the runtime epoch check exists for.
    fn republish_tick(desync: ResMut<Desync>, mut diagnostics: ResMut<PhysicsDiagnostics>) {
        if desync.0 {
            diagnostics.tick = diagnostics.tick.wrapping_add(1);
        }
    }

    let (mut app, entities) = build_app(Some(AeroBatchResource::new(CpuFlowBatch::new())), 4);
    app.init_resource::<Desync>();
    app.add_systems(
        FixedUpdate,
        republish_tick
            .in_set(PhysicsSystems::Sync)
            .after(SyncStage::Composition),
    );
    run(&mut app, 2);
    assert_eq!(aero(&app).error, None, "the healthy schedule samples");
    assert_eq!(aero(&app).batches, SUBSTEPS);

    let settled = world_hash(&app);
    let settled_aero_time = aero_time(&app);
    let settled_authority = app
        .world()
        .resource::<PhysicsWorldResource>()
        .aero_pass_authority();
    let settled_pose: Vec<_> = entities.iter().map(|&entity| pose(&app, entity)).collect();

    app.world_mut().resource_mut::<Desync>().0 = true;
    app.update();

    assert_eq!(
        world_hash(&app),
        settled,
        "a tick refused for a stale composition must leave the world bit-identical"
    );
    assert_eq!(
        aero_time(&app),
        settled_aero_time,
        "the aero clock must not advance on a refused tick"
    );
    assert_eq!(
        app.world()
            .resource::<PhysicsWorldResource>()
            .aero_pass_authority(),
        settled_authority,
        "a refused tick must not switch the authority"
    );
    for (&entity, expected) in entities.iter().zip(&settled_pose) {
        let actual = pose(&app, entity);
        assert_eq!(bits(actual.0), bits(expected.0), "position moved");
        assert_eq!(bits(actual.1), bits(expected.1), "linear velocity moved");
        assert_eq!(bits(actual.2), bits(expected.2), "angular velocity moved");
    }
    assert!(
        app.world().contains_resource::<AeroBatchResource>(),
        "the sampler and its wakes must survive the refusal"
    );
    assert!(
        issues(&app).contains(&PhysicsIssue::AeroCompositionMismatch),
        "the refusal must be reported as a typed issue"
    );
    let diagnostics = aero(&app);
    assert!(diagnostics.active);
    assert_eq!(diagnostics.sampler, Some("CpuFlowBatch"));
    assert_eq!(diagnostics.batches, 0, "no batch ran on a refused tick");
    assert_eq!(diagnostics.completed_substeps, 0);
    assert_eq!(diagnostics.host_syncs, 0, "a refused tick never syncs");
    assert!(!diagnostics.batched_authority);
    match diagnostics.error {
        Some(AeroBatchFailure {
            completed_substeps: 0,
            issue:
                AeroBatchIssue::StaleComposition {
                    published: Some(published),
                    tick,
                },
        }) => assert_ne!(published, tick, "the diagnostic names both ticks"),
        other => panic!("expected a typed stale-composition refusal, got {other:?}"),
    }

    // A refused tick is inert, not fatal: once the schedule stops publishing
    // composition for another tick, the same sampler runs again.
    app.world_mut().resource_mut::<Desync>().0 = false;
    app.update();
    let recovered = aero(&app);
    assert_eq!(recovered.error, None);
    assert_eq!(recovered.batches, SUBSTEPS);
    assert!(
        !issues(&app).contains(&PhysicsIssue::AeroCompositionMismatch),
        "the refusal must not repeat once the epoch matches"
    );
}

/// Runs the scene long enough to publish bindings and give the lead body a
/// speed above the wake-emitter threshold, installs the batched resource with
/// the given wake configuration, then runs one batched tick.
fn world_with_wakes(
    make: Option<fn(BodyHandle) -> WakeSource>,
) -> (WorldHash, AeroBatchDiagnostics) {
    let (mut app, entities) = build_app(None, 4);
    run(&mut app, 8);
    let emitter = handle(&app, entities[0]);
    let wakes = make.map(|make| vec![make(emitter)]).unwrap_or_default();
    app.insert_resource(AeroBatchResource::new(CpuFlowBatch::new()).with_wakes(wakes));
    run(&mut app, 1);
    (world_hash(&app), aero(&app))
}

#[test]
fn trailing_wakes_reach_the_sampler_while_fixed_wakes_are_not_republished() {
    let (plain, plain_diagnostics) = world_with_wakes(None);
    let (fixed, _) = world_with_wakes(Some(|_| {
        WakeSource::Fixed(FlowJet::new(
            Vec3::new(0.0, 4.0, 0.0),
            Vec3::X,
            1.5,
            12.0,
            6.0,
        ))
    }));
    let (trailing, trailing_diagnostics) =
        world_with_wakes(Some(|emitter| WakeSource::Trailing(WakeEmitter::new(emitter, 0.9, 8.0))));

    assert_eq!(plain_diagnostics.batches, SUBSTEPS);
    assert_eq!(plain_diagnostics.error, None);
    assert_eq!(
        fixed, plain,
        "a fixed wake is already part of the world flow and is not published again"
    );
    assert_ne!(
        trailing, plain,
        "a trailing wake must reach the sampler and change the sampled flow"
    );
    assert_eq!(trailing_diagnostics.error, None);
    assert_eq!(trailing_diagnostics.batches, SUBSTEPS);
    assert!(trailing_diagnostics.batched_authority);
}
