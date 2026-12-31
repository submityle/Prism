//! Executable evidence for the integer water buoyancy and fluid drag channel.
//!
//! The invariants pinned here are the ones the module documents:
//!
//! * a body with no part below the free surface receives **exactly** zero
//!   impulse and no write at all, including at the `level == base` boundary;
//! * a fully submerged prism's buoyant velocity change equals the analytic
//!   `g * dt * rho_fluid / rho_body` to within the rounding of one millimetre
//!   per second;
//! * the submerged volume and the buoyant impulse are monotone in the water
//!   level, with exact plateaus outside the body;
//! * a free-floating prism settles at its analytic draft;
//! * the implicit drag step is non-expansive and opposes the relative motion for
//!   **every** coefficient up to `u32::MAX`, and is a bit-exact no-op when both
//!   coefficients are zero;
//! * each of the three budgets, lowered by one below the observed requirement,
//!   rejects before any write and leaves the world bit-identical;
//! * a contact scene run with the channel wired in but disabled is bit-identical
//!   to the same scene without it;
//! * the channel never creates, removes or mutates a cached contact record;
//! * the surface is probed exactly once per body per tick;
//! * two independent runs are bit-identical;
//! * a tilted prism's displaced volume stays inside the documented error bound.
//!
//! The scene is a 100 mm x 100 mm x 100 mm prism of 500 g (half the density of
//! water, so 50 mm of draft) in a still lake whose surface is at `y = 0`.

#![allow(
    clippy::print_stdout,
    reason = "the measured numbers are the evidence this file exists to produce"
)]

use core::cell::Cell;
use core::mem::size_of;

use glam::{Quat, Vec3};
use prism_physics_core::{
    generate_contact, BodyDesc, BodyHandle, ColliderShape, ContactManifold, Isometry,
    MassProperties, PhysicsMaterial, PhysicsWorld, WorldConfig,
};
use prism_world_physics_bridge::{
    SdfContactCache, SdfContactCacheLimits, SdfContactMaterial, SdfContactSolveReport,
    SdfContactSolverConfig, SdfHydroBody, SdfHydroChannel, SdfHydroConfig, SdfHydroError,
    SdfHydroImmersion, SdfHydroReport, SdfHydroSample, SdfHydroSurface, SdfPhysicsBridgeBudget,
    SdfPhysicsSnapshot, SdfSphereBatchLimits, SdfSphereBody, SdfSphereContactBatch,
    WorldSdfPhysicsBridge, WorldSdfSnapshot, WorldSdfTransform, SDF_HYDRO_WATER_DENSITY_KG_M3,
    SDF_HYDRO_WORK_PER_BODY, SDF_HYDRO_WORK_PER_SAMPLE,
};
use prism_world_residency::{BrickCoord, SparseSdfBrickGrid};

const DT: f32 = 1.0 / 60.0;
const DT_US: u32 = 16_667;
const GRAVITY_MM_S2: i32 = 9_810;
const GRAVITY_F32: f32 = 9.81;

/// 100 mm by 100 mm footprint.
const BOX_AREA_MM2: u64 = 10_000;
/// 100 mm tall, so 1 000 000 mm^3 of prism.
const BOX_HEIGHT_MM: u32 = 100;
/// 500 g in 1 L is half the density of water.
const BOX_MASS_G: u64 = 500;
/// Analytic draft: `mass * 1e6 / (rho * area)` = 50 mm.
const BOX_DRAFT_MM: i64 = 50;

const RADIUS_M: f32 = 0.1;
const RADIUS_MM: u32 = 100;
const UNIT_MASS: MassProperties = MassProperties {
    inv_mass: 1.0,
    inv_inertia: Vec3::ZERO,
};

/// A still lake whose free surface is `level_mm` everywhere.
///
/// Counts its own probes, so "one sample per body per tick" is observable rather
/// than asserted by inspection.
struct FlatLake {
    level_mm: i32,
    flow_mm_s: [i32; 3],
    density_kg_m3: u32,
    calls: Cell<usize>,
}

impl FlatLake {
    fn still(level_mm: i32) -> Self {
        Self {
            level_mm,
            flow_mm_s: [0; 3],
            density_kg_m3: SDF_HYDRO_WATER_DENSITY_KG_M3,
            calls: Cell::new(0),
        }
    }

    fn flowing(level_mm: i32, flow_mm_s: [i32; 3]) -> Self {
        Self {
            level_mm,
            flow_mm_s,
            density_kg_m3: SDF_HYDRO_WATER_DENSITY_KG_M3,
            calls: Cell::new(0),
        }
    }
}

impl SdfHydroSurface for FlatLake {
    fn sample_water(&self, _point_mm: [i64; 3]) -> SdfHydroSample {
        self.calls.set(self.calls.get() + 1);
        SdfHydroSample {
            level_mm: self.level_mm,
            flow_mm_s: self.flow_mm_s,
            density_kg_m3: self.density_kg_m3,
            wet: true,
        }
    }
}

/// A lake whose level climbs by `step_mm` on every probe.
///
/// A channel that probed a body twice would record two distinct levels for one
/// body, which is exactly the bug "fixed within the tick" forbids.
struct Ladder {
    start_mm: i32,
    step_mm: i32,
    calls: Cell<usize>,
}

impl SdfHydroSurface for Ladder {
    fn sample_water(&self, _point_mm: [i64; 3]) -> SdfHydroSample {
        let index = self.calls.get();
        self.calls.set(index + 1);
        SdfHydroSample {
            level_mm: self.start_mm + self.step_mm * index as i32,
            flow_mm_s: [0; 3],
            density_kg_m3: SDF_HYDRO_WATER_DENSITY_KG_M3,
            wet: true,
        }
    }
}

fn empty_world() -> PhysicsWorld {
    PhysicsWorld::new(WorldConfig::with_gravity(Vec3::new(0.0, -GRAVITY_F32, 0.0)))
}

/// `inv_mass` consistent with the descriptor's gram mass, so the world and the
/// hydro model agree about how heavy the body is.
fn mass_properties(mass_g: u64) -> MassProperties {
    MassProperties {
        inv_mass: 1_000.0 / mass_g as f32,
        inv_inertia: Vec3::ZERO,
    }
}

fn spawn_prism_body(world: &mut PhysicsWorld, centre: Vec3, mass_g: u64) -> BodyHandle {
    world.spawn(
        BodyDesc::dynamic_at(centre)
            .with_mass_properties(mass_properties(mass_g))
            .with_material(PhysicsMaterial::DEFAULT),
    )
}

fn prism(body: BodyHandle) -> SdfHydroBody {
    SdfHydroBody::new(body, BOX_AREA_MM2, BOX_HEIGHT_MM, BOX_MASS_G)
}

fn enabled_config() -> SdfHydroConfig {
    SdfHydroConfig::new(GRAVITY_MM_S2, 64, 64, 4_096)
}

fn channel_with(bodies: &[SdfHydroBody]) -> SdfHydroChannel {
    let mut channel = SdfHydroChannel::new(enabled_config(), 16).expect("channel");
    channel.set_bodies(bodies).expect("bodies");
    channel
}

/// One begin/solve/end cycle that always closes the tick, even on rejection.
fn hydro_tick(
    channel: &mut SdfHydroChannel,
    world: &mut PhysicsWorld,
    surface: &dyn SdfHydroSurface,
) -> Result<SdfHydroReport, SdfHydroError> {
    channel.begin_tick().expect("begin tick");
    let outcome = channel.solve(world, DT_US, surface);
    channel.end_tick().expect("end tick");
    outcome
}

/// Bit-level fingerprint of the whole rigid-body state of `bodies`.
fn world_fingerprint(world: &PhysicsWorld, bodies: &[BodyHandle]) -> Vec<u64> {
    let mut values = Vec::new();
    for &handle in bodies {
        values.extend(
            world
                .bodies
                .position(handle)
                .map(|value| {
                    [
                        u64::from(value.x.to_bits()),
                        u64::from(value.y.to_bits()),
                        u64::from(value.z.to_bits()),
                    ]
                })
                .unwrap_or([0; 3]),
        );
        values.extend(
            world
                .bodies
                .linear_velocity(handle)
                .map(|value| {
                    [
                        u64::from(value.x.to_bits()),
                        u64::from(value.y.to_bits()),
                        u64::from(value.z.to_bits()),
                    ]
                })
                .unwrap_or([0; 3]),
        );
        values.extend(
            world
                .bodies
                .angular_velocity(handle)
                .map(|value| {
                    [
                        u64::from(value.x.to_bits()),
                        u64::from(value.y.to_bits()),
                        u64::from(value.z.to_bits()),
                    ]
                })
                .unwrap_or([0; 3]),
        );
        values.extend(
            world
                .bodies
                .orientation(handle)
                .map(|value| {
                    [
                        u64::from(value.x.to_bits()),
                        u64::from(value.y.to_bits()),
                        u64::from(value.z.to_bits()),
                        u64::from(value.w.to_bits()),
                    ]
                })
                .unwrap_or([0; 4]),
        );
    }
    values
}

/// The channel ships off: a default-constructed configuration must be a no-op.
#[test]
fn the_channel_is_off_by_default_and_never_touches_the_world() {
    let mut world = empty_world();
    let body = spawn_prism_body(&mut world, Vec3::new(0.0, 0.0, 0.0), BOX_MASS_G);
    assert!(world
        .bodies
        .set_linear_velocity(body, Vec3::new(1.0, -2.0, 3.0)));

    let mut channel = SdfHydroChannel::new(SdfHydroConfig::DISABLED, 4).expect("channel");
    assert_eq!(channel.config(), SdfHydroConfig::DISABLED);
    assert!(!channel.config().enabled);
    channel.set_bodies(&[prism(body)]).expect("bodies");

    let lake = FlatLake::still(0);
    let before = world_fingerprint(&world, &[body]);
    let report = hydro_tick(&mut channel, &mut world, &lake).expect("disabled tick");

    assert_eq!(report, SdfHydroReport::default());
    assert_eq!(report.writes, 0);
    assert_eq!(
        lake.calls.get(),
        0,
        "a disabled channel must not probe the surface"
    );
    assert_eq!(world_fingerprint(&world, &[body]), before);
    assert_eq!(channel.tick(), 1);
    println!(
        "disabled channel: writes={} samples={} report={:?}",
        report.writes,
        lake.calls.get(),
        report
    );
}

/// Fully out of the water means exactly zero, at both the "above" and the
/// "touching" placements: the second is where a rounding path would leak half a
/// millimetre per second of impulse.
#[test]
fn a_fully_dry_body_receives_exactly_zero_impulse() {
    for centre_y_m in [0.5_f32, 0.05] {
        let mut world = empty_world();
        let body = spawn_prism_body(&mut world, Vec3::new(0.0, centre_y_m, 0.0), BOX_MASS_G);
        let mut channel = channel_with(&[prism(body)]);
        let lake = FlatLake::still(0);
        let before = world_fingerprint(&world, &[body]);

        let report = hydro_tick(&mut channel, &mut world, &lake).expect("dry tick");
        assert_eq!(report.candidates, 1);
        assert_eq!(report.sampled, 1);
        assert_eq!(report.immersed, 0);
        assert_eq!(report.dry, 1);
        assert_eq!(report.writes, 0);
        assert_eq!(report.buoyancy_dv_mm_s, 0);
        assert_eq!(report.displaced_volume_mm3, 0);
        assert_eq!(report.drag_dv_mm_s, [0_i128; 3]);

        let state = channel.states()[0];
        assert_eq!(state.immersion, SdfHydroImmersion::Dry);
        assert_eq!(state.submerged_height_mm, 0);
        assert_eq!(state.submerged_volume_mm3, 0);
        assert_eq!(state.buoyancy_dv_mm_s, 0);
        assert_eq!(state.drag_dv_mm_s, [0_i128; 3]);
        assert_eq!(state.next_velocity_mm_s, state.velocity_mm_s);
        assert_eq!(
            world_fingerprint(&world, &[body]),
            before,
            "centre {centre_y_m} m must not be written"
        );
        println!(
            "dry at centre {centre_y_m} m: submerged={} mm volume={} dv={}",
            state.submerged_height_mm, state.submerged_volume_mm3, state.buoyancy_dv_mm_s
        );
    }
}

/// A fully submerged prism has the analytic buoyant acceleration
/// `g * dt * rho_fluid / rho_body`; the integer model must reproduce it to
/// within the half-unit rounding of one millimetre per second.
#[test]
fn a_fully_submerged_body_gets_the_analytic_buoyant_acceleration() {
    let mut world = empty_world();
    // One full height below the surface: the whole 100 mm prism is under water.
    let body = spawn_prism_body(&mut world, Vec3::new(0.0, -0.1, 0.0), BOX_MASS_G);
    let mut channel = channel_with(&[prism(body)]);
    let lake = FlatLake::still(0);

    let report = hydro_tick(&mut channel, &mut world, &lake).expect("submerged tick");
    assert_eq!(report.fully_submerged, 1);
    assert_eq!(report.immersed, 1);
    let state = channel.states()[0];
    assert_eq!(state.immersion, SdfHydroImmersion::Submerged);
    assert_eq!(state.submerged_height_mm, i64::from(BOX_HEIGHT_MM));
    assert_eq!(state.submerged_volume_mm3, 1_000_000);

    let body_density = BOX_MASS_G as f64 / (BOX_AREA_MM2 as f64 * f64::from(BOX_HEIGHT_MM) / 1.0e6);
    let analytic = f64::from(GRAVITY_MM_S2)
        * (f64::from(DT_US) * 1.0e-6)
        * (f64::from(SDF_HYDRO_WATER_DENSITY_KG_M3) / body_density);
    let measured = state.buoyancy_dv_mm_s as f64;
    assert!(
        (measured - analytic).abs() <= 0.5,
        "measured {measured} mm/s must round the analytic {analytic} mm/s"
    );
    // The integer form of the same expression, evaluated independently here.
    let numerator = 1_000_i128 * 1_000_000 * i128::from(GRAVITY_MM_S2) * i128::from(DT_US);
    let denominator = 1_000_000_000_000_i128 * i128::from(BOX_MASS_G);
    let expected = (numerator + denominator / 2) / denominator;
    assert_eq!(state.buoyancy_dv_mm_s, expected);
    assert_eq!(state.buoyancy_dv_mm_s, 327);

    let expected_velocity = (state.next_velocity_mm_s[1] as f64 * 1.0e-3) as f32;
    let committed = world.bodies.linear_velocity(body).expect("velocity").y;
    assert_eq!(committed.to_bits(), expected_velocity.to_bits());
    println!(
        "submerged: volume={} mm3 dv={} mm/s (analytic {analytic:.4}) -> v.y={committed} m/s",
        state.submerged_volume_mm3, state.buoyancy_dv_mm_s
    );
}

/// Submerged height, submerged volume and buoyant impulse must all be monotone
/// in the water level, and exactly flat outside the prism.
#[test]
fn partial_immersion_grows_monotonically_with_the_water_level() {
    let mut previous_height = -1_i64;
    let mut previous_volume = -1_i128;
    let mut previous_impulse = -1_i128;
    let mut trace = Vec::new();
    for step in 0..=40 {
        let level_mm = -200 + step * 10;
        let mut world = empty_world();
        let body = spawn_prism_body(&mut world, Vec3::ZERO, BOX_MASS_G);
        let mut channel = channel_with(&[prism(body)]);
        hydro_tick(&mut channel, &mut world, &FlatLake::still(level_mm)).expect("tick");
        let state = channel.states()[0];
        assert!(
            state.submerged_height_mm >= previous_height,
            "height dropped at level {level_mm}"
        );
        assert!(state.submerged_volume_mm3 >= previous_volume);
        assert!(state.buoyancy_dv_mm_s >= previous_impulse);
        previous_height = state.submerged_height_mm;
        previous_volume = state.submerged_volume_mm3;
        previous_impulse = state.buoyancy_dv_mm_s;
        trace.push((level_mm, state.submerged_height_mm, state.buoyancy_dv_mm_s));
    }
    assert_eq!(trace[0].1, 0, "level -200 mm is below the 100 mm prism");
    assert_eq!(trace[0].2, 0);
    assert_eq!(
        trace.last().expect("trace").1,
        i64::from(BOX_HEIGHT_MM),
        "level +200 mm covers the whole prism"
    );
    assert_eq!(trace.last().expect("trace").2, 327);
    for window in trace.windows(2) {
        assert!(window[1].1 >= window[0].1);
    }
    println!(
        "monotone draft: {:?} .. {:?}",
        trace[0],
        trace.last().expect("trace")
    );
}

/// A prism dropped from dry air into the lake settles at its analytic draft.
///
/// The harness applies gravity itself (the world does not integrate without a
/// driver) and then integrates the position, which is exactly the order a caller
/// with a water volume would use: gravity, contact solve, hydrodynamics,
/// integrate.
#[test]
fn a_free_prism_settles_at_its_analytic_draft() {
    let (trace, depths) = settle_run(1_800);
    let settled = depths.last().copied().expect("depths");
    let centre_mm = trace.0;
    assert!(
        (settled - BOX_DRAFT_MM).abs() <= 2,
        "settled draft {settled} mm must match the analytic {BOX_DRAFT_MM} mm"
    );
    assert!(
        centre_mm.abs() <= 2,
        "settled centre {centre_mm} mm must put the base at the analytic -{BOX_DRAFT_MM} mm"
    );
    assert!(
        trace.1.abs() <= 20.0,
        "residual speed {} mm/s must stay near rest",
        trace.1
    );
    println!(
        "settle: final centre={centre_mm} mm draft={settled} mm residual speed={:.3} mm/s",
        trace.1
    );
}

/// Drives the drop. Returns `(centre_mm, speed_mm_s)` at the end plus the draft
/// trace, so the determinism test can compare two whole runs.
fn settle_run(ticks: usize) -> ((i64, f64), Vec<i64>) {
    let mut world = empty_world();
    let body = spawn_prism_body(&mut world, Vec3::new(0.0, 0.3, 0.0), BOX_MASS_G);
    let damped = prism(body).with_drag(4 * 65_536, 0);
    let mut channel = channel_with(&[damped]);
    let lake = FlatLake::still(0);
    let mut depths = Vec::with_capacity(ticks);
    for _ in 0..ticks {
        // Hydrodynamics damp the velocity *entering* the step, then gravity
        // accelerates it, then the position integrates. That order is what makes
        // the discrete equilibrium equal the analytic draft: the drag term is a
        // multiple of the incoming velocity, so it vanishes exactly at rest.
        let report = hydro_tick(&mut channel, &mut world, &lake).expect("tick");
        assert!(report.immersed <= 1);
        assert!(report.springs_are_stable());
        depths.push(channel.states()[0].submerged_height_mm);
        let velocity = world.bodies.linear_velocity(body).expect("velocity");
        assert!(world
            .bodies
            .set_linear_velocity(body, velocity - Vec3::Y * GRAVITY_F32 * DT));
        let velocity = world.bodies.linear_velocity(body).expect("velocity");
        let position = world.bodies.position(body).expect("position");
        assert!(world.bodies.set_position(body, position + velocity * DT));
    }
    let position = world.bodies.position(body).expect("position");
    let velocity = world.bodies.linear_velocity(body).expect("velocity");
    let centre_mm = (f64::from(position.y) * 1_000.0).round() as i64;
    let speed_mm_s = f64::from(velocity.y) * 1_000.0;
    ((centre_mm, speed_mm_s), depths)
}

/// The implicit drag step is non-expansive, opposes the relative motion, and is
/// monotone in the coefficient — for coefficients all the way to `u32::MAX`.
///
/// An explicit discretisation `r -= k1 * dt * r` diverges once `k1 * dt > 2`;
/// this test is the evidence that the implicit form has no such edge.
#[test]
fn the_implicit_drag_step_is_never_expansive_at_any_coefficient() {
    let mut previous_speed = u64::MAX;
    let mut rows = Vec::new();
    for (linear_q16, quadratic_q16) in [
        (0_u32, 0_u32),
        (1, 0),
        (65_536, 0),
        (u32::MAX, 0),
        (0, u32::MAX),
        (1, u32::MAX),
        (u32::MAX, u32::MAX),
    ] {
        let mut world = empty_world();
        let body = spawn_prism_body(&mut world, Vec3::ZERO, BOX_MASS_G);
        assert!(world
            .bodies
            .set_linear_velocity(body, Vec3::new(1_000.0, 0.0, 500.0)));
        let damped = prism(body).with_drag(linear_q16, quadratic_q16);
        let mut channel = channel_with(&[damped]);
        let lake = FlatLake::flowing(0, [10, 0, -10]);
        hydro_tick(&mut channel, &mut world, &lake).expect("tick");
        let state = channel.states()[0];
        assert_eq!(state.immersion, SdfHydroImmersion::Partial);

        for axis in 0..3 {
            let relative = state.velocity_mm_s[axis] - i64::from(state.sample.flow_mm_s[axis]);
            let drag = state.drag_dv_mm_s[axis];
            assert!(
                drag.abs() <= i128::from(relative).abs(),
                "{linear_q16}/{quadratic_q16} axis {axis}: drag {drag} expanded the relative {relative}"
            );
            assert!(
                drag == 0 || (drag > 0) != (relative > 0),
                "{linear_q16}/{quadratic_q16} axis {axis}: drag {drag} pushed along the relative {relative}"
            );
            let expected = state.velocity_mm_s[axis]
                + i64::try_from(drag).expect("drag fits")
                + if axis == 1 {
                    i64::try_from(state.buoyancy_dv_mm_s).expect("buoyancy fits")
                } else {
                    0
                };
            assert_eq!(state.next_velocity_mm_s[axis], expected);
        }

        let speed = (state.next_velocity_mm_s[0] - i64::from(state.sample.flow_mm_s[0]))
            .unsigned_abs()
            .max(
                (state.next_velocity_mm_s[2] - i64::from(state.sample.flow_mm_s[2])).unsigned_abs(),
            );
        assert!(
            speed <= previous_speed,
            "{linear_q16}/{quadratic_q16} moved the body faster than a weaker coefficient"
        );
        previous_speed = speed;
        rows.push((linear_q16, quadratic_q16, speed));
    }
    assert_eq!(rows.first().expect("rows").2, 999_990, "no drag at all");
    assert_eq!(
        rows.last().expect("rows").2,
        0,
        "an infinite coefficient must leave the body exactly at the fluid velocity"
    );
    println!("drag coefficient sweep (q16 -> remaining |v| mm/s): {rows:?}");
}

/// Zero coefficients must be a bit-exact no-op, not an approximation of one.
#[test]
fn zero_drag_coefficients_are_a_bit_exact_no_op() {
    let mut world = empty_world();
    let body = spawn_prism_body(&mut world, Vec3::ZERO, BOX_MASS_G);
    assert!(world
        .bodies
        .set_linear_velocity(body, Vec3::new(1.234, 0.0, -5.678)));
    let mut channel = channel_with(&[prism(body)]);
    let lake = FlatLake::flowing(0, [123, -456, 789]);
    hydro_tick(&mut channel, &mut world, &lake).expect("tick");
    let state = channel.states()[0];
    assert_eq!(state.drag_dv_mm_s, [0_i128; 3]);
    for axis in [0_usize, 2] {
        assert_eq!(state.next_velocity_mm_s[axis], state.velocity_mm_s[axis]);
    }
    assert_eq!(
        state.velocity_mm_s[1] + i64::try_from(state.buoyancy_dv_mm_s).expect("fits"),
        state.next_velocity_mm_s[1]
    );
    println!(
        "zero drag: pre={:?} post={:?} flow={:?}",
        state.velocity_mm_s, state.next_velocity_mm_s, state.sample.flow_mm_s
    );
}

/// The three budgets, each lowered by exactly one below the observed
/// requirement, must reject before any write.
#[test]
fn each_budget_minus_one_rejects_before_any_write() {
    let full = enabled_config();
    let mut scene = budget_scene(full);
    let baseline = hydro_tick(&mut scene.channel, &mut scene.world, &scene.lake).expect("baseline");
    assert_eq!(baseline.sampled, 3);
    assert_eq!(baseline.immersed, 2);
    assert_eq!(baseline.fully_submerged, 1);
    assert_eq!(baseline.partial, 1);
    assert_eq!(baseline.dry, 1);
    assert_eq!(
        baseline.work,
        3 * SDF_HYDRO_WORK_PER_SAMPLE + 2 * SDF_HYDRO_WORK_PER_BODY
    );
    assert_eq!(baseline.work, 19);

    assert_eq!(
        assert_rejected(&mut scene, SdfHydroConfig::new(GRAVITY_MM_S2, 2, 8, 4_096)),
        SdfHydroError::SampleBudgetExceeded {
            required: 3,
            limit: 2
        }
    );
    assert_eq!(
        assert_rejected(&mut scene, SdfHydroConfig::new(GRAVITY_MM_S2, 8, 1, 4_096)),
        SdfHydroError::ImmersionBudgetExceeded {
            required: 2,
            limit: 1
        }
    );
    assert_eq!(
        assert_rejected(&mut scene, SdfHydroConfig::new(GRAVITY_MM_S2, 8, 8, 18)),
        SdfHydroError::WorkBudgetExceeded {
            required: 19,
            limit: 18
        }
    );

    // Nothing was consumed by the three rejections: the same scene still ticks.
    let repeated = hydro_tick(&mut scene.channel, &mut scene.world, &scene.lake).expect("repeat");
    assert_eq!(repeated.sampled, 3);
    assert_eq!(repeated.immersed, 2);
    println!("budget scene baseline={baseline:?} repeated={repeated:?}");
}

/// Three bodies: one fully submerged, one half, one dry.
struct BudgetScene {
    world: PhysicsWorld,
    channel: SdfHydroChannel,
    handles: Vec<BodyHandle>,
    lake: FlatLake,
}

fn budget_scene(config: SdfHydroConfig) -> BudgetScene {
    let mut world = empty_world();
    let submerged = spawn_prism_body(&mut world, Vec3::new(0.0, -0.1, 0.0), BOX_MASS_G);
    let half = spawn_prism_body(&mut world, Vec3::new(0.0, 0.0, 0.0), BOX_MASS_G);
    let dry = spawn_prism_body(&mut world, Vec3::new(0.0, 0.5, 0.0), BOX_MASS_G);
    let bodies = [prism(submerged), prism(half), prism(dry)];
    let mut channel = SdfHydroChannel::new(config, 8).expect("channel");
    channel.set_bodies(&bodies).expect("bodies");
    BudgetScene {
        world,
        channel,
        handles: vec![submerged, half, dry],
        lake: FlatLake::still(0),
    }
}

/// Applies `config`, runs one tick, and proves the rejection changed nothing.
fn assert_rejected(scene: &mut BudgetScene, config: SdfHydroConfig) -> SdfHydroError {
    scene.channel.set_config(config).expect("config");
    let before_world = world_fingerprint(&scene.world, &scene.handles);
    let before_report = scene.channel.last_report();
    let before_states = scene.channel.states().to_vec();
    let before_tick = scene.channel.tick();

    scene.channel.begin_tick().expect("begin");
    let outcome = scene.channel.solve(&mut scene.world, DT_US, &scene.lake);
    scene.channel.end_tick().expect("end");

    assert_eq!(
        world_fingerprint(&scene.world, &scene.handles),
        before_world,
        "a rejected tick must not write to the world"
    );
    assert_eq!(scene.channel.last_report(), before_report);
    assert_eq!(scene.channel.states(), before_states.as_slice());
    assert_eq!(scene.channel.tick(), before_tick + 1);
    scene.channel.set_config(enabled_config()).expect("restore");
    let error = outcome.expect_err("the budget must reject");
    println!("rejected with {error}");
    error
}

/// The surface must be probed exactly once per body per tick.
#[test]
fn the_surface_is_probed_exactly_once_per_body_per_tick() {
    let mut world = empty_world();
    let first = spawn_prism_body(&mut world, Vec3::new(-0.2, 0.0, 0.0), BOX_MASS_G);
    let second = spawn_prism_body(&mut world, Vec3::new(0.2, 0.0, 0.0), BOX_MASS_G);
    let mut channel = channel_with(&[prism(first), prism(second)]);
    let lake = Ladder {
        start_mm: 0,
        step_mm: 1_000,
        calls: Cell::new(0),
    };

    let report = hydro_tick(&mut channel, &mut world, &lake).expect("first tick");
    assert_eq!(report.sampled, 2);
    assert_eq!(lake.calls.get(), 2);
    let mut levels: Vec<i32> = channel
        .states()
        .iter()
        .map(|state| state.sample.level_mm)
        .collect();
    levels.sort_unstable();
    assert_eq!(levels, vec![0, 1_000], "each body keeps its own snapshot");

    hydro_tick(&mut channel, &mut world, &lake).expect("second tick");
    assert_eq!(lake.calls.get(), 4);
    let mut levels: Vec<i32> = channel
        .states()
        .iter()
        .map(|state| state.sample.level_mm)
        .collect();
    levels.sort_unstable();
    assert_eq!(levels, vec![2_000, 3_000]);
    println!(
        "ladder probes after two ticks: {} levels={levels:?}",
        lake.calls.get()
    );
}

/// Two independent runs of the same scene must agree bit for bit, including the
/// per-tick published state.
#[test]
fn two_independent_runs_are_bit_identical() {
    let (first, _) = settle_run(240);
    let (second, _) = settle_run(240);
    assert_eq!(first, second);
    assert_eq!(hydro_trace(240), hydro_trace(240));
    println!(
        "two runs agree: centre={} mm speed={:.6} mm/s",
        first.0, first.1
    );
}

/// Per-tick bit trace of the whole published state.
fn hydro_trace(ticks: usize) -> Vec<u64> {
    let mut world = empty_world();
    let body = spawn_prism_body(&mut world, Vec3::new(0.0, 0.3, 0.0), BOX_MASS_G);
    let damped = prism(body).with_drag(4 * 65_536, 65_536);
    let mut channel = channel_with(&[damped]);
    let lake = FlatLake::flowing(0, [30, 0, -30]);
    let mut trace = Vec::with_capacity(ticks);
    for _ in 0..ticks {
        let report = hydro_tick(&mut channel, &mut world, &lake).expect("tick");
        let velocity = world.bodies.linear_velocity(body).expect("velocity");
        assert!(world
            .bodies
            .set_linear_velocity(body, velocity - Vec3::Y * GRAVITY_F32 * DT));
        trace.extend(world_fingerprint(&world, &[body]));
        trace.push(report.buoyancy_dv_mm_s as u64);
        trace.push(report.displaced_volume_mm3 as u64);
        trace.push(report.work);
        trace.push(u64::from(report.max_spring_q16));
        let state = channel.states()[0];
        trace.push(state.submerged_height_mm as u64);
        trace.push(state.submerged_volume_mm3 as u64);
        for axis in 0..3 {
            trace.push(state.next_velocity_mm_s[axis] as u64);
            trace.push(state.drag_dv_mm_s[axis] as u64);
        }
        let velocity = world.bodies.linear_velocity(body).expect("velocity");
        let position = world.bodies.position(body).expect("position");
        assert!(world.bodies.set_position(body, position + velocity * DT));
    }
    trace
}

/// A contact scene with the channel wired in but disabled must be bit-identical
/// to the same scene with no channel at all.
#[test]
fn the_channel_off_leaves_the_contact_scene_bit_identical() {
    let without = contact_scene_trace(60, false);
    let with_disabled = contact_scene_trace(60, true);
    assert_eq!(without.1.len(), with_disabled.1.len());
    assert_eq!(without, with_disabled);
    let contacts = without.0;
    assert!(contacts > 0, "the scene must actually produce contacts");
    println!(
        "contact scene: {} contacts, {} fingerprint words, identical with the channel wired off",
        contacts,
        without.1.len()
    );
}

/// The channel must never create, remove or mutate a cached contact record.
#[test]
fn the_channel_never_creates_a_contact_record() {
    let mut world = empty_world();
    let ground = spawn_ground(&mut world);
    let spheres = spawn_spheres(&mut world, &[0.1, 0.3, 0.5, 0.7, 0.9]);
    let mut batch = sphere_batch(&spheres, ground);
    let snapshot = ground_snapshot();
    let mut cache = cache_with(16, 8, 3, 0.8);
    for _ in 0..30 {
        stack_tick(&mut world, &mut cache, &mut batch, &snapshot, &spheres);
    }
    let keys_before: Vec<(u32, u32, u32, u32, u32, u32)> = cache
        .contacts()
        .iter()
        .map(|contact| contact.key().sort_key())
        .collect();
    let impulses_before: Vec<u32> = cache
        .contacts()
        .iter()
        .map(|contact| contact.normal_impulse().to_bits())
        .collect();
    assert!(!keys_before.is_empty());
    let tick_before = cache.tick();
    let report_before = cache.last_solve_report();

    let hydro_bodies: Vec<SdfHydroBody> = spheres.iter().map(|&body| prism(body)).collect();
    let mut channel = channel_with(&hydro_bodies);
    // Above the settled stack, so every sphere is fully submerged and the
    // channel really does write velocities.
    let lake = FlatLake::still(500);
    let mut written = 0;
    for _ in 0..30 {
        written += hydro_tick(&mut channel, &mut world, &lake)
            .expect("hydro tick")
            .writes;
    }
    assert!(written > 0, "the hydro channel must actually have acted");

    let keys_after: Vec<(u32, u32, u32, u32, u32, u32)> = cache
        .contacts()
        .iter()
        .map(|contact| contact.key().sort_key())
        .collect();
    let impulses_after: Vec<u32> = cache
        .contacts()
        .iter()
        .map(|contact| contact.normal_impulse().to_bits())
        .collect();
    assert_eq!(keys_before, keys_after, "contact keys must be untouched");
    assert_eq!(impulses_before, impulses_after);
    assert_eq!(cache.tick(), tick_before);
    assert_eq!(cache.last_solve_report(), report_before);
    println!(
        "{} cached contacts kept their keys and impulses across 30 hydro ticks ({} writes)",
        keys_before.len(),
        written
    );
}

/// A tilted prism's displaced volume against a voxel reference, checked against
/// the documented `(1 - cos theta) * height * area` bound.
#[test]
fn a_tilted_prism_volume_error_stays_within_the_documented_bound() {
    let mut rows = Vec::new();
    for degrees in [0_u32, 5, 10, 15, 20, 30] {
        let theta = (degrees as f32).to_radians();
        let centre_y_mm = -20.0_f32;
        let reference = voxel_submerged_volume_mm3(theta, centre_y_mm, 50.0, 40);
        let mut world = empty_world();
        let body = spawn_prism_body(
            &mut world,
            Vec3::new(0.0, centre_y_mm / 1_000.0, 0.0),
            BOX_MASS_G,
        );
        assert!(world
            .bodies
            .set_orientation(body, Quat::from_rotation_z(theta)));
        let mut channel = channel_with(&[prism(body)]);
        hydro_tick(&mut channel, &mut world, &FlatLake::still(0)).expect("tick");
        let modelled = channel.states()[0].submerged_volume_mm3 as f64;
        let error = (modelled - reference).abs();
        // `cos` comes from the rotation itself: the workspace forbids direct
        // float trig so a reference cannot depend on the platform libm.
        let cosine = f64::from((Quat::from_rotation_z(theta) * Vec3::Y).y);
        let bound = (1.0 - cosine) * f64::from(BOX_HEIGHT_MM) * BOX_AREA_MM2 as f64;
        assert!(
            error <= bound,
            "{degrees} deg: error {error} exceeds the documented bound {bound}"
        );
        rows.push((degrees, modelled, reference, error, bound));
        println!(
            "{degrees:2} deg: model={modelled:9.1} reference={reference:9.1} error={error:8.1} \
             ({:+.3}% of displaced) bound={bound:8.1}",
            100.0 * (modelled - reference) / reference
        );
    }
    assert_eq!(
        rows.first().expect("rows").3,
        0.0,
        "an upright prism is exact"
    );
}

/// Submerged volume of a `2 * half_mm` cube of depth `2 * half_mm` tilted by
/// `theta` about Z, by `n^3` voxel quadrature. Only `y` decides submersion, so
/// the `z` axis is integrated in closed form.
fn voxel_submerged_volume_mm3(theta: f32, centre_y_mm: f32, half_mm: f32, n: usize) -> f64 {
    // Rotation through `Quat` rather than `sin`/`cos`: the workspace disallows
    // direct float trig so the reference cannot depend on the platform libm.
    let rotation = Quat::from_rotation_z(theta);
    let mut inside = 0_u64;
    let step = 2.0 * half_mm / n as f32;
    for iy in 0..n {
        let local_y = -half_mm + (2.0 * iy as f32 + 1.0) * half_mm / n as f32;
        for ix in 0..n {
            let local_x = -half_mm + (2.0 * ix as f32 + 1.0) * half_mm / n as f32;
            let rotated = rotation * Vec3::new(local_x, local_y, 0.0);
            if rotated.y + centre_y_mm <= 0.0 {
                inside += 1;
            }
        }
    }
    inside as f64 * f64::from(step * step) * f64::from(2.0 * half_mm)
}

// ---------------------------------------------------------------------------
// Contact scene shared with the isolation tests.
//
// This is the analytic half-space plus unit-mass sphere stack from
// `sdf_contact_cache.rs`, repeated here so the channel's isolation is checked
// against a scene that has real cached contacts, warm-start impulses and a
// populated sleep registry.
// ---------------------------------------------------------------------------

fn ground_snapshot() -> SdfPhysicsSnapshot {
    let mut grid = SparseSdfBrickGrid::new(2, 1).expect("grid");
    for brick_y in 0..=6 {
        let edge = i64::from(grid.brick_size());
        let mut samples = Vec::new();
        for _z in 0..edge {
            for y in 0..edge {
                for _x in 0..edge {
                    let lattice_y = i64::from(brick_y) * edge + y;
                    samples.push(i16::try_from(lattice_y).expect("field fits i16"));
                }
            }
        }
        grid.insert_brick(BrickCoord::new(0, brick_y, 0, 0), samples)
            .expect("brick");
    }
    let transform = WorldSdfTransform::new([0, 0, 0], 100, 100).expect("transform");
    WorldSdfPhysicsBridge::new(SdfPhysicsBridgeBudget::new(32, 1024, 65_536).expect("budget"))
        .stage(WorldSdfSnapshot::new(transform, 7, grid))
        .expect("snapshot")
}

fn spawn_ground(world: &mut PhysicsWorld) -> BodyHandle {
    world.spawn(BodyDesc::static_at(Vec3::ZERO).with_material(PhysicsMaterial::DEFAULT))
}

fn spawn_spheres(world: &mut PhysicsWorld, positions: &[f32]) -> Vec<BodyHandle> {
    let mut handles = Vec::new();
    for &height in positions {
        handles.push(
            world.spawn(
                BodyDesc::dynamic_at(Vec3::new(0.0, height, 0.0))
                    .with_mass_properties(UNIT_MASS)
                    .with_material(PhysicsMaterial::DEFAULT),
            ),
        );
    }
    handles
}

fn sphere_batch(bodies: &[BodyHandle], world_body: BodyHandle) -> SdfSphereContactBatch {
    let spheres: Vec<SdfSphereBody> = bodies
        .iter()
        .map(|&body| SdfSphereBody {
            body,
            radius_mm: RADIUS_MM,
        })
        .collect();
    let limits = SdfSphereBatchLimits::new(8, 8, 8, 8 * size_of::<ContactManifold>());
    SdfSphereContactBatch::new(spheres, world_body, [0, 0, 0], 0, limits).expect("batch")
}

fn cache_with(max_contacts: usize, per_tick: usize, ttl: u32, warm_start: f32) -> SdfContactCache {
    let solver = SdfContactSolverConfig {
        warm_start,
        velocity_iterations: 1,
        ..SdfContactSolverConfig::default()
    };
    SdfContactCache::new(
        SdfContactCacheLimits::new(max_contacts, per_tick, ttl, 8),
        solver,
        SdfContactMaterial::default(),
    )
    .expect("cache")
}

fn stack_tick(
    world: &mut PhysicsWorld,
    cache: &mut SdfContactCache,
    batch: &mut SdfSphereContactBatch,
    snapshot: &SdfPhysicsSnapshot,
    spheres: &[BodyHandle],
) -> SdfContactSolveReport {
    for &body in spheres {
        let velocity = world.bodies.linear_velocity(body).expect("velocity");
        assert!(world
            .bodies
            .set_linear_velocity(body, velocity - Vec3::Y * GRAVITY_F32 * DT));
    }
    cache.begin_tick().expect("begin tick");
    cache.generate(batch, snapshot, world).expect("generate");
    let shape = ColliderShape::Sphere { radius: RADIUS_M };
    for pair in spheres.windows(2) {
        let position_a = world.bodies.position(pair[0]).expect("position");
        let position_b = world.bodies.position(pair[1]).expect("position");
        let manifold = generate_contact(
            &shape,
            &Isometry::new(position_a, Quat::IDENTITY),
            &shape,
            &Isometry::new(position_b, Quat::IDENTITY),
        );
        if let Some(manifold) = manifold {
            let manifold = manifold.with_bodies(pair[0], pair[1]);
            cache
                .ingest_manifold(&manifold, 0, world)
                .expect("ingest sphere pair");
        }
    }
    let report = cache.solve(world, DT).expect("solve");
    for &body in spheres {
        let velocity = world.bodies.linear_velocity(body).expect("velocity");
        let position = world.bodies.position(body).expect("position");
        assert!(world.bodies.set_position(body, position + velocity * DT));
    }
    cache.end_tick().expect("end tick");
    report
}

/// `(contact count, fingerprint words)` of the contact scene, optionally with a
/// disabled hydro channel wired to the same bodies.
fn contact_scene_trace(ticks: usize, wire_channel: bool) -> (usize, Vec<u64>) {
    let mut world = empty_world();
    let ground = spawn_ground(&mut world);
    let spheres = spawn_spheres(&mut world, &[0.1, 0.3, 0.5, 0.7, 0.9]);
    let mut batch = sphere_batch(&spheres, ground);
    let snapshot = ground_snapshot();
    let mut cache = cache_with(16, 8, 3, 0.8);
    let hydro_bodies: Vec<SdfHydroBody> = spheres.iter().map(|&body| prism(body)).collect();
    let mut channel =
        SdfHydroChannel::new(SdfHydroConfig::DISABLED, spheres.len()).expect("channel");
    channel.set_bodies(&hydro_bodies).expect("bodies");
    let lake = FlatLake::still(0);
    let mut trace = Vec::new();
    for _ in 0..ticks {
        stack_tick(&mut world, &mut cache, &mut batch, &snapshot, &spheres);
        if wire_channel {
            let report = hydro_tick(&mut channel, &mut world, &lake).expect("disabled tick");
            assert_eq!(report, SdfHydroReport::default());
            assert_eq!(lake.calls.get(), 0);
        }
        trace.extend(world_fingerprint(&world, &spheres));
        for contact in cache.contacts() {
            trace.push(u64::from(contact.normal_impulse().to_bits()));
            trace.extend(
                contact
                    .tangent_impulse()
                    .iter()
                    .map(|value| u64::from(value.to_bits())),
            );
            trace.extend(
                contact
                    .rolling_impulse()
                    .iter()
                    .map(|value| u64::from(value.to_bits())),
            );
        }
    }
    (cache.contacts().len(), trace)
}
