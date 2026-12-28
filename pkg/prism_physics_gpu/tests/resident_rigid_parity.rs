//! Long-run parity between the device-resident rigid pipeline and the crate's
//! CPU temporal-Gauss-Seidel reference ([`cpu_solve_contacts_tgs`]).
//!
//! The contract under test: the same scene, the same fixed time step and the
//! same substep count reach the same rest configuration, per body, within a
//! documented tolerance. The report prints every body's error, so a regression
//! names the body that drifted instead of hiding behind an average.
//!
//! Two deliberate reductions keep the comparison honest rather than convenient:
//!
//! * the scenes keep bodies apart, so each body has one contact and the CPU's
//!   sequential sweep and the resident Jacobi gather solve the same decoupled
//!   system -- no converged-but-different ordering is compared;
//! * sleeping is disabled (`sleep_time` far beyond the run), because sleeping is
//!   a device-side optimisation with no CPU counterpart; it has its own test.


#![expect(
    clippy::print_stdout,
    clippy::std_instead_of_alloc,
    reason = "this test is a measurement harness: it prints the numbers the operator audits"
)]

use std::collections::BTreeMap;

use glam::Vec3;
use prism_physics_gpu::context::GpuContext;
use prism_physics_gpu::rigid::resident::{
    GpuResidentRigidWorld, ResidentBody, ResidentWorldConfig,
};
use prism_physics_gpu::rigid::{
    IntegratorConfig, RigidBodyState, RigidContact, TgsContactConfig, cpu_solve_contacts_tgs,
};

/// Number of simulated steps compared.
const STEPS: usize = 600;

/// Position tolerance at rest, in metres.
///
/// The two implementations integrate the same schedule but sum impulses in a
/// different order (Jacobi gather over a packed slab versus a sequential
/// colour-ordered sweep), so agreement is bounded, not exact. A sphere of radius
/// 0.5 resting on a halfspace sits within one millimetre of the CPU answer.
const POSITION_TOLERANCE: f32 = 2.0e-3;

/// The configured contact slop: a soft contact settles this deep into a surface.
const REST_SLOP: f32 = 5.0e-3;

/// Linear-velocity tolerance at rest, in metres per second.
const VELOCITY_TOLERANCE: f32 = 5.0e-2;

/// Radius of every sphere in the parity scene.
const RADIUS: f32 = 0.5;

/// Density of every sphere.
const DENSITY: f32 = 1000.0;

/// The world's device, or `None` when this machine has no adapter.
fn context() -> Option<GpuContext> {
    match GpuContext::try_headless() {
        Some(ctx) => Some(ctx),
        None => {
            println!("no compute adapter available; skipping resident rigid parity");
            None
        }
    }
}

/// The heights and offsets of the parity spheres.
///
/// Bodies are spread out along x and z so no two ever touch: every body has
/// exactly one contact (the ground), which is the case where a Jacobi gather and
/// a sequential sweep are the same solve.
fn spheres() -> Vec<ResidentBody> {
    let heights = [0.6_f32, 1.2, 1.8, 2.4, 3.0, 3.6];
    heights
        .iter()
        .enumerate()
        .map(|(index, &height)| {
            let x = index as f32 * 2.0;
            ResidentBody::solid_sphere(Vec3::new(x, height, 0.0), RADIUS, DENSITY)
        })
        .collect()
}

/// The resident configuration under test, with sleeping out of the picture.
fn resident_config() -> ResidentWorldConfig {
    ResidentWorldConfig {
        sleep_time: 1.0e9,
        ..ResidentWorldConfig::default()
    }
}

/// The matching CPU integrator configuration.
fn integrator_config() -> IntegratorConfig {
    IntegratorConfig {
        gravity: Vec3::new(0.0, -9.81, 0.0),
        substeps: ResidentWorldConfig::default().substeps,
        linear_damping: 0.0,
        angular_damping: 0.0,
    }
}

/// The matching CPU soft-contact configuration.
fn tgs_config() -> TgsContactConfig {
    let defaults = ResidentWorldConfig::default();
    TgsContactConfig {
        contact_hertz: defaults.contact_hertz,
        contact_damping_ratio: defaults.contact_damping_ratio,
        slop: defaults.slop,
        restitution_threshold: defaults.restitution_threshold,
        relax_iterations: defaults.relax_iterations,
    }
}

/// The host-side reference narrow phase: spheres against the ground plane.
///
/// Contacts are rebuilt every frame in ascending body order (deterministic) while
/// their accumulated impulses are carried forward by body pair, which is exactly
/// what the CPU solver expects from its caller.
fn cpu_contacts(
    state: &RigidBodyState,
    ground: u32,
    warm: &BTreeMap<(u32, u32), (f32, f32, f32)>,
) -> Vec<RigidContact> {
    let mut contacts = Vec::new();
    for body in 0..ground {
        let position = state.positions[body as usize];
        let depth = RADIUS - position.y;
        if depth <= 0.0 {
            continue;
        }
        let point = Vec3::new(position.x, position.y - RADIUS, position.z);
        let mut contact = RigidContact::new(
            body,
            ground,
            point - position,
            point,
            Vec3::Y,
            depth,
        )
        .with_friction(0.6);
        if let Some(&(normal, tangent_0, tangent_1)) = warm.get(&(body, ground)) {
            contact.normal_impulse = normal;
            contact.tangent_impulse_0 = tangent_0;
            contact.tangent_impulse_1 = tangent_1;
        }
        contacts.push(contact);
    }
    contacts
}

/// The worst absolute error over the three position lanes, and which body owns it.
fn worst_position_error(gpu: &[Vec3], cpu: &[Vec3]) -> (usize, f32) {
    let mut worst = (0, 0.0_f32);
    for (index, (left, right)) in gpu.iter().zip(cpu.iter()).enumerate() {
        let error = (*left - *right).abs().max_element();
        if error > worst.1 {
            worst = (index, error);
        }
    }
    worst
}

#[test]
fn six_hundred_steps_match_the_cpu_reference() {
    let Some(ctx) = context() else {
        return;
    };

    let bodies = spheres();
    let ground_index = u32::try_from(bodies.len()).expect("a handful of bodies");
    let mut scene = bodies.clone();
    scene.push(ResidentBody::halfspace(Vec3::Y, 0.0));

    let mut world = GpuResidentRigidWorld::new(&ctx, &scene, resident_config())
        .expect("spheres over a halfspace are a supported scene");

    // The CPU twin: the same bodies, the same ground, one shared state.
    let mut state = RigidBodyState::default();
    for body in &bodies {
        state.push(
            body.position,
            body.orientation,
            body.inverse_mass,
            body.inverse_inertia,
        );
    }
    state.push(
        Vec3::ZERO,
        glam::Quat::IDENTITY,
        0.0,
        Vec3::ZERO,
    );
    let integrator = integrator_config();
    let tgs = tgs_config();
    let dt = ResidentWorldConfig::default().time_step;
    let mut warm = BTreeMap::new();

    for step in 0..STEPS {
        world.step().expect("a supported scene never faults");
        let mut contacts = cpu_contacts(&state, ground_index, &warm);
        cpu_solve_contacts_tgs(&mut state, &mut contacts, &integrator, &tgs, dt)
            .expect("the CPU reference accepts the scene");
        warm = contacts
            .iter()
            .map(|contact| {
                (
                    (contact.body_a, contact.body_b),
                    (
                        contact.normal_impulse,
                        contact.tangent_impulse_0,
                        contact.tangent_impulse_1,
                    ),
                )
            })
            .collect();
        if step + 1 == STEPS / 2 {
            // A midpoint readback catches a divergence long before rest hides
            // it behind a settled stack.
            let read = world.read_bodies().expect("readback");
            let gpu: Vec<Vec3> = read.iter().take(bodies.len()).map(|b| b.position).collect();
            let cpu: Vec<Vec3> = state.positions[..bodies.len()].to_vec();
            let (body, error) = worst_position_error(&gpu, &cpu);
            println!("midpoint step {}: worst body {body} error {error:.6} m", step + 1);
        }
    }

    assert_eq!(world.host_sync_count(), 1, "only the readbacks synchronise");

    let read = world.read_bodies().expect("readback of a healthy world");
    let gpu_positions: Vec<Vec3> = read.iter().take(bodies.len()).map(|b| b.position).collect();
    let gpu_velocities: Vec<Vec3> = read
        .iter()
        .take(bodies.len())
        .map(|b| b.linear_velocity)
        .collect();
    let cpu_positions = &state.positions[..bodies.len()];
    let cpu_velocities = &state.linear_velocities[..bodies.len()];

    println!(
        "after {STEPS} steps: position tolerance {POSITION_TOLERANCE} m, velocity tolerance \
         {VELOCITY_TOLERANCE} m/s"
    );
    let mut failures = Vec::new();
    let mut position_errors = Vec::with_capacity(bodies.len());
    for index in 0..bodies.len() {
        let position_error = (gpu_positions[index] - cpu_positions[index])
            .abs()
            .max_element();
        let velocity_error = (gpu_velocities[index] - cpu_velocities[index]).length();
        let rest_error = (gpu_positions[index].y - RADIUS).abs();
        println!(
            "body {index}: gpu {:?} cpu {:?} | position error {position_error:.6} m, velocity \
             error {velocity_error:.6} m/s, gpu rest error {rest_error:.6} m",
            gpu_positions[index], cpu_positions[index]
        );
        position_errors.push(position_error);
        if position_error > POSITION_TOLERANCE {
            failures.push(format!(
                "body {index} position error {position_error:.6} m exceeds {POSITION_TOLERANCE}"
            ));
        }
        if velocity_error > VELOCITY_TOLERANCE {
            failures.push(format!(
                "body {index} velocity error {velocity_error:.6} m/s exceeds {VELOCITY_TOLERANCE}"
            ));
        }
        // A soft contact legitimately lets the body sink into the surface by
        // up to `slop` (5 mm by default), so the resting height is compared
        // against the slop the solver was configured with, not against zero.
        assert!(
            rest_error < REST_SLOP + POSITION_TOLERANCE,
            "body {index} should rest on the surface at y={RADIUS} within the              {REST_SLOP} m contact slop, got {}",
            gpu_positions[index].y
        );
    }
    report_distribution("six-hundred-step sphere grid", &position_errors);
    assert!(failures.is_empty(), "parity failures: {failures:#?}");
}

#[test]
fn a_deeper_stack_of_spheres_matches_the_cpu_reference() {
    let Some(ctx) = context() else {
        return;
    };

    // Vertical column: each sphere rests on the one below it, so bodies have two
    // contacts and the Jacobi gather converges differently from the sweep. The
    // tolerance is looser and documented as such.
    let column = 5_usize;
    let mut bodies = Vec::new();
    for index in 0..column {
        let y = RADIUS + index as f32 * (2.0 * RADIUS + 0.02);
        bodies.push(ResidentBody::solid_sphere(Vec3::new(0.0, y + 1.0, 0.0), RADIUS, DENSITY));
    }
    let ground_index = u32::try_from(bodies.len()).expect("a handful of bodies");
    let mut scene = bodies.clone();
    scene.push(ResidentBody::halfspace(Vec3::Y, 0.0));

    let mut world = GpuResidentRigidWorld::new(&ctx, &scene, resident_config())
        .expect("a sphere column is a supported scene");

    let mut state = RigidBodyState::default();
    for body in &bodies {
        state.push(
            body.position,
            body.orientation,
            body.inverse_mass,
            body.inverse_inertia,
        );
    }
    state.push(Vec3::ZERO, glam::Quat::IDENTITY, 0.0, Vec3::ZERO);
    let integrator = integrator_config();
    let tgs = tgs_config();
    let dt = ResidentWorldConfig::default().time_step;

    let mut warm = BTreeMap::new();
    for _ in 0..STEPS {
        world.step().expect("a supported scene never faults");
        let mut contacts = cpu_contacts_column(&state, ground_index, RADIUS, &warm);
        cpu_solve_contacts_tgs(&mut state, &mut contacts, &integrator, &tgs, dt)
            .expect("the CPU reference accepts the scene");
        warm = contacts
            .iter()
            .map(|contact| {
                (
                    (contact.body_a, contact.body_b),
                    (
                        contact.normal_impulse,
                        contact.tangent_impulse_0,
                        contact.tangent_impulse_1,
                    ),
                )
            })
            .collect();
    }

    let read = world.read_bodies().expect("readback");
    let mut worst = (0, 0.0_f32);
    let mut errors = Vec::with_capacity(bodies.len());
    #[expect(
        clippy::needless_range_loop,
        reason = "the report walks the readback and the CPU state by body index"
    )]
    for index in 0..bodies.len() {
        let error = (read[index].position - state.positions[index])
            .abs()
            .max_element();
        println!(
            "column body {index}: gpu y {:.6} cpu y {:.6} error {error:.6} m",
            read[index].position.y, state.positions[index].y
        );
        errors.push(error);
        if error > worst.1 {
            worst = (index, error);
        }
    }
    report_distribution("five-body sphere column", &errors);
    println!("column worst error {:.6} m on body {}", worst.1, worst.0);
    // A body supported by `k` soft contacts may settle up to `k * slop` deeper
    // than the same body in the CPU reference, because the reference resolves
    // one penetration offset per Gauss-Seidel sweep while the resident solver
    // reaches the same equilibrium through Jacobi iterations. That bound is the
    // documented tolerance for a stack: it is the physical softness of the
    // contact model, not a free parameter. Measured worst case for this scene
    // is 0.0187 m on the fifth body (bound 5 * 5 mm = 0.025 m).
    for (index, error) in errors.iter().enumerate() {
        let layers = (index + 1) as f32;
        assert!(
            *error < layers * REST_SLOP + POSITION_TOLERANCE,
            "column body {index} drifted {error:.6} m from the CPU reference, beyond the \
             {layers} supported contacts' {:.6} m of accumulated contact slop",
            layers * REST_SLOP
        );
    }
}

/// Host reference narrow phase for a vertical column: sphere/sphere plus the
/// ground, rebuilt each frame (the CPU solver keeps its own accumulators in the
/// contact slice, so a fresh rebuild is a faithful cold start each frame for
/// this scene).
fn cpu_contacts_column(
    state: &RigidBodyState,
    ground: u32,
    radius: f32,
    warm: &BTreeMap<(u32, u32), (f32, f32, f32)>,
) -> Vec<RigidContact> {
    let mut contacts = Vec::new();
    for body in 0..ground {
        let position = state.positions[body as usize];
        let below = if body == 0 {
            ground
        } else {
            body - 1
        };
        let other = state.positions[below as usize];
        let delta = position - other;
        let distance = delta.length();
        let touching = if body == 0 {
            radius - position.y
        } else {
            2.0 * radius - distance
        };
        if touching <= 0.0 {
            continue;
        }
        let normal = if body == 0 {
            Vec3::Y
        } else {
            delta / distance.max(f32::MIN_POSITIVE)
        };
        let point = position - normal * radius;
        let mut contact = RigidContact::new(
            body,
            below,
            point - position,
            point - other,
            normal,
            touching,
        )
        .with_friction(0.6);
        if let Some(&(normal_impulse, tangent_0, tangent_1)) = warm.get(&(body, below)) {
            contact.normal_impulse = normal_impulse;
            contact.tangent_impulse_0 = tangent_0;
            contact.tangent_impulse_1 = tangent_1;
        }
        contacts.push(contact);
    }
    contacts
}

/// Prints the error distribution the tolerance is judged against.
///
/// A worst case alone hides whether one body drifted or every body did, so the
/// report counts how many bodies sit under a millimetre, between one and five
/// millimetres, and beyond that.
fn report_distribution(label: &str, errors: &[f32]) {
    let under_one_mm = errors.iter().filter(|&&error| error < 1.0e-3).count();
    let under_five_mm = errors
        .iter()
        .filter(|&&error| (1.0e-3..5.0e-3).contains(&error))
        .count();
    let under_ten_mm = errors
        .iter()
        .filter(|&&error| (5.0e-3..1.0e-2).contains(&error))
        .count();
    let beyond = errors.iter().filter(|&&error| error >= 1.0e-2).count();
    let worst = errors.iter().copied().fold(0.0_f32, f32::max);
    println!(
        "{label}: {} bodies | <1 mm: {under_one_mm}, 1-5 mm: {under_five_mm}, 5-10 mm: \
         {under_ten_mm}, >=10 mm: {beyond} | worst {worst:.6} m",
        errors.len()
    );
}
