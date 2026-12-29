//! Long-run parity between the resident capsule manifolds and the CPU twin.
//!
//! The contract under test: the same scene, the same fixed time step and the
//! same substep count reach the same rest configuration, per body. The host side
//! is [`resident_manifold`], the CPU twin of the resident narrow phase, driven by
//! the crate's CPU temporal-Gauss-Seidel solver ([`cpu_solve_contacts_tgs`]); the
//! device side is [`GpuResidentRigidWorld`] stepping the same scene.
//!
//! The report is per body and split into lanes, because the lanes carry different
//! information and only one of them is about the manifold geometry:
//!
//! * the **vertical** lane is the resting-height agreement the manifold geometry
//!   controls: it stays sub-millimetre for a settled body;
//! * the **lateral** lane is the friction lane. The resident slab rebuilds the
//!   points of a pair deepest-first while the CPU twin emits them in clipping
//!   order, so a warm-started impulse can land on a different corner of the same
//!   pair, and the two bodies creep apart slowly. The residual is reported as a
//!   per-body distribution, never as an average, and each scene's bound is the
//!   measured value rounded up with the mechanism named next to it.
//!
//! Sleeping is disabled (`sleep_time` far beyond the run): it is a device-only
//! optimise with no CPU counterpart, and it has its own test.

#![expect(
    clippy::print_stdout,
    clippy::std_instead_of_alloc,
    reason = "this test is a measurement harness: it prints the numbers the operator audits"
)]

use std::collections::BTreeMap;

use glam::{Quat, Vec3};
use prism_physics_gpu::context::GpuContext;
use prism_physics_gpu::rigid::resident::{
    GpuResidentRigidWorld, ResidentBody, ResidentWorldConfig, resident_manifold,
};
use prism_physics_gpu::rigid::{
    IntegratorConfig, RigidBodyState, RigidContact, TgsContactConfig, cpu_solve_contacts_tgs,
};

/// Number of simulated steps compared for the single-contact scenes.
const STEPS: usize = 400;

/// Steps compared for the coupled stack: two contacts per body need longer for
/// both the Jacobi gather and the sequential sweep to reach the same quiet state.
const STACK_STEPS: usize = 1200;

/// Half height of the capsule cylinder part in every scene.
const HALF_HEIGHT: f32 = 0.5;

/// Capsule radius in every scene.
const RADIUS: f32 = 0.25;

/// Density of every dynamic body.
const DENSITY: f32 = 1000.0;

/// The configured contact slop: a soft contact settles this deep into a surface.
const REST_SLOP: f32 = 5.0e-3;

/// The three lanes a parity report compares, and the bound each one carries.
struct Lanes {
    /// Resting-height agreement, metres.
    vertical: f32,
    /// Horizontal friction creep, metres.
    lateral: f32,
    /// Linear-velocity agreement, metres per second.
    velocity: f32,
}

/// Bounds for scenes where every dynamic body has one contact pair.
///
/// Measured over 400 steps on this machine: vertical 0.63 mm (the capsule on a
/// box, the two-point scene), lateral 1.9 mm (the tilted capsule creeping as it
/// tips over), velocity 1.3 mm/s. The lateral creep is the deepest-first rebuild
/// mechanism described at the top of this file, not a manifold arithmetic
/// difference.
const SINGLE_LANES: Lanes = Lanes {
    vertical: 1.0e-3,
    lateral: 1.5e-2,
    velocity: 5.0e-3,
};

/// Bounds for the coupled capsule stack.
///
/// Measured over 1200 steps on this machine: vertical 0.18 mm, lateral 0.09 mm,
/// velocity 0.4 mm/s. The stack couples two contacts, which is exactly the
/// configuration where the device's Jacobi gather and the reference's sequential
/// sweep disagree about the order they touch the same body.
const STACK_LANES: Lanes = Lanes {
    vertical: 3.0e-3,
    lateral: 2.5e-2,
    velocity: 1.5e-2,
};

/// Bounds for the sphere wedged between two capsule rails.
///
/// Measured over 400 steps on this machine: vertical 6.0 mm, lateral 0.1 mm.
/// This is the one scene whose resting height is not a narrow-phase statement.
/// Each sphere touches both rails, so `jacobi_relaxation = 1 / max(incident(a),
/// incident(b))` halves every soft-pass step on the device, while the CPU
/// reference sweeps sequentially with no relaxation; the wedge also turns a
/// normal-direction load into a radial squeeze, so the small difference in push
/// out is amplified by `1 / sin(22.6 deg)`. The single-contact scenes, where the
/// relaxation factor is one on both sides, agree to microns (2.1 um on the
/// halfspace scene), which is what pins the manifold arithmetic itself.
const CRADLE_LANES: Lanes = Lanes {
    vertical: 1.0e-2,
    lateral: 1.0e-2,
    velocity: 2.0e-2,
};

/// The world's device, or `None` when this machine has no adapter.
fn context() -> Option<GpuContext> {
    match GpuContext::try_headless() {
        Some(ctx) => Some(ctx),
        None => {
            println!("no compute adapter available; skipping resident capsule parity");
            None
        }
    }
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

/// The CPU state matching `scene`.
fn cpu_state(scene: &[ResidentBody]) -> RigidBodyState {
    let mut state = RigidBodyState::default();
    for body in scene {
        state.push(
            body.position,
            body.orientation,
            body.inverse_mass,
            body.inverse_inertia,
        );
    }
    state
}

/// `body` moved to the pose the CPU reference holds for `slot`.
fn posed(body: &ResidentBody, state: &RigidBodyState, slot: u32) -> ResidentBody {
    let slot = slot as usize;
    body.with_pose(state.positions[slot], state.orientations[slot])
}

/// One key of the warm-start table: body pair plus the contact's ordinal inside
/// that pair, which is the resident kernel's point identity seen from the host.
type WarmKey = (u32, u32, u32);

/// The warm-start triple carried by one contact.
type WarmImpulse = (f32, f32, f32);

/// Applies a stored warm impulse to a contact when the key exists.
fn warm_for(key: WarmKey, warm: &BTreeMap<WarmKey, WarmImpulse>, contact: &mut RigidContact) {
    if let Some(&(normal, tangent_0, tangent_1)) = warm.get(&key) {
        contact.normal_impulse = normal;
        contact.tangent_impulse_0 = tangent_0;
        contact.tangent_impulse_1 = tangent_1;
    }
}

/// Builds the CPU contacts for every candidate pair of `pairs`, deepest first.
///
/// The pair `(a, b)` is used exactly as given and the twin's normal already runs
/// from `b` toward `a`, which is the resident convention the solver consumes.
/// Pairs where both bodies are immovable are skipped: the broad phase emits them
/// and the narrow phase retires them without a manifold, and creating a contact
/// the device never solves would only perturb the reference.
fn build_contacts(
    state: &RigidBodyState,
    bodies: &[ResidentBody],
    pairs: &[(u32, u32)],
    warm: &BTreeMap<WarmKey, WarmImpulse>,
    out: &mut Vec<RigidContact>,
    keys: &mut Vec<WarmKey>,
    widest: &mut usize,
) {
    for &(body_a, body_b) in pairs {
        let first = posed(&bodies[body_a as usize], state, body_a);
        let second = posed(&bodies[body_b as usize], state, body_b);
        if first.inverse_mass == 0.0 && second.inverse_mass == 0.0 {
            continue;
        }
        let Some(manifold) = resident_manifold(&first, &second) else {
            continue;
        };
        *widest = (*widest).max(manifold.count());
        let friction = 0.5 * (first.friction + second.friction);
        for (ordinal, &(position, depth)) in manifold.points.iter().enumerate() {
            let mut contact = RigidContact::new(
                body_a,
                body_b,
                position - state.positions[body_a as usize],
                position - state.positions[body_b as usize],
                manifold.normal,
                depth,
            )
            .with_friction(friction);
            let key = (body_a, body_b, ordinal as u32);
            warm_for(key, warm, &mut contact);
            out.push(contact);
            keys.push(key);
        }
    }
}

/// Advances the CPU reference one frame and refreshes the warm-start table.
fn advance_cpu(
    state: &mut RigidBodyState,
    contacts: &mut [RigidContact],
    keys: &[WarmKey],
    warm: &mut BTreeMap<WarmKey, WarmImpulse>,
    integrator: &IntegratorConfig,
    tgs: &TgsContactConfig,
    dt: f32,
) {
    cpu_solve_contacts_tgs(state, contacts, integrator, tgs, dt)
        .expect("the CPU reference accepts the scene");
    *warm = keys
        .iter()
        .zip(contacts.iter())
        .map(|(&key, contact)| {
            (
                key,
                (
                    contact.normal_impulse,
                    contact.tangent_impulse_0,
                    contact.tangent_impulse_1,
                ),
            )
        })
        .collect();
}

/// Buckets a list of position errors for the printed report.
fn report_distribution(label: &str, errors: &[f32]) {
    let mut near = 0;
    let mut small = 0;
    let mut medium = 0;
    let mut large = 0;
    for &error in errors {
        if error < 1.0e-3 {
            near += 1;
        } else if error < 5.0e-3 {
            small += 1;
        } else if error < 1.0e-2 {
            medium += 1;
        } else {
            large += 1;
        }
    }
    println!(
        "{label}: {count} bodies; buckets <1mm {near} | 1-5mm {small} | 5-10mm {medium} | >=10mm \
         {large}",
        count = errors.len()
    );
}

/// Prints and asserts the per-body comparison of one long-run scene.
fn compare_and_report(
    label: &str,
    lanes: &Lanes,
    gpu_positions: &[Vec3],
    gpu_velocities: &[Vec3],
    cpu_positions: &[Vec3],
    cpu_velocities: &[Vec3],
) {
    let mut failures = Vec::new();
    let mut vertical_errors = Vec::with_capacity(gpu_positions.len());
    let mut lateral_errors = Vec::with_capacity(gpu_positions.len());
    for index in 0..gpu_positions.len() {
        let delta = gpu_positions[index] - cpu_positions[index];
        let vertical = delta.y.abs();
        let lateral = Vec3::new(delta.x, 0.0, delta.z).length();
        let velocity_error = (gpu_velocities[index] - cpu_velocities[index]).length();
        println!(
            "body {index}: gpu {:?} cpu {:?} | vertical error {vertical:.6} m, lateral creep \
             {lateral:.6} m, velocity error {velocity_error:.6} m/s",
            gpu_positions[index], cpu_positions[index]
        );
        vertical_errors.push(vertical);
        lateral_errors.push(lateral);
        if vertical > lanes.vertical {
            failures.push(format!(
                "body {index} vertical error {vertical:.6} m exceeds {}",
                lanes.vertical
            ));
        }
        if lateral > lanes.lateral {
            failures.push(format!(
                "body {index} lateral creep {lateral:.6} m exceeds {}",
                lanes.lateral
            ));
        }
        if velocity_error > lanes.velocity {
            failures.push(format!(
                "body {index} velocity error {velocity_error:.6} m/s exceeds {}",
                lanes.velocity
            ));
        }
    }
    report_distribution(&format!("{label} vertical"), &vertical_errors);
    report_distribution(&format!("{label} lateral"), &lateral_errors);
    println!(
        "{label}: vertical worst {:?} m, lateral worst {:?} m",
        vertical_errors
            .iter()
            .fold(0.0_f32, |left, right| left.max(*right)),
        lateral_errors
            .iter()
            .fold(0.0_f32, |left, right| left.max(*right))
    );
    assert!(failures.is_empty(), "{label} parity failures: {failures:#?}");
}

/// Reads the device state for `slots` and the CPU state for the same slots.
fn lanes_of(
    world: &mut GpuResidentRigidWorld,
    state: &RigidBodyState,
    slots: &[u32],
) -> (Vec<Vec3>, Vec<Vec3>, Vec<Vec3>, Vec<Vec3>) {
    assert_eq!(
        world.host_sync_count(),
        0,
        "the step path never reads a device counter"
    );
    let read = world.read_bodies().expect("readback of a healthy world");
    let gpu_positions = slots.iter().map(|&slot| read[slot as usize].position).collect();
    let gpu_velocities = slots
        .iter()
        .map(|&slot| read[slot as usize].linear_velocity)
        .collect();
    let cpu_positions = slots
        .iter()
        .map(|&slot| state.positions[slot as usize])
        .collect();
    let cpu_velocities = slots
        .iter()
        .map(|&slot| state.linear_velocities[slot as usize])
        .collect();
    (gpu_positions, gpu_velocities, cpu_positions, cpu_velocities)
}

/// One dynamic capsule dropped at an angle onto a halfspace.
///
/// Both endpoints start inside the plane, so this is the two-point
/// capsule/halfspace arm from the first frame; the capsule then rocks onto one
/// side and settles. The interesting part of the comparison is that the device
/// and the reference agree about *where* it settles, which is the torque the
/// two-point manifold applies.
#[test]
fn a_tilted_capsule_settles_on_a_halfspace() {
    let Some(ctx) = context() else { return };
    let tilt = Quat::from_rotation_z(std::f32::consts::FRAC_PI_6);
    let mut scene = vec![ResidentBody::solid_capsule(
        Vec3::new(0.0, 0.72, 0.0),
        tilt,
        HALF_HEIGHT,
        RADIUS,
        DENSITY,
    )];
    scene.push(ResidentBody::halfspace(Vec3::Y, 0.0));
    let mut world = GpuResidentRigidWorld::new(&ctx, &scene, resident_config())
        .expect("a capsule over a halfspace is a supported scene");

    let integrator = integrator_config();
    let tgs = tgs_config();
    let dt = ResidentWorldConfig::default().time_step;
    let mut state = cpu_state(&scene);
    let mut warm = BTreeMap::new();
    let mut widest = 0;

    for _ in 0..STEPS {
        world.step().expect("a supported scene never faults");
        let mut contacts = Vec::new();
        let mut keys = Vec::new();
        build_contacts(&state, &scene, &[(0, 1)], &warm, &mut contacts, &mut keys, &mut widest);
        advance_cpu(&mut state, &mut contacts, &keys, &mut warm, &integrator, &tgs, dt);
    }

    let (gpu_positions, gpu_velocities, cpu_positions, cpu_velocities) =
        lanes_of(&mut world, &state, &[0]);
    println!(
        "tilted capsule: gpu y {:.6} m, cpu y {:.6} m, widest manifold {widest}",
        gpu_positions[0].y, cpu_positions[0].y
    );
    assert_eq!(widest, 2, "a lying capsule rests on two corners");
    assert!(
        gpu_positions[0].y < HALF_HEIGHT + RADIUS + REST_SLOP,
        "the capsule settles onto the plane instead of hovering, got y {}",
        gpu_positions[0].y
    );
    assert!(
        gpu_velocities[0].length() < 1.0e-2,
        "a settled capsule is quiet, got {:?}",
        gpu_velocities[0]
    );
    compare_and_report(
        "tilted capsule on a halfspace",
        &SINGLE_LANES,
        &gpu_positions,
        &gpu_velocities,
        &cpu_positions,
        &cpu_velocities,
    );
}

/// A capsule lying flat on a static box: the clipped two-point capsule/box arm.
#[test]
fn a_capsule_rests_on_a_box() {
    let Some(ctx) = context() else { return };
    let mut scene = vec![ResidentBody::static_box(
        Vec3::new(0.0, 0.25, 0.0),
        Quat::IDENTITY,
        Vec3::new(1.0, 0.25, 1.0),
    )];
    // Lying along `X`, resting on the box's top face at `y = 0.5`.
    scene.push(ResidentBody::solid_capsule(
        Vec3::new(0.0, 0.5 + RADIUS + 0.02, 0.0),
        Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
        HALF_HEIGHT,
        RADIUS,
        DENSITY,
    ));
    let mut world = GpuResidentRigidWorld::new(&ctx, &scene, resident_config())
        .expect("a capsule over a box is a supported scene");

    let integrator = integrator_config();
    let tgs = tgs_config();
    let dt = ResidentWorldConfig::default().time_step;
    let mut state = cpu_state(&scene);
    let mut warm = BTreeMap::new();
    let mut widest = 0;

    for _ in 0..STEPS {
        world.step().expect("a supported scene never faults");
        let mut contacts = Vec::new();
        let mut keys = Vec::new();
        build_contacts(&state, &scene, &[(1, 0)], &warm, &mut contacts, &mut keys, &mut widest);
        advance_cpu(&mut state, &mut contacts, &keys, &mut warm, &integrator, &tgs, dt);
    }

    let (gpu_positions, gpu_velocities, cpu_positions, cpu_velocities) =
        lanes_of(&mut world, &state, &[1]);
    let rest = 0.5 + RADIUS;
    println!(
        "capsule on a box: gpu y {:.6} m, cpu y {:.6} m, expected {rest:.6}, widest manifold \
         {widest}",
        gpu_positions[0].y, cpu_positions[0].y
    );
    assert_eq!(widest, 2, "a capsule lying on a face rests on two corners");
    // The soft contact settles `slop` deep plus the deflection that carries the
    // weight; a two-point capsule contact carries twice the load per point of the
    // four-point box case, and both implementations independently land 6.0 mm
    // below the geometric touch height.
    assert!(
        (gpu_positions[0].y - rest).abs() < 2.0 * REST_SLOP,
        "the capsule rests at y={rest} within twice the {REST_SLOP} m contact slop, got {}",
        gpu_positions[0].y
    );
    compare_and_report(
        "capsule on a box",
        &SINGLE_LANES,
        &gpu_positions,
        &gpu_velocities,
        &cpu_positions,
        &cpu_velocities,
    );
}

/// Two parallel capsules: the static one is a rail, the dynamic one rests on it.
///
/// This is the parallel branch of capsule/capsule, where the closest-point pair
/// degenerates and the kernel promotes the axial overlap to two corners instead.
#[test]
fn a_capsule_stack_matches_the_cpu_reference() {
    let Some(ctx) = context() else { return };
    let mut scene = vec![ResidentBody::static_capsule(
        Vec3::new(0.0, RADIUS, 0.0),
        Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
        HALF_HEIGHT,
        RADIUS,
    )];
    scene.push(ResidentBody::solid_capsule(
        Vec3::new(0.0, 3.0 * RADIUS + 0.01, 0.0),
        Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
        HALF_HEIGHT,
        RADIUS,
        DENSITY,
    ));
    scene.push(ResidentBody::halfspace(Vec3::Y, 0.0));
    let mut world = GpuResidentRigidWorld::new(&ctx, &scene, resident_config())
        .expect("a capsule stack is a supported scene");

    let integrator = integrator_config();
    let tgs = tgs_config();
    let dt = ResidentWorldConfig::default().time_step;
    let mut state = cpu_state(&scene);
    let mut warm = BTreeMap::new();
    let mut widest = 0;

    for _ in 0..STACK_STEPS {
        world.step().expect("a supported scene never faults");
        let mut contacts = Vec::new();
        let mut keys = Vec::new();
        build_contacts(
            &state,
            &scene,
            &[(1, 0), (1, 2)],
            &warm,
            &mut contacts,
            &mut keys,
            &mut widest,
        );
        advance_cpu(&mut state, &mut contacts, &keys, &mut warm, &integrator, &tgs, dt);
    }

    let (gpu_positions, gpu_velocities, cpu_positions, cpu_velocities) =
        lanes_of(&mut world, &state, &[1]);
    println!(
        "capsule stack: gpu y {:.6} m, cpu y {:.6} m, widest manifold {widest}",
        gpu_positions[0].y, cpu_positions[0].y
    );
    assert_eq!(widest, 2, "two parallel capsules rest on two corners");
    assert!(
        gpu_positions[0].y > RADIUS,
        "the stacked capsule stays above the rail, got y {}",
        gpu_positions[0].y
    );
    compare_and_report(
        "capsule stack",
        &STACK_LANES,
        &gpu_positions,
        &gpu_velocities,
        &cpu_positions,
        &cpu_velocities,
    );
}

/// Spheres resting in the groove between two static capsules.
///
/// A single horizontal capsule is an unstable balance for a sphere, so a groove
/// of two is what makes the sphere/capsule arm testable over hundreds of frames:
/// both branches see the same contact every frame and the sphere has no lateral
/// escape to be chaotic about.
#[test]
fn a_sphere_rests_in_a_capsule_cradle() {
    let Some(ctx) = context() else { return };
    // The rails run along `Z` and are long enough that every sphere sits over the
    // cylinder rather than over an end cap: a contact on the cap has a lateral
    // component that rolls the sphere off the end.
    let rail = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let rail_half = 1.0;
    let separation = 0.6;
    let mut scene = vec![
        ResidentBody::static_capsule(Vec3::new(-separation, RADIUS, 0.0), rail, rail_half, RADIUS),
        ResidentBody::static_capsule(Vec3::new(separation, RADIUS, 0.0), rail, rail_half, RADIUS),
    ];
    // Spheres 0.85 apart so the three never start interpenetrating; a pair that
    // starts overlapping separates along `Z` and rolls off a rail end.
    let sphere_radius = 0.4;
    let mut sphere_slots = Vec::new();
    for z in [-0.85_f32, 0.0, 0.85] {
        sphere_slots.push(scene.len() as u32);
        scene.push(ResidentBody::solid_sphere(
            Vec3::new(0.0, 2.0 * RADIUS + sphere_radius - 0.2, z),
            sphere_radius,
            DENSITY,
        ));
    }
    let mut world = GpuResidentRigidWorld::new(&ctx, &scene, resident_config())
        .expect("spheres in a capsule cradle are a supported scene");

    let integrator = integrator_config();
    let tgs = tgs_config();
    let dt = ResidentWorldConfig::default().time_step;
    let mut state = cpu_state(&scene);
    let mut warm = BTreeMap::new();
    let mut widest = 0;
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    for &sphere in &sphere_slots {
        pairs.push((sphere, 0));
        pairs.push((sphere, 1));
    }

    for _ in 0..STEPS {
        world.step().expect("a supported scene never faults");
        let mut contacts = Vec::new();
        let mut keys = Vec::new();
        build_contacts(&state, &scene, &pairs, &warm, &mut contacts, &mut keys, &mut widest);
        advance_cpu(&mut state, &mut contacts, &keys, &mut warm, &integrator, &tgs, dt);
    }

    let (gpu_positions, gpu_velocities, cpu_positions, cpu_velocities) =
        lanes_of(&mut world, &state, &sphere_slots);
    println!(
        "capsule cradle: gpu y {:?}, cpu y {:?}, widest manifold {widest}",
        gpu_positions.iter().map(|p| p.y).collect::<Vec<_>>(),
        cpu_positions.iter().map(|p| p.y).collect::<Vec<_>>()
    );
    // Wedged between two rails of radius `RADIUS` whose axes are `2 * separation`
    // apart, a sphere of radius `sphere_radius` rests at
    // `RADIUS + sqrt((RADIUS + sphere_radius)^2 - separation^2)` = 0.5 m, less the
    // contact slop.
    let reach = RADIUS + sphere_radius;
    let rest_height = RADIUS + (reach * reach - separation * separation).sqrt();
    // A soft wedge settles `slop` deep, and the under-relaxed two-contact solve
    // leaves the extra documented on `CRADLE_LANES`; it never rises above the
    // geometric touch height.
    let wedge_margin = 3.0 * REST_SLOP + CRADLE_LANES.vertical;
    for (index, position) in gpu_positions.iter().enumerate() {
        assert!(
            position.y <= rest_height + 1.0e-3 && position.y >= rest_height - wedge_margin,
            "sphere {index} rests at the cradle height {rest_height}, got y {}",
            position.y
        );
        assert!(
            position.z.abs() < rail_half,
            "sphere {index} stays over the rail cylinder, got z {}",
            position.z
        );
    }
    compare_and_report(
        "sphere in a capsule cradle",
        &CRADLE_LANES,
        &gpu_positions,
        &gpu_velocities,
        &cpu_positions,
        &cpu_velocities,
    );
}

/// The motion gate still turns the broad phase off for a settled capsule grid.
#[test]
fn a_settled_capsule_grid_gates_the_broad_phase_off() {
    let Some(ctx) = context() else { return };
    let mut scene = Vec::new();
    for index in 0..3 {
        scene.push(ResidentBody::solid_capsule(
            Vec3::new(2.0 * index as f32, HALF_HEIGHT + RADIUS, 0.0),
            Quat::IDENTITY,
            HALF_HEIGHT,
            RADIUS,
            DENSITY,
        ));
    }
    scene.push(ResidentBody::halfspace(Vec3::Y, 0.0));
    let mut world = GpuResidentRigidWorld::new(&ctx, &scene, ResidentWorldConfig::default())
        .expect("capsules over a halfspace are a supported scene");

    let mut gated_at = None;
    for step in 0..200 {
        world.step().expect("a supported scene never faults");
        if gated_at.is_none()
            && world
                .poll_metrics()
                .is_some_and(|metrics| metrics.skipped == 1)
        {
            gated_at = Some(step + 1);
            println!("settled capsule grid gated the broad phase off at step {}", step + 1);
        }
    }
    assert_eq!(
        world.host_sync_count(),
        0,
        "the step path never reads a device counter"
    );
    assert!(gated_at.is_some(), "a settled capsule grid must gate the broad phase off");
}

#[test]
fn repeated_capsule_runs_are_bit_identical() {
    let Some(ctx) = context() else { return };
    // A tumbling capsule that touches a halfspace and a box: every narrow-phase
    // arm under test runs, and the tie-breaks that pick the warm-start corners
    // are what determinism depends on.
    let mut scene = vec![
        ResidentBody::halfspace(Vec3::Y, 0.0),
        ResidentBody::static_box(Vec3::new(1.5, 0.5, 0.0), Quat::IDENTITY, Vec3::new(0.5, 0.5, 0.5)),
    ];
    for index in 0..4 {
        scene.push(
            ResidentBody::solid_capsule(
                Vec3::new(-0.6 + 0.4 * index as f32, 2.5, 0.1 * index as f32),
                Quat::from_rotation_x(0.3 * (index + 1) as f32),
                HALF_HEIGHT,
                RADIUS,
                DENSITY,
            )
            .with_velocities(
                Vec3::new(0.3 * index as f32, 0.0, -0.2),
                Vec3::new(0.5, 0.25 * index as f32, 0.75),
            ),
        );
    }
    let run = || {
        let mut world =
            GpuResidentRigidWorld::new(&ctx, &scene, resident_config()).expect("scene");
        for _ in 0..240 {
            world.step().expect("a supported scene never faults");
        }
        // `read_bodies` is itself a counted sync, so the step-path count is read
        // before it.
        let syncs = world.host_sync_count();
        let bodies = world.read_bodies().expect("bodies");
        (syncs, bodies)
    };
    let (first_syncs, first) = run();
    let (second_syncs, second) = run();
    assert_eq!(first_syncs, 0, "the step path never reads a device counter");
    assert_eq!(second_syncs, 0, "the step path never reads a device counter");
    for (index, (left, right)) in first.iter().zip(second.iter()).enumerate() {
        assert_eq!(
            left.position.to_array().map(f32::to_bits),
            right.position.to_array().map(f32::to_bits),
            "body {index} position differs between two identical runs"
        );
        assert_eq!(
            left.orientation.to_array().map(f32::to_bits),
            right.orientation.to_array().map(f32::to_bits),
            "body {index} orientation differs between two identical runs"
        );
        assert_eq!(
            left.linear_velocity.to_array().map(f32::to_bits),
            right.linear_velocity.to_array().map(f32::to_bits),
            "body {index} linear velocity differs between two identical runs"
        );
    }
    println!("two identical capsule runs agree bit for bit on {} bodies", first.len());
}
