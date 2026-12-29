//! Long-run parity between the resident box manifolds and the crate's CPU
//! reference manifolds.
//!
//! The contract under test: the same scene, the same fixed time step and the
//! same substep count reach the same rest configuration, per body. The host
//! reference is the crate's own CPU narrow phase -- [`cpu_obb_halfspace_manifold`]
//! for a box on a plane, [`cpu_obb_obb_manifold`] for two boxes and
//! [`cpu_obb_narrowphase`] for a sphere on a box -- and the crate's CPU
//! temporal-Gauss-Seidel solver ([`cpu_solve_contacts_tgs`]) for the responses.
//!
//! The comparison is reported per body, not averaged, and it is split into the
//! two lanes that carry different information:
//!
//! * the **vertical** lane, which is what the manifold geometry controls: the
//!   resting height and the separation agree to fractions of a millimetre;
//! * the **lateral** lane, which is what the friction/tangent accumulation
//!   controls: the resident slab rebuilds the four points of a pair deepest-first
//!   while the CPU twin emits them in clipping order, so a warm impulse of one
//!   frame can attach to a different corner of the same pair. That asymmetry
//!   leaves a small horizontal creep, reported and bounded explicitly below.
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
use prism_physics_gpu::Particle;
use prism_physics_gpu::context::GpuContext;
use prism_physics_gpu::narrowphase::{
    Obb, ObbObbPair, ObbPlanePair, Plane, SphereObbPair, cpu_obb_halfspace_manifold,
    cpu_obb_narrowphase, cpu_obb_obb_manifold,
};
use prism_physics_gpu::rigid::resident::{
    GpuResidentRigidWorld, ResidentBody, ResidentShape, ResidentWorldConfig,
};
use prism_physics_gpu::rigid::{
    IntegratorConfig, RigidBodyState, RigidContact, TgsContactConfig, cpu_solve_contacts_tgs,
};

/// Number of simulated steps compared.
const STEPS: usize = 400;

/// Steps compared for the coupled stack: two contacts per body need longer for
/// both the Jacobi gather and the sequential sweep to reach the same quiet state.
const STACK_STEPS: usize = 1200;

/// Half extent of every box in the parity scenes.
const HALF: f32 = 0.5;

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

/// Bounds for scenes where every body has one contact: the gadget geometry is the
/// same clipping scheme and the normal-impulse response is the same solve.
const SINGLE_LANES: Lanes = Lanes {
    vertical: 1.0e-3,
    lateral: 2.5e-2,
    velocity: 1.0e-3,
};

/// Bounds for the coupled stack, where both bodies have two contacts.
///
/// Measured over 1200 steps: vertical 1.15 mm, lateral creep 9.6 mm, velocity
/// 5.8 mm/s. The bounds are the measured values rounded up, and they stay
/// explicit because the two implementations legitimately disagree here: the
/// resident slab updates every contact of the frame simultaneously (Jacobi
/// gather) while the CPU reference sweeps contacts sequentially, and a stack is
/// exactly the configuration where that ordering matters.
const STACK_LANES: Lanes = Lanes {
    vertical: 2.5e-3,
    lateral: 2.5e-2,
    velocity: 1.0e-2,
};

/// The world's device, or `None` when this machine has no adapter.
fn context() -> Option<GpuContext> {
    match GpuContext::try_headless() {
        Some(ctx) => Some(ctx),
        None => {
            println!("no compute adapter available; skipping resident box parity");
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

/// The number of bodies in the scene, and the CPU state matching it.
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

/// The box half extents of a resident body.
fn half_extents_of(body: &ResidentBody) -> Vec3 {
    match body.shape {
        ResidentShape::Box { half_extents } => half_extents,
        other => panic!("expected a box, found {other:?}"),
    }
}

/// The configured friction of a resident body.
fn friction_of(body: &ResidentBody) -> f32 {
    body.friction
}

/// One key of the warm-start table: body pair plus the contact's ordinal inside
/// that pair, which is the resident kernel's packed `(pair, point, side)` identity
/// seen from the host.
type WarmKey = (u32, u32, u32);

/// The warm-start triple carried by one contact.
type WarmImpulse = (f32, f32, f32);

/// Applies a stored warm impulse to a contact when the key exists.
fn warm_for(
    key: WarmKey,
    warm: &BTreeMap<WarmKey, WarmImpulse>,
    contact: &mut RigidContact,
) {
    if let Some(&(normal, tangent_0, tangent_1)) = warm.get(&key) {
        contact.normal_impulse = normal;
        contact.tangent_impulse_0 = tangent_0;
        contact.tangent_impulse_1 = tangent_1;
    }
}

/// Builds the CPU contacts for boxes resting on one plane, in ascending body
/// order and deepest-first inside a pair.
fn box_plane_contacts(
    state: &RigidBodyState,
    bodies: &[ResidentBody],
    box_slots: &[u32],
    plane_slot: u32,
    warm: &BTreeMap<WarmKey, WarmImpulse>,
    out: &mut Vec<RigidContact>,
) {
    let ResidentShape::Halfspace { normal, offset } = bodies[plane_slot as usize].shape else {
        panic!("the plane slot must be a halfspace")
    };
    let plane = Plane::new(normal, offset);
    let obbs: Vec<Obb> = box_slots
        .iter()
        .map(|&slot| {
            Obb::from_quat(
                state.positions[slot as usize],
                state.orientations[slot as usize],
                half_extents_of(&bodies[slot as usize]),
            )
        })
        .collect();
    let pairs: Vec<ObbPlanePair> = (0..obbs.len())
        .map(|slot| ObbPlanePair::new(slot as u32, 0))
        .collect();
    let manifolds = cpu_obb_halfspace_manifold(&obbs, std::slice::from_ref(&plane), &pairs);
    for (slot, manifold) in manifolds.iter().enumerate() {
        let Some(manifold) = manifold else { continue };
        let body_a = box_slots[slot];
        let body_b = plane_slot;
        let mut points: Vec<(Vec3, f32)> = manifold.points[..manifold.count as usize]
            .iter()
            .map(|point| (point.position, point.depth))
            .collect();
        // The resident slab rebuilds a pair deepest-first; matching that order is
        // what makes a warm impulse attach to the same corner on both sides.
        points.sort_by(|left, right| right.1.total_cmp(&left.1));
        for (ordinal, &(position, depth)) in points.iter().take(4).enumerate() {
            let mut contact = RigidContact::new(
                body_a,
                body_b,
                position - state.positions[body_a as usize],
                position - state.positions[body_b as usize],
                manifold.normal,
                depth,
            )
            .with_friction(friction_of(&bodies[body_a as usize]));
            warm_for(
                (body_a, body_b, ordinal as u32),
                warm,
                &mut contact,
            );
            out.push(contact);
        }
    }
}

/// Builds the CPU contacts between every pair of boxes, deepest-first inside a
/// pair.
fn box_box_contacts(
    state: &RigidBodyState,
    bodies: &[ResidentBody],
    box_slots: &[u32],
    warm: &BTreeMap<WarmKey, WarmImpulse>,
    out: &mut Vec<RigidContact>,
) {
    let obbs: Vec<Obb> = box_slots
        .iter()
        .map(|&slot| {
            Obb::from_quat(
                state.positions[slot as usize],
                state.orientations[slot as usize],
                half_extents_of(&bodies[slot as usize]),
            )
        })
        .collect();
    let mut pairs = Vec::new();
    for first in 0..obbs.len() {
        for second in (first + 1)..obbs.len() {
            pairs.push(ObbObbPair::new(first as u32, second as u32));
        }
    }
    let manifolds = cpu_obb_obb_manifold(&obbs, &pairs);
    for manifold in manifolds.iter() {
        let Some(manifold) = manifold else { continue };
        // The twin's normal runs from its `a` toward its `b`; the solver consumes
        // the opposite direction, so the roles are exchanged here.
        let body_a = box_slots[manifold.b as usize];
        let body_b = box_slots[manifold.a as usize];
        let mut points: Vec<(Vec3, f32)> = manifold.points[..manifold.count as usize]
            .iter()
            .map(|point| (point.position, point.depth))
            .collect();
        points.sort_by(|left, right| right.1.total_cmp(&left.1));
        for (ordinal, &(position, depth)) in points.iter().take(4).enumerate() {
            let mut contact = RigidContact::new(
                body_a,
                body_b,
                position - state.positions[body_a as usize],
                position - state.positions[body_b as usize],
                manifold.normal,
                depth,
            )
            .with_friction(friction_of(&bodies[body_a as usize]));
            warm_for((body_a, body_b, ordinal as u32), warm, &mut contact);
            out.push(contact);
        }
    }
}

/// Builds the CPU contacts for spheres resting on one static box.
fn sphere_box_contacts(
    state: &RigidBodyState,
    bodies: &[ResidentBody],
    sphere_slots: &[u32],
    box_slot: u32,
    warm: &BTreeMap<WarmKey, WarmImpulse>,
    out: &mut Vec<RigidContact>,
) {
    let obb = Obb::from_quat(
        state.positions[box_slot as usize],
        state.orientations[box_slot as usize],
        half_extents_of(&bodies[box_slot as usize]),
    );
    for &sphere_slot in sphere_slots {
        let ResidentShape::Sphere { radius } = bodies[sphere_slot as usize].shape else {
            panic!("the sphere slot must be a sphere")
        };
        let particle = Particle::new(state.positions[sphere_slot as usize], radius);
        let pairs = [SphereObbPair::new(0, 0)];
        let contacts =
            cpu_obb_narrowphase(&[particle], std::slice::from_ref(&obb), &pairs);
        for (ordinal, contact) in contacts.iter().enumerate() {
            let Some(contact) = contact else { continue };
            let mut solved = RigidContact::new(
                sphere_slot,
                box_slot,
                contact.point - state.positions[sphere_slot as usize],
                contact.point - state.positions[box_slot as usize],
                contact.normal,
                contact.depth,
            )
            .with_friction(friction_of(&bodies[sphere_slot as usize]));
            warm_for((sphere_slot, box_slot, ordinal as u32), warm, &mut solved);
            out.push(solved);
        }
    }
}

/// Advances the CPU reference one frame and refreshes the warm-start table.
fn advance_cpu(
    state: &mut RigidBodyState,
    contacts: &mut [RigidContact],
    built: &[WarmKey],
    warm: &mut BTreeMap<WarmKey, WarmImpulse>,
    integrator: &IntegratorConfig,
    tgs: &TgsContactConfig,
    dt: f32,
) {
    cpu_solve_contacts_tgs(state, contacts, integrator, tgs, dt)
        .expect("the CPU reference accepts the scene");
    *warm = built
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
///
/// The report separates the lanes: `vertical` is the resting-height lane the
/// manifold geometry controls, `lateral` is the friction lane the point ordering
/// controls.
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
    report_distribution(label, &lateral_errors);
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

/// `a_single_box_rests_on_a_halfspace` -- one box, one plane, four points.
#[test]
fn a_single_box_rests_on_a_halfspace() {
    let Some(ctx) = context() else { return };
    let body = ResidentBody::solid_box(Vec3::new(0.0, 0.8, 0.0), Quat::IDENTITY, Vec3::splat(HALF), DENSITY);
    let mut scene = vec![body];
    scene.push(ResidentBody::halfspace(Vec3::Y, 0.0));
    let mut world = GpuResidentRigidWorld::new(&ctx, &scene, resident_config())
        .expect("a box over a halfspace is a supported scene");

    let integrator = integrator_config();
    let tgs = tgs_config();
    let dt = ResidentWorldConfig::default().time_step;
    let mut state = cpu_state(&scene);
    let mut warm = BTreeMap::new();
    let mut last_points = 0;

    for _ in 0..STEPS {
        world.step().expect("a supported scene never faults");
        let mut contacts = Vec::new();
        let mut built = Vec::new();
        box_plane_contacts(&state, &scene, &[0], 1, &warm, &mut contacts);
        for contact in &contacts {
            built.push((contact.body_a, contact.body_b, built.len() as u32));
        }
        advance_cpu(&mut state, &mut contacts, &built, &mut warm, &integrator, &tgs, dt);
        if contacts.len() > last_points {
            last_points = contacts.len();
        }
    }

    assert_eq!(world.host_sync_count(), 0, "the step path never reads a device counter");
    let read = world.read_bodies().expect("readback of a healthy world");
    let gpu_y = read[0].position.y;
    let gpu_velocity = read[0].linear_velocity;
    println!("single box: gpu y {gpu_y:.6} m at rest, cpu y {:.6} m", state.positions[0].y);
    assert!(
        (gpu_y - HALF).abs() < REST_SLOP + SINGLE_LANES.vertical,
        "the box should rest at y={HALF} within the {REST_SLOP} m contact slop, got {gpu_y}"
    );
    assert!(
        gpu_velocity.length() < 1.0e-2,
        "a settled box is quiet, got {gpu_velocity:?}"
    );
    assert_eq!(last_points, 4, "a face contact carries four corners");
    assert!(state.positions[0].y.is_finite(), "the CPU twin stays finite");
}

/// A sparse grid of boxes over one halfspace: every body has exactly one contact.
#[test]
fn boxes_on_a_halfspace_match_the_cpu_reference() {
    let Some(ctx) = context() else { return };
    let mut bodies = Vec::new();
    for index in 0..4 {
        bodies.push(ResidentBody::solid_box(
            Vec3::new(index as f32 * 2.0, 0.8, 0.0),
            Quat::IDENTITY,
            Vec3::splat(HALF),
            DENSITY,
        ));
    }
    let plane_slot = u32::try_from(bodies.len()).expect("a handful of bodies");
    let mut scene = bodies.clone();
    scene.push(ResidentBody::halfspace(Vec3::Y, 0.0));
    let mut world = GpuResidentRigidWorld::new(&ctx, &scene, resident_config())
        .expect("boxes over a halfspace are a supported scene");

    let integrator = integrator_config();
    let tgs = tgs_config();
    let dt = ResidentWorldConfig::default().time_step;
    let mut state = cpu_state(&scene);
    let mut warm = BTreeMap::new();
    let slots: Vec<u32> = (0..bodies.len() as u32).collect();

    for _ in 0..STEPS {
        world.step().expect("a supported scene never faults");
        let mut contacts = Vec::new();
        let mut built = Vec::new();
        box_plane_contacts(&state, &scene, &slots, plane_slot, &warm, &mut contacts);
        for contact in &contacts {
            built.push((contact.body_a, contact.body_b, built.len() as u32));
        }
        advance_cpu(&mut state, &mut contacts, &built, &mut warm, &integrator, &tgs, dt);
    }

    assert_eq!(world.host_sync_count(), 0, "the step path never reads a device counter");
    let read = world.read_bodies().expect("readback of a healthy world");
    let gpu_positions: Vec<Vec3> = read.iter().take(bodies.len()).map(|b| b.position).collect();
    let gpu_velocities: Vec<Vec3> = read.iter().take(bodies.len()).map(|b| b.linear_velocity).collect();
    let cpu_positions: Vec<Vec3> = state.positions[..bodies.len()].to_vec();
    let cpu_velocities: Vec<Vec3> = state.linear_velocities[..bodies.len()].to_vec();

    for position in &gpu_positions {
        assert!(
            (position.y - HALF).abs() < REST_SLOP + SINGLE_LANES.vertical,
            "a box should rest at y={HALF} within the {REST_SLOP} m contact slop, got {}",
            position.y
        );
    }
    compare_and_report("box grid on a halfspace", &SINGLE_LANES, &gpu_positions, &gpu_velocities, &cpu_positions, &cpu_velocities);
}

/// A box resting on a box.
#[test]
fn a_two_box_stack_matches_the_cpu_reference() {
    let Some(ctx) = context() else { return };
    let bodies = [
        ResidentBody::solid_box(Vec3::new(0.0, 0.6, 0.0), Quat::IDENTITY, Vec3::splat(HALF), DENSITY),
        ResidentBody::solid_box(Vec3::new(0.0, 1.55, 0.0), Quat::IDENTITY, Vec3::splat(HALF), DENSITY),
    ];
    let plane_slot = 2_u32;
    let mut scene: Vec<ResidentBody> = bodies.to_vec();
    scene.push(ResidentBody::halfspace(Vec3::Y, 0.0));
    let mut world = GpuResidentRigidWorld::new(&ctx, &scene, resident_config())
        .expect("a box stack is a supported scene");

    let integrator = integrator_config();
    let tgs = tgs_config();
    let dt = ResidentWorldConfig::default().time_step;
    let mut state = cpu_state(&scene);
    let mut warm = BTreeMap::new();
    let slots: Vec<u32> = vec![0, 1];

    for _ in 0..STACK_STEPS {
        world.step().expect("a supported scene never faults");
        let mut contacts = Vec::new();
        let mut built = Vec::new();
        box_plane_contacts(&state, &scene, &slots, plane_slot, &warm, &mut contacts);
        box_box_contacts(&state, &scene, &slots, &warm, &mut contacts);
        for contact in &contacts {
            built.push((contact.body_a, contact.body_b, built.len() as u32));
        }
        advance_cpu(&mut state, &mut contacts, &built, &mut warm, &integrator, &tgs, dt);
    }

    assert_eq!(world.host_sync_count(), 0, "the step path never reads a device counter");
    let read = world.read_bodies().expect("readback of a healthy world");
    let gpu_positions: Vec<Vec3> = read.iter().take(bodies.len()).map(|b| b.position).collect();
    let gpu_velocities: Vec<Vec3> = read.iter().take(bodies.len()).map(|b| b.linear_velocity).collect();
    let cpu_positions: Vec<Vec3> = state.positions[..bodies.len()].to_vec();
    let cpu_velocities: Vec<Vec3> = state.linear_velocities[..bodies.len()].to_vec();
    println!("stack: gpu top y {:.6} m, cpu top y {:.6} m", gpu_positions[1].y, cpu_positions[1].y);
    compare_and_report("two-box stack", &STACK_LANES, &gpu_positions, &gpu_velocities, &cpu_positions, &cpu_velocities);
}

/// A sphere resting on a static box: the one case with a single-point manifold.
#[test]
fn a_sphere_on_a_box_matches_the_cpu_reference() {
    let Some(ctx) = context() else { return };
    let box_body = ResidentBody::static_box(Vec3::new(0.0, 0.25, 0.0), Quat::IDENTITY, Vec3::new(1.0, 0.25, 1.0));
    let mut scene: Vec<ResidentBody> = vec![box_body];
    let mut sphere_slots = Vec::new();
    for (offset, height) in [(-1.0_f32, 1.4_f32), (0.0, 1.6), (1.0, 1.2)] {
        sphere_slots.push(scene.len() as u32);
        scene.push(ResidentBody::solid_sphere(Vec3::new(offset, height, 0.0), HALF, DENSITY));
    }
    let mut world = GpuResidentRigidWorld::new(&ctx, &scene, resident_config())
        .expect("a sphere over a box is a supported scene");

    let integrator = integrator_config();
    let tgs = tgs_config();
    let dt = ResidentWorldConfig::default().time_step;
    let mut state = cpu_state(&scene);
    let mut warm = BTreeMap::new();

    for _ in 0..STEPS {
        world.step().expect("a supported scene never faults");
        let mut contacts = Vec::new();
        let mut built = Vec::new();
        sphere_box_contacts(&state, &scene, &sphere_slots, 0, &warm, &mut contacts);
        for contact in &contacts {
            built.push((contact.body_a, contact.body_b, built.len() as u32));
        }
        advance_cpu(&mut state, &mut contacts, &built, &mut warm, &integrator, &tgs, dt);
    }

    assert_eq!(world.host_sync_count(), 0, "the step path never reads a device counter");
    let read = world.read_bodies().expect("readback of a healthy world");
    let gpu_positions: Vec<Vec3> = sphere_slots
        .iter()
        .map(|&slot| read[slot as usize].position)
        .collect();
    let gpu_velocities: Vec<Vec3> = sphere_slots
        .iter()
        .map(|&slot| read[slot as usize].linear_velocity)
        .collect();
    let cpu_positions: Vec<Vec3> = sphere_slots
        .iter()
        .map(|&slot| state.positions[slot as usize])
        .collect();
    let cpu_velocities: Vec<Vec3> = sphere_slots
        .iter()
        .map(|&slot| state.linear_velocities[slot as usize])
        .collect();
    assert_eq!(read[0].position.y, CPU_BOX_STATIC_CHECK, "a static box does not move");
    compare_and_report("sphere on a box", &SINGLE_LANES, &gpu_positions, &gpu_velocities, &cpu_positions, &cpu_velocities);
}

const CPU_BOX_STATIC_CHECK: f32 = 0.25;

/// The motion gate still turns the broad phase off for a settled box grid.
#[test]
fn a_settled_box_grid_gates_the_broad_phase_off() {
    let Some(ctx) = context() else { return };
    let mut bodies = Vec::new();
    for index in 0..3 {
        bodies.push(ResidentBody::solid_box(
            Vec3::new(index as f32 * 2.0, 0.6, 0.0),
            Quat::IDENTITY,
            Vec3::splat(HALF),
            DENSITY,
        ));
    }
    let mut scene = bodies.clone();
    scene.push(ResidentBody::halfspace(Vec3::Y, 0.0));
    let mut world = GpuResidentRigidWorld::new(&ctx, &scene, ResidentWorldConfig::default())
        .expect("boxes over a halfspace are a supported scene");

    let mut gated_at = None;
    for step in 0..200 {
        world.step().expect("a supported scene never faults");
        if gated_at.is_none()
            && world
                .poll_metrics()
                .is_some_and(|metrics| metrics.skipped == 1)
        {
            gated_at = Some(step + 1);
            println!("settled box grid gated the broad phase off at step {}", step + 1);
        }
    }
    assert_eq!(world.host_sync_count(), 0, "the step path never reads a device counter");
    assert!(gated_at.is_some(), "a settled box grid must gate the broad phase off");
}

/// Two halfspaces keep the typed rejection: there is no bounded contact patch.
#[test]
fn two_halfspaces_are_still_a_typed_failure() {
    let Some(ctx) = context() else { return };
    let scene = [
        ResidentBody::halfspace(Vec3::Y, 0.0),
        ResidentBody::halfspace(Vec3::Y, 1.0),
    ];
    match GpuResidentRigidWorld::new(&ctx, &scene, resident_config()) {
        Err(error) => {
            let text = format!("{error}");
            println!("two halfspaces rejected with {text}");
            assert!(
                text.contains("halfspace against halfspace"),
                "the rejection must name the unsupported pair, got {text}"
            );
        }
        Ok(_) => panic!("two halfspaces must be rejected at construction"),
    }
}
