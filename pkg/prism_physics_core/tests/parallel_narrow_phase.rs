//! Pins the parallel narrow phases to their serial versions, bit for bit.
//!
//! The plane pass cuts the finite body list into fixed chunks and gives each
//! `(plane, chunk)` task its own manifold buffer; the buffers are then
//! concatenated in plane-major, chunk order. That construction is supposed to
//! make the manifold sequence independent of how many threads ran it, and the
//! manifold sequence is what fixes the solver's constraint order and therefore
//! the simulation.
//!
//! Two tests hold that down:
//!
//! * [`parallel_and_serial_plane_passes_agree`] compares the manifolds of both
//!   passes directly (same world, same poses) — order included.
//! * [`parallel_plane_detection_does_not_change_the_simulation`] runs two
//!   solvers that differ only in `XpbdConfig::parallel_plane_detection` over
//!   many frames and requires identical world fingerprints and identical
//!   contact events on every frame.
//! * [`parallel_contact_build_does_not_change_the_simulation`] does the same
//!   for `XpbdConfig::parallel_contact_build`, which chunks the constraint
//!   build and concatenates the chunks in manifold order.
//!
//! # Provenance
//!
//! This is an original test authored for Prism. It contains **no Unreal
//! Engine source or derived code**.
//!
//! # What these tests prove on a default-feature build
//!
//! `pkg/prism_physics_core/Cargo.toml` enables only `std` by default, so a
//! default-feature build has no rayon pool and the parallel passes do not
//! exist (`pair_planes_parallel` and `build_parallel` are `#[cfg(feature =
//! "parallel")]`). Both solvers then run the serial code, so every comparison
//! here compares the serial path against itself: the tests still run and still
//! assert (they are not skipped), and they still pin that the two config flags
//! cannot accidentally *add* work, but the bit-identity of the parallel paths
//! is only exercised with `--features parallel`.

use glam::Vec3;
use prism_physics_core::pipeline::{detect_contacts_into, DetectionScratch};
use prism_physics_core::snapshot::world_hash::hash_world;
use prism_physics_core::{
    BodyDesc, BodyHandle, ColliderShape, PhysicsEvent, PhysicsMaterial, PhysicsWorld, Solver,
    WorldConfig, XpbdSolver,
};

/// Half-extent of every box in the field.
const HALF_EXTENT: f32 = 0.5;
/// Horizontal spacing between box centres.
const SPACING: f32 = 2.0;
/// Boxes along x.
const GRID_X: usize = 40;
/// Boxes along z.
const GRID_Z: usize = 28;
/// Sub-steps per frame.
const SUBSTEPS: u32 = 4;
/// Frame duration.
const DT: f32 = 1.0 / 60.0;
/// Frames compared between the two solvers.
const FRAMES: usize = 200;

/// Builds a world with two stacked ground planes and a grid of boxes above
/// them.
///
/// The high plane is the one the boxes rest on, so *both* planes report a
/// manifold for every box — which is what makes the plane-major ordering
/// observable: a chunk-major pass would interleave the two planes' manifolds.
fn field(initial_gap: f32) -> (PhysicsWorld, Vec<BodyHandle>) {
    let mut config = WorldConfig::with_gravity(Vec3::new(0.0, -9.81, 0.0));
    config.sleep.enabled = true;
    let mut world = PhysicsWorld::new(config);

    // Slot order matters: the first plane spawned is the first one paired.
    for offset in [0.0_f32, 0.1] {
        let plane = world.shapes.insert(ColliderShape::Plane {
            normal: Vec3::Y,
            offset,
        });
        world.spawn(
            BodyDesc::static_at(Vec3::ZERO)
                .with_collider(plane)
                .with_material(PhysicsMaterial::DEFAULT),
        );
    }

    let box_shape = ColliderShape::Cuboid {
        half_extents: Vec3::splat(HALF_EXTENT),
    };
    let box_collider = world.shapes.insert(box_shape);
    let mass_properties = box_shape.mass_properties(1.0);

    let origin_x = -(GRID_X as f32 - 1.0) * 0.5 * SPACING;
    let origin_z = -(GRID_Z as f32 - 1.0) * 0.5 * SPACING;
    let mut handles = Vec::with_capacity(GRID_X * GRID_Z);
    for ix in 0..GRID_X {
        for iz in 0..GRID_Z {
            let position = Vec3::new(
                origin_x + ix as f32 * SPACING,
                HALF_EXTENT + initial_gap,
                origin_z + iz as f32 * SPACING,
            );
            handles.push(world.spawn(
                BodyDesc::dynamic_at(position)
                    .with_collider(box_collider)
                    .with_mass_properties(mass_properties)
                    .with_material(PhysicsMaterial::DEFAULT),
            ));
        }
    }
    (world, handles)
}

/// Contact events in a tracker-instance-independent order.
fn sorted_events(events: Vec<PhysicsEvent>) -> Vec<String> {
    let mut rendered: Vec<String> = events.iter().map(|event| format!("{event:?}")).collect();
    rendered.sort_unstable();
    rendered
}

/// Fingerprints the whole world.
fn fingerprint(world: &PhysicsWorld) -> u64 {
    hash_world(world)
        .expect("a finite rigid-body world is hashable")
        .0
}

/// A solver with plane detection parallel or forced serial.
fn solver_with_plane_detection(parallel: bool) -> XpbdSolver {
    let mut solver = XpbdSolver::new();
    solver.config.parallel_plane_detection = parallel;
    solver
}

#[test]
fn parallel_and_serial_plane_passes_agree() {
    // Start the boxes slightly inside the high plane so a single detection pass
    // already has real contact geometry to order.
    let (world, _handles) = field(-0.05);

    let mut parallel = DetectionScratch::new();
    detect_contacts_into(&world, &mut parallel);
    let mut serial = DetectionScratch::new();
    serial.serial_planes = true;
    detect_contacts_into(&world, &mut serial);

    assert!(
        parallel.manifolds.len() >= 2 * GRID_X * GRID_Z,
        "both planes must report manifolds for every box, got {}",
        parallel.manifolds.len()
    );
    // Without the `parallel` feature there is no thread pool, so the serial
    // pass is the only one that exists and zero tasks is the correct answer.
    // Whenever the feature *is* on, the split must really happen — a parallel
    // pass that silently falls back to one task would make the manifold
    // comparison below vacuous.
    if cfg!(feature = "parallel") {
        assert!(
            parallel.plane_task_count() > 1,
            "the parallel pass must actually split the work, got {} tasks",
            parallel.plane_task_count()
        );
    } else {
        assert_eq!(
            parallel.plane_task_count(),
            0,
            "a build without the parallel feature cannot split the work"
        );
    }
    assert_eq!(
        serial.plane_task_count(),
        0,
        "the forced-serial pass must not split the work"
    );
    assert_eq!(
        parallel.manifolds, serial.manifolds,
        "the parallel plane pass must produce the serial manifold sequence exactly"
    );
}

#[test]
fn parallel_plane_detection_does_not_change_the_simulation() {
    let (world, handles) = field(0.05);
    let mut parallel_world = world.clone();
    let mut serial_world = world.clone();
    let mut parallel = solver_with_plane_detection(true);
    let mut serial = solver_with_plane_detection(false);

    let mut saw_contacts = false;
    for frame in 0..FRAMES {
        parallel.step(&mut parallel_world, DT, SUBSTEPS);
        serial.step(&mut serial_world, DT, SUBSTEPS);

        let parallel_events = sorted_events(parallel_world.drain_contact_events());
        let serial_events = sorted_events(serial_world.drain_contact_events());
        saw_contacts |= !parallel_events.is_empty();
        assert_eq!(
            parallel_events, serial_events,
            "frame {frame}: contact events diverged between the plane passes"
        );
        assert_eq!(
            fingerprint(&parallel_world),
            fingerprint(&serial_world),
            "frame {frame}: world state diverged between the plane passes"
        );
    }

    assert!(
        saw_contacts,
        "the comparison must exercise real contacts, not an empty field"
    );
    for &handle in &handles {
        assert_eq!(
            parallel_world.bodies.position(handle),
            serial_world.bodies.position(handle),
            "body {handle:?} position diverged"
        );
    }
}

/// A solver with the contact build parallel or forced serial.
fn solver_with_contact_build(parallel: bool) -> XpbdSolver {
    let mut solver = XpbdSolver::new();
    solver.config.parallel_contact_build = parallel;
    solver
}

#[test]
fn parallel_contact_build_does_not_change_the_simulation() {
    let (world, handles) = field(0.05);
    let mut parallel_world = world.clone();
    let mut serial_world = world.clone();
    let mut parallel = solver_with_contact_build(true);
    let mut serial = solver_with_contact_build(false);

    let mut saw_contacts = false;
    for frame in 0..FRAMES {
        parallel.step(&mut parallel_world, DT, SUBSTEPS);
        serial.step(&mut serial_world, DT, SUBSTEPS);

        let parallel_events = sorted_events(parallel_world.drain_contact_events());
        let serial_events = sorted_events(serial_world.drain_contact_events());
        saw_contacts |= !parallel_events.is_empty();
        assert_eq!(
            parallel_events, serial_events,
            "frame {frame}: contact events diverged between the constraint builds"
        );
        assert_eq!(
            fingerprint(&parallel_world),
            fingerprint(&serial_world),
            "frame {frame}: world state diverged between the constraint builds"
        );
    }

    assert!(
        saw_contacts,
        "the comparison must exercise real contacts, not an empty field"
    );
    for &handle in &handles {
        assert_eq!(
            parallel_world.bodies.position(handle),
            serial_world.bodies.position(handle),
            "body {handle:?} position diverged"
        );
    }
}
