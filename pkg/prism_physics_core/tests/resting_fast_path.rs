//! Pins the at-rest contact shortcut against the full pipeline.
//!
//! A sub-step where every dynamic body is asleep cannot change any pose:
//! prediction skips sleeping bodies, so every island is frozen and neither the
//! position nor the velocity pass would produce an impulse. The solver
//! therefore skips contact detection, constraint building, island partitioning
//! and both solve passes entirely.
//!
//! That is an optimisation with a very sharp failure mode — if any of those
//! phases did more than solve, skipping it would silently change the
//! simulation. This test forces the two paths against each other on the same
//! world (`XpbdConfig::resting_fast_path`) and requires them to be identical,
//! step by step, in the full world fingerprint and in the dripped contact
//! events.
//!
//! # Provenance
//!
//! This is an original test authored for Prism. It contains **no Unreal
//! Engine source or derived code**.

use glam::Vec3;
use prism_physics_core::snapshot::world_hash::hash_world;
use prism_physics_core::{
    BodyDesc, BodyHandle, ColliderShape, PhysicsEvent, PhysicsMaterial, PhysicsWorld, Solver,
    WorldConfig, XpbdSolver,
};

/// Half-extent of every box in the field.
const HALF_EXTENT: f32 = 0.5;
/// Horizontal spacing between box centres: wider than a box, so every box is
/// its own single-body island and the field settles without stacking.
const SPACING: f32 = 2.0;
/// Field side length in boxes.
const GRID: usize = 6;
/// Sub-steps per frame, matching the 10k benchmark workload.
const SUBSTEPS: u32 = 4;
/// Frame duration.
const DT: f32 = 1.0 / 60.0;
/// Frames of settling before the shortcut can engage (~3.3 s at 60 Hz).
const SETTLE_FRAMES: usize = 200;
/// Frames compared after forking the settled world.
const TAIL_FRAMES: usize = 30;

/// Builds a ground plane plus a `GRID x GRID` field of boxes resting just above
/// their supported height, and returns the world with the box handles.
fn field() -> (PhysicsWorld, Vec<BodyHandle>) {
    let mut config = WorldConfig::with_gravity(Vec3::new(0.0, -9.81, 0.0));
    config.sleep.enabled = true;
    let mut world = PhysicsWorld::new(config);

    let plane = world.shapes.insert(ColliderShape::Plane {
        normal: Vec3::Y,
        offset: 0.0,
    });
    world.spawn(
        BodyDesc::static_at(Vec3::ZERO)
            .with_collider(plane)
            .with_material(PhysicsMaterial::DEFAULT),
    );

    let box_shape = ColliderShape::Cuboid {
        half_extents: Vec3::splat(HALF_EXTENT),
    };
    let box_collider = world.shapes.insert(box_shape);
    let mass_properties = box_shape.mass_properties(1.0);

    let origin = -(GRID as f32 - 1.0) * 0.5 * SPACING;
    let mut handles = Vec::with_capacity(GRID * GRID);
    for ix in 0..GRID {
        for iz in 0..GRID {
            let position = Vec3::new(
                origin + ix as f32 * SPACING,
                HALF_EXTENT + 0.05,
                origin + iz as f32 * SPACING,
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

/// Number of bodies in `handles` that are still awake.
fn awake_count(world: &PhysicsWorld, handles: &[BodyHandle]) -> usize {
    handles
        .iter()
        .filter(|&&handle| world.bodies.is_sleeping(handle) == Some(false))
        .count()
}

/// Contact events in a tracker-instance-independent order.
///
/// The event tracker keeps its pairs in a hash set, so the *order* in which a
/// freshly cloned world reports the same events is not stable; only the set is
/// meaningful.
fn sorted_events(events: Vec<PhysicsEvent>) -> Vec<String> {
    let mut rendered: Vec<String> = events.iter().map(|event| format!("{event:?}")).collect();
    rendered.sort_unstable();
    rendered
}

/// Fingerprints the whole world.
fn fingerprint(world: &PhysicsWorld) -> u64 {
    hash_world(world)
        .expect("a settled rigid-body world has a finite, hashable state")
        .0
}

/// A solver with the shortcut enabled or forced off.
fn solver_with_shortcut(enabled: bool) -> XpbdSolver {
    let mut solver = XpbdSolver::new();
    solver.config.resting_fast_path = enabled;
    solver
}

#[test]
fn resting_shortcut_matches_the_full_pipeline() {
    let (mut world, handles) = field();
    let mut solver = XpbdSolver::new();
    for _ in 0..SETTLE_FRAMES {
        solver.step(&mut world, DT, SUBSTEPS);
    }
    assert_eq!(
        awake_count(&world, &handles),
        0,
        "the field must be fully asleep before the shortcut can engage"
    );
    // Nothing else may keep the shortcut from engaging.
    assert!(world.joints.is_empty());
    assert!(world.soft_bodies.is_empty());
    assert!(world.articulations.is_empty());

    let mut fast_world = world.clone();
    let mut full_world = world.clone();
    // Dropping the settling solver proves the shortcut does not depend on
    // solver-retained state being warm.
    let mut fast = solver_with_shortcut(true);
    let mut full = solver_with_shortcut(false);

    for frame in 0..TAIL_FRAMES {
        fast.step(&mut fast_world, DT, SUBSTEPS);
        full.step(&mut full_world, DT, SUBSTEPS);

        let fast_events = sorted_events(fast_world.drain_contact_events());
        let full_events = sorted_events(full_world.drain_contact_events());
        assert_eq!(
            fast_events, full_events,
            "frame {frame}: contact events diverged between the resting shortcut and the full path"
        );
        assert_eq!(
            fingerprint(&fast_world),
            fingerprint(&full_world),
            "frame {frame}: world state diverged between the resting shortcut and the full path"
        );
        for &handle in &handles {
            let fast_position = fast_world.bodies.position(handle).expect("live body");
            let full_position = full_world.bodies.position(handle).expect("live body");
            assert_eq!(
                fast_position, full_position,
                "frame {frame}: body {handle:?} position diverged"
            );
            assert_eq!(
                fast_world.bodies.is_sleeping(handle),
                full_world.bodies.is_sleeping(handle),
                "frame {frame}: body {handle:?} sleep state diverged"
            );
        }
    }

    // The world really did stay at rest, so the comparison exercised the
    // shortcut from the first frame on.
    assert_eq!(awake_count(&fast_world, &handles), 0);
}

#[test]
fn resting_shortcut_stands_down_while_any_body_is_awake() {
    let (mut world, handles) = field();
    let mut solver = XpbdSolver::new();
    for _ in 0..SETTLE_FRAMES {
        solver.step(&mut world, DT, SUBSTEPS);
        let _ = world.drain_contact_events();
    }
    assert_eq!(awake_count(&world, &handles), 0, "field should be asleep");

    // Wake exactly one body: the shortcut must refuse, so both solvers run the
    // full pipeline and must agree frame by frame.
    let woken = handles[0];
    world.bodies.wake(woken);
    assert_eq!(awake_count(&world, &handles), 1);

    let mut fast_world = world.clone();
    let mut full_world = world.clone();
    let mut fast = solver_with_shortcut(true);
    let mut full = solver_with_shortcut(false);

    for frame in 0..TAIL_FRAMES {
        fast.step(&mut fast_world, DT, SUBSTEPS);
        full.step(&mut full_world, DT, SUBSTEPS);
        assert_eq!(
            fingerprint(&fast_world),
            fingerprint(&full_world),
            "frame {frame}: an awake body must keep the full contact pipeline"
        );
        let fast_events = sorted_events(fast_world.drain_contact_events());
        let full_events = sorted_events(full_world.drain_contact_events());
        assert_eq!(fast_events, full_events, "frame {frame}: events diverged");
    }
}
