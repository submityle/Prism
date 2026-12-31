//! Runtime body authoring: adding and removing bodies on a live resident world.
//!
//! Before the slot layer the body set was fixed at construction, so spawning a
//! ragdoll or deleting debris meant rebuilding the world — which drops the
//! warm-start state and re-uploads every array. These tests pin the properties
//! that make the runtime path usable instead:
//!
//! * a mutation reopens the movement gate for exactly the work it invalidated,
//!   and a settled world with spare capacity still skips its broad phase;
//! * an added body wakes only the island it touches, and settles there;
//! * removing a support drops what it held, removing a jointed body kills every
//!   incident joint, and no later frame names the retired slot;
//! * capacity exhaustion and handle misuse are typed failures that leave the
//!   world untouched;
//! * the same add/remove script twice produces bit-identical state.

#![expect(clippy::print_stdout, reason = "the tests announce when they skip")]

use glam::{Quat, Vec3};
use prism_physics_gpu::context::GpuContext;
use prism_physics_gpu::rigid::resident::{
    GpuResidentRigidWorld, ResidentBody, ResidentBodySnapshot, ResidentJoint, ResidentRigidError,
    ResidentWorldConfig,
};

fn context() -> Option<GpuContext> {
    match GpuContext::try_headless() {
        Some(ctx) => Some(ctx),
        None => {
            println!("no compute adapter available; skipping the body-runtime tests");
            None
        }
    }
}

/// A world with spare body slots and the default gravity.
///
/// The pair capacity is pinned so that growing the slot count only grows the
/// per-body arrays: that keeps the capacity cost test honest.
fn config(capacity: u32) -> ResidentWorldConfig {
    ResidentWorldConfig {
        body_capacity: Some(capacity),
        pair_capacity: Some(1024),
        joint_capacity: 4,
        ..ResidentWorldConfig::default()
    }
}

/// Every bit the integrator can change, for cross-world comparisons.
fn bits(body: &ResidentBodySnapshot) -> Vec<u32> {
    let mut lanes = Vec::with_capacity(14);
    for value in [body.position, body.linear_velocity, body.angular_velocity] {
        lanes.extend([value.x.to_bits(), value.y.to_bits(), value.z.to_bits()]);
    }
    lanes.extend([
        body.orientation.x.to_bits(),
        body.orientation.y.to_bits(),
        body.orientation.z.to_bits(),
        body.orientation.w.to_bits(),
    ]);
    lanes.push(u32::from(body.asleep));
    lanes
}

fn advance(world: &mut GpuResidentRigidWorld, frames: usize) {
    for _ in 0..frames {
        world.step().expect("a supported scene steps");
    }
}

/// Steps until the movement gate has reported closed for three drained frames.
///
/// The metrics ring lags the device by up to three frames, so one quiet snapshot
/// is not evidence that the world has settled.
fn settle(world: &mut GpuResidentRigidWorld, budget: usize) {
    let mut calm = 0u32;
    for _ in 0..budget {
        world.step().expect("a supported scene steps");
        if let Some(metrics) = world.try_poll_metrics().expect("metrics never fault") {
            calm = if metrics.skipped == 1 { calm + 1 } else { 0 };
            if calm == 3 {
                return;
            }
        }
    }
    panic!("the scene was still moving after {budget} frames");
}

/// A solid cube resting on the ground plane, half a metre to a side.
fn cube(position: Vec3) -> ResidentBody {
    ResidentBody::solid_box(position, Quat::IDENTITY, Vec3::splat(0.5), 1000.0)
}

/// Two isolated piles twenty metres apart on one ground plane.
///
/// Boxes rather than spheres: a sphere can roll for ever on a frictionless
/// contact, and half these tests wait for the world to fall asleep.
fn two_piles() -> Vec<ResidentBody> {
    vec![
        cube(Vec3::new(0.0, 0.5, 0.0)),
        cube(Vec3::new(20.0, 0.5, 0.0)),
        ResidentBody::halfspace(Vec3::Y, 0.0),
    ]
}

#[test]
fn spare_capacity_costs_nothing_while_it_is_unused() {
    let Some(ctx) = context() else { return };
    let mut world =
        GpuResidentRigidWorld::new(&ctx, &two_piles(), config(6)).expect("a supported scene");
    assert_eq!(world.body_capacity(), 6);
    assert_eq!(world.body_count(), 3);

    // A settled world with three spare slots still reports a closed gate: the
    // cost of capacity is memory, not per-frame work.
    settle(&mut world, 600);
    let bodies = world.read_bodies().expect("a readback never faults");
    assert_eq!(bodies.len(), 3, "only the live extent is reported");
    assert!(bodies.iter().all(|body| body.asleep));
    assert_eq!(world.host_sync_count(), 1, "one readback, one sync");

    // The spare slots are not in the broad phase either: no pairs name them.
    for contact in world.read_contacts().expect("a readback never faults") {
        assert!(
            contact.body_a < 3 && contact.body_b < 3,
            "contact names a spare slot: {contact:?}"
        );
    }
}

#[test]
fn an_added_body_wakes_only_the_island_it_touches() {
    let Some(ctx) = context() else { return };
    let mut world =
        GpuResidentRigidWorld::new(&ctx, &two_piles(), config(6)).expect("a supported scene");
    settle(&mut world, 600);
    let before = world.read_bodies().expect("a readback never faults");
    assert!(
        before[1].asleep,
        "the far pile is asleep before the mutation"
    );
    let syncs = world.host_sync_count();

    // Dropped square onto the near pile: it lands, wakes that pile and stops.
    let handle = world
        .add_body(cube(Vec3::new(0.0, 2.2, 0.0)))
        .expect("capacity is spare");
    assert_eq!(handle.slot(), 3, "the lowest spare slot");
    assert_eq!(handle.generation(), 0);
    assert_eq!(
        world.body_handle(3),
        Some(handle),
        "authored index converts"
    );
    assert_eq!(world.body_handle(4), None, "a spare slot has no handle");
    assert_eq!(world.body_count(), 4);
    assert_eq!(
        world.host_sync_count(),
        syncs,
        "an add performs no readback"
    );

    // The first frame after the mutation rebuilds the dispatch sizes, so the
    // gate must be open even though the device state was quiet one frame ago.
    let mut reopened = false;
    for _ in 0..8 {
        world.step().expect("a supported scene steps");
        if let Some(metrics) = world.try_poll_metrics().expect("metrics never fault") {
            if metrics.skipped == 0 {
                reopened = true;
            }
        }
    }
    assert!(reopened, "the mutation frame must reopen the movement gate");

    advance(&mut world, 150);
    let after = world.read_bodies().expect("a readback never faults");
    assert_eq!(after.len(), 4);
    assert!(after[1].asleep, "the far pile was never woken");
    assert_eq!(
        bits(&after[1]),
        bits(&before[1]),
        "the untouched island must not move a bit"
    );
    assert!(
        (after[3].position.y - 1.45).abs() < 0.2,
        "the added body came to rest on the near pile, at y={}",
        after[3].position.y
    );

    // Removing it again returns the world to the state it settled in: the gate
    // closes, which is the proof that the mutation frame was the only extra work.
    let added = world
        .body_handle(3)
        .expect("the slot still holds the added body");
    world.remove_body(added).expect("the handle is live");
    settle(&mut world, 900);
    let quiet = world.read_bodies().expect("a readback never faults");
    assert!(quiet[0].asleep, "the near pile settles back to rest");
    assert!(quiet[1].asleep, "and the far pile still never woke");
    assert_eq!(
        bits(&quiet[1]),
        bits(&before[1]),
        "the far pile is still bit-identical"
    );
}

#[test]
fn removing_the_support_of_a_stack_lets_the_rest_fall() {
    let Some(ctx) = context() else { return };
    let bodies = vec![
        ResidentBody::solid_box(
            Vec3::new(0.0, 0.5, 0.0),
            Quat::IDENTITY,
            Vec3::splat(0.5),
            1000.0,
        ),
        ResidentBody::solid_box(
            Vec3::new(0.0, 1.5, 0.0),
            Quat::IDENTITY,
            Vec3::splat(0.5),
            1000.0,
        ),
        ResidentBody::halfspace(Vec3::Y, 0.0),
    ];
    let mut world =
        GpuResidentRigidWorld::new(&ctx, &bodies, config(4)).expect("a supported scene");
    settle(&mut world, 600);
    let before = world.read_bodies().expect("a readback never faults");
    assert!(
        before[1].asleep && (before[1].position.y - 1.5).abs() < 0.1,
        "the stack rests on its support, at y={}",
        before[1].position.y
    );

    let support = world.body_handle(0).expect("slot zero holds the support");
    let syncs = world.host_sync_count();
    world.remove_body(support).expect("the handle is live");
    assert_eq!(
        world.host_sync_count(),
        syncs,
        "a removal performs no readback"
    );
    assert_eq!(world.body_count(), 2);
    assert_eq!(world.body_handle(0), None, "the slot issues no handle");

    advance(&mut world, 120);
    let after = world.read_bodies().expect("a readback never faults");
    assert_eq!(after.len(), 3, "the extent still spans the retired slot");
    assert!(after[0].asleep, "a retired slot reports asleep");
    assert!(
        after[1].position.y < 1.05,
        "the top box fell once its support vanished, at y={}",
        after[1].position.y
    );
    assert!(
        after[1].position.y > 0.4,
        "and lands on the ground, not through it, at y={}",
        after[1].position.y
    );
    // Every manifold lane in the buffer was written after the removal, so any
    // pair naming the retired slot would be a dangling row.
    for contact in world.read_contacts().expect("a readback never faults") {
        assert!(
            contact.body_a != 0 && contact.body_b != 0,
            "contact still names the retired slot: {contact:?}"
        );
        assert!(contact.count > 0, "an empty manifold reached the readback");
    }
}

#[test]
fn removing_a_jointed_body_kills_every_incident_joint() {
    let Some(ctx) = context() else { return };
    let bodies = vec![
        ResidentBody::solid_sphere(Vec3::new(0.0, 0.5, 0.0), 0.5, 1000.0),
        ResidentBody::solid_sphere(Vec3::new(1.05, 0.5, 0.0), 0.5, 1000.0),
        ResidentBody::solid_sphere(Vec3::new(2.10, 0.5, 0.0), 0.5, 1000.0),
        ResidentBody::halfspace(Vec3::Y, 0.0),
    ];
    let rod = |body_a, body_b| ResidentJoint::Ball {
        body_a,
        body_b,
        anchor_a: Vec3::new(0.5, 0.0, 0.0),
        anchor_b: Vec3::new(-0.5, 0.0, 0.0),
        cone_limit: Some(1.0),
    };
    let joints = vec![rod(0, 1), rod(1, 2)];
    let mut world = GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, config(5))
        .expect("a supported scene");
    assert_eq!(world.joint_count(), 2);
    assert_eq!(world.island_count(), 2, "the rod and the ground");

    settle(&mut world, 600);
    assert_eq!(
        world.read_joints().expect("a readback never faults").len(),
        2
    );

    let middle = world
        .body_handle(1)
        .expect("slot one holds the middle link");
    world.remove_body(middle).expect("the handle is live");
    assert_eq!(world.joint_count(), 0, "both incident joints died");
    assert_eq!(
        world.island_count(),
        3,
        "every remaining body is its own island"
    );
    assert!(
        world
            .read_joints()
            .expect("a readback never faults")
            .is_empty(),
        "no joint row survives the removal"
    );
    assert_eq!(
        world.remove_body(middle),
        Err(ResidentRigidError::BodyHandleReleased {
            slot: 1,
            generation: 0,
        }),
        "the spent handle cannot retire anything twice"
    );

    advance(&mut world, 90);
    assert!(world
        .read_joints()
        .expect("a readback never faults")
        .is_empty());
    for contact in world.read_contacts().expect("a readback never faults") {
        assert!(
            contact.body_a != 1 && contact.body_b != 1,
            "contact still names the removed body: {contact:?}"
        );
    }
    let after = world.read_bodies().expect("a readback never faults");
    assert!(after[1].asleep, "the retired slot is inert");
}

#[test]
fn exhausted_capacity_rejects_without_mutating() {
    let Some(ctx) = context() else { return };
    // Three bodies and three slots: nothing is spare.
    let bodies = two_piles();
    let mut world =
        GpuResidentRigidWorld::new(&ctx, &bodies, config(3)).expect("a supported scene");
    let mut control =
        GpuResidentRigidWorld::new(&ctx, &bodies, config(3)).expect("a supported scene");
    settle(&mut world, 600);
    settle(&mut control, 600);
    let syncs = world.host_sync_count();
    let steps = world.step_count();

    let error = world
        .add_body(ResidentBody::solid_sphere(Vec3::ZERO, 0.5, 1000.0))
        .expect_err("there is no spare slot");
    assert_eq!(
        error,
        ResidentRigidError::BodyCapacityExceeded {
            bodies: 4,
            capacity: 3,
        }
    );
    assert_eq!(world.body_count(), 3, "the refused add changed nothing");
    assert_eq!(world.step_count(), steps);
    assert_eq!(world.host_sync_count(), syncs, "and read nothing back");

    // A refused add leaves the world bit-identical to a twin that never tried.
    advance(&mut world, 60);
    advance(&mut control, 60);
    let refused = world.read_bodies().expect("a readback never faults");
    let untouched = control.read_bodies().expect("a readback never faults");
    assert_eq!(refused.len(), untouched.len());
    for (a, b) in refused.iter().zip(untouched.iter()) {
        assert_eq!(bits(a), bits(b), "the refusal perturbed the world");
    }
}

#[test]
fn stale_and_foreign_handles_are_rejected() {
    let Some(ctx) = context() else { return };
    let bodies = two_piles();
    let mut world =
        GpuResidentRigidWorld::new(&ctx, &bodies, config(6)).expect("a supported scene");
    let mut other =
        GpuResidentRigidWorld::new(&ctx, &bodies, config(6)).expect("a supported scene");

    let handle = world
        .add_body(ResidentBody::solid_sphere(
            Vec3::new(0.0, 3.0, 0.0),
            0.5,
            1000.0,
        ))
        .expect("capacity is spare");
    let slot = handle.slot();
    world.remove_body(handle).expect("the handle is live");

    let reused = world
        .add_body(ResidentBody::solid_box(
            Vec3::new(0.0, 3.0, 0.0),
            Quat::IDENTITY,
            Vec3::splat(0.5),
            1000.0,
        ))
        .expect("the free list handed the slot back");
    assert_eq!(reused.slot(), slot);
    assert_ne!(
        reused.generation(),
        handle.generation(),
        "a reused slot carries a new generation"
    );

    let steps = world.step_count();
    assert_eq!(
        world.remove_body(handle),
        Err(ResidentRigidError::BodyHandleReleased {
            slot,
            generation: handle.generation(),
        }),
        "the stale generation cannot retire the body that reused it"
    );
    assert_eq!(world.body_count(), 4, "the rejection changed nothing");
    assert_eq!(world.step_count(), steps);

    let foreign = other
        .add_body(ResidentBody::solid_sphere(Vec3::ZERO, 0.5, 1000.0))
        .expect("capacity is spare");
    assert_eq!(
        world.remove_body(foreign),
        Err(ResidentRigidError::BodyHandleUnknown {
            slot: foreign.slot(),
        }),
        "a handle from another world names nothing here"
    );
    assert_eq!(world.body_count(), 4);
    world
        .step()
        .expect("the world still steps after two rejections");
}

#[test]
fn mutation_costs_no_host_sync() {
    let Some(ctx) = context() else { return };
    let mut world =
        GpuResidentRigidWorld::new(&ctx, &two_piles(), config(24)).expect("a supported scene");
    for _ in 0..20 {
        let handle = world
            .add_body(ResidentBody::solid_sphere(
                Vec3::new(0.0, 2.0, 0.0),
                0.25,
                1000.0,
            ))
            .expect("capacity is spare");
        world.step().expect("a supported scene steps");
        world.remove_body(handle).expect("the handle is live");
    }
    assert_eq!(world.body_count(), 3);
    assert_eq!(
        world.host_sync_count(),
        0,
        "twenty add/remove pairs cost no readback"
    );
    assert_eq!(world.body_capacity(), 24);
    // Only an explicit readback syncs.
    world.read_bodies().expect("a readback never faults");
    assert_eq!(world.host_sync_count(), 1);
}

#[test]
fn the_same_add_remove_script_is_bit_identical_twice() {
    let Some(ctx) = context() else { return };

    fn run(ctx: &GpuContext) -> Vec<Vec<u32>> {
        let mut world =
            GpuResidentRigidWorld::new(ctx, &two_piles(), config(6)).expect("a supported scene");
        advance(&mut world, 10);
        let dropped = world
            .add_body(ResidentBody::solid_sphere(
                Vec3::new(0.0, 3.0, 0.0),
                0.5,
                1000.0,
            ))
            .expect("capacity is spare");
        advance(&mut world, 30);
        world.remove_body(dropped).expect("the handle is live");
        world.step().expect("a supported scene steps");
        world
            .add_body(ResidentBody::solid_box(
                Vec3::new(0.9, 2.5, 0.0),
                Quat::IDENTITY,
                Vec3::splat(0.25),
                1000.0,
            ))
            .expect("the slot is free again");
        advance(&mut world, 300);
        world
            .read_bodies()
            .expect("a readback never faults")
            .iter()
            .map(bits)
            .collect()
    }

    let first = run(&ctx);
    let second = run(&ctx);
    assert_eq!(first.len(), 4, "the mutated extent is reported");
    assert_eq!(
        first, second,
        "the same script must produce bit-identical state"
    );
}

#[test]
fn a_body_slot_costs_the_documented_memory() {
    let Some(ctx) = context() else { return };
    // Pinned pair capacity and no instance table: the delta is the per-slot
    // state the slot layer adds, and nothing else.
    let small = GpuResidentRigidWorld::new(&ctx, &two_piles(), config(4))
        .expect("a supported scene")
        .device_bytes();
    let large = GpuResidentRigidWorld::new(&ctx, &two_piles(), config(36))
        .expect("a supported scene")
        .device_bytes();
    let per_slot = (large - small) / 32;
    println!("one spare body slot costs {per_slot} device bytes");
    assert!(
        per_slot >= 176,
        "a slot must at least hold its body record, got {per_slot}"
    );
    assert!(
        per_slot <= 512,
        "a slot should stay under half a kilobyte of state, got {per_slot}"
    );
}
