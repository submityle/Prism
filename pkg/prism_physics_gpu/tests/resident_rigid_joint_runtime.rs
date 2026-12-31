//! Runtime joint authoring in the resident rigid world: adding and removing
//! joints between frames instead of rebuilding the world.
//!
//! A joint used to be a construction-time fact. The world sized its row table,
//! baked its connectivity and computed its island count once, and the only way to
//! put a fifth joint into a ragdoll was to throw the world away and build another.
//! These tests defend the replacement: a slot table with a free list, a handle
//! that expires, connectivity re-derived on mutation, and — the reason the idle
//! case is worth defending at all — a **step path that is still free of host
//! synchronisation**.
//!
//! The properties under test, in the order they appear below:
//!
//! 1. A joint added at runtime joins two bodies into one articulation, and
//!    removing it lets them go their separate ways again.
//! 2. Slot reuse is last-in-first-out, so churn is deterministic.
//! 3. A joint added between settled, sleeping bodies wakes the island it merges
//!    *before* the next step, so the sleep invariant survives the mutation.
//! 4. Churn on a detached island does not perturb an island that is still
//!    solving, down to the bits of the accumulated impulses it is solving with.
//! 5. Two runs of the same mutation script are bit-identical.
//! 6. Every rejection leaves the world untouched.
//! 7. Mutation may cost a host sync; the step path still may not.

#![expect(
    clippy::print_stdout,
    reason = "the no-adapter path prints why it is skipping, as the sibling resident tests do"
)]

use glam::Vec3;
use prism_physics_gpu::context::GpuContext;
use prism_physics_gpu::rigid::resident::{
    GpuResidentRigidWorld, ResidentBody, ResidentBodySnapshot, ResidentJoint, ResidentJointKind,
    ResidentRigidError, ResidentWorldConfig,
};

/// The world's device, or `None` when this machine has no adapter.
fn context() -> Option<GpuContext> {
    match GpuContext::try_headless() {
        Some(ctx) => Some(ctx),
        None => {
            println!("no compute adapter available; skipping the resident joint runtime test");
            None
        }
    }
}

/// A world config with `slots` joint slots and no gravity, so a test can watch the
/// joint constraint alone without a ground plane and without contacts.
fn floating_config(slots: u32) -> ResidentWorldConfig {
    ResidentWorldConfig {
        gravity: Vec3::ZERO,
        joint_capacity: slots,
        // Sleeping would freeze the body that is not moving, which is the body
        // several of these tests watch drift.
        sleep_time: 1.0e6,
        ..ResidentWorldConfig::default()
    }
}

/// Two spheres two metres apart with no ground and no joint, so they can drift.
///
/// The second body moves at 0.4 m/s along +x; the first is at rest. Without a
/// joint the gap opens by 0.4 m/s, slowly enough that a joint's position
/// projection is a correction rather than a collision.
fn drifting_pair() -> Vec<ResidentBody> {
    vec![
        ResidentBody::solid_sphere(Vec3::ZERO, 0.5, 1000.0),
        ResidentBody::solid_sphere(Vec3::new(2.0, 0.0, 0.0), 0.5, 1000.0)
            .with_velocities(Vec3::new(0.4, 0.0, 0.0), Vec3::ZERO),
    ]
}

/// A ball joint whose two anchors coincide while the bodies sit two metres apart:
/// the pair is exactly rigid in translation and free to rotate.
fn rod(a: u32, b: u32) -> ResidentJoint {
    ResidentJoint::Ball {
        body_a: a,
        body_b: b,
        anchor_a: Vec3::new(1.0, 0.0, 0.0),
        anchor_b: Vec3::new(-1.0, 0.0, 0.0),
        cone_limit: None,
    }
}

/// The distance between the two body origins.
fn gap(snapshot: &[ResidentBodySnapshot]) -> f32 {
    (snapshot[0].position - snapshot[1].position).length()
}

/// Every bit of every body's state, in a stable order.
///
/// Determinism is compared through this rather than through the floats: two runs
/// that differ in the last mantissa bit are two different simulations, and `==` on
/// an `f32` would call a NaN pair equal.
fn body_bits(snapshot: &[ResidentBodySnapshot]) -> Vec<u32> {
    let mut bits = Vec::with_capacity(snapshot.len() * 14);
    for body in snapshot {
        bits.extend(body.position.to_array().map(f32::to_bits));
        bits.extend(body.orientation.to_array().map(f32::to_bits));
        bits.extend(body.linear_velocity.to_array().map(f32::to_bits));
        bits.extend(body.angular_velocity.to_array().map(f32::to_bits));
        bits.push(u32::from(body.asleep));
    }
    bits
}

/// Steps `frames` times, ignoring the returned metrics.
fn advance(world: &mut GpuResidentRigidWorld, frames: usize) {
    for _ in 0..frames {
        world.step().expect("a supported scene never faults");
    }
}

#[test]
fn a_runtime_ball_joint_makes_two_bodies_one_articulation() {
    let Some(ctx) = context() else {
        return;
    };

    let bodies = drifting_pair();
    let mut world =
        GpuResidentRigidWorld::new(&ctx, &bodies, floating_config(1)).expect("a two-sphere scene");
    assert_eq!(world.joint_count(), 0, "the world starts with no joints");
    assert_eq!(world.joint_extent(), 0, "and dispatches over no slot");
    assert_eq!(
        world.island_count(),
        2,
        "two unjointed bodies are two islands"
    );

    // Drift apart first, so the joint is added to a pair that is visibly moving
    // apart rather than to the pose it was authored in.
    advance(&mut world, 30);
    let before = world.read_bodies().expect("readback never faults");
    let drifted = gap(&before);
    assert!(
        drifted > 2.1,
        "the pair must be drifting apart before the joint is added, gap {drifted}"
    );

    world
        .add_joint(rod(0, 1))
        .expect("a ball joint between two dynamic bodies is a supported joint");
    assert_eq!(world.joint_count(), 1, "the joint is live");
    assert_eq!(world.joint_extent(), 1, "and the dispatch covers its slot");
    assert_eq!(
        world.island_count(),
        1,
        "two bodies held by one joint are one articulation"
    );

    // The joint pulls the anchors back together, then holds them there.
    advance(&mut world, 90);
    let after = world.read_bodies().expect("readback never faults");
    let held = gap(&after);
    assert!(
        (held - 2.0).abs() < 0.02,
        "a jointed pair must hold its anchor separation, gap {held} from 2.0"
    );

    // And it keeps holding it: the constraint does not decay.
    advance(&mut world, 60);
    let later = gap(&world.read_bodies().expect("readback never faults"));
    assert!(
        (later - 2.0).abs() < 0.02,
        "the constraint must still hold 60 frames later, gap {later} from 2.0"
    );

    let joints = world.read_joints().expect("readback never faults");
    assert_eq!(joints.len(), 1, "one live joint reads back");
    assert_eq!(joints[0].kind, ResidentJointKind::Ball);
    assert_eq!((joints[0].body_a, joints[0].body_b), (0, 1));
}

#[test]
fn removing_a_runtime_joint_separates_the_pair_again() {
    let Some(ctx) = context() else {
        return;
    };

    // Authored at construction this time, then dismembered at runtime.
    let bodies = drifting_pair();
    let mut world =
        GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &[rod(0, 1)], floating_config(1))
            .expect("a jointed two-sphere scene");
    assert_eq!(
        world.island_count(),
        1,
        "the authored joint merges the pair"
    );
    assert_eq!(world.joint_extent(), 1);

    // The authored joint holds the pair at its authored separation while it is
    // there, so this is a state the removal starts from.
    advance(&mut world, 60);
    let held = gap(&world.read_bodies().expect("readback never faults"));
    assert!(
        (held - 2.0).abs() < 0.02,
        "the authored joint holds, gap {held}"
    );

    let joints = world.read_joints().expect("readback never faults");
    let handle = world
        .joint_handle(0)
        .expect("an authored joint is reachable by its slot");
    let removed = world
        .remove_joint(handle)
        .expect("the only live joint is removable");
    // The snapshot is the joint that was there, not an empty one.
    assert_eq!(removed.kind, joints[0].kind);
    assert_eq!((removed.body_a, removed.body_b), (0, 1));
    assert_eq!(removed.anchor_a, joints[0].anchor_a);
    assert_eq!(removed.anchor_b, joints[0].anchor_b);

    assert_eq!(world.joint_count(), 0, "the joint is gone");
    assert_eq!(world.joint_extent(), 0, "and its slot left the dispatch");
    assert_eq!(
        world.island_count(),
        2,
        "the pair falls back into two islands"
    );
    assert!(
        world
            .read_joints()
            .expect("readback never faults")
            .is_empty(),
        "a world with no live joint reads back none"
    );

    // Give the second body a relative velocity again and watch the gap reopen.
    world
        .wake_body(1, Vec3::new(0.4, 0.0, 0.0))
        .expect("an in-range body is wakable");
    advance(&mut world, 30);
    let freed = gap(&world.read_bodies().expect("readback never faults"));
    assert!(
        freed > held + 0.1,
        "with the joint gone the pair must drift apart again, gap {freed} from {held}"
    );
}

#[test]
fn slots_are_reused_last_in_first_out() {
    let Some(ctx) = context() else {
        return;
    };

    // Six separated spheres, so a joint between any pair is honest and every body
    // stays out of contact with the others.
    let bodies = (0..6)
        .map(|index| {
            ResidentBody::solid_sphere(Vec3::new(index as f32 * 10.0, 0.0, 0.0), 0.5, 1000.0)
        })
        .collect::<Vec<_>>();
    let mut world =
        GpuResidentRigidWorld::new(&ctx, &bodies, floating_config(4)).expect("a six-sphere scene");

    let first = world.add_joint(rod(0, 1)).expect("a free slot");
    let second = world.add_joint(rod(2, 3)).expect("a second free slot");
    let third = world.add_joint(rod(4, 5)).expect("a third free slot");
    assert_eq!(
        (first.slot(), second.slot(), third.slot()),
        (0, 1, 2),
        "a growing world takes its slots in order"
    );
    assert_eq!(world.joint_extent(), 3);
    assert_eq!(world.island_count(), 3, "three rods, three islands");

    // The hole is at slot 1. The next add must take it, not extend past slot 2.
    world
        .remove_joint(second)
        .expect("a live joint is removable");
    assert_eq!(
        world.joint_extent(),
        3,
        "retiring a slot below the top leaves the extent alone"
    );
    let reused = world.add_joint(rod(2, 3)).expect("the free slot");
    assert_eq!(
        reused.slot(),
        1,
        "slots come off the free list last-in-first-out, got slot {}",
        reused.slot()
    );
    assert_eq!(
        reused.generation(),
        1,
        "the reused slot's generation advanced, got {}",
        reused.generation()
    );

    // The handle that named the retired joint is dead even though its slot holds a
    // joint again, and a second removal of the live handle is refused the same way.
    assert_eq!(
        world.remove_joint(second),
        Err(ResidentRigidError::JointHandleReleased {
            slot: 1,
            generation: 0
        }),
        "a handle whose slot was reused must not remove the new occupant"
    );
    world
        .remove_joint(reused)
        .expect("the reused joint is live");
    assert_eq!(
        world.remove_joint(reused),
        Err(ResidentRigidError::JointHandleReleased {
            slot: 1,
            generation: 1
        }),
        "a handle cannot be retired twice"
    );
    // Put a joint back in slot 1 so the later slot-order assertions have a pair.
    let readded = world.add_joint(rod(2, 3)).expect("the free slot again");
    assert_eq!(
        (readded.slot(), readded.generation()),
        (1, 2),
        "the slot's generation counts its removals"
    );

    // Retiring the top slot shrinks the dispatch; the hole below it does not.
    world
        .remove_joint(third)
        .expect("a live joint is removable");
    assert_eq!(
        world.joint_extent(),
        2,
        "the extent is one past the highest live slot"
    );
    let live = world.read_joints().expect("readback never faults");
    assert_eq!(
        live.iter().map(|joint| joint.body_a).collect::<Vec<_>>(),
        vec![0, 2],
        "read_joints returns the live slots in slot order"
    );
    assert_eq!(world.joint_count(), 2, "two joints are live");
}

#[test]
fn adding_a_joint_to_a_settled_sleeping_pair_wakes_the_island() {
    let Some(ctx) = context() else {
        return;
    };

    // Two spheres resting on the ground, apart, and a halfspace. Neither sphere is
    // jointed yet, so each is its own island and each can sleep on its own.
    let mut bodies = vec![
        ResidentBody::solid_sphere(Vec3::new(0.0, 0.5, 0.0), 0.5, 1000.0),
        ResidentBody::solid_sphere(Vec3::new(3.0, 0.5, 0.0), 0.5, 1000.0),
        ResidentBody::halfspace(Vec3::Y, 0.0),
    ];
    let mut world = GpuResidentRigidWorld::new(
        &ctx,
        &bodies,
        ResidentWorldConfig {
            joint_capacity: 1,
            ..ResidentWorldConfig::default()
        },
    )
    .expect("a supported scene");
    assert_eq!(world.island_count(), 3, "three bodies, three islands");

    // Settle until both sphere bodies report asleep, then one frame more so the
    // promotion has landed.
    let mut settled = false;
    for _ in 0..240 {
        world.step().expect("a supported scene never faults");
        let snapshot = world.read_bodies().expect("readback never faults");
        if snapshot[0].asleep && snapshot[1].asleep {
            settled = true;
            break;
        }
    }
    assert!(settled, "two resting spheres must sleep within 240 frames");

    // The joint whose anchors already coincide, so the wake is the only thing this
    // mutation changes.
    let handle = world
        .add_joint(ResidentJoint::Ball {
            body_a: 0,
            body_b: 1,
            anchor_a: Vec3::new(1.5, 0.0, 0.0),
            anchor_b: Vec3::new(-1.5, 0.0, 0.0),
            cone_limit: None,
        })
        .expect("a ball joint between two dynamic bodies is supported");
    assert_eq!(
        world.island_count(),
        2,
        "the merged pair is one island and the halfspace is another"
    );

    // The wake must be visible on the very next frame, not eventually: a joint row
    // that connects an asleep body to an awake one is the state the sleep stage
    // cannot recover from.
    world.step().expect("a supported scene never faults");
    let snapshot = world.read_bodies().expect("readback never faults");
    assert!(
        !snapshot[0].asleep && !snapshot[1].asleep,
        "adding a joint to a settled pair must wake both bodies, asleep {:?}",
        (snapshot[0].asleep, snapshot[1].asleep)
    );

    // And the pair then settles again as one island, never half awake.
    let island = world.island_bodies(0).expect("island 0 exists").to_vec();
    assert_eq!(
        island.len(),
        2,
        "island 0 is the merged pair, got {island:?}"
    );
    let mut resettled = false;
    for frame in 0..240 {
        world.step().expect("a supported scene never faults");
        let snapshot = world.read_bodies().expect("readback never faults");
        let asleep = snapshot.iter().map(|body| body.asleep).collect::<Vec<_>>();
        let asleep_count = island.iter().filter(|body| asleep[**body as usize]).count();
        assert!(
            asleep_count == 0 || asleep_count == island.len(),
            "frame {frame}: the merged island mixes {asleep_count} asleep bodies with {} awake ones",
            island.len() - asleep_count
        );
        if asleep_count == island.len() {
            resettled = true;
            break;
        }
    }
    assert!(
        resettled,
        "the merged pair must come back to rest as one island"
    );

    // Removing it must not leave either body permanently asleep by association:
    // each becomes its own island and keeps its own timer.
    world
        .remove_joint(handle)
        .expect("the joint added above is live");
    assert_eq!(
        world.island_count(),
        3,
        "the pair splits back into two islands"
    );
    advance(&mut world, 1);
    let snapshot = world.read_bodies().expect("readback never faults");
    assert!(
        snapshot[0].asleep && snapshot[1].asleep,
        "a pair that was already at rest stays at rest when the joint is removed, asleep {:?}",
        (snapshot[0].asleep, snapshot[1].asleep)
    );
    let _ = &mut bodies;
}

#[test]
fn churn_in_a_detached_island_leaves_a_solving_island_untouched() {
    let Some(ctx) = context() else {
        return;
    };

    // A three-link chain settling on the ground, plus two spheres a hundred metres
    // away that touch nothing. The chain is one island; the far pair is another.
    let scene = |with_gravity: bool| {
        let radius = 0.5;
        let spacing = 1.05;
        let half = spacing * 0.5;
        let mut bodies = (0..3)
            .map(|link| {
                ResidentBody::solid_sphere(
                    Vec3::new(link as f32 * spacing, radius, 0.0),
                    radius,
                    1000.0,
                )
            })
            .collect::<Vec<_>>();
        bodies.push(ResidentBody::halfspace(Vec3::Y, 0.0));
        bodies.push(ResidentBody::solid_sphere(
            Vec3::new(100.0, radius, 0.0),
            radius,
            1000.0,
        ));
        bodies.push(ResidentBody::solid_sphere(
            Vec3::new(103.0, radius, 0.0),
            radius,
            1000.0,
        ));
        let joints = (0..2)
            .map(|index| ResidentJoint::Ball {
                body_a: index,
                body_b: index + 1,
                anchor_a: Vec3::new(half, 0.0, 0.0),
                anchor_b: Vec3::new(-half, 0.0, 0.0),
                cone_limit: None,
            })
            .collect::<Vec<_>>();
        let config = ResidentWorldConfig {
            joint_capacity: 3,
            gravity: if with_gravity {
                ResidentWorldConfig::default().gravity
            } else {
                Vec3::ZERO
            },
            ..ResidentWorldConfig::default()
        };
        (bodies, joints, config)
    };

    let (bodies, joints, config) = scene(true);
    let mut control = GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, config)
        .expect("a supported scene");
    let mut churned = GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, config)
        .expect("a supported scene");
    assert_eq!(
        control.island_count(),
        4,
        "chain, ground, and two singletons"
    );

    // The same motion, with a joint authored and retired on the detached pair
    // mid-run. If the churn reached the chain at all — through a re-baked island,
    // a cleared impulse row, or a rebuilt gate — the two traces would part.
    let mut handle = None;
    for frame in 0..60 {
        control.step().expect("a supported scene never faults");
        match frame {
            5 => {
                handle = Some(
                    churned
                        .add_joint(rod(4, 5))
                        .expect("a free slot and two dynamic bodies"),
                );
            }
            20 => {
                churned
                    .remove_joint(handle.expect("added at frame 5"))
                    .expect("the joint added at frame 5 is live");
            }
            _ => {}
        }
        churned.step().expect("a supported scene never faults");

        let quiet = body_bits(&control.read_bodies().expect("readback never faults"));
        let busy = body_bits(&churned.read_bodies().expect("readback never faults"));
        // The chain is bodies 0..=2; body 3 is the immovable ground.
        assert_eq!(
            quiet[..3 * 14],
            busy[..3 * 14],
            "frame {frame}: churn on a detached island moved the chain"
        );
    }
}

#[test]
fn two_identical_mutation_scripts_are_bit_identical() {
    let Some(ctx) = context() else {
        return;
    };

    let script = |ctx: &GpuContext| {
        let bodies = drifting_pair();
        let mut world = GpuResidentRigidWorld::new(ctx, &bodies, floating_config(2))
            .expect("a two-sphere scene");
        let mut trace = Vec::new();
        let mut handle = None;
        for frame in 0..60 {
            match frame {
                20 => {
                    handle = Some(world.add_joint(rod(0, 1)).expect("a free slot"));
                }
                40 => {
                    world
                        .remove_joint(handle.expect("added at frame 20"))
                        .expect("the joint added at frame 20 is live");
                }
                _ => {}
            }
            world.step().expect("a supported scene never faults");
            trace.push(body_bits(
                &world.read_bodies().expect("readback never faults"),
            ));
        }
        trace
    };

    let first = script(&ctx);
    let second = script(&ctx);
    assert_eq!(first.len(), second.len());
    for (frame, (a, b)) in first.iter().zip(second.iter()).enumerate() {
        assert_eq!(a, b, "frame {frame}: two runs of the same script diverged");
    }
}

#[test]
fn every_rejection_leaves_the_world_untouched() {
    let Some(ctx) = context() else {
        return;
    };

    let bodies = vec![
        ResidentBody::solid_sphere(Vec3::ZERO, 0.5, 1000.0),
        ResidentBody::solid_sphere(Vec3::new(10.0, 0.0, 0.0), 0.5, 1000.0),
        ResidentBody::halfspace(Vec3::Y, 0.0),
        // An immovable sphere: a second static body, so a joint between it and the
        // halfspace has nothing to solve.
        ResidentBody::sphere(Vec3::new(20.0, 5.0, 0.0), 0.5, 0.0, 0.0),
    ];
    let mut world = GpuResidentRigidWorld::new(
        &ctx,
        &bodies,
        ResidentWorldConfig {
            joint_capacity: 1,
            gravity: Vec3::ZERO,
            sleep_time: 1.0e6,
            ..ResidentWorldConfig::default()
        },
    )
    .expect("a supported scene");

    // A body index past the scene.
    assert_eq!(
        world.add_joint(rod(0, 9)),
        Err(ResidentRigidError::JointBodyOutOfRange {
            joint: 0,
            body: 9,
            bodies: 4
        })
    );
    // Two immovable bodies.
    assert_eq!(
        world.add_joint(ResidentJoint::Ball {
            body_a: 2,
            body_b: 3,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            cone_limit: None,
        }),
        Err(ResidentRigidError::JointBetweenStaticBodies {
            joint: 0,
            body_a: 2,
            body_b: 3
        })
    );
    // A hinge with no direction.
    assert_eq!(
        world.add_joint(ResidentJoint::Revolute {
            body_a: 0,
            body_b: 1,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            axis: Vec3::ZERO,
            limit: None,
            motor: None,
        }),
        Err(ResidentRigidError::DegenerateJointAxis { joint: 0 })
    );
    // A non-finite anchor.
    assert!(matches!(
        world.add_joint(ResidentJoint::Ball {
            body_a: 0,
            body_b: 1,
            anchor_a: Vec3::new(f32::NAN, 0.0, 0.0),
            anchor_b: Vec3::ZERO,
            cone_limit: None,
        }),
        Err(ResidentRigidError::JointInvalid { joint: 0, .. })
    ));

    // None of that consumed a slot or moved a counter.
    assert_eq!(world.joint_count(), 0, "rejections add nothing");
    assert_eq!(world.joint_extent(), 0, "and dispatch over nothing");
    assert_eq!(world.island_count(), 4, "and leave the islands alone");

    // The first slot is still free, so the first accepted joint takes it.
    let first = world.add_joint(rod(0, 1)).expect("a supported joint");
    assert_eq!(first.slot(), 0, "the rejections did not burn the slot");
    // ... and now the capacity is exhausted.
    assert_eq!(
        world.add_joint(rod(0, 1)),
        Err(ResidentRigidError::JointCapacityExceeded {
            joints: 2,
            capacity: 1
        }),
        "a full table rejects rather than overwrites"
    );

    // A handle from another world names nothing here, whatever slot it holds.
    let mut stranger = GpuResidentRigidWorld::new(
        &ctx,
        &drifting_pair(),
        ResidentWorldConfig {
            joint_capacity: 1,
            gravity: Vec3::ZERO,
            sleep_time: 1.0e6,
            ..ResidentWorldConfig::default()
        },
    )
    .expect("a supported scene");
    let foreign = stranger.add_joint(rod(0, 1)).expect("a supported joint");
    assert_eq!(
        world.remove_joint(foreign),
        Err(ResidentRigidError::JointHandleUnknown {
            slot: foreign.slot()
        }),
        "a handle must not name a joint in a world that did not mint it"
    );
    // The foreign world still holds its own joint.
    assert_eq!(stranger.joint_count(), 1);
    assert!(
        world.joint_handle(first.slot()).is_some(),
        "and the local joint is still live"
    );
}

#[test]
fn the_step_path_stays_host_sync_free_across_mutations() {
    let Some(ctx) = context() else {
        return;
    };

    let bodies = drifting_pair();
    let mut world =
        GpuResidentRigidWorld::new(&ctx, &bodies, floating_config(1)).expect("a two-sphere scene");

    advance(&mut world, 10);
    assert_eq!(
        world.host_sync_count(),
        0,
        "stepping a world and polling its metrics is not a host sync"
    );

    // Adding a joint needs the live reference pose, which only the device knows: it
    // is the single host sync a mutation may spend, and it buys the joint.
    let handle = world.add_joint(rod(0, 1)).expect("a supported joint");
    assert_eq!(
        world.host_sync_count(),
        1,
        "one reference-pose readback, one sync"
    );

    advance(&mut world, 30);
    assert_eq!(
        world.host_sync_count(),
        1,
        "stepping a jointed world is not a host sync"
    );

    // Removing a joint needs nothing from the device.
    world.remove_joint(handle).expect("a live joint");
    assert_eq!(world.host_sync_count(), 1, "removal reads nothing back");

    advance(&mut world, 30);
    assert_eq!(
        world.host_sync_count(),
        1,
        "stepping an empty joint table is not a host sync"
    );
}
