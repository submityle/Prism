//! Sleeping and waking across joints in the resident rigid world.
//!
//! Sleeping is an island property: a body held by a joint to another body cannot
//! decide on its own that the pair has come to rest, because the pair's relative
//! swing is the joint solver's residual, not motion of the island. So the world
//! promotes a whole joint-connected island at once and, symmetrically, wakes a
//! whole island at once. The invariant these tests defend is the one that makes
//! the gated frame sound:
//!
//! > no joint row ever connects an awake dynamic body to an asleep dynamic body.
//!
//! If it did, the solver would pull an immovable body against a movable one, and
//! the gated frame (which reuses the previous frame's pair set) would freeze half
//! of a moving articulation.

#![expect(
    clippy::print_stdout,
    reason = "the no-adapter path prints why it is skipping, as the sibling resident tests do"
)]

use glam::Vec3;
use prism_physics_gpu::context::GpuContext;
use prism_physics_gpu::rigid::resident::{
    GpuResidentRigidWorld, ResidentBody, ResidentJoint, ResidentMetrics, ResidentWorldConfig,
};

/// The world's device, or `None` when this machine has no adapter.
fn context() -> Option<GpuContext> {
    match GpuContext::try_headless() {
        Some(ctx) => Some(ctx),
        None => {
            println!("no compute adapter available; skipping the resident joint sleep test");
            None
        }
    }
}

/// Waits (briefly) for the next completed metrics frame.
fn metrics_now(world: &mut GpuResidentRigidWorld) -> ResidentMetrics {
    for _ in 0..200 {
        if let Some(metrics) = world.poll_metrics() {
            return metrics;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    world
        .latest_metrics()
        .expect("a stepped world always publishes metrics")
}

/// `links` spheres in a row on the ground, each ball-jointed to its right-hand
/// neighbour at anchors that already coincide, so the chain holds no joint error
/// at rest and can sleep. The halfspace is the last body, as in the sibling
/// motion-gate tests.
fn chain(links: u32) -> (Vec<ResidentBody>, Vec<ResidentJoint>) {
    let radius = 0.5;
    let spacing = 1.05;
    let half = spacing * 0.5;
    let mut bodies = Vec::with_capacity(links as usize + 1);
    for link in 0..links {
        bodies.push(ResidentBody::solid_sphere(
            Vec3::new(link as f32 * spacing, radius, 0.0),
            radius,
            1000.0,
        ));
    }
    let joints = (0..links - 1)
        .map(|index| ResidentJoint::Ball {
            body_a: index,
            body_b: index + 1,
            anchor_a: Vec3::new(half, 0.0, 0.0),
            anchor_b: Vec3::new(-half, 0.0, 0.0),
            cone_limit: None,
        })
        .collect();
    bodies.push(ResidentBody::halfspace(Vec3::Y, 0.0));
    (bodies, joints)
}

/// Advances until every body has slept, then reports the gate for that frame.
fn settle(world: &mut GpuResidentRigidWorld) -> ResidentMetrics {
    let mut metrics = None;
    for _ in 0..240 {
        world.step().expect("a supported scene never faults");
        metrics = Some(metrics_now(world));
        if metrics.expect("stepped once").pairs == 0 {
            break;
        }
    }
    metrics.expect("settle steps at least one frame")
}

/// Asserts every body of `island` is asleep or every body is awake.
fn assert_island_is_not_mixed(
    world: &GpuResidentRigidWorld,
    island: u32,
    asleep: &[bool],
    frame: usize,
) {
    let bodies = world
        .island_bodies(island)
        .expect("every island index the world reports is in range");
    let asleep_count = bodies.iter().filter(|index| asleep[**index as usize]).count();
    assert!(
        asleep_count == 0 || asleep_count == bodies.len(),
        "frame {frame}: island {island} mixes {asleep_count} asleep bodies with {} awake ones, \
         so a joint row would connect an awake body to an asleep one",
        bodies.len() - asleep_count,
    );
}

#[test]
fn a_settled_chain_puts_every_link_to_sleep_together() {
    let Some(ctx) = context() else {
        return;
    };

    let (bodies, joints) = chain(3);
    let body_count = bodies.len();
    let joint_count = joints.len() as u32;
    let config = ResidentWorldConfig {
        joint_capacity: joint_count,
        ..ResidentWorldConfig::default()
    };
    let mut world = GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, config)
        .expect("a linked chain is a supported scene");

    // The chain is one island of three bodies; the halfspace is a second island of
    // its own and can never be woken, because it is not dynamic.
    assert_eq!(
        world.island_count(),
        2,
        "three jointed bodies plus the halfspace are two islands, got {}",
        world.island_count()
    );
    let island = world.island_bodies(0).expect("island 0 exists").to_vec();
    assert_eq!(island.len(), 3, "island 0 holds the chain, got {island:?}");

    let metrics = settle(&mut world);
    assert_eq!(
        world.host_sync_count(),
        0,
        "stepping and polling metrics are not host syncs"
    );
    assert_eq!(
        metrics.skipped, 1,
        "{body_count} bodies held by {joint_count} joints at rest must gate the frame"
    );
    assert_eq!(
        metrics.joint_workgroups,
        [0, 0, 0],
        "a settled articulation launches no joint workgroup"
    );

    let snapshot = world.read_bodies().expect("readback never faults");
    let asleep = snapshot.iter().map(|body| body.asleep).collect::<Vec<_>>();
    assert!(
        asleep.iter().take(3).all(|state| *state),
        "a settled chain sleeps as one island, asleep {asleep:?}"
    );
    for body in &snapshot[..3] {
        assert_eq!(
            body.linear_velocity.length(),
            0.0,
            "a sleeping body keeps no velocity"
        );
        assert_eq!(
            body.angular_velocity.length(),
            0.0,
            "a sleeping body keeps no spin"
        );
    }
}

#[test]
fn the_island_sleep_invariant_holds_over_every_frame() {
    let Some(ctx) = context() else {
        return;
    };

    // Four links, so the island is wide enough that a per-body criterion and an
    // island criterion would disagree for several frames while it settles.
    let (bodies, joints) = chain(4);
    let joint_count = joints.len() as u32;
    let config = ResidentWorldConfig {
        joint_capacity: joint_count,
        ..ResidentWorldConfig::default()
    };
    let mut world = GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, config)
        .expect("a linked chain is a supported scene");
    let islands = world.island_count();

    let mut slept_at = None;
    for frame in 0..240 {
        world.step().expect("a supported scene never faults");
        let snapshot = world.read_bodies().expect("readback never faults");
        let asleep = snapshot.iter().map(|body| body.asleep).collect::<Vec<_>>();
        for island in 0..islands {
            assert_island_is_not_mixed(&world, island, &asleep, frame);
        }
        if slept_at.is_none() && asleep[..4].iter().all(|state| *state) {
            slept_at = Some(frame);
        }
    }
    assert!(
        slept_at.is_some(),
        "a chain of jointed spheres at rest must sleep within 240 frames"
    );
}

#[test]
fn a_poke_wakes_the_far_end_of_a_chain_in_the_same_frame() {
    let Some(ctx) = context() else {
        return;
    };

    // Three bodies in a line: 0 — 1 — 2. Body 2 is two joint hops from the poke,
    // and no contact connects any of them (the links rest 1.05 m apart, so the
    // only path between them is the joint table).
    let (bodies, joints) = chain(3);
    let joint_count = joints.len() as u32;
    let config = ResidentWorldConfig {
        joint_capacity: joint_count,
        ..ResidentWorldConfig::default()
    };
    let mut world = GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, config)
        .expect("a linked chain is a supported scene");

    let settled = settle(&mut world);
    assert_eq!(settled.skipped, 1, "the chain settles and gates before the poke");

    let before = world.read_bodies().expect("readback never faults");
    assert!(
        before[..3].iter().all(|body| body.asleep),
        "the chain must be asleep before the poke, got {:?}",
        before[..3].iter().map(|b| b.asleep).collect::<Vec<_>>()
    );

    // Poke the first link only. Nothing in the frame wakes the others on its own,
    // so they can only wake through the joint table.
    world
        .wake_body(0, Vec3::new(2.0, 0.0, 0.0))
        .expect("body 0 is a body of this world");
    world.step().expect("a supported scene never faults");
    let metrics = metrics_now(&mut world);
    assert_eq!(
        metrics.skipped, 0,
        "the poke must reopen the frame, not be swallowed by the gate"
    );

    let after = world.read_bodies().expect("readback never faults");
    let awake = after[..3]
        .iter()
        .map(|body| !body.asleep)
        .collect::<Vec<_>>();
    assert_eq!(
        awake,
        vec![true, true, true],
        "one poke must wake the whole island within one frame: body 2 is two joint hops from \
         the poke and was {:?} after the poke frame",
        if after[2].asleep { "still asleep" } else { "awake" },
    );
    let slept_again = (0..240).find_map(|frame| {
        world.step().expect("a supported scene never faults");
        let _ = metrics_now(&mut world);
        let snapshot = world.read_bodies().expect("readback never faults");
        snapshot[..3].iter().all(|body| body.asleep).then_some(frame)
    });
    assert!(
        slept_again.is_some(),
        "a woken island must settle and sleep again, not stay awake forever"
    );

    // The poked link leads, so the chain is not frozen: it moved.
    let moved = (after[0].position - before[0].position).length();
    assert!(
        moved > 1.0e-3 || after[0].linear_velocity.length() > 0.0,
        "the poked link must take part in the woken frame"
    );
}

#[test]
fn a_poke_wakes_a_wide_grid_island_in_the_same_frame() {
    let Some(ctx) = context() else {
        return;
    };

    // A fully jointed 4x4 lattice of spheres: the corner opposite the poke is six
    // joint hops away, which no hop count could cover in one frame if the wake
    // propagation were local.
    let radius = 0.5;
    let spacing = 1.05;
    let half = spacing * 0.5;
    let side = 4;
    let mut bodies = Vec::new();
    for row in 0..side {
        for col in 0..side {
            bodies.push(ResidentBody::solid_sphere(
                Vec3::new(col as f32 * spacing, radius, row as f32 * spacing),
                radius,
                1000.0,
            ));
        }
    }
    let mut joints = Vec::new();
    for row in 0..side {
        for col in 0..side - 1 {
            let index = (row * side + col) as u32;
            joints.push(ResidentJoint::Ball {
                body_a: index,
                body_b: index + 1,
                anchor_a: Vec3::new(half, 0.0, 0.0),
                anchor_b: Vec3::new(-half, 0.0, 0.0),
                cone_limit: None,
            });
        }
    }
    // The rows above link each row into a chain; these link the rows to each other
    // so that all sixteen bodies are one island.
    for row in 0..side - 1 {
        for col in 0..side {
            let index = (row * side + col) as u32;
            joints.push(ResidentJoint::Ball {
                body_a: index,
                body_b: index + side as u32,
                anchor_a: Vec3::new(0.0, 0.0, half),
                anchor_b: Vec3::new(0.0, 0.0, -half),
                cone_limit: None,
            });
        }
    }
    bodies.push(ResidentBody::halfspace(Vec3::Y, 0.0));
    let joint_count = joints.len() as u32;
    let config = ResidentWorldConfig {
        joint_capacity: joint_count,
        ..ResidentWorldConfig::default()
    };
    let mut world = GpuResidentRigidWorld::new_with_joints(&ctx, &bodies, &joints, config)
        .expect("a linked grid is a supported scene");

    let settled = settle(&mut world);
    assert_eq!(settled.skipped, 1, "the grid settles and gates before the poke");
    let island = world.island_bodies(0).expect("island 0 exists").to_vec();
    assert_eq!(island.len(), 16, "the grid is one island of sixteen bodies");

    let before = world.read_bodies().expect("readback never faults");
    assert!(
        before[..16].iter().all(|body| body.asleep),
        "the settled grid must be asleep before the poke"
    );

    world
        .wake_body(0, Vec3::new(2.0, 0.0, 0.0))
        .expect("body 0 is a body of this world");
    world.step().expect("a supported scene never faults");

    let after = world.read_bodies().expect("readback never faults");
    let still_asleep = (0..16).filter(|index| after[*index].asleep).count();
    assert_eq!(
        still_asleep, 0,
        "{still_asleep} of sixteen bodies stayed asleep after one link of the island was poked"
    );
}
