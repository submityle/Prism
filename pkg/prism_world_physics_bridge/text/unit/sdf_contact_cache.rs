//! Persistent SDF contact lifecycle: stable keys, warm starting, Coulomb
//! friction, bounded penetration recovery, TTL eviction, budgets, and replay.
//!
//! The scene is an analytic SDF half-space (`distance_mm = 100 * lattice_y`,
//! so the zero plane is `y = 0` and one millimetre of world space is one
//! millimetre of distance) plus unit-mass spheres of radius 100 mm.

use core::mem::size_of;

use glam::{Quat, Vec3};
use prism_physics_core::{
    generate_contact, BodyDesc, BodyHandle, ColliderShape, ContactManifold, ContactPoint, Isometry,
    MassProperties, PhysicsMaterial, PhysicsWorld, WorldConfig,
};
use prism_world_physics_bridge::{
    SdfContactCache, SdfContactCacheError, SdfContactCacheLimits, SdfContactMaterial,
    SdfContactSolverConfig, SdfPhysicsBridgeBudget, SdfPhysicsSnapshot, SdfSphereBatchLimits,
    SdfSphereBody, SdfSphereContactBatch, WorldSdfPhysicsBridge, WorldSdfSnapshot,
    WorldSdfTransform,
};
use prism_world_residency::{BrickCoord, SparseSdfBrickGrid};

const DT: f32 = 1.0 / 60.0;
const RADIUS_M: f32 = 0.1;
const RADIUS_MM: u32 = 100;
const UNIT_MASS: MassProperties = MassProperties {
    inv_mass: 1.0,
    inv_inertia: Vec3::ZERO,
};

/// Seven bricks of an analytic half-space, enough for the stack heights used here.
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

fn empty_world() -> PhysicsWorld {
    PhysicsWorld::new(WorldConfig::with_gravity(Vec3::new(0.0, -9.81, 0.0)))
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

fn spawn_ground(world: &mut PhysicsWorld) -> BodyHandle {
    world.spawn(BodyDesc::static_at(Vec3::ZERO).with_material(PhysicsMaterial::DEFAULT))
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

fn add_gravity(world: &mut PhysicsWorld, bodies: &[BodyHandle]) {
    for &body in bodies {
        let velocity = world.bodies.linear_velocity(body).expect("velocity");
        assert!(world
            .bodies
            .set_linear_velocity(body, velocity - Vec3::Y * 9.81 * DT));
    }
}

fn integrate(world: &mut PhysicsWorld, bodies: &[BodyHandle]) {
    for &body in bodies {
        let velocity = world.bodies.linear_velocity(body).expect("velocity");
        let position = world.bodies.position(body).expect("position");
        assert!(world.bodies.set_position(body, position + velocity * DT));
    }
}

/// One full tick of the SDF ground plus sphere-sphere support chain.
fn stack_tick(
    world: &mut PhysicsWorld,
    cache: &mut SdfContactCache,
    batch: &mut SdfSphereContactBatch,
    snapshot: &SdfPhysicsSnapshot,
    spheres: &[BodyHandle],
) {
    add_gravity(world, spheres);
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
    cache.solve(world, DT).expect("solve");
    integrate(world, spheres);
    cache.end_tick().expect("end tick");
}

/// Deepest active penetration and largest speed after a fixed tick count.
fn run_stack(warm_start: f32, ticks: usize) -> (f32, f32, Vec<u64>) {
    let mut world = empty_world();
    let ground = spawn_ground(&mut world);
    let spheres = spawn_spheres(&mut world, &[0.1, 0.3, 0.5, 0.7, 0.9]);
    let mut batch = sphere_batch(&spheres, ground);
    let snapshot = ground_snapshot();
    let mut cache = cache_with(16, 8, 3, warm_start);
    let mut trace = Vec::with_capacity(ticks);
    for _ in 0..ticks {
        stack_tick(&mut world, &mut cache, &mut batch, &snapshot, &spheres);
        trace.extend(fingerprint(&world, &cache, &spheres));
    }
    let penetration = cache.contacts().iter().fold(0.0_f32, |deepest, contact| {
        deepest.max(contact.penetration())
    });
    let speed = spheres.iter().fold(0.0_f32, |fastest, &body| {
        fastest.max(
            world
                .bodies
                .linear_velocity(body)
                .expect("velocity")
                .length(),
        )
    });
    (penetration, speed, trace)
}

/// Bit-level fingerprint of body motion and cached impulses.
fn fingerprint(world: &PhysicsWorld, cache: &SdfContactCache, bodies: &[BodyHandle]) -> Vec<u64> {
    let mut values = Vec::new();
    for contact in cache.contacts() {
        values.push(u64::from(contact.normal_impulse().to_bits()));
        values.push(u64::from(contact.tangent_impulse()[0].to_bits()));
        values.push(u64::from(contact.tangent_impulse()[1].to_bits()));
    }
    for &handle in bodies {
        values.extend(
            world
                .bodies
                .position(handle)
                .map(|position| {
                    [
                        u64::from(position.x.to_bits()),
                        u64::from(position.y.to_bits()),
                        u64::from(position.z.to_bits()),
                    ]
                })
                .unwrap_or([0; 3]),
        );
    }
    values
}

/// Hand-built half-space contact at the sphere bottom.
fn plane_manifold(
    ground: BodyHandle,
    sphere: BodyHandle,
    center: Vec3,
    penetration: f32,
) -> ContactManifold {
    let point = center - Vec3::Y * RADIUS_M;
    let mut manifold = ContactManifold::new(ground, sphere, Vec3::Y);
    assert!(manifold.push(ContactPoint::new(
        point + Vec3::Y * penetration,
        point,
        penetration
    )));
    manifold
}

#[test]
fn contact_keys_survive_sphere_descriptor_reordering() {
    let mut world = empty_world();
    let ground = spawn_ground(&mut world);
    let spheres = spawn_spheres(&mut world, &[0.1, 0.3, 0.5]);
    let snapshot = ground_snapshot();

    let mut forward = sphere_batch(&spheres, ground);
    let mut reversed = SdfSphereContactBatch::new(
        spheres
            .iter()
            .rev()
            .map(|&body| SdfSphereBody {
                body,
                radius_mm: RADIUS_MM,
            })
            .collect(),
        ground,
        [0, 0, 0],
        0,
        SdfSphereBatchLimits::new(8, 8, 8, 8 * size_of::<ContactManifold>()),
    )
    .expect("reversed batch");
    let mut cache_forward = cache_with(8, 8, 2, 1.0);
    let mut cache_reversed = cache_with(8, 8, 2, 1.0);

    cache_forward.begin_tick().expect("begin");
    cache_forward
        .generate(&mut forward, &snapshot, &world)
        .expect("generate");
    cache_reversed.begin_tick().expect("begin");
    cache_reversed
        .generate(&mut reversed, &snapshot, &world)
        .expect("generate reversed");

    let keys_forward: Vec<_> = cache_forward
        .contacts()
        .iter()
        .map(|contact| contact.key())
        .collect();
    let keys_reversed: Vec<_> = cache_reversed
        .contacts()
        .iter()
        .map(|contact| contact.key())
        .collect();
    assert_eq!(keys_forward, keys_reversed);
    assert_eq!(
        keys_forward.len(),
        1,
        "only the lowest sphere touches the ground"
    );
    assert_eq!(
        keys_forward[0].sphere, 0,
        "ordinal comes from canonical order"
    );

    cache_forward.solve(&mut world, DT).expect("solve forward");
    let mut world_reversed = empty_world();
    let ground_reversed = spawn_ground(&mut world_reversed);
    let reversed_spheres = spawn_spheres(&mut world_reversed, &[0.1, 0.3, 0.5]);
    assert_eq!(ground_reversed, ground);
    assert_eq!(reversed_spheres, spheres);
    cache_reversed
        .solve(&mut world_reversed, DT)
        .expect("solve reversed");
    let impulse_forward: Vec<_> = cache_forward
        .contacts()
        .iter()
        .map(|contact| {
            (
                contact.normal_impulse().to_bits(),
                contact.tangent_impulse().map(f32::to_bits),
            )
        })
        .collect();
    let impulse_reversed: Vec<_> = cache_reversed
        .contacts()
        .iter()
        .map(|contact| {
            (
                contact.normal_impulse().to_bits(),
                contact.tangent_impulse().map(f32::to_bits),
            )
        })
        .collect();
    assert_eq!(impulse_forward, impulse_reversed);
}

#[test]
fn warm_starting_converges_the_stack_faster() {
    let frames = 180;
    let (warm_penetration, warm_speed, _) = run_stack(1.0, frames);
    let (cold_penetration, cold_speed, _) = run_stack(0.0, frames);
    // Warm starting holds the stack within a few millimetres of the slop,
    // while the cold solve is still sinking and sliding after the same number
    // of ticks.
    assert!(
        warm_penetration < 0.005,
        "warm textured stack should rest near the slop, got {warm_penetration} m"
    );
    assert!(
        cold_penetration > 0.05,
        "cold stack should still be sinking, got {cold_penetration} m"
    );
    assert!(
        warm_penetration * 20.0 < cold_penetration,
        "warm {warm_penetration} m should stay far below cold {cold_penetration} m"
    );
    assert!(
        warm_speed < 0.01,
        "warm residual speed {warm_speed} m/s should be settled"
    );
    assert!(
        cold_speed > 0.1,
        "cold residual speed {cold_speed} m/s should still be moving"
    );
}

#[test]
fn static_friction_holds_and_dynamic_friction_slides() {
    let case = |tangential_speed: f32| -> f32 {
        let mut world = empty_world();
        let ground = spawn_ground(&mut world);
        let sphere = spawn_spheres(&mut world, &[RADIUS_M])[0];
        assert!(world
            .bodies
            .set_linear_velocity(sphere, Vec3::new(tangential_speed, -9.81 * DT, 0.0)));
        let mut cache = cache_with(4, 4, 2, 0.0);
        let material = SdfContactMaterial::new(1.0, 0.5, 0.0);
        cache
            .set_material(ground, material)
            .expect("ground material");
        cache
            .set_material(sphere, material)
            .expect("sphere material");
        cache.begin_tick().expect("begin");
        let manifold = plane_manifold(ground, sphere, Vec3::new(0.0, RADIUS_M, 0.0), 0.0);
        cache.ingest_manifold(&manifold, 0, &world).expect("ingest");
        let report = cache.solve(&mut world, DT).expect("solve");
        assert!(report.total_normal_impulse > 0.0);
        let velocity = world.bodies.linear_velocity(sphere).expect("velocity");
        velocity.x
    };

    let held = case(0.01);
    assert!(held.abs() < 1.0e-6, "static friction must stop {held} m/s");

    let sliding = case(10.0);
    assert!(
        sliding > 9.9 && sliding < 10.0,
        "dynamic friction should slow 10 m/s to {sliding}"
    );
    let slowed = 10.0 - sliding;
    assert!(
        slowed > 0.05 && slowed < 0.15,
        "dynamic friction must remove mu * normal impulse, removed {slowed}"
    );
}

#[test]
fn penetration_recovery_is_bounded() {
    let mut world = empty_world();
    let ground = spawn_ground(&mut world);
    let sphere = spawn_spheres(&mut world, &[0.0])[0];
    let mut cache = cache_with(4, 4, 2, 1.0);
    cache.begin_tick().expect("begin");
    let manifold = plane_manifold(ground, sphere, Vec3::new(0.0, 0.0, 0.0), 0.5);
    cache.ingest_manifold(&manifold, 0, &world).expect("ingest");
    let report = cache.solve(&mut world, DT).expect("solve");
    assert!(report.max_penetration_m >= 0.5);
    assert!(
        report.max_correction_speed_m_s <= 4.0 + 1.0e-6,
        "correction speed {} exceeds the clamp",
        report.max_correction_speed_m_s
    );
    // Position correction moves the dynamic body by at most the clamped
    // per-tick distance and leaves its velocity alone.
    let moved = world.bodies.position(sphere).expect("position").y;
    let expected = 4.0 * DT;
    assert!(
        (moved - expected).abs() < 1.0e-5,
        "deep overlap should move {expected} m, moved {moved}"
    );
    let speed = world.bodies.linear_velocity(sphere).expect("velocity").y;
    assert!(
        speed.abs() < 1.0e-6,
        "position correction must not inject velocity, got {speed}"
    );
    assert!(
        (report.max_correction_speed_m_s - 4.0).abs() < 1.0e-5,
        "deep overlap should correct at the clamp speed, got {}",
        report.max_correction_speed_m_s
    );
}

#[test]
fn ttl_evicts_contacts_that_stay_missing() {
    let mut world = empty_world();
    let ground = spawn_ground(&mut world);
    let sphere = spawn_spheres(&mut world, &[RADIUS_M])[0];
    let mut cache = cache_with(4, 4, 1, 0.0);
    let center = Vec3::new(0.0, RADIUS_M, 0.0);
    let two_points = plane_manifold(ground, sphere, center, 0.01);
    let mut two_points = two_points;
    assert!(two_points.push(ContactPoint::new(
        center + Vec3::Y * 0.01 + Vec3::X * 0.01,
        center + Vec3::X * 0.01,
        0.01,
    )));
    let one_point = plane_manifold(ground, sphere, center, 0.01);

    cache.begin_tick().expect("begin");
    cache
        .ingest_manifold(&two_points, 0, &world)
        .expect("ingest two");
    let report = cache.end_tick().expect("end");
    assert_eq!((report.matched, report.expired, report.resident), (2, 0, 2));

    cache.begin_tick().expect("begin");
    cache
        .ingest_manifold(&one_point, 0, &world)
        .expect("ingest one");
    let report = cache.end_tick().expect("end");
    assert_eq!((report.matched, report.expired, report.resident), (1, 0, 2));
    assert_eq!(cache.contacts()[1].unmatched_ticks(), 1);

    cache.begin_tick().expect("begin");
    let report = cache.end_tick().expect("end");
    assert_eq!((report.matched, report.expired, report.resident), (0, 1, 1));

    cache.begin_tick().expect("begin");
    let report = cache.end_tick().expect("end");
    assert_eq!((report.matched, report.expired, report.resident), (0, 1, 0));
    assert!(cache.contacts().is_empty());
}

#[test]
fn capacity_and_lifecycle_fail_closed() {
    let mut world = empty_world();
    let ground = spawn_ground(&mut world);
    let spheres = spawn_spheres(&mut world, &[RADIUS_M, 0.5]);
    let snapshot = ground_snapshot();
    let mut batch = sphere_batch(&spheres, ground);
    let mut cache = cache_with(1, 1, 2, 1.0);

    assert_eq!(cache.begin_tick(), Ok(()));
    assert_eq!(
        cache.begin_tick(),
        Err(SdfContactCacheError::TickAlreadyOpen)
    );
    assert_eq!(
        cache.generate(&mut batch, &snapshot, &world),
        Err(SdfContactCacheError::GenerateBudgetExceeded {
            required: 2,
            limit: 1,
        })
    );
    assert!(
        cache.contacts().is_empty(),
        "a rejected generate must not insert"
    );

    let manifold = plane_manifold(ground, spheres[0], Vec3::new(0.0, RADIUS_M, 0.0), 0.0);
    cache
        .ingest_manifold(&manifold, 0, &world)
        .expect("first contact");
    let other = plane_manifold(ground, spheres[1], Vec3::new(0.0, 0.5, 0.0), 0.0);
    assert_eq!(
        cache.ingest_manifold(&other, 1, &world),
        Err(SdfContactCacheError::ContactCapacityExceeded {
            required: 2,
            limit: 1,
        })
    );
    assert_eq!(cache.contacts().len(), 1, "capacity error must not insert");
    assert!(cache.solve(&mut world, DT).is_ok());
    assert_eq!(
        cache.solve(&mut world, DT),
        Err(SdfContactCacheError::SolveAlreadyPerformed)
    );
    assert!(cache.end_tick().is_ok());
    assert_eq!(cache.end_tick(), Err(SdfContactCacheError::TickNotOpen));
    assert_eq!(
        cache.generate(&mut batch, &snapshot, &world),
        Err(SdfContactCacheError::TickNotOpen)
    );
    assert!(cache.solve(&mut world, DT).is_err());
}

#[test]
fn identical_input_replays_bit_for_bit() {
    let (_, _, first) = run_stack(1.0, 120);
    let (_, _, second) = run_stack(1.0, 120);
    assert_eq!(first, second);
    assert!(!first.is_empty());
}

#[test]
fn materials_merge_with_geometric_friction_and_max_restitution() {
    let a = SdfContactMaterial::new(4.0, 1.0, 0.0);
    let b = SdfContactMaterial::new(1.0, 1.0, 0.75);
    let merged = a.combine(b);
    assert!((merged.static_friction - 2.0).abs() < 1.0e-6);
    assert!((merged.dynamic_friction - 1.0).abs() < 1.0e-6);
    assert!((merged.restitution - 0.75).abs() < 1.0e-6);

    let clamped = SdfContactMaterial::new(-1.0, 5.0, 2.0);
    assert_eq!(clamped.static_friction, 0.0);
    assert_eq!(clamped.dynamic_friction, 0.0);
    assert_eq!(clamped.restitution, 1.0);

    let from_core = SdfContactMaterial::from_physics(PhysicsMaterial::new(0.3, 0.6));
    assert_eq!(from_core.static_friction, 0.3);
    assert_eq!(from_core.dynamic_friction, 0.3);
    assert_eq!(from_core.restitution, 0.6);

    assert_eq!(
        SdfContactMaterial::new(f32::NAN, 1.0, f32::NAN),
        SdfContactMaterial::FRICTIONLESS
    );
}

#[test]
fn restitution_reflects_the_impact_velocity() {
    let mut world = empty_world();
    let ground = spawn_ground(&mut world);
    let sphere = spawn_spheres(&mut world, &[RADIUS_M])[0];
    assert!(world
        .bodies
        .set_linear_velocity(sphere, Vec3::new(0.0, -2.0, 0.0)));
    let mut cache = cache_with(4, 4, 2, 1.0);
    let material = SdfContactMaterial::new(0.5, 0.4, 1.0);
    cache
        .set_material(ground, material)
        .expect("ground material");
    cache
        .set_material(sphere, material)
        .expect("sphere material");
    cache.begin_tick().expect("begin");
    let manifold = plane_manifold(ground, sphere, Vec3::new(0.0, RADIUS_M, 0.0), 0.0);
    cache.ingest_manifold(&manifold, 0, &world).expect("ingest");
    let report = cache.solve(&mut world, DT).expect("solve");
    let velocity = world.bodies.linear_velocity(sphere).expect("velocity").y;
    assert!(
        (velocity - 2.0).abs() < 1.0e-5,
        "unit restitution should reflect -2 m/s to +2 m/s, got {velocity}"
    );
    assert_eq!(report.solved, 1);
}

#[test]
fn swapped_manifolds_normalize_to_the_same_contact() {
    let mut world = empty_world();
    let ground = spawn_ground(&mut world);
    let sphere = spawn_spheres(&mut world, &[RADIUS_M])[0];
    let mut cache = cache_with(4, 4, 2, 1.0);
    cache.begin_tick().expect("begin");
    let forward = plane_manifold(ground, sphere, Vec3::new(0.0, RADIUS_M, 0.0), 0.01);
    cache
        .ingest_manifold(&forward, 0, &world)
        .expect("ingest forward");
    let point = forward.points()[0];
    let mut swapped = ContactManifold::new(sphere, ground, -Vec3::Y);
    assert!(swapped.push(ContactPoint::new(
        point.point_b,
        point.point_a,
        point.penetration
    )));
    cache
        .ingest_manifold(&swapped, 0, &world)
        .expect("ingest swapped");
    assert_eq!(cache.contacts().len(), 1, "both orientations share one key");
    let contact = &cache.contacts()[0];
    assert_eq!(contact.key().body_a, ground);
    assert_eq!(contact.key().body_b, sphere);
    assert!((contact.normal().y - 1.0).abs() < 1.0e-6);
    assert!((contact.point_a().y - 0.01).abs() < 1.0e-6);
    assert!(contact.is_active());
}
