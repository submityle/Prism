//! Executable evidence for terrain-triangle rigid-body contacts.
//!
//! Every test builds a real `PhysicsWorld`, a real `SdfContactCache`, and a real
//! triangle soup, then drives the tick loop by hand so each assertion can read
//! both the published records and the per-tick report. Nothing here reaches into
//! the bridge's internals: the suites only use the crate's public surface, which
//! is the same surface a caller integrating terrain collision would use.

use glam::{Quat, Vec3};
use prism_physics_core::{
    BodyDesc, BodyHandle, ContactManifold, ContactPoint, MassProperties, PhysicsWorld, WorldConfig,
};
use prism_world_physics_bridge::{
    SdfContactCache, SdfContactCacheLimits, SdfContactMaterial, SdfContactSolverConfig,
    SdfPairShape, SdfPersistentContact, SdfTerrainBatchLimits, SdfTerrainBody,
    SdfTerrainCacheError, SdfTerrainContact, SdfTerrainContactBatch, SdfTerrainContactError,
    SdfTerrainTriangles, SDF_TERRAIN_ORDINAL_BASE, SDF_TERRAIN_WORK_PER_QUERY,
    SDF_TERRAIN_WORK_PER_TRIANGLE,
};

/// Fixed timestep used by every suite.
const DT: f32 = 1.0 / 60.0;
/// Sphere radius in metres.
const RADIUS_M: f32 = 0.1;
/// The same radius in millimetres, which is the bridge's shape unit.
const RADIUS_MM: u32 = 100;
/// Gravity magnitude.
const GRAVITY: f32 = 9.81;
/// Unit mass with no rotational response, so a box cannot tip.
const UNIT_MASS: MassProperties = MassProperties {
    inv_mass: 1.0,
    inv_inertia: Vec3::ZERO,
};

fn empty_world() -> PhysicsWorld {
    PhysicsWorld::new(WorldConfig::with_gravity(Vec3::new(0.0, -GRAVITY, 0.0)))
}

fn spawn_static(world: &mut PhysicsWorld) -> BodyHandle {
    world.spawn(BodyDesc::static_at(Vec3::ZERO))
}

fn spawn_sphere(world: &mut PhysicsWorld, centre: Vec3) -> BodyHandle {
    world.spawn(BodyDesc::dynamic_at(centre).with_mass_properties(UNIT_MASS))
}

fn spawn_box(world: &mut PhysicsWorld, centre: Vec3, orientation: Quat) -> BodyHandle {
    let body = world.spawn(BodyDesc::dynamic_at(centre).with_mass_properties(UNIT_MASS));
    let _ = world.bodies.set_orientation(body, orientation);
    body
}

fn sphere_shape() -> SdfPairShape {
    SdfPairShape::Sphere {
        radius_mm: RADIUS_MM,
    }
}

fn box_shape() -> SdfPairShape {
    SdfPairShape::Box {
        half_extents_mm: [250, 250, 250],
    }
}

fn capsule_shape() -> SdfPairShape {
    SdfPairShape::Capsule {
        half_segment_mm: 300,
        radius_mm: RADIUS_MM,
    }
}

fn cache_with(
    bodies: &[BodyHandle],
    per_tick: usize,
    material: SdfContactMaterial,
) -> Result<SdfContactCache, Box<dyn std::error::Error>> {
    let limits = SdfContactCacheLimits::new(256, per_tick, 4, 8);
    let solver = SdfContactSolverConfig {
        velocity_iterations: 8,
        position_rounds: 2,
        max_iterations: 16,
        ..SdfContactSolverConfig::default()
    };
    let mut cache = SdfContactCache::new(limits, solver, material)?;
    // A body carries its own `PhysicsMaterial`, which outranks the cache
    // default, so the suite pins the contact material explicitly. This is also
    // the path an integrator uses to give terrain one friction law and the
    // field another.
    for body in bodies {
        cache.set_material(*body, material)?;
    }
    Ok(cache)
}

fn friction_cache(bodies: &[BodyHandle]) -> Result<SdfContactCache, Box<dyn std::error::Error>> {
    cache_with(bodies, 256, SdfContactMaterial::new(0.9, 0.7, 0.0))
}

fn frictionless_cache(
    bodies: &[BodyHandle],
) -> Result<SdfContactCache, Box<dyn std::error::Error>> {
    cache_with(bodies, 256, SdfContactMaterial::FRICTIONLESS)
}

/// Generous limits: the vertex budget is three per query, as the batch charges it.
fn wide_limits() -> SdfTerrainBatchLimits {
    SdfTerrainBatchLimits::new(16, 64, 4, 1024, 4096, 3 * 4096, 1_000_000)
}

/// A flat, two-triangle ground plane on `y = 0` whose diagonal runs through the
/// origin along `x == z`.
fn flat_ground(size: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let positions = vec![
        [-size, 0.0, -size],
        [size, 0.0, -size],
        [size, 0.0, size],
        [-size, 0.0, size],
    ];
    let indices = vec![[0, 2, 1], [0, 3, 2]];
    (positions, indices)
}

/// The same plane rotated about `z`, so it rises towards `+x` and its normal is
/// `(-sin, cos, 0)`.
fn slope_normal(angle: f32) -> Vec3 {
    Quat::from_rotation_z(angle) * Vec3::Y
}

fn incline(angle: f32, size: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let (positions, indices) = flat_ground(size);
    let rotation = Quat::from_rotation_z(angle);
    let positions = positions
        .iter()
        .map(|position| (rotation * Vec3::from_array(*position)).to_array())
        .collect();
    (positions, indices)
}

fn terrain_batch(
    terrain: BodyHandle,
    positions: &[[f32; 3]],
    indices: &[[u32; 3]],
    materials: &[Option<SdfContactMaterial>],
    bodies: Vec<SdfTerrainBody>,
    limits: SdfTerrainBatchLimits,
) -> Result<SdfTerrainContactBatch, SdfTerrainContactError> {
    SdfTerrainContactBatch::new(
        terrain,
        SdfTerrainTriangles::new(positions, &[], indices)?,
        materials,
        bodies,
        limits,
    )
}

fn apply_gravity(world: &mut PhysicsWorld, body: BodyHandle) {
    let velocity = world.bodies.linear_velocity(body).unwrap_or(Vec3::ZERO);
    let _ = world
        .bodies
        .set_linear_velocity(body, velocity - Vec3::Y * GRAVITY * DT);
}

fn integrate(world: &mut PhysicsWorld, body: BodyHandle) {
    let velocity = world.bodies.linear_velocity(body).unwrap_or(Vec3::ZERO);
    let position = world.bodies.position(body).unwrap_or(Vec3::ZERO);
    let _ = world.bodies.set_position(body, position + velocity * DT);
}

fn position(world: &PhysicsWorld, body: BodyHandle) -> Vec3 {
    world.bodies.position(body).unwrap_or(Vec3::ZERO)
}

fn velocity(world: &PhysicsWorld, body: BodyHandle) -> Vec3 {
    world.bodies.linear_velocity(body).unwrap_or(Vec3::ZERO)
}

fn active_penetration(cache: &SdfContactCache) -> f32 {
    cache
        .contacts()
        .iter()
        .filter(|record| record.is_active())
        .map(|record| record.penetration())
        .fold(0.0_f32, f32::max)
}

fn active_impulse(cache: &SdfContactCache) -> f32 {
    cache
        .contacts()
        .iter()
        .filter(|record| record.is_active())
        .map(|record| record.normal_impulse())
        .sum()
}

fn single_active(
    cache: &SdfContactCache,
) -> Result<SdfPersistentContact, Box<dyn std::error::Error>> {
    let mut found: Option<SdfPersistentContact> = None;
    let mut count = 0;
    for record in cache.contacts() {
        if record.is_active() {
            count += 1;
            found = Some(*record);
        }
    }
    match found {
        Some(record) if count == 1 => Ok(record),
        _ => Err(format!("expected exactly one active contact, found {count}").into()),
    }
}

fn contact_bits(contact: &SdfTerrainContact) -> Vec<u32> {
    let manifold = contact.manifold();
    let mut bits = vec![contact.ordinal(), manifold.len() as u32];
    bits.extend([
        manifold.normal.x.to_bits(),
        manifold.normal.y.to_bits(),
        manifold.normal.z.to_bits(),
    ]);
    for point in manifold.points() {
        bits.extend([
            point.point_a.x.to_bits(),
            point.point_a.y.to_bits(),
            point.point_a.z.to_bits(),
            point.point_b.x.to_bits(),
            point.point_b.y.to_bits(),
            point.point_b.z.to_bits(),
            point.penetration.to_bits(),
        ]);
    }
    bits
}

/* ------------------------------------------------------------------------- */
/* A sphere dropped on flat terrain settles without jitter.                   */
/* ------------------------------------------------------------------------- */

#[test]
fn sphere_rests_on_flat_terrain_without_jitter() -> Result<(), Box<dyn std::error::Error>> {
    let (positions, indices) = flat_ground(2.0);
    let mut world = empty_world();
    let terrain = spawn_static(&mut world);
    let sphere = spawn_sphere(&mut world, Vec3::new(0.4, RADIUS_M + 0.02, 0.3));
    let mut cache = friction_cache(&[terrain, sphere])?;
    let mut batch = terrain_batch(
        terrain,
        &positions,
        &indices,
        &[],
        vec![SdfTerrainBody::new(sphere, sphere_shape())],
        wide_limits(),
    )?;

    let mut deepest = 0.0_f32;
    let mut settled: Vec<f32> = Vec::new();
    let mut touching = 0_usize;
    for tick in 0..240 {
        cache.begin_tick()?;
        apply_gravity(&mut world, sphere);
        let report = cache.generate_terrain(&mut batch, &world)?;
        if report.contacts >= 1 {
            touching += 1;
        } else {
            // The ball is launched 20 mm up, so the first ticks are free fall.
            assert!(
                tick < 10,
                "tick {tick} lost the terrain contact (report {report:?})"
            );
        }
        cache.solve(&mut world, DT)?;
        integrate(&mut world, sphere);
        cache.end_tick()?;
        deepest = deepest.max(active_penetration(&cache));
        if tick >= 180 {
            settled.push(position(&world, sphere).y);
        }
    }

    assert!(touching > 200, "the ball only touched for {touching} ticks");
    let lowest = settled.iter().copied().fold(f32::INFINITY, f32::min);
    let highest = settled.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    assert!(
        deepest.is_finite() && deepest < 5.0e-3,
        "penetration {deepest}"
    );
    assert!(
        highest - lowest < 5.0e-4,
        "jitter {} over the settled window",
        highest - lowest
    );
    assert!(velocity(&world, sphere).y.abs() < 1.0e-3);
    let resting = position(&world, sphere);
    assert!(
        (resting.y - (RADIUS_M - 1.0e-3)).abs() < 5.0e-3,
        "resting height {} vs analytic {}",
        resting.y,
        RADIUS_M - 1.0e-3
    );
    assert!(
        (resting.x - 0.4).abs() < 1.0e-3 && (resting.z - 0.3).abs() < 1.0e-3,
        "frictionless-in-plane drift {resting:?}"
    );

    // Control: the same drop with no terrain channel at all falls through.
    let mut control = empty_world();
    let faller = spawn_sphere(&mut control, Vec3::new(0.4, RADIUS_M + 0.02, 0.3));
    let mut control_cache = friction_cache(&[faller])?;
    for _ in 0..60 {
        control_cache.begin_tick()?;
        apply_gravity(&mut control, faller);
        control_cache.solve(&mut control, DT)?;
        integrate(&mut control, faller);
        control_cache.end_tick()?;
    }
    assert!(
        position(&control, faller).y < -0.4,
        "the control body must keep falling, got {}",
        position(&control, faller).y
    );
    Ok(())
}

/* ------------------------------------------------------------------------- */
/* A sphere straddling a shared triangle edge is charged once.                */
/* ------------------------------------------------------------------------- */

#[test]
fn sphere_over_shared_edge_counts_one_contact() -> Result<(), Box<dyn std::error::Error>> {
    let (positions, indices) = flat_ground(2.0);
    let mut world = empty_world();
    let terrain = spawn_static(&mut world);
    // Centred on the shared diagonal, 2 mm deep in both triangles.
    let sphere = spawn_sphere(&mut world, Vec3::new(0.0, RADIUS_M - 0.002, 0.0));
    let _ = world
        .bodies
        .set_linear_velocity(sphere, Vec3::new(0.0, -1.0, 0.0));
    let mut cache = friction_cache(&[terrain, sphere])?;
    let mut batch = terrain_batch(
        terrain,
        &positions,
        &indices,
        &[],
        vec![SdfTerrainBody::new(sphere, sphere_shape())],
        wide_limits(),
    )?;

    cache.begin_tick()?;
    let report = cache.generate_terrain(&mut batch, &world)?;
    assert_eq!(report.triangles, 2);
    assert_eq!(report.queries, 2, "both triangles own the shared edge");
    assert_eq!(report.deduped, 1, "the duplicate must be folded away");
    assert_eq!(report.manifolds, 1);
    assert_eq!(report.contacts, 1, "{report:?}");

    let solve = cache.solve(&mut world, DT)?;
    assert!(solve.contacts >= 1, "solve saw no contact: {solve:?}");
    assert_eq!(cache.contacts().len(), 1, "one record, not two");

    // Analytic single-contact result: a unit mass arriving at -1 m/s along the
    // normal leaves at 0 m/s and is charged exactly 1 N.s. A double counted
    // pair would leave at +1 m/s and book 2 N.s.
    let after = velocity(&world, sphere);
    assert!(
        after.y.abs() < 2.0e-2,
        "single contact must stop 1 m/s, got {}",
        after.y
    );
    let impulse = active_impulse(&cache);
    assert!(
        (impulse - 1.0).abs() < 2.0e-2,
        "impulse {impulse} is not the analytic 1.0 N.s"
    );
    let key = single_active(&cache)?.key();
    assert_eq!(key.sphere, SDF_TERRAIN_ORDINAL_BASE, "first triangle wins");
    assert_eq!(key.feature, 0);
    cache.end_tick()?;
    Ok(())
}

/* ------------------------------------------------------------------------- */
/* A box on a slope: friction holds it, its absence lets it slide.           */
/* ------------------------------------------------------------------------- */

struct SlopeRun {
    displacement: f32,
    speed: f32,
    contacts: usize,
}

fn run_box_on_slope(
    angle: f32,
    ticks: usize,
    materials: &[Option<SdfContactMaterial>],
    default_material: SdfContactMaterial,
) -> Result<SlopeRun, Box<dyn std::error::Error>> {
    let (positions, indices) = incline(angle, 3.0);
    let mut world = empty_world();
    let terrain = spawn_static(&mut world);
    let normal = slope_normal(angle);
    // Sink the box 2 mm into the plane so a contact exists from tick zero.
    let centre = normal * (0.25 - 0.002);
    let body = spawn_box(&mut world, centre, Quat::from_rotation_z(angle));
    let mut cache = cache_with(&[terrain, body], 256, default_material)?;
    let mut batch = terrain_batch(
        terrain,
        &positions,
        &indices,
        materials,
        vec![SdfTerrainBody::new(body, box_shape())],
        wide_limits(),
    )?;

    let mut contacts = 0;
    for _ in 0..ticks {
        cache.begin_tick()?;
        apply_gravity(&mut world, body);
        contacts = cache.generate_terrain(&mut batch, &world)?.contacts;
        cache.solve(&mut world, DT)?;
        integrate(&mut world, body);
        cache.end_tick()?;
    }
    let displaced = position(&world, body) - centre;
    Ok(SlopeRun {
        displacement: displaced.length(),
        speed: velocity(&world, body).length(),
        contacts,
    })
}

#[test]
fn box_sticks_to_slope_with_friction() -> Result<(), Box<dyn std::error::Error>> {
    let angle = 20.0_f32.to_radians();
    let friction = SdfContactMaterial::new(0.9, 0.8, 0.0);
    let run = run_box_on_slope(angle, 120, &[], friction)?;
    assert!(run.contacts >= 1, "the box never touched the slope");
    assert!(
        run.displacement < 2.0e-2,
        "mu = 0.9 must hold tan(20 deg) = 0.36, slid {}",
        run.displacement
    );
    assert!(run.speed < 2.0e-2, "residual speed {}", run.speed);
    Ok(())
}

#[test]
fn box_slides_on_slope_without_friction() -> Result<(), Box<dyn std::error::Error>> {
    let angle = 20.0_f32.to_radians();
    // Per-triangle material stream: every triangle frictionless.
    let materials = vec![Some(SdfContactMaterial::FRICTIONLESS); 2];
    let run = run_box_on_slope(
        angle,
        30,
        &materials,
        SdfContactMaterial::new(0.9, 0.8, 0.0),
    )?;
    assert!(run.contacts >= 1);
    // Analytic slide over 0.5 s: 0.5 * g * sin(20 deg) * t^2 = 0.42 m.
    assert!(
        run.displacement > 5.0e-2,
        "a frictionless box must slide, moved {}",
        run.displacement
    );
    assert!(
        run.displacement < 0.6,
        "slide {} overshoots the analytic 0.42 m",
        run.displacement
    );
    Ok(())
}

#[test]
fn box_angle_threshold_follows_friction_cone() -> Result<(), Box<dyn std::error::Error>> {
    let friction = SdfContactMaterial::new(0.5, 0.45, 0.0);
    // tan(20 deg) = 0.36 < mu = 0.5 -> static.
    let shallow = run_box_on_slope(20.0_f32.to_radians(), 90, &[], friction)?;
    assert!(
        shallow.displacement < 2.0e-2,
        "20 deg / mu 0.5 must hold, slid {}",
        shallow.displacement
    );
    // tan(35 deg) = 0.70 > mu = 0.5 -> sliding.
    let steep = run_box_on_slope(35.0_f32.to_radians(), 90, &[], friction)?;
    assert!(
        steep.displacement > 5.0e-2,
        "35 deg / mu 0.5 must slide, moved {}",
        steep.displacement
    );
    assert!(
        steep.displacement > shallow.displacement * 5.0,
        "the incline must matter: {} vs {}",
        steep.displacement,
        shallow.displacement
    );
    Ok(())
}

/* ------------------------------------------------------------------------- */
/* A capsule touches terrain with its end cap and with its side wall.        */
/* ------------------------------------------------------------------------- */

fn capsule_penetration(
    centre: Vec3,
    orientation: Quat,
) -> Result<Option<f32>, Box<dyn std::error::Error>> {
    let (positions, indices) = flat_ground(2.0);
    let mut world = empty_world();
    let terrain = spawn_static(&mut world);
    let body = spawn_box(&mut world, centre, orientation);
    let mut cache = friction_cache(&[terrain, body])?;
    let mut batch = terrain_batch(
        terrain,
        &positions,
        &indices,
        &[],
        vec![SdfTerrainBody::new(body, capsule_shape())],
        wide_limits(),
    )?;
    cache.begin_tick()?;
    let report = cache.generate_terrain(&mut batch, &world)?;
    assert!(report.manifolds <= 1, "one capsule, one standing manifold");
    if report.manifolds == 0 {
        cache.end_tick()?;
        return Ok(None);
    }
    assert_eq!(report.contacts, 1, "{report:?}");
    let record = single_active(&cache)?;
    assert!(
        record.normal().y > 0.99,
        "a flat floor pushes straight up, got {:?}",
        record.normal()
    );
    // Convention: point_a - point_b == penetration * normal.
    let gap = record.point_a() - record.point_b();
    assert!(
        (gap - record.normal() * record.penetration()).length() < 1.0e-5,
        "witness points violate the manifold convention"
    );
    let penetration = record.penetration();
    cache.end_tick()?;
    Ok(Some(penetration))
}

#[test]
fn capsule_end_cap_rests_on_terrain() -> Result<(), Box<dyn std::error::Error>> {
    // Axis vertical: the local +x axis maps to world +y, and the cap bottom is
    // `half_segment + radius` below the centre, so this centre is 2 mm deep.
    let half_segment = 0.3;
    let centre = Vec3::new(0.7, half_segment + RADIUS_M - 0.002, 0.3);
    let cap = capsule_penetration(centre, Quat::from_rotation_z(std::f32::consts::FRAC_PI_2))?
        .ok_or("the cap did not reach the floor")?;
    assert!(
        (cap - 0.002).abs() < 1.0e-3,
        "cap depth {cap} vs analytic 0.002"
    );
    // The same centre with a horizontal axis bottoms out at `centre.y - radius`
    // = 0.298 m, far above the floor, so the cap alone reaches it.
    assert!(
        capsule_penetration(centre, Quat::IDENTITY)?.is_none(),
        "a horizontal capsule at the cap centre must stay clear of the floor"
    );
    Ok(())
}

#[test]
fn capsule_side_wall_rests_on_terrain() -> Result<(), Box<dyn std::error::Error>> {
    let centre = Vec3::new(0.7, RADIUS_M - 0.002, 0.3);
    let horizontal = capsule_penetration(centre, Quat::IDENTITY)?
        .ok_or("the side wall did not reach the floor")?;
    assert!(
        (horizontal - 0.002).abs() < 1.0e-3,
        "the side wall must rest 2 mm deep, got {horizontal}"
    );
    // The same centre with a vertical axis puts the segment through the plane,
    // so the deepest point is a full radius deep instead of 2 mm.
    let vertical = capsule_penetration(centre, Quat::from_rotation_z(std::f32::consts::FRAC_PI_2))?
        .ok_or("the upright capsule did not reach the floor")?;
    assert!(
        (vertical - RADIUS_M).abs() < 1.0e-3,
        "an upright capsule whose axis pierces the floor is radius deep, got {vertical}"
    );
    Ok(())
}

/* ------------------------------------------------------------------------- */
/* Terrain and SDF-field contacts on one body add up, and never overlap.     */
/* ------------------------------------------------------------------------- */

struct Impulses {
    field: Option<f32>,
    terrain: Option<f32>,
    terrain_records: usize,
    field_records: usize,
    diagnostics: (f32, u32, u32, usize, usize, Vec3),
}

fn wall_manifold(wall: BodyHandle, sphere: BodyHandle, centre: Vec3) -> ContactManifold {
    let mut manifold = ContactManifold::new(wall, sphere, Vec3::X);
    let on_body = Vec3::new(centre.x - RADIUS_M, centre.y, centre.z);
    let penetration = 0.002;
    let _ = manifold.push(ContactPoint::new(
        on_body + Vec3::X * penetration,
        on_body,
        penetration,
    ));
    manifold
}

fn run_wall_and_ground(
    terrain_channel: bool,
    field_channel: bool,
) -> Result<Impulses, Box<dyn std::error::Error>> {
    let (positions, indices) = flat_ground(2.0);
    let mut world = empty_world();
    let ground = spawn_static(&mut world);
    let wall = spawn_static(&mut world);
    // Ball touching both the floor (y) and the wall (x) with 2 mm of overlap.
    let centre = Vec3::new(RADIUS_M - 0.002, RADIUS_M - 0.002, 0.0);
    let sphere = spawn_sphere(&mut world, centre);
    let _ = world
        .bodies
        .set_linear_velocity(sphere, Vec3::new(-1.0, -1.0, 0.0));
    let mut cache = frictionless_cache(&[ground, wall, sphere])?;
    let mut batch = terrain_batch(
        ground,
        &positions,
        &indices,
        &[],
        vec![SdfTerrainBody::new(sphere, sphere_shape())],
        wide_limits(),
    )?;

    cache.begin_tick()?;
    if terrain_channel {
        let report = cache.generate_terrain(&mut batch, &world)?;
        assert!(report.contacts >= 1, "{report:?}");
    }
    if field_channel {
        cache.ingest_manifold(&wall_manifold(wall, sphere, centre), 0, &world)?;
    }
    let solve = cache.solve(&mut world, DT)?;

    let mut impulses = Impulses {
        field: None,
        terrain: None,
        terrain_records: 0,
        field_records: 0,
        diagnostics: (
            solve.total_normal_impulse,
            solve.iterations_run,
            solve.position_rounds_run,
            solve.solved,
            solve.contacts,
            velocity(&world, sphere),
        ),
    };
    for record in cache.contacts() {
        if !record.is_active() {
            continue;
        }
        let key = record.key();
        if key.sphere == 0 {
            impulses.field_records += 1;
            impulses.field = Some(record.normal_impulse());
        } else if key.sphere >= SDF_TERRAIN_ORDINAL_BASE {
            impulses.terrain_records += 1;
            impulses.terrain = Some(record.normal_impulse());
        }
    }
    cache.end_tick()?;
    Ok(impulses)
}

#[test]
fn terrain_and_field_impulses_add_without_double_counting() -> Result<(), Box<dyn std::error::Error>>
{
    let field_only = run_wall_and_ground(false, true)?;
    let terrain_only = run_wall_and_ground(true, false)?;
    let combined = run_wall_and_ground(true, true)?;

    let field_reference = field_only
        .field
        .ok_or("field-only run produced no contact")?;
    let terrain_reference = terrain_only
        .terrain
        .ok_or("terrain-only run produced no contact")?;
    let field_combined = combined
        .field
        .ok_or("combined run lost the field contact")?;
    let terrain_combined = combined
        .terrain
        .ok_or("combined run lost the terrain contact")?;

    assert_eq!(field_only.field_records, 1);
    assert_eq!(terrain_only.terrain_records, 1);
    assert_eq!(combined.field_records, 1, "field contact must stay unique");
    assert_eq!(
        combined.terrain_records, 1,
        "terrain contact must stay unique"
    );

    // Each channel must book exactly the impulse it books on its own.
    assert!(
        (field_combined - field_reference).abs() < 1.0e-6,
        "field impulse changed from {field_reference} to {field_combined}; \
         only={:?} terrain_only={:?} combined={:?}",
        field_only.diagnostics,
        terrain_only.diagnostics,
        combined.diagnostics
    );
    assert!(
        (terrain_combined - terrain_reference).abs() < 1.0e-6,
        "terrain impulse changed from {terrain_reference} to {terrain_combined}"
    );
    // Analytic: a unit mass arriving at 1 m/s along each orthogonal normal is
    // charged 1 N.s per contact, so the total is the sum and neither channel is
    // counted twice.
    assert!(
        (field_combined - 1.0).abs() < 2.0e-2 && (terrain_combined - 1.0).abs() < 2.0e-2,
        "field {field_combined} / terrain {terrain_combined} vs analytic 1.0 each"
    );
    assert!(
        (field_combined + terrain_combined - 2.0).abs() < 3.0e-2,
        "total {} is not the sum of the two channels",
        field_combined + terrain_combined
    );
    Ok(())
}

/* ------------------------------------------------------------------------- */
/* The AABB pre-filter is conservative and bit-identical to the full sweep.  */
/* ------------------------------------------------------------------------- */

#[test]
fn prefilter_keeps_intersecting_bounds_and_matches_exhaustive(
) -> Result<(), Box<dyn std::error::Error>> {
    let (ground_positions, ground_indices) = {
        let (mut positions, indices) = flat_ground(2.0);
        for position in &mut positions {
            position[1] = -0.998;
        }
        (positions, indices)
    };
    let mut positions = ground_positions;
    let mut indices = ground_indices;
    // A distant triangle the bounds reject outright.
    positions.extend([
        [-6.0, -0.998, -6.0],
        [-4.0, -0.998, -6.0],
        [-4.0, -0.998, -4.0],
        // A corner triangle whose AABB overlaps the sphere's AABB while every
        // one of its points stays outside the sphere.
        [0.8, 0.8, -0.2],
        [0.8, 1.0, -0.2],
        [1.0, 0.8, -0.2],
    ]);
    indices.extend([[4, 6, 5], [7, 9, 8]]);

    let mut world = empty_world();
    let terrain = spawn_static(&mut world);
    let sphere = spawn_sphere(&mut world, Vec3::ZERO);
    let shape = SdfPairShape::Sphere { radius_mm: 1000 };
    let mut batch = terrain_batch(
        terrain,
        &positions,
        &indices,
        &[],
        vec![SdfTerrainBody::new(sphere, shape)],
        wide_limits(),
    )?;

    let mut culled = Vec::new();
    let culled_report = batch.generate(&world, &mut culled)?;
    let mut exhaustive = Vec::new();
    let exhaustive_report = batch.generate_exhaustive(&world, &mut exhaustive)?;

    assert_eq!(culled_report.triangles, 4);
    assert_eq!(exhaustive_report.triangles, 4);
    // The culled path still charges one work unit per AABB test.
    assert_eq!(culled_report.queries, 3, "the distant triangle is culled");
    assert_eq!(exhaustive_report.queries, 4);
    assert_eq!(
        culled_report.work,
        4 * SDF_TERRAIN_WORK_PER_TRIANGLE + 3 * SDF_TERRAIN_WORK_PER_QUERY
    );
    // The exhaustive sweep charges no AABB test, only the narrow phase.
    assert_eq!(
        exhaustive_report.work,
        4 * SDF_TERRAIN_WORK_PER_QUERY + 4 * SDF_TERRAIN_WORK_PER_TRIANGLE
            - 4 * SDF_TERRAIN_WORK_PER_TRIANGLE
    );
    assert_eq!(culled_report.triangles_tested, 3);

    // Conservative: nothing the full sweep finds may be dropped.
    let exhaustive_ordinals: Vec<u32> = exhaustive.iter().map(SdfTerrainContact::ordinal).collect();
    let culled_ordinals: Vec<u32> = culled.iter().map(SdfTerrainContact::ordinal).collect();
    assert!(!culled_ordinals.is_empty());
    for ordinal in &exhaustive_ordinals {
        assert!(
            culled_ordinals.contains(ordinal),
            "the pre-filter dropped triangle ordinal {ordinal}"
        );
    }
    // The bounds-only overlap must produce no contact, in both paths.
    let corner = SDF_TERRAIN_ORDINAL_BASE + 3;
    assert!(!culled_ordinals.contains(&corner));
    assert!(!exhaustive_ordinals.contains(&corner));

    // Bit-identical output: the filter may only skip work, never change it.
    assert_eq!(culled.len(), exhaustive.len());
    for (culled_contact, exhaustive_contact) in culled.iter().zip(exhaustive.iter()) {
        assert_eq!(
            contact_bits(culled_contact),
            contact_bits(exhaustive_contact),
            "filtered and exhaustive contacts differ"
        );
    }
    Ok(())
}

/* ------------------------------------------------------------------------- */
/* Every budget fails closed, one unit short, without touching the cache.    */
/* ------------------------------------------------------------------------- */

#[test]
fn each_budget_reduced_by_one_rejects_without_state_change(
) -> Result<(), Box<dyn std::error::Error>> {
    let (positions, indices) = flat_ground(2.0);
    let mut world = empty_world();
    let terrain = spawn_static(&mut world);
    let body = spawn_box(&mut world, Vec3::new(0.0, 0.248, 0.0), Quat::IDENTITY);
    let other = spawn_sphere(&mut world, Vec3::new(3.0, 0.5, 0.0));

    let build = |limits: SdfTerrainBatchLimits,
                 bodies: Vec<SdfTerrainBody>|
     -> Result<SdfTerrainContactBatch, SdfTerrainContactError> {
        terrain_batch(terrain, &positions, &indices, &[], bodies, limits)
    };
    let single = vec![SdfTerrainBody::new(body, box_shape())];
    let mut batch = build(wide_limits(), single.clone())?;
    let mut baseline_output = Vec::new();
    let baseline = batch.generate(&world, &mut baseline_output)?;
    assert!(
        baseline.contacts >= 2,
        "the box must rest on several points: {baseline:?}"
    );
    assert!(baseline.queries >= 1 && baseline.work >= 1);

    // Contact budget, one short of the realised count.
    let limits =
        SdfTerrainBatchLimits::new(16, 64, 4, baseline.contacts - 1, 4096, 3 * 4096, 1_000_000);
    let mut short = build(limits, single.clone())?;
    let mut output = Vec::new();
    let refused = short.generate(&world, &mut output);
    assert!(matches!(
        refused,
        Err(SdfTerrainContactError::ContactLimitExceeded { .. })
    ));
    assert!(output.is_empty(), "a refused batch must publish nothing");

    // Query budget, one short of the realised count.
    let limits =
        SdfTerrainBatchLimits::new(16, 64, 4, 1024, baseline.queries - 1, 3 * 4096, 1_000_000);
    let mut short = build(limits, single.clone())?;
    let mut output = Vec::new();
    assert!(matches!(
        short.generate(&world, &mut output),
        Err(SdfTerrainContactError::QueryLimitExceeded { .. })
    ));
    assert!(output.is_empty());

    // Vertex budget, one short of the realised count: three per query.
    let limits =
        SdfTerrainBatchLimits::new(16, 64, 4, 1024, 4096, baseline.vertices - 1, 1_000_000);
    let mut short = build(limits, single.clone())?;
    let mut output = Vec::new();
    assert!(matches!(
        short.generate(&world, &mut output),
        Err(SdfTerrainContactError::VertexLimitExceeded { .. })
    ));
    assert!(output.is_empty());
    assert_eq!(baseline.vertices, 3 * baseline.queries);

    // Work budget, one short of the realised count.
    let limits = SdfTerrainBatchLimits::new(16, 64, 4, 1024, 4096, 3 * 4096, baseline.work - 1);
    let mut short = build(limits, single.clone())?;
    let mut output = Vec::new();
    assert!(matches!(
        short.generate(&world, &mut output),
        Err(SdfTerrainContactError::WorkLimitExceeded { .. })
    ));
    assert!(output.is_empty());

    // Construction budgets.
    let mut two = single.clone();
    two.push(SdfTerrainBody::new(other, sphere_shape()));
    assert!(matches!(
        build(
            SdfTerrainBatchLimits::new(1, 64, 4, 1024, 4096, 3 * 4096, 1_000_000),
            two
        ),
        Err(SdfTerrainContactError::BodyLimitExceeded { .. })
    ));
    assert!(matches!(
        build(
            SdfTerrainBatchLimits::new(16, 1, 4, 1024, 4096, 3 * 4096, 1_000_000),
            single.clone()
        ),
        Err(SdfTerrainContactError::TriangleLimitExceeded { .. })
    ));

    // Cache-level per-tick budget: refused before anything is staged.
    let mut tight = cache_with(
        &[terrain, body],
        baseline.contacts - 1,
        SdfContactMaterial::new(0.9, 0.7, 0.0),
    )?;
    let mut batch_tight = build(wide_limits(), single.clone())?;
    tight.begin_tick()?;
    let refused = tight.generate_terrain(&mut batch_tight, &world);
    assert!(
        matches!(
            refused,
            Err(SdfTerrainCacheError::ContactBudgetExceeded { .. })
        ),
        "cache-level contact budget did not fail closed: {refused:?} (realised {})",
        baseline.contacts
    );
    assert!(
        tight.contacts().is_empty(),
        "a refused channel must not stage a record"
    );
    assert_eq!(tight.tick(), 0);
    // The same cache still accepts a batch that fits.
    let mut fitting = cache_with(
        &[terrain, body],
        256,
        SdfContactMaterial::new(0.9, 0.7, 0.0),
    )?;
    fitting.begin_tick()?;
    let report = fitting.generate_terrain(&mut batch_tight, &world)?;
    assert_eq!(report.contacts, baseline.contacts);
    assert_eq!(fitting.contacts().len(), baseline.contacts);
    fitting.end_tick()?;
    Ok(())
}

/* ------------------------------------------------------------------------- */
/* Two identical runs are bit-for-bit identical.                             */
/* ------------------------------------------------------------------------- */

fn run_fingerprint() -> Result<Vec<Vec<u32>>, Box<dyn std::error::Error>> {
    let angle = 20.0_f32.to_radians();
    let (positions, indices) = incline(angle, 3.0);
    let mut world = empty_world();
    let terrain = spawn_static(&mut world);
    let normal = slope_normal(angle);
    let centre = normal * (0.25 - 0.002);
    let body = spawn_box(&mut world, centre, Quat::from_rotation_z(angle));
    let mut cache = friction_cache(&[terrain, body])?;
    let mut batch = terrain_batch(
        terrain,
        &positions,
        &indices,
        &[],
        vec![SdfTerrainBody::new(body, box_shape())],
        wide_limits(),
    )?;

    let mut per_tick = Vec::new();
    for _ in 0..120 {
        cache.begin_tick()?;
        apply_gravity(&mut world, body);
        cache.generate_terrain(&mut batch, &world)?;
        cache.solve(&mut world, DT)?;
        integrate(&mut world, body);
        cache.end_tick()?;

        let mut tick = Vec::new();
        let linear = position(&world, body);
        tick.extend([linear.x.to_bits(), linear.y.to_bits(), linear.z.to_bits()]);
        let speed = velocity(&world, body);
        tick.extend([speed.x.to_bits(), speed.y.to_bits(), speed.z.to_bits()]);
        for record in cache.contacts() {
            let key = record.key();
            tick.extend([key.sphere, key.feature]);
            tick.extend([
                record.normal_impulse().to_bits(),
                record.penetration().to_bits(),
            ]);
            tick.extend(record.tangent_impulse().map(f32::to_bits));
        }
        per_tick.push(tick);
    }
    Ok(per_tick)
}

#[test]
fn two_runs_are_bitwise_identical() -> Result<(), Box<dyn std::error::Error>> {
    let first = run_fingerprint()?;
    let second = run_fingerprint()?;
    assert_eq!(first.len(), 120);
    assert_eq!(first.len(), second.len());
    for (tick, (left, right)) in first.iter().zip(second.iter()).enumerate() {
        assert_eq!(left, right, "tick {tick} diverged");
    }
    let non_empty = first.iter().filter(|tick| tick.len() > 14).count();
    assert!(
        non_empty >= 100,
        "the fingerprint must contain live contacts, only {non_empty} ticks did"
    );
    Ok(())
}

/* ------------------------------------------------------------------------- */
/* A real terrain export adapts to the borrowed view with no copy.           */
/* ------------------------------------------------------------------------- */

#[test]
fn terrain_collision_export_adapts_without_copy() -> Result<(), Box<dyn std::error::Error>> {
    use prism_world_terrain::{
        export_collision, CollisionExportLimits, CollisionFormat, CubeFace, RegionSurface, TileKey,
    };

    let positions = vec![
        [-2.0, 0.0, -2.0],
        [2.0, 0.0, -2.0],
        [2.0, 0.0, 2.0],
        [-2.0, 0.0, 2.0],
    ];
    let normals = vec![[0.0, 1.0, 0.0]; 4];
    let indices = vec![0_u32, 2, 1, 0, 3, 2];
    let surface = RegionSurface::dual_contouring(
        TileKey::root(CubeFace::PositiveY),
        positions,
        normals,
        indices,
    )
    .map_err(|error| format!("{error:?}"))?;
    let limits = CollisionExportLimits::new(8, 8, 1 << 20, 1_000, 1.0e6);
    let collision = export_collision(&[surface], &[], CollisionFormat::TriangleSoup, limits)?;
    assert_eq!(collision.triangle_count(), 2);
    assert_eq!(collision.vertex_count(), 4);

    // The bridge view borrows the export's buffers: identical and overlapping
    // pointers prove the adapter copies nothing.
    let view = SdfTerrainTriangles::new(
        collision.positions(),
        collision.normals(),
        collision.indices(),
    )?;
    assert_eq!(view.positions().as_ptr(), collision.positions().as_ptr());
    assert_eq!(view.normals().as_ptr(), collision.normals().as_ptr());
    assert_eq!(view.indices().as_ptr(), collision.indices().as_ptr());
    assert_eq!(view.triangle_count(), 2);

    let mut world = empty_world();
    let terrain = spawn_static(&mut world);
    let sphere = spawn_sphere(&mut world, Vec3::new(0.5, RADIUS_M - 0.002, -0.5));
    let mut cache = friction_cache(&[terrain, sphere])?;
    let mut batch = SdfTerrainContactBatch::new(
        terrain,
        view,
        &[],
        vec![SdfTerrainBody::new(sphere, sphere_shape())],
        wide_limits(),
    )?;
    cache.begin_tick()?;
    let report = cache.generate_terrain(&mut batch, &world)?;
    assert!(report.contacts >= 1, "{report:?}");
    let record = single_active(&cache)?;
    assert!(record.normal().y > 0.99);
    assert!((record.penetration() - 0.002).abs() < 1.0e-3);
    cache.end_tick()?;
    Ok(())
}

/* ------------------------------------------------------------------------- */
/* Box helpers: real inertia, angular integration, and geometry utilities.    */
/* ------------------------------------------------------------------------- */

/// Half extent of the box suites in metres, matching [`box_shape`].
const BOX_HALF_M: f32 = 0.25;

/// Unit mass with the inertia of a solid cube of side `2 * BOX_HALF_M`.
///
/// `I = m s^2 / 6 = 0.5^2 / 6`, so `1 / I = 24`. Unlike [`UNIT_MASS`] this box
/// can tip, which is what makes the settling evidence meaningful.
fn box_mass() -> MassProperties {
    let side = 2.0 * BOX_HALF_M;
    MassProperties {
        inv_mass: 1.0,
        inv_inertia: Vec3::splat(6.0 / (side * side)),
    }
}

fn spawn_tipping_box(world: &mut PhysicsWorld, centre: Vec3, orientation: Quat) -> BodyHandle {
    let body = world.spawn(BodyDesc::dynamic_at(centre).with_mass_properties(box_mass()));
    let _ = world.bodies.set_orientation(body, orientation);
    body
}

fn tilt_angle(world: &PhysicsWorld, body: BodyHandle) -> f32 {
    let orientation = world.bodies.orientation(body).unwrap_or(Quat::IDENTITY);
    let up = orientation * Vec3::Y;
    up.dot(Vec3::Y).clamp(-1.0, 1.0).acos()
}

fn angular_speed(world: &PhysicsWorld, body: BodyHandle) -> f32 {
    world
        .bodies
        .angular_velocity(body)
        .unwrap_or(Vec3::ZERO)
        .length()
}

/// A flat `cells x cells` grid on `y = 0`, so a box can straddle a grid vertex.
fn grid_ground(half: f32, cells: usize) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let step = 2.0 * half / cells as f32;
    let stride = cells + 1;
    let mut positions = Vec::with_capacity(stride * stride);
    for row in 0..stride {
        for column in 0..stride {
            positions.push([-half + column as f32 * step, 0.0, -half + row as f32 * step]);
        }
    }
    let mut indices = Vec::with_capacity(cells * cells * 2);
    for row in 0..cells {
        for column in 0..cells {
            let a = (row * stride + column) as u32;
            let b = a + 1;
            let d = ((row + 1) * stride + column) as u32;
            let c = d + 1;
            indices.push([a, c, b]);
            indices.push([a, d, c]);
        }
    }
    (positions, indices)
}

/// Every published point as `(point_a, point_b, penetration)` bit patterns.
///
/// The terrain grouping and ordinal are deliberately excluded: a multiset of
/// these tuples is the geometry a terrain triangle set produces, independent of
/// how many triangles that set uses to describe the same plane.
fn contact_points(mut contacts: Vec<SdfTerrainContact>) -> Vec<[u32; 7]> {
    let mut points = Vec::new();
    for contact in contacts.drain(..) {
        for point in contact.manifold().points() {
            points.push([
                point.point_a.x.to_bits(),
                point.point_a.y.to_bits(),
                point.point_a.z.to_bits(),
                point.point_b.x.to_bits(),
                point.point_b.y.to_bits(),
                point.point_b.z.to_bits(),
                point.penetration.to_bits(),
            ]);
        }
    }
    points.sort_unstable();
    points
}

/// A snapshot of the cache state a refused call must leave untouched.
fn cache_state(cache: &SdfContactCache) -> Vec<[u32; 7]> {
    cache
        .contacts()
        .iter()
        .map(|record| {
            let key = record.key();
            [
                key.sphere,
                key.feature,
                record.normal_impulse().to_bits(),
                record.penetration().to_bits(),
                record.tangent_impulse()[0].to_bits(),
                record.tangent_impulse()[1].to_bits(),
                record.is_active() as u32,
            ]
        })
        .collect()
}

fn cache_tuned(
    bodies: &[BodyHandle],
    per_tick: usize,
    material: SdfContactMaterial,
    warm_start: f32,
) -> Result<SdfContactCache, Box<dyn std::error::Error>> {
    let limits = SdfContactCacheLimits::new(256, per_tick, 4, 8);
    let solver = SdfContactSolverConfig {
        velocity_iterations: 8,
        position_rounds: 2,
        max_iterations: 16,
        warm_start,
        ..SdfContactSolverConfig::default()
    };
    let mut cache = SdfContactCache::new(limits, solver, material)?;
    for body in bodies {
        cache.set_material(*body, material)?;
    }
    Ok(cache)
}

/* ------------------------------------------------------------------------- */
/* A box settles flush on flat terrain: tilt and penetration converge.       */
/* ------------------------------------------------------------------------- */

#[test]
fn box_settles_flush_on_flat_terrain() -> Result<(), Box<dyn std::error::Error>> {
    let (positions, indices) = flat_ground(2.0);
    let mut world = empty_world();
    let terrain = spawn_static(&mut world);
    // 20 mm drop, 3 degree tilt: the box has to rotate onto its face.
    let body = spawn_tipping_box(
        &mut world,
        Vec3::new(0.35, BOX_HALF_M + 0.02, 0.25),
        Quat::from_rotation_z(3.0_f32.to_radians()),
    );
    let mut cache = friction_cache(&[terrain, body])?;
    let mut batch = terrain_batch(
        terrain,
        &positions,
        &indices,
        &[],
        vec![SdfTerrainBody::new(body, box_shape())],
        wide_limits(),
    )?;

    let mut impact_depth = 0.0_f32;
    let mut generated_depth = 0.0_f32;
    let mut settled_depth = 0.0_f32;
    let mut tallest_tilt = 0.0_f32;
    let mut manifolds = 0_usize;
    for tick in 0..240 {
        cache.begin_tick()?;
        apply_gravity(&mut world, body);
        let report = cache.generate_terrain(&mut batch, &world)?;
        manifolds = manifolds.max(report.manifolds);
        impact_depth = impact_depth.max(report.max_penetration_m);
        if tick >= 60 {
            generated_depth = generated_depth.max(report.max_penetration_m);
        }
        cache.solve(&mut world, DT)?;
        integrate(&mut world, body);
        cache.end_tick()?;
        settled_depth = settled_depth.max(active_penetration(&cache));
        tallest_tilt = tallest_tilt.max(tilt_angle(&world, body));
    }

    let final_tilt = tilt_angle(&world, body);
    let resting = position(&world, body);
    let resting = position(&world, body);
    assert_eq!(manifolds, 2, "a box on two triangles has two manifolds");
    assert!(
        generated_depth < 5.0e-3,
        "steady generated penetration {generated_depth} must stay below 5 mm (impact {impact_depth})"
    );
    assert!(
        settled_depth < 5.0e-4,
        "post-solve penetration {settled_depth} must stay below 0.5 mm"
    );
    assert!(
        final_tilt < 1.0e-2,
        "final tilt {final_tilt} rad must be under 0.01 rad (0.57 deg)"
    );
    assert!(
        tallest_tilt < 0.2,
        "the box tipped {tallest_tilt} rad instead of settling"
    );
    assert!(
        (resting.y - (BOX_HALF_M - 1.0e-3)).abs() < 5.0e-3,
        "resting height {} vs analytic {}",
        resting.y,
        BOX_HALF_M - 1.0e-3
    );
    assert!(
        velocity(&world, body).length() < 2.0e-3,
        "residual speed {}",
        velocity(&world, body).length()
    );
    assert!(
        angular_speed(&world, body) < 2.0e-2,
        "residual spin {}",
        angular_speed(&world, body)
    );
    Ok(())
}

/* ------------------------------------------------------------------------- */
/* Slope: frictionless slip against a Coulomb stop.                          */
/* ------------------------------------------------------------------------- */

#[test]
fn box_slope_slip_versus_coulomb_stop() -> Result<(), Box<dyn std::error::Error>> {
    const ANGLE: f32 = 20.0_f32.to_radians();
    const SPEED: f32 = 0.4;
    const TICKS: usize = 20;

    // Runs one 20 tick slide on the slope, returning the downhill displacement
    // and the final tangential speed.
    let slide = |material: SdfContactMaterial| -> Result<(f32, f32), Box<dyn std::error::Error>> {
        let (positions, indices) = incline(ANGLE, 3.0);
        let mut world = empty_world();
        let terrain = spawn_static(&mut world);
        let normal = slope_normal(ANGLE);
        let tangent = Quat::from_rotation_z(ANGLE) * Vec3::X;
        let start = normal * (BOX_HALF_M - 0.002);
        let body = spawn_tipping_box(&mut world, start, Quat::from_rotation_z(ANGLE));
        let _ = world.bodies.set_linear_velocity(body, tangent * -SPEED);
        let mut cache = cache_with(&[terrain, body], 256, material)?;
        let mut batch = terrain_batch(
            terrain,
            &positions,
            &indices,
            &[],
            vec![SdfTerrainBody::new(body, box_shape())],
            wide_limits(),
        )?;
        for _ in 0..TICKS {
            cache.begin_tick()?;
            apply_gravity(&mut world, body);
            cache.generate_terrain(&mut batch, &world)?;
            cache.solve(&mut world, DT)?;
            integrate(&mut world, body);
            cache.end_tick()?;
        }
        let travel = (position(&world, body) - start).dot(tangent);
        Ok((travel, velocity(&world, body).dot(tangent)))
    };

    let (slip_distance, slip_speed) = slide(SdfContactMaterial::FRICTIONLESS)?;
    let (stop_distance, stop_speed) = slide(SdfContactMaterial::new(0.6, 0.5, 0.0))?;

    // Frictionless: v t + g sin(t) t^2 / 2 over 1/3 s is about 0.32 m downhill.
    assert!(
        slip_distance < -0.25,
        "frictionless box only travelled {slip_distance} m"
    );
    assert!(
        slip_speed < -1.0,
        "frictionless box should still be sliding, speed {slip_speed}"
    );
    // Coulomb with dynamic friction 0.5: decel g (mu cos - sin) = 1.26 m/s^2
    // stops a 0.4 m/s slide in about 0.063 m and about 19 ticks.
    assert!(
        stop_distance > -0.09 && stop_distance < -0.04,
        "Coulomb stop distance {stop_distance} m outside the analytic 0.04..0.09 m window"
    );
    assert!(
        stop_speed.abs() < 0.01,
        "friction must stop the box, residual speed {stop_speed}"
    );
    assert!(
        slip_distance.abs() > 5.0 * stop_distance.abs(),
        "friction must cut the slip distance by at least 5x: slip {slip_distance}, stop {stop_distance}"
    );
    Ok(())
}

/* ------------------------------------------------------------------------- */
/* Two triangles describe the same plane as one big triangle.                */
/* ------------------------------------------------------------------------- */

#[test]
fn box_spanning_two_triangles_matches_one_big_triangle() -> Result<(), Box<dyn std::error::Error>> {
    let (positions, indices) = flat_ground(2.0);
    // One triangle that covers the box footprint, wound for a +Y normal.
    let single_positions = vec![[-4.0, 0.0, -4.0], [0.0, 0.0, 4.0], [4.0, 0.0, -4.0]];
    let single_indices = vec![[0, 1, 2]];

    let run = |positions: &[[f32; 3]],
               indices: &[[u32; 3]]|
     -> Result<(Vec<[u32; 7]>, usize, usize), Box<dyn std::error::Error>> {
        let mut world = empty_world();
        let terrain = spawn_static(&mut world);
        let body = spawn_tipping_box(
            &mut world,
            Vec3::new(0.0, BOX_HALF_M - 0.002, 0.0),
            Quat::IDENTITY,
        );
        let mut cache = friction_cache(&[terrain, body])?;
        let mut batch = terrain_batch(
            terrain,
            positions,
            indices,
            &[],
            vec![SdfTerrainBody::new(body, box_shape())],
            wide_limits(),
        )?;
        cache.begin_tick()?;
        let mut output = Vec::new();
        let report = batch.generate(&world, &mut output)?;
        assert!(
            output
                .iter()
                .all(|contact| contact.manifold().normal.y > 0.999),
            "every manifold on a flat plane must carry a +Y normal"
        );
        cache.end_tick()?;
        Ok((contact_points(output), report.manifolds, report.contacts))
    };

    // The box sits on the diagonal, so two corners land in each triangle.
    let (split, split_manifolds, split_contacts) = run(&positions, &indices)?;
    let (whole, whole_manifolds, whole_contacts) = run(&single_positions, &single_indices)?;

    assert_eq!(
        split_manifolds, 2,
        "the diagonal must split the box over two triangles"
    );
    assert_eq!(split_contacts, 4, "four corners press on the plane");
    assert_eq!(whole_manifolds, 1, "one triangle holds all four corners");
    assert_eq!(whole_contacts, 4);
    assert_eq!(
        split, whole,
        "a two-triangle plane must produce the same point set as one triangle"
    );
    Ok(())
}

/* ------------------------------------------------------------------------- */
/* A grid vertex and a cliff edge are both handled explicitly.               */
/* ------------------------------------------------------------------------- */

#[test]
fn box_at_grid_vertex_and_cliff_edge() -> Result<(), Box<dyn std::error::Error>> {
    // Grid vertex: four triangles meet at the origin, one corner each.
    let (positions, indices) = grid_ground(2.0, 2);
    let mut world = empty_world();
    let terrain = spawn_static(&mut world);
    let body = spawn_tipping_box(
        &mut world,
        Vec3::new(0.0, BOX_HALF_M - 0.002, 0.0),
        Quat::IDENTITY,
    );
    let mut cache = friction_cache(&[terrain, body])?;
    let mut batch = terrain_batch(
        terrain,
        &positions,
        &indices,
        &[],
        vec![SdfTerrainBody::new(body, box_shape())],
        wide_limits(),
    )?;
    cache.begin_tick()?;
    let mut output = Vec::new();
    let report = batch.generate(&world, &mut output)?;
    assert_eq!(
        report.manifolds, 4,
        "one manifold per triangle at the vertex"
    );
    // Four box corners press, one per quadrant, and the shared grid vertex is
    // inside the box, so its four class-2 candidates dedupe into one point.
    assert_eq!(
        report.contacts, 5,
        "four corners plus the deduped grid vertex"
    );
    let mut ordinals: Vec<u32> = output.iter().map(SdfTerrainContact::ordinal).collect();
    ordinals.sort_unstable();
    assert_eq!(ordinals.len(), 4);
    assert!(
        ordinals.windows(2).all(|pair| pair[0] < pair[1]),
        "canonical ranks must be distinct and ordered: {ordinals:?}"
    );
    assert!(
        ordinals.iter().all(
            |&ordinal| (SDF_TERRAIN_ORDINAL_BASE..SDF_TERRAIN_ORDINAL_BASE + 8).contains(&ordinal)
        ),
        "every ordinal must name a triangle of the view: {ordinals:?}"
    );
    cache.end_tick()?;

    // Cliff edge: half the box hangs past the patch, so only two corners press.
    let patch_positions = vec![
        [-0.5, 0.0, -0.5],
        [0.5, 0.0, -0.5],
        [0.5, 0.0, 0.5],
        [-0.5, 0.0, 0.5],
    ];
    let patch_indices = vec![[0, 2, 1], [0, 3, 2]];
    let mut cliff_world = empty_world();
    let patch = spawn_static(&mut cliff_world);
    let overhang = spawn_tipping_box(
        &mut cliff_world,
        Vec3::new(0.45, BOX_HALF_M - 0.002, 0.0),
        Quat::IDENTITY,
    );
    let mut cliff_cache = friction_cache(&[patch, overhang])?;
    let mut cliff_batch = terrain_batch(
        patch,
        &patch_positions,
        &patch_indices,
        &[],
        vec![SdfTerrainBody::new(overhang, box_shape())],
        wide_limits(),
    )?;
    cliff_cache.begin_tick()?;
    apply_gravity(&mut cliff_world, overhang);
    let mut cliff_output = Vec::new();
    let cliff_report = cliff_batch.generate(&cliff_world, &mut cliff_output)?;
    // Stage the same geometry through the cache so the solver has records.
    let staged = cliff_cache.generate_terrain(&mut cliff_batch, &cliff_world)?;
    assert_eq!(staged.contacts, cliff_report.contacts);
    assert_eq!(
        cliff_report.contacts, 2,
        "only the two corners over the patch may press"
    );
    for contact in &cliff_output {
        for point in contact.manifold().points() {
            assert!(
                point.point_a.x < 0.5 + 1.0e-4,
                "witness {} must lie on the patch",
                point.point_a.x
            );
        }
    }
    let cliff_solve = cliff_cache.solve(&mut cliff_world, DT)?;
    cliff_cache.end_tick()?;
    assert_eq!(
        cliff_solve.contacts, 2,
        "the solver must see both edge contacts: {cliff_solve:?}"
    );
    assert!(
        angular_speed(&cliff_world, overhang) > 1.0e-3,
        "an edge contact must tip the box, spin {} (impulse {})",
        angular_speed(&cliff_world, overhang),
        active_impulse(&cliff_cache)
    );
    Ok(())
}

/* ------------------------------------------------------------------------- */
/* Degenerate geometry reports an explicit value or an explicit error.        */
/* ------------------------------------------------------------------------- */

#[test]
fn box_degenerate_cases_are_explicit() -> Result<(), Box<dyn std::error::Error>> {
    let (positions, indices) = flat_ground(2.0);
    // One terrain, one world, one batch per case: nothing is shared, so the
    // observed behaviour is exactly the documented policy.
    let probe = |height: f32,
                 normals: &[[f32; 3]]|
     -> Result<(usize, usize, f32), Box<dyn std::error::Error>> {
        let mut world = empty_world();
        let terrain = spawn_static(&mut world);
        let body = spawn_tipping_box(&mut world, Vec3::new(0.0, height, 0.0), Quat::IDENTITY);
        let mut cache = friction_cache(&[terrain, body])?;
        let mut batch = SdfTerrainContactBatch::new(
            terrain,
            SdfTerrainTriangles::new(&positions, normals, &indices)?,
            &[],
            vec![SdfTerrainBody::new(body, box_shape())],
            wide_limits(),
        )?;
        cache.begin_tick()?;
        let mut output = Vec::new();
        let report = batch.generate(&world, &mut output)?;
        cache.end_tick()?;
        let deepest = output
            .iter()
            .flat_map(|contact| contact.manifold().points())
            .map(|point| point.penetration)
            .fold(0.0_f32, f32::max);
        Ok((report.contacts, report.boxes_below_terrain, deepest))
    };

    // Fully submerged but centre above the plane: contacts at real depth.    // Fully submerged but centre above the plane: contacts at real depth.
    let (deep_contacts, deep_below, deep_penetration) = probe(0.10, &[])?;
    assert_eq!(deep_contacts, 4, "a submerged box still has four corners");
    assert_eq!(
        deep_below, 0,
        "a box whose centre is above the plane is not below it"
    );
    assert!(
        (deep_penetration - 0.15).abs() < 2.0e-3,
        "sink depth {deep_penetration} vs 0.15 m"
    );

    // Entirely beneath the terrain: no contact, counted, never pushed up.
    let (below_contacts, below_count, _) = probe(-0.6, &[])?;
    assert_eq!(
        below_contacts, 0,
        "a box under the terrain must not contact"
    );
    assert_eq!(
        below_count, 1,
        "the batch must report the below-terrain body instead of skipping it silently"
    );

    // Coplanar and tangent: the corner distance is exactly zero.
    let (tangent_contacts, tangent_below, _) = probe(BOX_HALF_M, &[])?;
    assert_eq!(
        tangent_contacts, 0,
        "exact tangency publishes no zero-depth contact"
    );
    assert_eq!(tangent_below, 0);

    // Reversed vertex normals: contact generation trusts the supplied normal, so
    // the whole upper half space counts as penetrating. That is the documented
    // one-sided policy; the batch still reports it rather than silently skipping,
    // and the deepest point is the box face furthest along the flipped normal.
    let reversed = [[0.0, -1.0, 0.0]; 4];
    let (flipped_contacts, flipped_below, flipped_depth) = probe(BOX_HALF_M - 0.002, &reversed)?;
    assert_eq!(
        flipped_contacts, 4,
        "a reversed normal yields one point per cap corner"
    );
    assert_eq!(flipped_below, 0, "the centre is above the flipped plane");
    assert!(
        (flipped_depth - 0.498).abs() < 2.0e-2,
        "the flipped normal measures the far face: {flipped_depth} vs 0.498"
    );

    // Zero area triangle: rejected when the batch is built, nothing staged.
    let mut world = empty_world();
    let terrain = spawn_static(&mut world);
    let body = spawn_tipping_box(&mut world, Vec3::new(0.0, BOX_HALF_M, 0.0), Quat::IDENTITY);
    let cache = friction_cache(&[terrain, body])?;
    let degenerate = vec![[0_u32, 1, 1]];
    let refused = SdfTerrainContactBatch::new(
        terrain,
        SdfTerrainTriangles::new(&positions, &[], &degenerate)?,
        &[],
        vec![SdfTerrainBody::new(body, box_shape())],
        wide_limits(),
    );
    assert!(
        matches!(
            refused,
            Err(SdfTerrainContactError::DegenerateTriangle { triangle: 0 })
        ),
        "zero-area triangle must name itself"
    );
    assert!(cache.contacts().is_empty());
    assert_eq!(cache.tick(), 0);
    Ok(())
}

/* ------------------------------------------------------------------------- */
/* A permuted triangle table produces bit-identical output.                  */
/* ------------------------------------------------------------------------- */

#[test]
fn permuted_triangle_table_is_bitwise_identical() -> Result<(), Box<dyn std::error::Error>> {
    let (positions, indices) = grid_ground(2.0, 2);

    let run = |order: &[usize]| -> Result<(Vec<[u32; 8]>, u64, usize, usize), Box<dyn std::error::Error>> {
        let permuted: Vec<[u32; 3]> = order.iter().map(|&slot| indices[slot]).collect();
        let mut world = empty_world();
        let terrain = spawn_static(&mut world);
        let body = spawn_tipping_box(
            &mut world,
            Vec3::new(0.0, BOX_HALF_M - 0.002, 0.0),
            Quat::IDENTITY,
        );
        let mut cache = friction_cache(&[terrain, body])?;
        let mut batch = terrain_batch(
            terrain,
            &positions,
            &permuted,
            &[],
            vec![SdfTerrainBody::new(body, box_shape())],
            wide_limits(),
        )?;
        cache.begin_tick()?;
        let mut output: Vec<SdfTerrainContact> = Vec::new();
        let report = batch.generate(&world, &mut output)?;
        let staged = cache.generate_terrain(&mut batch, &world)?;
        cache.end_tick()?;
        assert_eq!(staged.contacts, report.contacts);
        let mut bits = Vec::new();
        for contact in &output {
            for point in contact.manifold().points() {
                bits.push([
                    contact.ordinal(),
                    point.point_a.x.to_bits(),
                    point.point_a.y.to_bits(),
                    point.point_a.z.to_bits(),
                    point.point_b.x.to_bits(),
                    point.point_b.y.to_bits(),
                    point.point_b.z.to_bits(),
                    point.penetration.to_bits(),
                ]);
            }
        }
        let mut fingerprint = 0_u64;
        for record in cache.contacts() {
            let key = record.key();
            fingerprint = fingerprint
                .wrapping_mul(31)
                .wrapping_add(u64::from(key.sphere))
                .wrapping_mul(31)
                .wrapping_add(u64::from(key.feature));
        }
        Ok((bits, fingerprint, report.contacts, report.queries))
    };

    let identity: Vec<usize> = (0..indices.len()).collect();
    let reversed: Vec<usize> = (0..indices.len()).rev().collect();
    let rotated: Vec<usize> = (0..indices.len())
        .map(|slot| (slot + 3) % indices.len())
        .collect();

    let (base_bits, base_keys, base_contacts, base_queries) = run(&identity)?;
    assert_eq!(
        base_contacts, 5,
        "the reference run must publish the corners"
    );
    for (name, order) in [("reversed", &reversed), ("rotated", &rotated)] {
        let (bits, keys, contacts, queries) = run(order)?;
        assert_eq!(
            bits, base_bits,
            "{name} triangle order changed a contact bit"
        );
        assert_eq!(
            keys, base_keys,
            "{name} triangle order changed a contact key"
        );
        assert_eq!(
            contacts, base_contacts,
            "{name} triangle order changed the count"
        );
        assert_eq!(
            queries, base_queries,
            "{name} triangle order changed the queries"
        );
    }
    Ok(())
}

/* ------------------------------------------------------------------------- */
/* Each of the four named budgets fails closed one unit short.                */
/* ------------------------------------------------------------------------- */

#[test]
fn four_budgets_reject_one_short_without_touching_the_cache(
) -> Result<(), Box<dyn std::error::Error>> {
    let (positions, indices) = flat_ground(2.0);
    let mut world = empty_world();
    let terrain = spawn_static(&mut world);
    let body = spawn_tipping_box(
        &mut world,
        Vec3::new(0.0, BOX_HALF_M - 0.002, 0.0),
        Quat::IDENTITY,
    );
    let mut cache = friction_cache(&[terrain, body])?;
    let mut batch = terrain_batch(
        terrain,
        &positions,
        &indices,
        &[],
        vec![SdfTerrainBody::new(body, box_shape())],
        wide_limits(),
    )?;
    cache.begin_tick()?;
    let mut output: Vec<SdfTerrainContact> = Vec::new();
    let baseline = batch.generate(&world, &mut output)?;
    cache.end_tick()?;
    assert_eq!(baseline.contacts, 4);
    assert_eq!(baseline.vertices, 3 * baseline.queries);
    assert_eq!(baseline.contacts, 4);
    assert_eq!(baseline.vertices, 3 * baseline.queries);

    let state = cache_state(&cache);
    let tick = cache.tick();

    let build = |limits: SdfTerrainBatchLimits| {
        terrain_batch(
            terrain,
            &positions,
            &indices,
            &[],
            vec![SdfTerrainBody::new(body, box_shape())],
            limits,
        )
    };

    // One unit short of each named budget, with the other three untouched.
    let cases: [(
        &str,
        SdfTerrainBatchLimits,
        fn(&SdfTerrainContactError) -> bool,
    ); 4] = [
        (
            "queries",
            SdfTerrainBatchLimits::new(16, 64, 4, 1024, baseline.queries - 1, 3 * 4096, 1_000_000),
            |error| matches!(error, SdfTerrainContactError::QueryLimitExceeded { .. }),
        ),
        (
            "contacts",
            SdfTerrainBatchLimits::new(16, 64, 4, baseline.contacts - 1, 4096, 3 * 4096, 1_000_000),
            |error| matches!(error, SdfTerrainContactError::ContactLimitExceeded { .. }),
        ),
        (
            "vertices",
            SdfTerrainBatchLimits::new(16, 64, 4, 1024, 4096, 3 * baseline.queries - 1, 1_000_000),
            |error| matches!(error, SdfTerrainContactError::VertexLimitExceeded { .. }),
        ),
        (
            "work",
            SdfTerrainBatchLimits::new(16, 64, 4, 1024, 4096, 3 * 4096, baseline.work - 1),
            |error| matches!(error, SdfTerrainContactError::WorkLimitExceeded { .. }),
        ),
    ];

    for (name, limits, expected) in cases {
        let mut tight = build(limits)?;
        let mut refused_output = Vec::new();
        let refused = tight.generate(&world, &mut refused_output);
        match refused {
            Ok(report) => {
                return Err(format!("{name} budget one short was accepted: {report:?}").into())
            }
            Err(error) => assert!(
                expected(&error),
                "{name} budget failed with the wrong error: {error:?} (baseline {baseline:?})"
            ),
        }
        assert!(
            refused_output.is_empty(),
            "{name} budget published contacts despite failing closed"
        );
        assert_eq!(
            cache_state(&cache),
            state,
            "{name} budget mutated the cache"
        );
        assert_eq!(cache.tick(), tick, "{name} budget advanced the cache tick");
    }
    Ok(())
}

/* ------------------------------------------------------------------------- */
/* Warm starting beats a cold rebuild on depth and residual motion.          */
/* ------------------------------------------------------------------------- */

#[test]
fn warm_starting_beats_a_cold_rebuild() -> Result<(), Box<dyn std::error::Error>> {
    // One drop from 20 mm, 120 ticks, warm start on versus off.
    let run = |warm_start: f32| -> Result<(f32, f32), Box<dyn std::error::Error>> {
        let (positions, indices) = flat_ground(2.0);
        let mut world = empty_world();
        let terrain = spawn_static(&mut world);
        let body = spawn_tipping_box(
            &mut world,
            Vec3::new(0.35, BOX_HALF_M + 0.02, 0.25),
            Quat::from_rotation_z(3.0_f32.to_radians()),
        );
        let mut cache = cache_tuned(
            &[terrain, body],
            256,
            SdfContactMaterial::new(0.9, 0.7, 0.0),
            warm_start,
        )?;
        let mut batch = terrain_batch(
            terrain,
            &positions,
            &indices,
            &[],
            vec![SdfTerrainBody::new(body, box_shape())],
            wide_limits(),
        )?;
        let mut deepest = 0.0_f32;
        for tick in 0..120 {
            cache.begin_tick()?;
            apply_gravity(&mut world, body);
            let report = cache.generate_terrain(&mut batch, &world)?;
            if tick >= 60 {
                deepest = deepest.max(report.max_penetration_m);
            }
            cache.solve(&mut world, DT)?;
            integrate(&mut world, body);
            cache.end_tick()?;
        }
        Ok((
            deepest,
            velocity(&world, body).length() + angular_speed(&world, body),
        ))
    };

    let (warm_depth, warm_residual) = run(0.8)?;
    let (cold_depth, cold_residual) = run(0.0)?;
    let (cold_depth, cold_residual) = run(0.0)?;

    // Depth is already at the micron scale for both, so the warm-start win shows    // Depth is already at the micron scale for both, so the warm-start win shows
    // up as residual motion: the reused impulses stop the box dead sooner.
    assert!(
        warm_depth <= cold_depth * 1.05,
        "warm start must not sink deeper: warm {warm_depth} vs cold {cold_depth}"
    );
    assert!(
        warm_residual <= 0.5 * cold_residual,
        "warm start must cut residual motion by half: warm {warm_residual} vs cold {cold_residual}"
    );
    assert!(
        warm_depth < 5.0e-3,
        "warm start must keep the box out of the terrain, depth {warm_depth}"
    );
    Ok(())
}

/* ------------------------------------------------------------------------- */
/* Capsule vs terrain: all four nearest-feature classes plus degeneracies.   */
/* ------------------------------------------------------------------------- */

/// A flat two-triangle quad on `y = 0` spanning `[-1, 1]` in `x` and `z`, with
/// both face normals pointing at world `+y`.
fn unit_quad() -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    (
        vec![
            [-1.0, 0.0, -1.0],
            [-1.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 0.0, -1.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
}

/// One capsule against a chosen triangle set, read back through the cache so the
/// published normal, witness points and depth are all visible. Returns `None`
/// when the channel publishes no contact at all.
fn capsule_probe(
    positions: &[[f32; 3]],
    indices: &[[u32; 3]],
    centre: Vec3,
    orientation: Quat,
    half_segment_mm: u32,
    radius_mm: u32,
) -> Result<Option<(Vec3, Vec3, Vec3, f32)>, Box<dyn std::error::Error>> {
    let mut world = empty_world();
    let terrain = spawn_static(&mut world);
    let body = spawn_box(&mut world, centre, orientation);
    let mut cache = friction_cache(&[terrain, body])?;
    let shape = SdfPairShape::Capsule {
        half_segment_mm,
        radius_mm,
    };
    let mut batch = terrain_batch(
        terrain,
        positions,
        indices,
        &[],
        vec![SdfTerrainBody::new(body, shape)],
        wide_limits(),
    )?;
    cache.begin_tick()?;
    let report = cache.generate_terrain(&mut batch, &world)?;
    if report.manifolds == 0 {
        assert_eq!(report.contacts, 0, "an empty manifold carries no contacts");
        cache.end_tick()?;
        return Ok(None);
    }
    // A capsule can touch with one end cap or with both, so the channel may
    // publish one manifold per cap; the deepest contact is the one under test.
    assert!(
        report.manifolds <= 2,
        "a capsule touches with at most one manifold per cap, got {}",
        report.manifolds
    );
    let mut deepest: Option<SdfPersistentContact> = None;
    for record in cache.contacts() {
        if record.is_active()
            && deepest.is_none_or(|current: SdfPersistentContact| {
                record.penetration() > current.penetration()
            })
        {
            deepest = Some(*record);
        }
    }
    let record = deepest.ok_or("a non-empty report must carry an active record")?;
    let normal = record.normal();
    let point_a = record.point_a();
    let point_b = record.point_b();
    let penetration = record.penetration();
    assert!(
        (point_a - point_b - normal * penetration).length() < 1.0e-5,
        "witness points violate the manifold convention: {point_a:?} {point_b:?} {normal:?} {penetration}"
    );
    cache.end_tick()?;
    Ok(Some((normal, point_a, point_b, penetration)))
}

/// The ten `f32` fields a capsule-terrain contact publishes, as raw bits.
fn probe_bits(value: (Vec3, Vec3, Vec3, f32)) -> Vec<u32> {
    let (normal, point_a, point_b, penetration) = value;
    [
        normal.x,
        normal.y,
        normal.z,
        point_a.x,
        point_a.y,
        point_a.z,
        point_b.x,
        point_b.y,
        point_b.z,
        penetration,
    ]
    .into_iter()
    .map(f32::to_bits)
    .collect()
}

#[test]
fn capsule_terrain_face_feature_uses_the_triangle_normal() -> Result<(), Box<dyn std::error::Error>>
{
    let (positions, indices) = unit_quad();
    // A horizontal capsule whose two end caps project strictly inside the quad:
    // the nearest feature of both endpoints is the face interior.
    let (normal, point_a, _, depth) = capsule_probe(
        &positions,
        &indices,
        Vec3::new(0.0, 0.098, 0.0),
        Quat::IDENTITY,
        100,
        RADIUS_MM,
    )?
    .ok_or("a capsule sunk 2 mm into the floor must contact it")?;
    assert!(
        normal.y > 0.999,
        "a face contact takes the triangle normal, got {normal:?}"
    );
    assert!(
        (depth - 2.0e-3).abs() < 2.0e-4,
        "face depth must be the 2 mm sink, got {depth}"
    );
    // The witness is the projected end cap: on the plane, at one axis end.
    assert!(
        point_a.y.abs() < 1.0e-4,
        "the face witness lies on the plane, got {point_a:?}"
    );
    assert!(
        (point_a.x.abs() - 0.1).abs() < 1.0e-4,
        "the face witness is an axis end projected down, got {point_a:?}"
    );
    Ok(())
}

#[test]
fn capsule_terrain_edge_feature_is_clamped_to_the_boundary(
) -> Result<(), Box<dyn std::error::Error>> {
    let (positions, indices) = unit_quad();
    // Axis along +z, placed just outside the quad edge at x = 1 and 5 cm up, so
    // every endpoint projection leaves the quad and the nearest feature is the
    // edge interior, not a corner and not the face.
    let (normal, point_a, _, depth) = capsule_probe(
        &positions,
        &indices,
        Vec3::new(1.02, 0.05, 0.0),
        Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2),
        100,
        RADIUS_MM,
    )?
    .ok_or("a capsule 5.4 cm from the edge, inside its radius, must contact")?;
    assert!(
        (point_a.x - 1.0).abs() < 1.0e-4,
        "the edge witness sits on x = 1, got {point_a:?}"
    );
    assert!(
        point_a.y.abs() < 1.0e-4,
        "the edge witness sits on the plane, got {point_a:?}"
    );
    assert!(
        point_a.z.abs() < 0.9,
        "the edge witness is well inside the edge, not its corner, got {point_a:?}"
    );
    // distance sqrt(0.02^2 + 0.05^2) = 0.0538516 m -> depth 0.0461484 m.
    assert!(
        (depth - 0.046_148_4).abs() < 2.0e-4,
        "edge depth must be radius minus the edge distance, got {depth}"
    );
    assert!(
        normal.x > 0.30 && normal.y > 0.90 && normal.z.abs() < 1.0e-3,
        "the edge normal tilts from the edge towards the axis, got {normal:?}"
    );
    Ok(())
}

#[test]
fn capsule_terrain_vertex_feature_is_clamped_to_the_corner(
) -> Result<(), Box<dyn std::error::Error>> {
    let (positions, indices) = unit_quad();
    // Axis along +z, beyond the corner (1, 0, -1) in both x and z, so the only
    // point inside the radius is that single terrain vertex.
    let (normal, point_a, _, depth) = capsule_probe(
        &positions,
        &indices,
        Vec3::new(1.05, 0.05, -1.05),
        Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2),
        50,
        RADIUS_MM,
    )?
    .ok_or("a capsule 7.1 cm from the corner, inside its radius, must contact")?;
    assert!(
        (point_a.x - 1.0).abs() < 1.0e-4
            && point_a.y.abs() < 1.0e-4
            && (point_a.z + 1.0).abs() < 1.0e-4,
        "the vertex witness is the corner (1, 0, -1), got {point_a:?}"
    );
    // distance sqrt(0.05^2 + 0.05^2) = 0.0707107 m -> depth 0.0292893 m.
    assert!(
        (depth - 0.029_289_3).abs() < 2.0e-4,
        "vertex depth must be radius minus the corner distance, got {depth}"
    );
    assert!(
        normal.x > 0.70 && normal.y > 0.70 && normal.z.abs() < 1.0e-4,
        "the corner normal points from the corner towards the axis, got {normal:?}"
    );
    Ok(())
}

#[test]
fn capsule_terrain_interior_crossing_publishes_the_full_radius(
) -> Result<(), Box<dyn std::error::Error>> {
    let (positions, indices) = unit_quad();
    // Axis vertical and long enough to pierce the plane: the segment/plane
    // crossing is an interior feature, so the depth is the whole radius.
    let (normal, point_a, _, depth) = capsule_probe(
        &positions,
        &indices,
        Vec3::new(0.0, 0.05, 0.0),
        Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
        300,
        RADIUS_MM,
    )?
    .ok_or("a capsule straddling the plane must contact")?;
    assert!(
        normal.y > 0.999,
        "the crossing takes the triangle normal, got {normal:?}"
    );
    assert!(
        (depth - RADIUS_M).abs() < 1.0e-5,
        "an interior crossing is a full-radius contact, got {depth}"
    );
    assert!(
        point_a.y.abs() < 1.0e-4,
        "the crossing witness lies on the plane, got {point_a:?}"
    );
    Ok(())
}

#[test]
fn capsule_terrain_zero_length_capsule_is_a_ball() -> Result<(), Box<dyn std::error::Error>> {
    let (positions, indices) = unit_quad();
    // half_segment_mm == 0 collapses the solid to a ball of radius_mm; the
    // residue must match the sphere channel's 2 mm sink exactly.
    let (normal, _, _, depth) = capsule_probe(
        &positions,
        &indices,
        Vec3::new(0.0, 0.098, 0.0),
        Quat::IDENTITY,
        0,
        RADIUS_MM,
    )?
    .ok_or("a ball-shaped capsule sunk 2 mm must contact")?;
    assert!(
        normal.y > 0.999,
        "the ball pushes straight up, got {normal:?}"
    );
    assert!(
        (depth - 2.0e-3).abs() < 2.0e-4,
        "the zero-length capsule sinks like a sphere, got {depth}"
    );
    // Exactly tangent: the residue is zero, and a zero residue publishes nothing.
    let tangent = capsule_probe(
        &positions,
        &indices,
        Vec3::new(0.0, RADIUS_M, 0.0),
        Quat::IDENTITY,
        0,
        RADIUS_MM,
    )?;
    assert!(
        tangent.is_none(),
        "exact tangency is a zero-residue non-contact, got {tangent:?}"
    );
    Ok(())
}

#[test]
fn capsule_terrain_bare_segment_never_contacts_a_thin_surface(
) -> Result<(), Box<dyn std::error::Error>> {
    let (positions, indices) = unit_quad();
    let horizontal = Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2);
    // radius_mm == 0 is the bare axis segment. A curve has no thickness and a
    // terrain triangle is a surface, so every configuration below is either a
    // zero-residue tangency or its query AABB never meets the triangle.
    for centre in [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, -0.001, 0.0),
        Vec3::new(0.0, 0.2, 0.0),
    ] {
        let contact = capsule_probe(&positions, &indices, centre, horizontal, 100, 0)?;
        assert!(
            contact.is_none(),
            "a bare segment cannot contact a thin surface at {centre:?}: {contact:?}"
        );
    }
    // A vertical bare segment pierces the plane; the interior rule reports a
    // residue of exactly radius, namely zero, so nothing is published either.
    let crossing = capsule_probe(
        &positions,
        &indices,
        Vec3::new(0.0, 0.05, 0.0),
        Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
        300,
        0,
    )?;
    assert!(
        crossing.is_none(),
        "a zero-radius crossing has zero residue, got {crossing:?}"
    );
    Ok(())
}

#[test]
fn capsule_terrain_contacts_are_bitwise_stable_across_two_runs(
) -> Result<(), Box<dyn std::error::Error>> {
    let (positions, indices) = unit_quad();
    let cases = [
        (
            Vec3::new(0.0, 0.098, 0.0),
            Quat::IDENTITY,
            100_u32,
            RADIUS_MM,
        ),
        (
            Vec3::new(1.02, 0.05, 0.0),
            Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2),
            100,
            RADIUS_MM,
        ),
        (
            Vec3::new(1.05, 0.05, -1.05),
            Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2),
            50,
            RADIUS_MM,
        ),
        (
            Vec3::new(0.0, 0.05, 0.0),
            Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            300,
            RADIUS_MM,
        ),
        (Vec3::new(0.0, 0.098, 0.0), Quat::IDENTITY, 0, RADIUS_MM),
    ];
    for (centre, orientation, half, radius) in cases {
        let first = capsule_probe(&positions, &indices, centre, orientation, half, radius)?
            .ok_or("the determinism fixture must contact")?;
        let second = capsule_probe(&positions, &indices, centre, orientation, half, radius)?
            .ok_or("the determinism fixture must contact")?;
        assert_eq!(
            probe_bits(first),
            probe_bits(second),
            "capsule terrain touches must be bit-identical across runs at {centre:?}"
        );
    }
    Ok(())
}
