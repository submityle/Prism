//! Executable evidence for the deterministic terrain brick index.
//!
//! Every suite here builds a real triangle soup and a real `PhysicsWorld`, then
//! compares the indexed path with the linear path field by field: the published
//! contacts are compared through their `to_bits` representation, not through
//! their count, because the whole point of the index is that it may only change
//! what the pre-filter looks at, never what the narrow phase publishes.
//!
//! The other half of the suite is the fail-closed contract: every index budget
//! is reduced by one and must reject, and a rejected build or query must leave
//! both the batch and the output untouched.
//!
//! The cost suite prints its measurements, so its evidence is visible with
//! `--nocapture` instead of only being asserted on.
#![allow(
    clippy::print_stdout,
    reason = "the cost suite reports measured microseconds and counters as its evidence"
)]

use glam::{Quat, Vec3};
use prism_physics_core::{BodyDesc, BodyHandle, MassProperties, PhysicsWorld, WorldConfig};

use prism_world_physics_bridge::{
    SdfPairShape, SdfTerrainBatchLimits, SdfTerrainBody, SdfTerrainContact, SdfTerrainContactBatch,
    SdfTerrainContactError, SdfTerrainIndexLimits, SdfTerrainIndexStats, SdfTerrainTriangles,
    SDF_TERRAIN_INDEX_CELL_UM,
};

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
    SdfPairShape::Sphere { radius_mm: 100 }
}

fn box_shape() -> SdfPairShape {
    SdfPairShape::Box {
        half_extents_mm: [250, 250, 250],
    }
}

fn capsule_shape() -> SdfPairShape {
    SdfPairShape::Capsule {
        half_segment_mm: 300,
        radius_mm: 100,
    }
}

/// Limits wide enough for the dense fixtures this suite builds.
fn wide_limits() -> SdfTerrainBatchLimits {
    SdfTerrainBatchLimits::new(16, 4096, 4, 4096, 1 << 20, 3 * (1 << 20), 1 << 22)
}

/// An index budget that comfortably fits every fixture here.
fn index_limits(cell_um: i64) -> SdfTerrainIndexLimits {
    SdfTerrainIndexLimits::new(
        cell_um,
        1 << 16,
        1 << 16,
        1 << 20,
        8 << 20,
        1 << 22,
        1 << 12,
        1 << 12,
    )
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

/// A triangulated ground grid spanning `[-size, size]` on `y = 0`.
///
/// `cells` quads per axis, so `2 * cells * cells` triangles; used to make the
/// linear scan expensive enough that the index has something to prove.
fn grid_ground(cells: usize, size: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let steps = cells + 1;
    let mut positions = Vec::with_capacity(steps * steps);
    for row in 0..steps {
        let z = -size + 2.0 * size * (row as f32) / (cells as f32);
        for column in 0..steps {
            let x = -size + 2.0 * size * (column as f32) / (cells as f32);
            positions.push([x, 0.0, z]);
        }
    }
    let mut indices = Vec::with_capacity(2 * cells * cells);
    for row in 0..cells {
        for column in 0..cells {
            let base = (row * steps + column) as u32;
            let right = base + 1;
            let down = base + steps as u32;
            let down_right = down + 1;
            indices.push([base, right, down_right]);
            indices.push([base, down_right, down]);
        }
    }
    (positions, indices)
}

fn terrain_batch(
    terrain: BodyHandle,
    positions: &[[f32; 3]],
    indices: &[[u32; 3]],
    bodies: Vec<SdfTerrainBody>,
    limits: SdfTerrainBatchLimits,
) -> Result<SdfTerrainContactBatch, SdfTerrainContactError> {
    SdfTerrainContactBatch::new(
        terrain,
        SdfTerrainTriangles::new(positions, &[], indices)?,
        &[],
        bodies,
        limits,
    )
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

fn all_bits(contacts: &[SdfTerrainContact]) -> Vec<Vec<u32>> {
    contacts.iter().map(contact_bits).collect()
}

/// The report shape the equivalence assertions compare.
///
/// `work` and the index counters are excluded by design: the index is allowed to
/// spend less work, and its counters only exist when it is installed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Outcomes {
    bodies: usize,
    triangles: usize,
    manifolds: usize,
    contacts: usize,
    bodies_with_contacts: usize,
    triangles_tested: usize,
    queries: usize,
    vertices: usize,
    deduped: usize,
    boxes_below_terrain: usize,
}

fn outcomes(report: &prism_world_physics_bridge::SdfTerrainBatchReport) -> Outcomes {
    Outcomes {
        bodies: report.bodies,
        triangles: report.triangles,
        manifolds: report.manifolds,
        contacts: report.contacts,
        bodies_with_contacts: report.bodies_with_contacts,
        triangles_tested: report.triangles_tested,
        queries: report.queries,
        vertices: report.vertices,
        deduped: report.deduped,
        boxes_below_terrain: report.boxes_below_terrain,
    }
}

/// One scene: a world, a terrain view, and the bodies standing on it.
struct Scene {
    world: PhysicsWorld,
    terrain: BodyHandle,
    positions: Vec<[f32; 3]>,
    indices: Vec<[u32; 3]>,
    descriptors: Vec<SdfTerrainBody>,
}

impl Scene {
    fn batch(
        &self,
        limits: SdfTerrainBatchLimits,
    ) -> Result<SdfTerrainContactBatch, SdfTerrainContactError> {
        terrain_batch(
            self.terrain,
            &self.positions,
            &self.indices,
            self.descriptors.clone(),
            limits,
        )
    }
}

/// A grid scene with one sphere, one capsule, and one box resting in it.
///
/// Three bodies exercise all three narrow-phase dispatch arms, which is what the
/// bitwise comparison must cover.
fn grid_scene(cells: usize, size: f32) -> Scene {
    let mut world = empty_world();
    let terrain = spawn_static(&mut world);
    let sphere = spawn_sphere(&mut world, Vec3::new(0.32, 0.088, -0.44));
    let capsule = spawn_box(
        &mut world,
        Vec3::new(0.71, 0.098, 0.33),
        Quat::from_rotation_z(core::f32::consts::FRAC_PI_2),
    );
    let box_body = spawn_box(
        &mut world,
        Vec3::new(1.21, 0.238, 1.14),
        Quat::from_rotation_x(0.1),
    );
    let (positions, indices) = grid_ground(cells, size);
    Scene {
        world,
        terrain,
        positions,
        indices,
        descriptors: vec![
            SdfTerrainBody::new(sphere, sphere_shape()),
            SdfTerrainBody::new(capsule, capsule_shape()),
            SdfTerrainBody::new(box_body, box_shape()),
        ],
    }
}

/* ------------------------------------------------------------------------- */
/* Equivalence: the index may not change one bit of the output.               */
/* ------------------------------------------------------------------------- */

#[test]
fn index_matches_the_linear_scan_bit_for_bit() -> Result<(), Box<dyn std::error::Error>> {
    let scene = grid_scene(16, 2.0);
    let mut batch = scene.batch(wide_limits())?;
    let mut linear = Vec::new();
    let linear_report = batch.generate(&scene.world, &mut linear)?;
    let mut exhaustive = Vec::new();
    let exhaustive_report = batch.generate_exhaustive(&scene.world, &mut exhaustive)?;

    let stats = batch.enable_index(index_limits(500_000))?;
    let mut indexed = Vec::new();
    let indexed_report = batch.generate(&scene.world, &mut indexed)?;

    if stats.triangles != exhaustive_report.triangles {
        return Err(format!(
            "the index saw {} of {} triangles",
            stats.triangles, exhaustive_report.triangles
        )
        .into());
    }
    if all_bits(&linear) != all_bits(&exhaustive) {
        return Err("the pre-filter is not conservative without the index".into());
    }
    if all_bits(&indexed) != all_bits(&linear) {
        return Err("the index changed the published contacts".into());
    }
    if outcomes(&indexed_report) != outcomes(&linear_report) {
        return Err(format!(
            "the index changed the accounting: {:?} vs {:?}",
            outcomes(&indexed_report),
            outcomes(&linear_report)
        )
        .into());
    }
    if indexed_report.index_cells == 0 {
        return Err("the index opened no brick at all".into());
    }
    if indexed_report.index_candidates == 0 {
        return Err("the index offered no candidate at all".into());
    }
    if linear_report.index_cells != 0 || linear_report.index_candidates != 0 {
        return Err("the linear path counted index work".into());
    }
    Ok(())
}

#[test]
fn index_visits_far_fewer_triangles_than_the_linear_scan() -> Result<(), Box<dyn std::error::Error>>
{
    let scene = grid_scene(24, 3.0);
    let mut batch = scene.batch(wide_limits())?;
    let mut linear = Vec::new();
    let linear_report = batch.generate(&scene.world, &mut linear)?;
    let _ = batch.enable_index(index_limits(500_000))?;
    let mut indexed = Vec::new();
    let indexed_report = batch.generate(&scene.world, &mut indexed)?;

    // The linear scan charges one unit per (body, triangle) pair; the index
    // charges one per brick plus one per candidate it offers. Candidates are a
    // conservative superset of the triangles that survive the exact test, so the
    // honest comparison is against the whole scan, not against the survivors.
    let scanned = linear_report
        .triangles
        .saturating_mul(linear_report.bodies.max(1));
    if indexed_report.index_candidates.saturating_mul(2) >= scanned {
        return Err(format!(
            "the index offered {} candidates against a scan of {scanned}",
            indexed_report.index_candidates
        )
        .into());
    }
    if indexed_report.work >= linear_report.work {
        return Err(format!(
            "the index spent {} work against a linear {}",
            indexed_report.work, linear_report.work
        )
        .into());
    }
    // The narrow phase must have run on the same triangles either way: the
    // index only removes work from the pre-filter, never from the queries.
    if indexed_report.queries != linear_report.queries {
        return Err(format!(
            "the index changed the query count: {} vs {}",
            indexed_report.queries, linear_report.queries
        )
        .into());
    }
    Ok(())
}

/* ------------------------------------------------------------------------- */
/* Conservativeness: an exact-touching triangle on a brick edge is kept.      */
/* ------------------------------------------------------------------------- */

#[test]
fn a_triangle_touching_the_query_box_exactly_is_not_dropped(
) -> Result<(), Box<dyn std::error::Error>> {
    // The wall sits on `x = 0.5`, which is exactly a brick edge for 0.5 m
    // bricks, and both spheres' AABBs end exactly on that plane (`0.4 + 0.1`).
    // The f64 exact test is the arbiter of whether such a pair is tested at all;
    // the index must reproduce that verdict bit for bit, which only works
    // because the integer box is rounded outwards by `SDF_TERRAIN_INDEX_SLACK_UM`
    // before the brick range is derived.
    let positions = vec![
        // Wall at x = 0.5, wound so its geometric normal points towards -x.
        [0.5, -1.0, -1.0],
        [0.5, 1.0, -1.0],
        [0.5, 1.0, 1.0],
        [0.5, -1.0, 1.0],
        // Ground at y = 0, wound so its geometric normal points towards +y.
        [-1.0, 0.0, -1.0],
        [-1.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 0.0, -1.0],
    ];
    let indices = vec![[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]];
    let mut world = empty_world();
    let terrain = spawn_static(&mut world);
    // Exactly tangent to the wall: the AABB maximum is the plane itself.
    let tangent = spawn_sphere(&mut world, Vec3::new(0.4, 0.1, 0.0));
    // Two millimetres into the ground, with the same wall-touching AABB.
    let resting = spawn_sphere(&mut world, Vec3::new(0.4, 0.098, 0.0));
    let bodies = vec![
        SdfTerrainBody::new(tangent, sphere_shape()),
        SdfTerrainBody::new(resting, sphere_shape()),
    ];
    let mut batch = terrain_batch(terrain, &positions, &indices, bodies, wide_limits())?;
    let mut linear = Vec::new();
    let linear_report = batch.generate(&world, &mut linear)?;
    let _ = batch.enable_index(index_limits(500_000))?;
    let mut indexed = Vec::new();
    let indexed_report = batch.generate(&world, &mut indexed)?;

    if outcomes(&indexed_report) != outcomes(&linear_report) {
        return Err(format!(
            "the tangency case diverged: {:?} vs {:?}",
            outcomes(&indexed_report),
            outcomes(&linear_report)
        )
        .into());
    }
    if all_bits(&indexed) != all_bits(&linear) {
        return Err("the tangency case published different contacts".into());
    }
    // The wall pairs must have been tested: a body whose AABB only touches the
    // plane is the case an integer pre-filter can lose. Four triangles times two
    // bodies is the ceiling; the tangent sphere's ground pair may fall either
    // way because `0.1` is not exact in binary, so the floor is the wall pairs.
    if linear_report.queries < 2 {
        return Err(format!(
            "the exact test refused the touching wall: {} queries",
            linear_report.queries
        )
        .into());
    }
    if linear_report.queries > 2 * 4 {
        return Err("the fixture tested more pairs than it has".into());
    }
    // The resting body must still publish its ground contact with the terrain
    // normal, both directly and through the index.
    if indexed.is_empty() {
        return Err("the resting sphere published no contact".into());
    }
    // The projection sits on the shared edge of the two ground triangles, so the
    // dedupe pass folds them into a single manifold; only the normal matters here.
    let deep: Vec<&SdfTerrainContact> = linear
        .iter()
        .filter(|contact| contact.manifold().normal.y > 0.99)
        .collect();
    if deep.is_empty() {
        return Err("the resting sphere published no ground manifold".into());
    }
    Ok(())
}

/* ------------------------------------------------------------------------- */
/* Budgets: every field reduced by one must be rejected, and reject nothing.  */
/* ------------------------------------------------------------------------- */

#[test]
fn every_index_budget_reduced_by_one_is_rejected() -> Result<(), Box<dyn std::error::Error>> {
    let (positions, indices) = flat_ground(2.0);
    let build =
        |limits: SdfTerrainIndexLimits| -> Result<SdfTerrainIndexStats, SdfTerrainContactError> {
            let mut world = empty_world();
            let terrain = spawn_static(&mut world);
            let sphere = spawn_sphere(&mut world, Vec3::new(0.0, 0.12, 0.0));
            let bodies = vec![SdfTerrainBody::new(sphere, sphere_shape())];
            let mut batch = terrain_batch(terrain, &positions, &indices, bodies, wide_limits())?;
            batch.enable_index(limits)
        };

    let base = index_limits(500_000);
    let stats = build(base)?;
    if stats.cells == 0 || stats.entries == 0 || stats.bytes == 0 || stats.build_work == 0 {
        return Err(format!("the fixture index is degenerate: {stats:?}").into());
    }

    // A budget exactly at the observed value fits; one below it must not.
    let exact = [
        (
            "max_triangles",
            base.max_triangles,
            SdfTerrainIndexLimits {
                max_triangles: stats.triangles,
                ..base
            },
        ),
        (
            "max_cells",
            base.max_cells,
            SdfTerrainIndexLimits {
                max_cells: stats.cells,
                ..base
            },
        ),
        (
            "max_entries",
            base.max_entries,
            SdfTerrainIndexLimits {
                max_entries: stats.entries,
                ..base
            },
        ),
        (
            "max_bytes",
            base.max_bytes,
            SdfTerrainIndexLimits {
                max_bytes: stats.bytes,
                ..base
            },
        ),
        (
            "max_build_work",
            base.max_build_work,
            SdfTerrainIndexLimits {
                max_build_work: stats.build_work,
                ..base
            },
        ),
    ];
    for (field, _, exact_fit) in exact {
        if build(exact_fit).is_err() {
            return Err(format!("a budget at the observed {field} was rejected").into());
        }
    }

    let rejected: [(&str, SdfTerrainIndexLimits); 5] = [
        (
            "max_triangles",
            SdfTerrainIndexLimits {
                max_triangles: stats.triangles - 1,
                ..base
            },
        ),
        (
            "max_cells",
            SdfTerrainIndexLimits {
                max_cells: stats.cells - 1,
                ..base
            },
        ),
        (
            "max_entries",
            SdfTerrainIndexLimits {
                max_entries: stats.entries - 1,
                ..base
            },
        ),
        (
            "max_bytes",
            SdfTerrainIndexLimits {
                max_bytes: stats.bytes - 1,
                ..base
            },
        ),
        (
            "max_build_work",
            SdfTerrainIndexLimits {
                max_build_work: stats.build_work - 1,
                ..base
            },
        ),
    ];
    for (field, limits) in rejected {
        match build(limits) {
            Ok(report) => {
                return Err(format!("a {field} of one less was accepted: {report:?}").into());
            }
            Err(SdfTerrainContactError::InvalidIndexLimits { .. }) => {
                return Err(format!("a {field} of one less reported the wrong error").into());
            }
            Err(error) => {
                let expected = match field {
                    "max_triangles" => matches!(
                        error,
                        SdfTerrainContactError::IndexTriangleLimitExceeded { .. }
                    ),
                    "max_cells" => {
                        matches!(error, SdfTerrainContactError::IndexCellLimitExceeded { .. })
                    }
                    "max_entries" => {
                        matches!(
                            error,
                            SdfTerrainContactError::IndexEntryLimitExceeded { .. }
                        )
                    }
                    "max_bytes" => {
                        matches!(error, SdfTerrainContactError::IndexByteLimitExceeded { .. })
                    }
                    _ => matches!(
                        error,
                        SdfTerrainContactError::IndexBuildWorkLimitExceeded { .. }
                    ),
                };
                if !expected {
                    return Err(format!("a {field} of one less failed as {error:?}").into());
                }
            }
        }
    }

    // A non-positive field is a configuration error, not a capacity one.
    for limits in [
        SdfTerrainIndexLimits { cell_um: 0, ..base },
        SdfTerrainIndexLimits {
            max_query_cells: 0,
            ..base
        },
        SdfTerrainIndexLimits {
            max_query_candidates: 0,
            ..base
        },
    ] {
        if !matches!(
            build(limits),
            Err(SdfTerrainContactError::InvalidIndexLimits { .. })
        ) {
            return Err("a non-positive budget field was accepted".into());
        }
    }

    // A triangle outside the packable coordinate range cannot be indexed, and
    // the build must say so instead of silently dropping it.
    if !matches!(
        build(SdfTerrainIndexLimits { cell_um: 1, ..base }),
        Err(SdfTerrainContactError::IndexCoordinateOutOfRange { .. })
    ) {
        return Err("a triangle outside the coordinate range was accepted".into());
    }
    Ok(())
}

#[test]
fn a_rejected_index_build_leaves_the_batch_untouched() -> Result<(), Box<dyn std::error::Error>> {
    let (positions, indices) = flat_ground(2.0);
    let mut world = empty_world();
    let terrain = spawn_static(&mut world);
    let sphere = spawn_sphere(&mut world, Vec3::new(0.0, 0.12, 0.0));
    let bodies = vec![SdfTerrainBody::new(sphere, sphere_shape())];
    let mut batch = terrain_batch(terrain, &positions, &indices, bodies, wide_limits())?;
    if batch.index_stats().is_some() {
        return Err("a fresh batch already carries an index".into());
    }
    let rejected = batch.enable_index(SdfTerrainIndexLimits {
        max_cells: 0,
        ..index_limits(500_000)
    });
    if rejected.is_ok() {
        return Err("a rejected build was accepted".into());
    }
    if batch.index_stats().is_some() {
        return Err("a rejected build installed an index".into());
    }
    let good = batch.enable_index(index_limits(500_000))?;
    // A second, failing build must leave the working index in place.
    let rejected = batch.enable_index(SdfTerrainIndexLimits {
        max_bytes: 1,
        ..index_limits(500_000)
    });
    if rejected.is_ok() {
        return Err("a rejected rebuild was accepted".into());
    }
    if batch.index_stats() != Some(good) {
        return Err("a rejected rebuild replaced the installed index".into());
    }
    batch.disable_index();
    if batch.index_stats().is_some() {
        return Err("disabling the index left it installed".into());
    }
    Ok(())
}

#[test]
fn a_query_that_outgrows_its_budget_rejects_before_publishing(
) -> Result<(), Box<dyn std::error::Error>> {
    let (positions, indices) = flat_ground(2.0);
    let mut world = empty_world();
    let terrain = spawn_static(&mut world);
    let sphere = spawn_sphere(&mut world, Vec3::new(0.0, 0.12, 0.0));
    let bodies = vec![SdfTerrainBody::new(sphere, sphere_shape())];
    for (label, limits, expected) in [
        (
            "max_query_cells",
            SdfTerrainIndexLimits {
                max_query_cells: 1,
                ..index_limits(500_000)
            },
            SdfTerrainContactError::IndexQueryCellLimitExceeded {
                required: 2,
                limit: 1,
            },
        ),
        (
            "max_query_candidates",
            SdfTerrainIndexLimits {
                max_query_candidates: 1,
                ..index_limits(500_000)
            },
            SdfTerrainContactError::IndexCandidateLimitExceeded {
                required: 2,
                limit: 1,
            },
        ),
    ] {
        let mut batch =
            terrain_batch(terrain, &positions, &indices, bodies.clone(), wide_limits())?;
        let _ = batch.enable_index(limits)?;
        let mut output = Vec::new();
        let error = batch
            .generate(&world, &mut output)
            .err()
            .ok_or_else(|| format!("a {label} of one was enough"))?;
        if core::mem::discriminant(&error) != core::mem::discriminant(&expected) {
            return Err(format!("a {label} of one failed as {error:?}").into());
        }
        if !output.is_empty() {
            return Err(format!("a rejected {label} published {} contacts", output.len()).into());
        }
    }
    let _ = &mut world;
    Ok(())
}

/* ------------------------------------------------------------------------- */
/* Determinism.                                                              */
/* ------------------------------------------------------------------------- */

#[test]
fn the_indexed_path_is_bitwise_stable_across_two_runs() -> Result<(), Box<dyn std::error::Error>> {
    let scene = grid_scene(12, 2.0);
    let mut batch = scene.batch(wide_limits())?;
    let _ = batch.enable_index(index_limits(500_000))?;
    let mut first = Vec::new();
    let first_report = batch.generate(&scene.world, &mut first)?;
    let mut second = Vec::new();
    let second_report = batch.generate(&scene.world, &mut second)?;
    if all_bits(&first) != all_bits(&second) {
        return Err("two indexed runs disagreed".into());
    }
    if first_report != second_report {
        return Err("two indexed runs reported differently".into());
    }
    Ok(())
}

#[test]
fn a_coarse_brick_still_matches_the_linear_scan() -> Result<(), Box<dyn std::error::Error>> {
    // A hundred-metre brick swallows the whole fixture: the index degenerates to
    // "offer everything" and must not change a bit. This pins the degenerate
    // grid path, where every triangle shares one or two bricks.
    let scene = grid_scene(6, 2.0);
    let mut batch = scene.batch(wide_limits())?;
    let mut linear = Vec::new();
    let linear_report = batch.generate(&scene.world, &mut linear)?;
    let stats = batch.enable_index(index_limits(SDF_TERRAIN_INDEX_CELL_UM * 100))?;
    let mut indexed = Vec::new();
    let indexed_report = batch.generate(&scene.world, &mut indexed)?;
    if stats.cells > 8 || stats.entries > 8 * stats.triangles {
        return Err(format!("a hundred-metre brick produced {stats:?}").into());
    }
    if all_bits(&indexed) != all_bits(&linear)
        || outcomes(&indexed_report) != outcomes(&linear_report)
    {
        return Err("a coarse-brick index changed the output".into());
    }
    if indexed_report.index_candidates < linear_report.triangles_tested / 2 {
        return Err(format!(
            "a coarse brick offered only {} of {} triangles",
            indexed_report.index_candidates, linear_report.triangles_tested
        )
        .into());
    }
    if indexed_report.index_cells < indexed_report.bodies - 1 {
        return Err("a coarse-brick index opened too few bricks".into());
    }
    Ok(())
}

/* ------------------------------------------------------------------------- */
/* Cost: the real numbers the index is supposed to move.                     */
/* ------------------------------------------------------------------------- */

/// The measured cost of one path over the same soup.
struct PathCost {
    /// Triangles the pre-filter charged, one unit each.
    scanned: usize,
    /// Triangles that survived the pre-filter and reached the narrow phase.
    tested: usize,
    /// Work units the batch charged.
    work: usize,
    /// Candidates the index offered (`0` on the linear path).
    candidates: usize,
    /// Bricks the query opened (`0` on the linear path).
    cells: usize,
    /// Best wall-clock time over the repetitions, in microseconds.
    micros: u128,
}

/// Ten samples of the same batch's `generate`, sorted fastest first.
///
/// The batch is reused so the samples measure the pre-filter, not the first
/// allocation of its scratch buffers.
fn samples(
    batch: &mut SdfTerrainContactBatch,
    world: &PhysicsWorld,
) -> Result<(SdfTerrainBatchReportFields, Vec<u128>), Box<dyn std::error::Error>> {
    let mut times = Vec::with_capacity(10);
    let mut fields = None;
    let mut output = Vec::new();
    for _ in 0..10 {
        output.clear();
        let started = std::time::Instant::now();
        let report = batch.generate(world, &mut output)?;
        times.push(started.elapsed().as_micros());
        fields = Some(SdfTerrainBatchReportFields::from(&report));
    }
    times.sort_unstable();
    let fields = fields.ok_or("the measurement ran no repetition")?;
    Ok((fields, times))
}

/// The report fields the cost comparison reads, so the closure above can hand
/// them out without keeping a borrow of the batch alive.
struct SdfTerrainBatchReportFields {
    triangles: usize,
    bodies: usize,
    triangles_tested: usize,
    work: usize,
    index_candidates: usize,
    index_cells: usize,
}

impl From<&prism_world_physics_bridge::SdfTerrainBatchReport> for SdfTerrainBatchReportFields {
    fn from(report: &prism_world_physics_bridge::SdfTerrainBatchReport) -> Self {
        Self {
            triangles: report.triangles,
            bodies: report.bodies,
            triangles_tested: report.triangles_tested,
            work: report.work,
            index_candidates: report.index_candidates,
            index_cells: report.index_cells,
        }
    }
}

#[test]
fn index_cost_is_measured_against_the_linear_scan() -> Result<(), Box<dyn std::error::Error>> {
    // A small and a large terrain: the index has to pay for its own query, so the
    // numbers are reported at both scales instead of only where it flatters it.
    for (cells, size) in [(64usize, 4.0f32), (256, 4.0)] {
        profile_cost(cells, size)?;
    }
    Ok(())
}

/// Measures one terrain size and reports the linear and indexed cost.
fn profile_cost(cells: usize, size: f32) -> Result<(), Box<dyn std::error::Error>> {
    // `cells x cells` quads, which is two triangles each: the regime the index
    // exists for is a triangle set far larger than a query body can reach.
    let scene = grid_scene(cells, size);
    let triangles = 2 * cells * cells;
    let limits = SdfTerrainBatchLimits::new(
        16,
        triangles,
        4,
        1 << 16,
        1 << 22,
        3 * triangles,
        3 * triangles + (1 << 20),
    );

    // The box body carries the conservative diagonal margin, so its query AABB
    // spans several bricks; give the query counters room and let the numbers show
    // what that costs.
    let query_limits = SdfTerrainIndexLimits::new(
        500_000,
        triangles,
        1 << 22,
        8 * triangles,
        64 << 20,
        1 << 26,
        1 << 18,
        1 << 18,
    );
    let mut batch = scene.batch(limits)?;
    // Warm both paths once so the samples never pay for scratch growth.
    let mut warm = Vec::new();
    let _ = batch.generate(&scene.world, &mut warm)?;
    let stats = batch.enable_index(query_limits)?;
    let _ = batch.generate(&scene.world, &mut warm)?;
    batch.disable_index();

    let (linear_fields, linear_times) = samples(&mut batch, &scene.world)?;
    let stats_again = batch.enable_index(query_limits)?;
    if stats_again != stats {
        return Err("rebuilding the index changed its shape".into());
    }
    let (indexed_fields, indexed_times) = samples(&mut batch, &scene.world)?;
    batch.disable_index();

    let linear = PathCost {
        scanned: linear_fields.triangles * linear_fields.bodies,
        tested: linear_fields.triangles_tested,
        work: linear_fields.work,
        candidates: 0,
        cells: 0,
        micros: linear_times[0],
    };
    let indexed = PathCost {
        scanned: indexed_fields.index_candidates,
        tested: indexed_fields.triangles_tested,
        work: indexed_fields.work,
        candidates: indexed_fields.index_candidates,
        cells: indexed_fields.index_cells,
        micros: indexed_times[0],
    };

    println!(
        "index cost: triangles {} | bricks {} | entries {} | bytes {} | cell {} um",
        stats.triangles, stats.cells, stats.entries, stats.bytes, stats.cell_um
    );
    println!(
        "linear scan: pairs charged {} | narrow-phase {} | work {} | best {:?} us",
        linear.scanned, linear.tested, linear.work, linear.micros
    );
    println!(
        "indexed scan: pairs offered {} | bricks opened {} | narrow-phase {} | work {} | best {:?} us",
        indexed.candidates, indexed.cells, indexed.tested, indexed.work, indexed.micros
    );
    println!(
        "ratio: pairs offered {}x fewer, work {}x fewer",
        linear.scanned / indexed.candidates.max(1),
        linear.work / indexed.work.max(1)
    );
    println!("linear samples {linear_times:?}");
    println!("indexed samples {indexed_times:?}");

    // The narrow phase must be untouched by the pre-filter, so the indexed path
    // reaches exactly the same triangles and publishes the same accounting.
    assert_eq!(
        indexed.tested, linear.tested,
        "the index changed the survivors"
    );
    assert!(
        indexed.candidates * 8 < linear.scanned,
        "the index offered {} candidates against a scan of {}",
        indexed.candidates,
        linear.scanned
    );
    assert!(
        indexed.work * 4 < linear.work,
        "the index charged {} work against {}",
        indexed.work,
        linear.work
    );
    Ok(())
}
