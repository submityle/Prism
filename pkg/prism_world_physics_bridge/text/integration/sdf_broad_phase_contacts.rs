//! End-to-end soundness of the SDF broad phase against the real narrow phase.
//!
//! The scene is the analytic half-space used by the contact-cache tests: seven
//! 200 mm brick rows whose sample value is the lattice `y`, so the zero plane is
//! `y = 0` and one millimetre of world space is one millimetre of distance.
//!
//! Two properties are proven here:
//!
//! 1. A sphere whose broad-phase candidate set is empty contributes no manifold
//!    to a full batch, so culling it cannot change the manifold set.
//! 2. The documented `padding_mm` contract is necessary: a sphere centre close
//!    to a brick seam reads a lattice point in the *next* brick, which an
//!    unpadded query box does not cover.

use core::mem::size_of;

use glam::Vec3;
use prism_physics_core::{
    BodyDesc, BodyHandle, ContactManifold, MassProperties, PhysicsMaterial, PhysicsWorld,
    WorldConfig,
};
use prism_world_physics_bridge::{
    SdfBroadPhase, SdfBroadPhaseCell, SdfBroadPhaseConfig, SdfBroadPhaseLimits,
    SdfBroadPhaseSphere, SdfPhysicsBridgeBudget, SdfPhysicsSnapshot, SdfSphereBatchLimits,
    SdfSphereBody, SdfSphereContactBatch, WorldSdfPhysicsBridge, WorldSdfSnapshot,
    WorldSdfTransform,
};
use prism_world_residency::{BrickCoord, SdfQueryResult, SparseSdfBrickGrid};

const RADIUS_MM: u32 = 100;
/// One mip-0 voxel: the trilinear bracket is at most this far from the centre.
const PADDING_MM: u32 = 100;
/// Brick edge: `brick_size 2 x voxel 100 mm`.
const BRICK_EDGE_MM: i64 = 200;
const ROWS: i64 = 7;
const GRID_EDGE_MM: u32 = 256;

const UNIT_MASS: MassProperties = MassProperties {
    inv_mass: 1.0,
    inv_inertia: Vec3::ZERO,
};

fn snapshot_with_rows(rows: i64) -> SdfPhysicsSnapshot {
    let mut grid = SparseSdfBrickGrid::new(2, 1).expect("grid");
    for brick_y in 0..rows {
        let edge = i64::from(grid.brick_size());
        let mut samples = Vec::new();
        for _z in 0..edge {
            for y in 0..edge {
                for _x in 0..edge {
                    let lattice_y = brick_y * edge + y;
                    samples.push(i16::try_from(lattice_y).expect("field fits i16"));
                }
            }
        }
        let coord = i32::try_from(brick_y).expect("brick row");
        grid.insert_brick(BrickCoord::new(0, coord, 0, 0), samples)
            .expect("brick");
    }
    let transform = WorldSdfTransform::new([0, 0, 0], 100, 100).expect("transform");
    let rows = u64::try_from(rows).expect("row count");
    WorldSdfPhysicsBridge::new(SdfPhysicsBridgeBudget::new(32, 1024, 65_536).expect("budget"))
        .stage(WorldSdfSnapshot::new(transform, rows, grid))
        .expect("snapshot")
}

/// Resident cells of the brick rows, one cell per brick.
fn brick_cells(rows: i64) -> Vec<SdfBroadPhaseCell> {
    (0..rows)
        .map(|row| {
            let min_y = row * BRICK_EDGE_MM;
            SdfBroadPhaseCell::new(
                u32::try_from(row).expect("row id"),
                BrickCoord::new(0, i32::try_from(row).expect("row coord"), 0, 0),
                [0, min_y, 0],
                [
                    BRICK_EDGE_MM - 1,
                    min_y + BRICK_EDGE_MM - 1,
                    BRICK_EDGE_MM - 1,
                ],
            )
        })
        .collect()
}

fn broad_phase(cells: &[SdfBroadPhaseCell]) -> SdfBroadPhase {
    let mut phase = SdfBroadPhase::new(
        SdfBroadPhaseConfig::new(GRID_EDGE_MM),
        SdfBroadPhaseLimits::new(16, 64, 8, 1 << 14, 1 << 18),
    )
    .expect("broad phase");
    phase.update(cells).expect("update");
    phase
}

/// World-space position to SDF millimetres, mirroring the batch conversion.
fn center_mm(position: Vec3) -> [i64; 3] {
    std::array::from_fn(|axis| (f64::from(position[axis]) * 1_000.0).round() as i64)
}

fn batch_for(
    spheres: Vec<SdfSphereBody>,
    world_body: BodyHandle,
    world: &PhysicsWorld,
    snapshot: &SdfPhysicsSnapshot,
) -> (
    Vec<ContactManifold>,
    prism_world_physics_bridge::SdfSphereBatchReport,
) {
    let limits = SdfSphereBatchLimits::new(8, 8, 8, 8 * size_of::<ContactManifold>());
    let mut batch =
        SdfSphereContactBatch::new(spheres, world_body, [0, 0, 0], 0, limits).expect("batch");
    let mut manifolds = Vec::new();
    let report = batch
        .generate(snapshot, world, &mut manifolds)
        .expect("generated");
    (manifolds, report)
}

#[test]
fn culled_spheres_contribute_no_manifolds() {
    let snapshot = snapshot_with_rows(ROWS);
    let mut world = PhysicsWorld::new(WorldConfig::with_gravity(Vec3::new(0.0, -9.81, 0.0)));
    let world_body =
        world.spawn(BodyDesc::static_at(Vec3::ZERO).with_material(PhysicsMaterial::DEFAULT));
    // A rests on the half-space, B sits outside the resident brick column.
    let resting = world.spawn(
        BodyDesc::dynamic_at(Vec3::new(0.0, 0.09, 0.0))
            .with_mass_properties(UNIT_MASS)
            .with_material(PhysicsMaterial::DEFAULT),
    );
    let outside = world.spawn(
        BodyDesc::dynamic_at(Vec3::new(1.0, 0.5, 0.0))
            .with_mass_properties(UNIT_MASS)
            .with_material(PhysicsMaterial::DEFAULT),
    );

    let spheres = vec![
        SdfSphereBody {
            body: resting,
            radius_mm: RADIUS_MM,
        },
        SdfSphereBody {
            body: outside,
            radius_mm: RADIUS_MM,
        },
    ];
    let (full, full_report) = batch_for(spheres.clone(), world_body, &world, &snapshot);
    assert_eq!(full.len(), 1);
    assert_eq!(full_report.contacts, 1);
    assert_eq!(full[0].body_b, resting);

    let mut phase = broad_phase(&brick_cells(ROWS));
    let queries = [
        SdfBroadPhaseSphere::new(0, center_mm(Vec3::new(0.0, 0.09, 0.0)), RADIUS_MM)
            .padded(PADDING_MM),
        SdfBroadPhaseSphere::new(1, center_mm(Vec3::new(1.0, 0.5, 0.0)), RADIUS_MM)
            .padded(PADDING_MM),
    ];
    let candidates = phase.query(&queries).expect("query").to_vec();
    // The resting sphere reaches the seam between brick row 0 and row 1 (the
    // padded box spans -110..290 mm), the outside sphere reaches nothing.
    assert!(candidates.iter().any(|candidate| candidate.sphere == 0));
    assert!(phase.candidates_for(1).is_empty());

    // Consume the candidates the documented way: skip whole spheres whose set
    // is empty, keep the original ordinal, and run the unchanged narrow phase.
    let mut filtered = Vec::new();
    for query in queries {
        if phase.candidates_for(query.sphere).is_empty() {
            continue;
        }
        let (manifolds, _) = batch_for(
            vec![SdfSphereBody {
                body: spheres[query.sphere as usize].body,
                radius_mm: RADIUS_MM,
            }],
            world_body,
            &world,
            &snapshot,
        );
        filtered.extend(manifolds);
    }
    assert_eq!(filtered, full);
}

#[test]
fn unpadded_query_misses_the_bracket_brick_at_a_seam() {
    let full_snapshot = snapshot_with_rows(ROWS);
    let partial_snapshot = snapshot_with_rows(1);
    let query = [0, 195, 0];
    // The centre's trilinear bracket is y = 100 and y = 200; the second lattice
    // point lives in brick row 1.
    let complete = full_snapshot
        .sphere_contact_manifold(
            BodyHandle::INVALID,
            BodyHandle::INVALID,
            query,
            [0, 0, 0],
            4,
            0,
        )
        .expect("query");
    let missing = partial_snapshot
        .sphere_contact_manifold(
            BodyHandle::INVALID,
            BodyHandle::INVALID,
            query,
            [0, 0, 0],
            4,
            0,
        )
        .expect("query");
    assert!(matches!(complete, SdfQueryResult::Value(_)));
    assert_eq!(missing, SdfQueryResult::Unknown);

    // The same distinction appears in the candidate set: without padding the
    // seam brick is not reported, with one voxel of padding it is.
    let cells = brick_cells(ROWS);
    let mut phase = broad_phase(&cells);
    let unpadded = [SdfBroadPhaseSphere::new(0, query, 4)];
    let without = phase.query(&unpadded).expect("query").to_vec();
    assert_eq!(
        without
            .iter()
            .map(|candidate| candidate.cell)
            .collect::<Vec<_>>(),
        vec![0]
    );
    let padded = [SdfBroadPhaseSphere::new(0, query, 4).padded(PADDING_MM)];
    let with = phase.query(&padded).expect("query").to_vec();
    assert_eq!(
        with.iter()
            .map(|candidate| candidate.cell)
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
}
