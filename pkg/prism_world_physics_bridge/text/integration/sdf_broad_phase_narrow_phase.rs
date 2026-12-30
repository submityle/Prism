//! Narrow-phase cell-loop culling: the broad-phase gate must not change a bit.
//!
//! The scene is the analytic SDF half-space the contact-cache tests use
//! (`distance_mm = lattice_y`, brick size 2 x voxel 100 mm, so the zero plane is
//! `y = 0` and one millimetre of world space is one millimetre of distance).
//!
//! Three invariants are proven here:
//!
//! 1. Candidate-gated generation over resident cells is *bit-identical* to the
//!    exhaustive sphere-by-cell sweep and to the plain per-sphere path. The gate
//!    selects bricks, never a different interpolation, point, or order.
//! 2. The gate fails closed. A candidate set that does not cover a brick the
//!    trilinear bracket reads raises `BroadPhaseCandidateMissing`; it never
//!    silently drops the contact. Stale sphere counts, stale brick counts, and
//!    mismatched cell bounds are rejected before any sampling happens.
//! 3. The gate is a real saving, counted in narrow-phase brick visits: at
//!    1600 cells x 512 spheres the admitted path visits a small fraction of the
//!    819200 exhaustive probes while emitting the identical manifolds.

use core::mem::size_of;

use glam::Vec3;
use prism_physics_core::{
    BodyDesc, BodyHandle, ContactManifold, MassProperties, PhysicsMaterial, PhysicsWorld,
    WorldConfig,
};
use prism_world_physics_bridge::{
    SdfBroadPhase, SdfBroadPhaseCell, SdfBroadPhaseConfig, SdfBroadPhaseGenerateReport,
    SdfBroadPhaseLimits, SdfBroadPhaseSphere, SdfContactCache, SdfContactCacheError,
    SdfContactCacheLimits, SdfContactMaterial, SdfContactSolverConfig, SdfPhysicsBridgeBudget,
    SdfPhysicsSnapshot, SdfSphereBatchLimits, SdfSphereBody, SdfSphereContactBatch,
    WorldSdfPhysicsBridge, WorldSdfSnapshot, WorldSdfTransform,
};
use prism_world_residency::{BrickCoord, SparseSdfBrickGrid};

/// Voxel edge: one mip-0 sample per 100 mm.
const VOXEL_MM: u32 = 100;
/// Brick edge: `brick_size 2 x voxel 100 mm`.
const BRICK_EDGE_MM: i64 = 200;
/// One mip-0 voxel of padding, the documented soundness requirement.
const PADDING_MM: u32 = 100;

const UNIT_MASS: MassProperties = MassProperties {
    inv_mass: 1.0,
    inv_inertia: Vec3::ZERO,
};

/// A resident brick block plus the one-cell-per-brick broad-phase input.
struct Scene {
    snapshot: SdfPhysicsSnapshot,
    cells: Vec<SdfBroadPhaseCell>,
}

/// Builds `columns x rows x layers` resident bricks of the analytic half-space.
fn scene(columns: i32, rows: i32, layers: i32) -> Scene {
    let mut grid = SparseSdfBrickGrid::new(2, 1).expect("grid");
    let edge = i64::from(grid.brick_size());
    let mut cells = Vec::new();
    for layer in 0..layers {
        for row in 0..rows {
            for column in 0..columns {
                let mut samples = Vec::new();
                for _z in 0..edge {
                    for y in 0..edge {
                        for _x in 0..edge {
                            let lattice_y = i64::from(row) * edge + y;
                            samples.push(i16::try_from(lattice_y).expect("field fits i16"));
                        }
                    }
                }
                grid.insert_brick(BrickCoord::new(column, row, layer, 0), samples)
                    .expect("brick");
                let min = [
                    i64::from(column) * BRICK_EDGE_MM,
                    i64::from(row) * BRICK_EDGE_MM,
                    i64::from(layer) * BRICK_EDGE_MM,
                ];
                cells.push(SdfBroadPhaseCell::new(
                    u32::try_from(cells.len()).expect("cell id"),
                    BrickCoord::new(column, row, layer, 0),
                    min,
                    [
                        min[0] + BRICK_EDGE_MM - 1,
                        min[1] + BRICK_EDGE_MM - 1,
                        min[2] + BRICK_EDGE_MM - 1,
                    ],
                ));
            }
        }
    }
    let bricks = cells.len();
    let transform = WorldSdfTransform::new([0, 0, 0], VOXEL_MM, VOXEL_MM).expect("transform");
    let revision = u64::try_from(bricks).expect("revision");
    let snapshot = WorldSdfPhysicsBridge::new(
        SdfPhysicsBridgeBudget::new(4_096, 65_536, 1 << 23).expect("budget"),
    )
    .stage(WorldSdfSnapshot::new(transform, revision, grid))
    .expect("snapshot");
    Scene { snapshot, cells }
}

/// Creates a broad phase over `cells` with room for a 4000 mm wide scene.
fn broad_phase(cells: &[SdfBroadPhaseCell]) -> SdfBroadPhase {
    let mut phase = SdfBroadPhase::new(
        SdfBroadPhaseConfig::new(512),
        SdfBroadPhaseLimits::new(4_096, 4_096, 256, 1 << 20, 1 << 22),
    )
    .expect("broad phase");
    phase.update(cells).expect("update");
    phase
}

fn empty_world() -> PhysicsWorld {
    PhysicsWorld::new(WorldConfig::with_gravity(Vec3::ZERO))
}

fn static_body(world: &mut PhysicsWorld) -> BodyHandle {
    world.spawn(BodyDesc::static_at(Vec3::ZERO).with_material(PhysicsMaterial::DEFAULT))
}

fn dynamic_body(world: &mut PhysicsWorld, position: Vec3) -> BodyHandle {
    world.spawn(
        BodyDesc::dynamic_at(position)
            .with_mass_properties(UNIT_MASS)
            .with_material(PhysicsMaterial::DEFAULT),
    )
}

/// World-space position to SDF millimetres, mirroring the batch conversion.
fn center_mm(position: Vec3) -> [i64; 3] {
    std::array::from_fn(|axis| (f64::from(position[axis]) * 1_000.0).round() as i64)
}

fn make_batch(spheres: &[(BodyHandle, u32)], world_body: BodyHandle) -> SdfSphereContactBatch {
    let spheres: Vec<SdfSphereBody> = spheres
        .iter()
        .map(|&(body, radius_mm)| SdfSphereBody { body, radius_mm })
        .collect();
    let count = spheres
        .len()
        .saturating_mul(size_of::<ContactManifold>())
        .max(1);
    let limits = SdfSphereBatchLimits::new(
        spheres.len().max(1),
        spheres.len().max(1),
        spheres.len().max(1),
        count,
    );
    SdfSphereContactBatch::new(spheres, world_body, [0, 0, 0], 0, limits).expect("batch")
}

/// Broad-phase queries for exactly the batch's spheres, in batch ordinal order.
fn queries(
    batch: &SdfSphereContactBatch,
    world: &PhysicsWorld,
    padding_mm: u32,
) -> Vec<SdfBroadPhaseSphere> {
    batch
        .spheres()
        .iter()
        .enumerate()
        .map(|(ordinal, sphere)| {
            let position = world.bodies.position(sphere.body).expect("position");
            SdfBroadPhaseSphere::new(
                u32::try_from(ordinal).expect("ordinal"),
                center_mm(position),
                sphere.radius_mm,
            )
            .padded(padding_mm)
        })
        .collect()
}

fn make_cache() -> SdfContactCache {
    SdfContactCache::new(
        SdfContactCacheLimits::new(4_096, 4_096, 2, 8),
        SdfContactSolverConfig::default(),
        SdfContactMaterial::default(),
    )
    .expect("cache")
}

/// Runs the plain per-sphere narrow phase and returns the cached manifolds.
fn plain(
    batch: &mut SdfSphereContactBatch,
    snapshot: &SdfPhysicsSnapshot,
    world: &PhysicsWorld,
) -> (Vec<ContactManifold>, usize) {
    let mut cache = make_cache();
    cache.begin_tick().expect("tick");
    let report = cache.generate(batch, snapshot, world).expect("generate");
    (cache.manifolds().to_vec(), report.contacts)
}

/// Runs the exhaustive sphere-by-cell sweep and returns the cached manifolds.
fn exhaustive(
    phase: &SdfBroadPhase,
    batch: &SdfSphereContactBatch,
    snapshot: &SdfPhysicsSnapshot,
    world: &PhysicsWorld,
) -> (Vec<ContactManifold>, SdfBroadPhaseGenerateReport) {
    let mut cache = make_cache();
    cache.begin_tick().expect("tick");
    let report = cache
        .generate_exhaustive_cells(phase, batch, snapshot, world)
        .expect("exhaustive");
    (cache.manifolds().to_vec(), report)
}

/// Runs the candidate-gated path and returns the cached manifolds.
fn admitted(
    phase: &SdfBroadPhase,
    batch: &SdfSphereContactBatch,
    snapshot: &SdfPhysicsSnapshot,
    world: &PhysicsWorld,
) -> (Vec<ContactManifold>, SdfBroadPhaseGenerateReport) {
    let mut cache = make_cache();
    cache.begin_tick().expect("tick");
    let report = cache
        .generate_with_broad_phase(phase, batch, snapshot, world)
        .expect("admitted");
    (cache.manifolds().to_vec(), report)
}

/// Asserts two manifold lists agree on the exact bit pattern of every value.
///
/// `PartialEq` on `f32` would treat `-0.0 == 0.0` and would be blind to
/// payload-level differences, so every float is compared through `to_bits`.
fn assert_bit_identical(left: &[ContactManifold], right: &[ContactManifold], context: &str) {
    assert_eq!(left.len(), right.len(), "{context}: manifold count");
    for (index, (a, b)) in left.iter().zip(right).enumerate() {
        assert_eq!(a.body_a, b.body_a, "{context}: manifold {index} body_a");
        assert_eq!(a.body_b, b.body_b, "{context}: manifold {index} body_b");
        assert_eq!(
            a.child_indices, b.child_indices,
            "{context}: manifold {index} child indices"
        );
        assert_eq!(
            a.leaf_materials, b.leaf_materials,
            "{context}: manifold {index} leaf materials"
        );
        assert_eq!(
            a.leaf_self_collision, b.leaf_self_collision,
            "{context}: manifold {index} leaf self collision"
        );
        assert_eq!(
            a.normal.to_array().map(f32::to_bits),
            b.normal.to_array().map(f32::to_bits),
            "{context}: manifold {index} normal"
        );
        assert_eq!(a.len(), b.len(), "{context}: manifold {index} point count");
        for (slot, (p, q)) in a.points().iter().zip(b.points()).enumerate() {
            assert_eq!(
                p.point_a.to_array().map(f32::to_bits),
                q.point_a.to_array().map(f32::to_bits),
                "{context}: manifold {index} point {slot} witness a"
            );
            assert_eq!(
                p.point_b.to_array().map(f32::to_bits),
                q.point_b.to_array().map(f32::to_bits),
                "{context}: manifold {index} point {slot} witness b"
            );
            assert_eq!(
                p.penetration.to_bits(),
                q.penetration.to_bits(),
                "{context}: manifold {index} point {slot} penetration"
            );
        }
    }
}

#[test]
fn admitted_path_is_bit_identical_to_the_plain_path() {
    let scene = scene(1, 7, 1);
    let mut world = empty_world();
    let world_body = static_body(&mut world);
    // Heights sweep the bracket across brick seams; 2.0 m leaves the resident
    // field entirely, which the plain path reports as unknown.
    let heights = [
        0.0_f32, 0.045, 0.095, 0.135, 0.190, 0.199, 0.200, 0.35, 0.62, 1.35, 2.0,
    ];
    let spheres: Vec<(BodyHandle, u32)> = heights
        .iter()
        .map(|&height| (dynamic_body(&mut world, Vec3::new(0.0, height, 0.0)), 100))
        .collect();

    let mut plain_batch = make_batch(&spheres, world_body);
    let (plain_manifolds, plain_contacts) = plain(&mut plain_batch, &scene.snapshot, &world);

    let mut phase = broad_phase(&scene.cells);
    let queries = queries(&plain_batch, &world, PADDING_MM);
    phase.query(&queries).expect("query");
    let (admitted_manifolds, report) = admitted(&phase, &plain_batch, &scene.snapshot, &world);

    assert!(
        plain_contacts > 0,
        "the scene must produce real contacts, otherwise equality is vacuous"
    );
    assert_bit_identical(&plain_manifolds, &admitted_manifolds, "plain vs admitted");
    assert_eq!(
        report.generate.contacts, plain_contacts,
        "admitted report must count the same contacts"
    );
    assert_eq!(
        report.spheres,
        heights.len(),
        "every batch sphere is accounted for"
    );
    assert_eq!(
        report.spheres_unknown + report.spheres_skipped + report.spheres_admitted,
        heights.len(),
        "each sphere is admitted, skipped, or unknown"
    );
}

#[test]
fn candidate_gate_matches_the_exhaustive_cell_sweep() {
    let scene = scene(1, 7, 1);
    let mut world = empty_world();
    let world_body = static_body(&mut world);
    let heights = [0.0_f32, 0.045, 0.135, 0.199, 0.200, 0.35, 1.35];
    let spheres: Vec<(BodyHandle, u32)> = heights
        .iter()
        .map(|&height| (dynamic_body(&mut world, Vec3::new(0.0, height, 0.0)), 100))
        .collect();
    let subject = make_batch(&spheres, world_body);

    let mut phase = broad_phase(&scene.cells);
    phase
        .query(&queries(&subject, &world, PADDING_MM))
        .expect("query");

    let (exhaustive_manifolds, exhaustive_report) =
        exhaustive(&phase, &subject, &scene.snapshot, &world);
    let (admitted_manifolds, admitted_report) = admitted(&phase, &subject, &scene.snapshot, &world);

    assert_bit_identical(
        &exhaustive_manifolds,
        &admitted_manifolds,
        "exhaustive vs admitted",
    );
    assert_eq!(
        exhaustive_report.cell_probes,
        scene.cells.len() * spheres.len(),
        "the exhaustive sweep visits every cell for every sphere"
    );
    assert_eq!(
        exhaustive_report.candidates, exhaustive_report.cell_probes,
        "the exhaustive sweep admits every pair it probes"
    );
    assert!(
        admitted_report.cell_probes < exhaustive_report.cell_probes,
        "the gate must visit fewer bricks than the full cross product"
    );
    assert_eq!(
        admitted_report.cell_probes, admitted_report.candidates,
        "each admitted pair is probed exactly once"
    );
}

#[test]
fn under_padded_candidate_set_fails_closed_at_a_seam() {
    let scene = scene(1, 7, 1);
    let mut world = empty_world();
    let world_body = static_body(&mut world);
    // A 4 mm sphere at y = 195 mm is separated from the half-space, but its
    // trilinear bracket still reads the lattice points at y = 100 and y = 200;
    // the second one lives in brick row 1.
    let body = dynamic_body(&mut world, Vec3::new(0.0, 0.195, 0.0));
    let spheres = [(body, 4_u32)];
    let batch = make_batch(&spheres, world_body);

    let mut plain_batch = make_batch(&spheres, world_body);
    let (separated, _) = plain(&mut plain_batch, &scene.snapshot, &world);
    assert!(
        separated.is_empty(),
        "the plain path already reports the seam sphere as separated"
    );

    let mut phase = broad_phase(&scene.cells);
    let unpadded = queries(&batch, &world, 0);
    let candidates = phase.query(&unpadded).expect("query").to_vec();
    assert_eq!(
        candidates
            .iter()
            .map(|candidate| candidate.cell)
            .collect::<Vec<_>>(),
        vec![0],
        "without padding the seam brick is not a candidate"
    );

    let mut cache = make_cache();
    cache.begin_tick().expect("tick");
    let error = cache
        .generate_with_broad_phase(&phase, &batch, &scene.snapshot, &world)
        .expect_err("an under-covering candidate set must fail closed");
    assert!(
        matches!(
            error,
            SdfContactCacheError::BroadPhaseCandidateMissing { .. }
        ),
        "expected BroadPhaseCandidateMissing, got {error:?}"
    );
    if let SdfContactCacheError::BroadPhaseCandidateMissing { sphere, brick } = error {
        assert_eq!(sphere, 0, "the error names the sphere ordinal");
        assert_eq!(
            brick,
            BrickCoord::new(0, 1, 0, 0),
            "the error names the unadmitted bracket brick"
        );
    }

    // One voxel of padding covers the bracket, so the same sphere is sound.
    let mut padded_phase = broad_phase(&scene.cells);
    padded_phase
        .query(&queries(&batch, &world, PADDING_MM))
        .expect("query");
    let (padded, report) = admitted(&padded_phase, &batch, &scene.snapshot, &world);
    assert!(padded.is_empty(), "the sphere stays separated");
    assert_eq!(report.spheres_unknown, 0, "the padded bracket is complete");
    assert_eq!(report.spheres_admitted, 1, "the padded sphere is admitted");
}

#[test]
fn stale_candidate_sets_are_rejected() {
    let scene = scene(1, 7, 1);
    let mut world = empty_world();
    let world_body = static_body(&mut world);
    let first = dynamic_body(&mut world, Vec3::new(0.0, 0.09, 0.0));
    let second = dynamic_body(&mut world, Vec3::new(0.0, 0.35, 0.0));
    let spheres = [(first, 100_u32), (second, 100_u32)];
    let subject = make_batch(&spheres, world_body);

    // A query made for the wrong sphere count cannot be trusted for this batch.
    let mut stale = broad_phase(&scene.cells);
    stale
        .query(&[
            SdfBroadPhaseSphere::new(0, [0, 90, 0], 100).padded(PADDING_MM),
            SdfBroadPhaseSphere::new(1, [0, 350, 0], 100).padded(PADDING_MM),
            SdfBroadPhaseSphere::new(2, [0, 350, 0], 100).padded(PADDING_MM),
        ])
        .expect("query");
    let mut stale_cache = make_cache();
    stale_cache.begin_tick().expect("tick");
    let error = stale_cache
        .generate_with_broad_phase(&stale, &subject, &scene.snapshot, &world)
        .expect_err("a stale sphere count must be rejected");
    assert!(
        matches!(
            error,
            SdfContactCacheError::BroadPhaseSphereCountMismatch {
                queried: 3,
                batch: 2
            }
        ),
        "expected a sphere-count mismatch, got {error:?}"
    );

    // A cell set that does not cover every resident brick cannot stand in for
    // the exhaustive path: those bricks would be invisible to the gate.
    let mut partial = broad_phase(&scene.cells[..3]);
    partial
        .query(&queries(&subject, &world, PADDING_MM))
        .expect("query");
    let mut partial_cache = make_cache();
    partial_cache.begin_tick().expect("tick");
    let error = partial_cache
        .generate_with_broad_phase(&partial, &subject, &scene.snapshot, &world)
        .expect_err("an under-covering cell set must be rejected");
    assert!(
        matches!(
            error,
            SdfContactCacheError::BroadPhaseCoverageMismatch {
                cells: 3,
                bricks: 7
            }
        ),
        "expected a coverage mismatch, got {error:?}"
    );

    // Cell bounds that disagree with the brick extent would misplace the gate,
    // so they are rejected even when the counts line up.
    let mut shifted = scene.cells.clone();
    shifted[0] = SdfBroadPhaseCell::new(
        shifted[0].cell,
        shifted[0].brick,
        shifted[0].min_mm,
        [
            shifted[0].max_mm[0] + 1,
            shifted[0].max_mm[1],
            shifted[0].max_mm[2],
        ],
    );
    let mut misplaced = broad_phase(&shifted);
    misplaced
        .query(&queries(&subject, &world, PADDING_MM))
        .expect("query");
    let mut misplaced_cache = make_cache();
    misplaced_cache.begin_tick().expect("tick");
    let error = misplaced_cache
        .generate_with_broad_phase(&misplaced, &subject, &scene.snapshot, &world)
        .expect_err("mismatched cell bounds must be rejected");
    assert!(
        matches!(
            error,
            SdfContactCacheError::BroadPhaseCellBoundsMismatch { cell: 0 }
        ),
        "expected a cell-bounds mismatch, got {error:?}"
    );
}

#[test]
fn candidate_gate_cuts_narrow_phase_probes_on_a_large_scene() {
    // 1600 cells (20 x 4 x 20 bricks) and 512 spheres (8 x 8 x 8 lattice).
    let scene = scene(20, 4, 20);
    let mut world = empty_world();
    let world_body = static_body(&mut world);
    let mut spheres = Vec::new();
    for index in 0..8_i64 {
        for height in 0..8_i64 {
            for depth in 0..8_i64 {
                let position = Vec3::new(
                    (index * 500 + 250) as f32 / 1_000.0,
                    (height * 100) as f32 / 1_000.0,
                    (depth * 500 + 250) as f32 / 1_000.0,
                );
                spheres.push((dynamic_body(&mut world, position), 200));
            }
        }
    }
    assert_eq!(spheres.len(), 512, "the scene uses 512 spheres");
    assert_eq!(scene.cells.len(), 1_600, "the scene uses 1600 cells");

    let subject = make_batch(&spheres, world_body);
    let mut phase = broad_phase(&scene.cells);
    phase
        .query(&queries(&subject, &world, PADDING_MM))
        .expect("query");

    let (exhaustive_manifolds, exhaustive_report) =
        exhaustive(&phase, &subject, &scene.snapshot, &world);
    let (admitted_manifolds, admitted_report) = admitted(&phase, &subject, &scene.snapshot, &world);

    assert_eq!(
        exhaustive_report.cell_probes,
        1_600 * 512,
        "the exhaustive sweep is the full 819200-pair cross product"
    );
    assert_eq!(
        admitted_report.spheres, 512,
        "every sphere is still accounted for"
    );
    assert_bit_identical(
        &exhaustive_manifolds,
        &admitted_manifolds,
        "large scene exhaustive vs admitted",
    );
    // Measured on this scene: 21600 brick visits instead of 819200, a 37.9x
    // reduction, while emitting the identical 192 manifolds.
    assert_eq!(
        admitted_report.cell_probes, 21_600,
        "the gate visits 21600 bricks for 512 spheres x 1600 cells"
    );
    assert_eq!(
        admitted_report.spheres_admitted
            + admitted_report.spheres_skipped
            + admitted_report.spheres_unknown,
        512,
        "the counters must partition the batch"
    );
    assert_eq!(
        admitted_report.cell_probes, admitted_report.candidates,
        "each admitted pair costs exactly one visit"
    );
    assert!(
        admitted_report.sample_fetches >= admitted_report.cell_probes,
        "every visit reads one brick slice"
    );
    assert_eq!(
        exhaustive_manifolds.len(),
        192,
        "the scene must still emit real contacts"
    );
    assert!(
        admitted_report.cell_probes * 32 < exhaustive_report.cell_probes,
        "admitted in {} probes must be a clear saving over {}",
        admitted_report.cell_probes,
        exhaustive_report.cell_probes
    );
}
