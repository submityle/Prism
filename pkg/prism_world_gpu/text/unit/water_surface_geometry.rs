//! Unit tests for the water-surface conversion, topology, record ABI and budgets.
//!
//! Invariants under test:
//!
//! * the cell-to-surface conversion is a pure integer function: the same sample
//!   yields the same millimetres, and two builds of one input are byte-identical;
//! * a lattice corner shared by two cells — in the same reach or in two different
//!   reaches — welds to one vertex whose bytes both referents agree on, so the
//!   measured seam difference is exactly zero rather than a tolerance;
//! * every quad triangle faces `+y`, so the surface is drawable with back-face
//!   culling on, and the strips partition the index buffer into one draw each;
//! * the 16-byte vertex and 64-byte cell records round-trip through their
//!   little-endian bytes and reject a foreign ABI, a stray flag bit and a short
//!   slice;
//! * each of the four budget dimensions refuses at `limit - 1` and a refused
//!   build writes nothing.
//!
//! The host twin of the kernel (`text/reference/water_surface.rs`) is checked
//! against the welded mesh here, so a divergence between the two is caught
//! without a device. The twin reads only the record bytes, so agreement means
//! two independent implementations of one integer formula agree.

use super::*;
use crate::water_surface::math::WATER_SURFACE_QUAD_INDICES;
use crate::water_surface::record::WATER_SURFACE_CELL_FLAGS;

#[path = "../reference/water_surface.rs"]
mod twin;

/// The fixture profile: baseline millimetre conversions.
fn profile() -> WaterSurfaceProfile {
    WaterSurfaceProfile::baseline()
}

/// A wet sample at `(x, z)`.
fn sample(
    x: i32,
    z: i32,
    elevation: i32,
    water: u32,
    capacity: u32,
    accumulation: u64,
) -> WaterCellSample {
    WaterCellSample::new(
        WaterCellCoord::new(x, z),
        elevation,
        water,
        0,
        capacity,
        accumulation,
    )
}

/// Two parallel reaches of two cells each: row `z = 0` and row `z = 1`.
///
/// The rows share the lattice line `z = 1`, so the corners `(0, 1)` and `(1, 1)`
/// are claimed by both reaches — the case a seam test needs.
fn two_reach_world() -> WaterSurfaceWorld {
    WaterSurfaceWorld::new()
        .with_reach(vec![WaterCellCoord::new(0, 0), WaterCellCoord::new(1, 0)])
        .with_reach(vec![WaterCellCoord::new(0, 1), WaterCellCoord::new(1, 1)])
        .with_sample(sample(0, 0, 10, 500, 1_000, 0))
        .with_sample(sample(1, 0, 10, 500, 1_000, 4_096))
        .with_sample(sample(0, 1, 12, 250, 1_000, 0))
        .with_sample(sample(1, 1, 12, 250, 1_000, 4_096))
}

/// One reach of two cells and no ponds.
fn one_reach_world() -> WaterSurfaceWorld {
    WaterSurfaceWorld::new()
        .with_reach(vec![WaterCellCoord::new(0, 0), WaterCellCoord::new(1, 0)])
        .with_sample(sample(0, 0, 10, 500, 1_000, 0))
        .with_sample(sample(1, 0, 10, 500, 1_000, 1_024))
}

/// Builds with the unlimited budget.
fn build(world: &WaterSurfaceWorld) -> WaterSurfaceMesh {
    WaterSurfaceMesh::build(world, &profile(), &WaterSurfaceBudget::unlimited())
        .expect("the fixture is inside every admitted domain")
}

#[test]
fn cell_surface_is_a_pure_integer_function_of_the_sample() {
    let profile = profile();
    let cell = sample(3, -2, 40, 700, 1_000, 640);
    let first = cell_surface(&profile, &cell).expect("sample is in domain");
    let second = cell_surface(&profile, &cell).expect("sample is in domain");
    assert_eq!(first, second, "conversion must not depend on call order");
    // level = elevation * 500 + column, column = 700 * 1000 / 1000.
    assert_eq!(first.depth_mm, 700);
    assert_eq!(first.level_mm, 40 * 500 + 700);
    // half width = 300 + (640 * 8 >> 8) = 300 + 20.
    assert_eq!(first.half_width_mm, 320);

    // The column is monotone in stored water and never negative.
    let mut previous = -1;
    for water in [0, 1, 250, 500, 1_000, 2_000] {
        let surface =
            cell_surface(&profile, &sample(0, 0, 0, water, 1_000, 0)).expect("sample is in domain");
        assert!(surface.depth_mm >= previous);
        previous = surface.depth_mm;
    }

    // The half width saturates at the profile's ceiling instead of growing.
    let wide =
        cell_surface(&profile, &sample(0, 0, 0, 0, 1_000, u64::MAX)).expect("sample is in domain");
    assert_eq!(wide.half_width_mm, profile.max_half_width_mm);
}

#[test]
fn sample_outside_the_conversion_domain_is_refused() {
    let profile = profile();
    let outside = WaterCellSample::new(
        WaterCellCoord::new(WATER_SURFACE_MAX_ABS_COORD + 1, 0),
        0,
        0,
        0,
        1,
        0,
    );
    assert!(matches!(
        cell_surface(&profile, &outside),
        Err(WaterSurfaceError::SampleOutOfDomain { field: "coord", .. })
    ));
    let overflow = WaterCellSample::new(WaterCellCoord::new(0, 0), i32::MAX, 0, 0, 1, 0);
    assert!(matches!(
        cell_surface(&profile, &overflow),
        Err(WaterSurfaceError::SampleOutOfDomain {
            field: "elevation",
            ..
        })
    ));
}

#[test]
fn profile_leaves_are_validated_before_use() {
    assert!(matches!(
        WaterSurfaceProfile::try_new(999, 500, 1_000, 300, 8, 2_000),
        Err(WaterSurfaceError::ProfileCellNotEven { cell_mm: 999 })
    ));
    assert!(matches!(
        WaterSurfaceProfile::try_new(1_000, 500, 1_000, 2_000, 8, 300),
        Err(WaterSurfaceError::ProfileWidthInverted { .. })
    ));
    assert!(matches!(
        WaterSurfaceProfile::try_new(8, 500, 1_000, 300, 8, 2_000),
        Err(WaterSurfaceError::ProfileOutOfDomain {
            field: "cell_mm",
            ..
        })
    ));
}

#[test]
fn corner_levels_take_the_maximum_of_the_wet_cells_touching_the_corner() {
    let profile = profile();
    let world = WaterSurfaceWorld::new()
        .with_sample(sample(0, 0, 10, 1_000, 1_000, 0))
        .with_sample(sample(1, 1, 20, 1_000, 1_000, 0));
    // Corner (1, 1) is touched by all four cells; only (0, 0) and (1, 1) hold
    // water, so the welded level is the higher of the two.
    let low = cell_level_mm(&world, &profile, WaterCellCoord::new(0, 0)).expect("sampled");
    let high = cell_level_mm(&world, &profile, WaterCellCoord::new(1, 1)).expect("sampled");
    assert!(high > low);
    let level = corner_level_mm(&world, &profile, WaterCellCoord::new(0, 0), 3).expect("sampled");
    assert_eq!(level, high);
    // A corner no wet cell touches falls back to the owning cell's own level.
    let dry = corner_level_mm(&world, &profile, WaterCellCoord::new(0, 0), 0).expect("sampled");
    assert_eq!(dry, low);
}

#[test]
fn lattice_corners_enumerate_as_the_quad_diagonal_the_indices_assume() {
    let coord = WaterCellCoord::new(3, 7);
    assert_eq!(corner_lattice(coord, 0).expect("in domain"), [3, 7]);
    assert_eq!(corner_lattice(coord, 1).expect("in domain"), [4, 7]);
    assert_eq!(corner_lattice(coord, 2).expect("in domain"), [3, 8]);
    assert_eq!(corner_lattice(coord, 3).expect("in domain"), [4, 8]);
    // Corners 0 and 3 are the diagonal the quad indices split along.
    let [x0, z0] = corner_lattice(coord, 0).expect("in domain");
    let [x3, z3] = corner_lattice(coord, 3).expect("in domain");
    assert_eq!([x0 + 1, z0 + 1], [x3, z3]);
    assert!(matches!(
        corner_lattice(coord, 4),
        Err(WaterSurfaceError::CornerOutOfRange { corner: 4 })
    ));
}

#[test]
fn shared_edge_corners_weld_to_one_vertex_with_zero_seam_difference() {
    let mesh = build(&one_reach_world());
    // The edge between (0, 0) and (1, 0) is named by two different cells: corner
    // 1 of the first and corner 0 of the second. Both must resolve to the same
    // vertex with the same bytes.
    let left = mesh
        .vertex_at([1, 0])
        .expect("the shared corner is on the surface");
    let left_index = mesh.vertex_index_at([1, 0]).expect("shared corner");
    assert_eq!(left.x_mm, 1_000);
    assert_eq!(left.z_mm, 0);
    assert_eq!(left.height_mm, 10 * 500 + 500);
    assert_eq!(left.flags, WATER_SURFACE_VERTEX_FLAGS, "flags are reserved");

    // The seam difference is measured, not asserted: both referents read the same
    // stored vertex, so the byte difference is zero by construction of the weld.
    let mut seams = 0_u32;
    let mut worst = 0_i32;
    for (coord, other_corner) in [
        (WaterCellCoord::new(0, 0), 3_u8),
        (WaterCellCoord::new(1, 0), 2_u8),
    ] {
        let key = corner_lattice(coord, other_corner).expect("in domain");
        let vertex = mesh.vertex_at(key).expect("corner on the surface");
        worst = worst.max((vertex.x_mm - key[0] * 1_000).abs());
        worst = worst.max((vertex.z_mm - key[1] * 1_000).abs());
        seams += 1;
    }
    assert_eq!(seams, 2);
    assert_eq!(worst, 0, "welded corner positions must be exact");
    assert_eq!(
        left_index, 1,
        "corner 0 of the first cell takes index 0, so the shared corner is 1"
    );
}

#[test]
fn two_reaches_sharing_a_lattice_line_do_not_crack() {
    let profile = profile();
    let world = two_reach_world();
    let mesh = build(&world);
    // The rows share z = 1: corners (0, 1) and (1, 1) are claimed by the upper
    // row's corners 2/3 and by the lower row's corners 0/1.
    let mut pairs = 0_u32;
    let mut max_difference = 0_i32;
    for (x, upper_cell, lower_cell) in [(0_i32, (0, 0), (0, 1)), (1_i32, (0, 1), (1, 1))] {
        let key = [x, 1];
        let upper = corner_level_mm(
            &world,
            &profile,
            WaterCellCoord::new(upper_cell.0, upper_cell.1),
            2,
        )
        .expect("sampled");
        let lower = corner_level_mm(
            &world,
            &profile,
            WaterCellCoord::new(lower_cell.0, lower_cell.1),
            0,
        )
        .expect("sampled");
        max_difference = max_difference.max((upper - lower).abs());
        let welded = mesh
            .vertex_at(key)
            .expect("shared corner is on the surface");
        assert_eq!(welded.height_mm, upper);
        assert_eq!(welded.height_mm, lower);
        assert_eq!(welded.x_mm, x * 1_000);
        assert_eq!(welded.z_mm, 1_000);
        pairs += 1;
    }
    assert_eq!(pairs, 2);
    assert_eq!(
        max_difference, 0,
        "shared lattice corners must agree exactly"
    );
    eprintln!(
        "[water_surface] 2 reaches, 4 cells, {pairs} shared lattice corners, \
         worst seam difference {max_difference} mm, {} welded vertices for {} quad corners",
        mesh.vertices().len(),
        mesh.plan().vertices
    );

    // Four cells cover the 3 x 3 lattice block, so the weld collapses the 16 quad
    // corners into 9 distinct lattice corners.
    assert_eq!(mesh.records().len(), 4);
    assert_eq!(mesh.vertices().len(), 9);
    assert_eq!(mesh.plan().vertices, 16);
    assert!(mesh.vertices().len() < mesh.plan().vertices as usize);
}

#[test]
fn every_water_triangle_faces_up() {
    let mesh = build(&two_reach_world());
    assert_eq!(
        mesh.indices().len(),
        4 * WATER_SURFACE_INDICES_PER_CELL as usize
    );
    let mut triangles = 0_u32;
    for triangle in mesh.indices().chunks_exact(3) {
        let [a, b, c] = [triangle[0], triangle[1], triangle[2]];
        let (a, b, c) = (
            &mesh.vertices()[a as usize],
            &mesh.vertices()[b as usize],
            &mesh.vertices()[c as usize],
        );
        let e1 = [b.x_mm - a.x_mm, b.z_mm - a.z_mm];
        let e2 = [c.x_mm - a.x_mm, c.z_mm - a.z_mm];
        // The y component of e1 x e2, in the x/z plane.
        let along_y = e1[1] * e2[0] - e1[0] * e2[1];
        assert!(along_y > 0, "triangle {triangle:?} faces down");
        triangles += 1;
    }
    assert_eq!(triangles as usize, mesh.triangle_count());
    assert_eq!(WATER_SURFACE_QUAD_INDICES, [0, 2, 1, 1, 2, 3]);
}

#[test]
fn strips_partition_the_index_buffer_into_one_draw_each() {
    let mesh = build(&two_reach_world());
    assert_eq!(mesh.strips().len(), 2);
    let mut cursor = 0_u32;
    for (reach, strip) in mesh.strips().iter().enumerate() {
        assert_eq!(strip.first_index, cursor);
        assert_eq!(strip.index_count, 12);
        assert_eq!(strip.end_index(), cursor + 12);
        assert_eq!(strip.kind, WATER_SURFACE_STRIP_KIND_REACH);
        assert_eq!(strip.reach, reach as u32);
        cursor = strip.end_index();
    }
    assert_eq!(cursor as usize, mesh.indices().len());
    for index in mesh.indices() {
        assert!((*index as usize) < mesh.vertices().len());
    }
}

#[test]
fn ponds_own_a_third_kind_of_strip_and_reuse_the_same_weld() {
    let world = two_reach_world()
        .with_pond(WaterCellCoord::new(4, 4))
        .with_sample(sample(4, 4, 8, 1_000, 1_000, 0));
    let mesh = build(&world);
    let pond = mesh.strips().last().expect("a pond strip");
    assert_eq!(pond.kind, WATER_SURFACE_STRIP_KIND_POND);
    assert_eq!(pond.reach, WATER_SURFACE_STRIP_NO_REACH);
    assert_eq!(pond.index_count, WATER_SURFACE_INDICES_PER_CELL);
    // The pond quad's corners are on the lattice, so the pond shares the weld
    // with any cell that touches it.
    let corner = mesh.vertex_at([4, 4]).expect("pond corner");
    assert_eq!(corner.height_mm, 8 * 500 + 1_000);
    assert_eq!(mesh.records().len(), 5);
    assert!(mesh.records().last().expect("pond record").is_pond());
}

#[test]
fn a_cell_claimed_twice_is_refused() {
    let world = one_reach_world().with_pond(WaterCellCoord::new(1, 0));
    assert!(matches!(
        WaterSurfaceMesh::build(&world, &profile(), &WaterSurfaceBudget::unlimited()),
        Err(WaterSurfaceError::DuplicateCell { coord })
            if coord == WaterCellCoord::new(1, 0)
    ));
}

#[test]
fn empty_and_discontinuous_reaches_are_refused() {
    let empty = WaterSurfaceWorld::new().with_reach(Vec::new());
    assert!(matches!(
        WaterSurfaceMesh::build(&empty, &profile(), &WaterSurfaceBudget::unlimited()),
        Err(WaterSurfaceError::ReachEmpty { reach: 0 })
    ));

    let gap = WaterSurfaceWorld::new()
        .with_reach(vec![WaterCellCoord::new(0, 0), WaterCellCoord::new(2, 0)])
        .with_sample(sample(0, 0, 0, 1, 1, 0))
        .with_sample(sample(2, 0, 0, 1, 1, 0));
    assert!(matches!(
        WaterSurfaceMesh::build(&gap, &profile(), &WaterSurfaceBudget::unlimited()),
        Err(WaterSurfaceError::ReachNotContiguous { position: 0, .. })
    ));

    let missing = WaterSurfaceWorld::new().with_reach(vec![WaterCellCoord::new(0, 0)]);
    assert!(matches!(
        WaterSurfaceMesh::build(&missing, &profile(), &WaterSurfaceBudget::unlimited()),
        Err(WaterSurfaceError::MissingSample { coord })
            if coord == WaterCellCoord::new(0, 0)
    ));
}

#[test]
fn plan_matches_the_built_mesh() {
    let world = two_reach_world();
    let plan = plan(&world).expect("plan");
    assert_eq!(plan.reaches, 2);
    assert_eq!(plan.cells, 4);
    assert_eq!(plan.samples, 4);
    assert_eq!(plan.indices, 24);
    assert_eq!(plan.vertices, 16);
    assert_eq!(plan.bytes, 4 * 64 + 16 * 16 + 24 * 4);
    assert_eq!(plan.work, 4 + 24 + 24);
    eprintln!(
        "[water_surface] plan: {} reaches, {} cells, {} vertices, {} indices, \
         {} bytes, {} work",
        plan.reaches, plan.cells, plan.vertices, plan.indices, plan.bytes, plan.work
    );
    let mesh = build(&world);
    assert_eq!(mesh.indices().len() as u64, plan.indices);
    assert_eq!(mesh.records_bytes().len() as u64, 4 * 64);
    assert!(mesh.vertices().len() as u64 <= plan.vertices);
    assert_eq!(mesh.plan(), plan);
}

#[test]
fn each_budget_dimension_refuses_at_one_under_and_writes_nothing() {
    let world = two_reach_world();
    let plan = plan(&world).expect("plan");
    for (dimension, required) in [
        ("reaches", plan.reaches),
        ("vertices", plan.vertices),
        ("bytes", plan.bytes),
        ("work", plan.work),
    ] {
        let limit = required - 1;
        let budget = match dimension {
            "reaches" => WaterSurfaceBudget::try_new(limit, u64::MAX, u64::MAX, u64::MAX),
            "vertices" => WaterSurfaceBudget::try_new(u64::MAX, limit, u64::MAX, u64::MAX),
            "bytes" => WaterSurfaceBudget::try_new(u64::MAX, u64::MAX, limit, u64::MAX),
            _ => WaterSurfaceBudget::try_new(u64::MAX, u64::MAX, u64::MAX, limit),
        }
        .expect("a non-zero budget");
        let mut builder = WaterSurfaceBuilder::new(profile(), budget).expect("profile is valid");
        let error = builder
            .rebuild(&world)
            .expect_err("one unit under the plan must be refused");
        assert!(
            matches!(
                error,
                WaterSurfaceError::BudgetExceeded {
                    dimension: refused,
                    required: got,
                    limit: ceiling,
                } if refused == dimension && got == required && ceiling == limit
            ),
            "{dimension}: {error:?}"
        );
        assert_eq!(builder.refused(), 1);
        assert_eq!(builder.rebuilds(), 0);
        assert_eq!(
            builder.mesh(),
            &WaterSurfaceMesh::default(),
            "a refused build must not write a mesh"
        );
    }

    // Exactly at the ceiling the same input is admitted.
    let exact = WaterSurfaceBudget::try_new(plan.reaches, plan.vertices, plan.bytes, plan.work)
        .expect("non-zero");
    let mut builder = WaterSurfaceBuilder::new(profile(), exact).expect("profile");
    builder.rebuild(&world).expect("the plan fits exactly");
    assert_eq!(builder.rebuilds(), 1);
    assert_eq!(builder.refused(), 0);
    assert_eq!(builder.mesh().records().len(), 4);
}

#[test]
fn a_zero_budget_ceiling_is_refused_at_construction() {
    assert!(matches!(
        WaterSurfaceBudget::try_new(0, 1, 1, 1),
        Err(WaterSurfaceError::DegenerateBudget {
            dimension: "reaches"
        })
    ));
    assert!(matches!(
        WaterSurfaceBudget::try_new(1, 1, 1, 0),
        Err(WaterSurfaceError::DegenerateBudget { dimension: "work" })
    ));
}

#[test]
fn a_refused_rebuild_keeps_the_previous_mesh() {
    let mut builder =
        WaterSurfaceBuilder::new(profile(), WaterSurfaceBudget::unlimited()).expect("profile");
    builder.rebuild(&one_reach_world()).expect("first build");
    let before = builder.mesh().clone();
    let gap = WaterSurfaceWorld::new()
        .with_reach(vec![WaterCellCoord::new(0, 0), WaterCellCoord::new(3, 0)])
        .with_sample(sample(0, 0, 0, 1, 1, 0))
        .with_sample(sample(3, 0, 0, 1, 1, 0));
    builder
        .rebuild(&gap)
        .expect_err("a discontinuous reach is refused");
    assert_eq!(builder.mesh(), &before);
    assert_eq!(builder.refused(), 1);
    assert_eq!(builder.rebuilds(), 1);
}

#[test]
fn two_builds_of_one_input_are_bitwise_identical() {
    let world = two_reach_world()
        .with_pond(WaterCellCoord::new(4, 4))
        .with_sample(sample(4, 4, 8, 1_000, 1_000, 0));
    let first = build(&world);
    let second = build(&world);
    assert_eq!(first.vertices_bytes(), second.vertices_bytes());
    assert_eq!(first.records_bytes(), second.records_bytes());
    assert_eq!(first.indices(), second.indices());
    assert_eq!(first.strips(), second.strips());
    assert_eq!(first.plan(), second.plan());
}

#[test]
fn vertex_records_round_trip_their_little_endian_bytes() {
    let mesh = build(&one_reach_world());
    let vertex = mesh.vertices()[0];
    let bytes = vertex.to_bytes();
    assert_eq!(bytes.len(), WATER_SURFACE_VERTEX_BYTES as usize);
    assert_eq!(&bytes[0..4], &vertex.x_mm.to_le_bytes());
    assert_eq!(&bytes[4..8], &vertex.height_mm.to_le_bytes());
    assert_eq!(&bytes[8..12], &vertex.z_mm.to_le_bytes());
    assert_eq!(&bytes[12..16], &vertex.flags.to_le_bytes());
    assert_eq!(WaterSurfaceVertex::decode(&bytes).expect("decodes"), vertex);
    assert_eq!(
        WaterSurfaceVertex::decode_all(&mesh.vertices_bytes()).expect("decodes"),
        mesh.vertices().to_vec()
    );

    let mut stray = bytes;
    stray[12] = 0b100;
    assert!(matches!(
        WaterSurfaceVertex::decode(&stray),
        Err(WaterSurfaceError::ReservedWordNotZero { word: 0b100 })
    ));
    assert!(matches!(
        WaterSurfaceVertex::decode(&bytes[..15]),
        Err(WaterSurfaceError::ShortSlice {
            required: 16,
            available: 15
        })
    ));

    let strip = mesh.strips()[0];
    assert_eq!(
        WaterSurfaceStrip::decode(&strip.to_bytes()).expect("decodes"),
        strip
    );
    let mut bad_kind = strip.to_bytes();
    bad_kind[12..16].copy_from_slice(&7_u32.to_le_bytes());
    assert!(matches!(
        WaterSurfaceStrip::decode(&bad_kind),
        Err(WaterSurfaceError::StripKindOutOfRange { kind: 7 })
    ));
}

#[test]
fn cell_records_round_trip_and_pin_the_abi_word() {
    let mesh = build(&one_reach_world());
    let record = mesh.records()[0];
    let bytes = record.to_bytes();
    assert_eq!(bytes.len(), WATER_SURFACE_CELL_RECORD_BYTES);
    assert_eq!(record.words().len(), WATER_SURFACE_CELL_WORDS);
    assert_eq!(record.words()[15], WATER_SURFACE_ABI_VERSION);
    assert_eq!(&bytes[60..64], &WATER_SURFACE_ABI_VERSION.to_le_bytes());
    assert_eq!(record.words()[0], record.x as u32);
    assert_eq!(record.words()[2], record.level_mm as u32);
    assert_eq!(record.words()[4], record.corner_0_mm as u32);
    assert_eq!(record.words()[8], record.flags);
    // Word 13 carries the flow-derived half width, so a widening pass finds it on
    // the device without a second upload.
    assert_eq!(record.words()[13], record.half_width_mm as u32);
    assert_eq!(
        record.half_width_mm,
        half_width_mm(&profile(), u64::from(record.accumulation))
    );
    assert_eq!(record.flags & !WATER_SURFACE_CELL_FLAGS, 0);
    assert_eq!(
        WaterSurfaceCellRecord::decode(&bytes).expect("decodes"),
        record
    );
    assert_eq!(
        WaterSurfaceCellRecord::decode_all(&mesh.records_bytes()).expect("decodes"),
        mesh.records().to_vec()
    );
    // The record's corners are the welded corner levels of its cell.
    let world = one_reach_world();
    assert_eq!(
        record.corners(),
        corner_levels_mm(&world, &profile(), record.coord()).expect("sampled")
    );

    let mut foreign = bytes;
    foreign[60..64].copy_from_slice(&(WATER_SURFACE_ABI_VERSION + 1).to_le_bytes());
    assert!(matches!(
        WaterSurfaceCellRecord::decode(&foreign),
        Err(WaterSurfaceError::AbiMismatch { abi }) if abi == WATER_SURFACE_ABI_VERSION + 1
    ));
    let mut reserved = bytes;
    reserved[56..60].copy_from_slice(&1_u32.to_le_bytes());
    assert!(matches!(
        WaterSurfaceCellRecord::decode(&reserved),
        Err(WaterSurfaceError::ReservedWordNotZero { word: 1 })
    ));
    assert!(matches!(
        WaterSurfaceCellRecord::decode(&bytes[..63]),
        Err(WaterSurfaceError::ShortSlice {
            required: 64,
            available: 63
        })
    ));
}

#[test]
fn the_kernel_twin_reproduces_the_welded_mesh_vertex_for_vertex() {
    let world = two_reach_world()
        .with_pond(WaterCellCoord::new(4, 4))
        .with_sample(sample(4, 4, 8, 1_000, 1_000, 0));
    let mesh = build(&world);
    let cells = mesh.records().len();
    let records = mesh.records_bytes();
    let words = twin::vertices(&records, cells, profile().cell_mm).expect("twin expands");
    assert_eq!(words.len(), cells * WATER_SURFACE_CORNER_COUNT as usize);
    let mut corners = 0_u32;
    for (index, record) in mesh.records().iter().enumerate() {
        for corner in 0..WATER_SURFACE_CORNER_COUNT {
            let word = words[index * WATER_SURFACE_CORNER_COUNT as usize + corner as usize];
            let vertex =
                WaterSurfaceVertex::new(word[0] as i32, word[1] as i32, word[2] as i32, word[3]);
            let key = corner_lattice(record.coord(), corner).expect("in domain");
            let welded = mesh.vertex_at(key).expect("corner is on the surface");
            assert_eq!(vertex.to_bytes(), welded.to_bytes(), "corner {key:?}");
            assert_eq!(vertex.height_mm, record.corners()[corner as usize]);
            corners += 1;
        }
    }
    assert_eq!(corners as usize, words.len());
}

#[test]
fn the_twin_and_the_mesh_agree_on_the_vertex_byte_stream() {
    let world = two_reach_world();
    let mesh = build(&world);
    let cells = mesh.records().len();
    let records = mesh.records_bytes();
    let bytes = twin::bytes(&records, cells, profile().cell_mm).expect("twin expands");
    assert_eq!(
        bytes.len(),
        cells * WATER_SURFACE_CORNER_COUNT as usize * 16
    );
    // The twin is unwelded, so it is longer than the welded buffer; every vertex
    // it emits must still be the welded vertex of its lattice corner.
    let decoded = WaterSurfaceVertex::decode_all(&bytes).expect("decodes");
    for (index, vertex) in decoded.iter().enumerate() {
        let record = mesh.records()[index / WATER_SURFACE_CORNER_COUNT as usize];
        let corner = (index % WATER_SURFACE_CORNER_COUNT as usize) as u8;
        let key = corner_lattice(record.coord(), corner).expect("in domain");
        let welded = mesh.vertex_at(key).expect("corner is on the surface");
        assert_eq!(vertex.to_bytes(), welded.to_bytes());
    }
}
