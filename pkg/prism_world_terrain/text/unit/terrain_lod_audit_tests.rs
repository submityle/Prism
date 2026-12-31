//! Invariants of [`audit_terrain_lod`](crate::audit_terrain_lod).
//!
//! Every fixture is a *real* frame built through the shipped constructors
//! ([`build_collision_lod`], [`CollisionSwitchState`], [`build_nav_grid`]), so a
//! test never asserts against a shape the rest of the crate cannot produce.
//!
//! The analytic surface below has binary-rational coefficients
//! (`x * 0.25 - z * 0.125`). Every sample on the one-metre lattice is therefore
//! exactly representable in `f32`, which is what lets the coverage test compare
//! `h_collision >= h_display` bit for bit instead of within a tolerance: on the
//! legal frame the gap is exactly zero, and the smallest change a test makes is
//! half a metre, far above any rounding noise.
//!
//! Findings are asserted by variant, not by message, and the two report-level
//! invariants (byte-identical repeat audit, untouched input frame) are asserted
//! through the public getters only.

use super::*;
use alloc::vec::Vec;
extern crate std;

/// `matches!` for a finding, with the guard arm the standard macro lacks.
///
/// The scrutinee is matched by value, which is sound because every field the
/// guards touch is `Copy`; the pattern is written exactly as a `match` arm.
macro_rules! has_finding {
    ($report:expr, $pattern:pat $(if $guard:expr)?) => {
        $report.findings().iter().any(|finding| match *finding {
            $pattern $(if $guard)? => true,
            _ => false,
        })
    };
}

/// One tile edge, the same one for every fixture.
const EDGE: TileEdge = TileEdge::West;

/// Level of the tiles in the legal frame.
const LEVEL: u8 = 2;

/// Morph weight of a tile drawn on its own finest lattice.
fn fine() -> MorphWeight {
    weight(2, 2)
}

/// Fingerprint of the display surface, distinct from any collision fingerprint.
const DISPLAY_FP: u64 = 0x5f3a_0000_0000_0001;

/// Seam criteria: tight enough that a half-metre crack and a flipped normal are
/// both refused, loose enough that the exactly matching legal pair is welded.
const CRITERIA: FaceSeamLimits = FaceSeamLimits {
    max_vertices: 1 << 20,
    max_triangles: 1 << 20,
    max_work_units: 1 << 24,
    max_bytes: 1 << 26,
    max_abs_coordinate: 1.0e6,
    max_seam_gap: 0.25,
    min_normal_cos: 0.9,
};

/// A validated ladder node, for fixtures that only ever pass legal ones.
fn weight(level: u32, delta: u32) -> MorphWeight {
    match MorphWeight::new(level, delta) {
        Ok(weight) => weight,
        Err(_) => unreachable_fixture(),
    }
}

/// The analytic surface every height fixture samples.
fn height(x: f32, z: f32) -> f32 {
    x * 0.25 - z * 0.125
}

/// The one-metre lattice of a tile at `level`, in `z * side + x` order.
fn lattice(level: u8) -> Vec<f32> {
    let side = (1u32 << level) + 1;
    let mut heights = Vec::with_capacity((side * side) as usize);
    for z in 0..side {
        for x in 0..side {
            heights.push(height(x as f32, z as f32));
        }
    }
    heights
}

/// The tile edge's own boundary row, corner to corner.
fn edge_row(heights: &[f32], side: u32) -> Vec<f32> {
    let mut row = Vec::with_capacity(side as usize);
    for z in 0..side {
        row.push(heights[(z * side) as usize]);
    }
    row
}

/// Every `ratio`-th sample of `fine`, which is the parent's rail.
fn coarse_rail(fine: &[f32], ratio: usize) -> Vec<f32> {
    fine.iter().copied().step_by(ratio).collect()
}

fn lod_limits() -> CollisionLodLimits {
    CollisionLodLimits::new(1 << 22, 1 << 22, 1 << 22, 1 << 26, 1 << 26, 8.0, 1.0e6)
}

fn audit_limits() -> TerrainLodAuditLimits {
    TerrainLodAuditLimits::new(
        8,
        4,
        8,
        1 << 22,
        1 << 22,
        1 << 30,
        1 << 30,
        1,
        2,
        0,
        CRITERIA,
    )
}

/// The same budget with one field replaced, for the budget tests.
fn limits_with_work(max_work_units: u64) -> TerrainLodAuditLimits {
    TerrainLodAuditLimits::new(
        8,
        4,
        8,
        1 << 22,
        1 << 22,
        max_work_units,
        1 << 30,
        1,
        2,
        0,
        CRITERIA,
    )
}

fn limits_with_bytes(max_bytes: usize) -> TerrainLodAuditLimits {
    TerrainLodAuditLimits::new(
        8,
        4,
        8,
        1 << 22,
        1 << 22,
        1 << 30,
        max_bytes,
        1,
        2,
        0,
        CRITERIA,
    )
}

fn limits_with_samples(max_samples: usize) -> TerrainLodAuditLimits {
    TerrainLodAuditLimits::new(
        8,
        4,
        8,
        max_samples,
        1 << 22,
        1 << 30,
        1 << 30,
        1,
        2,
        0,
        CRITERIA,
    )
}

fn limits_with_tiles(max_tiles: usize) -> TerrainLodAuditLimits {
    TerrainLodAuditLimits::new(
        max_tiles,
        4,
        8,
        1 << 22,
        1 << 22,
        1 << 30,
        1 << 30,
        1,
        2,
        0,
        CRITERIA,
    )
}

fn key(level: u8, x: u32, y: u32) -> TileKey {
    match TileKey::new(CubeFace::PositiveZ, level, x, y) {
        Ok(key) => key,
        Err(_) => unreachable_fixture(),
    }
}

/// Only reachable if a fixture passes coordinates the tile grid rejects; tests
/// never do, so this aborts the fixture rather than hiding the mistake.
#[track_caller]
fn unreachable_fixture() -> ! {
    panic!("fixture could not build its frame");
}

fn band(tile: TileKey, heights: &[f32], delta: u32) -> CollisionLodBand {
    let side = (1u32 << tile.level()) + 1;
    let fine = edge_row(heights, side);
    let coarse = coarse_rail(&fine, 1usize << delta);
    match CollisionLodBand::new(tile, EDGE, delta, &coarse, &fine, lod_limits()) {
        Ok(band) => band,
        Err(_) => unreachable_fixture(),
    }
}

/// Bakes one collision representation at `weight`, over `heights`.
fn bake(
    tile: TileKey,
    heights: &[f32],
    weight: MorphWeight,
    mode: CollisionMorphMode,
) -> RegionCollisionRepresentation {
    let band = band(tile, heights, weight.delta());
    match build_collision_lod(tile, EDGE, heights, &band, mode, weight, lod_limits()) {
        Ok(representation) => RegionCollisionRepresentation::Heightfield(representation),
        Err(_) => unreachable_fixture(),
    }
}

/// Pairs a collision surface with a display surface sampled on the same lattice.
fn audited(
    tile: TileKey,
    collision: RegionCollisionRepresentation,
    display_heights: &[f32],
    weight: MorphWeight,
) -> AuditedTile {
    let side = (1u32 << tile.level()) + 1;
    let surface = match DisplaySurface::new(side, display_heights.to_vec()) {
        Ok(surface) => surface,
        Err(_) => unreachable_fixture(),
    };
    let display = DisplayTileLod::new(tile, u32::from(tile.level()), weight, DISPLAY_FP, surface);
    match AuditedTile::new(display, collision) {
        Ok(audited) => audited,
        Err(_) => unreachable_fixture(),
    }
}

/// A frame tile whose display surface *is* its collision lattice.
fn frame_tile(level: u8, x: u32, y: u32, weight: MorphWeight) -> AuditedTile {
    tile_frame(key(level, x, y), weight)
}

/// A frame tile at an arbitrary key, so cross-face neighbours can be framed.
fn tile_frame(tile: TileKey, weight: MorphWeight) -> AuditedTile {
    let level = tile.level();
    let heights = lattice(level);
    let collision = bake(tile, &heights, weight, CollisionMorphMode::DisplayBlend);
    audited(tile, collision, &heights, weight)
}

/// One seam row along a four-metre edge, optionally displaced at one sample.
fn seam_vertices(lod: u32, shift: Option<(u32, f32)>, flip: Option<u32>) -> Vec<FaceSeamVertex> {
    let segments = 1u32 << lod;
    let step = 4.0_f32 / segments as f32;
    let mut vertices = Vec::with_capacity((segments + 1) as usize);
    for index in 0..=segments {
        let mut x = 0.0_f32;
        if let Some((at, offset)) = shift
            && at == index
        {
            x = offset;
        }
        let normal = if flip == Some(index) {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        vertices.push(FaceSeamVertex {
            position: [x, 0.0, index as f32 * step],
            normal,
        });
    }
    vertices
}

/// The same row moved bodily along x, so a coordinate limit can be exceeded
/// without moving the two rows relative to each other.
fn translated(vertices: Vec<FaceSeamVertex>, dx: f32) -> Vec<FaceSeamVertex> {
    vertices
        .into_iter()
        .map(|vertex| FaceSeamVertex {
            position: [
                vertex.position[0] + dx,
                vertex.position[1],
                vertex.position[2],
            ],
            normal: vertex.normal,
        })
        .collect()
}

fn seam_row(edge: FaceEdge, lod: u32, vertices: Vec<FaceSeamVertex>) -> FaceSeamRow {
    match FaceSeamRow::new(edge, lod, vertices) {
        Ok(row) => row,
        Err(_) => unreachable_fixture(),
    }
}

/// The edge that [`EDGE`]'s face edge is seamed against.
fn neighbor_edge() -> FaceEdge {
    face_seam_neighbor(FaceEdge::new(CubeFace::PositiveZ, EDGE)).face_edge()
}

/// A nav grid over `collision`'s lattice, sampled at the millimetre.
fn nav_grid(
    collision: &RegionCollisionRepresentation,
    level: u8,
    shift: Option<(u32, i32)>,
) -> NavGrid {
    nav_grid_spaced(collision, level, 1000, shift)
}

/// A nav grid at an arbitrary lattice spacing, so a spacing the audit does not
/// admit can be built and then refused.
fn nav_grid_spaced(
    collision: &RegionCollisionRepresentation,
    level: u8,
    spacing_mm: u32,
    shift: Option<(u32, i32)>,
) -> NavGrid {
    let heights = lattice(level);
    let mut heights_mm = Vec::with_capacity(heights.len());
    for (index, sample) in heights.iter().enumerate() {
        let mut mm = match nav_height_mm_from_metres(*sample) {
            Ok(mm) => mm,
            Err(_) => unreachable_fixture(),
        };
        if let Some((at, offset)) = shift
            && at as usize == index
        {
            mm = mm.saturating_add(offset);
        }
        heights_mm.push(mm);
    }
    let lattice_view = match NavLattice::new(level, spacing_mm, &heights_mm, &[]) {
        Ok(view) => view,
        Err(_) => unreachable_fixture(),
    };
    let source = NavSource::from_representation(collision);
    let limits = NavBuildLimits::new(1 << 20, 1 << 20, 1 << 26, 1 << 24, 10_000, 4096);
    match build_nav_grid(&lattice_view, source, limits) {
        Ok(grid) => grid,
        Err(_) => unreachable_fixture(),
    }
}

/// The legal frame: two neighbouring tiles on their own lattices, one welded
/// seam pair, and a nav grid derived from one of them.
fn legal_input(limits: TerrainLodAuditLimits) -> TerrainLodAuditInput {
    let left = frame_tile(LEVEL, 0, 0, fine());
    let right = frame_tile(LEVEL, 1, 0, fine());
    let vertices = seam_vertices(2, None, None);
    let seams = Vec::from([
        seam_row(
            FaceEdge::new(CubeFace::PositiveZ, EDGE),
            2,
            vertices.clone(),
        ),
        seam_row(neighbor_edge(), 2, vertices),
    ]);
    let nav = nav_grid(left.collision(), LEVEL, None);
    match TerrainLodAuditInput::new(
        Vec::from([left, right]),
        Vec::new(),
        seams,
        Some(nav),
        limits,
    ) {
        Ok(input) => input,
        Err(_) => unreachable_fixture(),
    }
}

fn audit(input: &TerrainLodAuditInput) -> TerrainLodAuditReport {
    match audit_terrain_lod(input) {
        Ok(report) => report,
        Err(_) => unreachable_fixture(),
    }
}

/// A frame built from the shipped constructors and satisfying every contract
/// audits clean, on the exact lattice: no tolerance is involved in that verdict.
#[test]
fn a_legal_frame_audits_clean() {
    let report = audit(&legal_input(audit_limits()));
    assert_eq!(report.finding_count(), 0, "{:?}", report.findings());
    assert!(report.is_clean());
    assert_eq!(report.tiles(), 2);
    assert_eq!(report.seams(), 2);
    // An equal-LOD pair is one edge emitted twice, not a weld: the pair count
    // only admits pairs a weld could actually bridge.
    assert_eq!(report.seam_pairs(), 0);
    assert_eq!(report.display_samples(), 2 * 25);
    assert_eq!(report.max_neighbor_delta(), 0);
    assert_eq!(report.max_display_gap(), 0.0);
}

/// Two audits of one frame agree field by field: the report is a pure function
/// of the frame, so a second pass cannot see different numbers.
#[test]
fn two_audits_of_one_frame_agree_field_by_field() {
    let input = legal_input(audit_limits());
    let first = audit(&input);
    let second = audit(&input);
    assert_eq!(first, second);
    assert_eq!(first.fingerprint(), second.fingerprint());
    assert_eq!(first.work_units(), second.work_units());
    assert_eq!(first.peak_bytes(), second.peak_bytes());
}

/// Auditing is read-only: the frame's collision fingerprints are unchanged, so
/// the report cannot have been produced by mutating what it describes.
#[test]
fn the_frame_survives_an_audit_unchanged() {
    let input = legal_input(audit_limits());
    let before: Vec<u64> = input
        .tiles()
        .iter()
        .map(|tile| tile.collision().fingerprint())
        .collect();
    let report = audit(&input);
    let after: Vec<u64> = input
        .tiles()
        .iter()
        .map(|tile| tile.collision().fingerprint())
        .collect();
    assert_eq!(before, after);
    assert_eq!(report.tiles_with_collision(), 2);
}

/// The same tile key twice is reported once, with the key it duplicated.
#[test]
fn a_duplicate_tile_is_reported() {
    let first = frame_tile(LEVEL, 0, 0, fine());
    let second = frame_tile(LEVEL, 0, 0, fine());
    let input = match TerrainLodAuditInput::new(
        Vec::from([first, second]),
        Vec::new(),
        Vec::new(),
        None,
        audit_limits(),
    ) {
        Ok(input) => input,
        Err(_) => unreachable_fixture(),
    };
    let report = audit(&input);
    assert_eq!(report.finding_count(), 1, "{:?}", report.findings());
    assert!(
        has_finding!(&report,        TerrainLodAuditFinding::DuplicateTile { tile } if tile == key(LEVEL, 0, 0))
    );
}

/// A display level above the tile ceiling is named with the level it claimed.
#[test]
fn a_display_lod_above_the_ceiling_is_reported() {
    let tile = key(LEVEL, 0, 0);
    let heights = lattice(LEVEL);
    let collision = bake(tile, &heights, fine(), CollisionMorphMode::DisplayBlend);
    let surface = match DisplaySurface::new(5, heights.clone()) {
        Ok(surface) => surface,
        Err(_) => unreachable_fixture(),
    };
    let display = DisplayTileLod::new(
        tile,
        u32::from(MAX_TILE_LEVEL) + 1,
        fine(),
        DISPLAY_FP,
        surface,
    );
    let audited = match AuditedTile::new(display, collision) {
        Ok(audited) => audited,
        Err(_) => unreachable_fixture(),
    };
    let input = match TerrainLodAuditInput::new(
        Vec::from([audited]),
        Vec::new(),
        Vec::new(),
        None,
        audit_limits(),
    ) {
        Ok(input) => input,
        Err(_) => unreachable_fixture(),
    };
    let report = audit(&input);
    assert!(
        has_finding!(&report,        TerrainLodAuditFinding::DisplayLodOutOfRange { tile: reported, .. } if reported == tile)
    );
}

/// A display level that is not the tile's own level is reported with both.
#[test]
fn a_display_lod_off_the_tile_level_is_reported() {
    let tile = key(LEVEL, 0, 0);
    let heights = lattice(LEVEL);
    let collision = bake(tile, &heights, fine(), CollisionMorphMode::DisplayBlend);
    let surface = match DisplaySurface::new(5, heights) {
        Ok(surface) => surface,
        Err(_) => unreachable_fixture(),
    };
    let display = DisplayTileLod::new(tile, u32::from(LEVEL) - 1, fine(), DISPLAY_FP, surface);
    let audited = match AuditedTile::new(display, collision) {
        Ok(audited) => audited,
        Err(_) => unreachable_fixture(),
    };
    let input = match TerrainLodAuditInput::new(
        Vec::from([audited]),
        Vec::new(),
        Vec::new(),
        None,
        audit_limits(),
    ) {
        Ok(input) => input,
        Err(_) => unreachable_fixture(),
    };
    let report = audit(&input);
    assert!(
        has_finding!(&report,        TerrainLodAuditFinding::DisplayLodNotTileLevel { lod, .. } if lod == u32::from(LEVEL) - 1)
    );
}

/// A display morph whose ladder width differs from the bake's is a different
/// transition, not the one the collision surface was built for.
#[test]
fn a_mismatched_morph_ladder_is_reported() {
    let tile = key(LEVEL, 0, 0);
    let heights = lattice(LEVEL);
    let collision = bake(tile, &heights, fine(), CollisionMorphMode::DisplayBlend);
    let narrower = weight(1, 1);
    let surface = match DisplaySurface::new(5, heights) {
        Ok(surface) => surface,
        Err(_) => unreachable_fixture(),
    };
    let display = DisplayTileLod::new(tile, u32::from(LEVEL), narrower, DISPLAY_FP, surface);
    let audited = match AuditedTile::new(display, collision) {
        Ok(audited) => audited,
        Err(_) => unreachable_fixture(),
    };
    let input = match TerrainLodAuditInput::new(
        Vec::from([audited]),
        Vec::new(),
        Vec::new(),
        None,
        audit_limits(),
    ) {
        Ok(input) => input,
        Err(_) => unreachable_fixture(),
    };
    let report = audit(&input);
    assert!(has_finding!(
        &report,
        TerrainLodAuditFinding::MorphLadderMismatch {
            display_delta: 1,
            collision_delta: 2,
            ..
        }
    ));
}

/// A grandparent-scale neighbour is a two-level step, which the 2:1 ladder
/// refuses at the first admitted delta.
#[test]
fn a_neighbour_two_levels_coarser_is_reported() {
    // A level-0 tile cannot carry a morph band, so the coarse side is the
    // cross-face level-1 neighbour two coarsening steps above the fine tile:
    // (2, 0) at level 3 -> parent (1, 0) at level 2 -> its west neighbour
    // (0, 0) at level 1 -> that tile's parent's west neighbour at level 1.
    let fine = tile_frame(key(3, 2, 0), weight(3, 3));
    let coarse_key = key(1, 0, 0).neighbor(EDGE);
    let coarse = tile_frame(coarse_key, weight(1, 1));
    let input = match TerrainLodAuditInput::new(
        Vec::from([fine, coarse]),
        Vec::new(),
        Vec::new(),
        None,
        audit_limits(),
    ) {
        Ok(input) => input,
        Err(_) => unreachable_fixture(),
    };
    let report = audit(&input);
    assert!(report.max_neighbor_delta() >= 2);
    assert!(
        has_finding!(&report,        TerrainLodAuditFinding::NeighborDeltaExceeded { delta, admitted, .. }
            if delta >= 2 && admitted == 1)
    );
}

/// A seam row whose partner is absent from the frame is reported, because the
/// crack it guards against cannot be welded from this frame alone.
#[test]
fn an_unpaired_seam_is_reported() {
    let row = seam_row(
        FaceEdge::new(CubeFace::PositiveZ, EDGE),
        2,
        seam_vertices(2, None, None),
    );
    let input = match TerrainLodAuditInput::new(
        Vec::new(),
        Vec::new(),
        Vec::from([row]),
        None,
        audit_limits(),
    ) {
        Ok(input) => input,
        Err(_) => unreachable_fixture(),
    };
    let report = audit(&input);
    assert_eq!(report.finding_count(), 1, "{:?}", report.findings());
    assert!(has_finding!(
        &report,
        TerrainLodAuditFinding::SeamUnpaired { .. }
    ));
}

/// Two rows on the same edge at the same level must be the same row: the same
/// edge cannot carry two different vertex streams.
#[test]
fn seam_rows_that_disagree_at_one_lod_are_reported() {
    let plain = seam_vertices(2, None, None);
    let shifted = seam_vertices(2, Some((2, 0.5)), None);
    let row_a = seam_row(FaceEdge::new(CubeFace::PositiveZ, EDGE), 2, plain);
    let row_b = seam_row(FaceEdge::new(CubeFace::PositiveZ, EDGE), 2, shifted);
    let input = match TerrainLodAuditInput::new(
        Vec::new(),
        Vec::new(),
        Vec::from([row_a, row_b]),
        None,
        audit_limits(),
    ) {
        Ok(input) => input,
        Err(_) => unreachable_fixture(),
    };
    let report = audit(&input);
    assert!(has_finding!(
        &report,
        TerrainLodAuditFinding::SeamDuplicateDiverges { lod: 2, .. }
    ));
}

/// A seam wider than the shipped ladder (eight levels) is refused before any
/// vertex is mapped, and the reported delta is the real one.
#[test]
fn a_seam_beyond_the_ladder_width_is_reported() {
    let coarse = seam_row(
        FaceEdge::new(CubeFace::PositiveZ, EDGE),
        0,
        seam_vertices(0, None, None),
    );
    let fine = seam_row(neighbor_edge(), 9, seam_vertices(9, None, None));
    let input = match TerrainLodAuditInput::new(
        Vec::new(),
        Vec::new(),
        Vec::from([coarse, fine]),
        None,
        audit_limits(),
    ) {
        Ok(input) => input,
        Err(_) => unreachable_fixture(),
    };
    let report = audit(&input);
    assert!(has_finding!(
        &report,
        TerrainLodAuditFinding::SeamDeltaExceeded { delta: 9, .. }
    ));
}

/// A half-metre crack at one coarse anchor exceeds the quarter-metre budget, and
/// the finding names the anchor and the fine sample it was compared against.
#[test]
fn a_seam_gap_beyond_the_limit_is_reported() {
    let coarse = seam_row(
        FaceEdge::new(CubeFace::PositiveZ, EDGE),
        1,
        seam_vertices(1, Some((1, 0.5)), None),
    );
    let fine = seam_row(neighbor_edge(), 2, seam_vertices(2, None, None));
    let input = match TerrainLodAuditInput::new(
        Vec::new(),
        Vec::new(),
        Vec::from([coarse, fine]),
        None,
        audit_limits(),
    ) {
        Ok(input) => input,
        Err(_) => unreachable_fixture(),
    };
    let report = audit(&input);
    assert!(has_finding!(
        &report,
        TerrainLodAuditFinding::SeamGapExceeded {
            index: 1,
            neighbor_index: 2,
            ..
        }
    ));
}

/// A normal that turns ninety degrees between the two sides is steeper than the
/// admitted cosine, at the very anchor whose neighbour was flipped.
#[test]
fn a_seam_normal_that_turns_is_reported() {
    let coarse = seam_row(
        FaceEdge::new(CubeFace::PositiveZ, EDGE),
        1,
        seam_vertices(1, None, None),
    );
    let fine = seam_row(neighbor_edge(), 2, seam_vertices(2, None, Some(2)));
    let input = match TerrainLodAuditInput::new(
        Vec::new(),
        Vec::new(),
        Vec::from([coarse, fine]),
        None,
        audit_limits(),
    ) {
        Ok(input) => input,
        Err(_) => unreachable_fixture(),
    };
    let report = audit(&input);
    assert!(has_finding!(
        &report,
        TerrainLodAuditFinding::SeamNormalMismatch {
            index: 1,
            neighbor_index: 2,
            ..
        }
    ));
}

/// When the weld refuses for a reason no single sample explains (here a vertex
/// budget the criteria cannot afford), the report still names the pair instead
/// of silently passing it.
#[test]
fn a_seam_refused_by_the_weld_is_reported() {
    // The four weld budgets are widened by the audit, so the refusal this test
    // needs is a criterion one: both rows sit 2 km out, past the 1 km limit,
    // yet agree sample for sample, so no single-sample check can name it.
    let tight = FaceSeamLimits {
        max_abs_coordinate: 1.0e6,
        ..CRITERIA
    };
    let limits =
        TerrainLodAuditLimits::new(8, 4, 8, 1 << 22, 1 << 22, 1 << 30, 1 << 30, 1, 2, 0, tight);
    let coarse = seam_row(
        FaceEdge::new(CubeFace::PositiveZ, EDGE),
        1,
        translated(seam_vertices(1, None, None), 2.0e6),
    );
    let fine = seam_row(
        neighbor_edge(),
        2,
        translated(seam_vertices(2, None, None), 2.0e6),
    );
    let input = match TerrainLodAuditInput::new(
        Vec::new(),
        Vec::new(),
        Vec::from([coarse, fine]),
        None,
        limits,
    ) {
        Ok(input) => input,
        Err(_) => unreachable_fixture(),
    };
    let report = audit(&input);
    assert!(has_finding!(
        &report,
        TerrainLodAuditFinding::SeamRejected { .. }
    ));
}

/// A switch window whose tile has no frame entry cannot be checked against a
/// live surface, and is reported rather than skipped.
#[test]
fn a_switch_window_without_its_tile_is_reported() {
    let tile = key(LEVEL, 0, 0);
    let heights = lattice(LEVEL);
    let active = bake(tile, &heights, fine(), CollisionMorphMode::DisplayBlend);
    let state = CollisionSwitchState::new(active);
    let input = match TerrainLodAuditInput::new(
        Vec::new(),
        Vec::from([state]),
        Vec::new(),
        None,
        audit_limits(),
    ) {
        Ok(input) => input,
        Err(_) => unreachable_fixture(),
    };
    let report = audit(&input);
    assert!(
        has_finding!(&report,        TerrainLodAuditFinding::SwitchTileMissing { tile: reported } if reported == tile)
    );
}

/// A window blending into a tile other than its own cannot be a window, and the
/// report names both tiles.
#[test]
fn a_switch_window_across_tiles_is_reported() {
    let near = key(LEVEL, 0, 0);
    let far = key(LEVEL, 1, 0);
    let heights = lattice(LEVEL);
    let active = bake(near, &heights, fine(), CollisionMorphMode::DisplayBlend);
    let mut state = CollisionSwitchState::new(active);
    let outgoing = bake(
        far,
        &lattice(LEVEL),
        weight(1, 2),
        CollisionMorphMode::DisplayBlend,
    );
    let switch_limits =
        CollisionSwitchLimits::new(1 << 26, 1 << 27, 1 << 26, 1 << 22, 1 << 26, 1.0e6);
    // The switch installs the new surface as the active one, so the window now
    // belongs to `far`; framing `far` leaves the outgoing `near` as a partner
    // from another tile.
    let committed = tile_frame(far, fine());
    let report = match state.switch(outgoing, switch_limits) {
        Ok(_) => {
            let input = match TerrainLodAuditInput::new(
                Vec::from([committed]),
                Vec::from([state]),
                Vec::new(),
                None,
                audit_limits(),
            ) {
                Ok(input) => input,
                Err(_) => unreachable_fixture(),
            };
            audit(&input)
        }
        Err(_) => unreachable_fixture(),
    };
    assert!(has_finding!(
        &report,
        TerrainLodAuditFinding::SwitchTileMismatch { .. }
    ));
}

/// A frame that commits a third surface while a window claims two others is
/// inconsistent with its own window, and the finding carries all three
/// fingerprints so the disagreement is auditable.
#[test]
fn a_window_whose_committed_surface_is_a_third_one_is_reported() {
    let tile = key(LEVEL, 0, 0);
    let heights = lattice(LEVEL);
    let active = bake(tile, &heights, fine(), CollisionMorphMode::DisplayBlend);
    let outgoing = bake(
        tile,
        &heights,
        weight(1, 2),
        CollisionMorphMode::DisplayBlend,
    );
    let committed = frame_tile(LEVEL, 0, 0, weight(0, 2));
    let mut state = CollisionSwitchState::new(active);
    let switch_limits =
        CollisionSwitchLimits::new(1 << 26, 1 << 27, 1 << 26, 1 << 22, 1 << 26, 1.0e6);
    if state.switch(outgoing, switch_limits).is_err() {
        unreachable_fixture();
    }
    let input = match TerrainLodAuditInput::new(
        Vec::from([committed]),
        Vec::from([state]),
        Vec::new(),
        None,
        audit_limits(),
    ) {
        Ok(input) => input,
        Err(_) => unreachable_fixture(),
    };
    let report = audit(&input);
    assert!(has_finding!(
        &report,
        TerrainLodAuditFinding::WindowRepresentationNotResident {
            outgoing_fingerprint: Some(_),
            ..
        }
    ));
}

/// A display surface whose side is not the collision lattice's side cannot be
/// compared sample for sample, so the shape is named instead of guessed at.
#[test]
fn a_display_surface_off_the_collision_lattice_is_reported() {
    let tile = key(LEVEL, 0, 0);
    let heights = lattice(LEVEL);
    let collision = bake(tile, &heights, fine(), CollisionMorphMode::DisplayBlend);
    let surface = match DisplaySurface::new(9, lattice(3)) {
        Ok(surface) => surface,
        Err(_) => unreachable_fixture(),
    };
    let display = DisplayTileLod::new(tile, u32::from(LEVEL), fine(), DISPLAY_FP, surface);
    let audited = match AuditedTile::new(display, collision) {
        Ok(audited) => audited,
        Err(_) => unreachable_fixture(),
    };
    let input = match TerrainLodAuditInput::new(
        Vec::from([audited]),
        Vec::new(),
        Vec::new(),
        None,
        audit_limits(),
    ) {
        Ok(input) => input,
        Err(_) => unreachable_fixture(),
    };
    let report = audit(&input);
    assert!(has_finding!(
        &report,
        TerrainLodAuditFinding::DisplaySurfaceShape {
            side: 9,
            expected: 5,
            ..
        }
    ));
}

/// Drawing above the collision surface is a player standing inside the ground:
/// the coverage contract fails at the first such sample, with both heights.
#[test]
fn a_display_above_the_collision_is_not_covered() {
    let tile = key(LEVEL, 0, 0);
    let heights = lattice(LEVEL);
    let collision = bake(tile, &heights, fine(), CollisionMorphMode::DisplayBlend);
    let mut display_heights = heights.clone();
    display_heights[6] += 0.5;
    let audited = audited(tile, collision, &display_heights, fine());
    let input = match TerrainLodAuditInput::new(
        Vec::from([audited]),
        Vec::new(),
        Vec::new(),
        None,
        audit_limits(),
    ) {
        Ok(input) => input,
        Err(_) => unreachable_fixture(),
    };
    let report = audit(&input);
    assert!(has_finding!(
        &report,
        TerrainLodAuditFinding::DisplayNotCovered { index: 6, .. }
    ));
    assert!(report.max_display_gap() >= 0.5);
}

/// Drawing below the collision surface by more than the mode admits means the
/// drawn ground is not the collision surface; the finding carries the gap.
#[test]
fn a_display_far_below_the_collision_exceeds_the_bound() {
    let tile = key(LEVEL, 0, 0);
    let heights = lattice(LEVEL);
    let collision = bake(tile, &heights, fine(), CollisionMorphMode::DisplayBlend);
    let mut display_heights = heights.clone();
    display_heights[6] -= 1.0;
    let audited = audited(tile, collision, &display_heights, fine());
    let input = match TerrainLodAuditInput::new(
        Vec::from([audited]),
        Vec::new(),
        Vec::new(),
        None,
        audit_limits(),
    ) {
        Ok(input) => input,
        Err(_) => unreachable_fixture(),
    };
    let report = audit(&input);
    assert!(has_finding!(
        &report,
        TerrainLodAuditFinding::DisplayExceedsBound { index: 6, .. }
    ));
    assert!(!has_finding!(
        &report,
        TerrainLodAuditFinding::DisplayNotCovered { .. }
    ));
}

/// A nav grid derived from a tile the frame does not carry cannot be checked,
/// and is reported with the tile it names.
#[test]
fn a_nav_grid_without_its_tile_is_reported() {
    let tile = key(LEVEL, 0, 0);
    let heights = lattice(LEVEL);
    let collision = bake(tile, &heights, fine(), CollisionMorphMode::DisplayBlend);
    let nav = nav_grid(&collision, LEVEL, None);
    let input = match TerrainLodAuditInput::new(
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Some(nav),
        audit_limits(),
    ) {
        Ok(input) => input,
        Err(_) => unreachable_fixture(),
    };
    let report = audit(&input);
    assert!(
        has_finding!(&report,        TerrainLodAuditFinding::NavTileMissing { tile: reported } if reported == tile)
    );
}

/// A nav grid built from a different collision surface than the one the frame
/// installs is reported at the field that differs (here the fingerprint).
#[test]
fn a_nav_grid_from_another_surface_is_reported() {
    let tile = key(LEVEL, 0, 0);
    let heights = lattice(LEVEL);
    let collision = bake(tile, &heights, fine(), CollisionMorphMode::DisplayBlend);
    let heightfield = coll_for_nav(&collision, LEVEL);
    let lattice_view = match NavLattice::new(LEVEL, 1000, &heightfield, &[]) {
        Ok(view) => view,
        Err(_) => unreachable_fixture(),
    };
    let source = NavSource::new(
        collision.kind(),
        tile,
        collision.lod(),
        collision.fingerprint() ^ 1,
    );
    let limits = NavBuildLimits::new(1 << 20, 1 << 20, 1 << 26, 1 << 24, 10_000, 4096);
    let nav = match build_nav_grid(&lattice_view, source, limits) {
        Ok(grid) => grid,
        Err(_) => unreachable_fixture(),
    };
    let audited = audited(tile, collision, &heights, fine());
    let input = match TerrainLodAuditInput::new(
        Vec::from([audited]),
        Vec::new(),
        Vec::new(),
        Some(nav),
        audit_limits(),
    ) {
        Ok(input) => input,
        Err(_) => unreachable_fixture(),
    };
    let report = audit(&input);
    assert!(has_finding!(
        &report,
        TerrainLodAuditFinding::NavSourceMismatch {
            field: NavSourceField::Fingerprint,
            ..
        }
    ));
}

/// A nav sample a whole step above the collision height exceeds the admitted
/// millimetre delta, and the finding names the sample and both heights.
#[test]
fn a_nav_sample_off_the_collision_height_is_reported() {
    let tile = key(LEVEL, 0, 0);
    let heights = lattice(LEVEL);
    let collision = bake(tile, &heights, fine(), CollisionMorphMode::DisplayBlend);
    let nav = nav_grid(&collision, LEVEL, Some((6, 1000)));
    let audited = audited(tile, collision, &heights, fine());
    let input = match TerrainLodAuditInput::new(
        Vec::from([audited]),
        Vec::new(),
        Vec::new(),
        Some(nav),
        audit_limits(),
    ) {
        Ok(input) => input,
        Err(_) => unreachable_fixture(),
    };
    let report = audit(&input);
    assert!(has_finding!(
        &report,
        TerrainLodAuditFinding::NavSampleMismatch {
            index: 6,
            delta_mm: 1000,
            ..
        }
    ));
}

/// The work budget is a refusal, never a truncated pass: one unit short of the
/// frame's own cost fails the whole audit.
#[test]
fn the_work_budget_refuses_instead_of_truncating() {
    let full = audit(&legal_input(audit_limits()));
    let needed = full.work_units();
    assert!(needed > 0);
    // Exactly the work the frame needs is admitted and stays clean; one unit
    // less is refused with the shortfall named, never silently part-audited.
    assert!(audit(&legal_input(limits_with_work(needed))).is_clean());
    match audit_terrain_lod(&legal_input(limits_with_work(needed - 1))) {
        Ok(report) => panic!("a short work budget reported {:?}", report.findings()),
        Err(error) => match error {
            TerrainLodAuditError::WorkLimit { required, limit } => {
                assert!(required > limit);
                assert_eq!(limit, needed - 1);
            }
            other => panic!("expected a work refusal, got {other:?}"),
        },
    }
}

/// The byte budget is likewise a refusal: the peak the frame needed, minus one,
/// is not enough.
#[test]
fn the_byte_budget_refuses_instead_of_truncating() {
    let full = audit(&legal_input(audit_limits()));
    let peak = full.peak_bytes();
    assert!(peak > 0);
    assert!(audit(&legal_input(limits_with_bytes(peak))).is_clean());
    match audit_terrain_lod(&legal_input(limits_with_bytes(peak - 1))) {
        Ok(report) => panic!("a short byte budget reported {:?}", report.findings()),
        Err(error) => match error {
            TerrainLodAuditError::ByteLimit { required, limit } => {
                assert!(required > limit);
                assert_eq!(limit, peak - 1);
            }
            other => panic!("expected a byte refusal, got {other:?}"),
        },
    }
}

/// The sample budget is checked before any sampling, so an insufficient budget
/// costs nothing and still fails closed.
#[test]
fn the_sample_budget_is_checked_up_front() {
    let full = audit(&legal_input(audit_limits()));
    let needed = full.display_samples();
    assert_eq!(needed, 2 * 25);
    assert!(audit(&legal_input(limits_with_samples(needed))).is_clean());
    match audit_terrain_lod(&legal_input(limits_with_samples(needed - 1))) {
        Ok(report) => panic!("a short sample budget reported {:?}", report.findings()),
        Err(error) => match error {
            TerrainLodAuditError::SampleLimit { count, limit } => {
                assert!(count > limit as u64);
                assert_eq!(limit, needed - 1);
            }
            other => panic!("expected a sample refusal, got {other:?}"),
        },
    }
}

/// The tile budget is a refusal as well, so a frame larger than the auditor's
/// budget is never partially audited.
#[test]
fn the_tile_budget_is_enforced() {
    let full = audit(&legal_input(audit_limits()));
    let needed = full.tiles();
    assert_eq!(needed, 2);
    assert!(audit(&legal_input(limits_with_tiles(needed))).is_clean());
    match audit_terrain_lod(&legal_input(limits_with_tiles(needed - 1))) {
        Ok(report) => panic!("a short tile budget reported {:?}", report.findings()),
        Err(error) => match error {
            TerrainLodAuditError::TileLimit { count, limit } => {
                assert!(count > limit);
                assert_eq!(limit, needed - 1);
            }
            other => panic!("expected a tile refusal, got {other:?}"),
        },
    }
}

/// The millimetre lattice for `level`, read back from the analytic surface, so a
/// nav grid and its collision surface really do describe one surface.
fn coll_for_nav(_collision: &RegionCollisionRepresentation, level: u8) -> Vec<i32> {
    let heights = lattice(level);
    let mut out = Vec::with_capacity(heights.len());
    for sample in heights {
        match nav_height_mm_from_metres(sample) {
            Ok(mm) => out.push(mm),
            Err(_) => unreachable_fixture(),
        }
    }
    out
}

/// A sample the collision surface cannot answer is reported instead of being
/// skipped: an unanswered sample is not a passing sample.
#[test]
fn a_sample_the_surface_cannot_answer_is_reported() {
    // A dual-contoured patch covering only the lower-left quarter of the
    // lattice: the far corner is real tile space with no surface over it.
    let level = LEVEL;
    let side = (1usize << u32::from(level)) + 1;
    let heights = lattice(level);
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    for z in 0..side / 2 {
        for x in 0..side / 2 {
            let first = ((z * (side / 2) + x) * 4) as u32;
            positions.extend_from_slice(&[
                [x as f32, heights[z * side + x], z as f32],
                [(x + 1) as f32, heights[z * side + x + 1], z as f32],
                [x as f32, heights[(z + 1) * side + x], (z + 1) as f32],
                [
                    (x + 1) as f32,
                    heights[(z + 1) * side + x + 1],
                    (z + 1) as f32,
                ],
            ]);
            for _ in 0..4 {
                normals.push([0.0, 1.0, 0.0]);
            }
            indices.extend_from_slice(&[first, first + 1, first + 2]);
            indices.extend_from_slice(&[first + 1, first + 3, first + 2]);
        }
    }
    let limits =
        DcCollisionLodLimits::new(1 << 22, 1 << 22, 1 << 28, 1 << 26, 1.0e6, u32::from(level));
    let collision =
        match build_dc_collision_lod(key(level, 0, 0), &positions, &normals, &indices, limits) {
            Ok(representation) => RegionCollisionRepresentation::DualContouring(representation),
            Err(_) => unreachable_fixture(),
        };
    let display = DisplayTileLod::new(
        key(level, 0, 0),
        u32::from(level),
        fine(),
        DISPLAY_FP,
        match DisplaySurface::new((1u32 << level) + 1, heights.clone()) {
            Ok(surface) => surface,
            Err(_) => unreachable_fixture(),
        },
    );
    let tile = match AuditedTile::new(display, collision) {
        Ok(tile) => tile,
        Err(_) => unreachable_fixture(),
    };
    let subsurface = tile.collision().clone();
    let input = match TerrainLodAuditInput::new(
        Vec::from([tile]),
        Vec::new(),
        Vec::new(),
        Some(nav_grid(&subsurface, level, None)),
        audit_limits(),
    ) {
        Ok(input) => input,
        Err(_) => unreachable_fixture(),
    };
    let report = audit(&input);
    assert!(has_finding!(
        &report,
        TerrainLodAuditFinding::SampleUnavailable { .. }
    ));
}

/// A nav grid whose lattice spacing is not the collision lattice's metre is
/// refused, because its samples and the collision's are not the same points.
#[test]
fn a_nav_grid_at_another_spacing_is_reported() {
    let tile = frame_tile(LEVEL, 0, 0, fine());
    let nav = nav_grid_spaced(tile.collision(), LEVEL, 500, None);
    let input = match TerrainLodAuditInput::new(
        Vec::from([tile]),
        Vec::new(),
        Vec::new(),
        Some(nav),
        audit_limits(),
    ) {
        Ok(input) => input,
        Err(_) => unreachable_fixture(),
    };
    let report = audit(&input);
    assert!(has_finding!(
        &report,
        TerrainLodAuditFinding::NavSpacingUnsupported { .. }
    ));
}

/// The budget the report reports is the published constant times the counted
/// items, not a number the auditor invented: the accounting is auditable too.
#[test]
fn the_budget_accounting_follows_the_published_constants() {
    let input = legal_input(audit_limits());
    let report = audit(&input);
    let tiles = report.tiles() as u64;
    let probes = 2 + u64::from(input.limits().max_ancestor_probe);
    let samples_per_tile = 25;
    let mut expected = AUDIT_WORK_PER_TILE * tiles
        + AUDIT_WORK_PER_NEIGHBOR * 4 * probes * tiles
        // One candidate pair test for two rows, and neither is welded (equal
        // LOD), so no vertex folding is charged.
        + AUDIT_WORK_PER_SEAM_PAIR_TEST
        // The nav grid's 25 samples.
        + AUDIT_WORK_PER_SAMPLE * samples_per_tile;
    for tile in input.tiles() {
        expected +=
            (tile.collision().work_units() as u64 + AUDIT_WORK_PER_SAMPLE) * samples_per_tile;
    }
    assert_eq!(report.work_units(), expected);
    assert_eq!(
        report.peak_bytes(),
        AUDIT_BYTES_PER_TILE * 2 + AUDIT_BYTES_PER_NAV_SAMPLE * 25
    );
}
