//! Unit tests for the multi-level (`|ΔLOD| >= 2`) mixed-LOD seam stitcher.
//!
//! The invariants are checked from the outside through the public ABI only, and
//! they are deliberately re-derived here instead of trusting the module's own
//! validator:
//!
//! * the sheet is a manifold strip: every interior edge belongs to exactly two
//!   triangles traversed in opposite directions and nothing is shared by three,
//!   so there is no T-junction and no crack;
//! * the sheet's boundary is *exactly* the coarse rail, the fine rail, and (for
//!   an open seam) the `2d` ladder cross-sections, matched bitwise on positions;
//! * every triangle has non-zero area, faces the same way as its vertex normals,
//!   and every index is in bounds;
//! * the vertex, triangle, interior-edge, boundary-edge, work and byte counts
//!   equal the closed-form formulas for any `d` in `1..=4` and any span `S`;
//! * `|ΔLOD| == 1` is byte-identical to the shipped [`DcLodTransition`], and every
//!   band of a `d >= 2` sheet reproduces the shipped two-to-one fan exactly;
//! * equal inputs produce byte-identical output, budgets fail closed, and the
//!   result appends onto a dual-contoured index stream without rebasing mistakes.

use super::*;
use alloc::vec::Vec;

/// Failure of a test-driven invariant, or of the code under test.
enum TestError {
    /// The seam stitcher rejected an input the test expected it to accept.
    MultiLevel(DcMultiLevelError),
    /// The shipped two-to-one stitcher rejected a rail the test built.
    Transition(DcTransitionError),
    /// A checked invariant does not hold.
    Invariant(&'static str),
}

// The runtime prints a failing test's `Debug` output, so the message carries the
// underlying error instead of a bare variant name.
impl core::fmt::Debug for TestError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::MultiLevel(error) => write!(formatter, "multi-level error: {error:?}"),
            Self::Transition(error) => write!(formatter, "transition error: {error:?}"),
            Self::Invariant(message) => write!(formatter, "invariant violated: {message}"),
        }
    }
}

impl From<DcMultiLevelError> for TestError {
    fn from(error: DcMultiLevelError) -> Self {
        Self::MultiLevel(error)
    }
}

impl From<DcTransitionError> for TestError {
    fn from(error: DcTransitionError) -> Self {
        Self::Transition(error)
    }
}

/// Returns `Err(Invariant)` when `condition` is false.
fn invariant(condition: bool, message: &'static str) -> Result<(), TestError> {
    if condition {
        Ok(())
    } else {
        Err(TestError::Invariant(message))
    }
}

/// Generous budgets, tightened per test where a budget is the subject.
fn limits(max_delta: u32) -> DcMultiLevelLimits {
    DcMultiLevelLimits {
        max_delta,
        max_vertices: 1 << 22,
        max_triangles: 1 << 22,
        max_work_units: 1 << 26,
        max_bytes: 1 << 28,
        max_abs_coordinate: 1.0e6,
    }
}

/// The same budgets expressed for the shipped single-level entry point.
fn transition_limits() -> DcTransitionLimits {
    DcTransitionLimits {
        max_vertices: 1 << 22,
        max_triangles: 1 << 22,
        max_work_units: 1 << 26,
        max_bytes: 1 << 28,
        max_abs_coordinate: 1.0e6,
    }
}

/// Builds an admitted seam request.
fn seam(owner: u32, neighbor: u32) -> Result<DcMultiLevelSeam, TestError> {
    Ok(DcMultiLevelSeam::new(owner, neighbor)?)
}

/// A rail vertex on the `z` axis with a `+y` normal.
fn straight_vertex(x: f32, z: f32, param: DcFaceParam) -> DcTransitionRailVertex {
    DcTransitionRailVertex {
        position: [x, 0.0, z],
        normal: [0.0, 1.0, 0.0],
        face_uv: param,
    }
}

/// Two open rails of `segments` coarse segments subdivided by `2^delta`.
///
/// The coarse rail sits at `x = -0.25` and the fine rail at `x = +0.25`, both
/// spanning `z` in `0..=segments`, so the stitched strip is planar, tiles a
/// rectangle and has `+y` normals throughout.
fn open_rails(
    segments: u32,
    delta: u32,
) -> Result<(DcTransitionRail, DcTransitionRail), TestError> {
    let step = 1u32 << delta;
    let mut coarse = Vec::new();
    for k in 0..=segments {
        coarse.push(straight_vertex(
            -0.25,
            k as f32,
            DcFaceParam::new(0, k * step),
        ));
    }
    let mut fine = Vec::new();
    for j in 0..=segments * step {
        let z = j as f32 / step as f32;
        fine.push(straight_vertex(0.25, z, DcFaceParam::new(0, j)));
    }
    Ok((
        DcTransitionRail::open(coarse)?,
        DcTransitionRail::open(fine)?,
    ))
}

/// The `u`/`v` parameters of one counter-clockwise square ring, spaced by `step`.
///
/// The first parameter is `(0, 0)` and consecutive parameters step one axis by
/// exactly `step`, including the wrap from the last parameter back to the first.
fn perimeter_params(side: u32, step: u32) -> Vec<DcFaceParam> {
    let steps = 4 * side / step;
    let mut params = Vec::new();
    for index in 0..steps {
        let distance = index * step;
        let along = distance % side;
        let param = match distance / side {
            0 => DcFaceParam::new(along, 0),
            1 => DcFaceParam::new(side, along),
            2 => DcFaceParam::new(side - along, side),
            _ => DcFaceParam::new(0, side - along),
        };
        params.push(param);
    }
    params
}

/// Places a ring parameter on the `x = 0` plane, inset `inset` from the border.
fn ring_position(param: DcFaceParam, side: u32, inset: f32) -> [f32; 3] {
    let mut u = param.u() as f32 * 0.5;
    let mut v = param.v() as f32 * 0.5;
    if param.u() == 0 {
        u += inset;
    }
    if param.u() == side {
        u -= inset;
    }
    if param.v() == 0 {
        v += inset;
    }
    if param.v() == side {
        v -= inset;
    }
    [0.0, u, v]
}

/// Two closed square rings; the fine ring is inset so the strip is an annulus.
fn closed_rails(cells: u32, delta: u32) -> Result<(DcTransitionRail, DcTransitionRail), TestError> {
    let step = 1u32 << delta;
    let side = cells * step;
    let mut coarse = Vec::new();
    for param in perimeter_params(side, step) {
        coarse.push(DcTransitionRailVertex {
            position: ring_position(param, side, 0.0),
            normal: [1.0, 0.0, 0.0],
            face_uv: param,
        });
    }
    let mut fine = Vec::new();
    for param in perimeter_params(side, 1) {
        fine.push(DcTransitionRailVertex {
            position: ring_position(param, side, 0.2),
            normal: [1.0, 0.0, 0.0],
            face_uv: param,
        });
    }
    Ok((
        DcTransitionRail::closed(coarse)?,
        DcTransitionRail::closed(fine)?,
    ))
}

/// Builds a rail from explicit vertices, preserving the closure flag.
fn rail(
    vertices: Vec<DcTransitionRailVertex>,
    closed: bool,
) -> Result<DcTransitionRail, TestError> {
    Ok(DcTransitionRail::new(vertices, closed)?)
}

/// Both rails of a hand-written parameter lattice, placed on the `x = 0` plane.
fn lattice_rails(
    coarse_params: &[DcFaceParam],
    fine_params: &[DcFaceParam],
    closed: bool,
) -> Result<(DcTransitionRail, DcTransitionRail), TestError> {
    let mut coarse = Vec::new();
    for param in coarse_params {
        coarse.push(DcTransitionRailVertex {
            position: [0.0, param.u() as f32 * 0.5, param.v() as f32 * 0.5],
            normal: [1.0, 0.0, 0.0],
            face_uv: *param,
        });
    }
    let mut fine = Vec::new();
    for param in fine_params {
        fine.push(DcTransitionRailVertex {
            position: [0.5, param.u() as f32 * 0.5, param.v() as f32 * 0.5],
            normal: [1.0, 0.0, 0.0],
            face_uv: *param,
        });
    }
    Ok((rail(coarse, closed)?, rail(fine, closed)?))
}

/// `2^(delta+1) - 1` vertices per coarse segment, plus the open-seam rails.
fn formula_vertices(segments: u32, delta: u32, extra: usize) -> usize {
    segments as usize * ((1usize << (delta + 1)) - 1) + (delta as usize + 1) * extra
}

/// `3 * (2^delta - 1)` triangles per coarse segment.
fn formula_triangles(segments: u32, delta: u32) -> usize {
    3 * segments as usize * ((1usize << delta) - 1)
}

/// Coarse rail plus fine rail plus `2d` ladder cross-sections for an open seam.
fn formula_boundary(segments: u32, delta: u32, extra: usize) -> usize {
    segments as usize * (1 + (1usize << delta)) + 2 * delta as usize * extra
}

/// `4 * 2^d - 5` interior edges per coarse segment, minus the `d` open rungs.
fn formula_interior(segments: u32, delta: u32, extra: usize) -> usize {
    segments as usize * (4 * (1usize << delta) - 5) - delta as usize * extra
}

/// The exact band work budget: `8·S_i + 2·(L_i + L_i+1) + 81·S_i` per band.
fn formula_work(segments: u32, delta: u32, extra: usize) -> usize {
    let mut total = 0;
    for level in 0..delta as usize {
        let level_segments = (segments as usize) << level;
        let lower_len = level_segments + extra;
        let upper_len = ((segments as usize) << (level + 1)) + extra;
        total += 8 * level_segments + 2 * (lower_len + upper_len) + 81 * level_segments;
    }
    total
}

/// The key of a directed edge `a -> b`.
fn edge_key(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | b as u64
}

/// Orders an undirected edge low to high.
fn undirected(a: u32, b: u32) -> (u32, u32) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Sorted `(value, multiplicity)` groups of a sorted key list.
fn count_groups(sorted: &[u64]) -> Vec<(u64, usize)> {
    let mut groups = Vec::new();
    let mut start = 0usize;
    while start < sorted.len() {
        let mut end = start + 1;
        while end < sorted.len() && sorted[end] == sorted[start] {
            end += 1;
        }
        groups.push((sorted[start], end - start));
        start = end;
    }
    groups
}

/// Number of times `key` occurs in the sorted list.
fn count_occurrences(sorted: &[u64], key: u64) -> usize {
    let lower = sorted.partition_point(|candidate| *candidate < key);
    let upper = sorted.partition_point(|candidate| *candidate <= key);
    upper - lower
}

/// One undirected edge identified by the bit patterns of its two positions.
type PositionEdge = ([u32; 3], [u32; 3]);

/// The undirected position pair of one edge, ordered canonical.
fn position_edge(positions: &[[f32; 3]], a: u32, b: u32) -> ([u32; 3], [u32; 3]) {
    let first = positions[a as usize].map(f32::to_bits);
    let second = positions[b as usize].map(f32::to_bits);
    if first <= second {
        (first, second)
    } else {
        (second, first)
    }
}

/// Asserts the sheet is crack-free and matches every count formula.
///
/// This re-derives the pairing, the boundary composition, the winding and the
/// Euler characteristic independently of the module's private validator.
fn check_sheet(
    sheet: &DcMultiLevelTransition,
    closed: bool,
    segments: u32,
    delta: u32,
) -> Result<(), TestError> {
    let extra = usize::from(!closed);
    let stats = sheet.stats();
    invariant(stats.levels == delta, "levels")?;
    invariant(stats.segments == segments as usize, "segments")?;
    invariant(
        stats.vertices == formula_vertices(segments, delta, extra),
        "vertex formula",
    )?;
    invariant(
        stats.triangles == formula_triangles(segments, delta),
        "triangle formula",
    )?;
    invariant(
        stats.boundary_edges == formula_boundary(segments, delta, extra),
        "boundary formula",
    )?;
    invariant(
        stats.interior_edges == formula_interior(segments, delta, extra),
        "interior formula",
    )?;
    invariant(
        stats.work_units == formula_work(segments, delta, extra),
        "work formula",
    )?;
    invariant(
        stats.peak_bytes == 24 * stats.vertices + 60 * stats.triangles,
        "byte formula",
    )?;
    invariant(
        stats.coarse_vertices + stats.fine_vertices + stats.synthetic_vertices == stats.vertices,
        "vertex split",
    )?;
    invariant(
        sheet.positions().len() == stats.vertices && sheet.normals().len() == stats.vertices,
        "parallel arrays",
    )?;
    invariant(sheet.indices().len() == 3 * stats.triangles, "index length")?;

    // (c) in-bounds indices, non-degenerate triangles facing their normals.
    for &index in sheet.indices() {
        invariant((index as usize) < stats.vertices, "index in bounds")?;
    }
    let positions = sheet.positions();
    let normals = sheet.normals();
    for triangle in sheet.indices().chunks_exact(3) {
        let [a, b, c] = [
            triangle[0] as usize,
            triangle[1] as usize,
            triangle[2] as usize,
        ];
        let pa = positions[a].map(f64::from);
        let pb = positions[b].map(f64::from);
        let pc = positions[c].map(f64::from);
        let first = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let second = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let face = [
            first[1] * second[2] - first[2] * second[1],
            first[2] * second[0] - first[0] * second[2],
            first[0] * second[1] - first[1] * second[0],
        ];
        let squared = face[0] * face[0] + face[1] * face[1] + face[2] * face[2];
        invariant(squared > 1.0e-12 && squared.is_finite(), "non-degenerate")?;
        let mut facing = 0.0f64;
        for (axis, component) in face.iter().enumerate() {
            facing += component
                * (f64::from(normals[a][axis])
                    + f64::from(normals[b][axis])
                    + f64::from(normals[c][axis]))
                / 3.0;
        }
        invariant(facing > 0.0, "outward winding")?;
    }

    // (a) edge multiplicity: one = boundary, two = interior traversed both ways.
    let mut directed = Vec::new();
    let mut undirected_keys = Vec::new();
    for triangle in sheet.indices().chunks_exact(3) {
        let corners = [triangle[0], triangle[1], triangle[2]];
        for (from, to) in [
            (corners[0], corners[1]),
            (corners[1], corners[2]),
            (corners[2], corners[0]),
        ] {
            directed.push(edge_key(from, to));
            undirected_keys.push(edge_key(from.min(to), from.max(to)));
        }
    }
    directed.sort_unstable();
    undirected_keys.sort_unstable();
    let mut interior = 0usize;
    let mut boundary = 0usize;
    for (key, count) in count_groups(&undirected_keys) {
        let low = (key >> 32) as u32;
        let high = key as u32;
        match count {
            1 => boundary += 1,
            2 => {
                invariant(
                    count_occurrences(&directed, edge_key(low, high)) == 1
                        && count_occurrences(&directed, edge_key(high, low)) == 1,
                    "paired edge traversed both ways",
                )?;
                interior += 1;
            }
            _ => return Err(TestError::Invariant("edge shared by three triangles")),
        }
    }
    invariant(interior == stats.interior_edges, "interior edge count")?;
    invariant(boundary == stats.boundary_edges, "boundary edge count")?;

    // An open ladder is a disk (chi = 1); a closed ladder is an annulus (0).
    let euler = stats.vertices as i64 - (interior + boundary) as i64 + stats.triangles as i64;
    invariant(euler == extra as i64, "euler characteristic")?;
    Ok(())
}

/// Undirected position edges that the sheet's index stream uses exactly once.
fn boundary_position_edges(sheet: &DcMultiLevelTransition) -> Result<Vec<PositionEdge>, TestError> {
    let mut edges = Vec::new();
    for triangle in sheet.indices().chunks_exact(3) {
        let corners = [triangle[0], triangle[1], triangle[2]];
        for (from, to) in [
            (corners[0], corners[1]),
            (corners[1], corners[2]),
            (corners[2], corners[0]),
        ] {
            edges.push(undirected(from, to));
        }
    }
    edges.sort_unstable();
    let positions = sheet.positions();
    let mut boundary = Vec::new();
    let mut start = 0usize;
    while start < edges.len() {
        let mut end = start + 1;
        while end < edges.len() && edges[end] == edges[start] {
            end += 1;
        }
        if end - start == 1 {
            boundary.push(position_edge(positions, edges[start].0, edges[start].1));
        }
        start = end;
    }
    boundary.sort_unstable();
    Ok(boundary)
}

/// The boundary the index stream must produce, derived from the rails alone.
fn expected_boundary(
    sheet: &DcMultiLevelTransition,
    coarse: &DcTransitionRail,
    fine: &DcTransitionRail,
    closed: bool,
) -> Vec<PositionEdge> {
    let mut expected = Vec::new();
    let coarse_positions = coarse
        .vertices()
        .iter()
        .map(|vertex| vertex.position)
        .collect::<Vec<_>>();
    for k in 0..coarse.segments() {
        let next = if k + 1 < coarse.len() { k + 1 } else { 0 };
        expected.push(position_edge(&coarse_positions, k as u32, next as u32));
    }
    let fine_positions = fine
        .vertices()
        .iter()
        .map(|vertex| vertex.position)
        .collect::<Vec<_>>();
    for j in 0..fine.segments() {
        let next = if j + 1 < fine.len() { j + 1 } else { 0 };
        expected.push(position_edge(&fine_positions, j as u32, next as u32));
    }
    if !closed {
        for level in 0..sheet.levels() {
            let lower = sheet.level_vertex_offset(level).unwrap_or(0);
            let upper = sheet.level_vertex_offset(level + 1).unwrap_or(0);
            let lower_last = lower + sheet.level_vertices(level).unwrap_or(0) - 1;
            let upper_last = upper + sheet.level_vertices(level + 1).unwrap_or(0) - 1;
            let positions = sheet.positions();
            expected.push(position_edge(positions, lower as u32, upper as u32));
            expected.push(position_edge(
                positions,
                lower_last as u32,
                upper_last as u32,
            ));
        }
    }
    expected.sort_unstable();
    expected
}

/// One square-ring lattice of `count` unit parameter steps.
fn ring_lattice(count: usize) -> Vec<DcFaceParam> {
    perimeter_params((count / 4) as u32, 1)
}

/// Rebuilds both rails of one ladder band from the sheet's own vertices.
///
/// The face parameters are a *band-local* unit lattice, not the seam's own
/// parameters: the shipped two-to-one builder requires its coarse rail to step
/// exactly `2` per segment, which only the seam's coarsest pair satisfies. The
/// band's connectivity, winding and geometry are unchanged by that relabelling,
/// which is what this oracle compares.
fn band_rails(
    sheet: &DcMultiLevelTransition,
    level: u32,
) -> Result<(DcTransitionRail, DcTransitionRail), TestError> {
    let closed = sheet.stats().coarse_vertices == sheet.stats().segments;
    let lower_offset = sheet
        .level_vertex_offset(level)
        .ok_or(TestError::Invariant("lower offset"))?;
    let lower_len = sheet
        .level_vertices(level)
        .ok_or(TestError::Invariant("lower vertices"))?;
    let upper_offset = sheet
        .level_vertex_offset(level + 1)
        .ok_or(TestError::Invariant("upper offset"))?;
    let upper_len = sheet
        .level_vertices(level + 1)
        .ok_or(TestError::Invariant("upper vertices"))?;
    let lattice = if closed {
        ring_lattice(upper_len)
    } else {
        (0..upper_len)
            .map(|index| DcFaceParam::new(0, index as u32))
            .collect()
    };
    let lower_params = if closed {
        lattice.iter().copied().step_by(2).collect::<Vec<_>>()
    } else {
        (0..lower_len)
            .map(|index| DcFaceParam::new(0, 2 * index as u32))
            .collect::<Vec<_>>()
    };
    let lower = sheet.positions()[lower_offset..lower_offset + lower_len]
        .iter()
        .zip(&sheet.normals()[lower_offset..lower_offset + lower_len])
        .zip(&lower_params)
        .map(|((position, normal), param)| DcTransitionRailVertex {
            position: *position,
            normal: *normal,
            face_uv: *param,
        })
        .collect::<Vec<_>>();
    let upper = sheet.positions()[upper_offset..upper_offset + upper_len]
        .iter()
        .zip(&sheet.normals()[upper_offset..upper_offset + upper_len])
        .zip(&lattice)
        .map(|((position, normal), param)| DcTransitionRailVertex {
            position: *position,
            normal: *normal,
            face_uv: *param,
        })
        .collect::<Vec<_>>();
    Ok((rail(lower, closed)?, rail(upper, closed)?))
}

#[test]
fn open_seams_are_crack_free_for_every_delta_and_span() -> Result<(), TestError> {
    for delta in 1..=4u32 {
        for segments in 1..=4u32 {
            let (coarse, fine) = open_rails(segments, delta)?;
            let sheet =
                DcMultiLevelTransition::build(seam(0, delta)?, &coarse, &fine, limits(delta))?;
            check_sheet(&sheet, false, segments, delta)?;
            // The owner is the coarse side, so the ladder spans the whole delta.
            invariant(sheet.levels() == delta, "levels")?;
            invariant(
                sheet.stats().coarse_vertices == segments as usize + 1,
                "coarse rail",
            )?;
            invariant(
                sheet.stats().fine_vertices == (segments << delta) as usize + 1,
                "fine rail",
            )?;
        }
    }
    Ok(())
}

#[test]
fn closed_seams_wrap_without_cracks() -> Result<(), TestError> {
    for delta in 1..=4u32 {
        for cells in 1..=2u32 {
            let segments = cells * 4;
            let (coarse, fine) = closed_rails(cells, delta)?;
            let sheet =
                DcMultiLevelTransition::build(seam(0, delta)?, &coarse, &fine, limits(delta))?;
            check_sheet(&sheet, true, segments, delta)?;
            // A closed sheet is an annulus: chi = 0 and no open cross-sections.
            invariant(
                sheet.stats().coarse_vertices == segments as usize,
                "closed coarse rail",
            )?;
            invariant(
                sheet.stats().fine_vertices == (segments << delta) as usize,
                "closed fine rail",
            )?;
        }
    }
    Ok(())
}

#[test]
fn boundary_edges_match_both_rails_bitwise() -> Result<(), TestError> {
    for delta in 1..=4u32 {
        for segments in 1..=3u32 {
            let (coarse, fine) = open_rails(segments, delta)?;
            let sheet =
                DcMultiLevelTransition::build(seam(0, delta)?, &coarse, &fine, limits(delta))?;
            let found = boundary_position_edges(&sheet)?;
            let expected = expected_boundary(&sheet, &coarse, &fine, false);
            invariant(found.len() == expected.len(), "open boundary size")?;
            invariant(found == expected, "open boundary bitwise equality")?;
        }
    }
    for delta in 1..=3u32 {
        for cells in 1..=2u32 {
            let (coarse, fine) = closed_rails(cells, delta)?;
            let sheet =
                DcMultiLevelTransition::build(seam(0, delta)?, &coarse, &fine, limits(delta))?;
            let found = boundary_position_edges(&sheet)?;
            let expected = expected_boundary(&sheet, &coarse, &fine, true);
            invariant(found.len() == expected.len(), "closed boundary size")?;
            invariant(found == expected, "closed boundary is exactly both rails")?;
        }
    }
    Ok(())
}

#[test]
fn single_level_entry_is_the_shipped_sheet() -> Result<(), TestError> {
    for segments in 1..=3u32 {
        let (coarse, fine) = open_rails(segments, 1)?;
        let multi = DcMultiLevelTransition::build(seam(0, 1)?, &coarse, &fine, limits(1))?;
        let shipped = DcLodTransition::build(
            DcTransitionSeam::new(0, 1)?,
            &coarse,
            &fine,
            transition_limits(),
        )?;
        invariant(multi.levels() == 1, "delegated levels")?;
        invariant(multi.stats().synthetic_vertices == 0, "no synthetic ring")?;
        invariant(
            multi
                .positions()
                .iter()
                .map(|vertex| vertex.map(f32::to_bits))
                .collect::<Vec<_>>()
                == shipped
                    .positions()
                    .iter()
                    .map(|vertex| vertex.map(f32::to_bits))
                    .collect::<Vec<_>>(),
            "delegated positions",
        )?;
        invariant(
            multi
                .normals()
                .iter()
                .map(|vertex| vertex.map(f32::to_bits))
                .collect::<Vec<_>>()
                == shipped
                    .normals()
                    .iter()
                    .map(|vertex| vertex.map(f32::to_bits))
                    .collect::<Vec<_>>(),
            "delegated normals",
        )?;
        invariant(multi.indices() == shipped.indices(), "delegated indices")?;
        let left = multi.stats();
        let right = shipped.stats();
        invariant(
            left.coarse_vertices == right.coarse_vertices,
            "coarse vertices",
        )?;
        invariant(left.fine_vertices == right.fine_vertices, "fine vertices")?;
        invariant(left.vertices == right.vertices, "vertices")?;
        invariant(left.segments == right.segments, "segments")?;
        invariant(left.triangles == right.triangles, "triangles")?;
        invariant(
            left.interior_edges == right.interior_edges,
            "interior edges",
        )?;
        invariant(
            left.boundary_edges == right.boundary_edges,
            "boundary edges",
        )?;
        invariant(left.work_units == right.work_units, "work units")?;
        invariant(left.peak_bytes == right.peak_bytes, "peak bytes")?;
    }
    Ok(())
}

#[test]
fn every_band_reproduces_the_shipped_two_to_one_fan() -> Result<(), TestError> {
    let mut scratch = DcTransitionScratch::new();
    for delta in 2..=4u32 {
        for segments in 2..=3u32 {
            let (coarse, fine) = open_rails(segments, delta)?;
            let sheet =
                DcMultiLevelTransition::build(seam(0, delta)?, &coarse, &fine, limits(delta))?;
            let mut band_start = 0usize;
            for level in 0..delta {
                let (lower, upper) = band_rails(&sheet, level)?;
                let reference = DcLodTransition::build_with_scratch(
                    DcTransitionSeam::new(level, level + 1)?,
                    &lower,
                    &upper,
                    transition_limits(),
                    &mut scratch,
                )?;
                let base = sheet
                    .level_vertex_offset(level)
                    .ok_or(TestError::Invariant("band base"))?;
                let band = &sheet.indices()[band_start..band_start + reference.indices().len()];
                for (local, global) in reference.indices().iter().zip(band) {
                    invariant(*global as usize - base == *local as usize, "band fan")?;
                }
                for (index, position) in reference.positions().iter().enumerate() {
                    invariant(
                        sheet.positions()[base + index].map(f32::to_bits)
                            == position.map(f32::to_bits),
                        "band position",
                    )?;
                    invariant(
                        sheet.normals()[base + index].map(f32::to_bits)
                            == reference.normals()[index].map(f32::to_bits),
                        "band normal",
                    )?;
                }
                band_start += reference.indices().len();
            }
            invariant(band_start == sheet.indices().len(), "bands tile the sheet")?;
        }
    }
    Ok(())
}

#[test]
fn rebuild_is_bit_identical() -> Result<(), TestError> {
    let (coarse, fine) = closed_rails(1, 4)?;
    let first = DcMultiLevelTransition::build(seam(2, 6)?, &coarse, &fine, limits(4))?;
    let second = DcMultiLevelTransition::build(seam(2, 6)?, &coarse, &fine, limits(4))?;
    invariant(first.stats() == second.stats(), "stable stats")?;
    invariant(
        first
            .positions()
            .iter()
            .map(|vertex| vertex.map(f32::to_bits))
            .collect::<Vec<_>>()
            == second
                .positions()
                .iter()
                .map(|vertex| vertex.map(f32::to_bits))
                .collect::<Vec<_>>(),
        "stable positions",
    )?;
    invariant(
        first
            .normals()
            .iter()
            .map(|vertex| vertex.map(f32::to_bits))
            .collect::<Vec<_>>()
            == second
                .normals()
                .iter()
                .map(|vertex| vertex.map(f32::to_bits))
                .collect::<Vec<_>>(),
        "stable normals",
    )?;
    invariant(first.indices() == second.indices(), "stable indices")?;
    invariant(first == second, "structural equality")?;
    Ok(())
}

#[test]
fn scratch_reuse_retains_capacity() -> Result<(), TestError> {
    let mut scratch = DcMultiLevelScratch::new();
    invariant(scratch.edge_capacity() == 0, "fresh scratch")?;
    let (coarse, fine) = open_rails(3, 3)?;
    let first = DcMultiLevelTransition::build_with_scratch(
        seam(0, 3)?,
        &coarse,
        &fine,
        limits(3),
        &mut scratch,
    )?;
    let capacity = scratch.edge_capacity();
    invariant(capacity > 0, "ladder scratch filled")?;
    let second = DcMultiLevelTransition::build_with_scratch(
        seam(0, 3)?,
        &coarse,
        &fine,
        limits(3),
        &mut scratch,
    )?;
    invariant(first == second, "steady-state rebuild")?;
    invariant(scratch.edge_capacity() >= capacity, "capacity retained")?;

    // The adjacent path reuses the shipped scratch, which must also persist.
    invariant(
        scratch.adjacent_edge_capacity() == 0,
        "adjacent scratch fresh",
    )?;
    let (single_coarse, single_fine) = open_rails(2, 1)?;
    let single = DcMultiLevelTransition::build_with_scratch(
        seam(0, 1)?,
        &single_coarse,
        &single_fine,
        limits(1),
        &mut scratch,
    )?;
    invariant(single.levels() == 1, "adjacent levels")?;
    invariant(
        scratch.adjacent_edge_capacity() > 0,
        "adjacent scratch filled",
    )?;
    Ok(())
}

#[test]
fn lod_delta_admission_is_explicit() -> Result<(), TestError> {
    invariant(
        DcMultiLevelSeam::new(3, 3).is_err_and(|error| error == DcMultiLevelError::LodDeltaZero),
        "zero delta refused",
    )?;
    invariant(
        DcMultiLevelSeam::new(0, 9)
            .is_err_and(|error| error == DcMultiLevelError::LodDeltaTooLarge),
        "delta above the ratio ceiling refused",
    )?;
    invariant(DC_MULTILEVEL_MAX_DELTA == 8, "ratio ceiling")?;
    invariant(
        DcMultiLevelSeam::new(0, 8).map(|seam| seam.ratio())? == 256,
        "largest ratio",
    )?;

    let fine_owner = DcMultiLevelSeam::new(5, 2)?;
    invariant(fine_owner.delta() == 3, "delta")?;
    invariant(fine_owner.ratio() == 8, "ratio")?;
    invariant(fine_owner.coarse_lod() == 2, "coarse lod")?;
    invariant(fine_owner.fine_lod() == 5, "fine lod")?;
    invariant(fine_owner.owner_is_finer(), "owner is fine")?;
    invariant(fine_owner.single_level().is_none(), "no single-level view")?;

    let coarse_owner = DcMultiLevelSeam::new(2, 5)?;
    invariant(!coarse_owner.owner_is_finer(), "owner is coarse")?;
    invariant(
        coarse_owner.coarse_lod() == 2 && coarse_owner.fine_lod() == 5,
        "ordered lods",
    )?;

    let single = DcMultiLevelSeam::new(2, 3)?;
    invariant(!single.owner_is_finer(), "single owner is coarse")?;
    invariant(
        single.single_level() == Some(DcTransitionSeam::new(2, 3)?),
        "single-level view",
    )?;
    Ok(())
}

#[test]
fn delta_beyond_the_limit_is_refused() -> Result<(), TestError> {
    let (coarse, fine) = open_rails(1, 2)?;
    invariant(
        matches!(
            DcMultiLevelTransition::build(seam(0, 2)?, &coarse, &fine, limits(1)),
            Err(DcMultiLevelError::LodDeltaExceedsLimit)
        ),
        "max_delta refuses the ladder",
    )?;
    let (single_coarse, single_fine) = open_rails(2, 1)?;
    invariant(
        DcMultiLevelTransition::build(seam(0, 1)?, &single_coarse, &single_fine, limits(1)).is_ok(),
        "max_delta admits the adjacent seam",
    )?;
    Ok(())
}

#[test]
fn coarse_segment_must_step_one_axis() -> Result<(), TestError> {
    // A diagonal coarse segment has no single-axis lattice step.
    let (coarse, fine) = lattice_rails(
        &[DcFaceParam::new(0, 0), DcFaceParam::new(1, 1)],
        &[
            DcFaceParam::new(0, 0),
            DcFaceParam::new(0, 1),
            DcFaceParam::new(0, 2),
            DcFaceParam::new(0, 3),
            DcFaceParam::new(0, 4),
        ],
        false,
    )?;
    invariant(
        matches!(
            DcMultiLevelTransition::build(seam(0, 2)?, &coarse, &fine, limits(2)),
            Err(DcMultiLevelError::CoarseSegmentNotAxisAligned)
        ),
        "diagonal coarse segment refused",
    )?;

    // A zero step is not a step at all.
    let (coarse, fine) = lattice_rails(
        &[DcFaceParam::new(0, 0), DcFaceParam::new(0, 0)],
        &[
            DcFaceParam::new(0, 0),
            DcFaceParam::new(0, 1),
            DcFaceParam::new(0, 2),
            DcFaceParam::new(0, 3),
            DcFaceParam::new(0, 4),
        ],
        false,
    )?;
    invariant(
        matches!(
            DcMultiLevelTransition::build(seam(0, 2)?, &coarse, &fine, limits(2)),
            Err(DcMultiLevelError::CoarseSegmentNotAxisAligned)
        ),
        "zero-step coarse segment refused",
    )?;

    // One lattice unit against a `2^d == 4` subdivision.
    let (coarse, fine) = lattice_rails(
        &[DcFaceParam::new(0, 0), DcFaceParam::new(0, 1)],
        &[
            DcFaceParam::new(0, 0),
            DcFaceParam::new(0, 1),
            DcFaceParam::new(0, 2),
            DcFaceParam::new(0, 3),
            DcFaceParam::new(0, 4),
        ],
        false,
    )?;
    invariant(
        matches!(
            DcMultiLevelTransition::build(seam(0, 2)?, &coarse, &fine, limits(2)),
            Err(DcMultiLevelError::NotPowerOfTwoSubdivision)
        ),
        "wrong coarse step refused",
    )?;
    Ok(())
}

#[test]
fn fine_rail_must_subdivide_the_coarse_lattice() -> Result<(), TestError> {
    // The fine rail must carry exactly `2^d` segments per coarse segment.
    let (coarse, fine) = lattice_rails(
        &[DcFaceParam::new(0, 0), DcFaceParam::new(0, 4)],
        &[
            DcFaceParam::new(0, 0),
            DcFaceParam::new(0, 1),
            DcFaceParam::new(0, 2),
            DcFaceParam::new(0, 4),
        ],
        false,
    )?;
    invariant(
        matches!(
            DcMultiLevelTransition::build(seam(0, 2)?, &coarse, &fine, limits(2)),
            Err(DcMultiLevelError::NotPowerOfTwoSubdivision)
        ),
        "short fine rail refused",
    )?;

    // The first fine vertex must sit on the coarse anchor.
    let (coarse, fine) = lattice_rails(
        &[DcFaceParam::new(0, 0), DcFaceParam::new(0, 4)],
        &[
            DcFaceParam::new(0, 1),
            DcFaceParam::new(0, 2),
            DcFaceParam::new(0, 3),
            DcFaceParam::new(0, 4),
            DcFaceParam::new(0, 5),
        ],
        false,
    )?;
    invariant(
        matches!(
            DcMultiLevelTransition::build(seam(0, 2)?, &coarse, &fine, limits(2)),
            Err(DcMultiLevelError::NotPowerOfTwoSubdivision)
        ),
        "shifted fine anchor refused",
    )?;

    // Every fine cell inside a coarse segment must be one lattice unit.
    let (coarse, fine) = lattice_rails(
        &[DcFaceParam::new(0, 0), DcFaceParam::new(0, 4)],
        &[
            DcFaceParam::new(0, 0),
            DcFaceParam::new(0, 1),
            DcFaceParam::new(0, 2),
            DcFaceParam::new(0, 2),
            DcFaceParam::new(0, 4),
        ],
        false,
    )?;
    invariant(
        matches!(
            DcMultiLevelTransition::build(seam(0, 2)?, &coarse, &fine, limits(2)),
            Err(DcMultiLevelError::NotPowerOfTwoSubdivision)
        ),
        "duplicate fine parameter refused",
    )?;

    // The last fine vertex of the segment must sit on the coarse end anchor.
    let (coarse, fine) = lattice_rails(
        &[DcFaceParam::new(0, 0), DcFaceParam::new(0, 4)],
        &[
            DcFaceParam::new(0, 0),
            DcFaceParam::new(0, 1),
            DcFaceParam::new(0, 2),
            DcFaceParam::new(0, 3),
            DcFaceParam::new(0, 5),
        ],
        false,
    )?;
    invariant(
        matches!(
            DcMultiLevelTransition::build(seam(0, 2)?, &coarse, &fine, limits(2)),
            Err(DcMultiLevelError::NotPowerOfTwoSubdivision)
        ),
        "overshooting fine end refused",
    )?;
    Ok(())
}

#[test]
fn closed_rail_with_odd_segments_is_rejected() -> Result<(), TestError> {
    let coarse_params = [
        DcFaceParam::new(0, 0),
        DcFaceParam::new(0, 2),
        DcFaceParam::new(2, 2),
    ];
    let fine_params = [
        DcFaceParam::new(0, 0),
        DcFaceParam::new(0, 2),
        DcFaceParam::new(0, 4),
        DcFaceParam::new(2, 4),
        DcFaceParam::new(4, 4),
        DcFaceParam::new(4, 2),
    ];
    let (coarse, fine) = lattice_rails(&coarse_params, &fine_params, true)?;
    invariant(coarse.segments() == 3, "odd ring")?;
    invariant(
        matches!(
            DcMultiLevelTransition::build(seam(0, 2)?, &coarse, &fine, limits(2)),
            Err(DcMultiLevelError::ClosedRailOddSegments)
        ),
        "odd closed ring refused",
    )?;
    Ok(())
}

#[test]
fn closure_mismatch_is_rejected() -> Result<(), TestError> {
    let (coarse, _) = open_rails(1, 2)?;
    let (_, fine) = closed_rails(1, 2)?;
    invariant(
        matches!(
            DcMultiLevelTransition::build(seam(0, 2)?, &coarse, &fine, limits(2)),
            Err(DcMultiLevelError::RailMismatch)
        ),
        "open coarse with closed fine refused",
    )?;
    invariant(
        matches!(
            DcMultiLevelTransition::build(seam(0, 2)?, &fine, &coarse, limits(2)),
            Err(DcMultiLevelError::RailMismatch)
        ),
        "closed coarse with open fine refused",
    )?;
    Ok(())
}

#[test]
fn budgets_fail_closed_before_publication() -> Result<(), TestError> {
    let segments = 3u32;
    let delta = 3u32;
    let (coarse, fine) = open_rails(segments, delta)?;
    let sheet = DcMultiLevelTransition::build(seam(0, delta)?, &coarse, &fine, limits(delta))?;
    let stats = sheet.stats();
    let exact = DcMultiLevelLimits {
        max_vertices: stats.vertices,
        max_triangles: stats.triangles,
        max_work_units: stats.work_units,
        max_bytes: stats.peak_bytes,
        ..limits(delta)
    };
    invariant(
        DcMultiLevelTransition::build(seam(0, delta)?, &coarse, &fine, exact).is_ok(),
        "exact budget admitted",
    )?;
    let tight = |adjust: fn(&mut DcMultiLevelLimits)| {
        let mut limits = exact;
        adjust(&mut limits);
        limits
    };
    invariant(
        matches!(
            DcMultiLevelTransition::build(
                seam(0, delta)?,
                &coarse,
                &fine,
                tight(|limits| limits.max_vertices -= 1)
            ),
            Err(DcMultiLevelError::VertexLimit)
        ),
        "vertex budget fails closed",
    )?;
    invariant(
        matches!(
            DcMultiLevelTransition::build(
                seam(0, delta)?,
                &coarse,
                &fine,
                tight(|limits| limits.max_triangles -= 1)
            ),
            Err(DcMultiLevelError::TriangleLimit)
        ),
        "triangle budget fails closed",
    )?;
    invariant(
        matches!(
            DcMultiLevelTransition::build(
                seam(0, delta)?,
                &coarse,
                &fine,
                tight(|limits| limits.max_work_units -= 1)
            ),
            Err(DcMultiLevelError::WorkLimit)
        ),
        "work budget fails closed",
    )?;
    invariant(
        matches!(
            DcMultiLevelTransition::build(
                seam(0, delta)?,
                &coarse,
                &fine,
                tight(|limits| limits.max_bytes -= 1)
            ),
            Err(DcMultiLevelError::ByteLimit)
        ),
        "byte budget fails closed",
    )?;
    invariant(
        DcMultiLevelTransition::build(
            seam(0, delta)?,
            &coarse,
            &fine,
            DcMultiLevelLimits {
                max_abs_coordinate: 0.0,
                ..limits(delta)
            },
        )
        .is_err_and(|error| error == DcMultiLevelError::CoordinateRange),
        "zero coordinate bound refused",
    )?;
    invariant(
        DcMultiLevelTransition::build(
            seam(0, delta)?,
            &coarse,
            &fine,
            DcMultiLevelLimits {
                max_abs_coordinate: f32::NAN,
                ..limits(delta)
            },
        )
        .is_err_and(|error| error == DcMultiLevelError::CoordinateRange),
        "non-finite coordinate bound refused",
    )?;
    Ok(())
}

#[test]
fn coordinates_and_normals_are_validated() -> Result<(), TestError> {
    let (coarse, fine) = open_rails(1, 2)?;
    let mut broken = coarse.vertices().to_vec();
    broken[0].position[1] = f32::NAN;
    let nan_rail = rail(broken, false)?;
    invariant(
        DcMultiLevelTransition::build(seam(0, 2)?, &nan_rail, &fine, limits(2))
            .is_err_and(|error| error == DcMultiLevelError::NonFiniteVertex),
        "non-finite position refused",
    )?;

    let mut broken = coarse.vertices().to_vec();
    broken[0].position[0] = 1.0e9;
    let distant_rail = rail(broken, false)?;
    invariant(
        DcMultiLevelTransition::build(seam(0, 2)?, &distant_rail, &fine, limits(2))
            .is_err_and(|error| error == DcMultiLevelError::CoordinateRange),
        "distant position refused",
    )?;

    let mut broken = coarse.vertices().to_vec();
    broken[1].normal = [0.0, 0.0, 0.0];
    let flat_rail = rail(broken, false)?;
    invariant(
        DcMultiLevelTransition::build(seam(0, 2)?, &flat_rail, &fine, limits(2))
            .is_err_and(|error| error == DcMultiLevelError::DegenerateNormal),
        "zero normal refused",
    )?;

    let mut broken = fine.vertices().to_vec();
    broken[2].normal = [f32::INFINITY, 0.0, 0.0];
    let infinite_rail = rail(broken, false)?;
    invariant(
        DcMultiLevelTransition::build(seam(0, 2)?, &coarse, &infinite_rail, limits(2))
            .is_err_and(|error| error == DcMultiLevelError::NonFiniteVertex),
        "non-finite normal refused",
    )?;
    Ok(())
}

#[test]
fn level_accessors_describe_the_ladder() -> Result<(), TestError> {
    let segments = 2u32;
    let delta = 3u32;
    let (coarse, fine) = open_rails(segments, delta)?;
    let sheet = DcMultiLevelTransition::build(seam(0, delta)?, &coarse, &fine, limits(delta))?;
    let mut total = 0usize;
    for level in 0..=delta {
        let offset = sheet
            .level_vertex_offset(level)
            .ok_or(TestError::Invariant("level offset"))?;
        let vertices = sheet
            .level_vertices(level)
            .ok_or(TestError::Invariant("level vertices"))?;
        let segments_here = sheet
            .level_segments(level)
            .ok_or(TestError::Invariant("level segments"))?;
        invariant(offset == total, "level offsets are contiguous")?;
        invariant(vertices == segments_here + 1, "open level vertex count")?;
        invariant(
            segments_here == (segments as usize) << level,
            "level segment count",
        )?;
        total += vertices;
    }
    invariant(total == sheet.stats().vertices, "levels cover the sheet")?;
    invariant(
        sheet.level_vertex_offset(delta + 1).is_none(),
        "no level past the fine rail",
    )?;
    invariant(
        sheet.level_vertices(delta + 1).is_none(),
        "no vertices past the fine rail",
    )?;
    invariant(
        sheet.level_segments(delta + 1).is_none(),
        "no segments past the fine rail",
    )?;

    let (closed_coarse, closed_fine) = closed_rails(1, delta)?;
    let closed = DcMultiLevelTransition::build(
        seam(0, delta)?,
        &closed_coarse,
        &closed_fine,
        limits(delta),
    )?;
    for level in 0..=delta {
        let vertices = closed
            .level_vertices(level)
            .ok_or(TestError::Invariant("closed level vertices"))?;
        let segments_here = closed
            .level_segments(level)
            .ok_or(TestError::Invariant("closed level segments"))?;
        invariant(vertices == segments_here, "closed level is a ring")?;
    }
    Ok(())
}

#[test]
fn append_rebases_and_rejects_overflow() -> Result<(), TestError> {
    let (coarse, fine) = open_rails(2, 2)?;
    let sheet = DcMultiLevelTransition::build(seam(0, 2)?, &coarse, &fine, limits(2))?;

    let mut positions = alloc::vec![[9.0f32, 9.0, 9.0]];
    let mut normals = alloc::vec![[0.0f32, 1.0, 0.0]];
    let mut indices = Vec::new();
    let base = sheet.append_to(&mut positions, &mut normals, &mut indices)?;
    invariant(base == 1, "append base")?;
    invariant(
        positions.len() == 1 + sheet.positions().len() && normals.len() == positions.len(),
        "append lengths",
    )?;
    invariant(
        positions[1..]
            .iter()
            .map(|position| position.map(f32::to_bits))
            .collect::<Vec<_>>()
            == sheet
                .positions()
                .iter()
                .map(|position| position.map(f32::to_bits))
                .collect::<Vec<_>>(),
        "appended positions",
    )?;
    invariant(
        indices
            .iter()
            .zip(sheet.indices())
            .all(|(rebased, local)| *rebased == 1 + *local),
        "append rebases indices",
    )?;
    invariant(indices.len() == sheet.indices().len(), "append index count")?;

    let mut into = Vec::new();
    sheet.append_into(&mut into, 100)?;
    invariant(
        into.iter()
            .zip(sheet.indices())
            .all(|(rebased, local)| *rebased == 100 + *local),
        "append_into rebases indices",
    )?;

    let mut skewed_positions = alloc::vec![[0.0f32; 3]];
    let mut skewed_normals = Vec::new();
    let mut skewed_indices = Vec::new();
    invariant(
        matches!(
            sheet.append_to(
                &mut skewed_positions,
                &mut skewed_normals,
                &mut skewed_indices
            ),
            Err(DcMultiLevelError::TargetMismatch)
        ),
        "non-parallel target refused",
    )?;
    invariant(
        skewed_positions.len() == 1 && skewed_indices.is_empty(),
        "failed append publishes nothing",
    )?;

    let mut overflow_target = Vec::new();
    invariant(
        matches!(
            sheet.append_into(&mut overflow_target, u32::MAX),
            Err(DcMultiLevelError::IndexOverflow)
        ),
        "rebasing past u32 refused",
    )?;
    invariant(overflow_target.is_empty(), "overflow writes nothing")?;
    Ok(())
}

#[test]
fn sheet_appends_onto_a_dual_contoured_index_stream() -> Result<(), TestError> {
    use crate::{DualContouringGeometry, DualContouringLimits, DualContouringMesh};
    use crate::{SdfField, SdfGrid, SdfSpec, VolumeBakeLimits};
    use core::convert::Infallible;

    struct Plane(SdfSpec);
    impl SdfField for Plane {
        type Error = Infallible;
        fn spec(&self) -> SdfSpec {
            self.0
        }
        fn sample_q16(&self, p: [u32; 3]) -> Result<i32, Self::Error> {
            Ok((i64::from(p[0]) - 4) as i32 * 65_536)
        }
    }

    let spec = SdfSpec::new([9, 9, 9], 8, 1).map_err(|_| TestError::Invariant("spec"))?;
    let grid = SdfGrid::bake(
        &Plane(spec),
        VolumeBakeLimits {
            max_dimensions: [9; 3],
            max_samples: 729,
            max_bytes: 729 * 4,
        },
    )
    .map_err(|_| TestError::Invariant("bake"))?;
    let block = DualContouringMesh::build(
        &grid,
        DualContouringGeometry::new([0; 3], [0; 3], [1000; 3], 1.0)
            .map_err(|_| TestError::Invariant("geometry"))?,
        DualContouringLimits {
            max_cells: 512,
            max_work_units: 8192,
            max_vertices: 512,
            max_triangles: 1024,
            max_bytes: 512 * 4 + 512 * 24 + 1024 * 12,
        },
    )
    .map_err(|_| TestError::Invariant("extract"))?;
    invariant(!block.indices().is_empty(), "block has triangles")?;

    let (coarse, fine) = open_rails(3, 3)?;
    let sheet = DcMultiLevelTransition::build(seam(0, 3)?, &coarse, &fine, limits(3))?;
    let block_vertices = block.positions().len();
    let block_indices = block.indices().len();
    let mut positions = block.positions().to_vec();
    let mut normals = block.normals().to_vec();
    let mut indices = block.indices().to_vec();
    let base = sheet.append_to(&mut positions, &mut normals, &mut indices)?;
    invariant(
        base as usize == block_vertices,
        "append base is the block size",
    )?;
    invariant(
        positions.len() == block_vertices + sheet.stats().vertices,
        "appended vertex count",
    )?;
    invariant(
        normals.len() == positions.len(),
        "parallel arrays stay parallel",
    )?;
    invariant(
        indices.len() == block_indices + sheet.indices().len(),
        "appended index count",
    )?;
    invariant(
        &indices[..block_indices] == block.indices(),
        "block stream untouched",
    )?;
    invariant(
        indices
            .iter()
            .all(|index| (*index as usize) < positions.len()),
        "appended indices in bounds",
    )?;
    Ok(())
}
