//! Unit tests for the collision representation switch.
//!
//! The switch is the piece that makes "collision follows display LOD" and
//! "collision follows the display representation" composable, so the claims are
//! about what a query sees *while* the two representations are both committed:
//!
//! * during an overlap the reported height is the **supremum** of the two
//!   commitments, so no query can fall between a surface the display is drawing
//!   and one it is about to draw — the gap is not small, it is structurally
//!   absent;
//! * the deviation is one-sided: `h_switch - h_side <= |h_A - h_B|`;
//! * a hundred mixed representation-and-LOD switches answer every query, and
//!   `settle` never leaves the region unanswerable;
//! * the commit is atomic: every refusal leaves both fingerprints and both
//!   resident representations exactly as they were, while an admitted switch
//!   moves both in one step;
//! * every switch budget refuses one unit short, before the first allocation,
//!   and the sample budget counts the pre-deduplication footprint.

use super::*;
use alloc::vec::Vec;
extern crate std;

/// The edge the seam band of every heightfield fixture lives on.
const EDGE: TileEdge = TileEdge::North;
/// The LOD distance of the heightfield fixtures' band.
const DELTA: u32 = 1;
/// The residue of comparing a ray-cast height with a lattice interpolation.
///
/// These are two different surfaces, so this bounds the *arithmetic* of a single
/// query, never a representation gap; the gaps are measured, never assumed.
const QUERY_RESIDUE: f64 = 1e-6;

/// A test failure: either the code under test rejected something it should have
/// accepted, or an invariant does not hold.
enum TestError {
    /// The representation builder rejected an input the test expected it to
    /// accept.
    Lod(CollisionLodError),
    /// The dual-contouring builder rejected an input the test expected it to
    /// accept.
    Dc(DcCollisionLodError),
    /// The switch rejected a switch the test expected it to accept.
    Switch(RegionCollisionSwitchError),
    /// A query failed.
    Query(RegionCollisionError),
    /// A checked invariant does not hold.
    Invariant(&'static str),
    /// The switch failed with a variant other than the one expected.
    WrongVariant(&'static str, RegionCollisionSwitchError),
}

// The runtime prints a failing test's `Debug` output, so the message carries the
// underlying error instead of a bare variant name.
impl core::fmt::Debug for TestError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Lod(error) => write!(formatter, "heightfield error: {error}"),
            Self::Dc(error) => write!(formatter, "dual-contouring error: {error}"),
            Self::Switch(error) => write!(formatter, "switch error: {error}"),
            Self::Query(error) => write!(formatter, "query error: {error}"),
            Self::Invariant(message) => write!(formatter, "invariant violated: {message}"),
            Self::WrongVariant(expected, actual) => {
                write!(formatter, "expected {expected}, got {actual}")
            }
        }
    }
}

impl From<CollisionLodError> for TestError {
    fn from(error: CollisionLodError) -> Self {
        Self::Lod(error)
    }
}

impl From<DcCollisionLodError> for TestError {
    fn from(error: DcCollisionLodError) -> Self {
        Self::Dc(error)
    }
}

impl From<RegionCollisionSwitchError> for TestError {
    fn from(error: RegionCollisionSwitchError) -> Self {
        Self::Switch(error)
    }
}

impl From<RegionCollisionError> for TestError {
    fn from(error: RegionCollisionError) -> Self {
        Self::Query(error)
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

/// Requires that `result` failed with a variant `matches` accepts.
fn require_switch_error(
    result: Result<CollisionSwitchReceipt, RegionCollisionSwitchError>,
    matches: impl Fn(&RegionCollisionSwitchError) -> bool,
    expected: &'static str,
) -> Result<(), TestError> {
    match result {
        Ok(_) => Err(TestError::Invariant(expected)),
        Err(error) if matches(&error) => Ok(()),
        Err(error) => Err(TestError::WrongVariant(expected, error)),
    }
}

/// The height at a lattice node, shared by both representations.
///
/// Every factor is a dyadic rational and every product stays below `2^24`, so
/// the value is exactly representable in `f32`. Using one function for both
/// representations means the measured deviation is the deviation of the two
/// *surfaces*, not of two unrelated fixtures.
fn node_height(x: usize, z: usize) -> f32 {
    height_at_point(x as f32, z as f32)
}

/// The analytic surface the fixtures sample.
///
/// Every coefficient is a dyadic rational, so every value is exactly
/// representable in `f32` and the arithmetic below is bit-reproducible. The
/// quadratic term is deliberate: a bilinear surface is reproduced *exactly* by
/// bilinear interpolation at every resolution, so a bilinear fixture would report
/// a deviation of exactly zero for a pure LOD refinement and hide the very error
/// this file exists to measure.
fn height_at_point(x: f32, z: f32) -> f32 {
    let ridge = x * 0.25 - z * 0.125;
    let curve = x * x * 0.015625 - z * z * 0.0078125;
    let bump = x * z * 0.0625;
    ridge + curve + bump - 1.0
}

/// The `+y`-biased normal of the analytic surface, from central differences.
fn height_normal(x: f32, z: f32, stencil: f32) -> [f32; 3] {
    let west = height_at_point(x - stencil, z);
    let east = height_at_point(x + stencil, z);
    let south = height_at_point(x, z - stencil);
    let north = height_at_point(x, z + stencil);
    let vector = [west - east, 2.0 * stencil, south - north];
    let length = libm::sqrtf(vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]);
    if length > 0.0 {
        [vector[0] / length, vector[1] / length, vector[2] / length]
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// A `+-0.25 m` lateral displacement of a dual-contouring vertex, zero on the
/// border ring.
fn node_jitter(x: usize, z: usize, side: usize) -> (f32, f32) {
    if x == 0 || z == 0 || x + 1 == side || z + 1 == side {
        return (0.0, 0.0);
    }
    let first = ((x * 7 + z * 13) % 5) as f32;
    let second = ((x * 11 + z * 3) % 5) as f32;
    ((first - 2.0) * 0.125, (second - 2.0) * 0.125)
}

/// The `+y`-biased normal of a lattice node, from central differences.
fn node_normal(x: usize, z: usize, side: usize) -> [f32; 3] {
    let west = node_height(x.saturating_sub(1), z);
    let east = node_height((x + 1).min(side - 1), z);
    let south = node_height(x, z.saturating_sub(1));
    let north = node_height(x, (z + 1).min(side - 1));
    let vector = [west - east, 2.0, south - north];
    let length = libm::sqrtf(vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]);
    if length > 0.0 {
        [vector[0] / length, vector[1] / length, vector[2] / length]
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// The tile of a fixture at `level`.
fn tile_at(level: u8) -> Result<TileKey, TestError> {
    TileKey::new(CubeFace::PositiveZ, level, 0, 0).map_err(|_| TestError::Invariant("valid tile"))
}

/// One edge's boundary row, in the module's own row order.
fn edge_row(heights: &[f32], side: usize, edge: TileEdge) -> Vec<f32> {
    let mut row: Vec<f32> = Vec::new();
    for index in 0..side {
        let offset = match edge {
            TileEdge::West => index * side,
            TileEdge::East => index * side + (side - 1),
            TileEdge::South => index,
            TileEdge::North => (side - 1) * side + index,
        };
        row.push(heights[offset]);
    }
    row
}

/// The parent's rail: every `ratio`-th sample of the fine rail.
fn coarse_rail(fine: &[f32], ratio: usize) -> Vec<f32> {
    let mut rail: Vec<f32> = Vec::new();
    let mut index = 0;
    while index < fine.len() {
        rail.push(fine[index]);
        index += ratio;
    }
    rail
}

/// Budgets no heightfield fixture reaches.
fn lod_limits() -> CollisionLodLimits {
    CollisionLodLimits::new(1 << 22, 1 << 22, 1 << 22, 1 << 26, 1 << 26, 8.0, 1.0e6)
}

/// The morph weight that keeps the fixture's lattice unchanged at its seam.
fn fine_weight(delta: u32) -> Result<MorphWeight, TestError> {
    MorphWeight::new(delta, delta).map_err(TestError::Lod)
}

/// A heightfield fixture and the dual-contouring pool over the same footprint.
struct Fixture {
    /// The tile the lattice covers.
    tile: TileKey,
    /// The lattice, `z * side + x`.
    heights: Vec<f32>,
    /// The seam band on [`EDGE`].
    band: CollisionLodBand,
    /// Samples per side.
    side: usize,
    /// The dual-contouring pool over the same footprint.
    pool_positions: Vec<[f32; 3]>,
    /// Its normals.
    pool_normals: Vec<[f32; 3]>,
    /// Its triangle corners.
    pool_indices: Vec<u32>,
}

impl Fixture {
    /// Builds the fixture at `level`.
    fn new(level: u8) -> Result<Self, TestError> {
        let tile = tile_at(level)?;
        let side = (1_usize << u32::from(level)) + 1;
        let mut heights: Vec<f32> = Vec::new();
        for z in 0..side {
            for x in 0..side {
                heights.push(node_height(x, z));
            }
        }
        let fine = edge_row(&heights, side, EDGE);
        let coarse = coarse_rail(&fine, 1 << DELTA);
        let band = CollisionLodBand::new(tile, EDGE, DELTA, &coarse, &fine, lod_limits())?;
        let mut pool_positions: Vec<[f32; 3]> = Vec::new();
        let mut pool_normals: Vec<[f32; 3]> = Vec::new();
        for z in 0..side {
            for x in 0..side {
                let (dx, dz) = node_jitter(x, z, side);
                pool_positions.push([x as f32 + dx, node_height(x, z), z as f32 + dz]);
                pool_normals.push(node_normal(x, z, side));
            }
        }
        let mut pool_indices: Vec<u32> = Vec::new();
        for z in 0..side - 1 {
            for x in 0..side - 1 {
                let base = (z * side + x) as u32;
                pool_indices.extend_from_slice(&[base, base + 1, base + side as u32]);
                pool_indices.extend_from_slice(&[
                    base + 1,
                    base + side as u32 + 1,
                    base + side as u32,
                ]);
            }
        }
        Ok(Self {
            tile,
            heights,
            band,
            side,
            pool_positions,
            pool_normals,
            pool_indices,
        })
    }

    /// The heightfield commitment of this fixture.
    fn heightfield(&self) -> Result<RegionCollisionRepresentation, TestError> {
        Ok(RegionCollisionRepresentation::Heightfield(
            build_collision_lod(
                self.tile,
                EDGE,
                &self.heights,
                &self.band,
                CollisionMorphMode::DisplayBlend,
                fine_weight(DELTA)?,
                lod_limits(),
            )?,
        ))
    }

    /// The dual-contouring commitment of this fixture.
    fn dual_contouring(&self) -> Result<RegionCollisionRepresentation, TestError> {
        Ok(RegionCollisionRepresentation::DualContouring(
            build_dc_collision_lod(
                self.tile,
                &self.pool_positions,
                &self.pool_normals,
                &self.pool_indices,
                DcCollisionLodLimits::new(1 << 22, 1 << 22, 1 << 28, 1 << 26, 1.0e6, 8),
            )?,
        ))
    }

    /// A dual-contouring commitment at twice the resolution over the *same*
    /// extent.
    ///
    /// This is what a real `LOD i -> LOD i+1` switch hands the switch layer: the
    /// crate works in tile-local coordinates, where a higher level covers a larger
    /// lattice, so a caller refining one region keeps the world extent and halves
    /// the spacing. Both sides of every switch below therefore live in one frame,
    /// which is the frame the footprint comparison assumes.
    fn refined_dual_contouring(&self) -> Result<RegionCollisionRepresentation, TestError> {
        let step = 0.5_f32;
        let refined_side = (self.side - 1) * 2 + 1;
        let mut positions: Vec<[f32; 3]> = Vec::new();
        let mut normals: Vec<[f32; 3]> = Vec::new();
        for row in 0..refined_side {
            for column in 0..refined_side {
                let x = column as f32 * step;
                let z = row as f32 * step;
                let (dx, dz) = node_jitter(column, row, refined_side);
                positions.push([x + dx * step, height_at_point(x, z), z + dz * step]);
                normals.push(height_normal(x, z, step));
            }
        }
        let mut indices: Vec<u32> = Vec::new();
        for row in 0..refined_side - 1 {
            for column in 0..refined_side - 1 {
                let base = (row * refined_side + column) as u32;
                let stride = refined_side as u32;
                indices.extend_from_slice(&[base, base + 1, base + stride]);
                indices.extend_from_slice(&[base + 1, base + stride + 1, base + stride]);
            }
        }
        let tile = tile_at(4)?;
        Ok(RegionCollisionRepresentation::DualContouring(
            build_dc_collision_lod(
                tile,
                &positions,
                &normals,
                &indices,
                DcCollisionLodLimits::new(1 << 22, 1 << 22, 1 << 28, 1 << 26, 1.0e6, 8),
            )?,
        ))
    }

    /// The footprint of one side, `[0, side-1]`.
    fn span(&self) -> f64 {
        (self.side - 1) as f64
    }
}

/// Switch budgets no fixture in this file reaches.
fn switch_limits() -> CollisionSwitchLimits {
    CollisionSwitchLimits::new(1 << 24, 1 << 25, 1 << 22, 1 << 20, 1 << 30, 8.0)
}

/// The interior sample points used to compare two commitments.
fn sample_points(span: f64, per_axis: usize) -> Vec<[f64; 2]> {
    let mut points: Vec<[f64; 2]> = Vec::new();
    for row in 1..per_axis {
        for column in 1..per_axis {
            points.push([
                span * column as f64 / per_axis as f64,
                span * row as f64 / per_axis as f64,
            ]);
        }
    }
    points
}

#[test]
fn the_overlap_height_is_the_supremum_of_the_two_commitments() -> Result<(), TestError> {
    let low = Fixture::new(3)?;
    let from = low.heightfield()?;
    // The representation axis moves and the LOD axis is held, so the gap measured
    // below is the cross-family gap and nothing else. The combined case is checked
    // by `every_combination_declares_a_measured_bound` and the hundred-switch run.
    let to = low.dual_contouring()?;
    // Both sides answer before the switch, independently of the switch state, so
    // the expectation below is not read back out of the code under test.
    let points = sample_points(low.span(), 5);
    let mut sides: Vec<([f64; 2], f64, f64)> = Vec::new();
    for point in &points {
        let first = from
            .height_above(*point)?
            .ok_or(TestError::Invariant("the previous side covers the sample"))?;
        let second = to
            .height_above(*point)?
            .ok_or(TestError::Invariant("the next side covers the sample"))?;
        sides.push((*point, first, second));
    }

    let mut state = CollisionSwitchState::new(from);
    let receipt = state.switch(to, switch_limits())?;
    invariant(
        receipt.fully_covered(),
        "every sample is covered on both sides",
    )?;
    invariant(
        receipt.switched_representation() && !receipt.switched_lod(),
        "this switch moves the representation and holds the LOD",
    )?;

    let mut worst_gap = 0.0_f64;
    let mut worst_excess = 0.0_f64;
    for (point, first, second) in &sides {
        let sample = state.height_at(*point)?;
        invariant(
            sample.is_supremum(),
            "an overlapping state reports the supremum",
        )?;
        invariant(
            sample.height() == first.max(*second),
            "the reported height is exactly the larger of the two commitments",
        )?;
        // The one-sided structure: the switch is never below either side, so the
        // excess is never negative, and it is bounded by the two sides' own gap.
        let excess = sample.height() - first.max(*second);
        let gap = (first - second).abs();
        if gap > worst_gap {
            worst_gap = gap;
        }
        if excess > worst_excess {
            worst_excess = excess;
        }
        invariant(
            excess >= 0.0 && excess <= gap + QUERY_RESIDUE,
            "the excess over either side is one-sided and bounded by the gap",
        )?;
    }
    invariant(sides.len() == 16, "16 interior samples were compared")?;
    invariant(
        worst_gap > 0.0,
        "the two representations really are different surfaces",
    )?;
    invariant(
        worst_excess == 0.0,
        "the supremum is reached exactly, not approached",
    )?;
    invariant(
        f64::from(receipt.measured_deviation) + QUERY_RESIDUE >= worst_gap,
        "the declared bound covers the largest gap the state's own samples see",
    )?;

    // Settling keeps the region answerable: the surviving side covers the
    // footprint on its own.
    let superseded = state
        .settle()
        .ok_or(TestError::Invariant("a side was superseded"))?;
    invariant(!state.is_overlapping(), "settle collapses the overlap")?;
    invariant(
        state.deviation_bound() == 0.0,
        "a settled state declares no deviation",
    )?;
    invariant(
        superseded.fingerprint() == receipt.previous_fingerprint,
        "the superseded side is the one that was replaced",
    )?;
    invariant(
        state.fingerprint() == receipt.active_fingerprint,
        "the settled side is the one that was committed",
    )?;
    for (point, _, _) in &sides {
        invariant(
            state.height_at(*point).is_ok(),
            "a settled state still answers every sample",
        )?;
    }
    Ok(())
}

#[test]
fn a_hundred_mixed_switches_never_leave_a_hole() -> Result<(), TestError> {
    let low = Fixture::new(3)?;
    // All three live in one frame over one extent, so every query is covered by
    // both resident sides and not merely by their union.
    let ladder = [
        low.heightfield()?,
        low.dual_contouring()?,
        low.refined_dual_contouring()?,
    ];
    let points = sample_points(low.span(), 4);
    let mut state = CollisionSwitchState::new(low.dual_contouring()?);
    let mut switches = 0_usize;
    let mut queries = 0_usize;
    let mut worst_deviation = 0.0_f32;
    for step in 0..100_usize {
        // The stride is coprime with the ladder length, so every step moves: no
        // iteration re-commits the side that is already active.
        let next = ladder[(step * 2) % ladder.len()].clone();
        let receipt = state.switch(next, switch_limits())?;
        invariant(
            receipt.fully_covered(),
            "both sides cover the whole footprint at every step",
        )?;
        invariant(
            state.is_overlapping(),
            "a committed switch leaves both sides resident",
        )?;
        invariant(
            state.outgoing().is_some(),
            "the replaced side is still available",
        )?;
        if receipt.measured_deviation > worst_deviation {
            worst_deviation = receipt.measured_deviation;
        }
        switches += 1;
        // Every query between the commit and the settle must answer. The display
        // clears the old surface a frame after the new one is committed, so this
        // window is exactly where a fall-through would show up: nine queries per
        // switch, plus nine after the settle.
        for point in &points {
            invariant(
                state.height_at(*point).is_ok(),
                "an overlapping state answers every query",
            )?;
            queries += 1;
        }
    }
    invariant(switches == 100, "one hundred switches were committed")?;
    invariant(queries == 900, "nine hundred queries were answered")?;
    invariant(
        worst_deviation <= switch_limits().max_switch_deviation,
        "every admitted deviation is inside the admitted budget",
    )?;
    // The overlap never grows past two sides: each switch supersedes exactly the
    // previous active one.
    let superseded = state
        .settle()
        .ok_or(TestError::Invariant("the overlap is collapsed"))?;
    invariant(!state.is_overlapping(), "the overlap is collapsed")?;
    invariant(
        superseded.fingerprint() != state.fingerprint(),
        "the collapsed side is not the surviving one",
    )?;
    for point in &points {
        invariant(
            state.height_at(*point).is_ok(),
            "the surviving side answers every query on its own",
        )?;
        queries += 1;
    }
    invariant(queries == 909, "all 909 queries of the run were answered")?;
    Ok(())
}

#[test]
fn every_combination_declares_a_measured_bound() -> Result<(), TestError> {
    let low = Fixture::new(3)?;
    let high = Fixture::new(4)?;
    // The first two pairs share one footprint; the last two do not, because a
    // higher level covers a larger local lattice. Both cases are measured, and the
    // coverage is reported rather than asserted away.
    let cases = [
        (
            "heightfield 3 to dual contouring 3",
            low.heightfield()?,
            low.dual_contouring()?,
            true,
        ),
        (
            "dual contouring 3 to heightfield 3",
            low.dual_contouring()?,
            low.heightfield()?,
            true,
        ),
        (
            "heightfield 3 to refined dual contouring",
            low.heightfield()?,
            low.refined_dual_contouring()?,
            true,
        ),
        (
            "dual contouring 3 to refined dual contouring",
            low.dual_contouring()?,
            low.refined_dual_contouring()?,
            true,
        ),
        (
            "heightfield 3 to heightfield 4, different extents",
            low.heightfield()?,
            high.heightfield()?,
            false,
        ),
    ];
    let mut measured: Vec<f32> = Vec::new();
    for (label, from, to, shared_footprint) in cases {
        let expected_bound = switch_limits().max_switch_deviation;
        let mut state = CollisionSwitchState::new(from);
        let receipt = state.switch(to, switch_limits())?;
        invariant(
            receipt.fully_covered() == shared_footprint,
            "the coverage report matches the footprints",
        )?;
        invariant(
            receipt.samples > 0 && receipt.covered() > 0,
            "every pair shares at least one sample",
        )?;
        invariant(
            receipt.declared_bound == expected_bound,
            "the receipt reports the admitted bound",
        )?;
        if shared_footprint {
            invariant(
                receipt.measured_deviation > 0.0,
                "two genuinely different surfaces over one footprint differ",
            )?;
        } else {
            // Two levels of the same lattice share their sub-lattice and their
            // cells over the overlap, so on that overlap they are literally the
            // same surface: the disagreement is in the *extent*, which is what
            // `uncovered` reports.
            invariant(
                receipt.measured_deviation == 0.0,
                "the shared part of two nested lattices is the same surface",
            )?;
            invariant(
                receipt.uncovered > 0,
                "a different extent is reported as uncovered samples",
            )?;
        }
        invariant(
            receipt.measured_deviation <= switch_limits().max_switch_deviation,
            "the measured deviation is inside the admitted budget",
        )?;
        invariant(
            state.deviation_bound() == receipt.measured_deviation,
            "the state publishes the measured bound",
        )?;
        // The bound is a measured upper bound, not a claim: every interior sample
        // must respect it.
        let mut checked = 0_usize;
        for point in sample_points(low.span(), 5) {
            let sample = state.height_at(point)?;
            let from_side = state
                .outgoing()
                .ok_or(TestError::Invariant("a side is resident"))?
                .height_above(point)?;
            let to_side = state.active().height_above(point)?;
            if let (Some(from_side), Some(to_side)) = (from_side, to_side) {
                let supremum = from_side.max(to_side);
                invariant(
                    sample.height() >= supremum - QUERY_RESIDUE,
                    "the switch is never below either commitment",
                )?;
                invariant(
                    sample.height() - supremum <= QUERY_RESIDUE,
                    "the switch is never above the supremum",
                )?;
                invariant(
                    (from_side - to_side).abs()
                        <= f64::from(receipt.measured_deviation) + QUERY_RESIDUE,
                    "no sample exceeds the measured bound",
                )?;
                checked += 1;
            }
        }
        invariant(checked > 0, "at least one interior sample was checked")?;
        measured.push(receipt.measured_deviation);
        let _ = (label, state.settle());
    }
    invariant(measured.len() == 5, "all five combinations were measured")?;
    // The bound is per commit, so the four pairs must not all collapse to one
    // number.
    let mut distinct = 0_usize;
    for index in 1..measured.len() {
        if measured[index] != measured[0] {
            distinct += 1;
        }
    }
    invariant(distinct >= 2, "the bound is measured per commit, not fixed")
}

#[test]
fn a_switch_that_exceeds_the_deviation_budget_is_refused_and_changes_nothing(
) -> Result<(), TestError> {
    let low = Fixture::new(3)?;
    let from = low.heightfield()?;
    let to = low.dual_contouring()?;
    let mut state = CollisionSwitchState::new(from);
    let state_before = state.state_fingerprint();
    let active_before = state.fingerprint();
    let overlap_before = state.is_overlapping();
    // Zero tolerance: the two surfaces genuinely differ, so admitting the switch
    // would be a lie.
    let tight = CollisionSwitchLimits::new(1 << 24, 1 << 25, 1 << 22, 1 << 20, 1 << 30, 0.0);
    require_switch_error(
        state.switch(to, tight),
        |error| matches!(error, RegionCollisionSwitchError::DeviationLimit { .. }),
        "a deviation over a zero budget",
    )?;
    invariant(
        state.state_fingerprint() == state_before,
        "a refused switch keeps the state fingerprint",
    )?;
    invariant(
        state.fingerprint() == active_before,
        "a refused switch keeps the active representation",
    )?;
    invariant(
        state.is_overlapping() == overlap_before,
        "a refused switch does not create an overlap",
    )?;
    invariant(
        state.deviation_bound() == 0.0,
        "a refused switch keeps the declared bound",
    )?;
    Ok(())
}

/// Which budget refused a switch.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Budget {
    /// No budget refused; the switch was admitted.
    Accepted,
    /// [`CollisionSwitchLimits::max_active_bytes`].
    ActiveBytes,
    /// [`CollisionSwitchLimits::max_resident_bytes`].
    Resident,
    /// [`CollisionSwitchLimits::max_active_work_units`].
    ActiveWork,
    /// [`CollisionSwitchLimits::max_deviation_samples`].
    Samples,
    /// [`CollisionSwitchLimits::max_deviation_work`].
    DeviationWork,
    /// Some other variant, which is a test failure.
    Other,
}

#[test]
fn every_switch_budget_refuses_one_unit_short() -> Result<(), TestError> {
    let low = Fixture::new(3)?;
    let from = low.heightfield()?;
    let to = low.dual_contouring()?;
    // The incoming side is what the "active" budgets bound, and both sides
    // together are what the resident budget bounds.
    let next_bytes = to.bytes();
    let next_work = to.work_units();
    let resident = from.bytes() + to.bytes();
    let raw_samples = (from.vertices() + from.triangles()) + (to.vertices() + to.triangles());
    let probe = {
        let mut state = CollisionSwitchState::new(from.clone());
        state.switch(to.clone(), switch_limits())?
    };
    let deviation_work = probe.deviation_work;
    let triangles = from.triangles() + to.triangles();

    let exact = CollisionSwitchLimits::new(
        next_bytes,
        resident,
        next_work,
        raw_samples,
        deviation_work,
        8.0,
    );
    let mut state = CollisionSwitchState::new(from.clone());
    let receipt = state.switch(to.clone(), exact)?;
    invariant(
        receipt.samples < raw_samples,
        "the sample set was deduplicated below the raw footprint",
    )?;
    invariant(
        receipt.resident_bytes == resident,
        "the receipt reports both resident sides",
    )?;
    invariant(
        receipt.deviation_work == receipt.samples * triangles,
        "the deviation work is the sample count times the triangle count",
    )?;

    let short = [
        (
            CollisionSwitchLimits::new(
                next_bytes - 1,
                resident,
                next_work,
                raw_samples,
                deviation_work,
                8.0,
            ),
            "the active byte budget",
            Budget::ActiveBytes,
        ),
        (
            CollisionSwitchLimits::new(
                next_bytes,
                resident - 1,
                next_work,
                raw_samples,
                deviation_work,
                8.0,
            ),
            "the resident byte budget",
            Budget::Resident,
        ),
        (
            CollisionSwitchLimits::new(
                next_bytes,
                resident,
                next_work - 1,
                raw_samples,
                deviation_work,
                8.0,
            ),
            "the active work budget",
            Budget::ActiveWork,
        ),
        (
            CollisionSwitchLimits::new(
                next_bytes,
                resident,
                next_work,
                raw_samples - 1,
                deviation_work,
                8.0,
            ),
            "the sample budget",
            Budget::Samples,
        ),
        (
            CollisionSwitchLimits::new(
                next_bytes,
                resident,
                next_work,
                raw_samples,
                deviation_work - 1,
                8.0,
            ),
            "the deviation work budget",
            Budget::DeviationWork,
        ),
    ];
    let mut refused = 0_usize;
    for (limits, expected, kind) in short {
        let mut state = CollisionSwitchState::new(from.clone());
        let fingerprint = state.fingerprint();
        let state_fingerprint = state.state_fingerprint();
        let named = match state.switch(to.clone(), limits) {
            Ok(_) => Budget::Accepted,
            Err(RegionCollisionSwitchError::ActiveByteLimit { .. }) => Budget::ActiveBytes,
            Err(RegionCollisionSwitchError::ResidentByteLimit { .. }) => Budget::Resident,
            Err(RegionCollisionSwitchError::ActiveWorkLimit { .. }) => Budget::ActiveWork,
            Err(RegionCollisionSwitchError::SampleLimit { .. }) => Budget::Samples,
            Err(RegionCollisionSwitchError::DeviationWorkLimit { .. }) => Budget::DeviationWork,
            Err(_) => Budget::Other,
        };
        invariant(named == kind, expected)?;
        invariant(
            state.fingerprint() == fingerprint,
            "a refused switch leaves the fingerprint unchanged",
        )?;
        invariant(
            state.state_fingerprint() == state_fingerprint,
            "a refused switch leaves the state fingerprint unchanged",
        )?;
        invariant(
            !state.is_overlapping(),
            "a refused switch leaves no overlap behind",
        )?;
        refused += 1;
    }
    invariant(refused == 5, "all five budgets refused one unit short")?;
    // One unit of slack admits the same pair, so the refusals above were about
    // the budget and not about the fixture.
    let mut state = CollisionSwitchState::new(from);
    let roomy = CollisionSwitchLimits::new(
        next_bytes + 1,
        resident + 1,
        next_work + 1,
        raw_samples + 1,
        deviation_work + 1,
        8.0,
    );
    invariant(
        state.switch(to, roomy).is_ok(),
        "one unit of slack admits the same pair",
    )
}

#[test]
fn the_sample_budget_counts_the_pre_dedup_footprint() -> Result<(), TestError> {
    let low = Fixture::new(3)?;
    let from = low.heightfield()?;
    let to = low.dual_contouring()?;
    // Both sides are the same footprint, so dedup folds the shared border ring and
    // the coincident centroids away; the budget must still see the raw sum,
    // because the dedup buffer it pays for is the raw size.
    let raw_samples = (from.vertices() + from.triangles()) + (to.vertices() + to.triangles());
    let exact = CollisionSwitchLimits::new(1 << 24, 1 << 25, 1 << 22, raw_samples, 1 << 30, 8.0);
    let mut state = CollisionSwitchState::new(from.clone());
    let receipt = state.switch(to.clone(), exact)?;
    invariant(
        receipt.samples < raw_samples,
        "the samples were deduplicated, which is why the raw count is the budget",
    )?;
    // One short is refused even though the deduplicated set fits.
    let mut state = CollisionSwitchState::new(from);
    require_switch_error(
        state.switch(
            to,
            CollisionSwitchLimits::new(1 << 24, 1 << 25, 1 << 22, raw_samples - 1, 1 << 30, 8.0),
        ),
        |error| matches!(error, RegionCollisionSwitchError::SampleLimit { .. }),
        "a sample budget one short of the raw footprint",
    )
}

#[test]
fn a_switch_without_common_coverage_is_refused() -> Result<(), TestError> {
    let low = Fixture::new(3)?;
    let from = low.heightfield()?;
    // A dual-contouring pool a kilometre away: no `(x, z)` sees both sides.
    let mut positions = low.pool_positions.clone();
    for position in &mut positions {
        position[0] += 1.0e3;
        position[2] += 1.0e3;
    }
    let make = || -> Result<RegionCollisionRepresentation, TestError> {
        Ok(RegionCollisionRepresentation::DualContouring(
            build_dc_collision_lod(
                low.tile,
                &positions,
                &low.pool_normals,
                &low.pool_indices,
                DcCollisionLodLimits::new(1 << 22, 1 << 22, 1 << 28, 1 << 26, 1.0e6, 8),
            )?,
        ))
    };
    let mut state = CollisionSwitchState::new(from);
    let state_before = state.fingerprint();
    let state_fingerprint = state.state_fingerprint();
    require_switch_error(
        state.switch(make()?, switch_limits()),
        |error| matches!(error, RegionCollisionSwitchError::NoCommonCoverage),
        "a switch with no shared sample",
    )?;
    invariant(
        state.fingerprint() == state_before,
        "a refused switch keeps the active representation",
    )?;
    invariant(
        state.state_fingerprint() == state_fingerprint,
        "a refused switch keeps the state fingerprint",
    )
}

#[test]
fn the_receipt_names_both_sides() -> Result<(), TestError> {
    let fixture = Fixture::new(3)?;
    let from = fixture.heightfield()?;
    let to = fixture.dual_contouring()?;
    let previous_kind = from.kind();
    let next_kind = to.kind();
    let previous_lod = from.lod();
    let next_lod = to.lod();
    let previous_fingerprint = from.fingerprint();
    let next_fingerprint = to.fingerprint();
    let mut state = CollisionSwitchState::new(from);
    let receipt = state.switch(to, switch_limits())?;
    invariant(
        receipt.previous_kind == previous_kind && receipt.active_kind == next_kind,
        "the receipt names both representations",
    )?;
    invariant(
        receipt.previous_lod == previous_lod && receipt.active_lod == next_lod,
        "the receipt names both LODs",
    )?;
    invariant(
        receipt.previous_fingerprint == previous_fingerprint
            && receipt.active_fingerprint == next_fingerprint,
        "the receipt names both fingerprints",
    )?;
    invariant(
        receipt.superseded_fingerprint == Some(previous_fingerprint),
        "the receipt names the superseded side",
    )?;
    invariant(
        state.fingerprint() == next_fingerprint,
        "the state reports the committed fingerprint",
    )?;
    invariant(
        state
            .outgoing()
            .map(RegionCollisionRepresentation::fingerprint)
            == Some(previous_fingerprint),
        "the replaced side is resident",
    )?;
    invariant(
        receipt.switched_representation() && !receipt.switched_lod(),
        "this switch moved the representation and held the LOD",
    )?;

    // Re-committing the active side moves neither axis and measures an exact
    // zero: the only case where the bound is not a measurement of two different
    // surfaces.
    let committed = state.active().clone();
    let again = state.switch(committed, switch_limits())?;
    invariant(
        !again.switched_representation() && !again.switched_lod(),
        "re-committing the same side moves nothing",
    )?;
    invariant(
        again.measured_deviation == 0.0,
        "re-committing the same side measures an exact zero",
    )?;
    invariant(
        again.declared_bound == switch_limits().max_switch_deviation,
        "the receipt still reports the admitted bound",
    )
}

#[test]
fn the_raycast_takes_the_nearest_hit_and_agrees_with_the_height() -> Result<(), TestError> {
    let low = Fixture::new(3)?;
    let mut state = CollisionSwitchState::new(low.heightfield()?);
    state.switch(low.dual_contouring()?, switch_limits())?;
    let mut compared = 0_usize;
    for point in sample_points(low.span(), 4) {
        let height = state.height_at(point)?.height();
        let ray = SurfaceRay::new([point[0] as f32, 1.0e3, point[1] as f32], [0.0, -1.0, 0.0])
            .map_err(|_| TestError::Invariant("valid ray"))?;
        let hit = state
            .raycast(&ray, 1.0e4)?
            .ok_or(TestError::Invariant("the ray hits the overlap"))?;
        // The nearest hit of a downward ray is the highest surface, which is the
        // supremum the height query reports: the two entry points agree.
        invariant(
            (hit.position()[1] - height).abs() <= QUERY_RESIDUE,
            "the nearest hit is the supremum height",
        )?;
        invariant(
            hit.t() > 0.0 && hit.t().is_finite(),
            "the reported parameter is a real hit distance",
        )?;
        // The hit belongs to whichever side reaches the supremum there.
        let active = state.active().height_above(point)?.unwrap_or(f64::MIN);
        let outgoing = state
            .outgoing()
            .ok_or(TestError::Invariant("a side is resident"))?
            .height_above(point)?
            .unwrap_or(f64::MIN);
        let expected_kind = if active >= outgoing {
            state.active().kind()
        } else {
            state
                .outgoing()
                .ok_or(TestError::Invariant("a side is resident"))?
                .kind()
        };
        invariant(
            hit.kind() == expected_kind,
            "the nearest hit comes from the side that reaches the supremum",
        )?;
        compared += 1;
    }
    invariant(compared == 9, "nine interior rays were cast")?;
    // A ray that misses both sides says so instead of inventing a hit.
    let outside = SurfaceRay::new([1.0e3, 1.0e3, 1.0e3], [0.0, -1.0, 0.0])
        .map_err(|_| TestError::Invariant("valid ray"))?;
    invariant(
        state.raycast(&outside, 1.0e4)?.is_none(),
        "a ray outside both sides misses",
    )
}

#[test]
fn the_closest_point_uses_the_nearer_side() -> Result<(), TestError> {
    let low = Fixture::new(3)?;
    let mut state = CollisionSwitchState::new(low.heightfield()?);
    state.switch(low.dual_contouring()?, switch_limits())?;
    let headroom = 4.0;
    let mut compared = 0_usize;
    for point in sample_points(low.span(), 4) {
        let height = state.height_at(point)?.height();
        let query = [point[0], height + headroom, point[1]];
        let closest = state.closest_point(query)?;
        // The surface point directly below is always available, so the reported
        // distance can never exceed the headroom.
        invariant(
            closest.distance() <= headroom + QUERY_RESIDUE,
            "the closest point is no farther than the surface below",
        )?;
        let active = state
            .active()
            .closest_point(query)
            .map(|result| result.distance())
            .map_err(TestError::Query)?;
        let outgoing = state
            .outgoing()
            .ok_or(TestError::Invariant("a side is resident"))?
            .closest_point(query)
            .map(|result| result.distance())
            .map_err(TestError::Query)?;
        // The promise of the overlap is the nearer of the two commitments, to the
        // bit: not an average, not one side's choice.
        invariant(
            closest.distance() == active.min(outgoing),
            "the reported distance is exactly the better side's",
        )?;
        let expected_kind = if active <= outgoing {
            state.active().kind()
        } else {
            state
                .outgoing()
                .ok_or(TestError::Invariant("a side is resident"))?
                .kind()
        };
        invariant(
            closest.kind() == expected_kind,
            "the closest point comes from the nearer side",
        )?;
        compared += 1;
    }
    invariant(compared == 9, "nine interior points were queried")
}

#[test]
fn every_switch_error_variant_has_a_message() {
    let messages = [
        RegionCollisionSwitchError::LimitsInvalid,
        RegionCollisionSwitchError::ActiveByteLimit {
            needed: 9,
            limit: 3,
        },
        RegionCollisionSwitchError::ActiveWorkLimit {
            needed: 9,
            limit: 3,
        },
        RegionCollisionSwitchError::ResidentByteLimit {
            needed: 9,
            limit: 3,
        },
        RegionCollisionSwitchError::SampleLimit {
            needed: 9,
            limit: 3,
        },
        RegionCollisionSwitchError::DeviationWorkLimit {
            needed: 9,
            limit: 3,
        },
        RegionCollisionSwitchError::NoCommonCoverage,
        RegionCollisionSwitchError::DeviationLimit {
            measured: 1.0,
            limit: 0.5,
        },
        RegionCollisionSwitchError::SizeOverflow,
        RegionCollisionSwitchError::AllocationFailed,
        RegionCollisionSwitchError::Query(RegionCollisionError::Unavailable),
    ];
    let mut seen = Vec::new();
    for error in messages {
        let message = alloc::format!("{error}");
        assert!(!message.is_empty(), "every variant carries a message");
        assert!(!seen.contains(&message), "messages are distinguishable");
        seen.push(message);
    }
    assert_eq!(seen.len(), 11, "all eleven variants are covered");
    let query = [
        RegionCollisionError::Unavailable,
        RegionCollisionError::Refused {
            kind: CollisionRepresentationKind::DualContouring,
        },
    ];
    let mut nested = Vec::new();
    for error in query {
        let message = alloc::format!("{error}");
        assert!(!message.is_empty(), "the query error carries a message");
        nested.push(message);
    }
    assert_eq!(nested.len(), 2, "both query errors are covered");
}

#[test]
fn the_representation_kind_round_trips() {
    let kinds = [
        (
            RegionRepresentation::Heightfield,
            CollisionRepresentationKind::Heightfield,
            "heightfield",
        ),
        (
            RegionRepresentation::DualContouring,
            CollisionRepresentationKind::DualContouring,
            "dual-contouring",
        ),
    ];
    for (region, kind, label) in kinds {
        assert_eq!(
            CollisionRepresentationKind::from_region_representation(region),
            kind
        );
        assert_eq!(kind.to_region_representation(), region);
        assert_eq!(kind.label(), label);
    }
}
