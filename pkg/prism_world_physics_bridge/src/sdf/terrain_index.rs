//! Deterministic micrometre brick index over terrain triangles.
//!
//! [`SdfTerrainContactBatch`](crate::SdfTerrainContactBatch) can only afford to
//! run its exact triangle pre-filter over a handful of triangles per body. The
//! default path scans the whole triangle list, so its cost is linear in the
//! terrain size and the whole batch becomes the dominant per-tick expense on a
//! real terrain export. This module is the optional accelerator: it buckets
//! triangles into a uniform brick grid and hands the narrow phase a short,
//! ascending list of triangle ranks instead of the whole set.
//!
//! # Why a plain grid and not a tree
//!
//! The accelerator must be *exactly* invisible in the output and fully
//! reproducible. A uniform grid built from integer arithmetic gives both: the
//! brick of a coordinate is a division, the brick range of a box is two
//! divisions, and every brick key is a `u64`, so the storage order of the index
//! is a total order on integers rather than a floating-point tie-break. A
//! hierarchy would need node splits chosen from the data, and every such choice
//! is a place where a compiler or a refactoring can change the result.
//!
//! # Structure
//!
//! The resident index is four flat arrays:
//!
//! * `keys` — the packed brick keys, strictly ascending. A key packs the three
//!   signed brick coordinates into one `u64`: 21 bits per axis, biased by
//!   `2^20`, so `x` occupies bits 42..63, `y` bits 21..42, and `z` bits 0..21.
//!   Sorting keys therefore sorts lexicographically by `x`, then `y`, then `z`.
//! * `entries` — the triangle ranks, grouped by brick and ascending inside one
//!   brick.
//! * `starts` — `keys.len() + 1` offsets into `entries`, so brick `i` owns
//!   `entries[starts[i]..starts[i + 1]]`.
//! * `stamp` — one bit per triangle rank, used by the query as a visit mark.
//!   Setting a bit deduplicates the offers for free, and walking the words in
//!   order emits the ranks ascending, which is exactly the order the linear
//!   path visits them in. That is what removes the sort from the hot path:
//!   an unoptimised `sort_unstable` over a few thousand ranks costs more than
//!   the whole linear scan it was meant to beat.
//!
//! Nothing in the index stores a floating-point number, and the brick of a
//! triangle is derived from its bounds only, never from its winding.
//!
//! # Conservativeness
//!
//! The index is a *pre-filter of a pre-filter*. It never decides that a
//! triangle is far away in the sense the narrow phase cares about; it only
//! decides which triangles are worth handing to the exact
//! [`bounds_overlap`](crate::SdfTerrainContactBatch::generate) test, which still
//! runs unchanged on every candidate. Two properties make the set of triangles
//! that reach the narrow phase identical to the unindexed path:
//!
//! 1. **The integer box contains the real box.** A triangle's brick range comes
//!    from its `min`/`max` converted to micrometres with an outward rounding of
//!    two micrometres. `floor(x * 1e6)` is never above the true value by more
//!    than one count and the subtracted slack is two counts, so the integer
//!    interval provably contains the `f64` interval; the same holds upward.
//! 2. **Intersecting boxes share a brick.** Cell indices are monotone in the
//!    coordinate (`div_euclid` is floor division), so a point that lies in two
//!    intervals lies in a brick that both ranges include.
//!
//! Together they mean: the exact test can only accept triangles the index
//! offered. The reverse inclusion — every triangle the exact test accepts is
//! offered — is what makes the output bit-identical, and it follows because a
//! triangle whose `f64` bounds overlap the body's `f64` bounds has a brick in
//! common with the body's brick range. Duplicated offers are impossible: the
//! query collects brick membership into one list, sorts it, and removes repeats.
//!
//! # Volume
//!
//! A uniform grid over-decomposes along a diagonal of the bounding volume, so a
//! large flat ground mesh occupies its bricks densely but a thin, steeply
//! slanted mesh occupies many bricks along its span. That over-visit is bounded
//! by the brick count and is charged to the work budget; it can never lose a
//! triangle.
//!
//! # Budgets
//!
//! Building and querying are both budgeted, and both fail closed: the builder
//! checks the triangle count, the brick count, the entry count, the resident
//! bytes, and the build work before it touches the batch, and a query checks the
//! bricks it opens and the candidates it offers before the narrow phase runs.

use core::mem::size_of;

use super::terrain_contact::TerrainTriangle;
use super::SdfTerrainContactError;

/// Bits one brick coordinate occupies in the packed key.
pub const SDF_TERRAIN_INDEX_AXIS_BITS: u32 = 21;

/// Number of distinct brick coordinates per axis.
pub const SDF_TERRAIN_INDEX_AXIS_LIMIT: i64 = 1 << SDF_TERRAIN_INDEX_AXIS_BITS;

/// Brick coordinate bias: brick coordinates live in
/// `-SDF_TERRAIN_INDEX_AXIS_BIAS..SDF_TERRAIN_INDEX_AXIS_BIAS`.
pub const SDF_TERRAIN_INDEX_AXIS_BIAS: i64 = SDF_TERRAIN_INDEX_AXIS_LIMIT / 2;

/// Default brick edge length in micrometres (one metre).
///
/// One metre keeps a typical ground tile at a handful of bricks while a
/// micrometre-scale brick would explode the brick count on any real terrain
/// span; the caller can shrink it when a level is small and dense.
pub const SDF_TERRAIN_INDEX_CELL_UM: i64 = 1_000_000;

/// Work units charged for one brick a query opens (including bricks whose
/// `y`/`z` slab does not match).
pub const SDF_TERRAIN_WORK_PER_INDEX_CELL: usize = 1;

/// Micrometres per metre.
const SDF_TERRAIN_INDEX_UM_PER_M: f64 = 1.0e6;

/// Outward quantisation slack, in micrometres.
///
/// Covers both the half-count rounding of a single `round`/`floor` and the
/// one-count error a `f64` product can introduce just below an integer, so the
/// integer interval is guaranteed to contain the `f64` interval it came from.
const SDF_TERRAIN_INDEX_SLACK_UM: i64 = 2;

/// Mask of one packed axis field.
const SDF_TERRAIN_INDEX_AXIS_MASK: u64 = (1 << SDF_TERRAIN_INDEX_AXIS_BITS) - 1;

/// Budgets for building and querying a [`SdfTerrainIndexLimits`]-driven index.
///
/// Every field is a hard ceiling. A build that would exceed one is rejected
/// before the batch changes, and a query that would exceed one returns an error
/// before the narrow phase runs, so a rejected tick publishes nothing.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfTerrainIndexLimits {
    /// Brick edge length in micrometres; must be positive.
    pub cell_um: i64,
    /// Triangles the index may hold.
    pub max_triangles: usize,
    /// Bricks the index may hold.
    pub max_cells: usize,
    /// `(brick, triangle)` pairs the index may hold.
    pub max_entries: usize,
    /// Resident bytes the index may hold.
    pub max_bytes: usize,
    /// Build work units the index may spend.
    pub max_build_work: usize,
    /// Bricks one query may open.
    pub max_query_cells: usize,
    /// Triangles one query may offer to the exact pre-filter.
    pub max_query_candidates: usize,
}

impl SdfTerrainIndexLimits {
    /// Builds a budget set from explicit values.
    #[must_use]
    pub const fn new(
        cell_um: i64,
        max_triangles: usize,
        max_cells: usize,
        max_entries: usize,
        max_bytes: usize,
        max_build_work: usize,
        max_query_cells: usize,
        max_query_candidates: usize,
    ) -> Self {
        Self {
            cell_um,
            max_triangles,
            max_cells,
            max_entries,
            max_bytes,
            max_build_work,
            max_query_cells,
            max_query_candidates,
        }
    }

    /// Rejects a budget that could not describe a usable index.
    ///
    /// # Errors
    ///
    /// Returns [`SdfTerrainContactError::InvalidIndexLimits`] naming the first
    /// field that is not positive.
    pub fn validate(&self) -> Result<(), SdfTerrainContactError> {
        let fields = [
            ("cell_um", self.cell_um > 0),
            ("max_triangles", self.max_triangles > 0),
            ("max_cells", self.max_cells > 0),
            ("max_entries", self.max_entries > 0),
            ("max_bytes", self.max_bytes > 0),
            ("max_build_work", self.max_build_work > 0),
            ("max_query_cells", self.max_query_cells > 0),
            ("max_query_candidates", self.max_query_candidates > 0),
        ];
        for (field, positive) in fields {
            if !positive {
                return Err(SdfTerrainContactError::InvalidIndexLimits { field });
            }
        }
        Ok(())
    }
}

impl Default for SdfTerrainIndexLimits {
    fn default() -> Self {
        Self {
            cell_um: SDF_TERRAIN_INDEX_CELL_UM,
            max_triangles: 1 << 18,
            max_cells: 1 << 18,
            max_entries: 1 << 20,
            max_bytes: 24 << 20,
            max_build_work: 1 << 21,
            max_query_cells: 1 << 16,
            max_query_candidates: 1 << 14,
        }
    }
}

/// What an index actually holds.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SdfTerrainIndexStats {
    /// Triangles the index was built from.
    pub triangles: usize,
    /// Distinct bricks.
    pub cells: usize,
    /// `(brick, triangle)` pairs.
    pub entries: usize,
    /// Resident bytes: keys, starts, and entries.
    pub bytes: usize,
    /// Build work units spent.
    pub build_work: usize,
    /// Brick edge length in micrometres.
    pub cell_um: i64,
}

/// A brick index over the triangle bounds of one batch.
#[derive(Clone, Debug, Default)]
pub(crate) struct TerrainBrickIndex {
    limits: SdfTerrainIndexLimits,
    keys: Vec<u64>,
    starts: Vec<u32>,
    entries: Vec<u32>,
    stamp: Vec<u64>,
    triangles: usize,
    build_work: usize,
}

impl TerrainBrickIndex {
    /// Buckets the bounds of every triangle in `triangles` into the brick grid.
    ///
    /// Each triangle's `(min, max)` corner pair is converted to micrometres once,
    /// so the build cost is linear in the triangle count plus the number of
    /// `(brick, triangle)` pairs it produces.
    ///
    /// # Errors
    ///
    /// Rejects invalid limits, more triangles than the budget allows, a triangle
    /// outside the indexable coordinate range, and any build that would exceed
    /// the brick, entry, byte, or work budget. A rejected build returns no
    /// index, so the caller's state is unchanged.
    pub(crate) fn build(
        limits: SdfTerrainIndexLimits,
        triangles: &[TerrainTriangle],
    ) -> Result<Self, SdfTerrainContactError> {
        limits.validate()?;
        let triangle_count = triangles.len();
        if triangle_count > limits.max_triangles {
            return Err(SdfTerrainContactError::IndexTriangleLimitExceeded {
                required: triangle_count,
                limit: limits.max_triangles,
            });
        }
        let mut pairs: Vec<(u64, u32)> = Vec::new();
        let mut build_work = 0usize;
        for (rank, triangle) in triangles.iter().enumerate() {
            charge_build_work(&mut build_work, 1, limits.max_build_work)?;
            let (min, max) = triangle.bounds();
            let mut lo = [0i64; 3];
            let mut hi = [0i64; 3];
            for axis in 0..3 {
                lo[axis] = brick_inward(min[axis], limits.cell_um);
                hi[axis] = brick_outward(max[axis], limits.cell_um);
            }
            for axis in 0..3 {
                if !indexable(lo[axis]) || !indexable(hi[axis]) {
                    return Err(SdfTerrainContactError::IndexCoordinateOutOfRange {
                        triangle: u32::try_from(rank)
                            .map_err(|_| SdfTerrainContactError::ArithmeticOverflow)?,
                        axis: axis as u8,
                    });
                }
            }
            let mut x = lo[0];
            while x <= hi[0] {
                let mut y = lo[1];
                while y <= hi[1] {
                    let mut z = lo[2];
                    while z <= hi[2] {
                        charge_build_work(&mut build_work, 1, limits.max_build_work)?;
                        if pairs.len() >= limits.max_entries {
                            return Err(SdfTerrainContactError::IndexEntryLimitExceeded {
                                required: pairs.len() + 1,
                                limit: limits.max_entries,
                            });
                        }
                        pairs.push((
                            pack_brick(x, y, z),
                            u32::try_from(rank)
                                .map_err(|_| SdfTerrainContactError::ArithmeticOverflow)?,
                        ));
                        z += 1;
                    }
                    y += 1;
                }
                x += 1;
            }
        }
        pairs.sort_unstable();

        let cells = if pairs.is_empty() {
            0
        } else {
            let mut distinct = 1usize;
            for slot in 1..pairs.len() {
                if pairs[slot].0 != pairs[slot - 1].0 {
                    distinct += 1;
                }
            }
            distinct
        };
        if cells > limits.max_cells {
            return Err(SdfTerrainContactError::IndexCellLimitExceeded {
                required: cells,
                limit: limits.max_cells,
            });
        }
        for _ in 0..cells {
            charge_build_work(&mut build_work, 1, limits.max_build_work)?;
        }
        let words = triangle_count.div_ceil(u64::BITS as usize);
        let bytes = index_bytes(cells, pairs.len(), words);
        if bytes > limits.max_bytes {
            return Err(SdfTerrainContactError::IndexByteLimitExceeded {
                required: bytes,
                limit: limits.max_bytes,
            });
        }

        let mut keys: Vec<u64> = Vec::new();
        let mut starts: Vec<u32> = Vec::new();
        let mut entries: Vec<u32> = Vec::new();
        let mut stamp: Vec<u64> = Vec::new();
        keys.try_reserve_exact(cells)
            .map_err(|_| SdfTerrainContactError::AllocationFailed)?;
        starts
            .try_reserve_exact(cells + 1)
            .map_err(|_| SdfTerrainContactError::AllocationFailed)?;
        entries
            .try_reserve_exact(pairs.len())
            .map_err(|_| SdfTerrainContactError::AllocationFailed)?;
        stamp
            .try_reserve_exact(words)
            .map_err(|_| SdfTerrainContactError::AllocationFailed)?;
        stamp.resize(words, 0);
        starts.push(0);
        let mut previous: Option<u64> = None;
        for (key, rank) in pairs {
            if previous != Some(key) {
                if previous.is_some() {
                    starts.push(
                        u32::try_from(entries.len())
                            .map_err(|_| SdfTerrainContactError::ArithmeticOverflow)?,
                    );
                }
                keys.push(key);
                previous = Some(key);
            }
            entries.push(rank);
        }
        starts.push(
            u32::try_from(entries.len()).map_err(|_| SdfTerrainContactError::ArithmeticOverflow)?,
        );
        Ok(Self {
            limits,
            keys,
            starts,
            entries,
            stamp,
            triangles: triangle_count,
            build_work,
        })
    }

    /// What the index holds.
    pub(crate) fn stats(&self) -> SdfTerrainIndexStats {
        SdfTerrainIndexStats {
            triangles: self.triangles,
            cells: self.keys.len(),
            entries: self.entries.len(),
            bytes: index_bytes(self.keys.len(), self.entries.len(), self.stamp.len()),
            build_work: self.build_work,
            cell_um: self.limits.cell_um,
        }
    }

    /// How many bit words a query sweeps to emit the ranks in ascending order.
    ///
    /// The sweep is one word per 64 triangles, which is what makes the ordered
    /// emission cheaper than sorting the candidate list, so the caller charges
    /// it as one unit of work per word.
    pub(crate) const fn stamp_words(&self) -> usize {
        self.stamp.len()
    }

    /// Collects, ascending and without repeats, the ranks of the triangles whose
    /// bricks intersect the box `bounds` grown by `margin`.
    ///
    /// `candidates` is cleared first. `cells_visited` accumulates the number of
    /// bricks opened, which is where the index cost lives.
    ///
    /// # Errors
    ///
    /// Returns [`SdfTerrainContactError::IndexQueryCellLimitExceeded`] when one
    /// query would open more bricks than the budget allows, or
    /// [`SdfTerrainContactError::IndexCandidateLimitExceeded`] when the offered
    /// list outgrows its budget, or [`SdfTerrainContactError::ArithmeticOverflow`]
    /// when the visited count cannot be represented.
    pub(crate) fn query(
        &mut self,
        bounds: ([f64; 3], [f64; 3]),
        margin: [f64; 3],
        cells_visited: &mut usize,
        candidates: &mut Vec<u32>,
    ) -> Result<(), SdfTerrainContactError> {
        candidates.clear();
        self.stamp.fill(0);
        let mut lo = [0i64; 3];
        let mut hi = [0i64; 3];
        for axis in 0..3 {
            lo[axis] = clamp_brick(brick_inward(
                bounds.0[axis] - margin[axis],
                self.limits.cell_um,
            ));
            hi[axis] = clamp_brick(brick_outward(
                bounds.1[axis] + margin[axis],
                self.limits.cell_um,
            ));
        }
        let from = self
            .keys
            .partition_point(|key| unpack_axis(*key, 0) < lo[0]);
        let to = self
            .keys
            .partition_point(|key| unpack_axis(*key, 0) <= hi[0]);
        let opened = to.saturating_sub(from);
        if opened != 0 {
            *cells_visited = cells_visited
                .checked_add(opened)
                .ok_or(SdfTerrainContactError::ArithmeticOverflow)?;
            if opened > self.limits.max_query_cells {
                return Err(SdfTerrainContactError::IndexQueryCellLimitExceeded {
                    required: opened,
                    limit: self.limits.max_query_cells,
                });
            }
            let mut offered = 0usize;
            for slot in from..to {
                let key = self.keys[slot];
                let y = unpack_axis(key, 1);
                let z = unpack_axis(key, 2);
                if y < lo[1] || y > hi[1] || z < lo[2] || z > hi[2] {
                    continue;
                }
                let start = self.starts[slot] as usize;
                let end = self.starts[slot + 1] as usize;
                for rank in &self.entries[start..end] {
                    let word = (*rank / u64::BITS) as usize;
                    let bit = 1u64 << (*rank % u64::BITS);
                    if self.stamp[word] & bit == 0 {
                        self.stamp[word] |= bit;
                        offered += 1;
                        if offered > self.limits.max_query_candidates {
                            return Err(SdfTerrainContactError::IndexCandidateLimitExceeded {
                                required: offered,
                                limit: self.limits.max_query_candidates,
                            });
                        }
                    }
                }
            }
        }
        for (word, bits) in self.stamp.iter().copied().enumerate() {
            let mut bits = bits;
            while bits != 0 {
                let bit = bits.trailing_zeros();
                bits &= bits - 1;
                candidates.push((word as u32) * u64::BITS + bit);
            }
        }
        Ok(())
    }
}

/// Packs three signed brick coordinates into one key.
fn pack_brick(x: i64, y: i64, z: i64) -> u64 {
    let x = (x + SDF_TERRAIN_INDEX_AXIS_BIAS) as u64;
    let y = (y + SDF_TERRAIN_INDEX_AXIS_BIAS) as u64;
    let z = (z + SDF_TERRAIN_INDEX_AXIS_BIAS) as u64;
    let bits = SDF_TERRAIN_INDEX_AXIS_BITS;
    (x << (2 * bits)) | (y << bits) | z
}

/// Extracts one signed brick coordinate from a packed key.
fn unpack_axis(key: u64, axis: usize) -> i64 {
    let shift = SDF_TERRAIN_INDEX_AXIS_BITS * (2 - axis as u32);
    (((key >> shift) & SDF_TERRAIN_INDEX_AXIS_MASK) as i64) - SDF_TERRAIN_INDEX_AXIS_BIAS
}

/// `true` when a brick coordinate can be packed and recovered.
fn indexable(brick: i64) -> bool {
    (-SDF_TERRAIN_INDEX_AXIS_BIAS..SDF_TERRAIN_INDEX_AXIS_BIAS).contains(&brick)
}

/// Clamps a brick coordinate into the packable range.
///
/// A query clamps instead of failing because the index only holds triangles
/// inside the range: a box outside it cannot overlap an indexed triangle, so the
/// clamped range is still a superset of every triangle worth testing.
fn clamp_brick(brick: i64) -> i64 {
    brick.clamp(
        -SDF_TERRAIN_INDEX_AXIS_BIAS,
        SDF_TERRAIN_INDEX_AXIS_BIAS - 1,
    )
}

/// Brick range of a box minimum per axis.
///
/// The brick index of the lowest coordinate the box can occupy: two micrometres
/// below the converted value, floored into the grid, so the range can only grow.
fn brick_inward(corner_m: f64, cell_um: i64) -> i64 {
    let um = (corner_m * SDF_TERRAIN_INDEX_UM_PER_M).floor() as i64;
    (um - SDF_TERRAIN_INDEX_SLACK_UM).div_euclid(cell_um)
}

/// Brick range of a box maximum per axis, rounded so the range can only grow.
fn brick_outward(corner_m: f64, cell_um: i64) -> i64 {
    let um = (corner_m * SDF_TERRAIN_INDEX_UM_PER_M).ceil() as i64;
    (um + SDF_TERRAIN_INDEX_SLACK_UM).div_euclid(cell_um)
}

/// Resident bytes of an index with `cells` bricks and `entries` pairs.
fn index_bytes(cells: usize, entries: usize, words: usize) -> usize {
    let keys = cells.saturating_mul(size_of::<u64>());
    let starts = cells.saturating_add(1).saturating_mul(size_of::<u32>());
    let entries = entries.saturating_mul(size_of::<u32>());
    let stamp = words.saturating_mul(size_of::<u64>());
    keys.saturating_add(starts)
        .saturating_add(entries)
        .saturating_add(stamp)
}

/// Charges build work, failing closed when the budget is spent.
fn charge_build_work(
    work: &mut usize,
    units: usize,
    limit: usize,
) -> Result<(), SdfTerrainContactError> {
    *work = work
        .checked_add(units)
        .ok_or(SdfTerrainContactError::ArithmeticOverflow)?;
    if *work > limit {
        return Err(SdfTerrainContactError::IndexBuildWorkLimitExceeded {
            required: *work,
            limit,
        });
    }
    Ok(())
}
