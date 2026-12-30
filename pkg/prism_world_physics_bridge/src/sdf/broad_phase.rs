//! Deterministic, bounded grid-hash broad phase for world SDF sphere contacts.
//!
//! The sphere narrow phase is cheap per sphere but every `(sphere, resident
//! cell)` pair a caller forwards still costs a bounds test, and a cell-driven
//! consumer pays a full scan of the resident set for each sphere. That cross
//! product grows with the resident cell count, so this module replaces it with
//! a uniform grid hash over cell bounds: a sphere probes only the grid cells
//! covered by its padded bounding box, and only cells whose bounds actually
//! overlap the sphere box become candidates.
//!
//! Three properties are contractual:
//!
//! * **Determinism.** Cells are canonically sorted before they enter the
//!   table, the bucket table is a prefix-summed array (never a `HashMap`), grid
//!   probing walks coordinates in fixed X-then-Y-then-Z order, and candidates
//!   are published sorted by `(sphere, cell, brick)`. Shuffling the input cell
//!   order, or querying from two independent instances, yields bit-identical
//!   candidate sequences and fingerprints.
//! * **Fail closed.** Every bound is an explicit limit; a rejected update or
//!   query leaves the previously published cells, candidates, and report
//!   untouched.
//! * **Ordinal stability.** Candidates carry the caller's sphere ordinal and
//!   never a compacted index, so slicing the narrow phase into per-sphere
//!   candidate sets cannot change `SdfContactKey::sphere`. The batch itself is
//!   never reordered or pruned by this module.
//!
//! The published candidate list is a *filter*, not an authority: skipping a
//! sphere with no candidates is only sound if its query footprint fits inside
//! the padded box. Pass [`SdfBroadPhaseSphere::padded`] with the mip voxel
//! spacing so the eight bracket lattice points of a trilinear query are always
//! inside the box.

use core::fmt;
use core::mem::size_of;

use prism_world_residency::BrickCoord;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;

/// A caller-owned cell identity with its millimetre bounds.
///
/// `cell` is opaque to this module and is only echoed back in candidates; the
/// caller may use it as an index into its own resident table. `brick` supplies
/// the spatial key used to order candidates, and `min_mm`/`max_mm` are
/// inclusive signed millimetre bounds. Because the bounds are integers, a NaN
/// or infinite extent is unrepresentable in the type; an inverted bound is
/// rejected by [`SdfBroadPhase::update`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfBroadPhaseCell {
    /// Opaque caller identity, echoed back in every candidate.
    pub cell: u32,
    /// Brick coordinate used to order candidates.
    pub brick: BrickCoord,
    /// Inclusive minimum corner in signed millimetres.
    pub min_mm: [i64; 3],
    /// Inclusive maximum corner in signed millimetres.
    pub max_mm: [i64; 3],
}

impl SdfBroadPhaseCell {
    /// Creates one cell record. Bounds are validated on [`SdfBroadPhase::update`].
    #[must_use]
    pub const fn new(cell: u32, brick: BrickCoord, min_mm: [i64; 3], max_mm: [i64; 3]) -> Self {
        Self {
            cell,
            brick,
            min_mm,
            max_mm,
        }
    }
}

/// One sphere query with its caller-owned ordinal.
///
/// `sphere` is the ordinal of the sphere inside the caller's narrow-phase
/// batch. It is preserved verbatim so a later `SdfContactKey` keeps the same
/// `sphere` field; this module never derives its own sphere index.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfBroadPhaseSphere {
    /// Caller ordinal of the sphere, stable for the lifetime of the batch.
    pub sphere: u32,
    /// Sphere centre in signed world millimetres.
    pub center_mm: [i64; 3],
    /// Sphere radius in millimetres. Must be non-zero.
    pub radius_mm: u32,
    /// Conservative extra reach in millimetres, added to the radius.
    ///
    /// A trilinear SDF consumer reads the eight lattice points bracketing the
    /// centre, each at most one mip voxel away, so it must pass the mip voxel
    /// spacing here. A radius-only box would not be conservative.
    pub padding_mm: u32,
}

impl SdfBroadPhaseSphere {
    /// Creates a sphere query with no padding.
    #[must_use]
    pub const fn new(sphere: u32, center_mm: [i64; 3], radius_mm: u32) -> Self {
        Self {
            sphere,
            center_mm,
            radius_mm,
            padding_mm: 0,
        }
    }

    /// Returns the same query with a conservative extra reach in millimetres.
    #[must_use]
    pub const fn padded(mut self, padding_mm: u32) -> Self {
        self.padding_mm = padding_mm;
        self
    }
}

/// One candidate pair of a sphere and a possibly contacting cell.
///
/// Ordering is `(sphere, cell, brick)`: sphere-major grouping keeps each
/// sphere's candidates contiguous, and inside one sphere the entries are sorted
/// by `(cell, brick)` so callers can merge stable per-cell streams.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct SdfBroadPhaseCandidate {
    /// Caller sphere ordinal, copied from the query.
    pub sphere: u32,
    /// Caller cell identity, copied from the cell record.
    pub cell: u32,
    /// Brick coordinate of that cell.
    pub brick: BrickCoord,
}

/// Uniform-grid configuration for [`SdfBroadPhase`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfBroadPhaseConfig {
    grid_edge_mm: u32,
}

impl SdfBroadPhaseConfig {
    /// Creates a configuration with an explicit grid edge in millimetres.
    ///
    /// The edge is rounded nowhere: [`SdfBroadPhase::new`] rejects any value
    /// that is zero or not a power of two. A power of two is required because
    /// then a grid coordinate is exactly an arithmetic shift of a millimetre
    /// coordinate, which is a floor division for negative coordinates, needs no
    /// division instruction, and cannot overflow.
    #[must_use]
    pub const fn new(grid_edge_mm: u32) -> Self {
        Self { grid_edge_mm }
    }

    /// Returns the configured grid edge in millimetres.
    #[must_use]
    pub const fn grid_edge_mm(self) -> u32 {
        self.grid_edge_mm
    }
}

/// Hard limits for one [`SdfBroadPhase`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfBroadPhaseLimits {
    /// Maximum resident cell records accepted by one update.
    pub max_cells: usize,
    /// Maximum distinct occupied grid cells produced by one update.
    pub max_grid_cells: usize,
    /// Maximum candidates a single sphere may receive.
    pub max_candidates_per_sphere: usize,
    /// Maximum work units for one update plus one query.
    ///
    /// One work unit is one probed grid cell or one scanned bucket entry, so
    /// the limit bounds both the probe loop and the cluster scan.
    pub max_work: usize,
    /// Maximum logical bytes for internal scratch buffers.
    ///
    /// This covers the bucket table, the cell-index table, the registration
    /// scratch, and the staged cell copy. It excludes the caller's input slice
    /// and the published candidate list, whose capacity is bounded by
    /// `max_work` entries.
    pub max_temp_bytes: usize,
}

impl SdfBroadPhaseLimits {
    /// Creates explicit limits. They are validated when a broad phase is built.
    #[must_use]
    pub const fn new(
        max_cells: usize,
        max_grid_cells: usize,
        max_candidates_per_sphere: usize,
        max_work: usize,
        max_temp_bytes: usize,
    ) -> Self {
        Self {
            max_cells,
            max_grid_cells,
            max_candidates_per_sphere,
            max_work,
            max_temp_bytes,
        }
    }
}

/// Failure of a broad-phase construction, update, or query.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfBroadPhaseError {
    /// A configuration value is unusable.
    InvalidConfig {
        /// Offending field name.
        field: &'static str,
    },
    /// A limit is inconsistent or cannot be represented.
    InvalidLimits {
        /// Offending field name.
        field: &'static str,
    },
    /// A required buffer could not be reserved.
    AllocationFailed,
    /// The cell list exceeds its configured maximum.
    CellLimitExceeded {
        /// Cells supplied by the caller.
        required: usize,
        /// Configured maximum.
        limit: usize,
    },
    /// The same cell identity appears more than once.
    DuplicateCellId(u32),
    /// A cell has an inverted bound on at least one axis.
    InvalidCellBounds(u32),
    /// The occupied grid cells exceed their configured maximum.
    GridCellLimitExceeded {
        /// Distinct occupied grid cells.
        required: usize,
        /// Configured maximum.
        limit: usize,
    },
    /// Update or query work exceeds its configured maximum.
    WorkLimitExceeded {
        /// Work units required so far.
        required: usize,
        /// Configured maximum.
        limit: usize,
    },
    /// One sphere received more candidates than allowed.
    CandidateLimitExceeded {
        /// Sphere ordinal that overflowed.
        sphere: u32,
        /// Candidates after deduplication.
        required: usize,
        /// Configured maximum.
        limit: usize,
    },
    /// A sphere radius is zero.
    ZeroRadius(u32),
    /// A padded sphere box does not fit signed millimetre coordinates.
    SphereBoundsOverflow(u32),
    /// Internal scratch would exceed its configured logical byte limit.
    TempBytesExceeded {
        /// Logical bytes required.
        required: usize,
        /// Configured maximum.
        limit: usize,
    },
    /// Checked integer arithmetic overflowed.
    ArithmeticOverflow,
}

impl fmt::Display for SdfBroadPhaseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "SDF broad phase error: {self:?}")
    }
}

impl std::error::Error for SdfBroadPhaseError {}

/// Counts from the last successful [`SdfBroadPhase::update`] and query.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SdfBroadPhaseReport {
    /// Published cell records.
    pub cells: usize,
    /// Distinct occupied grid cells.
    pub grid_cells: usize,
    /// Bucket table length, a power of two.
    pub buckets: usize,
    /// Sphere queries in the last query.
    pub spheres: usize,
    /// Grid cells probed by the last query.
    pub probes: usize,
    /// Bucket entries scanned by the last query.
    pub scanned: usize,
    /// Probes plus scans for the last query.
    pub work: usize,
    /// Published candidates after per-sphere deduplication.
    pub candidates: usize,
}

/// Reusable registration record for one `(grid cell, cell record)` pair.
#[derive(Clone, Copy, Debug)]
struct Registration {
    bucket: u32,
    cell: u32,
    grid: [i64; 3],
}

/// Deterministic uniform-grid-hash broad phase over resident cell bounds.
#[derive(Debug)]
pub struct SdfBroadPhase {
    config: SdfBroadPhaseConfig,
    limits: SdfBroadPhaseLimits,
    shift: u32,
    bucket_mask: usize,
    starts: Vec<u32>,
    entries: Vec<u32>,
    cells: Vec<SdfBroadPhaseCell>,
    grid_cells: usize,
    regs: Vec<Registration>,
    staged_cells: Vec<SdfBroadPhaseCell>,
    staged_starts: Vec<u32>,
    staged_entries: Vec<u32>,
    sphere_candidates: Vec<SdfBroadPhaseCandidate>,
    staged_candidates: Vec<SdfBroadPhaseCandidate>,
    candidates: Vec<SdfBroadPhaseCandidate>,
    report: SdfBroadPhaseReport,
}

impl SdfBroadPhase {
    /// Builds an empty broad phase with a fixed grid edge and explicit limits.
    pub fn new(
        config: SdfBroadPhaseConfig,
        limits: SdfBroadPhaseLimits,
    ) -> Result<Self, SdfBroadPhaseError> {
        let edge = config.grid_edge_mm;
        if edge == 0 || !edge.is_power_of_two() {
            return Err(SdfBroadPhaseError::InvalidConfig {
                field: "grid_edge_mm",
            });
        }
        let shift = edge.trailing_zeros();
        // Two buckets per expected cell keeps clusters short without unbounded
        // growth; both the doubling and the power-of-two rounding are checked so
        // an absurd limit fails instead of panicking.
        let buckets = limits
            .max_cells
            .checked_mul(2)
            .and_then(usize::checked_next_power_of_two)
            .map(|buckets| buckets.max(1))
            .ok_or(SdfBroadPhaseError::InvalidLimits { field: "max_cells" })?;
        if buckets > u32::MAX as usize {
            return Err(SdfBroadPhaseError::InvalidLimits { field: "max_cells" });
        }
        let floor_bytes = buckets
            .checked_add(1)
            .and_then(|slots| slots.checked_mul(4))
            .and_then(|starts| starts.checked_add(buckets.checked_mul(4)?))
            .ok_or(SdfBroadPhaseError::ArithmeticOverflow)?;
        if floor_bytes > limits.max_temp_bytes {
            return Err(SdfBroadPhaseError::InvalidLimits {
                field: "max_temp_bytes",
            });
        }
        let mut starts = Vec::new();
        starts
            .try_reserve_exact(buckets + 1)
            .map_err(|_| SdfBroadPhaseError::AllocationFailed)?;
        starts.resize(buckets + 1, 0);
        Ok(Self {
            config,
            limits,
            shift,
            bucket_mask: buckets - 1,
            starts,
            entries: Vec::new(),
            cells: Vec::new(),
            grid_cells: 0,
            regs: Vec::new(),
            staged_cells: Vec::new(),
            staged_starts: Vec::new(),
            staged_entries: Vec::new(),
            sphere_candidates: Vec::new(),
            staged_candidates: Vec::new(),
            candidates: Vec::new(),
            report: SdfBroadPhaseReport {
                buckets,
                ..SdfBroadPhaseReport::default()
            },
        })
    }

    /// Returns the grid configuration.
    #[must_use]
    pub const fn config(&self) -> SdfBroadPhaseConfig {
        self.config
    }

    /// Returns the configured limits.
    #[must_use]
    pub const fn limits(&self) -> SdfBroadPhaseLimits {
        self.limits
    }

    /// Returns the published cell records in canonical order.
    #[must_use]
    pub fn cells(&self) -> &[SdfBroadPhaseCell] {
        &self.cells
    }

    /// Returns the number of distinct occupied grid cells.
    #[must_use]
    pub const fn grid_cells(&self) -> usize {
        self.grid_cells
    }

    /// Returns the published candidate list of the last successful query.
    #[must_use]
    pub fn candidates(&self) -> &[SdfBroadPhaseCandidate] {
        &self.candidates
    }

    /// Returns the counts of the last successful update and query.
    #[must_use]
    pub const fn report(&self) -> SdfBroadPhaseReport {
        self.report
    }

    /// Returns the candidates of one sphere as a contiguous slice.
    ///
    /// The slice is empty when the last query gave the sphere no candidate. It
    /// is ordered by `(cell, brick)`.
    #[must_use]
    pub fn candidates_for(&self, sphere: u32) -> &[SdfBroadPhaseCandidate] {
        let start = self
            .candidates
            .partition_point(|candidate| candidate.sphere < sphere);
        let end = self
            .candidates
            .partition_point(|candidate| candidate.sphere <= sphere);
        let Some(slice) = self.candidates.get(start..end) else {
            return &[];
        };
        slice
    }

    /// Returns a 64-bit fingerprint of the published cells and candidates.
    ///
    /// The value depends only on the configuration, the published candidate
    /// sequence, and the published counts, never on insertion order, address, or
    /// hash seed, so two instances fed the same cells in different orders agree.
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        let mut hash = FNV_OFFSET;
        hash = fnv_u64(hash, u64::from(self.config.grid_edge_mm));
        hash = fnv_u64(hash, self.report.cells as u64);
        hash = fnv_u64(hash, self.report.grid_cells as u64);
        hash = fnv_u64(hash, self.report.spheres as u64);
        hash = fnv_u64(hash, self.report.candidates as u64);
        for candidate in &self.candidates {
            hash = fnv_u64(hash, u64::from(candidate.sphere));
            hash = fnv_u64(hash, u64::from(candidate.cell));
            hash = fnv_u64(hash, candidate.brick.x as u64);
            hash = fnv_u64(hash, candidate.brick.y as u64);
            hash = fnv_u64(hash, candidate.brick.z as u64);
            hash = fnv_u64(hash, u64::from(candidate.brick.mip));
        }
        hash
    }

    /// Replaces the resident cell set and rebuilds the grid hash.
    ///
    /// Cells are canonically sorted by `(cell, brick)` before insertion, so the
    /// caller's order is irrelevant. Any candidate list published by an earlier
    /// query is cleared, because it named the previous cell set. On error the
    /// published cells, candidates, and report are unchanged.
    pub fn update(&mut self, cells: &[SdfBroadPhaseCell]) -> Result<(), SdfBroadPhaseError> {
        if cells.len() > self.limits.max_cells {
            return Err(SdfBroadPhaseError::CellLimitExceeded {
                required: cells.len(),
                limit: self.limits.max_cells,
            });
        }
        for cell in cells {
            for axis in 0..3 {
                if cell.min_mm[axis] > cell.max_mm[axis] {
                    return Err(SdfBroadPhaseError::InvalidCellBounds(cell.cell));
                }
            }
        }
        self.staged_cells.clear();
        self.staged_cells
            .try_reserve_exact(cells.len())
            .map_err(|_| SdfBroadPhaseError::AllocationFailed)?;
        self.staged_cells.extend_from_slice(cells);
        self.staged_cells.sort_unstable_by_key(canonical_cell_key);
        for pair in self.staged_cells.windows(2) {
            if pair[0].cell == pair[1].cell {
                return Err(SdfBroadPhaseError::DuplicateCellId(pair[0].cell));
            }
        }

        let shift = self.shift;
        let mut total: u128 = 0;
        for cell in &self.staged_cells {
            let low = cell.min_mm.map(|value| value >> shift);
            let high = cell.max_mm.map(|value| value >> shift);
            total = total
                .checked_add(grid_span(low, high)?)
                .ok_or(SdfBroadPhaseError::ArithmeticOverflow)?;
        }
        let registrations =
            usize::try_from(total).map_err(|_| SdfBroadPhaseError::ArithmeticOverflow)?;
        if registrations > u32::MAX as usize {
            return Err(SdfBroadPhaseError::ArithmeticOverflow);
        }
        if registrations > self.limits.max_work {
            return Err(SdfBroadPhaseError::WorkLimitExceeded {
                required: registrations,
                limit: self.limits.max_work,
            });
        }
        let temp_bytes = self
            .staged_cells
            .len()
            .checked_mul(size_of::<SdfBroadPhaseCell>())
            .and_then(|bytes| {
                bytes.checked_add(registrations.checked_mul(size_of::<Registration>())?)
            })
            .and_then(|bytes| bytes.checked_add(registrations.checked_mul(4)?))
            .and_then(|bytes| bytes.checked_add((self.bucket_mask + 2).checked_mul(4)?))
            .ok_or(SdfBroadPhaseError::ArithmeticOverflow)?;
        if temp_bytes > self.limits.max_temp_bytes {
            return Err(SdfBroadPhaseError::TempBytesExceeded {
                required: temp_bytes,
                limit: self.limits.max_temp_bytes,
            });
        }

        self.regs.clear();
        self.regs
            .try_reserve_exact(registrations)
            .map_err(|_| SdfBroadPhaseError::AllocationFailed)?;
        let mask = self.bucket_mask;
        for (index, cell) in self.staged_cells.iter().enumerate() {
            let cell_index =
                u32::try_from(index).map_err(|_| SdfBroadPhaseError::ArithmeticOverflow)?;
            let low = cell.min_mm.map(|value| value >> shift);
            let high = cell.max_mm.map(|value| value >> shift);
            for z in low[2]..=high[2] {
                for y in low[1]..=high[1] {
                    for x in low[0]..=high[0] {
                        let grid = [x, y, z];
                        self.regs.push(Registration {
                            bucket: grid_bucket(grid, mask),
                            cell: cell_index,
                            grid,
                        });
                    }
                }
            }
        }

        // Count distinct occupied grid cells; this is the residency spread the
        // caller promised to bound, not the registration count.
        self.regs
            .sort_unstable_by_key(|reg| (reg.grid[0], reg.grid[1], reg.grid[2]));
        let mut grid_cells = 0_usize;
        let mut previous: Option<[i64; 3]> = None;
        for reg in &self.regs {
            if previous != Some(reg.grid) {
                grid_cells += 1;
                previous = Some(reg.grid);
            }
        }
        if grid_cells > self.limits.max_grid_cells {
            return Err(SdfBroadPhaseError::GridCellLimitExceeded {
                required: grid_cells,
                limit: self.limits.max_grid_cells,
            });
        }

        // Ordering by bucket first makes each bucket's run contiguous, so the
        // prefix-summed offsets and the entry table are filled in one pass and
        // each bucket ends up sorted by cell index.
        self.regs.sort_unstable_by_key(|reg| {
            (reg.bucket, reg.cell, reg.grid[0], reg.grid[1], reg.grid[2])
        });
        let buckets = self.bucket_mask + 1;
        self.staged_starts.clear();
        self.staged_starts
            .try_reserve_exact(buckets + 1)
            .map_err(|_| SdfBroadPhaseError::AllocationFailed)?;
        self.staged_starts.resize(buckets + 1, 0);
        for reg in &self.regs {
            let slot = self
                .staged_starts
                .get_mut(reg.bucket as usize + 1)
                .ok_or(SdfBroadPhaseError::ArithmeticOverflow)?;
            *slot = slot
                .checked_add(1)
                .ok_or(SdfBroadPhaseError::ArithmeticOverflow)?;
        }
        for index in 1..=buckets {
            let previous = *self
                .staged_starts
                .get(index - 1)
                .ok_or(SdfBroadPhaseError::ArithmeticOverflow)?;
            let slot = self
                .staged_starts
                .get_mut(index)
                .ok_or(SdfBroadPhaseError::ArithmeticOverflow)?;
            *slot = slot
                .checked_add(previous)
                .ok_or(SdfBroadPhaseError::ArithmeticOverflow)?;
        }
        self.staged_entries.clear();
        self.staged_entries
            .try_reserve_exact(self.regs.len())
            .map_err(|_| SdfBroadPhaseError::AllocationFailed)?;
        for reg in &self.regs {
            self.staged_entries.push(reg.cell);
        }

        core::mem::swap(&mut self.cells, &mut self.staged_cells);
        core::mem::swap(&mut self.starts, &mut self.staged_starts);
        core::mem::swap(&mut self.entries, &mut self.staged_entries);
        self.grid_cells = grid_cells;
        self.candidates.clear();
        self.staged_candidates.clear();
        self.report = SdfBroadPhaseReport {
            cells: self.cells.len(),
            grid_cells,
            buckets,
            ..SdfBroadPhaseReport::default()
        };
        Ok(())
    }

    /// Publishes the candidate cells of every sphere.
    ///
    /// Spheres are processed in caller order but published sorted by
    /// `(sphere, cell, brick)`, so the result does not depend on that order.
    /// Each grid cell a sphere box probes contributes its cells; a cell that
    /// overlaps the box from several probed grid cells is deduplicated. On error
    /// the previously published candidates and report are unchanged.
    pub fn query(
        &mut self,
        spheres: &[SdfBroadPhaseSphere],
    ) -> Result<&[SdfBroadPhaseCandidate], SdfBroadPhaseError> {
        self.staged_candidates.clear();
        self.staged_candidates
            .try_reserve(spheres.len())
            .map_err(|_| SdfBroadPhaseError::AllocationFailed)?;
        let mut probes = 0_usize;
        let mut scanned = 0_usize;
        let mut work = 0_usize;
        for sphere in spheres {
            if sphere.radius_mm == 0 {
                return Err(SdfBroadPhaseError::ZeroRadius(sphere.sphere));
            }
            let reach = sphere
                .radius_mm
                .checked_add(sphere.padding_mm)
                .ok_or(SdfBroadPhaseError::SphereBoundsOverflow(sphere.sphere))?;
            let reach = i64::from(reach);
            let mut low = [0_i64; 3];
            let mut high = [0_i64; 3];
            for axis in 0..3 {
                low[axis] = sphere.center_mm[axis]
                    .checked_sub(reach)
                    .ok_or(SdfBroadPhaseError::SphereBoundsOverflow(sphere.sphere))?;
                high[axis] = sphere.center_mm[axis]
                    .checked_add(reach)
                    .ok_or(SdfBroadPhaseError::SphereBoundsOverflow(sphere.sphere))?;
            }
            let shift = self.shift;
            let low_grid = low.map(|value| value >> shift);
            let high_grid = high.map(|value| value >> shift);

            self.sphere_candidates.clear();
            let mut z = low_grid[2];
            loop {
                let mut y = low_grid[1];
                loop {
                    let mut x = low_grid[0];
                    loop {
                        probes += 1;
                        work += 1;
                        if work > self.limits.max_work {
                            return Err(SdfBroadPhaseError::WorkLimitExceeded {
                                required: work,
                                limit: self.limits.max_work,
                            });
                        }
                        let bucket = grid_bucket([x, y, z], self.bucket_mask) as usize;
                        let start = *self
                            .starts
                            .get(bucket)
                            .ok_or(SdfBroadPhaseError::ArithmeticOverflow)?
                            as usize;
                        let end = *self
                            .starts
                            .get(bucket + 1)
                            .ok_or(SdfBroadPhaseError::ArithmeticOverflow)?
                            as usize;
                        for index in start..end {
                            scanned += 1;
                            work += 1;
                            if work > self.limits.max_work {
                                return Err(SdfBroadPhaseError::WorkLimitExceeded {
                                    required: work,
                                    limit: self.limits.max_work,
                                });
                            }
                            let cell_index = *self
                                .entries
                                .get(index)
                                .ok_or(SdfBroadPhaseError::ArithmeticOverflow)?;
                            let cell = *self
                                .cells
                                .get(cell_index as usize)
                                .ok_or(SdfBroadPhaseError::ArithmeticOverflow)?;
                            if aabb_overlap(low, high, cell.min_mm, cell.max_mm) {
                                if self.sphere_candidates.len() == self.sphere_candidates.capacity()
                                {
                                    self.sphere_candidates
                                        .try_reserve(64)
                                        .map_err(|_| SdfBroadPhaseError::AllocationFailed)?;
                                }
                                self.sphere_candidates.push(SdfBroadPhaseCandidate {
                                    sphere: sphere.sphere,
                                    cell: cell.cell,
                                    brick: cell.brick,
                                });
                            }
                        }
                        if x == high_grid[0] {
                            break;
                        }
                        x += 1;
                    }
                    if y == high_grid[1] {
                        break;
                    }
                    y += 1;
                }
                if z == high_grid[2] {
                    break;
                }
                z += 1;
            }

            self.sphere_candidates.sort_unstable_by_key(inner_key);
            self.sphere_candidates.dedup();
            if self.sphere_candidates.len() > self.limits.max_candidates_per_sphere {
                return Err(SdfBroadPhaseError::CandidateLimitExceeded {
                    sphere: sphere.sphere,
                    required: self.sphere_candidates.len(),
                    limit: self.limits.max_candidates_per_sphere,
                });
            }
            self.staged_candidates
                .extend_from_slice(&self.sphere_candidates);
        }
        self.staged_candidates.sort_unstable_by_key(candidate_key);
        self.staged_candidates.dedup();
        core::mem::swap(&mut self.candidates, &mut self.staged_candidates);
        self.report = SdfBroadPhaseReport {
            spheres: spheres.len(),
            probes,
            scanned,
            work,
            candidates: self.candidates.len(),
            ..self.report
        };
        Ok(&self.candidates)
    }
}

/// Canonical `(cell, brick)` order used before insertion and inside a sphere.
fn canonical_cell_key(cell: &SdfBroadPhaseCell) -> (u32, i32, i32, i32, u8) {
    (
        cell.cell,
        cell.brick.x,
        cell.brick.y,
        cell.brick.z,
        cell.brick.mip,
    )
}

/// Candidate order inside one sphere.
fn inner_key(candidate: &SdfBroadPhaseCandidate) -> (u32, i32, i32, i32, u8) {
    (
        candidate.cell,
        candidate.brick.x,
        candidate.brick.y,
        candidate.brick.z,
        candidate.brick.mip,
    )
}

/// Candidate order of the published list: sphere-major, then `(cell, brick)`.
fn candidate_key(candidate: &SdfBroadPhaseCandidate) -> (u32, u32, i32, i32, i32, u8) {
    let inner = inner_key(candidate);
    (
        candidate.sphere,
        inner.0,
        inner.1,
        inner.2,
        inner.3,
        inner.4,
    )
}

/// Number of grid coordinates a floor-divided inclusive box covers.
fn grid_span(low: [i64; 3], high: [i64; 3]) -> Result<u128, SdfBroadPhaseError> {
    let mut span: u128 = 1;
    for axis in 0..3 {
        let extent = i128::from(high[axis])
            .checked_sub(i128::from(low[axis]))
            .and_then(|value| value.checked_add(1))
            .ok_or(SdfBroadPhaseError::ArithmeticOverflow)?;
        let extent = u128::try_from(extent).map_err(|_| SdfBroadPhaseError::ArithmeticOverflow)?;
        span = span
            .checked_mul(extent)
            .ok_or(SdfBroadPhaseError::ArithmeticOverflow)?;
    }
    Ok(span)
}

/// Inclusive box overlap; no arithmetic, so no overflow path.
fn aabb_overlap(low: [i64; 3], high: [i64; 3], cell_min: [i64; 3], cell_max: [i64; 3]) -> bool {
    (0..3).all(|axis| low[axis] <= cell_max[axis] && cell_min[axis] <= high[axis])
}

/// Deterministic FNV-1a based grid hash followed by an avalanche step.
///
/// `mask` is `2^k - 1`, so the modulo is a mask and the bucket choice depends
/// only on the coordinate bits.
fn grid_bucket(grid: [i64; 3], mask: usize) -> u32 {
    let mut hash = FNV_OFFSET;
    for value in grid {
        hash = (hash ^ (value as u64)).wrapping_mul(FNV_PRIME);
        hash = hash.rotate_left(23);
    }
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    hash ^= hash >> 32;
    (hash & mask as u64) as u32
}

/// Accumulates one 64-bit word into an FNV-1a style fingerprint.
fn fnv_u64(mut hash: u64, value: u64) -> u64 {
    hash ^= value;
    hash.wrapping_mul(FNV_PRIME)
}
