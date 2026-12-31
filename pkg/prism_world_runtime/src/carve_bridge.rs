//! Simulated surface deltas onto the terrain heightfield edit transaction.
//!
//! `prism_world_sim` publishes per-cell erosion and deposition in voxel mass
//! units and has no notion of a lattice; `prism_world_terrain` owns the
//! authoritative heightfield (millimetre samples on a tile lattice) and the
//! transactional write path, but its only per-sample entry point,
//! `river_carve::prepare_carve`, consumes [`CarveSample`]s that a river reach
//! produces. Nothing in either crate turns the first into the second, so a
//! simulation result can never reach the geometry. This module is that adapter,
//! and it is a pure translation: no erosion, deposition, splatting or mesh
//! algorithm is re-implemented here.
//!
//! # The three translation rules
//!
//! 1. **Cell → sample.** A delta names a simulation cell. [`CarveCellLayout`]
//!    maps that cell's centre to face-local millimetres, and
//!    [`lattice_sample_index`] snaps the position to the *nearest* lattice
//!    sample with the terrain's own round-half-up rule
//!    `(offset * 2 + spacing).div_euclid(2 * spacing)`. [`lattice_sample_owners`]
//!    then names the tile (or the two tiles) that own that sample, with
//!    `river_carve`'s ownership rule: a sample on an interior tile border is
//!    owned by both tiles at local index `side_len` / `0`, and a sample on the
//!    face border by the tile inside it at local index `side_len`. Both helpers
//!    are pinned against the terrain lattice by round-trip tests, because
//!    `river_carve` keeps the equivalent helpers private.
//! 2. **Merge.** Every delta that snaps to the same lattice sample is summed
//!    into one net millimetre delta *before* any geometry is touched, so the
//!    outcome does not depend on input order. A net of zero, or a magnitude
//!    below [`CarveBridgeConfig::resolution_mm`], writes nothing and is
//!    counted.
//! 3. **Bounds.** A position outside the face is either refused
//!    ([`CarveBridgePolicy::Reject`]) or skipped and counted
//!    ([`CarveBridgePolicy::Skip`]). A lattice sample whose owner tiles are not
//!    all resident is treated the same way, and is never written for only the
//!    resident owner: that would leave the two owners disagreeing about one
//!    sample, which the terrain store reports as `BorderSampleMismatch`.
//!
//! # Landing the batch
//!
//! [`prepare_carve_bridge`] produces a [`CarveBridgePlan`] through
//! [`HeightfieldEditStore::prepare_sample_writes`], so it never mutates the
//! store: a refused batch (budget, bounds, missing tile, edit limits) leaves the
//! heightfield, the revision and the report lists bit-for-bit unchanged.
//! [`apply_carve_bridge`] commits the plan and publishes the five invalidation
//! lists (`tiles`, `bricks`, `seams`, `collision_tiles`, `nav_tiles`) that the
//! terrain edit path already produces; [`revert_carve_bridge`] restores the exact
//! pre-image. Nothing in this module rebuilds anything: the lists are the
//! contract for whoever does.
//!
//! # Determinism
//!
//! Every merge runs over ordered maps, the emitted batch is sorted by
//! `(tile, z, x)` as the store requires, and the report fingerprint folds only
//! integers. Two runs of the same input on the same pre-image therefore produce
//! the same report, the same bytes on disk and the same lists.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::fmt;

use prism_world_sim::{CellCoord, SedimentTransport, SimulationDelta};
use prism_world_terrain::{
    CarveError, CarveSample, CubeFace, HeightEditBrickRef, HeightEditCommit, HeightEditError,
    HeightEditInvalidation, HeightEditLattice, HeightEditLimits, HeightEditPlan, HeightEditRevert,
    HeightEditSampleWrite, HeightEditSeamRef, HeightfieldEditStore, TileError, TileKey,
};

/// Version of the runtime carve bridge contract.
pub const CARVE_BRIDGE_VERSION: u32 = 1;

/// Work units charged for one submitted surface sample.
pub const CARVE_BRIDGE_SAMPLE_WORK: usize = 1;
/// Work units charged for one merged lattice cell (index resolution, owners and
/// the base-height reads of every owner).
pub const CARVE_BRIDGE_CELL_WORK: usize = 4;
/// Work units charged for one emitted sample write.
pub const CARVE_BRIDGE_WRITE_WORK: usize = 2;

/// Bytes charged for one submitted surface sample.
pub const CARVE_BRIDGE_SAMPLE_BYTES: usize = 40;
/// Bytes charged for one merged lattice cell.
pub const CARVE_BRIDGE_CELL_BYTES: usize = 48;
/// Bytes charged for one emitted sample write.
pub const CARVE_BRIDGE_WRITE_BYTES: usize = 32;
/// Bytes charged once per batch for the report and the invalidation lists.
pub const CARVE_BRIDGE_FIXED_BYTES: usize = 512;

/// FNV-1a offset basis, matching the terrain store's fingerprint.
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a prime, matching the terrain store's fingerprint.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Which way one simulated surface change moves the terrain.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum SurfaceDeltaKind {
    /// Material left the surface and the ground drops.
    Erosion,
    /// Material settled on the surface and the ground rises.
    Deposition,
}

/// One simulated per-cell height change in millimetres.
///
/// The simulation itself works in voxel mass units ([`crate::carve_bridge`]'s
/// `carves_from_tick` performs that scale), so this type is the explicit
/// millimetre hand-off between the two representations: [`cell`] says where,
/// the signed [`delta_mm`] says how far the surface moves, and the kind names
/// the direction so a sign error is caught at construction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SurfaceDelta {
    kind: SurfaceDeltaKind,
    cell: CellCoord,
    delta_mm: i32,
}

impl SurfaceDelta {
    /// Creates a delta whose sign must agree with its kind.
    ///
    /// Erosion carries a negative delta, deposition a positive one and a zero
    /// delta is refused: the batch would otherwise claim a change it cannot
    /// name.
    pub const fn new(
        kind: SurfaceDeltaKind,
        cell: CellCoord,
        delta_mm: i32,
    ) -> Result<Self, CarveBridgeError> {
        match kind {
            SurfaceDeltaKind::Erosion if delta_mm >= 0 => {
                return Err(CarveBridgeError::DeltaSign { kind, delta_mm });
            }
            SurfaceDeltaKind::Deposition if delta_mm <= 0 => {
                return Err(CarveBridgeError::DeltaSign { kind, delta_mm });
            }
            _ => {}
        }
        Ok(Self {
            kind,
            cell,
            delta_mm,
        })
    }

    /// Creates an erosion delta, which must be negative.
    pub const fn erosion(cell: CellCoord, delta_mm: i32) -> Result<Self, CarveBridgeError> {
        Self::new(SurfaceDeltaKind::Erosion, cell, delta_mm)
    }

    /// Creates a deposition delta, which must be positive.
    pub const fn deposition(cell: CellCoord, delta_mm: i32) -> Result<Self, CarveBridgeError> {
        Self::new(SurfaceDeltaKind::Deposition, cell, delta_mm)
    }

    /// The direction of the change.
    pub const fn kind(self) -> SurfaceDeltaKind {
        self.kind
    }

    /// The simulated cell the change belongs to.
    pub const fn cell(self) -> CellCoord {
        self.cell
    }

    /// The signed height change in millimetres.
    pub const fn delta_mm(self) -> i32 {
        self.delta_mm
    }
}

/// Maps simulation cells to face-local millimetres.
///
/// The simulation grid and the terrain lattice are independent: the grid has no
/// spacing, origin or face, and the lattice has no notion of a simulation cell.
/// This type is the explicit, checked hand-off, so a mismatch is a configuration
/// error the caller states rather than a silent stretch:
///
/// * [`cell_extent_mm`](Self::cell_extent_mm) is how wide one simulation cell is
///   along each face-local axis;
/// * [`cell_origin_mm`](Self::cell_origin_mm) is the face-local millimetre
///   position of the *centre* of cell `(0, 0)` — the centre, because a delta
///   describes a whole cell and its mass sits at the cell's middle;
/// * [`millimetres_per_mass`](Self::millimetres_per_mass) is the scale from the
///   simulation's voxel mass unit to millimetres of surface movement.
///
/// Only the horizontal axes take part: the simulation's vertical axis
/// ([`CellCoord::y`]) is a layer inside a column, while a heightfield has one
/// surface per column, so every layer of a column sums into the same sample.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CarveCellLayout {
    cell_extent_mm: [i64; 2],
    cell_origin_mm: [i64; 2],
    millimetres_per_mass: u32,
}

impl CarveCellLayout {
    /// Creates a layout from a positive cell extent and mass scale.
    pub const fn new(
        cell_extent_mm: [i64; 2],
        cell_origin_mm: [i64; 2],
        millimetres_per_mass: u32,
    ) -> Result<Self, CarveBridgeError> {
        if cell_extent_mm[0] <= 0 || cell_extent_mm[1] <= 0 || millimetres_per_mass == 0 {
            return Err(CarveBridgeError::LayoutInvalid);
        }
        Ok(Self {
            cell_extent_mm,
            cell_origin_mm,
            millimetres_per_mass,
        })
    }

    /// A one-millimetre-per-mass layout over one-metre cells centred on the
    /// face origin, which is the fixture the tests use.
    pub const fn one_to_one() -> Self {
        Self {
            cell_extent_mm: [1000, 1000],
            cell_origin_mm: [0, 0],
            millimetres_per_mass: 1,
        }
    }

    /// The face-local size of one simulation cell.
    pub const fn cell_extent_mm(self) -> [i64; 2] {
        self.cell_extent_mm
    }

    /// The face-local millimetre position of the centre of cell `(0, 0)`.
    pub const fn cell_origin_mm(self) -> [i64; 2] {
        self.cell_origin_mm
    }

    /// The millimetres one voxel mass unit moves the surface.
    pub const fn millimetres_per_mass(self) -> u32 {
        self.millimetres_per_mass
    }

    /// The face-local millimetre position of a simulation cell's centre.
    pub fn position_mm(self, cell: CellCoord) -> Result<[i64; 2], CarveBridgeError> {
        let x = i64::from(cell.x)
            .checked_mul(self.cell_extent_mm[0])
            .and_then(|offset| self.cell_origin_mm[0].checked_add(offset))
            .ok_or(CarveBridgeError::CoordinateOverflow)?;
        let z = i64::from(cell.z)
            .checked_mul(self.cell_extent_mm[1])
            .and_then(|offset| self.cell_origin_mm[1].checked_add(offset))
            .ok_or(CarveBridgeError::CoordinateOverflow)?;
        Ok([x, z])
    }

    /// Converts a mass total to millimetres, saturating at `i32::MAX`.
    ///
    /// The simulation sums `u64` masses per cell while one surface delta is an
    /// `i32`; a mass that exceeds the representable move is clamped and counted
    /// by the caller instead of wrapping the sign.
    fn millimetres(self, mass: u64) -> (i64, bool) {
        let scaled = mass.saturating_mul(u64::from(self.millimetres_per_mass));
        let saturated = scaled > i32::MAX as u64;
        (scaled.min(i32::MAX as u64) as i64, saturated)
    }
}

/// The result of turning one simulation tick into surface samples.
///
/// `sources` counts the simulation records read, `columns` the distinct `(x, z)`
/// pairs they merged into and `cells` the columns with a non-zero net move,
/// `zero_cells` the columns whose erosion and deposition cancelled (or whose
/// scaled move rounded to zero) and `saturated_deltas` the columns clamped to
/// the largest representable move. Every record is therefore accounted for,
/// which is what lets a caller reconcile a tick instead of wondering where the
/// material went.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CarveSampleBatch {
    samples: Vec<CarveSample>,
    sources: usize,
    columns: usize,
    cells: usize,
    zero_cells: usize,
    saturated_deltas: usize,
}

impl CarveSampleBatch {
    /// The surface samples, in ascending `(x, z)` cell order.
    pub fn samples(&self) -> &[CarveSample] {
        &self.samples
    }

    /// Consumes the batch and returns its samples.
    pub fn into_samples(self) -> Vec<CarveSample> {
        self.samples
    }

    /// Simulation records read (voxel deltas plus sediment deposits).
    pub const fn sources(&self) -> usize {
        self.sources
    }

    /// Columns the source records merged into, one per `(x, z)` pair.
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// Columns that produced a non-zero net move.
    pub const fn cells(&self) -> usize {
        self.cells
    }

    /// Columns whose net move was zero and produced no sample.
    pub const fn zero_cells(&self) -> usize {
        self.zero_cells
    }

    /// Columns whose scaled move was clamped to `i32::MAX`.
    pub const fn saturated_deltas(&self) -> usize {
        self.saturated_deltas
    }

    /// Whether the batch carries no sample.
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Whether every source record is accounted for.
    ///
    /// Several records share a column (every layer of a column, and erosion plus
    /// deposition), so records are bounded below by columns rather than equal to
    /// them: `sources >= columns`, `columns == cells + zero cells`, and one sample
    /// per non-zero column.
    pub const fn is_conserved(&self) -> bool {
        self.sources >= self.columns
            && self.columns == self.cells + self.zero_cells
            && self.cells == self.samples.len()
    }
}

/// Turns one simulation tick's erosion and deposition into surface samples.
///
/// Erosion comes from [`SimulationDelta::voxel_deltas`]: each record's
/// `removed_mass` is the mass that left its column. Deposition comes from
/// [`SedimentTransport::deposits`], which is the phase's per-cell settled mass.
/// Both are merged per column `(x, z)`, so several layers or several deposit
/// records of one column become one net move instead of several competing
/// samples.
///
/// A column whose net move is zero produces no sample and is counted; a mass
/// that would overflow the `i32` millimetre delta saturates and is counted.
pub fn carves_from_tick(
    delta: &SimulationDelta,
    coupling: Option<&SedimentTransport>,
    layout: CarveCellLayout,
    limits: CarveBridgeLimits,
) -> Result<CarveSampleBatch, CarveBridgeError> {
    let deposits = coupling.map_or(0, |transport| transport.deposits.len());
    let sources = delta.voxel_deltas.len().saturating_add(deposits);
    if sources > limits.max_samples {
        return Err(CarveBridgeError::SampleLimit {
            samples: sources,
            limit: limits.max_samples,
        });
    }
    let mut budget = BridgeBudget::new(limits);
    let mut masses: BTreeMap<(i32, i32), (u64, u64)> = BTreeMap::new();
    for voxel in &delta.voxel_deltas {
        budget.charge(CARVE_BRIDGE_SAMPLE_WORK, CARVE_BRIDGE_SAMPLE_BYTES)?;
        let key = (voxel.coord.x, voxel.coord.z);
        let entry = masses.entry(key).or_insert((0, 0));
        entry.0 = entry.0.saturating_add(u64::from(voxel.removed_mass));
    }
    if let Some(transport) = coupling {
        for deposit in &transport.deposits {
            budget.charge(CARVE_BRIDGE_SAMPLE_WORK, CARVE_BRIDGE_SAMPLE_BYTES)?;
            let key = (deposit.coord.x, deposit.coord.z);
            let entry = masses.entry(key).or_insert((0, 0));
            entry.1 = entry.1.saturating_add(u64::from(deposit.mass));
        }
    }

    let mut batch = CarveSampleBatch {
        sources,
        columns: masses.len(),
        ..CarveSampleBatch::default()
    };
    for (&(x, z), &(eroded, deposited)) in &masses {
        budget.charge(CARVE_BRIDGE_CELL_WORK, CARVE_BRIDGE_CELL_BYTES)?;
        let (eroded_mm, eroded_saturated) = layout.millimetres(eroded);
        let (deposited_mm, deposited_saturated) = layout.millimetres(deposited);
        if eroded_saturated || deposited_saturated {
            batch.saturated_deltas += 1;
        }
        let net = deposited_mm - eroded_mm;
        if net == 0 {
            batch.zero_cells += 1;
            continue;
        }
        budget.charge(CARVE_BRIDGE_WRITE_WORK, CARVE_BRIDGE_SAMPLE_BYTES)?;
        let position_mm = layout.position_mm(CellCoord::new(x, 0, z))?;
        let magnitude = i32::try_from(net.unsigned_abs()).unwrap_or(i32::MAX);
        let sample = if net < 0 {
            CarveSample::erosion(position_mm, -magnitude)
        } else {
            CarveSample::deposition(position_mm, magnitude)
        };
        batch.samples.push(sample?);
        batch.cells += 1;
    }
    Ok(batch)
}

/// How a position or a lattice sample outside the resident, editable region is
/// handled.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum CarveBridgePolicy {
    /// Fail the whole batch: a partial write would silently drop simulated work.
    Reject,
    /// Skip the sample, count it and carry on with the rest of the batch.
    Skip,
}

impl CarveBridgePolicy {
    /// A stable tag for fingerprinting.
    const fn tag(self) -> u64 {
        match self {
            Self::Reject => 1,
            Self::Skip => 2,
        }
    }
}

/// The batch's admission rules.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CarveBridgeConfig {
    policy: CarveBridgePolicy,
    resolution_mm: u32,
}

impl CarveBridgeConfig {
    /// Creates a configuration.
    ///
    /// `resolution_mm` is the smallest net move worth writing: a merged cell
    /// below it is skipped and counted, which is how a simulation grid finer
    /// than the lattice avoids a write per sub-millimetre wobble. `0` keeps
    /// every non-zero move.
    pub const fn new(policy: CarveBridgePolicy, resolution_mm: u32) -> Self {
        Self {
            policy,
            resolution_mm,
        }
    }

    /// Refuse anything that cannot be written, and keep every non-zero move.
    pub const fn rejecting() -> Self {
        Self::new(CarveBridgePolicy::Reject, 0)
    }

    /// Skip and count anything that cannot be written, and keep every non-zero
    /// move.
    pub const fn skipping() -> Self {
        Self::new(CarveBridgePolicy::Skip, 0)
    }

    /// How out-of-region samples are handled.
    pub const fn policy(self) -> CarveBridgePolicy {
        self.policy
    }

    /// The smallest net move that is written, in millimetres.
    pub const fn resolution_mm(self) -> u32 {
        self.resolution_mm
    }

    /// Returns the configuration with another policy.
    pub const fn with_policy(self, policy: CarveBridgePolicy) -> Self {
        Self { policy, ..self }
    }

    /// Returns the configuration with another resolution.
    pub const fn with_resolution_mm(self, resolution_mm: u32) -> Self {
        Self {
            resolution_mm,
            ..self
        }
    }
}

impl Default for CarveBridgeConfig {
    fn default() -> Self {
        Self::rejecting()
    }
}

/// The four fail-closed budgets of one bridge batch.
///
/// `max_samples` bounds the submitted samples, `max_writes` the sample writes
/// the batch may emit (a border sample writes both owners, so this is not
/// `max_samples`), `max_work_units` and `max_bytes` bound the translation
/// itself. Every dimension is checked before the store is touched, and a budget
/// with a zero field is refused at construction rather than read as "allow
/// nothing".
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CarveBridgeLimits {
    max_samples: usize,
    max_writes: usize,
    max_work_units: usize,
    max_bytes: usize,
}

impl CarveBridgeLimits {
    /// Creates a budget, refusing a zero field.
    pub const fn new(
        max_samples: usize,
        max_writes: usize,
        max_work_units: usize,
        max_bytes: usize,
    ) -> Result<Self, CarveBridgeError> {
        if max_samples == 0 || max_writes == 0 || max_work_units == 0 || max_bytes == 0 {
            return Err(CarveBridgeError::BudgetInvalid);
        }
        Ok(Self {
            max_samples,
            max_writes,
            max_work_units,
            max_bytes,
        })
    }

    /// A budget that admits the fixture batches, so a test can lower exactly one
    /// dimension.
    pub const fn roomy() -> Self {
        Self {
            max_samples: 1 << 16,
            max_writes: 1 << 16,
            max_work_units: 1 << 24,
            max_bytes: 1 << 30,
        }
    }

    /// The admitted number of submitted samples.
    pub const fn max_samples(self) -> usize {
        self.max_samples
    }

    /// The admitted number of emitted sample writes.
    pub const fn max_writes(self) -> usize {
        self.max_writes
    }

    /// The admitted work units.
    pub const fn max_work_units(self) -> usize {
        self.max_work_units
    }

    /// The admitted bytes.
    pub const fn max_bytes(self) -> usize {
        self.max_bytes
    }
}

impl Default for CarveBridgeLimits {
    fn default() -> Self {
        Self::roomy()
    }
}

/// The running charge of one batch.
struct BridgeBudget {
    work_units: usize,
    bytes: usize,
    limits: CarveBridgeLimits,
}

impl BridgeBudget {
    fn new(limits: CarveBridgeLimits) -> Self {
        Self {
            work_units: 0,
            bytes: CARVE_BRIDGE_FIXED_BYTES,
            limits,
        }
    }

    fn charge(&mut self, work: usize, bytes: usize) -> Result<(), CarveBridgeError> {
        self.work_units = self
            .work_units
            .checked_add(work)
            .ok_or(CarveBridgeError::SizeOverflow)?;
        self.bytes = self
            .bytes
            .checked_add(bytes)
            .ok_or(CarveBridgeError::SizeOverflow)?;
        if self.work_units > self.limits.max_work_units {
            return Err(CarveBridgeError::WorkLimit {
                work_units: self.work_units,
                limit: self.limits.max_work_units,
            });
        }
        if self.bytes > self.limits.max_bytes {
            return Err(CarveBridgeError::ByteLimit {
                bytes: self.bytes,
                limit: self.limits.max_bytes,
            });
        }
        Ok(())
    }
}

/// The lattice parameters the translation needs, read once from the store.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct LatticeGeometry {
    face: CubeFace,
    level: u8,
    side: u32,
    face_side: u32,
    spacing_mm: u32,
    origin_mm: [i64; 2],
    height_range_mm: [i64; 2],
}

impl LatticeGeometry {
    fn of(lattice: HeightEditLattice) -> Result<Self, CarveBridgeError> {
        let side = lattice.side_len().map_err(CarveBridgeError::Edit)?;
        let face_side = side
            .checked_mul(side)
            .ok_or(CarveBridgeError::SizeOverflow)?;
        Ok(Self {
            face: lattice.face(),
            level: lattice.level(),
            side,
            face_side,
            spacing_mm: lattice.spacing_mm(),
            origin_mm: lattice.origin_mm(),
            height_range_mm: lattice.height_range_mm(),
        })
    }

    /// The nearest lattice sample to a millimetre position.
    ///
    /// This is `river_carve`'s rule, reproduced because that module keeps it
    /// private: `(offset * 2 + spacing).div_euclid(2 * spacing)` rounds half up,
    /// so a position exactly between two samples takes the larger one and a
    /// negative position mirrors correctly through `div_euclid`.
    fn nearest_index(&self, position_mm: [i64; 2]) -> Result<[i64; 2], CarveBridgeError> {
        let spacing = i64::from(self.spacing_mm);
        let span = spacing
            .checked_mul(2)
            .ok_or(CarveBridgeError::SizeOverflow)?;
        let mut index = [0i64; 2];
        for axis in 0..2 {
            let offset = position_mm[axis]
                .checked_sub(self.origin_mm[axis])
                .ok_or(CarveBridgeError::CoordinateOverflow)?;
            let numerator = offset
                .checked_mul(2)
                .and_then(|doubled| doubled.checked_add(spacing))
                .ok_or(CarveBridgeError::CoordinateOverflow)?;
            index[axis] = numerator.div_euclid(span);
        }
        Ok(index)
    }

    fn contains(&self, index: [i64; 2]) -> bool {
        let limit = i64::from(self.face_side);
        (0..=limit).contains(&index[0]) && (0..=limit).contains(&index[1])
    }
}

/// The tiles that own one lattice sample, at most four.
///
/// A sample on an interior tile border is owned by two tiles per axis, so the
/// cartesian product is at most four entries. The terrain store requires every
/// owner to carry the same height, which is why a partially resident owner set
/// is never written.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SampleOwners {
    slots: [Option<(TileKey, [u32; 2])>; Self::MAX],
    len: usize,
}

impl SampleOwners {
    /// The maximum number of owners one sample can have.
    pub const MAX: usize = 4;

    const fn empty() -> Self {
        Self {
            slots: [None; Self::MAX],
            len: 0,
        }
    }

    fn push(&mut self, tile: TileKey, index: [u32; 2]) {
        if self.len < Self::MAX {
            self.slots[self.len] = Some((tile, index));
            self.len += 1;
        }
    }

    /// The number of owners.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the sample has no owner, which only happens for an out-of-lattice
    /// index that the constructors refuse.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The `slot`-th owning tile, if it exists.
    pub const fn tile(&self, slot: usize) -> Option<TileKey> {
        match self.slots[slot] {
            Some((tile, _)) => Some(tile),
            None => None,
        }
    }

    /// The `slot`-th owning tile's local index, if it exists.
    pub const fn index(&self, slot: usize) -> Option<[u32; 2]> {
        match self.slots[slot] {
            Some((_, index)) => Some(index),
            None => None,
        }
    }
}

/// Snaps a face-local millimetre position to its lattice sample index.
///
/// This is the position half of the cell → sample rule; it is public so a caller
/// can ask which sample a delta lands on without building a batch.
pub fn lattice_sample_index(
    lattice: HeightEditLattice,
    position_mm: [i64; 2],
) -> Result<[i64; 2], CarveBridgeError> {
    LatticeGeometry::of(lattice)?.nearest_index(position_mm)
}

/// Names the tiles that own one lattice sample.
///
/// The rule is `river_carve`'s, reproduced here because that module keeps its
/// owner resolution private: a sample on the face border is owned by the tile
/// inside it at local index `side_len`, and a sample on an interior tile border
/// is owned by both tiles, at local index `side_len` on the lower tile and `0`
/// on the higher one. The tests pin this against
/// [`HeightEditLattice::sample_position_mm`] and against `prepare_carve`.
pub fn lattice_sample_owners(
    lattice: HeightEditLattice,
    index: [i64; 2],
) -> Result<SampleOwners, CarveBridgeError> {
    let geometry = LatticeGeometry::of(lattice)?;
    if !geometry.contains(index) {
        return Err(CarveBridgeError::OutOfLattice {
            index,
            face_side: geometry.face_side,
        });
    }
    let x = u32::try_from(index[0]).map_err(|_| CarveBridgeError::CoordinateOverflow)?;
    let z = u32::try_from(index[1]).map_err(|_| CarveBridgeError::CoordinateOverflow)?;
    let (x_owners, x_len) = axis_owners(x, geometry.side);
    let (z_owners, z_len) = axis_owners(z, geometry.side);
    let mut owners = SampleOwners::empty();
    for &(tile_x, local_x) in &x_owners[..x_len] {
        for &(tile_y, local_z) in &z_owners[..z_len] {
            let tile = TileKey::new(geometry.face, geometry.level, tile_x, tile_y)
                .map_err(CarveBridgeError::Tile)?;
            owners.push(tile, [local_x, local_z]);
        }
    }
    Ok(owners)
}

/// One lattice index's owners along one axis.
///
/// Mirrors `river_carve`'s `axis_owners`, including the two border cases: an
/// index equal to the face edge belongs to the last tile at local `side`, and an
/// index on a tile's low border belongs to both that tile at local `0` and its
/// predecessor at local `side`.
const fn axis_owners(index: u32, side: u32) -> ([(u32, u32); 2], usize) {
    let face_side = side * side;
    if index == face_side {
        return ([(side - 1, side), (0, 0)], 1);
    }
    let tile = index / side;
    let local = index % side;
    if local == 0 && tile > 0 {
        ([(tile, 0), (tile - 1, side)], 2)
    } else {
        ([(tile, local), (0, 0)], 1)
    }
}

/// Everything one bridge batch reports.
///
/// The counters are the accounting a simulation owner needs to reconcile a
/// tick: submitted samples, merged cells, emitted writes, and every cell that
/// was skipped for a stated reason. The tile/brick/seam figures are read off the
/// invalidation lists, so they can never disagree with them.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CarveBridgeStats {
    samples: usize,
    merged_records: usize,
    merged_cells: usize,
    written_cells: usize,
    written_samples: usize,
    unchanged_cells: usize,
    net_zero_cells: usize,
    skipped_below_resolution: usize,
    skipped_out_of_lattice: usize,
    skipped_missing_tile: usize,
    clamped_cells: usize,
    clamped_mm_total: i64,
    tiles: usize,
    bricks: usize,
    seams: usize,
    collision_tiles: usize,
    nav_tiles: usize,
    work_units: usize,
    peak_bytes: usize,
}

impl CarveBridgeStats {
    /// Submitted surface samples.
    pub const fn samples(&self) -> usize {
        self.samples
    }

    /// Samples that were admitted and merged into a lattice cell.
    pub const fn merged_records(&self) -> usize {
        self.merged_records
    }

    /// Lattice cells the samples merged into.
    pub const fn merged_cells(&self) -> usize {
        self.merged_cells
    }

    /// Cells whose net move produced at least one write.
    pub const fn written_cells(&self) -> usize {
        self.written_cells
    }

    /// Sample writes emitted, i.e. written cells times their owners.
    pub const fn written_samples(&self) -> usize {
        self.written_samples
    }

    /// Cells whose net move was cancelled by the height range clamp.
    pub const fn unchanged_cells(&self) -> usize {
        self.unchanged_cells
    }

    /// Cells whose net move was exactly zero.
    pub const fn net_zero_cells(&self) -> usize {
        self.net_zero_cells
    }

    /// Cells skipped because the net move was below the configured resolution.
    pub const fn skipped_below_resolution(&self) -> usize {
        self.skipped_below_resolution
    }

    /// Samples skipped because they mapped outside the face.
    pub const fn skipped_out_of_lattice(&self) -> usize {
        self.skipped_out_of_lattice
    }

    /// Cells skipped because an owning tile was not resident.
    pub const fn skipped_missing_tile(&self) -> usize {
        self.skipped_missing_tile
    }

    /// Cells whose move the height range clamped.
    pub const fn clamped_cells(&self) -> usize {
        self.clamped_cells
    }

    /// Millimetres the height range clamp removed, signed.
    pub const fn clamped_mm_total(&self) -> i64 {
        self.clamped_mm_total
    }

    /// Tiles whose payload changed.
    pub const fn tiles(&self) -> usize {
        self.tiles
    }

    /// Mesh bricks to re-extract.
    pub const fn bricks(&self) -> usize {
        self.bricks
    }

    /// Tile edges whose seam must be re-welded.
    pub const fn seams(&self) -> usize {
        self.seams
    }

    /// Tiles whose collision representation is stale.
    pub const fn collision_tiles(&self) -> usize {
        self.collision_tiles
    }

    /// Tiles whose navigation lattice is stale.
    pub const fn nav_tiles(&self) -> usize {
        self.nav_tiles
    }

    /// Work units the translation spent.
    pub const fn work_units(&self) -> usize {
        self.work_units
    }

    /// Bytes the translation charged.
    pub const fn peak_bytes(&self) -> usize {
        self.peak_bytes
    }

    /// Samples and cells that were dropped for a stated reason, excluding
    /// net-zero cells.
    pub const fn skipped(&self) -> usize {
        self.skipped_out_of_lattice + self.skipped_missing_tile + self.skipped_below_resolution
    }

    /// Whether every submitted sample is accounted for.
    ///
    /// `samples == merged records + skipped out of lattice`, every record lands in
    /// a cell (`merged records >= merged cells`, equal unless records merged) and
    /// `merged cells == written + unchanged + net zero + below resolution +
    /// missing tile`, so a counter that forgets a path fails this invariant.
    pub const fn is_conserved(&self) -> bool {
        self.samples == self.merged_records + self.skipped_out_of_lattice
            && self.merged_records >= self.merged_cells
            && self.merged_cells
                == self.written_cells
                    + self.unchanged_cells
                    + self.net_zero_cells
                    + self.skipped_below_resolution
                    + self.skipped_missing_tile
            && self.written_samples >= self.written_cells
    }

    /// Whether the batch changed nothing.
    pub const fn is_empty(&self) -> bool {
        self.written_samples == 0
    }
}

/// The five invalidation lists one committed edit publishes.
///
/// This is the terrain edit path's own list set (`tiles`, `bricks`, `seams`,
/// `collision_tiles`, `nav_tiles`), copied so the report is self-contained and a
/// caller does not need to keep the plan alive. Empty lists mean "genuinely
/// unchanged", never "assume it is fine".
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CarveBridgeInvalidation {
    tiles: Vec<TileKey>,
    bricks: Vec<HeightEditBrickRef>,
    seams: Vec<HeightEditSeamRef>,
    collision_tiles: Vec<TileKey>,
    nav_tiles: Vec<TileKey>,
}

impl CarveBridgeInvalidation {
    /// Tiles whose quantized payload changed, sorted.
    pub fn tiles(&self) -> &[TileKey] {
        &self.tiles
    }

    /// Mesh bricks to re-extract, sorted.
    pub fn bricks(&self) -> &[HeightEditBrickRef] {
        &self.bricks
    }

    /// Tile edges whose seam must be re-welded or re-read, sorted.
    pub fn seams(&self) -> &[HeightEditSeamRef] {
        &self.seams
    }

    /// Tiles whose collision representation is stale, sorted.
    pub fn collision_tiles(&self) -> &[TileKey] {
        &self.collision_tiles
    }

    /// Tiles whose navigation lattice is stale, sorted.
    pub fn nav_tiles(&self) -> &[TileKey] {
        &self.nav_tiles
    }

    /// Whether nothing downstream is stale.
    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
            && self.bricks.is_empty()
            && self.seams.is_empty()
            && self.collision_tiles.is_empty()
            && self.nav_tiles.is_empty()
    }

    /// Whether any invalidated seam crosses a cube-face border.
    pub fn crosses_faces(&self) -> bool {
        self.seams.iter().any(|seam| seam.cross_face())
    }

    /// Whether any invalidated seam names a neighbour that is not resident.
    pub fn has_unloaded_neighbor(&self) -> bool {
        self.seams.iter().any(|seam| !seam.neighbor_in_store())
    }
}

impl From<&HeightEditInvalidation> for CarveBridgeInvalidation {
    fn from(invalidation: &HeightEditInvalidation) -> Self {
        Self {
            tiles: invalidation.tiles().to_vec(),
            bricks: invalidation.bricks().to_vec(),
            seams: invalidation.seams().to_vec(),
            collision_tiles: invalidation.collision_tiles().to_vec(),
            nav_tiles: invalidation.nav_tiles().to_vec(),
        }
    }
}

/// A prepared bridge batch that has not touched the store yet.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CarveBridgePlan {
    edit: Option<HeightEditPlan>,
    stats: CarveBridgeStats,
    invalidation: CarveBridgeInvalidation,
    fingerprint: u64,
    config: CarveBridgeConfig,
}

impl CarveBridgePlan {
    /// The terrain edit plan, or `None` when the batch changes nothing.
    pub const fn edit(&self) -> Option<&HeightEditPlan> {
        self.edit.as_ref()
    }

    /// The batch's accounting.
    pub const fn stats(&self) -> &CarveBridgeStats {
        &self.stats
    }

    /// The five invalidation lists the commit publishes.
    pub const fn invalidation(&self) -> &CarveBridgeInvalidation {
        &self.invalidation
    }

    /// A stable fingerprint of the emitted write set and the configuration.
    pub const fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// The configuration the batch was prepared with.
    pub const fn config(&self) -> CarveBridgeConfig {
        self.config
    }

    /// Whether the batch would change nothing.
    pub const fn is_empty(&self) -> bool {
        self.edit.is_none()
    }

    /// Consumes the plan and returns the terrain edit plan.
    pub fn into_edit(self) -> Option<HeightEditPlan> {
        self.edit
    }
}

/// A committed bridge batch, and the undo record for it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CarveBridgeCommit {
    edit: Option<HeightEditCommit>,
    stats: CarveBridgeStats,
    invalidation: CarveBridgeInvalidation,
}

impl CarveBridgeCommit {
    /// The terrain commit, or `None` for a batch that changed nothing.
    pub const fn edit(&self) -> Option<&HeightEditCommit> {
        self.edit.as_ref()
    }

    /// The batch's accounting.
    pub const fn stats(&self) -> &CarveBridgeStats {
        &self.stats
    }

    /// The five invalidation lists, as committed.
    pub const fn invalidation(&self) -> &CarveBridgeInvalidation {
        &self.invalidation
    }

    /// The store revision after the commit, or `None` for a no-op batch.
    pub fn revision(&self) -> Option<u64> {
        self.edit.as_ref().map(HeightEditCommit::revision)
    }
}

/// The result of reverting a committed bridge batch.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CarveBridgeRevert {
    edit: Option<HeightEditRevert>,
}

impl CarveBridgeRevert {
    /// The terrain revert record, or `None` for a batch that changed nothing.
    pub const fn edit(&self) -> Option<&HeightEditRevert> {
        self.edit.as_ref()
    }

    /// Samples the revert restored.
    pub const fn restored_samples(&self) -> usize {
        match self.edit.as_ref() {
            Some(revert) => revert.restored_samples(),
            None => 0,
        }
    }

    /// The five invalidation lists the revert publishes.
    pub fn invalidation(&self) -> Option<&HeightEditInvalidation> {
        self.edit.as_ref().map(HeightEditRevert::invalidation)
    }
}

/// Turns surface samples into a terrain edit plan without touching the store.
///
/// Steps, in order, each one refusing before the next:
///
/// 1. the sample budget, so the merge map cannot exceed it;
/// 2. per sample, its lattice index — out of the face is refused or skipped per
///    [`CarveBridgeConfig::policy`] — and the merge charge;
/// 3. per merged cell, the resolution, the owners, and the base heights of every
///    owner (a missing owner is refused or skipped, a divergent pair is always
///    refused);
/// 4. the work and byte charges of every emitted write;
/// 5. the write budget;
/// 6. the terrain edit limits, through
///    [`HeightfieldEditStore::prepare_sample_writes`].
///
/// Because the last step only plans, a refusal at any point leaves the store, its
/// revision and the report lists bit-for-bit unchanged.
pub fn prepare_carve_bridge(
    store: &HeightfieldEditStore,
    samples: &[CarveSample],
    config: CarveBridgeConfig,
    limits: CarveBridgeLimits,
    edit_limits: HeightEditLimits,
) -> Result<CarveBridgePlan, CarveBridgeError> {
    let lattice = store.lattice();
    let geometry = LatticeGeometry::of(lattice)?;
    if samples.len() > limits.max_samples {
        return Err(CarveBridgeError::SampleLimit {
            samples: samples.len(),
            limit: limits.max_samples,
        });
    }
    let mut budget = BridgeBudget::new(limits);
    let mut stats = CarveBridgeStats {
        samples: samples.len(),
        ..CarveBridgeStats::default()
    };

    // 1. Snap every sample to a lattice index and merge by index.
    let mut merged: BTreeMap<[i64; 2], i64> = BTreeMap::new();
    for sample in samples {
        budget.charge(CARVE_BRIDGE_SAMPLE_WORK, CARVE_BRIDGE_SAMPLE_BYTES)?;
        let index = geometry.nearest_index(sample.position_mm())?;
        if !geometry.contains(index) {
            match config.policy {
                CarveBridgePolicy::Reject => {
                    return Err(CarveBridgeError::OutOfLattice {
                        index,
                        face_side: geometry.face_side,
                    });
                }
                CarveBridgePolicy::Skip => {
                    stats.skipped_out_of_lattice += 1;
                    continue;
                }
            }
        }
        if !merged.contains_key(&index) {
            budget.charge(CARVE_BRIDGE_CELL_WORK, CARVE_BRIDGE_CELL_BYTES)?;
        }
        stats.merged_records += 1;
        let entry = merged.entry(index).or_insert(0i64);
        *entry = entry.saturating_add(i64::from(sample.delta_mm()));
    }
    stats.merged_cells = merged.len();

    // 2. Resolve each merged cell to its owners and its post-image height.
    let mut writes: BTreeMap<(TileKey, u32, u32), i64> = BTreeMap::new();
    for (&index, &net) in &merged {
        if net == 0 {
            stats.net_zero_cells += 1;
            continue;
        }
        if u64::from(config.resolution_mm) > 0
            && net.unsigned_abs() < u64::from(config.resolution_mm)
        {
            stats.skipped_below_resolution += 1;
            continue;
        }
        let owners = lattice_sample_owners(lattice, index)?;
        let mut base: Option<i64> = None;
        let mut missing: Option<TileKey> = None;
        for slot in 0..owners.len() {
            let tile = match owners.tile(slot) {
                Some(tile) => tile,
                None => continue,
            };
            let local = match owners.index(slot) {
                Some(local) => local,
                None => continue,
            };
            match store.height_mm(tile, local) {
                Some(height) => match base {
                    None => base = Some(height),
                    Some(existing) if existing != height => {
                        return Err(CarveBridgeError::BorderSampleMismatch {
                            tile,
                            index: local,
                            expected: existing,
                            actual: height,
                        });
                    }
                    Some(_) => {}
                },
                None => {
                    missing = Some(tile);
                    break;
                }
            }
        }
        if let Some(tile) = missing {
            match config.policy {
                CarveBridgePolicy::Reject => {
                    return Err(CarveBridgeError::MissingTile { tile });
                }
                CarveBridgePolicy::Skip => {
                    stats.skipped_missing_tile += 1;
                    continue;
                }
            }
        }
        let base = base.ok_or(CarveBridgeError::MissingTile {
            tile: owners.tile(0).ok_or(CarveBridgeError::CoordinateOverflow)?,
        })?;
        let unclamped = base.saturating_add(net);
        let final_mm = unclamped.clamp(geometry.height_range_mm[0], geometry.height_range_mm[1]);
        if final_mm != unclamped {
            stats.clamped_cells += 1;
            stats.clamped_mm_total = stats.clamped_mm_total.saturating_add(final_mm - unclamped);
        }
        if final_mm == base {
            stats.unchanged_cells += 1;
            continue;
        }
        for slot in 0..owners.len() {
            let tile = match owners.tile(slot) {
                Some(tile) => tile,
                None => continue,
            };
            let local = match owners.index(slot) {
                Some(local) => local,
                None => continue,
            };
            budget.charge(CARVE_BRIDGE_WRITE_WORK, CARVE_BRIDGE_WRITE_BYTES)?;
            writes.insert((tile, local[1], local[0]), final_mm);
        }
        stats.written_cells += 1;
    }

    // 3. Admit the batch, then let the terrain edit path plan it.
    stats.written_samples = writes.len();
    if writes.len() > limits.max_writes {
        return Err(CarveBridgeError::WriteLimit {
            writes: writes.len(),
            limit: limits.max_writes,
        });
    }
    let fingerprint = fingerprint(&geometry, config, &writes);
    let batch: Vec<HeightEditSampleWrite> = writes
        .iter()
        .map(|(&(tile, z, x), &height_mm)| HeightEditSampleWrite::new(tile, [x, z], height_mm))
        .collect();
    let edit = if batch.is_empty() {
        None
    } else {
        Some(
            store
                .prepare_sample_writes(&batch, edit_limits)
                .map_err(CarveBridgeError::Edit)?,
        )
    };
    let invalidation = match edit.as_ref() {
        Some(plan) => CarveBridgeInvalidation::from(plan.invalidation()),
        None => CarveBridgeInvalidation::default(),
    };
    stats.tiles = invalidation.tiles().len();
    stats.bricks = invalidation.bricks().len();
    stats.seams = invalidation.seams().len();
    stats.collision_tiles = invalidation.collision_tiles().len();
    stats.nav_tiles = invalidation.nav_tiles().len();
    stats.work_units = budget.work_units;
    stats.peak_bytes = budget.bytes;
    Ok(CarveBridgePlan {
        edit,
        stats,
        invalidation,
        fingerprint,
        config,
    })
}

/// Commits a prepared batch and publishes the invalidated lists.
///
/// A no-op plan commits nothing and returns a commit with no edit; the store
/// revision is then unchanged, which the commit reports as `None`.
pub fn apply_carve_bridge(
    store: &mut HeightfieldEditStore,
    plan: CarveBridgePlan,
) -> Result<CarveBridgeCommit, CarveBridgeError> {
    let CarveBridgePlan {
        edit,
        stats,
        invalidation,
        config: _,
        fingerprint: _,
    } = plan;
    let edit = match edit {
        Some(plan) => Some(store.apply(plan).map_err(CarveBridgeError::Edit)?),
        None => None,
    };
    Ok(CarveBridgeCommit {
        edit,
        stats,
        invalidation,
    })
}

/// Reverts a committed batch to its exact pre-image.
///
/// The commit must still be the store's newest revision; a stale commit is
/// refused by the terrain store and changes nothing.
pub fn revert_carve_bridge(
    store: &mut HeightfieldEditStore,
    commit: &CarveBridgeCommit,
) -> Result<CarveBridgeRevert, CarveBridgeError> {
    let edit = match commit.edit() {
        Some(edit) => Some(store.revert(edit).map_err(CarveBridgeError::Edit)?),
        None => None,
    };
    Ok(CarveBridgeRevert { edit })
}

/// Folds the write set and the configuration into one stable fingerprint.
fn fingerprint(
    geometry: &LatticeGeometry,
    config: CarveBridgeConfig,
    writes: &BTreeMap<(TileKey, u32, u32), i64>,
) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    hash = fold(hash, &u64::from(CARVE_BRIDGE_VERSION).to_le_bytes());
    hash = fold(hash, &config.policy.tag().to_le_bytes());
    hash = fold(hash, &u64::from(config.resolution_mm).to_le_bytes());
    hash = fold(hash, &u64::from(geometry.face.index()).to_le_bytes());
    hash = fold(hash, &u64::from(geometry.level).to_le_bytes());
    hash = fold(hash, &u64::from(geometry.spacing_mm).to_le_bytes());
    hash = fold(hash, &geometry.origin_mm[0].to_le_bytes());
    hash = fold(hash, &geometry.origin_mm[1].to_le_bytes());
    hash = fold(hash, &geometry.height_range_mm[0].to_le_bytes());
    hash = fold(hash, &geometry.height_range_mm[1].to_le_bytes());
    hash = fold(hash, &(writes.len() as u64).to_le_bytes());
    for (&(tile, z, x), &height_mm) in writes {
        hash = fold(hash, &u64::from(tile.face().index()).to_le_bytes());
        hash = fold(hash, &u64::from(tile.level()).to_le_bytes());
        hash = fold(hash, &u64::from(tile.x()).to_le_bytes());
        hash = fold(hash, &u64::from(tile.y()).to_le_bytes());
        hash = fold(hash, &u64::from(z).to_le_bytes());
        hash = fold(hash, &u64::from(x).to_le_bytes());
        hash = fold(hash, &height_mm.to_le_bytes());
    }
    hash
}

/// Folds one byte slice into an FNV-1a hash.
fn fold(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Why a bridge batch could not be prepared, applied or reverted.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CarveBridgeError {
    /// The batch carries more samples than the sample budget admits.
    SampleLimit {
        /// Samples the batch carries.
        samples: usize,
        /// Admitted samples.
        limit: usize,
    },
    /// The batch would emit more sample writes than the write budget admits.
    WriteLimit {
        /// Writes the batch needs.
        writes: usize,
        /// Admitted writes.
        limit: usize,
    },
    /// The batch would spend more work units than the work budget admits.
    WorkLimit {
        /// Work units the batch needs.
        work_units: usize,
        /// Admitted work units.
        limit: usize,
    },
    /// The batch would need more bytes than the byte budget admits.
    ByteLimit {
        /// Bytes the batch needs.
        bytes: usize,
        /// Admitted bytes.
        limit: usize,
    },
    /// A configured budget has a zero field.
    BudgetInvalid,
    /// A cell layout has a non-positive extent or a zero mass scale.
    LayoutInvalid,
    /// A surface delta's sign contradicts its kind.
    DeltaSign {
        /// The kind the caller claimed.
        kind: SurfaceDeltaKind,
        /// The rejected delta.
        delta_mm: i32,
    },
    /// A millimetre arithmetic step overflowed `i64`.
    CoordinateOverflow,
    /// A sizing arithmetic step overflowed `usize`.
    SizeOverflow,
    /// A position maps to a lattice sample outside the face.
    OutOfLattice {
        /// The rejected lattice index.
        index: [i64; 2],
        /// Samples along one face edge.
        face_side: u32,
    },
    /// A lattice sample names a tile that is not resident.
    MissingTile {
        /// The missing tile.
        tile: TileKey,
    },
    /// Two owners of one lattice sample disagree about its height.
    BorderSampleMismatch {
        /// The owner that disagreed.
        tile: TileKey,
        /// The owner's local index.
        index: [u32; 2],
        /// The height the first owner reported.
        expected: i64,
        /// The height this owner reported.
        actual: i64,
    },
    /// A tile key could not be built for an owner.
    Tile(TileError),
    /// `river_carve` refused a converted sample.
    Carve(CarveError),
    /// The terrain edit layer refused the batch.
    Edit(HeightEditError),
}

impl fmt::Display for CarveBridgeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SampleLimit { samples, limit } => write!(
                formatter,
                "carve bridge batch carries {samples} samples, budget allows {limit}"
            ),
            Self::WriteLimit { writes, limit } => write!(
                formatter,
                "carve bridge batch emits {writes} writes, budget allows {limit}"
            ),
            Self::WorkLimit { work_units, limit } => write!(
                formatter,
                "carve bridge batch needs {work_units} work units, budget allows {limit}"
            ),
            Self::ByteLimit { bytes, limit } => write!(
                formatter,
                "carve bridge batch needs {bytes} bytes, budget allows {limit}"
            ),
            Self::BudgetInvalid => formatter.write_str("carve bridge budget has a zero field"),
            Self::LayoutInvalid => {
                formatter.write_str("carve bridge cell layout is not positive")
            }
            Self::DeltaSign { kind, delta_mm } => {
                write!(formatter, "carve bridge {kind:?} delta {delta_mm} has the wrong sign")
            }
            Self::CoordinateOverflow => formatter.write_str("carve bridge millimetre overflow"),
            Self::SizeOverflow => formatter.write_str("carve bridge sizing overflow"),
            Self::OutOfLattice { index, face_side } => write!(
                formatter,
                "carve bridge sample ({}, {}) is outside the face edge {face_side}",
                index[0], index[1]
            ),
            Self::MissingTile { tile } => {
                write!(formatter, "carve bridge owner tile {tile:?} is not resident")
            }
            Self::BorderSampleMismatch {
                tile,
                index,
                expected,
                actual,
            } => write!(
                formatter,
                "carve bridge sample {index:?} of {tile:?} is {actual} mm, first owner said {expected} mm"
            ),
            Self::Tile(error) => write!(formatter, "carve bridge tile: {error:?}"),
            Self::Carve(error) => write!(formatter, "carve bridge sample: {error}"),
            Self::Edit(error) => write!(formatter, "carve bridge edit: {error}"),
        }
    }
}

impl core::error::Error for CarveBridgeError {}

impl From<HeightEditError> for CarveBridgeError {
    fn from(error: HeightEditError) -> Self {
        Self::Edit(error)
    }
}

impl From<TileError> for CarveBridgeError {
    fn from(error: TileError) -> Self {
        Self::Tile(error)
    }
}

impl From<CarveError> for CarveBridgeError {
    fn from(error: CarveError) -> Self {
        Self::Carve(error)
    }
}
