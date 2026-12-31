//! Writing simulated erosion and deposition back into terrain geometry.
//!
//! The simulation side of the engine produces *pure data*: per-cell millimetre
//! deltas plus, optionally, the reach direction of the river network. This module
//! turns that data into a terrain edit and nothing else — it never links the
//! simulation, it never re-simulates, and it owns no brush.
//!
//! # Pipeline
//!
//! 1. **Merge.** Samples with the same millimetre position are summed, so the
//!    result cannot depend on the order the caller produced them in.
//! 2. **Splat.** Each merged sample is a square cell of one lattice spacing,
//!    centred on its position. Its share of the delta is handed to the four
//!    lattice samples around it by exact area apportioning: the two axis weights
//!    are complementary bilinear pairs in Q16, and the four corner shares are the
//!    successive differences of `floor(delta * prefix / 2^32)`. The telescoping
//!    sum is therefore *exactly* `delta`, with no remainder to bound, and every
//!    share keeps the sign of `delta`.
//! 3. **Constrain.** When reaches are supplied, the channel is rasterized as one
//!    disc per station along the reach; the station minimum is folded into a
//!    running upstream minimum and every corridor sample is capped by it. A reach
//!    is directed upstream to downstream, so the resulting bed is monotone
//!    (`h[i] >= h[i + 1]`): no reverse slope, no dead water. Caps from several
//!    reaches combine with `min`, which makes the outcome independent of reach
//!    order. A reach also carries a confluence *order*: every order step below the
//!    headwaters lowers its whole cap by [`CARVE_ORDER_DEPTH_MM`], so a downstream
//!    reach never keeps a bed above its upstream one, while the bonus saturates at
//!    [`CARVE_ORDER_MAX`] and can never invert the prefix minimum itself.
//! 4. **Clamp and write.** The result is clamped to the lattice's elevation range
//!    and expanded onto *every* tile that owns a sample. A sample on a tile
//!    border is owned by both tiles, so both sides move together and the seam
//!    stays closed.
//! 5. **Commit.** The write batch goes through
//!    [`HeightfieldEditStore::prepare_sample_writes`], i.e. the same
//!    preflight/apply/revert transaction the brush path uses. A refusal changes
//!    nothing, and a revert restores the exact integer pre-image.
//!
//! # Cube-face seams
//!
//! A reach that leaves one cube face continues on a neighbouring face as a
//! [`CarveFaceReach`]: every point is tagged with the face it was authored on.
//! Before anything is merged or splatted, such a reach is reprojected onto the
//! lattice of the store's face through the `face_seam` module's 30-bit
//! fixed-point `SeamParam` — the parameter the mesh weld already uses, so the crate keeps
//! exactly one seam mapping instead of a second, drift-prone one.
//!
//! The along-seam coordinate is carried by `map_lattice` together with the
//! pairing's direction bit; the across-seam coordinate collapses onto the shared
//! edge, because a point strictly inside the other face has no exact image here.
//! The projection is therefore the closest point of the seam, and it is an exact
//! involutive map on seam points: `A -> B -> A` returns the input bits, and the
//! sub-reach a cross-face reach carves on one face is bit-identical to the
//! same-face reach written out by hand.
//!
//! One store owns one face, so a cross-face reach writes only this store's side
//! of the seam; the other side is that face's store and comes from the same
//! projection there. Faces that share no edge are refused rather than
//! approximated.
//!
//! # Ledger identities
//!
//! Every number the carve produces is an integer, and two identities hold exactly
//! (they are asserted in `text/unit/river_carve_tests.rs`):
//!
//! ```text
//! requested_mm == splatted_mm + dropped_mm
//! applied_mm   == splatted_mm + monotone_mm + range_mm
//! ```
//!
//! `requested_mm` is what the simulation asked for, `splatted_mm` what the
//! lattice could represent, `dropped_mm` what a [`CarveBounds::Clip`] batch had to
//! leave outside the face (counted, never silently lost), `monotone_mm` the extra
//! cut the channel constraint needed, `range_mm` the elevation clamp, and
//! `applied_mm` the net change of the stored field. Volumes are those millimetre
//! totals multiplied by [`CarvePlan::cell_area_mm2`].
//!
//! # Who rebuilds what
//!
//! A carve never rebuilds anything. [`CarveCommit`] hands back the five
//! invalidation views of the underlying transaction, and the consumer named by
//! each view is:
//!
//! | view | consumer |
//! |---|---|
//! | `tiles()` / `bricks()` | terrain mesher (`bake`, `dc_incremental`) |
//! | `seams()` | face/tile seam stitcher (`face_seam`) |
//! | `collision_tiles()` | collision LOD rebuild (`terrain_collision_lod`) |
//! | `nav_tiles()` | navigation rebuild (`nav`) |
//!
//! Both sides of a touched tile border appear in `tiles()`, so a seam is never
//! half-rebuilt.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::fmt;

use crate::face_seam::{
    face_seam_neighbor, FaceAxis, FaceEdge, FaceSeamError, FACE_SEAM_PARAM_ONE,
};
use crate::heightfield_edit::{
    HeightEditCommit, HeightEditError, HeightEditInvalidation, HeightEditLattice, HeightEditLimits,
    HeightEditPlan, HeightEditRevert, HeightEditSampleWrite, HeightfieldEditStore,
};
use crate::{CubeFace, TileEdge, TileError, TileKey};

/// Revision of the carve, ledger and write-back contract.
///
/// Version `2` adds cross-face reach reprojection and confluence order scaling;
/// both are folded into [`CarvePlan::fingerprint`].
pub const RIVER_CARVE_VERSION: u32 = 2;

/// Cut depth one confluence order step adds below the reach's own bed.
///
/// Millimetres per order, so order `k` cuts `k * CARVE_ORDER_DEPTH_MM` deeper than
/// the headwaters of the same network. The step is a whole number of millimetres,
/// so no level ever introduces a fraction.
pub const CARVE_ORDER_DEPTH_MM: i64 = 250;

/// Highest confluence order that still deepens the cut.
///
/// Orders past this saturate instead of running away: a caller that numbers its
/// network `0..=255` gets at most `CARVE_ORDER_MAX * CARVE_ORDER_DEPTH_MM` of extra
/// depth, which keeps the bonus far below any plausible elevation range.
pub const CARVE_ORDER_MAX: u32 = 8;

/// One in Q16, i.e. the weight of a whole cell.
const WEIGHT_ONE: u32 = 1 << 16;

/// One in Q16 as the fixed denominator of the area apportioning.
const WEIGHT_ONE_I128: i128 = 1 << 16;

/// Number of lattice samples a splat can touch.
const SPLAT_CORNERS: usize = 4;

/// Which way one carve sample moves the surface.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CarveSampleKind {
    /// The surface is lowered; `delta_mm` is at most zero.
    Erosion,
    /// The surface is raised; `delta_mm` is at least zero.
    Deposition,
}

/// One simulated height change, in face-local millimetres.
///
/// `position_mm` is the centre of the simulated cell in the lattice's face-local
/// frame, and `delta_mm` is how far that whole cell moves. The cell is taken to be
/// one lattice spacing wide: a simulation grid coarser than the terrain must emit
/// one sample per lattice cell, or pre-scale its deltas, because a single sample
/// is one cell of area here.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CarveSample {
    kind: CarveSampleKind,
    position_mm: [i64; 2],
    delta_mm: i32,
}

impl CarveSample {
    /// Creates a sample, rejecting a delta whose sign contradicts its kind.
    pub fn new(
        kind: CarveSampleKind,
        position_mm: [i64; 2],
        delta_mm: i32,
    ) -> Result<Self, CarveError> {
        match kind {
            CarveSampleKind::Erosion if delta_mm > 0 => {
                return Err(CarveError::SampleSign { delta_mm });
            }
            CarveSampleKind::Deposition if delta_mm < 0 => {
                return Err(CarveError::SampleSign { delta_mm });
            }
            CarveSampleKind::Erosion | CarveSampleKind::Deposition => {}
        }
        if delta_mm == 0 {
            return Err(CarveError::EmptySample);
        }
        Ok(Self {
            kind,
            position_mm,
            delta_mm,
        })
    }

    /// Creates an erosion sample; `delta_mm` must be negative.
    pub fn erosion(position_mm: [i64; 2], delta_mm: i32) -> Result<Self, CarveError> {
        Self::new(CarveSampleKind::Erosion, position_mm, delta_mm)
    }

    /// Creates a deposition sample; `delta_mm` must be positive.
    pub fn deposition(position_mm: [i64; 2], delta_mm: i32) -> Result<Self, CarveError> {
        Self::new(CarveSampleKind::Deposition, position_mm, delta_mm)
    }

    /// Which way the sample moves the surface.
    pub const fn kind(self) -> CarveSampleKind {
        self.kind
    }

    /// Centre of the simulated cell, face-local millimetres.
    pub const fn position_mm(self) -> [i64; 2] {
        self.position_mm
    }

    /// Signed height change of the whole cell, millimetres.
    pub const fn delta_mm(self) -> i32 {
        self.delta_mm
    }
}

/// A directed river reach: `points()[0]` is upstream, the last point downstream.
///
/// Reaches carry no ordering between themselves — the carve combines their
/// constraints with `min` — but the order of the points inside one reach is
/// semantic: it is the flow direction the monotone constraint follows.
///
/// A reach also carries a *confluence order*. Order `0` is a headwater reach and
/// cuts exactly at its own prefix minimum; every order above that deepens the
/// whole channel by [`CARVE_ORDER_DEPTH_MM`], so a trunk reach can be sunk into
/// the bed its tributaries already cut without a second pass.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CarveReach {
    points: Vec<[i64; 2]>,
    width_mm: u32,
    order: u32,
}

impl CarveReach {
    /// Creates a headwater reach from at least two points and a positive width.
    pub fn new(points: &[[i64; 2]], width_mm: u32) -> Result<Self, CarveError> {
        if points.len() < 2 || width_mm == 0 {
            return Err(CarveError::InvalidReach);
        }
        let mut owned: Vec<[i64; 2]> = reserve(points.len())?;
        owned.extend_from_slice(points);
        let mut total_sq = 0i128;
        for pair in owned.windows(2) {
            let [a, b] = [pair[0], pair[1]];
            let squared = segment_squared_length(a, b)?;
            total_sq = total_sq
                .checked_add(squared)
                .ok_or(CarveError::CoordinateOverflow)?;
        }
        if total_sq == 0 {
            return Err(CarveError::InvalidReach);
        }
        Ok(Self {
            points: owned,
            width_mm,
            order: 0,
        })
    }

    /// Replaces the confluence order of this reach.
    ///
    /// The order is a free-form integer level (stride order, Strahler order, or
    /// the caller's own numbering): only `0..=CARVE_ORDER_MAX` changes the cut, so
    /// an unbounded numbering stays inside the documented depth window.
    pub fn with_order(self, order: u32) -> Self {
        Self { order, ..self }
    }

    /// The reach polyline, upstream first.
    pub fn points(&self) -> &[[i64; 2]] {
        &self.points
    }

    /// Full corridor width, millimetres.
    pub const fn width_mm(&self) -> u32 {
        self.width_mm
    }

    /// Confluence order: `0` at the headwaters, larger further downstream.
    pub const fn order(&self) -> u32 {
        self.order
    }
}

/// One reach point tagged with the cube face whose lattice it was authored on.
///
/// Seam parameters are defined on lattice rails, not on millimetres, so a
/// cross-face reach is expressed in lattice indices: index `[u32; 2]` of `face`,
/// with both components in `0..=segments`, exactly like
/// [`CarveGeometry::nearest_index`] produces.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CarveFacePoint {
    face: CubeFace,
    index: [u32; 2],
}

impl CarveFacePoint {
    /// Creates a face-tagged lattice point.
    pub const fn new(face: CubeFace, index: [u32; 2]) -> Self {
        Self { face, index }
    }

    /// The face the point was authored on.
    pub const fn face(self) -> CubeFace {
        self.face
    }

    /// The lattice index on that face.
    pub const fn index(self) -> [u32; 2] {
        self.index
    }
}

/// A directed reach whose points may sit on different cube faces.
///
/// Consecutive points on different faces describe one reach that crosses a seam;
/// the pair must name faces that share an edge, and each point is reprojected
/// onto the store's face with the seam parameter of
/// [`face_seam_neighbor`] before the carve sees it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CarveFaceReach {
    points: Vec<CarveFacePoint>,
    width_mm: u32,
    order: u32,
}

impl CarveFaceReach {
    /// Creates a face-tagged reach from at least two points and a positive width.
    pub fn new(points: &[CarveFacePoint], width_mm: u32) -> Result<Self, CarveError> {
        if points.len() < 2 || width_mm == 0 {
            return Err(CarveError::InvalidReach);
        }
        let mut owned: Vec<CarveFacePoint> = reserve(points.len())?;
        owned.extend_from_slice(points);
        let mut total_sq = 0i128;
        for pair in owned.windows(2) {
            let squared = segment_squared_length(lattice_of(pair[0]), lattice_of(pair[1]))?;
            total_sq = total_sq
                .checked_add(squared)
                .ok_or(CarveError::CoordinateOverflow)?;
        }
        if total_sq == 0 {
            return Err(CarveError::InvalidReach);
        }
        Ok(Self {
            points: owned,
            width_mm,
            order: 0,
        })
    }

    /// Replaces the confluence order of this reach; see [`CarveReach::with_order`].
    pub fn with_order(self, order: u32) -> Self {
        Self { order, ..self }
    }

    /// The reach polyline, upstream first, in authoring-face indices.
    pub fn points(&self) -> &[CarveFacePoint] {
        &self.points
    }

    /// Full corridor width, millimetres.
    pub const fn width_mm(&self) -> u32 {
        self.width_mm
    }

    /// Confluence order: `0` at the headwaters, larger further downstream.
    pub const fn order(&self) -> u32 {
        self.order
    }
}

/// What a batch does with a sample that would spill outside the lattice.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CarveBounds {
    /// Refuse the whole batch; nothing is splatted.
    Reject,
    /// Keep the in-lattice share and count every dropped millimetre.
    Clip,
}

/// The four admission limits of one carve batch, all fail-closed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CarveLimits {
    /// Maximum input samples.
    pub max_samples: usize,
    /// Maximum distinct lattice samples the batch may touch.
    pub max_grid_points: usize,
    /// Maximum deterministic traversal units.
    pub max_work_units: usize,
    /// Maximum logical peak payload.
    pub max_bytes: usize,
    /// Maximum face-tagged reach points the seam projection may admit.
    ///
    /// Defaults to `0` for a limit built by [`CarveLimits::new`]: cross-face
    /// reprojection is opt-in, so a caller that never authored a
    /// [`CarveFaceReach`] cannot start paying for one by accident.
    pub max_cross_face_points: usize,
}

impl CarveLimits {
    /// Creates an admission limit.
    pub const fn new(
        max_samples: usize,
        max_grid_points: usize,
        max_work_units: usize,
        max_bytes: usize,
    ) -> Self {
        Self {
            max_samples,
            max_grid_points,
            max_work_units,
            max_bytes,
            max_cross_face_points: 0,
        }
    }

    /// Sets the seam-projection limit of a batch that carries face-tagged reaches.
    pub const fn with_cross_face_points(self, max_cross_face_points: usize) -> Self {
        Self {
            max_cross_face_points,
            ..self
        }
    }
}

/// One carve batch: samples, optional reaches, and the out-of-lattice policy.
#[derive(Clone, Copy, Debug)]
pub struct CarveRequest<'a> {
    samples: &'a [CarveSample],
    reaches: &'a [CarveReach],
    face_reaches: &'a [CarveFaceReach],
    bounds: CarveBounds,
}

impl<'a> CarveRequest<'a> {
    /// Creates a batch that refuses out-of-face samples.
    pub const fn new(samples: &'a [CarveSample], reaches: &'a [CarveReach]) -> Self {
        Self {
            samples,
            reaches,
            face_reaches: &[],
            bounds: CarveBounds::Reject,
        }
    }

    /// Replaces the out-of-lattice policy.
    pub const fn with_bounds(self, bounds: CarveBounds) -> Self {
        Self { bounds, ..self }
    }

    /// Adds reaches that may cross cube-face seams.
    pub const fn with_face_reaches(self, face_reaches: &'a [CarveFaceReach]) -> Self {
        Self {
            face_reaches,
            ..self
        }
    }

    /// Input samples, in caller order.
    pub const fn samples(&self) -> &'a [CarveSample] {
        self.samples
    }

    /// Reach polylines.
    pub const fn reaches(&self) -> &'a [CarveReach] {
        self.reaches
    }

    /// Face-tagged reach polylines.
    pub const fn face_reaches(&self) -> &'a [CarveFaceReach] {
        self.face_reaches
    }

    /// Out-of-lattice policy.
    pub const fn bounds(&self) -> CarveBounds {
        self.bounds
    }
}

/// What a carve batch did, in exact integers.
///
/// The two identities of the module documentation are exposed by
/// [`CarveLedger::allocation_remainder_mm`] and
/// [`CarveLedger::applied_remainder_mm`]; both are zero for every successful
/// batch.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CarveLedger {
    /// Input samples.
    pub samples: usize,
    /// Distinct positions after merging equal positions.
    pub merged_samples: usize,
    /// Distinct lattice samples that received a non-zero allocation.
    pub grid_points: usize,
    /// Lattice samples whose elevation actually changed.
    pub written_samples: usize,
    /// Tiles whose elevation changed.
    pub tiles: usize,
    /// Channel stations evaluated over all reaches.
    pub stations: usize,
    /// Distinct lattice samples constrained by a channel.
    pub corridor_points: usize,
    /// Merged samples that lost a non-zero share outside the face.
    pub out_of_lattice_samples: usize,
    /// Signed sum of the input deltas.
    pub requested_mm: i128,
    /// Signed sum of the shares placed on lattice samples.
    pub splatted_mm: i128,
    /// Signed sum of the shares dropped outside the face.
    pub dropped_mm: i128,
    /// Signed elevation change added by the channel constraint.
    pub monotone_mm: i128,
    /// Signed elevation change added by the height-range clamp.
    pub range_mm: i128,
    /// Signed net elevation change of the stored field.
    pub applied_mm: i128,
    /// Lattice samples the channel constraint cut into.
    pub monotone_adjusted_samples: usize,
    /// Lattice samples the height range clamped.
    pub range_clamped_samples: usize,
    /// Face-tagged reach points the seam projection admitted.
    pub cross_face_points: usize,
    /// Sub-reaches the seam projection carved on this store's face.
    pub cross_face_reaches: usize,
    /// Work units charged against [`CarveLimits`].
    pub work_units: usize,
    /// Logical peak payload charged against [`CarveLimits`].
    pub peak_bytes: usize,
}

impl CarveLedger {
    /// `requested_mm - splatted_mm - dropped_mm`; zero by construction.
    pub const fn allocation_remainder_mm(&self) -> i128 {
        self.requested_mm - self.splatted_mm - self.dropped_mm
    }

    /// `applied_mm - splatted_mm - monotone_mm - range_mm`; zero by construction.
    pub const fn applied_remainder_mm(&self) -> i128 {
        self.applied_mm - self.splatted_mm - self.monotone_mm - self.range_mm
    }

    /// Whether both ledger identities hold exactly.
    pub const fn is_conserved(&self) -> bool {
        self.allocation_remainder_mm() == 0 && self.applied_remainder_mm() == 0
    }
}

/// A prepared carve batch: the staged edit plus what it did.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CarvePlan {
    edit: Option<HeightEditPlan>,
    ledger: CarveLedger,
    bounds: CarveBounds,
    fingerprint: u64,
}

impl CarvePlan {
    /// The staged elevation edit, or `None` when the batch nets to no change.
    pub fn edit(&self) -> Option<&HeightEditPlan> {
        self.edit.as_ref()
    }

    /// What the batch did, in exact integers.
    pub const fn ledger(&self) -> &CarveLedger {
        &self.ledger
    }

    /// The policy the batch was prepared with.
    pub const fn bounds(&self) -> CarveBounds {
        self.bounds
    }

    /// Content fingerprint of the batch: equal for equal work, whatever order the
    /// samples arrived in.
    pub const fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// Whether the batch changes nothing and has no edit to commit.
    pub const fn is_empty(&self) -> bool {
        self.edit.is_none()
    }

    /// Area of one lattice cell, square millimetres.
    ///
    /// Multiplying a ledger millimetre total by this gives its volume, so the
    /// volume identity is the millimetre identity scaled by one constant.
    pub fn cell_area_mm2(&self) -> i128 {
        match &self.edit {
            Some(edit) => {
                let spacing = i128::from(edit.lattice().spacing_mm());
                spacing * spacing
            }
            None => 0,
        }
    }

    /// The invalidation views of the staged edit, or an empty report when the
    /// batch nets to no change.
    pub fn invalidation(&self) -> HeightEditInvalidation {
        match &self.edit {
            Some(edit) => edit.invalidation().clone(),
            None => HeightEditInvalidation::default(),
        }
    }

    /// Consumes the plan and yields the staged elevation edit.
    pub fn into_edit(self) -> Option<HeightEditPlan> {
        self.edit
    }
}

/// A committed carve batch: the applied edit and its undo record.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CarveCommit {
    edit: Option<HeightEditCommit>,
    ledger: CarveLedger,
    bounds: CarveBounds,
}

impl CarveCommit {
    /// Store revision this commit produced, or the untouched revision for an
    /// empty batch.
    pub fn revision(&self) -> u64 {
        match &self.edit {
            Some(edit) => edit.revision(),
            None => 0,
        }
    }

    /// Revision the commit was applied to.
    pub fn previous_revision(&self) -> u64 {
        match &self.edit {
            Some(edit) => edit.previous_revision(),
            None => 0,
        }
    }

    /// The applied elevation edit, or `None` for an empty batch.
    pub fn edit(&self) -> Option<&HeightEditCommit> {
        self.edit.as_ref()
    }

    /// Envelopes of the republished tiles; empty for an empty batch.
    pub fn snapshots(&self) -> &[alloc::sync::Arc<crate::HeightfieldTile>] {
        match &self.edit {
            Some(edit) => edit.snapshots(),
            None => &[],
        }
    }

    /// What was invalidated, and therefore what has to be rebuilt.
    pub fn invalidation(&self) -> HeightEditInvalidation {
        match &self.edit {
            Some(edit) => edit.invalidation().clone(),
            None => HeightEditInvalidation::default(),
        }
    }

    /// What the batch did, in exact integers.
    pub const fn ledger(&self) -> &CarveLedger {
        &self.ledger
    }

    /// The policy the batch was prepared with.
    pub const fn bounds(&self) -> CarveBounds {
        self.bounds
    }

    /// Consumes the commit and yields the applied elevation edit.
    pub fn into_edit(self) -> Option<HeightEditCommit> {
        self.edit
    }
}

/// The result of reverting a carve commit.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CarveRevert {
    edit: Option<HeightEditRevert>,
    ledger: CarveLedger,
}

impl CarveRevert {
    /// Store revision after the revert.
    pub fn revision(&self) -> u64 {
        match &self.edit {
            Some(edit) => edit.revision(),
            None => 0,
        }
    }

    /// Restored millimetre samples, zero for an empty batch.
    pub fn restored_samples(&self) -> usize {
        match &self.edit {
            Some(edit) => edit.restored_samples(),
            None => 0,
        }
    }

    /// The reverted elevation edit, or `None` for an empty batch.
    pub fn edit(&self) -> Option<&HeightEditRevert> {
        self.edit.as_ref()
    }

    /// What the reverted batch had done.
    pub const fn ledger(&self) -> &CarveLedger {
        &self.ledger
    }
}

/// Why a carve batch was refused, or where its input was inconsistent.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CarveError {
    /// The underlying height edit refused the batch.
    Edit(HeightEditError),
    /// A sample's delta sign contradicts its kind.
    SampleSign {
        /// The rejected delta.
        delta_mm: i32,
    },
    /// A sample carries a zero delta.
    EmptySample,
    /// A reach has fewer than two points, a zero width, or zero length.
    InvalidReach,
    /// A tile key could not be formed.
    Tile(TileError),
    /// The input sample budget would be exceeded.
    SampleLimit {
        /// Submitted samples.
        samples: usize,
        /// Admitted samples.
        limit: usize,
    },
    /// The touched-lattice-sample budget would be exceeded.
    GridLimit {
        /// Required lattice samples.
        points: usize,
        /// Admitted lattice samples.
        limit: usize,
    },
    /// The work budget would be exceeded.
    WorkLimit {
        /// Required work units.
        work_units: usize,
        /// Admitted work units.
        limit: usize,
    },
    /// The payload budget would be exceeded.
    ByteLimit {
        /// Required bytes.
        bytes: usize,
        /// Admitted bytes.
        limit: usize,
    },
    /// The seam-projection budget would be exceeded.
    CrossFaceLimit {
        /// Face-tagged reach points submitted.
        points: usize,
        /// Admitted face-tagged reach points.
        limit: usize,
    },
    /// Two reach points name faces that do not share an edge.
    CrossFaceNotAdjacent {
        /// Face of the first point.
        from: CubeFace,
        /// Face of the second point.
        to: CubeFace,
    },
    /// A face lattice is too dense for the 30-bit seam parameter.
    SeamLodOutOfRange {
        /// Cells along one face edge.
        segments: u32,
    },
    /// The seam parameter of a lattice point was refused.
    Seam(FaceSeamError),
    /// A sample spills outside the lattice and the batch refuses to clip.
    OutsideLattice {
        /// Position of the offending merged sample.
        position_mm: [i64; 2],
    },
    /// A touched lattice sample has no loaded owner tile.
    MissingTile {
        /// The missing tile.
        tile: TileKey,
    },
    /// Two loaded owners of the same lattice sample disagree.
    BorderSampleMismatch {
        /// Position of the shared sample.
        position_mm: [i64; 2],
        /// Height one owner reports.
        previous_mm: i64,
        /// Height another owner reports.
        height_mm: i64,
    },
    /// A coordinate, length or share left the representable range.
    CoordinateOverflow,
    /// A count or extent overflowed.
    SizeOverflow,
    /// The allocator refused a bounded allocation.
    AllocationFailed,
}

impl From<HeightEditError> for CarveError {
    fn from(error: HeightEditError) -> Self {
        Self::Edit(error)
    }
}

impl From<TileError> for CarveError {
    fn from(error: TileError) -> Self {
        Self::Tile(error)
    }
}

impl fmt::Display for CarveError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Edit(error) => write!(formatter, "river carve edit refused: {error}"),
            Self::SampleSign { delta_mm } => write!(
                formatter,
                "river carve sample delta {delta_mm} mm contradicts its kind"
            ),
            Self::EmptySample => formatter.write_str("river carve sample has a zero delta"),
            Self::InvalidReach => {
                formatter.write_str("river carve reach needs two points, a width and a length")
            }
            Self::Tile(error) => write!(formatter, "river carve tile key is invalid: {error:?}"),
            Self::SampleLimit { samples, limit } => write!(
                formatter,
                "river carve received {samples} samples but the limit is {limit}"
            ),
            Self::GridLimit { points, limit } => write!(
                formatter,
                "river carve touches {points} lattice samples but the limit is {limit}"
            ),
            Self::WorkLimit { work_units, limit } => write!(
                formatter,
                "river carve needs {work_units} work units but the limit is {limit}"
            ),
            Self::ByteLimit { bytes, limit } => write!(
                formatter,
                "river carve needs {bytes} bytes but the limit is {limit}"
            ),
            Self::CrossFaceLimit { points, limit } => write!(
                formatter,
                "river carve reprojects {points} seam points but the limit is {limit}"
            ),
            Self::CrossFaceNotAdjacent { from, to } => write!(
                formatter,
                "river carve cannot reproject {from:?} onto {to:?}: the faces share no edge"
            ),
            Self::SeamLodOutOfRange { segments } => write!(
                formatter,
                "river carve cannot index {segments} cells per face edge in 30 seam bits"
            ),
            Self::Seam(error) => write!(formatter, "river carve seam parameter refused: {error:?}"),
            Self::OutsideLattice { position_mm } => write!(
                formatter,
                "river carve sample at {position_mm:?} spills outside the lattice"
            ),
            Self::MissingTile { tile } => {
                write!(formatter, "river carve touched tile {tile:?} is not loaded")
            }
            Self::BorderSampleMismatch {
                position_mm,
                previous_mm,
                height_mm,
            } => write!(
                formatter,
                "river carve sample at {position_mm:?} reads {previous_mm} mm and {height_mm} mm \
                 from two owners"
            ),
            Self::CoordinateOverflow => {
                formatter.write_str("river carve coordinate or length overflowed")
            }
            Self::SizeOverflow => formatter.write_str("river carve count or extent overflowed"),
            Self::AllocationFailed => {
                formatter.write_str("river carve allocation was refused by the allocator")
            }
        }
    }
}

impl core::error::Error for CarveError {}

/// Prepares a carve batch without mutating the store.
///
/// The returned plan owns both the staged edit and the ledger; [`apply_carve`]
/// commits it in one step and [`revert_carve`] restores the exact pre-image. A
/// refusal at any gate returns an error and leaves the store untouched, because
/// the whole pass only ever reads it.
pub fn prepare_carve(
    store: &HeightfieldEditStore,
    request: &CarveRequest<'_>,
    limits: CarveLimits,
    edit_limits: HeightEditLimits,
) -> Result<CarvePlan, CarveError> {
    if request.samples().len() > limits.max_samples {
        return Err(CarveError::SampleLimit {
            samples: request.samples().len(),
            limit: limits.max_samples,
        });
    }
    let geometry = CarveGeometry::new(store.lattice())?;
    let mut budget = CarveBudget::new(limits);
    budget.charge_work(request.samples().len())?;
    budget.charge_bytes(request.samples().len() * 40)?;

    // The seam projection is the only step that reads a face other than the
    // store's, and it is the one new budget dimension, so it runs before any
    // merge or sweep can allocate: a refused seam batch leaves the store
    // bit-unchanged instead of half-swept.
    let projected = project_face_reaches(&geometry, request.face_reaches(), &mut budget)?;
    let mut local: Vec<CarveReach> = reserve(request.reaches().len() + projected.reaches.len())?;
    local.extend_from_slice(request.reaches());
    local.extend(projected.reaches.iter().cloned());

    let merged = merge_samples(request.samples())?;
    let requested_mm = merged.values().copied().sum::<i128>();

    let mut splat = splat_samples(&geometry, &merged, request.bounds(), &mut budget)?;
    let splat_mm = splat.allocations.values().copied().sum::<i128>();

    let (caps, stations, corridor_points) =
        channel_caps(store, &geometry, &local, &splat.allocations, &mut budget)?;

    let mut ledger = CarveLedger {
        samples: request.samples().len(),
        merged_samples: merged.len(),
        grid_points: splat.allocations.len(),
        stations,
        corridor_points,
        out_of_lattice_samples: splat.out_of_lattice_samples,
        cross_face_points: projected.points,
        cross_face_reaches: projected.reaches.len(),
        requested_mm,
        splatted_mm: splat_mm,
        dropped_mm: splat.dropped_mm,
        work_units: 0,
        peak_bytes: 0,
        ..CarveLedger::default()
    };

    let writes = build_writes(
        store,
        &geometry,
        &splat.allocations,
        &caps,
        &mut ledger,
        &mut budget,
    )?;
    ledger.work_units = budget.work_units;
    ledger.peak_bytes = budget.peak_bytes;

    let edit = if writes.is_empty() {
        ledger.tiles = 0;
        None
    } else {
        let plan = store.prepare_sample_writes(&writes, edit_limits)?;
        // `written_samples` counts lattice samples, so a border sample counts once
        // even though the store stages one write per owner tile.
        ledger.tiles = plan.stats().tiles;
        Some(plan)
    };

    let fingerprint = fingerprint(request.bounds(), &ledger, &writes);
    splat.allocations.clear();
    Ok(CarvePlan {
        edit,
        ledger,
        bounds: request.bounds(),
        fingerprint,
    })
}

/// Commits a prepared carve plan, writing exactly the planned post-image.
///
/// Apply is the single point of mutation: either every staged sample lands, or the
/// store is unchanged. An empty batch commits nothing and returns a commit with
/// the store's current revision.
pub fn apply_carve(
    store: &mut HeightfieldEditStore,
    plan: CarvePlan,
) -> Result<CarveCommit, CarveError> {
    let ledger = *plan.ledger();
    let bounds = plan.bounds();
    let edit = match plan.into_edit() {
        Some(edit) => Some(store.apply(edit)?),
        None => None,
    };
    Ok(CarveCommit {
        edit,
        ledger,
        bounds,
    })
}

/// Restores the exact pre-image of a carve commit.
pub fn revert_carve(
    store: &mut HeightfieldEditStore,
    commit: &CarveCommit,
) -> Result<CarveRevert, CarveError> {
    let edit = match commit.edit() {
        Some(edit) => Some(store.revert(edit)?),
        None => None,
    };
    Ok(CarveRevert {
        edit,
        ledger: *commit.ledger(),
    })
}

/// Validated lattice geometry the carve pass works in.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct CarveGeometry {
    face: CubeFace,
    level: u8,
    /// Tiles along one face edge.
    side: u32,
    /// Cells along one face edge, i.e. samples per face edge minus one.
    face_side: u32,
    spacing_mm: u32,
    origin_mm: [i64; 2],
    height_range_mm: [i64; 2],
}

impl CarveGeometry {
    fn new(lattice: HeightEditLattice) -> Result<Self, CarveError> {
        let side = lattice.side_len().map_err(CarveError::Edit)?;
        let face_side = side.checked_mul(side).ok_or(CarveError::SizeOverflow)?;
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

    fn spacing(self) -> i128 {
        i128::from(self.spacing_mm)
    }

    /// Nearest lattice index to a millimetre position, rounding halves up.
    fn nearest_index(self, position_mm: [i64; 2]) -> Result<[i64; 2], CarveError> {
        let spacing = self.spacing();
        let doubled = spacing
            .checked_mul(2)
            .ok_or(CarveError::CoordinateOverflow)?;
        let mut index = [0i64; 2];
        for axis in 0..2 {
            let offset = i128::from(position_mm[axis]) - i128::from(self.origin_mm[axis]);
            let rounded = offset
                .checked_mul(2)
                .and_then(|value| value.checked_add(spacing))
                .ok_or(CarveError::CoordinateOverflow)?
                .div_euclid(doubled);
            index[axis] = i64::try_from(rounded).map_err(|_| CarveError::CoordinateOverflow)?;
        }
        Ok(index)
    }

    /// Millimetre position of a lattice index.
    fn position_of(self, index: [i64; 2]) -> Result<[i64; 2], CarveError> {
        let mut position = [0i64; 2];
        for axis in 0..2 {
            let scaled = i128::from(index[axis])
                .checked_mul(self.spacing())
                .and_then(|value| value.checked_add(i128::from(self.origin_mm[axis])))
                .ok_or(CarveError::CoordinateOverflow)?;
            position[axis] = i64::try_from(scaled).map_err(|_| CarveError::CoordinateOverflow)?;
        }
        Ok(position)
    }

    /// Whether a lattice index is on this face.
    fn contains(self, index: [i64; 2]) -> bool {
        let limit = i64::from(self.face_side);
        index[0] >= 0 && index[1] >= 0 && index[0] <= limit && index[1] <= limit
    }

    fn tile(self, x: u32, z: u32) -> Result<TileKey, CarveError> {
        Ok(TileKey::new(self.face, self.level, x, z)?)
    }
}

/// Depth a confluence order adds below the reach's own upstream bed.
///
/// The map is monotone and saturating: `order <= CARVE_ORDER_MAX` is linear at
/// [`CARVE_ORDER_DEPTH_MM`] per step, and every larger order returns the same
/// depth, so an unbounded network numbering cannot push a bed through the
/// elevation range by accident.
pub(crate) fn order_depth_mm(order: u32) -> i64 {
    i64::from(order.min(CARVE_ORDER_MAX)) * CARVE_ORDER_DEPTH_MM
}

/// The index pair of a face-tagged point, widened for the integer helpers.
fn lattice_of(point: CarveFacePoint) -> [i64; 2] {
    [i64::from(point.index()[0]), i64::from(point.index()[1])]
}

/// Lattice axis of a [`FaceAxis`], as an index component.
pub(crate) const fn axis_index(axis: FaceAxis) -> usize {
    match axis {
        FaceAxis::U => 0,
        FaceAxis::V => 1,
    }
}

/// Rejects a lattice index past the end of a `segments`-cell face edge.
pub(crate) fn check_lattice_index(segments: u32, index: [u32; 2]) -> Result<(), CarveError> {
    if index[0] > segments || index[1] > segments {
        return Err(CarveError::Seam(FaceSeamError::ParamNotRepresentable));
    }
    Ok(())
}

/// The edge of `face` that pairs with `neighbor`, if the two faces share one.
///
/// The search walks [`TileEdge::ALL`] in its fixed order, so the answer is
/// canonical; opposite faces share no edge and are reported instead of being
/// approximated by the nearest one.
pub(crate) fn seam_edge_between(
    face: CubeFace,
    neighbor: CubeFace,
) -> Result<FaceEdge, CarveError> {
    for edge in TileEdge::ALL {
        let candidate = FaceEdge::new(face, edge);
        if face_seam_neighbor(candidate).face() == neighbor {
            return Ok(candidate);
        }
    }
    Err(CarveError::CrossFaceNotAdjacent {
        from: face,
        to: neighbor,
    })
}

/// Projects a lattice point of one face onto the lattice of another face.
///
/// The along-seam coordinate travels through `SeamParam`: the source lattice index
/// becomes a 30-bit parameter, the pairing's direction bit mirrors it, and the
/// neighbour's lattice step turns it back into an index. Because `map_lattice` is
/// the same call the mesh weld uses, a seam point and a welded seam vertex cannot
/// disagree — there is no second mapping to drift.
///
/// The across-seam coordinate is the distance from the shared edge, in cells. The
/// two faces are mirror images about the seam plane, so that distance is the same
/// on both sides and only the side it is measured from flips; carrying it over
/// makes the projection a lattice bijection, so `A -> B -> A` returns the exact
/// bits it started from instead of folding every off-seam point onto the edge.
pub(crate) fn project_seam_index(
    target: CubeFace,
    segments: u32,
    point: CarveFacePoint,
) -> Result<[u32; 2], CarveError> {
    if point.face() == target {
        return Ok(point.index());
    }
    let edge = seam_edge_between(target, point.face())?;
    let pairing = face_seam_neighbor(edge);
    // `face_seam_neighbor` is involutive, so pairing the neighbour's edge again
    // gives the map that carries the source face's parameters onto `target`.
    let source_edge = FaceEdge::new(point.face(), pairing.edge());
    let back = face_seam_neighbor(source_edge);
    if back.face() != target || back.edge() != edge.edge() {
        return Err(CarveError::CrossFaceNotAdjacent {
            from: point.face(),
            to: target,
        });
    }
    let source_axis = axis_index(source_edge.axis());
    let target_axis = axis_index(edge.axis());
    let along = point.index()[source_axis];
    if along > segments {
        return Err(CarveError::Seam(FaceSeamError::ParamNotRepresentable));
    }
    let mapped = back
        .map_lattice(along, segments, segments)
        .map_err(CarveError::Seam)?;
    // The two faces are mirror images about the seam plane, so a point's distance
    // from the shared edge is the same on both; only the side it is measured from
    // flips, which is exactly the edge's constant index. Keeping that distance is
    // what makes the map invertible: collapsing it onto the edge would lose every
    // point that is not already on the seam.
    let across = point.index()[1 - source_axis].abs_diff(source_edge.constant_index(segments));
    if across > segments {
        return Err(CarveError::Seam(FaceSeamError::ParamNotRepresentable));
    }
    let across = if edge.constant_index(segments) == 0 {
        across
    } else {
        segments - across
    };
    let mut index = [0u32; 2];
    index[target_axis] = mapped;
    index[1 - target_axis] = across;
    Ok(index)
}

/// Sub-reaches one face-tagged list contributes to a single store.
struct ProjectedReaches {
    reaches: Vec<CarveReach>,
    points: usize,
}

/// Reprojects every face-tagged reach onto the store's face before any sweep.
///
/// The seam budget is checked first, so a batch that is too large is refused
/// before a single point is mapped; per-point work and payload are charged only
/// once the batch is admitted.
fn project_face_reaches(
    geometry: &CarveGeometry,
    reaches: &[CarveFaceReach],
    budget: &mut CarveBudget,
) -> Result<ProjectedReaches, CarveError> {
    let mut points = 0usize;
    for reach in reaches {
        points = points
            .checked_add(reach.points().len())
            .ok_or(CarveError::SizeOverflow)?;
    }
    if points > budget.limits.max_cross_face_points {
        return Err(CarveError::CrossFaceLimit {
            points,
            limit: budget.limits.max_cross_face_points,
        });
    }
    let segments = geometry.face_side;
    if segments > FACE_SEAM_PARAM_ONE {
        return Err(CarveError::SeamLodOutOfRange { segments });
    }
    let mut projected: Vec<CarveReach> = reserve(reaches.len())?;
    for reach in reaches {
        budget.charge_work(reach.points().len())?;
        budget.charge_bytes(reach.points().len() * 32)?;
        project_one_reach(geometry, reach, &mut projected)?;
    }
    Ok(ProjectedReaches {
        reaches: projected,
        points,
    })
}

/// Projects one face-tagged reach onto the store's face as one polyline.
///
/// Every point is reprojected, whether it was authored on the store's face or on a
/// neighbour, so a reach that starts here, leaves over a seam, and comes back stays
/// one continuous river instead of being cut into unrelated pieces. Consecutive
/// duplicate lattice points are dropped — a reach that merely touches the seam ends
/// exactly on it rather than gaining a zero-length tail — and a reach that collapses
/// to a single point carries no direction, so it is skipped.
fn project_one_reach(
    geometry: &CarveGeometry,
    reach: &CarveFaceReach,
    out: &mut Vec<CarveReach>,
) -> Result<(), CarveError> {
    let face = geometry.face;
    let segments = geometry.face_side;
    let mut points: Vec<[i64; 2]> = reserve(reach.points().len())?;
    let mut previous: Option<[u32; 2]> = None;
    for point in reach.points() {
        check_lattice_index(segments, point.index())?;
        let index = project_seam_index(face, segments, *point)?;
        if previous == Some(index) {
            continue;
        }
        previous = Some(index);
        points.push(geometry.position_of([i64::from(index[0]), i64::from(index[1])])?);
    }
    if points.len() >= 2 {
        out.push(CarveReach::new(&points, reach.width_mm())?.with_order(reach.order()));
    }
    Ok(())
}

/// Four-dimensional, fail-closed admission accounting.
struct CarveBudget {
    limits: CarveLimits,
    work_units: usize,
    peak_bytes: usize,
    grid_points: usize,
}

impl CarveBudget {
    const fn new(limits: CarveLimits) -> Self {
        Self {
            limits,
            work_units: 0,
            peak_bytes: 0,
            grid_points: 0,
        }
    }

    fn charge_work(&mut self, units: usize) -> Result<(), CarveError> {
        self.work_units = self
            .work_units
            .checked_add(units)
            .ok_or(CarveError::SizeOverflow)?;
        if self.work_units > self.limits.max_work_units {
            return Err(CarveError::WorkLimit {
                work_units: self.work_units,
                limit: self.limits.max_work_units,
            });
        }
        Ok(())
    }

    fn charge_bytes(&mut self, bytes: usize) -> Result<(), CarveError> {
        self.peak_bytes = self
            .peak_bytes
            .checked_add(bytes)
            .ok_or(CarveError::SizeOverflow)?;
        if self.peak_bytes > self.limits.max_bytes {
            return Err(CarveError::ByteLimit {
                bytes: self.peak_bytes,
                limit: self.limits.max_bytes,
            });
        }
        Ok(())
    }

    fn charge_grid_point(&mut self) -> Result<(), CarveError> {
        self.grid_points = self
            .grid_points
            .checked_add(1)
            .ok_or(CarveError::SizeOverflow)?;
        if self.grid_points > self.limits.max_grid_points {
            return Err(CarveError::GridLimit {
                points: self.grid_points,
                limit: self.limits.max_grid_points,
            });
        }
        Ok(())
    }
}

/// Caps keyed by lattice sample, plus the station and corridor counters.
type ChannelOutcome = (BTreeMap<[i64; 2], i64>, usize, usize);

/// The outcome of splatting every merged sample.
struct SplatOutcome {
    allocations: BTreeMap<[i64; 2], i128>,
    dropped_mm: i128,
    out_of_lattice_samples: usize,
}

/// The tiles that own one lattice sample.
///
/// A sample on a tile border is owned by both tiles, which is what keeps the two
/// sides of a seam bit-identical after a carve. A sample on the face border is
/// owned by the tile inside it, at local index `side`.
struct SampleOwners {
    entries: [(TileKey, [u32; 2]); SPLAT_CORNERS],
    len: usize,
}

impl SampleOwners {
    fn new(geometry: CarveGeometry, index: [i64; 2]) -> Result<Self, CarveError> {
        let fallback = TileKey::root(geometry.face);
        let mut owners = Self {
            entries: [(fallback, [0, 0]); SPLAT_CORNERS],
            len: 0,
        };
        let x = u32::try_from(index[0]).map_err(|_| CarveError::CoordinateOverflow)?;
        let z = u32::try_from(index[1]).map_err(|_| CarveError::CoordinateOverflow)?;
        let (x_owners, x_count) = axis_owners(x, geometry.side)?;
        let (z_owners, z_count) = axis_owners(z, geometry.side)?;
        for (tile_x, local_x) in x_owners.iter().take(x_count) {
            for (tile_z, local_z) in z_owners.iter().take(z_count) {
                let tile = geometry.tile(*tile_x, *tile_z)?;
                owners.entries[owners.len] = (tile, [*local_x, *local_z]);
                owners.len += 1;
            }
        }
        Ok(owners)
    }

    fn slice(&self) -> &[(TileKey, [u32; 2])] {
        &self.entries[..self.len]
    }
}

/// Splits one axis of a position into its lower lattice index and the Q16 weight
/// of the upper neighbour.
///
/// The two weights are complementary, so the sample's cell of one spacing around
/// the position is apportioned exactly, whatever the rounding of the weight.
fn split_axis(position: i64, origin: i64, spacing: i128) -> Result<(i64, u32), CarveError> {
    let offset = i128::from(position) - i128::from(origin);
    let index = offset.div_euclid(spacing);
    let fraction = offset - index * spacing;
    let rounded = fraction
        .checked_mul(WEIGHT_ONE_I128)
        .and_then(|value| value.checked_add(spacing / 2))
        .ok_or(CarveError::CoordinateOverflow)?
        .div_euclid(spacing);
    let weight = u32::try_from(rounded)
        .map_err(|_| CarveError::CoordinateOverflow)?
        .min(WEIGHT_ONE);
    Ok((
        i64::try_from(index).map_err(|_| CarveError::CoordinateOverflow)?,
        weight,
    ))
}

/// Share of `delta` apportioned to the first `cumulative` Q16 weight units.
///
/// Taking successive differences of this function over the four corners makes the
/// shares telescope to exactly `delta`, because the last cumulative weight is
/// `2^32` and `floor(delta * 2^32 / 2^32) == delta`.
fn allocate_share(delta: i128, cumulative: i128) -> Result<i128, CarveError> {
    delta
        .checked_mul(cumulative)
        .map(|product| product.div_euclid(WEIGHT_ONE_I128 * WEIGHT_ONE_I128))
        .ok_or(CarveError::CoordinateOverflow)
}

/// Sums samples that share a position, keeping the result order-independent.
fn merge_samples(samples: &[CarveSample]) -> Result<BTreeMap<[i64; 2], i128>, CarveError> {
    let mut merged: BTreeMap<[i64; 2], i128> = BTreeMap::new();
    for sample in samples {
        let slot = merged.entry(sample.position_mm()).or_insert(0);
        *slot = slot
            .checked_add(i128::from(sample.delta_mm()))
            .ok_or(CarveError::CoordinateOverflow)?;
    }
    Ok(merged)
}

/// Apportions every merged sample onto the four lattice samples around it.
fn splat_samples(
    geometry: &CarveGeometry,
    merged: &BTreeMap<[i64; 2], i128>,
    bounds: CarveBounds,
    budget: &mut CarveBudget,
) -> Result<SplatOutcome, CarveError> {
    let spacing = geometry.spacing();
    let mut allocations: BTreeMap<[i64; 2], i128> = BTreeMap::new();
    let mut dropped_mm = 0i128;
    let mut out_of_lattice_samples = 0usize;
    for (position, delta) in merged {
        let (lower_x, weight_x) = split_axis(position[0], geometry.origin_mm[0], spacing)?;
        let (lower_z, weight_z) = split_axis(position[1], geometry.origin_mm[1], spacing)?;
        let lower_weight_x = i128::from(WEIGHT_ONE - weight_x);
        let lower_weight_z = i128::from(WEIGHT_ONE - weight_z);
        let upper_weight_x = i128::from(weight_x);
        let upper_weight_z = i128::from(weight_z);
        // Fixed corner order: lower/lower, upper/lower, lower/upper, upper/upper.
        let weights = [
            lower_weight_x * lower_weight_z,
            upper_weight_x * lower_weight_z,
            lower_weight_x * upper_weight_z,
            upper_weight_x * upper_weight_z,
        ];
        let corners = [[0i64, 0i64], [1, 0], [0, 1], [1, 1]];
        budget.charge_work(SPLAT_CORNERS)?;
        budget.charge_bytes(SPLAT_CORNERS * 40)?;
        let mut cumulative = 0i128;
        let mut lost = false;
        for corner in 0..SPLAT_CORNERS {
            let previous = cumulative;
            cumulative += weights[corner];
            let share = allocate_share(*delta, cumulative)? - allocate_share(*delta, previous)?;
            if share == 0 {
                continue;
            }
            let index = [lower_x + corners[corner][0], lower_z + corners[corner][1]];
            if !geometry.contains(index) {
                match bounds {
                    CarveBounds::Reject => {
                        return Err(CarveError::OutsideLattice {
                            position_mm: *position,
                        });
                    }
                    CarveBounds::Clip => {
                        dropped_mm = dropped_mm
                            .checked_add(share)
                            .ok_or(CarveError::CoordinateOverflow)?;
                        lost = true;
                        continue;
                    }
                }
            }
            match allocations.get_mut(&index) {
                Some(slot) => {
                    *slot = slot
                        .checked_add(share)
                        .ok_or(CarveError::CoordinateOverflow)?;
                }
                None => {
                    budget.charge_grid_point()?;
                    allocations.insert(index, share);
                }
            }
        }
        if lost {
            out_of_lattice_samples += 1;
        }
    }
    Ok(SplatOutcome {
        allocations,
        dropped_mm,
        out_of_lattice_samples,
    })
}

/// Caps every channel sample by the running upstream minimum of its reach.
///
/// Stations walk the reach every half spacing. Each station's *axis* sample — the
/// nearest lattice sample to the station centre — feeds the running upstream
/// minimum, and every sample inside the corridor of the reach's half width is
/// capped by that running minimum. Taking the minimum on the axis only is what
/// keeps a low bank from dragging the downstream bed below its own thalweg, while
/// still cutting the whole cross-section to one water level. Caps from several
/// reaches combine with `min`, so the outcome does not depend on the order the
/// reaches were submitted in.
///
/// The confluence order is applied *after* the running minimum: the prefix
/// minimum follows the bed, and the order's depth is subtracted from the whole
/// cap. Subtracting a per-reach constant therefore keeps the bed monotone (a
/// non-increasing sequence stays non-increasing), keeps two reaches independent
/// (`min` of shifted caps is the shift of the `min`), and makes a deeper order
/// strictly deeper everywhere instead of only at the first station.
fn channel_caps(
    store: &HeightfieldEditStore,
    geometry: &CarveGeometry,
    reaches: &[CarveReach],
    allocations: &BTreeMap<[i64; 2], i128>,
    budget: &mut CarveBudget,
) -> Result<ChannelOutcome, CarveError> {
    let spacing = geometry.spacing();
    let step = i128::from((geometry.spacing_mm / 2).max(1));
    let mut caps: BTreeMap<[i64; 2], i64> = BTreeMap::new();
    let mut stations = 0usize;
    let mut points: Vec<[i64; 2]> = reserve(0)?;
    for reach in reaches {
        let radius = i128::from(reach.width_mm() / 2);
        let radius_sq = radius
            .checked_mul(radius)
            .ok_or(CarveError::CoordinateOverflow)?;
        let order_depth = order_depth_mm(reach.order());
        let cells = if radius == 0 {
            0i64
        } else {
            i64::try_from(
                radius
                    .checked_add(spacing - 1)
                    .ok_or(CarveError::CoordinateOverflow)?
                    .div_euclid(spacing),
            )
            .map_err(|_| CarveError::CoordinateOverflow)?
        };
        let reach_points = reach.points();
        let mut prefix_min: Option<i64> = None;
        let mut stations_to_visit: Vec<[i64; 2]> = reserve(0)?;
        for segment in 0..reach_points.len().saturating_sub(1) {
            let [a, b] = [reach_points[segment], reach_points[segment + 1]];
            let dx = i128::from(b[0]) - i128::from(a[0]);
            let dz = i128::from(b[1]) - i128::from(a[1]);
            let length_sq = segment_squared_length(a, b)?;
            let length = i128::try_from(
                u128::try_from(length_sq)
                    .map_err(|_| CarveError::CoordinateOverflow)?
                    .isqrt(),
            )
            .map_err(|_| CarveError::CoordinateOverflow)?;
            if length == 0 {
                continue;
            }
            let steps = length
                .checked_add(step - 1)
                .ok_or(CarveError::CoordinateOverflow)?
                .div_euclid(step);
            let steps_usize = usize::try_from(steps).map_err(|_| CarveError::SizeOverflow)?;
            budget.charge_work(steps_usize)?;
            for station in 0..steps {
                let centre = [
                    i128::from(a[0]) + round_div(dx * station, steps)?,
                    i128::from(a[1]) + round_div(dz * station, steps)?,
                ];
                let centre_mm = [
                    i64::try_from(centre[0]).map_err(|_| CarveError::CoordinateOverflow)?,
                    i64::try_from(centre[1]).map_err(|_| CarveError::CoordinateOverflow)?,
                ];
                stations_to_visit.push(centre_mm);
            }
        }
        stations_to_visit.push(reach_points[reach_points.len() - 1]);

        for centre_mm in &stations_to_visit {
            stations += 1;
            let centre_index = geometry.nearest_index(*centre_mm)?;
            if !geometry.contains(centre_index) {
                continue;
            }
            let local = [
                i128::from(centre_mm[0]) - i128::from(geometry.origin_mm[0]),
                i128::from(centre_mm[1]) - i128::from(geometry.origin_mm[1]),
            ];
            let width = cells
                .checked_mul(2)
                .and_then(|value| value.checked_add(1))
                .ok_or(CarveError::SizeOverflow)?;
            let candidates =
                usize::try_from(width.checked_mul(width).ok_or(CarveError::SizeOverflow)?)
                    .map_err(|_| CarveError::SizeOverflow)?;
            budget.charge_work(candidates)?;
            budget.charge_bytes(candidates * 24)?;
            points.clear();
            for delta_z in -cells..=cells {
                for delta_x in -cells..=cells {
                    let index = [centre_index[0] + delta_x, centre_index[1] + delta_z];
                    if !geometry.contains(index) {
                        continue;
                    }
                    let offset_x = i128::from(index[0]) * spacing - local[0];
                    let offset_z = i128::from(index[1]) * spacing - local[1];
                    let distance_sq = offset_x
                        .checked_mul(offset_x)
                        .and_then(|value| value.checked_add(offset_z.checked_mul(offset_z)?))
                        .ok_or(CarveError::CoordinateOverflow)?;
                    if distance_sq > radius_sq {
                        continue;
                    }
                    points.push(index);
                }
            }
            // A channel narrower than one cell still constrains its own axis.
            if !points.contains(&centre_index) {
                points.push(centre_index);
            }
            // The station's own axis sample sets the running minimum, so a low
            // bank inside the corridor can never drag the downstream bed below the
            // thalweg it belongs to.
            budget.charge_work(1)?;
            let minimum = post_splat_height(store, geometry, allocations, centre_index)?;
            let cap = match prefix_min {
                None => minimum,
                Some(current) => current.min(minimum),
            };
            prefix_min = Some(cap);
            let cap = cap
                .checked_sub(order_depth)
                .ok_or(CarveError::CoordinateOverflow)?;
            for point in &points {
                match caps.get_mut(point) {
                    Some(existing) => {
                        if cap < *existing {
                            *existing = cap;
                        }
                    }
                    None => {
                        budget.charge_grid_point()?;
                        caps.insert(*point, cap);
                    }
                }
            }
        }
    }
    let corridor_points = caps.len();
    Ok((caps, stations, corridor_points))
}

/// Expands the touched lattice samples into one sorted write per owning tile.
///
/// Every sample is consumed in lattice-index order, so the batch is canonical
/// before it reaches the store: two runs over the same input produce the same
/// writes, and a border sample produces one identical write per owner.
fn build_writes(
    store: &HeightfieldEditStore,
    geometry: &CarveGeometry,
    allocations: &BTreeMap<[i64; 2], i128>,
    caps: &BTreeMap<[i64; 2], i64>,
    ledger: &mut CarveLedger,
    budget: &mut CarveBudget,
) -> Result<Vec<HeightEditSampleWrite>, CarveError> {
    let mut writes: BTreeMap<(TileKey, u32, u32), i64> = BTreeMap::new();
    let mut allocations_iter = allocations.iter().peekable();
    let mut caps_iter = caps.iter().peekable();
    while allocations_iter.peek().is_some() || caps_iter.peek().is_some() {
        let index: [i64; 2] = match (allocations_iter.peek(), caps_iter.peek()) {
            (Some(allocation), Some(cap)) => {
                if *allocation.0 <= *cap.0 {
                    *allocation.0
                } else {
                    *cap.0
                }
            }
            (Some(allocation), None) => *allocation.0,
            (None, Some(cap)) => *cap.0,
            (None, None) => break,
        };
        let splatted = match allocations_iter.peek() {
            Some((point, delta)) if **point == index => {
                let delta = **delta;
                allocations_iter.next();
                delta
            }
            _ => 0,
        };
        let cap = match caps_iter.peek() {
            Some((point, value)) if **point == index => {
                let value = **value;
                caps_iter.next();
                Some(value)
            }
            _ => None,
        };
        budget.charge_work(1)?;
        let owners = SampleOwners::new(*geometry, index)?;
        let position_mm = geometry.position_of(index)?;
        let base = read_height(store, &owners, position_mm)?;
        let splatted_mm = i128::from(base)
            .checked_add(splatted)
            .ok_or(CarveError::CoordinateOverflow)?;
        let after_monotone = match cap {
            Some(cap) if i128::from(cap) < splatted_mm => {
                let cut = i128::from(cap) - splatted_mm;
                ledger.monotone_mm += cut;
                ledger.monotone_adjusted_samples += 1;
                i128::from(cap)
            }
            _ => splatted_mm,
        };
        let range = geometry.height_range_mm;
        let clamped = after_monotone
            .max(i128::from(range[0]))
            .min(i128::from(range[1]));
        if clamped != after_monotone {
            ledger.range_mm += clamped - after_monotone;
            ledger.range_clamped_samples += 1;
        }
        let final_mm = i64::try_from(clamped).map_err(|_| CarveError::CoordinateOverflow)?;
        ledger.applied_mm += i128::from(final_mm) - i128::from(base);
        if final_mm != base {
            budget.charge_bytes(owners.len * 40)?;
            ledger.written_samples += 1;
            for (tile, local) in owners.slice() {
                writes.insert((*tile, local[1], local[0]), final_mm);
            }
        }
    }
    let mut batch: Vec<HeightEditSampleWrite> = reserve(writes.len())?;
    for ((tile, z, x), height_mm) in &writes {
        batch.push(HeightEditSampleWrite::new(*tile, [*x, *z], *height_mm));
    }
    Ok(batch)
}

/// Reads one lattice sample from every loaded owner, refusing a disagreement.
fn read_height(
    store: &HeightfieldEditStore,
    owners: &SampleOwners,
    position_mm: [i64; 2],
) -> Result<i64, CarveError> {
    let mut value: Option<i64> = None;
    for (tile, local) in owners.slice() {
        if let Some(height) = store.height_mm(*tile, *local) {
            match value {
                Some(previous) if previous != height => {
                    return Err(CarveError::BorderSampleMismatch {
                        position_mm,
                        previous_mm: previous,
                        height_mm: height,
                    });
                }
                Some(_) => {}
                None => value = Some(height),
            }
        }
    }
    match value {
        Some(height) => Ok(height),
        None => Err(CarveError::MissingTile {
            tile: owners.slice()[0].0,
        }),
    }
}

/// Base elevation plus the splatted delta of one lattice sample.
fn post_splat_height(
    store: &HeightfieldEditStore,
    geometry: &CarveGeometry,
    allocations: &BTreeMap<[i64; 2], i128>,
    index: [i64; 2],
) -> Result<i64, CarveError> {
    let owners = SampleOwners::new(*geometry, index)?;
    let position_mm = geometry.position_of(index)?;
    let base = read_height(store, &owners, position_mm)?;
    let splatted = match allocations.get(&index) {
        Some(delta) => *delta,
        None => 0,
    };
    i64::try_from(
        i128::from(base)
            .checked_add(splatted)
            .ok_or(CarveError::CoordinateOverflow)?,
    )
    .map_err(|_| CarveError::CoordinateOverflow)
}

/// The tiles along one axis that own a lattice sample.
fn axis_owners(index: u32, side: u32) -> Result<([(u32, u32); 2], usize), CarveError> {
    let face_side = side.checked_mul(side).ok_or(CarveError::SizeOverflow)?;
    if index == face_side {
        let last = side.checked_sub(1).ok_or(CarveError::SizeOverflow)?;
        return Ok(([(last, side), (0, 0)], 1));
    }
    if side == 0 {
        return Err(CarveError::SizeOverflow);
    }
    let tile = index / side;
    let local = index % side;
    if local == 0 && tile > 0 {
        Ok(([(tile, 0), (tile - 1, side)], 2))
    } else {
        Ok(([(tile, local), (0, 0)], 1))
    }
}

/// Squared length of one reach segment, in square millimetres.
fn segment_squared_length(a: [i64; 2], b: [i64; 2]) -> Result<i128, CarveError> {
    let dx = i128::from(b[0]) - i128::from(a[0]);
    let dz = i128::from(b[1]) - i128::from(a[1]);
    dx.checked_mul(dx)
        .and_then(|width| {
            dz.checked_mul(dz)
                .and_then(|height| width.checked_add(height))
        })
        .ok_or(CarveError::CoordinateOverflow)
}

/// Divides a signed value by a positive denominator, rounding halves away from
/// zero.
fn round_div(numerator: i128, denominator: i128) -> Result<i128, CarveError> {
    if denominator <= 0 {
        return Err(CarveError::SizeOverflow);
    }
    let half = denominator / 2;
    let adjusted = if numerator >= 0 {
        numerator.checked_add(half)
    } else {
        numerator.checked_sub(half)
    }
    .ok_or(CarveError::CoordinateOverflow)?;
    Ok(adjusted.div_euclid(denominator))
}

fn reserve<T>(count: usize) -> Result<Vec<T>, CarveError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| CarveError::AllocationFailed)?;
    Ok(values)
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fold_u64(state: u64, value: u64) -> u64 {
    let mut folded = state;
    for byte in value.to_le_bytes() {
        folded ^= u64::from(byte);
        folded = folded.wrapping_mul(FNV_PRIME);
    }
    folded
}

fn fold_i128(state: u64, value: i128) -> u64 {
    let bytes = value.to_le_bytes();
    let mut folded = state;
    let mut chunk = 0u64;
    let mut filled = 0;
    for byte in bytes {
        chunk |= u64::from(byte) << (filled * 8);
        filled += 1;
        if filled == 8 {
            folded = fold_u64(folded, chunk);
            chunk = 0;
            filled = 0;
        }
    }
    folded
}

/// Content fingerprint of a batch.
fn fingerprint(bounds: CarveBounds, ledger: &CarveLedger, writes: &[HeightEditSampleWrite]) -> u64 {
    let mut state = FNV_OFFSET;
    state = fold_u64(state, u64::from(RIVER_CARVE_VERSION));
    state = fold_u64(
        state,
        match bounds {
            CarveBounds::Reject => 1,
            CarveBounds::Clip => 2,
        },
    );
    for value in [
        ledger.samples as u64,
        ledger.merged_samples as u64,
        ledger.grid_points as u64,
        ledger.written_samples as u64,
        ledger.tiles as u64,
        ledger.stations as u64,
        ledger.corridor_points as u64,
        ledger.out_of_lattice_samples as u64,
        ledger.monotone_adjusted_samples as u64,
        ledger.range_clamped_samples as u64,
        ledger.cross_face_points as u64,
        ledger.cross_face_reaches as u64,
    ] {
        state = fold_u64(state, value);
    }
    for value in [
        ledger.requested_mm,
        ledger.splatted_mm,
        ledger.dropped_mm,
        ledger.monotone_mm,
        ledger.range_mm,
        ledger.applied_mm,
    ] {
        state = fold_i128(state, value);
    }
    for write in writes {
        state = fold_u64(state, u64::from(write.tile().face().index()));
        state = fold_u64(state, u64::from(write.tile().level()));
        state = fold_u64(state, u64::from(write.tile().x()));
        state = fold_u64(state, u64::from(write.tile().y()));
        state = fold_u64(state, u64::from(write.index()[0]));
        state = fold_u64(state, u64::from(write.index()[1]));
        state = fold_i128(state, i128::from(write.height_mm()));
    }
    state
}
