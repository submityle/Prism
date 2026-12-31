//! Transactional brush editing of heightfield elevation.
//!
//! [`crate::HeightfieldTile`] is an immutable, quantized snapshot: one brush stroke
//! is a handful of millimetre edits inside one tile, so re-baking a tile per stroke
//! both loses the pre-edit elevation and republishes unrelated geometry. This
//! module adds the missing editing contract on top of the *same* tile encoding:
//!
//! * the authoritative elevation is an integer-millimetre grid per tile
//!   ([`HeightfieldEditStore`] keeps `(side + 1)²` `i64` heights, `z * side + x`
//!   order, `side = 2^level`), and a [`crate::HeightfieldTile`] is derived from it
//!   with the bake kernel's own rounding rule;
//! * a brush ([`HeightEditBrush`]: a disc with an integer falloff curve or an
//!   axis-aligned rectangle, applying `Raise`/`Lower`/`Smooth`/`Flatten`/`SetHeight`)
//!   is first *prepared* into a [`HeightEditPlan`] that touches nothing, then
//!   *applied* into a [`HeightEditCommit`] that writes exactly the planned values,
//!   and can be *reverted* from the commit's exact pre-image;
//! * the plan is a fully costed, fail-closed object: affected tiles, per-tile write
//!   windows, changed/clamped sample counts, work units, peak bytes and the
//!   downstream invalidation report are all decided before one sample is written.
//!
//! # Why the plan is a transaction, not a job description
//!
//! An editor needs three questions answered *before* committing a stroke: what does
//! it cost, what does it invalidate, and can I undo it. So [`HeightfieldEditStore::prepare`]
//! takes `&self` only, and the plan carries the complete post-image:
//!
//! ```text
//! prepare(&self,  brush, limits) -> HeightEditPlan   // reads, allocates the plan, mutates nothing
//! apply  (&mut self, plan)       -> HeightEditCommit // writes plan.after, keeps plan.before as undo
//! revert (&mut self, commit)     -> HeightEditRevert // writes commit.before back, bit for bit
//! ```
//!
//! Because `apply` copies the planned `after` values instead of re-evaluating the
//! brush, the preview cannot disagree with the commit: the two are the same
//! integers. Because the undo record is the exact `i64` pre-image of the written
//! window — not a delta — reverting is exact by construction, and the edited
//! quantized tile returns to the identical `i16` payload.
//!
//! # Dependency reach, and why a brick closure of radius one
//!
//! A heightfield tile's derived mesh reads sample `[x, z]` plus its four
//! `±1` neighbours when it recomputes a normal (the one-sample halo of
//! `SampleBounds::expanded`). Partition the sample grid into bricks of
//! [`HEIGHT_EDIT_BRICK_SAMPLES`] samples per axis, clamped at the far end, and let
//! `W(B)` and `H(B)` be a brick's own samples and its one-sample halo. A brick's
//! vertices and normals are a pure function of `W(B) ∪ H(B)`, so
//!
//! ```text
//! mesh(B) = f( samples in W(B) ∪ H(B) )
//! ```
//!
//! and a changed sample `s` can move `mesh(B)` only if `s ∈ W(B) ∪ H(B)`, i.e. only
//! if `B` is the brick containing `s` or a neighbour of it. That is why
//! [`HeightEditBrickLayout::plan`] dilates the dirty set by exactly one brick layer
//! (the symmetric 8-neighbourhood, clamped at the brick grid edge) instead of
//! iterating to a fixpoint: no brick depends on another brick, only on samples.
//! This is deliberately *one brick* where
//! [`crate::DcBrickStore`](crate::DcBrickStore) needs one brick layer of quads on
//! top: dual-contoured quads reach into the `+1` brick, heightfield normals do not.
//!
//! # Seams, collision LOD and navigation: who rebuilds what
//!
//! A face's tiles share sample rows of one continuous lattice, so an edit that
//! crosses a tile border inside a face writes the shared column in *both* tiles
//! from the same brush value — [`HeightfieldEditStore`] guarantees that, and
//! `smooth` additionally reads its halo through the lattice, not through the tile,
//! so both sides average the same neighbourhood. What this module cannot fix is
//! everything that is *not* a height sample:
//!
//! * a stroke that reaches a cube-face border has a neighbour on another face whose
//!   lattice origin is unrelated; brushes are confined to one face (see the
//!   boundaries below), so every such edge is reported as a
//!   [`HeightEditSeamRef`] carrying both [`crate::FaceEdge`]s and the exact
//!   `face_seam` neighbour pairing, for the seam owner to re-weld;
//! * collision LOD bands and the navigation lattice are tile-level consumers of the
//!   quantized tile, so [`HeightEditInvalidation`] names every tile whose `i16`
//!   payload actually changed, in `collision_tiles()` and `nav_tiles()`;
//! * the derived mesh is named per brick in `bricks()`.
//!
//! The rebuild itself is the owner's call, and the store hands the owner the exact
//! inputs: [`HeightEditCommit::snapshots`] returns the republished
//! [`crate::HeightfieldTile`] per changed tile, in `invalidation().tiles()` order,
//! so the mesh owner calls `HeightfieldMesh::update` from the new snapshot, the
//! collision owner calls `CollisionLodState::replace`, and the navigation owner
//! calls `NavRuntime::invalidate` then rebuilds. Nothing here silently keeps using
//! stale data: a tile is either republished (and named) or genuinely unchanged.
//!
//! # Budgets
//!
//! [`HeightEditLimits`] has four fail-closed dimensions — tiles, changed samples,
//! work units, bytes — and all four are decided before the store is mutated: tiles
//! and the byte/work upper bounds from pure window arithmetic, and the changed
//! sample count from a staged fill that is dropped wholesale on refusal. A refused
//! `prepare` leaves the store's [`HeightfieldEditStore::state_fingerprint`]
//! unchanged, and a refused `apply` is impossible because `apply` re-validates the
//! plan against the store's revision and the exact pre-image.
//!
//! # Boundaries
//!
//! * A store holds one cube face at one LOD level; the heightfield convention
//!   `samples_per_edge == 2^level + 1` and `lod == tile.level()` is therefore
//!   enforced per tile. Multi-level 2:1 seam morphing stays with `lod_seam` and
//!   `terrain_collision_lod`, which this module only marks.
//! * A brush never wraps onto the adjacent cube face; the footprint is clamped to
//!   the face and the discarded extent is reported
//!   ([`HeightEditPlan::requested_footprint`] vs [`HeightEditPlan::clipped_footprint`]).
//! * Heights are clamped to the lattice's millimetre range and every clipped
//!   millimetre is reported, never silently truncated.
//! * Redo is not a stored inverse: repeating the same brush on the same base state
//!   is bit-identical, so a redo is a re-prepare.
//!
//! See `docs/heightfield_edit_design_zh.md` for the worked contract and the record.

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;

use crate::face_seam::face_seam_neighbor;
use crate::{
    BakeLimits, CubeFace, FaceEdge, HeightfieldImportError, HeightfieldSpec, HeightfieldTile,
    RepresentationError, TileEdge, TileKey, MAX_TILE_LEVEL,
};

/// Revision of the brush, plan, commit and revert contract.
pub const HEIGHT_EDIT_VERSION: u32 = 1;

/// One in Q16 brush weight, i.e. a weight that applies an operation verbatim.
pub const HEIGHT_EDIT_WEIGHT_ONE: u32 = 1 << 16;

/// Default brick edge, in samples, of the incremental rebuild closure.
///
/// Eight keeps a brick's halo at 25% of its payload and makes a brush stroke
/// invalidate one or two bricks per touched tile.
pub const HEIGHT_EDIT_BRICK_SAMPLES: u32 = 8;

/// Default undo capacity of a store, in bytes, before a plan reports itself as
/// not revertible.
pub const HEIGHT_EDIT_DEFAULT_UNDO_BYTES: usize = 64 * 1024 * 1024;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// An inclusive rectangle of sample indices inside one tile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HeightEditSampleWindow {
    min: [u32; 2],
    max: [u32; 2],
}

impl HeightEditSampleWindow {
    /// Creates an inclusive window, or `None` when `min` exceeds `max`.
    pub const fn new(min: [u32; 2], max: [u32; 2]) -> Option<Self> {
        if min[0] > max[0] || min[1] > max[1] {
            return None;
        }
        Some(Self { min, max })
    }

    /// Inclusive lower sample index.
    pub const fn min(self) -> [u32; 2] {
        self.min
    }

    /// Inclusive upper sample index.
    pub const fn max(self) -> [u32; 2] {
        self.max
    }

    /// Number of samples in the window.
    pub fn count(self) -> Result<usize, HeightEditError> {
        let width = u64::from(self.max[0] - self.min[0] + 1);
        let height = u64::from(self.max[1] - self.min[1] + 1);
        usize::try_from(
            width
                .checked_mul(height)
                .ok_or(HeightEditError::SizeOverflow)?,
        )
        .map_err(|_| HeightEditError::SizeOverflow)
    }

    /// Whether an index falls inside the window.
    pub const fn contains(self, index: [u32; 2]) -> bool {
        index[0] >= self.min[0]
            && index[0] <= self.max[0]
            && index[1] >= self.min[1]
            && index[1] <= self.max[1]
    }

    /// Grows the window by one sample per axis, clamped to `0..=side`.
    pub fn expanded(self, side: u32) -> Self {
        Self {
            min: [self.min[0].saturating_sub(1), self.min[1].saturating_sub(1)],
            max: [
                self.max[0].saturating_add(1).min(side),
                self.max[1].saturating_add(1).min(side),
            ],
        }
    }
}

/// An inclusive planar rectangle in face-local millimetres.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HeightEditFootprint {
    /// Inclusive lower corner.
    pub min_mm: [i64; 2],
    /// Inclusive upper corner.
    pub max_mm: [i64; 2],
}

impl HeightEditFootprint {
    /// Creates a footprint, or `None` when an axis is inverted.
    pub const fn new(min_mm: [i64; 2], max_mm: [i64; 2]) -> Option<Self> {
        if min_mm[0] > max_mm[0] || min_mm[1] > max_mm[1] {
            return None;
        }
        Some(Self { min_mm, max_mm })
    }

    /// Whether a millimetre position falls inside the footprint.
    pub const fn contains(self, position_mm: [i64; 2]) -> bool {
        position_mm[0] >= self.min_mm[0]
            && position_mm[0] <= self.max_mm[0]
            && position_mm[1] >= self.min_mm[1]
            && position_mm[1] <= self.max_mm[1]
    }

    /// Intersection of two footprints, or `None` when they are disjoint.
    pub fn intersect(self, other: Self) -> Option<Self> {
        let min_mm = [
            self.min_mm[0].max(other.min_mm[0]),
            self.min_mm[1].max(other.min_mm[1]),
        ];
        let max_mm = [
            self.max_mm[0].min(other.max_mm[0]),
            self.max_mm[1].min(other.max_mm[1]),
        ];
        Self::new(min_mm, max_mm)
    }

    /// Millimetre extent of each axis, as an unsigned area-preserving pair.
    pub fn extent_mm(self) -> Result<[u64; 2], HeightEditError> {
        let width = u64::try_from(i128::from(self.max_mm[0]) - i128::from(self.min_mm[0]))
            .map_err(|_| HeightEditError::CoordinateOverflow)?;
        let height = u64::try_from(i128::from(self.max_mm[1]) - i128::from(self.min_mm[1]))
            .map_err(|_| HeightEditError::CoordinateOverflow)?;
        Ok([width, height])
    }
}

/// Integer falloff curve of a disc brush.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HeightEditFalloff {
    /// Full weight everywhere inside the radius, zero outside.
    Binary,
    /// Linear ramp from full weight at the centre to zero at the rim.
    Linear,
    /// `t²(3 - 2t)` smoothstep ramp, evaluated in Q16 integer arithmetic.
    Smooth,
}

impl HeightEditFalloff {
    /// Weight the brush applies at `distance_mm` from the centre.
    ///
    /// `Binary` includes the rim; the ramps reach zero there, so the outermost
    /// ring of a ramped disc is not modified. All arithmetic is exact integer
    /// arithmetic in Q16, so the weight is identical on every target.
    pub fn weight_q16(self, distance_mm: i64, radius_mm: u32) -> u32 {
        let radius = i128::from(radius_mm);
        let distance = i128::from(distance_mm);
        if radius <= 0 || distance < 0 {
            return 0;
        }
        match self {
            Self::Binary => {
                if distance <= radius {
                    HEIGHT_EDIT_WEIGHT_ONE
                } else {
                    0
                }
            }
            Self::Linear | Self::Smooth => {
                if distance >= radius {
                    return 0;
                }
                let one = i128::from(HEIGHT_EDIT_WEIGHT_ONE);
                let ramp = (radius - distance) * one / radius;
                if self == Self::Linear {
                    q16_saturate(ramp)
                } else {
                    let eased = ramp * ramp * (3 * one - 2 * ramp) / (one * one);
                    q16_saturate(eased)
                }
            }
        }
    }
}

/// Shape of one brush stroke, in face-local millimetres.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HeightEditShape {
    /// A disc of `radius_mm` around `center_mm` with an integer falloff curve.
    Disc {
        /// Stroke centre.
        center_mm: [i64; 2],
        /// Stroke radius; must be at least one millimetre.
        radius_mm: u32,
        /// Weight curve between the centre and the rim.
        falloff: HeightEditFalloff,
    },
    /// An axis-aligned rectangle; every sample inside gets full weight.
    Rect {
        /// Inclusive lower corner.
        min_mm: [i64; 2],
        /// Inclusive upper corner.
        max_mm: [i64; 2],
    },
}

impl HeightEditShape {
    /// A conservative bounding footprint of the shape.
    pub fn footprint(self) -> Result<HeightEditFootprint, HeightEditError> {
        match self {
            Self::Disc {
                center_mm,
                radius_mm,
                ..
            } => {
                if radius_mm == 0 {
                    return Err(HeightEditError::InvalidBrush);
                }
                let radius = i64::from(radius_mm);
                let min_mm = [
                    center_mm[0]
                        .checked_sub(radius)
                        .ok_or(HeightEditError::CoordinateOverflow)?,
                    center_mm[1]
                        .checked_sub(radius)
                        .ok_or(HeightEditError::CoordinateOverflow)?,
                ];
                let max_mm = [
                    center_mm[0]
                        .checked_add(radius)
                        .ok_or(HeightEditError::CoordinateOverflow)?,
                    center_mm[1]
                        .checked_add(radius)
                        .ok_or(HeightEditError::CoordinateOverflow)?,
                ];
                HeightEditFootprint::new(min_mm, max_mm).ok_or(HeightEditError::InvalidBrush)
            }
            Self::Rect { min_mm, max_mm } => {
                HeightEditFootprint::new(min_mm, max_mm).ok_or(HeightEditError::InvalidBrush)
            }
        }
    }

    /// Brush weight at one millimetre position.
    pub fn weight_q16(self, position_mm: [i64; 2]) -> Result<u32, HeightEditError> {
        match self {
            Self::Disc {
                center_mm,
                radius_mm,
                falloff,
            } => {
                let dx = i128::from(position_mm[0]) - i128::from(center_mm[0]);
                let dz = i128::from(position_mm[1]) - i128::from(center_mm[1]);
                let squared = dx * dx + dz * dz;
                let limit = i128::from(radius_mm) * i128::from(radius_mm);
                if squared > limit {
                    return Ok(0);
                }
                let distance = i64::try_from(isqrt_u128(
                    u128::try_from(squared).map_err(|_| HeightEditError::CoordinateOverflow)?,
                ))
                .map_err(|_| HeightEditError::CoordinateOverflow)?;
                Ok(falloff.weight_q16(distance, radius_mm))
            }
            Self::Rect { min_mm, max_mm } => {
                let footprint = HeightEditFootprint::new(min_mm, max_mm)
                    .ok_or(HeightEditError::InvalidBrush)?;
                Ok(if footprint.contains(position_mm) {
                    HEIGHT_EDIT_WEIGHT_ONE
                } else {
                    0
                })
            }
        }
    }

    /// The falloff curve this shape applies inside its footprint.
    pub const fn falloff(self) -> HeightEditFalloff {
        match self {
            Self::Disc { falloff, .. } => falloff,
            Self::Rect { .. } => HeightEditFalloff::Binary,
        }
    }
}

/// The elevation operation a brush applies to the samples it covers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HeightEditOp {
    /// Adds `delta_mm * weight` to the sample.
    Raise {
        /// Non-negative displacement in millimetres.
        delta_mm: i64,
    },
    /// Subtracts `delta_mm * weight` from the sample.
    Lower {
        /// Non-negative displacement in millimetres.
        delta_mm: i64,
    },
    /// Moves the sample toward the average of its eight lattice neighbours.
    Smooth {
        /// Multiplier on the falloff weight; `HEIGHT_EDIT_WEIGHT_ONE` is full.
        strength_q16: u32,
    },
    /// Moves the sample toward `target_mm` by the falloff weight.
    Flatten {
        /// Elevation the stroke tends to.
        target_mm: i64,
    },
    /// Writes `height_mm` verbatim to every covered sample; the falloff only
    /// decides the footprint, not the transplanted value.
    SetHeight {
        /// Elevation written to the footprint.
        height_mm: i64,
    },
}

impl HeightEditOp {
    /// Whether the operation reads a one-sample neighbourhood.
    pub const fn needs_neighbourhood(self) -> bool {
        matches!(self, Self::Smooth { .. })
    }

    /// The operation's own strength, independent of the falloff weight.
    pub const fn strength_q16(self) -> u32 {
        match self {
            Self::Smooth { strength_q16 } => strength_q16,
            Self::Raise { .. }
            | Self::Lower { .. }
            | Self::Flatten { .. }
            | Self::SetHeight { .. } => HEIGHT_EDIT_WEIGHT_ONE,
        }
    }
}

/// One validated brush stroke.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HeightEditBrush {
    shape: HeightEditShape,
    op: HeightEditOp,
}

impl HeightEditBrush {
    /// Validates and pairs a shape with an operation.
    pub fn new(shape: HeightEditShape, op: HeightEditOp) -> Result<Self, HeightEditError> {
        shape.footprint()?;
        match op {
            HeightEditOp::Raise { delta_mm } | HeightEditOp::Lower { delta_mm } => {
                if delta_mm <= 0 {
                    return Err(HeightEditError::InvalidBrush);
                }
            }
            HeightEditOp::Smooth { strength_q16 } => {
                if strength_q16 == 0 || strength_q16 > HEIGHT_EDIT_WEIGHT_ONE {
                    return Err(HeightEditError::InvalidBrush);
                }
            }
            HeightEditOp::Flatten { .. } | HeightEditOp::SetHeight { .. } => {}
        }
        Ok(Self { shape, op })
    }

    /// The stroke shape.
    pub const fn shape(self) -> HeightEditShape {
        self.shape
    }

    /// The operation the stroke applies.
    pub const fn op(self) -> HeightEditOp {
        self.op
    }

    /// A conservative bounding footprint of the stroke.
    pub fn footprint(self) -> Result<HeightEditFootprint, HeightEditError> {
        self.shape.footprint()
    }

    /// Brush weight at one millimetre position.
    pub fn weight_q16(self, position_mm: [i64; 2]) -> Result<u32, HeightEditError> {
        self.shape.weight_q16(position_mm)
    }
}

/// Fail-closed admission limits of one brush transaction.
///
/// All four dimensions are checked before the store is mutated; `max_samples`
/// counts *changed* samples and is therefore re-checked after the staged fill,
/// which is dropped wholesale when it refuses.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HeightEditLimits {
    /// Maximum affected tiles.
    pub max_tiles: usize,
    /// Maximum samples whose value actually changes.
    pub max_samples: usize,
    /// Maximum deterministic traversal units of the staged rebuild.
    pub max_work_units: usize,
    /// Maximum logical peak payload of the plan and the staged rebuild.
    pub max_bytes: usize,
}

impl HeightEditLimits {
    /// Creates an admission limit.
    pub const fn new(
        max_tiles: usize,
        max_samples: usize,
        max_work_units: usize,
        max_bytes: usize,
    ) -> Self {
        Self {
            max_tiles,
            max_samples,
            max_work_units,
            max_bytes,
        }
    }
}

/// One absolute elevation written at one tile-local lattice sample.
///
/// A write batch is the second, non-brush way into the same transaction. The
/// caller owns every post-image, so the store only stages, prices, validates and
/// reports what the batch invalidates. Batches arrive strictly sorted by
/// `(tile, z, x)`, which is also the order the staging pass walks a tile window
/// in, so the merge needs one forward cursor per tile instead of a lookup table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HeightEditSampleWrite {
    tile: TileKey,
    index: [u32; 2],
    height_mm: i64,
}

impl HeightEditSampleWrite {
    /// Creates one write.
    ///
    /// Ordering, index range and elevation range are checked by
    /// [`HeightfieldEditStore::prepare_sample_writes`], because only the store
    /// knows the lattice and the tile it belongs to.
    pub const fn new(tile: TileKey, index: [u32; 2], height_mm: i64) -> Self {
        Self {
            tile,
            index,
            height_mm,
        }
    }

    /// The tile whose window receives the sample.
    pub const fn tile(self) -> TileKey {
        self.tile
    }

    /// The tile-local `[x, z]` sample index.
    pub const fn index(self) -> [u32; 2] {
        self.index
    }

    /// The absolute elevation to write, in millimetres.
    pub const fn height_mm(self) -> i64 {
        self.height_mm
    }
}

/// Which post-image rule a planned window uses.
#[derive(Clone, Copy)]
enum HeightEditTileSource<'a> {
    /// Re-evaluate the brush at every window sample.
    Brush(&'a HeightEditBrush),
    /// Take the absolute elevation from this tile's sorted run of writes.
    Writes(&'a [HeightEditSampleWrite]),
}

/// Work and payload accounting of one brush transaction.
///
/// `work_units` and `peak_bytes` are the *pre-check upper bounds* the limits were
/// compared against, so a caller can reason about a refusal: every affected tile is
/// charged a full quantized rebuild because a republished tile is a whole-tile
/// object.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HeightEditStats {
    /// Affected tiles.
    pub tiles: usize,
    /// Samples inside the per-tile write windows.
    pub written_samples: usize,
    /// Samples whose elevation actually changes.
    pub changed_samples: usize,
    /// Samples whose planned elevation was clamped to the height range.
    pub clamped_samples: usize,
    /// Total millimetres removed by that clamp, sign-preserving.
    pub clamped_mm_total: i128,
    /// Neighbourhood samples read by a `Smooth` stroke.
    pub smooth_reads: usize,
    /// Bricks in the incremental rebuild closure.
    pub rebuilt_bricks: usize,
    /// Deterministic traversal units charged against the limits.
    pub work_units: usize,
    /// Logical peak payload charged against the limits.
    pub peak_bytes: usize,
    /// Exact pre-image bytes the undo record needs.
    pub undo_bytes: usize,
}

/// One tile/brick pair of the incremental mesh rebuild closure.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct HeightEditBrickRef {
    tile: TileKey,
    brick: HeightEditBrickId,
}

impl HeightEditBrickRef {
    /// Pairs a tile with one of its bricks.
    pub const fn new(tile: TileKey, brick: HeightEditBrickId) -> Self {
        Self { tile, brick }
    }

    /// The owning tile.
    pub const fn tile(self) -> TileKey {
        self.tile
    }

    /// The brick inside that tile.
    pub const fn brick(self) -> HeightEditBrickId {
        self.brick
    }
}

/// A brick's coordinates on one tile's brick lattice.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct HeightEditBrickId {
    coords: [u32; 2],
}

impl HeightEditBrickId {
    /// Creates a brick identifier.
    pub const fn new(coords: [u32; 2]) -> Self {
        Self { coords }
    }

    /// The brick's coordinates.
    pub const fn coords(self) -> [u32; 2] {
        self.coords
    }
}

/// The brick partition of one tile's sample grid, and its dirty closure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HeightEditBrickLayout {
    samples_per_edge: u32,
    brick_samples: u32,
    dims: [u32; 2],
}

impl HeightEditBrickLayout {
    /// Partitions a `samples_per_edge` grid into bricks of `brick_samples`.
    pub fn new(samples_per_edge: u32, brick_samples: u32) -> Result<Self, HeightEditError> {
        if samples_per_edge < 2 || brick_samples < 2 {
            return Err(HeightEditError::InvalidBrickLayout);
        }
        let dims = samples_per_edge.div_ceil(brick_samples);
        Ok(Self {
            samples_per_edge,
            brick_samples,
            dims: [dims, dims],
        })
    }

    /// Samples along one tile edge.
    pub const fn samples_per_edge(self) -> u32 {
        self.samples_per_edge
    }

    /// Brick edge in samples.
    pub const fn brick_samples(self) -> u32 {
        self.brick_samples
    }

    /// Bricks along each axis.
    pub const fn dims(self) -> [u32; 2] {
        self.dims
    }

    /// Number of bricks in the layout.
    pub fn brick_count(self) -> Result<usize, HeightEditError> {
        let count = u64::from(self.dims[0])
            .checked_mul(u64::from(self.dims[1]))
            .ok_or(HeightEditError::SizeOverflow)?;
        usize::try_from(count).map_err(|_| HeightEditError::SizeOverflow)
    }

    /// The brick containing a sample index.
    pub fn brick_of_sample(self, index: [u32; 2]) -> Option<HeightEditBrickId> {
        let last = self.samples_per_edge - 1;
        if index[0] > last || index[1] > last {
            return None;
        }
        Some(HeightEditBrickId::new([
            index[0] / self.brick_samples,
            index[1] / self.brick_samples,
        ]))
    }

    /// A brick's own sample window, clamped at the far end of the grid.
    pub fn sample_window(self, brick: HeightEditBrickId) -> Option<HeightEditSampleWindow> {
        let coords = brick.coords();
        if coords[0] >= self.dims[0] || coords[1] >= self.dims[1] {
            return None;
        }
        let last = self.samples_per_edge - 1;
        let min = [
            coords[0].checked_mul(self.brick_samples)?,
            coords[1].checked_mul(self.brick_samples)?,
        ];
        let max = [
            min[0].saturating_add(self.brick_samples - 1).min(last),
            min[1].saturating_add(self.brick_samples - 1).min(last),
        ];
        HeightEditSampleWindow::new(min, max)
    }

    /// The window a brick's outputs read: its own samples plus the one-sample halo.
    pub fn read_window(self, brick: HeightEditBrickId) -> Option<HeightEditSampleWindow> {
        self.sample_window(brick)
            .map(|window| window.expanded(self.samples_per_edge - 1))
    }

    /// Every brick of the layout, in coordinate order.
    pub fn all_bricks(self) -> Result<Vec<HeightEditBrickId>, HeightEditError> {
        let count = self.brick_count()?;
        let mut bricks = reserve(count)?;
        for y in 0..self.dims[1] {
            for x in 0..self.dims[0] {
                bricks.push(HeightEditBrickId::new([x, y]));
            }
        }
        Ok(bricks)
    }

    /// Widens a dirty report into the one-layer re-extraction closure.
    ///
    /// The result is a pure function of the *set* of dirty bricks: it is validated,
    /// sorted, deduplicated, dilated by the symmetric 8-neighbourhood, and sorted
    /// again, so two callers passing the same bricks in different orders get the
    /// same plan.
    pub fn plan(self, dirty: &[HeightEditBrickId]) -> Result<HeightEditBrickPlan, HeightEditError> {
        let mut sorted = reserve(dirty.len())?;
        for brick in dirty {
            let coords = brick.coords();
            if coords[0] >= self.dims[0] || coords[1] >= self.dims[1] {
                return Err(HeightEditError::UnknownBrick);
            }
            sorted.push(*brick);
        }
        sorted.sort_unstable();
        sorted.dedup();
        let mut rebuild = reserve(sorted.len().saturating_mul(9))?;
        for brick in &sorted {
            let coords = brick.coords();
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let x = i64::from(coords[0]) + dx;
                    let y = i64::from(coords[1]) + dy;
                    if x < 0
                        || y < 0
                        || x >= i64::from(self.dims[0])
                        || y >= i64::from(self.dims[1])
                    {
                        continue;
                    }
                    rebuild.push(HeightEditBrickId::new([x as u32, y as u32]));
                }
            }
        }
        rebuild.sort_unstable();
        rebuild.dedup();
        Ok(HeightEditBrickPlan {
            layout: self,
            dirty: sorted,
            rebuild,
        })
    }
}

/// A dirty brick report widened to its re-extraction closure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HeightEditBrickPlan {
    layout: HeightEditBrickLayout,
    dirty: Vec<HeightEditBrickId>,
    rebuild: Vec<HeightEditBrickId>,
}

impl HeightEditBrickPlan {
    /// The layout this plan belongs to.
    pub const fn layout(&self) -> HeightEditBrickLayout {
        self.layout
    }

    /// The bricks that were reported dirty, sorted.
    pub fn dirty(&self) -> &[HeightEditBrickId] {
        &self.dirty
    }

    /// The bricks that must be re-extracted, sorted: dirty plus one layer.
    pub fn rebuild(&self) -> &[HeightEditBrickId] {
        &self.rebuild
    }

    /// Number of re-extracted bricks.
    pub fn rebuild_count(&self) -> usize {
        self.rebuild.len()
    }

    /// Number of bricks retained unchanged.
    pub fn retained_count(&self) -> Result<usize, HeightEditError> {
        let total = self.layout.brick_count()?;
        Ok(total.saturating_sub(self.rebuild.len()))
    }

    /// Whether a brick is in the re-extraction closure.
    pub fn is_rebuilt(&self, brick: HeightEditBrickId) -> bool {
        self.rebuild.binary_search(&brick).is_ok()
    }
}

/// One tile edge whose shared samples a stroke wrote, with its seam pairing.
///
/// Within a face both sides of the edge are written from the same brush value, so
/// the report is a consistency witness ([`Self::neighbor_face_edge`] is `None`).
/// Across a cube-face border the brush stops at the face and the other side is the
/// seam owner's job, so the exact [`FaceEdge`] pair is supplied.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HeightEditSeamRef {
    tile: TileKey,
    edge: TileEdge,
    neighbor_tile: TileKey,
    neighbor_edge: TileEdge,
    neighbor_in_store: bool,
    shared_samples: usize,
    lod: u8,
}

impl HeightEditSeamRef {
    /// The tile whose border the stroke reached.
    pub const fn tile(self) -> TileKey {
        self.tile
    }

    /// The reached edge of that tile.
    pub const fn edge(self) -> TileEdge {
        self.edge
    }

    /// The neighbour across that edge.
    pub const fn neighbor_tile(self) -> TileKey {
        self.neighbor_tile
    }

    /// The neighbour's coincident edge.
    pub const fn neighbor_edge(self) -> TileEdge {
        self.neighbor_edge
    }

    /// Whether the neighbour lives on another cube face.
    pub const fn cross_face(self) -> bool {
        self.neighbor_tile.face().index() != self.tile.face().index()
    }

    /// Whether the neighbour tile is loaded in this store.
    pub const fn neighbor_in_store(self) -> bool {
        self.neighbor_in_store
    }

    /// How many samples of the write window lie on the shared edge.
    pub const fn shared_samples(self) -> usize {
        self.shared_samples
    }

    /// The LOD level of both sides.
    pub const fn lod(self) -> u8 {
        self.lod
    }

    /// The seam-owner handle of this edge, when it is a cube-face border.
    pub fn source_face_edge(self) -> Option<FaceEdge> {
        if self.cross_face() {
            Some(FaceEdge::new(self.tile.face(), self.edge))
        } else {
            None
        }
    }

    /// The neighbour's seam-owner handle, when this is a cube-face border.
    pub fn neighbor_face_edge(self) -> Option<FaceEdge> {
        self.source_face_edge()
            .map(|source| face_seam_neighbor(source).face_edge())
    }
}

/// Everything a stroke invalidates outside the heightfield store itself.
///
/// The store republishes the tiles it names and hands out the new snapshots; every
/// other entry names the owner that must rebuild. Empty lists mean "genuinely
/// unchanged", never "assume it is fine".
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct HeightEditInvalidation {
    tiles: Vec<TileKey>,
    bricks: Vec<HeightEditBrickRef>,
    seams: Vec<HeightEditSeamRef>,
    collision_tiles: Vec<TileKey>,
    nav_tiles: Vec<TileKey>,
}

impl HeightEditInvalidation {
    /// Tiles whose quantized payload changed and must be republished, sorted.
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

    /// Tiles whose collision LOD representation and bands are stale, sorted.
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

    /// Whether any touched edge crosses a cube-face border.
    pub fn crosses_faces(&self) -> bool {
        self.seams.iter().any(|seam| seam.cross_face())
    }

    /// Whether a seam touches an edge whose neighbour tile is not loaded.
    pub fn has_unloaded_neighbor(&self) -> bool {
        self.seams.iter().any(|seam| !seam.neighbor_in_store())
    }
}

/// The planned change of one tile: the exact pre-image and post-image of a window.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HeightEditTilePlan {
    tile: TileKey,
    write: HeightEditSampleWindow,
    before: Vec<i64>,
    after: Vec<i64>,
    changed_samples: usize,
    clamped_samples: usize,
    clamped_mm_total: i128,
    max_abs_delta_mm: i64,
    snapshot_changed: bool,
}

impl HeightEditTilePlan {
    /// The tile this window belongs to.
    pub const fn tile(&self) -> TileKey {
        self.tile
    }

    /// The inclusive sample window that `apply` writes, in `z * side + x` order.
    pub const fn write(&self) -> HeightEditSampleWindow {
        self.write
    }

    /// The exact pre-image of the window, in `z * side + x` order.
    pub fn before(&self) -> &[i64] {
        &self.before
    }

    /// The exact post-image of the window, in `z * side + x` order.
    pub fn after(&self) -> &[i64] {
        &self.after
    }

    /// Samples of the window whose elevation changes.
    pub const fn changed_samples(&self) -> usize {
        self.changed_samples
    }

    /// Samples of the window whose planned elevation was clamped.
    pub const fn clamped_samples(&self) -> usize {
        self.clamped_samples
    }

    /// Total millimetres removed by the clamp, sign-preserving.
    pub const fn clamped_mm_total(&self) -> i128 {
        self.clamped_mm_total
    }

    /// Largest absolute elevation change in the window.
    pub const fn max_abs_delta_mm(&self) -> i64 {
        self.max_abs_delta_mm
    }

    /// Whether the republished `i16` payload differs from the current one.
    ///
    /// A stroke finer than one quantized step changes millimetres without changing
    /// a single encoded sample; such a tile is not republished and invalidates
    /// nothing downstream.
    pub const fn snapshot_changed(&self) -> bool {
        self.snapshot_changed
    }
}

/// A pure, fully costed preview of one brush stroke.
///
/// Producing a plan reads the store and allocates the plan; it never mutates. The
/// plan owns both the pre-image and the post-image, so [`HeightfieldEditStore::apply`]
/// cannot disagree with it and the same object is the undo record.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HeightEditPlan {
    lattice: HeightEditLattice,
    base_revision: u64,
    requested: HeightEditFootprint,
    clipped: HeightEditFootprint,
    tiles: Vec<HeightEditTilePlan>,
    stats: HeightEditStats,
    invalidation: HeightEditInvalidation,
    revertible: bool,
    undo_budget_bytes: usize,
}

impl HeightEditPlan {
    /// The lattice the plan was prepared on.
    pub const fn lattice(&self) -> HeightEditLattice {
        self.lattice
    }

    /// The store revision the plan was prepared against.
    pub const fn base_revision(&self) -> u64 {
        self.base_revision
    }

    /// The stroke's requested footprint.
    pub const fn requested_footprint(&self) -> HeightEditFootprint {
        self.requested
    }

    /// The footprint after clamping to the face.
    pub const fn clipped_footprint(&self) -> HeightEditFootprint {
        self.clipped
    }

    /// Whether the face clamp discarded part of the requested footprint.
    ///
    /// The discarded extent is exactly `requested - clipped`; it is reported rather
    /// than silently dropped.
    pub const fn was_clipped(&self) -> bool {
        !footprint_eq(self.requested, self.clipped)
    }

    /// Per-tile planned windows, sorted by tile.
    pub fn tiles(&self) -> &[HeightEditTilePlan] {
        &self.tiles
    }

    /// Affected tile count.
    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// Work and payload accounting.
    pub const fn stats(&self) -> HeightEditStats {
        self.stats
    }

    /// Downstream invalidation report.
    pub const fn invalidation(&self) -> &HeightEditInvalidation {
        &self.invalidation
    }

    /// Whether [`HeightfieldEditStore::apply`] would accept this plan.
    ///
    /// This is the preview-time answer to "can this stroke be undone": the exact
    /// pre-image of every written window must fit the store's undo budget.
    pub const fn is_revertible(&self) -> bool {
        self.revertible
    }

    /// Exact pre-image bytes this plan reserves for undo.
    pub const fn undo_bytes(&self) -> usize {
        self.stats.undo_bytes
    }

    /// Undo capacity of the store the plan was prepared on.
    pub const fn undo_budget_bytes(&self) -> usize {
        self.undo_budget_bytes
    }
}

/// A committed stroke, and the undo record for it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HeightEditCommit {
    plan: HeightEditPlan,
    previous_revision: u64,
    revision: u64,
    snapshots: Vec<Arc<HeightfieldTile>>,
}

impl HeightEditCommit {
    /// The plan that was committed.
    pub const fn plan(&self) -> &HeightEditPlan {
        &self.plan
    }

    /// The store revision before the commit.
    pub const fn previous_revision(&self) -> u64 {
        self.previous_revision
    }

    /// The store revision after the commit.
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Work and payload accounting of the committed stroke.
    pub const fn stats(&self) -> HeightEditStats {
        self.plan.stats
    }

    /// What the commit invalidated downstream.
    pub const fn invalidation(&self) -> &HeightEditInvalidation {
        &self.plan.invalidation
    }

    /// The republished snapshots, in `invalidation().tiles()` order.
    ///
    /// The mesh, seam, collision and navigation owners rebuild from these; the store
    /// itself has already published them.
    pub fn snapshots(&self) -> &[Arc<HeightfieldTile>] {
        &self.snapshots
    }

    /// Exact pre-image bytes this commit retains for undo.
    pub const fn undo_bytes(&self) -> usize {
        self.plan.stats.undo_bytes
    }
}

/// The result of reverting a commit.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HeightEditRevert {
    revision: u64,
    snapshots: Vec<Arc<HeightfieldTile>>,
    invalidation: HeightEditInvalidation,
    restored_samples: usize,
}

impl HeightEditRevert {
    /// The store revision after the revert.
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// The republished snapshots after the revert, in invalidation order.
    pub fn snapshots(&self) -> &[Arc<HeightfieldTile>] {
        &self.snapshots
    }

    /// What the revert invalidated downstream.
    pub const fn invalidation(&self) -> &HeightEditInvalidation {
        &self.invalidation
    }

    /// Samples the revert rewrote.
    pub const fn restored_samples(&self) -> usize {
        self.restored_samples
    }
}

/// The face-local lattice an editing store owns.
///
/// Millimetre position of global sample `(gx, gz)` on the face is
/// `origin_mm + (gx, gz) * spacing_mm`, with `gx` in `0..=side²`; tile `(x, y)`
/// owns global samples `x * side ..= (x + 1) * side`, so two neighbouring tiles
/// share one sample column and the store can write both sides of a border from the
/// same brush value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HeightEditLattice {
    face: CubeFace,
    level: u8,
    spacing_mm: u32,
    origin_mm: [i64; 2],
    height_range_mm: [i64; 2],
}

impl HeightEditLattice {
    /// Creates a lattice for one cube face and one LOD level.
    pub fn new(
        face: CubeFace,
        level: u8,
        spacing_mm: u32,
        origin_mm: [i64; 2],
        height_range_mm: [i64; 2],
    ) -> Result<Self, HeightEditError> {
        if level > MAX_TILE_LEVEL {
            return Err(HeightEditError::InvalidLevel);
        }
        if spacing_mm == 0 {
            return Err(HeightEditError::InvalidSpacing);
        }
        if height_range_mm[0] > height_range_mm[1] {
            return Err(HeightEditError::InvalidHeightRange);
        }
        Ok(Self {
            face,
            level,
            spacing_mm,
            origin_mm,
            height_range_mm,
        })
    }

    /// The cube face the lattice edits.
    pub const fn face(self) -> CubeFace {
        self.face
    }

    /// The LOD level, which equals every tile's level and yields
    /// `samples_per_edge == 2^level + 1`.
    pub const fn level(self) -> u8 {
        self.level
    }

    /// Millimetres between adjacent samples.
    pub const fn spacing_mm(self) -> u32 {
        self.spacing_mm
    }

    /// Millimetre position of the face's sample `(0, 0)`.
    pub const fn origin_mm(self) -> [i64; 2] {
        self.origin_mm
    }

    /// Admissible elevation range.
    pub const fn height_range_mm(self) -> [i64; 2] {
        self.height_range_mm
    }

    /// Lowest admissible elevation.
    pub const fn min_height_mm(self) -> i64 {
        self.height_range_mm[0]
    }

    /// Highest admissible elevation.
    pub const fn max_height_mm(self) -> i64 {
        self.height_range_mm[1]
    }

    /// Tiles along one face axis, `2^level`.
    pub fn side_len(self) -> Result<u32, HeightEditError> {
        if self.level > MAX_TILE_LEVEL {
            return Err(HeightEditError::InvalidLevel);
        }
        1u32.checked_shl(u32::from(self.level))
            .ok_or(HeightEditError::InvalidLevel)
    }

    /// Samples along one tile axis, `2^level + 1`.
    pub fn samples_per_edge(self) -> Result<u32, HeightEditError> {
        self.side_len()?
            .checked_add(1)
            .ok_or(HeightEditError::SizeOverflow)
    }

    /// Millimetre extent of one tile on one axis.
    pub fn tile_extent_mm(self) -> Result<i64, HeightEditError> {
        i64::from(self.side_len()?)
            .checked_mul(i64::from(self.spacing_mm))
            .ok_or(HeightEditError::CoordinateOverflow)
    }

    /// Millimetre extent of the whole face on one axis.
    pub fn face_extent_mm(self) -> Result<i64, HeightEditError> {
        self.tile_extent_mm()?
            .checked_mul(i64::from(self.side_len()?))
            .ok_or(HeightEditError::CoordinateOverflow)
    }

    /// The face's planar footprint.
    pub fn face_footprint(self) -> Result<HeightEditFootprint, HeightEditError> {
        let extent = self.face_extent_mm()?;
        let max_mm = [
            self.origin_mm[0]
                .checked_add(extent)
                .ok_or(HeightEditError::CoordinateOverflow)?,
            self.origin_mm[1]
                .checked_add(extent)
                .ok_or(HeightEditError::CoordinateOverflow)?,
        ];
        HeightEditFootprint::new(self.origin_mm, max_mm).ok_or(HeightEditError::InvalidHeightRange)
    }

    /// Validates that a tile belongs to this lattice.
    pub fn validate_tile(self, tile: TileKey) -> Result<(), HeightEditError> {
        if tile.face().index() != self.face.index() {
            return Err(HeightEditError::TileFaceMismatch {
                tile,
                face: self.face,
            });
        }
        if tile.level() != self.level {
            return Err(HeightEditError::TileLevelMismatch {
                tile,
                level: self.level,
            });
        }
        Ok(())
    }

    /// Millimetre position of a tile's sample `(0, 0)`.
    pub fn tile_origin_mm(self, tile: TileKey) -> Result<[i64; 2], HeightEditError> {
        self.validate_tile(tile)?;
        let extent = self.tile_extent_mm()?;
        let x = i64::from(tile.x())
            .checked_mul(extent)
            .ok_or(HeightEditError::CoordinateOverflow)?;
        let y = i64::from(tile.y())
            .checked_mul(extent)
            .ok_or(HeightEditError::CoordinateOverflow)?;
        Ok([
            self.origin_mm[0]
                .checked_add(x)
                .ok_or(HeightEditError::CoordinateOverflow)?,
            self.origin_mm[1]
                .checked_add(y)
                .ok_or(HeightEditError::CoordinateOverflow)?,
        ])
    }

    /// Millimetre position of one tile-local sample.
    pub fn sample_position_mm(
        self,
        tile: TileKey,
        index: [u32; 2],
    ) -> Result<[i64; 2], HeightEditError> {
        let origin = self.tile_origin_mm(tile)?;
        let spacing = i64::from(self.spacing_mm);
        let x = i64::from(index[0])
            .checked_mul(spacing)
            .ok_or(HeightEditError::CoordinateOverflow)?;
        let y = i64::from(index[1])
            .checked_mul(spacing)
            .ok_or(HeightEditError::CoordinateOverflow)?;
        Ok([
            origin[0]
                .checked_add(x)
                .ok_or(HeightEditError::CoordinateOverflow)?,
            origin[1]
                .checked_add(y)
                .ok_or(HeightEditError::CoordinateOverflow)?,
        ])
    }
}

/// A brush-edit transaction over one cube face at one LOD level.
///
/// The store owns the authoritative integer-millimetre elevation of every loaded
/// tile plus the quantized [`HeightfieldTile`] derived from it. Heights are `i64`
/// millimetres rather than the tile's `i16` encoding because the undo record must
/// be the exact pre-image: re-deriving millimetres from an `i16` sample multiplies
/// by `height_scale_mm` and would make a revert approximate.
pub struct HeightfieldEditStore {
    lattice: HeightEditLattice,
    height_scale_mm: i64,
    spec: HeightfieldSpec,
    bake_limits: BakeLimits,
    tiles: BTreeMap<TileKey, HeightEditTileState>,
    revision: u64,
    undo_budget_bytes: usize,
}

impl HeightfieldEditStore {
    /// Creates an empty store for a lattice and a signed millimetre scale.
    pub fn new(lattice: HeightEditLattice, height_scale_mm: i64) -> Result<Self, HeightEditError> {
        let samples_per_edge = lattice.samples_per_edge()?;
        let spec = HeightfieldSpec::new(samples_per_edge, height_scale_mm)
            .map_err(HeightEditError::Representation)?;
        let grid = grid_len(samples_per_edge)?;
        let bake_limits = BakeLimits {
            max_samples: grid,
            max_bytes: grid
                .checked_mul(core::mem::size_of::<i16>())
                .ok_or(HeightEditError::SizeOverflow)?,
        };
        Ok(Self {
            lattice,
            height_scale_mm,
            spec,
            bake_limits,
            tiles: BTreeMap::new(),
            revision: 0,
            undo_budget_bytes: HEIGHT_EDIT_DEFAULT_UNDO_BYTES,
        })
    }

    /// Sets the exact-pre-image capacity a revertible plan must fit.
    pub fn set_undo_budget(&mut self, bytes: usize) {
        self.undo_budget_bytes = bytes;
    }

    /// The lattice this store edits.
    pub const fn lattice(&self) -> HeightEditLattice {
        self.lattice
    }

    /// The tile specification derived from the lattice.
    pub const fn spec(&self) -> HeightfieldSpec {
        self.spec
    }

    /// The signed millimetre scale of the quantized payload.
    pub const fn height_scale_mm(&self) -> i64 {
        self.height_scale_mm
    }

    /// The store revision, bumped once per committed edit.
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Loaded tiles, in tile order.
    pub fn tiles(&self) -> impl Iterator<Item = TileKey> + '_ {
        self.tiles.keys().copied()
    }

    /// Number of loaded tiles.
    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// Whether a tile is loaded.
    pub fn contains(&self, tile: TileKey) -> bool {
        self.tiles.contains_key(&tile)
    }

    /// The authoritative millimetre elevation grid of a tile.
    pub fn heights(&self, tile: TileKey) -> Option<&[i64]> {
        self.tiles.get(&tile).map(|state| state.heights.as_slice())
    }

    /// The republished quantized snapshot of a tile.
    pub fn snapshot(&self, tile: TileKey) -> Option<&Arc<HeightfieldTile>> {
        self.tiles.get(&tile).map(|state| &state.snapshot)
    }

    /// One authoritative elevation.
    pub fn height_mm(&self, tile: TileKey, index: [u32; 2]) -> Option<i64> {
        let state = self.tiles.get(&tile)?;
        let samples_per_edge = self.spec.samples_per_edge();
        if index[0] >= samples_per_edge || index[1] >= samples_per_edge {
            return None;
        }
        let offset = index_of(samples_per_edge, index[0], index[1]);
        state.heights.get(offset).copied()
    }

    /// A content fingerprint of the authoritative state, for determinism checks.
    pub fn state_fingerprint(&self) -> u64 {
        let mut hash = FNV_OFFSET;
        hash = fold_u64(hash, u64::from(self.lattice.face().index()));
        hash = fold_u64(hash, u64::from(self.lattice.level()));
        hash = fold_u64(hash, u64::from(self.lattice.spacing_mm()));
        hash = fold_u64(hash, self.lattice.origin_mm()[0] as u64);
        hash = fold_u64(hash, self.lattice.origin_mm()[1] as u64);
        hash = fold_u64(hash, self.revision);
        for (tile, state) in &self.tiles {
            hash = fold_u64(hash, u64::from(tile.face().index()));
            hash = fold_u64(hash, u64::from(tile.level()));
            hash = fold_u64(hash, u64::from(tile.x()));
            hash = fold_u64(hash, u64::from(tile.y()));
            for height in &state.heights {
                hash = fold_bytes(hash, &height.to_le_bytes());
            }
        }
        hash
    }

    /// Adopts an already-baked tile as the editing baseline.
    ///
    /// The decoded elevation is `sample * height_scale_mm`, which is exact, and
    /// quantizing it back reproduces the same sample, so adopting a tile and
    /// re-reading it is bit-preserving.
    pub fn adopt(
        &mut self,
        tile: &HeightfieldTile,
    ) -> Result<Arc<HeightfieldTile>, HeightEditError> {
        self.lattice.validate_tile(tile.tile())?;
        if tile.spec() != self.spec {
            return Err(HeightEditError::SpecMismatch);
        }
        let grid = grid_len(self.spec.samples_per_edge())?;
        if tile.samples().len() != grid {
            return Err(HeightEditError::GridSizeMismatch {
                expected: grid,
                actual: tile.samples().len(),
            });
        }
        let mut heights = reserve(grid)?;
        for sample in tile.samples() {
            heights.push(dequantize(*sample, self.height_scale_mm)?);
        }
        let snapshot = Arc::new(tile.clone());
        self.tiles.insert(
            tile.tile(),
            HeightEditTileState {
                heights,
                snapshot: Arc::clone(&snapshot),
            },
        );
        Ok(snapshot)
    }

    /// Loads a tile from an authoritative millimetre grid.
    ///
    /// This is the canonical "rebuild from scratch at the same elevation" entry:
    /// the payload is derived from the grid with the bake kernel's rounding rule.
    pub fn insert_heights(
        &mut self,
        tile: TileKey,
        heights: &[i64],
    ) -> Result<Arc<HeightfieldTile>, HeightEditError> {
        self.lattice.validate_tile(tile)?;
        let grid = grid_len(self.spec.samples_per_edge())?;
        if heights.len() != grid {
            return Err(HeightEditError::GridSizeMismatch {
                expected: grid,
                actual: heights.len(),
            });
        }
        let previous = self.tiles.get(&tile).map(|state| state.snapshot.revision());
        let revision = match previous {
            Some(current) => current
                .checked_add(1)
                .ok_or(HeightEditError::RevisionExhausted)?,
            None => 0,
        };
        let snapshot = self.quantize(tile, heights, revision)?;
        let mut owned = reserve(grid)?;
        owned.extend_from_slice(heights);
        self.tiles.insert(
            tile,
            HeightEditTileState {
                heights: owned,
                snapshot: Arc::clone(&snapshot),
            },
        );
        Ok(snapshot)
    }

    /// The tiles a stroke's clipped footprint covers, sorted, without checking
    /// whether they are loaded.
    pub fn affected_tiles(
        &self,
        brush: &HeightEditBrush,
        max_tiles: usize,
    ) -> Result<Vec<TileKey>, HeightEditError> {
        let footprint = self.clipped_footprint(brush)?;
        let windows = self.tile_windows(footprint, max_tiles)?;
        let mut tiles = reserve(windows.len())?;
        for (tile, _) in windows {
            tiles.push(tile);
        }
        Ok(tiles)
    }

    /// Prepares a stroke without mutating anything.
    pub fn prepare(
        &self,
        brush: &HeightEditBrush,
        limits: HeightEditLimits,
    ) -> Result<HeightEditPlan, HeightEditError> {
        let requested = brush.footprint()?;
        let clipped = self.clipped_footprint(brush)?;
        let windows = self.tile_windows(clipped, limits.max_tiles)?;
        if windows.is_empty() {
            return Err(HeightEditError::EmptyFootprint);
        }
        let samples_per_edge = self.spec.samples_per_edge();
        let side = self.lattice.side_len()?;
        let grid = grid_len(samples_per_edge)?;

        // Pass 1: cost the stroke from window arithmetic only, without allocating
        // the per-sample payload.
        let mut written = 0usize;
        let mut reads = 0usize;
        for (_, window) in &windows {
            written = written
                .checked_add(window.count()?)
                .ok_or(HeightEditError::SizeOverflow)?;
            if brush.op().needs_neighbourhood() {
                reads = reads
                    .checked_add(window.expanded(side).count()?)
                    .ok_or(HeightEditError::SizeOverflow)?;
            }
        }
        let tile_count = windows.len();
        let rebuilt_samples = grid
            .checked_mul(tile_count)
            .ok_or(HeightEditError::SizeOverflow)?;
        let work_units = written
            .checked_mul(3)
            .ok_or(HeightEditError::SizeOverflow)?
            .checked_add(reads.checked_mul(2).ok_or(HeightEditError::SizeOverflow)?)
            .ok_or(HeightEditError::SizeOverflow)?
            .checked_add(rebuilt_samples)
            .ok_or(HeightEditError::SizeOverflow)?;
        let peak_bytes = written
            .checked_mul(2 * core::mem::size_of::<i64>())
            .ok_or(HeightEditError::SizeOverflow)?
            .checked_add(
                rebuilt_samples
                    .checked_mul(core::mem::size_of::<i64>() + core::mem::size_of::<i16>())
                    .ok_or(HeightEditError::SizeOverflow)?,
            )
            .ok_or(HeightEditError::SizeOverflow)?
            .checked_add(
                tile_count
                    .checked_mul(64)
                    .ok_or(HeightEditError::SizeOverflow)?,
            )
            .ok_or(HeightEditError::SizeOverflow)?
            .checked_add(512)
            .ok_or(HeightEditError::SizeOverflow)?;
        if work_units > limits.max_work_units {
            return Err(HeightEditError::WorkLimit {
                work_units,
                limit: limits.max_work_units,
            });
        }
        if peak_bytes > limits.max_bytes {
            return Err(HeightEditError::ByteLimit {
                bytes: peak_bytes,
                limit: limits.max_bytes,
            });
        }
        let undo_bytes = written
            .checked_mul(core::mem::size_of::<i64>())
            .ok_or(HeightEditError::SizeOverflow)?
            .checked_add(
                tile_count
                    .checked_mul(32)
                    .ok_or(HeightEditError::SizeOverflow)?,
            )
            .ok_or(HeightEditError::SizeOverflow)?;

        // Pass 2: stage the exact pre-image and post-image of every window.
        let mut planned = reserve(tile_count)?;
        let mut changed = 0usize;
        let mut clamped_samples = 0usize;
        let mut clamped_mm_total = 0i128;
        for (tile, window) in &windows {
            let change = self.plan_tile(*tile, *window, HeightEditTileSource::Brush(brush))?;
            changed = changed
                .checked_add(change.changed_samples())
                .ok_or(HeightEditError::SizeOverflow)?;
            clamped_samples = clamped_samples
                .checked_add(change.clamped_samples())
                .ok_or(HeightEditError::SizeOverflow)?;
            clamped_mm_total += change.clamped_mm_total();
            planned.push(change);
        }
        if changed > limits.max_samples {
            return Err(HeightEditError::SampleLimit {
                samples: changed,
                limit: limits.max_samples,
            });
        }

        // Pass 3: derive the invalidation report from the staged tiles.
        let invalidation = self.invalidation(&planned, samples_per_edge)?;
        let stats = HeightEditStats {
            tiles: tile_count,
            written_samples: written,
            changed_samples: changed,
            clamped_samples,
            clamped_mm_total,
            smooth_reads: reads,
            rebuilt_bricks: invalidation.bricks().len(),
            work_units,
            peak_bytes,
            undo_bytes,
        };
        Ok(HeightEditPlan {
            lattice: self.lattice,
            base_revision: self.revision,
            requested,
            clipped,
            tiles: planned,
            stats,
            invalidation,
            revertible: undo_bytes <= self.undo_budget_bytes,
            undo_budget_bytes: self.undo_budget_bytes,
        })
    }

    /// Commits a plan, writing exactly the planned post-image.
    ///
    /// The plan must have been prepared on this store at its current revision and
    /// its pre-image must still match the store sample for sample; otherwise
    /// nothing is written and a stale error is returned.
    pub fn apply(&mut self, plan: HeightEditPlan) -> Result<HeightEditCommit, HeightEditError> {
        if plan.lattice() != self.lattice {
            return Err(HeightEditError::LatticeMismatch);
        }
        if plan.base_revision() != self.revision {
            return Err(HeightEditError::StalePlan {
                expected: plan.base_revision(),
                actual: self.revision,
            });
        }
        if !plan.is_revertible() {
            return Err(HeightEditError::NotRevertible {
                undo_bytes: plan.undo_bytes(),
                budget_bytes: plan.undo_budget_bytes(),
            });
        }
        let staging = self.stage_from_plan(&plan, false)?;
        let revision = self
            .revision
            .checked_add(1)
            .ok_or(HeightEditError::RevisionExhausted)?;
        let tiles = plan.invalidation().tiles();
        self.publish(staging, revision)?;
        let snapshots = self.collect_snapshots(tiles)?;
        let previous_revision = plan.base_revision();
        Ok(HeightEditCommit {
            plan,
            previous_revision,
            revision,
            snapshots,
        })
    }

    /// Restores the exact pre-image of a commit.
    pub fn revert(
        &mut self,
        commit: &HeightEditCommit,
    ) -> Result<HeightEditRevert, HeightEditError> {
        if commit.revision() != self.revision {
            return Err(HeightEditError::StaleCommit {
                expected: commit.revision(),
                actual: self.revision,
            });
        }
        let staging = self.stage_from_plan(commit.plan(), true)?;
        let revision = self
            .revision
            .checked_add(1)
            .ok_or(HeightEditError::RevisionExhausted)?;
        let tiles = commit.invalidation().tiles();
        self.publish(staging, revision)?;
        let snapshots = self.collect_snapshots(tiles)?;
        let restored = commit.plan().stats().changed_samples;
        Ok(HeightEditRevert {
            revision,
            snapshots,
            invalidation: commit.invalidation().clone(),
            restored_samples: restored,
        })
    }

    /// Prepares a batch of exact sample writes without mutating anything.
    ///
    /// This is the non-brush entry into the same transaction. The caller owns
    /// every post-image, so this pass only stages, prices, validates and derives
    /// the invalidation report; `apply`, `revert` and the five invalidation views
    /// are the brush path's, unchanged.
    ///
    /// `writes` must be strictly sorted by `(tile, z, x)`; an empty, out-of-order
    /// or out-of-range batch is refused before anything is staged, which is what
    /// lets the merge walk one forward cursor per tile instead of building a
    /// lookup table.
    ///
    /// The requested footprint is the bounding box of the written sample
    /// positions, so a batch is never reported as clipped. Dropping
    /// out-of-lattice samples is the caller's policy and has to be counted there,
    /// not silently absorbed here.
    pub fn prepare_sample_writes(
        &self,
        writes: &[HeightEditSampleWrite],
        limits: HeightEditLimits,
    ) -> Result<HeightEditPlan, HeightEditError> {
        if writes.is_empty() {
            return Err(HeightEditError::EmptyWriteSet);
        }
        let samples_per_edge = self.spec.samples_per_edge();
        let grid = grid_len(samples_per_edge)?;

        // Pass 1: validate the batch and fold it into one window per tile.
        let mut windows: Vec<(TileKey, HeightEditSampleWindow)> = reserve(0)?;
        let mut requested: Option<HeightEditFootprint> = None;
        let mut previous: Option<(TileKey, u32, u32)> = None;
        for (at, write) in writes.iter().enumerate() {
            self.lattice.validate_tile(write.tile())?;
            let [x, z] = write.index();
            if x >= samples_per_edge || z >= samples_per_edge {
                return Err(HeightEditError::WriteIndexOutOfRange {
                    tile: write.tile(),
                    index: write.index(),
                    samples_per_edge,
                });
            }
            let key = (write.tile(), z, x);
            if let Some(previous) = previous
                && key <= previous
            {
                return Err(HeightEditError::UnsortedWrites { at });
            }
            previous = Some(key);
            let position = self.lattice.sample_position_mm(write.tile(), [x, z])?;
            requested = Some(match requested {
                None => HeightEditFootprint::new(position, position)
                    .ok_or(HeightEditError::SizeOverflow)?,
                Some(footprint) => HeightEditFootprint::new(
                    [
                        footprint.min_mm[0].min(position[0]),
                        footprint.min_mm[1].min(position[1]),
                    ],
                    [
                        footprint.max_mm[0].max(position[0]),
                        footprint.max_mm[1].max(position[1]),
                    ],
                )
                .ok_or(HeightEditError::SizeOverflow)?,
            });
            match windows.last_mut() {
                Some((tile, window)) if *tile == write.tile() => {
                    *window = HeightEditSampleWindow::new(
                        [window.min()[0].min(x), window.min()[1].min(z)],
                        [window.max()[0].max(x), window.max()[1].max(z)],
                    )
                    .ok_or(HeightEditError::SizeOverflow)?;
                }
                _ => windows.push((
                    write.tile(),
                    HeightEditSampleWindow::new([x, z], [x, z])
                        .ok_or(HeightEditError::SizeOverflow)?,
                )),
            }
            if windows.len() > limits.max_tiles {
                return Err(HeightEditError::TileLimit {
                    tiles: windows.len(),
                    limit: limits.max_tiles,
                });
            }
        }
        let requested = requested.ok_or(HeightEditError::EmptyWriteSet)?;

        // Pass 2: price the batch from window arithmetic only, with the same
        // upper-bound formula the brush path uses so the two admission gates are
        // comparable. A write charges one batch unit per explicit write, two units
        // per window sample (read the pre-image, write the post-image) and one
        // unit per rebuilt quantized sample.
        let mut written = 0usize;
        for (_, window) in &windows {
            written = written
                .checked_add(window.count()?)
                .ok_or(HeightEditError::SizeOverflow)?;
        }
        let tile_count = windows.len();
        let rebuilt_samples = grid
            .checked_mul(tile_count)
            .ok_or(HeightEditError::SizeOverflow)?;
        let work_units = written
            .checked_mul(2)
            .ok_or(HeightEditError::SizeOverflow)?
            .checked_add(writes.len())
            .ok_or(HeightEditError::SizeOverflow)?
            .checked_add(rebuilt_samples)
            .ok_or(HeightEditError::SizeOverflow)?;
        let peak_bytes = written
            .checked_mul(2 * core::mem::size_of::<i64>())
            .ok_or(HeightEditError::SizeOverflow)?
            .checked_add(
                rebuilt_samples
                    .checked_mul(core::mem::size_of::<i64>() + core::mem::size_of::<i16>())
                    .ok_or(HeightEditError::SizeOverflow)?,
            )
            .ok_or(HeightEditError::SizeOverflow)?
            .checked_add(
                tile_count
                    .checked_mul(64)
                    .ok_or(HeightEditError::SizeOverflow)?,
            )
            .ok_or(HeightEditError::SizeOverflow)?
            .checked_add(512)
            .ok_or(HeightEditError::SizeOverflow)?;
        if work_units > limits.max_work_units {
            return Err(HeightEditError::WorkLimit {
                work_units,
                limit: limits.max_work_units,
            });
        }
        if peak_bytes > limits.max_bytes {
            return Err(HeightEditError::ByteLimit {
                bytes: peak_bytes,
                limit: limits.max_bytes,
            });
        }
        let undo_bytes = written
            .checked_mul(core::mem::size_of::<i64>())
            .ok_or(HeightEditError::SizeOverflow)?
            .checked_add(
                tile_count
                    .checked_mul(32)
                    .ok_or(HeightEditError::SizeOverflow)?,
            )
            .ok_or(HeightEditError::SizeOverflow)?;

        // Pass 3: stage both images, one sorted run of the batch per tile.
        let mut planned = reserve(tile_count)?;
        let mut changed = 0usize;
        let mut clamped_samples = 0usize;
        let mut clamped_mm_total = 0i128;
        let mut start = 0usize;
        for (tile, window) in &windows {
            let mut end = start;
            while end < writes.len() && writes[end].tile() == *tile {
                end += 1;
            }
            let change = self.plan_tile(
                *tile,
                *window,
                HeightEditTileSource::Writes(&writes[start..end]),
            )?;
            changed = changed
                .checked_add(change.changed_samples())
                .ok_or(HeightEditError::SizeOverflow)?;
            clamped_samples = clamped_samples
                .checked_add(change.clamped_samples())
                .ok_or(HeightEditError::SizeOverflow)?;
            clamped_mm_total += change.clamped_mm_total();
            planned.push(change);
            start = end;
        }
        if start != writes.len() {
            return Err(HeightEditError::UnstagedWrites {
                remaining: writes.len() - start,
            });
        }
        if changed > limits.max_samples {
            return Err(HeightEditError::SampleLimit {
                samples: changed,
                limit: limits.max_samples,
            });
        }

        // Pass 4: derive the invalidation report from the staged tiles.
        let invalidation = self.invalidation(&planned, samples_per_edge)?;
        let stats = HeightEditStats {
            tiles: tile_count,
            written_samples: written,
            changed_samples: changed,
            clamped_samples,
            clamped_mm_total,
            smooth_reads: 0,
            rebuilt_bricks: invalidation.bricks().len(),
            work_units,
            peak_bytes,
            undo_bytes,
        };
        Ok(HeightEditPlan {
            lattice: self.lattice,
            base_revision: self.revision,
            requested,
            clipped: requested,
            tiles: planned,
            stats,
            invalidation,
            revertible: undo_bytes <= self.undo_budget_bytes,
            undo_budget_bytes: self.undo_budget_bytes,
        })
    }

    /// Stages one window from its pre-image and one post-image rule.
    ///
    /// Both entries share this pass so a brush stroke and a write batch cannot
    /// drift apart on clamping, change counting, quantized-snapshot comparison or
    /// pre-image capture — the four things `apply` and `revert` rely on.
    fn plan_tile(
        &self,
        tile: TileKey,
        window: HeightEditSampleWindow,
        source: HeightEditTileSource<'_>,
    ) -> Result<HeightEditTilePlan, HeightEditError> {
        let samples_per_edge = self.spec.samples_per_edge();
        let state = self
            .tiles
            .get(&tile)
            .ok_or(HeightEditError::MissingTile { tile })?;
        let capacity = window.count()?;
        let mut before = reserve(capacity)?;
        let mut after = reserve(capacity)?;
        let mut tile_changed = 0usize;
        let mut tile_clamped = 0usize;
        let mut tile_clamped_mm = 0i128;
        let mut max_abs_delta = 0i64;
        let mut snapshot_changed = false;
        let mut cursor = 0usize;
        for z in window.min()[1]..=window.max()[1] {
            for x in window.min()[0]..=window.max()[0] {
                let offset = index_of(samples_per_edge, x, z);
                let base = *state
                    .heights
                    .get(offset)
                    .ok_or(HeightEditError::SizeOverflow)?;
                let edited = match source {
                    HeightEditTileSource::Brush(brush) => {
                        let position = self.lattice.sample_position_mm(tile, [x, z])?;
                        let weight = brush.weight_q16(position)?;
                        if weight == 0 {
                            base
                        } else {
                            self.evaluate(tile, brush, [x, z], base, weight)?
                        }
                    }
                    HeightEditTileSource::Writes(writes) => {
                        // The run is sorted by `(z, x)` and inside this window, so
                        // one forward cursor is the whole lookup.
                        match writes.get(cursor) {
                            Some(write) if write.index() == [x, z] => {
                                cursor += 1;
                                write.height_mm()
                            }
                            _ => base,
                        }
                    }
                };
                let clamped = clamp_height(edited, self.lattice.height_range_mm());
                let removed = i128::from(edited) - i128::from(clamped);
                if removed != 0 {
                    tile_clamped += 1;
                    tile_clamped_mm += removed;
                }
                if clamped != base {
                    tile_changed += 1;
                    let delta = clamped.abs_diff(base).min(i64::MAX as u64) as i64;
                    if delta > max_abs_delta {
                        max_abs_delta = delta;
                    }
                }
                let previous_sample = *state
                    .snapshot
                    .samples()
                    .get(offset)
                    .ok_or(HeightEditError::SizeOverflow)?;
                let planned_sample = quantize_height(clamped, self.height_scale_mm)?;
                if planned_sample != previous_sample {
                    snapshot_changed = true;
                }
                before.push(base);
                after.push(clamped);
            }
        }
        if let HeightEditTileSource::Writes(writes) = source
            && cursor != writes.len()
        {
            return Err(HeightEditError::UnstagedWrites {
                remaining: writes.len() - cursor,
            });
        }
        Ok(HeightEditTilePlan {
            tile,
            write: window,
            before,
            after,
            changed_samples: tile_changed,
            clamped_samples: tile_clamped,
            clamped_mm_total: tile_clamped_mm,
            max_abs_delta_mm: max_abs_delta,
            snapshot_changed,
        })
    }

    fn clipped_footprint(
        &self,
        brush: &HeightEditBrush,
    ) -> Result<HeightEditFootprint, HeightEditError> {
        let requested = brush.footprint()?;
        let face = self.lattice.face_footprint()?;
        requested
            .intersect(face)
            .ok_or(HeightEditError::EmptyFootprint)
    }

    fn tile_windows(
        &self,
        footprint: HeightEditFootprint,
        max_tiles: usize,
    ) -> Result<Vec<(TileKey, HeightEditSampleWindow)>, HeightEditError> {
        let side = self.lattice.side_len()?;
        let spacing = i64::from(self.lattice.spacing_mm());
        let origin = self.lattice.origin_mm();
        // A sample that sits exactly on a tile border belongs to *both* tiles: the
        // fine tile holds it at local index 0 and the coarse-index neighbour at local
        // index `side`. Both copies must be planned, otherwise the shared sample would
        // silently disagree across the border. The tile range is therefore derived
        // from the sample-index range and grew left by one tile whenever the first
        // touched sample is a border sample.
        let tile_span =
            |low_mm: i64, high_mm: i64, base: i64| -> Result<(u32, u32), HeightEditError> {
                let low = low_mm
                    .checked_sub(base)
                    .ok_or(HeightEditError::CoordinateOverflow)?;
                let high = high_mm
                    .checked_sub(base)
                    .ok_or(HeightEditError::CoordinateOverflow)?;
                let side_i64 = i64::from(side);
                // Global sample indices run from 0 to `side * side`: `side` tiles of
                // `side` intervals each. Clamping to `side` here would silently truncate
                // every stroke beyond the first tile column, which is exactly the kind of
                // quiet clip this module must not do.
                let face_samples = side_i64
                    .checked_mul(side_i64)
                    .ok_or(HeightEditError::SizeOverflow)?;
                let first = ceil_div(low, spacing).clamp(0, face_samples);
                let last = div_floor(high, spacing).clamp(0, face_samples);
                let mut low_tile = first / side_i64;
                let high_tile = last / side_i64;
                if first > 0 && first % side_i64 == 0 {
                    low_tile -= 1;
                }
                let low_tile = u32::try_from(low_tile.clamp(0, side_i64 - 1))
                    .map_err(|_| HeightEditError::CoordinateOverflow)?;
                let high_tile = u32::try_from(high_tile.clamp(0, side_i64 - 1))
                    .map_err(|_| HeightEditError::CoordinateOverflow)?;
                Ok((low_tile, high_tile))
            };
        let (x_low, x_high) = tile_span(footprint.min_mm[0], footprint.max_mm[0], origin[0])?;
        let (y_low, y_high) = tile_span(footprint.min_mm[1], footprint.max_mm[1], origin[1])?;
        let columns = usize::try_from(u64::from(x_high - x_low) + 1)
            .map_err(|_| HeightEditError::SizeOverflow)?;
        let rows = usize::try_from(u64::from(y_high - y_low) + 1)
            .map_err(|_| HeightEditError::SizeOverflow)?;
        let count = columns
            .checked_mul(rows)
            .ok_or(HeightEditError::SizeOverflow)?;
        if count > max_tiles {
            return Err(HeightEditError::TileLimit {
                tiles: count,
                limit: max_tiles,
            });
        }
        let mut windows = reserve(count)?;
        for y in y_low..=y_high {
            for x in x_low..=x_high {
                let tile = TileKey::new(self.lattice.face(), self.lattice.level(), x, y)
                    .map_err(|_| HeightEditError::CoordinateOverflow)?;
                let tile_origin = self.lattice.tile_origin_mm(tile)?;
                let low = [
                    footprint.min_mm[0]
                        .checked_sub(tile_origin[0])
                        .ok_or(HeightEditError::CoordinateOverflow)?,
                    footprint.min_mm[1]
                        .checked_sub(tile_origin[1])
                        .ok_or(HeightEditError::CoordinateOverflow)?,
                ];
                let high = [
                    footprint.max_mm[0]
                        .checked_sub(tile_origin[0])
                        .ok_or(HeightEditError::CoordinateOverflow)?,
                    footprint.max_mm[1]
                        .checked_sub(tile_origin[1])
                        .ok_or(HeightEditError::CoordinateOverflow)?,
                ];
                let first = [ceil_div(low[0], spacing), ceil_div(low[1], spacing)];
                let last = [div_floor(high[0], spacing), div_floor(high[1], spacing)];
                let side_i64 = i64::from(side);
                let min = [first[0].clamp(0, side_i64), first[1].clamp(0, side_i64)];
                let max = [last[0].clamp(0, side_i64), last[1].clamp(0, side_i64)];
                if min[0] > max[0] || min[1] > max[1] {
                    continue;
                }
                let window = HeightEditSampleWindow::new(
                    [
                        u32::try_from(min[0]).map_err(|_| HeightEditError::SizeOverflow)?,
                        u32::try_from(min[1]).map_err(|_| HeightEditError::SizeOverflow)?,
                    ],
                    [
                        u32::try_from(max[0]).map_err(|_| HeightEditError::SizeOverflow)?,
                        u32::try_from(max[1]).map_err(|_| HeightEditError::SizeOverflow)?,
                    ],
                )
                .ok_or(HeightEditError::EmptyFootprint)?;
                windows.push((tile, window));
            }
        }
        windows.sort_unstable_by_key(|(tile, _)| *tile);
        Ok(windows)
    }

    fn evaluate(
        &self,
        tile: TileKey,
        brush: &HeightEditBrush,
        index: [u32; 2],
        base: i64,
        weight: u32,
    ) -> Result<i64, HeightEditError> {
        match brush.op() {
            HeightEditOp::Raise { delta_mm } => {
                let target = base
                    .checked_add(delta_mm)
                    .ok_or(HeightEditError::CoordinateOverflow)?;
                blend_mm(base, target, weight)
            }
            HeightEditOp::Lower { delta_mm } => {
                let target = base
                    .checked_sub(delta_mm)
                    .ok_or(HeightEditError::CoordinateOverflow)?;
                blend_mm(base, target, weight)
            }
            HeightEditOp::Flatten { target_mm } => blend_mm(base, target_mm, weight),
            HeightEditOp::SetHeight { height_mm } => Ok(height_mm),
            HeightEditOp::Smooth { strength_q16 } => {
                let strength = mul_q16(weight, strength_q16)?;
                if strength == 0 {
                    return Ok(base);
                }
                let average = self.neighbourhood_average(tile, index)?;
                blend_mm(base, average, strength)
            }
        }
    }

    /// Arithmetic average of the nine lattice samples around one index.
    ///
    /// The halo is read through the lattice, not through the tile, so a stroke that
    /// reaches a tile border averages the *same* neighbourhood on both sides of the
    /// border and the shared samples stay equal. A neighbour tile that is not loaded
    /// is replaced by the queried tile's own clamped sample and the read is counted
    /// as clamped in the plan's `smooth_reads`.
    fn neighbourhood_average(
        &self,
        tile: TileKey,
        index: [u32; 2],
    ) -> Result<i64, HeightEditError> {
        let mut total = 0i128;
        for dz in -1i64..=1 {
            for dx in -1i64..=1 {
                let x = i64::from(index[0]) + dx;
                let z = i64::from(index[1]) + dz;
                total += i128::from(self.lattice_height(tile, x, z)?);
            }
        }
        i64::try_from(round_div(total, 9)).map_err(|_| HeightEditError::CoordinateOverflow)
    }

    fn lattice_height(&self, tile: TileKey, x: i64, z: i64) -> Result<i64, HeightEditError> {
        let side = i64::from(self.lattice.side_len()?);
        let samples_per_edge = self.spec.samples_per_edge();
        let global_x = i64::from(tile.x())
            .checked_mul(side)
            .and_then(|value| value.checked_add(x))
            .ok_or(HeightEditError::CoordinateOverflow)?;
        let global_z = i64::from(tile.y())
            .checked_mul(side)
            .and_then(|value| value.checked_add(z))
            .ok_or(HeightEditError::CoordinateOverflow)?;
        let limit = side
            .checked_mul(side)
            .ok_or(HeightEditError::SizeOverflow)?;
        let clamped_x = global_x.clamp(0, limit);
        let clamped_z = global_z.clamp(0, limit);
        let owner_x = if clamped_x == limit {
            side - 1
        } else {
            clamped_x / side
        };
        let owner_z = if clamped_z == limit {
            side - 1
        } else {
            clamped_z / side
        };
        let local_x = if clamped_x == limit {
            side
        } else {
            clamped_x % side
        };
        let local_z = if clamped_z == limit {
            side
        } else {
            clamped_z % side
        };
        let owner = TileKey::new(
            self.lattice.face(),
            self.lattice.level(),
            u32::try_from(owner_x).map_err(|_| HeightEditError::SizeOverflow)?,
            u32::try_from(owner_z).map_err(|_| HeightEditError::SizeOverflow)?,
        )
        .map_err(|_| HeightEditError::CoordinateOverflow)?;
        if let Some(state) = self.tiles.get(&owner) {
            let offset = index_of(
                samples_per_edge,
                u32::try_from(local_x).map_err(|_| HeightEditError::SizeOverflow)?,
                u32::try_from(local_z).map_err(|_| HeightEditError::SizeOverflow)?,
            );
            return state
                .heights
                .get(offset)
                .copied()
                .ok_or(HeightEditError::SizeOverflow);
        }
        let own = self
            .tiles
            .get(&tile)
            .ok_or(HeightEditError::MissingTile { tile })?;
        let fallback_x =
            u32::try_from(x.clamp(0, side)).map_err(|_| HeightEditError::SizeOverflow)?;
        let fallback_z =
            u32::try_from(z.clamp(0, side)).map_err(|_| HeightEditError::SizeOverflow)?;
        let offset = index_of(samples_per_edge, fallback_x, fallback_z);
        own.heights
            .get(offset)
            .copied()
            .ok_or(HeightEditError::SizeOverflow)
    }

    fn invalidation(
        &self,
        planned: &[HeightEditTilePlan],
        samples_per_edge: u32,
    ) -> Result<HeightEditInvalidation, HeightEditError> {
        let side = self.lattice.side_len()?;
        let mut tiles = reserve(planned.len())?;
        let mut collision_tiles = reserve(planned.len())?;
        let mut nav_tiles = reserve(planned.len())?;
        let mut seams = reserve(planned.len().saturating_mul(4))?;
        let layout = HeightEditBrickLayout::new(samples_per_edge, HEIGHT_EDIT_BRICK_SAMPLES)?;
        let mut bricks = reserve(planned.len().saturating_mul(4))?;
        for change in planned {
            let reached = self.reached_edges(change.write(), side);
            for edge in TileEdge::ALL {
                if !reached[tile_edge_index(edge)] {
                    continue;
                }
                let (neighbor_tile, neighbor_edge) = change.tile().neighbor_with_edge(edge);
                seams.push(HeightEditSeamRef {
                    tile: change.tile(),
                    edge,
                    neighbor_tile,
                    neighbor_edge,
                    neighbor_in_store: self.tiles.contains_key(&neighbor_tile),
                    shared_samples: shared_edge_samples(change.write(), edge, side)?,
                    lod: self.lattice.level(),
                });
            }
            if !change.snapshot_changed() {
                continue;
            }
            tiles.push(change.tile());
            collision_tiles.push(change.tile());
            nav_tiles.push(change.tile());
            let mut dirty = reserve(4)?;
            let first = [
                change.write().min()[0] / layout.brick_samples(),
                change.write().min()[1] / layout.brick_samples(),
            ];
            let last = [
                change.write().max()[0] / layout.brick_samples(),
                change.write().max()[1] / layout.brick_samples(),
            ];
            for y in first[1]..=last[1] {
                for x in first[0]..=last[0] {
                    dirty.push(HeightEditBrickId::new([x, y]));
                }
            }
            let brick_plan = layout.plan(&dirty)?;
            for brick in brick_plan.rebuild() {
                bricks.push(HeightEditBrickRef::new(change.tile(), *brick));
            }
        }
        seams.sort_unstable_by_key(|seam| {
            (
                seam.tile(),
                tile_edge_index(seam.edge()),
                seam.neighbor_tile(),
            )
        });
        bricks.sort_unstable();
        Ok(HeightEditInvalidation {
            tiles,
            bricks,
            seams,
            collision_tiles,
            nav_tiles,
        })
    }

    fn reached_edges(&self, window: HeightEditSampleWindow, side: u32) -> [bool; 4] {
        [
            window.min()[0] == 0,
            window.max()[0] == side,
            window.min()[1] == 0,
            window.max()[1] == side,
        ]
    }

    fn quantize(
        &self,
        tile: TileKey,
        heights: &[i64],
        revision: u64,
    ) -> Result<Arc<HeightfieldTile>, HeightEditError> {
        let grid = grid_len(self.spec.samples_per_edge())?;
        let mut samples = reserve(grid)?;
        for height in heights {
            samples.push(quantize_height(*height, self.height_scale_mm)?);
        }
        HeightfieldTile::from_encoded_samples(tile, self.spec, revision, samples, self.bake_limits)
            .map(Arc::new)
            .map_err(HeightEditError::Snapshot)
    }

    fn stage_from_plan(
        &self,
        plan: &HeightEditPlan,
        reverse: bool,
    ) -> Result<Vec<StagedTile>, HeightEditError> {
        let mut staging = reserve(plan.tiles().len())?;
        for change in plan.tiles() {
            let state = self
                .tiles
                .get(&change.tile())
                .ok_or(HeightEditError::MissingTile {
                    tile: change.tile(),
                })?;
            let expected = if reverse {
                change.after()
            } else {
                change.before()
            };
            self.verify_window(state, change, expected)?;
            let replacement = if reverse {
                change.before()
            } else {
                change.after()
            };
            let mut heights = reserve(state.heights.len())?;
            heights.extend_from_slice(&state.heights);
            write_window(
                &mut heights,
                self.spec.samples_per_edge(),
                change.write(),
                replacement,
            )?;
            let grid = grid_len(self.spec.samples_per_edge())?;
            let mut samples = reserve(grid)?;
            for height in &heights {
                samples.push(quantize_height(*height, self.height_scale_mm)?);
            }
            let snapshot = if samples.as_slice() == state.snapshot.samples() {
                Arc::clone(&state.snapshot)
            } else {
                let revision = state
                    .snapshot
                    .revision()
                    .checked_add(1)
                    .ok_or(HeightEditError::RevisionExhausted)?;
                HeightfieldTile::from_encoded_samples(
                    change.tile(),
                    self.spec,
                    revision,
                    samples,
                    self.bake_limits,
                )
                .map(Arc::new)
                .map_err(HeightEditError::Snapshot)?
            };
            staging.push(StagedTile {
                tile: change.tile(),
                heights,
                snapshot,
            });
        }
        Ok(staging)
    }

    fn verify_window(
        &self,
        state: &HeightEditTileState,
        change: &HeightEditTilePlan,
        expected: &[i64],
    ) -> Result<(), HeightEditError> {
        let samples_per_edge = self.spec.samples_per_edge();
        let mut index = 0usize;
        for z in change.write().min()[1]..=change.write().max()[1] {
            for x in change.write().min()[0]..=change.write().max()[0] {
                let offset = index_of(samples_per_edge, x, z);
                let current = state
                    .heights
                    .get(offset)
                    .copied()
                    .ok_or(HeightEditError::SizeOverflow)?;
                let planned = *expected.get(index).ok_or(HeightEditError::SizeOverflow)?;
                if current != planned {
                    return Err(HeightEditError::StalePreimage {
                        tile: change.tile(),
                    });
                }
                index += 1;
            }
        }
        Ok(())
    }

    fn publish(&mut self, staging: Vec<StagedTile>, revision: u64) -> Result<(), HeightEditError> {
        for staged in staging {
            if let Some(state) = self.tiles.get_mut(&staged.tile) {
                state.heights = staged.heights;
                state.snapshot = staged.snapshot;
            } else {
                return Err(HeightEditError::MissingTile { tile: staged.tile });
            }
        }
        self.revision = revision;
        Ok(())
    }

    fn collect_snapshots(
        &self,
        tiles: &[TileKey],
    ) -> Result<Vec<Arc<HeightfieldTile>>, HeightEditError> {
        let mut snapshots = reserve(tiles.len())?;
        for tile in tiles {
            let state = self
                .tiles
                .get(tile)
                .ok_or(HeightEditError::MissingTile { tile: *tile })?;
            snapshots.push(Arc::clone(&state.snapshot));
        }
        Ok(snapshots)
    }
}

struct HeightEditTileState {
    heights: Vec<i64>,
    snapshot: Arc<HeightfieldTile>,
}

struct StagedTile {
    tile: TileKey,
    heights: Vec<i64>,
    snapshot: Arc<HeightfieldTile>,
}

/// Brush, plan, commit or revert failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HeightEditError {
    /// The lattice level exceeds [`MAX_TILE_LEVEL`].
    InvalidLevel,
    /// The lattice sample spacing is zero.
    InvalidSpacing,
    /// The lattice height range is inverted.
    InvalidHeightRange,
    /// The quantization scale is not positive.
    InvalidScale,
    /// A brush radius is zero, a rectangle is inverted, or an amount is not positive.
    InvalidBrush,
    /// A brick layout has a non-positive edge or too few samples.
    InvalidBrickLayout,
    /// A brick identifier falls outside its layout.
    UnknownBrick,
    /// The stroke's clipped footprint contains no sample.
    EmptyFootprint,
    /// A sample-write batch contains no write.
    EmptyWriteSet,
    /// A sample-write batch is not strictly sorted by `(tile, z, x)`.
    UnsortedWrites {
        /// Index of the first write that does not advance the order.
        at: usize,
    },
    /// A sample-write batch addressed a sample outside its tile.
    WriteIndexOutOfRange {
        /// The tile the write named.
        tile: TileKey,
        /// The rejected tile-local index.
        index: [u32; 2],
        /// Samples along one tile edge.
        samples_per_edge: u32,
    },
    /// A staged window never reached every write of its tile.
    UnstagedWrites {
        /// Writes the window merge left over.
        remaining: usize,
    },
    /// A greedy count, index or extent overflowed.
    SizeOverflow,
    /// A coordinate could not be represented as `i64`.
    CoordinateOverflow,
    /// The allocator refused a bounded allocation.
    AllocationFailed,
    /// A stroke reached a tile that is not loaded.
    MissingTile {
        /// The missing tile.
        tile: TileKey,
    },
    /// A tile belongs to another cube face.
    TileFaceMismatch {
        /// The rejected tile.
        tile: TileKey,
        /// The lattice's face.
        face: CubeFace,
    },
    /// A tile is at another LOD level.
    TileLevelMismatch {
        /// The rejected tile.
        tile: TileKey,
        /// The lattice's level.
        level: u8,
    },
    /// A tile specification differs from the store's.
    SpecMismatch,
    /// A height grid has the wrong sample count.
    GridSizeMismatch {
        /// Expected sample count.
        expected: usize,
        /// Supplied sample count.
        actual: usize,
    },
    /// A plan was prepared on a different lattice.
    LatticeMismatch,
    /// An elevation does not fit the signed encoding.
    HeightOutOfRange {
        /// The rejected elevation.
        height_mm: i64,
    },
    /// The tile budget would be exceeded.
    TileLimit {
        /// Required tiles.
        tiles: usize,
        /// Admitted tiles.
        limit: usize,
    },
    /// The changed-sample budget would be exceeded.
    SampleLimit {
        /// Required changed samples.
        samples: usize,
        /// Admitted changed samples.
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
    /// The stroke's exact pre-image does not fit the undo budget.
    NotRevertible {
        /// Required undo bytes.
        undo_bytes: usize,
        /// Admitted undo bytes.
        budget_bytes: usize,
    },
    /// The plan was prepared against another store revision.
    StalePlan {
        /// The revision the plan was prepared on.
        expected: u64,
        /// The store's current revision.
        actual: u64,
    },
    /// The commit was reverted against another store revision.
    StaleCommit {
        /// The revision the commit published.
        expected: u64,
        /// The store's current revision.
        actual: u64,
    },
    /// The store no longer holds the pre-image the plan was prepared against.
    StalePreimage {
        /// The tile whose window no longer matches.
        tile: TileKey,
    },
    /// The store revision space is exhausted.
    RevisionExhausted,
    /// The quantized snapshot could not be republished.
    Snapshot(HeightfieldImportError),
    /// The tile specification could not be constructed.
    Representation(RepresentationError),
}

impl fmt::Display for HeightEditError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLevel => formatter.write_str("height edit lattice level is out of range"),
            Self::InvalidSpacing => {
                formatter.write_str("height edit lattice spacing must be positive")
            }
            Self::InvalidHeightRange => {
                formatter.write_str("height edit lattice height range is inverted")
            }
            Self::InvalidScale => {
                formatter.write_str("height edit quantization scale must be positive")
            }
            Self::InvalidBrush => formatter.write_str("height edit brush is not a valid stroke"),
            Self::InvalidBrickLayout => {
                formatter.write_str("height edit brick layout needs at least two samples per brick")
            }
            Self::UnknownBrick => formatter.write_str("height edit brick falls outside its layout"),
            Self::EmptyFootprint => {
                formatter.write_str("height edit footprint covers no sample of this face")
            }
            Self::EmptyWriteSet => {
                formatter.write_str("height edit sample-write batch contains no write")
            }
            Self::UnsortedWrites { at } => write!(
                formatter,
                "height edit sample-write batch is out of order at write {at}"
            ),
            Self::WriteIndexOutOfRange {
                tile,
                index,
                samples_per_edge,
            } => write!(
                formatter,
                "height edit sample-write {index:?} is outside tile {tile:?} with \
                 {samples_per_edge} samples per edge"
            ),
            Self::UnstagedWrites { remaining } => write!(
                formatter,
                "height edit sample-write staging left {remaining} writes unreached"
            ),
            Self::SizeOverflow => formatter.write_str("height edit count or extent overflowed"),
            Self::CoordinateOverflow => {
                formatter.write_str("height edit coordinate exceeds the i64 millimetre range")
            }
            Self::AllocationFailed => formatter.write_str("height edit allocation was refused"),
            Self::MissingTile { tile } => {
                write!(formatter, "height edit reached unloaded tile {tile:?}")
            }
            Self::TileFaceMismatch { tile, .. } => {
                write!(
                    formatter,
                    "height edit tile {tile:?} is on another cube face"
                )
            }
            Self::TileLevelMismatch { tile, level } => {
                write!(
                    formatter,
                    "height edit tile {tile:?} is not at level {level}"
                )
            }
            Self::SpecMismatch => {
                formatter.write_str("height edit tile specification differs from the store's")
            }
            Self::GridSizeMismatch { expected, actual } => write!(
                formatter,
                "height edit grid needs {expected} samples but received {actual}"
            ),
            Self::LatticeMismatch => {
                formatter.write_str("height edit plan was prepared on another lattice")
            }
            Self::HeightOutOfRange { height_mm } => write!(
                formatter,
                "height edit elevation {height_mm} mm does not fit the signed encoding"
            ),
            Self::TileLimit { tiles, limit } => write!(
                formatter,
                "height edit needs {tiles} tiles but the limit is {limit}"
            ),
            Self::SampleLimit { samples, limit } => write!(
                formatter,
                "height edit changes {samples} samples but the limit is {limit}"
            ),
            Self::WorkLimit { work_units, limit } => write!(
                formatter,
                "height edit needs {work_units} work units but the limit is {limit}"
            ),
            Self::ByteLimit { bytes, limit } => write!(
                formatter,
                "height edit needs {bytes} bytes but the limit is {limit}"
            ),
            Self::NotRevertible {
                undo_bytes,
                budget_bytes,
            } => write!(
                formatter,
                "height edit needs {undo_bytes} undo bytes but the budget is {budget_bytes}"
            ),
            Self::StalePlan { expected, actual } => write!(
                formatter,
                "height edit plan targets revision {expected} but the store is at {actual}"
            ),
            Self::StaleCommit { expected, actual } => write!(
                formatter,
                "height edit commit published revision {expected} but the store is at {actual}"
            ),
            Self::StalePreimage { tile } => write!(
                formatter,
                "height edit pre-image of tile {tile:?} no longer matches the store"
            ),
            Self::RevisionExhausted => {
                formatter.write_str("height edit store revision space is exhausted")
            }
            Self::Snapshot(error) => write!(formatter, "height edit snapshot failed: {error:?}"),
            Self::Representation(error) => {
                write!(formatter, "height edit specification failed: {error:?}")
            }
        }
    }
}

impl core::error::Error for HeightEditError {}

impl From<HeightfieldImportError> for HeightEditError {
    fn from(error: HeightfieldImportError) -> Self {
        Self::Snapshot(error)
    }
}

const fn footprint_eq(left: HeightEditFootprint, right: HeightEditFootprint) -> bool {
    left.min_mm[0] == right.min_mm[0]
        && left.min_mm[1] == right.min_mm[1]
        && left.max_mm[0] == right.max_mm[0]
        && left.max_mm[1] == right.max_mm[1]
}

fn tile_edge_index(edge: TileEdge) -> usize {
    match edge {
        TileEdge::West => 0,
        TileEdge::East => 1,
        TileEdge::South => 2,
        TileEdge::North => 3,
    }
}

fn edge_axis(edge: TileEdge) -> usize {
    match edge {
        TileEdge::West | TileEdge::East => 0,
        TileEdge::South | TileEdge::North => 1,
    }
}

fn edge_is_low(edge: TileEdge) -> bool {
    matches!(edge, TileEdge::West | TileEdge::South)
}

fn shared_edge_samples(
    window: HeightEditSampleWindow,
    edge: TileEdge,
    side: u32,
) -> Result<usize, HeightEditError> {
    let axis = edge_axis(edge);
    let boundary = if edge_is_low(edge) { 0 } else { side };
    let on_edge = if edge_is_low(edge) {
        window.min()[axis] == boundary
    } else {
        window.max()[axis] == boundary
    };
    if !on_edge {
        return Ok(0);
    }
    let other = 1 - axis;
    usize::try_from(u64::from(window.max()[other] - window.min()[other] + 1))
        .map_err(|_| HeightEditError::SizeOverflow)
}

fn grid_len(samples_per_edge: u32) -> Result<usize, HeightEditError> {
    let side = u64::from(samples_per_edge);
    usize::try_from(
        side.checked_mul(side)
            .ok_or(HeightEditError::SizeOverflow)?,
    )
    .map_err(|_| HeightEditError::SizeOverflow)
}

fn index_of(samples_per_edge: u32, x: u32, z: u32) -> usize {
    (z as usize) * (samples_per_edge as usize) + (x as usize)
}

fn write_window(
    heights: &mut [i64],
    samples_per_edge: u32,
    window: HeightEditSampleWindow,
    values: &[i64],
) -> Result<(), HeightEditError> {
    let mut index = 0usize;
    for z in window.min()[1]..=window.max()[1] {
        for x in window.min()[0]..=window.max()[0] {
            let offset = index_of(samples_per_edge, x, z);
            let slot = heights
                .get_mut(offset)
                .ok_or(HeightEditError::SizeOverflow)?;
            *slot = *values.get(index).ok_or(HeightEditError::SizeOverflow)?;
            index += 1;
        }
    }
    Ok(())
}

fn clamp_height(height_mm: i64, range: [i64; 2]) -> i64 {
    height_mm.clamp(range[0], range[1])
}

fn dequantize(sample: i16, scale_mm: i64) -> Result<i64, HeightEditError> {
    i64::from(sample)
        .checked_mul(scale_mm)
        .ok_or(HeightEditError::CoordinateOverflow)
}

fn quantize_height(height_mm: i64, scale_mm: i64) -> Result<i16, HeightEditError> {
    if scale_mm <= 0 {
        return Err(HeightEditError::InvalidScale);
    }
    let height = i128::from(height_mm);
    let scale = i128::from(scale_mm);
    let half = scale / 2;
    let rounded = if height < 0 {
        (height - half) / scale
    } else {
        (height + half) / scale
    };
    i16::try_from(rounded).map_err(|_| HeightEditError::HeightOutOfRange { height_mm })
}

fn blend_mm(from: i64, to: i64, weight_q16: u32) -> Result<i64, HeightEditError> {
    if weight_q16 == 0 || from == to {
        return Ok(from);
    }
    if weight_q16 >= HEIGHT_EDIT_WEIGHT_ONE {
        return Ok(to);
    }
    let delta = i128::from(to) - i128::from(from);
    let scaled = delta * i128::from(weight_q16);
    let offset = round_div(scaled, i128::from(HEIGHT_EDIT_WEIGHT_ONE));
    i64::try_from(i128::from(from) + offset).map_err(|_| HeightEditError::CoordinateOverflow)
}

fn mul_q16(left: u32, right: u32) -> Result<u32, HeightEditError> {
    let product = i128::from(left) * i128::from(right);
    let scaled = round_div(product, i128::from(HEIGHT_EDIT_WEIGHT_ONE));
    Ok(q16_saturate(scaled))
}

fn q16_saturate(value: i128) -> u32 {
    if value <= 0 {
        0
    } else if value >= i128::from(HEIGHT_EDIT_WEIGHT_ONE) {
        HEIGHT_EDIT_WEIGHT_ONE
    } else {
        value as u32
    }
}

fn round_div(value: i128, divisor: i128) -> i128 {
    if divisor <= 0 {
        return 0;
    }
    let half = divisor / 2;
    if value < 0 {
        (value - half) / divisor
    } else {
        (value + half) / divisor
    }
}

fn div_floor(value: i64, divisor: i64) -> i64 {
    if divisor == 0 {
        return 0;
    }
    let quotient = value / divisor;
    let remainder = value % divisor;
    if remainder != 0 && (remainder < 0) != (divisor < 0) {
        quotient - 1
    } else {
        quotient
    }
}

fn ceil_div(value: i64, divisor: i64) -> i64 {
    if divisor == 0 {
        return 0;
    }
    let quotient = value / divisor;
    let remainder = value % divisor;
    if remainder != 0 && (remainder < 0) == (divisor < 0) {
        quotient + 1
    } else {
        quotient
    }
}

fn isqrt_u128(value: u128) -> u128 {
    let mut remainder = value;
    let mut result = 0u128;
    let mut bit = 1u128 << 126;
    while bit > remainder {
        bit >>= 2;
    }
    while bit != 0 {
        if remainder >= result + bit {
            remainder -= result + bit;
            result = (result >> 1) + bit;
        } else {
            result >>= 1;
        }
        bit >>= 2;
    }
    result
}

fn reserve<T>(count: usize) -> Result<Vec<T>, HeightEditError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| HeightEditError::AllocationFailed)?;
    Ok(values)
}

fn fold_u64(hash: u64, value: u64) -> u64 {
    fold_bytes(hash, &value.to_le_bytes())
}

fn fold_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}
