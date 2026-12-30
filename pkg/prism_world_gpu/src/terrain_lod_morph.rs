//! Terrain mixed-LOD transition vertex morph for the compute stage.
//!
//! A terrain path consumes dual-contoured sheets whose LOD differs across a
//! block face. `prism_world_terrain::dc_lod_multilevel` already
//! emits the CPU topology for that seam: `d` nested 2:1 rings between a coarse
//! rail (level `0`) and a fine rail (level `d`), where level `i` places its
//! vertex `j` at
//!
//! ```text
//! chord   = coarse[j >> i]                                  when j is an anchor,
//!           coarse[k] + (coarse[k + 1] - coarse[k]) * r/2^i   for j = k 2^i + r
//! P(i, j) = chord + (fine[j << (d - i)] - chord) * i/d
//! ```
//!
//! A fine-lattice vertex `n = j << (d - i)` shares the anchor `k = n >> d` and
//! the in-segment parameter `(n & (2^d - 1)) / 2^d` with its ladder node, so the
//! whole ladder is one per-fine-vertex curve sampled at `w = i/d`. That is the
//! curve this module bakes on the GPU: one invocation morphs one fine-lattice
//! vertex from the coarse chord position toward the detailed fine position.
//!
//! The rule is not re-derived in floating point. The morph weight crosses the
//! ABI as the two integers `level` and `delta`, and the kernel divides them the
//! same way the CPU ladder does, so the weight is bit-identical instead of a
//! rounded copy. The in-segment parameter crosses as the exact `Q0.32` word
//! `r << (32 - delta)`, whose `f32` decode is exact for every admitted `delta`.
//! Both lerps keep the CPU `lerp3` operand order, which leaves only a possible
//! fused multiply-add contraction in the backend compiler; the measured residue
//! against the real CPU sheet is recorded in `docs/terrain_lod_morph_zh.md`.
//!
//! Budgets, coordinate range, ladder ranges and the exact fixed-point pattern
//! are checked on the host *before* anything is allocated or uploaded, so a
//! batch either reaches the device intact or fails with a typed error. The stage
//! owns both the vertex buffer and the record buffer, which is what makes
//! input/output aliasing structurally impossible rather than merely unlikely.

use core::fmt;
use core::num::NonZeroUsize;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::gpu::GpuContext;

/// ABI version of the morph vertex, the record and the kernel.
pub const TERRAIN_LOD_MORPH_ABI_VERSION: u32 = 1;

/// Largest admitted LOD difference, mirroring `DC_MULTILEVEL_MAX_DELTA`.
///
/// The limit keeps every subdivision factor an exact `u32` shift (`2^8 = 256`)
/// and every `Q0.32` parameter exactly representable in `f32`.
pub const TERRAIN_LOD_MORPH_MAX_DELTA: u32 = 8;

/// Largest admitted subdivision ratio, i.e. `2^TERRAIN_LOD_MORPH_MAX_DELTA`.
pub const TERRAIN_LOD_MORPH_MAX_RATIO: u32 = 1 << TERRAIN_LOD_MORPH_MAX_DELTA;

/// Hard ceiling on the vertices one stage may own.
///
/// `2^22` vertices is 256 MiB of morph vertices and 64 MiB of records; a larger
/// band is a producer bug, not a working set.
pub const TERRAIN_LOD_MORPH_MAX_VERTICES: usize = 1 << 22;

/// Bytes of one morph vertex.
pub const TERRAIN_LOD_MORPH_VERTEX_BYTES: u64 = 64;

/// 32-bit words of one morph vertex.
pub const TERRAIN_LOD_MORPH_VERTEX_WORDS: usize = 16;

/// Bytes of one morphed record, i.e. position plus the applied weight.
pub const TERRAIN_LOD_MORPH_RECORD_BYTES: u64 = 16;

/// Bytes of the dispatch uniform that precedes the two storage bindings.
pub const TERRAIN_LOD_MORPH_PARAMS_BYTES: u64 = 16;

/// Largest accepted `|coordinate|` in metres, mirroring `DcTransitionLimits`.
pub const TERRAIN_LOD_MORPH_MAX_ABS_COORDINATE: f32 = 1.0e6;

/// Workgroup size of the morph kernel; identical to the WGSL attribute.
pub const TERRAIN_LOD_MORPH_WORKGROUP: u32 = 64;

/// Entry point of the morph kernel, identical to the WGSL function name.
pub const TERRAIN_LOD_MORPH_ENTRY: &str = "terrain_lod_morph_main";

/// The morph kernel, compiled by [`GpuTerrainLodMorph::new`].
pub const TERRAIN_LOD_MORPH_WGSL: &str = include_str!("shaders/terrain_lod_morph.wgsl");

/// `2^-32`, the scale of one `Q0.32` word.
const Q32_SCALE: f32 = 1.0 / 4_294_967_296.0;

/// Value the reserved word of a morph vertex must carry.
const RESERVED_ZERO: u32 = 0;

/// One node of the CPU multilevel ladder: the morph weight `level / delta`.
///
/// The two integers are kept rather than a rounded `f32` because the shader
/// divides them exactly as the CPU ladder does. `level == 0` is the collapsed
/// chord (the coarse boundary), `level == delta` is the fine rail, and
/// `0 < level < delta` are the synthetic rings the CPU sheet generates.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct MorphLadderWeight {
    level: u32,
    delta: u32,
}

impl MorphLadderWeight {
    /// Creates a ladder node, rejecting deltas this ABI does not admit.
    ///
    /// # Errors
    ///
    /// [`TerrainLodMorphError::DeltaZero`] for `delta == 0`,
    /// [`TerrainLodMorphError::DeltaTooLarge`] above
    /// [`TERRAIN_LOD_MORPH_MAX_DELTA`], and
    /// [`TerrainLodMorphError::LevelExceedsDelta`] when `level > delta`.
    pub fn new(level: u32, delta: u32) -> Result<Self, TerrainLodMorphError> {
        if delta == 0 {
            return Err(TerrainLodMorphError::DeltaZero);
        }
        if delta > TERRAIN_LOD_MORPH_MAX_DELTA {
            return Err(TerrainLodMorphError::DeltaTooLarge {
                delta,
                limit: TERRAIN_LOD_MORPH_MAX_DELTA,
            });
        }
        if level > delta {
            return Err(TerrainLodMorphError::LevelExceedsDelta { level, delta });
        }
        Ok(Self { level, delta })
    }

    /// Creates a ladder node from an explicit subdivision ratio.
    ///
    /// Producers that know the ratio (`2^delta`, for example from a LOD policy
    /// table) use this entry point; it is the only constructor that can reject a
    /// ratio that is not a power of two.
    ///
    /// # Errors
    ///
    /// [`TerrainLodMorphError::RatioNotPowerOfTwo`] for a zero, one or
    /// non-power-of-two ratio, [`TerrainLodMorphError::RatioTooLarge`] above
    /// [`TERRAIN_LOD_MORPH_MAX_RATIO`], plus everything [`Self::new`] rejects.
    pub fn from_ratio(level: u32, ratio: u32) -> Result<Self, TerrainLodMorphError> {
        if ratio < 2 || !ratio.is_power_of_two() {
            return Err(TerrainLodMorphError::RatioNotPowerOfTwo { ratio });
        }
        if ratio > TERRAIN_LOD_MORPH_MAX_RATIO {
            return Err(TerrainLodMorphError::RatioTooLarge {
                ratio,
                limit: TERRAIN_LOD_MORPH_MAX_RATIO,
            });
        }
        Self::new(level, ratio.trailing_zeros())
    }

    /// Ladder level, i.e. the numerator of the morph weight.
    #[must_use]
    pub const fn level(self) -> u32 {
        self.level
    }

    /// LOD difference, i.e. the denominator of the morph weight.
    #[must_use]
    pub const fn delta(self) -> u32 {
        self.delta
    }

    /// Subdivision ratio `2^delta`.
    #[must_use]
    pub const fn ratio(self) -> u32 {
        1 << self.delta
    }

    /// The morph weight, computed exactly as the CPU ladder computes it.
    #[must_use]
    pub fn weight(self) -> f32 {
        self.level as f32 / self.delta as f32
    }

    /// Whether this node is the collapsed chord (`level == 0`).
    #[must_use]
    pub const fn is_collapsed(self) -> bool {
        self.level == 0
    }

    /// Whether this node is the fine rail (`level == delta`).
    #[must_use]
    pub const fn is_fine(self) -> bool {
        self.level == self.delta
    }

    /// Left shift that turns an in-segment step into its `Q0.32` word.
    const fn local_shift(self) -> u32 {
        32 - self.delta
    }
}

/// One fine-lattice vertex of a transition band, packed for the morph kernel.
///
/// Layout (`TERRAIN_LOD_MORPH_VERTEX_BYTES = 64`, `..._WORDS = 16`):
///
/// | offset | words | field | meaning |
/// |--------|-------|-------|---------|
/// | `0` | `0..3` | `fine` | detailed fine-lattice position in metres; `.w` is padding |
/// | `16` | `4..7` | `coarse_a` | chord start anchor position in metres; `.w` is padding |
/// | `32` | `8..11` | `coarse_b` | chord end anchor position in metres; `.w` is padding |
/// | `48` | `12..15` | `params` | `[local_q32, level, delta, reserved]` |
///
/// The three positions are `vec4<f32>` slots because a `vec3<f32>` in a storage
/// array has a 16-byte alignment and a 16-byte stride, so a 36-byte vertex would
/// silently grow to 64 bytes anyway. The padding words are ABI, not slack: a
/// non-zero padding word is rejected, which catches a producer that wrote a
/// `w` component the morph does not use.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct TerrainLodMorphVertex {
    fine: [f32; 4],
    coarse_a: [f32; 4],
    coarse_b: [f32; 4],
    params: [u32; 4],
}

impl TerrainLodMorphVertex {
    /// Packs one fine-lattice vertex under a ladder node.
    ///
    /// `local_step` is the in-segment step `r` of the coarse segment, in units of
    /// `1/2^delta`, so it must be smaller than the ratio.
    ///
    /// # Errors
    ///
    /// [`TerrainLodMorphError::LocalStepOutOfRange`] when `local_step` is not
    /// below `2^delta`, [`TerrainLodMorphError::NonFiniteCoordinate`] and
    /// [`TerrainLodMorphError::CoordinateOutOfRange`] for a position outside the
    /// exact `f32` domain this ABI promises, and
    /// [`TerrainLodMorphError::ArithmeticOverflow`] if the `Q0.32` shift fails.
    pub fn new(
        fine: [f32; 3],
        coarse_a: [f32; 3],
        coarse_b: [f32; 3],
        local_step: u32,
        weight: MorphLadderWeight,
    ) -> Result<Self, TerrainLodMorphError> {
        if local_step >= weight.ratio() {
            return Err(TerrainLodMorphError::LocalStepOutOfRange {
                step: local_step,
                delta: weight.delta(),
            });
        }
        let local_q32 = local_step
            .checked_shl(weight.local_shift())
            .ok_or(TerrainLodMorphError::ArithmeticOverflow)?;
        let candidate = Self::from_admitted(fine, coarse_a, coarse_b, local_q32, weight);
        candidate.validate()?;
        Ok(candidate)
    }

    /// Assembles an already admitted vertex; the caller checked everything.
    fn from_admitted(
        fine: [f32; 3],
        coarse_a: [f32; 3],
        coarse_b: [f32; 3],
        local_q32: u32,
        weight: MorphLadderWeight,
    ) -> Self {
        Self {
            fine: [fine[0], fine[1], fine[2], 0.0],
            coarse_a: [coarse_a[0], coarse_a[1], coarse_a[2], 0.0],
            coarse_b: [coarse_b[0], coarse_b[1], coarse_b[2], 0.0],
            params: [local_q32, weight.level(), weight.delta(), RESERVED_ZERO],
        }
    }

    /// Re-validates a decoded vertex and returns its ladder node.
    ///
    /// [`TerrainLodMorphBatch::push`] runs this on every vertex, so a struct
    /// that did not come from [`Self::new`] (one cast from bytes, say) still
    /// cannot reach the device with an out-of-contract field.
    ///
    /// # Errors
    ///
    /// The same set as [`Self::new`], plus
    /// [`TerrainLodMorphError::ReservedWordNotZero`] for a non-zero reserved or
    /// padding word and
    /// [`TerrainLodMorphError::LocalQuantisationNotExact`] for a `local_q32` that
    /// is not `r << (32 - delta)`.
    pub fn validate(&self) -> Result<MorphLadderWeight, TerrainLodMorphError> {
        let [local_q32, level, delta, reserved] = self.params;
        if reserved != RESERVED_ZERO {
            return Err(TerrainLodMorphError::ReservedWordNotZero { word: reserved });
        }
        let weight = MorphLadderWeight::new(level, delta)?;
        let shift = weight.local_shift();
        if local_q32 & ((1u32 << shift) - 1) != 0 {
            return Err(TerrainLodMorphError::LocalQuantisationNotExact { local_q32, delta });
        }
        for padding in [self.fine[3], self.coarse_a[3], self.coarse_b[3]] {
            if padding.to_bits() != 0 {
                return Err(TerrainLodMorphError::ReservedWordNotZero {
                    word: padding.to_bits(),
                });
            }
        }
        admit_position([self.fine[0], self.fine[1], self.fine[2]], 0)?;
        admit_position([self.coarse_a[0], self.coarse_a[1], self.coarse_a[2]], 3)?;
        admit_position([self.coarse_b[0], self.coarse_b[1], self.coarse_b[2]], 6)?;
        Ok(weight)
    }

    /// Detailed fine-lattice position in metres.
    #[must_use]
    pub fn fine(&self) -> [f32; 3] {
        [self.fine[0], self.fine[1], self.fine[2]]
    }

    /// Chord start anchor position in metres.
    #[must_use]
    pub fn coarse_a(&self) -> [f32; 3] {
        [self.coarse_a[0], self.coarse_a[1], self.coarse_a[2]]
    }

    /// Chord end anchor position in metres.
    #[must_use]
    pub fn coarse_b(&self) -> [f32; 3] {
        [self.coarse_b[0], self.coarse_b[1], self.coarse_b[2]]
    }

    /// `Q0.32` in-segment parameter, i.e. `local_step << (32 - delta)`.
    #[must_use]
    pub const fn local_q32(&self) -> u32 {
        self.params[0]
    }

    /// Ladder node of this vertex, or `None` when it is not in contract.
    #[must_use]
    pub fn weight(&self) -> Option<MorphLadderWeight> {
        self.validate().ok()
    }

    /// In-segment step `r` in units of `1/2^delta`, or `None` out of contract.
    #[must_use]
    pub fn local_step(&self) -> Option<u32> {
        let weight = self.weight()?;
        Some(self.params[0] >> weight.local_shift())
    }

    /// The in-segment chord parameter exactly as the kernel decodes it.
    ///
    /// This is the host-side mirror of the shader's `local_q32 * 2^-32`, so a
    /// consumer can reproduce the kernel's `t` without re-deriving the fixed
    /// point convention.
    #[must_use]
    pub fn local_parameter(&self) -> f32 {
        self.params[0] as f32 * Q32_SCALE
    }

    /// Reserved word of the parameter slot; always `0` in contract.
    #[must_use]
    pub const fn reserved(&self) -> u32 {
        self.params[3]
    }
}

/// Admits one position into the exact `f32` domain of the ABI.
///
/// `base` is the first of the three axis codes the error reports: `0` for the
/// fine position, `3` for the chord start, `6` for the chord end.
fn admit_position(position: [f32; 3], base: u8) -> Result<(), TerrainLodMorphError> {
    for (offset, component) in position.into_iter().enumerate() {
        let axis = base + offset as u8;
        if !component.is_finite() {
            return Err(TerrainLodMorphError::NonFiniteCoordinate { axis });
        }
        let magnitude = if component < 0.0 {
            -component
        } else {
            component
        };
        if magnitude > TERRAIN_LOD_MORPH_MAX_ABS_COORDINATE {
            return Err(TerrainLodMorphError::CoordinateOutOfRange { axis });
        }
    }
    Ok(())
}

/// Shape of one transition band in the ladder's integer lattice.
///
/// `coarse_segments` is the coarse rail's segment count `S`, and the band's
/// vertices are the fine lattice `0..=S 2^delta` (open) or `0..S 2^delta`
/// (closed), exactly the level-`delta` ring of the CPU sheet.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MorphBandShape {
    coarse_segments: usize,
    weight: MorphLadderWeight,
    closed: bool,
}

impl MorphBandShape {
    /// An open band: `S` coarse segments and `S 2^delta + 1` fine vertices.
    ///
    /// # Errors
    ///
    /// [`TerrainLodMorphError::BandTooShort`] for zero coarse segments and
    /// [`TerrainLodMorphError::ArithmeticOverflow`] when `S 2^delta` does not
    /// fit a `usize`.
    pub fn open(
        coarse_segments: usize,
        weight: MorphLadderWeight,
    ) -> Result<Self, TerrainLodMorphError> {
        Self::new(coarse_segments, weight, false)
    }

    /// A closed band: `S` coarse segments and `S 2^delta` fine vertices.
    ///
    /// # Errors
    ///
    /// Same as [`Self::open`].
    pub fn closed(
        coarse_segments: usize,
        weight: MorphLadderWeight,
    ) -> Result<Self, TerrainLodMorphError> {
        Self::new(coarse_segments, weight, true)
    }

    fn new(
        coarse_segments: usize,
        weight: MorphLadderWeight,
        closed: bool,
    ) -> Result<Self, TerrainLodMorphError> {
        if coarse_segments == 0 {
            return Err(TerrainLodMorphError::BandTooShort { vertices: 0 });
        }
        coarse_segments
            .checked_mul(weight.ratio() as usize)
            .ok_or(TerrainLodMorphError::ArithmeticOverflow)?;
        Ok(Self {
            coarse_segments,
            weight,
            closed,
        })
    }

    /// Coarse rail segment count `S`.
    #[must_use]
    pub const fn coarse_segments(self) -> usize {
        self.coarse_segments
    }

    /// Fine ring segment count `S 2^delta`.
    #[must_use]
    pub const fn fine_segments(self) -> usize {
        self.coarse_segments << self.weight.delta()
    }

    /// Fine ring vertex count, i.e. the vertices one band contributes.
    #[must_use]
    pub const fn vertices(self) -> usize {
        self.fine_segments() + if self.closed { 0 } else { 1 }
    }

    /// Whether the band wraps from the last coarse anchor to the first.
    #[must_use]
    pub const fn is_closed(self) -> bool {
        self.closed
    }

    /// Ladder node this band lies on.
    #[must_use]
    pub const fn weight(self) -> MorphLadderWeight {
        self.weight
    }
}

/// Fail-closed limits for one morph batch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TerrainLodMorphBudget {
    /// Maximum vertices accepted in one batch.
    pub max_vertices: usize,
    /// Maximum vertex-buffer bytes accepted in one batch.
    pub max_vertex_bytes: u64,
    /// Maximum morphed-record bytes accepted in one batch.
    pub max_record_bytes: u64,
}

impl TerrainLodMorphBudget {
    /// Derives a budget from a vertex ceiling and its exact byte footprints.
    #[must_use]
    pub const fn for_vertices(max_vertices: usize) -> Self {
        Self {
            max_vertices,
            max_vertex_bytes: max_vertices as u64 * TERRAIN_LOD_MORPH_VERTEX_BYTES,
            max_record_bytes: max_vertices as u64 * TERRAIN_LOD_MORPH_RECORD_BYTES,
        }
    }
}

/// Host staging buffer of morph vertices.
///
/// Bands are appended, not replaced, so one batch can hold several transition
/// bands of different ladder nodes. A rejected band leaves every earlier band
/// byte-identical: positions are admitted before the first push.
#[derive(Debug)]
pub struct TerrainLodMorphBatch {
    vertices: Vec<TerrainLodMorphVertex>,
    budget: TerrainLodMorphBudget,
}

impl TerrainLodMorphBatch {
    /// Creates an empty batch under `budget`.
    #[must_use]
    pub fn new(budget: TerrainLodMorphBudget) -> Self {
        Self {
            vertices: Vec::new(),
            budget,
        }
    }

    /// Effective budget.
    #[must_use]
    pub const fn budget(&self) -> TerrainLodMorphBudget {
        self.budget
    }

    /// Staged vertices.
    #[must_use]
    pub fn len(&self) -> usize {
        self.vertices.len()
    }

    /// Whether nothing is staged.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty()
    }

    /// Currently allocated vertex capacity.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.vertices.capacity()
    }

    /// Staged vertex-buffer bytes.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.vertices.len() as u64 * TERRAIN_LOD_MORPH_VERTEX_BYTES
    }

    /// Staged morphed-record bytes.
    #[must_use]
    pub fn record_bytes(&self) -> u64 {
        self.vertices.len() as u64 * TERRAIN_LOD_MORPH_RECORD_BYTES
    }

    /// Staged vertices in upload order.
    #[must_use]
    pub fn vertices(&self) -> &[TerrainLodMorphVertex] {
        &self.vertices
    }

    /// Drops every staged vertex without releasing the allocation.
    pub fn clear(&mut self) {
        self.vertices.clear();
    }

    /// Reserves room for `vertices` staged vertices, rejecting the batch before
    /// any allocation when the budget would be exceeded.
    ///
    /// # Errors
    ///
    /// [`TerrainLodMorphError::VertexLimitExceeded`] and the two byte-budget
    /// variants, all measured against the *whole* staged batch.
    pub fn reserve(&mut self, vertices: usize) -> Result<(), TerrainLodMorphError> {
        self.admit(vertices)?;
        if vertices > self.vertices.capacity() {
            self.vertices.reserve(vertices - self.vertices.len());
        }
        Ok(())
    }

    /// Validates and appends one vertex.
    ///
    /// # Errors
    ///
    /// Everything [`TerrainLodMorphVertex::validate`] rejects, plus the budget
    /// variants [`Self::reserve`] rejects.
    pub fn push(&mut self, vertex: TerrainLodMorphVertex) -> Result<(), TerrainLodMorphError> {
        vertex.validate()?;
        self.admit(1)?;
        self.vertices.push(vertex);
        Ok(())
    }

    /// Derives and appends one open band from the two rails.
    ///
    /// Both rails are plain positions in the ladder's order; the integer
    /// correspondence (`coarse[k]`, `coarse[k + 1]` and the in-segment step `r`)
    /// is the CPU sheet's, so the caller passes the rails it already fed to
    /// `DcMultiLevelTransition`. The final fine vertex repeats the last coarse
    /// anchor with a zero chord parameter, matching the CPU ring's last vertex.
    ///
    /// # Errors
    ///
    /// [`TerrainLodMorphError::RailAliased`] when the two slices are the same
    /// allocation, [`TerrainLodMorphError::BandTooShort`] below two coarse
    /// vertices, [`TerrainLodMorphError::SubdivisionMismatch`] when the fine rail
    /// is not `S 2^delta + 1` vertices, plus every vertex/budget error. On error
    /// the batch is unchanged.
    pub fn push_band(
        &mut self,
        coarse: &[[f32; 3]],
        fine: &[[f32; 3]],
        weight: MorphLadderWeight,
    ) -> Result<usize, TerrainLodMorphError> {
        self.push_ladder_band(coarse, fine, weight, false)
    }

    /// Derives and appends one closed band from the two rails.
    ///
    /// # Errors
    ///
    /// Same as [`Self::push_band`]; the fine rail must be exactly `S 2^delta`
    /// vertices because a closed ring has no duplicated end vertex.
    pub fn push_closed_band(
        &mut self,
        coarse: &[[f32; 3]],
        fine: &[[f32; 3]],
        weight: MorphLadderWeight,
    ) -> Result<usize, TerrainLodMorphError> {
        self.push_ladder_band(coarse, fine, weight, true)
    }

    fn push_ladder_band(
        &mut self,
        coarse: &[[f32; 3]],
        fine: &[[f32; 3]],
        weight: MorphLadderWeight,
        closed: bool,
    ) -> Result<usize, TerrainLodMorphError> {
        let smallest = if closed { 3 } else { 2 };
        if coarse.len() < smallest {
            return Err(TerrainLodMorphError::BandTooShort {
                vertices: coarse.len(),
            });
        }
        if core::ptr::eq(coarse.as_ptr(), fine.as_ptr()) {
            return Err(TerrainLodMorphError::RailAliased);
        }
        let coarse_segments = coarse.len() - usize::from(!closed);
        let shape = if closed {
            MorphBandShape::closed(coarse_segments, weight)?
        } else {
            MorphBandShape::open(coarse_segments, weight)?
        };
        if fine.len() != shape.vertices() {
            return Err(TerrainLodMorphError::SubdivisionMismatch {
                required: shape.vertices(),
                actual: fine.len(),
            });
        }
        for position in coarse {
            admit_position(*position, 3)?;
        }
        for position in fine {
            admit_position(*position, 0)?;
        }
        self.admit(shape.vertices())?;
        let ratio = weight.ratio() as usize;
        for (segment, anchor) in coarse.iter().take(coarse_segments).copied().enumerate() {
            let next = coarse[(segment + 1) % coarse.len()];
            for step in 0..weight.ratio() {
                let lattice = segment * ratio + step as usize;
                self.vertices.push(TerrainLodMorphVertex::from_admitted(
                    fine[lattice],
                    anchor,
                    next,
                    step << weight.local_shift(),
                    weight,
                ));
            }
        }
        if !closed {
            let tail = coarse[coarse.len() - 1];
            self.vertices.push(TerrainLodMorphVertex::from_admitted(
                fine[fine.len() - 1],
                tail,
                tail,
                0,
                weight,
            ));
        }
        Ok(shape.vertices())
    }

    fn admit(&self, additional: usize) -> Result<(), TerrainLodMorphError> {
        let required = self
            .vertices
            .len()
            .checked_add(additional)
            .ok_or(TerrainLodMorphError::ArithmeticOverflow)?;
        if required > self.budget.max_vertices {
            return Err(TerrainLodMorphError::VertexLimitExceeded {
                required,
                limit: self.budget.max_vertices,
            });
        }
        let bytes = (required as u64)
            .checked_mul(TERRAIN_LOD_MORPH_VERTEX_BYTES)
            .ok_or(TerrainLodMorphError::ArithmeticOverflow)?;
        if bytes > self.budget.max_vertex_bytes {
            return Err(TerrainLodMorphError::VertexByteBudgetExceeded {
                required: bytes,
                limit: self.budget.max_vertex_bytes,
            });
        }
        let records = (required as u64)
            .checked_mul(TERRAIN_LOD_MORPH_RECORD_BYTES)
            .ok_or(TerrainLodMorphError::ArithmeticOverflow)?;
        if records > self.budget.max_record_bytes {
            return Err(TerrainLodMorphError::RecordByteBudgetExceeded {
                required: records,
                limit: self.budget.max_record_bytes,
            });
        }
        Ok(())
    }
}

/// Device-side morph stage: fixed capacity, owned buffers, no per-frame
/// allocation.
///
/// The stage owns both the vertex buffer and the record buffer, so an input and
/// an output that alias cannot be expressed through this API at all; there are
/// no dynamic offsets and no indirect dispatch either.
pub struct GpuTerrainLodMorph {
    queue: wgpu::Queue,
    capacity: usize,
    vertices: wgpu::Buffer,
    records: wgpu::Buffer,
    params: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
}

impl GpuTerrainLodMorph {
    /// Creates the fixed-capacity morph stage.
    ///
    /// # Errors
    ///
    /// [`TerrainLodMorphError::VertexLimitExceeded`] above
    /// [`TERRAIN_LOD_MORPH_MAX_VERTICES`], the byte-budget variants when the
    /// owned buffers would exceed `max_buffer_bytes`, and
    /// [`TerrainLodMorphError::ArithmeticOverflow`] when the footprint does not
    /// fit a `u64`. Every check happens before the first device allocation.
    pub fn new(
        context: &GpuContext,
        capacity: NonZeroUsize,
        max_buffer_bytes: u64,
    ) -> Result<Self, TerrainLodMorphError> {
        let capacity = capacity.get();
        if capacity > TERRAIN_LOD_MORPH_MAX_VERTICES {
            return Err(TerrainLodMorphError::VertexLimitExceeded {
                required: capacity,
                limit: TERRAIN_LOD_MORPH_MAX_VERTICES,
            });
        }
        let vertex_bytes = (capacity as u64)
            .checked_mul(TERRAIN_LOD_MORPH_VERTEX_BYTES)
            .ok_or(TerrainLodMorphError::ArithmeticOverflow)?;
        let record_bytes = (capacity as u64)
            .checked_mul(TERRAIN_LOD_MORPH_RECORD_BYTES)
            .ok_or(TerrainLodMorphError::ArithmeticOverflow)?;
        let owned_bytes = vertex_bytes
            .checked_add(record_bytes)
            .and_then(|total| total.checked_add(TERRAIN_LOD_MORPH_PARAMS_BYTES))
            .ok_or(TerrainLodMorphError::ArithmeticOverflow)?;
        if owned_bytes > max_buffer_bytes {
            return Err(TerrainLodMorphError::BufferBudgetExceeded {
                required: owned_bytes,
                limit: max_buffer_bytes,
            });
        }

        let device = context.device();
        let vertices = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain lod morph vertices"),
            size: vertex_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let records = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain lod morph records"),
            size: record_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain lod morph dispatch"),
            contents: bytemuck::bytes_of(&[0u32; 4]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain lod morph bindings"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(TERRAIN_LOD_MORPH_PARAMS_BYTES),
                    },
                    count: None,
                },
                storage_entry(1, TERRAIN_LOD_MORPH_VERTEX_BYTES, true),
                storage_entry(2, TERRAIN_LOD_MORPH_RECORD_BYTES, false),
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain lod morph"),
            source: wgpu::ShaderSource::Wgsl(TERRAIN_LOD_MORPH_WGSL.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain lod morph layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("terrain lod morph pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some(TERRAIN_LOD_MORPH_ENTRY),
            compilation_options: Default::default(),
            cache: None,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain lod morph stage"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: vertices.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: records.as_entire_binding(),
                },
            ],
        });
        Ok(Self {
            queue: context.queue().clone(),
            capacity,
            vertices,
            records,
            params,
            pipeline,
            bind_group,
        })
    }

    /// Fixed vertex capacity of this stage.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Owned logical bytes: vertices, records and the dispatch uniform.
    #[must_use]
    pub fn logical_bytes(&self) -> u64 {
        self.vertices.size() + self.records.size() + self.params.size()
    }

    /// Vertex buffer, for a caller that stages it itself.
    #[must_use]
    pub const fn vertices(&self) -> &wgpu::Buffer {
        &self.vertices
    }

    /// Morphed record buffer, readable by a vertex-stage consumer.
    #[must_use]
    pub const fn records(&self) -> &wgpu::Buffer {
        &self.records
    }

    /// Uploads the first `vertices` staged vertices and the dispatch count.
    ///
    /// Must run before the encoder that calls [`Self::encode`] is submitted.
    ///
    /// # Errors
    ///
    /// [`TerrainLodMorphError::VertexCountExceedsCapacity`] above the stage's
    /// capacity, [`TerrainLodMorphError::BatchTooSmall`] when the batch holds
    /// fewer vertices, and [`TerrainLodMorphError::ArithmeticOverflow`] when the
    /// count does not fit a `u32`.
    pub fn upload(
        &self,
        batch: &TerrainLodMorphBatch,
        vertices: usize,
    ) -> Result<(), TerrainLodMorphError> {
        if vertices > self.capacity {
            return Err(TerrainLodMorphError::VertexCountExceedsCapacity {
                required: vertices,
                capacity: self.capacity,
            });
        }
        if vertices > batch.len() {
            return Err(TerrainLodMorphError::BatchTooSmall {
                required: vertices,
                available: batch.len(),
            });
        }
        if vertices == 0 {
            return Ok(());
        }
        self.queue.write_buffer(
            &self.vertices,
            0,
            bytemuck::cast_slice(&batch.vertices()[..vertices]),
        );
        let count =
            u32::try_from(vertices).map_err(|_| TerrainLodMorphError::ArithmeticOverflow)?;
        self.queue
            .write_buffer(&self.params, 0, bytemuck::bytes_of(&count));
        Ok(())
    }

    /// Encodes the morph dispatch for `vertices` vertices.
    ///
    /// Zero vertices encode nothing, so an empty transition band costs no
    /// dispatch.
    ///
    /// # Errors
    ///
    /// [`TerrainLodMorphError::VertexCountExceedsCapacity`] and
    /// [`TerrainLodMorphError::ArithmeticOverflow`].
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        vertices: usize,
    ) -> Result<(), TerrainLodMorphError> {
        if vertices > self.capacity {
            return Err(TerrainLodMorphError::VertexCountExceedsCapacity {
                required: vertices,
                capacity: self.capacity,
            });
        }
        if vertices == 0 {
            return Ok(());
        }
        let vertices_u32 =
            u32::try_from(vertices).map_err(|_| TerrainLodMorphError::ArithmeticOverflow)?;
        let workgroups = vertices_u32.div_ceil(TERRAIN_LOD_MORPH_WORKGROUP);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("terrain lod morph"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
        drop(pass);
        Ok(())
    }

    /// Encodes a copy of the morphed records into a caller-owned readback buffer.
    ///
    /// # Errors
    ///
    /// [`TerrainLodMorphError::VertexCountExceedsCapacity`],
    /// [`TerrainLodMorphError::ReadbackTooSmall`] and
    /// [`TerrainLodMorphError::ArithmeticOverflow`].
    pub fn encode_readback(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        destination: &wgpu::Buffer,
        offset: u64,
        vertices: usize,
    ) -> Result<(), TerrainLodMorphError> {
        if vertices > self.capacity {
            return Err(TerrainLodMorphError::VertexCountExceedsCapacity {
                required: vertices,
                capacity: self.capacity,
            });
        }
        let bytes = (vertices as u64)
            .checked_mul(TERRAIN_LOD_MORPH_RECORD_BYTES)
            .ok_or(TerrainLodMorphError::ArithmeticOverflow)?;
        let required = offset
            .checked_add(bytes)
            .ok_or(TerrainLodMorphError::ArithmeticOverflow)?;
        if destination.size() < required {
            return Err(TerrainLodMorphError::ReadbackTooSmall {
                required,
                available: destination.size(),
            });
        }
        if bytes == 0 {
            return Ok(());
        }
        encoder.copy_buffer_to_buffer(&self.records, 0, destination, offset, bytes);
        Ok(())
    }
}

/// One compute-stage storage binding of exactly `bytes`.
fn storage_entry(binding: u32, bytes: u64, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(bytes),
        },
        count: None,
    }
}

/// Fail-closed error of the terrain LOD morph host and stage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TerrainLodMorphError {
    /// A ladder node was asked for with `delta == 0`.
    DeltaZero,
    /// The LOD difference exceeds this ABI's ladder.
    DeltaTooLarge {
        /// Requested difference.
        delta: u32,
        /// Largest admitted difference.
        limit: u32,
    },
    /// A ladder node asked for a level finer than its delta.
    LevelExceedsDelta {
        /// Requested level.
        level: u32,
        /// Requested difference.
        delta: u32,
    },
    /// A subdivision ratio is not a power of two.
    RatioNotPowerOfTwo {
        /// Rejected ratio.
        ratio: u32,
    },
    /// A subdivision ratio exceeds `2^TERRAIN_LOD_MORPH_MAX_DELTA`.
    RatioTooLarge {
        /// Rejected ratio.
        ratio: u32,
        /// Largest admitted ratio.
        limit: u32,
    },
    /// An in-segment step is not below the band's ratio.
    LocalStepOutOfRange {
        /// Rejected step.
        step: u32,
        /// Band's LOD difference.
        delta: u32,
    },
    /// A `Q0.32` word is not an exact `r << (32 - delta)`.
    LocalQuantisationNotExact {
        /// Rejected word.
        local_q32: u32,
        /// Band's LOD difference.
        delta: u32,
    },
    /// A coordinate is not finite.
    NonFiniteCoordinate {
        /// Axis code: `0..2` fine, `3..5` chord start, `6..8` chord end.
        axis: u8,
    },
    /// A coordinate is outside the exact `f32` domain of this ABI.
    CoordinateOutOfRange {
        /// Axis code: `0..2` fine, `3..5` chord start, `6..8` chord end.
        axis: u8,
    },
    /// A reserved or padding word is not zero.
    ReservedWordNotZero {
        /// Rejected word.
        word: u32,
    },
    /// The two rails are the same allocation.
    RailAliased,
    /// A band has fewer vertices than its closure requires.
    BandTooShort {
        /// Vertices the caller supplied.
        vertices: usize,
    },
    /// The fine rail is not the `S 2^delta` the ladder requires.
    SubdivisionMismatch {
        /// Vertices the ladder requires.
        required: usize,
        /// Vertices the caller supplied.
        actual: usize,
    },
    /// The batch needs more vertices than the budget allows.
    VertexLimitExceeded {
        /// Vertices the batch would hold.
        required: usize,
        /// Vertices the budget allows.
        limit: usize,
    },
    /// The batch needs more vertex bytes than the budget allows.
    VertexByteBudgetExceeded {
        /// Bytes the batch would hold.
        required: u64,
        /// Bytes the budget allows.
        limit: u64,
    },
    /// The batch needs more record bytes than the budget allows.
    RecordByteBudgetExceeded {
        /// Bytes the batch would hold.
        required: u64,
        /// Bytes the budget allows.
        limit: u64,
    },
    /// The device-side stage would exceed the caller's buffer budget.
    BufferBudgetExceeded {
        /// Bytes the stage needs.
        required: u64,
        /// Bytes the caller allows.
        limit: u64,
    },
    /// The stage cannot hold the requested vertex count.
    VertexCountExceedsCapacity {
        /// Vertices requested.
        required: usize,
        /// Vertices the stage owns.
        capacity: usize,
    },
    /// The staging buffer holds fewer vertices than requested.
    BatchTooSmall {
        /// Vertices requested.
        required: usize,
        /// Vertices staged.
        available: usize,
    },
    /// The readback destination cannot hold the requested range.
    ReadbackTooSmall {
        /// Bytes the copy needs.
        required: u64,
        /// Bytes the buffer has.
        available: u64,
    },
    /// An integer intermediate does not fit the ABI word width.
    ArithmeticOverflow,
}

impl fmt::Display for TerrainLodMorphError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DeltaZero => formatter.write_str("terrain lod morph needs a non-zero lod delta"),
            Self::DeltaTooLarge { delta, limit } => write!(
                formatter,
                "terrain lod morph delta {delta} exceeds the admitted {limit}"
            ),
            Self::LevelExceedsDelta { level, delta } => write!(
                formatter,
                "terrain lod morph level {level} is finer than delta {delta}"
            ),
            Self::RatioNotPowerOfTwo { ratio } => write!(
                formatter,
                "terrain lod morph ratio {ratio} is not a power of two"
            ),
            Self::RatioTooLarge { ratio, limit } => write!(
                formatter,
                "terrain lod morph ratio {ratio} exceeds the admitted {limit}"
            ),
            Self::LocalStepOutOfRange { step, delta } => write!(
                formatter,
                "terrain lod morph step {step} is not below the ratio of delta {delta}"
            ),
            Self::LocalQuantisationNotExact { local_q32, delta } => write!(
                formatter,
                "terrain lod morph word {local_q32} is not a multiple of the delta {delta} step"
            ),
            Self::NonFiniteCoordinate { axis } => {
                write!(formatter, "terrain lod morph axis {axis} is not finite")
            }
            Self::CoordinateOutOfRange { axis } => write!(
                formatter,
                "terrain lod morph axis {axis} leaves the exact coordinate domain"
            ),
            Self::ReservedWordNotZero { word } => write!(
                formatter,
                "terrain lod morph reserved word is {word}, not zero"
            ),
            Self::RailAliased => {
                formatter.write_str("terrain lod morph rails share one allocation")
            }
            Self::BandTooShort { vertices } => write!(
                formatter,
                "terrain lod morph band has {vertices} vertices, too few for its closure"
            ),
            Self::SubdivisionMismatch { required, actual } => write!(
                formatter,
                "terrain lod morph band needs {required} fine vertices, {actual} supplied"
            ),
            Self::VertexLimitExceeded { required, limit } => write!(
                formatter,
                "terrain lod morph needs {required} staged vertices, {limit} admitted"
            ),
            Self::VertexByteBudgetExceeded { required, limit } => write!(
                formatter,
                "terrain lod morph needs {required} vertex bytes, {limit} admitted"
            ),
            Self::RecordByteBudgetExceeded { required, limit } => write!(
                formatter,
                "terrain lod morph needs {required} record bytes, {limit} admitted"
            ),
            Self::BufferBudgetExceeded { required, limit } => write!(
                formatter,
                "terrain lod morph stage needs {required} bytes, {limit} admitted"
            ),
            Self::VertexCountExceedsCapacity { required, capacity } => write!(
                formatter,
                "terrain lod morph needs {required} vertices, the stage owns {capacity}"
            ),
            Self::BatchTooSmall {
                required,
                available,
            } => write!(
                formatter,
                "terrain lod morph needs {required} staged vertices, {available} are staged"
            ),
            Self::ReadbackTooSmall {
                required,
                available,
            } => write!(
                formatter,
                "terrain lod morph needs {required} readback bytes, buffer has {available}"
            ),
            Self::ArithmeticOverflow => {
                formatter.write_str("terrain lod morph arithmetic overflow")
            }
        }
    }
}

impl core::error::Error for TerrainLodMorphError {}

#[cfg(test)]
#[path = "../text/unit/terrain_lod_morph.rs"]
mod terrain_lod_morph_tests;
