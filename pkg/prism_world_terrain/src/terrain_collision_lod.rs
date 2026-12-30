//! Collision representations that agree with the display-side LOD morph.
//!
//! [`crate::terrain_collision`] exports *one* LOD's geometry verbatim. That is
//! the right contract for a settled tile and the wrong one for a tile that is
//! changing LOD: the display side does not draw its seam row where its lattice
//! puts it. `prism_world_gpu::terrain_lod_morph` moves every fine seam vertex
//! along
//!
//! ```text
//! t       = local_q32 * 2^-32                       in-segment parameter, r / 2^delta
//! w       = level / delta                           the morph weight, i/d
//! chord   = coarse_a + (coarse_b - coarse_a) * t    the parent's chord
//! morphed = chord + (fine - chord) * w              the visible position
//! ```
//!
//! so the visible ground at a seam is a *continuously moving* surface, and a
//! collision mesh exported from either LOD is wrong for most of that motion.
//! This module makes the vertical component of that motion a first-class
//! collision contract.
//!
//! # The two modes, and the exact bound
//!
//! Both modes keep the fine lattice (a morph changes positions, not topology)
//! and differ only in the height they bake into the seam row.
//!
//! [`CollisionMorphMode::DisplayBlend`] bakes `chord + (fine - chord) * w` with
//! the same `f32` operand order as the kernel, so the collision surface and the
//! visible surface are *the same numbers*: the error is zero, not small. The
//! only residue left is the backend's freedom to contract the second lerp into
//! an FMA, which is bounded by
//! [`COLLISION_LOD_DEVICE_RELATIVE_ERROR`] (`2^-23`) times the band amplitude.
//!
//! [`CollisionMorphMode::ConservativeEnvelope`] bakes `max(chord, fine)`, which
//! is invariant under `w`: switching LOD never moves the collision surface at
//! all, and it is provably never below any visible state, because a lerp of two
//! heights lies between them. Its cost is that it is not *equal* to the visible
//! surface either: it sits up to one amplitude above it.
//!
//! For one sample, with `A = fine - chord` and `d = local_q32 / 2^32`:
//!
//! | mode | `h_collision - h_display(w_d)` |
//! | --- | --- |
//! | `DisplayBlend` at `w` | `A * (w - w_d)` — zero when `w_d == w` |
//! | `ConservativeEnvelope` | `A^+ * (1 - w_d) - A^- * w_d`, magnitude `<= |A|` |
//!
//! which is the closed form the doc asks for: `|A|` is
//! `|fine - chord(d)|`, and `d` enters only through the chord, so
//! `sup` over a cell is attained at a fine sample (both terms are affine on the
//! same lattice, with the same split).
//!
//! # Atomicity
//!
//! A representation is built by one all-or-nothing call and installed by
//! [`CollisionLodState::replace`], which validates the *incoming*
//! representation against the budget and then performs a single assignment.
//! There is no `Option` to pass through `None`, so "both sides unavailable"
//! cannot be expressed, let alone observed; a rejected replacement leaves the
//! previous representation and its [`CollisionLodState::fingerprint`] bit for
//! bit unchanged.
//!
//! # Frames and units
//!
//! A representation is a uniform heightfield lattice with one metre per cell, in
//! the region's local frame, ordered `z * side + x` exactly like
//! [`crate::HeightfieldMesh`]. Every xz coordinate is `index as f32`, which is
//! exact, so the lattice a query re-derives is the lattice this module built.

use alloc::vec::Vec;
use core::fmt;

use crate::surface_query::SurfaceRay;
use crate::terrain_collision::{
    export_collision, CollisionExportLimits, CollisionFormat, CollisionHeightSample,
    CollisionRayHit, TerrainCollision, TerrainCollisionError,
};
use crate::terrain_representation_transition::{RegionSurface, RepresentationTransitionError};
use crate::tile::{TileEdge, TileKey};

/// Version of the morph-consistent collision layout.
pub const TERRAIN_COLLISION_LOD_VERSION: u32 = 1;

/// Largest admitted LOD difference, mirroring the display morph's own limit.
///
/// `2^8 = 256` keeps every fine row an exact `f32` shift of the coarse one and
/// every `Q0.32` in-segment word exactly representable.
pub const COLLISION_LOD_MAX_DELTA: u32 = 8;

/// Relative residue a device backend may add by contracting the morph lerp.
///
/// The host evaluation of [`MorphSample::blend`] keeps the kernel's operand
/// order, so the only difference a GPU can introduce is a fused multiply-add in
/// `chord + (fine - chord) * w`. An FMA rounds once instead of twice, so the
/// result differs by at most `0.5 * ulp` of the lerp result; with the operands
/// bounded by the band amplitude this is `<= 2^-23 * amplitude`.
pub const COLLISION_LOD_DEVICE_RELATIVE_ERROR: f32 = 1.0 / 8_388_608.0;

/// Bytes one band sample occupies.
pub const COLLISION_LOD_SAMPLE_BYTES: usize = 16;

/// `2^-32`, the scale of one `Q0.32` word.
const Q32_SCALE: f32 = 1.0 / 4_294_967_296.0;

/// Bytes one exported vertex occupies: a position and a normal.
const VERTEX_BYTES: usize = 24;

/// Bytes one exported triangle occupies: three `u32` indices.
const TRIANGLE_BYTES: usize = 12;

/// Bytes one heightfield-patch sample adds: its height.
const HEIGHT_BYTES: usize = 4;

/// FNV-1a offset basis, used by the state fingerprint.
pub(crate) const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a prime, used by the state fingerprint.
pub(crate) const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// The ladder node a seam band is being drawn at.
///
/// `level == 0` is the parent's chord, `level == delta` is the fine rail, and
/// anything in between is a genuine mid-morph state. The weight is the rational
/// `level / delta` evaluated exactly as the GPU kernel evaluates it, so a host
/// and a device never round it differently.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct MorphWeight {
    level: u32,
    delta: u32,
}

impl MorphWeight {
    /// Creates a ladder node, rejecting weights this contract does not admit.
    ///
    /// # Errors
    ///
    /// [`CollisionLodError::DeltaOutOfRange`] for a zero delta or one above
    /// [`COLLISION_LOD_MAX_DELTA`], and [`CollisionLodError::LevelExceedsDelta`]
    /// when `level > delta`.
    pub fn new(level: u32, delta: u32) -> Result<Self, CollisionLodError> {
        if delta == 0 || delta > COLLISION_LOD_MAX_DELTA {
            return Err(CollisionLodError::DeltaOutOfRange {
                delta,
                limit: COLLISION_LOD_MAX_DELTA,
            });
        }
        if level > delta {
            return Err(CollisionLodError::LevelExceedsDelta { level, delta });
        }
        Ok(Self { level, delta })
    }

    /// The collapsed chord, i.e. the parent's geometry.
    ///
    /// # Errors
    ///
    /// [`CollisionLodError::DeltaOutOfRange`] when `delta` is out of contract.
    pub fn collapsed(delta: u32) -> Result<Self, CollisionLodError> {
        Self::new(0, delta)
    }

    /// The fine rail, i.e. this LOD's own geometry.
    ///
    /// # Errors
    ///
    /// [`CollisionLodError::DeltaOutOfRange`] when `delta` is out of contract.
    pub fn fine(delta: u32) -> Result<Self, CollisionLodError> {
        Self::new(delta, delta)
    }

    /// Ladder level, the numerator of the morph weight.
    #[must_use]
    pub const fn level(self) -> u32 {
        self.level
    }

    /// LOD difference, the denominator of the morph weight.
    #[must_use]
    pub const fn delta(self) -> u32 {
        self.delta
    }

    /// The morph weight `level / delta`, rounded exactly like the kernel.
    #[must_use]
    pub fn weight(self) -> f32 {
        self.level as f32 / self.delta as f32
    }

    /// Whether this node is the collapsed chord.
    #[must_use]
    pub const fn is_collapsed(self) -> bool {
        self.level == 0
    }

    /// Whether this node is the fine rail.
    #[must_use]
    pub const fn is_fine(self) -> bool {
        self.level == self.delta
    }

    /// Left shift that turns an in-segment step into its `Q0.32` word.
    #[must_use]
    pub const fn local_shift(self) -> u32 {
        32 - self.delta
    }

    /// The `Q0.32` word of in-segment step `step`.
    ///
    /// # Errors
    ///
    /// [`CollisionLodError::LocalStepOutOfRange`] when `step` does not fit in
    /// `2^delta`.
    pub fn local_q32(self, step: u32) -> Result<u32, CollisionLodError> {
        if step >= (1_u32 << self.delta) {
            return Err(CollisionLodError::LocalStepOutOfRange {
                step,
                delta: self.delta,
            });
        }
        Ok(step << self.local_shift())
    }
}

/// What a collision representation bakes into its seam row.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum CollisionMorphMode {
    /// The display morph's own blend: zero error against the visible surface.
    DisplayBlend,
    /// The conservative envelope `max(chord, fine)`: switch-invariant, never
    /// below any visible state, up to one amplitude above it.
    ConservativeEnvelope,
}

impl CollisionMorphMode {
    /// Stable label, used by the fingerprint and by diagnostics.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::DisplayBlend => "display-blend",
            Self::ConservativeEnvelope => "conservative-envelope",
        }
    }

    /// The declared height bound of this mode for a band of `amplitude`.
    ///
    /// `DisplayBlend` is exact (`0.0`); `ConservativeEnvelope` is the band
    /// amplitude, because the envelope is invariant under the weight while the
    /// visible surface sweeps the whole interval between the two rails.
    #[must_use]
    pub fn bound(self, amplitude: f32) -> f32 {
        match self {
            Self::DisplayBlend => 0.0,
            Self::ConservativeEnvelope => amplitude,
        }
    }

    /// The declared height bound over the whole morph sweep, not just at one
    /// weight.
    ///
    /// A representation is only exact at the weight it was baked at; while the
    /// display is elsewhere on the ladder, either mode can be up to one band
    /// amplitude away, so this is the number a budget must hold:
    /// `|h_collision - h_display(w_d)| <= amplitude` for every `w_d`.
    #[must_use]
    pub fn switching_bound(self, amplitude: f32) -> f32 {
        amplitude
    }
}

/// One fine seam sample, in the vertical axis.
///
/// The fields are the morph ABI's own inputs: the two chord anchors, the fine
/// height and the `Q0.32` in-segment word. Horizontal motion is topology and is
/// carried by the stitch that owns the seam; a height query only depends on the
/// vertical component, which is what this record models.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MorphSample {
    chord_a: f32,
    chord_b: f32,
    fine: f32,
    local_q32: u32,
}

impl MorphSample {
    /// Creates a sample from its four ABI fields.
    #[must_use]
    pub const fn new(chord_a: f32, chord_b: f32, fine: f32, local_q32: u32) -> Self {
        Self {
            chord_a,
            chord_b,
            fine,
            local_q32,
        }
    }

    /// Chord start anchor, i.e. the parent's sample before the segment.
    #[must_use]
    pub const fn chord_a(self) -> f32 {
        self.chord_a
    }

    /// Chord end anchor, i.e. the parent's sample after the segment.
    #[must_use]
    pub const fn chord_b(self) -> f32 {
        self.chord_b
    }

    /// This LOD's own height at the sample.
    #[must_use]
    pub const fn fine(self) -> f32 {
        self.fine
    }

    /// The `Q0.32` in-segment word.
    #[must_use]
    pub const fn local_q32(self) -> u32 {
        self.local_q32
    }

    /// The in-segment parameter, decoded exactly like the kernel decodes it.
    #[must_use]
    pub fn parameter(self) -> f32 {
        self.local_q32 as f32 * Q32_SCALE
    }

    /// The parent's chord at this in-segment position.
    #[must_use]
    pub fn chord(self) -> f32 {
        self.chord_a + (self.chord_b - self.chord_a) * self.parameter()
    }

    /// `fine - chord`: the morph amplitude of this sample.
    #[must_use]
    pub fn deviation(self) -> f32 {
        self.fine - self.chord()
    }

    /// The visible height at weight `weight`, in the kernel's operand order.
    #[must_use]
    pub fn blend(self, weight: f32) -> f32 {
        let chord = self.chord();
        chord + (self.fine - chord) * weight
    }

    /// The conservative envelope `max(chord, fine)`.
    #[must_use]
    pub fn envelope(self) -> f32 {
        let chord = self.chord();
        if self.fine > chord {
            self.fine
        } else {
            chord
        }
    }

    /// The height this sample contributes to a representation.
    #[must_use]
    pub fn height(self, mode: CollisionMorphMode, weight: f32) -> f32 {
        match mode {
            CollisionMorphMode::DisplayBlend => self.blend(weight),
            CollisionMorphMode::ConservativeEnvelope => self.envelope(),
        }
    }

    /// The signed difference between a collision bake and the display bake.
    ///
    /// `display_weight` is the weight the renderer is drawing at, which for a
    /// settled tile is the representation's own weight and for a morph in
    /// flight is the current one.
    #[must_use]
    pub fn height_error(self, mode: CollisionMorphMode, weight: f32, display_weight: f32) -> f32 {
        self.height(mode, weight) - self.blend(display_weight)
    }
}

/// One seam band: the coarse rail the parent draws and the fine rail this tile
/// draws, sampled at this tile's LOD.
///
/// A band is the vertical reading of a 2:1 or multi-level transition: the two
/// rails are height sequences, the anchors coincide bit for bit, and every
/// in-between sample carries its own `Q0.32` word. Nothing here is a tolerance -
/// a band whose rails disagree at an anchor is refused.
#[derive(Clone, Debug, PartialEq)]
pub struct CollisionLodBand {
    tile: TileKey,
    edge: TileEdge,
    delta: u32,
    coarse: Vec<f32>,
    samples: Vec<MorphSample>,
    amplitude: f32,
    bytes: usize,
}

impl CollisionLodBand {
    /// Builds a validated band from its two rails.
    ///
    /// `coarse` is the parent's rail, `fine` this tile's own boundary row; both
    /// are ordered corner to corner along `edge`, which is this tile's edge. The
    /// rails must agree bit for bit at every coarse anchor, because a band whose
    /// anchors move is a crack, not a transition.
    ///
    /// # Errors
    ///
    /// [`CollisionLodError::LimitsInvalid`], [`CollisionLodError::DeltaOutOfRange`],
    /// [`CollisionLodError::FineCountMismatch`],
    /// [`CollisionLodError::CoarseCountMismatch`],
    /// [`CollisionLodError::AnchorMismatch`], [`CollisionLodError::NonFiniteHeight`],
    /// [`CollisionLodError::CoordinateRange`],
    /// [`CollisionLodError::MorphAmplitudeLimit`], [`CollisionLodError::SampleLimit`],
    /// [`CollisionLodError::ByteLimit`], [`CollisionLodError::SizeOverflow`] and
    /// [`CollisionLodError::AllocationFailed`].
    pub fn new(
        tile: TileKey,
        edge: TileEdge,
        delta: u32,
        coarse: &[f32],
        fine: &[f32],
        limits: CollisionLodLimits,
    ) -> Result<Self, CollisionLodError> {
        if !limits.is_valid() {
            return Err(CollisionLodError::LimitsInvalid);
        }
        if delta == 0 || delta > COLLISION_LOD_MAX_DELTA {
            return Err(CollisionLodError::DeltaOutOfRange {
                delta,
                limit: COLLISION_LOD_MAX_DELTA,
            });
        }
        let side = side_of(tile)?;
        if fine.len() != side {
            return Err(CollisionLodError::FineCountMismatch {
                expected: side,
                found: fine.len(),
            });
        }
        let ratio = 1_usize << delta;
        let segments = side - 1;
        if !segments.is_multiple_of(ratio) {
            return Err(CollisionLodError::NotDivisible {
                segments,
                ratio,
                lod: tile.level(),
            });
        }
        let expected_coarse = segments / ratio + 1;
        if coarse.len() != expected_coarse {
            return Err(CollisionLodError::CoarseCountMismatch {
                expected: expected_coarse,
                found: coarse.len(),
            });
        }
        let samples = side;
        if samples > limits.max_samples {
            return Err(CollisionLodError::SampleLimit {
                needed: samples,
                limit: limits.max_samples,
            });
        }
        let bytes = samples
            .checked_mul(COLLISION_LOD_SAMPLE_BYTES)
            .ok_or(CollisionLodError::SizeOverflow)?;
        if bytes > limits.max_bytes {
            return Err(CollisionLodError::ByteLimit {
                needed: bytes,
                limit: limits.max_bytes,
            });
        }
        for (index, height) in coarse.iter().enumerate() {
            check_height(*height, index, limits.max_abs_coordinate)?;
        }
        for (index, height) in fine.iter().enumerate() {
            check_height(*height, index, limits.max_abs_coordinate)?;
        }
        for (anchor, height) in coarse.iter().enumerate() {
            let index = anchor * ratio;
            if fine[index].to_bits() != height.to_bits() {
                return Err(CollisionLodError::AnchorMismatch { index });
            }
        }
        let mut samples_out: Vec<MorphSample> = Vec::new();
        samples_out
            .try_reserve(samples)
            .map_err(|_| CollisionLodError::AllocationFailed)?;
        let mut amplitude = 0.0_f32;
        for (index, height) in fine.iter().enumerate().take(samples) {
            let anchor = index / ratio;
            let start = coarse[anchor];
            let next = if anchor + 1 < coarse.len() {
                coarse[anchor + 1]
            } else {
                start
            };
            let step = (index % ratio) as u32;
            let q32 = step << (32 - delta);
            let sample = MorphSample::new(start, next, *height, q32);
            let deviation = sample.deviation().abs();
            if deviation > amplitude {
                amplitude = deviation;
            }
            samples_out.push(sample);
        }
        if !amplitude.is_finite() || amplitude > limits.max_morph_amplitude {
            return Err(CollisionLodError::MorphAmplitudeLimit {
                amplitude,
                limit: limits.max_morph_amplitude,
            });
        }
        Ok(Self {
            tile,
            edge,
            delta,
            coarse: coarse.to_vec(),
            samples: samples_out,
            amplitude,
            bytes,
        })
    }

    /// The tile this band belongs to.
    #[must_use]
    pub const fn tile(&self) -> TileKey {
        self.tile
    }

    /// The edge of [`CollisionLodBand::tile`] this band samples.
    #[must_use]
    pub const fn edge(&self) -> TileEdge {
        self.edge
    }

    /// The LOD difference between the two rails.
    #[must_use]
    pub const fn delta(&self) -> u32 {
        self.delta
    }

    /// Samples per rail, i.e. `2^lod + 1`.
    #[must_use]
    pub fn side(&self) -> usize {
        self.samples.len()
    }

    /// The parent's rail, corner to corner.
    #[must_use]
    pub fn coarse(&self) -> &[f32] {
        &self.coarse
    }

    /// This tile's own rail, corner to corner.
    pub fn fine(&self) -> impl Iterator<Item = f32> + '_ {
        self.samples.iter().map(|sample| sample.fine())
    }

    /// The band's samples, corner to corner.
    #[must_use]
    pub fn samples(&self) -> &[MorphSample] {
        &self.samples
    }

    /// One sample by index.
    #[must_use]
    pub fn sample(&self, index: usize) -> Option<MorphSample> {
        self.samples.get(index).copied()
    }

    /// The largest `|fine - chord|` on the band: the morph amplitude.
    ///
    /// Both terms are affine between fine samples and share the same split, so
    /// this maximum is the `sup` over the whole band, not just over its samples.
    #[must_use]
    pub const fn amplitude(&self) -> f32 {
        self.amplitude
    }

    /// Logical bytes the band owns.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// The seam heights this band contributes at `mode` and `weight`.
    ///
    /// # Errors
    ///
    /// [`CollisionLodError::AllocationFailed`] when the row cannot be reserved.
    pub fn morphed_heights(
        &self,
        mode: CollisionMorphMode,
        weight: f32,
    ) -> Result<Vec<f32>, CollisionLodError> {
        let mut heights = Vec::new();
        heights
            .try_reserve(self.samples.len())
            .map_err(|_| CollisionLodError::AllocationFailed)?;
        for sample in &self.samples {
            heights.push(sample.height(mode, weight));
        }
        Ok(heights)
    }

    /// The largest `|bake(mode, weight) - fine|` over the band, measured, not
    /// bounded.
    #[must_use]
    pub fn offset(&self, mode: CollisionMorphMode, weight: f32) -> f32 {
        let mut offset = 0.0_f32;
        for sample in &self.samples {
            let error = (sample.height(mode, weight) - sample.fine()).abs();
            if error > offset {
                offset = error;
            }
        }
        offset
    }

    /// The largest `|bake(mode, weight) - display(display_weight)|` over the
    /// band: the executable form of the doc's closed form.
    #[must_use]
    pub fn max_error(&self, mode: CollisionMorphMode, weight: f32, display_weight: f32) -> f32 {
        let mut error = 0.0_f32;
        for sample in &self.samples {
            let value = sample.height_error(mode, weight, display_weight).abs();
            if value > error {
                error = value;
            }
        }
        error
    }
}

/// Admission budgets of one band and one collision representation.
///
/// Every field is checked before anything is allocated, and the byte budget
/// covers the band's samples *and* the exported mesh, because both belong to the
/// same representation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CollisionLodLimits {
    /// Largest accepted band sample count.
    pub max_samples: usize,
    /// Largest accepted lattice vertex count.
    pub max_vertices: usize,
    /// Largest accepted lattice triangle count.
    pub max_triangles: usize,
    /// Largest accepted peak byte count, band included.
    pub max_bytes: usize,
    /// Largest accepted work-unit count, band included.
    pub max_work_units: usize,
    /// Largest accepted morph amplitude, in metres.
    pub max_morph_amplitude: f32,
    /// Largest accepted absolute coordinate, in metres.
    pub max_abs_coordinate: f32,
}

impl CollisionLodLimits {
    /// Builds a limit set from its seven budgets.
    #[must_use]
    pub const fn new(
        max_samples: usize,
        max_vertices: usize,
        max_triangles: usize,
        max_bytes: usize,
        max_work_units: usize,
        max_morph_amplitude: f32,
        max_abs_coordinate: f32,
    ) -> Self {
        Self {
            max_samples,
            max_vertices,
            max_triangles,
            max_bytes,
            max_work_units,
            max_morph_amplitude,
            max_abs_coordinate,
        }
    }

    /// Whether the two floating-point budgets are usable at all.
    #[must_use]
    pub fn is_valid(self) -> bool {
        self.max_morph_amplitude.is_finite()
            && self.max_morph_amplitude >= 0.0
            && self.max_abs_coordinate.is_finite()
            && self.max_abs_coordinate > 0.0
    }
}

/// What one representation cost and what it promises.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CollisionLodStats {
    /// Lattice samples per edge.
    pub side: usize,
    /// Vertices in the exported mesh.
    pub vertices: usize,
    /// Triangles in the exported mesh.
    pub triangles: usize,
    /// Peak bytes: band samples plus positions, normals, indices and heights.
    pub bytes: usize,
    /// Work units spent: the band morph plus the export's own accounting.
    pub work_units: usize,
    /// The band's measured morph amplitude.
    pub amplitude: f32,
    /// The largest `|bake - fine|` this representation actually produced.
    pub offset: f32,
}

/// A collision representation that tracks the display morph.
///
/// It owns the exported [`TerrainCollision`] and answers the three seam queries
/// a contact solver needs: [`Self::height_at`], [`Self::raycast`] and
/// [`Self::closest_point`].
#[derive(Clone, Debug)]
pub struct CollisionLodRepresentation {
    tile: TileKey,
    edge: TileEdge,
    mode: CollisionMorphMode,
    weight: MorphWeight,
    amplitude: f32,
    offset: f32,
    collision: TerrainCollision,
    stats: CollisionLodStats,
    fingerprint: u64,
}

impl CollisionLodRepresentation {
    /// The tile this representation covers.
    #[must_use]
    pub const fn tile(&self) -> TileKey {
        self.tile
    }

    /// The edge this representation was morphed on.
    #[must_use]
    pub const fn edge(&self) -> TileEdge {
        self.edge
    }

    /// The mode this representation bakes.
    #[must_use]
    pub const fn mode(&self) -> CollisionMorphMode {
        self.mode
    }

    /// The ladder node this representation bakes.
    #[must_use]
    pub const fn weight(&self) -> MorphWeight {
        self.weight
    }

    /// The band's amplitude, i.e. the largest visible jump the LOD switch can
    /// produce at this seam.
    #[must_use]
    pub const fn amplitude(&self) -> f32 {
        self.amplitude
    }

    /// The measured `|bake - fine|` of this representation.
    #[must_use]
    pub const fn offset(&self) -> f32 {
        self.offset
    }

    /// The exported collision geometry.
    #[must_use]
    pub const fn collision(&self) -> &TerrainCollision {
        &self.collision
    }

    /// What this representation cost.
    #[must_use]
    pub const fn stats(&self) -> CollisionLodStats {
        self.stats
    }

    /// Bytes the representation occupies.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.stats.bytes
    }

    /// The declared height bound of this representation against the visible
    /// surface, in metres.
    ///
    /// `0` for [`CollisionMorphMode::DisplayBlend`] — the two are the same
    /// numbers — and the band amplitude for
    /// [`CollisionMorphMode::ConservativeEnvelope`].
    #[must_use]
    pub fn height_error_bound(&self) -> f32 {
        self.mode.bound(self.amplitude)
    }

    /// The declared bound including the device's FMA freedom.
    #[must_use]
    pub fn device_error_bound(&self) -> f32 {
        match self.mode {
            CollisionMorphMode::DisplayBlend => {
                self.amplitude * COLLISION_LOD_DEVICE_RELATIVE_ERROR
            }
            CollisionMorphMode::ConservativeEnvelope => self.height_error_bound(),
        }
    }

    /// Bit-level identity of everything this representation is.
    ///
    /// Two representations built from the same inputs have the same fingerprint,
    /// and a failed replacement leaves the state's fingerprint untouched.
    #[must_use]
    pub const fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// Samples the collision height at a local xz position.
    ///
    /// # Errors
    ///
    /// Whatever [`TerrainCollision::collision_height_at`] reports.
    pub fn height_at(&self, xz: [f64; 2]) -> Result<CollisionHeightSample, TerrainCollisionError> {
        self.collision.collision_height_at(xz)
    }

    /// Casts a ray at the collision geometry.
    ///
    /// # Errors
    ///
    /// Whatever [`TerrainCollision::collision_raycast`] reports.
    pub fn raycast(
        &self,
        ray: &SurfaceRay,
        t_max: f64,
    ) -> Result<Option<CollisionRayHit>, TerrainCollisionError> {
        self.collision.collision_raycast(ray, t_max)
    }

    /// The point of the collision geometry closest to `point`.
    ///
    /// The tie-break is `(distance, triangle index)`, so two equidistant
    /// triangles always resolve to the lower index.
    ///
    /// # Errors
    ///
    /// [`TerrainCollisionError::NonFiniteCoordinate`] for an unusable query
    /// point, [`TerrainCollisionError::EmptyGeometry`] for an empty mesh, and
    /// [`TerrainCollisionError::IndexOutOfRange`] for a broken index stream.
    pub fn closest_point(
        &self,
        point: [f64; 3],
    ) -> Result<CollisionLodClosestPoint, TerrainCollisionError> {
        if !point.iter().all(|value| value.is_finite()) {
            return Err(TerrainCollisionError::NonFiniteCoordinate);
        }
        if self.collision.indices().is_empty() {
            return Err(TerrainCollisionError::EmptyGeometry);
        }
        let mut best: Option<(f64, u32, [f64; 3])> = None;
        for (index, corners) in self.collision.indices().iter().enumerate() {
            let mut triangle = [[0.0_f64; 3]; 3];
            for (slot, corner) in corners.iter().enumerate() {
                let position = self
                    .collision
                    .positions()
                    .get(*corner as usize)
                    .ok_or(TerrainCollisionError::IndexOutOfRange)?;
                triangle[slot] = position.map(f64::from);
            }
            let candidate = closest_on_triangle(point, triangle);
            let distance = squared_distance(point, candidate);
            let better = match best {
                None => true,
                Some((current, triangle_index, _)) => {
                    distance < current || (distance == current && (index as u32) < triangle_index)
                }
            };
            if better {
                best = Some((distance, index as u32, candidate));
            }
        }
        match best {
            Some((distance, triangle, position)) => Ok(CollisionLodClosestPoint {
                triangle,
                position,
                distance: libm::sqrt(distance),
            }),
            None => Err(TerrainCollisionError::EmptyGeometry),
        }
    }
}

/// The closest point of a collision representation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CollisionLodClosestPoint {
    triangle: u32,
    position: [f64; 3],
    distance: f64,
}

impl CollisionLodClosestPoint {
    /// The triangle the point lies on.
    #[must_use]
    pub const fn triangle(&self) -> u32 {
        self.triangle
    }

    /// The closest point, in the region's local frame.
    #[must_use]
    pub const fn position(&self) -> [f64; 3] {
        self.position
    }

    /// The distance from the query point.
    #[must_use]
    pub const fn distance(&self) -> f64 {
        self.distance
    }
}

/// What one successful installation replaced.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CollisionLodReceipt {
    /// Fingerprint of the representation that was installed.
    pub previous: u64,
    /// Fingerprint of the representation that is installed now.
    pub current: u64,
    /// Vertices of the new representation.
    pub vertices: usize,
    /// Triangles of the new representation.
    pub triangles: usize,
    /// Bytes of the new representation.
    pub bytes: usize,
    /// Work units of the new representation.
    pub work_units: usize,
}

/// The collision representation currently in force for one seam.
///
/// The active representation is a plain field, never an `Option`, so a
/// replacement has no window in which nothing is installed: the new value is
/// assigned last, after every budget check has passed.
#[derive(Clone, Debug)]
pub struct CollisionLodState {
    active: CollisionLodRepresentation,
}

impl CollisionLodState {
    /// Installs an initial representation.
    #[must_use]
    pub const fn new(active: CollisionLodRepresentation) -> Self {
        Self { active }
    }

    /// The representation in force.
    #[must_use]
    pub const fn active(&self) -> &CollisionLodRepresentation {
        &self.active
    }

    /// The fingerprint of the representation in force.
    #[must_use]
    pub const fn fingerprint(&self) -> u64 {
        self.active.fingerprint()
    }

    /// Installs `next` if it fits the budget, and keeps the old one otherwise.
    ///
    /// This is the single commit point of an LOD switch: the incoming
    /// representation is taken by value and validated, and only then assigned.
    ///
    /// # Errors
    ///
    /// [`CollisionLodError::LimitsInvalid`], and the four budget variants
    /// [`CollisionLodError::VertexLimit`], [`CollisionLodError::TriangleLimit`],
    /// [`CollisionLodError::ByteLimit`], [`CollisionLodError::WorkLimit`] plus
    /// [`CollisionLodError::MorphAmplitudeLimit`] when the incoming
    /// representation does not fit; the previous representation is untouched and
    /// still installed.
    pub fn replace(
        &mut self,
        next: CollisionLodRepresentation,
        limits: CollisionLodLimits,
    ) -> Result<CollisionLodReceipt, CollisionLodError> {
        if !limits.is_valid() {
            return Err(CollisionLodError::LimitsInvalid);
        }
        if next.stats.vertices > limits.max_vertices {
            return Err(CollisionLodError::VertexLimit {
                needed: next.stats.vertices,
                limit: limits.max_vertices,
            });
        }
        if next.stats.triangles > limits.max_triangles {
            return Err(CollisionLodError::TriangleLimit {
                needed: next.stats.triangles,
                limit: limits.max_triangles,
            });
        }
        if next.stats.bytes > limits.max_bytes {
            return Err(CollisionLodError::ByteLimit {
                needed: next.stats.bytes,
                limit: limits.max_bytes,
            });
        }
        if next.stats.work_units > limits.max_work_units {
            return Err(CollisionLodError::WorkLimit {
                needed: next.stats.work_units,
                limit: limits.max_work_units,
            });
        }
        if !next.amplitude.is_finite() || next.amplitude > limits.max_morph_amplitude {
            return Err(CollisionLodError::MorphAmplitudeLimit {
                amplitude: next.amplitude,
                limit: limits.max_morph_amplitude,
            });
        }
        let previous = self.active.fingerprint;
        let receipt = CollisionLodReceipt {
            previous,
            current: next.fingerprint,
            vertices: next.stats.vertices,
            triangles: next.stats.triangles,
            bytes: next.stats.bytes,
            work_units: next.stats.work_units,
        };
        self.active = next;
        Ok(receipt)
    }
}

/// Builds the collision representation of one morphed seam.
///
/// `heights` is the tile's own lattice, `z * side + x`, one metre per cell;
/// `band` describes the seam this tile shares with its parent, and must be the
/// lattice's own boundary row on `edge` bit for bit. The returned representation
/// bakes `mode` at `weight` into that row and exports the result through
/// [`crate::terrain_collision`], so the mesh, the patch view and every query are
/// the shipped collision rules rather than a second implementation.
///
/// # Errors
///
/// [`CollisionLodError::LimitsInvalid`], [`CollisionLodError::BandTileMismatch`],
/// [`CollisionLodError::BandEdgeMismatch`],
/// [`CollisionLodError::WeightDeltaMismatch`], [`CollisionLodError::NotALattice`],
/// [`CollisionLodError::BandSurfaceMismatch`],
/// [`CollisionLodError::NonFiniteHeight`], [`CollisionLodError::CoordinateRange`],
/// [`CollisionLodError::MorphAmplitudeLimit`], the four mesh budgets, and every
/// error the export or the surface construction can report
/// ([`CollisionLodError::Collision`], [`CollisionLodError::Transition`]).
pub fn build_collision_lod(
    tile: TileKey,
    edge: TileEdge,
    heights: &[f32],
    band: &CollisionLodBand,
    mode: CollisionMorphMode,
    weight: MorphWeight,
    limits: CollisionLodLimits,
) -> Result<CollisionLodRepresentation, CollisionLodError> {
    if !limits.is_valid() {
        return Err(CollisionLodError::LimitsInvalid);
    }
    if band.tile != tile {
        return Err(CollisionLodError::BandTileMismatch);
    }
    if band.edge != edge {
        return Err(CollisionLodError::BandEdgeMismatch);
    }
    if weight.delta != band.delta {
        return Err(CollisionLodError::WeightDeltaMismatch {
            weight: weight.delta,
            band: band.delta,
        });
    }
    let side = side_of(tile)?;
    let expected = side
        .checked_mul(side)
        .ok_or(CollisionLodError::SizeOverflow)?;
    if heights.len() != expected {
        return Err(CollisionLodError::NotALattice {
            expected,
            found: heights.len(),
        });
    }
    if band.side() != side {
        return Err(CollisionLodError::FineCountMismatch {
            expected: side,
            found: band.side(),
        });
    }
    // Budgets of the whole representation, before the first allocation.
    let segments = side - 1;
    let triangles = 2_usize
        .checked_mul(segments)
        .and_then(|value| value.checked_mul(segments))
        .ok_or(CollisionLodError::SizeOverflow)?;
    let mesh_bytes = expected
        .checked_mul(VERTEX_BYTES)
        .and_then(|value| value.checked_add(triangles.checked_mul(TRIANGLE_BYTES)?))
        .and_then(|value| value.checked_add(expected.checked_mul(HEIGHT_BYTES)?))
        .ok_or(CollisionLodError::SizeOverflow)?;
    let bytes = mesh_bytes
        .checked_add(band.bytes())
        .ok_or(CollisionLodError::SizeOverflow)?;
    let work_units = side
        .checked_add(expected)
        .and_then(|value| value.checked_add(triangles.checked_mul(4)?))
        .ok_or(CollisionLodError::SizeOverflow)?;
    if expected > limits.max_vertices {
        return Err(CollisionLodError::VertexLimit {
            needed: expected,
            limit: limits.max_vertices,
        });
    }
    if triangles > limits.max_triangles {
        return Err(CollisionLodError::TriangleLimit {
            needed: triangles,
            limit: limits.max_triangles,
        });
    }
    if bytes > limits.max_bytes {
        return Err(CollisionLodError::ByteLimit {
            needed: bytes,
            limit: limits.max_bytes,
        });
    }
    if work_units > limits.max_work_units {
        return Err(CollisionLodError::WorkLimit {
            needed: work_units,
            limit: limits.max_work_units,
        });
    }
    if band.amplitude() > limits.max_morph_amplitude {
        return Err(CollisionLodError::MorphAmplitudeLimit {
            amplitude: band.amplitude(),
            limit: limits.max_morph_amplitude,
        });
    }
    // Only now, with every budget cleared, does the first element get touched.
    for (index, height) in heights.iter().enumerate() {
        check_height(*height, index, limits.max_abs_coordinate)?;
    }
    let offsets = edge_offsets(edge, side)?;
    for (sample, offset) in offsets.iter().enumerate() {
        let row = heights
            .get(*offset)
            .ok_or(CollisionLodError::SizeOverflow)?;
        let band_height = band
            .sample(sample)
            .ok_or(CollisionLodError::FineCountMismatch {
                expected: side,
                found: band.side(),
            })?
            .fine();
        if row.to_bits() != band_height.to_bits() {
            return Err(CollisionLodError::BandSurfaceMismatch { index: sample });
        }
    }
    let seam = band.morphed_heights(mode, weight.weight())?;
    let mut offset = 0.0_f32;
    for (sample, height) in seam.iter().enumerate() {
        check_height(*height, sample, limits.max_abs_coordinate)?;
        let deviation = (height - band.samples()[sample].fine()).abs();
        if deviation > offset {
            offset = deviation;
        }
    }
    if !offset.is_finite() || offset > limits.max_morph_amplitude {
        return Err(CollisionLodError::MorphAmplitudeLimit {
            amplitude: offset,
            limit: limits.max_morph_amplitude,
        });
    }
    let mut baked = Vec::new();
    baked
        .try_reserve(expected)
        .map_err(|_| CollisionLodError::AllocationFailed)?;
    baked.extend_from_slice(heights);
    for (sample, offset_index) in offsets.iter().enumerate() {
        let slot = baked
            .get_mut(*offset_index)
            .ok_or(CollisionLodError::SizeOverflow)?;
        *slot = seam[sample];
    }
    let positions = lattice_positions(&baked, side)?;
    let normals = lattice_normals(&baked, side)?;
    let indices = lattice_indices(side)?;
    let surface = RegionSurface::heightfield(tile, positions, normals, indices, edge)
        .map_err(CollisionLodError::Transition)?;
    let export_limits = CollisionExportLimits::new(
        expected,
        triangles,
        mesh_bytes,
        work_units,
        limits.max_abs_coordinate,
    );
    let collision = export_collision(
        core::slice::from_ref(&surface),
        &[],
        CollisionFormat::HeightfieldPatch,
        export_limits,
    )
    .map_err(CollisionLodError::Collision)?;
    let stats = CollisionLodStats {
        side,
        vertices: collision.vertex_count(),
        triangles: collision.triangle_count(),
        bytes,
        work_units,
        amplitude: band.amplitude(),
        offset,
    };
    let mut fingerprint = FNV_OFFSET;
    fingerprint = fold(fingerprint, u64::from(TERRAIN_COLLISION_LOD_VERSION));
    fingerprint = fold(fingerprint, u64::from(tile.face() as u32));
    fingerprint = fold(fingerprint, u64::from(tile.level()));
    fingerprint = fold(fingerprint, u64::from(tile.x()));
    fingerprint = fold(fingerprint, u64::from(tile.y()));
    fingerprint = fold(fingerprint, edge_tag(edge));
    fingerprint = fold(fingerprint, mode_tag(mode));
    fingerprint = fold(fingerprint, u64::from(weight.level()));
    fingerprint = fold(fingerprint, u64::from(weight.delta()));
    fingerprint = fold(fingerprint, u64::from(band.amplitude().to_bits()));
    fingerprint = fold(fingerprint, u64::from(offset.to_bits()));
    for position in collision.positions() {
        for axis in position {
            fingerprint = fold(fingerprint, u64::from(axis.to_bits()));
        }
    }
    for normal in collision.normals() {
        for axis in normal {
            fingerprint = fold(fingerprint, u64::from(axis.to_bits()));
        }
    }
    for triangle in collision.indices() {
        for corner in triangle {
            fingerprint = fold(fingerprint, u64::from(*corner));
        }
    }
    Ok(CollisionLodRepresentation {
        tile,
        edge,
        mode,
        weight,
        amplitude: band.amplitude(),
        offset,
        collision,
        stats,
        fingerprint,
    })
}

/// Errors of the morph-consistent collision layer.
#[derive(Clone, Debug, PartialEq)]
pub enum CollisionLodError {
    /// A LOD difference is outside `1..=COLLISION_LOD_MAX_DELTA`.
    DeltaOutOfRange {
        /// The rejected difference.
        delta: u32,
        /// The largest admitted difference.
        limit: u32,
    },
    /// A ladder level exceeds its difference.
    LevelExceedsDelta {
        /// The rejected level.
        level: u32,
        /// The difference it was measured against.
        delta: u32,
    },
    /// An in-segment step does not fit in `2^delta`.
    LocalStepOutOfRange {
        /// The rejected step.
        step: u32,
        /// The difference it was measured against.
        delta: u32,
    },
    /// The fine rail does not have one sample per lattice column.
    FineCountMismatch {
        /// The expected count.
        expected: usize,
        /// The count that was supplied.
        found: usize,
    },
    /// The coarse rail does not have one sample per coarse segment plus one.
    CoarseCountMismatch {
        /// The expected count.
        expected: usize,
        /// The count that was supplied.
        found: usize,
    },
    /// The lattice's segment count is not divisible by the subdivision ratio.
    NotDivisible {
        /// The lattice's segment count.
        segments: usize,
        /// The subdivision ratio `2^delta`.
        ratio: usize,
        /// The tile's LOD.
        lod: u8,
    },
    /// The two rails disagree at a coarse anchor, which is a crack.
    AnchorMismatch {
        /// The fine index of the anchor.
        index: usize,
    },
    /// The band is not this tile's edge.
    BandTileMismatch,
    /// The band was built for a different edge.
    BandEdgeMismatch,
    /// The weight and the band disagree about the LOD difference.
    WeightDeltaMismatch {
        /// The weight's difference.
        weight: u32,
        /// The band's difference.
        band: u32,
    },
    /// The height stream is not the tile's square lattice.
    NotALattice {
        /// The expected vertex count.
        expected: usize,
        /// The count that was supplied.
        found: usize,
    },
    /// The band's fine rail is not the lattice's own boundary row.
    BandSurfaceMismatch {
        /// The band index that disagreed.
        index: usize,
    },
    /// A height or a baked height is not finite.
    NonFiniteHeight {
        /// The stream index.
        index: usize,
    },
    /// A height is outside the coordinate budget.
    CoordinateRange {
        /// The stream index.
        index: usize,
        /// The rejected height.
        height: f32,
        /// The largest admitted absolute coordinate.
        limit: f32,
    },
    /// The morph amplitude is larger than the budget admits.
    MorphAmplitudeLimit {
        /// The measured amplitude.
        amplitude: f32,
        /// The largest admitted amplitude.
        limit: f32,
    },
    /// The band needs more samples than the budget admits.
    SampleLimit {
        /// The needed sample count.
        needed: usize,
        /// The largest admitted count.
        limit: usize,
    },
    /// The lattice needs more vertices than the budget admits.
    VertexLimit {
        /// The needed vertex count.
        needed: usize,
        /// The largest admitted count.
        limit: usize,
    },
    /// The lattice needs more triangles than the budget admits.
    TriangleLimit {
        /// The needed triangle count.
        needed: usize,
        /// The largest admitted count.
        limit: usize,
    },
    /// The representation needs more bytes than the budget admits.
    ByteLimit {
        /// The needed byte count.
        needed: usize,
        /// The largest admitted count.
        limit: usize,
    },
    /// The representation needs more work units than the budget admits.
    WorkLimit {
        /// The needed work-unit count.
        needed: usize,
        /// The largest admitted count.
        limit: usize,
    },
    /// A limit set is unusable, e.g. a negative amplitude budget.
    LimitsInvalid,
    /// A count overflowed the address space.
    SizeOverflow,
    /// A reservation failed.
    AllocationFailed,
    /// The collision export rejected the baked lattice.
    Collision(TerrainCollisionError),
    /// The surface layer rejected the baked lattice.
    Transition(RepresentationTransitionError),
}

impl fmt::Display for CollisionLodError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DeltaOutOfRange { delta, limit } => {
                write!(formatter, "LOD difference {delta} is outside 1..={limit}")
            }
            Self::LevelExceedsDelta { level, delta } => {
                write!(formatter, "ladder level {level} exceeds delta {delta}")
            }
            Self::LocalStepOutOfRange { step, delta } => {
                write!(
                    formatter,
                    "in-segment step {step} does not fit in 2^{delta}"
                )
            }
            Self::FineCountMismatch { expected, found } => {
                write!(
                    formatter,
                    "fine rail has {found} samples, expected {expected}"
                )
            }
            Self::CoarseCountMismatch { expected, found } => {
                write!(
                    formatter,
                    "coarse rail has {found} samples, expected {expected}"
                )
            }
            Self::NotDivisible {
                segments,
                ratio,
                lod,
            } => write!(
                formatter,
                "{segments} segments at LOD {lod} are not divisible by {ratio}"
            ),
            Self::AnchorMismatch { index } => {
                write!(
                    formatter,
                    "rail anchor {index} disagrees between the two sides"
                )
            }
            Self::BandTileMismatch => write!(formatter, "band belongs to a different tile"),
            Self::BandEdgeMismatch => write!(formatter, "band belongs to a different edge"),
            Self::WeightDeltaMismatch { weight, band } => write!(
                formatter,
                "weight delta {weight} disagrees with band delta {band}"
            ),
            Self::NotALattice { expected, found } => {
                write!(
                    formatter,
                    "height stream has {found} samples, expected {expected}"
                )
            }
            Self::BandSurfaceMismatch { index } => write!(
                formatter,
                "band sample {index} is not the lattice's own boundary sample"
            ),
            Self::NonFiniteHeight { index } => {
                write!(formatter, "height {index} is not finite")
            }
            Self::CoordinateRange {
                index,
                height,
                limit,
            } => write!(formatter, "height {index} = {height} is outside +-{limit}"),
            Self::MorphAmplitudeLimit { amplitude, limit } => write!(
                formatter,
                "morph amplitude {amplitude} exceeds the budget {limit}"
            ),
            Self::SampleLimit { needed, limit } => {
                write!(formatter, "band needs {needed} samples, budget is {limit}")
            }
            Self::VertexLimit { needed, limit } => {
                write!(
                    formatter,
                    "lattice needs {needed} vertices, budget is {limit}"
                )
            }
            Self::TriangleLimit { needed, limit } => {
                write!(
                    formatter,
                    "lattice needs {needed} triangles, budget is {limit}"
                )
            }
            Self::ByteLimit { needed, limit } => {
                write!(
                    formatter,
                    "representation needs {needed} bytes, budget is {limit}"
                )
            }
            Self::WorkLimit { needed, limit } => {
                write!(
                    formatter,
                    "representation needs {needed} work units, budget is {limit}"
                )
            }
            Self::LimitsInvalid => write!(formatter, "limit set is unusable"),
            Self::SizeOverflow => write!(formatter, "count overflowed the address space"),
            Self::AllocationFailed => write!(formatter, "allocation failed"),
            Self::Collision(error) => write!(formatter, "collision export refused: {error}"),
            Self::Transition(error) => write!(formatter, "surface refused: {error:?}"),
        }
    }
}

impl core::error::Error for CollisionLodError {}

impl From<TerrainCollisionError> for CollisionLodError {
    fn from(error: TerrainCollisionError) -> Self {
        Self::Collision(error)
    }
}

impl From<RepresentationTransitionError> for CollisionLodError {
    fn from(error: RepresentationTransitionError) -> Self {
        Self::Transition(error)
    }
}

/// `2^lod + 1`, the lattice side of a tile.
fn side_of(tile: TileKey) -> Result<usize, CollisionLodError> {
    let shift = u32::from(tile.level());
    if shift > 30 {
        return Err(CollisionLodError::SizeOverflow);
    }
    Ok((1_usize << shift) + 1)
}

/// Checks one height against the coordinate budget.
fn check_height(height: f32, index: usize, limit: f32) -> Result<(), CollisionLodError> {
    if !height.is_finite() {
        return Err(CollisionLodError::NonFiniteHeight { index });
    }
    if height.abs() > limit {
        return Err(CollisionLodError::CoordinateRange {
            index,
            height,
            limit,
        });
    }
    Ok(())
}

/// The lattice offsets of one edge's samples, in row order.
fn edge_offsets(edge: TileEdge, side: usize) -> Result<Vec<usize>, CollisionLodError> {
    let last = side.saturating_sub(1);
    let mut offsets = Vec::new();
    offsets
        .try_reserve(side)
        .map_err(|_| CollisionLodError::AllocationFailed)?;
    for index in 0..side {
        let offset = match edge {
            TileEdge::West => index.checked_mul(side),
            TileEdge::East => index
                .checked_mul(side)
                .and_then(|offset| offset.checked_add(last)),
            TileEdge::South => Some(index),
            TileEdge::North => last
                .checked_mul(side)
                .and_then(|offset| offset.checked_add(index)),
        }
        .ok_or(CollisionLodError::SizeOverflow)?;
        offsets.push(offset);
    }
    Ok(offsets)
}

/// The lattice's positions, one metre per cell, `z * side + x`.
fn lattice_positions(heights: &[f32], side: usize) -> Result<Vec<[f32; 3]>, CollisionLodError> {
    let expected = side
        .checked_mul(side)
        .ok_or(CollisionLodError::SizeOverflow)?;
    if heights.len() != expected {
        return Err(CollisionLodError::NotALattice {
            expected,
            found: heights.len(),
        });
    }
    let mut positions = Vec::new();
    positions
        .try_reserve(expected)
        .map_err(|_| CollisionLodError::AllocationFailed)?;
    for z in 0..side {
        for x in 0..side {
            let offset = z * side + x;
            positions.push([x as f32, heights[offset], z as f32]);
        }
    }
    Ok(positions)
}

/// Central-difference normals of a lattice, normalised.
fn lattice_normals(heights: &[f32], side: usize) -> Result<Vec<[f32; 3]>, CollisionLodError> {
    let expected = side
        .checked_mul(side)
        .ok_or(CollisionLodError::SizeOverflow)?;
    if heights.len() != expected {
        return Err(CollisionLodError::NotALattice {
            expected,
            found: heights.len(),
        });
    }
    let mut normals = Vec::new();
    normals
        .try_reserve(expected)
        .map_err(|_| CollisionLodError::AllocationFailed)?;
    for z in 0..side {
        for x in 0..side {
            let left = x.saturating_sub(1);
            let right = if x + 1 < side { x + 1 } else { x };
            let back = z.saturating_sub(1);
            let front = if z + 1 < side { z + 1 } else { z };
            let span_x = (right - left) as f32;
            let span_z = (front - back) as f32;
            let slope_x = if span_x > 0.0 {
                (heights[z * side + right] - heights[z * side + left]) / span_x
            } else {
                0.0
            };
            let slope_z = if span_z > 0.0 {
                (heights[front * side + x] - heights[back * side + x]) / span_z
            } else {
                0.0
            };
            let normal =
                normalise([-slope_x, 1.0, -slope_z]).ok_or(CollisionLodError::NonFiniteHeight {
                    index: z * side + x,
                })?;
            normals.push(normal);
        }
    }
    Ok(normals)
}

/// The lattice's own split: the lower triangle `a, c, b` and the upper `b, c, d`.
///
/// The diagonal runs from `b = (x+1, z)` to `c = (x, z+1)`, which is exactly the
/// split [`TerrainCollision::collision_height_at`] interpolates on, so the soup
/// and the patch view are the same surface.
fn lattice_indices(side: usize) -> Result<Vec<u32>, CollisionLodError> {
    let segments = side.saturating_sub(1);
    let triangles = 2_usize
        .checked_mul(segments)
        .and_then(|value| value.checked_mul(segments))
        .and_then(|value| value.checked_mul(3))
        .ok_or(CollisionLodError::SizeOverflow)?;
    let mut indices = Vec::new();
    indices
        .try_reserve(triangles)
        .map_err(|_| CollisionLodError::AllocationFailed)?;
    for z in 0..segments {
        for x in 0..segments {
            let a = (z * side + x) as u32;
            let b = (z * side + x + 1) as u32;
            let c = ((z + 1) * side + x) as u32;
            let d = ((z + 1) * side + x + 1) as u32;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    Ok(indices)
}

/// Normalises a vector, or reports that it has no length.
fn normalise(vector: [f32; 3]) -> Option<[f32; 3]> {
    let squared = vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
    if !squared.is_finite() || squared <= 0.0 {
        return None;
    }
    let length = libm::sqrtf(squared);
    if !length.is_finite() || length <= 0.0 {
        return None;
    }
    Some([vector[0] / length, vector[1] / length, vector[2] / length])
}

/// The closest point of a triangle to `point` (Ericson's region test).
pub(crate) fn closest_on_triangle(point: [f64; 3], triangle: [[f64; 3]; 3]) -> [f64; 3] {
    let [a, b, c] = triangle;
    let ab = subtract(b, a);
    let ac = subtract(c, a);
    let ap = subtract(point, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = subtract(point, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let scale = if d1 - d3 != 0.0 { d1 / (d1 - d3) } else { 0.0 };
        return [
            a[0] + ab[0] * scale,
            a[1] + ab[1] * scale,
            a[2] + ab[2] * scale,
        ];
    }
    let cp = subtract(point, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let scale = if d2 - d6 != 0.0 { d2 / (d2 - d6) } else { 0.0 };
        return [
            a[0] + ac[0] * scale,
            a[1] + ac[1] * scale,
            a[2] + ac[2] * scale,
        ];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denominator = (d4 - d3) + (d5 - d6);
        let scale = if denominator != 0.0 {
            (d4 - d3) / denominator
        } else {
            0.0
        };
        let bd = subtract(c, b);
        return [
            b[0] + bd[0] * scale,
            b[1] + bd[1] * scale,
            b[2] + bd[2] * scale,
        ];
    }
    let denominator = va + vb + vc;
    if !denominator.is_finite() || denominator == 0.0 {
        return a;
    }
    let v = vb / denominator;
    let w = vc / denominator;
    [
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    ]
}

/// Component-wise subtraction.
pub(crate) fn subtract(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Dot product.
pub(crate) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Squared distance between two points.
pub(crate) fn squared_distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    let delta = subtract(a, b);
    dot(delta, delta)
}

/// One FNV-1a step.
pub(crate) fn fold(hash: u64, value: u64) -> u64 {
    let mut hash = hash ^ value;
    for _ in 0..8 {
        hash = if hash & 1 == 0 {
            hash >> 1
        } else {
            (hash >> 1) ^ 0x8000_0000_0000_0000
        };
    }
    hash.wrapping_mul(FNV_PRIME)
}

/// Tag of one edge, used by the fingerprint.
fn edge_tag(edge: TileEdge) -> u64 {
    match edge {
        TileEdge::West => 1,
        TileEdge::East => 2,
        TileEdge::South => 3,
        TileEdge::North => 4,
    }
}

/// Tag of one mode, used by the fingerprint.
fn mode_tag(mode: CollisionMorphMode) -> u64 {
    match mode {
        CollisionMorphMode::DisplayBlend => 1,
        CollisionMorphMode::ConservativeEnvelope => 2,
    }
}
