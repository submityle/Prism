//! GPU-side planet terrain tile culling and indirect draw-argument generation.
//!
//! [`plan_planet_terrain_frame`](crate::planet_terrain_frame::plan_planet_terrain_frame)
//! decides on the host which candidate tiles survive, and pays for that decision
//! once per candidate per frame. This module moves that decision to a compute
//! kernel that writes the surviving draws straight into the buffer the renderer
//! hands to `multi_draw_indirect`, so the host never reads a result back and
//! never touches an indirect record.
//!
//! # Rules
//!
//! The kernel evaluates the same four rejection rules, in the same order, as the
//! host selection:
//!
//! 1. **frustum** — the candidate's bounding sphere is entirely outside one of
//!    the six planes,
//! 2. **distance** — its surface distance exceeds its own `max_distance`,
//! 3. **LOD** — its level or its screen error is outside the selection policy,
//! 4. **occlusion** — its screen rectangle is covered by strictly nearer
//!    geometry (only when the caller supplies an occluder pyramid).
//!
//! # Integer ABI and determinism
//!
//! Every device quantity is Q16.16 fixed point in an `i32`: resolution `2^-16`
//! ([`TERRAIN_CULL_FIXED_UNIT`]), so an in-domain field is within `2^-17` of the
//! caller's value. The kernel contains no float value and no atomic, so no
//! vendor latitude (FMA contraction, denormal flush, transcendental `ULP`) can
//! reach a verdict, and no reduction has an order to depend on. The kernel
//! multiplies with round-half-away-from-zero ([`mul_q16`] semantics) and adds
//! with saturation, and its square root is the exact integer floor.
//!
//! One candidate is [`TERRAIN_CULL_CANDIDATE_ROWS`] rows of four `i32`
//! ([`TERRAIN_CULL_CANDIDATE_BYTES`] bytes); one indirect record is
//! [`TERRAIN_CULL_INDIRECT_WORDS`] words ([`TERRAIN_CULL_INDIRECT_BYTES`] bytes),
//! the exact layout of `prism_render_driver`'s
//! `DRAW_INDEXED_INDIRECT_ARGS_SIZE`; the uniform block is
//! [`TERRAIN_CULL_UNIFORM_BYTES`]. The row table is documented in
//! `src/shaders/terrain_cull.wgsl`; [`TerrainCullCandidate::encode`] is the only
//! producer and [`terrain_cull_plan_from_packed`] the only consumer, so the two
//! cannot drift.
//!
//! # Ordering
//!
//! The candidate pass writes each verdict at the candidate's own slot, so the
//! record array is a positional function of the candidate array. The compaction
//! pass then runs as a *single* invocation that walks slots in ascending order
//! and copies each surviving record forward. The draw list is therefore exactly
//! the ascending subsequence of surviving candidates: no atomic, no workgroup
//! memory, no cross-thread read, and no dependence on the workgroup
//! decomposition.
//!
//! # Conservatism
//!
//! The kernel may keep a tile the host would have rejected; it never rejects a
//! tile the host would have kept. Each rule compares a lower bound of the host's
//! quantity against an upper bound of the host's threshold, and the packing side
//! supplies those bounds ([`TerrainCullConfig::radius_slack`] carries the
//! derived bound on every rounding the frustum dot product can accumulate).
//! `docs/terrain_cull_zh.md` records the derivation, and `text/unit/terrain_cull.rs`
//! pins it with a constructed counterexample.
//!
//! # Budgets and fallback
//!
//! Three limits are checked before any device resource exists
//! ([`TerrainCullBudget::admit`]): candidate count, indirect record count and
//! total buffer bytes. A breach is a hard error that allocates nothing, never a
//! clipped batch. When no usable compute device is present,
//! [`terrain_cull_routed`] returns [`TerrainCullOutcome::CpuFallback`] carrying
//! the host-side integer plan, so the caller draws the correct direct path and
//! records the event in [`TerrainCullCounters`] instead of silently drawing the
//! wrong thing.

#[cfg(feature = "gpu")]
mod dispatch;
#[cfg(feature = "gpu")]
mod stage;

#[cfg(feature = "gpu")]
pub use dispatch::{
    terrain_cull_routed, terrain_cull_routed_with_hzb, TerrainCullCounters,
    TerrainCullFallbackReason, TerrainCullHzbLedgers, TerrainCullOutcome,
};
#[cfg(feature = "gpu")]
pub use stage::GpuTerrainCull;

use core::fmt;
use std::vec::Vec;

use crate::terrain_hzb::TerrainHzbError;
use crate::FrustumPlane;

/// Version of the integer ABI below. Bumped whenever a row or a word moves.
pub const TERRAIN_CULL_ABI_VERSION: u32 = 1;

/// Fractional bits of the fixed-point representation.
pub const TERRAIN_CULL_FRACTION_BITS: u32 = 16;

/// One unit of the fixed-point representation, as a float, for decoding.
pub const TERRAIN_CULL_FIXED_UNIT: f32 = 1.0 / 65_536.0;

/// Half a fixed-point unit: the largest error rounding a field to nearest adds.
pub const TERRAIN_CULL_ROUNDING_UNIT: f32 = 1.0 / 131_072.0;

/// Largest physical magnitude the ABI can carry (`(2^31 - 1) / 2^16`).
pub const TERRAIN_CULL_MAX_MAGNITUDE: f32 = 32_767.0;

/// Rows in one packed candidate record.
pub const TERRAIN_CULL_CANDIDATE_ROWS: usize = 4;

/// Words in one packed candidate record.
pub const TERRAIN_CULL_CANDIDATE_WORDS: usize = 16;

/// Bytes in one packed candidate record.
pub const TERRAIN_CULL_CANDIDATE_BYTES: u64 = 64;

/// Words in one indirect record.
pub const TERRAIN_CULL_INDIRECT_WORDS: usize = 5;

/// Bytes in one indirect record, matching `DRAW_INDEXED_INDIRECT_ARGS_SIZE`.
pub const TERRAIN_CULL_INDIRECT_BYTES: u64 = 20;

/// Rows in the uniform block.
pub const TERRAIN_CULL_UNIFORM_ROWS: usize = 9;

/// Bytes in the uniform block.
pub const TERRAIN_CULL_UNIFORM_BYTES: u64 = 144;

/// Bytes in the drawn-record counter the compaction pass writes.
pub const TERRAIN_CULL_COUNT_BYTES: u64 = 4;

/// Planes in the frustum uniform rows.
pub const TERRAIN_CULL_PLANE_COUNT: usize = 6;

/// Threads per workgroup of the candidate pass, matching the shader.
pub const TERRAIN_CULL_WORKGROUP: u32 = 64;

/// Workgroup size of the single-invocation compaction pass.
pub const TERRAIN_CULL_COMPACT_WORKGROUP: u32 = 1;

/// A pyramid cell that holds no occluder. Larger than any real depth.
pub const TERRAIN_CULL_DEPTH_FAR: u32 = u32::MAX;

/// Entry point of the candidate pass, matching the shader.
pub const TERRAIN_CULL_CANDIDATE_ENTRY: &str = "terrain_cull_candidates_main";

/// Entry point of the compaction pass, matching the shader.
pub const TERRAIN_CULL_COMPACT_ENTRY: &str = "terrain_cull_compact_main";

/// The candidate entry that reads the hierarchical Z buffer instead of the
/// single-level occluder grid.
///
/// Same records, same compaction, same rules 1–3; only the occlusion rule's
/// evidence changes, from one folded level to the chain's per-level extremes.
pub const TERRAIN_CULL_HZB_ENTRY: &str = "terrain_cull_candidates_hzb_main";

/// WGSL source of the cull kernel.
pub const TERRAIN_CULL_WGSL: &str = include_str!("shaders/terrain_cull.wgsl");

/// Default declared bound on a camera-relative candidate centre.
///
/// A planet of radius 6 371 puts a far-side tile centre up to roughly 12 742
/// from the camera, so the default leaves headroom for a whole planet rather
/// than only the near field. It is a declared bound, not a guess: a candidate
/// outside it is rejected at pack time instead of being quantised into a wrong
/// record.
pub const TERRAIN_CULL_DEFAULT_CENTER_MAGNITUDE: f32 = 16_384.0;

/// Default declared bound on a folded plane distance.
pub const TERRAIN_CULL_DEFAULT_PLANE_DISTANCE: f32 = 8_192.0;

/// Default declared bound on a plane normal component.
pub const TERRAIN_CULL_DEFAULT_NORMAL_MAGNITUDE: f32 = 1.0;

const FIXED_SCALE: f64 = 65_536.0;
const I32_MAX: i32 = 2_147_483_647;
const I32_MIN: i32 = -2_147_483_647;
const MAX_MAGNITUDE_F: f64 = I32_MAX as f64;

// ---------------------------------------------------------------------------
// Device words
// ---------------------------------------------------------------------------

/// One `vec4<i32>` row of the cull ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TerrainCullWord {
    words: [i32; 4],
}

impl TerrainCullWord {
    /// Builds a row from its four `i32` words.
    #[must_use]
    pub const fn new(words: [i32; 4]) -> Self {
        Self { words }
    }

    /// The four `i32` words, in row order.
    #[must_use]
    pub const fn words(&self) -> [i32; 4] {
        self.words
    }
}

/// One packed candidate: the exact bytes the kernel reads for one invocation.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TerrainCullCandidateWords {
    /// The rows, in ABI order.
    pub rows: [TerrainCullWord; TERRAIN_CULL_CANDIDATE_ROWS],
}

impl TerrainCullCandidateWords {
    /// The `i32` at `row`/`column`, or `None` when the index does not exist.
    #[must_use]
    pub fn word(&self, row: usize, column: usize) -> Option<i32> {
        self.rows.get(row)?.words().get(column).copied()
    }
}

/// The uniform block, one row per plane plus the policy and pyramid rows.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TerrainCullUniform {
    /// The rows, in ABI order.
    pub rows: [TerrainCullWord; TERRAIN_CULL_UNIFORM_ROWS],
}

impl TerrainCullUniform {
    /// The `i32` at `row`/`column`, or `None` when the index does not exist.
    #[must_use]
    pub fn word(&self, row: usize, column: usize) -> Option<i32> {
        self.rows.get(row)?.words().get(column).copied()
    }
}

/// One indirect draw argument record, in `draw_indexed_indirect` order.
///
/// `first_instance` carries the candidate slot the record came from, so a
/// compacted record maps back to the caller's candidate slice without a side
/// table.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TerrainCullIndirectRecord {
    /// Indices to draw.
    pub index_count: u32,
    /// Instances to draw; `1` for a surviving candidate and `0` for a culled one.
    pub instance_count: u32,
    /// First index to read.
    pub first_index: u32,
    /// Value added to every index.
    pub base_vertex: i32,
    /// First instance, holding the candidate slot.
    pub first_instance: u32,
}

impl TerrainCullIndirectRecord {
    /// Decodes every record in `bytes`, ignoring a trailing partial record.
    ///
    /// Decoding is a pure byte shuffle — no value is reinterpreted — which is
    /// what makes a byte comparison between two dispatches meaningful.
    #[must_use]
    pub fn decode_all(bytes: &[u8]) -> Vec<Self> {
        let stride = TERRAIN_CULL_INDIRECT_BYTES as usize;
        let mut records = Vec::with_capacity(bytes.len() / stride);
        for chunk in bytes.chunks_exact(stride) {
            let mut words = [0_u32; TERRAIN_CULL_INDIRECT_WORDS];
            for (word, slot) in words.iter_mut().enumerate() {
                let offset = word * 4;
                let mut raw = [0_u8; 4];
                raw.copy_from_slice(&chunk[offset..offset + 4]);
                *slot = u32::from_le_bytes(raw);
            }
            records.push(Self {
                index_count: words[0],
                instance_count: words[1],
                first_index: words[2],
                base_vertex: words[3] as i32,
                first_instance: words[4],
            });
        }
        records
    }

    /// The record encoded as the five little-endian words the device writes.
    #[must_use]
    pub fn words(&self) -> [u32; TERRAIN_CULL_INDIRECT_WORDS] {
        [
            self.index_count,
            self.instance_count,
            self.first_index,
            self.base_vertex as u32,
            self.first_instance,
        ]
    }
}

// ---------------------------------------------------------------------------
// Packed input
// ---------------------------------------------------------------------------

/// Everything the kernel reads, already in the device ABI.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TerrainCullPacked {
    /// The uniform block.
    pub uniform: TerrainCullUniform,
    /// One packed record per candidate, in ascending slot order.
    pub candidates: Vec<TerrainCullCandidateWords>,
    /// The occluder pyramid, `cells[0] * cells[1]` entries, smaller is nearer.
    pub occluders: Vec<u32>,
}

impl TerrainCullPacked {
    /// Number of candidates, read from the uniform row that carries it.
    #[must_use]
    pub fn candidate_count(&self) -> u32 {
        match self.uniform.word(6, 0) {
            Some(value) => value as u32,
            None => 0,
        }
    }

    /// The `i32` at `row`/`column` of candidate `index`, or `None`.
    ///
    /// Word 0 is row 0 column 0, word 15 is row 3 column 3.
    #[must_use]
    pub fn candidate_word(&self, index: u32, word: u32) -> Option<i32> {
        self.candidates
            .get(index as usize)?
            .word((word >> 2) as usize, (word & 3) as usize)
    }
}

/// An inclusive rectangle of occluder-pyramid cells plus the tile's near depth.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TerrainCullRect {
    /// Inclusive lower cell coordinate.
    pub min: [u32; 2],
    /// Inclusive upper cell coordinate.
    pub max: [u32; 2],
    /// Lower bound on the tile's nearest depth, in pyramid units.
    pub near_depth: u32,
}

impl TerrainCullRect {
    /// Builds a rectangle from its corners and near depth.
    #[must_use]
    pub const fn new(min: [u32; 2], max: [u32; 2], near_depth: u32) -> Self {
        Self {
            min,
            max,
            near_depth,
        }
    }
}

/// One visibility candidate, in physical units, as the caller supplies it.
///
/// The fields mirror
/// [`PlanetTerrainFrameCandidate`](crate::planet_terrain_frame::PlanetTerrainFrameCandidate)
/// plus the draw span the caller wants recorded for a surviving tile.
///
/// `center` is in the same space as [`TerrainCullConfig::camera`]. The kernel
/// works in a camera-at-origin frame, so the packer subtracts the camera; a
/// caller that already has camera-relative centres can still pass the camera and
/// a zero origin.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TerrainCullCandidate {
    /// Indices the survivor's draw covers.
    pub index_count: u32,
    /// First index the survivor's draw reads.
    pub first_index: u32,
    /// Value added to every index of the survivor's draw.
    pub base_vertex: i32,
    /// Bounding-sphere centre, in world space.
    pub center: [f32; 3],
    /// Bounding-sphere radius, non-negative.
    pub radius: f32,
    /// Level of detail, rejected when it exceeds the policy maximum.
    pub lod: u8,
    /// Projected screen error in pixels, rejected when it exceeds the policy.
    pub screen_error: f32,
    /// Largest acceptable surface distance; `f32::INFINITY` for no limit.
    pub max_distance: f32,
    /// The occlusion rectangle, or `None` to skip the occlusion rule.
    pub occluder_rect: Option<TerrainCullRect>,
}

impl TerrainCullCandidate {
    /// A candidate with no distance limit, no screen-error limit and no
    /// occlusion test.
    #[must_use]
    pub fn unbounded(center: [f32; 3], radius: f32) -> Self {
        Self {
            center,
            radius,
            max_distance: f32::INFINITY,
            occluder_rect: None,
            ..Self::default()
        }
    }

    /// The same candidate with an occlusion rectangle attached.
    #[must_use]
    pub const fn with_occluder_rect(mut self, rect: TerrainCullRect) -> Self {
        self.occluder_rect = Some(rect);
        self
    }
}

/// The selection policy and the frame the kernel culls against.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainCullConfig {
    /// The camera position the frustum planes were built for.
    pub camera: [f32; 3],
    /// The six inward-facing frustum planes, in world space.
    pub frustum: [FrustumPlane; 6],
    /// Largest accepted level of detail.
    pub max_lod: u8,
    /// Largest accepted screen error, in pixels.
    pub max_screen_error: f32,
    /// Occluder pyramid dimensions; a zero axis disables the occlusion rule.
    pub occluder_cells: [u32; 2],
    /// Whether the occlusion rule runs at all.
    pub occlusion: bool,
    /// Declared bound on `|centre - camera|`, feeding the radius slack.
    pub max_center_magnitude: f32,
    /// Declared bound on a folded plane distance.
    pub max_plane_distance: f32,
    /// Declared bound on a plane normal component.
    pub max_normal_magnitude: f32,
}

impl Default for TerrainCullConfig {
    fn default() -> Self {
        Self {
            camera: [0.0; 3],
            frustum: [FrustumPlane::new([0.0, 0.0, 1.0], 0.0); 6],
            max_lod: u8::MAX,
            max_screen_error: f32::INFINITY,
            occluder_cells: [0, 0],
            occlusion: false,
            max_center_magnitude: TERRAIN_CULL_DEFAULT_CENTER_MAGNITUDE,
            max_plane_distance: TERRAIN_CULL_DEFAULT_PLANE_DISTANCE,
            max_normal_magnitude: TERRAIN_CULL_DEFAULT_NORMAL_MAGNITUDE,
        }
    }
}

impl TerrainCullConfig {
    /// A config for one planet frame: a camera, a frustum and default policy.
    #[must_use]
    pub fn for_planet(camera: [f32; 3], frustum: [FrustumPlane; 6]) -> Self {
        Self {
            camera,
            frustum,
            ..Self::default()
        }
    }

    /// The bound on the rounding error the frustum dot product can accumulate.
    ///
    /// The kernel multiplies three normal/centre pairs and adds a plane
    /// distance. Each product rounds once (`2^-17`), each normal component
    /// carries a `2^-17` quantization error against a centre of magnitude at
    /// most `max_center_magnitude`, each centre component carries a `2^-17`
    /// error against a normal of magnitude at most `max_normal_magnitude`, and
    /// the folded plane distance rounds once. Three products plus the distance
    /// give
    ///
    /// `3 * 2^-17 * (max_normal_magnitude + max_center_magnitude + 2)`.
    ///
    /// A radius inflated by this bound turns "the kernel's signed distance plus
    /// radius is negative" into "the true signed distance plus radius is
    /// negative", which is the whole conservatism argument.
    #[must_use]
    pub fn radius_slack(&self) -> f32 {
        3.0 * TERRAIN_CULL_ROUNDING_UNIT
            * (self.max_normal_magnitude + self.max_center_magnitude + 2.0)
    }

    /// [`Self::radius_slack`] in fixed-point units, rounded up, with one unit of
    /// headroom for the ceiling itself.
    #[must_use]
    pub fn radius_slack_fixed(&self) -> i64 {
        let scaled = f64::from(self.radius_slack()) * FIXED_SCALE;
        let rounded = scaled.ceil();
        if rounded >= MAX_MAGNITUDE_F {
            return I32_MAX as i64;
        }
        (rounded as i64).saturating_add(1)
    }

    /// Checks every declared bound, so the packing side can rely on it.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainCullError::InvalidConfig`] naming the first offending
    /// field.
    pub fn validate(&self) -> Result<(), TerrainCullError> {
        let fields = [
            (self.camera[0], "camera.x"),
            (self.camera[1], "camera.y"),
            (self.camera[2], "camera.z"),
            (self.max_screen_error, "max_screen_error"),
        ];
        for (value, field) in fields {
            if value.is_nan() {
                return Err(TerrainCullError::InvalidConfig {
                    field,
                    detail: "is NaN",
                });
            }
        }
        for (value, field) in [
            (self.max_center_magnitude, "max_center_magnitude"),
            (self.max_plane_distance, "max_plane_distance"),
            (self.max_normal_magnitude, "max_normal_magnitude"),
        ] {
            if !(value > 0.0 && value <= TERRAIN_CULL_MAX_MAGNITUDE) {
                return Err(TerrainCullError::InvalidConfig {
                    field,
                    detail: "must be finite, positive and at most TERRAIN_CULL_MAX_MAGNITUDE",
                });
            }
        }
        for plane in self.frustum.iter() {
            for value in plane.normal.iter() {
                if !value.is_finite() {
                    return Err(TerrainCullError::InvalidConfig {
                        field: "frustum.normal",
                        detail: "is not finite",
                    });
                }
                if value.abs() > self.max_normal_magnitude {
                    return Err(TerrainCullError::InvalidConfig {
                        field: "frustum.normal",
                        detail: "exceeds max_normal_magnitude",
                    });
                }
            }
            if !plane.distance.is_finite() {
                return Err(TerrainCullError::InvalidConfig {
                    field: "frustum.distance",
                    detail: "is not finite",
                });
            }
        }
        let cells = u64::from(self.occluder_cells[0]) * u64::from(self.occluder_cells[1]);
        if cells > u64::from(u32::MAX) {
            return Err(TerrainCullError::InvalidConfig {
                field: "occluder_cells",
                detail: "the cell product leaves u32",
            });
        }
        Ok(())
    }

    /// Packs the config and the candidates into the device ABI.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainCullError::InvalidConfig`] on a rejected config,
    /// [`TerrainCullError::NonFiniteField`],
    /// [`TerrainCullError::FieldOutOfRange`],
    /// [`TerrainCullError::NegativeQuantity`] or
    /// [`TerrainCullError::ArithmeticOverflow`] on a rejected field, and
    /// [`TerrainCullError::CandidateCountExceedsBudget`] when the candidate
    /// array is longer than `u32`.
    pub fn pack(
        &self,
        candidates: &[TerrainCullCandidate],
        occluders: &[u32],
    ) -> Result<TerrainCullPacked, TerrainCullError> {
        self.validate()?;
        let count =
            u32::try_from(candidates.len()).map_err(|_| TerrainCullError::ArithmeticOverflow)?;
        let expected_cells = u64::from(self.occluder_cells[0]) * u64::from(self.occluder_cells[1]);
        if occluders.len() as u64 != expected_cells {
            return Err(TerrainCullError::InvalidConfig {
                field: "occluders",
                detail: "length does not match occluder_cells",
            });
        }
        let mut uniform = TerrainCullUniform::default();
        for (plane, row) in self.frustum.iter().zip(uniform.rows.iter_mut()) {
            let folded = f64::from(plane.distance)
                + f64::from(plane.normal[0]) * f64::from(self.camera[0])
                + f64::from(plane.normal[1]) * f64::from(self.camera[1])
                + f64::from(plane.normal[2]) * f64::from(self.camera[2]);
            let distance = pack_bounded(
                folded,
                self.max_plane_distance,
                "frustum.distance",
                u32::MAX,
            )?;
            let mut normal = [0_i32; 3];
            for (axis, value) in plane.normal.iter().enumerate() {
                normal[axis] = pack_round(*value, "frustum.normal", u32::MAX)?;
            }
            *row = TerrainCullWord::new([normal[0], normal[1], normal[2], distance]);
        }
        uniform.rows[6] = TerrainCullWord::new([
            count as i32,
            i32::from(self.max_lod),
            pack_threshold(self.max_screen_error, "max_screen_error", u32::MAX)?,
            i32::from(self.occlusion),
        ]);
        uniform.rows[7] = TerrainCullWord::new([
            self.occluder_cells[0] as i32,
            self.occluder_cells[1] as i32,
            0,
            0,
        ]);
        uniform.rows[8] = TerrainCullWord::default();

        let slack = self.radius_slack_fixed();
        let mut packed = Vec::with_capacity(candidates.len());
        for (index, candidate) in candidates.iter().enumerate() {
            let index = index as u32;
            packed.push(self.pack_candidate(candidate, index, slack)?);
        }
        Ok(TerrainCullPacked {
            uniform,
            candidates: packed,
            occluders: occluders.to_vec(),
        })
    }

    fn pack_candidate(
        &self,
        candidate: &TerrainCullCandidate,
        index: u32,
        slack: i64,
    ) -> Result<TerrainCullCandidateWords, TerrainCullError> {
        if !candidate.radius.is_finite() || candidate.radius < 0.0 {
            return Err(TerrainCullError::NegativeQuantity {
                candidate: index,
                field: "radius",
            });
        }
        let mut center = [0_i32; 3];
        for (axis, value) in candidate.center.iter().enumerate() {
            let relative = f64::from(*value) - f64::from(self.camera[axis]);
            center[axis] = pack_bounded(relative, self.max_center_magnitude, "center", index)?;
        }
        let radius = pack_ceil(candidate.radius, "radius", index)?
            .saturating_add(i32::try_from(slack).unwrap_or(I32_MAX));
        let max_distance = pack_threshold(candidate.max_distance, "max_distance", index)?;
        let screen_error = pack_floor(candidate.screen_error, "screen_error", index)?;
        let rect = candidate.occluder_rect.unwrap_or_default();
        Ok(TerrainCullCandidateWords {
            rows: [
                TerrainCullWord::new([
                    candidate.index_count as i32,
                    candidate.first_index as i32,
                    candidate.base_vertex,
                    i32::from(candidate.lod),
                ]),
                TerrainCullWord::new([center[0], center[1], center[2], radius]),
                TerrainCullWord::new([
                    max_distance,
                    screen_error,
                    rect.min[0] as i32,
                    rect.min[1] as i32,
                ]),
                TerrainCullWord::new([
                    rect.max[0] as i32,
                    rect.max[1] as i32,
                    rect.near_depth as i32,
                    0,
                ]),
            ],
        })
    }
}

fn finish(scaled: f64, index: u32, field: &'static str) -> Result<i32, TerrainCullError> {
    if scaled.abs() >= MAX_MAGNITUDE_F {
        return Err(TerrainCullError::FieldOutOfRange {
            candidate: index,
            field,
        });
    }
    Ok(scaled as i32)
}

fn pack_round(value: f32, field: &'static str, index: u32) -> Result<i32, TerrainCullError> {
    if !value.is_finite() {
        return Err(TerrainCullError::NonFiniteField {
            candidate: index,
            field,
        });
    }
    finish((f64::from(value) * FIXED_SCALE).round(), index, field)
}

fn pack_bounded(
    value: f64,
    bound: f32,
    field: &'static str,
    index: u32,
) -> Result<i32, TerrainCullError> {
    if !value.is_finite() {
        return Err(TerrainCullError::NonFiniteField {
            candidate: index,
            field,
        });
    }
    if value.abs() > f64::from(bound) {
        return Err(TerrainCullError::FieldOutOfRange {
            candidate: index,
            field,
        });
    }
    finish((value * FIXED_SCALE).round(), index, field)
}

fn pack_ceil(value: f32, field: &'static str, index: u32) -> Result<i32, TerrainCullError> {
    if !value.is_finite() {
        return Err(TerrainCullError::NonFiniteField {
            candidate: index,
            field,
        });
    }
    finish((f64::from(value) * FIXED_SCALE).ceil(), index, field)
}

fn pack_floor(value: f32, field: &'static str, index: u32) -> Result<i32, TerrainCullError> {
    if !value.is_finite() {
        return Err(TerrainCullError::NonFiniteField {
            candidate: index,
            field,
        });
    }
    let scaled = (f64::from(value) * FIXED_SCALE).floor();
    // Saturating is sound for a lower bound: the true value is at least what
    // the ceiling of the fixed-point range can express, so a screen error too
    // large to encode still compares as "very large" and culls exactly the
    // tiles the host culls. Rejecting instead would fail a frame over a number
    // whose only meaning is "far past the limit".
    if scaled >= MAX_MAGNITUDE_F {
        return Ok(I32_MAX);
    }
    finish(scaled, index, field)
}

/// A threshold: `f32::INFINITY` means "no limit" and saturates, everything else
/// rounds up so the kernel's comparison stays conservative.
fn pack_threshold(value: f32, field: &'static str, index: u32) -> Result<i32, TerrainCullError> {
    if value.is_nan() || value < 0.0 {
        return Err(TerrainCullError::NegativeQuantity {
            candidate: index,
            field,
        });
    }
    if value.is_infinite() {
        return Ok(I32_MAX);
    }
    pack_ceil(value, field, index)
}

// ---------------------------------------------------------------------------
// Integer twin
// ---------------------------------------------------------------------------

fn abs_u32(value: i32) -> u32 {
    if value < 0 {
        0_u32.wrapping_sub(value as u32)
    } else {
        value as u32
    }
}

/// Saturating `i32` addition, bit-identical to the kernel's `sat_add`.
fn sat_add(a: i32, b: i32) -> i32 {
    let sum = a.wrapping_add(b);
    if a > 0 && b > 0 && sum < 0 {
        return I32_MAX;
    }
    if (a < 0 && b < 0 && sum >= 0) || sum < I32_MIN {
        return I32_MIN;
    }
    sum
}

/// Saturating `i32` subtraction, bit-identical to the kernel's `sat_sub`.
fn sat_sub(a: i32, b: i32) -> i32 {
    if b == I32_MIN {
        return I32_MAX;
    }
    sat_add(a, -b)
}

/// `Q16.16 x Q16.16 -> Q16.16`, round half away from zero, saturating.
///
/// The rounding is away from zero, not up: `(product + 0x8000) >> 16` would
/// round `-0.5` units to zero where the kernel yields one unit, and the two
/// would then differ at every exact half.
fn mul_q16(a: i32, b: i32) -> i32 {
    let negative = (a < 0) != (b < 0);
    let product = u64::from(abs_u32(a)) * u64::from(abs_u32(b));
    let rounded = (product + 0x8000) >> 16;
    if rounded >= 0x8000_0000 {
        return if negative { I32_MIN } else { I32_MAX };
    }
    let magnitude = rounded as i32;
    if negative {
        -magnitude
    } else {
        magnitude
    }
}

/// Exact integer square root by Newton's method from an over-estimate.
fn isqrt(value: u64) -> u64 {
    if value < 2 {
        return value;
    }
    let bits = 64 - value.leading_zeros();
    let mut root = 1_u64 << bits.div_ceil(2);
    loop {
        let next = (root + value / root) / 2;
        if next >= root {
            return root;
        }
        root = next;
    }
}

/// Length of `(x, y, z)`, floor of the exact value, saturating.
fn length3_q16(x: i32, y: i32, z: i32) -> i32 {
    let x = u64::from(abs_u32(x));
    let y = u64::from(abs_u32(y));
    let z = u64::from(abs_u32(z));
    let squared = x * x + y * y + z * z;
    let root = isqrt(squared);
    if root >= 0x8000_0000 {
        return I32_MAX;
    }
    root as i32
}

fn signed_distance_q16(normal: [i32; 3], center: [i32; 3], distance: i32) -> i32 {
    let x = mul_q16(normal[0], center[0]);
    let y = mul_q16(normal[1], center[1]);
    let z = mul_q16(normal[2], center[2]);
    sat_add(sat_add(sat_add(x, y), z), distance)
}

fn candidate_word(packed: &TerrainCullPacked, index: u32, word: u32) -> i32 {
    packed.candidate_word(index, word).unwrap_or(0)
}

fn fully_occluded(packed: &TerrainCullPacked, index: u32) -> bool {
    let cells_x = packed.uniform.word(7, 0).unwrap_or(0) as u32;
    let cells_y = packed.uniform.word(7, 1).unwrap_or(0) as u32;
    if cells_x == 0 || cells_y == 0 {
        return false;
    }
    let min_x = candidate_word(packed, index, 10) as u32;
    let min_y = candidate_word(packed, index, 11) as u32;
    let max_x = candidate_word(packed, index, 12) as u32;
    let max_y = candidate_word(packed, index, 13) as u32;
    if min_x > max_x || min_y > max_y {
        return false;
    }
    if max_x >= cells_x || max_y >= cells_y {
        return false;
    }
    let near_depth = candidate_word(packed, index, 14) as u32;
    let mut worst = 0_u32;
    for y in min_y..=max_y {
        let row = y * cells_x;
        for x in min_x..=max_x {
            let cell = packed
                .occluders
                .get((row + x) as usize)
                .copied()
                .unwrap_or(u32::MAX);
            if cell > worst {
                worst = cell;
            }
        }
    }
    if worst == TERRAIN_CULL_DEPTH_FAR {
        return false;
    }
    worst < near_depth
}

/// The four rejection rules, evaluated exactly as the kernel evaluates them.
///
/// Returns `true` when the candidate is rejected.
#[must_use]
pub fn terrain_cull_rejects(packed: &TerrainCullPacked, index: u32) -> bool {
    let center = [
        candidate_word(packed, index, 4),
        candidate_word(packed, index, 5),
        candidate_word(packed, index, 6),
    ];
    let radius = candidate_word(packed, index, 7);
    let max_distance = candidate_word(packed, index, 8);
    let screen_error = candidate_word(packed, index, 9);

    for plane in 0..TERRAIN_CULL_PLANE_COUNT {
        let row = packed.uniform.rows[plane].words();
        let distance = signed_distance_q16([row[0], row[1], row[2]], center, row[3]);
        if sat_add(distance, radius) < 0 {
            return true;
        }
    }

    let length = length3_q16(center[0], center[1], center[2]);
    if sat_sub(length, radius) > max_distance {
        return true;
    }

    if candidate_word(packed, index, 3) > packed.uniform.word(6, 1).unwrap_or(0) {
        return true;
    }
    if screen_error > packed.uniform.word(6, 2).unwrap_or(0) {
        return true;
    }

    if packed.uniform.word(6, 3).unwrap_or(0) != 0 && fully_occluded(packed, index) {
        return true;
    }
    false
}

/// One tile's verdict, `true` when the candidate survives.
#[must_use]
pub fn terrain_cull_verdicts(packed: &TerrainCullPacked) -> Vec<bool> {
    let count = packed.candidate_count();
    (0..count)
        .map(|index| !terrain_cull_rejects(packed, index))
        .collect()
}

/// The compacted draw list, as the device computes it.
///
/// The records are the surviving candidates in ascending slot order, each
/// carrying its own `first_instance`. Running this on packed input and comparing
/// the bytes against a device readback is the parity assertion.
#[must_use]
pub fn terrain_cull_plan_from_packed(packed: &TerrainCullPacked) -> TerrainCullPlan {
    let count = packed.candidate_count();
    let mut records = Vec::new();
    for index in 0..count {
        if terrain_cull_rejects(packed, index) {
            continue;
        }
        records.push(TerrainCullIndirectRecord {
            index_count: candidate_word(packed, index, 0) as u32,
            instance_count: 1,
            first_index: candidate_word(packed, index, 1) as u32,
            base_vertex: candidate_word(packed, index, 2),
            first_instance: index,
        });
    }
    let draw_count = u32::try_from(records.len()).unwrap_or(u32::MAX);
    TerrainCullPlan {
        records,
        draw_count,
    }
}

/// The compacted result: the records to draw and how many of them are valid.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TerrainCullPlan {
    /// The compacted records; `records.len() == draw_count as usize`.
    pub records: Vec<TerrainCullIndirectRecord>,
    /// Records the device published as drawable; zero means an empty frame.
    pub draw_count: u32,
}

impl TerrainCullPlan {
    /// Bytes of indirect arguments `draw_count` records occupy.
    #[must_use]
    pub fn indirect_bytes(&self) -> u64 {
        self.draw_count as u64 * TERRAIN_CULL_INDIRECT_BYTES
    }

    /// Whether the frame draws nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.draw_count == 0
    }
}

/// The host-side integer twin of the kernel.
///
/// Packs the caller's candidates exactly as the device ABI does, then evaluates
/// the four rules with the same integer operations, so the record bytes it
/// produces are directly comparable to a device readback. It is also the plan
/// [`TerrainCullOutcome::CpuFallback`] carries.
///
/// # Errors
///
/// Returns every error [`TerrainCullConfig::pack`] returns.
pub fn terrain_cull_reference(
    config: &TerrainCullConfig,
    candidates: &[TerrainCullCandidate],
    occluders: &[u32],
) -> Result<TerrainCullPlan, TerrainCullError> {
    let packed = config.pack(candidates, occluders)?;
    Ok(terrain_cull_plan_from_packed(&packed))
}

// ---------------------------------------------------------------------------
// Budget
// ---------------------------------------------------------------------------

/// The three limits checked before any device resource is created.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TerrainCullBudget {
    /// Largest accepted candidate count.
    pub max_candidates: u32,
    /// Largest accepted indirect record count.
    pub max_indirect_records: u32,
    /// Largest accepted total owned buffer bytes.
    pub max_buffer_bytes: u64,
}

impl Default for TerrainCullBudget {
    fn default() -> Self {
        Self::for_candidates(4_096)
    }
}

impl TerrainCullBudget {
    /// A budget sized for one batch of `candidates` candidates with occlusion
    /// disabled.
    #[must_use]
    pub fn for_candidates(candidates: u32) -> Self {
        Self::for_candidates_and_occluders(candidates, 0)
    }

    /// A budget sized for one batch of `candidates` candidates and an
    /// `occluder_cells`-cell depth pyramid.
    ///
    /// The occluder pyramid is an owned buffer, so a budget built without it
    /// under-counts and a dispatch that then enables occlusion is refused. This
    /// constructor is the one to use whenever the config sets `occlusion`.
    #[must_use]
    pub fn for_candidates_and_occluders(candidates: u32, occluder_cells: u64) -> Self {
        // Reuse the exact byte model rather than re-deriving it: a hand-rolled
        // sum here would drift from `bytes_for` and reject the very batch it
        // was built for.
        let bytes = Self::bytes_for(candidates, candidates, occluder_cells)
            .map_or(u64::MAX, |admission| admission.total_bytes);
        Self {
            max_candidates: candidates,
            max_indirect_records: candidates,
            max_buffer_bytes: bytes,
        }
    }

    /// The byte totals of one dispatch, or `None` when a product leaves `u64`.
    ///
    /// Every allocation is at least one word, so a zero-candidate dispatch still
    /// creates bindable buffers.
    #[must_use]
    pub fn bytes_for(
        candidates: u32,
        records: u32,
        occluder_cells: u64,
    ) -> Option<TerrainCullAdmission> {
        let candidate_bytes = u64::from(candidates).checked_mul(TERRAIN_CULL_CANDIDATE_BYTES)?;
        let record_bytes = u64::from(records).checked_mul(TERRAIN_CULL_INDIRECT_BYTES)?;
        let occluder_bytes = occluder_cells.checked_mul(4)?;
        let staging_bytes = record_bytes.checked_add(TERRAIN_CULL_COUNT_BYTES)?;
        let total_bytes = candidate_bytes
            .checked_add(record_bytes)?
            .checked_add(occluder_bytes)?
            .checked_add(TERRAIN_CULL_UNIFORM_BYTES)?
            .checked_add(TERRAIN_CULL_COUNT_BYTES)?
            .checked_add(staging_bytes)?;
        let threads = u64::from(candidates).div_ceil(u64::from(TERRAIN_CULL_WORKGROUP))
            * u64::from(TERRAIN_CULL_WORKGROUP);
        Some(TerrainCullAdmission {
            candidates,
            records,
            candidate_bytes: candidate_bytes.max(4),
            record_bytes: record_bytes.max(4),
            occluder_bytes: occluder_bytes.max(4),
            staging_bytes: staging_bytes.max(4),
            total_bytes: total_bytes.max(4),
            dispatch_threads: threads,
        })
    }

    /// Checks all three limits for one dispatch, in the documented order.
    ///
    /// The order is candidates, indirect records, bytes, so a caller can rely on
    /// which limit reports first. No check touches a device, and a rejection
    /// leaves no buffer behind because the caller has not created one yet.
    ///
    /// # Errors
    ///
    /// Returns the corresponding budget variant,
    /// [`TerrainCullError::RecordBudgetBelowCandidates`] when the record limit
    /// cannot hold a candidate, or [`TerrainCullError::ArithmeticOverflow`] when
    /// a total leaves `u64`.
    pub fn admit(
        &self,
        candidates: u32,
        records: u32,
        occluder_cells: u64,
    ) -> Result<TerrainCullAdmission, TerrainCullError> {
        if candidates > self.max_candidates {
            return Err(TerrainCullError::CandidateCountExceedsBudget {
                required: candidates,
                limit: self.max_candidates,
            });
        }
        if records > self.max_indirect_records {
            return Err(TerrainCullError::IndirectRecordsExceedBudget {
                required: records,
                limit: self.max_indirect_records,
            });
        }
        let admission = Self::bytes_for(candidates, records, occluder_cells)
            .ok_or(TerrainCullError::ArithmeticOverflow)?;
        if admission.total_bytes > self.max_buffer_bytes {
            return Err(TerrainCullError::BufferBudgetExceeded {
                required: admission.total_bytes,
                limit: self.max_buffer_bytes,
            });
        }
        Ok(admission)
    }

    /// Whether the record limit can hold every candidate, which the compaction
    /// pass needs to be able to write one record per survivor.
    #[must_use]
    pub const fn holds_every_candidate(&self) -> bool {
        self.max_indirect_records >= self.max_candidates
    }
}

/// The byte and thread totals of one admitted dispatch.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TerrainCullAdmission {
    /// Candidates dispatched.
    pub candidates: u32,
    /// Record slots allocated.
    pub records: u32,
    /// Bytes of the candidate buffer.
    pub candidate_bytes: u64,
    /// Bytes of the indirect record buffer.
    pub record_bytes: u64,
    /// Bytes of the occluder pyramid buffer.
    pub occluder_bytes: u64,
    /// Bytes of the readback staging buffer.
    pub staging_bytes: u64,
    /// Bytes of every owned buffer.
    pub total_bytes: u64,
    /// Threads the candidate pass covers.
    pub dispatch_threads: u64,
}

// ---------------------------------------------------------------------------
// Error
// ---------------------------------------------------------------------------

/// Why a cull dispatch or its packing was rejected.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TerrainCullError {
    /// The batch holds more candidates than the budget allows.
    CandidateCountExceedsBudget {
        /// The requested count.
        required: u32,
        /// The accepted count.
        limit: u32,
    },
    /// The batch holds more indirect records than the budget allows.
    IndirectRecordsExceedBudget {
        /// The requested count.
        required: u32,
        /// The accepted count.
        limit: u32,
    },
    /// The owned buffers would exceed the byte budget.
    BufferBudgetExceeded {
        /// The requested bytes.
        required: u64,
        /// The accepted bytes.
        limit: u64,
    },
    /// The record limit cannot hold one record per candidate, so the compaction
    /// pass would write past the buffer.
    RecordBudgetBelowCandidates {
        /// The accepted record count.
        records: u32,
        /// The accepted candidate count.
        candidates: u32,
    },
    /// A byte or word total left its integer type.
    ArithmeticOverflow,
    /// A configuration field was rejected.
    InvalidConfig {
        /// The field name.
        field: &'static str,
        /// What was wrong.
        detail: &'static str,
    },
    /// A candidate field was not finite.
    NonFiniteField {
        /// The candidate index, or `u32::MAX` for a config field.
        candidate: u32,
        /// The field name.
        field: &'static str,
    },
    /// A candidate field was outside the fixed-point or declared range.
    FieldOutOfRange {
        /// The candidate index, or `u32::MAX` for a config field.
        candidate: u32,
        /// The field name.
        field: &'static str,
    },
    /// A quantity that must not be negative was negative.
    NegativeQuantity {
        /// The candidate index, or `u32::MAX` for a config field.
        candidate: u32,
        /// The field name.
        field: &'static str,
    },
    /// The device stage holds fewer candidates than the dispatch needs.
    CapacityExceeded {
        /// The requested count.
        required: u32,
        /// The staged capacity.
        capacity: u32,
    },
    /// The device reported a fault while staging or dispatching.
    DeviceFault {
        /// What failed.
        stage: &'static str,
        /// The device message.
        detail: String,
    },
    /// The hierarchical Z buffer refused the chain it was asked to build.
    ///
    /// The HZB keeps its own budget — its level count, query count and bytes are
    /// not part of this stage's byte model — so its refusals travel here
    /// unflattened and a caller can still tell which limit fired.
    Hzb(TerrainHzbError),
}

impl fmt::Display for TerrainCullError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CandidateCountExceedsBudget { required, limit } => {
                write!(
                    formatter,
                    "candidate count {required} exceeds budget {limit}"
                )
            }
            Self::IndirectRecordsExceedBudget { required, limit } => {
                write!(
                    formatter,
                    "indirect record count {required} exceeds budget {limit}"
                )
            }
            Self::BufferBudgetExceeded { required, limit } => {
                write!(formatter, "buffer bytes {required} exceed budget {limit}")
            }
            Self::RecordBudgetBelowCandidates {
                records,
                candidates,
            } => write!(
                formatter,
                "record budget {records} cannot hold {candidates} candidates"
            ),
            Self::ArithmeticOverflow => write!(formatter, "a size total left its integer type"),
            Self::InvalidConfig { field, detail } => {
                write!(formatter, "invalid config field `{field}`: {detail}")
            }
            Self::NonFiniteField { candidate, field } => {
                write!(
                    formatter,
                    "candidate {candidate} field `{field}` is not finite"
                )
            }
            Self::FieldOutOfRange { candidate, field } => {
                write!(
                    formatter,
                    "candidate {candidate} field `{field}` is out of range"
                )
            }
            Self::NegativeQuantity { candidate, field } => {
                write!(
                    formatter,
                    "candidate {candidate} field `{field}` is negative"
                )
            }
            Self::CapacityExceeded { required, capacity } => write!(
                formatter,
                "dispatch needs {required} candidates, stage holds {capacity}"
            ),
            Self::DeviceFault { stage, detail } => {
                write!(formatter, "device fault in `{stage}`: {detail}")
            }
            Self::Hzb(error) => write!(formatter, "hierarchical Z buffer refused: {error}"),
        }
    }
}

impl From<TerrainHzbError> for TerrainCullError {
    fn from(error: TerrainHzbError) -> Self {
        Self::Hzb(error)
    }
}

impl std::error::Error for TerrainCullError {}

#[cfg(test)]
#[path = "../text/unit/terrain_cull.rs"]
mod terrain_cull_tests;
