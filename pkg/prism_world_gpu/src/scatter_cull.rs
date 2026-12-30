//! GPU-side scatter-instance culling with per-group indirect draw arguments.
//!
//! Terrain tiles are culled one draw at a time and a surviving tile *is* a draw.
//! Scatter instances are the other way round: thousands of small props share one
//! index span per category, and the host only needs to know which instances that
//! span must be drawn with. This module moves both the per-instance decision and
//! the per-category grouping to a compute kernel that writes the
//! `draw_indexed_indirect` arguments the renderer hands to `multi_draw_indirect`,
//! so the host never reads a result back in the normal path and never touches an
//! indirect record.
//!
//! # Rules
//!
//! The kernel evaluates the same four rejection rules, in the same order, as the
//! host selection:
//!
//! 1. **frustum** — the instance's bounding sphere is entirely outside one of the
//!    six planes,
//! 2. **distance** — its surface distance exceeds its own `max_distance`,
//! 3. **LOD** — its level or its screen error is outside the selection policy,
//! 4. **occlusion** — its screen rectangle is covered by strictly nearer
//!    geometry (only when the caller supplies an occluder pyramid *and* the
//!    instance carries a rectangle).
//!
//! # Grouping
//!
//! Every instance names a group — a scatter category, a layer, a material span.
//! The kernel publishes exactly one indirect record per group, at the group's own
//! index, so the record array needs no second compaction and its layout is
//! positional: record `g` is group `g`. An empty group still gets a record with
//! `instance_count = 0`, which `draw_indexed_indirect` treats as a no-op. The
//! instance slots themselves are compacted group-major — group 0's survivors in
//! ascending slot order, then group 1's, and so on — and each record's
//! `first_instance` is that group's first slot in the run, so a vertex shader
//! fetches instance `k` of a draw from `plane[first_instance + k]`.
//!
//! # Ordering and determinism
//!
//! The verdict pass writes each verdict at the instance's own slot. The
//! compaction pass then runs as a *single* invocation: no atomic, no workgroup
//! memory, no cross-thread read, and no dependence on the workgroup
//! decomposition, so the run layout is a pure function of the verdicts. The
//! verdict plane and the instance-run plane are separate halves of one buffer, so
//! the compaction never reads a word it is about to write — see
//! `src/shaders/scatter_cull.wgsl`. The unused tail of the run plane is zeroed,
//! which makes the whole buffer a pure function of the input: two dispatches of
//! one batch are byte-identical, and a host twin can be compared against the
//! entire device state rather than a prefix.
//!
//! # Integer ABI and determinism
//!
//! Every device geometry quantity is Q16.16 fixed point in an `i32`: resolution
//! `2^-16` ([`SCATTER_CULL_FIXED_UNIT`]), so an in-domain field is within
//! `2^-17` of the caller's value. The kernel contains no float value and no
//! atomic, so no vendor latitude (FMA contraction, denormal flush, the `ULP` of a
//! transcendental) can reach a verdict. The kernel multiplies with
//! round-half-away-from-zero ([`mul_q16`] semantics), adds with saturation, and
//! its square root is the exact integer floor.
//!
//! One instance is [`SCATTER_CULL_CANDIDATE_ROWS`] rows of four `i32`
//! ([`SCATTER_CULL_CANDIDATE_BYTES`] bytes); one group entry is
//! [`SCATTER_CULL_GROUP_BYTES`]; one indirect record is
//! [`SCATTER_CULL_INDIRECT_WORDS`] words ([`SCATTER_CULL_INDIRECT_BYTES`] bytes),
//! the exact layout of `prism_render_driver`'s `DRAW_INDEXED_INDIRECT_ARGS_SIZE`;
//! the uniform block is [`SCATTER_CULL_UNIFORM_BYTES`]. The row table is
//! documented in `src/shaders/scatter_cull.wgsl`; [`ScatterCullConfig::pack`] is
//! the only producer and [`scatter_cull_plan_from_packed`] the only consumer, so
//! the two cannot drift.
//!
//! # Conservatism
//!
//! The kernel may keep an instance the host would have rejected; it never rejects
//! an instance the host would have kept. Each rule compares a lower bound of the
//! host's quantity against an upper bound of the host's threshold, and the
//! packing side supplies those bounds ([`ScatterCullConfig::radius_slack`]
//! carries the derived bound on every rounding the frustum dot product can
//! accumulate). `docs/scatter_cull_zh.md` records the derivation, and
//! `text/unit/scatter_cull.rs` pins it with a constructed counterexample: the
//! host rejects `x < -102` while the kernel rejects only `x < -102.3751`.
//!
//! # Budgets and fallback
//!
//! Four limits are checked before any device resource exists
//! ([`ScatterCullBudget::admit`]): instance count, indirect record count, group
//! count and total buffer bytes. A breach is a hard error that allocates nothing,
//! never a clipped batch. When no usable compute device is present,
//! [`scatter_cull_routed`] returns [`ScatterCullOutcome::CpuFallback`] carrying
//! the host-side integer plan, so the caller draws the correct direct path and
//! records the event in [`ScatterCullCounters`] instead of silently drawing the
//! wrong thing.

#[cfg(feature = "gpu")]
mod dispatch;
#[cfg(feature = "gpu")]
mod stage;

#[cfg(feature = "gpu")]
pub use dispatch::{
    scatter_cull_routed, ScatterCullCounters, ScatterCullFallbackReason, ScatterCullOutcome,
};
#[cfg(feature = "gpu")]
pub use stage::{GpuScatterCull, ScatterCullReadback};

use core::fmt;
use std::vec::Vec;

use crate::FrustumPlane;

/// Version of the integer ABI below. Bumped whenever a row or a word moves.
pub const SCATTER_CULL_ABI_VERSION: u32 = 1;

/// Fractional bits of the fixed-point representation.
pub const SCATTER_CULL_FRACTION_BITS: u32 = 16;

/// One unit of the fixed-point representation, as a float, for decoding.
pub const SCATTER_CULL_FIXED_UNIT: f32 = 1.0 / 65_536.0;

/// Half a fixed-point unit: the largest error rounding a field to nearest adds.
pub const SCATTER_CULL_ROUNDING_UNIT: f32 = 1.0 / 131_072.0;

/// Largest physical magnitude the ABI can carry (`(2^31 - 1) / 2^16`).
pub const SCATTER_CULL_MAX_MAGNITUDE: f32 = 32_767.0;

/// Rows in one packed scaffold record.
pub const SCATTER_CULL_CANDIDATE_ROWS: usize = 4;

/// Words in one packed scaffold record.
pub const SCATTER_CULL_CANDIDATE_WORDS: usize = 16;

/// Bytes in one packed scaffold record.
pub const SCATTER_CULL_CANDIDATE_BYTES: u64 = 64;

/// Words in one group-table entry.
pub const SCATTER_CULL_GROUP_WORDS: usize = 4;

/// Bytes in one group-table entry (a `vec4<u32>`).
pub const SCATTER_CULL_GROUP_BYTES: u64 = 16;

/// Bytes in one group's scratch state (a `vec4<u32>`).
pub const SCATTER_CULL_GROUP_STATE_BYTES: u64 = 16;

/// Words in one indirect record.
pub const SCATTER_CULL_INDIRECT_WORDS: usize = 5;

/// Bytes in one indirect record, matching `DRAW_INDEXED_INDIRECT_ARGS_SIZE`.
pub const SCATTER_CULL_INDIRECT_BYTES: u64 = 20;

/// Rows in the uniform block.
pub const SCATTER_CULL_UNIFORM_ROWS: usize = 9;

/// Bytes in the uniform block.
pub const SCATTER_CULL_UNIFORM_BYTES: u64 = 144;

/// Bytes in the drawn-instance counter the compaction pass writes.
pub const SCATTER_CULL_COUNT_BYTES: u64 = 4;

/// Planes in the frustum uniform rows.
pub const SCATTER_CULL_PLANE_COUNT: usize = 6;

/// Threads per workgroup of the candidate pass, matching the shader.
pub const SCATTER_CULL_WORKGROUP: u32 = 64;

/// Workgroup size of the single-invocation compaction pass.
pub const SCATTER_CULL_COMPACT_WORKGROUP: u32 = 1;

/// A pyramid cell that holds no occluder. Larger than any real depth.
pub const SCATTER_CULL_DEPTH_FAR: u32 = u32::MAX;

/// Candidate `flags` bit 0: the occlusion rectangle is present.
///
/// With the bit clear the rectangle words are never read, so an instance without
/// a rectangle can never be culled by the occlusion rule even if its words happen
/// to name an in-range cell.
pub const SCATTER_CULL_FLAG_OCCLUDER_RECT: i32 = 1;

/// Entry point of the candidate pass, matching the shader.
pub const SCATTER_CULL_CANDIDATE_ENTRY: &str = "scatter_cull_candidates_main";

/// Entry point of the compaction pass, matching the shader.
pub const SCATTER_CULL_COMPACT_ENTRY: &str = "scatter_cull_compact_main";

/// WGSL source of the cull kernel.
pub const SCATTER_CULL_WGSL: &str = include_str!("shaders/scatter_cull.wgsl");

/// Default declared bound on a camera-relative instance centre.
///
/// A scatter batch is a local patch of a planet, so a camera-relative centre is
/// far smaller than a terrain tile's. The default leaves room for a whole
/// near-field patch rather than only the current cell. It is a declared bound,
/// not a guess: an instance outside it is rejected at pack time instead of being
/// quantised into a wrong record.
pub const SCATTER_CULL_DEFAULT_CENTER_MAGNITUDE: f32 = 16_384.0;

/// Default declared bound on a folded plane distance.
pub const SCATTER_CULL_DEFAULT_PLANE_DISTANCE: f32 = 8_192.0;

/// Default declared bound on a plane normal component.
pub const SCATTER_CULL_DEFAULT_NORMAL_MAGNITUDE: f32 = 1.0;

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
pub struct ScatterCullWord {
    words: [i32; 4],
}

impl ScatterCullWord {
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

/// One packed scaffold instance: the exact bytes the kernel reads per invocation.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ScatterCullCandidateWords {
    /// The rows, in ABI order.
    pub rows: [ScatterCullWord; SCATTER_CULL_CANDIDATE_ROWS],
}

impl ScatterCullCandidateWords {
    /// The `i32` at `row`/`column`, or `None` when the index does not exist.
    #[must_use]
    pub fn word(&self, row: usize, column: usize) -> Option<i32> {
        self.rows.get(row)?.words().get(column).copied()
    }
}

/// The uniform block, one row per plane plus the policy and pyramid rows.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ScatterCullUniform {
    /// The rows, in ABI order.
    pub rows: [ScatterCullWord; SCATTER_CULL_UNIFORM_ROWS],
}

impl ScatterCullUniform {
    /// The `i32` at `row`/`column`, or `None` when the index does not exist.
    #[must_use]
    pub fn word(&self, row: usize, column: usize) -> Option<i32> {
        self.rows.get(row)?.words().get(column).copied()
    }
}

/// One group-table entry: the draw span every instance of the group shares.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ScatterCullGroupEntry {
    words: [u32; SCATTER_CULL_GROUP_WORDS],
}

impl ScatterCullGroupEntry {
    /// Builds an entry from `(index_count, first_index, base_vertex, 0)`.
    #[must_use]
    pub const fn new(index_count: u32, first_index: u32, base_vertex: i32) -> Self {
        Self {
            words: [index_count, first_index, base_vertex as u32, 0],
        }
    }

    /// The four words, in ABI order.
    #[must_use]
    pub const fn words(&self) -> [u32; SCATTER_CULL_GROUP_WORDS] {
        self.words
    }

    /// Indices one instance of this group draws.
    #[must_use]
    pub const fn index_count(&self) -> u32 {
        self.words[0]
    }

    /// First index one instance of this group reads.
    #[must_use]
    pub const fn first_index(&self) -> u32 {
        self.words[1]
    }

    /// Value added to every index one instance of this group reads.
    #[must_use]
    pub const fn base_vertex(&self) -> i32 {
        self.words[2] as i32
    }
}

/// One indirect draw argument record, in `draw_indexed_indirect` order.
///
/// `first_instance` is the group's first slot in the compacted instance run,
/// relative to the run plane's base: instance `k` of the draw is
/// `instances[first_instance + k]`, and the caller re-draws the same
/// `instance_count` records from the same buffer after the next dispatch.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ScatterCullIndirectRecord {
    /// Indices to draw.
    pub index_count: u32,
    /// Instances to draw; `0` for an empty group, which draws nothing.
    pub instance_count: u32,
    /// First index to read.
    pub first_index: u32,
    /// Value added to every index.
    pub base_vertex: i32,
    /// First slot of the group's run in the instance plane.
    pub first_instance: u32,
}

impl ScatterCullIndirectRecord {
    /// Decodes every record in `bytes`, ignoring a trailing partial record.
    ///
    /// Decoding is a pure byte shuffle — no value is reinterpreted — which is
    /// what makes a byte comparison between two dispatches meaningful.
    #[must_use]
    pub fn decode_all(bytes: &[u8]) -> Vec<Self> {
        let stride = SCATTER_CULL_INDIRECT_BYTES as usize;
        let mut records = Vec::with_capacity(bytes.len() / stride);
        for chunk in bytes.chunks_exact(stride) {
            let mut words = [0_u32; SCATTER_CULL_INDIRECT_WORDS];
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
    pub fn words(&self) -> [u32; SCATTER_CULL_INDIRECT_WORDS] {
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
pub struct ScatterCullPacked {
    /// The uniform block.
    pub uniform: ScatterCullUniform,
    /// One packed record per instance, in ascending slot order.
    pub candidates: Vec<ScatterCullCandidateWords>,
    /// One entry per group, in ascending group index.
    pub groups: Vec<ScatterCullGroupEntry>,
    /// The occluder pyramid, `cells[0] * cells[1]` entries, smaller is nearer.
    pub occluders: Vec<u32>,
}

impl ScatterCullPacked {
    /// Number of instances, read from the uniform row that carries it.
    #[must_use]
    pub fn instance_count(&self) -> u32 {
        match self.uniform.word(6, 0) {
            Some(value) => value as u32,
            None => 0,
        }
    }

    /// Number of groups, read from the uniform row that carries it.
    #[must_use]
    pub fn group_count(&self) -> u32 {
        match self.uniform.word(7, 2) {
            Some(value) => value as u32,
            None => 0,
        }
    }

    /// Number of occluder cells the uniform block declares.
    #[must_use]
    pub fn occluder_cells(&self) -> Option<u64> {
        let cells_x = self.uniform.word(7, 0)? as u32;
        let cells_y = self.uniform.word(7, 1)? as u32;
        Some(u64::from(cells_x) * u64::from(cells_y))
    }

    /// The `i32` at `row`/`column` of instance `index`, or `None`.
    ///
    /// Word 0 is row 0 column 0, word 15 is row 3 column 3.
    #[must_use]
    pub fn candidate_word(&self, index: u32, word: u32) -> Option<i32> {
        self.candidates
            .get(index as usize)?
            .word((word >> 2) as usize, (word & 3) as usize)
    }

    /// Checks that every instance names a group that exists.
    ///
    /// [`ScatterCullConfig::pack`] guarantees this, so the check exists for a
    /// hand-built [`ScatterCullPacked`]: an out-of-range group would make the
    /// compaction pass index a group state that does not exist, which the device
    /// would clamp into a wrong record instead of reporting.
    ///
    /// # Errors
    ///
    /// Returns [`ScatterCullError::InstanceGroupOutOfRange`] naming the first
    /// offending instance.
    pub fn validate_groups(&self) -> Result<(), ScatterCullError> {
        let groups = self.group_count();
        for index in 0..self.instance_count() {
            let group = candidate_word(self, index, 0) as u32;
            if group >= groups {
                return Err(ScatterCullError::InstanceGroupOutOfRange {
                    instance: index,
                    group,
                    groups,
                });
            }
        }
        Ok(())
    }

    /// The group-table entry of `group`, or `None` when it does not exist.
    #[must_use]
    pub fn group_entry(&self, group: u32) -> Option<&ScatterCullGroupEntry> {
        self.groups.get(group as usize)
    }
}

fn candidate_word(packed: &ScatterCullPacked, index: u32, word: u32) -> i32 {
    packed.candidate_word(index, word).unwrap_or(0)
}

/// An inclusive rectangle of occluder-pyramid cells plus the instance's near
/// depth.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ScatterCullRect {
    /// Inclusive lower cell coordinate.
    pub min: [u32; 2],
    /// Inclusive upper cell coordinate.
    pub max: [u32; 2],
    /// Lower bound on the instance's nearest depth, in pyramid units.
    pub near_depth: u32,
}

impl ScatterCullRect {
    /// Builds a rectangle from its corners and near depth.
    #[must_use]
    pub const fn new(min: [u32; 2], max: [u32; 2], near_depth: u32) -> Self {
        Self {
            min,
            max,
            near_depth,
        }
    }

    /// The rectangle the ABI stores when there is none.
    ///
    /// `min > max` is what `fully_occluded` rejects first, so an absent rectangle
    /// can never contribute a cull even if the kernel reads it.
    const ABSENT: Self = Self {
        min: [u32::MAX, u32::MAX],
        max: [0, 0],
        near_depth: 0,
    };
}

/// The volume one instance occupies, as the caller supplies it.
///
/// Cameras and scatter patches both live in a local frame, so a sphere is the
/// common case; an axis-aligned box is accepted because a caller that already
/// has one should not have to compute a circumscribed sphere. Whatever the
/// variant, the packer reduces it to a bounding sphere: a sphere is conservative
/// for a sphere, and the box's half-sum radius is conservative for a box (see
/// [`Self::center_radius`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScatterBounds {
    /// A bounding sphere.
    Sphere {
        /// Sphere centre, in world space.
        center: [f32; 3],
        /// Sphere radius, non-negative.
        radius: f32,
    },
    /// An axis-aligned bounding box.
    Aabb {
        /// Inclusive lower corner, in world space.
        min: [f32; 3],
        /// Inclusive upper corner, in world space.
        max: [f32; 3],
    },
}

impl ScatterBounds {
    /// A sphere around `center` with `radius`.
    #[must_use]
    pub const fn sphere(center: [f32; 3], radius: f32) -> Self {
        Self::Sphere { center, radius }
    }

    /// The axis-aligned box spanned by two corners.
    #[must_use]
    pub const fn aabb(min: [f32; 3], max: [f32; 3]) -> Self {
        Self::Aabb { min, max }
    }

    /// The bounding sphere the ABI carries, in world space.
    ///
    /// For [`Self::Aabb`] the centre is the box midpoint and the radius is *half
    /// the sum of the three extents*. That sum is an upper bound on the box's
    /// half-diagonal, because `sqrt(a^2 + b^2 + c^2) <= a + b + c` for
    /// non-negative `a`, `b`, `c`, so the sphere contains the box without needing
    /// a square root. It is loose by at most `sqrt(3)` and never tight, which is
    /// the safe direction.
    ///
    /// # Errors
    ///
    /// Returns a description of the first offending field: a non-finite corner or
    /// radius, a negative radius, or an inverted box.
    pub fn center_radius(&self) -> Result<([f32; 3], f32), &'static str> {
        let (center, radius) = self.center_radius_f64()?;
        Ok((
            [center[0] as f32, center[1] as f32, center[2] as f32],
            radius as f32,
        ))
    }

    /// [`Self::center_radius`] in `f64`, which is what the packer uses.
    ///
    /// The box arithmetic is exact in `f64`: the difference of two `f32` values
    /// is representable, so the only rounding is the final sum's, a relative
    /// `2^-53`. That is four orders of magnitude below one fixed-point unit
    /// (`2^-16`) at the largest admissible radius, so the packed radius stays at
    /// or above the true half-diagonal.
    fn center_radius_f64(&self) -> Result<([f64; 3], f64), &'static str> {
        match *self {
            Self::Sphere { center, radius } => {
                for (axis, value) in center.iter().enumerate() {
                    if !value.is_finite() {
                        return Err(match axis {
                            0 => "centre.x is not finite",
                            1 => "centre.y is not finite",
                            _ => "centre.z is not finite",
                        });
                    }
                }
                if !radius.is_finite() {
                    return Err("radius is not finite");
                }
                if radius < 0.0 {
                    return Err("radius is negative");
                }
                Ok((
                    [
                        f64::from(center[0]),
                        f64::from(center[1]),
                        f64::from(center[2]),
                    ],
                    f64::from(radius),
                ))
            }
            Self::Aabb { min, max } => {
                let mut center = [0.0_f64; 3];
                let mut half_sum = 0.0_f64;
                for axis in 0..3 {
                    let low = f64::from(min[axis]);
                    let high = f64::from(max[axis]);
                    if !low.is_finite() || !high.is_finite() {
                        return Err(match axis {
                            0 => "box corner has a non-finite x",
                            1 => "box corner has a non-finite y",
                            _ => "box corner has a non-finite z",
                        });
                    }
                    if low > high {
                        return Err("box min exceeds max");
                    }
                    center[axis] = (low + high) * 0.5;
                    half_sum += (high - low) * 0.5;
                }
                Ok((center, half_sum))
            }
        }
    }
}

/// One visibility candidate, in physical units, as the caller supplies it.
///
/// `bounds` is in the same space as [`ScatterCullConfig::camera`]. The kernel
/// works in a camera-at-origin frame, so the packer subtracts the camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScatterCullInstance {
    /// The group (category, layer, material span) this instance belongs to.
    pub group: u32,
    /// Bounding volume, in world space.
    pub bounds: ScatterBounds,
    /// Level of detail, rejected when it exceeds the policy maximum.
    pub lod: u8,
    /// Projected screen error in pixels, rejected when it exceeds the policy.
    pub screen_error: f32,
    /// Largest acceptable surface distance; `f32::INFINITY` for no limit.
    pub max_distance: f32,
    /// The occlusion rectangle, or `None` to skip the occlusion rule.
    pub occluder_rect: Option<ScatterCullRect>,
}

impl ScatterCullInstance {
    /// An instance of `group` inside a sphere, with no distance limit, no
    /// screen-error limit and no occlusion test.
    #[must_use]
    pub fn new(group: u32, bounds: ScatterBounds) -> Self {
        Self {
            group,
            bounds,
            lod: 0,
            screen_error: 0.0,
            max_distance: f32::INFINITY,
            occluder_rect: None,
        }
    }

    /// The same instance with an occlusion rectangle attached.
    #[must_use]
    pub const fn with_occluder_rect(mut self, rect: ScatterCullRect) -> Self {
        self.occluder_rect = Some(rect);
        self
    }

    /// The same instance at `lod`.
    #[must_use]
    pub const fn with_lod(mut self, lod: u8) -> Self {
        self.lod = lod;
        self
    }

    /// The same instance with a screen-error budget of `screen_error` pixels.
    #[must_use]
    pub const fn with_screen_error(mut self, screen_error: f32) -> Self {
        self.screen_error = screen_error;
        self
    }

    /// The same instance with a distance limit of `max_distance`.
    #[must_use]
    pub const fn with_max_distance(mut self, max_distance: f32) -> Self {
        self.max_distance = max_distance;
        self
    }
}

/// The draw span every instance of one group shares.
///
/// A scatter category is one index buffer span drawn once per surviving
/// instance, so the span belongs to the group and not to the instance: that is
/// what lets a whole category collapse into a single indirect record.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ScatterCullGroup {
    /// Indices one instance draws.
    pub index_count: u32,
    /// First index one instance reads.
    pub first_index: u32,
    /// Value added to every index one instance reads.
    pub base_vertex: i32,
}

impl ScatterCullGroup {
    /// A group drawing `index_count` indices from `first_index`.
    #[must_use]
    pub const fn new(index_count: u32, first_index: u32, base_vertex: i32) -> Self {
        Self {
            index_count,
            first_index,
            base_vertex,
        }
    }
}

/// The selection policy and the frame the kernel culls against.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScatterCullConfig {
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

impl Default for ScatterCullConfig {
    fn default() -> Self {
        Self {
            camera: [0.0; 3],
            frustum: [FrustumPlane::new([0.0, 0.0, 1.0], 0.0); 6],
            max_lod: u8::MAX,
            max_screen_error: f32::INFINITY,
            occluder_cells: [0, 0],
            occlusion: false,
            max_center_magnitude: SCATTER_CULL_DEFAULT_CENTER_MAGNITUDE,
            max_plane_distance: SCATTER_CULL_DEFAULT_PLANE_DISTANCE,
            max_normal_magnitude: SCATTER_CULL_DEFAULT_NORMAL_MAGNITUDE,
        }
    }
}

impl ScatterCullConfig {
    /// A config for one scatter frame: a camera, a frustum and default policy.
    #[must_use]
    pub fn for_camera(camera: [f32; 3], frustum: [FrustumPlane; 6]) -> Self {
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
        3.0 * SCATTER_CULL_ROUNDING_UNIT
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
    /// Returns [`ScatterCullError::InvalidConfig`] naming the first offending
    /// field.
    pub fn validate(&self) -> Result<(), ScatterCullError> {
        for (value, field) in [
            (self.camera[0], "camera.x"),
            (self.camera[1], "camera.y"),
            (self.camera[2], "camera.z"),
            (self.max_screen_error, "max_screen_error"),
        ] {
            if value.is_nan() {
                return Err(ScatterCullError::InvalidConfig {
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
            if !(value > 0.0 && value <= SCATTER_CULL_MAX_MAGNITUDE) {
                return Err(ScatterCullError::InvalidConfig {
                    field,
                    detail: "must be finite, positive and at most SCATTER_CULL_MAX_MAGNITUDE",
                });
            }
        }
        for plane in self.frustum.iter() {
            for value in plane.normal.iter() {
                if !value.is_finite() {
                    return Err(ScatterCullError::InvalidConfig {
                        field: "frustum.normal",
                        detail: "is not finite",
                    });
                }
                if value.abs() > self.max_normal_magnitude {
                    return Err(ScatterCullError::InvalidConfig {
                        field: "frustum.normal",
                        detail: "exceeds max_normal_magnitude",
                    });
                }
            }
            if !plane.distance.is_finite() {
                return Err(ScatterCullError::InvalidConfig {
                    field: "frustum.distance",
                    detail: "is not finite",
                });
            }
        }
        let cells = u64::from(self.occluder_cells[0]) * u64::from(self.occluder_cells[1]);
        if cells > u64::from(u32::MAX) {
            return Err(ScatterCullError::InvalidConfig {
                field: "occluder_cells",
                detail: "the cell product leaves u32",
            });
        }
        if self.occlusion && (self.occluder_cells[0] == 0 || self.occluder_cells[1] == 0) {
            return Err(ScatterCullError::InvalidConfig {
                field: "occluder_cells",
                detail: "occlusion is enabled but the pyramid has no cells",
            });
        }
        Ok(())
    }

    /// Packs the policy, the instances and the group table into the device ABI.
    ///
    /// # Errors
    ///
    /// Returns [`ScatterCullError::InvalidConfig`] on a rejected config,
    /// [`ScatterCullError::NonFiniteField`],
    /// [`ScatterCullError::FieldOutOfRange`],
    /// [`ScatterCullError::NegativeQuantity`],
    /// [`ScatterCullError::InvalidBounds`] or
    /// [`ScatterCullError::ArithmeticOverflow`] on a rejected field, and
    /// [`ScatterCullError::InstanceGroupOutOfRange`] when an instance names a
    /// group that does not exist.
    pub fn pack(
        &self,
        instances: &[ScatterCullInstance],
        groups: &[ScatterCullGroup],
        occluders: &[u32],
    ) -> Result<ScatterCullPacked, ScatterCullError> {
        self.validate()?;
        let count =
            u32::try_from(instances.len()).map_err(|_| ScatterCullError::ArithmeticOverflow)?;
        let group_count =
            u32::try_from(groups.len()).map_err(|_| ScatterCullError::ArithmeticOverflow)?;
        let expected_cells = u64::from(self.occluder_cells[0]) * u64::from(self.occluder_cells[1]);
        if occluders.len() as u64 != expected_cells {
            return Err(ScatterCullError::InvalidConfig {
                field: "occluders",
                detail: "length does not match occluder_cells",
            });
        }
        let mut uniform = ScatterCullUniform::default();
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
            *row = ScatterCullWord::new([normal[0], normal[1], normal[2], distance]);
        }
        uniform.rows[6] = ScatterCullWord::new([
            count as i32,
            i32::from(self.max_lod),
            pack_threshold(self.max_screen_error, "max_screen_error", u32::MAX)?,
            i32::from(self.occlusion),
        ]);
        uniform.rows[7] = ScatterCullWord::new([
            self.occluder_cells[0] as i32,
            self.occluder_cells[1] as i32,
            group_count as i32,
            0,
        ]);
        uniform.rows[8] = ScatterCullWord::default();

        let slack = self.radius_slack_fixed();
        let mut packed_instances = Vec::with_capacity(instances.len());
        for (index, instance) in instances.iter().enumerate() {
            let index = index as u32;
            packed_instances.push(self.pack_instance(instance, index, slack)?);
        }
        let packed_groups = groups
            .iter()
            .map(|group| {
                ScatterCullGroupEntry::new(group.index_count, group.first_index, group.base_vertex)
            })
            .collect();
        let packed = ScatterCullPacked {
            uniform,
            candidates: packed_instances,
            groups: packed_groups,
            occluders: occluders.to_vec(),
        };
        // The group invariant the compaction pass depends on is established here
        // and re-checked by the stage, so a hand-built packed value cannot reach
        // the kernel through this module's own dispatch path.
        packed.validate_groups()?;
        Ok(packed)
    }

    fn pack_instance(
        &self,
        instance: &ScatterCullInstance,
        index: u32,
        slack: i64,
    ) -> Result<ScatterCullCandidateWords, ScatterCullError> {
        let (center, radius) = instance.bounds.center_radius_f64().map_err(|detail| {
            ScatterCullError::InvalidBounds {
                instance: index,
                detail,
            }
        })?;
        let mut packed_center = [0_i32; 3];
        for (axis, value) in center.iter().enumerate() {
            let relative = *value - f64::from(self.camera[axis]);
            packed_center[axis] =
                pack_bounded(relative, self.max_center_magnitude, "center", index)?;
        }
        let packed_radius = pack_ceil_f64(radius, "radius", index)?
            .saturating_add(i32::try_from(slack).unwrap_or(I32_MAX));
        let max_distance = pack_threshold(instance.max_distance, "max_distance", index)?;
        let screen_error = pack_floor(instance.screen_error, "screen_error", index)?;
        let rect = match (self.occlusion, instance.occluder_rect) {
            (true, Some(rect)) => rect,
            _ => ScatterCullRect::ABSENT,
        };
        let has_rect = u8::from(self.occlusion && instance.occluder_rect.is_some());
        if has_rect == 1 {
            if rect.min[0] > rect.max[0] || rect.min[1] > rect.max[1] {
                return Err(ScatterCullError::InvalidBounds {
                    instance: index,
                    detail: "occlusion rectangle is inverted",
                });
            }
            if rect.max[0] >= self.occluder_cells[0] || rect.max[1] >= self.occluder_cells[1] {
                return Err(ScatterCullError::FieldOutOfRange {
                    instance: index,
                    field: "occluder_rect",
                });
            }
        }
        Ok(ScatterCullCandidateWords {
            rows: [
                ScatterCullWord::new([
                    instance.group as i32,
                    i32::from(instance.lod),
                    i32::from(has_rect) * SCATTER_CULL_FLAG_OCCLUDER_RECT,
                    0,
                ]),
                ScatterCullWord::new([
                    packed_center[0],
                    packed_center[1],
                    packed_center[2],
                    packed_radius,
                ]),
                ScatterCullWord::new([
                    max_distance,
                    screen_error,
                    rect.min[0] as i32,
                    rect.min[1] as i32,
                ]),
                ScatterCullWord::new([
                    rect.max[0] as i32,
                    rect.max[1] as i32,
                    rect.near_depth as i32,
                    0,
                ]),
            ],
        })
    }
}

fn finish(scaled: f64, index: u32, field: &'static str) -> Result<i32, ScatterCullError> {
    if scaled.abs() >= MAX_MAGNITUDE_F {
        return Err(ScatterCullError::FieldOutOfRange {
            instance: index,
            field,
        });
    }
    Ok(scaled as i32)
}

fn pack_round(value: f32, field: &'static str, index: u32) -> Result<i32, ScatterCullError> {
    if !value.is_finite() {
        return Err(ScatterCullError::NonFiniteField {
            instance: index,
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
) -> Result<i32, ScatterCullError> {
    if !value.is_finite() {
        return Err(ScatterCullError::NonFiniteField {
            instance: index,
            field,
        });
    }
    if value.abs() > f64::from(bound) {
        return Err(ScatterCullError::FieldOutOfRange {
            instance: index,
            field,
        });
    }
    finish((value * FIXED_SCALE).round(), index, field)
}

fn pack_ceil(value: f32, field: &'static str, index: u32) -> Result<i32, ScatterCullError> {
    if !value.is_finite() {
        return Err(ScatterCullError::NonFiniteField {
            instance: index,
            field,
        });
    }
    finish((f64::from(value) * FIXED_SCALE).ceil(), index, field)
}

/// [`pack_ceil`] on an `f64`, for the radius the box reduction computes.
fn pack_ceil_f64(value: f64, field: &'static str, index: u32) -> Result<i32, ScatterCullError> {
    if !value.is_finite() {
        return Err(ScatterCullError::NonFiniteField {
            instance: index,
            field,
        });
    }
    finish((value * FIXED_SCALE).ceil(), index, field)
}

fn pack_floor(value: f32, field: &'static str, index: u32) -> Result<i32, ScatterCullError> {
    if !value.is_finite() {
        return Err(ScatterCullError::NonFiniteField {
            instance: index,
            field,
        });
    }
    let scaled = (f64::from(value) * FIXED_SCALE).floor();
    // Saturating is sound for a lower bound: the true value is at least what the
    // ceiling of the fixed-point range can express, so a screen error too large
    // to encode still compares as "very large" and culls exactly the instances
    // the host culls. Rejecting instead would fail a frame over a number whose
    // only meaning is "far past the limit".
    if scaled >= MAX_MAGNITUDE_F {
        return Ok(I32_MAX);
    }
    finish(scaled, index, field)
}

/// A threshold: `f32::INFINITY` means "no limit" and saturates, everything else
/// rounds up so the kernel's comparison stays conservative.
fn pack_threshold(value: f32, field: &'static str, index: u32) -> Result<i32, ScatterCullError> {
    if value.is_nan() || value < 0.0 {
        return Err(ScatterCullError::NegativeQuantity {
            instance: index,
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

fn fully_occluded(packed: &ScatterCullPacked, index: u32) -> bool {
    let cells_x = packed.uniform.word(7, 0).unwrap_or(0) as u32;
    let cells_y = packed.uniform.word(7, 1).unwrap_or(0) as u32;
    if cells_x == 0 || cells_y == 0 {
        return false;
    }
    if candidate_word(packed, index, 2) & SCATTER_CULL_FLAG_OCCLUDER_RECT == 0 {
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
    if worst == SCATTER_CULL_DEPTH_FAR {
        return false;
    }
    worst < near_depth
}

/// The four rejection rules, evaluated exactly as the kernel evaluates them.
///
/// Returns `true` when the instance is rejected.
#[must_use]
pub fn scatter_cull_rejects(packed: &ScatterCullPacked, index: u32) -> bool {
    let center = [
        candidate_word(packed, index, 4),
        candidate_word(packed, index, 5),
        candidate_word(packed, index, 6),
    ];
    let radius = candidate_word(packed, index, 7);
    let max_distance = candidate_word(packed, index, 8);
    let screen_error = candidate_word(packed, index, 9);

    for plane in 0..SCATTER_CULL_PLANE_COUNT {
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

    if candidate_word(packed, index, 1) > packed.uniform.word(6, 1).unwrap_or(0) {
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

/// One instance's verdict word: `1` when the instance survives, `0` when not.
#[must_use]
pub fn scatter_cull_verdicts(packed: &ScatterCullPacked) -> Vec<u32> {
    let count = packed.instance_count();
    (0..count)
        .map(|index| u32::from(!scatter_cull_rejects(packed, index)))
        .collect()
}

/// The compacted result: the indirect records, the instance runs and the total.
///
/// Record `g` belongs to group `g`. `instances[record.first_instance as usize + k]`
/// is the source slot of instance `k` of that draw, and the run order is group
/// major then ascending slot, which is the order the kernel produces.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScatterCullPlan {
    /// The verdict plane, one word per instance, in the device's own encoding.
    pub verdicts: Vec<u32>,
    /// The compacted instance runs, `visible` entries long.
    pub instances: Vec<u32>,
    /// One indirect record per group, positionally.
    pub records: Vec<ScatterCullIndirectRecord>,
    /// Total surviving instances, the value the device publishes.
    pub visible: u32,
}

impl ScatterCullPlan {
    /// Number of instances the plan was computed over.
    #[must_use]
    pub fn instance_count(&self) -> u32 {
        u32::try_from(self.verdicts.len()).unwrap_or(u32::MAX)
    }

    /// Number of groups, which is also the number of indirect records.
    #[must_use]
    pub fn group_count(&self) -> u32 {
        u32::try_from(self.records.len()).unwrap_or(u32::MAX)
    }

    /// Bytes of indirect arguments the records occupy.
    #[must_use]
    pub fn indirect_bytes(&self) -> u64 {
        self.group_count() as u64 * SCATTER_CULL_INDIRECT_BYTES
    }

    /// Whether the frame draws nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.visible == 0
    }

    /// The source slot of instance `k` of record `record_index`, or `None`.
    #[must_use]
    pub fn instance_at(&self, record_index: usize, k: u32) -> Option<u32> {
        let record = self.records.get(record_index)?;
        if k >= record.instance_count {
            return None;
        }
        self.instances
            .get(record.first_instance.checked_add(k)? as usize)
            .copied()
    }

    /// The whole device state this plan corresponds to, in the readback layout.
    ///
    /// The bytes are the verdict plane, the instance-run plane (padded with zeros
    /// to one word per instance), the indirect records and the drawn-instance
    /// counter — exactly what
    /// [`ScatterCullReadback::bytes`](crate::scatter_cull::ScatterCullReadback::bytes)
    /// carries and exactly what the kernel leaves in the buffers. Comparing the
    /// two is the parity assertion.
    #[must_use]
    pub fn state_bytes(&self) -> Vec<u8> {
        let mut words: Vec<u32> =
            Vec::with_capacity(self.verdicts.len() * 2 + self.records.len() * 5 + 1);
        words.extend_from_slice(&self.verdicts);
        words.extend_from_slice(&self.instances);
        words.resize(self.verdicts.len() * 2, 0);
        for record in &self.records {
            words.extend_from_slice(&record.words());
        }
        words.push(self.visible);
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for word in words {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes
    }
}

/// Bytes of the device state one plan of these dimensions occupies.
#[must_use]
pub fn scatter_cull_state_bytes(instances: u32, groups: u32) -> u64 {
    u64::from(instances) * 8
        + u64::from(groups) * SCATTER_CULL_INDIRECT_BYTES
        + SCATTER_CULL_COUNT_BYTES
}

/// The host-side integer twin of the kernel.
///
/// Packs the caller's instances exactly as the device ABI does, then runs both
/// passes with the same integer operations, so the bytes it produces are
/// directly comparable to a device readback. It is also the plan
/// [`ScatterCullOutcome::CpuFallback`] carries.
#[must_use]
pub fn scatter_cull_plan_from_packed(packed: &ScatterCullPacked) -> ScatterCullPlan {
    let count = packed.instance_count();
    let group_count = packed.group_count();
    let verdicts = scatter_cull_verdicts(packed);
    let mut counts = vec![0_u32; group_count as usize];
    for (index, verdict) in verdicts.iter().enumerate() {
        if *verdict == 0 {
            continue;
        }
        let group = candidate_word(packed, index as u32, 0) as u32;
        if let Some(slot) = counts.get_mut(group as usize) {
            *slot = slot.saturating_add(1);
        }
    }
    let mut offsets = Vec::with_capacity(group_count as usize);
    let mut visible = 0_u32;
    for count in &counts {
        offsets.push(visible);
        visible = visible.saturating_add(*count);
    }
    let mut cursors = offsets.clone();
    let mut instances = vec![0_u32; count as usize];
    for (index, verdict) in verdicts.iter().enumerate() {
        if *verdict == 0 {
            continue;
        }
        let group = candidate_word(packed, index as u32, 0) as u32;
        let Ok(slot) = usize::try_from(group) else {
            continue;
        };
        let Some(cursor) = cursors.get_mut(slot) else {
            continue;
        };
        if let Some(word) = instances.get_mut(*cursor as usize) {
            *word = index as u32;
        }
        *cursor = cursor.saturating_add(1);
    }
    instances.truncate(visible as usize);
    let records = (0..group_count as usize)
        .map(|group| {
            let entry = packed.groups.get(group).copied().unwrap_or_default();
            ScatterCullIndirectRecord {
                index_count: entry.index_count(),
                instance_count: counts.get(group).copied().unwrap_or(0),
                first_index: entry.first_index(),
                base_vertex: entry.base_vertex(),
                first_instance: offsets.get(group).copied().unwrap_or(0),
            }
        })
        .collect();
    ScatterCullPlan {
        verdicts,
        instances,
        records,
        visible,
    }
}

// ---------------------------------------------------------------------------
// Budget
// ---------------------------------------------------------------------------

/// The four limits checked before any device resource is created.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScatterCullBudget {
    /// Largest accepted instance count.
    pub max_instances: u32,
    /// Largest accepted indirect record count, which bounds the group capacity.
    pub max_indirect_records: u32,
    /// Largest accepted group count in one batch.
    pub max_groups: u32,
    /// Largest accepted total owned buffer bytes.
    pub max_buffer_bytes: u64,
}

impl Default for ScatterCullBudget {
    fn default() -> Self {
        Self::for_instances(4_096, 8)
    }
}

impl ScatterCullBudget {
    /// A budget sized for one batch of `instances` instances across `groups`
    /// groups, with occlusion disabled.
    #[must_use]
    pub fn for_instances(instances: u32, groups: u32) -> Self {
        Self::for_instances_and_occluders(instances, groups, 0)
    }

    /// A budget sized for one batch of `instances` instances across `groups`
    /// groups and an `occluder_cells`-cell depth pyramid.
    ///
    /// The occluder pyramid is an owned buffer, so a budget built without it
    /// under-counts and a dispatch that then enables occlusion is refused. This
    /// constructor is the one to use whenever the config sets `occlusion`.
    #[must_use]
    pub fn for_instances_and_occluders(instances: u32, groups: u32, occluder_cells: u64) -> Self {
        // Reuse the exact byte model rather than re-deriving it: a hand-rolled
        // sum here would drift from `bytes_for` and reject the very batch it was
        // built for.
        let bytes = Self::bytes_for(instances, groups, occluder_cells)
            .map_or(u64::MAX, |admission| admission.total_bytes);
        Self {
            max_instances: instances,
            max_indirect_records: groups,
            max_groups: groups,
            max_buffer_bytes: bytes,
        }
    }

    /// The byte totals of one dispatch, or `None` when a product leaves `u64`.
    ///
    /// Every allocation is at least one word, so a zero-instance dispatch still
    /// creates bindable buffers.
    #[must_use]
    pub fn bytes_for(
        instances: u32,
        groups: u32,
        occluder_cells: u64,
    ) -> Option<ScatterCullAdmission> {
        let candidate_bytes = u64::from(instances).checked_mul(SCATTER_CULL_CANDIDATE_BYTES)?;
        let group_bytes = u64::from(groups).checked_mul(SCATTER_CULL_GROUP_BYTES)?;
        // Two planes: verdicts and compacted instance runs.
        let slot_bytes = u64::from(instances).checked_mul(8)?;
        let record_bytes = u64::from(groups).checked_mul(SCATTER_CULL_INDIRECT_BYTES)?;
        let group_state_bytes = u64::from(groups).checked_mul(SCATTER_CULL_GROUP_STATE_BYTES)?;
        let occluder_bytes = occluder_cells.checked_mul(4)?;
        let staging_bytes = slot_bytes
            .checked_add(record_bytes)?
            .checked_add(SCATTER_CULL_COUNT_BYTES)?;
        let total_bytes = candidate_bytes
            .checked_add(group_bytes)?
            .checked_add(slot_bytes)?
            .checked_add(record_bytes)?
            .checked_add(group_state_bytes)?
            .checked_add(occluder_bytes)?
            .checked_add(SCATTER_CULL_UNIFORM_BYTES)?
            .checked_add(SCATTER_CULL_COUNT_BYTES)?
            .checked_add(staging_bytes)?;
        let threads = u64::from(instances).div_ceil(u64::from(SCATTER_CULL_WORKGROUP))
            * u64::from(SCATTER_CULL_WORKGROUP);
        Some(ScatterCullAdmission {
            instances,
            groups,
            candidate_bytes: candidate_bytes.max(4),
            group_bytes: group_bytes.max(4),
            slot_bytes: slot_bytes.max(4),
            record_bytes: record_bytes.max(4),
            group_state_bytes: group_state_bytes.max(4),
            occluder_bytes: occluder_bytes.max(4),
            staging_bytes: staging_bytes.max(4),
            total_bytes: total_bytes.max(4),
            dispatch_threads: threads,
        })
    }

    /// Checks all four limits for one dispatch, in the documented order.
    ///
    /// The order is instances, indirect records, groups, bytes, so a caller can
    /// rely on which limit reports first. The record and group limits both bound
    /// the group count: the first is the record buffer's capacity, the second the
    /// number of categories one batch may declare. No check touches a device, and
    /// a rejection leaves no buffer behind because the caller has not created one
    /// yet.
    ///
    /// # Errors
    ///
    /// Returns the corresponding budget variant or
    /// [`ScatterCullError::ArithmeticOverflow`] when a total leaves `u64`.
    pub fn admit(
        &self,
        instances: u32,
        groups: u32,
        occluder_cells: u64,
    ) -> Result<ScatterCullAdmission, ScatterCullError> {
        if instances > self.max_instances {
            return Err(ScatterCullError::InstanceCountExceedsBudget {
                required: instances,
                limit: self.max_instances,
            });
        }
        if groups > self.max_indirect_records {
            return Err(ScatterCullError::IndirectRecordsExceedBudget {
                required: groups,
                limit: self.max_indirect_records,
            });
        }
        if groups > self.max_groups {
            return Err(ScatterCullError::GroupCountExceedsBudget {
                required: groups,
                limit: self.max_groups,
            });
        }
        let admission = Self::bytes_for(instances, groups, occluder_cells)
            .ok_or(ScatterCullError::ArithmeticOverflow)?;
        if admission.total_bytes > self.max_buffer_bytes {
            return Err(ScatterCullError::BufferBudgetExceeded {
                required: admission.total_bytes,
                limit: self.max_buffer_bytes,
            });
        }
        Ok(admission)
    }

    /// Whether the record limit can hold every declared group, which the
    /// compaction pass needs to write one record per group.
    #[must_use]
    pub const fn holds_every_group(&self) -> bool {
        self.max_indirect_records >= self.max_groups
    }
}

/// The byte and thread totals of one admitted dispatch.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ScatterCullAdmission {
    /// Instances dispatched.
    pub instances: u32,
    /// Groups dispatched.
    pub groups: u32,
    /// Bytes of the packed instance buffer.
    pub candidate_bytes: u64,
    /// Bytes of the group-table buffer.
    pub group_bytes: u64,
    /// Bytes of the slot buffer, both planes together.
    pub slot_bytes: u64,
    /// Bytes of the indirect record buffer.
    pub record_bytes: u64,
    /// Bytes of the per-group scratch buffer.
    pub group_state_bytes: u64,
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

/// Why a scatter cull dispatch or its packing was rejected.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ScatterCullError {
    /// The batch holds more instances than the budget allows.
    InstanceCountExceedsBudget {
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
    /// The batch declares more groups than the budget allows.
    GroupCountExceedsBudget {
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
    /// A byte or word total left its integer type.
    ArithmeticOverflow,
    /// A configuration field was rejected.
    InvalidConfig {
        /// The field name.
        field: &'static str,
        /// What was wrong.
        detail: &'static str,
    },
    /// An instance field was not finite.
    NonFiniteField {
        /// The instance index, or `u32::MAX` for a config field.
        instance: u32,
        /// The field name.
        field: &'static str,
    },
    /// An instance field was outside the fixed-point or declared range.
    FieldOutOfRange {
        /// The instance index, or `u32::MAX` for a config field.
        instance: u32,
        /// The field name.
        field: &'static str,
    },
    /// A quantity that must not be negative was negative.
    NegativeQuantity {
        /// The instance index, or `u32::MAX` for a config field.
        instance: u32,
        /// The field name.
        field: &'static str,
    },
    /// A bounding volume was degenerate or inconsistent.
    InvalidBounds {
        /// The instance index.
        instance: u32,
        /// What was wrong.
        detail: &'static str,
    },
    /// An instance names a group the batch does not declare.
    InstanceGroupOutOfRange {
        /// The instance index.
        instance: u32,
        /// The group it names.
        group: u32,
        /// The declared group count.
        groups: u32,
    },
    /// The device stage holds fewer instances or groups than the dispatch needs.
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
}

impl fmt::Display for ScatterCullError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InstanceCountExceedsBudget { required, limit } => {
                write!(
                    formatter,
                    "instance count {required} exceeds budget {limit}"
                )
            }
            Self::IndirectRecordsExceedBudget { required, limit } => {
                write!(
                    formatter,
                    "indirect record count {required} exceeds budget {limit}"
                )
            }
            Self::GroupCountExceedsBudget { required, limit } => {
                write!(formatter, "group count {required} exceeds budget {limit}")
            }
            Self::BufferBudgetExceeded { required, limit } => {
                write!(formatter, "buffer bytes {required} exceed budget {limit}")
            }
            Self::ArithmeticOverflow => write!(formatter, "a size total left its integer type"),
            Self::InvalidConfig { field, detail } => {
                write!(formatter, "invalid config field `{field}`: {detail}")
            }
            Self::NonFiniteField { instance, field } => {
                write!(
                    formatter,
                    "instance {instance} field `{field}` is not finite"
                )
            }
            Self::FieldOutOfRange { instance, field } => {
                write!(
                    formatter,
                    "instance {instance} field `{field}` is out of range"
                )
            }
            Self::NegativeQuantity { instance, field } => {
                write!(formatter, "instance {instance} field `{field}` is negative")
            }
            Self::InvalidBounds { instance, detail } => {
                write!(
                    formatter,
                    "instance {instance} bounds are invalid: {detail}"
                )
            }
            Self::InstanceGroupOutOfRange {
                instance,
                group,
                groups,
            } => write!(
                formatter,
                "instance {instance} names group {group} but only {groups} groups are declared"
            ),
            Self::CapacityExceeded { required, capacity } => write!(
                formatter,
                "dispatch needs {required}, stage holds {capacity}"
            ),
            Self::DeviceFault { stage, detail } => {
                write!(formatter, "device fault in `{stage}`: {detail}")
            }
        }
    }
}

impl std::error::Error for ScatterCullError {}

#[cfg(test)]
#[path = "../text/unit/scatter_cull.rs"]
mod scatter_cull_tests;
