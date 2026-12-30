//! One frame-level indirect draw plan for terrain tiles *and* scatter instances.
//!
//! [`crate::terrain_cull`] and [`crate::scatter_cull`] each own one class of
//! indirect record and one uniform block. A frame that draws both would therefore
//! upload the frustum planes twice, the occluder pyramid twice and the frame
//! policy twice, and would carry two bind groups and two record buffers that the
//! renderer has to keep straight. This module fuses the two into one plan:
//!
//! * **One call produces both record sets.** [`frame_draw_plan`] packs and plans
//!   the terrain tiles and the scatter instances together, and
//!   [`GpuFrameDrawPlan::dispatch_packed`] issues all five kernel invocations in
//!   one submit.
//! * **One shared input block.** [`FrameView`] is the single source of the camera,
//!   the six frustum planes, the occluder pyramid dimensions, the LOD policy and
//!   the frame serial. Both classes are configured from it, and the merged uniform
//!   block carries the plane rows once. The pyramid is uploaded once, from one
//!   slice, into one buffer.
//! * **One record buffer, two segments.** Both record kinds are the identical
//!   20-byte `draw_indexed_indirect` argument, so one buffer serves both draws and
//!   [`FrameDrawLayout`] decides where each segment starts. The offsets travel in
//!   the uniform block, so the kernel is not coupled to the frame dimensions.
//! * **Independent classes.** Either pair of kernel entry points can be dispatched
//!   alone; the counts header reports zero for the class that did not run, and the
//!   clear invocation plus each pair's own tail zeroing guarantee that a class
//!   that is not dispatched contributes nothing rather than the previous frame's
//!   bytes.
//!
//! # Layout of the record buffer
//!
//! ```text
//! word 0                                  tile_capacity * 5
//! |-- tile segment: one record per tile --|-- scatter segment: one record per group --|
//! ```
//!
//! # Layout of the slot buffer
//!
//! ```text
//! word 0                      instance_capacity                2 * instance_capacity
//! |-- verdict plane: one per instance --|-- instance plane: compacted runs --|
//! ```
//!
//! # Layout of the counter header
//!
//! Eight words, published by the kernel and mirrored by [`FrameDrawPlan`]:
//! `[0]` tile draw count, `[1]` positional scatter record count, `[2]` surviving
//! instance count, `[3]` frame serial low half, `[4]` frame serial high half,
//! `[5..8]` reserved and kept zero.
//!
//! # Fail-closed budget
//!
//! [`FrameDrawPlanBudget`] carries exactly four limits — tile count, instance
//! count, total record count and total owned bytes — and [`FrameDrawPlanBudget::admit`]
//! checks them in that order before a single device buffer exists.
//!
//! # Determinism
//!
//! No float reaches a decision and no atomic exists in the kernel, so the plan is a
//! pure function of its input. Both compacting passes are ordered by a single
//! invocation, so two dispatches of one batch are byte-identical, and the record
//! *set* — the multiset of `(index_count, instance_count, first_index,
//! base_vertex)` tuples, which is exactly what gets drawn — does not depend on the
//! order the caller listed its tiles or instances in.

mod dispatch;
mod stage;

pub use dispatch::{
    frame_draw_plan_routed, FrameDrawFallbackReason, FrameDrawPlanCounters, FrameDrawPlanOutcome,
};
pub use stage::{FrameDrawPlanReadback, GpuFrameDrawPlan};

use crate::scatter_cull::{
    scatter_cull_plan_from_packed, scatter_cull_rejects, ScatterCullCandidateWords,
    ScatterCullConfig, ScatterCullError, ScatterCullGroup, ScatterCullGroupEntry,
    ScatterCullIndirectRecord, ScatterCullInstance, ScatterCullPacked, SCATTER_CULL_GROUP_BYTES,
    SCATTER_CULL_GROUP_STATE_BYTES, SCATTER_CULL_INDIRECT_BYTES,
};
use crate::terrain_cull::{
    terrain_cull_plan_from_packed, terrain_cull_rejects, TerrainCullCandidate,
    TerrainCullCandidateWords, TerrainCullConfig, TerrainCullError, TerrainCullIndirectRecord,
    TerrainCullPacked, TERRAIN_CULL_CANDIDATE_BYTES, TERRAIN_CULL_INDIRECT_BYTES,
};
use crate::FrustumPlane;

/// Version of the merged plan ABI: uniform rows, segment order, counter header.
pub const FRAME_DRAW_PLAN_ABI_VERSION: u32 = 1;

/// Rows of `vec4<i32>` in the shared uniform block.
pub const FRAME_DRAW_PLAN_UNIFORM_ROWS: u32 = 10;

/// Bytes of the shared uniform block.
pub const FRAME_DRAW_PLAN_UNIFORM_BYTES: u64 = 160;

/// Words in one indirect record.
pub const FRAME_DRAW_PLAN_RECORD_WORDS: u32 = 5;

/// Bytes of one indirect record, the render driver's indexed-indirect layout.
pub const FRAME_DRAW_PLAN_INDIRECT_BYTES: u64 = 20;

/// Words in the published counter header.
pub const FRAME_DRAW_PLAN_COUNT_WORDS: u32 = 8;

/// Bytes of the published counter header.
pub const FRAME_DRAW_PLAN_COUNT_BYTES: u64 = 32;

/// Words in one packed candidate row set, both classes.
pub const FRAME_DRAW_PLAN_CANDIDATE_WORDS: u32 = 16;

/// Bytes of one packed candidate row set, both classes.
pub const FRAME_DRAW_PLAN_CANDIDATE_BYTES: u64 = 64;

/// Words in one group-table entry.
pub const FRAME_DRAW_PLAN_GROUP_WORDS: u32 = 4;

/// Bytes of one group-table entry.
pub const FRAME_DRAW_PLAN_GROUP_BYTES: u64 = 16;

/// Slot planes: verdicts, then compacted instance runs.
pub const FRAME_DRAW_PLAN_SLOT_PLANES: u32 = 2;

/// Threads per candidate workgroup.
pub const FRAME_DRAW_PLAN_WORKGROUP: u32 = 64;

/// Threads per compacting workgroup, which orders the whole compaction.
pub const FRAME_DRAW_PLAN_COMPACT_WORKGROUP: u32 = 1;

/// Bindings in the merged bind group.
pub const FRAME_DRAW_PLAN_BINDING_COUNT: u32 = 9;

/// Entry point that zeroes every owned byte and echoes the frame serial.
pub const FRAME_DRAW_PLAN_CLEAR_ENTRY: &str = "frame_draw_plan_clear_main";

/// Entry point that evaluates the tile candidates.
pub const FRAME_DRAW_PLAN_TILE_ENTRY: &str = "frame_draw_plan_tiles_main";

/// Entry point that compacts the tile segment.
pub const FRAME_DRAW_PLAN_TILE_COMPACT_ENTRY: &str = "frame_draw_plan_tiles_compact_main";

/// Entry point that evaluates the scatter instances.
pub const FRAME_DRAW_PLAN_SCATTER_ENTRY: &str = "frame_draw_plan_scatter_main";

/// Entry point that compacts the scatter instances into group-major runs.
pub const FRAME_DRAW_PLAN_SCATTER_COMPACT_ENTRY: &str = "frame_draw_plan_scatter_compact_main";

/// The merged kernel source.
pub const FRAME_DRAW_PLAN_WGSL: &str = include_str!("shaders/frame_draw_plan.wgsl");

/// Rows of frustum planes at the head of the uniform block.
const PLANE_ROWS: usize = 6;

/// Row of the class-specific counts.
const COUNT_ROW: usize = 6;

/// Row of the pyramid dimensions and the class-specific counts.
const BOUNDS_ROW: usize = 7;

/// Row of the segment offsets and the record capacities.
const SEGMENT_ROW: usize = 8;

/// Row of the frame serial and the slot/record dimensions.
const FRAME_ROW: usize = 9;

// ---------------------------------------------------------------------------
// Shared view
// ---------------------------------------------------------------------------

/// The one view of the one camera both classes cull against.
///
/// Everything a frame owns once — the camera, the frustum, the occluder pyramid
/// dimensions, the LOD policy and the frame serial — lives here so the two
/// classes cannot disagree about any of it. [`FrameView::terrain_config`] and
/// [`FrameView::scatter_config`] are the only supported way to build the two
/// per-class configs, and both copy this view verbatim.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameView {
    /// Monotonic frame serial, shared by both classes and echoed to the device.
    pub frame_index: u64,
    /// The camera position the frustum planes were built for.
    pub camera: [f32; 3],
    /// The six inward-facing frustum planes, in world space.
    pub frustum: [FrustumPlane; 6],
    /// Occluder pyramid dimensions; a zero axis disables the occlusion rule.
    pub occluder_cells: [u32; 2],
    /// Largest accepted level of detail for either class.
    pub max_lod: u8,
    /// Largest accepted screen error, in pixels, for either class.
    pub max_screen_error: f32,
    /// Whether the occlusion rule runs at all.
    pub occlusion: bool,
}

impl FrameView {
    /// A view with the default LOD policy: every level accepted, every screen
    /// error accepted, occlusion off.
    #[must_use]
    pub fn new(
        frame_index: u64,
        camera: [f32; 3],
        frustum: [FrustumPlane; 6],
        occluder_cells: [u32; 2],
    ) -> Self {
        Self {
            frame_index,
            camera,
            frustum,
            occluder_cells,
            max_lod: u8::MAX,
            max_screen_error: f32::INFINITY,
            occlusion: false,
        }
    }

    /// The same view with the LOD policy and the occlusion switch applied.
    #[must_use]
    pub fn with_policy(mut self, max_lod: u8, max_screen_error: f32, occlusion: bool) -> Self {
        self.max_lod = max_lod;
        self.max_screen_error = max_screen_error;
        self.occlusion = occlusion;
        self
    }

    /// The terrain config for this view.
    ///
    /// The camera, the frustum, the pyramid dimensions, the LOD policy and the
    /// occlusion switch are copied verbatim, which is what makes the two packed
    /// uniform prefixes identical by construction.
    #[must_use]
    pub fn terrain_config(&self) -> TerrainCullConfig {
        let mut config = TerrainCullConfig::for_planet(self.camera, self.frustum);
        config.max_lod = self.max_lod;
        config.max_screen_error = self.max_screen_error;
        config.occluder_cells = self.occluder_cells;
        config.occlusion = self.occlusion;
        config
    }

    /// The scatter config for this view, copied from the same fields.
    #[must_use]
    pub fn scatter_config(&self) -> ScatterCullConfig {
        let mut config = ScatterCullConfig::for_camera(self.camera, self.frustum);
        config.max_lod = self.max_lod;
        config.max_screen_error = self.max_screen_error;
        config.occluder_cells = self.occluder_cells;
        config.occlusion = self.occlusion;
        config
    }

    /// Number of occluder cells the pyramid must hold.
    #[must_use]
    pub fn occluder_cells(&self) -> u64 {
        u64::from(self.occluder_cells[0]) * u64::from(self.occluder_cells[1])
    }
}

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

/// Where each class's records start and how much room each owns.
///
/// Both classes share one record buffer, so the layout is the single source of
/// every segment offset: the shader reads it from the uniform block and the host
/// twin uses the same numbers, which is what keeps the two byte-comparable.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FrameDrawLayout {
    /// Record slots reserved for terrain tiles.
    pub tile_capacity: u32,
    /// Record slots reserved for scatter groups.
    pub group_capacity: u32,
    /// Slots reserved in each slot plane.
    pub instance_capacity: u32,
}

impl FrameDrawLayout {
    /// A layout for these capacities.
    #[must_use]
    pub const fn new(tile_capacity: u32, group_capacity: u32, instance_capacity: u32) -> Self {
        Self {
            tile_capacity,
            group_capacity,
            instance_capacity,
        }
    }

    /// The tight layout for a frame of these counts: exactly as much room as the
    /// frame needs, and no spare slot for a tail to be visible in.
    #[must_use]
    pub const fn for_frame(tile_count: u32, group_count: u32, instance_count: u32) -> Self {
        Self::new(tile_count, group_count, instance_count)
    }

    /// Word the tile segment starts at, which is always zero.
    #[must_use]
    pub const fn tile_record_offset_words(&self) -> u32 {
        0
    }

    /// Word the scatter segment starts at.
    #[must_use]
    pub const fn scatter_record_offset_words(&self) -> u32 {
        self.tile_capacity
            .saturating_mul(FRAME_DRAW_PLAN_RECORD_WORDS)
    }

    /// Words in the whole record buffer.
    #[must_use]
    pub const fn total_record_words(&self) -> u32 {
        self.tile_capacity
            .saturating_add(self.group_capacity)
            .saturating_mul(FRAME_DRAW_PLAN_RECORD_WORDS)
    }

    /// Record slots both segments hold together.
    #[must_use]
    pub const fn total_capacity(&self) -> u32 {
        self.tile_capacity.saturating_add(self.group_capacity)
    }

    /// Bytes in the whole record buffer.
    ///
    /// One slot is one [`FRAME_DRAW_PLAN_INDIRECT_BYTES`] record, so the buffer
    /// is the slot count times the indirect stride — the same number whether you
    /// count words and multiply by four or count records and multiply by twenty.
    #[must_use]
    pub const fn total_record_bytes(&self) -> u64 {
        self.total_capacity() as u64 * FRAME_DRAW_PLAN_INDIRECT_BYTES
    }

    /// Words in the slot buffer, both planes together.
    #[must_use]
    pub const fn slot_words(&self) -> u32 {
        self.instance_capacity
            .saturating_mul(FRAME_DRAW_PLAN_SLOT_PLANES)
    }

    /// Bytes in the slot buffer.
    #[must_use]
    pub const fn slot_bytes(&self) -> u64 {
        self.slot_words() as u64 * 4
    }

    /// Bytes in the group-state scratch buffer.
    #[must_use]
    pub const fn group_state_bytes(&self) -> u64 {
        self.group_capacity as u64 * FRAME_DRAW_PLAN_GROUP_BYTES
    }

    /// Whether the layout has room for this frame.
    #[must_use]
    pub const fn holds(&self, tile_count: u32, group_count: u32, instance_count: u32) -> bool {
        tile_count <= self.tile_capacity
            && group_count <= self.group_capacity
            && instance_count <= self.instance_capacity
    }

    /// Bytes the device stages back for this layout: the records, the counter
    /// header, both slot planes and the group scratch, in that order.
    #[must_use]
    pub const fn staged_bytes(&self) -> u64 {
        self.total_record_bytes()
            + FRAME_DRAW_PLAN_COUNT_BYTES
            + self.slot_bytes()
            + self.group_state_bytes()
    }
}

// ---------------------------------------------------------------------------
// Device words
// ---------------------------------------------------------------------------

/// One `vec4<i32>` row of the merged plan ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FrameDrawWord {
    /// The four columns.
    pub words: [i32; 4],
}

impl FrameDrawWord {
    /// A row built from its four columns.
    #[must_use]
    pub const fn new(words: [i32; 4]) -> Self {
        Self { words }
    }

    /// The four columns.
    #[must_use]
    pub const fn words(self) -> [i32; 4] {
        self.words
    }

    /// The `i32` at `column`, or `None` when the column does not exist.
    #[must_use]
    pub fn word(&self, column: usize) -> Option<i32> {
        self.words.get(column).copied()
    }
}

/// The shared uniform block: ten rows of `vec4<i32>`.
///
/// Rows 0..5 and row 6 are exactly the rows the standalone terrain kernel uses,
/// so the shared prefix is byte-compatible with it; rows 7..9 carry the words the
/// two classes disagree about — the class counts, the segment offsets and the
/// frame serial.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FrameDrawUniform {
    /// The ten rows, in device order.
    pub rows: [FrameDrawWord; FRAME_DRAW_PLAN_UNIFORM_ROWS as usize],
}

impl FrameDrawUniform {
    /// The `i32` at `row`/`column`, or `None` when the index does not exist.
    #[must_use]
    pub fn word(&self, row: usize, column: usize) -> Option<i32> {
        self.rows.get(row)?.word(column)
    }

    /// The six frustum-plane rows, which both classes share.
    #[must_use]
    pub fn planes(&self) -> &[FrameDrawWord] {
        &self.rows[..PLANE_ROWS]
    }

    /// Tiles the uniform block declares.
    #[must_use]
    pub fn tile_count(&self) -> u32 {
        self.word(COUNT_ROW, 0).map_or(0, |value| value as u32)
    }

    /// Scatter instances the uniform block declares.
    #[must_use]
    pub fn instance_count(&self) -> u32 {
        self.word(BOUNDS_ROW, 2).map_or(0, |value| value as u32)
    }

    /// Scatter groups the uniform block declares.
    #[must_use]
    pub fn group_count(&self) -> u32 {
        self.word(BOUNDS_ROW, 3).map_or(0, |value| value as u32)
    }

    /// Word the tile segment starts at.
    #[must_use]
    pub fn tile_record_offset(&self) -> u32 {
        self.word(SEGMENT_ROW, 0).map_or(0, |value| value as u32)
    }

    /// Word the scatter segment starts at.
    #[must_use]
    pub fn scatter_record_offset(&self) -> u32 {
        self.word(SEGMENT_ROW, 1).map_or(0, |value| value as u32)
    }

    /// Record slots the tile segment holds.
    #[must_use]
    pub fn tile_capacity(&self) -> u32 {
        self.word(SEGMENT_ROW, 2).map_or(0, |value| value as u32)
    }

    /// Record slots the scatter segment holds.
    #[must_use]
    pub fn group_capacity(&self) -> u32 {
        self.word(SEGMENT_ROW, 3).map_or(0, |value| value as u32)
    }

    /// Slots in each slot plane.
    #[must_use]
    pub fn instance_capacity(&self) -> u32 {
        self.word(FRAME_ROW, 2).map_or(0, |value| value as u32)
    }

    /// Words in the whole record buffer.
    #[must_use]
    pub fn record_words(&self) -> u32 {
        self.word(FRAME_ROW, 3).map_or(0, |value| value as u32)
    }

    /// The frame serial, reassembled from its two halves.
    #[must_use]
    pub fn frame_index(&self) -> u64 {
        let low = self.word(FRAME_ROW, 0).map_or(0, |value| value as u32);
        let high = self.word(FRAME_ROW, 1).map_or(0, |value| value as u32);
        (u64::from(high) << 32) | u64::from(low)
    }

    /// The layout these rows describe.
    #[must_use]
    pub fn layout(&self) -> FrameDrawLayout {
        FrameDrawLayout::new(
            self.tile_capacity(),
            self.group_capacity(),
            self.instance_capacity(),
        )
    }
}

/// One merged indirect record: the 20-byte `draw_indexed_indirect` argument both
/// classes use.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FrameDrawRecord {
    /// Indices the draw consumes.
    pub index_count: u32,
    /// Instances the draw emits; zero makes the record a no-op.
    pub instance_count: u32,
    /// First index in the bound index buffer.
    pub first_index: u32,
    /// Vertex displacement added to every index.
    pub base_vertex: i32,
    /// First instance, or the group's run offset in the instance plane.
    pub first_instance: u32,
}

impl FrameDrawRecord {
    /// The five words, in device order.
    #[must_use]
    pub const fn words(&self) -> [u32; 5] {
        [
            self.index_count,
            self.instance_count,
            self.first_index,
            self.base_vertex as u32,
            self.first_instance,
        ]
    }

    /// Decodes consecutive little-endian records, ignoring a trailing partial.
    #[must_use]
    pub fn decode_all(bytes: &[u8]) -> Vec<Self> {
        bytes
            .chunks_exact(FRAME_DRAW_PLAN_INDIRECT_BYTES as usize)
            .map(|chunk| Self {
                index_count: read_word(chunk, 0),
                instance_count: read_word(chunk, 1),
                first_index: read_word(chunk, 2),
                base_vertex: read_word(chunk, 3) as i32,
                first_instance: read_word(chunk, 4),
            })
            .collect()
    }

    /// Whether this record draws anything.
    #[must_use]
    pub const fn is_draw(&self) -> bool {
        self.instance_count != 0 && self.index_count != 0
    }

    /// The `(index_count, instance_count, first_index, base_vertex)` tuple, which
    /// is what the draw itself sees and therefore what "the same record set"
    /// means for two differently ordered inputs.
    #[must_use]
    pub const fn draw_identity(&self) -> (u32, u32, u32, i32) {
        (
            self.index_count,
            self.instance_count,
            self.first_index,
            self.base_vertex,
        )
    }
}

impl From<TerrainCullIndirectRecord> for FrameDrawRecord {
    fn from(record: TerrainCullIndirectRecord) -> Self {
        Self {
            index_count: record.index_count,
            instance_count: record.instance_count,
            first_index: record.first_index,
            base_vertex: record.base_vertex,
            first_instance: record.first_instance,
        }
    }
}

impl From<ScatterCullIndirectRecord> for FrameDrawRecord {
    fn from(record: ScatterCullIndirectRecord) -> Self {
        Self {
            index_count: record.index_count,
            instance_count: record.instance_count,
            first_index: record.first_index,
            base_vertex: record.base_vertex,
            first_instance: record.first_instance,
        }
    }
}

// ---------------------------------------------------------------------------
// Packed input
// ---------------------------------------------------------------------------

/// Which classes one dispatch runs.
///
/// The two classes are independent: the kernels never read each other's output,
/// the record segments never overlap, and the counts header carries one word per
/// class. Running one alone is therefore a first-class mode and not a special
/// case, and the host twin mirrors the choice exactly so a single-class dispatch
/// and a single-class plan stay comparable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FrameDrawClasses {
    /// Run the terrain tile pair.
    pub tiles: bool,
    /// Run the scatter instance pair.
    pub instances: bool,
}

impl FrameDrawClasses {
    /// Both classes, the one-call frame.
    pub const BOTH: Self = Self {
        tiles: true,
        instances: true,
    };
    /// Terrain tiles only, with the scatter segment and its counts left zeroed.
    pub const TILES_ONLY: Self = Self {
        tiles: true,
        instances: false,
    };
    /// Scatter instances only, with the tile segment and its count left zeroed.
    pub const INSTANCES_ONLY: Self = Self {
        tiles: false,
        instances: true,
    };
    /// A dispatch that runs no class, which exists to prove the clear pass.
    pub const NONE: Self = Self {
        tiles: false,
        instances: false,
    };

    /// Whether no class runs.
    #[must_use]
    pub const fn is_none(self) -> bool {
        !self.tiles && !self.instances
    }
}

/// The packed device input of one frame: both candidate arrays, the group table,
/// the shared pyramid and the shared uniform block.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameDrawPlanPacked {
    /// The shared uniform block.
    pub uniform: FrameDrawUniform,
    /// The segment layout the block describes.
    pub layout: FrameDrawLayout,
    /// Packed terrain tiles, in ascending candidate order.
    pub tiles: TerrainCullPacked,
    /// Packed scatter instances and their group table.
    pub scatter: ScatterCullPacked,
}

impl FrameDrawPlanPacked {
    /// Tiles the frame culls.
    #[must_use]
    pub fn tile_count(&self) -> u32 {
        self.tiles.candidate_count()
    }

    /// Scatter instances the frame culls.
    #[must_use]
    pub fn instance_count(&self) -> u32 {
        self.scatter.instance_count()
    }

    /// Scatter groups, which is also the number of positional scatter records.
    #[must_use]
    pub fn group_count(&self) -> u32 {
        self.scatter.group_count()
    }

    /// The packed tile candidates.
    #[must_use]
    pub fn tile_candidates(&self) -> &[TerrainCullCandidateWords] {
        &self.tiles.candidates
    }

    /// The packed scatter candidates.
    #[must_use]
    pub fn scatter_candidates(&self) -> &[ScatterCullCandidateWords] {
        &self.scatter.candidates
    }

    /// The group table.
    #[must_use]
    pub fn groups(&self) -> &[ScatterCullGroupEntry] {
        &self.scatter.groups
    }

    /// The one occluder pyramid both classes read, and the single slice the stage
    /// uploads.
    #[must_use]
    pub fn occluders(&self) -> &[u32] {
        &self.tiles.occluders
    }

    /// Checks that the two per-class packets really do share one frustum, one
    /// pyramid and one policy.
    ///
    /// [`frame_draw_plan_pack`] builds both from one [`FrameView`], so this holds
    /// by construction. The check exists for a hand-built
    /// [`FrameDrawPlanPacked`]: the merged kernel reads the plane rows and the
    /// pyramid once, so a mismatch would silently cull the second class against
    /// the first class's frustum instead of reporting.
    ///
    /// # Errors
    ///
    /// Returns [`FrameDrawPlanError::SharedInputMismatch`] naming the first field
    /// that differs.
    pub fn validate_shared(&self) -> Result<(), FrameDrawPlanError> {
        for row in 0..PLANE_ROWS {
            if self.uniform.rows[row].words != self.tiles.uniform.rows[row].words() {
                return Err(FrameDrawPlanError::SharedInputMismatch {
                    field: "frustum_planes",
                });
            }
            if self.uniform.rows[row].words != self.scatter.uniform.rows[row].words() {
                return Err(FrameDrawPlanError::SharedInputMismatch {
                    field: "frustum_planes",
                });
            }
        }
        for column in 1..4 {
            if self.uniform.word(COUNT_ROW, column) != self.scatter.uniform.word(COUNT_ROW, column)
            {
                return Err(FrameDrawPlanError::SharedInputMismatch {
                    field: "lod_policy",
                });
            }
        }
        for column in 0..2 {
            if self.uniform.word(BOUNDS_ROW, column)
                != self.scatter.uniform.word(BOUNDS_ROW, column)
            {
                return Err(FrameDrawPlanError::SharedInputMismatch {
                    field: "occluder_cells",
                });
            }
        }
        if self.tiles.occluders != self.scatter.occluders {
            return Err(FrameDrawPlanError::SharedInputMismatch {
                field: "occluder_pyramid",
            });
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Plan
// ---------------------------------------------------------------------------

/// Both record sets of one frame, as the device computed or the host twin did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameDrawPlan {
    /// The frame serial the plan was built for.
    pub frame_index: u64,
    /// The segment layout the plan was built for.
    pub layout: FrameDrawLayout,
    /// The tile segment, padded with zero records to `layout.tile_capacity`.
    pub tiles: Vec<FrameDrawRecord>,
    /// Records the tile compaction published as drawable.
    pub tile_draw_count: u32,
    /// The scatter segment, padded with zero records to `layout.group_capacity`.
    pub scatter_records: Vec<FrameDrawRecord>,
    /// Positional scatter records the frame publishes, one per group.
    pub scatter_record_count: u32,
    /// The verdict plane, padded with zeros to `layout.instance_capacity`.
    pub verdicts: Vec<u32>,
    /// The instance plane, padded with zeros to `layout.instance_capacity`.
    pub instances: Vec<u32>,
    /// Surviving scatter instances, the value the device publishes.
    pub visible_instances: u32,
}

impl FrameDrawPlan {
    /// The drawable tile records.
    #[must_use]
    pub fn tile_records(&self) -> &[FrameDrawRecord] {
        let count = usize::try_from(self.tile_draw_count).unwrap_or(usize::MAX);
        self.tiles.get(..count).unwrap_or(&self.tiles)
    }

    /// The positional scatter records.
    #[must_use]
    pub fn scatter_draw_records(&self) -> &[FrameDrawRecord] {
        let count = usize::try_from(self.scatter_record_count).unwrap_or(usize::MAX);
        self.scatter_records
            .get(..count)
            .unwrap_or(&self.scatter_records)
    }

    /// Records that actually draw, both classes together.
    #[must_use]
    pub fn drawn_record_count(&self) -> u32 {
        let tiles = self.tile_records().iter().filter(|record| record.is_draw());
        let scatter = self
            .scatter_draw_records()
            .iter()
            .filter(|record| record.is_draw());
        u32::try_from(tiles.count() + scatter.count()).unwrap_or(u32::MAX)
    }

    /// Whether the frame draws nothing at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.drawn_record_count() == 0
    }

    /// Bytes of indirect arguments the drawable records occupy.
    #[must_use]
    pub fn indirect_bytes(&self) -> u64 {
        u64::from(self.drawn_record_count()) * FRAME_DRAW_PLAN_INDIRECT_BYTES
    }

    /// Word the compacted instance runs start at, which the renderer adds to a
    /// record's `first_instance`.
    #[must_use]
    pub const fn instance_plane_base_words(&self) -> u32 {
        self.layout.instance_capacity
    }

    /// The source slot of instance `k` of scatter record `record_index`, or `None`.
    #[must_use]
    pub fn instance_at(&self, record_index: usize, k: u32) -> Option<u32> {
        let record = self.scatter_records.get(record_index)?;
        if k >= record.instance_count {
            return None;
        }
        self.instances
            .get(record.first_instance.checked_add(k)? as usize)
            .copied()
    }

    /// The counter header, in device order.
    #[must_use]
    pub fn count_words(&self) -> [u32; FRAME_DRAW_PLAN_COUNT_WORDS as usize] {
        let mut words = [0_u32; FRAME_DRAW_PLAN_COUNT_WORDS as usize];
        words[0] = self.tile_draw_count;
        words[1] = self.scatter_record_count;
        words[2] = self.visible_instances;
        words[3] = self.frame_index as u32;
        words[4] = (self.frame_index >> 32) as u32;
        words
    }

    /// The whole record buffer: tile segment then scatter segment.
    #[must_use]
    pub fn record_bytes(&self) -> Vec<u8> {
        let mut words = Vec::with_capacity(self.layout.total_record_words() as usize);
        for record in &self.tiles {
            words.extend_from_slice(&record.words());
        }
        for record in &self.scatter_records {
            words.extend_from_slice(&record.words());
        }
        bytes_of_words(&words)
    }

    /// The counter header bytes.
    #[must_use]
    pub fn count_bytes(&self) -> Vec<u8> {
        bytes_of_words(&self.count_words())
    }

    /// Both slot planes: verdicts then compacted runs.
    #[must_use]
    pub fn slot_bytes(&self) -> Vec<u8> {
        let mut words = self.verdicts.clone();
        words.extend_from_slice(&self.instances);
        bytes_of_words(&words)
    }

    /// The group-state scratch the scatter compaction leaves behind.
    ///
    /// Each group ends at `(write_cursor, run_offset, survivor_count, 0)`, which is
    /// the doc-commented phase-4 state of the kernel module, so the scrape is a
    /// function of the published records alone.
    #[must_use]
    pub fn group_state_bytes(&self) -> Vec<u8> {
        let mut words = Vec::with_capacity(self.layout.group_capacity as usize * 4);
        for record in &self.scatter_records {
            words.push(record.first_instance.saturating_add(record.instance_count));
            words.push(record.first_instance);
            words.push(record.instance_count);
            words.push(0);
        }
        bytes_of_words(&words)
    }

    /// The whole device footprint this plan corresponds to.
    ///
    /// The bytes are the record buffer, the counter header, both slot planes and
    /// the group scratch — exactly what [`FrameDrawPlanReadback::bytes`] carries
    /// and exactly what the kernel leaves in the five device buffers. Comparing
    /// the two is the parity assertion.
    #[must_use]
    pub fn state_bytes(&self) -> Vec<u8> {
        let mut bytes = self.record_bytes();
        bytes.extend_from_slice(&self.count_bytes());
        bytes.extend_from_slice(&self.slot_bytes());
        bytes.extend_from_slice(&self.group_state_bytes());
        bytes
    }
}

// ---------------------------------------------------------------------------
// Packing
// ---------------------------------------------------------------------------

/// One frame's input, as the caller lists it.
///
/// The five slices travel together because every entry point needs all of them,
/// and because the occluder pyramid is deliberately *one* slice: it is the shared
/// input the whole module exists to upload once.
#[derive(Clone, Copy, Debug)]
pub struct FrameDrawFrame<'a> {
    /// The camera, frustum, policy and frame serial.
    pub view: &'a FrameView,
    /// The terrain tiles to cull.
    pub tiles: &'a [TerrainCullCandidate],
    /// The scatter instances to cull.
    pub instances: &'a [ScatterCullInstance],
    /// The scatter group table.
    pub groups: &'a [ScatterCullGroup],
    /// The depth pyramid, read by both classes and uploaded once.
    pub occluders: &'a [u32],
}

impl<'a> FrameDrawFrame<'a> {
    /// A frame from the five slices.
    #[must_use]
    pub const fn new(
        view: &'a FrameView,
        tiles: &'a [TerrainCullCandidate],
        instances: &'a [ScatterCullInstance],
        groups: &'a [ScatterCullGroup],
        occluders: &'a [u32],
    ) -> Self {
        Self {
            view,
            tiles,
            instances,
            groups,
            occluders,
        }
    }

    /// Tiles the frame lists.
    ///
    /// # Errors
    ///
    /// Returns [`FrameDrawPlanError::ArithmeticOverflow`] when the length leaves
    /// `u32`.
    pub fn tile_count(&self) -> Result<u32, FrameDrawPlanError> {
        u32::try_from(self.tiles.len()).map_err(|_| FrameDrawPlanError::ArithmeticOverflow)
    }

    /// Scatter instances the frame lists.
    ///
    /// # Errors
    ///
    /// Returns [`FrameDrawPlanError::ArithmeticOverflow`] when the length leaves
    /// `u32`.
    pub fn instance_count(&self) -> Result<u32, FrameDrawPlanError> {
        u32::try_from(self.instances.len()).map_err(|_| FrameDrawPlanError::ArithmeticOverflow)
    }

    /// Scatter groups the frame lists.
    ///
    /// # Errors
    ///
    /// Returns [`FrameDrawPlanError::ArithmeticOverflow`] when the length leaves
    /// `u32`.
    pub fn group_count(&self) -> Result<u32, FrameDrawPlanError> {
        u32::try_from(self.groups.len()).map_err(|_| FrameDrawPlanError::ArithmeticOverflow)
    }

    /// Packs this frame into the merged device ABI.
    ///
    /// # Errors
    ///
    /// Propagates [`frame_draw_plan_pack`].
    pub fn pack(&self, layout: FrameDrawLayout) -> Result<FrameDrawPlanPacked, FrameDrawPlanError> {
        frame_draw_plan_pack(
            self.view,
            self.tiles,
            self.instances,
            self.groups,
            self.occluders,
            layout,
        )
    }

    /// Plans this frame on the host.
    ///
    /// # Errors
    ///
    /// Propagates [`frame_draw_plan`].
    pub fn plan(&self, layout: FrameDrawLayout) -> Result<FrameDrawPlan, FrameDrawPlanError> {
        frame_draw_plan(
            self.view,
            self.tiles,
            self.instances,
            self.groups,
            self.occluders,
            layout,
        )
    }
}

/// Packs one frame's shared view and both classes' input into the merged device
/// ABI.
///
/// Both classes are configured from `view`, so the frustum rows, the pyramid
/// dimensions and the LOD policy are shared by construction rather than by
/// agreement. `occluders` is one slice, read by both classes and uploaded once.
///
/// # Errors
///
/// Propagates [`TerrainCullError`] and [`ScatterCullError`] from the two packers,
/// and returns [`FrameDrawPlanError::CapacityExceeded`] when the frame does not
/// fit `layout`, or [`FrameDrawPlanError::SharedInputMismatch`] when the two
/// packets disagree about a shared field.
pub fn frame_draw_plan_pack(
    view: &FrameView,
    tiles: &[TerrainCullCandidate],
    instances: &[ScatterCullInstance],
    groups: &[ScatterCullGroup],
    occluders: &[u32],
    layout: FrameDrawLayout,
) -> Result<FrameDrawPlanPacked, FrameDrawPlanError> {
    let terrain = view.terrain_config().pack(tiles, occluders)?;
    let scatter = view.scatter_config().pack(instances, groups, occluders)?;
    let tile_count = terrain.candidate_count();
    let instance_count = scatter.instance_count();
    let group_count = scatter.group_count();
    if tile_count > layout.tile_capacity {
        return Err(FrameDrawPlanError::CapacityExceeded {
            required: tile_count,
            capacity: layout.tile_capacity,
        });
    }
    if group_count > layout.group_capacity {
        return Err(FrameDrawPlanError::CapacityExceeded {
            required: group_count,
            capacity: layout.group_capacity,
        });
    }
    if instance_count > layout.instance_capacity {
        return Err(FrameDrawPlanError::CapacityExceeded {
            required: instance_count,
            capacity: layout.instance_capacity,
        });
    }

    let mut uniform = FrameDrawUniform::default();
    for row in 0..PLANE_ROWS {
        if terrain.uniform.rows[row].words() != scatter.uniform.rows[row].words() {
            return Err(FrameDrawPlanError::SharedInputMismatch {
                field: "frustum_planes",
            });
        }
        uniform.rows[row] = FrameDrawWord::new(terrain.uniform.rows[row].words());
    }
    for column in 1..4 {
        if terrain.uniform.word(COUNT_ROW, column) != scatter.uniform.word(COUNT_ROW, column) {
            return Err(FrameDrawPlanError::SharedInputMismatch {
                field: "lod_policy",
            });
        }
    }
    for column in 0..2 {
        if terrain.uniform.word(BOUNDS_ROW, column) != scatter.uniform.word(BOUNDS_ROW, column) {
            return Err(FrameDrawPlanError::SharedInputMismatch {
                field: "occluder_cells",
            });
        }
    }

    // Row 6 is exactly the standalone terrain row: (count, max_lod,
    // max_screen_error, occlusion).
    uniform.rows[COUNT_ROW] = FrameDrawWord::new(terrain.uniform.rows[COUNT_ROW].words());
    let cells_x = terrain.uniform.word(BOUNDS_ROW, 0).unwrap_or_default();
    let cells_y = terrain.uniform.word(BOUNDS_ROW, 1).unwrap_or_default();
    uniform.rows[BOUNDS_ROW] =
        FrameDrawWord::new([cells_x, cells_y, instance_count as i32, group_count as i32]);
    uniform.rows[SEGMENT_ROW] = FrameDrawWord::new([
        layout.tile_record_offset_words() as i32,
        layout.scatter_record_offset_words() as i32,
        layout.tile_capacity as i32,
        layout.group_capacity as i32,
    ]);
    uniform.rows[FRAME_ROW] = FrameDrawWord::new([
        view.frame_index as u32 as i32,
        (view.frame_index >> 32) as u32 as i32,
        layout.instance_capacity as i32,
        layout.total_record_words() as i32,
    ]);

    Ok(FrameDrawPlanPacked {
        uniform,
        layout,
        tiles: terrain,
        scatter,
    })
}

/// The host-side twin of the whole merged plan.
///
/// Both classes are evaluated by their own existing integer twins —
/// [`terrain_cull_plan_from_packed`] and [`scatter_cull_plan_from_packed`] — and
/// the results are placed in the segments the layout specifies: each segment is
/// padded with zero records to its capacity and every slot plane is padded with
/// zeros to the instance capacity, which is exactly what the kernel's clear and
/// tail-zeroing passes leave in the buffers. A plan of an empty frame is
/// therefore all zeros rather than the previous frame's records.
#[must_use]
pub fn frame_draw_plan_from_packed(packed: &FrameDrawPlanPacked) -> FrameDrawPlan {
    frame_draw_plan_from_packed_classes(packed, FrameDrawClasses::BOTH)
}

/// The host-side twin of one dispatch that runs `classes` only.
///
/// A class that is not dispatched contributes nothing: its segment stays zeroed,
/// its counts stay zero and its slot plane stays zero. That is what the kernel
/// leaves behind, because the clear pass zeroes the whole footprint before the
/// classes run, so a single-class dispatch and a single-class twin remain
/// byte-comparable.
#[must_use]
pub fn frame_draw_plan_from_packed_classes(
    packed: &FrameDrawPlanPacked,
    classes: FrameDrawClasses,
) -> FrameDrawPlan {
    let tile_plan = terrain_cull_plan_from_packed(&packed.tiles);
    let scatter_plan = scatter_cull_plan_from_packed(&packed.scatter);
    let layout = packed.layout;

    let tiles = if classes.tiles {
        let mut records = tile_plan
            .records
            .into_iter()
            .map(FrameDrawRecord::from)
            .collect::<Vec<FrameDrawRecord>>();
        records.truncate(layout.tile_capacity as usize);
        records.resize_with(layout.tile_capacity as usize, FrameDrawRecord::default);
        records
    } else {
        vec![FrameDrawRecord::default(); layout.tile_capacity as usize]
    };

    let mut scatter_records = if classes.instances {
        scatter_plan
            .records
            .clone()
            .into_iter()
            .map(FrameDrawRecord::from)
            .collect::<Vec<FrameDrawRecord>>()
    } else {
        Vec::new()
    };
    let scatter_record_count = u32::try_from(scatter_records.len()).unwrap_or(u32::MAX);
    scatter_records.truncate(layout.group_capacity as usize);
    scatter_records.resize_with(layout.group_capacity as usize, FrameDrawRecord::default);

    let mut verdicts = if classes.instances {
        scatter_plan.verdicts
    } else {
        Vec::new()
    };
    verdicts.resize(layout.instance_capacity as usize, 0);
    let mut instances = if classes.instances {
        scatter_plan.instances
    } else {
        Vec::new()
    };
    instances.resize(layout.instance_capacity as usize, 0);

    FrameDrawPlan {
        frame_index: packed.uniform.frame_index(),
        layout,
        tiles,
        tile_draw_count: if classes.tiles {
            tile_plan.draw_count
        } else {
            0
        },
        scatter_records,
        scatter_record_count: if classes.instances {
            scatter_record_count
        } else {
            0
        },
        verdicts,
        instances,
        visible_instances: if classes.instances {
            scatter_plan.visible
        } else {
            0
        },
    }
}

/// Packs and plans one frame on the host: the reference every device dispatch is
/// compared against.
///
/// # Errors
///
/// Propagates [`frame_draw_plan_pack`].
pub fn frame_draw_plan(
    view: &FrameView,
    tiles: &[TerrainCullCandidate],
    instances: &[ScatterCullInstance],
    groups: &[ScatterCullGroup],
    occluders: &[u32],
    layout: FrameDrawLayout,
) -> Result<FrameDrawPlan, FrameDrawPlanError> {
    let packed = frame_draw_plan_pack(view, tiles, instances, groups, occluders, layout)?;
    Ok(frame_draw_plan_from_packed(&packed))
}

/// Whether the host twin rejects tile `index`, for a report on one candidate.
#[must_use]
pub fn frame_draw_tile_rejects(packed: &FrameDrawPlanPacked, index: u32) -> bool {
    terrain_cull_rejects(&packed.tiles, index)
}

/// Whether the host twin rejects scatter instance `index`.
#[must_use]
pub fn frame_draw_instance_rejects(packed: &FrameDrawPlanPacked, index: u32) -> bool {
    scatter_cull_rejects(&packed.scatter, index)
}

// ---------------------------------------------------------------------------
// Budget
// ---------------------------------------------------------------------------

/// The four limits checked before any device resource is created.
///
/// The tile and instance limits bound the candidate counts, the record limit
/// bounds `tiles + groups` — the number of positional records both segments
/// together can hold — and the byte limit bounds every buffer the stage owns. A
/// frame that trips any of them is refused before the first `create_buffer`, so a
/// rejection cannot leave a half-built indirect buffer behind.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FrameDrawPlanBudget {
    /// Largest accepted tile count.
    pub max_tiles: u32,
    /// Largest accepted scatter instance count.
    pub max_instances: u32,
    /// Largest accepted total record count, `tiles + groups`.
    pub max_records: u32,
    /// Largest accepted total owned buffer bytes.
    pub max_bytes: u64,
}

impl Default for FrameDrawPlanBudget {
    fn default() -> Self {
        Self::for_frame(4_096, 8_192, 512)
    }
}

impl FrameDrawPlanBudget {
    /// A budget sized for one frame of these counts with the occlusion rule off.
    #[must_use]
    pub fn for_frame(tiles: u32, instances: u32, groups: u32) -> Self {
        Self::for_frame_and_occluders(tiles, instances, groups, 0)
    }

    /// A budget sized for one frame of these counts and an `occluder_cells`-cell
    /// depth pyramid.
    ///
    /// The pyramid is an owned buffer, so a budget built without it under-counts
    /// and a dispatch that then enables occlusion is refused. Use this constructor
    /// whenever the view enables occlusion.
    #[must_use]
    pub fn for_frame_and_occluders(
        tiles: u32,
        instances: u32,
        groups: u32,
        occluder_cells: u64,
    ) -> Self {
        // Reuse the exact byte model rather than re-deriving it: a hand-rolled sum
        // here would drift from `bytes_for` and reject the very frame it was built
        // for.
        let bytes = Self::bytes_for(tiles, instances, groups, occluder_cells)
            .map_or(u64::MAX, |admission| admission.total_bytes);
        Self {
            max_tiles: tiles,
            max_instances: instances,
            max_records: tiles.saturating_add(groups),
            max_bytes: bytes,
        }
    }

    /// The byte totals of one dispatch, or `None` when a product leaves `u64`.
    ///
    /// Every allocation is at least one word, so an empty frame still creates
    /// bindable buffers.
    #[must_use]
    pub fn bytes_for(
        tiles: u32,
        instances: u32,
        groups: u32,
        occluder_cells: u64,
    ) -> Option<FrameDrawPlanAdmission> {
        let layout = FrameDrawLayout::for_frame(tiles, groups, instances);
        let tile_candidate_bytes = u64::from(tiles).checked_mul(FRAME_DRAW_PLAN_CANDIDATE_BYTES)?;
        let scatter_candidate_bytes =
            u64::from(instances).checked_mul(FRAME_DRAW_PLAN_CANDIDATE_BYTES)?;
        let group_table_bytes = u64::from(groups).checked_mul(FRAME_DRAW_PLAN_GROUP_BYTES)?;
        let group_state_bytes = layout.group_state_bytes();
        let occluder_bytes = occluder_cells.checked_mul(4)?;
        let record_bytes = layout.total_record_bytes();
        let slot_bytes = layout.slot_bytes();
        let staging_bytes = record_bytes
            .checked_add(FRAME_DRAW_PLAN_COUNT_BYTES)?
            .checked_add(slot_bytes)?
            .checked_add(group_state_bytes)?;
        let total_bytes = tile_candidate_bytes
            .checked_add(scatter_candidate_bytes)?
            .checked_add(group_table_bytes)?
            .checked_add(group_state_bytes)?
            .checked_add(occluder_bytes)?
            .checked_add(record_bytes)?
            .checked_add(slot_bytes)?
            .checked_add(FRAME_DRAW_PLAN_UNIFORM_BYTES)?
            .checked_add(FRAME_DRAW_PLAN_COUNT_BYTES)?
            .checked_add(staging_bytes)?;
        let threads = u64::from(tiles).div_ceil(u64::from(FRAME_DRAW_PLAN_WORKGROUP))
            + u64::from(instances).div_ceil(u64::from(FRAME_DRAW_PLAN_WORKGROUP));
        let threads = threads * u64::from(FRAME_DRAW_PLAN_WORKGROUP);
        Some(FrameDrawPlanAdmission {
            tiles,
            instances,
            groups,
            records: tiles.saturating_add(groups),
            layout,
            tile_candidate_bytes: tile_candidate_bytes.max(4),
            scatter_candidate_bytes: scatter_candidate_bytes.max(4),
            group_table_bytes: group_table_bytes.max(4),
            group_state_bytes: group_state_bytes.max(4),
            occluder_bytes: occluder_bytes.max(4),
            record_bytes: record_bytes.max(4),
            slot_bytes: slot_bytes.max(4),
            staging_bytes: staging_bytes.max(4),
            total_bytes: total_bytes.max(4),
            dispatch_threads: threads,
        })
    }

    /// Checks all four limits for one frame, in the documented order.
    ///
    /// The order is tiles, instances, records, bytes, so a caller can rely on
    /// which limit reports first. No check touches a device.
    ///
    /// # Errors
    ///
    /// Returns [`FrameDrawPlanError::TileCountExceedsBudget`],
    /// [`FrameDrawPlanError::InstanceCountExceedsBudget`],
    /// [`FrameDrawPlanError::RecordCountExceedsBudget`],
    /// [`FrameDrawPlanError::BufferBudgetExceeded`] or
    /// [`FrameDrawPlanError::ArithmeticOverflow`].
    pub fn admit(
        &self,
        tiles: u32,
        instances: u32,
        groups: u32,
        occluder_cells: u64,
    ) -> Result<FrameDrawPlanAdmission, FrameDrawPlanError> {
        if tiles > self.max_tiles {
            return Err(FrameDrawPlanError::TileCountExceedsBudget {
                required: tiles,
                limit: self.max_tiles,
            });
        }
        if instances > self.max_instances {
            return Err(FrameDrawPlanError::InstanceCountExceedsBudget {
                required: instances,
                limit: self.max_instances,
            });
        }
        let records = tiles.saturating_add(groups);
        if records > self.max_records {
            return Err(FrameDrawPlanError::RecordCountExceedsBudget {
                required: records,
                limit: self.max_records,
            });
        }
        let admission = Self::bytes_for(tiles, instances, groups, occluder_cells)
            .ok_or(FrameDrawPlanError::ArithmeticOverflow)?;
        if admission.total_bytes > self.max_bytes {
            return Err(FrameDrawPlanError::BufferBudgetExceeded {
                required: admission.total_bytes,
                limit: self.max_bytes,
            });
        }
        Ok(admission)
    }
}

/// The byte and thread totals of one admitted frame.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FrameDrawPlanAdmission {
    /// Tiles dispatched.
    pub tiles: u32,
    /// Scatter instances dispatched.
    pub instances: u32,
    /// Scatter groups, one positional record each.
    pub groups: u32,
    /// Total record slots, `tiles + groups`.
    pub records: u32,
    /// The layout these totals describe.
    pub layout: FrameDrawLayout,
    /// Bytes of the tile candidate buffer.
    pub tile_candidate_bytes: u64,
    /// Bytes of the scatter candidate buffer.
    pub scatter_candidate_bytes: u64,
    /// Bytes of the group table.
    pub group_table_bytes: u64,
    /// Bytes of the group-state scratch.
    pub group_state_bytes: u64,
    /// Bytes of the shared occluder pyramid.
    pub occluder_bytes: u64,
    /// Bytes of the record buffer, both segments.
    pub record_bytes: u64,
    /// Bytes of the slot buffer, both planes.
    pub slot_bytes: u64,
    /// Bytes of the readback staging buffer.
    pub staging_bytes: u64,
    /// Bytes of every owned buffer.
    pub total_bytes: u64,
    /// Threads the two candidate passes cover together.
    pub dispatch_threads: u64,
}

// ---------------------------------------------------------------------------
// Error
// ---------------------------------------------------------------------------

/// Why a merged dispatch or its packing was rejected.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FrameDrawPlanError {
    /// The frame holds more tiles than the budget allows.
    TileCountExceedsBudget {
        /// The requested count.
        required: u32,
        /// The accepted count.
        limit: u32,
    },
    /// The frame holds more scatter instances than the budget allows.
    InstanceCountExceedsBudget {
        /// The requested count.
        required: u32,
        /// The accepted count.
        limit: u32,
    },
    /// The frame holds more records than the budget allows.
    RecordCountExceedsBudget {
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
    /// The frame does not fit the layout it was packed for.
    CapacityExceeded {
        /// The requested capacity.
        required: u32,
        /// The available capacity.
        capacity: u32,
    },
    /// A product or sum left its type.
    ArithmeticOverflow,
    /// The two per-class packets disagree about a field the kernel shares.
    SharedInputMismatch {
        /// The first field that differs.
        field: &'static str,
    },
    /// A terrain packet was rejected.
    Terrain(TerrainCullError),
    /// A scatter packet was rejected.
    Scatter(ScatterCullError),
    /// The device refused a step.
    DeviceFault {
        /// Which step.
        stage: &'static str,
        /// What the device reported.
        detail: String,
    },
}

impl From<TerrainCullError> for FrameDrawPlanError {
    fn from(error: TerrainCullError) -> Self {
        Self::Terrain(error)
    }
}

impl From<ScatterCullError> for FrameDrawPlanError {
    fn from(error: ScatterCullError) -> Self {
        Self::Scatter(error)
    }
}

impl core::fmt::Display for FrameDrawPlanError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::TileCountExceedsBudget { required, limit } => write!(
                formatter,
                "the frame holds {required} tiles but the budget allows {limit}"
            ),
            Self::InstanceCountExceedsBudget { required, limit } => write!(
                formatter,
                "the frame holds {required} scatter instances but the budget allows {limit}"
            ),
            Self::RecordCountExceedsBudget { required, limit } => write!(
                formatter,
                "the frame needs {required} records but the budget allows {limit}"
            ),
            Self::BufferBudgetExceeded { required, limit } => write!(
                formatter,
                "the frame owns {required} bytes but the budget allows {limit}"
            ),
            Self::CapacityExceeded { required, capacity } => write!(
                formatter,
                "the frame needs capacity {required} but the layout holds {capacity}"
            ),
            Self::ArithmeticOverflow => formatter.write_str("a frame quantity left its type"),
            Self::SharedInputMismatch { field } => {
                write!(formatter, "the two classes disagree about {field}")
            }
            Self::Terrain(error) => write!(formatter, "terrain packet rejected: {error}"),
            Self::Scatter(error) => write!(formatter, "scatter packet rejected: {error}"),
            Self::DeviceFault { stage, detail } => {
                write!(formatter, "the device refused {stage}: {detail}")
            }
        }
    }
}

impl std::error::Error for FrameDrawPlanError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Terrain(error) => Some(error),
            Self::Scatter(error) => Some(error),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// The `u32` at word `index` of a little-endian byte run, or zero.
fn read_word(bytes: &[u8], index: usize) -> u32 {
    let offset = index * 4;
    match bytes.get(offset..offset + 4) {
        Some(slice) => match <[u8; 4]>::try_from(slice) {
            Ok(raw) => u32::from_le_bytes(raw),
            Err(_) => 0,
        },
        None => 0,
    }
}

/// Serialises words as little-endian bytes.
fn bytes_of_words(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

/// The bytes of one indirect record, for a byte-level comparison.
#[must_use]
pub fn frame_draw_record_bytes(records: &[FrameDrawRecord]) -> Vec<u8> {
    let mut words = Vec::with_capacity(records.len() * FRAME_DRAW_PLAN_RECORD_WORDS as usize);
    for record in records {
        words.extend_from_slice(&record.words());
    }
    bytes_of_words(&words)
}

/// Bytes of the group table one frame of `groups` entries occupies.
#[must_use]
pub const fn frame_draw_group_table_bytes(groups: u32) -> u64 {
    groups as u64 * FRAME_DRAW_PLAN_GROUP_BYTES
}

/// Bytes of one slot plane of `instances` words.
#[must_use]
pub const fn frame_draw_slot_plane_bytes(instances: u32) -> u64 {
    instances as u64 * 4
}

/// Bytes of the group-state scratch one frame of `groups` entries occupies.
#[must_use]
pub const fn frame_draw_group_state_bytes(groups: u32) -> u64 {
    groups as u64 * FRAME_DRAW_PLAN_GROUP_BYTES
}

/// The terrain candidate bytes one tile occupies, for a host-side cross-check.
pub const FRAME_DRAW_PLAN_TILE_BYTES: u64 = TERRAIN_CULL_CANDIDATE_BYTES;

/// The scatter candidate bytes one instance occupies.
pub const FRAME_DRAW_PLAN_INSTANCE_BYTES: u64 = SCATTER_CULL_GROUP_BYTES;

/// The indirect record bytes both classes share.
pub const FRAME_DRAW_PLAN_SHARED_INDIRECT_BYTES: u64 =
    if TERRAIN_CULL_INDIRECT_BYTES == SCATTER_CULL_INDIRECT_BYTES {
        TERRAIN_CULL_INDIRECT_BYTES
    } else {
        FRAME_DRAW_PLAN_INDIRECT_BYTES
    };

/// The group-state entry bytes the scatter scratch uses.
pub const FRAME_DRAW_PLAN_GROUP_STATE_BYTES: u64 = SCATTER_CULL_GROUP_STATE_BYTES;

#[cfg(test)]
#[path = "../text/unit/frame_draw_plan.rs"]
mod frame_draw_plan_tests;
