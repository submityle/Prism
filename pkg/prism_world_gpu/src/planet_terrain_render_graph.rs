//! Executable render-graph lowering for the planetary terrain tile cache.
//!
//! [`crate::planet_terrain_rhi`] decides *what* to draw: it owns the per-tile
//! vertex/index buffers and the exact indexed range of each resident tile.
//! This module decides *how a product frame consumes it*: it declares one
//! raster pass in [`prism_render_graph`] over imported attachments and imported
//! tile buffers, and records exactly the ranges the cache reports. Both
//! consumers read [`PlanetTerrainTile::draw_range`], so a caller-owned pass and
//! a graph pass cannot drift apart.
//!
//! Nothing is created, uploaded, or submitted here. Callers import the physical
//! RHI resources from the device that will record the graph and keep them alive
//! until submission completes, mirroring [`crate::placement_render_bridge`].
//!
//! Every size, range, and budget is validated before the first graph mutation,
//! so a rejected frame never leaves a half-declared graph behind. The one
//! deliberate exception is an empty visible set: a frame with no visible tiles
//! (or a planet fully outside one frustum plane) yields an empty `RenderGraph`
//! with zero passes rather than an error, because "nothing to draw" is a valid
//! product frame. A tile whose draw range is empty is still rejected: that is a
//! malformed cache entry, not a visibility decision.
//!
//! The execute closure required by [`prism_render_graph`] is `'static`, so the
//! per-tile draw list is moved into one pre-reserved [`Vec`]. That is the only
//! per-frame heap allocation here; it is bounded by
//! [`PlanetTerrainGraphLimits::max_draws`] and happens once before recording,
//! never per tile.
//!
//! # Batching
//!
//! Tiles that name the same vertex *and* index buffer form one batch group when
//! they occupy a contiguous run of the ascending tile order. A group binds its
//! two buffers exactly once and records either one merged draw (when the run's
//! index spans are adjacent) or one draw per tile (when they are not), so a
//! pooled cache pays two bindings per buffer instead of two per tile. Groups
//! never reorder anything: the draw order stays the ascending [`TileKey`] order
//! the cache reports, and buffers are imported in [`BTreeMap`] order, so two
//! identical frames record byte-identical command streams.
//!
//! With `G` groups and `D` draws the stream is exactly `2 + 2 * G + D`
//! commands, which is `2 + 3 * N` for the unbatched cache layout and `2 + 3` for
//! a fully pooled frame. [`planet_terrain_batch_plan`] computes that closed form
//! without touching the graph, so a caller can price a frame before lowering it.
//! The optional indirect form
//! ([`build_planet_terrain_indirect_render_graph`]) records one
//! `multi_draw_indirect` per shared group over packed argument records instead
//! of one draw per tile.

use core::fmt;
use core::num::NonZeroU64;
use core::ops::Range;
use std::collections::BTreeMap;
use std::vec::Vec;

use prism_render_driver::{
    BindGroupId, BufferId, BufferUsages, DepthLoadOp, Extent3d, IndexFormat, LoadOp,
    RenderPipelineId, TextureDimension, TextureUsages, DRAW_INDEXED_INDIRECT_ARGS_SIZE,
};
use prism_render_graph::{
    BufferDesc, BufferHandle, CompileError, ExecuteContext, ImportedBuffer, ImportedTexture,
    PassFlags, RenderGraph, TextureDesc,
};
use prism_world_terrain::TileKey;

use crate::contract::FrustumPlane;
use crate::planet_terrain_rhi::{
    PlanetTerrainDrawRange, PlanetTerrainTile, PLANET_TERRAIN_VERTEX_STRIDE,
};

/// One imported buffer together with its physical byte footprint.
///
/// The footprint is validated against the declared draw ranges before the
/// graph is built; the graph itself cannot see a native allocation size.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlanetTerrainImportedBuffer {
    /// Physical RHI buffer and entry state.
    pub imported: ImportedBuffer,
    /// Physical byte size used by validation and diagnostics.
    pub bytes: u64,
}

/// One imported render target with the descriptor the caller declared for it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlanetTerrainTarget {
    /// Symbolic target description; it must match the imported native texture.
    pub descriptor: TextureDesc,
    /// Native texture/view and entry/exit states.
    pub imported: ImportedTexture,
}

/// Imported colour and depth targets for the terrain pass.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlanetTerrainTargets {
    /// Colour target. The pass composes into it and never clears it.
    pub color: PlanetTerrainTarget,
    /// Depth target. The pass loads existing depth so opaque work recorded
    /// earlier in the frame still occludes terrain.
    pub depth: PlanetTerrainTarget,
}

/// Renderer-owned pipeline and bind group used for every tile draw.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlanetTerrainDrawStage {
    /// Registered render pipeline compatible with the packed vertex ABI.
    pub pipeline: RenderPipelineId,
    /// Registered bind group (group 0) reading the frame uniforms.
    pub bind_group: BindGroupId,
}

/// Camera uniforms, planet bounds, and visibility for one frame.
///
/// The pass only declares read barriers for the two uniforms; their contents and
/// binding layout are owned by the renderer that recorded the bind group. The
/// bounds and frustum are consumed on the CPU to decide whether the planet
/// contributes any pixels at all, so a fully culled planet still produces a
/// valid (pass-free) graph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanetTerrainFrame {
    /// View-projection matrix uniform.
    pub view_projection: PlanetTerrainImportedBuffer,
    /// Planetary centre/radius/parameter uniform.
    pub planet: PlanetTerrainImportedBuffer,
    /// Planet bounds used to cull the whole pass.
    pub bounds: PlanetTerrainPlanetBounds,
    /// Camera frustum planes, normals pointing into the view volume.
    pub frustum: [FrustumPlane; 6],
}

/// Planet bounds used to cull the whole terrain pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanetTerrainPlanetBounds {
    /// Planet centre in the same camera-relative space as the frustum planes.
    pub center: [f32; 3],
    /// Bounding radius in that space.
    pub radius: f32,
}

/// One visible tile: the imported buffers of the cache entry plus its range.
#[derive(Clone, Debug)]
pub struct PlanetTerrainTileDraw {
    /// Tile identity. Entries must be strictly ascending by [`TileKey`] so the
    /// recorded draw order is deterministic.
    pub tile: TileKey,
    /// Imported vertex buffer for this tile.
    pub vertex: PlanetTerrainImportedBuffer,
    /// Imported `u32` index buffer for this tile.
    pub index: PlanetTerrainImportedBuffer,
    /// Exact range reported by [`PlanetTerrainTile::draw_range`].
    pub range: PlanetTerrainDrawRange,
}

impl PlanetTerrainTileDraw {
    /// Builds one draw from a cache tile view plus the imported ids of its two
    /// buffers, taking the byte footprint from the live native buffers.
    #[must_use]
    pub fn from_cache_tile(
        tile: PlanetTerrainTile<'_>,
        vertex: ImportedBuffer,
        index: ImportedBuffer,
    ) -> Self {
        Self {
            tile: tile.key(),
            vertex: PlanetTerrainImportedBuffer {
                imported: vertex,
                bytes: tile.vertex_buffer().size(),
            },
            index: PlanetTerrainImportedBuffer {
                imported: index,
                bytes: tile.index_buffer().size(),
            },
            range: tile.draw_range(),
        }
    }

    /// Builds one draw for a tile whose geometry lives inside a shared pool.
    ///
    /// `range` must be the pool-relative span of this tile, built with
    /// [`crate::planet_terrain_rhi::PlanetTerrainDrawRange::pooled`]; the two
    /// imports must be the pool buffers themselves, not per-tile slices. Tiles
    /// that name the same pool pair in a contiguous run are merged by the
    /// lowering, which is only possible when every member reports its real
    /// offset inside the pool.
    #[must_use]
    pub fn from_pooled_tile(
        tile: PlanetTerrainTile<'_>,
        range: PlanetTerrainDrawRange,
        vertex: ImportedBuffer,
        index: ImportedBuffer,
    ) -> Self {
        Self {
            tile: tile.key(),
            vertex: PlanetTerrainImportedBuffer {
                imported: vertex,
                bytes: tile.vertex_buffer().size(),
            },
            index: PlanetTerrainImportedBuffer {
                imported: index,
                bytes: tile.index_buffer().size(),
            },
            range,
        }
    }
}

/// Per-frame budgets for one terrain graph declaration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlanetTerrainGraphLimits {
    /// Maximum tiles encoded into the single raster pass. Zero is rejected.
    pub max_draws: usize,
    /// Maximum distinct tile buffers the pass may import: vertex and index
    /// imports counted once per physical buffer, so a pooled frame pays one
    /// buffer no matter how many tiles it serves. Frame uniforms and the
    /// indirect argument buffer are not counted here; their bytes are covered
    /// by [`Self::max_buffer_bytes`]. Zero is rejected.
    pub max_unique_buffers: usize,
    /// Maximum indexed indirect records the frame may require, which is the
    /// tile count of every shared batch group. Enforced for direct frames too,
    /// because a plan cannot know whether its caller will re-lower it indirect,
    /// and failing closed is cheaper than recording past an argument buffer the
    /// renderer never sized. Zero is rejected.
    pub max_indirect_records: usize,
    /// Maximum combined imported buffer bytes (frame uniforms plus tile data).
    pub max_buffer_bytes: u64,
}

impl PlanetTerrainGraphLimits {
    /// Default budget: 4096 tiles, 8192 distinct tile buffers, 4096 indirect
    /// records and 512 MiB of imported buffers.
    ///
    /// The buffer ceiling is exactly twice the draw ceiling, so the unbatched
    /// cache layout — one vertex plus one index buffer per tile — always fits a
    /// frame the draw budget already admitted.
    pub const DEFAULT: Self = Self {
        max_draws: 4096,
        max_unique_buffers: 8192,
        max_indirect_records: 4096,
        max_buffer_bytes: 512 * 1024 * 1024,
    };
}

impl Default for PlanetTerrainGraphLimits {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// One batch group: a contiguous run of tiles that names the same two buffers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlanetTerrainBatchGroup {
    /// Position of the group's first tile in the ascending tile list.
    pub first_tile: usize,
    /// Tiles in the group; at least one.
    pub tiles: usize,
    /// Index draws the group records: one when its spans are merged, otherwise
    /// one per tile.
    pub draws: usize,
    /// Whether the group's index spans are adjacent and collapse into one draw.
    pub merged: bool,
}

/// Deterministic size of the batched command stream for one tile list.
///
/// This is the closed form the lowering is asserted against:
/// `command_count == 2 + 2 * groups + draws` for the direct form and
/// `indirect_command_count == 2 + 3 * groups` for the indirect form. With no
/// shared buffers `groups == tiles` and the stream is the classic `2 + 3 * N`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PlanetTerrainBatchPlan {
    /// Tiles in the frame.
    pub tiles: usize,
    /// Distinct tile buffers, counted once per physical buffer.
    pub unique_buffers: usize,
    /// Batch groups; equals [`Self::tiles`] when no neighbors share buffers.
    pub groups: usize,
    /// Index draws the direct form records.
    pub draws: usize,
    /// Indexed indirect records the indirect form needs (shared groups only).
    pub indirect_records: usize,
    /// Render commands the direct form records: `2 + 2 * groups + draws`.
    pub command_count: usize,
    /// Render commands the indirect form records: `2 + 3 * groups`.
    pub indirect_command_count: usize,
}

/// Imported indirect-argument buffer for the batched lowering.
///
/// The buffer must hold one packed [`DRAW_INDEXED_INDIRECT_ARGS_SIZE`]-byte
/// record per tile, in ascending tile order, starting at [`Self::offset`]. Only
/// the records of shared groups are read; the remaining slots are the caller's
/// to leave empty. The packed record layout is the driver's
/// (`index_count, instance_count, first_index, base_vertex, first_instance`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlanetTerrainIndirectArgs {
    /// Packed argument buffer and its physical byte footprint.
    pub buffer: PlanetTerrainImportedBuffer,
    /// Byte offset of the first record.
    pub offset: u64,
}

/// Errors raised before the graph is returned to the renderer.
#[derive(Clone, Debug, PartialEq)]
pub enum PlanetTerrainRenderGraphError {
    /// The target extent has a zero dimension or more than one array layer.
    InvalidExtent {
        /// Width in texels.
        width: u32,
        /// Height in texels.
        height: u32,
        /// Array layer count.
        layers: u32,
    },
    /// An imported target is not a usable single-layer 2D render attachment.
    InvalidTarget {
        /// Which target was rejected.
        resource: &'static str,
    },
    /// A tile draw's range belongs to a different tile than its `tile` field.
    TileRangeMismatch {
        /// Tile that disagreed with its range.
        tile: TileKey,
    },
    /// A tile reports an empty index range.
    EmptyIndexRange {
        /// Tile with the empty range.
        tile: TileKey,
    },
    /// A tile's range does not start at index zero and the tile is not a pool
    /// member.
    ///
    /// A per-tile cache buffer always draws `0..index_count` with base vertex
    /// zero. A shifted start is only meaningful for a tile that lives at that
    /// offset inside a shared pool, which the lowering can only tell from a
    /// batch group of at least two members; a lone shifted tile would draw the
    /// wrong span, so it is rejected.
    UnsupportedIndexStart {
        /// Tile with the shifted range.
        tile: TileKey,
        /// Requested first index.
        start: u32,
    },
    /// Two pool members of one batch group claim overlapping index spans.
    ///
    /// Overlap would draw the same indices twice, so a pool that hands out
    /// overlapping spans is rejected instead of being silently rendered.
    OverlappingBatchSpans {
        /// Tile whose span starts inside its predecessor.
        tile: TileKey,
        /// Predecessor tile whose span it overlaps.
        previous: TileKey,
    },
    /// A tile's range addresses more indices than its index buffer holds.
    IndexRangeOutOfBounds {
        /// Tile with the oversized range.
        tile: TileKey,
        /// Exclusive end of the requested range.
        end: u32,
        /// Indices available in the imported buffer.
        available: u32,
    },
    /// A tile's range addresses more vertices than its vertex buffer holds.
    VertexRangeOutOfBounds {
        /// Tile with the oversized range.
        tile: TileKey,
        /// Exclusive end of the requested range.
        end: u32,
        /// Vertices available in the imported buffer.
        available: u32,
    },
    /// Tile draws were supplied out of ascending [`TileKey`] order.
    UnsortedTiles {
        /// Position of the first out-of-order entry.
        index: usize,
    },
    /// The same tile was supplied twice.
    DuplicateTile {
        /// Repeated tile.
        tile: TileKey,
    },
    /// An imported buffer carries no bytes.
    EmptyBuffer {
        /// Which import slot was empty.
        resource: &'static str,
    },
    /// An index buffer is not a whole number of `u32` indices.
    MisalignedIndexBuffer {
        /// Tile whose index buffer has a partial trailing index.
        tile: TileKey,
        /// Declared byte size.
        bytes: u64,
    },
    /// Two import slots name the same physical buffer.
    ///
    /// A buffer may be named by several slots only when they are pool members of
    /// one batch group and import the same kind of buffer (vertex or index);
    /// frame uniforms and the indirect argument buffer are always exclusive.
    AliasedBuffer {
        /// First slot naming the buffer.
        resource: &'static str,
        /// Second slot naming the same buffer.
        other: &'static str,
    },
    /// Two pool members of one batch group declare different sizes for the same
    /// physical buffer.
    BufferSizeMismatch {
        /// First slot naming the buffer.
        resource: &'static str,
        /// Second slot naming the same buffer.
        other: &'static str,
        /// Bytes the first slot declared.
        bytes: u64,
        /// Bytes the second slot declared.
        other_bytes: u64,
    },
    /// The colour and depth imports resolve to the same physical texture.
    AliasedTexture,
    /// Planet bounds are not finite, or the radius is negative.
    InvalidPlanetBounds {
        /// Centre supplied by the caller.
        center: [f32; 3],
        /// Radius supplied by the caller.
        radius: f32,
    },
    /// The tile count exceeds the per-frame draw budget.
    DrawBudgetExceeded {
        /// Supplied tile count.
        tiles: usize,
        /// Configured budget.
        max_draws: usize,
    },
    /// The frame imports more distinct tile buffers than the buffer budget.
    UniqueBufferBudgetExceeded {
        /// Distinct tile buffers the frame needs.
        buffers: usize,
        /// Configured budget.
        limit: usize,
    },
    /// The frame needs more indirect records than the record budget.
    IndirectRecordBudgetExceeded {
        /// Indirect records the frame needs.
        records: usize,
        /// Configured budget.
        limit: usize,
    },
    /// The imported indirect argument buffer does not cover the frame's records.
    IndirectArgsOutOfBounds {
        /// Byte offset of the first record.
        offset: u64,
        /// Bytes the imported buffer declares.
        bytes: u64,
        /// Bytes the frame's records need from that offset.
        needed: u64,
    },
    /// Combined imported bytes exceed the per-frame buffer budget.
    BufferBudgetExceeded {
        /// Supplied byte total.
        bytes: u64,
        /// Configured budget.
        limit: u64,
    },
    /// The per-frame budget itself is unusable.
    DegenerateBudget {
        /// Configured draw budget.
        max_draws: usize,
    },
    /// The per-frame buffer budget itself is unusable.
    DegenerateBufferBudget {
        /// Configured distinct-tile-buffer budget.
        max_unique_buffers: usize,
    },
    /// The per-frame indirect record budget itself is unusable.
    DegenerateIndirectBudget {
        /// Configured record budget.
        max_indirect_records: usize,
    },
    /// A bounded allocation failed while assembling the draw list.
    AllocationFailed,
    /// The underlying executable graph rejected a checked operation.
    Graph(CompileError),
}

impl fmt::Display for PlanetTerrainRenderGraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidExtent {
                width,
                height,
                layers,
            } => write!(
                f,
                "planet terrain target extent {width}x{height} with {layers} array layers is not a single-layer 2D target"
            ),
            Self::InvalidTarget { resource } => write!(
                f,
                "planet terrain {resource} must be a single-layer 2D render attachment with at least one mip level"
            ),
            Self::TileRangeMismatch { tile } => write!(
                f,
                "planet terrain tile {tile:?} carries a draw range owned by another tile"
            ),
            Self::EmptyIndexRange { tile } => write!(
                f,
                "planet terrain tile {tile:?} has an empty index range"
            ),
            Self::UnsupportedIndexStart { tile, start } => write!(
                f,
                "planet terrain tile {tile:?} requests index start {start} outside a shared pool batch"
            ),
            Self::OverlappingBatchSpans { tile, previous } => write!(
                f,
                "planet terrain tile {tile:?} starts its index span inside pool mate {previous:?}"
            ),
            Self::IndexRangeOutOfBounds {
                tile,
                end,
                available,
            } => write!(
                f,
                "planet terrain tile {tile:?} draws {end} indices but its index buffer holds {available}"
            ),
            Self::VertexRangeOutOfBounds {
                tile,
                end,
                available,
            } => write!(
                f,
                "planet terrain tile {tile:?} addresses {end} vertices but its vertex buffer holds {available}"
            ),
            Self::UnsortedTiles { index } => write!(
                f,
                "planet terrain tile draw {index} breaks strictly ascending tile order"
            ),
            Self::DuplicateTile { tile } => {
                write!(f, "planet terrain tile {tile:?} was supplied more than once")
            }
            Self::EmptyBuffer { resource } => {
                write!(f, "planet terrain {resource} has zero bytes")
            }
            Self::MisalignedIndexBuffer { tile, bytes } => write!(
                f,
                "planet terrain tile {tile:?} index buffer has {bytes} bytes, which is not a whole number of u32 indices"
            ),
            Self::AliasedBuffer { resource, other } => write!(
                f,
                "planet terrain {resource} and {other} name the same physical buffer"
            ),
            Self::BufferSizeMismatch {
                resource,
                other,
                bytes,
                other_bytes,
            } => write!(
                f,
                "planet terrain {resource} declares {bytes} bytes but pool mate {other} declares {other_bytes} for the same physical buffer"
            ),
            Self::AliasedTexture => write!(
                f,
                "planet terrain colour and depth imports name the same physical texture"
            ),
            Self::InvalidPlanetBounds { center, radius } => write!(
                f,
                "planet terrain bounds centre {center:?} and radius {radius} must be finite and non-negative"
            ),
            Self::DrawBudgetExceeded { tiles, max_draws } => write!(
                f,
                "planet terrain frame has {tiles} visible tiles but the draw budget is {max_draws}"
            ),
            Self::UniqueBufferBudgetExceeded { buffers, limit } => write!(
                f,
                "planet terrain frame imports {buffers} distinct tile buffers but the budget is {limit}"
            ),
            Self::IndirectRecordBudgetExceeded { records, limit } => write!(
                f,
                "planet terrain frame needs {records} indirect records but the budget is {limit}"
            ),
            Self::IndirectArgsOutOfBounds {
                offset,
                bytes,
                needed,
            } => write!(
                f,
                "planet terrain indirect arguments need {needed} bytes at offset {offset} but the buffer holds {bytes}"
            ),
            Self::BufferBudgetExceeded { bytes, limit } => write!(
                f,
                "planet terrain frame imports {bytes} buffer bytes but the budget is {limit}"
            ),
            Self::DegenerateBudget { max_draws } => write!(
                f,
                "planet terrain draw budget of {max_draws} can never satisfy a visible tile"
            ),
            Self::DegenerateBufferBudget {
                max_unique_buffers,
            } => write!(
                f,
                "planet terrain buffer budget of {max_unique_buffers} can never satisfy a visible tile"
            ),
            Self::DegenerateIndirectBudget {
                max_indirect_records,
            } => write!(
                f,
                "planet terrain indirect record budget of {max_indirect_records} can never satisfy a shared batch"
            ),
            Self::AllocationFailed => {
                write!(f, "planet terrain draw list allocation failed")
            }
            Self::Graph(error) => {
                write!(f, "planet terrain render graph lowering failed: {error}")
            }
        }
    }
}

impl std::error::Error for PlanetTerrainRenderGraphError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Graph(error) => Some(error),
            _ => None,
        }
    }
}

impl From<CompileError> for PlanetTerrainRenderGraphError {
    fn from(error: CompileError) -> Self {
        Self::Graph(error)
    }
}

/// One validated batch group, reduced to what recording needs.
struct PassGroup {
    vertex: BufferHandle,
    index: BufferHandle,
    vertex_size: NonZeroU64,
    index_size: NonZeroU64,
    /// Index ranges the group draws, in ascending tile order (one when merged).
    draws: Vec<Range<u32>>,
    /// Indirect record window of the group: `(byte offset, record count)`.
    records: Option<(u64, u32)>,
}

/// One import slot, used to prove that no physical buffer is claimed twice in a
/// way the batched lowering could not resolve.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct BufferSlot {
    buffer: BufferId,
    group: Option<usize>,
    kind: SlotKind,
    bytes: u64,
    name: &'static str,
}

/// What a slot imports. Only pool members of one group may share a buffer, and
/// only with a slot of the same kind.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum SlotKind {
    /// Frame uniform or indirect argument buffer: never shareable.
    Exclusive,
    /// Tile vertex buffer, shareable inside one batch group.
    Vertex,
    /// Tile index buffer, shareable inside one batch group.
    Index,
}

/// One validated frame: the groups to record, in tile order.
struct ValidatedFrame {
    groups: Vec<PlanetTerrainBatchGroup>,
}

/// Returns the batched shape of a tile list without lowering it.
///
/// The result is the closed form the lowering is asserted against, so a caller
/// can price a frame — how many groups, draws, commands, distinct buffers, and
/// indirect records it needs — before declaring a graph. It performs no
/// validation: pass the list to
/// [`build_planet_terrain_render_graph`] to have the ranges checked.
///
/// # Errors
/// Returns [`PlanetTerrainRenderGraphError::AllocationFailed`] when the bounded
/// bookkeeping allocation fails.
pub fn planet_terrain_batch_plan(
    tiles: &[PlanetTerrainTileDraw],
) -> Result<PlanetTerrainBatchPlan, PlanetTerrainRenderGraphError> {
    let (_, plan) = batch_layout(tiles)?;
    Ok(plan)
}

/// Builds the executable terrain graph for one frame.
///
/// The graph contains at most one raster pass. It is returned record-only: the
/// caller must record it with the same RHI device table that owns every
/// imported id and retain the native resources until submission completes.
///
/// Tiles that share both buffers in a contiguous run are recorded as one batch
/// group: the group binds its buffers once and draws either a single merged
/// range or one range per tile. Frames whose tiles share nothing record exactly
/// the per-tile stream, so batching never changes what is drawn.
///
/// # Errors
/// Returns [`PlanetTerrainRenderGraphError`] without touching the graph when the
/// extent, targets, draw ranges, buffer identities, or budgets are unusable, and
/// wraps a [`CompileError`] if the executable graph rejects an operation.
pub fn build_planet_terrain_render_graph(
    extent: Extent3d,
    targets: PlanetTerrainTargets,
    stage: PlanetTerrainDrawStage,
    frame: PlanetTerrainFrame,
    tiles: &[PlanetTerrainTileDraw],
    limits: PlanetTerrainGraphLimits,
) -> Result<RenderGraph, PlanetTerrainRenderGraphError> {
    lower_terrain_graph(extent, targets, stage, frame, tiles, limits, None)
}

/// Builds the executable terrain graph recording indirect draws.
///
/// Every batch group with at least two members records one
/// [`ExecuteContext::multi_draw_indirect`] over the packed records of its tiles,
/// so a fully pooled frame records two commands for the whole planet instead of
/// one per tile. Groups with a single tile keep a direct draw: they need no
/// record, which is why a frame that shares nothing is identical in both forms.
///
/// `args` must hold one [`DRAW_INDEXED_INDIRECT_ARGS_SIZE`]-byte record per tile
/// in ascending tile order starting at its offset, as described by
/// [`PlanetTerrainIndirectArgs`]; the records are the caller's to upload with the
/// same ranges this lowering draws.
///
/// # Errors
/// Every error of [`build_planet_terrain_render_graph`], plus
/// [`PlanetTerrainRenderGraphError::IndirectArgsOutOfBounds`] when the argument
/// buffer cannot cover the frame's records.
pub fn build_planet_terrain_indirect_render_graph(
    extent: Extent3d,
    targets: PlanetTerrainTargets,
    stage: PlanetTerrainDrawStage,
    frame: PlanetTerrainFrame,
    tiles: &[PlanetTerrainTileDraw],
    limits: PlanetTerrainGraphLimits,
    args: PlanetTerrainIndirectArgs,
) -> Result<RenderGraph, PlanetTerrainRenderGraphError> {
    lower_terrain_graph(extent, targets, stage, frame, tiles, limits, Some(args))
}

fn lower_terrain_graph(
    extent: Extent3d,
    targets: PlanetTerrainTargets,
    stage: PlanetTerrainDrawStage,
    frame: PlanetTerrainFrame,
    tiles: &[PlanetTerrainTileDraw],
    limits: PlanetTerrainGraphLimits,
    indirect: Option<PlanetTerrainIndirectArgs>,
) -> Result<RenderGraph, PlanetTerrainRenderGraphError> {
    validate_extent(extent)?;
    validate_target(&targets.color, "colour target")?;
    validate_target(&targets.depth, "depth target")?;
    if targets.color.imported.texture == targets.depth.imported.texture {
        return Err(PlanetTerrainRenderGraphError::AliasedTexture);
    }
    validate_bounds(&frame.bounds)?;
    validate_budgets(limits)?;
    if tiles.len() > limits.max_draws {
        return Err(PlanetTerrainRenderGraphError::DrawBudgetExceeded {
            tiles: tiles.len(),
            max_draws: limits.max_draws,
        });
    }
    let validated = validate_draws(tiles, &frame, limits, indirect.as_ref())?;

    // A frame with nothing visible, or a planet fully behind one frustum
    // plane, is a valid frame: declare the graph and skip the pass entirely.
    if tiles.is_empty() || planet_outside_frustum(&frame.bounds, &frame.frustum) {
        return Ok(RenderGraph::new(extent));
    }

    let mut graph = RenderGraph::new(extent);
    let color = graph.try_import_texture(
        "planet terrain colour target",
        targets.color.descriptor,
        targets.color.imported,
    )?;
    let depth = graph.try_import_texture(
        "planet terrain depth target",
        targets.depth.descriptor,
        targets.depth.imported,
    )?;
    let mut imported = BTreeMap::new();
    let view_projection = import_buffer(
        &mut graph,
        &mut imported,
        "planet terrain view-projection uniform",
        frame.view_projection,
    )?;
    let planet = import_buffer(
        &mut graph,
        &mut imported,
        "planet terrain planet uniform",
        frame.planet,
    )?;
    let args = match indirect {
        Some(args) => Some(import_buffer(
            &mut graph,
            &mut imported,
            "planet terrain indirect arguments",
            args.buffer,
        )?),
        None => None,
    };

    // One group per unique buffer pair: every physical buffer is imported and
    // bound once, so the stream grows with the buffer count, not the tile count.
    let mut groups = Vec::new();
    groups
        .try_reserve_exact(validated.groups.len())
        .map_err(|_| PlanetTerrainRenderGraphError::AllocationFailed)?;
    for group in &validated.groups {
        let first = &tiles[group.first_tile];
        let vertex = import_buffer(
            &mut graph,
            &mut imported,
            "planet terrain tile vertex buffer",
            first.vertex,
        )?;
        let index = import_buffer(
            &mut graph,
            &mut imported,
            "planet terrain tile index buffer",
            first.index,
        )?;
        let mut draws = Vec::new();
        draws
            .try_reserve_exact(group.draws)
            .map_err(|_| PlanetTerrainRenderGraphError::AllocationFailed)?;
        if group.merged {
            let start = first.range.indices.start;
            let end = tiles[group.first_tile + group.tiles - 1].range.indices.end;
            draws.push(start..end);
        } else {
            for tile in &tiles[group.first_tile..group.first_tile + group.tiles] {
                draws.push(tile.range.indices.clone());
            }
        }
        let records = match (indirect, group.tiles) {
            (Some(args), tiles_in_group) if tiles_in_group > 1 => {
                let count = u32::try_from(tiles_in_group).map_err(|_| {
                    PlanetTerrainRenderGraphError::IndirectRecordBudgetExceeded {
                        records: tiles_in_group,
                        limit: limits.max_indirect_records,
                    }
                })?;
                let stride = u64::from(DRAW_INDEXED_INDIRECT_ARGS_SIZE);
                let slot = u64::try_from(group.first_tile).map_err(|_| {
                    PlanetTerrainRenderGraphError::IndirectRecordBudgetExceeded {
                        records: group.first_tile,
                        limit: limits.max_indirect_records,
                    }
                })?;
                let offset = args.offset.checked_add(stride.saturating_mul(slot)).ok_or(
                    PlanetTerrainRenderGraphError::IndirectArgsOutOfBounds {
                        offset: args.offset,
                        bytes: args.buffer.bytes,
                        needed: stride.saturating_mul(slot),
                    },
                )?;
                Some((offset, count))
            }
            _ => None,
        };
        groups.push(PassGroup {
            vertex,
            index,
            vertex_size: nonzero(first.vertex.bytes, "tile vertex buffer")?,
            index_size: nonzero(first.index.bytes, "tile index buffer")?,
            draws,
            records,
        });
    }

    graph.try_add_raster_pass(
        "planet terrain tiles",
        PassFlags::NEVER_CULL,
        move |builder| {
            let _ = builder.read_uniform(view_projection);
            let _ = builder.read_uniform(planet);
            for group in &groups {
                let _ = builder.read_vertex(group.vertex);
                let _ = builder.read_index(group.index);
            }
            if let Some(args) = args {
                let _ = builder.read_indirect(args);
            }
            // Terrain composes into the frame's existing depth: loading retains
            // occlusion recorded by earlier opaque passes instead of clearing it.
            let _ = builder.depth_attachment_load(depth, DepthLoadOp::Load);
            // Composes into the frame's colour target: the builder's plain
            // `color_attachment` defaults to `LoadOp::Clear`, which would wipe
            // whatever earlier opaque passes already shaded.
            let _ = builder.color_attachment_load(color, LoadOp::Load);
            move |commands: &mut ExecuteContext<'_>| {
                commands
                    .set_render_pipeline(stage.pipeline)
                    .set_render_bind_group(0, stage.bind_group, Vec::new());
                if let Some(args) = args {
                    let _ = commands.buffer(args);
                }
                for group in &groups {
                    let vertex = commands.buffer(group.vertex);
                    let index = commands.buffer(group.index);
                    commands
                        .set_vertex_buffer(0, vertex, 0, Some(group.vertex_size))
                        .set_index_buffer(index, IndexFormat::Uint32, 0, Some(group.index_size));
                    match (args, group.records) {
                        (Some(args), Some((offset, count))) => {
                            commands.multi_draw_indirect(
                                args,
                                offset,
                                count,
                                DRAW_INDEXED_INDIRECT_ARGS_SIZE,
                            );
                        }
                        _ => {
                            for range in &group.draws {
                                commands.draw_indexed(range.clone(), 0, 0..1);
                            }
                        }
                    }
                }
            }
        },
    )?;
    Ok(graph)
}

/// Rejects budgets that can never admit a frame.
fn validate_budgets(limits: PlanetTerrainGraphLimits) -> Result<(), PlanetTerrainRenderGraphError> {
    if limits.max_draws == 0 {
        return Err(PlanetTerrainRenderGraphError::DegenerateBudget {
            max_draws: limits.max_draws,
        });
    }
    if limits.max_unique_buffers == 0 {
        return Err(PlanetTerrainRenderGraphError::DegenerateBufferBudget {
            max_unique_buffers: limits.max_unique_buffers,
        });
    }
    if limits.max_indirect_records == 0 {
        return Err(PlanetTerrainRenderGraphError::DegenerateIndirectBudget {
            max_indirect_records: limits.max_indirect_records,
        });
    }
    Ok(())
}

/// Returns whether two tiles name the same vertex and index buffers.
fn shares_buffers(left: &PlanetTerrainTileDraw, right: &PlanetTerrainTileDraw) -> bool {
    left.vertex.imported.buffer == right.vertex.imported.buffer
        && left.index.imported.buffer == right.index.imported.buffer
}

/// Groups the tile list into batch groups and returns the closed form.
fn batch_layout(
    tiles: &[PlanetTerrainTileDraw],
) -> Result<(Vec<PlanetTerrainBatchGroup>, PlanetTerrainBatchPlan), PlanetTerrainRenderGraphError> {
    let mut groups: Vec<PlanetTerrainBatchGroup> = Vec::new();
    groups
        .try_reserve_exact(tiles.len())
        .map_err(|_| PlanetTerrainRenderGraphError::AllocationFailed)?;
    for index in 0..tiles.len() {
        let extended = match groups.last_mut() {
            Some(last) if index > 0 && shares_buffers(&tiles[last.first_tile], &tiles[index]) => {
                last.tiles += 1;
                true
            }
            _ => false,
        };
        if !extended {
            groups.push(PlanetTerrainBatchGroup {
                first_tile: index,
                tiles: 1,
                draws: 1,
                merged: false,
            });
        }
    }
    for group in &mut groups {
        if group.tiles < 2 {
            continue;
        }
        let mut merged = true;
        let mut previous_end = tiles[group.first_tile].range.indices.end;
        for offset in 1..group.tiles {
            let current = &tiles[group.first_tile + offset].range.indices;
            if current.start != previous_end {
                merged = false;
            }
            previous_end = current.end;
        }
        group.merged = merged;
        group.draws = if merged { 1 } else { group.tiles };
    }

    // Distinct tile buffers are what the buffer ceiling counts, so a pooled frame
    // pays one buffer no matter how many tiles it serves.
    let mut buffers = Vec::new();
    buffers
        .try_reserve_exact(2 * tiles.len())
        .map_err(|_| PlanetTerrainRenderGraphError::AllocationFailed)?;
    for tile in tiles {
        buffers.push(tile.vertex.imported.buffer);
        buffers.push(tile.index.imported.buffer);
    }
    buffers.sort_unstable();
    buffers.dedup();

    let draws = groups
        .iter()
        .fold(0_usize, |total, group| total.saturating_add(group.draws));
    let indirect_records = groups.iter().fold(0_usize, |total, group| {
        if group.tiles < 2 {
            total
        } else {
            total.saturating_add(group.tiles)
        }
    });
    let plan = PlanetTerrainBatchPlan {
        tiles: tiles.len(),
        unique_buffers: buffers.len(),
        groups: groups.len(),
        draws,
        indirect_records,
        command_count: 2 + 2 * groups.len() + draws,
        indirect_command_count: 2 + 3 * groups.len(),
    };
    Ok((groups, plan))
}

/// Returns whether the planet's bounding sphere is fully outside one plane.
///
/// This is deliberately conservative: it only culls when the whole sphere is
/// behind a plane, so a partially visible planet still records the pass.
#[must_use]
pub fn planet_outside_frustum(
    bounds: &PlanetTerrainPlanetBounds,
    frustum: &[FrustumPlane; 6],
) -> bool {
    frustum
        .iter()
        .any(|plane| plane.signed_distance(bounds.center) < -bounds.radius)
}

pub(crate) fn validate_extent(extent: Extent3d) -> Result<(), PlanetTerrainRenderGraphError> {
    if extent.width == 0 || extent.height == 0 || extent.depth_or_array_layers != 1 {
        return Err(PlanetTerrainRenderGraphError::InvalidExtent {
            width: extent.width,
            height: extent.height,
            layers: extent.depth_or_array_layers,
        });
    }
    Ok(())
}

pub(crate) fn validate_target(
    target: &PlanetTerrainTarget,
    resource: &'static str,
) -> Result<(), PlanetTerrainRenderGraphError> {
    let descriptor = &target.descriptor;
    let invalid = descriptor.dimension != TextureDimension::D2
        || descriptor.mip_level_count == 0
        || !descriptor.usage.contains(TextureUsages::RENDER_ATTACHMENT)
        || target.imported.array_layers != 1
        || target.imported.mip_levels == 0;
    if invalid {
        return Err(PlanetTerrainRenderGraphError::InvalidTarget { resource });
    }
    Ok(())
}

pub(crate) fn validate_bounds(
    bounds: &PlanetTerrainPlanetBounds,
) -> Result<(), PlanetTerrainRenderGraphError> {
    let finite = bounds.center.iter().all(|axis| axis.is_finite());
    if !finite || !bounds.radius.is_finite() || bounds.radius < 0.0 {
        return Err(PlanetTerrainRenderGraphError::InvalidPlanetBounds {
            center: bounds.center,
            radius: bounds.radius,
        });
    }
    Ok(())
}

/// Validates every range, identity, and budget, returning the frame's batch shape.
///
/// Frame slots are checked first, then the tile ranges in ascending tile order,
/// then the pool spans, the three ceilings, the argument coverage, and finally
/// the physical alias scan. Nothing here touches the graph, so a rejected frame
/// can never leave one half-built.
fn validate_draws(
    tiles: &[PlanetTerrainTileDraw],
    frame: &PlanetTerrainFrame,
    limits: PlanetTerrainGraphLimits,
    indirect: Option<&PlanetTerrainIndirectArgs>,
) -> Result<ValidatedFrame, PlanetTerrainRenderGraphError> {
    let (groups, plan) = batch_layout(tiles)?;

    // The frame slots are validated even when no tile survives, so a broken frame
    // is reported instead of being mistaken for an empty one.
    let _ = nonzero(frame.view_projection.bytes, "view-projection uniform")?;
    let _ = nonzero(frame.planet.bytes, "planet uniform")?;
    if let Some(args) = indirect {
        let _ = nonzero(args.buffer.bytes, "indirect argument buffer")?;
    }

    // One owned slot per physical import, so aliasing between slots is caught
    // before any of them is imported into the graph.
    let mut owned = Vec::new();
    owned
        .try_reserve_exact(2 * tiles.len() + 3)
        .map_err(|_| PlanetTerrainRenderGraphError::AllocationFailed)?;
    owned.push(BufferSlot {
        buffer: frame.view_projection.imported.buffer,
        group: None,
        kind: SlotKind::Exclusive,
        bytes: frame.view_projection.bytes,
        name: "view-projection uniform",
    });
    owned.push(BufferSlot {
        buffer: frame.planet.imported.buffer,
        group: None,
        kind: SlotKind::Exclusive,
        bytes: frame.planet.bytes,
        name: "planet uniform",
    });
    if let Some(args) = indirect {
        owned.push(BufferSlot {
            buffer: args.buffer.imported.buffer,
            group: None,
            kind: SlotKind::Exclusive,
            bytes: args.buffer.bytes,
            name: "indirect argument buffer",
        });
    }

    let mut previous: Option<TileKey> = None;
    for (group_index, group) in groups.iter().enumerate() {
        let pooled = group.tiles >= 2;
        let mut previous_span: Option<&Range<u32>> = None;
        for offset in 0..group.tiles {
            let index = group.first_tile + offset;
            let tile = &tiles[index];
            if let Some(previous) = previous {
                if tile.tile == previous {
                    return Err(PlanetTerrainRenderGraphError::DuplicateTile { tile: tile.tile });
                }
                if tile.tile < previous {
                    return Err(PlanetTerrainRenderGraphError::UnsortedTiles { index });
                }
            }
            previous = Some(tile.tile);

            if tile.range.key != tile.tile {
                return Err(PlanetTerrainRenderGraphError::TileRangeMismatch { tile: tile.tile });
            }
            let indices = &tile.range.indices;
            if indices.is_empty() {
                return Err(PlanetTerrainRenderGraphError::EmptyIndexRange { tile: tile.tile });
            }
            // A pool member addresses its slice of the shared index buffer, so a
            // non-zero start is only meaningful inside a multi-tile group.
            if indices.start != 0 && !pooled {
                return Err(PlanetTerrainRenderGraphError::UnsupportedIndexStart {
                    tile: tile.tile,
                    start: indices.start,
                });
            }
            if !tile.index.bytes.is_multiple_of(4) {
                return Err(PlanetTerrainRenderGraphError::MisalignedIndexBuffer {
                    tile: tile.tile,
                    bytes: tile.index.bytes,
                });
            }
            let available_indices = u32::try_from(tile.index.bytes / 4).unwrap_or(u32::MAX);
            if indices.end > available_indices {
                return Err(PlanetTerrainRenderGraphError::IndexRangeOutOfBounds {
                    tile: tile.tile,
                    end: indices.end,
                    available: available_indices,
                });
            }
            let available_vertices =
                u32::try_from(tile.vertex.bytes / PLANET_TERRAIN_VERTEX_STRIDE).unwrap_or(u32::MAX);
            let vertices = &tile.range.vertices;
            if vertices.end > available_vertices {
                return Err(PlanetTerrainRenderGraphError::VertexRangeOutOfBounds {
                    tile: tile.tile,
                    end: vertices.end,
                    available: available_vertices,
                });
            }
            if let Some(previous_span) = previous_span
                && indices.start < previous_span.end
            {
                return Err(PlanetTerrainRenderGraphError::OverlappingBatchSpans {
                    tile: tile.tile,
                    previous: tiles[index - 1].tile,
                });
            }
            previous_span = Some(indices);

            let _ = nonzero(tile.vertex.bytes, "tile vertex buffer")?;
            let _ = nonzero(tile.index.bytes, "tile index buffer")?;
            owned.push(BufferSlot {
                buffer: tile.vertex.imported.buffer,
                group: Some(group_index),
                kind: SlotKind::Vertex,
                bytes: tile.vertex.bytes,
                name: "tile vertex buffer",
            });
            owned.push(BufferSlot {
                buffer: tile.index.imported.buffer,
                group: Some(group_index),
                kind: SlotKind::Index,
                bytes: tile.index.bytes,
                name: "tile index buffer",
            });
        }
    }

    if plan.unique_buffers > limits.max_unique_buffers {
        return Err(PlanetTerrainRenderGraphError::UniqueBufferBudgetExceeded {
            buffers: plan.unique_buffers,
            limit: limits.max_unique_buffers,
        });
    }
    if plan.indirect_records > limits.max_indirect_records {
        return Err(
            PlanetTerrainRenderGraphError::IndirectRecordBudgetExceeded {
                records: plan.indirect_records,
                limit: limits.max_indirect_records,
            },
        );
    }
    if let Some(args) = indirect {
        let stride = u64::from(DRAW_INDEXED_INDIRECT_ARGS_SIZE);
        let mut required_end = None;
        for group in &groups {
            if group.tiles < 2 {
                continue;
            }
            let records = u64::try_from(group.tiles).unwrap_or(u64::MAX);
            let first = u64::try_from(group.first_tile).unwrap_or(u64::MAX);
            let end = first
                .saturating_add(records)
                .saturating_mul(stride)
                .saturating_add(args.offset);
            required_end = Some(required_end.map_or(end, |current: u64| current.max(end)));
        }
        if let Some(required_end) = required_end
            && args.buffer.bytes < required_end
        {
            return Err(PlanetTerrainRenderGraphError::IndirectArgsOutOfBounds {
                offset: args.offset,
                bytes: args.buffer.bytes,
                needed: required_end,
            });
        }
    }

    owned.sort_unstable();
    // Resident bytes count each physical buffer once, so a pooled frame does not
    // pay for the same pool once per tile it serves.
    let mut total = 0_u64;
    let mut counted: Option<BufferId> = None;
    for slot in &owned {
        if counted == Some(slot.buffer) {
            continue;
        }
        total = total.checked_add(slot.bytes).ok_or(
            PlanetTerrainRenderGraphError::BufferBudgetExceeded {
                bytes: u64::MAX,
                limit: limits.max_buffer_bytes,
            },
        )?;
        counted = Some(slot.buffer);
    }
    if total > limits.max_buffer_bytes {
        return Err(PlanetTerrainRenderGraphError::BufferBudgetExceeded {
            bytes: total,
            limit: limits.max_buffer_bytes,
        });
    }
    for pair in owned.windows(2) {
        if pair[0].buffer != pair[1].buffer {
            continue;
        }
        // Sharing is only legal between pool members of one group and one slot
        // kind; anything else would bind one physical buffer into two roles.
        let shared = pair[0].group.is_some()
            && pair[0].group == pair[1].group
            && pair[0].kind == pair[1].kind;
        if !shared {
            return Err(PlanetTerrainRenderGraphError::AliasedBuffer {
                resource: pair[0].name,
                other: pair[1].name,
            });
        }
        if pair[0].bytes != pair[1].bytes {
            return Err(PlanetTerrainRenderGraphError::BufferSizeMismatch {
                resource: pair[0].name,
                other: pair[1].name,
                bytes: pair[0].bytes,
                other_bytes: pair[1].bytes,
            });
        }
    }
    Ok(ValidatedFrame { groups })
}

pub(crate) fn nonzero(
    bytes: u64,
    resource: &'static str,
) -> Result<NonZeroU64, PlanetTerrainRenderGraphError> {
    NonZeroU64::new(bytes).ok_or(PlanetTerrainRenderGraphError::EmptyBuffer { resource })
}

pub(crate) fn import_buffer(
    graph: &mut RenderGraph,
    imported: &mut BTreeMap<BufferId, BufferHandle>,
    name: &'static str,
    buffer: PlanetTerrainImportedBuffer,
) -> Result<BufferHandle, PlanetTerrainRenderGraphError> {
    if let Some(handle) = imported.get(&buffer.imported.buffer) {
        return Ok(*handle);
    }
    // Usage is left empty on purpose: the executable graph unions in every
    // usage implied by the declared accesses, so declaring bits here would
    // only assert something the import cannot verify.
    let handle = graph.try_import_buffer(
        name,
        BufferDesc::new(buffer.bytes, BufferUsages::from_bits_truncate(0)),
        buffer.imported,
    )?;
    imported.insert(buffer.imported.buffer, handle);
    Ok(handle)
}

#[cfg(test)]
#[path = "../text/unit/planet_terrain_batching.rs"]
mod batching_tests;
