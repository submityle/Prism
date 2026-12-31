//! Executable render-graph lowering for the water-surface mesh.
//!
//! [`crate::water_surface::topology::WaterSurfaceMesh`] already decides *what
//! water exists*: welded lattice vertices in one shared vertex buffer, every
//! covered cell's six indices in one shared index buffer, and one
//! [`WaterSurfaceStrip`] per draw. This module decides *how a product frame
//! consumes it*: it declares one raster pass in [`prism_render_graph`] over
//! imported attachments and the imported geometry buffers, and records exactly
//! the strip ranges the mesh reports. Both consumers read
//! [`WaterSurfaceMesh::strips`], so a caller-owned pass and a graph pass cannot
//! drift apart.
//!
//! Nothing is created, uploaded, or submitted here. Callers import the physical
//! RHI resources from the device that will record the graph and keep them alive
//! until submission completes, mirroring
//! [`crate::planet_terrain_render_graph`].
//!
//! Every size, range, and budget is validated before the first graph mutation,
//! so a rejected frame never leaves a half-declared graph behind. The one
//! deliberate exception is an empty mesh: a frame in which no cell is wet yields
//! an empty [`RenderGraph`] with zero passes rather than an error, because
//! "there is no water to draw" is a valid product frame. A strip whose index
//! range is empty is still rejected: that is a malformed strip, not a
//! visibility decision.
//!
//! The execute closure required by [`prism_render_graph`] is `'static`, so the
//! per-strip draw list is moved into one pre-reserved [`Vec`]. That is the only
//! per-frame heap allocation here; it is bounded by
//! [`WaterSurfaceGraphLimits::max_draws`] and happens once before recording,
//! never per strip.
//!
//! # Command stream
//!
//! A strip *is* a draw. `WaterSurfaceStrip` is described by its own ABI as
//! cutting the index buffer into non-overlapping runs and "one strip is one
//! draw", so the lowering refuses to reinterpret the geometry: `N` strips record
//! `N` `draw_indexed` calls, and a strip list that is not an exact partition of
//! the index buffer is rejected instead of silently drawing a tail.
//!
//! The two geometry bindings are frame invariants, not per-draw state: every
//! cell was welded into one vertex buffer and one index buffer by
//! [`WaterSurfaceMesh::build`], so `N` strips bind twice, never `2 * N` times.
//! With one pipeline and one bind group the stream is exactly
//! [`WATER_SURFACE_GRAPH_BIND_COMMANDS`]`+ N` commands
//! ([`water_surface_command_count`] prices that without touching the graph).
//! Merging all strips into one draw would be one command cheaper and is
//! equivalent today, but it would bake "strips are contiguous" into the frame
//! and erase the reach/pond identity that per-strip state (material, culling)
//! needs later; see `docs/water_render_graph_zh.md` §2.
//!
//! # Colour and depth
//!
//! Water is an overlay, so the pass **loads** both attachments:
//!
//! - colour: `color_attachment_load(color, LoadOp::Load)`. The builder's plain
//!   `color_attachment` defaults to `LoadOp::Clear`, which would wipe the
//!   terrain shaded by every earlier pass — the one mistake this module exists
//!   to prevent.
//! - depth: `depth_attachment_load(depth, DepthLoadOp::Load)`. Underwater
//!   terrain must keep occluding the surface it holds, so the recorded depth of
//!   earlier opaque passes is retained instead of cleared.
//!
//! The graph cannot see pipeline state, so the *required* pipeline is part of
//! this contract and is stated here rather than enforced: depth compare
//! `LessEqual` against the loaded terrain depth, depth writes **off** (water is
//! a layer; it must not occlude the terrain composited after it), and no face
//! culling (a surface seen from below must still draw). `PassFlags::NEVER_CULL`
//! keeps the graph from rejecting the pass itself when a later pass writes the
//! same attachments.
//!
//! # Budgets
//!
//! Four independent gates, each checked before the graph is touched: draw count
//! (`strips.len()`), unique physical buffers (a water frame imports exactly two
//! geometry buffers plus two uniforms, and no two roles may share a buffer),
//! vertex bytes (the imported vertex buffer's footprint) and strip bytes (the
//! draw table, [`WATER_SURFACE_STRIP_BYTES`] per strip). One unit over any gate
//! rejects the whole frame; nothing is truncated to fit.

use core::fmt;
use core::num::NonZeroU64;
use core::ops::Range;
use std::vec::Vec;

use prism_render_driver::{
    BindGroupId, BufferUsages, DepthLoadOp, Extent3d, IndexFormat, LoadOp, RenderPipelineId,
    TextureDimension, TextureUsages,
};
use prism_render_graph::{
    BufferDesc, BufferHandle, CompileError, ExecuteContext, ImportedBuffer, ImportedTexture,
    PassFlags, RenderGraph, TextureDesc,
};

use crate::water_surface::math::{WATER_SURFACE_STRIP_BYTES, WATER_SURFACE_VERTEX_BYTES};
use crate::water_surface::record::WATER_SURFACE_STRIP_KINDS;
use crate::water_surface::topology::WaterSurfaceMesh;

/// The name of the single raster pass the lowering declares.
pub const WATER_SURFACE_GRAPH_PASS_NAME: &str = "water surface";

/// Commands recorded before the first indexed draw.
///
/// One `set_render_pipeline`, one `set_render_bind_group`, one
/// `set_vertex_buffer`, one `set_index_buffer`. The two geometry bindings are
/// shared by every strip, so this count does not grow with the number of draws.
pub const WATER_SURFACE_GRAPH_BIND_COMMANDS: u64 = 4;

/// Name used for the imported colour target, in errors and graph diagnostics.
const COLOR_TARGET: &str = "water surface colour target";
/// Name used for the imported depth target.
const DEPTH_TARGET: &str = "water surface depth target";
/// Name used for the imported, welded vertex buffer.
const VERTICES: &str = "water surface vertices";
/// Name used for the imported index buffer.
const INDICES: &str = "water surface indices";
/// Name used for the imported view-projection uniform.
const VIEW_PROJECTION: &str = "water surface view-projection uniform";
/// Name used for the imported water-parameter uniform.
const PARAMS: &str = "water surface parameters uniform";

/// One imported buffer together with its physical byte footprint.
///
/// The footprint is validated against the mesh before the graph is built; the
/// graph itself cannot see a native allocation size.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WaterSurfaceImportedBuffer {
    /// Physical RHI buffer and entry state.
    pub imported: ImportedBuffer,
    /// Physical byte size used by validation and diagnostics.
    pub bytes: u64,
}

/// One imported render target with the descriptor the caller declared for it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WaterSurfaceTarget {
    /// Symbolic target description; it must match the imported native texture.
    pub descriptor: TextureDesc,
    /// Native texture/view and entry/exit states.
    pub imported: ImportedTexture,
}

/// Imported colour and depth targets for the water pass.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WaterSurfaceTargets {
    /// Colour target. The pass composes into it and never clears it.
    pub color: WaterSurfaceTarget,
    /// Depth target. The pass loads existing depth so terrain recorded earlier
    /// in the frame keeps occluding the water above it.
    pub depth: WaterSurfaceTarget,
}

/// Renderer-owned pipeline and bind group used for every strip draw.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WaterSurfaceDrawStage {
    /// Registered render pipeline compatible with the water vertex ABI.
    ///
    /// It must use depth compare `LessEqual` against the loaded depth, depth
    /// writes off, and no face culling; see the module documentation.
    pub pipeline: RenderPipelineId,
    /// Registered bind group (group 0) reading the frame uniforms.
    pub bind_group: BindGroupId,
}

/// Camera and material uniforms for one frame.
///
/// The pass only declares read barriers for the two uniforms; their contents
/// and binding layout are owned by the renderer that recorded the bind group.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WaterSurfaceFrame {
    /// View-projection matrix uniform.
    pub view_projection: WaterSurfaceImportedBuffer,
    /// Water level, colour and flow uniform.
    pub params: WaterSurfaceImportedBuffer,
}

/// The mesh to draw together with the buffers the caller uploaded it into.
///
/// `mesh` stays the single source of truth for the draw set: the lowering
/// reads [`WaterSurfaceMesh::strips`] from it and never takes a caller-supplied
/// range list, so the recorded commands cannot disagree with the geometry the
/// mesh describes.
#[derive(Clone, Copy, Debug)]
pub struct WaterSurfaceGeometry<'a> {
    /// Mesh whose strips become the frame's draws.
    pub mesh: &'a WaterSurfaceMesh,
    /// Native buffer holding `mesh.vertices()`, in ABI order.
    pub vertices: WaterSurfaceImportedBuffer,
    /// Native buffer holding `mesh.indices()`, as little-endian `u32`.
    pub indices: WaterSurfaceImportedBuffer,
}

/// Fail-closed ceilings for one water frame.
///
/// Every field is an inclusive maximum: a frame exactly at the limit is
/// admitted, one unit over is rejected.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WaterSurfaceGraphLimits {
    /// Maximum number of indexed draws, one per strip.
    pub max_draws: u64,
    /// Maximum number of distinct physical buffers the frame may import.
    pub max_unique_buffers: u64,
    /// Maximum footprint, in bytes, of the imported vertex buffer.
    pub max_vertex_bytes: u64,
    /// Maximum footprint, in bytes, of the strip draw table.
    pub max_strip_bytes: u64,
}

impl WaterSurfaceGraphLimits {
    /// A frame-sized default: 4096 strips, the four buffers a water frame needs,
    /// 256 MiB of vertices and 1 MiB of strip records.
    pub const DEFAULT: Self = Self {
        max_draws: 4_096,
        max_unique_buffers: WATER_SURFACE_GRAPH_BUFFERS,
        max_vertex_bytes: 256 * 1024 * 1024,
        max_strip_bytes: 1024 * 1024,
    };
}

impl Default for WaterSurfaceGraphLimits {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Physical buffers a non-empty water frame imports: vertices, indices, and the
/// two uniforms. Aliasing is rejected, so this is also the unique-buffer count.
const WATER_SURFACE_GRAPH_BUFFERS: u64 = 4;

/// Bytes per index word. Not a `water_surface` constant because it is a fact
/// about [`IndexFormat::Uint32`] (the ABI's index width), not about the mesh;
/// naming it here keeps the alignment gate and the binding size in one place.
const WATER_SURFACE_INDEX_BYTES: u64 = 4;

/// Closes the loop between draw count and command count without building a
/// graph.
///
/// The stream is [`WATER_SURFACE_GRAPH_BIND_COMMANDS`] bindings followed by one
/// `draw_indexed` per strip.
#[must_use]
pub fn water_surface_command_count(draws: u64) -> u64 {
    WATER_SURFACE_GRAPH_BIND_COMMANDS.saturating_add(draws)
}

/// Errors raised before the graph is returned to the renderer.
#[derive(Clone, Debug, PartialEq)]
pub enum WaterSurfaceGraphError {
    /// The frame extent is empty or is not a single-layer 2D target.
    InvalidExtent {
        /// Requested width.
        width: u32,
        /// Requested height.
        height: u32,
        /// Requested array layers.
        layers: u32,
    },
    /// A target descriptor or import is not a usable single-layer attachment.
    InvalidTarget {
        /// Which target failed.
        resource: &'static str,
    },
    /// Colour and depth name the same native texture.
    AliasedTexture,
    /// `max_draws` is zero, so no frame could ever be admitted.
    DegenerateDrawBudget {
        /// The rejected ceiling.
        max_draws: u64,
    },
    /// `max_unique_buffers` is zero.
    DegenerateBufferBudget {
        /// The rejected ceiling.
        max_unique_buffers: u64,
    },
    /// `max_vertex_bytes` is zero.
    DegenerateVertexBudget {
        /// The rejected ceiling.
        max_vertex_bytes: u64,
    },
    /// `max_strip_bytes` is zero.
    DegenerateStripBudget {
        /// The rejected ceiling.
        max_strip_bytes: u64,
    },
    /// A buffer the pass must bind has zero bytes.
    EmptyBuffer {
        /// Which buffer.
        resource: &'static str,
    },
    /// The vertex buffer is not a whole number of 16-byte ABI vertices.
    MisalignedVertexBuffer {
        /// Declared buffer size.
        bytes: u64,
    },
    /// The index buffer is not a whole number of `u32` indices.
    MisalignedIndexBuffer {
        /// Declared buffer size.
        bytes: u64,
    },
    /// The imported buffer is too small for the mesh it must hold.
    BufferSizeMismatch {
        /// Which buffer.
        resource: &'static str,
        /// Declared buffer size.
        buffer_bytes: u64,
        /// Bytes the mesh needs.
        required: u64,
    },
    /// Two roles name the same physical buffer.
    AliasedBuffer {
        /// The role that was imported second.
        resource: &'static str,
        /// The role that already claimed the buffer.
        other: &'static str,
    },
    /// A strip carries a `kind` outside the ABI's two kinds.
    StripKindOutOfRange {
        /// Strip index.
        strip: u32,
        /// The rejected kind word.
        kind: u32,
    },
    /// A strip covers no indices, so it would record an empty draw.
    EmptyIndexRange {
        /// Strip index.
        strip: u32,
    },
    /// A strip ends past the mesh's index buffer.
    StripOutOfBounds {
        /// Strip index.
        strip: u32,
        /// Strip's exercised end index.
        end: u32,
        /// Indices the mesh actually has.
        available: u32,
    },
    /// The strips do not form one uninterrupted partition of the index buffer.
    StripNotContiguous {
        /// Strip index.
        strip: u32,
        /// First index the previous strip ended at.
        expected: u32,
        /// First index this strip declares.
        actual: u32,
    },
    /// The strips leave indices at the end of the buffer undrawn.
    UncoveredIndices {
        /// Indices the strips cover.
        covered: u32,
        /// Indices the mesh has.
        available: u32,
    },
    /// The frame needs more draws than the budget admits.
    DrawBudgetExceeded {
        /// Required draws.
        draws: u64,
        /// Admitted ceiling.
        limit: u64,
    },
    /// The frame imports more distinct buffers than the budget admits.
    UniqueBufferBudgetExceeded {
        /// Required buffers.
        buffers: u64,
        /// Admitted ceiling.
        limit: u64,
    },
    /// The vertex buffer footprint exceeds the budget.
    VertexBudgetExceeded {
        /// Required bytes.
        bytes: u64,
        /// Admitted ceiling.
        limit: u64,
    },
    /// The strip table footprint exceeds the budget.
    StripBudgetExceeded {
        /// Required bytes.
        bytes: u64,
        /// Admitted ceiling.
        limit: u64,
    },
    /// A mesh or strip count did not fit the frame's `u32` addressing.
    AllocationFailed,
    /// The executable graph rejected the declaration.
    Graph(CompileError),
}

impl fmt::Display for WaterSurfaceGraphError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidExtent {
                width,
                height,
                layers,
            } => write!(
                formatter,
                "water surface extent {width}x{height}x{layers} is not a single-layer 2D target"
            ),
            Self::InvalidTarget { resource } => {
                write!(formatter, "{resource} is not a usable attachment")
            }
            Self::AliasedTexture => {
                write!(formatter, "water surface colour and depth alias one texture")
            }
            Self::DegenerateDrawBudget { max_draws } => {
                write!(formatter, "water surface max_draws = {max_draws} admits no frame")
            }
            Self::DegenerateBufferBudget { max_unique_buffers } => write!(
                formatter,
                "water surface max_unique_buffers = {max_unique_buffers} admits no frame"
            ),
            Self::DegenerateVertexBudget { max_vertex_bytes } => write!(
                formatter,
                "water surface max_vertex_bytes = {max_vertex_bytes} admits no frame"
            ),
            Self::DegenerateStripBudget { max_strip_bytes } => write!(
                formatter,
                "water surface max_strip_bytes = {max_strip_bytes} admits no frame"
            ),
            Self::EmptyBuffer { resource } => {
                write!(formatter, "{resource} has zero bytes")
            }
            Self::MisalignedVertexBuffer { bytes } => write!(
                formatter,
                "water surface vertex buffer is {bytes} bytes, not a multiple of {WATER_SURFACE_VERTEX_BYTES}"
            ),
            Self::MisalignedIndexBuffer { bytes } => write!(
                formatter,
                "water surface index buffer is {bytes} bytes, not a multiple of 4"
            ),
            Self::BufferSizeMismatch {
                resource,
                buffer_bytes,
                required,
            } => write!(
                formatter,
                "{resource} is {buffer_bytes} bytes but the mesh needs {required}"
            ),
            Self::AliasedBuffer { resource, other } => {
                write!(formatter, "{resource} aliases {other}")
            }
            Self::StripKindOutOfRange { strip, kind } => write!(
                formatter,
                "water surface strip {strip} kind {kind} is undefined (max {})",
                WATER_SURFACE_STRIP_KINDS - 1
            ),
            Self::EmptyIndexRange { strip } => {
                write!(formatter, "water surface strip {strip} covers no indices")
            }
            Self::StripOutOfBounds {
                strip,
                end,
                available,
            } => write!(
                formatter,
                "water surface strip {strip} ends at index {end} past {available} indices"
            ),
            Self::StripNotContiguous {
                strip,
                expected,
                actual,
            } => write!(
                formatter,
                "water surface strip {strip} starts at index {actual}, expected {expected}"
            ),
            Self::UncoveredIndices { covered, available } => write!(
                formatter,
                "water surface strips cover {covered} of {available} indices"
            ),
            Self::DrawBudgetExceeded { draws, limit } => write!(
                formatter,
                "water surface draw budget exceeded: {draws} > {limit}"
            ),
            Self::UniqueBufferBudgetExceeded { buffers, limit } => write!(
                formatter,
                "water surface unique buffer budget exceeded: {buffers} > {limit}"
            ),
            Self::VertexBudgetExceeded { bytes, limit } => write!(
                formatter,
                "water surface vertex budget exceeded: {bytes} > {limit}"
            ),
            Self::StripBudgetExceeded { bytes, limit } => write!(
                formatter,
                "water surface strip budget exceeded: {bytes} > {limit}"
            ),
            Self::AllocationFailed => {
                write!(formatter, "water surface frame does not fit u32 addressing")
            }
            Self::Graph(error) => write!(formatter, "water surface graph rejected: {error}"),
        }
    }
}

impl std::error::Error for WaterSurfaceGraphError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Graph(error) => Some(error),
            _ => None,
        }
    }
}

impl From<CompileError> for WaterSurfaceGraphError {
    fn from(error: CompileError) -> Self {
        Self::Graph(error)
    }
}

/// Lowers one water frame into an executable render graph.
///
/// The pass declares one `draw_indexed` per mesh strip over the two imported
/// geometry buffers, composing into the colour target and against the depth
/// target without clearing either.
///
/// # Errors
///
/// Every variant of [`WaterSurfaceGraphError`]. All validation happens before
/// the first graph mutation, so a rejected frame leaves no partial graph.
/// A mesh with no strips is not an error: it yields a pass-free graph.
pub fn build_water_surface_render_graph(
    extent: Extent3d,
    targets: WaterSurfaceTargets,
    stage: WaterSurfaceDrawStage,
    frame: WaterSurfaceFrame,
    surface: WaterSurfaceGeometry<'_>,
    limits: WaterSurfaceGraphLimits,
) -> Result<RenderGraph, WaterSurfaceGraphError> {
    validate_extent(extent)?;
    validate_target(&targets.color, COLOR_TARGET)?;
    validate_target(&targets.depth, DEPTH_TARGET)?;
    if targets.color.imported.texture == targets.depth.imported.texture {
        return Err(WaterSurfaceGraphError::AliasedTexture);
    }
    validate_limits(limits)?;
    // No wet cell is a valid frame: there is simply no water to composite.
    if surface.mesh.strips().is_empty() {
        return Ok(RenderGraph::new(extent));
    }
    let plan = plan_frame(&surface, &frame, limits)?;

    let mut graph = RenderGraph::new(extent);
    let color = graph.try_import_texture(
        COLOR_TARGET,
        targets.color.descriptor,
        targets.color.imported,
    )?;
    let depth = graph.try_import_texture(
        DEPTH_TARGET,
        targets.depth.descriptor,
        targets.depth.imported,
    )?;
    let vertex = import_buffer(&mut graph, VERTICES, surface.vertices)?;
    let index = import_buffer(&mut graph, INDICES, surface.indices)?;
    let view_projection = import_buffer(&mut graph, VIEW_PROJECTION, frame.view_projection)?;
    let params = import_buffer(&mut graph, PARAMS, frame.params)?;
    let vertex_size = nonzero(surface.vertices.bytes, VERTICES)?;
    let index_size = nonzero(surface.indices.bytes, INDICES)?;
    let draws = plan.draws;

    graph.try_add_raster_pass(
        WATER_SURFACE_GRAPH_PASS_NAME,
        PassFlags::NEVER_CULL,
        move |builder| {
            let _ = builder.read_uniform(view_projection);
            let _ = builder.read_uniform(params);
            // One vertex buffer and one index buffer for the whole mesh: every
            // strip indexes the same welded lattice, so these binds are frame
            // invariants rather than per-draw state.
            let _ = builder.read_vertex(vertex);
            let _ = builder.read_index(index);
            // Water sits above the terrain that earlier passes already shaded:
            // clearing either attachment here would erase that work instead of
            // compositing onto it.
            let _ = builder.depth_attachment_load(depth, DepthLoadOp::Load);
            let _ = builder.color_attachment_load(color, LoadOp::Load);
            move |commands: &mut ExecuteContext<'_>| {
                commands
                    .set_render_pipeline(stage.pipeline)
                    .set_render_bind_group(0, stage.bind_group, Vec::new());
                let vertex = commands.buffer(vertex);
                let index = commands.buffer(index);
                commands
                    .set_vertex_buffer(0, vertex, 0, Some(vertex_size))
                    .set_index_buffer(index, IndexFormat::Uint32, 0, Some(index_size));
                for range in &draws {
                    commands.draw_indexed(range.clone(), 0, 0..1);
                }
            }
        },
    )?;
    Ok(graph)
}

/// The validated draw set of one frame.
struct FramePlan {
    /// One index range per strip, in strip order.
    draws: Vec<Range<u32>>,
}

/// Validates the extent of the frame.
fn validate_extent(extent: Extent3d) -> Result<(), WaterSurfaceGraphError> {
    if extent.width == 0 || extent.height == 0 || extent.depth_or_array_layers != 1 {
        return Err(WaterSurfaceGraphError::InvalidExtent {
            width: extent.width,
            height: extent.height,
            layers: extent.depth_or_array_layers,
        });
    }
    Ok(())
}

/// Validates one imported attachment.
fn validate_target(
    target: &WaterSurfaceTarget,
    resource: &'static str,
) -> Result<(), WaterSurfaceGraphError> {
    let descriptor = &target.descriptor;
    let invalid = descriptor.dimension != TextureDimension::D2
        || descriptor.mip_level_count == 0
        || !descriptor.usage.contains(TextureUsages::RENDER_ATTACHMENT)
        || target.imported.array_layers != 1
        || target.imported.mip_levels == 0;
    if invalid {
        return Err(WaterSurfaceGraphError::InvalidTarget { resource });
    }
    Ok(())
}

/// Rejects budgets that can never admit a frame.
fn validate_limits(limits: WaterSurfaceGraphLimits) -> Result<(), WaterSurfaceGraphError> {
    if limits.max_draws == 0 {
        return Err(WaterSurfaceGraphError::DegenerateDrawBudget {
            max_draws: limits.max_draws,
        });
    }
    if limits.max_unique_buffers == 0 {
        return Err(WaterSurfaceGraphError::DegenerateBufferBudget {
            max_unique_buffers: limits.max_unique_buffers,
        });
    }
    if limits.max_vertex_bytes == 0 {
        return Err(WaterSurfaceGraphError::DegenerateVertexBudget {
            max_vertex_bytes: limits.max_vertex_bytes,
        });
    }
    if limits.max_strip_bytes == 0 {
        return Err(WaterSurfaceGraphError::DegenerateStripBudget {
            max_strip_bytes: limits.max_strip_bytes,
        });
    }
    Ok(())
}

/// Validates the geometry, its buffers, and all four budgets.
///
/// Returns the draw set only when the frame is admissible; no graph exists yet.
fn plan_frame(
    surface: &WaterSurfaceGeometry<'_>,
    frame: &WaterSurfaceFrame,
    limits: WaterSurfaceGraphLimits,
) -> Result<FramePlan, WaterSurfaceGraphError> {
    let mesh = surface.mesh;
    let indices = mesh.indices();
    let available =
        u32::try_from(indices.len()).map_err(|_| WaterSurfaceGraphError::AllocationFailed)?;
    let required_vertex_bytes = u64::try_from(mesh.vertices().len())
        .map_err(|_| WaterSurfaceGraphError::AllocationFailed)?
        .saturating_mul(WATER_SURFACE_VERTEX_BYTES);
    let required_index_bytes = u64::from(available).saturating_mul(4);

    for (resource, bytes) in [
        (VERTICES, surface.vertices.bytes),
        (INDICES, surface.indices.bytes),
        (VIEW_PROJECTION, frame.view_projection.bytes),
        (PARAMS, frame.params.bytes),
    ] {
        if bytes == 0 {
            return Err(WaterSurfaceGraphError::EmptyBuffer { resource });
        }
    }
    if !surface
        .vertices
        .bytes
        .is_multiple_of(WATER_SURFACE_VERTEX_BYTES)
    {
        return Err(WaterSurfaceGraphError::MisalignedVertexBuffer {
            bytes: surface.vertices.bytes,
        });
    }
    if !surface
        .indices
        .bytes
        .is_multiple_of(WATER_SURFACE_INDEX_BYTES)
    {
        return Err(WaterSurfaceGraphError::MisalignedIndexBuffer {
            bytes: surface.indices.bytes,
        });
    }
    if surface.vertices.bytes < required_vertex_bytes {
        return Err(WaterSurfaceGraphError::BufferSizeMismatch {
            resource: VERTICES,
            buffer_bytes: surface.vertices.bytes,
            required: required_vertex_bytes,
        });
    }
    if surface.indices.bytes < required_index_bytes {
        return Err(WaterSurfaceGraphError::BufferSizeMismatch {
            resource: INDICES,
            buffer_bytes: surface.indices.bytes,
            required: required_index_bytes,
        });
    }

    let strips = mesh.strips();
    let mut draws = Vec::with_capacity(strips.len());
    let mut cursor = 0_u32;
    for (position, strip) in strips.iter().enumerate() {
        let index =
            u32::try_from(position).map_err(|_| WaterSurfaceGraphError::AllocationFailed)?;
        if strip.kind >= WATER_SURFACE_STRIP_KINDS {
            return Err(WaterSurfaceGraphError::StripKindOutOfRange {
                strip: index,
                kind: strip.kind,
            });
        }
        if strip.index_count == 0 {
            return Err(WaterSurfaceGraphError::EmptyIndexRange { strip: index });
        }
        let end = strip.end_index();
        if end > available {
            return Err(WaterSurfaceGraphError::StripOutOfBounds {
                strip: index,
                end,
                available,
            });
        }
        if strip.first_index != cursor {
            return Err(WaterSurfaceGraphError::StripNotContiguous {
                strip: index,
                expected: cursor,
                actual: strip.first_index,
            });
        }
        cursor = end;
        draws.push(strip.first_index..end);
    }
    // A strip list that leaves a tail undrawn would silently drop geometry, so
    // it is refused instead of being "fixed up" with an extra merged draw.
    if cursor != available {
        return Err(WaterSurfaceGraphError::UncoveredIndices {
            covered: cursor,
            available,
        });
    }

    let roles = [
        (VERTICES, surface.vertices.imported.buffer),
        (INDICES, surface.indices.imported.buffer),
        (VIEW_PROJECTION, frame.view_projection.imported.buffer),
        (PARAMS, frame.params.imported.buffer),
    ];
    for (position, (resource, buffer)) in roles.iter().enumerate() {
        if let Some((other, _)) = roles
            .iter()
            .take(position)
            .find(|(_, claimed)| claimed == buffer)
        {
            return Err(WaterSurfaceGraphError::AliasedBuffer { resource, other });
        }
    }

    let draws_required =
        u64::try_from(draws.len()).map_err(|_| WaterSurfaceGraphError::AllocationFailed)?;
    if draws_required > limits.max_draws {
        return Err(WaterSurfaceGraphError::DrawBudgetExceeded {
            draws: draws_required,
            limit: limits.max_draws,
        });
    }
    if WATER_SURFACE_GRAPH_BUFFERS > limits.max_unique_buffers {
        return Err(WaterSurfaceGraphError::UniqueBufferBudgetExceeded {
            buffers: WATER_SURFACE_GRAPH_BUFFERS,
            limit: limits.max_unique_buffers,
        });
    }
    if surface.vertices.bytes > limits.max_vertex_bytes {
        return Err(WaterSurfaceGraphError::VertexBudgetExceeded {
            bytes: surface.vertices.bytes,
            limit: limits.max_vertex_bytes,
        });
    }
    let strip_bytes = draws_required.saturating_mul(WATER_SURFACE_STRIP_BYTES);
    if strip_bytes > limits.max_strip_bytes {
        return Err(WaterSurfaceGraphError::StripBudgetExceeded {
            bytes: strip_bytes,
            limit: limits.max_strip_bytes,
        });
    }
    Ok(FramePlan { draws })
}

/// Imports one buffer into the graph.
fn import_buffer(
    graph: &mut RenderGraph,
    name: &'static str,
    buffer: WaterSurfaceImportedBuffer,
) -> Result<BufferHandle, WaterSurfaceGraphError> {
    // Usage is left empty on purpose: the executable graph unions in every usage
    // implied by the declared accesses, so declaring bits here would only assert
    // something the import cannot verify.
    let handle = graph.try_import_buffer(
        name,
        BufferDesc::new(buffer.bytes, BufferUsages::from_bits_truncate(0)),
        buffer.imported,
    )?;
    Ok(handle)
}

/// Wraps a byte size as the `NonZeroU64` a binding needs.
fn nonzero(bytes: u64, resource: &'static str) -> Result<NonZeroU64, WaterSurfaceGraphError> {
    NonZeroU64::new(bytes).ok_or(WaterSurfaceGraphError::EmptyBuffer { resource })
}
