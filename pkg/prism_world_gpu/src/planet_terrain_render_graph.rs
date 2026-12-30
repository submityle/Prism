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

use core::fmt;
use core::num::NonZeroU64;
use core::ops::Range;
use std::collections::BTreeMap;
use std::vec::Vec;

use prism_render_driver::{
    BindGroupId, BufferId, BufferUsages, DepthLoadOp, Extent3d, IndexFormat, RenderPipelineId,
    TextureDimension, TextureUsages,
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
}

/// Per-frame budgets for one terrain graph declaration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlanetTerrainGraphLimits {
    /// Maximum tiles encoded into the single raster pass. Zero is rejected.
    pub max_draws: usize,
    /// Maximum combined imported buffer bytes (frame uniforms plus tile data).
    pub max_buffer_bytes: u64,
}

impl PlanetTerrainGraphLimits {
    /// Default budget: 4096 tiles and 512 MiB of imported buffers.
    pub const DEFAULT: Self = Self {
        max_draws: 4096,
        max_buffer_bytes: 512 * 1024 * 1024,
    };
}

impl Default for PlanetTerrainGraphLimits {
    fn default() -> Self {
        Self::DEFAULT
    }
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
    /// A tile's range does not start at index zero.
    ///
    /// The cache ABI always draws `0..index_count` with base vertex zero; a
    /// shifted start would need base-vertex handling this contract does not
    /// provide, so it is rejected instead of silently drawing the wrong span.
    UnsupportedIndexStart {
        /// Tile with the shifted range.
        tile: TileKey,
        /// Requested first index.
        start: u32,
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
    AliasedBuffer {
        /// First slot naming the buffer.
        resource: &'static str,
        /// Second slot naming the same buffer.
        other: &'static str,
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
                "planet terrain tile {tile:?} requests index start {start}; the cache ABI only draws from index zero"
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
            Self::BufferBudgetExceeded { bytes, limit } => write!(
                f,
                "planet terrain frame imports {bytes} buffer bytes but the budget is {limit}"
            ),
            Self::DegenerateBudget { max_draws } => write!(
                f,
                "planet terrain draw budget of {max_draws} can never satisfy a visible tile"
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

/// One validated tile draw, reduced to what recording needs.
struct PassDraw {
    vertex: BufferHandle,
    index: BufferHandle,
    vertex_size: NonZeroU64,
    index_size: NonZeroU64,
    indices: Range<u32>,
}

/// Builds the executable terrain graph for one frame.
///
/// The graph contains at most one raster pass. It is returned record-only: the
/// caller must record it with the same RHI device table that owns every
/// imported id and retain the native resources until submission completes.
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
    validate_extent(extent)?;
    validate_target(&targets.color, "colour target")?;
    validate_target(&targets.depth, "depth target")?;
    if targets.color.imported.texture == targets.depth.imported.texture {
        return Err(PlanetTerrainRenderGraphError::AliasedTexture);
    }
    validate_bounds(&frame.bounds)?;
    if limits.max_draws == 0 {
        return Err(PlanetTerrainRenderGraphError::DegenerateBudget {
            max_draws: limits.max_draws,
        });
    }
    if tiles.len() > limits.max_draws {
        return Err(PlanetTerrainRenderGraphError::DrawBudgetExceeded {
            tiles: tiles.len(),
            max_draws: limits.max_draws,
        });
    }
    validate_draws(tiles, &frame, limits)?;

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

    let mut draws = Vec::new();
    draws
        .try_reserve_exact(tiles.len())
        .map_err(|_| PlanetTerrainRenderGraphError::AllocationFailed)?;
    for tile in tiles {
        let vertex = import_buffer(
            &mut graph,
            &mut imported,
            "planet terrain tile vertex buffer",
            tile.vertex,
        )?;
        let index = import_buffer(
            &mut graph,
            &mut imported,
            "planet terrain tile index buffer",
            tile.index,
        )?;
        draws.push(PassDraw {
            vertex,
            index,
            vertex_size: nonzero(tile.vertex.bytes, "tile vertex buffer")?,
            index_size: nonzero(tile.index.bytes, "tile index buffer")?,
            indices: tile.range.indices.clone(),
        });
    }

    graph.try_add_raster_pass(
        "planet terrain tiles",
        PassFlags::NEVER_CULL,
        move |builder| {
            let _ = builder.read_uniform(view_projection);
            let _ = builder.read_uniform(planet);
            for draw in &draws {
                let _ = builder.read_vertex(draw.vertex);
                let _ = builder.read_index(draw.index);
            }
            // Terrain composes into the frame's existing depth: loading retains
            // occlusion recorded by earlier opaque passes instead of clearing it.
            let _ = builder.depth_attachment_load(depth, DepthLoadOp::Load);
            let _ = builder.color_attachment(color);
            move |commands: &mut ExecuteContext<'_>| {
                commands
                    .set_render_pipeline(stage.pipeline)
                    .set_render_bind_group(0, stage.bind_group, Vec::new());
                for draw in &draws {
                    let vertex = commands.buffer(draw.vertex);
                    let index = commands.buffer(draw.index);
                    commands
                        .set_vertex_buffer(0, vertex, 0, Some(draw.vertex_size))
                        .set_index_buffer(index, IndexFormat::Uint32, 0, Some(draw.index_size))
                        .draw_indexed(draw.indices.clone(), 0, 0..1);
                }
            }
        },
    )?;
    Ok(graph)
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

fn validate_extent(extent: Extent3d) -> Result<(), PlanetTerrainRenderGraphError> {
    if extent.width == 0 || extent.height == 0 || extent.depth_or_array_layers != 1 {
        return Err(PlanetTerrainRenderGraphError::InvalidExtent {
            width: extent.width,
            height: extent.height,
            layers: extent.depth_or_array_layers,
        });
    }
    Ok(())
}

fn validate_target(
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

fn validate_bounds(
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

/// Validates every range, identity, and byte budget, returning the frame total.
fn validate_draws(
    tiles: &[PlanetTerrainTileDraw],
    frame: &PlanetTerrainFrame,
    limits: PlanetTerrainGraphLimits,
) -> Result<u64, PlanetTerrainRenderGraphError> {
    let mut total = nonzero(frame.view_projection.bytes, "view-projection uniform")?
        .get()
        .checked_add(nonzero(frame.planet.bytes, "planet uniform")?.get())
        .ok_or(PlanetTerrainRenderGraphError::BufferBudgetExceeded {
            bytes: u64::MAX,
            limit: limits.max_buffer_bytes,
        })?;

    // One owned slot per physical import, so aliasing between slots is caught
    // before any of them is imported into the graph.
    let mut owned = Vec::new();
    owned
        .try_reserve_exact(2 * tiles.len() + 2)
        .map_err(|_| PlanetTerrainRenderGraphError::AllocationFailed)?;
    owned.push((
        "view-projection uniform",
        frame.view_projection.imported.buffer,
    ));
    owned.push(("planet uniform", frame.planet.imported.buffer));

    let mut previous: Option<TileKey> = None;
    for (index, tile) in tiles.iter().enumerate() {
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
        if indices.start != 0 {
            return Err(PlanetTerrainRenderGraphError::UnsupportedIndexStart {
                tile: tile.tile,
                start: indices.start,
            });
        }
        if tile.index.bytes % 4 != 0 {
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

        let vertex = nonzero(tile.vertex.bytes, "tile vertex buffer")?.get();
        let index = nonzero(tile.index.bytes, "tile index buffer")?.get();
        total = total
            .checked_add(vertex)
            .and_then(|sum| sum.checked_add(index))
            .ok_or(PlanetTerrainRenderGraphError::BufferBudgetExceeded {
                bytes: u64::MAX,
                limit: limits.max_buffer_bytes,
            })?;
        owned.push(("tile vertex buffer", tile.vertex.imported.buffer));
        owned.push(("tile index buffer", tile.index.imported.buffer));
    }

    if total > limits.max_buffer_bytes {
        return Err(PlanetTerrainRenderGraphError::BufferBudgetExceeded {
            bytes: total,
            limit: limits.max_buffer_bytes,
        });
    }
    owned.sort_unstable_by_key(|(_, buffer)| *buffer);
    for pair in owned.windows(2) {
        if pair[0].1 == pair[1].1 {
            return Err(PlanetTerrainRenderGraphError::AliasedBuffer {
                resource: pair[0].0,
                other: pair[1].0,
            });
        }
    }
    Ok(total)
}

fn nonzero(
    bytes: u64,
    resource: &'static str,
) -> Result<NonZeroU64, PlanetTerrainRenderGraphError> {
    NonZeroU64::new(bytes).ok_or(PlanetTerrainRenderGraphError::EmptyBuffer { resource })
}

fn import_buffer(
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
