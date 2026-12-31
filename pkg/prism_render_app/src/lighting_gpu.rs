//! GPU execution for the deterministic direct-light and initial GI recipes.

use bytemuck::{bytes_of, cast_slice, Pod, Zeroable};
use prism_ecs::prelude::Resource;
use prism_render_architecture::lighting::contract::{GiCandidateSource, LightingPlan, RecipeId};
use prism_render_architecture::lighting::{
    CompletionProof, GpuSubmissionDomain, GpuTableHandle, GpuTablePayload, IncrementalGpuTable,
    LightSceneHandle, SubmissionProof, UploadPlan,
};
use prism_render_driver::{
    BindGroupDescriptor, BindGroupEntry, BindGroupId, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindGroupLayoutId, BindingResource, BindingType, BufferBindingType,
    BufferDescriptor, BufferId, BufferReadbackRange, BufferUsages, ComputePipelineDescriptor,
    Extent3d, FrameSync, PipelineLayoutDescriptor, RenderDevice, RenderQueue, SamplerBindingType,
    SamplerDescriptor, SamplerId, ShaderModuleDescriptor, ShaderModuleId, ShaderSource, ShaderStages,
    StorageTextureAccess, TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType,
    TextureUsages, TextureViewDescriptor, TextureViewDimension, TextureViewId,
};
use prism_render_runtime::{RenderRuntime, ReplayHandle};
use prism_render_shading::{LobeSampleBudget, LobeSamplingPolicy, ShadingQuality};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use crate::lighting::{
    ExtractedLightingInputs, LightingAreaInput, LightingDirectionalInput, LightingGiCandidateInput,
    LightingPunctualInput, LightingSurfaceInput, NativeStylizedParams,
};
use crate::lighting_trace_gpu::{GiViewKey, TracePreparationError, MAX_HOST_TRACE_RAYS};
use crate::material::DEFAULT_TEXTURE_HEAP_CAPACITY as MATERIAL_TEXTURE_HEAP_CAPACITY;
use crate::target::RenderTarget;

impl GpuTablePayload for LightingDirectionalInput {
    fn neutral() -> Self {
        Self::default()
    }
}

impl GpuTablePayload for LightingPunctualInput {
    fn neutral() -> Self {
        Self::default()
    }
}

impl GpuTablePayload for LightingAreaInput {
    fn neutral() -> Self {
        Self::default()
    }
}

const MAX_DIRECTIONALS: usize = 1024;
const MAX_PUNCTUALS: usize = 1024;
const MAX_AREAS: usize = 1024;
/// The render runtime currently exposes one ordered submission stream.
/// Device recovery is separated by `device_generation`; this logical id keeps
/// the stable-table contract ready for additional queues without accepting a
/// proof from another stream by accident.
pub(crate) const LIGHTING_QUEUE_DOMAIN: u64 = 0;
pub(crate) const GI_CANDIDATES_PER_SURFACE: usize = 64;
pub(crate) const MAX_LIGHTING_SURFACES: usize = 1024;
/// Largest number of GI surface slots one view may publish.
///
/// A GI slot is one *shading receiver*, not one material: with the per-material
/// mapping it is a material slot ([`MAX_LIGHTING_SURFACES`]), and with the
/// screen-cell mapping it is a cell of [`GiCellGrid`]. The two capacities are
/// deliberately separate. A material table is bounded by how many distinct
/// material surfaces the plan admits (1024, an admission decision), while a cell
/// table is bounded by what the trace can afford: every cell owns
/// [`GI_MAX_RAYS_PER_CELL`] rays out of [`MAX_HOST_TRACE_RAYS`], so the real
/// ceiling is `cell_budget` and [`GiCellGrid::for_extent`] never exceeds it.
pub(crate) const MAX_GI_SURFACES: usize = MAX_GI_CELLS;
pub(crate) const INVALID_LIGHTING_SURFACE_INDEX: u32 = u32::MAX;
const WORKGROUP_SIZE: u32 = 64;
/// X dimension of the per-target screen-space composite workgroup.
pub(crate) const COMPOSITE_WORKGROUP_X: u32 = 8;
/// Y dimension of the per-target screen-space composite workgroup.
pub(crate) const COMPOSITE_WORKGROUP_Y: u32 = 8;
/// The required formats for world-position components.
pub(crate) const COMPOSITE_POSITION_X_FORMAT: TextureFormat = TextureFormat::R32Float;
pub(crate) const COMPOSITE_POSITION_Y_FORMAT: TextureFormat = TextureFormat::R32Float;
pub(crate) const COMPOSITE_POSITION_Z_FORMAT: TextureFormat = TextureFormat::R32Float;
/// Binary16 world normal in RGB; alpha is binary opaque coverage (clear to 0,
/// raster writes 1), not material opacity or a world-position component.
pub(crate) const COMPOSITE_NORMAL_FORMAT: TextureFormat = TextureFormat::Rgba16Float;
/// Linear shader albedo is encoded to sRGB8 on attachment writes and decoded
/// back to linear by textureLoad in the composite. RGB is clamped to [0, 1]
/// and quantized, not binary16/HDR-preserving; alpha is linear UNORM8 and is
/// independent of coverage. This stores 4 bytes/texel but costs 8 WebGPU
/// color-attachment bytes/sample, just like Rgba16Float.
pub(crate) const COMPOSITE_ALBEDO_FORMAT: TextureFormat = TextureFormat::Rgba8UnormSrgb;
/// The required format for the surface-id GBuffer view.
pub(crate) const COMPOSITE_SURFACE_ID_FORMAT: TextureFormat = TextureFormat::R32Uint;
/// Edge of one forward+ light-cull tile in pixels.
///
/// The cull pass, the composite's tile lookup and the CPU oracle all read this
/// one constant, and the WGSL mirror is emitted by [`light_cull_common_wgsl`]
/// from it, so the tile a light is culled in and the tile the composite looks up
/// can never disagree.
pub(crate) const LIGHT_CULL_TILE: u32 = 16;
/// Largest number of light tokens one tile may list.
///
/// Punctual and area lights share this one budget (directional lights never take
/// a token, see [`LIGHT_CULL_TABLE_PUNCTUAL`]). The cap bounds the composite's
/// per-pixel loop and the tile-list size. It is *not* a truncation budget: a
/// tile that would need more entries than this stores [`LIGHT_CULL_TILE_FULL`]
/// and the composite keeps its untouched loops over every punctual and every
/// area, so overflow can never drop a light.
pub(crate) const LIGHT_CULL_TOKEN_CAP: u32 = 64;
/// Token tag for a directional light.
///
/// Directional lights are never written into a tile record: their illuminance
/// has no range, so every tile on screen would list them and the tag would only
/// spend budget that the ranged tables need. The composite therefore keeps its
/// full directional loop and the tag stays reserved; it exists so the record is
/// self-describing and a future ranged variant can claim it.
pub(crate) const LIGHT_CULL_TABLE_DIRECTIONAL: u32 = 0;
/// Token tag for an entry of `LightTables::punctuals`.
pub(crate) const LIGHT_CULL_TABLE_PUNCTUAL: u32 = 1;
/// Token tag for an entry of `LightTables::areas`.
pub(crate) const LIGHT_CULL_TABLE_AREA: u32 = 2;
/// Bit position of a token's table tag; the low bits carry the table index.
pub(crate) const LIGHT_CULL_TOKEN_SHIFT: u32 = 30;
/// Mask of a token's table index (`MAX_PUNCTUALS` and `MAX_AREAS` are 1024).
pub(crate) const LIGHT_CULL_TOKEN_INDEX_MASK: u32 = 0x3ff;
/// Illuminance bound below which an area light is dropped from a tile.
///
/// An area light has no range and no window, so its inverse-square falloff never
/// reaches an analytic zero; dropping one is only sound against an explicit
/// budget. The cull pass computes `luminance(radiance) * measure / d^2` with `d`
/// the gap between the tile box and the light's bounds, which bounds the sum of
/// the composite's four sub-samples (each `radiance * measure * 0.25 *
/// source_cosine / d^2`, with both `source_cosine` and the visibility clamp at
/// most one), and it drops the light only when even that bound is below this
/// value.
///
/// `1e-5` is four orders of magnitude under the `1e-1`-scale HDR values a lit
/// pixel carries and below one unit in the last place of `rgba16float` at `1.0`
/// (`2^-11 = 4.88e-4`), so a dropped light cannot move a representable channel
/// by even one representable step unless a pixel is itself below `~1e-2`. It is
/// larger than the punctual budget ([`LIGHT_CULL_MIN_ILLUMINANCE`] = `1e-8`)
/// because a bounded area light is described by a box and an area measure rather
/// than by an exact range cutoff, and the bound has more slack to absorb.
pub(crate) const LIGHT_CULL_AREA_EPSILON: f32 = 1.0e-5;
/// Words reserved per tile: one count word plus [`LIGHT_CULL_TOKEN_CAP`] tokens.
pub(crate) const LIGHT_CULL_TILE_STRIDE: u32 = LIGHT_CULL_TOKEN_CAP + 1;
/// Physical row width of the flat tile-index texture.
///
/// A 4K frame is `240 * 135 = 32400` tiles, i.e. `32400 * 65 = 2106000` words.
/// Spreading them over a row of this width keeps the texture inside the 8192
/// texel floor that [`prism_render_driver::Limits::baseline`] guarantees, and
/// inside the 16384 texels an Apple-class adapter reports.
pub(crate) const LIGHT_CULL_TEX_WIDTH: u32 = 4096;
/// Byte size of the cull pass's overflow counter (one `atomic<u32>`).
pub(crate) const LIGHT_CULL_OVERFLOW_BYTES: u64 = 4;
/// Count-word sentinel meaning "this tile keeps the full light loops".
///
/// Written when the tile cannot be bounded (a non-finite position) or when more
/// lights reach the tile than [`LIGHT_CULL_TOKEN_CAP`] can list. Both cases keep
/// every punctual and every area light, so the sentinel is the conservative
/// answer, never a truncation.
pub(crate) const LIGHT_CULL_TILE_FULL: u32 = u32::MAX;
/// Relative margin added to a punctual's range before a tile trusts the
/// analytic zero of `punctual_attenuation`.
///
/// The tile bound is the distance to the tile box, which is computed from the
/// same `f32` positions the per-pixel distance uses, but not necessarily with
/// the same rounding. Inflating the range by this margin keeps a light that is
/// *analytically* exactly at the cutoff in the list.
pub(crate) const LIGHT_CULL_RANGE_MARGIN: f32 = 1.0e-3;
/// Absolute margin (in squared metres) added on top of the range margin.
pub(crate) const LIGHT_CULL_RANGE_EPSILON: f32 = 1.0e-6;
/// A punctual whose illuminance upper bound over a tile is below this is culled.
///
/// `punctual_attenuation` returns `intensity / max(d^2, 1e-4)` times factors that
/// are all at most one (range window, spot cone, visibility clamp), so this is a
/// true upper bound of the illuminance the light can add to any pixel of the
/// tile. `1e-8` leaves two orders of magnitude of headroom over the `1e-6`
/// contribution the CPU consistency test proves.
pub(crate) const LIGHT_CULL_MIN_ILLUMINANCE: f32 = 1.0e-8;
/// Rec. 709 luminance weights, matched by the WGSL mirror.
pub(crate) const LIGHT_CULL_LUMINANCE: [f32; 3] = [0.2126, 0.7152, 0.0722];
/// WebGPU read-write storage formats are limited to the `r32*` family; `r32uint`
/// is the one a tile list needs and needs no optional feature.
pub(crate) const LIGHT_CULL_TILE_FORMAT: TextureFormat = TextureFormat::R32Uint;

/// The canonical per-pixel UV/footprint/tangent-angle surface input.
pub(crate) const COMPOSITE_SURFACE_DATA_FORMAT: TextureFormat = TextureFormat::Rgba16Float;
/// The scene-linear HDR format written by the composite.
pub(crate) const COMPOSITE_HDR_FORMAT: TextureFormat = TextureFormat::Rgba16Float;
/// Bytes of one GI radiance slot (`vec4<f32>`).
pub(crate) const GI_OUTPUT_SLOT_BYTES: u64 = core::mem::size_of::<[f32; 4]>() as u64;
pub(crate) const OUTPUT_BYTES: u64 = (MAX_GI_SURFACES as u64) * GI_OUTPUT_SLOT_BYTES;
/// Bytes of one GI temporal history slot.
///
/// The layout mirrors `GI_TEMPORAL_BLEND_WGSL`'s `HistorySlot`: accumulated
/// radiance, the stable surface identity the radiance belongs to (low and high
/// words), the number of frames already accumulated, and a validity flag. The
/// explicit flag matters because an all-zero slot would otherwise claim the
/// identity `0`, which a real surface can have.
pub(crate) const GI_HISTORY_SLOT_BYTES: u64 = 32;
/// Bytes of one view's whole GI history (one slot per lighting surface).
pub(crate) const GI_HISTORY_BYTES: u64 = (MAX_GI_SURFACES as u64) * GI_HISTORY_SLOT_BYTES;
/// Bytes of the temporal blend parameters.
pub(crate) const GI_TEMPORAL_PARAM_BYTES: u64 = 16;
/// Largest number of GI screen cells one view may plan.
///
/// One cell owns one GI radiance slot, so a planned grid must stay inside the
/// index space the shaders compute with. It is a ceiling, not the working bound:
/// [`GiCellGrid::for_extent`] sizes the grid from the trace budget first (8K
/// plans 167x94 = 15,698 cells, 4K the same), and a grid that would exceed this
/// ceiling enlarges `cell_size` instead of truncating cells.
pub(crate) const MAX_GI_CELLS: usize = 65_536;
/// Rays one admitted GI cell traces per frame.
///
/// The cell grid is sized from the host trace budget, not the other way round:
/// [`MAX_HOST_TRACE_RAYS`] stays at 65,536 and the grid is coarsened until
/// `cell_count * GI_MAX_RAYS_PER_CELL` fits it, so 1080p admits 14,400 cells at
/// 4 rays each (57,600 rays) and never re-plans the trace budget downward.
pub(crate) const GI_MAX_RAYS_PER_CELL: u32 = 4;
/// Cell index meaning "this pixel was not admitted to a GI cell".
pub(crate) const GI_CELL_INVALID: u32 = u32::MAX;
/// `vec4<f32>` words per cell record: position, normal, albedo.
///
/// Three 16-byte words keep every field naturally aligned inside the WGSL
/// `array<vec4<f32>>` the cell pass writes, so a record can be read back as a
/// plain byte slice without a packing round-trip. Ambient is deliberately not a
/// fourth word: it is per-cell *lighting*, not a surface attribute, and the
/// consumer fills it when it builds a [`LightingSurfaceInput`].
pub(crate) const GI_CELL_RECORD_WORDS: usize = 3;
/// Bytes of one cell record ([`GI_CELL_RECORD_WORDS`] `vec4<f32>`s).
pub(crate) const GI_CELL_RECORD_BYTES: u64 = (GI_CELL_RECORD_WORDS * 16) as u64;
/// Byte offset of the albedo word inside one cell record.
pub(crate) const GI_CELL_ALBEDO_OFFSET: u64 = 32;
/// Byte offset of the validity flag, the `w` lane of the position word.
pub(crate) const GI_CELL_VALID_OFFSET: u64 = 12;
/// X dimension of the cell-build workgroup.
///
/// One invocation owns one whole cell, so the extent of the dispatch is
/// `cell_count` and not the target's texel count: a 1080p frame dispatches
/// `ceil(14_400 / 64) = 225` workgroups, and the pass never visits a texel that
/// is not a cell centre.
pub(crate) const GI_CELL_WORKGROUP_X: u32 = 64;

/// The screen-cell grid that maps a target pixel to a GI slot.
///
/// The GI slot of a pixel is `(y / cell_size) * cells_x + (x / cell_size)`, a
/// pure function of the pixel and this record. That is what replaces "one GI
/// slot per material": the mapping costs no pixel-to-slot texture, no extra
/// predicate texture and no extra binding — it rides the existing `params`
/// uniform as its `gi` word (`[cells_x, cells_y, cell_count, cell_size]`).
///
/// `cell_count` is the *planned* number of cells (`cells_x * cells_y`). Whether
/// the shader may hand out cell slots at all is a separate, single word:
/// `params.gi.z == 0` keeps the untouched per-material mapping, so a planned
/// grid never changes a frame by itself.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct GiCellGrid {
    /// Cells across the target width.
    pub cells_x: u32,
    /// Cells down the target height.
    pub cells_y: u32,
    /// Edge of one cell in target pixels.
    pub cell_size: u32,
    /// Planned cell count (`cells_x * cells_y`), the cell index exclusive bound.
    pub cell_count: u32,
}

impl GiCellGrid {
    /// A grid that admits no cells (zero extent, or a pass with no target).
    pub(crate) const NONE: Self = Self {
        cells_x: 0,
        cells_y: 0,
        cell_size: 0,
        cell_count: 0,
    };

    /// Plans the cell grid for one target extent.
    ///
    /// `cell_size` starts at the smallest edge whose *area* fits
    /// `MAX_HOST_TRACE_RAYS / GI_MAX_RAYS_PER_CELL` cells (one trace budget per
    /// frame) and is enlarged until the ceil-rounded grid really fits it. The
    /// second step is not cosmetic: `ceil(w/k) * ceil(h/k)` can overshoot the
    /// area bound by up to a row plus a column, which is exactly what happens at
    /// 1440p (171x96 = 16,416 cells at `k = 15`), so honouring the trace budget
    /// costs one more pixel of edge there (160x90 at `k = 16`). The remainder row
    /// and column of a non-dividing grid are absorbed by the `cell < cell_count`
    /// admission test rather than by a partial cell.
    pub(crate) fn for_extent(width: u32, height: u32) -> Self {
        if width == 0 || height == 0 {
            return Self::NONE;
        }
        let texels = u64::from(width) * u64::from(height);
        let cell_budget =
            ((MAX_HOST_TRACE_RAYS / GI_MAX_RAYS_PER_CELL as usize) as u64).min(MAX_GI_CELLS as u64);
        let mut cell_size = cell_edge_for(div_ceil_u64(texels, cell_budget));
        loop {
            let cells_x = div_ceil_u32(width, cell_size);
            let cells_y = div_ceil_u32(height, cell_size);
            if u64::from(cells_x) * u64::from(cells_y) <= cell_budget {
                return Self {
                    cells_x,
                    cells_y,
                    cell_size,
                    cell_count: cells_x * cells_y,
                };
            }
            cell_size += 1;
        }
    }

    /// The GI slot a target pixel owns under this grid, or [`GI_CELL_INVALID`].
    ///
    /// This is the CPU mirror of `gi_cell_for_pixel` in
    /// `shaders/surface_identity.wesl`; the two must agree word for word, which
    /// is why the remainder row/column is rejected here by the same
    /// `cell < cell_count` test the shader runs instead of by a separate extent
    /// comparison.
    pub(crate) fn cell_index(self, x: u32, y: u32, width: u32, height: u32) -> u32 {
        if self.cell_size == 0 || self.cell_count == 0 || x >= width || y >= height {
            return GI_CELL_INVALID;
        }
        let cell = (y / self.cell_size) * self.cells_x + (x / self.cell_size);
        if cell >= self.cell_count {
            return GI_CELL_INVALID;
        }
        cell
    }
}

/// Bytes one grid's cell-record buffer needs.
pub(crate) fn gi_cell_bytes(grid: GiCellGrid) -> u64 {
    u64::from(grid.cell_count) * GI_CELL_RECORD_BYTES
}

/// Per-world opt-in for screen-cell GI receivers.
///
/// Inserted by [`PrismRenderPlugin::with_gi_cells`](crate::PrismRenderPlugin::with_gi_cells)
/// and absent otherwise, so a world that never asked for cells cannot reach the
/// cell route by accident — the resource *is* the switch, and its absence is
/// what makes the default frame byte-for-byte the frame it was before.
#[derive(Clone, Copy, Debug, Default, Resource)]
pub struct GiCellOptIn(pub bool);

/// Decides from the published `params.gi` word whether cells are admitted.
///
/// This is the single admission read the publisher (`prepare`, which writes the
/// word) and every dispatcher share, in the shape of [`light_cull_active`]:
/// word `2` is `0` on every frame that keeps the untouched per-material GI
/// mapping, and a frame with no admitted cell must not dispatch the build pass
/// at all. A word that does not describe a complete grid — a cell count that is
/// not `cells_x * cells_y`, an edge of zero, or more cells than
/// [`MAX_GI_CELLS`] — is refused here rather than in the shader, so a
/// half-published plan can never build a partial table.
pub(crate) fn gi_cell_admission(words: [u32; 4]) -> Option<GiCellGrid> {
    let [cells_x, cells_y, cell_count, cell_size] = words;
    if cells_x == 0 || cells_y == 0 || cell_size == 0 || cell_count == 0 {
        return None;
    }
    if u64::from(cells_x) * u64::from(cells_y) != u64::from(cell_count) {
        return None;
    }
    if cell_count as usize > MAX_GI_CELLS {
        return None;
    }
    Some(GiCellGrid {
        cells_x,
        cells_y,
        cell_size,
        cell_count,
    })
}

/// Re-runs the published admission rule over an already-built grid.
///
/// A dispatcher holds the grid, not the word it was published from, so this is
/// the same check in the shape its caller has. Keeping one implementation is
/// what stops the publisher and the dispatcher from disagreeing.
fn gi_cell_grid_admission(grid: GiCellGrid) -> Option<GiCellGrid> {
    gi_cell_admission([grid.cells_x, grid.cells_y, grid.cell_count, grid.cell_size])
}

/// The texel one cell samples: its centre, clamped into the target.
///
/// This is the CPU mirror of the shader's `gi_cell_center_pixel`, and the order
/// matters: the centre is `cell_origin + cell_size / 2` and *then* clamped to
/// `extent - 1`. A remainder column is narrower than `cell_size` (a 900px wide
/// target at `cell_size = 8` has a 4px last column), so its mathematical centre
/// addresses a texel that no pixel maps to; clamping keeps the sample inside the
/// cell instead of reading whatever the next row starts with.
pub(crate) fn gi_cell_center_texel(
    cell: u32,
    grid: GiCellGrid,
    width: u32,
    height: u32,
) -> Option<(u32, u32)> {
    if grid.cells_x == 0 || grid.cell_size == 0 || width == 0 || height == 0 {
        return None;
    }
    let origin_x = (cell % grid.cells_x) * grid.cell_size;
    let origin_y = (cell / grid.cells_x) * grid.cell_size;
    let center_x = origin_x + grid.cell_size / 2;
    let center_y = origin_y + grid.cell_size / 2;
    Some((center_x.min(width - 1), center_y.min(height - 1)))
}

/// Largest distance, in metres, between a neighbour's centre and the receiver's
/// own tangent plane.
///
/// Mirrors `GI_BILATERAL_PLANE_METRES` in [`GI_BILATERAL_WGSL`]. The gate is a
/// hard one: a neighbour on the far side of a silhouette carries no transport
/// for this pixel, so its weight is exactly zero and no amount of bilinear
/// fraction can leak light across the edge.
///
/// The distance is measured *against the receiver's normal*, not against an axis.
/// A world-axis difference (`|Δz| <= 0.05`) reads as a depth gate but is really
/// an "is this the same plane at the same height" test: on a 45° slope, or on a
/// wall, two centres one cell apart are more than 5 cm apart along `z` while
/// lying exactly on the receiver's plane, so an axis test rejects every
/// neighbour and the cell squares survive on precisely the geometry that shows
/// them best. The plane distance is orientation-free: coplanar neighbours are at
/// distance zero whatever the surface faces, while a real step stays out of
/// plane and is still refused.
pub(crate) const GI_BILATERAL_PLANE_METRES: f32 = 0.05;

/// How many cell widths a neighbour may be from the receiver *within* its
/// tangent plane.
///
/// The plane distance alone cannot tell a neighbouring cell from a piece of the
/// same plane that happens to be far away (the same wall on the other side of a
/// window, a shelf at the same height); the two are coplanar by construction.
/// The cell grid bounds that: a tap is at most 1.5 cells away in *screen* space,
/// so anything much further than a couple of cell widths on the surface is not
/// the neighbour the bilinear weights were built for.
///
/// Expressed in cell widths rather than metres so it scales with the projection:
/// one pixel's world size is measured from the G-buffer at shade time. `2.5` is
/// the 1.5-cell worst case plus a margin for a slanted surface whose world
/// footprint is under-measured.
///
/// Mirrors `GI_BILATERAL_TANGENT_CELLS` in [`GI_BILATERAL_WGSL`].
pub(crate) const GI_BILATERAL_TANGENT_CELLS: f32 = 2.5;

/// Smallest normal agreement, as a cosine, that still lets a neighbour
/// contribute. `cos(30°)`: two surfaces more than 30° apart are treated as
/// different surfaces, not as one bent one.
///
/// Mirrors `GI_BILATERAL_NORMAL_COS` in [`LIGHTING_COMPOSITE_WGSL`].
pub(crate) const GI_BILATERAL_NORMAL_COS: f32 = 0.866_025_4;

/// One neighbour cell as the bilateral gate sees it: the surface sample at the
/// cell's centre texel, which is the point that cell's radiance was traced
/// from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GiBilateralTap {
    /// World-space position of the cell's centre texel.
    pub position: [f32; 3],
    /// World-space normal of the cell's centre texel.
    pub normal: [f32; 3],
    /// Whether the centre texel carried a surface at all.
    ///
    /// An uncovered centre has no geometry to gate against, so it contributes
    /// nothing: the cell's radiance was traced from a background point and is
    /// not this pixel's transport. Dropping it is what stops a thin foreground
    /// object from losing its GI to a background cell centre.
    pub covered: bool,
}

/// The four cells a pixel's GI upsample reads, in
/// `[(i0,j0), (i1,j0), (i0,j1), (i1,j1)]` order.
///
/// CPU mirror of the index arithmetic in `composite_gi_bilateral`: bilinear in
/// cell space, with the *unclamped* floor used for the fraction so the
/// interpolant still reaches each cell's centre exactly, and the two indices
/// clamped to the grid so the border cells replicate instead of falling off.
pub(crate) fn gi_bilateral_taps(pixel: [u32; 2], grid: GiCellGrid) -> [u32; 4] {
    if grid.cells_x == 0 || grid.cells_y == 0 || grid.cell_size == 0 {
        return [0; 4];
    }
    let cell_size = grid.cell_size as f32;
    let last = [grid.cells_x - 1, grid.cells_y - 1];
    let mut index = [[0u32; 2]; 2];
    for axis in 0..2 {
        let local = (pixel[axis] as f32 + 0.5) / cell_size - 0.5;
        // The fraction keeps the *unclamped* floor, so the interpolant still
        // reaches each cell's centre; only the two indices are clamped, which
        // makes the border cells replicate.
        let base = local.floor();
        let last = i64::from(last[axis]);
        let base = base as i64;
        index[axis][0] = u32::try_from(base.clamp(0, last)).unwrap_or(0);
        index[axis][1] = u32::try_from((base + 1).clamp(0, last)).unwrap_or(0);
    }
    let [i0, i1] = index[0];
    let [j0, j1] = index[1];
    let cells_x = grid.cells_x;
    [
        j0 * cells_x + i0,
        j0 * cells_x + i1,
        j1 * cells_x + i0,
        j1 * cells_x + i1,
    ]
}

/// Largest tangential offset, in metres, that a neighbour may have.
///
/// `world_per_pixel` is the world-space size of one pixel on the receiver's own
/// surface, so `cell_size * world_per_pixel` is the cell's width in metres.
///
/// `None` means "not measurable": the shader reports `0.0` when both G-buffer
/// probes that measure one pixel land on background. The cap is then *not
/// applied*, because a bound that cannot be measured must not be the reason
/// every neighbour is rejected — the plane and normal gates still decide.
pub(crate) fn gi_bilateral_tangent_limit(cell_size: u32, world_per_pixel: f32) -> Option<f32> {
    if cell_size > 0 && world_per_pixel.is_finite() && world_per_pixel > 0.0 {
        Some(GI_BILATERAL_TANGENT_CELLS * cell_size as f32 * world_per_pixel)
    } else {
        None
    }
}

/// The four unnormalised bilateral weights for one pixel, in the tap order
/// [`gi_bilateral_taps`] returns.
///
/// CPU mirror of `composite_gi_bilateral`: `w = bilinear_weight * gate`, where
/// the gate is `0` unless the neighbour is covered, within
/// [`GI_BILATERAL_PLANE_METRES`] of the receiver's tangent plane, within
/// [`gi_bilateral_tangent_limit`] inside that plane, and within
/// [`GI_BILATERAL_NORMAL_COS`].
///
/// Every gate test is a *positive* comparison, so a NaN in the GBuffer closes
/// the gate instead of slipping through it: `NaN <= limit` and `NaN >= limit`
/// are both false.
pub(crate) fn gi_bilateral_weights(
    pixel: [u32; 2],
    grid: GiCellGrid,
    pixel_position: [f32; 3],
    pixel_normal: [f32; 3],
    world_per_pixel: f32,
    taps: [GiBilateralTap; 4],
) -> [f32; 4] {
    if grid.cells_x == 0 || grid.cells_y == 0 || grid.cell_size == 0 {
        return [0.0; 4];
    }
    let mut weights = [0.0f32; 4];
    let pixel_orientation_is_finite = pixel_position.iter().all(|value| value.is_finite())
        && pixel_normal.iter().all(|value| value.is_finite());
    let Some(pixel_normal) = normalize3(pixel_normal) else {
        return weights;
    };
    if !pixel_orientation_is_finite {
        return weights;
    }
    let cell_size = grid.cell_size as f32;
    let mut fraction = [0.0f32; 2];
    for axis in 0..2 {
        let local = (pixel[axis] as f32 + 0.5) / cell_size - 0.5;
        fraction[axis] = local - local.floor();
    }
    let [fx, fy] = fraction;
    let bilinear = [
        (1.0 - fx) * (1.0 - fy),
        fx * (1.0 - fy),
        (1.0 - fx) * fy,
        fx * fy,
    ];
    for ((weight, tap), bilinear) in weights.iter_mut().zip(taps.iter()).zip(bilinear.iter()) {
        if !tap.covered {
            continue;
        }
        // A tap with no finite position cannot be placed on either side of the
        // receiver's plane, so it is not a neighbour.
        if !tap.position.iter().all(|value| value.is_finite()) {
            continue;
        }
        let offset = [
            tap.position[0] - pixel_position[0],
            tap.position[1] - pixel_position[1],
            tap.position[2] - pixel_position[2],
        ];
        // Signed distance to the receiver's tangent plane: orientation-free, so a
        // slope does not look like a step.
        let plane =
            offset[0] * pixel_normal[0] + offset[1] * pixel_normal[1] + offset[2] * pixel_normal[2];
        if !(plane.abs() <= GI_BILATERAL_PLANE_METRES) {
            continue;
        }
        // Where the neighbour sits *inside* the plane, so a coplanar surface far
        // away is not mistaken for the next cell over.
        let tangential = [
            offset[0] - plane * pixel_normal[0],
            offset[1] - plane * pixel_normal[1],
            offset[2] - plane * pixel_normal[2],
        ];
        let tangential = (tangential[0] * tangential[0]
            + tangential[1] * tangential[1]
            + tangential[2] * tangential[2])
            .sqrt();
        if let Some(limit) = gi_bilateral_tangent_limit(grid.cell_size, world_per_pixel) {
            if !(tangential <= limit) {
                continue;
            }
        }
        if !tangential.is_finite() {
            continue;
        }
        let Some(neighbour) = normalize3(tap.normal) else {
            continue;
        };
        let cosine = pixel_normal[0] * neighbour[0]
            + pixel_normal[1] * neighbour[1]
            + pixel_normal[2] * neighbour[2];
        if !(cosine >= GI_BILATERAL_NORMAL_COS) {
            continue;
        }
        *weight = *bilinear;
    }
    weights
}

/// Normalizes a three-component direction, or `None` when it is degenerate or
/// not finite. A missing normal closes the gate instead of guessing an axis.
fn normalize3(value: [f32; 3]) -> Option<[f32; 3]> {
    let length_squared = value[0] * value[0] + value[1] * value[1] + value[2] * value[2];
    if !length_squared.is_finite() || length_squared <= 1.0e-24 {
        return None;
    }
    let inverse = 1.0 / length_squared.sqrt();
    Some([value[0] * inverse, value[1] * inverse, value[2] * inverse])
}

/// Normalizes the four weights and blends the four radiances.
///
/// `None` means "no neighbour survived the gate", and the caller must fall back
/// to the cell read it would have made before the upsample existed. That
/// fallback is what keeps a pixel with no valid neighbour exactly as bright as
/// it was, instead of darkening it toward zero.
pub(crate) fn gi_bilateral_resolve(
    weights: [f32; 4],
    radiances: [[f32; 3]; 4],
) -> Option<[f32; 3]> {
    let sum = weights.iter().sum::<f32>();
    if !(sum > 0.0) || !sum.is_finite() {
        return None;
    }
    let mut resolved = [0.0f32; 3];
    for axis in 0..3 {
        let mut accumulated = 0.0f32;
        for (weight, radiance) in weights.iter().zip(radiances.iter()) {
            accumulated += weight * radiance[axis];
        }
        resolved[axis] = accumulated / sum;
    }
    if resolved.iter().all(|value| value.is_finite()) {
        Some(resolved)
    } else {
        None
    }
}

/// Switches the GI spatial filter on for a world that carries this resource.
///
/// The resource is the switch, exactly like [`GiCellOptIn`]: it is inserted only
/// by [`crate::PrismRenderPlugin::with_gi_denoise`], so a default world can
/// neither reach the dispatch nor bind the filtered buffer, and the frame it
/// records is bit-for-bit the frame it recorded before the pass existed.
#[derive(Clone, Copy, Debug, Default, Resource)]
pub struct GiDenoiseOptIn(pub bool);

/// Number of à-trous levels the GI spatial filter runs.
///
/// Three levels at strides 1, 2 and 4 cells cover a 9x9-cell footprint with
/// 24 neighbour reads per cell instead of the 80 a single 9x9 pass would cost,
/// and each level's 3x3 kernel stays inside one wavefront-sized dispatch.
pub(crate) const GI_DENOISE_LEVELS: usize = 3;

/// Cell stride of one à-trous level: level `l` reads neighbours `2^l` cells out.
///
/// Expressed in *cells*, not pixels, because the filter's unit of work is the
/// published cell: one cell is one receiver with one traced radiance, whatever
/// `cell_size` the frame planned.
pub(crate) const fn gi_denoise_stride(level: usize) -> u32 {
    if level < u32::BITS as usize {
        1u32 << level
    } else {
        0
    }
}

/// Largest signed distance, in metres, from a neighbour's centre to the
/// receiver's own tangent plane.
///
/// Mirrors `GI_DENOISE_PLANE_METRES` in [`GI_DENOISE_WGSL`]. The distance is
/// measured against the receiver's *normal*, not against a world axis: §25.3 of
/// `docs/prism_native_lighting_m1_implementation_status_zh.md` records what an
/// axis difference costs on a 45° surface, where two centres one cell apart are
/// more than 5 cm apart along `z` while lying exactly on the same plane. An
/// orientation-free measure keeps a slope from looking like a step, while a real
/// step still leaves the plane and is refused.
pub(crate) const GI_DENOISE_PLANE_METRES: f32 = 0.05;

/// Smallest normal agreement, as a cosine, that still lets a neighbour filter
/// into the receiver.
///
/// `cos(25.84°)`: two centres whose normals differ by more than that are
/// different surfaces meeting at a crease, and averaging across the crease is
/// exactly the bleed the filter must not do. Mirrors `GI_DENOISE_NORMAL_COS` in
/// [`GI_DENOISE_WGSL`].
pub(crate) const GI_DENOISE_NORMAL_COS: f32 = 0.9;

/// Sharpening exponent of the normal weight.
///
/// The hard cosine gate already refuses a crease; the exponent shapes what
/// survives it, so a slightly bent surface contributes less than a coplanar one
/// without ever being cut off.
pub(crate) const GI_DENOISE_NORMAL_POWER: f32 = 16.0;

/// Relative tolerance of the plane weight: `sigma = scale * max(1, |p|)`.
///
/// The falloff is scaled by the receiver's distance from the eye so the filter
/// does not become a projectively varying blur: the same 2 cm of out-of-plane
/// offset is a small deviation on a wall 20 m away and a large one 40 cm from the
/// near plane. The `max(1, ..)` floor is what keeps that from collapsing to zero
/// for geometry inside the unit sphere, where `|p|` says nothing useful about
/// how much a metre is worth.
pub(crate) const GI_DENOISE_PLANE_SIGMA_SCALE: f32 = 0.02;

/// Workgroup size of the denoise dispatch: one invocation per cell.
///
/// Matches [`GI_CELL_WORKGROUP_X`] and [`WORKGROUP_SIZE`] so a cell index means
/// the same thing in the build, the trace and the filter.
pub(crate) const GI_DENOISE_WORKGROUP_X: u32 = 64;

/// Bytes of one level's parameter record: `counts` and `gates`, two `vec4`s.
pub(crate) const GI_DENOISE_PARAM_BYTES: u64 = 32;

/// One neighbour cell as the à-trous gate sees it.
///
/// Field-for-field the same shape as [`GiBilateralTap`] (the composite's tap),
/// because the two filters must agree on what "the same surface" means: the
/// upsample gates a screen pixel against four cell centres, the denoise gates a
/// cell centre against nine, and a neighbour either passes both or neither.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GiDenoiseTap {
    /// World-space position of the cell's centre texel.
    pub position: [f32; 3],
    /// World-space normal of the cell's centre texel.
    pub normal: [f32; 3],
    /// Whether the cell published a covered receiver.
    ///
    /// An uncovered cell carries no geometry to gate against and no transport of
    /// its own, so it neither contributes radiance nor is written by the pass.
    pub covered: bool,
}

/// The cell a 3x3 neighbour offset addresses at one à-trous level.
///
/// `cell` is the receiver's cell index, `offset` is `[i, j]` in `-1..=1` cells
/// *before* the level stride is applied, and the result is clamped to the grid so
/// the border replicates instead of wrapping into the row above (the same
/// clamping the composite's bilinear tap does).
///
/// CPU mirror of the index arithmetic in [`GI_DENOISE_WGSL`].
pub(crate) fn gi_denoise_neighbour(cell: u32, grid: GiCellGrid, stride: u32, offset: [i32; 2]) -> u32 {
    if grid.cells_x == 0 || grid.cells_y == 0 || grid.cell_count == 0 {
        return 0;
    }
    let column = cell % grid.cells_x;
    let row = cell / grid.cells_x;
    let last_column = i64::from(grid.cells_x - 1);
    let last_row = i64::from(grid.cells_y - 1);
    let stride = i64::from(stride);
    let x = (i64::from(column) + i64::from(offset[0]) * stride).clamp(0, last_column);
    let y = (i64::from(row) + i64::from(offset[1]) * stride).clamp(0, last_row);
    let x = u32::try_from(x).unwrap_or(0);
    let y = u32::try_from(y).unwrap_or(0);
    y * grid.cells_x + x
}

/// The nine cells one receiver reads at one à-trous level, row-major
/// `(j, i) = (-1..=1, -1..=1)`.
///
/// The order is the kernel's order, so `taps[4]` is always the receiver itself
/// and the two are interchangeable in a test that wants to read the centre.
pub(crate) fn gi_denoise_taps(cell: u32, grid: GiCellGrid, stride: u32) -> [u32; 9] {
    let mut taps = [0u32; 9];
    let mut slot = 0usize;
    for j in -1i32..=1 {
        for i in -1i32..=1 {
            taps[slot] = gi_denoise_neighbour(cell, grid, stride, [i, j]);
            slot += 1;
        }
    }
    taps
}

/// The plane weight's falloff for a receiver at `position`.
pub(crate) fn gi_denoise_plane_sigma(position: [f32; 3]) -> f32 {
    let length = (position[0] * position[0] + position[1] * position[1]
        + position[2] * position[2])
        .sqrt();
    GI_DENOISE_PLANE_SIGMA_SCALE * length.max(1.0)
}

/// The unnormalised à-trous weight of one neighbour cell.
///
/// `w = w_spatial * w_plane * w_normal`, where `w_spatial` is the separable tent
/// `(2-|i|)(2-|j|)/16` of the 3x3 kernel, `w_plane = exp(-|dot(dp, n)| / sigma)`
/// with `sigma = gi_denoise_plane_sigma(p)`, and `w_normal = max(dot(n, n_q), 0)^16`.
///
/// Two hard gates multiply the whole weight to exactly zero — a neighbour further
/// than [`GI_DENOISE_PLANE_METRES`] from the receiver's tangent plane, or with a
/// normal agreement below [`GI_DENOISE_NORMAL_COS`] — so a silhouette or a crease
/// is not merely down-weighted, it is closed.
///
/// Every gate test is a *positive* comparison, so a NaN in the published record
/// closes the gate instead of slipping through it.
pub(crate) fn gi_denoise_weight(
    receiver_position: [f32; 3],
    receiver_normal: [f32; 3],
    tap: GiDenoiseTap,
    spatial: f32,
) -> f32 {
    if !tap.covered || !(spatial > 0.0) {
        return 0.0;
    }
    let Some(receiver_normal) = normalize3(receiver_normal) else {
        return 0.0;
    };
    if !receiver_position.iter().all(|value| value.is_finite())
        || !tap.position.iter().all(|value| value.is_finite())
    {
        return 0.0;
    }
    let Some(neighbour) = normalize3(tap.normal) else {
        return 0.0;
    };
    let offset = [
        tap.position[0] - receiver_position[0],
        tap.position[1] - receiver_position[1],
        tap.position[2] - receiver_position[2],
    ];
    let plane = (offset[0] * receiver_normal[0]
        + offset[1] * receiver_normal[1]
        + offset[2] * receiver_normal[2])
        .abs();
    if !(plane <= GI_DENOISE_PLANE_METRES) {
        return 0.0;
    }
    let cosine = receiver_normal[0] * neighbour[0]
        + receiver_normal[1] * neighbour[1]
        + receiver_normal[2] * neighbour[2];
    if !(cosine >= GI_DENOISE_NORMAL_COS) {
        return 0.0;
    }
    let sigma = gi_denoise_plane_sigma(receiver_position);
    let weight = spatial * cosine.powf(GI_DENOISE_NORMAL_POWER) * (-plane / sigma).exp();
    if weight.is_finite() { weight } else { 0.0 }
}

/// The nine normalised à-trous weights of one receiver, in row-major
/// `(j, i) = (-1..=1, -1..=1)` order.
///
/// A sum of zero (every neighbour gated off, including the receiver itself)
/// returns zeros, and [`gi_denoise_resolve`] then keeps the receiver's own value
/// instead of darkening it toward zero — the same fallback the composite's
/// bilateral resolve makes when no tap survives.
pub(crate) fn gi_denoise_weights(
    grid: GiCellGrid,
    cell: u32,
    stride: u32,
    receiver: GiDenoiseTap,
    taps: [GiDenoiseTap; 9],
) -> [f32; 9] {
    let mut weights = [0.0f32; 9];
    if grid.cells_x == 0 || grid.cells_y == 0 || grid.cell_count == 0 {
        return weights;
    }
    let mut slot = 0usize;
    for j in -1i32..=1 {
        for i in -1i32..=1 {
            let spatial = (2.0 - (i as f32).abs()) * (2.0 - (j as f32).abs()) / 16.0;
            weights[slot] = gi_denoise_weight(receiver.position, receiver.normal, taps[slot], spatial);
            slot += 1;
        }
    }
    let sum = weights.iter().sum::<f32>();
    if !(sum > 0.0) || !sum.is_finite() {
        return [0.0; 9];
    }
    for weight in &mut weights {
        *weight /= sum;
    }
    weights
}

/// Blends nine cell radiances with [`gi_denoise_weights`].
///
/// `fallback` is the receiver's own radiance, returned when no neighbour
/// survived: a cell that the gate isolates keeps exactly the value the trace
/// wrote, so the filter can never invent energy where it refused every
/// neighbour.
pub(crate) fn gi_denoise_resolve(
    weights: [f32; 9],
    radiances: [[f32; 3]; 9],
    fallback: [f32; 3],
) -> [f32; 3] {
    let sum = weights.iter().sum::<f32>();
    if !(sum > 0.0) || !sum.is_finite() {
        return fallback;
    }
    let mut resolved = [0.0f32; 3];
    for axis in 0..3 {
        let mut accumulated = 0.0f32;
        for (weight, radiance) in weights.iter().zip(radiances.iter()) {
            accumulated += weight * radiance[axis];
        }
        resolved[axis] = accumulated;
    }
    if resolved.iter().all(|value| value.is_finite()) {
        resolved
    } else {
        fallback
    }
}

/// One cell's surface, as the build pass recorded it.
///
/// The fields are exactly the surface attributes a [`LightingSurfaceInput`]
/// needs, so a consumer turns a sample into a shader-ready surface with
/// [`Self::surface_input`] and supplies the incident ambient it computed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GiCellSample {
    /// Cell index inside the grid the sample was built for.
    pub cell: u32,
    /// World-space position of the sampled texel.
    pub position: [f32; 3],
    /// World-space normal of the sampled texel, as the GBuffer stored it.
    pub normal: [f32; 3],
    /// Scene-linear diffuse reflectance (the sRGB GBuffer plane, decoded).
    pub albedo: [f32; 3],
    /// Whether the cell's centre texel carried a surface. A background cell is
    /// recorded rather than skipped, so the caller can tell "no surface here"
    /// from "this cell was never built".
    pub valid: bool,
}

impl GiCellSample {
    /// Parses one record, or `None` when `record` is shorter than a record.
    ///
    /// The pass writes zeros into a background cell; only the position word's
    /// `w` lane distinguishes it, which is why the flag is part of the record
    /// instead of an inferred "position is zero" test (the world origin is a
    /// perfectly valid surface position).
    pub(crate) fn from_record(cell: u32, record: &[u8]) -> Option<Self> {
        if record.len() < GI_CELL_RECORD_BYTES as usize {
            return None;
        }
        let mut words = [0.0f32; GI_CELL_RECORD_WORDS * 4];
        for (slot, bytes) in words.iter_mut().zip(record.chunks_exact(4)) {
            *slot = f32::from_ne_bytes(bytes.try_into().ok()?);
        }
        Some(Self {
            cell,
            position: [words[0], words[1], words[2]],
            normal: [words[4], words[5], words[6]],
            albedo: [words[8], words[9], words[10]],
            valid: words[3] > 0.5,
        })
    }

    /// Builds the lighting surface this cell describes.
    ///
    /// `ambient` is the caller's incident diffuse irradiance; the cell record
    /// carries only the surface, never light.
    #[must_use]
    pub fn surface_input(self, ambient: [f32; 3]) -> LightingSurfaceInput {
        LightingSurfaceInput {
            position: self.position,
            normal: self.normal,
            albedo: self.albedo,
            ambient,
        }
    }
}

/// One frame's GI receivers when the frame admits screen cells instead of
/// materials.
///
/// The published order *is* the cell index order: slot `i` holds grid cell `i`,
/// because `lighting_slot_for_pixel` in `surface_identity.wesl` maps an admitted
/// pixel to `cell` directly. A background cell is therefore published as a
/// zeroed receiver rather than dropped — compacting the table would shift every
/// later cell onto its neighbour's slot.
pub(crate) struct GiCellSurfaces {
    /// Receivers in grid order, one per planned cell.
    pub(crate) surfaces: Vec<LightingSurfaceInput>,
    /// Stable identity of each receiver, derived from its world position.
    pub(crate) surface_ids: Vec<u64>,
    /// The grid these receivers were built for.
    pub(crate) grid: GiCellGrid,
}

impl GiCellSurfaces {
    /// One receiver per planned cell of `grid`, from a completed readback.
    ///
    /// Returns `None` when the reading does not describe this grid: a stale
    /// table from a resize is not a receiver set, and publishing it would put
    /// this frame's radiance on last frame's cells.
    pub(crate) fn from_samples(samples: &[GiCellSample], grid: GiCellGrid) -> Option<Self> {
        if grid.cell_count == 0
            || grid.cell_count as usize > MAX_GI_CELLS
            || samples.len() != grid.cell_count as usize
        {
            return None;
        }
        let mut surfaces = Vec::with_capacity(samples.len());
        let mut surface_ids = Vec::with_capacity(samples.len());
        for sample in samples {
            // A background cell keeps its slot but contributes no reflectance
            // and no identity of its own: it is the shader's "no surface here",
            // not a receiver at the world origin.
            let (surface, id) = if sample.valid {
                (sample.surface_input([0.0; 3]), gi_cell_surface_id(sample.position))
            } else {
                (
                    LightingSurfaceInput {
                        position: [0.0; 3],
                        normal: [0.0, 1.0, 0.0],
                        albedo: [0.0; 3],
                        ambient: [0.0; 3],
                    },
                    GI_CELL_NO_SURFACE_ID,
                )
            };
            surfaces.push(surface);
            surface_ids.push(id);
        }
        Some(Self {
            surfaces,
            surface_ids,
            grid,
        })
    }
}

/// Identity published for a cell that carried no surface.
///
/// The temporal blend matches on this value, so a background cell reuses only
/// other background cells' history — whose radiance is zero — and never a
/// receiver's.
const GI_CELL_NO_SURFACE_ID: u64 = 0;

/// Millimetre the cell identity is quantised to.
///
/// A cell centre is a world position recomputed every frame from the camera, so
/// its low-order bits move even when the camera stands still. One millimetre is
/// far below a cell's world footprint (about 1 cm at 1080p for a 12-pixel cell)
/// and far above that noise, so the same world point keeps one identity while a
/// point a millimetre away gets another.
const GI_CELL_ID_QUANTUM_MM: f32 = 1.0;

/// The stable identity of the receiver at `position`.
///
/// This is what `GI_TEMPORAL_BLEND_WGSL` compares (`surfaces[index].zw`) to
/// decide whether a history slot still belongs to the receiver in that slot.
/// Deriving it from the *world position* rather than from the cell index or the
/// material is the invariant P2 buys: a camera move, a resize or a cell-index
/// shuffle keeps the identity of every receiver whose world point survived, so
/// its accumulation survives with it, and a receiver that moved a millimetre or
/// more is refused instead of blended into its neighbour.
pub(crate) fn gi_cell_surface_id(position: [f32; 3]) -> u64 {
    let quantise = |value: f32| -> u32 {
        let scaled = (value * 1000.0 / GI_CELL_ID_QUANTUM_MM).round();
        if !scaled.is_finite() {
            return 0;
        }
        // ±2 097 km at 1 mm resolution; saturating keeps a runaway coordinate
        // an identity instead of a NaN.
        scaled.clamp(-2.0e9, 2.0e9) as i32 as u32
    };
    // FNV-1a over the three quantised words: cheap, deterministic, and spread
    // over both halves so `id_low`/`id_high` are independent.
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for word in [
        quantise(position[0]),
        quantise(position[1]),
        quantise(position[2]),
    ] {
        for byte in word.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    // Never publish the background identity: a real receiver at the exact
    // world point whose hash collided with it would otherwise reuse the
    // background history.
    if hash == GI_CELL_NO_SURFACE_ID {
        1
    } else {
        hash
    }
}

/// Smallest `k` with `k * k >= value` (the integer ceil-square-root).
fn cell_edge_for(value: u64) -> u32 {
    let mut edge = value.isqrt();
    if edge * edge < value {
        edge += 1;
    }
    u32::try_from(edge.max(1)).unwrap_or(u32::MAX)
}

fn div_ceil_u64(value: u64, divisor: u64) -> u64 {
    value / divisor + u64::from(value % divisor != 0)
}

fn div_ceil_u32(value: u32, divisor: u32) -> u32 {
    value / divisor + u32::from(value % divisor != 0)
}

const DIRECTIONAL_BYTES: u64 =
    (MAX_DIRECTIONALS * core::mem::size_of::<LightingDirectionalInput>()) as u64;
const PUNCTUAL_BYTES: u64 = (MAX_PUNCTUALS * core::mem::size_of::<LightingPunctualInput>()) as u64;
const AREA_BYTES: u64 = (MAX_AREAS * core::mem::size_of::<LightingAreaInput>()) as u64;
const PUNCTUAL_LIGHTS_OFFSET: u64 = DIRECTIONAL_BYTES;
const AREA_LIGHTS_OFFSET: u64 = DIRECTIONAL_BYTES + PUNCTUAL_BYTES;
pub(crate) const LIGHT_TABLES_BYTES: u64 = DIRECTIONAL_BYTES + PUNCTUAL_BYTES + AREA_BYTES;
pub(crate) const CAMERA_VIEW_BYTES: u64 = core::mem::size_of::<GpuCameraView>() as u64;
pub(crate) const LOBE_SAMPLE_BUDGET_BYTES: u64 = 8 * core::mem::size_of::<u32>() as u64;
/// Bytes of one GI candidate record.
const GI_CANDIDATE_SLOT_BYTES: u64 = core::mem::size_of::<LightingGiCandidateInput>() as u64;
/// Bytes of the whole candidate table: exactly one host trace budget of records.
///
/// The table is sized by the *ray* budget, not by [`MAX_GI_SURFACES`], because
/// that is what both candidate producers fill. A per-material surface owns
/// [`GI_CANDIDATES_PER_SURFACE`] candidates and there are at most
/// [`MAX_LIGHTING_SURFACES`] of them, so the material path fills
/// `1024 * 64 == MAX_HOST_TRACE_RAYS` records; a screen cell owns
/// [`GI_MAX_RAYS_PER_CELL`] candidates and `GiCellGrid::for_extent` sizes the grid
/// from the same budget, so the cell path fills `16_384 * 4 ==
/// MAX_HOST_TRACE_RAYS` records. Sizing it this way is also what keeps the
/// binding under `max_storage_buffer_binding_size`: `MAX_GI_SURFACES *
/// GI_CANDIDATES_PER_SURFACE` records would be 256 MiB, which every device
/// rejects, while the real table is 4 MiB.
const GI_CANDIDATE_BYTES: u64 = (MAX_HOST_TRACE_RAYS as u64) * GI_CANDIDATE_SLOT_BYTES;
pub(crate) const GI_CANDIDATE_BUFFER_BYTES: u64 = GI_CANDIDATE_BYTES;
pub(crate) const TRACE_RADIANCE_BYTES: u64 = (2_000_000 * core::mem::size_of::<[f32; 4]>()) as u64;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuLightingSurface {
    position: [f32; 4],
    normal: [f32; 4],
    albedo: [f32; 4],
    ambient: [f32; 4],
    candidate_range: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuMaterialLightingSurface {
    material_index: u32,
    lighting_surface_index: u32,
}

pub(crate) const MATERIAL_LIGHTING_SURFACE_BYTES: u64 =
    (MAX_LIGHTING_SURFACES * core::mem::size_of::<GpuMaterialLightingSurface>()) as u64;

const SURFACE_BYTES: u64 =
    (MAX_GI_SURFACES * core::mem::size_of::<GpuLightingSurface>()) as u64;
pub(crate) const LIGHTING_SURFACE_BUFFER_BYTES: u64 = SURFACE_BYTES;
pub(crate) const LIGHTING_PARAMS_BYTES: u64 = PARAM_BYTES;

/// Persistent lighting buffers shared by trace candidate-build and GI.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct LightingGiCandidateTarget {
    pub candidates: prism_render_driver::BufferId,
    pub candidates_size_bytes: u64,
    pub surface_count: u32,
    pub rays_per_surface: u32,
    pub surfaces: prism_render_driver::BufferId,
    pub surfaces_size_bytes: u64,
    pub params: prism_render_driver::BufferId,
    pub params_size_bytes: u64,
    pub radiance: prism_render_driver::BufferId,
    pub radiance_size_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuLightingParams {
    counts: [u32; 4],
    flags: [u32; 4],
    stylized: NativeStylizedParams,
    /// GI screen-cell grid, mirrored by `Params.gi` in WGSL.
    ///
    /// `[cells_x, cells_y, cell_count, cell_size]` (see [`GiCellGrid`]).
    /// `cell_count` is the admission word: `0` means "no cell is admitted", and
    /// the identity pass then returns the untouched per-material GI slot, so a
    /// planned grid on its own cannot move a pixel. It sits before `cull`
    /// because the cull selector is addressed as the record's last word by the
    /// forward+ tests, and it is a uniform word here rather than a new binding
    /// because the composite lane is already on the eight-slot storage floor.
    gi: [u32; 4],
    /// Forward+ light cull selector, mirrored by `Params.cull` in WGSL.
    ///
    /// `[active, cap, 0, 0]`: `active` is `1` exactly on the frames the cull
    /// pass is dispatched, so the composite can pick the tile list without
    /// re-deriving the dispatch decision from the light count. Keeping it in the
    /// same uniform the composite already reads costs no binding and cannot
    /// desynchronise from the dispatch, because both are written from one
    /// decision ([`light_cull_active`]).
    cull: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuCameraView {
    position: [f32; 3],
    _padding: f32,
}

/// Native composite copy of the shading-quality budget. The field order is a
/// stable eight-word ABI shared with `native/lobe_budget.wesl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Pod, Zeroable)]
struct GpuLobeSampleBudget {
    sss_separable_taps: u32,
    sss_preintegration_steps: u32,
    translucency_profile_samples: u32,
    multiscatter_dir_samples: u32,
    multiscatter_march_samples: u32,
    total_samples: u32,
    revision: u32,
    max_full_lobes: u32,
}

impl GpuLobeSampleBudget {
    const fn for_quality(quality: ShadingQuality) -> Self {
        let budget = quality.budget();
        Self::from_budget(quality, budget, 0)
    }

    const fn from_budget(quality: ShadingQuality, budget: LobeSampleBudget, revision: u32) -> Self {
        let budget = budget.clamped();
        Self {
            sss_separable_taps: budget.sss_separable_taps,
            sss_preintegration_steps: budget.sss_preintegration_steps,
            translucency_profile_samples: budget.translucency_profile_samples,
            multiscatter_dir_samples: budget.multiscatter_dir_samples,
            multiscatter_march_samples: budget.multiscatter_march_samples,
            total_samples: budget.total_samples(),
            revision,
            max_full_lobes: LobeSamplingPolicy::for_budget(quality, budget).max_full_lobes(),
        }
    }
}

const PARAM_BYTES: u64 = core::mem::size_of::<GpuLightingParams>() as u64;
const MATERIAL_HEADER_BYTES: u64 =
    core::mem::size_of::<prism_render_material::GpuMaterialHeader>() as u64;
pub(crate) const MATERIAL_PLAN_ROW_BYTES: u64 =
    (prism_render_material::EXECUTION_PLAN_ROW_WORDS * core::mem::size_of::<u32>()) as u64;
pub(crate) const MATERIAL_PROGRAM_ROW_BYTES: u64 = (5 * core::mem::size_of::<u32>()) as u64;
const MATERIAL_PARAMETER_WORD_BYTES: u64 = core::mem::size_of::<u32>() as u64;
/// The only zero bytes this module keeps.
///
/// Zeroing used to be a `const [u8; OUTPUT_BYTES]`, which was fine at 16 KiB and
/// is not at [`MAX_GI_SURFACES`]: a const array that size lands in the binary and
/// is copied on every use. Instead one bounded chunk is written repeatedly, so
/// neither a MiB-scale static nor a per-frame allocation exists.
const ZERO_CHUNK_BYTES: usize = 64 * 1024;
const ZERO_CHUNK: [u8; ZERO_CHUNK_BYTES] = [0; ZERO_CHUNK_BYTES];

/// Writes `bytes` zeroes at the start of `buffer`, in bounded chunks.
///
/// The length is always the *published* extent of the frame, never the buffer
/// capacity: a per-material frame publishes at most
/// [`MAX_LIGHTING_SURFACES`] slots, so it zeroes at most
/// `MAX_LIGHTING_SURFACES * GI_OUTPUT_SLOT_BYTES` — the same bytes it wrote
/// before the capacity grew — while a cell frame zeroes exactly the slots its
/// grid admits. Zeroing the capacity instead would add MiB per frame to the
/// default path, which is the one thing the capacity switch must not do.
fn zero_fill(
    queue: &dyn prism_render_driver::RenderQueue,
    buffer: prism_render_driver::BufferId,
    bytes: u64,
) {
    for (offset, length) in zero_chunks(bytes) {
        queue.write_buffer(buffer, offset, &ZERO_CHUNK[..length]);
    }
}

/// The `(offset, length)` writes [`zero_fill`] issues for `bytes` zeroes.
///
/// Split out so the write shape is testable without a device: the properties
/// that matter are that an empty span issues no write at all, that no write
/// exceeds [`ZERO_CHUNK_BYTES`] and that the spans tile the range exactly.
fn zero_chunks(bytes: u64) -> impl Iterator<Item = (u64, usize)> {
    let mut written = 0_u64;
    core::iter::from_fn(move || {
        if written >= bytes {
            return None;
        }
        let chunk = (bytes - written).min(ZERO_CHUNK_BYTES as u64) as usize;
        let offset = written;
        written += chunk as u64;
        Some((offset, chunk))
    })
}

const DIRECT_LIGHTING_COMMON_WGSL: &str = r#"
struct Params {
    counts: vec4<u32>,
    flags: vec4<u32>,
    stylized: NativeStylizedParams,
    gi: vec4<u32>,
    cull: vec4<u32>,
};

struct NativeStylizedParams {
    bands: u32,
    wrap: f32,
    ramp_softness: f32,
    shadow_threshold: f32,
    shadow_softness: f32,
    specular_intensity: f32,
    specular_threshold: f32,
    specular_softness: f32,
    specular_color: vec3<f32>,
    rim_intensity: f32,
    rim_color: vec3<f32>,
    rim_power: f32,
};

struct DirectionalLight {
    direction_to_light: vec3<f32>,
    visibility: f32,
    illuminance: vec3<f32>,
    padding: f32,
};

struct PunctualLight {
    position_range: vec4<f32>,
    intensity_spot_scale: vec4<f32>,
    direction_spot_offset: vec4<f32>,
    visibility_padding: vec4<f32>,
    reserved_padding: vec4<f32>,
};

struct AreaLight {
    origin: vec4<f32>,
    vector_a: vec4<f32>,
    vector_b: vec4<f32>,
    vector_c: vec4<f32>,
    radiance: vec4<f32>,
    shape: vec4<f32>,
    shape_kind: vec4<u32>,
};

struct LightTables {
    directionals: array<DirectionalLight, 1024>,
    punctuals: array<PunctualLight, 1024>,
    areas: array<AreaLight, 1024>,
};

@group(0) @binding(0)
var<uniform> params: Params;
@group(0) @binding(1)
var<storage, read> lights: LightTables;

fn normalize_or(value: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let length_squared = dot(value, value);
    if (length_squared > 1.0e-12) {
        return value * inverseSqrt(length_squared);
    }
    return fallback;
}

fn finite(value: f32) -> bool {
    let exponent = (bitcast<u32>(value) >> 23u) & 0xffu;
    return exponent != 0xffu;
}

fn punctual_attenuation(light: PunctualLight, position: vec3<f32>) -> f32 {
    let to_light = light.position_range.xyz - position;
    let distance_squared = dot(to_light, to_light);
    if (!finite(distance_squared) || distance_squared <= 0.0) {
        return 0.0;
    }
    let distance = sqrt(distance_squared);
    let direction = to_light / distance;
    var attenuation = 1.0 / max(distance_squared, 1.0e-4);
    if (finite(light.position_range.w) && light.position_range.w > 0.0) {
        let ratio = min(distance_squared / (light.position_range.w * light.position_range.w), 1.0);
        let window = max(1.0 - ratio * ratio, 0.0);
        attenuation = attenuation * window * window;
    }
    if (light.intensity_spot_scale.w != 0.0) {
        let cone = clamp(
            dot(light.direction_spot_offset.xyz, -direction) * light.intensity_spot_scale.w
                + light.direction_spot_offset.w,
            0.0,
            1.0,
        );
        attenuation = attenuation * cone * cone;
    }
    return attenuation * clamp(light.visibility_padding.x, 0.0, 1.0);
}

fn basis_tangent(direction: vec3<f32>) -> vec3<f32> {
    let n = normalize_or(direction, vec3<f32>(0.0, 1.0, 0.0));
    let reference = select(
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(1.0, 0.0, 0.0),
        abs(n.y) > 0.9,
    );
    return normalize_or(cross(reference, n), vec3<f32>(1.0, 0.0, 0.0));
}

fn basis_bitangent(direction: vec3<f32>) -> vec3<f32> {
    let n = normalize_or(direction, vec3<f32>(0.0, 1.0, 0.0));
    return normalize_or(cross(n, basis_tangent(n)), vec3<f32>(0.0, 0.0, 1.0));
}

fn area_sample(light: AreaLight, sample_index: u32) -> vec3<f32> {
    let kind = light.shape_kind.x;
    if (kind == 0u) {
        let uv = array<vec2<f32>, 4>(
            vec2<f32>(-0.57735026, -0.57735026),
            vec2<f32>(0.57735026, -0.57735026),
            vec2<f32>(-0.57735026, 0.57735026),
            vec2<f32>(0.57735026, 0.57735026),
        )[sample_index];
        return light.origin.xyz + light.vector_b.xyz * (light.shape.x * uv.x)
            + light.vector_c.xyz * (light.shape.y * uv.y);
    }
    if (kind == 1u) {
        let offsets = array<vec2<f32>, 4>(
            vec2<f32>(0.5, 0.0),
            vec2<f32>(-0.5, 0.0),
            vec2<f32>(0.0, 0.5),
            vec2<f32>(0.0, -0.5),
        )[sample_index];
        return light.origin.xyz + basis_tangent(light.vector_a.xyz) * (light.shape.x * offsets.x)
            + basis_bitangent(light.vector_a.xyz) * (light.shape.x * offsets.y);
    }
    let segment = light.vector_a.xyz - light.origin.xyz;
    let axis = normalize_or(segment, vec3<f32>(0.0, 1.0, 0.0));
    let t = array<f32, 4>(0.125, 0.375, 0.625, 0.875)[sample_index];
    let angle = array<f32, 4>(0.0, 1.5707963, 3.1415927, 4.712389)[sample_index];
    let center = mix(light.origin.xyz, light.vector_a.xyz, t);
    let radial = basis_tangent(axis) * cos(angle) + basis_bitangent(axis) * sin(angle);
    return center + radial * light.shape.x;
}

fn area_measure(light: AreaLight) -> f32 {
    if (light.shape_kind.x == 0u) {
        return 4.0 * light.shape.x * light.shape.y;
    }
    if (light.shape_kind.x == 1u) {
        return 3.141592653589793 * light.shape.x * light.shape.x;
    }
    let length = distance(light.origin.xyz, light.vector_a.xyz);
    return 2.0 * 3.141592653589793 * light.shape.x * length
        + 4.0 * 3.141592653589793 * light.shape.x * light.shape.x;
}

"#;

/// The per-view GI temporal accumulation pass.
///
/// GI radiance is indexed by stable surface identity and carries no camera term,
/// so reuse needs no reprojection: the only questions are whether the slot still
/// belongs to the same surface and whether an invalidating epoch moved
/// (`counts.z`). The blend is a plain exponential moving average with a sample
/// cap, and it never samples a neighbour, so this pass cannot spread a spatial
/// smear.
const GI_TEMPORAL_BLEND_WGSL: &str = r#"
struct HistorySlot {
    radiance: vec4<f32>,
    id_low: u32,
    id_high: u32,
    samples: u32,
    valid: u32,
};

struct BlendParams {
    counts: vec4<u32>,
};

@group(0) @binding(0) var<storage, read_write> history: array<HistorySlot>;
@group(0) @binding(1) var<storage, read_write> output: array<vec4<f32>>;
// The published surface table already carries the stable identity in the
// `candidate_range.zw` words, so the blend reads it instead of a second upload
// that could disagree with what the trace used. One record is five words
// (`position, normal, albedo, ambient, candidate_range`), so the array element
// is the record and not the word: addressing it as `array<vec4<u32>>` would
// stride sixteen bytes and read the identity out of `position.z`.
struct SurfaceWords {
    words: array<vec4<u32>, 5>,
};

@group(0) @binding(2) var<storage, read> surfaces: array<SurfaceWords>;
@group(0) @binding(3) var<uniform> params: BlendParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if (index >= params.counts.x) {
        return;
    }
    let n_cap = max(params.counts.y, 1u);
    let identity = surfaces[index].words[4].zw;
    let current = output[index];
    var slot = history[index];
    let reusable = params.counts.z == 0u
        && slot.valid == 1u
        && slot.id_low == identity.x
        && slot.id_high == identity.y
        && slot.samples > 0u;
    var samples_before = 0u;
    var previous = vec3<f32>(0.0);
    if (reusable) {
        samples_before = min(slot.samples, n_cap);
        previous = slot.radiance.xyz;
    }
    let weight = f32(samples_before) / (f32(samples_before) + 1.0);
    let blended = previous * weight + current.xyz * (1.0 - weight);
    slot.radiance = vec4<f32>(blended, 0.0);
    slot.id_low = identity.x;
    slot.id_high = identity.y;
    slot.samples = min(samples_before + 1u, n_cap);
    slot.valid = 1u;
    history[index] = slot;
    output[index] = vec4<f32>(blended, 1.0);
}
"#;

/// The GI spatial filter: an à-trous edge-preserving blur of the cell radiance
/// table, run between the temporal blend and the composite.
///
/// Why this pass exists at all, given §25.1 of
/// `docs/prism_native_lighting_m1_implementation_status_zh.md` deliberately
/// refused a new full-screen pass: the temporal blend is a per-cell exponential
/// moving average with no neighbour read, so it cannot remove the *spatial* part
/// of the GI noise. The composite's bilateral upsample (P3) then has exactly one
/// radiance per cell to interpolate, and a cell whose single traced radiance is
/// noisy shows that noise as a whole 12-texel square. Filtering the cell table
/// instead of the pixels costs `cell_count` invocations at three levels
/// (14 400 cells x 3 at 1080p), not a second full-resolution target, and it reuses
/// the lane buffer the temporal blend already owns.
///
/// The kernel is the gate the composite applies, with the same numbers and the
/// same *positive* comparisons, so the two stages cannot disagree about where a
/// surface ends: `|dot(dp, n_p)| <= GI_DENOISE_PLANE_METRES` measured against the
/// receiver's own tangent plane (never a world axis, see §25.3) and
/// `dot(n_p, n_q) >= GI_DENOISE_NORMAL_COS`.
///
/// A cell the build pass did not cover is never read as a neighbour and is
/// written back as the zero radiance the trace left there, so a background cell
/// cannot acquire the geometry of the foreground cell beside it. A covered cell
/// whose nine taps all close keeps its own value rather than darkening toward
/// zero.
const GI_DENOISE_WGSL: &str = r#"
struct DenoiseParams {
    // `cells_x`, `cells_y`, `cell_count`, `stride`.
    counts: vec4<u32>,
    // `plane_metres`, `normal_cos`, `normal_power`, `sigma_scale`.
    gates: vec4<f32>,
};

// The published record is five `vec4`s (`position, normal, albedo, ambient,
// candidate_range`), so the element is the record: addressing the table as
// `array<vec4<u32>>` would stride sixteen bytes and read the normal out of the
// position's `y`.
struct SurfaceWords {
    words: array<vec4<u32>, 5>,
};

@group(0) @binding(0) var<storage, read> source: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> destination: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> surfaces: array<SurfaceWords>;
@group(0) @binding(3) var<uniform> params: DenoiseParams;

fn normalize_or(value: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let length_squared = dot(value, value);
    if (length_squared > 1.0e-12) {
        return value * inverseSqrt(length_squared);
    }
    return fallback;
}

// `position.w` is the coverage marker the cell build pass writes into the
// published table, which is the same verdict the composite reaches from the
// G-buffer (`normal.a > 0 && surface_id != 0xffffffff`): one cell, one decision,
// taken once.
fn covered(index: u32) -> bool {
    return surfaces[index].words[0].w != 0u;
}

fn position_of(index: u32) -> vec3<f32> {
    return bitcast<vec4<f32>>(surfaces[index].words[0]).xyz;
}

fn normal_of(index: u32) -> vec3<f32> {
    let normal = bitcast<vec4<f32>>(surfaces[index].words[1]).xyz;
    return normalize_or(normal, vec3<f32>(0.0, 1.0, 0.0));
}

fn neighbour_weight(
    centre_position: vec3<f32>,
    centre_normal: vec3<f32>,
    sigma: f32,
    index: u32,
    spatial: f32,
) -> f32 {
    let offset = position_of(index) - centre_position;
    // Signed distance to the receiver's own tangent plane. Orientation-free: a
    // slope sits at distance zero, a step does not.
    let plane = abs(dot(offset, centre_normal));
    if (!(plane <= params.gates.x)) {
        return 0.0;
    }
    let cosine = dot(centre_normal, normal_of(index));
    if (!(cosine >= params.gates.y)) {
        return 0.0;
    }
    return spatial * pow(cosine, params.gates.z) * exp(-plane / sigma);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let cell = id.x;
    if (cell >= params.counts.z) {
        return;
    }
    // An uncovered cell is not a receiver: it keeps the zero radiance the trace
    // left there, so no neighbour's geometry can leak into it.
    if (!covered(cell)) {
        destination[cell] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }
    let centre_position = position_of(cell);
    let centre_normal = normal_of(cell);
    let sigma = params.gates.w * max(1.0, length(centre_position));
    let cells_x = params.counts.x;
    let cells_y = params.counts.y;
    let stride = i32(params.counts.w);
    let column = i32(cell % cells_x);
    let row = i32(cell / cells_x);
    var accumulated = vec3<f32>(0.0);
    var weight_sum = 0.0;
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            // Clamped, so the border replicates instead of wrapping into the row
            // above: the same rule the composite's bilinear tap follows.
            let x = clamp(column + i * stride, 0, i32(cells_x) - 1);
            let y = clamp(row + j * stride, 0, i32(cells_y) - 1);
            let neighbour = u32(y) * cells_x + u32(x);
            if (!covered(neighbour)) {
                continue;
            }
            let spatial = (2.0 - abs(f32(i))) * (2.0 - abs(f32(j))) * 0.0625;
            let weight = neighbour_weight(
                centre_position,
                centre_normal,
                sigma,
                neighbour,
                spatial,
            );
            if (!(weight > 0.0)) {
                continue;
            }
            accumulated = accumulated + source[neighbour].xyz * weight;
            weight_sum = weight_sum + weight;
        }
    }
    // No neighbour survived the gate: keep the receiver exactly as traced.
    if (!(weight_sum > 0.0)) {
        destination[cell] = source[cell];
        return;
    }
    destination[cell] = vec4<f32>(accumulated / weight_sum, 1.0);
}
"#;

/// Bytes of one GI history slot range that an epoch invalidation clears.
///
/// An invalidation cannot know how many slots the *next* frame publishes, and a
/// stale slot must not survive it, so this is the one place that clears the full
/// capacity. It runs when an epoch moves, not every frame, which is why it does
/// not affect the steady-state byte count.
fn zero_history(queue: &dyn prism_render_driver::RenderQueue, history: prism_render_driver::BufferId) {
    zero_fill(queue, history, GI_HISTORY_BYTES);
}

const GI_SHADER: &str = r#"
struct GiCandidate {
    position_source_pdf: vec4<f32>,
    normal_target_pdf: vec4<f32>,
    radiance_selection_u01: vec4<f32>,
    visibility_padding: vec4<f32>,
};

struct Params {
    counts: vec4<u32>,
    flags: vec4<u32>,
};

struct Surface {
    position: vec4<f32>,
    normal: vec4<f32>,
    albedo: vec4<f32>,
    ambient: vec4<f32>,
    candidate_range: vec4<u32>,
};

@group(0) @binding(0)
var<storage, read_write> output: array<vec4<f32>>;
@group(0) @binding(1)
var<uniform> params: Params;
@group(0) @binding(2)
var<storage, read> candidates: array<GiCandidate>;
// A runtime-sized array, not `array<Surface, 1024>`: a GI slot is a receiver
// slot, and with the screen-cell mapping one view publishes up to
// `MAX_GI_SURFACES` of them. The dispatch is bounded by `params.counts.x` and the
// bind group's declared size, so the length needs no shader-side constant.
@group(0) @binding(3)
var<storage, read> surfaces: array<Surface>;

fn normalize_or(value: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let length_squared = dot(value, value);
    if (length_squared > 1.0e-12) {
        return value * inverseSqrt(length_squared);
    }
    return fallback;
}

fn finite(value: f32) -> bool {
    let exponent = (bitcast<u32>(value) >> 23u) & 0xffu;
    return exponent != 0xffu;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.counts.x || id.x >= arrayLength(&output)) {
        return;
    }
    let surface = surfaces[id.x];
    let primary_normal = normalize_or(surface.normal.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let candidate_count = min(surface.candidate_range.y, 64u);
    var weight_sum = 0.0;
    var selected_position = vec3<f32>(0.0);
    var selected_radiance = vec3<f32>(0.0);
    var selected_target_pdf = 0.0;
    var selected_visibility = 0.0;
    for (var index = 0u; index < candidate_count; index = index + 1u) {
        let candidate = candidates[surface.candidate_range.x + index];
        if (!finite(candidate.position_source_pdf.w) || candidate.position_source_pdf.w <= 0.0 ||
            !finite(candidate.normal_target_pdf.w) || candidate.normal_target_pdf.w <= 0.0) {
            continue;
        }
        let weight = candidate.normal_target_pdf.w / candidate.position_source_pdf.w;
        if (!finite(weight) || weight <= 0.0) {
            continue;
        }
        weight_sum = weight_sum + weight;
        if (candidate.normal_target_pdf.w == 0.0) {
            continue;
        }
        if (candidate.radiance_selection_u01.w * weight_sum < weight) {
            selected_position = candidate.position_source_pdf.xyz;
            selected_radiance = candidate.radiance_selection_u01.xyz;
            selected_target_pdf = candidate.normal_target_pdf.w;
            selected_visibility = candidate.visibility_padding.x;
        }
    }
    if (candidate_count == 0u || weight_sum <= 0.0 || selected_target_pdf <= 0.0) {
        output[id.x] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }
    let to_sample = selected_position - surface.position.xyz;
    let distance_squared = dot(to_sample, to_sample);
    if (!finite(distance_squared) || distance_squared <= 1.0e-8) {
        output[id.x] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }
    let direction = to_sample * inverseSqrt(distance_squared);
    let cosine_primary = max(dot(primary_normal, direction), 0.0);
    let visibility = clamp(selected_visibility, 0.0, 1.0);
    let reservoir_weight = weight_sum / (f32(candidate_count) * selected_target_pdf);
    let result = surface.albedo.xyz * selected_radiance * (cosine_primary / 3.141592653589793)
        * visibility * reservoir_weight;
    output[id.x] = vec4<f32>(result, 1.0);
}
"#;

/// WGSL mirror of the light-cull constants plus the tile-list accessors.
///
/// Emitted from the Rust constants instead of being hand-copied, so the cull
/// pass, the composite's lookup and the CPU oracle cannot drift. Both shaders
/// declare a module-scope `cull_tiles` (the cull pass writes it, the composite
/// reads it through the same accessors), which is why one block serves both.
fn light_cull_common_wgsl() -> String {
    format!(
        r#"
const LIGHT_CULL_TILE: u32 = {tile}u;
const LIGHT_CULL_TOKEN_CAP: u32 = {cap}u;
const LIGHT_CULL_TILE_STRIDE: u32 = {stride}u;
const LIGHT_CULL_TEX_WIDTH: u32 = {tex_width}u;
const LIGHT_CULL_TILE_FULL: u32 = 0xffffffffu;
const LIGHT_CULL_RANGE_MARGIN: f32 = {range_margin};
const LIGHT_CULL_RANGE_EPSILON: f32 = {range_epsilon};
const LIGHT_CULL_MIN_ILLUMINANCE: f32 = {min_illuminance};
const LIGHT_CULL_AREA_EPSILON: f32 = {area_epsilon};
const LIGHT_CULL_LUMINANCE: vec3<f32> = vec3<f32>({lum_r}, {lum_g}, {lum_b});
const LIGHT_CULL_TABLE_DIRECTIONAL: u32 = {table_directional}u;
const LIGHT_CULL_TABLE_PUNCTUAL: u32 = {table_punctual}u;
const LIGHT_CULL_TABLE_AREA: u32 = {table_area}u;
const LIGHT_CULL_TOKEN_SHIFT: u32 = {token_shift}u;
const LIGHT_CULL_TOKEN_INDEX_MASK: u32 = {token_mask}u;

/// Tags a table index with the light table it belongs to.
fn light_cull_token(table: u32, index: u32) -> u32 {{
    return (table << LIGHT_CULL_TOKEN_SHIFT) | (index & LIGHT_CULL_TOKEN_INDEX_MASK);
}}

/// Light table a record token belongs to.
fn light_cull_token_table(token: u32) -> u32 {{
    return token >> LIGHT_CULL_TOKEN_SHIFT;
}}

/// Index into the table `light_cull_token_table` names.
fn light_cull_token_index(token: u32) -> u32 {{
    return token & LIGHT_CULL_TOKEN_INDEX_MASK;
}}

fn light_cull_tiles_x(extent: vec2<u32>) -> u32 {{
    return (extent.x + LIGHT_CULL_TILE - 1u) / LIGHT_CULL_TILE;
}}

/// Flat tile ordinal of a pixel, row-major over the tile grid.
fn light_cull_tile_index(pixel: vec2<u32>, extent: vec2<u32>) -> u32 {{
    return (pixel.y / LIGHT_CULL_TILE) * light_cull_tiles_x(extent) + (pixel.x / LIGHT_CULL_TILE);
}}

/// First word of a tile's record: the count, then `LIGHT_CULL_TOKEN_CAP` indices.
fn light_cull_tile_word(tile_index: u32) -> u32 {{
    return tile_index * LIGHT_CULL_TILE_STRIDE;
}}

/// Flat word ordinal to texel coordinate of the row-major tile texture.
fn light_cull_texel(word: u32) -> vec2<i32> {{
    return vec2<i32>(i32(word % LIGHT_CULL_TEX_WIDTH), i32(word / LIGHT_CULL_TEX_WIDTH));
}}

fn light_cull_load(word: u32) -> u32 {{
    return textureLoad(cull_tiles, light_cull_texel(word)).x;
}}

fn light_cull_store(word: u32, value: u32) {{
    textureStore(cull_tiles, light_cull_texel(word), vec4<u32>(value, 0u, 0u, 0u));
}}

/// How many record tokens this pixel's tile visits.
///
/// With the cull pass off this is exactly the caller's `fallback_count`, so the
/// total-light path keeps the untouched loop and its bit-exact result. A `FULL`
/// tile also returns it: overflowing or unbounded tiles keep every light.
fn light_cull_visit_count(pixel: vec2<u32>, extent: vec2<u32>, fallback_count: u32) -> u32 {{
    if (params.cull.x != 1u) {{ return fallback_count; }}
    let word = light_cull_tile_word(light_cull_tile_index(pixel, extent));
    let count = light_cull_load(word);
    if (count == LIGHT_CULL_TILE_FULL) {{ return fallback_count; }}
    return min(count, LIGHT_CULL_TOKEN_CAP);
}}

/// Record token visited at `slot` for this pixel's tile.
///
/// The caller passes the table it iterates, so the off path (and the `FULL`
/// fallback) yields the identity mapping for that table: `slot` is the index,
/// exactly what the loop used before the cull pass existed.
fn light_cull_light_index(
    pixel: vec2<u32>,
    extent: vec2<u32>,
    slot: u32,
    table: u32,
) -> u32 {{
    if (params.cull.x != 1u) {{ return light_cull_token(table, slot); }}
    let word = light_cull_tile_word(light_cull_tile_index(pixel, extent));
    if (light_cull_load(word) == LIGHT_CULL_TILE_FULL) {{ return light_cull_token(table, slot); }}
    return light_cull_load(word + 1u + slot);
}}
"#,
    tile = LIGHT_CULL_TILE,
    cap = LIGHT_CULL_TOKEN_CAP,
    stride = LIGHT_CULL_TILE_STRIDE,
    tex_width = LIGHT_CULL_TEX_WIDTH,
    range_margin = format_f32_literal(LIGHT_CULL_RANGE_MARGIN),
    range_epsilon = format_f32_literal(LIGHT_CULL_RANGE_EPSILON),
    min_illuminance = format_f32_literal(LIGHT_CULL_MIN_ILLUMINANCE),
    area_epsilon = format_f32_literal(LIGHT_CULL_AREA_EPSILON),
    lum_r = format_f32_literal(LIGHT_CULL_LUMINANCE[0]),
    lum_g = format_f32_literal(LIGHT_CULL_LUMINANCE[1]),
    lum_b = format_f32_literal(LIGHT_CULL_LUMINANCE[2]),
    table_directional = LIGHT_CULL_TABLE_DIRECTIONAL,
    table_punctual = LIGHT_CULL_TABLE_PUNCTUAL,
    table_area = LIGHT_CULL_TABLE_AREA,
    token_shift = LIGHT_CULL_TOKEN_SHIFT,
    token_mask = LIGHT_CULL_TOKEN_INDEX_MASK,
)
}

/// Formats a Rust constant as a WGSL float literal.
///
/// `{:?}` would print `1e-8`, which is legal WGSL but easy to misread as an
/// integer exponent form when reviewing a shader diff; a fixed eight-decimal
/// form keeps every cull constant uniform.
fn format_f32_literal(value: f32) -> String {
    format!("{value:.8}")
}

pub(crate) const LIGHTING_COMPOSITE_WGSL: &str = r#"
// WESL's EscapeMangler keeps imported BRDF types module-qualified. These
// aliases bridge the raw runtime entry code to that linked, canonical ABI.
alias SurfaceSample = _2prism_render_app_shaders_brdf_SurfaceSample;
alias ShadingFrame = _2prism_render_app_shaders_brdf_ShadingFrame;
alias DirectLightSample = _2prism_render_app_shaders_brdf_DirectLightSample;
alias PrincipledPre = _2prism_render_app_shaders_brdf_PrincipledPre;
alias PrismSurfaceParameters = _2prism_render_material_shaders_material_PrismSurfaceParameters;
alias PrismMaterialHeader = _2prism_render_material_shaders_material_PrismMaterialHeader;

// The identity pass owns execution-table validation. The composite consumes
// only the admitted tuple and the material payload, which keeps the hot pass
// within the storage-buffer limits of Metal-class devices.
fn composite_vec4_is_finite(value: vec4<f32>) -> bool {
    return finite(value.x) && finite(value.y) && finite(value.z) && finite(value.w);
}

// Material packing is lossless at the word level, so malformed float payloads
// must be rejected before any BRDF branch can observe them. This is the
// composite-side defense-in-depth check for the published surface snapshot.
fn composite_surface_is_finite(parameters: PrismSurfaceParameters) -> bool {
    return composite_vec4_is_finite(parameters.base_color)
        && composite_vec4_is_finite(parameters.emission_color)
        && finite(parameters.emission_luminance)
        && finite(parameters.base_metalness)
        && finite(parameters.specular_roughness)
        && finite(parameters.specular_weight)
        && finite(parameters.ambient_occlusion)
        && finite(parameters.normal_scale)
        && finite(parameters.alpha_cutoff)
        && finite(parameters.base_weight)
        && finite(parameters.base_diffuse_roughness)
        && composite_vec4_is_finite(parameters.specular_color)
        && finite(parameters.specular_ior)
        && finite(parameters.thin_walled)
        && finite(parameters.geometry_opacity)
        && finite(parameters.transmission_weight)
        && finite(parameters.thickness)
        && finite(parameters.coat_weight)
        && finite(parameters.coat_roughness)
        && finite(parameters.coat_ior)
        && composite_vec4_is_finite(parameters.coat_color)
        && finite(parameters.coat_roughness_anisotropy)
        && finite(parameters.coat_darkening)
        && finite(parameters.anisotropy)
        && finite(parameters.anisotropy_rotation)
        && finite(parameters.fuzz_weight)
        && finite(parameters.fuzz_roughness)
        && composite_vec4_is_finite(parameters.fuzz_color)
        && finite(parameters.subsurface_weight)
        && composite_vec4_is_finite(parameters.subsurface_color)
        && finite(parameters.subsurface_radius)
        && composite_vec4_is_finite(parameters.subsurface_radius_scale)
        && finite(parameters.subsurface_scatter_anisotropy)
        && finite(parameters.index_of_refraction)
        && finite(parameters.transmission_dispersion_scale)
        && composite_vec4_is_finite(parameters.transmission_color)
        && composite_vec4_is_finite(parameters.transmission_scatter)
        && finite(parameters.thin_film_weight)
        && finite(parameters.thin_film_thickness)
        && finite(parameters.thin_film_ior)
        && finite(parameters.transmission_scatter_anisotropy)
        && finite(parameters.transmission_dispersion_abbe_number)
        && finite(parameters.npr_face_softness)
        && finite(parameters.npr_stylized_ramp_softness)
        && finite(parameters.npr_stylized_specular_scale)
        && finite(parameters.npr_stylized_rim_scale)
        && finite(parameters.glint_weight)
        && finite(parameters.glint_roughness)
        && finite(parameters.glint_density)
        && finite(parameters.glint_bin_half_width)
        && finite(parameters.measured_weight)
        && finite(parameters.measured_phi_d)
        && finite(parameters.measured_scale);
}

struct CameraView {
    position: vec4<f32>,
};

@group(0) @binding(5)
var<uniform> camera_view: CameraView;

@group(0) @binding(4)
var<storage, read> gi: array<vec4<f32>>;

@group(1) @binding(0)
var position_x_gbuffer: texture_2d<f32>;
@group(1) @binding(1)
var position_y_gbuffer: texture_2d<f32>;
@group(1) @binding(2)
var position_z_gbuffer: texture_2d<f32>;
@group(1) @binding(3)
var normal_gbuffer: texture_2d<f32>;
@group(1) @binding(4)
var albedo_gbuffer: texture_2d<f32>;
@group(1) @binding(5)
var surface_id_gbuffer: texture_2d<u32>;
@group(1) @binding(6)
var<storage, read_write> surface_identity_response: array<u32>;
@group(1) @binding(7)
var hdr_target: texture_storage_2d<rgba16float, write>;

// --- Arbitrary output variables (AOV) -------------------------------------
//
// The named AOV channels share one storage texture stacked as row bands:
// channel `layer` owns rows `layer * height .. layer * height + height`, so a
// single `copy_texture_to_buffer` of the whole texture reads every plane back
// (array textures are opaque to the frame capture hook). The composite writes
// them only from the AOV-enabled shader variant (`AOV_ENABLED`), so the shipped
// single-plane frame stays byte-identical to the pre-AOV composite: the plain
// variant folds every store below away at compile time and binds a 1x1
// placeholder instead of a plane stack.
@group(1) @binding(8)
var aov_target: texture_storage_2d<rgba16float, write>;

// --- Forward+ tile light list ---------------------------------------------
//
// `prism-lighting-light-cull` writes one record per 16x16 tile into this flat
// texture (see `light_cull_common_wgsl`), and the punctual loop below reads the
// record of the pixel's own tile. `read_write` — not `read` — because the cull
// pass shares this one binding with the composite: one layout entry, one view,
// one transition, and the frame graph orders the writer before this pass. The
// `r32uint` format is in the WebGPU read-write storage set, so the shared
// read-write access needs no optional feature.
@group(1) @binding(13)
var cull_tiles: texture_storage_2d<r32uint, read_write>;

/// Height of one AOV plane in the stacked texture.
fn aov_plane_height() -> i32 {
    return i32(textureDimensions(aov_target).y) / i32(AOV_LAYERS);
}

/// Stores one channel of one pixel into its stacked plane.
fn aov_store_plane(pixel: vec2<i32>, layer: u32, value: vec4<f32>) {
    if (!AOV_ENABLED) {
        return;
    }
    let origin_y = i32(layer) * aov_plane_height();
    textureStore(aov_target, vec2<i32>(pixel.x, pixel.y + origin_y), value);
}

/// Clears every plane of one pixel.
///
/// Called once before the surface is reconstructed: the composite has a dozen
/// early exits that publish no radiance, and zeroing here makes each of them
/// publish zero AOV values without repeating the clear at every `return`.
fn aov_clear_planes(pixel: vec2<i32>) {
    for (var layer = 0u; layer < AOV_LAYERS; layer += 1u) {
        aov_store_plane(pixel, layer, vec4<f32>(0.0));
    }
}

/// Illuminance-weighted directional shadow visibility of the current pixel.
///
/// `var<private>` is per-invocation state, so the directional loop accumulates
/// here and the final store reads one resolved scalar. A pixel that receives no
/// directional light reports `1.0` (fully lit) rather than `0.0`, because an
/// absent light is not an occluded one.
var<private> aov_shadow_visibility_sum: f32 = 0.0;
var<private> aov_shadow_weight_sum: f32 = 0.0;

fn aov_reset_shadow_visibility() {
    aov_shadow_visibility_sum = 0.0;
    aov_shadow_weight_sum = 0.0;
}

fn aov_accumulate_shadow_visibility(visibility: f32, illuminance: vec3<f32>) {
    if (!AOV_ENABLED) {
        return;
    }
    let weight = max(dot(illuminance, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0);
    aov_shadow_visibility_sum = aov_shadow_visibility_sum + visibility * weight;
    aov_shadow_weight_sum = aov_shadow_weight_sum + weight;
}

fn aov_resolved_shadow_visibility() -> f32 {
    if (aov_shadow_weight_sum > 0.0) {
        return clamp(aov_shadow_visibility_sum / aov_shadow_weight_sum, 0.0, 1.0);
    }
    return 1.0;
}

/// Share of the direct lane that belongs to the diffuse slab.
///
/// The composite folds every direct light into one radiance lane, so the split
/// uses the BRDF's own `OpenPBR` slab weight
/// (`(1 - e_dielectric) * (1 - metallic)`, `native/brdf.wesl:1299`) instead of
/// re-running each lobe. `direct_specular` is the exact `f32` remainder, so the
/// two lanes add back to `direct` exactly; this is an energy split, not a
/// per-lobe reconstruction.
fn aov_direct_diffuse_weight(
    surface: SurfaceSample,
    frame: ShadingFrame,
    program_kind: u32,
) -> f32 {
    // Fully mode AOV is the whole reason this is called, so the disabled variant
    // must fold the slab evaluation away instead of paying for it per pixel.
    if (!AOV_ENABLED) {
        return 1.0;
    }
    if (program_kind != 0u) {
        // NPR, unlit, and registered programs have no principled slab weight;
        // their whole direct lane is reported as diffuse.
        return 1.0;
    }
    let pre = composite_principled_pre(surface, frame);
    let metallic = clamp(surface.metallic, 0.0, 1.0);
    return clamp((1.0 - clamp(pre.e_dielectric.x, 0.0, 1.0)) * (1.0 - metallic), 0.0, 1.0);
}

/// Walks every named output channel to its own plane.
///
/// Layer order is the discriminant order of `crate::aov::AovChannel`, which the
/// CPU side reads back unchanged.
fn aov_store_response(
    pixel: vec2<i32>,
    response: CompositeResponseOutput,
    direct_diffuse_weight: f32,
    shadow_visibility: f32,
) {
    if (!AOV_ENABLED) {
        return;
    }
    let direct = vec3<f32>(response.words[0], response.words[1], response.words[2]);
    let indirect = vec3<f32>(response.words[3], response.words[4], response.words[5]);
    let reflection = vec3<f32>(response.words[6], response.words[7], response.words[8]);
    let transmission = vec3<f32>(response.words[9], response.words[10], response.words[11]);
    let emission = vec3<f32>(response.words[12], response.words[13], response.words[14]);
    let diffuse = direct * direct_diffuse_weight;
    aov_store_plane(pixel, 0u, vec4<f32>(diffuse, 1.0));
    aov_store_plane(pixel, 1u, vec4<f32>(direct - diffuse, 1.0));
    aov_store_plane(pixel, 2u, vec4<f32>(indirect, 1.0));
    aov_store_plane(pixel, 3u, vec4<f32>(reflection, 1.0));
    aov_store_plane(pixel, 4u, vec4<f32>(transmission, 1.0));
    aov_store_plane(pixel, 5u, vec4<f32>(emission, 1.0));
    // Scalar plane convention (mirrored by `AovSet::set_sample`): the value is
    // replicated to green and blue so a reader that samples any RGB component
    // sees the visibility, and alpha stays at coverage.
    aov_store_plane(
        pixel,
        6u,
        vec4<f32>(shadow_visibility, shadow_visibility, shadow_visibility, 1.0),
    );
}
@group(1) @binding(9)
var surface_data_gbuffer: texture_2d<f32>;
@group(1) @binding(10)
var sampled_material_a_gbuffer: texture_2d<f32>;
@group(1) @binding(11)
var sampled_material_b_gbuffer: texture_2d<f32>;
@group(1) @binding(12)
var sampled_material_c_gbuffer: texture_2d<u32>;

fn composite_load_surface_identity(index: u32) -> SurfaceIdentity {
    let base = index * 16u;
    return SurfaceIdentity(
        surface_identity_response[base],
        surface_identity_response[base + 1u],
        surface_identity_response[base + 2u],
        surface_identity_response[base + 3u],
        surface_identity_response[base + 4u],
        surface_identity_response[base + 5u],
        surface_identity_response[base + 6u],
        surface_identity_response[base + 7u],
        surface_identity_response[base + 8u],
        surface_identity_response[base + 9u],
        surface_identity_response[base + 10u],
        surface_identity_response[base + 11u],
        surface_identity_response[base + 12u],
        surface_identity_response[base + 13u],
        surface_identity_response[base + 14u],
        surface_identity_response[base + 15u],
    );
}

fn composite_store_response(index: u32, response: CompositeResponseOutput) {
    let base = index * 16u;
    for (var word = 0u; word < 16u; word += 1u) {
        surface_identity_response[base + word] = bitcast<u32>(response.words[word]);
    }
}

const COMPOSITE_MATERIAL_C_FLAG_SURFACE_VALID: u32 = 1u;
const COMPOSITE_MATERIAL_C_FLAG_TEXTURE_CONTRACT_VALID: u32 = 2u;
const COMPOSITE_MATERIAL_C_FLAG_HAS_NORMAL_MAP: u32 = 4u;
const COMPOSITE_MATERIAL_C_FLAG_HAS_CLEARCOAT_NORMAL: u32 = 8u;
const COMPOSITE_MATERIAL_C_FLAG_UV_GRADIENTS_VALID: u32 = 16u;

struct CompositeMaterialC {
    coat_normal_oct: vec2<f32>,
    coat_roughness: f32,
    flags: u32,
}

fn composite_unpack_material_c(encoded: u32) -> CompositeMaterialC {
    return CompositeMaterialC(
        vec2<f32>(
            f32(encoded & 0xffu) / 255.0,
            f32((encoded >> 8u) & 0xffu) / 255.0,
        ),
        f32((encoded >> 16u) & 0xffu) / 255.0,
        (encoded >> 24u) & 0xffu,
    );
}

fn composite_material_c_has_flag(value: CompositeMaterialC, flag: u32) -> bool {
    return (value.flags & flag) != 0u;
}

fn composite_decode_oct_normal(encoded: vec2<f32>) -> vec3<f32> {
    let p = encoded * 2.0 - vec2<f32>(1.0);
    var n = vec3<f32>(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) {
        let reflected = (1.0 - abs(n.yx))
            * vec2<f32>(select(-1.0, 1.0, n.x >= 0.0), select(-1.0, 1.0, n.y >= 0.0));
        n.x = reflected.x;
        n.y = reflected.y;
    }
    return normalize_or(n, vec3<f32>(0.0, 1.0, 0.0));
}

fn composite_basis_tangent(normal_input: vec3<f32>) -> vec3<f32> {
    let normal = normalize_or(normal_input, vec3<f32>(0.0, 1.0, 0.0));
    let reference = select(
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(1.0, 0.0, 0.0),
        abs(normal.y) > 0.9,
    );
    return normalize_or(cross(reference, normal), vec3<f32>(1.0, 0.0, 0.0));
}

fn composite_basis_bitangent(normal_input: vec3<f32>, tangent: vec3<f32>) -> vec3<f32> {
    let normal = normalize_or(normal_input, vec3<f32>(0.0, 1.0, 0.0));
    return normalize_or(cross(normal, tangent), vec3<f32>(0.0, 0.0, 1.0));
}

fn composite_area_source_cosine(light: AreaLight, point: vec3<f32>, direction: vec3<f32>) -> f32 {
    if (light.shape_kind.x == 0u || light.shape_kind.x == 1u) {
        return max(
            dot(
                normalize_or(light.vector_a.xyz, vec3<f32>(0.0, -1.0, 0.0)),
                -direction,
            ),
            0.0,
        );
    }
    let axis = normalize_or(light.vector_a.xyz - light.origin.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let center = mix(light.origin.xyz, light.vector_a.xyz, 0.5);
    let radial = normalize_or(point - center, basis_tangent(axis));
    return max(dot(radial, -direction), 0.0);
}

struct CompositeMaskValue {
    valid: bool,
    value: f32,
}

fn composite_mask_value(
    identity: SurfaceIdentity,
    uv: vec2<f32>,
    footprint: f32,
    gradients: vec4<f32>,
) -> CompositeMaskValue {
    if (identity.right_program_index == 0xffffffffu) {
        return CompositeMaskValue(true, 0.0);
    }
    if (identity.mask_kind == 5u) {
        let header = composite_material_headers[identity.material_index];
        if (identity.mask_index > 3u) {
            return CompositeMaskValue(false, 0.0);
        }
        var raw = 0.0;
        if (identity.mask_index == 0u) {
            raw = bitcast<f32>(header.dynamic_wetness);
        } else if (identity.mask_index == 1u) {
            raw = bitcast<f32>(header.dynamic_snow);
        } else if (identity.mask_index == 2u) {
            raw = bitcast<f32>(header.dynamic_damage);
        } else {
            raw = bitcast<f32>(header.dynamic_dissolve);
        }
        if (!finite(raw) || raw < 0.0 || raw > 1.0) {
            return CompositeMaskValue(false, 0.0);
        }
        return CompositeMaskValue(true, raw);
    }
    let sampled = composite_sample_mask_value(
        composite_material_headers[identity.material_index],
        identity.mask_kind,
        identity.mask_index,
        uv,
        footprint,
        gradients,
    );
    return CompositeMaskValue(sampled.x > 0.5, sampled.y);
}

fn composite_lerp(left: f32, right: f32, mask: f32) -> f32 {
    if (mask == 0.0) { return left; }
    if (mask == 1.0) { return right; }
    return left + (right - left) * mask;
}

fn composite_lerp3(left: vec3<f32>, right: vec3<f32>, mask: f32) -> vec3<f32> {
    if (mask == 0.0) { return left; }
    if (mask == 1.0) { return right; }
    return left + (right - left) * mask;
}

fn composite_blend_contract_is_valid(identity: SurfaceIdentity) -> bool {
    if (identity.right_program_index == 0xffffffffu
        || identity.right_program_id == 0xffffffffu
        || identity.left_program_kind > 3u
        || identity.right_program_kind > 3u
        || identity.blended_channels == 0u
        || (identity.blended_channels & ~31u) != 0u
        || identity.blend_domain > 2u
        || identity.mask_kind < 1u
        || identity.mask_kind > 5u
        || (identity.mask_kind == 4u && identity.mask_index != 0u)
        || (identity.mask_kind == 5u && identity.mask_index > 3u)
        || identity.mask_kind == 2u
        || identity.mask_kind == 3u) {
        return false;
    }
    if (identity.blend_domain == 0u && identity.blended_channels != 31u) {
        return false;
    }
    if (identity.blend_domain == 1u && identity.blended_channels != 1u) {
        return false;
    }
    let builtin_pair = identity.left_program_kind < 3u
        && identity.right_program_kind < 3u;
    if (!builtin_pair && identity.left_program_kind != 3u
        && identity.right_program_kind != 3u) {
        return false;
    }
    return true;
}

fn composite_blend_response(
    left: CompositeResponseOutput,
    right: CompositeResponseOutput,
    identity: SurfaceIdentity,
    mask: f32,
    alpha: f32,
) -> CompositeResponseOutput {
    var result = left;
    let channels = identity.blended_channels;
    if ((channels & 1u) != 0u) {
        let left_direct = vec3<f32>(left.words[0], left.words[1], left.words[2]);
        let right_direct = vec3<f32>(right.words[0], right.words[1], right.words[2]);
        let direct = composite_lerp3(left_direct, right_direct, mask);
        result.words[0] = direct.x;
        result.words[1] = direct.y;
        result.words[2] = direct.z;
    }
    if ((channels & 2u) != 0u) {
        result.words[3] = composite_lerp(left.words[3], right.words[3], mask);
        result.words[4] = composite_lerp(left.words[4], right.words[4], mask);
        result.words[5] = composite_lerp(left.words[5], right.words[5], mask);
    }
    if ((channels & 4u) != 0u) {
        result.words[6] = composite_lerp(left.words[6], right.words[6], mask);
        result.words[7] = composite_lerp(left.words[7], right.words[7], mask);
        result.words[8] = composite_lerp(left.words[8], right.words[8], mask);
    }
    if ((channels & 8u) != 0u) {
        result.words[9] = composite_lerp(left.words[9], right.words[9], mask);
        result.words[10] = composite_lerp(left.words[10], right.words[10], mask);
        result.words[11] = composite_lerp(left.words[11], right.words[11], mask);
    }
    if ((channels & 16u) != 0u) {
        result.words[12] = composite_lerp(left.words[12], right.words[12], mask);
        result.words[13] = composite_lerp(left.words[13], right.words[13], mask);
        result.words[14] = composite_lerp(left.words[14], right.words[14], mask);
    }
    // Native opaque coverage is the shared alpha contract. It is not part of
    // the radiance channel mask and therefore never lerps from authored alpha.
    result.words[15] = alpha;
    return result;
}

struct CompositeProgramEvaluation {
    valid: bool,
    response: CompositeResponseOutput,
}

// Registered responses must see the same texture-folded values as builtin
// responses. Preserve fields that are not shade-time sampled, while replacing
// every response input represented by the resolved SurfaceSample.
fn composite_parameters_from_sampled_surface(
    authored: PrismSurfaceParameters,
    surface: SurfaceSample,
) -> PrismSurfaceParameters {
    var sampled = authored;
    sampled.base_color = vec4<f32>(surface.base_color, authored.base_color.w);
    sampled.emission_color = vec4<f32>(surface.emissive, 1.0);
    sampled.emission_luminance = 1.0;
    sampled.base_metalness = surface.metallic;
    sampled.specular_roughness = surface.perceptual_roughness;
    sampled.specular_weight = surface.specular_weight;
    sampled.ambient_occlusion = surface.ambient_occlusion;
    sampled.base_weight = surface.base_weight;
    sampled.base_diffuse_roughness = surface.diffuse_roughness;
    sampled.specular_color = vec4<f32>(surface.specular_color, authored.specular_color.w);
    sampled.specular_ior = surface.specular_ior;
    sampled.transmission_weight = surface.transmission;
    sampled.thickness = surface.thickness;
    sampled.transmission_color = vec4<f32>(surface.transmission_color, authored.transmission_color.w);
    sampled.transmission_scatter = vec4<f32>(surface.transmission_scatter, authored.transmission_scatter.w);
    sampled.transmission_scatter_anisotropy = surface.transmission_scatter_anisotropy;
    sampled.transmission_dispersion_scale = surface.dispersion;
    sampled.transmission_dispersion_abbe_number = surface.transmission_dispersion_abbe_number;
    sampled.index_of_refraction = surface.index_of_refraction;
    sampled.coat_weight = surface.clearcoat;
    sampled.coat_roughness = surface.clearcoat_roughness;
    sampled.coat_ior = surface.coat_ior;
    sampled.coat_color = vec4<f32>(surface.coat_color, authored.coat_color.w);
    sampled.coat_roughness_anisotropy = surface.coat_roughness_anisotropy;
    sampled.coat_darkening = surface.coat_darkening;
    sampled.anisotropy = surface.anisotropy;
    sampled.anisotropy_rotation = surface.anisotropy_rotation;
    sampled.fuzz_weight = surface.sheen;
    sampled.fuzz_roughness = surface.fuzz_roughness;
    sampled.fuzz_color = vec4<f32>(surface.fuzz_color, authored.fuzz_color.w);
    sampled.subsurface_weight = surface.subsurface;
    sampled.subsurface_color = vec4<f32>(surface.subsurface_color, authored.subsurface_color.w);
    sampled.subsurface_radius = surface.subsurface_radius;
    sampled.subsurface_radius_scale = vec4<f32>(
        surface.subsurface_radius_scale,
        authored.subsurface_radius_scale.w,
    );
    sampled.subsurface_scatter_anisotropy = surface.scatter_anisotropy;
    sampled.thin_film_weight = surface.iridescence;
    sampled.thin_film_thickness = surface.iridescence_thickness_nm * 0.001;
    sampled.thin_film_ior = surface.iridescence_ior;
    sampled.glint_weight = surface.glint_weight;
    sampled.glint_roughness = surface.glint_roughness;
    sampled.glint_density = surface.glint_density;
    sampled.glint_bin_half_width = surface.glint_bin_half_width;
    return sampled;
}

fn composite_evaluate_program(
    program_kind: u32,
    program_id: u32,
    pixel: vec2<u32>,
    surface: SurfaceSample,
    frame: ShadingFrame,
    world_position: vec3<f32>,
    identity: SurfaceIdentity,
    npr_modifiers: vec3<f32>,
    parameters: PrismSurfaceParameters,
    uv: vec2<f32>,
    footprint: f32,
    gradients: vec4<f32>,
    alpha: f32,
) -> CompositeProgramEvaluation {
    var result = CompositeProgramEvaluation(false, composite_response_zero());
    if (program_kind == 1u) {
        var direct = vec3<f32>(0.0);
        if (params.flags.x == 1u || params.flags.x == 3u) {
            let directional_count = min(params.counts.y, 1024u);
            for (var index = 0u; index < directional_count; index += 1u) {
                let light = lights.directionals[index];
                let to_light = normalize_or(light.direction_to_light, frame.normal);
                let sample = composite_make_direct_light(
                    to_light,
                    light.illuminance,
                    clamp(light.visibility, 0.0, 1.0)
                        * shadow_visibility(index, world_position, frame.normal, to_light, camera_view.position.xyz),
                );
                let channels = composite_evaluate_builtin_npr(surface, frame, sample, npr_modifiers);
                if (!channels.valid) { return result; }
                direct = direct + channels.direct;
            }

            let punctual_count = min(params.counts.z, 1024u);
            // Forward+ tile list: `visit_count` is `punctual_count` unless this
            // pixel's tile carries a bounded list, so the total-light frame runs
            // the same loop in the same order as before the cull pass existed.
            let tile_extent = textureDimensions(hdr_target);
            let visit_count = light_cull_visit_count(pixel, tile_extent, punctual_count);
            for (var slot = 0u; slot < visit_count; slot += 1u) {
                // The record may list area tokens in the same budget, so the
                // punctual loop skips every token that names another table.
                let token = light_cull_light_index(
                    pixel, tile_extent, slot, LIGHT_CULL_TABLE_PUNCTUAL);
                if (light_cull_token_table(token) != LIGHT_CULL_TABLE_PUNCTUAL) { continue; }
                let index = light_cull_token_index(token);
                if (index >= punctual_count) { continue; }
                let light = lights.punctuals[index];
                let to_light = light.position_range.xyz - world_position;
                let distance_squared = dot(to_light, to_light);
                if (finite(distance_squared) && distance_squared > 1.0e-8) {
                    let direction = to_light * inverseSqrt(distance_squared);
                    let attenuation = punctual_attenuation(light, world_position);
                    // A punctual light's own map multiplies the sample's
                    // visibility, the same way a directional light's does, so
                    // both the opaque and the transmission lobe follow the
                    // shadow. Exactly one of the two samplers owns the light:
                    // `shadow_spot_visibility` returns `1.0` for a light with no
                    // cone and `shadow_point_visibility` returns `1.0` for a
                    // light with one, so the product is the owner's value
                    // *exactly* — and `1.0 * x == x` bit for bit, which is what
                    // keeps a frame with no point shadow identical to the frame
                    // before this path existed. A spot outside its cone or range,
                    // or a light with no map, gets `1.0` and changes nothing.
                    let punctual_shadow = shadow_spot_visibility(index, world_position, frame.normal, light)
                        * shadow_point_visibility(index, world_position, frame.normal, light);
                    // The AOV shadow plane reports what the frame actually
                    // shadowed, weighted by the illuminance that reached the
                    // pixel, exactly like the area lights below and the
                    // principled arm: a spot the culler dropped, or one whose
                    // layer this pixel's budget did not reach, contributes
                    // `1.0` and therefore does not darken the plane.
                    aov_accumulate_shadow_visibility(
                        punctual_shadow,
                        light.intensity_spot_scale.xyz * attenuation,
                    );
                    let sample = composite_make_direct_light(
                        direction,
                        light.intensity_spot_scale.xyz * attenuation,
                        punctual_shadow,
                    );
                    let channels = composite_evaluate_builtin_npr(surface, frame, sample, npr_modifiers);
                    if (!channels.valid) { return result; }
                    direct = direct + channels.direct;
                }
            }

            var area_shadow_budget: u32 = SHADOW_AREA_PIXEL_BUDGET;
            let area_count = min(params.flags.y, 1024u);
            // Area lights come from the same record as the punctuals above, so
            // this loop walks the same token list and keeps only its own table;
            // with the cull pass off the accessors return the identity mapping
            // and the loop is the untouched `0..area_count` one.
            let area_visit_count = light_cull_visit_count(pixel, tile_extent, area_count);
            for (var slot = 0u; slot < area_visit_count; slot += 1u) {
                let token = light_cull_light_index(
                    pixel, tile_extent, slot, LIGHT_CULL_TABLE_AREA);
                if (light_cull_token_table(token) != LIGHT_CULL_TABLE_AREA) { continue; }
                let index = light_cull_token_index(token);
                if (index >= area_count) { continue; }
                let light = lights.areas[index];
                let measure = area_measure(light);
                if (!finite(measure) || measure <= 0.0) { continue; }
                // One shadowed area light per pixel off this budget: the rest keep
                // their scalar visibility, which is the documented per-pixel cap
                // rather than a silently wrong shadow.
                var area_shadow = 1.0;
                if (area_shadow_budget > 0u) {
                    let area_slot = shadow_area_slot_index(index);
                    if (area_slot >= 0) {
                        area_shadow_budget = area_shadow_budget - 1u;
                        area_shadow = shadow_area_visibility(index, world_position, frame.normal);
                    }
                }
                for (var sample_index = 0u; sample_index < 4u; sample_index += 1u) {
                    let point = area_sample(light, sample_index);
                    let to_light = point - world_position;
                    let distance_squared = dot(to_light, to_light);
                    if (!finite(distance_squared) || distance_squared <= 1.0e-8) { continue; }
                    let direction = to_light * inverseSqrt(distance_squared);
                    let source_cosine = composite_area_source_cosine(light, point, direction);
                    let illuminance = light.radiance.xyz
                        * (measure * 0.25 * source_cosine / distance_squared);
                    // The shadow plane reports what the frame actually shadowed,
                    // so an area light contributes its shared per-light
                    // visibility weighted by the illuminance that reached this
                    // pixel. A light the per-pixel budget left unshadowed
                    // contributes `1.0`, which is the same thing the direct
                    // lane did with it.
                    aov_accumulate_shadow_visibility(area_shadow, illuminance);
                    let sample = composite_make_direct_light(
                        direction,
                        illuminance,
                        clamp(f32(light.shape_kind.y), 0.0, 1.0),
                    );
                    let channels = composite_evaluate_builtin_npr(surface, frame, sample, npr_modifiers);
                    if (!channels.valid) { return result; }
                    // Only the opaque lanes are shadowed: the transmission lobe is
                    // deliberately left at the artist's `visibility`, because a map of
                    // one emitter cannot model whether light scattered through the
                    // surface would have been blocked. `AREA_TRANSMISSION_LOBE_UNSHADOWED`
                    // names that limitation on the CPU side.
                    direct = direct + channels.direct * area_shadow;
                }
            }
        }
        result.response = composite_response_from_channels(
            direct,
            vec3<f32>(0.0),
            vec3<f32>(0.0),
            vec3<f32>(0.0),
            surface.emissive,
            alpha,
        );
        result.valid = true;
        return result;
    }
    if (program_kind == 2u) {
        let channels = composite_evaluate_builtin_unlit(surface);
        if (!channels.valid) { return result; }
        result.response = composite_response_from_channels(
            channels.direct,
            vec3<f32>(0.0),
            vec3<f32>(0.0),
            vec3<f32>(0.0),
            surface.emissive,
            alpha,
        );
        result.valid = true;
        return result;
    }
    if (program_kind == 3u) {
        return composite_evaluate_native_registered(
            pixel,
            surface,
            frame,
            world_position,
            identity,
            program_id,
            parameters,
            uv,
            footprint,
            gradients,
            alpha,
        );
    }
    if (program_kind != 0u) {
        return result;
    }

    let normal = frame.normal;
    let pre = composite_principled_pre(surface, frame);
    let emission = surface.emissive;
    var direct = vec3<f32>(0.0);
    var transmission = vec3<f32>(0.0);
    var indirect_diffuse = vec3<f32>(0.0);

    if (params.flags.x == 1u || params.flags.x == 3u) {
        let directional_count = min(params.counts.y, 1024u);
        for (var index = 0u; index < directional_count; index += 1u) {
            let light = lights.directionals[index];
            let to_light = normalize_or(light.direction_to_light, normal);
            // Bound before the light is built so the AOV shadow channel reads
            // exactly the visibility the direct lane was scaled by.
            let directional_visibility = clamp(light.visibility, 0.0, 1.0)
                * shadow_visibility(index, world_position, normal, to_light, camera_view.position.xyz);
            aov_accumulate_shadow_visibility(directional_visibility, light.illuminance);
            let sample = composite_make_direct_light(
                to_light,
                light.illuminance,
                directional_visibility,
            );
            let channels = composite_evaluate_builtin_direct(surface, frame, sample, pre);
            if (!channels.valid) { return result; }
            direct = direct + channels.direct;
            transmission = transmission + channels.transmission;
        }

        let punctual_count = min(params.counts.z, 1024u);
        // Principled twin of the NPR tile loop above; both must stay in sync.
        let tile_extent = textureDimensions(hdr_target);
        let visit_count = light_cull_visit_count(pixel, tile_extent, punctual_count);
        for (var slot = 0u; slot < visit_count; slot += 1u) {
            // Principled twin of the token filter in the NPR arm.
            let token = light_cull_light_index(
                pixel, tile_extent, slot, LIGHT_CULL_TABLE_PUNCTUAL);
            if (light_cull_token_table(token) != LIGHT_CULL_TABLE_PUNCTUAL) { continue; }
            let index = light_cull_token_index(token);
            if (index >= punctual_count) { continue; }
            let light = lights.punctuals[index];
            let to_light = light.position_range.xyz - world_position;
            let distance_squared = dot(to_light, to_light);
            if (finite(distance_squared) && distance_squared > 1.0e-8) {
                let direction = to_light * inverseSqrt(distance_squared);
                let attenuation = punctual_attenuation(light, world_position);
                // Principled twin of the NPR arm's punctual term: the map scales
                // the sample's visibility, so the direct and the transmission
                // lobe both follow it, exactly like a directional light. The
                // product is the owning sampler's value bit for bit — see the
                // NPR arm — so an unshadowed point light leaves the frame
                // unchanged.
                let punctual_shadow = shadow_spot_visibility(index, world_position, normal, light)
                    * shadow_point_visibility(index, world_position, normal, light);
                aov_accumulate_shadow_visibility(
                    punctual_shadow,
                    light.intensity_spot_scale.xyz * attenuation,
                );
                let sample = composite_make_direct_light(
                    direction,
                    light.intensity_spot_scale.xyz * attenuation,
                    punctual_shadow,
                );
                let channels = composite_evaluate_builtin_direct(surface, frame, sample, pre);
                if (!channels.valid) { return result; }
                direct = direct + channels.direct;
                transmission = transmission + channels.transmission;
            }
        }

        var area_shadow_budget: u32 = SHADOW_AREA_PIXEL_BUDGET;
        let area_count = min(params.flags.y, 1024u);
        // Principled twin of the NPR area loop.
        let area_visit_count = light_cull_visit_count(pixel, tile_extent, area_count);
        for (var slot = 0u; slot < area_visit_count; slot += 1u) {
            let token = light_cull_light_index(
                pixel, tile_extent, slot, LIGHT_CULL_TABLE_AREA);
            if (light_cull_token_table(token) != LIGHT_CULL_TABLE_AREA) { continue; }
            let index = light_cull_token_index(token);
            if (index >= area_count) { continue; }
            let light = lights.areas[index];
            let measure = area_measure(light);
            if (!finite(measure) || measure <= 0.0) { continue; }
            // One shadowed area light per pixel off this budget: the rest keep
            // their scalar visibility, which is the documented per-pixel cap
            // rather than a silently wrong shadow.
            var area_shadow = 1.0;
            if (area_shadow_budget > 0u) {
                let area_slot = shadow_area_slot_index(index);
                if (area_slot >= 0) {
                    area_shadow_budget = area_shadow_budget - 1u;
                    area_shadow = shadow_area_visibility(index, world_position, frame.normal);
                }
            }
            for (var sample_index = 0u; sample_index < 4u; sample_index += 1u) {
                let point = area_sample(light, sample_index);
                let to_light = point - world_position;
                let distance_squared = dot(to_light, to_light);
                if (!finite(distance_squared) || distance_squared <= 1.0e-8) { continue; }
                let direction = to_light * inverseSqrt(distance_squared);
                let source_cosine = composite_area_source_cosine(light, point, direction);
                let illuminance = light.radiance.xyz
                    * (measure * 0.25 * source_cosine / distance_squared);
                // The shadow plane reports what the frame actually shadowed,
                // so an area light contributes its shared per-light
                // visibility weighted by the illuminance that reached this
                // pixel. A light the per-pixel budget left unshadowed
                // contributes `1.0`, which is the same thing the direct
                // lane did with it.
                aov_accumulate_shadow_visibility(area_shadow, illuminance);
                let sample = composite_make_direct_light(
                    direction,
                    illuminance,
                    clamp(f32(light.shape_kind.y), 0.0, 1.0),
                );
                let channels = composite_evaluate_builtin_direct(surface, frame, sample, pre);
                if (!channels.valid) { return result; }
                // Only the opaque lanes are shadowed: the transmission lobe is
                // deliberately left at the artist's `visibility`, because a map of
                // one emitter cannot model whether light scattered through the
                // surface would have been blocked. `AREA_TRANSMISSION_LOBE_UNSHADOWED`
                // names that limitation on the CPU side.
                direct = direct + channels.direct * area_shadow;
                transmission = transmission + channels.transmission;
            }
        }
    }

    if ((params.flags.x == 2u || params.flags.x == 3u) &&
        identity.lighting_surface_index != 0xffffffffu &&
        identity.lighting_surface_index < params.counts.x &&
        identity.lighting_surface_index < arrayLength(&gi)) {
        // The GI producer supplies an uncomposed diffuse transport estimate.
        // Apply the material's sampled AO and diffuse mixture here, exactly
        // once, so texture-folded surface data reaches the indirect channel
        // without re-running the base BRDF or double-scaling the estimate.
        let occlusion = clamp(surface.ambient_occlusion, 0.0, 1.0);
        let diffuse_weight = 1.0 - clamp(surface.metallic, 0.0, 1.0);
        // The receiver is the pixel, not the slot: with a cell grid admitted the
        // slot is a whole `cell_size` square, so the read is bilinearly
        // reconstructed from the four nearest cell centres and gated on
        // geometry. Off the cell route (`params.gi.z == 0`) this is the exact
        // `gi[slot].xyz` read it replaced.
        indirect_diffuse = composite_gi_bilateral(
            pixel,
            world_position,
            frame.normal,
            identity.lighting_surface_index,
        ) * (occlusion * diffuse_weight);
    }
    // Split-sum environment reflection, added exactly once and never scaled by
    // AO or the diffuse metal weight: those only shape the diffuse lanes. The
    // provider returns exactly 0 when `REFLECTION_FLAG_ENVIRONMENT` is clear, so
    // a frame without an uploaded environment keeps the pre-wiring result
    // bit-for-bit. `f0` reproduces the canonical OpenPBR dielectric/metal mix
    // (`native/brdf.wesl:254-259`); the linked module's helper is name-mangled,
    // so the three lines are inlined here.
    let reflection_ior = clamp(surface.specular_ior, 1.0, 3.0);
    let reflection_r = (reflection_ior - 1.0) / (reflection_ior + 1.0);
    let reflection_f0_scalar =
        reflection_r * reflection_r * clamp(surface.specular_weight, 0.0, 1.0);
    let reflection_f0 = mix(
        vec3<f32>(reflection_f0_scalar) * surface.specular_color,
        surface.base_color,
        clamp(surface.metallic, 0.0, 1.0),
    );
    let reflection = composite_environment_reflection(
        frame.normal,
        frame.view,
        surface.perceptual_roughness,
        reflection_f0,
    );
    result.response = composite_response_from_channels(
        direct,
        indirect_diffuse,
        reflection,
        transmission,
        emission,
        alpha,
    );
    result.valid = true;
    return result;
}

fn composite_apply_optical_response(
    response: CompositeResponseOutput,
    optical: RegisteredOpticalResponse,
) -> CompositeResponseOutput {
    if (optical.directional) {
        let r = optical.response;
        return composite_response_from_channels(r.direct, r.indirect_diffuse,
            r.reflection, r.transmission, r.emission, r.alpha * response.words[15]);
    }
    var result = response;
    // Optical transport scales only the corresponding response channels.
    // Emission remains an independent source term and is never attenuated by
    // passive reflectance/transmittance.
    result.words[0] = response.words[0] * optical.reflectance.x;
    result.words[1] = response.words[1] * optical.reflectance.y;
    result.words[2] = response.words[2] * optical.reflectance.z;
    result.words[3] = response.words[3] * optical.reflectance.x;
    result.words[4] = response.words[4] * optical.reflectance.y;
    result.words[5] = response.words[5] * optical.reflectance.z;
    result.words[6] = response.words[6] * optical.reflectance.x;
    result.words[7] = response.words[7] * optical.reflectance.y;
    result.words[8] = response.words[8] * optical.reflectance.z;
    result.words[9] = response.words[9] * optical.transmittance.x;
    result.words[10] = response.words[10] * optical.transmittance.y;
    result.words[11] = response.words[11] * optical.transmittance.z;
    result.words[15] = response.words[15] * optical.coverage;
    return result;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let extent = textureDimensions(hdr_target);
    if (id.x >= extent.x || id.y >= extent.y) {
        return;
    }

    let pixel = vec2<i32>(id.xy);
    aov_reset_shadow_visibility();
    aov_clear_planes(pixel);
    let position = vec3<f32>(
        textureLoad(position_x_gbuffer, pixel, 0).x,
        textureLoad(position_y_gbuffer, pixel, 0).x,
        textureLoad(position_z_gbuffer, pixel, 0).x,
    );
    let surface_id = textureLoad(surface_id_gbuffer, pixel, 0).x;
    let identity_index = id.y * extent.x + id.x;
    let normal_sample = textureLoad(normal_gbuffer, pixel, 0);
    // Material slot zero is valid, so reject the explicitly cleared coverage
    // plane before consulting the slot.
    if (identity_index * 16u + 16u > arrayLength(&surface_identity_response)) {
        textureStore(hdr_target, pixel, vec4<f32>(0.0));
        return;
    }
    if (normal_sample.a <= 0.0 || surface_id == 0xffffffffu) {
        composite_store_response(identity_index, composite_response_zero());
        textureStore(hdr_target, pixel, vec4<f32>(0.0));
        return;
    }
    let identity = composite_load_surface_identity(identity_index);
    // Surface identity and response share one physical buffer. Load the
    // producer record before clearing its slot for the response writeback.
    composite_store_response(identity_index, composite_response_zero());
    if (identity.material_index != surface_id || identity.material_index == 0xffffffffu) {
        textureStore(hdr_target, pixel, vec4<f32>(0.0));
        return;
    }
    let material = prism_composite_material_surface(identity);
    if (!material.valid) {
        textureStore(hdr_target, pixel, vec4<f32>(0.0));
        return;
    }
    if (!composite_surface_is_finite(material.surface)
        || !finite(material.npr_modifiers.x)
        || !finite(material.npr_modifiers.y)
        || !finite(material.npr_modifiers.z)) {
        textureStore(hdr_target, pixel, vec4<f32>(0.0));
        return;
    }
    let world_position = position;
    let normal_input = normal_sample.xyz;
    let sampled_base_color = textureLoad(albedo_gbuffer, pixel, 0).xyz;
    let surface_data = textureLoad(surface_data_gbuffer, pixel, 0);
    let uv_gradients = textureLoad(sampled_material_a_gbuffer, pixel, 0);
    let sampled_material_b = textureLoad(sampled_material_b_gbuffer, pixel, 0);
    let sampled_material_c = composite_unpack_material_c(
        textureLoad(sampled_material_c_gbuffer, pixel, 0).x,
    );
    if (!finite(material.surface.base_weight) || !finite(material.surface.base_metalness) ||
        !finite(material.surface.transmission_weight) || !finite(material.surface.emission_luminance) ||
        !finite(camera_view.position.x) || !finite(camera_view.position.y) ||
        !finite(camera_view.position.z)) {
        textureStore(hdr_target, pixel, vec4<f32>(0.0));
        return;
    }
    let normal_length_squared = dot(normal_input, normal_input);
    if (!finite(world_position.x) || !finite(world_position.y) || !finite(world_position.z) ||
        !finite(normal_input.x) || !finite(normal_input.y) || !finite(normal_input.z) ||
        !finite(normal_length_squared) || normal_length_squared <= 1.0e-12 ||
        !finite(sampled_base_color.x) || !finite(sampled_base_color.y) ||
        !finite(sampled_base_color.z) || !finite(surface_data.x) ||
        !finite(surface_data.y) || !finite(surface_data.z) ||
        !finite(surface_data.w) || surface_data.w <= 0.0 ||
        !finite(uv_gradients.x) || !finite(uv_gradients.y) ||
        !finite(uv_gradients.z) || !finite(uv_gradients.w) ||
        !finite(sampled_material_b.x) || !finite(sampled_material_b.y) ||
        !finite(sampled_material_b.z) || !finite(sampled_material_b.w) ||
        !finite(sampled_material_c.coat_normal_oct.x) ||
        !finite(sampled_material_c.coat_normal_oct.y) ||
        !finite(sampled_material_c.coat_roughness) ||
        (sampled_material_c.flags & ~31u) != 0u ||
        !composite_material_c_has_flag(
            sampled_material_c,
            COMPOSITE_MATERIAL_C_FLAG_UV_GRADIENTS_VALID,
        ) ||
        !composite_material_c_has_flag(
            sampled_material_c,
            COMPOSITE_MATERIAL_C_FLAG_SURFACE_VALID,
        ) ||
        !composite_material_c_has_flag(
            sampled_material_c,
            COMPOSITE_MATERIAL_C_FLAG_TEXTURE_CONTRACT_VALID,
        )) {
        textureStore(hdr_target, pixel, vec4<f32>(0.0));
        return;
    }
    let normal = normalize_or(normal_input, vec3<f32>(0.0, 1.0, 0.0));

    // Re-run the canonical texture fold at composite time. The raster pass
    // stores a compact material GBuffer for early admission and normal
    // reconstruction, but it cannot carry every OpenPBR texture-modulated
    // field. Keeping this fold here makes direct/registered responses consume
    // the same complete material record as the surface encode and GI paths.
    let sampled_material = composite_sample_material(
        composite_material_headers[identity.material_index],
        material.surface,
        surface_data.xy,
        surface_data.w,
        uv_gradients,
    );
    if (!sampled_material.texture_contract_valid) {
        textureStore(hdr_target, pixel, vec4<f32>(0.0));
        return;
    }
    var surface = composite_surface_sample(material.surface);
    // Keep compact fields at their declared producer precision. Emission and
    // metallic now come from the complete fold; their former plane carries
    // the real UV Jacobian used by that same fold and every layer below.
    surface.base_color = sampled_base_color;
    surface.base_weight = sampled_material.base_weight;
    surface.diffuse_roughness = sampled_material.base_diffuse_roughness;
    surface.emissive = sampled_material.emissive * material.surface.emission_luminance;
    surface.metallic = sampled_material.metallic;
    surface.perceptual_roughness = sampled_material_b.x;
    surface.specular_weight = sampled_material.specular_weight;
    surface.specular_color = sampled_material.specular_color;
    surface.specular_ior = sampled_material.specular_ior;
    surface.transmission = sampled_material.transmission_weight;
    surface.index_of_refraction = sampled_material.index_of_refraction;
    surface.dispersion = sampled_material.transmission_dispersion_scale;
    surface.transmission_color = sampled_material.transmission_color;
    surface.transmission_scatter = sampled_material.transmission_scatter;
    surface.transmission_scatter_anisotropy = sampled_material.transmission_scatter_anisotropy;
    surface.transmission_dispersion_abbe_number = sampled_material.transmission_dispersion_abbe_number;
    surface.coat_darkening = sampled_material.coat_darkening;
    surface.scatter_anisotropy = sampled_material.subsurface_scatter_anisotropy;
    surface.ambient_occlusion = sampled_material_b.y;
    surface.clearcoat = sampled_material_b.z;
    surface.clearcoat_roughness = sampled_material_c.coat_roughness;
    surface.coat_ior = sampled_material.coat_ior;
    surface.coat_color = sampled_material.coat_color;
    surface.coat_roughness_anisotropy = sampled_material.coat_roughness_anisotropy;
    surface.sheen = sampled_material.fuzz_weight;
    surface.fuzz_roughness = sampled_material.fuzz_roughness;
    surface.fuzz_color = sampled_material.fuzz_color;
    surface.subsurface = sampled_material.subsurface_weight;
    surface.subsurface_color = sampled_material.subsurface_color;
    surface.subsurface_radius = sampled_material.subsurface_radius;
    surface.subsurface_radius_scale = sampled_material.subsurface_radius_scale;
    surface.thickness = sampled_material.thickness;
    surface.anisotropy = sampled_material.anisotropy;
    surface.anisotropy_rotation = sampled_material.anisotropy_rotation;
    surface.normal_variance = sampled_material_b.w;
    surface.iridescence = sampled_material.thin_film_weight;
    surface.iridescence_thickness_nm = sampled_material.thin_film_thickness * 1000.0;
    surface.iridescence_ior = sampled_material.thin_film_ior;
    surface.coat_normal = select(
        vec3<f32>(0.0),
        composite_decode_oct_normal(sampled_material_c.coat_normal_oct),
        composite_material_c_has_flag(
            sampled_material_c,
            COMPOSITE_MATERIAL_C_FLAG_HAS_CLEARCOAT_NORMAL,
        ),
    );
    let tangent_reference = composite_basis_tangent(normal);
    let tangent_bitangent = composite_basis_bitangent(normal, tangent_reference);
    let tangent_angle = surface_data.z;
    let tangent = normalize_or(
        tangent_reference * cos(tangent_angle) + tangent_bitangent * sin(tangent_angle),
        tangent_reference,
    );
    let bitangent = composite_basis_bitangent(normal, tangent);
    let view = normalize_or(camera_view.position.xyz - world_position, normal);
    let frame = composite_make_shading_frame(normal, view, tangent, bitangent);
    let sampled_parameters = composite_parameters_from_sampled_surface(
        material.surface,
        surface,
    );
    // These are canonical shade-time inputs. Keep them in the resolved
    // surface, even when the current BRDF permutation does not use glints;
    // invalid UV/footprint data is rejected above instead of replaced.
    surface.glint_cell = surface_data.xy;
    surface.glint_footprint_area = abs(uv_gradients.x * uv_gradients.w - uv_gradients.y * uv_gradients.z);
    let optical_program_index = composite_execution_plans[identity.execution_plan_index].optical_program_index;
    var optical: RegisteredOpticalResponse;
    if (optical_program_index != 0xffffffffu) {
        optical = composite_evaluate_native_optical(
            surface, frame, world_position, identity, optical_program_index,
            sampled_parameters, surface_data.xy, surface_data.w, uv_gradients,
        );
        // Coverage is geometry, not a radiance multiplier. A legitimate hole
        // must publish no response, including emission and zero-alpha RGB.
        if (!optical.valid || !finite(optical.coverage)
            || optical.coverage <= 0.0 || optical.coverage > 1.0
            || (optical.directional && identity.right_program_index != 0xffffffffu)) {
            textureStore(hdr_target, pixel, vec4<f32>(0.0));
            return;
        }
    }
    var response = composite_response_zero();
    if (optical.directional) {
        let r = optical.response;
        response = composite_response_from_channels(
            r.direct, r.indirect_diffuse, r.reflection, r.transmission,
            r.emission, r.alpha * normal_sample.a,
        );
    } else {
        let left_evaluation = composite_evaluate_program(
            identity.left_program_kind,
            identity.left_program_id,
            id.xy,
            surface,
            frame,
            world_position,
            identity,
            material.npr_modifiers,
            sampled_parameters,
            surface_data.xy,
            surface_data.w,
            uv_gradients,
            normal_sample.a,
        );
        if (!left_evaluation.valid) {
            textureStore(hdr_target, pixel, vec4<f32>(0.0));
            return;
        }

        response = left_evaluation.response;
        if (identity.right_program_index != 0xffffffffu) {
            if (!composite_blend_contract_is_valid(identity)) {
                textureStore(hdr_target, pixel, vec4<f32>(0.0));
                return;
            }
            let header = composite_material_headers[identity.material_index];
            let mask = composite_mask_value(identity, surface_data.xy, surface_data.w, uv_gradients);
            if (!mask.valid) {
                textureStore(hdr_target, pixel, vec4<f32>(0.0));
                return;
            }
            let right_evaluation = composite_evaluate_program(
                identity.right_program_kind,
                identity.right_program_id,
                id.xy,
                surface,
                frame,
                world_position,
                identity,
                material.npr_modifiers,
                sampled_parameters,
                surface_data.xy,
                surface_data.w,
                uv_gradients,
                normal_sample.a,
            );
            if (!right_evaluation.valid) {
                textureStore(hdr_target, pixel, vec4<f32>(0.0));
                return;
            }
            response = composite_blend_response(
                left_evaluation.response,
                right_evaluation.response,
                identity,
                mask.value,
                normal_sample.a,
            );
        }

        if (optical_program_index != 0xffffffffu) {
            response = composite_apply_optical_response(response, optical);
        }
    }

    if (!composite_response_is_finite(response)) {
        textureStore(hdr_target, pixel, vec4<f32>(0.0));
        return;
    }
    let value = composite_response_radiance(response);
    if (!finite(value.x) || !finite(value.y) || !finite(value.z)) {
        textureStore(hdr_target, pixel, vec4<f32>(0.0));
        return;
    }
    composite_store_response(identity_index, response);
    aov_store_response(
        pixel,
        response,
        aov_direct_diffuse_weight(surface, frame, identity.left_program_kind),
        aov_resolved_shadow_visibility(),
    );
    textureStore(hdr_target, pixel, vec4<f32>(value, response.words[15]));
}
"#;

/// Builds the complete composite module for one execution-table generation.
/// The registered link is finite and already validated by the material crate;
/// it is inserted into the same fixed resource ABI as builtin responses.
fn build_composite_shader_source(response_link: Option<&str>, bindless: bool) -> String {
    build_composite_shader_source_with_aov(response_link, bindless, false)
}

/// The forward+ tile light-cull dispatch.
///
/// One invocation per 16x16 tile. The pass never shades: it only writes the
/// per-tile record the composite's punctual loop reads, so turning it on cannot
/// change a pixel on its own — only which lights the loop visits.
///
/// # Conservativeness
///
/// A light is left out of a tile's record only when its contribution to *every*
/// pixel of that tile is provably zero:
///
/// * `punctual_attenuation` is exactly `0` once the range window closes
///   (`d^2 >= range^2`), and the tile bound is the distance from the light to the
///   tile's axis-aligned box, which is at most the distance to any pixel inside
///   it. The margin in `LIGHT_CULL_RANGE_MARGIN` covers `f32` rounding.
/// * otherwise the illuminance upper bound `luminance / max(d^2, 1e-4)` uses the
///   box distance and leaves out the window, the spot cone and the visibility
///   clamp — all of which only reduce the contribution — so a light under
///   `LIGHT_CULL_MIN_ILLUMINANCE` cannot move a pixel by more than that bound.
///
/// * an area light is bounded instead of cut off. Its emitting geometry sits
///   inside a box (see `light_cull_area_bounds`), the composite sums four
///   sub-samples of `radiance * measure * 0.25 * source_cosine / d^2`, and both
///   `source_cosine` and the visibility clamp are at most one, so
///   `luminance(radiance) * measure / d^2` at the box-to-box gap bounds the whole
///   sum. A light is dropped only when that bound is below
///   `LIGHT_CULL_AREA_EPSILON`, an explicit budget rather than an empirical
///   threshold; a light whose bound cannot be computed (non-finite geometry,
///   negative radiance, unknown shape) is kept.
///
/// Directional lights are never culled and never take a token: they have no
/// range, so every tile would list them and the tag would only spend budget the
/// ranged tables need. The composite keeps its full directional loop.
const LIGHT_CULL_WGSL: &str = r#"
// `params` (group 0, binding 0) and `lights` (group 0, binding 1) come from
// `DIRECT_LIGHTING_COMMON_WGSL`, so the struct layouts and the light tables are
// the composite's, not a second copy that could drift.
@group(0) @binding(2) var cull_position_x: texture_2d<f32>;
@group(0) @binding(3) var cull_position_y: texture_2d<f32>;
@group(0) @binding(4) var cull_position_z: texture_2d<f32>;
@group(0) @binding(5) var cull_normal: texture_2d<f32>;
@group(0) @binding(6) var cull_tiles: texture_storage_2d<r32uint, read_write>;
// One counter per dispatch: tiles that could not be listed and therefore fall
// back to the full loop. It lives in its own buffer because WGSL storage
// textures have no atomics; the engine never waits for it, but a host that does
// read it can see whether the frame degraded.
@group(0) @binding(7) var<storage, read_write> cull_overflow: atomic<u32>;

/// Squared distance from a point to an axis-aligned box; `0` inside it.
fn light_cull_box_distance_squared(box_min: vec3<f32>, box_max: vec3<f32>, point: vec3<f32>) -> f32 {
    let outside = max(max(box_min - point, point - box_max), vec3<f32>(0.0));
    return dot(outside, outside);
}

/// Upper bound of the illuminance `light` can add anywhere inside the tile box.
///
/// `punctual_attenuation` is `1 / max(d^2, 1e-4)` scaled by factors that never
/// exceed one (range window squared, spot cone, visibility clamp), so dropping
/// them yields a value no pixel in the box can beat.
fn light_cull_illuminance_bound(
    light: PunctualLight,
    box_min: vec3<f32>,
    box_max: vec3<f32>,
) -> f32 {
    let distance_squared =
        light_cull_box_distance_squared(box_min, box_max, light.position_range.xyz);
    let intensity = max(light.intensity_spot_scale.xyz, vec3<f32>(0.0));
    let luminance = dot(intensity, LIGHT_CULL_LUMINANCE);
    return luminance / max(distance_squared, 1.0e-4);
}

/// Whether `light` can still move a pixel inside the tile box.
fn light_cull_is_relevant(
    light: PunctualLight,
    box_min: vec3<f32>,
    box_max: vec3<f32>,
) -> bool {
    let range = light.position_range.w;
    let distance_squared =
        light_cull_box_distance_squared(box_min, box_max, light.position_range.xyz);
    if (finite(range) && range > 0.0) {
        let range_squared = range * range;
        // `punctual_attenuation` is exactly zero past the window; the margin
        // keeps a light that is analytically at the cutoff in the record.
        if (distance_squared
            >= range_squared * (1.0 + LIGHT_CULL_RANGE_MARGIN) + LIGHT_CULL_RANGE_EPSILON) {
            return false;
        }
    }
    return light_cull_illuminance_bound(light, box_min, box_max) >= LIGHT_CULL_MIN_ILLUMINANCE;
}

/// Squared gap between two axis-aligned boxes; `0` when they touch or overlap.
fn light_cull_box_gap_squared(
    a_min: vec3<f32>,
    a_max: vec3<f32>,
    b_min: vec3<f32>,
    b_max: vec3<f32>,
) -> f32 {
    let gap = max(max(b_min - a_max, a_min - b_max), vec3<f32>(0.0));
    return dot(gap, gap);
}

struct LightCullAreaBounds {
    min: vec3<f32>,
    max: vec3<f32>,
    valid: bool,
}

/// Conservative axis-aligned bounds of an area light's emitting geometry.
///
/// * rect: `area_sample` places its four points at `origin ± (vector_b * shape.x
///   * u, vector_c * shape.y * v)` with `|u|, |v| <= 0.5774`, so the box from
///   `origin ± (|vector_b| * shape.x + |vector_c| * shape.y)` encloses all of
///   them and the whole rectangle besides.
/// * disk: `origin ± shape.x` (samples sit at half that radius).
/// * capsule: the samples lie within `shape.x` of the `origin`-`vector_a`
///   segment, so the segment's box inflated by `shape.x` encloses them.
///
/// A negative half-extent is rejected instead of folded through `abs`:
/// `area_measure` multiplies the rect's two half-extents and reports a *positive*
/// measure when both are negative, so a box built from `abs` would not describe
/// the mirrored rectangle the shader actually samples. Anything the box cannot
/// describe comes back `valid: false` and the light is kept.
fn light_cull_area_bounds(light: AreaLight) -> LightCullAreaBounds {
    var bounds = LightCullAreaBounds(vec3<f32>(0.0), vec3<f32>(0.0), false);
    if (!(light.shape.x >= 0.0) || !(light.shape.y >= 0.0)) {
        return bounds;
    }
    let radius = vec3<f32>(light.shape.x);
    let kind = light.shape_kind.x;
    if (kind == 0u) {
        let half = abs(light.vector_b.xyz) * light.shape.x
            + abs(light.vector_c.xyz) * light.shape.y;
        bounds.min = light.origin.xyz - half;
        bounds.max = light.origin.xyz + half;
    } else if (kind == 1u) {
        bounds.min = light.origin.xyz - radius;
        bounds.max = light.origin.xyz + radius;
    } else if (kind == 2u) {
        bounds.min = min(light.origin.xyz, light.vector_a.xyz) - radius;
        bounds.max = max(light.origin.xyz, light.vector_a.xyz) + radius;
    } else {
        return bounds;
    }
    // `NaN < 3e38` is false, so a non-finite corner lands here as invalid.
    let magnitude = max(abs(bounds.min), abs(bounds.max));
    bounds.valid = magnitude.x < 3.0e38 && magnitude.y < 3.0e38 && magnitude.z < 3.0e38;
    return bounds;
}

/// Upper bound of the illuminance `light` can add anywhere inside the tile box.
fn light_cull_area_illuminance_bound(
    light: AreaLight,
    bounds: LightCullAreaBounds,
    box_min: vec3<f32>,
    box_max: vec3<f32>,
) -> f32 {
    let measure = area_measure(light);
    let distance_squared =
        light_cull_box_gap_squared(box_min, box_max, bounds.min, bounds.max);
    let radiance = max(light.radiance.xyz, vec3<f32>(0.0));
    return dot(radiance, LIGHT_CULL_LUMINANCE) * measure
        / max(distance_squared, 1.0e-4);
}

/// Whether `light` can still move a pixel inside the tile box.
fn light_cull_area_is_relevant(
    light: AreaLight,
    box_min: vec3<f32>,
    box_max: vec3<f32>,
) -> bool {
    let bounds = light_cull_area_bounds(light);
    if (!bounds.valid) {
        return true;
    }
    let measure = area_measure(light);
    // The composite skips a non-finite or non-positive measure on every pixel,
    // so such a light contributes exactly nothing.
    if (!finite(measure) || measure <= 0.0) {
        return false;
    }
    // A negative radiance subtracts from the image, so a bound built from
    // `max(radiance, 0)` is not an upper bound: keep the light.
    if (!(light.radiance.x >= 0.0) || !(light.radiance.y >= 0.0)
        || !(light.radiance.z >= 0.0)) {
        return true;
    }
    let radiance = abs(light.radiance.xyz);
    if (!(radiance.x < 3.0e38) || !(radiance.y < 3.0e38) || !(radiance.z < 3.0e38)) {
        return true;
    }
    return light_cull_area_illuminance_bound(light, bounds, box_min, box_max)
        >= LIGHT_CULL_AREA_EPSILON;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let extent = textureDimensions(cull_position_x);
    let tiles_x = light_cull_tiles_x(extent);
    let tiles_y = (extent.y + LIGHT_CULL_TILE - 1u) / LIGHT_CULL_TILE;
    if (id.x >= tiles_x || id.y >= tiles_y) {
        return;
    }
    let tile_index = id.y * tiles_x + id.x;
    let base = light_cull_tile_word(tile_index);
    let punctual_count = min(params.counts.z, 1024u);
    let area_count = min(params.flags.y, 1024u);

    // The tile bound comes from the positions the composite actually shades,
    // not from a camera frustum: a light outside the frustum of a tile's pixels
    // can still reach them through transmission, so a frustum test here would
    // not be sound. Coverage is the normal GBuffer's alpha, the same gate the
    // composite's own early-out uses; a pixel with coverage but no admitted
    // material still widens the box, which only keeps more lights.
    let pixel_min = vec2<i32>(id.xy * LIGHT_CULL_TILE);
    let pixel_max =
        vec2<i32>(min((id.xy + vec2<u32>(1u, 1u)) * LIGHT_CULL_TILE, extent));
    let tile_width = max(pixel_max.x - pixel_min.x, 0);
    let tile_height = max(pixel_max.y - pixel_min.y, 0);
    let pixel_count = u32(tile_width) * u32(tile_height);

    var box_min = vec3<f32>(0.0);
    var box_max = vec3<f32>(0.0);
    var covered = false;
    var bounded = true;
    for (var offset = 0u; offset < pixel_count; offset += 1u) {
        let pixel = pixel_min
            + vec2<i32>(i32(offset) % tile_width, i32(offset) / tile_width);
        if (textureLoad(cull_normal, pixel, 0).a <= 0.0) {
            continue;
        }
        let position = vec3<f32>(
            textureLoad(cull_position_x, pixel, 0).x,
            textureLoad(cull_position_y, pixel, 0).x,
            textureLoad(cull_position_z, pixel, 0).x,
        );
        // A non-finite position has no meaningful distance to a light, so the
        // tile cannot be bounded: fall back to the full loop instead of guessing.
        let magnitude = abs(position);
        if (!(magnitude.x < 3.0e38) || !(magnitude.y < 3.0e38) || !(magnitude.z < 3.0e38)) {
            bounded = false;
            break;
        }
        if (!covered) {
            box_min = position;
            box_max = position;
            covered = true;
        } else {
            box_min = min(box_min, position);
            box_max = max(box_max, position);
        }
    }

    if (!bounded) {
        light_cull_store(base, LIGHT_CULL_TILE_FULL);
        atomicAdd(&cull_overflow, 1u);
        return;
    }
    // A tile with no covered pixel draws nothing: its record stays empty and the
    // composite never reaches the shading loop for it.
    if (!covered || (punctual_count + area_count) == 0u) {
        light_cull_store(base, 0u);
        return;
    }

    var kept = 0u;
    for (var index = 0u; index < punctual_count; index += 1u) {
        if (!light_cull_is_relevant(lights.punctuals[index], box_min, box_max)) {
            continue;
        }
        // Overflow is never a truncation: the tile asks for the untouched loop.
        if (kept == LIGHT_CULL_TOKEN_CAP) {
            light_cull_store(base, LIGHT_CULL_TILE_FULL);
            atomicAdd(&cull_overflow, 1u);
            return;
        }
        light_cull_store(
            base + 1u + kept,
            light_cull_token(LIGHT_CULL_TABLE_PUNCTUAL, index),
        );
        kept = kept + 1u;
    }
    // Area lights share the same budget and are appended after every punctual, so
    // the record's order is a total order — (table, index) — and a re-run of the
    // same frame writes the same bytes.
    for (var index = 0u; index < area_count; index += 1u) {
        if (!light_cull_area_is_relevant(lights.areas[index], box_min, box_max)) {
            continue;
        }
        if (kept == LIGHT_CULL_TOKEN_CAP) {
            light_cull_store(base, LIGHT_CULL_TILE_FULL);
            atomicAdd(&cull_overflow, 1u);
            return;
        }
        light_cull_store(
            base + 1u + kept,
            light_cull_token(LIGHT_CULL_TABLE_AREA, index),
        );
        kept = kept + 1u;
    }
    light_cull_store(base, kept);
}
"#;

/// Assembles the complete light-cull module.
///
/// The common lighting block supplies `Params`, `LightTables` and the shared
/// `finite` helper; only the tile pass itself is appended, so the cull module
/// reads the very same `params.counts.z` the composite loops over.
fn light_cull_shader_source() -> String {
    format!(
        "{DIRECT_LIGHTING_COMMON_WGSL}\n{}\n{LIGHT_CULL_WGSL}",
        light_cull_common_wgsl()
    )
}

/// Builds one surface record per admitted GI screen cell.
///
/// The pass exists because the composite's GI lane is addressed per *material*
/// and the next stage traces per *screen cell*: something has to turn the cell
/// grid into `(position, normal, albedo)` samples before a tracer can shoot rays
/// from them. It is a separate pipeline with its own group-0 layout rather than
/// extra work inside the composite, for the same reason the light cull is: the
/// composite's four-group layout and its pinned storage-buffer count stay
/// exactly as they were, and a frame that admits no cell pays nothing at all.
const GI_CELL_BUILD_WGSL: &str = r#"
// `params` (group 0, binding 0) and `lights` (group 0, binding 1) come from
// `DIRECT_LIGHTING_COMMON_WGSL`, so this pass reads the very `params.gi` word
// the host publishes and the composite maps pixels with — there is no second
// copy of the grid ABI that could drift. `lights` is bound only because the
// shared block declares it; the pass never touches the tables.
@group(0) @binding(2) var gbuffer_position_x: texture_2d<f32>;
@group(0) @binding(3) var gbuffer_position_y: texture_2d<f32>;
@group(0) @binding(4) var gbuffer_position_z: texture_2d<f32>;
@group(0) @binding(5) var gbuffer_normal: texture_2d<f32>;
@group(0) @binding(6) var gbuffer_albedo: texture_2d<f32>;
@group(0) @binding(7) var gbuffer_surface_id: texture_2d<u32>;
// Three `vec4<f32>` per cell (position + validity, normal, albedo), which is
// `GI_CELL_RECORD_WORDS` words and `GI_CELL_RECORD_BYTES` bytes per cell.
@group(0) @binding(8) var<storage, read_write> cell_records: array<vec4<f32>>;

/// The texel a cell samples: its centre, clamped into the target.
///
/// Clamping is not defensive noise: the last column of a grid whose
/// `cell_size` does not divide the width is narrower than a cell, so the
/// mathematical centre addresses a texel outside the plane. Clamping keeps the
/// sample inside its own cell, and the CPU mirror
/// (`gi_cell_center_texel`) applies the identical rule.
fn gi_cell_center_pixel(cell: u32, extent: vec2<u32>) -> vec2<u32> {
    let cells_x = max(params.gi.x, 1u);
    let cell_size = max(params.gi.w, 1u);
    let origin = vec2<u32>((cell % cells_x) * cell_size, (cell / cells_x) * cell_size);
    let center = origin + vec2<u32>(cell_size / 2u);
    let last_texel = max(extent, vec2<u32>(1u)) - vec2<u32>(1u);
    return min(center, last_texel);
}

fn gi_cell_store_background(base: u32) {
    for (var word = 0u; word < 3u; word = word + 1u) {
        cell_records[base + word] = vec4<f32>(0.0);
    }
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let cell = invocation.x;
    // One word decides admission: below the admitted cell count an invocation
    // owns a record, and past it the thread is silent rather than clearing a
    // slot the host sized for a different grid.
    if (cell >= params.gi.z) {
        return;
    }
    let base = cell * 3u;
    let extent = vec2<u32>(textureDimensions(gbuffer_position_x));
    let pixel = gi_cell_center_pixel(cell, extent);
    let surface_id = textureLoad(gbuffer_surface_id, pixel, 0).x;
    let normal_sample = textureLoad(gbuffer_normal, pixel, 0);
    let position = vec3<f32>(
        textureLoad(gbuffer_position_x, pixel, 0).x,
        textureLoad(gbuffer_position_y, pixel, 0).x,
        textureLoad(gbuffer_position_z, pixel, 0).x,
    );
    // The composite's own "this pixel has a surface" predicate: the normal
    // plane's alpha is the coverage mask and `0xffffffff` is the cleared
    // surface id. The composite additionally rejects an identity row that
    // disagrees with `surface_id`; this pass does not bind the identity table,
    // so it can only ever be more permissive than the composite and never claim
    // a surface the composite would draw.
    if (normal_sample.a <= 0.0 || surface_id == 0xffffffffu) {
        gi_cell_store_background(base);
        return;
    }
    if (!(finite(position.x) && finite(position.y) && finite(position.z))) {
        gi_cell_store_background(base);
        return;
    }
    // The albedo plane is `rgba8unorm-srgb`, so `textureLoad` already returns
    // the scene-linear reflectance the composite samples. Doing the transfer
    // function by hand here would decode it twice.
    let albedo = textureLoad(gbuffer_albedo, pixel, 0);
    cell_records[base] = vec4<f32>(position, 1.0);
    cell_records[base + 1u] = vec4<f32>(normal_sample.xyz, 0.0);
    cell_records[base + 2u] = vec4<f32>(albedo.xyz, 0.0);
}
"#;

/// Assembles the complete cell-build module.
///
/// Same shape as [`light_cull_shader_source`]: the common lighting block owns
/// `Params`, `LightTables` and `finite`, and only the cell pass is appended.
fn gi_cell_shader_source() -> String {
    format!("{DIRECT_LIGHTING_COMMON_WGSL}\n{GI_CELL_BUILD_WGSL}")
}

/// Builds the composite module, optionally enabling the AOV plane stack.
///
/// `aov` is a compile-time constant rather than a runtime flag because the
/// driver's pipeline descriptor has no pipeline-overridable-constant channel
/// (`prism_render_driver::ComputePipelineDescriptor`); the flag is injected as
/// `AOV_ENABLED` and folds every AOV store away when off. One pipeline is built
/// per variant at bundle construction, so the per-frame cost of the plain path
/// is unchanged.
fn build_composite_shader_source_with_aov(
    response_link: Option<&str>,
    bindless: bool,
    aov: bool,
) -> String {
    let generated_material = if bindless {
        include_str!(concat!(env!("OUT_DIR"), "/composite_material_bindless.wgsl"))
    } else {
        include_str!(concat!(env!("OUT_DIR"), "/composite_material.wgsl"))
    };
    let aov_constants = if aov {
        "\nconst AOV_ENABLED: bool = true;\nconst AOV_LAYERS: u32 = 7u;\n"
    } else {
        "\nconst AOV_ENABLED: bool = false;\nconst AOV_LAYERS: u32 = 7u;\n"
    };
    // The tile constants and accessors are emitted from the Rust values, so the
    // composite's lookup and the cull pass cannot disagree about tile size,
    // stride, texture width or the overflow sentinel.
    let light_cull_constants = light_cull_common_wgsl();
    let source = match response_link {
        Some(response_link) if !response_link.trim().is_empty() => format!(
            "{aov_constants}{light_cull_constants}{DIRECT_LIGHTING_COMMON_WGSL}\n{generated_material}\n{response_link}\n{}\n{}\n{}\n{GI_BILATERAL_WGSL}\n{LIGHTING_COMPOSITE_WGSL}",
            NATIVE_REGISTERED_HELPERS_WGSL,
            NATIVE_REGISTERED_ADAPTER_WGSL,
            NATIVE_OPTICAL_ADAPTER_WGSL,
        ),
        _ => {
            let optical_link =
                prism_render_material::response_source::linked_optical_response_wgsl(&[]);
            format!(
            "{aov_constants}{light_cull_constants}{DIRECT_LIGHTING_COMMON_WGSL}\n{generated_material}\n{}\n{}\n{}\n{}\n{}\n{}\n{GI_BILATERAL_WGSL}\n{LIGHTING_COMPOSITE_WGSL}",
            prism_render_material::response_source::RESPONSE_FUNCTION_ABI,
            NATIVE_REGISTERED_HELPERS_WGSL,
            NATIVE_REGISTERED_ADAPTER_WGSL,
            NATIVE_REGISTERED_UNAVAILABLE_WGSL,
            NATIVE_OPTICAL_ADAPTER_WGSL,
            optical_link,
        )
        }
    };
    // Module-scope WGSL declarations are order independent, so the shadow and
    // reflection sampling contracts are appended: they may reference
    // `camera_view` (group 0, binding 5) declared above, and the directional /
    // composite arms above call into them.
    format!(
        "{source}\n{}\n{}\n{}",
        crate::shadow::composite::SHADOW_SAMPLING_WGSL,
        crate::reflection::composite::REFLECTION_SAMPLING_WGSL,
        native_layered_primitives_wgsl()
    )
}

/// The production composite source for the builtin (non-registered) path.
///
/// Tests assert the shadow contract against the real assembled module instead
/// of a copy of it, so the shader the GPU compiles and the shader the test
/// reads cannot drift apart.
#[cfg(test)]
pub(crate) fn composite_shader_source_for_test() -> String {
    build_composite_shader_source(None, false)
}

/// Pure shader-local bridge shared by Native and GI optical packages.
pub(crate) fn native_layered_primitives_wgsl() -> String {
    include_str!("shaders/native_layered_primitives.wgsl").replace(
        "__PRISM_MATERIAL_ABI_VERSION__",
        &prism_render_material::MATERIAL_ABI_VERSION.to_string(),
    )
}

/// The builtin pipeline must still link when no registered execution table is
/// published. The unavailable registered dispatcher returns a non-finite
/// response, so a registered arm cannot silently become a builtin response.
const NATIVE_REGISTERED_UNAVAILABLE_WGSL: &str = r#"
fn prism_native_registered_evaluate(
    surface: RegisteredSurfaceData,
    lighting: RegisteredLightingContext,
    view: RegisteredView,
    custom: RegisteredCustomData,
    program_id: u32,
    permutation_low: u32,
    permutation_high: u32,
) -> RegisteredResponse {
    var invalid: RegisteredResponse;
    invalid.direct = vec3<f32>(bitcast<f32>(0x7fc00000u), 0.0, 0.0);
    invalid.indirect_diffuse = vec3<f32>(0.0);
    invalid.reflection = vec3<f32>(0.0);
    invalid.transmission = vec3<f32>(0.0);
    invalid.emission = vec3<f32>(0.0);
    invalid.alpha = 0.0;
    return invalid;
}
"#;

/// Appends the validated registered-response dispatch to the fixed Native
/// composite. Registered bodies are function-scoped and receive only the
/// canonical response ABI plus the Native read-only lighting helpers below.
fn native_registered_shader_source(response_link: &str, bindless: bool, aov: bool) -> String {
    build_composite_shader_source_with_aov(Some(response_link), bindless, aov)
}

/// The composite's GI screen-cell bilateral upsample (P3).
///
/// One GI record is one trace from a cell's centre texel, temporally blended;
/// reading it per pixel paints each cell as a constant, which is a hard grid of
/// `cell_size` squares on every sloped surface. The reconstruction below is the
/// standard one for a low-frequency signal sampled on a coarse grid: bilinear
/// across the four nearest cell centres, with each neighbour gated on geometry
/// so a cell on the far side of a depth step or around a corner contributes
/// exactly nothing.
///
/// `params.gi.z == 0` (the per-material route) returns the plain slot read
/// untouched, so a frame that admits no cell keeps writing the bytes it wrote
/// before this existed.
///
/// This block is concatenated before [`LIGHTING_COMPOSITE_WGSL`], i.e. before
/// its callers, and after [`DIRECT_LIGHTING_COMMON_WGSL`], whose `finite` and
/// `normalize_or` it uses.
const GI_BILATERAL_WGSL: &str = r#"
/// Largest distance, in metres, from a neighbour's centre to the receiver's own
/// tangent plane. Mirrors `GI_BILATERAL_PLANE_METRES` on the CPU.
///
/// Measured against the receiver's normal rather than along an axis: an axis
/// difference reads as a depth gate but rejects every neighbour on a slope or a
/// wall, where cell centres one apart are far apart in `z` while perfectly
/// coplanar — and that is where the squares show worst.
const GI_BILATERAL_PLANE_METRES: f32 = 0.05;

/// Longest a neighbour may be from the receiver *within* the tangent plane,
/// counted in cell widths. Mirrors `GI_BILATERAL_TANGENT_CELLS` on the CPU.
const GI_BILATERAL_TANGENT_CELLS: f32 = 2.5;

/// Smallest normal agreement, as a cosine (`cos(30deg)`), that still lets a
/// neighbouring cell contribute. Mirrors `GI_BILATERAL_NORMAL_COS` on the CPU.
const GI_BILATERAL_NORMAL_COS: f32 = 0.8660254037844386;

/// Centre texel of `cell`: the texel whose surface the cell's transport was
/// traced from. Mirror of `gi_cell_center_pixel` in the cell build pass and of
/// `gi_cell_center_texel` on the CPU.
fn composite_gi_cell_center(cell: u32, extent: vec2<u32>) -> vec2<i32> {
    let cells_x = max(params.gi.x, 1u);
    let cell_size = max(params.gi.w, 1u);
    let origin = vec2<u32>(cell % cells_x, cell / cells_x) * cell_size;
    let center = origin + vec2<u32>(cell_size / 2u);
    return vec2<i32>(min(center, extent - vec2<u32>(1u)));
}

/// World position of one texel, decoded the way `main` decodes the pixel's own.
fn composite_gi_position(texel: vec2<i32>) -> vec3<f32> {
    return vec3<f32>(
        textureLoad(position_x_gbuffer, texel, 0).x,
        textureLoad(position_y_gbuffer, texel, 0).x,
        textureLoad(position_z_gbuffer, texel, 0).x,
    );
}

/// World-space size of one pixel on the receiver's own surface, or `0.0` when it
/// cannot be measured.
///
/// The cell grid is in pixels, so the tangential cap has to be turned into
/// metres: one pixel of screen offset is this many metres of surface. The
/// measurement is a pair of one-texel G-buffer probes, which is exactly one pixel
/// of offset on any projection, so no camera scale is needed (the uniform carries
/// only the eye position). A probe may land on background or outside the target;
/// `0.0` then means "not measurable" and the cap is left off rather than
/// rejecting every neighbour on the strength of a bound we could not compute.
fn composite_gi_world_per_pixel(
    pixel: vec2<u32>,
    pixel_position: vec3<f32>,
    unit_normal: vec3<f32>,
) -> f32 {
    let last = textureDimensions(normal_gbuffer) - vec2<u32>(1u);
    var scale = 0.0;
    for (var axis = 0u; axis < 2u; axis += 1u) {
        let step = select(vec2<u32>(1u, 0u), vec2<u32>(0u, 1u), axis != 0u);
        let probe = min(pixel + step, last);
        if (!any(probe != pixel)) {
            continue;
        }
        if (!(textureLoad(normal_gbuffer, probe, 0).w > 0.0)) {
            continue;
        }
        let offset = composite_gi_position(vec2<i32>(probe)) - pixel_position;
        let within = offset - dot(offset, unit_normal) * unit_normal;
        if (!finite(within.x) || !finite(within.y) || !finite(within.z)) {
            continue;
        }
        scale = max(scale, length(within));
    }
    return select(0.0, scale, finite(scale));
}

/// GI radiance for one covered pixel.
///
/// Bilinear over the four nearest cell centres, each neighbour gated on its
/// centre texel's geometry, falling back to the legacy slot read when no
/// neighbour survives. `fallback_slot` is exactly the slot the pre-P3 code read,
/// so a pixel with no valid neighbour keeps its old radiance instead of
/// darkening toward zero.
fn composite_gi_bilateral(
    pixel: vec2<u32>,
    pixel_position: vec3<f32>,
    pixel_normal: vec3<f32>,
    fallback_slot: u32,
) -> vec3<f32> {
    // The fallback slot is read at each exit and not before, so a pixel that
    // resolves never pays for it. `params.gi.z == 0` is the material path and
    // still costs exactly the one read it always did.
    if (params.gi.z == 0u) {
        return gi[fallback_slot].xyz;
    }
    if (!finite(pixel_position.x) || !finite(pixel_position.y) || !finite(pixel_position.z) ||
        !finite(pixel_normal.x) || !finite(pixel_normal.y) || !finite(pixel_normal.z)) {
        return gi[fallback_slot].xyz;
    }
    // A degenerate normal defines no tangent plane, so there is nothing to gate
    // against; the CPU mirror refuses the pixel for the same reason.
    let normal_length_squared = dot(pixel_normal, pixel_normal);
    if (!(normal_length_squared > 1.0e-24)) {
        return gi[fallback_slot].xyz;
    }
    let unit_normal = pixel_normal / sqrt(normal_length_squared);
    let extent = textureDimensions(normal_gbuffer);
    let cells = vec2<u32>(max(params.gi.x, 1u), max(params.gi.y, 1u));
    let cell_size = max(params.gi.w, 1u);
    // Cell-space position of the pixel centre. The fraction comes from the
    // *unclamped* floor so the interpolant still reaches each cell centre
    // exactly; the indices are clamped so the border cells replicate instead of
    // addressing cells that do not exist.
    let local = (vec2<f32>(pixel) + vec2<f32>(0.5)) / f32(cell_size) - vec2<f32>(0.5);
    let base = floor(local);
    let fraction = local - base;
    let last = vec2<i32>(cells) - vec2<i32>(1);
    let index0 = clamp(vec2<i32>(base), vec2<i32>(0), last);
    let index1 = clamp(vec2<i32>(base) + vec2<i32>(1), vec2<i32>(0), last);
    let weights = vec4<f32>(
        (1.0 - fraction.x) * (1.0 - fraction.y),
        fraction.x * (1.0 - fraction.y),
        (1.0 - fraction.x) * fraction.y,
        fraction.x * fraction.y,
    );
    // A cap that cannot be measured (background probes) is `0.0` and is skipped.
    let tangent_limit = GI_BILATERAL_TANGENT_CELLS
        * f32(cell_size)
        * composite_gi_world_per_pixel(pixel, pixel_position, unit_normal);
    var accumulated = vec3<f32>(0.0);
    var total = 0.0;
    for (var tap = 0u; tap < 4u; tap += 1u) {
        let weight = weights[tap];
        if (!(weight > 0.0)) {
            continue;
        }
        let cell_x = select(index0.x, index1.x, (tap & 1u) != 0u);
        let cell_y = select(index0.y, index1.y, (tap & 2u) != 0u);
        let cell = u32(cell_y) * cells.x + u32(cell_x);
        // Defensive bounds: with the shipped publication `params.gi.z` equals
        // the grid's cell count, so this only refuses a slot the frame never
        // published.
        if (cell >= params.gi.z || cell >= arrayLength(&gi)) {
            continue;
        }
        let centre = composite_gi_cell_center(cell, extent);
        let centre_sample = textureLoad(normal_gbuffer, centre, 0);
        // A centre that sampled the background was traced from empty space: its
        // radiance is not this pixel's transport. Dropping it is what stops a
        // thin foreground object from losing its GI to a background centre.
        if (!(centre_sample.w > 0.0)) {
            continue;
        }
        // The normal gate needs only the centre's normal word, which is already
        // in hand, so it runs before the three position loads: a neighbour on a
        // crease is rejected for one texture read instead of four. The gates are
        // a pure conjunction, so moving this one earlier cannot move a result.
        let neighbour_normal = normalize_or(centre_sample.xyz, vec3<f32>(0.0, 1.0, 0.0));
        if (!(dot(unit_normal, neighbour_normal) >= GI_BILATERAL_NORMAL_COS)) {
            continue;
        }
        let offset = composite_gi_position(centre) - pixel_position;
        if (!finite(offset.x) || !finite(offset.y) || !finite(offset.z)) {
            continue;
        }
        // Signed distance to the receiver's tangent plane: orientation-free, so a
        // slope does not look like a step and a real step stays out of plane.
        let plane = dot(offset, unit_normal);
        if (!(abs(plane) <= GI_BILATERAL_PLANE_METRES)) {
            continue;
        }
        // Where the neighbour sits inside that plane, so a coplanar surface far
        // away is not taken for the next cell over.
        let tangential = length(offset - plane * unit_normal);
        if (tangent_limit > 0.0) {
            if (!(tangential <= tangent_limit)) {
                continue;
            }
        }
        if (!finite(tangential)) {
            continue;
        }
        accumulated = accumulated + weight * gi[cell].xyz;
        total = total + weight;
    }
    if (!(total > 0.0) || !finite(total)) {
        return gi[fallback_slot].xyz;
    }
    let resolved = accumulated / total;
    if (!finite(resolved.x) || !finite(resolved.y) || !finite(resolved.z)) {
        return gi[fallback_slot].xyz;
    }
    return resolved;
}
"#;

const NATIVE_REGISTERED_HELPERS_WGSL: &str = r#"
fn registered_light_count(lighting: RegisteredLightingContext) -> u32 {
    return lighting.directional_count + lighting.punctual_count;
}

fn registered_light(lighting: RegisteredLightingContext, index: u32) -> RegisteredLight {
    var invalid: RegisteredLight;
    if (index >= registered_light_count(lighting)) { return invalid; }
    if (index < lighting.directional_count) {
        let light = lights.directionals[index];
        return RegisteredLight(
            normalize_or(light.direction_to_light, lighting.frame.normal),
            light.illuminance,
            clamp(light.visibility, 0.0, 1.0),
            1.0,
        );
    }
    let punctual_index = index - lighting.directional_count;
    let light = lights.punctuals[punctual_index];
    let to_light = light.position_range.xyz - lighting.world_position;
    let distance_squared = dot(to_light, to_light);
    if (!finite(distance_squared) || distance_squared <= 1.0e-8) { return invalid; }
    let direction = to_light * inverseSqrt(distance_squared);
    return RegisteredLight(
        direction,
        light.intensity_spot_scale.xyz * punctual_attenuation(light, lighting.world_position),
        1.0,
        1.0,
    );
}

fn registered_area(lighting: RegisteredLightingContext, index: u32) -> RegisteredArea {
    var invalid: RegisteredArea;
    if (index >= lighting.area_count) { return invalid; }
    let light = lights.areas[index];
    return RegisteredArea(
        light.origin.x, light.origin.y, light.origin.z, light.shape.w,
        light.radiance.x, light.radiance.y, light.radiance.z, light.radiance.w,
        light.vector_b.x, light.vector_b.y, light.vector_b.z, light.shape.x,
        light.vector_c.x, light.vector_c.y, light.vector_c.z, light.shape.y,
        light.shape_kind.x, light.shape_kind.y, 0.0, 0u,
    );
}

fn registered_custom_word(custom: RegisteredCustomData, index: u32) -> u32 {
    let header = custom.header;
    let base = header.parameter_offset;
    if (index >= header.parameter_size / 4u
        || base >= arrayLength(&composite_material_parameters)
        || index >= arrayLength(&composite_material_parameters) - base) {
        return 0u;
    }
    return composite_material_parameters[base + index];
}
"#;

const NATIVE_REGISTERED_ADAPTER_WGSL: &str = r#"
fn composite_registered_surface(surface: SurfaceSample) -> RegisteredSurface {
    return RegisteredSurface(
        surface.base_color, surface.base_weight, surface.diffuse_roughness,
        surface.metallic, surface.perceptual_roughness, surface.specular_weight,
        surface.specular_color, surface.specular_ior, surface.transmission,
        surface.index_of_refraction, surface.dispersion, surface.thin_walled,
        surface.transmission_color, surface.transmission_scatter,
        surface.transmission_scatter_anisotropy,
        surface.transmission_dispersion_abbe_number, surface.coat_darkening,
        surface.scatter_anisotropy, surface.ambient_occlusion, surface.emissive,
        surface.clearcoat, surface.clearcoat_roughness, surface.coat_ior,
        surface.coat_color, surface.coat_normal, surface.coat_roughness_anisotropy,
        surface.coat_tangent, surface.sheen, surface.fuzz_roughness,
        surface.fuzz_color, surface.subsurface, surface.subsurface_color,
        surface.subsurface_radius, surface.subsurface_radius_scale,
        surface.thickness, surface.anisotropy, surface.anisotropy_rotation,
        surface.normal_variance, surface.iridescence,
        surface.iridescence_thickness_nm, surface.iridescence_ior,
        surface.glint_weight, surface.glint_roughness, surface.glint_density,
        surface.glint_bin_half_width, surface.glint_state, surface.glint_cell,
        surface.glint_footprint_area,
    );
}

fn composite_registered_parameters(p: PrismSurfaceParameters) -> RegisteredParameters {
    return RegisteredParameters(
        p.base_color, p.emission_color, p.emission_luminance, p.base_metalness,
        p.specular_roughness, p.specular_weight, p.specular_color,
        p.specular_ior, p.thin_walled, p.geometry_opacity, p.ambient_occlusion,
        p.normal_scale, p.alpha_cutoff, p.base_weight, p.base_diffuse_roughness,
        p.transmission_weight, p.thickness, p.coat_weight, p.coat_roughness,
        p.coat_roughness_anisotropy, p.coat_ior, p.coat_color,
        p.anisotropy, p.anisotropy_rotation, p.fuzz_weight, p.fuzz_roughness,
        p.fuzz_color, p.subsurface_weight, p.subsurface_color,
        p.subsurface_radius, p.subsurface_radius_scale, p.index_of_refraction,
        p.transmission_dispersion_scale, p.transmission_color,
        p.transmission_scatter, p.thin_film_weight, p.thin_film_thickness,
        p.thin_film_ior, p.transmission_scatter_anisotropy,
        p.transmission_dispersion_abbe_number, p.coat_darkening,
        p.subsurface_scatter_anisotropy, p.npr_face_softness,
        p.npr_stylized_ramp_softness, p.npr_stylized_specular_scale,
        p.npr_stylized_rim_scale, p.glint_weight, p.glint_roughness,
        p.glint_density, p.glint_bin_half_width, p.measured_weight,
        p.measured_phi_d, p.measured_scale,
    );
}

fn composite_registered_header(header: PrismMaterialHeader) -> RegisteredHeader {
    return RegisteredHeader(
        header.generation, header.revision, header.render_class, header.render_domain,
        header.feature_flags, header.closure_mask, header.parameter_offset,
        header.parameter_size, header.texture_offset, header.texture_count,
        header.sampler_offset, header.sampler_count, header.is_active,
        header.material_epoch_low, header.material_epoch_high, header.lobe_mask,
        header.extensions_used_low, header.extensions_used_high,
        header.extensions_required_low, header.extensions_required_high,
        header.dynamic_wetness, header.dynamic_snow, header.dynamic_damage,
        header.dynamic_dissolve, header.execution_plan_index,
        header.execution_program_index, header.execution_package_index,
        header.execution_permutation_low, header.execution_permutation_high,
        header.optical_parameter_offset, header.optical_parameter_size,
    );
}

fn composite_evaluate_native_registered(
    pixel: vec2<u32>,
    surface: SurfaceSample,
    frame: ShadingFrame,
    world_position: vec3<f32>,
    identity: SurfaceIdentity,
    program_id: u32,
    parameters: PrismSurfaceParameters,
    uv: vec2<f32>,
    footprint: f32,
    gradients: vec4<f32>,
    alpha: f32,
) -> CompositeProgramEvaluation {
    var result = CompositeProgramEvaluation(false, composite_response_zero());
    if (identity.material_index >= arrayLength(&composite_material_headers)) { return result; }
    let header = composite_material_headers[identity.material_index];
    // Registered responses receive the same indirect transport that builtin
    // responses consume.  Keeping this derivation here avoids a second
    // response-specific GI path and makes the context reflect the admitted
    // material/lighting identity rather than the old zero-filled probe.
    var indirect_diffuse = vec3<f32>(0.0);
    if ((params.flags.x == 2u || params.flags.x == 3u) &&
        identity.lighting_surface_index != 0xffffffffu &&
        identity.lighting_surface_index < params.counts.x &&
        identity.lighting_surface_index < arrayLength(&gi)) {
        let occlusion = clamp(surface.ambient_occlusion, 0.0, 1.0);
        let diffuse_weight = 1.0 - clamp(surface.metallic, 0.0, 1.0);
        // Same receiver as the builtin arm: the pixel, reconstructed from its
        // four nearest cell centres. `params.gi.z == 0` short-circuits to the
        // plain slot read this replaced.
        indirect_diffuse = composite_gi_bilateral(
            pixel,
            world_position,
            frame.normal,
            identity.lighting_surface_index,
        ) * (occlusion * diffuse_weight);
    }
    let registered_surface = composite_registered_surface(surface);
    let registered_frame = RegisteredFrame(frame.normal, frame.view, frame.tangent, frame.bitangent);
    let registered_geometry = RegisteredGeometry(
        world_position, frame.normal, frame.tangent, frame.bitangent, uv, 0u, footprint, 1u,
        gradients, 1u,
    );
    let environment = RegisteredEnvironment(
        indirect_diffuse, min(params.counts.y, 1024u),
        array<vec4<f32>, 9>(
            vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0),
            vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0),
            vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0),
        ),
        min(params.counts.z, 1024u), 0u, 1.0, params.flags.x,
        RegisteredStylizedParams(
            params.stylized.bands, params.stylized.wrap,
            params.stylized.ramp_softness, params.stylized.shadow_threshold,
            params.stylized.shadow_softness, params.stylized.specular_intensity,
            params.stylized.specular_threshold, params.stylized.specular_softness,
            params.stylized.specular_color, params.stylized.rim_intensity,
            params.stylized.rim_color, params.stylized.rim_power,
        ),
    );
    let lighting = RegisteredLightingContext(
        environment, registered_frame, world_position,
        min(params.counts.y, 1024u), min(params.counts.z, 1024u),
        min(params.flags.y, 1024u), 0u, 0u,
        indirect_diffuse, indirect_diffuse, vec3<f32>(0.0),
        vec3<f32>(surface.specular_weight),
    );
    let view = RegisteredView(
        camera_view.position.xyz, vec2<u32>(0u), vec2<u32>(0u),
        params.flags.z,
        mat4x4<f32>(
            vec4<f32>(1.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 1.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 1.0),
        ),
        mat4x4<f32>(
            vec4<f32>(1.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 1.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 1.0),
        ),
    );
    let custom = RegisteredCustomData(
        composite_registered_header(header),
        header.execution_permutation_low, header.execution_permutation_high,
    );
    let output = prism_native_registered_evaluate(
        RegisteredSurfaceData(
            registered_surface, registered_frame, registered_geometry,
            composite_registered_parameters(parameters),
        ),
        lighting,
        view,
        custom,
        program_id,
        header.execution_permutation_low,
        header.execution_permutation_high,
    );
    result.response = composite_response_from_channels(
        output.direct, output.indirect_diffuse, output.reflection,
        output.transmission, output.emission, alpha,
    );
    if (!finite(output.alpha) || output.alpha < 0.0 || output.alpha > 1.0) { return result; }
    result.valid = true;
    return result;
}
"#;

/// Builds the canonical ABI context for a static optical program. Optical
/// transport is applied to the composed response; directional packages produce
/// their complete response before the single-surface arms are evaluated.
const NATIVE_OPTICAL_ADAPTER_WGSL: &str = r#"
fn prism_layer_parameter_length(custom: RegisteredCustomData) -> u32 {
    let h=custom.header;
    let length=arrayLength(&composite_material_parameters);
    if h.optical_parameter_offset>length || h.optical_parameter_size>length-h.optical_parameter_offset { return 0u; }
    if h.parameter_offset>h.optical_parameter_offset || h.parameter_size/4u>h.optical_parameter_offset-h.parameter_offset { return 0u; }
    return h.optical_parameter_size;
}
fn prism_layer_parameter_word(custom: RegisteredCustomData, index: u32) -> u32 {
    if index>=prism_layer_parameter_length(custom) { return 0u; }
    return composite_material_parameters[custom.header.optical_parameter_offset+index];
}
fn prism_layer_surface(parameters: PrismSurfaceParameters, frame: RegisteredFrame) -> RegisteredSurface {
    return composite_registered_surface(composite_surface_sample(parameters));
}
fn prism_layer_registered_parameters(parameters: PrismSurfaceParameters) -> RegisteredParameters {
    return composite_registered_parameters(parameters);
}
fn prism_layer_sample(parameters:PrismSurfaceParameters, frame:RegisteredFrame, geometry:RegisteredGeometry, custom:RegisteredCustomData, start:u32, count:u32) -> RegisteredLayerSample {
    let total=prism_layer_parameter_word(custom,9u);
    let sampled=composite_layer_sample(custom.header.texture_offset,parameters,geometry.uv,geometry.uv_footprint,geometry.uv_gradients,geometry.gradients_valid,start,count,total);
    let folded=composite_layer_fold(parameters,sampled);
    let coverage=prism_layer_terminal_coverage(folded.geometry_opacity,sampled.base_alpha);
    var n=frame.normal;
    if sampled.has_normal_map {n=normalize_or(frame.tangent*sampled.normal_tangent.x+frame.bitangent*sampled.normal_tangent.y+frame.normal*sampled.normal_tangent.z,frame.normal);}
    let t=composite_layer_tangent(n,frame.tangent);
    let f=RegisteredFrame(n,frame.view,t,normalize_or(cross(n,t),frame.bitangent));
    var s=composite_registered_surface(composite_surface_sample(folded));
    s.coat_tangent=t;
    s.normal_variance=sampled.offline_normal_variance;
    if sampled.has_clearcoat_normal {s.coat_normal=normalize_or(frame.tangent*sampled.clearcoat_normal_tangent.x+frame.bitangent*sampled.clearcoat_normal_tangent.y+frame.normal*sampled.clearcoat_normal_tangent.z,frame.normal);}
    return RegisteredLayerSample(s,f,coverage.coverage,
        sampled.texture_contract_valid && coverage.valid && folded.specular_ior>0.0 && folded.index_of_refraction>0.0,
        composite_registered_parameters(folded));
}
fn composite_evaluate_native_optical(
    surface: SurfaceSample,
    frame: ShadingFrame,
    world_position: vec3<f32>,
    identity: SurfaceIdentity,
    optical_program_index: u32,
    parameters: PrismSurfaceParameters,
    uv: vec2<f32>,
    footprint: f32,
    gradients: vec4<f32>,
) -> RegisteredOpticalResponse {
    var invalid: RegisteredOpticalResponse;
    invalid.reflectance = vec3<f32>(0.0);
    invalid.transmittance = vec3<f32>(0.0);
    invalid.coverage = 0.0;
    invalid.valid = false;
    if (identity.material_index >= arrayLength(&composite_material_headers)) {
        return invalid;
    }
    let header = composite_material_headers[identity.material_index];
    let registered_surface = composite_registered_surface(surface);
    let registered_frame = RegisteredFrame(frame.normal, frame.view, frame.tangent, frame.bitangent);
    let registered_geometry = RegisteredGeometry(
        world_position, frame.normal, frame.tangent, frame.bitangent, uv, 0u, footprint, 1u,
        gradients, 1u,
    );
    let environment = RegisteredEnvironment(
        vec3<f32>(0.0), 0u,
        array<vec4<f32>, 9>(
            vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0),
            vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0),
            vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0),
        ),
        0u, 0u, 1.0, params.flags.x,
        RegisteredStylizedParams(
            0u, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            vec3<f32>(0.0), 0.0, vec3<f32>(0.0), 0.0,
        ),
    );
    let lighting = RegisteredLightingContext(
        environment, registered_frame, world_position,
        min(params.counts.y, 1024u), min(params.counts.z, 1024u), min(params.flags.y, 1024u), 0u, 0u,
        vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0),
        vec3<f32>(surface.specular_weight),
    );
    let view = RegisteredView(
        camera_view.position.xyz, vec2<u32>(0u), vec2<u32>(0u),
        params.flags.z,
        mat4x4<f32>(
            vec4<f32>(1.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 1.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 1.0),
        ),
        mat4x4<f32>(
            vec4<f32>(1.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 1.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 1.0),
        ),
    );
    let custom = RegisteredCustomData(
        composite_registered_header(header),
        header.execution_permutation_low, header.execution_permutation_high,
    );
    return prism_native_optical_evaluate(
        RegisteredSurfaceData(
            registered_surface, registered_frame, registered_geometry,
            composite_registered_parameters(parameters),
        ),
        lighting, view, custom, optical_program_index,
    );
}
"#;

/// Per-target resources consumed by the lighting composite.
///
/// The producer must supply distinct 2D, single-sample planes with identical
/// width and height, clearing normal alpha to zero before opaque raster.
/// View-id validation below cannot detect two views of the same texture or
/// validate dimensions/formats; the owner and backend must enforce those.
/// Formats are intentionally fixed by this
/// contract so the pipeline layout and WGSL stay device-independent:
/// position `R32Float` x/y/z, normal `Rgba16Float` (alpha carries binary
/// coverage), sRGB albedo `Rgba8UnormSrgb`, surface id `R32Uint`, and HDR
/// output `Rgba16Float`. SurfaceData is an additional `Rgba16Float` plane
/// carrying UV, footprint, and tangent orientation. Two more `Rgba16Float`
/// planes carry the UV Jacobian and roughness/occlusion/coat/normal-variance
/// channels; C is a packed `R32Uint` word carrying oct-encoded coat normal,
/// coat roughness, and five validity/normal-map flags. The
/// normal plane carries the sampled base normal in world space, while albedo
/// carries sampled base RGB plus linear alpha; together these planes carry
/// the complete shade-time texture fold without adding an MRT attachment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct LightingCompositeTarget {
    pub position_x_view: TextureViewId,
    pub position_y_view: TextureViewId,
    pub position_z_view: TextureViewId,
    pub normal_view: TextureViewId,
    pub albedo_view: TextureViewId,
    pub surface_id_view: TextureViewId,
    pub surface_data_view: TextureViewId,
    pub sampled_material_a_view: TextureViewId,
    pub sampled_material_b_view: TextureViewId,
    pub sampled_material_c_view: TextureViewId,
    pub surface_identity_buffer: BufferId,
    pub surface_identity_size_bytes: u64,
    pub hdr_target_view: TextureViewId,
    pub response_output_buffer: BufferId,
    pub response_output_size_bytes: u64,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LightingCompositeTargetError {
    ZeroExtent,
    InvalidIdentitySize,
    InvalidResponseSize,
    DuplicateView { view: TextureViewId },
}

impl core::fmt::Display for LightingCompositeTargetError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ZeroExtent => {
                formatter.write_str("lighting composite target extent must be nonzero")
            }
            Self::InvalidIdentitySize => {
                formatter.write_str("lighting composite surface identity buffer is too small")
            }
            Self::InvalidResponseSize => {
                formatter.write_str("lighting composite response buffer is too small")
            }
            Self::DuplicateView { view } => {
                write!(formatter, "lighting composite target reuses view {view:?}")
            }
        }
    }
}

impl std::error::Error for LightingCompositeTargetError {}

fn texture_layout(binding: u32, sample_type: TextureSampleType) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Texture {
            sample_type,
            view_dimension: TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// A sampled **cube** texture entry (`texture_cube<f32>`).
///
/// [`texture_layout`] hard-codes `D2`; the reflection provider samples cube
/// views, and the driver's layout validation compares `view_dimension`
/// verbatim, so a `D2` entry would fail when the cube view is bound. Keeping a
/// separate helper makes the mismatch a compile-time choice instead of a
/// create-time validation error.
fn cube_texture_layout(binding: u32, sample_type: TextureSampleType) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Texture {
            sample_type,
            view_dimension: TextureViewDimension::Cube,
            multisampled: false,
        },
        count: None,
    }
}

/// A filtering sampler entry (`sampler`).
///
/// The environment sampler is created with `Linear` mag/min/mipmap filters so
/// the reflection cube blurs between mips instead of stair-stepping the
/// roughness ladder; `Filtering` is the matching layout type.
fn sampler_layout(binding: u32) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Sampler(SamplerBindingType::Filtering),
        count: None,
    }
}

fn storage_texture_layout(binding: u32, format: TextureFormat) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::StorageTexture {
            access: StorageTextureAccess::WriteOnly,
            format,
            view_dimension: TextureViewDimension::D2,
        },
        count: None,
    }
}

/// A read-write storage texture entry (`texture_storage_2d<..., read_write>`).
///
/// The light-cull list is written by the cull compute pass and read by the
/// composite, which are separate pipelines. Both must declare the same access,
/// because a `WriteOnly` writer and a `ReadOnly` reader would not share one
/// layout entry and the group-1 bind group is shared by both pipelines.
fn storage_texture_read_write_layout(binding: u32, format: TextureFormat) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::StorageTexture {
            access: StorageTextureAccess::ReadWrite,
            format,
            view_dimension: TextureViewDimension::D2,
        },
        count: None,
    }
}

fn validate_composite_target(
    target: LightingCompositeTarget,
) -> Result<(), LightingCompositeTargetError> {
    if target.width == 0 || target.height == 0 {
        return Err(LightingCompositeTargetError::ZeroExtent);
    }
    let pixel_count = u64::from(target.width)
        .checked_mul(u64::from(target.height))
        .ok_or(LightingCompositeTargetError::InvalidResponseSize)?;
    let required_identity_bytes = pixel_count
        .checked_mul(crate::target::SURFACE_IDENTITY_BYTES_PER_PIXEL)
        .ok_or(LightingCompositeTargetError::InvalidIdentitySize)?;
    if target.surface_identity_size_bytes < required_identity_bytes {
        return Err(LightingCompositeTargetError::InvalidIdentitySize);
    }
    let required_response_bytes = pixel_count
        .checked_mul(COMPOSITE_RESPONSE_BYTES_PER_PIXEL)
        .ok_or(LightingCompositeTargetError::InvalidResponseSize)?;
    if target.response_output_size_bytes < required_response_bytes {
        return Err(LightingCompositeTargetError::InvalidResponseSize);
    }
    let views = [
        target.position_x_view,
        target.position_y_view,
        target.position_z_view,
        target.normal_view,
        target.albedo_view,
        target.surface_id_view,
        target.surface_data_view,
        target.sampled_material_a_view,
        target.sampled_material_b_view,
        target.sampled_material_c_view,
        target.hdr_target_view,
    ];
    for (index, view) in views.iter().copied().enumerate() {
        if views[..index].contains(&view) {
            return Err(LightingCompositeTargetError::DuplicateView { view });
        }
    }
    Ok(())
}

/// The largest number of storage buffers the composite compute stage may bind.
///
/// `Limits::baseline()` is the portability floor every adapter is expected to
/// meet, so a layout that needs more storage buffers than this fails
/// `create_pipeline_layout` on uniform hardware. That is exactly what happened
/// when the directional cascade matrices were bound as a storage array: the
/// composite already spends eight slots on the GBuffers, light tables and GI
/// output, and the ninth was rejected at pipeline-layout creation, taking every
/// frame with it. The ceiling lives here so the check can run *before* wgpu
/// validation and report a readable reason.
const COMPOSITE_STORAGE_BUFFER_LIMIT: u32 =
    prism_render_driver::Limits::baseline().max_storage_buffers_per_shader_stage;

/// Counts the storage buffers the composite's compute stage binds.
///
/// `bindless` selects the material group variant, because the bindless form
/// binds a different number of storage buffers. The shadow group is included so
/// a future binding cannot silently push the total over the ceiling.
fn composite_storage_buffer_count(bindless: bool) -> u32 {
    let groups = [
        composite_static_layout_descriptor(),
        composite_target_layout_descriptor(),
        composite_material_layout_descriptor_for(bindless),
        crate::shadow::map::shadow_bind_group_layout_descriptor(),
    ];
    groups
        .iter()
        .flat_map(|group| group.entries.iter())
        .filter(|entry| entry.visibility.contains(ShaderStages::COMPUTE))
        .filter(|entry| {
            matches!(
                entry.ty,
                BindingType::Buffer {
                    ty: BufferBindingType::Storage { .. },
                    ..
                }
            )
        })
        .count() as u32
}

/// Whether the bindless material group may be selected on an adapter.
///
/// The bindless variant spends one extra storage buffer on the heap generation
/// table, which puts the composite one slot above the portability floor of
/// [`COMPOSITE_STORAGE_BUFFER_LIMIT`]. It is therefore a capability and not a
/// default: an adapter that advertises `Features::BINDLESS` but reports only the
/// floor gets the row form and a frame that runs, instead of a pipeline layout
/// that fails validation on every dispatch.
fn composite_bindless_admissible(has_bindless_feature: bool, max_storage_buffers: u32) -> bool {
    has_bindless_feature && max_storage_buffers >= composite_storage_buffer_count(true)
}

/// Fails with a readable message before the composite pipeline layout exists.
///
/// The message names the two remedies: move the binding to a uniform buffer, or
/// merge the tables into one storage binding.
///
/// # Panics
///
/// Panics when the composite declares more storage buffers than the adapter
/// reported, which would otherwise surface as an opaque `wgpu` validation error
/// from `create_pipeline_layout`.
fn check_composite_storage_budget(bindless: bool, max_storage_buffers: u32) {
    let declared = composite_storage_buffer_count(bindless);
    assert!(
        declared <= max_storage_buffers,
        "the composite compute stage declares {declared} storage buffers, above the device \
         limit of {max_storage_buffers}: move a binding to a uniform buffer or merge the tables \
         into one storage binding"
    );
}

fn composite_static_layout_descriptor() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: Some("lighting-composite-static-layout".into()),
        entries: vec![
            uniform_layout(0),
            storage_layout(1, LIGHT_TABLES_BYTES, true),
            cube_texture_layout(
                crate::reflection::ENV_CUBE_BINDING,
                TextureFormat::Rgba16Float.sample_type(),
            ),
            cube_texture_layout(
                crate::reflection::IRRADIANCE_CUBE_BINDING,
                TextureFormat::Rgba16Float.sample_type(),
            ),
            storage_layout(4, OUTPUT_BYTES, true),
            camera_view_layout(5),
            lobe_budget_layout(6),
            sampler_layout(crate::reflection::ENV_SAMPLER_BINDING),
            texture_layout(
                crate::reflection::DFG_LUT_BINDING,
                TextureFormat::Rg16Float.sample_type(),
            ),
            uniform_buffer_layout(
                crate::reflection::REFLECTION_UNIFORM_BINDING,
                crate::reflection::REFLECTION_UNIFORM_BYTES,
            ),
        ],
    }
}

fn composite_target_layout_descriptor() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: Some("lighting-composite-target-layout".into()),
        entries: vec![
            texture_layout(0, COMPOSITE_POSITION_X_FORMAT.sample_type()),
            texture_layout(1, COMPOSITE_POSITION_Y_FORMAT.sample_type()),
            texture_layout(2, COMPOSITE_POSITION_Z_FORMAT.sample_type()),
            texture_layout(3, COMPOSITE_NORMAL_FORMAT.sample_type()),
            texture_layout(4, COMPOSITE_ALBEDO_FORMAT.sample_type()),
            texture_layout(5, COMPOSITE_SURFACE_ID_FORMAT.sample_type()),
            storage_layout(6, crate::target::SURFACE_IDENTITY_BYTES_PER_PIXEL, false),
            storage_texture_layout(7, COMPOSITE_HDR_FORMAT),
            // 8 carries the optional AOV plane stack. It is a storage texture,
            // so the pinned storage-*buffer* budget
            // (`composite_storage_buffer_count`) is unchanged; a storage
            // texture is a separate per-stage limit and the composite spends
            // exactly one more of those. The group is always bound, with a 1x1
            // placeholder when AOV is off, because a bind group must satisfy
            // every layout entry whether or not the shader variant uses it.
            storage_texture_layout(8, COMPOSITE_HDR_FORMAT),
            texture_layout(9, COMPOSITE_SURFACE_DATA_FORMAT.sample_type()),
            texture_layout(
                10,
                crate::target::SURFACE_MATERIAL_A_GBUFFER_FORMAT.sample_type(),
            ),
            texture_layout(
                11,
                crate::target::SURFACE_MATERIAL_B_GBUFFER_FORMAT.sample_type(),
            ),
            texture_layout(
                12,
                crate::target::SURFACE_MATERIAL_C_GBUFFER_FORMAT.sample_type(),
            ),
            // 13 carries the per-tile punctual-light list. It is one storage
            // texture shared by the cull writer and the composite reader, so
            // the list costs no extra storage buffer (the pinned budget in
            // `composite_storage_buffer_count` is untouched) and no extra bind
            // group (the composite pipeline layout already spends the four
            // groups the portability floor allows). `ReadWrite` because the
            // writer and the reader are separate pipelines over the same
            // layout entry; `R32Uint` is in the WebGPU read-write storage set,
            // so no adapter feature is required.
            storage_texture_read_write_layout(13, LIGHT_CULL_TILE_FORMAT),
        ],
    }
}

fn surface_identity_layout_descriptor() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: Some("lighting-surface-identity-layout".into()),
        entries: vec![
            texture_layout(0, COMPOSITE_NORMAL_FORMAT.sample_type()),
            texture_layout(1, COMPOSITE_SURFACE_ID_FORMAT.sample_type()),
            storage_layout(2, MATERIAL_HEADER_BYTES, true),
            storage_layout(3, MATERIAL_PLAN_ROW_BYTES, true),
            storage_layout(4, MATERIAL_PROGRAM_ROW_BYTES, true),
            storage_layout(5, crate::target::SURFACE_IDENTITY_BYTES_PER_PIXEL, false),
            storage_layout(6, MATERIAL_LIGHTING_SURFACE_BYTES, true),
            uniform_layout(7),
            storage_layout(8, MATERIAL_OPTICAL_PROGRAM_ROW_BYTES, true),
            storage_layout(9, MATERIAL_OPTICAL_NODE_ROW_BYTES, true),
        ],
    }
}

/// Pipeline group used by the Native composite for canonical material data.
/// Group 2 is required by the material resolver and separate from lighting and targets.
pub(crate) const COMPOSITE_MATERIAL_GROUP: u32 = 2;
pub(crate) const COMPOSITE_RESPONSE_BYTES_PER_PIXEL: u64 = 16 * 4;
pub(crate) const MATERIAL_TEXTURE_ROW_BYTES: u64 =
    core::mem::size_of::<prism_render_material::GpuMaterialTexture>() as u64;
pub(crate) const MATERIAL_OPTICAL_PROGRAM_ROW_BYTES: u64 =
    (prism_render_material::OPTICAL_PROGRAM_ROW_WORDS * core::mem::size_of::<u32>()) as u64;
pub(crate) const MATERIAL_OPTICAL_NODE_ROW_BYTES: u64 =
    (prism_render_material::OPTICAL_NODE_ROW_WORDS * core::mem::size_of::<u32>()) as u64;
pub(crate) const MATERIAL_VT_PAGE_TABLE_BYTES: u64 = 16;
pub(crate) const MATERIAL_VT_CONFIG_BYTES: u64 = 32;

/// Required members of one canonical material snapshot. The default composite
/// consumes the same headers, parameter heap, execution tables, and texture
/// metadata that admitted the raster surface and identity tuple.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct LightingCompositeMaterialBuffers {
    pub headers: Option<prism_render_driver::BufferId>,
    pub headers_size_bytes: u64,
    pub parameters: Option<prism_render_driver::BufferId>,
    pub parameters_size_bytes: u64,
    pub texture_rows: Option<prism_render_driver::BufferId>,
    pub texture_rows_size_bytes: u64,
    pub execution_plans: Option<prism_render_driver::BufferId>,
    pub execution_plans_size_bytes: u64,
    pub execution_programs: Option<prism_render_driver::BufferId>,
    pub execution_programs_size_bytes: u64,
    pub optical_programs: Option<prism_render_driver::BufferId>,
    pub optical_programs_size_bytes: u64,
    pub optical_nodes: Option<prism_render_driver::BufferId>,
    pub optical_nodes_size_bytes: u64,
    pub material_version: u32,
    pub execution_version: u32,
    pub material_epoch: u64,
    pub vt_publication_generation: u64,
    pub texture_binding_version: u64,
    pub texture_image_version: u64,
}

/// The texture/VT lease paired with a canonical material snapshot. Texture rows
/// participate in frame-side range/semantic/generation validation, but are not
/// bound by composite group 2; SurfaceData's sampled planes already contain
/// the resolved texels. The VT page table and atlas remain producer resources.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct LightingCompositeMaterialResourceIds {
    pub headers: BufferId,
    pub parameters: BufferId,
    pub execution_plans: BufferId,
    pub execution_programs: BufferId,
    pub optical_programs: BufferId,
    pub optical_programs_size_bytes: u64,
    pub optical_nodes: BufferId,
    pub optical_nodes_size_bytes: u64,
    pub texture_rows: BufferId,
    pub texture_rows_size_bytes: u64,
    pub vt_page_table: BufferId,
    pub vt_page_table_size_bytes: u64,
    pub vt_config: BufferId,
    pub vt_config_size_bytes: u64,
    pub vt_atlas_view: TextureViewId,
    pub vt_sampler: SamplerId,
    pub device_generation: u64,
    pub publication_generation: u64,
    pub material_version: u32,
    pub execution_version: u32,
    pub material_epoch: u64,
    pub vt_publication_generation: u64,
    pub texture_binding_version: u64,
    pub texture_image_version: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LightingCompositeMaterialBindingError {
    MissingHeaders,
    MissingParameters,
    MissingTextureRows,
    MissingExecutionPlans,
    MissingExecutionPrograms,
    MissingOpticalPrograms,
    MissingOpticalNodes,
    MissingTextureOwner,
    InvalidResourceId {
        binding: u32,
    },
    InvalidBindingSize {
        binding: u32,
        size_bytes: u64,
        minimum_bytes: u64,
        row_bytes: u64,
    },
    MissingGenerationProof,
    GenerationMismatch {
        field: &'static str,
    },
}

impl core::fmt::Display for LightingCompositeMaterialBindingError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.write_str(match self {
            Self::MissingHeaders => "canonical material header buffer is missing",
            Self::MissingParameters => "canonical material parameter heap is missing",
            Self::MissingTextureRows => "canonical material texture rows are missing",
            Self::MissingExecutionPlans => "canonical material execution plan buffer is missing",
            Self::MissingExecutionPrograms => {
                "canonical material execution program buffer is missing"
            }
            Self::MissingOpticalPrograms => "canonical material optical program buffer is missing",
            Self::MissingOpticalNodes => "canonical material optical node buffer is missing",
            Self::MissingTextureOwner => "bindless composite is missing its texture owner",
            Self::InvalidResourceId { .. } => "canonical material resource id is invalid",
            Self::InvalidBindingSize { .. } => "canonical material storage binding size is invalid",
            Self::MissingGenerationProof => "canonical material generation proof is missing",
            Self::GenerationMismatch { .. } => "canonical material generations do not match",
        })
    }
}

impl std::error::Error for LightingCompositeMaterialBindingError {}

fn composite_material_layout_descriptor() -> BindGroupLayoutDescriptor {
    composite_material_layout_descriptor_for(false)
}

fn composite_material_layout_descriptor_for(bindless: bool) -> BindGroupLayoutDescriptor {
    let mut entries = vec![
        storage_layout(0, MATERIAL_HEADER_BYTES, true),
        storage_layout(1, MATERIAL_PARAMETER_WORD_BYTES, true),
        storage_layout(2, MATERIAL_TEXTURE_ROW_BYTES, true),
        // Composite only needs the plan row to reject optical plans until a
        // generated static optical module is linked. Optical rows belong to
        // the identity admission ABI, not to a composite interpreter.
        storage_layout(10, MATERIAL_PLAN_ROW_BYTES, true),
        storage_layout(5, MATERIAL_VT_PAGE_TABLE_BYTES, true),
        uniform_buffer_layout(6, MATERIAL_VT_CONFIG_BYTES),
        BindGroupLayoutEntry {
            binding: 7,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Texture {
                sample_type: TextureSampleType::Float,
                view_dimension: TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        },
        BindGroupLayoutEntry {
            binding: 8,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Sampler(SamplerBindingType::Filtering),
            count: None,
        },
    ];
    if bindless {
        entries.extend([
            BindGroupLayoutEntry {
                binding: 3,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::TextureArray {
                    sample_type: TextureSampleType::Float,
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                count: Some(MATERIAL_TEXTURE_HEAP_CAPACITY),
            },
            BindGroupLayoutEntry {
                binding: 4,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::SamplerArray(SamplerBindingType::Filtering),
                count: Some(MATERIAL_TEXTURE_HEAP_CAPACITY),
            },
            // The generation table stores one u32 per heap slot, not a full
            // material texture row.
            storage_layout(9, core::mem::size_of::<u32>() as u64, true),
        ]);
    }
    BindGroupLayoutDescriptor {
        label: Some("lighting-composite-material-layout".into()),
        entries,
    }
}

fn validate_composite_material_resources(
    resources: LightingCompositeMaterialResourceIds,
) -> Result<(), LightingCompositeMaterialBindingError> {
    let invalid_buffer = BufferId::from_parts(0, 0);
    for (binding, id) in [
        (0, resources.headers),
        (1, resources.parameters),
        (2, resources.texture_rows),
        (10, resources.execution_plans),
        (8, resources.execution_programs),
        // These rows are validated for the identity pass snapshot but are not
        // part of the composite group-2 ABI.
        (12, resources.optical_programs),
        (13, resources.optical_nodes),
    ] {
        if id == invalid_buffer {
            return Err(LightingCompositeMaterialBindingError::InvalidResourceId { binding });
        }
    }
    if resources.publication_generation == 0
        || resources.material_version == 0
        || resources.execution_version == 0
        || resources.material_epoch == 0
        || resources.vt_publication_generation == 0
    {
        return Err(LightingCompositeMaterialBindingError::MissingGenerationProof);
    }
    for (binding, size_bytes, minimum_bytes, row_bytes) in [
        (
            2,
            resources.texture_rows_size_bytes,
            MATERIAL_TEXTURE_ROW_BYTES,
            MATERIAL_TEXTURE_ROW_BYTES,
        ),
        (
            12,
            resources.optical_programs_size_bytes,
            MATERIAL_OPTICAL_PROGRAM_ROW_BYTES,
            MATERIAL_OPTICAL_PROGRAM_ROW_BYTES,
        ),
        (
            13,
            resources.optical_nodes_size_bytes,
            MATERIAL_OPTICAL_NODE_ROW_BYTES,
            MATERIAL_OPTICAL_NODE_ROW_BYTES,
        ),
    ] {
        if size_bytes < minimum_bytes || size_bytes % row_bytes != 0 {
            return Err(LightingCompositeMaterialBindingError::InvalidBindingSize {
                binding,
                size_bytes,
                minimum_bytes,
                row_bytes,
            });
        }
    }
    Ok(())
}

fn validate_composite_material_generation(
    buffers: LightingCompositeMaterialBuffers,
    resources: LightingCompositeMaterialResourceIds,
) -> Result<(), LightingCompositeMaterialBindingError> {
    let texture_rows = buffers
        .texture_rows
        .ok_or(LightingCompositeMaterialBindingError::MissingTextureRows)?;
    if texture_rows != resources.texture_rows
        || buffers.texture_rows_size_bytes != resources.texture_rows_size_bytes
        || buffers.headers != Some(resources.headers)
        || buffers.parameters != Some(resources.parameters)
        || buffers.execution_plans != Some(resources.execution_plans)
        || buffers.execution_programs != Some(resources.execution_programs)
        || buffers.optical_programs != Some(resources.optical_programs)
        || buffers.optical_programs_size_bytes != resources.optical_programs_size_bytes
        || buffers.optical_nodes != Some(resources.optical_nodes)
        || buffers.optical_nodes_size_bytes != resources.optical_nodes_size_bytes
    {
        return Err(LightingCompositeMaterialBindingError::GenerationMismatch {
            field: "texture_rows",
        });
    }
    for (field, left, right) in [
        (
            "material_version",
            buffers.material_version as u64,
            resources.material_version as u64,
        ),
        (
            "execution_version",
            buffers.execution_version as u64,
            resources.execution_version as u64,
        ),
        (
            "material_epoch",
            buffers.material_epoch,
            resources.material_epoch,
        ),
        (
            "vt_publication_generation",
            buffers.vt_publication_generation,
            resources.vt_publication_generation,
        ),
        (
            "texture_binding_version",
            buffers.texture_binding_version,
            resources.texture_binding_version,
        ),
        (
            "texture_image_version",
            buffers.texture_image_version,
            resources.texture_image_version,
        ),
    ] {
        if left != right || (left == 0 && !field.starts_with("texture_")) {
            return Err(LightingCompositeMaterialBindingError::GenerationMismatch { field });
        }
    }
    if buffers.material_version != buffers.execution_version {
        return Err(LightingCompositeMaterialBindingError::GenerationMismatch {
            field: "execution_version",
        });
    }
    Ok(())
}

fn validate_composite_material_buffers(
    buffers: LightingCompositeMaterialBuffers,
) -> Result<[(prism_render_driver::BufferId, u64); 3], LightingCompositeMaterialBindingError> {
    let bindings = [
        (
            buffers
                .headers
                .ok_or(LightingCompositeMaterialBindingError::MissingHeaders)?,
            buffers.headers_size_bytes,
            MATERIAL_HEADER_BYTES,
            MATERIAL_HEADER_BYTES,
        ),
        (
            buffers
                .parameters
                .ok_or(LightingCompositeMaterialBindingError::MissingParameters)?,
            buffers.parameters_size_bytes,
            MATERIAL_PARAMETER_WORD_BYTES,
            MATERIAL_PARAMETER_WORD_BYTES,
        ),
        (
            buffers
                .execution_plans
                .ok_or(LightingCompositeMaterialBindingError::MissingExecutionPlans)?,
            buffers.execution_plans_size_bytes,
            MATERIAL_PLAN_ROW_BYTES,
            MATERIAL_PLAN_ROW_BYTES,
        ),
    ];
    for (binding, (_, size_bytes, minimum_bytes, row_bytes)) in
        [0u32, 1, 10].into_iter().zip(bindings)
    {
        if size_bytes < minimum_bytes || size_bytes % row_bytes != 0 {
            return Err(LightingCompositeMaterialBindingError::InvalidBindingSize {
                binding,
                size_bytes,
                minimum_bytes,
                row_bytes,
            });
        }
    }
    Ok(bindings.map(|(buffer, size_bytes, _, _)| (buffer, size_bytes)))
}

fn validate_material_buffers(
    buffers: LightingCompositeMaterialBuffers,
) -> Result<[(prism_render_driver::BufferId, u64); 7], LightingCompositeMaterialBindingError> {
    let bindings = [
        (
            buffers
                .headers
                .ok_or(LightingCompositeMaterialBindingError::MissingHeaders)?,
            buffers.headers_size_bytes,
            MATERIAL_HEADER_BYTES,
            MATERIAL_HEADER_BYTES,
        ),
        (
            buffers
                .parameters
                .ok_or(LightingCompositeMaterialBindingError::MissingParameters)?,
            buffers.parameters_size_bytes,
            MATERIAL_PARAMETER_WORD_BYTES,
            MATERIAL_PARAMETER_WORD_BYTES,
        ),
        (
            buffers
                .execution_plans
                .ok_or(LightingCompositeMaterialBindingError::MissingExecutionPlans)?,
            buffers.execution_plans_size_bytes,
            MATERIAL_PLAN_ROW_BYTES,
            MATERIAL_PLAN_ROW_BYTES,
        ),
        (
            buffers
                .execution_programs
                .ok_or(LightingCompositeMaterialBindingError::MissingExecutionPrograms)?,
            buffers.execution_programs_size_bytes,
            MATERIAL_PROGRAM_ROW_BYTES,
            MATERIAL_PROGRAM_ROW_BYTES,
        ),
        (
            buffers
                .optical_programs
                .ok_or(LightingCompositeMaterialBindingError::MissingOpticalPrograms)?,
            buffers.optical_programs_size_bytes,
            MATERIAL_OPTICAL_PROGRAM_ROW_BYTES,
            MATERIAL_OPTICAL_PROGRAM_ROW_BYTES,
        ),
        (
            buffers
                .optical_nodes
                .ok_or(LightingCompositeMaterialBindingError::MissingOpticalNodes)?,
            buffers.optical_nodes_size_bytes,
            MATERIAL_OPTICAL_NODE_ROW_BYTES,
            MATERIAL_OPTICAL_NODE_ROW_BYTES,
        ),
        (
            buffers
                .texture_rows
                .ok_or(LightingCompositeMaterialBindingError::MissingTextureRows)?,
            buffers.texture_rows_size_bytes,
            MATERIAL_TEXTURE_ROW_BYTES,
            MATERIAL_TEXTURE_ROW_BYTES,
        ),
    ];
    for (binding, (_, size_bytes, minimum_bytes, row_bytes)) in bindings.iter().copied().enumerate()
    {
        if size_bytes < minimum_bytes || size_bytes % row_bytes != 0 {
            return Err(LightingCompositeMaterialBindingError::InvalidBindingSize {
                binding: binding as u32,
                size_bytes,
                minimum_bytes,
                row_bytes,
            });
        }
    }
    Ok(bindings.map(|(buffer, size_bytes, _, _)| (buffer, size_bytes)))
}

/// Validates the immutable execution rows with the same family, channel,
/// domain, and mask rules used by the SurfaceIdentity producer. Keeping this
/// check on the CPU admission path prevents a malformed published table from
/// reaching a frame only to be cleared per pixel by the GPU consumer.
pub(crate) fn native_execution_tables_are_valid(
    plan_rows: &[[u32; prism_render_material::EXECUTION_PLAN_ROW_WORDS]],
    program_rows: &[[u32; 5]],
) -> bool {
    let empty_plan = [u32::MAX; prism_render_material::EXECUTION_PLAN_ROW_WORDS];
    let empty_program = [0; 5];
    if plan_rows.len() == 1 && plan_rows[0] == empty_plan {
        return program_rows.len() == 1 && program_rows[0] == empty_program;
    }
    if plan_rows.is_empty()
        || program_rows.is_empty()
        || !program_rows
            .iter()
            .all(|program| native_execution_program_row_is_valid(program))
    {
        return false;
    }

    plan_rows.iter().all(|plan| {
        // Word seven is the optional static optical-program index. Its
        // sentinel and dense indices are validated by table/source admission;
        // it must not invalidate an otherwise valid response plan here.
        if plan[0] == u32::MAX || plan[0] as usize >= program_rows.len() {
            return false;
        }
        let left = program_rows[plan[0] as usize];
        if plan[1] == u32::MAX {
            return plan[2] == u32::from(left[0] != 0)
                && plan[3] == 0
                && plan[4] == 0
                && plan[5] == 0
                && plan[6] == 0;
        }
        let Some(right) = program_rows.get(plan[1] as usize).copied() else {
            return false;
        };
        if plan[3] == 0
            || plan[3] & !31 != 0
            || !(1..=5).contains(&plan[4])
            || plan[6] > 2
            || ((2..=4).contains(&plan[4]) && plan[5] != 0)
            || (plan[4] == 5 && plan[5] > 3)
            || (plan[6] == 0 && plan[3] != 31)
            || (plan[6] == 1 && plan[3] != 1)
        {
            return false;
        }
        let expected_family = if left[0] == 0 && right[0] == 0 { 0 } else { 2 };
        plan[2] == expected_family
    })
}

fn native_execution_program_row_is_valid(program: &[u32; 5]) -> bool {
    match program[0] {
        0..=2 => program[4] == program[0],
        3 => true,
        _ => false,
    }
}

#[cfg(test)]
mod composite_contract_tests {
    use super::*;
    use crate::target::SURFACE_IDENTITY_BYTES_PER_PIXEL;

    fn target() -> LightingCompositeTarget {
        LightingCompositeTarget {
            position_x_view: TextureViewId::from_parts(1, 1),
            position_y_view: TextureViewId::from_parts(2, 1),
            position_z_view: TextureViewId::from_parts(3, 1),
            normal_view: TextureViewId::from_parts(4, 1),
            albedo_view: TextureViewId::from_parts(5, 1),
            surface_id_view: TextureViewId::from_parts(7, 1),
            surface_data_view: TextureViewId::from_parts(11, 1),
            sampled_material_a_view: TextureViewId::from_parts(12, 1),
            sampled_material_b_view: TextureViewId::from_parts(13, 1),
            sampled_material_c_view: TextureViewId::from_parts(14, 1),
            surface_identity_buffer: BufferId::from_parts(9, 1),
            surface_identity_size_bytes: 1920 * 1080 * SURFACE_IDENTITY_BYTES_PER_PIXEL,
            hdr_target_view: TextureViewId::from_parts(8, 1),
            response_output_buffer: BufferId::from_parts(10, 1),
            response_output_size_bytes: 1920 * 1080 * COMPOSITE_RESPONSE_BYTES_PER_PIXEL,
            width: 1920,
            height: 1080,
        }
    }

    #[test]
    fn gbuffer_formats_fit_the_webgpu_per_sample_attachment_budget() {
        let formats = [
            COMPOSITE_POSITION_X_FORMAT,
            COMPOSITE_POSITION_Y_FORMAT,
            COMPOSITE_POSITION_Z_FORMAT,
            COMPOSITE_NORMAL_FORMAT,
            COMPOSITE_ALBEDO_FORMAT,
            COMPOSITE_SURFACE_ID_FORMAT,
            COMPOSITE_SURFACE_DATA_FORMAT,
            crate::target::SURFACE_MATERIAL_A_GBUFFER_FORMAT,
            crate::target::SURFACE_MATERIAL_B_GBUFFER_FORMAT,
            crate::target::SURFACE_MATERIAL_C_GBUFFER_FORMAT,
        ];
        assert_eq!(
            formats
                .iter()
                .map(|format| format.bytes_per_texel())
                .sum::<u32>(),
            56
        );
        // WebGPU target pixel byte cost is NOT the stored texel size:
        // rgba8unorm(-srgb) costs 8, not 4. The actual GPU pipeline/pass tests
        // below remain the authority for backend acceptance of this profile.
        let bytes_per_sample = formats
            .into_iter()
            .map(|format| match format {
                TextureFormat::R32Float => 4,
                TextureFormat::Rgba16Float => 8,
                TextureFormat::Rgba8UnormSrgb => 8,
                TextureFormat::Rgba8Unorm => 4,
                TextureFormat::R32Uint => 4,
                _ => unreachable!("unexpected GBuffer format"),
            })
            .sum::<u32>();
        assert_eq!(bytes_per_sample, 60);
    }

    #[test]
    fn composite_target_requires_a_real_extent() {
        assert_eq!(validate_composite_target(target()), Ok(()));
        assert_eq!(
            validate_composite_target(LightingCompositeTarget {
                surface_identity_size_bytes: target().surface_identity_size_bytes - 1,
                ..target()
            }),
            Err(LightingCompositeTargetError::InvalidIdentitySize)
        );
        for (width, height) in [(0, 1080), (1920, 0), (0, 0)] {
            assert_eq!(
                validate_composite_target(LightingCompositeTarget {
                    width,
                    height,
                    ..target()
                }),
                Err(LightingCompositeTargetError::ZeroExtent)
            );
        }
    }

    #[test]
    fn composite_target_rejects_view_aliasing() {
        for left in 0..11 {
            for right in left + 1..11 {
                let mut views = core::array::from_fn::<_, 11, _>(|i| {
                    TextureViewId::from_parts(i as u32 + 1, 1)
                });
                views[right] = views[left];
                let aliased = LightingCompositeTarget {
                    position_x_view: views[0],
                    position_y_view: views[1],
                    position_z_view: views[2],
                    normal_view: views[3],
                    albedo_view: views[4],
                    surface_id_view: views[5],
                    surface_data_view: views[6],
                    sampled_material_a_view: views[7],
                    sampled_material_b_view: views[8],
                    sampled_material_c_view: views[9],
                    hdr_target_view: views[10],
                    ..target()
                };
                assert_eq!(
                    validate_composite_target(aliased),
                    Err(LightingCompositeTargetError::DuplicateView { view: views[left] })
                );
            }
        }
    }

    #[test]
    fn composite_dispatch_covers_every_target_pixel() {
        assert_eq!(
            [
                target().width.div_ceil(COMPOSITE_WORKGROUP_X),
                target().height.div_ceil(COMPOSITE_WORKGROUP_Y),
                1,
            ],
            [240, 135, 1]
        );
        for (width, height, expected) in [(1, 1, [1, 1, 1]), (9, 7, [2, 1, 1]), (8, 8, [1, 1, 1])] {
            assert_eq!(
                LightingGpuPass::composite_workgroups(LightingCompositeTarget {
                    width,
                    height,
                    ..target()
                }),
                expected
            );
        }
    }

    #[test]
    fn composite_layout_has_explicit_bindings_without_placeholder_slots() {
        let static_layout = composite_static_layout_descriptor();
        assert_eq!(
            static_layout
                .entries
                .iter()
                .map(|entry| entry.binding)
                .collect::<Vec<_>>(),
            (0..=9).collect::<Vec<_>>()
        );
        assert!(static_layout
            .entries
            .iter()
            .all(|entry| entry.validate().is_ok()));

        let target_layout = composite_target_layout_descriptor();
        // Binding 8 is the AOV plane stack. It is a real binding with a real
        // resource (a 1x1 placeholder when no capture is requested), not a
        // placeholder slot: the plain shader variant simply never stores to it.
        // Binding 13 is the forward+ tile list. It is shared with the cull
        // dispatch through `read_write` so the writer and this reader use one
        // layout entry, one view and one transition — a storage *texture* also
        // costs no slot in the pinned storage-buffer budget.
        assert_eq!(
            target_layout
                .entries
                .iter()
                .map(|entry| entry.binding)
                .collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
        );
        assert!(target_layout
            .entries
            .iter()
            .all(|entry| entry.validate().is_ok()));
        for (entry, sample_type) in target_layout.entries[..6].iter().zip([
            TextureSampleType::UnfilterableFloat,
            TextureSampleType::UnfilterableFloat,
            TextureSampleType::UnfilterableFloat,
            TextureSampleType::Float,
            TextureSampleType::Float,
            TextureSampleType::Uint,
        ]) {
            assert_eq!(
                entry.ty,
                BindingType::Texture {
                    sample_type,
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                }
            );
        }
        assert!(target_layout
            .entries
            .iter()
            .all(|entry| entry.visibility == ShaderStages::COMPUTE && entry.count.is_none()));
        assert_eq!(
            target_layout.entries[6].ty,
            BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: Some(SURFACE_IDENTITY_BYTES_PER_PIXEL),
            }
        );
        assert_eq!(
            target_layout.entries[7].ty,
            BindingType::StorageTexture {
                access: StorageTextureAccess::WriteOnly,
                format: COMPOSITE_HDR_FORMAT,
                view_dimension: TextureViewDimension::D2,
            }
        );
        assert_eq!(
            target_layout.entries[9].ty,
            BindingType::Texture {
                sample_type: TextureSampleType::Float,
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            }
        );
    }

    #[test]
    fn composite_material_group_has_canonical_required_storage_contract() {
        let layout = composite_material_layout_descriptor();
        assert_eq!(COMPOSITE_MATERIAL_GROUP, 2);
        assert_eq!(
            layout.entries.iter().map(|entry| entry.binding).collect::<Vec<_>>(),
            vec![0, 1, 2, 10, 5, 6, 7, 8]
        );
        assert!(layout.entries.iter().all(|entry| {
            entry.validate().is_ok() && entry.visibility == ShaderStages::COMPUTE
        }));
        for (binding, minimum) in [
            (0, MATERIAL_HEADER_BYTES),
            (1, MATERIAL_PARAMETER_WORD_BYTES),
            (2, MATERIAL_TEXTURE_ROW_BYTES),
            (10, MATERIAL_PLAN_ROW_BYTES),
            (5, MATERIAL_VT_PAGE_TABLE_BYTES),
            (6, MATERIAL_VT_CONFIG_BYTES),
        ] {
            let entry = layout.entries.iter().find(|entry| entry.binding == binding).unwrap();
            let expected = if binding == 6 {
                BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: Some(minimum),
                }
            } else {
                BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: Some(minimum),
                }
            };
            assert_eq!(entry.ty, expected);
        }
        assert!(matches!(
            layout.entries.iter().find(|entry| entry.binding == 7).unwrap().ty,
            BindingType::Texture { .. }
        ));
        assert!(matches!(
            layout.entries.iter().find(|entry| entry.binding == 8).unwrap().ty,
            BindingType::Sampler(_)
        ));

        let bindless = composite_material_layout_descriptor_for(true);
        assert_eq!(
            bindless.entries.iter().map(|entry| entry.binding).collect::<Vec<_>>(),
            vec![0, 1, 2, 10, 5, 6, 7, 8, 3, 4, 9]
        );
        assert_eq!(
            bindless.entries.iter().find(|entry| entry.binding == 9).unwrap().ty,
            BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: Some(core::mem::size_of::<u32>() as u64),
            }
        );

        let ids =
            [0, 1, 2, 3].map(|index| prism_render_driver::BufferId::from_parts(index + 10, 7));
        let sizes = [
            MATERIAL_HEADER_BYTES * 4,
            256,
            MATERIAL_PLAN_ROW_BYTES * 3,
            MATERIAL_PROGRAM_ROW_BYTES * 2,
        ];
        let valid = LightingCompositeMaterialBuffers {
            headers: Some(ids[0]),
            headers_size_bytes: sizes[0],
            parameters: Some(ids[1]),
            parameters_size_bytes: sizes[1],
            execution_plans: Some(ids[2]),
            execution_plans_size_bytes: sizes[2],
            execution_programs: Some(ids[3]),
            execution_programs_size_bytes: sizes[3],
            texture_rows: Some(ids[0]),
            texture_rows_size_bytes: MATERIAL_TEXTURE_ROW_BYTES,
            ..Default::default()
        };
        assert_eq!(
            validate_composite_material_buffers(valid),
            Ok([
                (ids[0], sizes[0]),
                (ids[1], sizes[1]),
                (ids[2], sizes[2]),
            ])
        );
        for (missing, expected) in [
            (0, LightingCompositeMaterialBindingError::MissingHeaders),
            (1, LightingCompositeMaterialBindingError::MissingParameters),
            (
                10,
                LightingCompositeMaterialBindingError::MissingExecutionPlans,
            ),
        ] {
            let mut incomplete = valid;
            match missing {
                0 => incomplete.headers = None,
                1 => incomplete.parameters = None,
                10 => incomplete.execution_plans = None,
                _ => unreachable!(),
            }
            assert_eq!(
                validate_composite_material_buffers(incomplete),
                Err(expected)
            );
        }
        for (binding, invalid_size) in [
            (0, MATERIAL_HEADER_BYTES - 1),
            (1, 3),
            (10, MATERIAL_PLAN_ROW_BYTES - 1),
        ] {
            let mut invalid = valid;
            match binding {
                0 => invalid.headers_size_bytes = invalid_size,
                1 => invalid.parameters_size_bytes = invalid_size,
                10 => invalid.execution_plans_size_bytes = invalid_size,
                _ => unreachable!(),
            }
            assert!(matches!(
                validate_composite_material_buffers(invalid),
                Err(LightingCompositeMaterialBindingError::InvalidBindingSize { binding: actual, .. }) if actual == binding
            ));
        }
        assert_eq!(
            validate_composite_material_buffers(LightingCompositeMaterialBuffers::default()),
            Err(LightingCompositeMaterialBindingError::MissingHeaders)
        );
    }

    #[test]
    fn composite_material_resources_validate_rows_and_snapshot_boundaries() {
        let resources = LightingCompositeMaterialResourceIds {
            headers: BufferId::from_parts(10, 7),
            parameters: BufferId::from_parts(11, 7),
            execution_plans: BufferId::from_parts(12, 7),
            execution_programs: BufferId::from_parts(13, 7),
            optical_programs: BufferId::from_parts(14, 7),
            optical_programs_size_bytes: MATERIAL_OPTICAL_PROGRAM_ROW_BYTES,
            optical_nodes: BufferId::from_parts(15, 7),
            optical_nodes_size_bytes: MATERIAL_OPTICAL_NODE_ROW_BYTES,
            texture_rows: BufferId::from_parts(20, 7),
            texture_rows_size_bytes: MATERIAL_TEXTURE_ROW_BYTES * 4,
            vt_page_table: BufferId::from_parts(21, 7),
            vt_page_table_size_bytes: MATERIAL_VT_PAGE_TABLE_BYTES,
            vt_config: BufferId::from_parts(22, 7),
            vt_config_size_bytes: MATERIAL_VT_CONFIG_BYTES,
            vt_atlas_view: TextureViewId::from_parts(23, 7),
            vt_sampler: SamplerId::from_parts(24, 7),
            device_generation: 3,
            publication_generation: 9,
            material_version: 1,
            execution_version: 1,
            material_epoch: 1,
            vt_publication_generation: 9,
            texture_binding_version: 1,
            texture_image_version: 1,
        };
        assert_eq!(validate_composite_material_resources(resources), Ok(()));
        let mut too_small = resources;
        too_small.texture_rows_size_bytes = MATERIAL_TEXTURE_ROW_BYTES - 1;
        assert!(matches!(
            validate_composite_material_resources(too_small),
            Err(LightingCompositeMaterialBindingError::InvalidBindingSize { binding: 2, .. })
        ));
        // VT is resolved by the producer/SurfaceData path before composite;
        // changing its producer handle does not change the two-buffer
        // composite binding contract.
        let mut producer_vt = resources;
        producer_vt.vt_atlas_view = TextureViewId::from_parts(0, 0);
        assert_eq!(validate_composite_material_resources(producer_vt), Ok(()));

        let mut missing_rows = resources;
        missing_rows.texture_rows = BufferId::from_parts(0, 0);
        assert_eq!(
            validate_composite_material_resources(missing_rows),
            Err(LightingCompositeMaterialBindingError::InvalidResourceId { binding: 2 })
        );
    }

    #[test]
    fn composite_material_generation_rejects_cross_publication_rows_and_programs() {
        let resources = LightingCompositeMaterialResourceIds {
            headers: BufferId::from_parts(30, 7),
            parameters: BufferId::from_parts(31, 7),
            execution_plans: BufferId::from_parts(32, 7),
            execution_programs: BufferId::from_parts(33, 7),
            optical_programs: BufferId::from_parts(34, 7),
            optical_programs_size_bytes: MATERIAL_OPTICAL_PROGRAM_ROW_BYTES,
            optical_nodes: BufferId::from_parts(35, 7),
            optical_nodes_size_bytes: MATERIAL_OPTICAL_NODE_ROW_BYTES,
            texture_rows: BufferId::from_parts(20, 7),
            texture_rows_size_bytes: MATERIAL_TEXTURE_ROW_BYTES,
            vt_page_table: BufferId::from_parts(21, 7),
            vt_page_table_size_bytes: MATERIAL_VT_PAGE_TABLE_BYTES,
            vt_config: BufferId::from_parts(22, 7),
            vt_config_size_bytes: MATERIAL_VT_CONFIG_BYTES,
            vt_atlas_view: TextureViewId::from_parts(23, 7),
            vt_sampler: SamplerId::from_parts(24, 7),
            device_generation: 3,
            publication_generation: 9,
            material_version: 4,
            execution_version: 4,
            material_epoch: 12,
            vt_publication_generation: 9,
            texture_binding_version: 1,
            texture_image_version: 1,
        };
        let buffers = LightingCompositeMaterialBuffers {
            headers: Some(BufferId::from_parts(30, 7)),
            headers_size_bytes: MATERIAL_HEADER_BYTES,
            parameters: Some(BufferId::from_parts(31, 7)),
            parameters_size_bytes: MATERIAL_PARAMETER_WORD_BYTES,
            texture_rows: Some(resources.texture_rows),
            texture_rows_size_bytes: resources.texture_rows_size_bytes,
            execution_plans: Some(BufferId::from_parts(32, 7)),
            execution_plans_size_bytes: MATERIAL_PLAN_ROW_BYTES,
            execution_programs: Some(BufferId::from_parts(33, 7)),
            execution_programs_size_bytes: MATERIAL_PROGRAM_ROW_BYTES,
            optical_programs: Some(resources.optical_programs),
            optical_programs_size_bytes: resources.optical_programs_size_bytes,
            optical_nodes: Some(resources.optical_nodes),
            optical_nodes_size_bytes: resources.optical_nodes_size_bytes,
            material_version: 4,
            execution_version: 4,
            material_epoch: 12,
            vt_publication_generation: 9,
            texture_binding_version: 1,
            texture_image_version: 1,
        };
        assert_eq!(
            validate_composite_material_generation(buffers, resources),
            Ok(())
        );

        let mut stale = resources;
        stale.texture_rows = BufferId::from_parts(99, 7);
        assert!(matches!(
            validate_composite_material_generation(buffers, stale),
            Err(LightingCompositeMaterialBindingError::GenerationMismatch {
                field: "texture_rows"
            })
        ));
        let mut wrong_execution = buffers;
        wrong_execution.execution_version = 5;
        assert!(matches!(
            validate_composite_material_generation(wrong_execution, resources),
            Err(LightingCompositeMaterialBindingError::GenerationMismatch {
                field: "execution_version"
            })
        ));
    }

    #[test]
    fn composite_rejects_non_finite_response_before_publication() {
        let shader = build_composite_shader_source(None, false);
        let blend = shader
            .find("response = composite_blend_response(")
            .expect("MaskBlend response blend must remain in the composite shader");
        let finite = shader
            .find("if (!composite_response_is_finite(response))")
            .expect("composite response must be finite-validated");
        let publish = shader
            .find("composite_store_response(identity_index, response);")
            .expect("response publication must remain explicit");
        assert!(
            blend < finite,
            "finite validation must follow response blending"
        );
        assert!(
            finite < publish,
            "finite validation must precede response publication"
        );
        assert!(
            shader[finite..].contains("textureStore(hdr_target, pixel, vec4<f32>(0.0));"),
            "invalid response must fail closed to a cleared HDR pixel"
        );
    }

    #[test]
    fn composite_registered_blend_arms_use_distinct_program_ids() {
        let shader = LIGHTING_COMPOSITE_WGSL.split_whitespace().collect::<String>();
        assert!(shader.contains("identity.left_program_kind,identity.left_program_id,"));
        assert!(shader.contains("identity.right_program_kind,identity.right_program_id,"));
        assert!(super::NATIVE_REGISTERED_ADAPTER_WGSL.contains("program_id: u32,"));
        assert!(super::NATIVE_REGISTERED_ADAPTER_WGSL.contains("        program_id,\n"));
    }

    #[test]
    fn registered_responses_receive_texture_folded_surface_parameters() {
        let shader = build_composite_shader_source(None, false);
        assert!(shader.contains("fn composite_parameters_from_sampled_surface("));
        assert!(shader.contains(
            "let sampled_parameters = composite_parameters_from_sampled_surface("
        ));
        let compact=shader.split_whitespace().collect::<String>();
        assert!(compact.contains("sampled_parameters,surface_data.xy,"));
        assert!(!compact.contains("material.surface,surface_data.xy,normal_sample.a,"));
    }

    #[test]
    fn composite_admission_is_canonical_and_mask_is_fail_closed() {
        let material = include_str!("shaders/composite_material.wesl");
        for contract in [
            "composite_execution_identity_is_valid",
            "header.execution_program_index == identity.left_program_index",
            "identity.program_kind != identity.left_program_kind",
            "any pair of builtin arms is a fused builtin blend",
            "let builtin_pair = identity.left_program_kind < 3u",
            "identity.mask_kind == 2u",
            "identity.mask_kind == 3u",
            "composite_sample_mask_value",
        ] {
            assert!(
                material.contains(contract),
                "missing canonical material admission contract: {contract}"
            );
        }

        let shader = build_composite_shader_source(None, false);
        assert!(shader.contains("raw < 0.0 || raw > 1.0"));
        assert!(shader.contains("return CompositeMaskValue(true, raw);"));
        assert!(!material.contains("composite_material_texture_rows_are_valid"));
        assert!(!material.contains("composite_material_vt_"));
        assert!(!shader.contains("mix(left.words"));
        assert!(shader.contains("composite_lerp(left.words[3]"));
    }

    #[test]
    fn composite_optical_path_requires_a_linked_static_program() {
        let material = include_str!("shaders/composite_material.wesl");
        assert!(material.contains("struct CompositeExecutionPlanRow"));
        assert!(material.contains("@group(2) @binding(10)"));
        assert!(material.contains("optical_program_index: u32"));
        assert!(material.contains("composite_static_plan_is_valid"));
        assert!(super::LIGHTING_COMPOSITE_WGSL.contains(
            "if (optical_program_index != 0xffffffffu)"
        ));
        assert!(!material.contains("OpticalProgramRow"));
        assert!(!material.contains("OpticalNodeRow"));
        assert!(!material.contains("opcode"));
        assert!(!material.contains("composite_optical_nodes"));
    }

    #[test]
    fn composite_builtin_pair_admission_matches_execution_family_contract() {
        let programs = [
            [0, 0, 1, 0, 0],
            [1, 0, 1, 0, 1],
            [2, 0, 1, 0, 2],
            [3, 0, 1, 0, 77],
        ];
        let single_lit = [0, u32::MAX, 0, 0, 0, 0, 0, 0];
        let single_npr = [1, u32::MAX, 1, 0, 0, 0, 0, 0];
        let lit_lit = [0, 0, 0, 31, 5, 0, 0, 0];
        let lit_npr = [0, 1, 2, 31, 5, 0, 0, 0];
        let registered_lit = [3, 0, 2, 1, 5, 2, 1, 0];

        assert!(native_execution_tables_are_valid(
            &[single_lit, single_npr, lit_lit, lit_npr, registered_lit],
            &programs,
        ));

        for (index, wrong_family) in [(2, 1), (3, 0), (4, 1)] {
            let mut invalid = [single_lit, single_npr, lit_lit, lit_npr, registered_lit];
            invalid[index][2] = wrong_family;
            assert!(
                !native_execution_tables_are_valid(&invalid, &programs),
                "plan {index} must reject family {wrong_family}"
            );
        }
    }

    #[test]
    fn native_execution_table_contract_rejects_invalid_channel_domain_and_mask_rows() {
        let programs = [[0, 0, 1, 0, 0], [3, 0, 1, 0, 77]];
        let valid = [0, 1, 2, 1, 5, 3, 1, 0];
        assert!(native_execution_tables_are_valid(&[valid], &programs));

        for invalid in [
            [0, 1, 2, 0, 5, 0, 1, 0],
            [0, 1, 2, 2, 5, 0, 1, 0],
            [0, 1, 2, 31, 5, 0, 1, 0],
            [0, 1, 2, 1, 5, 4, 1, 0],
            [0, 1, 2, 1, 5, 3, 0, 0],
            [0, 1, 2, 1, 6, 0, 1, 0],
            [0, 1, 2, 1, 2, 1, 1, 0],
        ] {
            assert!(!native_execution_tables_are_valid(&[invalid], &programs));
        }
    }

    #[test]
    fn surface_identity_admission_matches_composite_execution_families() {
        let identity = include_str!("shaders/surface_identity.wesl");
        for contract in [
            "let expected_family = select(1u, 0u, left.kind == 0u);",
            "if (plan.family == 1u",
            "(both_lit && plan.family != 0u)",
            "(!both_lit && plan.family != 2u)",
            "plan.mask_kind == 5u && plan.mask_index > 3u",
        ] {
            assert!(
                identity.contains(contract),
                "missing surface identity execution-family contract: {contract}"
            );
        }
    }

    #[test]
    fn composite_consumes_native_sampled_material_planes() {
        let shader = LIGHTING_COMPOSITE_WGSL;
        for declaration in [
            "@group(1) @binding(10)",
            "@group(1) @binding(11)",
            "@group(1) @binding(12)",
            "let sampled_material = composite_sample_material(",
            "surface.base_color = sampled_base_color",
            "surface.emissive = sampled_material.emissive * material.surface.emission_luminance",
            "surface.metallic = sampled_material.metallic",
            "let uv_gradients = textureLoad(sampled_material_a_gbuffer, pixel, 0)",
            "surface.perceptual_roughness = sampled_material_b.x",
            "surface.ambient_occlusion = sampled_material_b.y",
            "surface.clearcoat = sampled_material_b.z",
            "surface.clearcoat_roughness = sampled_material_c.coat_roughness",
            "surface.transmission_color = sampled_material.transmission_color",
            "surface.subsurface_color = sampled_material.subsurface_color",
            "surface.anisotropy = sampled_material.anisotropy",
            "surface.iridescence = sampled_material.thin_film_weight",
            "composite_material_c_has_flag",
            "COMPOSITE_MATERIAL_C_FLAG_TEXTURE_CONTRACT_VALID",
            "COMPOSITE_MATERIAL_C_FLAG_UV_GRADIENTS_VALID",
            "COMPOSITE_MATERIAL_C_FLAG_HAS_CLEARCOAT_NORMAL",
            "composite_unpack_material_c",
        ] {
            assert!(
                shader.contains(declaration),
                "missing Native sampled channel consumer: {declaration}"
            );
        }
    }

    #[test]
    fn composite_rejects_malformed_texture_ranges_before_default_sampling() {
        let material = include_str!("shaders/composite_material.wesl");
        let range_guard = material
            .find("header.texture_offset > rows_len")
            .expect("composite must guard the authored texture row range");
        let invalidation = material[range_guard..]
            .find("sampled.texture_contract_valid = false;")
            .expect("malformed texture ranges must invalidate the sampled contract");
        let return_after_invalidation = material[range_guard..]
            .find("return sampled;")
            .expect("malformed texture ranges must return the invalid sampled record");
        assert!(
            invalidation < return_after_invalidation,
            "composite must invalidate before returning its sampled defaults"
        );
    }

    #[test]
    fn composite_does_not_rebind_texture_metadata() {
        let shader = LIGHTING_COMPOSITE_WGSL;
        assert!(!shader.contains("composite_material_texture_rows"));
        assert!(!shader.contains("composite_texture_semantic_is_valid"));
    }

    #[test]
    fn identity_pass_validates_execution_tables_before_composite() {
        let shader = build_composite_shader_source(None, false);
        for declaration in [
            "@group(2) @binding(0)",
            "@group(2) @binding(1)",
            "composite_load_surface_identity",
            "composite_store_response",
        ] {
            assert!(
                shader.contains(declaration),
                "missing composite canonical-table consumer: {declaration}"
            );
        }
        let surface_decode = shader
            .find("let material = prism_composite_material_surface(identity);")
            .expect("surface decode must remain explicit");
        let identity = include_str!("shaders/surface_identity.wesl");
        assert!(identity.contains("execution_tuple_is_supported(material_index, header)"));
        assert!(identity.contains("execution_plan_semantics_are_valid"));
        assert!(surface_decode > 0);
    }

    #[test]
    fn lobe_budget_native_uniform_matches_the_wesl_eight_word_abi() {
        assert_eq!(core::mem::size_of::<GpuLobeSampleBudget>(), 32);
        assert_eq!(LOBE_SAMPLE_BUDGET_BYTES, 32);
        let budget = GpuLobeSampleBudget::for_quality(ShadingQuality::High);
        assert_eq!(budget.sss_separable_taps, 13);
        assert_eq!(budget.sss_preintegration_steps, 160);
        assert_eq!(budget.translucency_profile_samples, 48);
        assert_eq!(budget.multiscatter_dir_samples, 64);
        assert_eq!(budget.multiscatter_march_samples, 16);
        assert_eq!(budget.total_samples, 301);
        assert_eq!(budget.revision, 0);
        assert_eq!(
            budget.max_full_lobes,
            LobeSamplingPolicy::for_quality(ShadingQuality::High).max_full_lobes()
        );
        assert_eq!(bytes_of(&budget).len(), 8 * core::mem::size_of::<u32>());
    }
}

#[cfg(test)]
mod gbuffer_gpu_contract_tests {
    use super::*;
    use crate::forward_lit::{
        SurfaceEncodeProvider, SurfaceFrame, SurfaceMaterial, SurfaceResourceSet,
    };
    use crate::mesh_pipeline::MeshPipelineProvider;
    use prism_render_architecture::ray_scene::{RayHitAttributeRecord, RayHitIdentity};
    use prism_render_driver::{
        self as rhi, CommandEncoder, ComputeCommand, Extent3d, RenderCommand, SamplerDescriptor,
        TextureDescriptor, TextureDimension, TextureUsages, TextureViewDescriptor,
    };
    use prism_render_driver_wgpu::{require_hardware_gpu, WgpuInstance};
    use prism_render_material::response_source::{
        linked_registered_response_wgsl, RegisteredResponseSource,
    };
    use prism_render_material::{
        GpuMaterialHeader, GpuMaterialTexture, GpuSurfaceParameters, LobeMask,
        SurfaceParameterBlock,
    };
    use prism_render_shading::{
        evaluate_principled_direct, evaluate_stylized_direct, surface_sample_from_parameters,
        DirectLightSample, ShadingFrame, StylizedParams,
    };

    const WIDTH: u32 = 9;
    const HEIGHT: u32 = 7;

    fn canonical_surface_for_program(
        albedo: [f32; 4],
        geometry_opacity: f32,
        program: u32,
    ) -> (GpuMaterialHeader, Vec<u32>) {
        let lobe_mask = if program == 1 {
            LobeMask::EMISSION.union(LobeMask::NPR_FACE)
        } else {
            LobeMask::EMISSION
        };
        let block = SurfaceParameterBlock::from_full(
            &GpuSurfaceParameters {
                base_color: albedo,
                geometry_opacity,
                npr_face_softness: 0.25,
                npr_stylized_ramp_softness: 1.0,
                npr_stylized_specular_scale: 1.0,
                npr_stylized_rim_scale: 1.0,
                ..GpuSurfaceParameters::default()
            },
            lobe_mask,
        );
        let packed = block.pack();
        // Poison a nonzero prefix: the consumer must honor word offsets, not
        // treat parameter_offset as a byte offset or a fixed-stride row index.
        let mut heap = vec![0x7fc0_0000; 7];
        let header = GpuMaterialHeader {
            generation: 0x8123_4567,
            revision: 0x9234_5678,
            is_active: 1,
            lobe_mask: block.lobe_mask.bits(),
            parameter_offset: heap.len() as u32,
            parameter_size: (packed.len() * 4) as u32,
            execution_plan_index: program,
            execution_program_index: program,
            execution_package_index: 0,
            execution_permutation_low: 0,
            execution_permutation_high: 0,
            ..GpuMaterialHeader::default()
        };
        heap.extend(packed);
        (header, heap)
    }

    fn canonical_surface(albedo: [f32; 4], geometry_opacity: f32) -> (GpuMaterialHeader, Vec<u32>) {
        canonical_surface_for_program(albedo, geometry_opacity, 0)
    }

    fn full_openpbr_surface() -> GpuSurfaceParameters {
        GpuSurfaceParameters {
            base_color: [0.37, 0.22, 0.61, 1.0],
            emission_color: [0.08, 0.12, 0.2, 1.0],
            emission_luminance: 0.35,
            base_metalness: 0.15,
            specular_roughness: 0.32,
            specular_weight: 0.82,
            ambient_occlusion: 0.91,
            base_weight: 0.86,
            base_diffuse_roughness: 0.41,
            specular_color: [0.91, 0.82, 0.73, 1.0],
            specular_ior: 1.6,
            geometry_opacity: 1.0,
            transmission_weight: 0.18,
            thickness: 0.7,
            coat_weight: 0.34,
            coat_roughness: 0.21,
            coat_ior: 1.45,
            coat_color: [0.96, 0.88, 0.78, 1.0],
            coat_roughness_anisotropy: 0.37,
            coat_darkening: 0.23,
            anisotropy: 0.42,
            anisotropy_rotation: 0.17,
            fuzz_weight: 0.27,
            fuzz_roughness: 0.63,
            fuzz_color: [0.78, 0.84, 0.93, 1.0],
            subsurface_weight: 0.22,
            subsurface_color: [0.92, 0.48, 0.31, 1.0],
            subsurface_radius: 0.74,
            subsurface_radius_scale: [0.9, 0.62, 0.33, 1.0],
            subsurface_scatter_anisotropy: -0.18,
            index_of_refraction: 1.48,
            transmission_dispersion_scale: 0.24,
            transmission_color: [0.84, 0.93, 1.0, 1.0],
            transmission_scatter: [0.12, 0.19, 0.24, 1.0],
            thin_film_weight: 0.31,
            thin_film_thickness: 0.42,
            thin_film_ior: 1.38,
            transmission_scatter_anisotropy: 0.16,
            transmission_dispersion_abbe_number: 28.0,
            ..GpuSurfaceParameters::default()
        }
    }

    fn full_openpbr_surface_header() -> (GpuMaterialHeader, Vec<u32>) {
        let surface = full_openpbr_surface();
        let lobe_mask = LobeMask::EMISSION
            .union(LobeMask::CLEARCOAT)
            .union(LobeMask::SHEEN)
            .union(LobeMask::SUBSURFACE)
            .union(LobeMask::TRANSMISSION)
            .union(LobeMask::ANISOTROPY)
            .union(LobeMask::THIN_FILM);
        let packed = SurfaceParameterBlock::from_full(&surface, lobe_mask).pack();
        let mut heap = vec![0x7fc0_0000; 7];
        let header = GpuMaterialHeader {
            generation: 0x8123_4567,
            revision: 0x9234_5678,
            is_active: 1,
            lobe_mask: lobe_mask.bits(),
            parameter_offset: heap.len() as u32,
            parameter_size: (packed.len() * 4) as u32,
            execution_plan_index: 0,
            execution_program_index: 0,
            execution_package_index: 0,
            execution_permutation_low: 0,
            execution_permutation_high: 0,
            ..GpuMaterialHeader::default()
        };
        heap.extend(packed);
        (header, heap)
    }

    fn canonical_npr_surface(
        albedo: [f32; 4],
        geometry_opacity: f32,
    ) -> (GpuMaterialHeader, Vec<u32>) {
        canonical_surface_for_program(albedo, geometry_opacity, 1)
    }

    fn response_oracle(
        direct: [f32; 3],
        indirect_diffuse: [f32; 3],
        reflection: [f32; 3],
        transmission: [f32; 3],
        emission: [f32; 3],
        alpha: f32,
    ) -> [f32; 16] {
        [
            direct[0],
            direct[1],
            direct[2],
            indirect_diffuse[0],
            indirect_diffuse[1],
            indirect_diffuse[2],
            reflection[0],
            reflection[1],
            reflection[2],
            transmission[0],
            transmission[1],
            transmission[2],
            emission[0],
            emission[1],
            emission[2],
            alpha,
        ]
    }

    fn response_radiance(response: [f32; 16]) -> [f32; 3] {
        [
            response[0] + response[3] + response[6] + response[9] + response[12],
            response[1] + response[4] + response[7] + response[10] + response[13],
            response[2] + response[5] + response[8] + response[11] + response[14],
        ]
    }

    fn blend_response_oracle(
        left: [f32; 16],
        right: [f32; 16],
        blended_channels: u32,
        mask: f32,
        alpha: f32,
    ) -> [f32; 16] {
        let mut result = left;
        for (bit, start) in [(1_u32, 0_usize), (2, 3), (4, 6), (8, 9), (16, 12)] {
            if blended_channels & bit != 0 {
                for index in start..start + 3 {
                    result[index] = left[index] + (right[index] - left[index]) * mask;
                }
            }
        }
        result[15] = alpha;
        result
    }

    fn assert_response_matches_oracle(actual: &[f32], expected: [f32; 16], label: &str) {
        assert!(actual.len() >= 16, "{label} response readback is truncated");
        for (index, expected) in expected.into_iter().enumerate() {
            assert!(
                (actual[index] - expected).abs() <= 0.003,
                "{label} response lane {index}: GPU {} != CPU {expected}",
                actual[index]
            );
        }
    }

    #[test]
    fn cpu_response_oracle_covers_lit_npr_registered_and_maskblend_lanes() {
        let lit = response_oracle(
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
            [10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0],
            1.0,
        );
        assert_eq!(response_radiance(lit), [35.0, 40.0, 45.0]);

        let npr = response_oracle([2.0, 4.0, 6.0], [0.0; 3], [0.0; 3], [0.0; 3], [0.5; 3], 1.0);
        let registered =
            response_oracle([8.0, 6.0, 4.0], [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3], 1.0);
        let blended = blend_response_oracle(lit, registered, 31, 0.25, 1.0);

        assert_eq!(&npr[0..3], &[2.0, 4.0, 6.0]);
        assert_eq!(&npr[3..12], &[0.0; 9]);
        assert_eq!(&npr[12..15], &[0.5; 3]);
        assert_eq!(blended[15], 1.0);
        assert_eq!(blended[0], 2.75);
        assert_eq!(blended[12], 9.75);
    }

    struct Fixture {
        runtime: RenderRuntime<WgpuInstance>,
        _lighting: LightingGpuState<WgpuInstance>,
        target: RenderTarget,
        pass: LightingGpuPass,
        headers: BufferId,
        parameters: BufferId,
        texture_rows: BufferId,
        execution_plans: BufferId,
        execution_programs: BufferId,
        vt_page_table: BufferId,
        vt_config: BufferId,
        vt_atlas: rhi::TextureId,
    }

    fn fixture() -> Option<Fixture> {
        fixture_with_response_link(None, None)
    }

    fn fixture_with_response_link(
        response_link: Option<&str>,
        optical: Option<&prism_render_material::MaterialExecutionTables>,
    ) -> Option<Fixture> {
        fixture_with_parameter_capacity(response_link, optical, 0)
    }

    fn fixture_with_parameter_capacity(
        response_link: Option<&str>,
        optical: Option<&prism_render_material::MaterialExecutionTables>,
        minimum_words: usize,
    ) -> Option<Fixture> {
        fixture_with_layer_texture_capacity(response_link, optical, minimum_words, 2, 1)
    }

    fn fixture_with_layer_texture_capacity(
        response_link: Option<&str>,
        optical: Option<&prism_render_material::MaterialExecutionTables>,
        minimum_words: usize,
        texture_count: u64,
        atlas_edge: u32,
    ) -> Option<Fixture> {
        let vt_page_table_bytes = if atlas_edge > 1 {
            MATERIAL_VT_PAGE_TABLE_BYTES * texture_count
        } else {
            MATERIAL_VT_PAGE_TABLE_BYTES
        };
        let extent = rhi::Extent3d::new_2d(WIDTH, HEIGHT);
        let mut runtime = match RenderRuntime::headless(WgpuInstance::new(), extent) {
            Ok(runtime) => runtime,
            Err(prism_render_runtime::RenderInitError::NoAdapter) => {
                assert!(
                    !require_hardware_gpu(),
                    "PRISM_REQUIRE_GPU=1 but no adapter was found"
                );
                eprintln!("SKIPPED GBuffer GPU contract: no adapter");
                return None;
            }
            Err(error) => panic!("GBuffer GPU device creation failed: {error}"),
        };
        if !matches!(
            runtime.adapter_info().device_type,
            rhi::DeviceType::IntegratedGpu | rhi::DeviceType::DiscreteGpu
        ) {
            assert!(
                !require_hardware_gpu(),
                "GBuffer acceptance requires a physical GPU"
            );
            eprintln!("SKIPPED GBuffer GPU contract: non-hardware adapter");
            return None;
        }
        let lighting = LightingGpuState::new(&mut runtime).unwrap();
        let plan = LightingPlan {
            tier: prism_render_architecture::lighting::contract::Tier::Balanced,
            recipes: vec![RecipeId::SpecializedDeterministic],
            candidate_source: GiCandidateSource::Disabled,
            partition: Default::default(),
            budget: Default::default(),
            rejected: Vec::new(),
        };
        let directional = LightingDirectionalInput {
            direction_to_light: [0.0, 1.0, 0.0],
            visibility: 1.0,
            illuminance: [4.0, 2.0, 1.0],
            _padding: 0.0,
        };
        lighting
            .prepare(
                &plan,
                &ExtractedLightingInputs {
                    directional_handles: vec![LightSceneHandle::new(0, 1)],
                    directionals: vec![directional],
                    surfaces: vec![
                        LightingSurfaceInput {
                            position: [0.0, 0.0, 0.0],
                            normal: [0.0, 1.0, 0.0],
                            albedo: [0.18, 0.32, 0.72],
                            ambient: [0.0, 0.0, 0.0],
                        },
                        LightingSurfaceInput {
                            position: [0.0, 0.0, 0.0],
                            normal: [0.0, 1.0, 0.0],
                            albedo: [0.18, 0.32, 0.72],
                            ambient: [0.0, 0.0, 0.0],
                        },
                        LightingSurfaceInput {
                            position: [0.0, 0.0, 0.0],
                            normal: [0.0, 1.0, 0.0],
                            albedo: [0.18, 0.32, 0.72],
                            ambient: [0.0, 0.0, 0.0],
                        },
                    ],
                    surface_material_indices: vec![1, 2, 3],
                    ..Default::default()
                },
                1,
                &runtime,
            )
            .unwrap();
        let target = RenderTarget::new(runtime.device(), extent);
        assert_eq!(
            [
                target.position_x_format(),
                target.position_y_format(),
                target.position_z_format(),
                target.normal_format(),
                target.albedo_format(),
                target.surface_id_format(),
                target.format(),
            ],
            [
                TextureFormat::R32Float,
                TextureFormat::R32Float,
                TextureFormat::R32Float,
                TextureFormat::Rgba16Float,
                TextureFormat::Rgba8UnormSrgb,
                TextureFormat::R32Uint,
                TextureFormat::Rgba16Float,
            ]
        );
        let (initial_header, initial_heap) = canonical_surface([0.18, 0.32, 0.72, 1.0], 1.0);
        let (_, npr_heap) = canonical_npr_surface([0.18, 0.32, 0.72, 1.0], 1.0);
        let headers = runtime.device().create_buffer(&BufferDescriptor::new(
            (4 * core::mem::size_of::<GpuMaterialHeader>()) as u64,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ));
        runtime
            .queue()
            .write_buffer(headers, 0, cast_slice(&[initial_header; 4]));
        let parameters = runtime.device().create_buffer(&BufferDescriptor::new(
            (core::mem::size_of::<u32>()
                * initial_heap
                    .len()
                    .max(npr_heap.len())
                    .max(minimum_words)
                    .max(7 + prism_render_material::SURFACE_MAX_WORDS)) as u64,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ));
        runtime
            .queue()
            .write_buffer(parameters, 0, cast_slice(&initial_heap));
        let execution_plans = runtime.device().create_buffer(&BufferDescriptor::new(
            MATERIAL_PLAN_ROW_BYTES * 3,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ));
        // Index zero names an optical program; these builtin plans have none.
        runtime.queue().write_buffer(
            execution_plans,
            0,
            cast_slice(&[
                0u32,
                u32::MAX,
                0,
                0,
                0,
                0,
                0,
                u32::MAX,
                1,
                u32::MAX,
                1,
                0,
                0,
                0,
                0,
                u32::MAX,
                2,
                0,
                0,
                1,
                5,
                0,
                1,
                u32::MAX,
            ]),
        );
        let execution_programs = runtime.device().create_buffer(&BufferDescriptor::new(
            MATERIAL_PROGRAM_ROW_BYTES * 3,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ));
        runtime.queue().write_buffer(
            execution_programs,
            0,
            cast_slice(&[0u32, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0]),
        );
        let texture_rows = runtime.device().create_buffer(&BufferDescriptor::new(
            MATERIAL_TEXTURE_ROW_BYTES * texture_count,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ));
        let vt_page_table = runtime.device().create_buffer(&BufferDescriptor::new(
            vt_page_table_bytes,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ));
        let vt_config = runtime.device().create_buffer(&BufferDescriptor::new(
            MATERIAL_VT_CONFIG_BYTES,
            BufferUsages::STORAGE | BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        ));
        let vt_atlas = runtime.device().create_texture(&TextureDescriptor {
            label: Some("lighting-test-vt-atlas".into()),
            size: prism_render_driver::Extent3d::new_2d(atlas_edge,atlas_edge),
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::COPY_SRC,
        });
        let vt_atlas_view = runtime.device().create_texture_view(
            vt_atlas,
            &TextureViewDescriptor {
                dimension: TextureViewDimension::D2Array,
                ..TextureViewDescriptor::default()
            },
        );
        let vt_sampler = runtime
            .device()
            .create_sampler(&SamplerDescriptor::default());
        // Keep the fixture's portable atlas to one texel. This is a valid
        // non-bindless VT publication and makes mask readback independent of
        // adapter-specific binding-array support.
        runtime
            .queue()
            .write_buffer(vt_page_table, 0, cast_slice(&[0u32, 0, 0, 0]));
        runtime
            .queue()
            .write_buffer(vt_config, 0, cast_slice(&[1u32, 1, 1, 1, 1, 1, 0, 0]));
        runtime.queue().write_texture(
            rhi::TextureWrite {
                texture: vt_atlas,
                mip_level: 0,
                origin: [0, 0, 0],
                size: Extent3d::new_2d(1, 1),
            },
            &[128, 128, 128, 255],
            rhi::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
        );
        let (
            optical_programs,
            optical_programs_size_bytes,
            optical_nodes,
            optical_nodes_size_bytes,
        ) = if let Some(tables) = optical {
            let programs = tables.gpu_optical_program_rows();
            let nodes = tables.gpu_optical_node_rows().expect("admitted optical descriptor rows");
            let program_bytes = bytemuck::cast_slice(&programs);
            let node_bytes = bytemuck::cast_slice(&nodes);
            let programs = runtime.device().create_buffer(&BufferDescriptor::new(
                program_bytes.len() as u64,
                BufferUsages::STORAGE | BufferUsages::COPY_DST,
            ));
            let nodes = runtime.device().create_buffer(&BufferDescriptor::new(
                node_bytes.len() as u64,
                BufferUsages::STORAGE | BufferUsages::COPY_DST,
            ));
            runtime.queue().write_buffer(programs, 0, program_bytes);
            runtime.queue().write_buffer(nodes, 0, node_bytes);
            (
                programs,
                program_bytes.len() as u64,
                nodes,
                node_bytes.len() as u64,
            )
        } else {
            (
                execution_plans,
                MATERIAL_OPTICAL_PROGRAM_ROW_BYTES,
                execution_programs,
                MATERIAL_OPTICAL_NODE_ROW_BYTES,
            )
        };
        let material_resources = LightingCompositeMaterialResourceIds {
            headers,
            parameters,
            execution_plans,
            execution_programs,
            optical_programs,
            optical_programs_size_bytes,
            optical_nodes,
            optical_nodes_size_bytes,
            texture_rows,
            texture_rows_size_bytes: MATERIAL_TEXTURE_ROW_BYTES * texture_count,
            vt_page_table,
            vt_page_table_size_bytes: vt_page_table_bytes,
            vt_config,
            vt_config_size_bytes: MATERIAL_VT_CONFIG_BYTES,
            vt_atlas_view,
            vt_sampler,
            device_generation: runtime.device_generation(),
            publication_generation: 1,
            material_version: 1,
            execution_version: 1,
            material_epoch: 1,
            vt_publication_generation: 1,
            texture_binding_version: 1,
            texture_image_version: 1,
        };
        lighting.set_composite_material_resources(Some(material_resources));
        let mut pass = lighting
            .target_pass(
                &plan,
                &target,
                &runtime,
                [0.0; 3],
                LightingCompositeMaterialBuffers {
                    headers: Some(headers),
                    headers_size_bytes: (4 * core::mem::size_of::<GpuMaterialHeader>()) as u64,
                    parameters: Some(parameters),
                    parameters_size_bytes: (core::mem::size_of::<u32>()
                        * initial_heap
                            .len()
                            .max(npr_heap.len())
                            .max(minimum_words)
                            .max(7 + prism_render_material::SURFACE_MAX_WORDS))
                        as u64,
                    texture_rows: Some(texture_rows),
                    texture_rows_size_bytes: MATERIAL_TEXTURE_ROW_BYTES * texture_count,
                    execution_plans: Some(execution_plans),
                    execution_plans_size_bytes: MATERIAL_PLAN_ROW_BYTES * 3,
                    execution_programs: Some(execution_programs),
                    execution_programs_size_bytes: MATERIAL_PROGRAM_ROW_BYTES * 3,
                    optical_programs: Some(optical_programs),
                    optical_programs_size_bytes,
                    optical_nodes: Some(optical_nodes),
                    optical_nodes_size_bytes,
                    material_version: 1,
                    execution_version: 1,
                    material_epoch: 1,
                    vt_publication_generation: 1,
                    texture_binding_version: 1,
                    texture_image_version: 1,
                },
                response_link,
            )
            .unwrap();
        pass.run_gi = false;
        Some(Fixture {
            runtime,
            _lighting: lighting,
            target,
            pass,
            headers,
            parameters,
            texture_rows,
            execution_plans,
            execution_programs,
            vt_page_table,
            vt_config,
            vt_atlas,
        })
    }

    #[test]
    fn physical_gpu_texture_and_region_masks_match_cpu_composition() {
        let Some(f) = fixture() else {
            return;
        };
        let queue = f.runtime.queue();
        let target = f.target;

        let (mut header, heap) = canonical_surface([1.0, 1.0, 1.0, 1.0], 1.0);
        header.texture_offset = 0;
        header.texture_count = 1;
        header.execution_plan_index = 0;
        header.execution_program_index = 0;
        queue.write_buffer(f.headers, 0, cast_slice(&[header; 4]));
        queue.write_buffer(f.parameters, 0, cast_slice(&heap));

        // Lit + NPR is the split composition path, so the mask changes a
        // visible direct-response lane instead of blending two identical Lit
        // arms. The same row is valid for both texture and region semantics.
        queue.write_buffer(
            f.execution_plans,
            0,
            cast_slice(&[
                0u32,
                1,
                2,
                1,
                1,
                0,
                1,
                u32::MAX,
                0,
                1,
                2,
                1,
                4,
                0,
                1,
                u32::MAX,
                0,
                u32::MAX,
                1,
                0,
                0,
                0,
                0,
                0,
            ]),
        );
        queue.write_buffer(
            f.execution_programs,
            0,
            cast_slice(&[0u32, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0]),
        );
        queue.write_buffer(
            f.texture_rows,
            0,
            bytemuck::bytes_of(&GpuMaterialTexture::with_portable_atlas(
                0, 1, 10, 0, 1, 1, 1,
            )),
        );

        let write = |texture, bytes: &[u8]| {
            queue.write_texture(
                rhi::TextureWrite {
                    texture,
                    mip_level: 0,
                    origin: [0, 0, 0],
                    size: Extent3d::new_2d(1, 1),
                },
                bytes,
                rhi::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes.len() as u32),
                    rows_per_image: Some(1),
                },
            );
        };
        for texture in [
            target.position_x_texture(),
            target.position_y_texture(),
            target.position_z_texture(),
        ] {
            write(texture, &0.0_f32.to_le_bytes());
        }
        write(
            target.normal_texture(),
            &half_rgba_bytes([0.0, 1.0, 0.0, 1.0]),
        );
        write(target.albedo_texture(), &[255, 255, 255, 255]);
        write(target.surface_id_texture(), &1_u32.to_le_bytes());
        write(
            target.surface_data_texture(),
            &half_rgba_bytes([0.0, 0.0, 0.0, 1.0]),
        );
        write(
            target.surface_material_a_texture(),
            &half_rgba_bytes([0.0, 0.0, 0.0, 0.0]),
        );
        write(
            target.surface_material_b_texture(),
            &half_rgba_bytes([
                GpuSurfaceParameters::default().specular_roughness,
                1.0,
                0.0,
                0.0,
            ]),
        );
        write(
            target.surface_material_c_texture(),
            &0x13008080_u32.to_le_bytes(),
        );

        let lit = canonical_principled_reference([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0; 3]);
        let npr = canonical_stylized_reference([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0; 3]);
        for (kind, name) in [(1, "texture"), (4, "region")] {
            queue.write_buffer(
                f.execution_plans,
                0,
                cast_slice(&[0u32, 1, 2, 1, kind, 0, 1, u32::MAX]),
            );
            for value in [0u8, 128, 255] {
                let texel = [value, value, value, 255];
                write(f.vt_atlas, &texel);
                let mut encoder = CommandEncoder::new();
                encoder.push_compute_pass(None, composite_commands(f.pass));
                queue.submit(&[encoder.finish()]);
                assert!(queue.wait_idle(), "{name} mask dispatch completes");
                assert_eq!(
                    queue
                        .read_texture_rgba8(f.vt_atlas, 1, 1)
                        .expect("mask atlas readback must complete")
                        .as_slice(),
                    texel.as_slice(),
                    "{name} mask atlas upload"
                );
                let hdr = queue
                    .read_texture_rgba16f(target.texture(), WIDTH, HEIGHT)
                    .expect("mask HDR readback must complete");
                let response = queue
                    .read_buffer(f.pass.response_output, f.pass.response_output_size_bytes)
                    .expect("mask response readback must complete");
                let response = response
                    .chunks_exact(core::mem::size_of::<f32>())
                    .take(16)
                    .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("response word")))
                    .collect::<Vec<_>>();
                let mask = f32::from(value) / 255.0;
                for channel in 0..3 {
                    let expected = lit[channel] + (npr[channel] - lit[channel]) * mask;
                    for (output, actual) in [("HDR", hdr[0][channel]), ("response", response[channel])] {
                        assert!(
                            (actual - expected).abs() <= 0.004,
                            "{name} mask {value}, {output} channel {channel}: GPU {actual} != CPU {expected}; Lit {lit:?}, NPR {npr:?}"
                        );
                    }
                }
                assert_eq!(response[15], 1.0);
            }
        }
    }

    #[test]
    fn physical_gpu_registered_response_links_and_reads_canonical_inputs() {
        let Some(f) = fixture() else {
            return;
        };
        let device = f.runtime.device();
        let queue = f.runtime.queue();
        let target = f.target;

        let (mut header, heap) = canonical_surface([0.18, 0.32, 0.72, 1.0], 1.0);
        header.execution_plan_index = 0;
        header.execution_program_index = 0;
        header.execution_package_index = 0;
        let headers = f.headers;
        queue.write_buffer(headers, 0, cast_slice(&[header; 4]));
        let parameters = f.parameters;
        queue.write_buffer(parameters, 0, cast_slice(&heap));
        let execution_plans = f.execution_plans;
        queue.write_buffer(
            execution_plans,
            0,
            // A single registered response is a split-response plan. The
            // composition family is reserved for a two-arm blend.
            cast_slice(&[0u32, u32::MAX, 1, 0, 0, 0, 0, u32::MAX]),
        );
        let execution_programs = f.execution_programs;
        queue.write_buffer(
            execution_programs,
            0,
            cast_slice(&[3u32, 0, 1, 0, 7, 3, 0, 1, 0, 8]),
        );

        // The body deliberately consumes all three ABI inputs. Its expected
        // output is simple enough to calculate independently on the CPU.
        let body = r#"
let light = registered_light(lighting, 0u);
let scale = 0.25 + light.visibility + light.illuminance.x * 0.125
    + f32(custom.header.execution_package_index);
return RegisteredResponse(
    surface.sample.base_color * scale,
    vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 1.0);
"#;
        let body_right = r#"
let light = registered_light(lighting, 0u);
let scale = 0.25 + light.visibility + light.illuminance.x * 0.125 + 1.25;
return RegisteredResponse(
    surface.sample.base_color * scale,
    vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 1.0);
"#;
        let response_link = linked_registered_response_wgsl(&[
            RegisteredResponseSource::new(7, vec![body.into()]),
            RegisteredResponseSource::new(8, vec![body_right.into()]),
        ]);
        let plan = LightingPlan {
            tier: prism_render_architecture::lighting::contract::Tier::Balanced,
            recipes: vec![RecipeId::SpecializedDeterministic],
            candidate_source: GiCandidateSource::Disabled,
            partition: Default::default(),
            budget: Default::default(),
            rejected: Vec::new(),
        };
        // Keep the fixture's exact published ranges/identities. The logical
        // neutral heap is shorter than the allocation, and cannot replace the
        // owner descriptor merely because this registered body uses fewer fields.
        let buffers = f.pass.composite_material_buffers.expect("published fixture material buffers");
        let mut pass = f
            ._lighting
            .target_pass(
                &plan,
                &target,
                &f.runtime,
                [0.0; 3],
                buffers,
                Some(&response_link),
            )
            .expect("registered material pass must be admitted");
        pass.run_gi = false;

        let write = |texture, bytes: &[u8]| {
            queue.write_texture(
                rhi::TextureWrite {
                    texture,
                    mip_level: 0,
                    origin: [0, 0, 0],
                    size: Extent3d::new_2d(1, 1),
                },
                bytes,
                rhi::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes.len() as u32),
                    rows_per_image: Some(1),
                },
            );
        };
        for texture in [
            target.position_x_texture(),
            target.position_y_texture(),
            target.position_z_texture(),
        ] {
            write(texture, &0.0_f32.to_le_bytes());
        }
        write(
            target.normal_texture(),
            &[0_u16, 0, 0x3c00, 0x3c00]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>(),
        );
        // White makes the authored response non-zero while keeping the
        // expected scale independent of sRGB8 quantization.
        write(target.albedo_texture(), &[255, 255, 255, 255]);
        write(target.surface_id_texture(), &1_u32.to_le_bytes());
        write(
            target.surface_data_texture(),
            &[0_u16, 0, 0, 0x3c00]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>(),
        );
        // The composite treats sampled material planes as a real producer
        // contract. Keep this direct-response probe explicit instead of
        // relying on newly allocated zeroed textures, especially for C's
        // validity marker.
        write(
            target.surface_material_a_texture(),
            &[0_u16, 0, 0, 0]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>(),
        );
        write(
            target.surface_material_b_texture(),
            &[0x34cd_u16, 0x3c00, 0, 0]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>(),
        );
        write(
            target.surface_material_c_texture(),
            &0x13008080_u32.to_le_bytes(),
        );

        let mut encoder = CommandEncoder::new();
        encoder.push_compute_pass(None, composite_commands(pass));
        queue.submit(&[encoder.finish()]);
        assert!(queue.wait_idle(), "registered response dispatch completes");
        let hdr = queue
            .read_texture_rgba16f(target.texture(), WIDTH, HEIGHT)
            .expect("registered response HDR readback must complete");
        let direct_response = queue
            .read_buffer(pass.response_output, pass.response_output_size_bytes)
            .expect("registered direct ResponseOutput readback must complete");
        let direct_response_words = direct_response
            .chunks_exact(core::mem::size_of::<f32>())
            .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("f32 response word")))
            .collect::<Vec<_>>();
        let identity = queue
            .read_buffer(target.surface_identity_buffer(), 16 * 4)
            .expect("registered surface identity readback must complete");
        let identity_words = identity
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect::<Vec<_>>();
        let registered_direct =
            response_oracle([1.75; 3], [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3], 1.0);
        // The registered body scales the canonical white GBuffer base color by
        // 0.25 + visibility + illuminance.x * 0.125 + package_slot.
        assert_response_matches_oracle(
            &direct_response_words,
            registered_direct,
            "registered direct",
        );
        let registered_radiance = response_radiance(registered_direct);
        assert!(
            hdr[0]
                .into_iter()
                .zip([
                    registered_radiance[0],
                    registered_radiance[1],
                    registered_radiance[2],
                    1.0
                ])
                .all(|(actual, expected)| (actual - expected).abs() <= 0.003),
            "registered direct HDR={:?}, identity={identity_words:?}",
            hdr[0]
        );
        assert!(hdr[1..].iter().all(|pixel| *pixel == [0.0; 4]));
        assert!(direct_response_words[16..].iter().all(|word| *word == 0.0));

        // Reuse the same native response link for a two-arm composition. Both
        // arms are registered programs, so this must use the composition
        // family rather than the builtin fused family.
        queue.write_buffer(
            execution_plans,
            0,
            cast_slice(&[0u32, 1, 2, 31, 5, 0, 0, u32::MAX]),
        );
        let mut blend_header = header;
        blend_header.dynamic_wetness = 0.5_f32.to_bits();
        queue.write_buffer(headers, 0, cast_slice(&[blend_header; 4]));

        let mut blend_encoder = CommandEncoder::new();
        blend_encoder.push_compute_pass(None, composite_commands(pass));
        queue.submit(&[blend_encoder.finish()]);
        assert!(queue.wait_idle(), "registered MaskBlend dispatch completes");
        let blend_hdr = queue
            .read_texture_rgba16f(target.texture(), WIDTH, HEIGHT)
            .expect("registered MaskBlend HDR readback must complete");
        let blend_response = queue
            .read_buffer(pass.response_output, pass.response_output_size_bytes)
            .expect("registered MaskBlend ResponseOutput readback must complete");
        let blend_response_words = blend_response
            .chunks_exact(core::mem::size_of::<f32>())
            .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("f32 response word")))
            .collect::<Vec<_>>();
        let registered_right =
            response_oracle([3.0; 3], [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3], 1.0);
        let expected_blend =
            blend_response_oracle(registered_direct, registered_right, 31, 0.5, 1.0);
        assert_response_matches_oracle(
            &blend_response_words,
            expected_blend,
            "registered MaskBlend",
        );
        let expected_blend_radiance = response_radiance(expected_blend);
        assert!(
            blend_hdr[0]
                .into_iter()
                .zip([
                    expected_blend_radiance[0],
                    expected_blend_radiance[1],
                    expected_blend_radiance[2],
                    1.0,
                ])
                .all(|(actual, expected)| (actual - expected).abs() <= 0.003),
            "registered MaskBlend HDR={:?}",
            blend_hdr[0]
        );
        assert!(blend_hdr[1..].iter().all(|pixel| *pixel == [0.0; 4]));
        assert!(blend_response_words[16..].iter().all(|word| *word == 0.0));
    }

    fn half_rgba_bytes(values: [f32; 4]) -> Vec<u8> {
        values
            .into_iter()
            .flat_map(|value| {
                prism_render_architecture::particle::half_float_f16::f32_to_f16_bits(value)
                    .to_le_bytes()
            })
            .collect()
    }

    fn half_rgba_values(values: [f32; 4]) -> [f32; 4] {
        values.map(|value| {
            prism_render_architecture::particle::half_float_f16::f16_bits_to_f32(
                prism_render_architecture::particle::half_float_f16::f32_to_f16_bits(value),
            )
        })
    }

    fn srgb8_to_linear(value: u8) -> f32 {
        let value = f32::from(value) / 255.0;
        if value <= 0.04045 {
            value / 12.92
        } else {
            ((value + 0.055) / 1.055).powf(2.4)
        }
    }

    fn decode_sampled_coat_normal(encoded: [u8; 2]) -> [f32; 3] {
        let p = [
            f32::from(encoded[0]) / 255.0 * 2.0 - 1.0,
            f32::from(encoded[1]) / 255.0 * 2.0 - 1.0,
        ];
        let mut normal = [p[0], p[1], 1.0 - p[0].abs() - p[1].abs()];
        if normal[2] < 0.0 {
            let reflected = [
                (1.0 - normal[1].abs()) * if normal[0] >= 0.0 { 1.0 } else { -1.0 },
                (1.0 - normal[0].abs()) * if normal[1] >= 0.0 { 1.0 } else { -1.0 },
            ];
            normal[0] = reflected[0];
            normal[1] = reflected[1];
        }
        normalize(normal, [0.0, 1.0, 0.0])
    }

    #[test]
    fn physical_gpu_composite_rejects_legacy_or_reserved_gradient_metadata() {
        let Some(f) = fixture() else { return; };
        let queue = f.runtime.queue();
        let target = f.target;
        let write = |texture, bytes: &[u8]| {
            queue.write_texture(
                rhi::TextureWrite {
                    texture,
                    mip_level: 0,
                    origin: [0; 3],
                    size: Extent3d::new_2d(1, 1),
                },
                bytes,
                rhi::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes.len() as u32),
                    rows_per_image: Some(1),
                },
            )
        };
        write(
            target.normal_texture(),
            &half_rgba_bytes([0.0, 1.0, 0.0, 1.0]),
        );
        write(target.albedo_texture(), &[255; 4]);
        write(target.surface_id_texture(), &1u32.to_le_bytes());
        write(
            target.surface_data_texture(),
            &half_rgba_bytes([0.0, 0.0, 0.0, 1.0]),
        );
        write(
            target.surface_material_a_texture(),
            &half_rgba_bytes([1.0, 0.0, 0.0, -1.0]),
        );
        write(
            target.surface_material_b_texture(),
            &half_rgba_bytes([0.3, 1.0, 0.0, 0.0]),
        );
        for flags in [19u32, 3, 19 | 32, 255, 19] {
            write(
                target.surface_material_c_texture(),
                &((flags << 24) | 0x008080).to_le_bytes(),
            );
            let mut encoder = CommandEncoder::new();
            encoder.push_compute_pass(None, composite_commands(f.pass));
            queue.submit(&[encoder.finish()]);
            assert!(queue.wait_idle());
            let hdr = queue.read_texture_rgba16f(target.texture(), WIDTH, HEIGHT).unwrap();
            let response = queue.read_buffer(f.pass.response_output, f.pass.response_output_size_bytes).unwrap();
            let words = bytemuck::cast_slice::<u8, f32>(&response);
            if flags == 19 {
                assert!(hdr[0][..3].iter().any(|&value| value > 0.0));
                assert_eq!(hdr[0][3], 1.0);
                assert_eq!(words[15], 1.0);
            } else {
                assert_eq!(hdr[0], [0.0; 4], "invalid gradient metadata {flags:#x}");
                assert_eq!(&words[..16], &[0.0; 16], "invalid metadata must clear response");
            }
        }
    }

    #[test]
    fn light_cull_composite_path_is_bit_identical_to_the_full_loop() {
        let Some(f) = fixture() else {
            return;
        };
        let queue = f.runtime.queue();
        let target = f.target;
        let plan = LightingPlan {
            tier: prism_render_architecture::lighting::contract::Tier::Balanced,
            recipes: vec![RecipeId::SpecializedDeterministic],
            candidate_source: GiCandidateSource::Disabled,
            partition: Default::default(),
            budget: Default::default(),
            rejected: Vec::new(),
        };
        // Author a valid principled pixel: coverage comes from the normal's
        // alpha, the program identity from surface_id, and the sampled planes
        // must carry the validity markers the composite demands.
        let write = |texture, bytes: &[u8]| {
            queue.write_texture(
                rhi::TextureWrite {
                    texture,
                    mip_level: 0,
                    origin: [0; 3],
                    size: Extent3d::new_2d(1, 1),
                },
                bytes,
                rhi::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes.len() as u32),
                    rows_per_image: Some(1),
                },
            );
        };
        write(
            target.normal_texture(),
            &half_rgba_bytes([0.0, 1.0, 0.0, 1.0]),
        );
        write(target.albedo_texture(), &[255; 4]);
        write(target.surface_id_texture(), &1_u32.to_le_bytes());
        write(
            target.surface_data_texture(),
            &half_rgba_bytes([0.0, 0.0, 0.0, 1.0]),
        );
        write(
            target.surface_material_a_texture(),
            &half_rgba_bytes([1.0, 0.0, 0.0, -1.0]),
        );
        write(
            target.surface_material_b_texture(),
            &half_rgba_bytes([0.3, 1.0, 0.0, 0.0]),
        );
        write(
            target.surface_material_c_texture(),
            &((19_u32 << 24) | 0x008080).to_le_bytes(),
        );

        // Six punctual lights, all inside the single tile this 9x7 target has.
        // Their range window is wide open at the shaded pixel, so the cull must
        // keep every one of them.
        let punctuals = (0..6_u32)
            .map(|index| LightingPunctualInput {
                position: [0.0, 1.0, 0.5 + 0.1 * f32::from(index as u16)],
                range: 4.0,
                intensity: [1.0, 0.75, 0.5],
                spot_scale: 0.0,
                direction: [0.0, -1.0, 0.0],
                spot_offset: -1.0,
                visibility: 1.0,
                _padding: [0.0; 7],
            })
            .collect::<Vec<_>>();
        queue.write_buffer(
            f.pass.lights,
            PUNCTUAL_LIGHTS_OFFSET,
            bytemuck::cast_slice(&punctuals),
        );
        // Patch only the fields this test owns: the punctual count the shader
        // loops over, and the cull word `light_cull_active` normally writes.
        // Uniform buffers are not readable on every backend, so the offsets are
        // spelled out here instead of read back.
        const COUNTS_Z_OFFSET: u64 = 8;
        let cull_offset = PARAM_BYTES - 16;
        let mut write_cull = |params: prism_render_driver::BufferId, active: u32| {
            queue.write_buffer(
                params,
                COUNTS_Z_OFFSET,
                &(punctuals.len() as u32).to_le_bytes(),
            );
            queue.write_buffer(
                params,
                cull_offset,
                bytemuck::cast_slice(&[active, LIGHT_CULL_TOKEN_CAP, 0, 0]),
            );
        };
        write_cull(f.pass.params, 0);

        let mut encoder = CommandEncoder::new();
        encoder.push_compute_pass(None, composite_commands(f.pass));
        queue.submit(&[encoder.finish()]);
        assert!(queue.wait_idle(), "full-loop composite dispatch completes");
        let full_loop = queue
            .read_texture_rgba16f(target.texture(), WIDTH, HEIGHT)
            .expect("full-loop HDR readback must complete");
        assert!(
            full_loop[0][..3].iter().any(|value| *value > 0.0),
            "the fixture must actually be lit for this comparison to mean anything: {:?}",
            full_loop[0]
        );
        assert!(
            f.pass.light_cull.is_none(),
            "a frame at the cap must not build a cull target"
        );

        // Second arm: the same six lights, but the frame publishes a punctual
        // count past the cap and advertises the cull to the shader, so the
        // composite reads the tile list the cull pass writes.
        f._lighting
            .force_light_counts_for_test(LIGHT_CULL_TOKEN_CAP + 1, 0);
        let mut pass = f
            ._lighting
            .target_pass(
                &plan,
                &target,
                &f.runtime,
                [0.0; 3],
                f.pass
                    .composite_material_buffers
                    .expect("published fixture material buffers"),
                None,
            )
            .expect("cull-enabled pass must be admitted");
        let cull = pass
            .light_cull
            .expect("cull-enabled pass owns a tile target");
        assert_eq!(cull.tile_count, 1, "a 9x7 target is exactly one 16x16 tile");
        assert_eq!(
            pass.params, f.pass.params,
            "both arms share one param buffer"
        );
        write_cull(pass.params, 1);

        let mut encoder = CommandEncoder::new();
        encoder.push_compute_pass(
            None,
            vec![
                ComputeCommand::SetPipeline(cull.pipeline),
                ComputeCommand::SetBindGroup {
                    index: 0,
                    bind_group: cull.bind_group,
                    dynamic_offsets: vec![],
                },
                ComputeCommand::Dispatch {
                    x: cull.workgroups_x(),
                    y: cull.workgroups_y(),
                    z: 1,
                },
            ],
        );
        queue.submit(&[encoder.finish()]);
        assert!(queue.wait_idle(), "light cull dispatch completes");

        let mut encoder = CommandEncoder::new();
        encoder.push_compute_pass(None, composite_commands(pass));
        queue.submit(&[encoder.finish()]);
        assert!(queue.wait_idle(), "culled composite dispatch completes");
        let culled = queue
            .read_texture_rgba16f(target.texture(), WIDTH, HEIGHT)
            .expect("culled HDR readback must complete");

        for (pixel, (full, culled)) in full_loop.iter().zip(culled.iter()).enumerate() {
            assert_eq!(
                full.map(f32::to_bits),
                culled.map(f32::to_bits),
                "pixel {pixel}: the cull path must reproduce the full loop bit for bit"
            );
        }
        // The response buffer is written by the composite too; a differing word
        // there would mean the two arms shaded different programs.
        let response = queue
            .read_buffer(pass.response_output, pass.response_output_size_bytes)
            .expect("culled response readback must complete");
        let response_words = bytemuck::cast_slice::<u8, f32>(&response);
        assert!(
            response_words[..16].iter().any(|word| *word != 0.0),
            "the culled arm must shade a real response"
        );
    }

    /// Twin of the punctual bit-identity test for the area table.
    ///
    /// Two bright rectangles sit close to the single shaded pixel, so the area
    /// budget keeps both: the cull writes two area tokens, the composite decodes
    /// them and must reproduce the untouched `0..area_count` loop bit for bit.
    /// A record that dropped or mis-tagged either token renders unlit and fails.
    #[test]
    fn light_cull_area_path_is_bit_identical_to_the_full_loop() {
        let Some(f) = fixture() else {
            return;
        };
        let queue = f.runtime.queue();
        let target = f.target;
        let plan = LightingPlan {
            tier: prism_render_architecture::lighting::contract::Tier::Balanced,
            recipes: vec![RecipeId::SpecializedDeterministic],
            candidate_source: GiCandidateSource::Disabled,
            partition: Default::default(),
            budget: Default::default(),
            rejected: Vec::new(),
        };

        // The one authored pixel: a valid principled surface at the origin facing
        // +z, so the composite shades a real response instead of an early exit.
        let write = |texture, bytes: &[u8]| {
            queue.write_texture(
                rhi::TextureWrite {
                    texture,
                    mip_level: 0,
                    origin: [0, 0, 0],
                    size: Extent3d::new_2d(1, 1),
                },
                bytes,
                rhi::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes.len() as u32),
                    rows_per_image: Some(1),
                },
            );
        };
        write(
            target.normal_texture(),
            &half_rgba_bytes([0.0, 1.0, 0.0, 1.0]),
        );
        write(target.position_x_texture(), &0.0_f32.to_le_bytes());
        write(target.position_y_texture(), &0.0_f32.to_le_bytes());
        write(target.position_z_texture(), &0.0_f32.to_le_bytes());
        write(target.albedo_texture(), &[255, 255, 255, 255]);
        write(target.surface_id_texture(), &1_u32.to_le_bytes());
        write(
            target.surface_data_texture(),
            &half_rgba_bytes([0.0, 0.0, 0.0, 1.0]),
        );
        write(
            target.surface_material_a_texture(),
            &half_rgba_bytes([1.0, 0.0, 0.0, -1.0]),
        );
        write(
            target.surface_material_b_texture(),
            &half_rgba_bytes([0.3, 1.0, 0.0, 0.0]),
        );
        write(
            target.surface_material_c_texture(),
            &((19_u32 << 24) | 0x008080).to_le_bytes(),
        );

        // Two rectangles facing the surface from 1 m and 2 m above it. Both are
        // bright enough that the area bound is far above `LIGHT_CULL_AREA_EPSILON`
        // at the shaded pixel, so the cull must list both.
        let areas = [
            (1.0_f32, 2.0_f32),
            (2.0_f32, 2.0_f32),
        ]
        .iter()
        .map(|(height, radiance)| crate::lighting::LightingAreaInput {
            origin: [0.0, *height, 0.0, 0.0],
            vector_a: [0.0, -1.0, 0.0, 0.0],
            vector_b: [1.0, 0.0, 0.0, 0.0],
            vector_c: [0.0, 0.0, 1.0, 0.0],
            radiance: [*radiance, *radiance, *radiance, 0.0],
            shape: [0.5, 0.5, 0.0, 0.0],
            shape_kind: [0, 1, 0, 0],
        })
        .collect::<Vec<_>>();
        queue.write_buffer(
            f.pass.lights,
            AREA_LIGHTS_OFFSET,
            bytemuck::cast_slice(&areas),
        );
        // Patch only what this test owns: no punctual lights in the loop, two area
        // lights in it, and the cull word `light_cull_active` normally writes.
        // Uniform buffers are not readable on every backend, so the offsets are
        // spelled out instead of read back.
        const COUNTS_Z_OFFSET: u64 = 8;
        const FLAGS_Y_OFFSET: u64 = 20;
        let cull_offset = PARAM_BYTES - 16;
        let mut write_cull = |params: prism_render_driver::BufferId, active: u32| {
            queue.write_buffer(params, COUNTS_Z_OFFSET, &0_u32.to_le_bytes());
            queue.write_buffer(
                params,
                FLAGS_Y_OFFSET,
                &(areas.len() as u32).to_le_bytes(),
            );
            queue.write_buffer(
                params,
                cull_offset,
                bytemuck::cast_slice(&[active, LIGHT_CULL_TOKEN_CAP, 0, 0]),
            );
        };
        write_cull(f.pass.params, 0);

        let mut encoder = CommandEncoder::new();
        encoder.push_compute_pass(None, composite_commands(f.pass));
        queue.submit(&[encoder.finish()]);
        assert!(queue.wait_idle(), "full-loop composite dispatch completes");
        let full_loop = queue
            .read_texture_rgba16f(target.texture(), WIDTH, HEIGHT)
            .expect("full-loop HDR readback must complete");
        assert!(
            full_loop[0][..3].iter().any(|value| *value > 0.0),
            "the fixture must actually be lit by the area lights: {:?}",
            full_loop[0]
        );

        // Second arm: the same two rectangles, but the frame publishes an area
        // count past the cap and advertises the cull, so the composite walks the
        // token list the cull pass writes.
        f._lighting
            .force_light_counts_for_test(0, LIGHT_CULL_TOKEN_CAP + 1);
        let mut pass = f
            ._lighting
            .target_pass(
                &plan,
                &target,
                &f.runtime,
                [0.0; 3],
                f.pass
                    .composite_material_buffers
                    .expect("published fixture material buffers"),
                None,
            )
            .expect("cull-enabled pass must be admitted");
        let cull = pass
            .light_cull
            .expect("cull-enabled pass owns a tile target");
        assert_eq!(cull.tile_count, 1, "a 9x7 target is exactly one 16x16 tile");
        write_cull(pass.params, 1);

        let mut encoder = CommandEncoder::new();
        encoder.push_compute_pass(
            None,
            vec![
                ComputeCommand::SetPipeline(cull.pipeline),
                ComputeCommand::SetBindGroup {
                    index: 0,
                    bind_group: cull.bind_group,
                    dynamic_offsets: vec![],
                },
                ComputeCommand::Dispatch {
                    x: cull.workgroups_x(),
                    y: cull.workgroups_y(),
                    z: 1,
                },
            ],
        );
        queue.submit(&[encoder.finish()]);
        assert!(queue.wait_idle(), "light cull dispatch completes");

        let mut encoder = CommandEncoder::new();
        encoder.push_compute_pass(None, composite_commands(pass));
        queue.submit(&[encoder.finish()]);
        assert!(queue.wait_idle(), "culled composite dispatch completes");
        let culled = queue
            .read_texture_rgba16f(target.texture(), WIDTH, HEIGHT)
            .expect("culled HDR readback must complete");

        for (pixel, (full, culled)) in full_loop.iter().zip(culled.iter()).enumerate() {
            assert_eq!(
                full.map(f32::to_bits),
                culled.map(f32::to_bits),
                "pixel {pixel}: the area token path must reproduce the full loop bit for bit"
            );
        }
    }

    #[test]
    fn physical_gpu_non_neutral_sampled_material_matches_cpu_golden() {
        let Some(f) = fixture() else {
            return;
        };
        let queue = f.runtime.queue();
        let target = f.target;

        // A carries a real Jacobian. B/C still carry non-neutral sampled
        // channels, while metallic now comes from the shade-time word heap.
        let sampled_a = half_rgba_values([0.25, 0.0, 0.0, -0.125]);
        let sampled_b = half_rgba_values([0.58, 0.82, 0.72, 0.18]);
        let sampled_c = [160_u8, 192, 96, 31];
        let authored = GpuSurfaceParameters {
            base_metalness: 0.65,
            ..GpuSurfaceParameters::default()
        };
        let (header, mut heap) = canonical_surface([1.0; 4], 1.0);
        let packed = SurfaceParameterBlock::from_full(&authored, LobeMask::EMISSION).pack();
        heap[header.parameter_offset as usize..].copy_from_slice(&packed);
        queue.write_buffer(f.parameters, 0, cast_slice(&heap));
        let albedo = [128_u8, 96, 64, 255];
        let write = |texture, bytes: &[u8]| {
            queue.write_texture(
                rhi::TextureWrite {
                    texture,
                    mip_level: 0,
                    origin: [0, 0, 0],
                    size: Extent3d::new_2d(1, 1),
                },
                bytes,
                rhi::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes.len() as u32),
                    rows_per_image: Some(1),
                },
            );
        };
        for (texture, value) in [
            (target.position_x_texture(), 0.0_f32),
            (target.position_y_texture(), 0.0_f32),
            (target.position_z_texture(), 0.0_f32),
        ] {
            write(texture, &value.to_le_bytes());
        }
        write(
            target.normal_texture(),
            &half_rgba_bytes([0.0, 1.0, 0.0, 1.0]),
        );
        write(target.albedo_texture(), &albedo);
        write(target.surface_id_texture(), &1_u32.to_le_bytes());
        write(
            target.surface_data_texture(),
            &half_rgba_bytes([0.0, 0.0, 0.0, 1.0]),
        );
        write(
            target.surface_material_a_texture(),
            &half_rgba_bytes(sampled_a),
        );
        write(
            target.surface_material_b_texture(),
            &half_rgba_bytes(sampled_b),
        );
        write(
            target.surface_material_c_texture(),
            &u32::from_le_bytes(sampled_c).to_le_bytes(),
        );

        let mut encoder = CommandEncoder::new();
        encoder.push_compute_pass(None, composite_commands(f.pass));
        queue.submit(&[encoder.finish()]);
        assert!(
            queue.wait_idle(),
            "sampled material composite dispatch completes"
        );

        let hdr = queue
            .read_texture_rgba16f(target.texture(), WIDTH, HEIGHT)
            .expect("sampled material HDR readback must complete");
        let response_bytes = queue
            .read_buffer(f.pass.response_output, f.pass.response_output_size_bytes)
            .expect("sampled material ResponseOutput readback must complete");
        let response_words = response_bytes
            .chunks_exact(core::mem::size_of::<f32>())
            .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("f32 response word")))
            .collect::<Vec<_>>();
        let center = 0usize;

        let sampled_albedo = albedo.map(srgb8_to_linear);
        let mut surface = surface_sample_from_parameters(&GpuSurfaceParameters::default());
        surface.base_color = sampled_albedo[..3].try_into().unwrap();
        surface.metallic = authored.base_metalness;
        surface.perceptual_roughness = sampled_b[0];
        surface.ambient_occlusion = sampled_b[1];
        surface.clearcoat = sampled_b[2];
        surface.normal_variance = sampled_b[3];
        surface.clearcoat_roughness = f32::from(sampled_c[2]) / 255.0;
        surface.coat_normal = decode_sampled_coat_normal([sampled_c[0], sampled_c[1]]);

        let normal = [0.0, 1.0, 0.0];
        let tangent = normalize(cross([1.0, 0.0, 0.0], normal), [1.0, 0.0, 0.0]);
        let bitangent = normalize(cross(normal, tangent), [0.0, 0.0, 1.0]);
        let frame = ShadingFrame {
            normal,
            view: normal,
            tangent,
            bitangent,
        };
        let light = DirectLightSample {
            direction: [0.0, 1.0, 0.0],
            illuminance: [4.0, 2.0, 1.0],
            visibility: 1.0,
        };
        let expected = evaluate_principled_direct(surface, frame, light);
        let neutral = evaluate_principled_direct(
            surface_sample_from_parameters(&GpuSurfaceParameters {
                base_color: [sampled_albedo[0], sampled_albedo[1], sampled_albedo[2], 1.0],
                ..GpuSurfaceParameters::default()
            }),
            frame,
            light,
        );
        assert!(
            expected
                .into_iter()
                .zip(neutral)
                .any(|(sampled, neutral)| (sampled - neutral).abs() > 0.01),
            "non-neutral shade-time material and sampled B/C must change the golden response"
        );
        for channel in 0..3 {
            assert!(
                (hdr[center][channel] - expected[channel]).abs() <= 0.003,
                "sampled material HDR channel {channel}: GPU {} != CPU {}",
                hdr[center][channel],
                expected[channel]
            );
            assert!(
                (response_words[channel] - expected[channel]).abs() <= 0.003,
                "sampled material ResponseOutput channel {channel}: GPU {} != CPU {}",
                response_words[channel],
                expected[channel]
            );
        }
        assert_eq!(hdr[center][3], 1.0, "sampled material HDR coverage");
        assert_eq!(
            response_words[15], 1.0,
            "sampled material response coverage"
        );
    }

    #[test]
    fn physical_gpu_full_openpbr_lobe_surface_matches_cpu_golden() {
        let Some(f) = fixture() else {
            return;
        };
        let queue = f.runtime.queue();
        let target = f.target;
        let (header, heap) = full_openpbr_surface_header();
        let parameters = full_openpbr_surface();

        // Slot one carries the full OpenPBR parameter block.  The compact
        // producer planes are populated with the same authoritative values so
        // this test exercises both packed decode and composite-time folding.
        queue.write_buffer(
            f.headers,
            core::mem::size_of::<GpuMaterialHeader>() as u64,
            bytemuck::bytes_of(&header),
        );
        queue.write_buffer(f.parameters, 0, cast_slice(&heap));

        let write = |texture, bytes: &[u8]| {
            queue.write_texture(
                rhi::TextureWrite {
                    texture,
                    mip_level: 0,
                    origin: [0, 0, 0],
                    size: Extent3d::new_2d(1, 1),
                },
                bytes,
                rhi::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes.len() as u32),
                    rows_per_image: Some(1),
                },
            );
        };
        for texture in [
            target.position_x_texture(),
            target.position_y_texture(),
            target.position_z_texture(),
        ] {
            write(texture, &0.0_f32.to_le_bytes());
        }
        write(
            target.normal_texture(),
            &half_rgba_bytes([0.0, 1.0, 0.0, 1.0]),
        );
        let srgb8 = |linear: f32| -> u8 {
            let encoded = if linear <= 0.0031308 {
                12.92 * linear
            } else {
                1.055 * linear.powf(1.0 / 2.4) - 0.055
            };
            (encoded.clamp(0.0, 1.0) * 255.0).round() as u8
        };
        write(
            target.albedo_texture(),
            &[
                srgb8(parameters.base_color[0]),
                srgb8(parameters.base_color[1]),
                srgb8(parameters.base_color[2]),
                255,
            ],
        );
        write(target.surface_id_texture(), &1_u32.to_le_bytes());
        write(
            target.surface_data_texture(),
            &half_rgba_bytes([0.0, 0.0, 0.0, 1.0]),
        );
        write(
            target.surface_material_a_texture(),
            &half_rgba_bytes([1.0, 0.0, 0.0, -1.0]),
        );
        write(
            target.surface_material_b_texture(),
            &half_rgba_bytes([
                parameters.specular_roughness,
                parameters.ambient_occlusion,
                parameters.coat_weight,
                0.0,
            ]),
        );
        let coat_roughness = (parameters.coat_roughness.clamp(0.0, 1.0) * 255.0).round() as u32;
        let material_c = 127_u32
            | (127_u32 << 8)
            | (coat_roughness << 16)
            | (19_u32 << 24);
        write(
            target.surface_material_c_texture(),
            &material_c.to_le_bytes(),
        );

        let mut encoder = CommandEncoder::new();
        encoder.push_compute_pass(None, composite_commands(f.pass));
        queue.submit(&[encoder.finish()]);
        assert!(
            queue.wait_idle(),
            "full OpenPBR composite dispatch completes"
        );

        let hdr = queue
            .read_texture_rgba16f(target.texture(), WIDTH, HEIGHT)
            .expect("full OpenPBR HDR readback must complete");
        let response_bytes = queue
            .read_buffer(f.pass.response_output, f.pass.response_output_size_bytes)
            .expect("full OpenPBR ResponseOutput readback must complete");
        let response_words = response_bytes
            .chunks_exact(core::mem::size_of::<f32>())
            .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("response word")))
            .collect::<Vec<_>>();
        let frame = ShadingFrame {
            normal: [0.0, 1.0, 0.0],
            view: [0.0, 1.0, 0.0],
            tangent: [1.0, 0.0, 0.0],
            bitangent: [0.0, 0.0, 1.0],
        };
        // Match the declared producer formats, not an imaginary unquantized
        // GBuffer. In particular, R32Uint C carries UNORM8 coat roughness.
        // Keep the independent CPU BRDF and the original error thresholds.
        let mut sampled_surface = surface_sample_from_parameters(&parameters);
        sampled_surface.base_color = core::array::from_fn(|c| srgb8_to_linear(srgb8(parameters.base_color[c])));
        sampled_surface.emissive = core::array::from_fn(|c| parameters.emission_color[c] * parameters.emission_luminance);
        sampled_surface.metallic = parameters.base_metalness;
        let b = half_rgba_values([
            parameters.specular_roughness,
            parameters.ambient_occlusion,
            parameters.coat_weight,
            0.0,
        ]);
        sampled_surface.perceptual_roughness = b[0];
        sampled_surface.ambient_occlusion = b[1];
        sampled_surface.clearcoat = b[2];
        sampled_surface.clearcoat_roughness = coat_roughness as f32 / 255.0;
        let channels = prism_render_shading::evaluate_principled_direct_channels(
            sampled_surface,
            frame,
            DirectLightSample {
                direction: [0.0, 1.0, 0.0],
                illuminance: [4.0, 2.0, 1.0],
                visibility: 1.0,
            },
        );
        let expected = channels.radiance;
        let expected_response = response_oracle(
            channels.direct,
            [0.0; 3],
            [0.0; 3],
            channels.transmission,
            sampled_surface.emissive,
            1.0,
        );
        for channel in 0..3 {
            assert!(
                (hdr[0][channel] - expected[channel]).abs() <= 0.004,
                "full OpenPBR HDR channel {channel}: GPU {} != CPU {}",
                hdr[0][channel],
                expected[channel]
            );
        }
        for lane in 0..16 {
            assert!((response_words[lane] - expected_response[lane]).abs() <= 0.004,
                "full OpenPBR response lane {lane}: GPU {} != CPU {}",
                response_words[lane], expected_response[lane]);
        }
        assert_eq!(hdr[0][3], 1.0, "full OpenPBR HDR coverage");
        assert_eq!(response_words[15], 1.0, "full OpenPBR response coverage");
        assert!(
            hdr[0][0].is_finite() && hdr[0][1].is_finite() && hdr[0][2].is_finite(),
            "full OpenPBR response must remain finite"
        );
    }

    fn normalize(value: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
        let length_squared = value
            .iter()
            .map(|component| component * component)
            .sum::<f32>();
        if length_squared > 1.0e-12 {
            let inverse_length = length_squared.sqrt().recip();
            return value.map(|component| component * inverse_length);
        }
        fallback
    }

    fn cross(left: [f32; 3], right: [f32; 3]) -> [f32; 3] {
        [
            left[1] * right[2] - left[2] * right[1],
            left[2] * right[0] - left[0] * right[2],
            left[0] * right[1] - left[1] * right[0],
        ]
    }

    fn canonical_principled_reference(
        position: [f32; 3],
        normal: [f32; 3],
        base_color: [f32; 3],
    ) -> [f32; 3] {
        let reference = if normal[1].abs() > 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let tangent = normalize(cross(reference, normal), [1.0, 0.0, 0.0]);
        let bitangent = normalize(cross(normal, tangent), [0.0, 0.0, 1.0]);
        let view = normalize([-position[0], -position[1], -position[2]], normal);
        let frame = ShadingFrame {
            normal,
            view,
            tangent,
            bitangent,
        };
        let parameters = GpuSurfaceParameters {
            base_color: [base_color[0], base_color[1], base_color[2], 1.0],
            ..GpuSurfaceParameters::default()
        };
        evaluate_principled_direct(
            surface_sample_from_parameters(&parameters),
            frame,
            DirectLightSample {
                direction: [0.0, 1.0, 0.0],
                illuminance: [4.0, 2.0, 1.0],
                visibility: 1.0,
            },
        )
    }

    fn canonical_stylized_reference(
        position: [f32; 3],
        normal: [f32; 3],
        base_color: [f32; 3],
    ) -> [f32; 3] {
        let reference = if normal[1].abs() > 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let tangent = normalize(cross(reference, normal), [1.0, 0.0, 0.0]);
        let bitangent = normalize(cross(normal, tangent), [0.0, 0.0, 1.0]);
        let frame = ShadingFrame {
            normal,
            view: normalize([-position[0], -position[1], -position[2]], normal),
            tangent,
            bitangent,
        };
        let parameters = GpuSurfaceParameters {
            base_color: [base_color[0], base_color[1], base_color[2], 1.0],
            ..GpuSurfaceParameters::default()
        };
        evaluate_stylized_direct(
            surface_sample_from_parameters(&parameters),
            frame,
            DirectLightSample {
                direction: [0.0, 1.0, 0.0],
                illuminance: [4.0, 2.0, 1.0],
                visibility: 1.0,
            },
            &StylizedParams::default(),
        )
    }

    fn composite_commands(pass: LightingGpuPass) -> Vec<ComputeCommand> {
        let [x, y, z] = [
            WIDTH.div_ceil(COMPOSITE_WORKGROUP_X),
            HEIGHT.div_ceil(COMPOSITE_WORKGROUP_Y),
            1,
        ];
        vec![
            ComputeCommand::SetPipeline(pass.surface_identity_pipeline),
            ComputeCommand::SetBindGroup {
                index: 0,
                bind_group: pass.surface_identity_bind_group.unwrap(),
                dynamic_offsets: vec![],
            },
            ComputeCommand::Dispatch { x, y, z },
            ComputeCommand::SetPipeline(pass.composite_pipeline),
            ComputeCommand::SetBindGroup {
                index: 0,
                bind_group: pass.composite_bind_group,
                dynamic_offsets: vec![],
            },
            ComputeCommand::SetBindGroup {
                index: 1,
                bind_group: pass.composite_target_bind_group.unwrap(),
                dynamic_offsets: vec![],
            },
            ComputeCommand::SetBindGroup {
                index: 2,
                bind_group: pass.composite_material_bind_group.unwrap(),
                dynamic_offsets: vec![],
            },
            // Group 3 is part of the composite layout, so a pass that omits it
            // fails validation before it can dispatch. The fallback bind group
            // is always resident, which is why the shadowless case still binds.
            ComputeCommand::SetBindGroup {
                index: LightingGpuPass::composite_shadow_group(),
                bind_group: pass.composite_shadow_bind_group,
                dynamic_offsets: vec![],
            },
            ComputeCommand::Dispatch { x, y, z },
        ]
    }

    // A GPU reader, not a string test or replacement for the production
    // composite. It uses the SAME target layout/group and preserves float bits
    // and u32 identity in a storage-buffer readback, including sRGB decoding.
    const READ_GBUFFER: &str = r#"
@group(0) @binding(0) var<storage, read_write> output: array<vec4<u32>>;
@group(1) @binding(0) var px: texture_2d<f32>;
@group(1) @binding(1) var py: texture_2d<f32>;
@group(1) @binding(2) var pz: texture_2d<f32>;
@group(1) @binding(3) var normal: texture_2d<f32>;
@group(1) @binding(4) var albedo: texture_2d<f32>;
@group(1) @binding(5) var surface_id: texture_2d<u32>;
@group(1) @binding(10) var sampled_material_a: texture_2d<f32>;
@group(1) @binding(11) var sampled_material_b: texture_2d<f32>;
@group(1) @binding(12) var sampled_material_c: texture_2d<u32>;
struct SurfaceIdentityProbe {
    material_index: u32,
    generation: u32,
    revision: u32,
    execution_plan_index: u32,
    program_kind: u32,
    lighting_surface_index: u32,
    left_program_index: u32,
    right_program_index: u32,
    left_program_kind: u32,
    right_program_kind: u32,
    blended_channels: u32,
    mask_kind: u32,
    mask_index: u32,
    blend_domain: u32,
    left_program_id: u32,
    right_program_id: u32,
};

@group(1) @binding(6) var<storage, read> surface_identity: array<SurfaceIdentityProbe>;
@group(1) @binding(7) var hdr: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let extent = textureDimensions(hdr);
    if (id.x >= extent.x || id.y >= extent.y) { return; }
    let p = vec2<i32>(id.xy);
    let n = textureLoad(normal, p, 0);
    let position = vec3<f32>(textureLoad(px, p, 0).x,
        textureLoad(py, p, 0).x, textureLoad(pz, p, 0).x);
    let base = (id.y * extent.x + id.x) * 6u;
    output[base] = vec4<u32>(bitcast<vec3<u32>>(position), bitcast<u32>(n.w));
    output[base + 1u] = vec4<u32>(bitcast<vec3<u32>>(n.xyz), textureLoad(surface_id, p, 0).x);
    output[base + 2u] = bitcast<vec4<u32>>(textureLoad(albedo, p, 0));
    output[base + 3u] = bitcast<vec4<u32>>(textureLoad(sampled_material_a, p, 0));
    output[base + 4u] = bitcast<vec4<u32>>(textureLoad(sampled_material_b, p, 0));
    output[base + 5u] = vec4<u32>(textureLoad(sampled_material_c, p, 0).x, 0u, 0u, 0u);
}
"#;

    #[test]
    fn physical_gpu_surface_encode_gbuffer_readback_and_composite_close_the_contract() {
        let Some(f) = fixture() else {
            return;
        };
        let device = f.runtime.device();
        let queue = f.runtime.queue();
        let target = f.target;

        let provider = SurfaceEncodeProvider::new(device);
        let vertex_layout = rhi::VertexBufferLayout {
            array_stride: 40,
            step_mode: rhi::VertexStepMode::Vertex,
            attributes: vec![
                rhi::VertexAttribute {
                    format: rhi::VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                },
                rhi::VertexAttribute {
                    format: rhi::VertexFormat::Float32x3,
                    offset: 12,
                    shader_location: 1,
                },
                rhi::VertexAttribute {
                    format: rhi::VertexFormat::Float32x2,
                    offset: 24,
                    shader_location: 2,
                },
                rhi::VertexAttribute {
                    format: rhi::VertexFormat::Float32x2,
                    offset: 32,
                    shader_location: 4,
                },
            ],
        };
        let key = crate::mesh_pipeline::MeshPipelineKey {
            execution_family:
                prism_render_architecture::shader_package::ExecutionFamily::FusedBuiltin,
            response_module_id: prism_render_architecture::shader_package::ModuleId::SPINE,
            permutation_index: prism_render_architecture::shader_package::PermutationIndex::ZERO,
            fallback_permutation: None,
            color_format: Some(target.normal_format()),
            depth_format: None,
            sample_count: 1,
            topology: rhi::PrimitiveTopology::TriangleList,
        };
        let mut geometry_descriptor = provider
            .try_descriptor(&key, &[vertex_layout.clone()])
            .unwrap();
        geometry_descriptor.vertex.buffers = vec![vertex_layout.clone()];
        let geometry_pipeline = device.create_render_pipeline(&geometry_descriptor);
        let mut material_descriptor = provider
            .secondary_descriptor(&key)
            .expect("surface encode must publish the material attachment pipeline");
        material_descriptor.vertex.buffers = vec![vertex_layout];
        let material_pipeline = device.create_render_pipeline(&material_descriptor);
        // All components exceed finite binary16 range; z also has fractional
        // bits. An f16 intermediate or component swizzle cannot pass readback.
        let origin = [131_072.0_f32, -262_144.0, 1_048_576.25];
        let vertices: Vec<[f32; 10]> = [
            ([-0.5, -0.5], [0.0, 0.0]),
            ([0.5, -0.5], [1.0, 0.0]),
            ([0.5, 0.5], [1.0, 1.0]),
            ([-0.5, -0.5], [0.0, 0.0]),
            ([0.5, 0.5], [1.0, 1.0]),
            ([-0.5, 0.5], [0.0, 1.0]),
        ]
        .into_iter()
        .map(|([x, y], [u, v])| {
            [
                origin[0] + x,
                origin[1] + y,
                origin[2],
                0.6,
                0.8,
                0.0,
                u,
                v,
                u,
                v,
            ]
        })
        .collect();
        let vertex = device.create_buffer(&BufferDescriptor::new(
            core::mem::size_of_val(vertices.as_slice()) as u64,
            BufferUsages::VERTEX | BufferUsages::COPY_DST,
        ));
        queue.write_buffer(vertex, 0, cast_slice(&vertices));
        let frame = device.create_buffer(&BufferDescriptor::new(
            SurfaceFrame::SIZE_BYTES,
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        ));
        queue.write_buffer(
            frame,
            0,
            bytes_of(&SurfaceFrame {
                clip_from_world: [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [-origin[0], -origin[1], 0.5, 1.0],
                ],
                previous_clip_from_world: [[0.0; 4]; 4],
                exposure_stops: 0.0,
                camera_history_valid: 0,
                _padding: [0.0; 2],
            }),
        );
        let material = device.create_buffer(&BufferDescriptor::new(
            SurfaceMaterial::SIZE_BYTES,
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        ));
        let transparent_albedo = [0.003_130_8, 0.18, 0.72, 0.0];
        let headers = f.headers;
        let parameters = f.parameters;
        let textures = device.create_buffer(&BufferDescriptor::new(
            core::mem::size_of::<GpuMaterialTexture>() as u64,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ));
        // The surface pipeline has an unconditional portable-VT group-1 ABI.
        // Keep this fixture explicit: a disabled, one-page slice is the
        // smallest valid fallback and avoids relying on implicit bind-group
        // defaults that real materials are not allowed to use.
        let vt_page_table = device.create_buffer(&BufferDescriptor::new(
            16,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ));
        let vt_config = device.create_buffer(&BufferDescriptor::new(
            32,
            BufferUsages::STORAGE | BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        ));
        queue.write_buffer(vt_page_table, 0, &[0; 16]);
        queue.write_buffer(vt_config, 0, &[0; 32]);
        let vt_atlas = device.create_texture(&TextureDescriptor {
            label: Some("gbuffer-contract-vt-atlas".into()),
            size: Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        });
        let vt_atlas_view = device.create_texture_view(
            vt_atlas,
            &TextureViewDescriptor {
                dimension: TextureViewDimension::D2Array,
                ..TextureViewDescriptor::default()
            },
        );
        let vt_sampler = device.create_sampler(&SamplerDescriptor::default());
        let vt_group = device.create_bind_group(&provider.vt_bind_group_descriptor(
            vt_page_table,
            vt_config,
            vt_atlas_view,
            vt_sampler,
        ));
        let group = device.create_bind_group(
            &provider
                .bind_group_descriptor(SurfaceResourceSet {
                    frame: Some(frame),
                    material: Some(material),
                    headers: Some(headers),
                    parameters: Some(parameters),
                    textures: Some(textures),
                })
                .unwrap(),
        );
        let probe_bytes = u64::from(WIDTH * HEIGHT) * 96;
        let probe = device.create_buffer(&BufferDescriptor::new(
            probe_bytes,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        ));
        let probe_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: None,
            entries: vec![storage_layout(0, probe_bytes, false)],
        });
        let probe_group = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: Some(probe_layout),
            entries: vec![buffer_binding(0, probe, probe_bytes)],
        });
        let probe_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: vec![probe_layout, f.pass.composite_target_layout()],
            push_constant_ranges: vec![],
        });
        let probe_shader = device.create_shader_module(&ShaderModuleDescriptor::wgsl(READ_GBUFFER));
        let probe_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: None,
            layout: Some(probe_pipeline_layout),
            module: probe_shader,
            entry_point: "main".into(),
        });
        let mut encoder = CommandEncoder::new();
        encoder.push_render_pass(
            rhi::RenderPassDescriptor {
                label: Some("gbuffer-contract-geometry-raster".into()),
                color_attachments: [
                    target.position_x_view(),
                    target.position_y_view(),
                    target.position_z_view(),
                    target.normal_view(),
                    target.albedo_view(),
                ]
                .into_iter()
                .map(|view| {
                    Some(rhi::ColorAttachment {
                        view,
                        resolve_target: None,
                        load: rhi::LoadOp::Clear(rhi::Color::TRANSPARENT),
                        store: rhi::StoreOp::Store,
                    })
                })
                .collect(),
                depth_stencil_attachment: None,
            },
            vec![
                RenderCommand::SetPipeline(geometry_pipeline),
                RenderCommand::SetBindGroup {
                    index: 0,
                    bind_group: group,
                    dynamic_offsets: vec![0, 0],
                },
                RenderCommand::SetBindGroup {
                    index: 1,
                    bind_group: vt_group,
                    dynamic_offsets: vec![],
                },
                RenderCommand::SetVertexBuffer {
                    slot: 0,
                    buffer: vertex,
                    offset: 0,
                    size: None,
                },
                RenderCommand::Draw {
                    vertices: 0..6,
                    instances: 0..1,
                },
            ],
        );
        encoder.push_render_pass(
            rhi::RenderPassDescriptor {
                label: Some("gbuffer-contract-material-raster".into()),
                color_attachments: [
                    target.surface_id_view(),
                    target.surface_data_view(),
                    target.surface_material_a_view(),
                    target.surface_material_b_view(),
                    target.surface_material_c_view(),
                ]
                .into_iter()
                .map(|view| {
                    Some(rhi::ColorAttachment {
                        view,
                        resolve_target: None,
                        load: rhi::LoadOp::Clear(rhi::Color::TRANSPARENT),
                        store: rhi::StoreOp::Store,
                    })
                })
                .collect(),
                depth_stencil_attachment: None,
            },
            vec![
                RenderCommand::SetPipeline(material_pipeline),
                RenderCommand::SetBindGroup {
                    index: 0,
                    bind_group: group,
                    dynamic_offsets: vec![0, 0],
                },
                RenderCommand::SetBindGroup {
                    index: 1,
                    bind_group: vt_group,
                    dynamic_offsets: vec![],
                },
                RenderCommand::SetVertexBuffer {
                    slot: 0,
                    buffer: vertex,
                    offset: 0,
                    size: None,
                },
                RenderCommand::Draw {
                    vertices: 0..6,
                    instances: 0..1,
                },
            ],
        );
        encoder.push_compute_pass(
            None,
            vec![
                ComputeCommand::SetPipeline(probe_pipeline),
                ComputeCommand::SetBindGroup {
                    index: 0,
                    bind_group: probe_group,
                    dynamic_offsets: vec![],
                },
                ComputeCommand::SetBindGroup {
                    index: 1,
                    bind_group: f.pass.composite_target_bind_group.unwrap(),
                    dynamic_offsets: vec![],
                },
                ComputeCommand::Dispatch {
                    x: WIDTH.div_ceil(8),
                    y: HEIGHT.div_ceil(8),
                    z: 1,
                },
            ],
        );
        encoder.push_compute_pass(None, composite_commands(f.pass));
        let commands = encoder.finish();
        // These clears specify the producer precondition; the separate real
        // target_graph regression below checks the host clear (no substitution).
        // Raster identities must address actual header rows. Arbitrary high
        // u32 identities are still covered by the composite injection below.
        for (surface_id, albedo, geometry_opacity) in [
            (1, transparent_albedo, 1.0),
            (2, transparent_albedo, 1.0),
            (3, transparent_albedo, 1.0),
            (1, [-0.25, 1.25, 0.5, 0.37], 0.5),
        ] {
            let (header, heap) = canonical_surface(albedo, geometry_opacity);
            let mut rows = [GpuMaterialHeader::default(); 4];
            rows[surface_id as usize] = header;
            queue.write_buffer(headers, 0, cast_slice(&rows));
            queue.write_buffer(parameters, 0, cast_slice(&heap));
            queue.write_buffer(
                material,
                0,
                bytes_of(&SurfaceMaterial {
                    index: surface_id,
                    generation: header.generation,
                    revision: header.revision,
                    execution_plan_index: header.execution_plan_index,
                }),
            );
            queue.submit(core::slice::from_ref(&commands));
            assert!(queue.wait_idle());
            let bytes = queue
                .read_buffer(probe, probe_bytes)
                .expect("lighting probe GPU readback must complete");
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            let hdr = queue
                .read_texture_rgba16f(target.texture(), WIDTH, HEIGHT)
                .expect("lighting HDR GPU readback must complete");
            let response_bytes = queue
                .read_buffer(f.pass.response_output, f.pass.response_output_size_bytes)
                .expect("lighting ResponseOutput GPU readback must complete");
            let response_words = response_bytes
                .chunks_exact(core::mem::size_of::<f32>())
                .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("f32-sized response word")))
                .collect::<Vec<_>>();
            assert_eq!(
                response_words.len(),
                (WIDTH * HEIGHT * 16) as usize,
                "ResponseOutput storage has one canonical 16-word record per target pixel"
            );
            let encoded = queue
                .read_texture_rgba8(target.albedo_texture(), WIDTH, HEIGHT)
                .expect("lighting albedo GPU readback must complete");
            for y in 0..HEIGHT {
                for x in 0..WIDTH {
                    let index = (y * WIDTH + x) as usize;
                    let sample = &words[index * 24..(index + 1) * 24];
                    let response = &response_words[index * 16..(index + 1) * 16];
                    let covered = (2..=6).contains(&x) && (2..=4).contains(&y);
                    assert_eq!(
                        f32::from_bits(sample[3]),
                        if covered { 1.0 } else { 0.0 },
                        "coverage at {x},{y}"
                    );
                    if !covered {
                        assert_eq!(
                            hdr[index], [0.0; 4],
                            "background must not read surface zero"
                        );
                        assert!(
                            response.iter().all(|word| *word == 0.0),
                            "background ResponseOutput must be the canonical zero record at {x},{y}"
                        );
                        continue;
                    }
                    let clip_x = (x as f32 + 0.5) * 2.0 / WIDTH as f32 - 1.0;
                    let clip_y = 1.0 - (y as f32 + 0.5) * 2.0 / HEIGHT as f32;
                    for (channel, expected) in [origin[0] + clip_x, origin[1] + clip_y, origin[2]]
                        .into_iter()
                        .enumerate()
                    {
                        // Allow f32 raster interpolation rounding, never f16
                        // position quantization or a depth reconstruction.
                        assert!(
                            (f32::from_bits(sample[channel]) - expected).abs() <= 0.125,
                            "position channel {channel} at {x},{y}"
                        );
                    }
                    let expected_normal = [0.6, 0.8, 0.0];
                    for (channel, expected) in expected_normal.into_iter().enumerate() {
                        assert!((f32::from_bits(sample[4 + channel]) - expected).abs() <= 0.0005);
                    }
                    assert_eq!(sample[7], surface_id, "canonical header row identity");
                    let expected_gradients =
                        half_rgba_values([2.0 / WIDTH as f32, 0.0, 0.0, -2.0 / HEIGHT as f32]);
                    for (channel, expected) in expected_gradients.into_iter().enumerate() {
                        assert_eq!(f32::from_bits(sample[12 + channel]), expected,
                            "actual UV derivative {channel} at {x},{y}");
                    }
                    // RGBA16Float stores the authored roughness with half-float
                    // quantization; validate the format error, not f32 identity.
                    assert!(
                        (f32::from_bits(sample[16]) - 0.3).abs() <= 0.001,
                        "sampled roughness"
                    );
                    assert_eq!(f32::from_bits(sample[17]), 1.0, "sampled occlusion");
                    assert_eq!(f32::from_bits(sample[18]), 0.0, "sampled coat");
                    assert_eq!(f32::from_bits(sample[19]), 0.0, "sampled normal variance");
                    // The default clearcoat normal is the geometry normal
                    // [0.6, 0.8, 0.0], quantized into four UNORM8 lanes in
                    // the R32Uint C plane and decoded by textureLoad.
                    let packed_c = sample[20];
                    assert_eq!(packed_c & 0xff, 182, "sampled coat normal x");
                    assert_eq!((packed_c >> 8) & 0xff, 200, "sampled coat normal y");
                    assert_eq!((packed_c >> 16) & 0xff, 0, "sampled clearcoat roughness");
                    // The default surface is valid and its texture contract is
                    // valid; no authored base/coat normal maps are present.
                    assert_eq!((packed_c >> 24) & 0xff, 19, "sampled material C validity");
                    assert_eq!(sample[21], 0);
                    assert_eq!(sample[22], 0);
                    assert_eq!(sample[23], 0);
                    let mut linear_albedo = [0.0; 3];
                    for channel in 0..3 {
                        let linear = albedo[channel].clamp(0.0, 1.0);
                        let srgb = if linear <= 0.003_130_8 {
                            12.92 * linear
                        } else {
                            1.055 * linear.powf(1.0 / 2.4) - 0.055
                        };
                        let stored = encoded[index * 4 + channel];
                        assert!((f32::from(stored) - (srgb * 255.0).round()).abs() <= 1.0);
                        let v = f32::from(stored) / 255.0;
                        let decoded = if v <= 0.04045 {
                            v / 12.92
                        } else {
                            ((v + 0.055) / 1.055).powf(2.4)
                        };
                        assert!(
                            (f32::from_bits(sample[8 + channel]) - decoded).abs() <= 0.001,
                            "textureLoad must decode sRGB"
                        );
                        linear_albedo[channel] = decoded;
                    }
                    let stored_alpha = encoded[index * 4 + 3];
                    assert!(
                        (f32::from(stored_alpha) - (albedo[3] * geometry_opacity * 255.0).round())
                            .abs()
                            <= 1.0,
                        "opacity is linear UNORM8, not sRGB or coverage"
                    );
                    assert!(
                        (f32::from_bits(sample[11]) - f32::from(stored_alpha) / 255.0).abs()
                            <= f32::EPSILON,
                        "textureLoad alpha must stay linear, including opacity zero"
                    );
                    let cpu_reference = canonical_principled_reference(
                        [
                            f32::from_bits(sample[0]),
                            f32::from_bits(sample[1]),
                            f32::from_bits(sample[2]),
                        ],
                        [
                            f32::from_bits(sample[4]),
                            f32::from_bits(sample[5]),
                            f32::from_bits(sample[6]),
                        ],
                        linear_albedo,
                    );
                    for channel in 0..3 {
                        assert!(
                            (hdr[index][channel] - cpu_reference[channel]).abs() <= 0.002,
                            "per-pixel direct channel {channel}, surface id {surface_id}: GPU {} != CPU {}",
                            hdr[index][channel],
                            cpu_reference[channel]
                        );
                        assert!(
                            (response[channel] - cpu_reference[channel]).abs() <= 0.002,
                            "ResponseOutput direct channel {channel}, surface id {surface_id}: GPU {} != CPU {}",
                            response[channel],
                            cpu_reference[channel]
                        );
                    }
                    for channel in 3..15 {
                        assert_eq!(
                            response[channel],
                            0.0,
                            "canonical direct-only fixture must not populate response lane {channel}"
                        );
                    }
                    assert_eq!(response[15], 1.0, "opaque response alpha");
                    assert_eq!(hdr[index][3], 1.0);
                }
            }
        }

        let (valid_header, heap) = canonical_surface(transparent_albedo, 1.0);
        let identity = SurfaceMaterial {
            index: 1,
            generation: valid_header.generation,
            revision: valid_header.revision,
            execution_plan_index: valid_header.execution_plan_index,
        };
        let unknown_lobes = !LobeMask::all().bits();
        assert_ne!(unknown_lobes, 0, "fixture needs an unknown lobe bit");
        let unknown_lobe_bit = 1_u32 << unknown_lobes.trailing_zeros();
        let core_size = (SurfaceParameterBlock::from_full(
            &GpuSurfaceParameters::default(),
            LobeMask::default(),
        )
        .pack()
        .len()
            * 4) as u32;
        let upload_material = |header: GpuMaterialHeader, draw: SurfaceMaterial| {
            let mut rows = [GpuMaterialHeader::default(); 4];
            rows[1] = header;
            queue.write_buffer(headers, 0, cast_slice(&rows));
            queue.write_buffer(parameters, 0, cast_slice(&heap));
            queue.write_buffer(material, 0, bytes_of(&draw));
            queue.submit(core::slice::from_ref(&commands));
            assert!(queue.wait_idle());
        };
        upload_material(valid_header, identity);
        let valid_probe = queue
            .read_buffer(probe, probe_bytes)
            .expect("valid lighting probe readback must complete");
        let valid_hdr = queue
            .read_texture_rgba16f(target.texture(), WIDTH, HEIGHT)
            .expect("valid lighting HDR readback must complete");
        let center = ((HEIGHT / 2) * WIDTH + WIDTH / 2) as usize;
        let center_word = |word: usize| {
            u32::from_le_bytes(
                valid_probe[center * 96 + word * 4..center * 96 + (word + 1) * 4]
                    .try_into()
                    .unwrap(),
            )
        };
        assert_eq!(center_word(3), 1.0_f32.to_bits(), "live row coverage");
        assert_eq!(center_word(7), identity.index, "live row identity");
        // Match the composite's decoded GBuffer inputs, including binary16
        // normal quantization and the textureLoad sRGB-to-linear conversion.
        let cpu_reference = canonical_principled_reference(
            core::array::from_fn(|channel| f32::from_bits(center_word(channel))),
            core::array::from_fn(|channel| f32::from_bits(center_word(4 + channel))),
            core::array::from_fn(|channel| f32::from_bits(center_word(8 + channel))),
        );
        for (channel, expected) in cpu_reference.into_iter().enumerate() {
            assert!(
                (valid_hdr[center][channel] - expected).abs() <= 0.002,
                "live row direct channel {channel}: GPU {} != CPU {expected}",
                valid_hdr[center][channel]
            );
        }
        assert_eq!(valid_hdr[center][3], 1.0, "live row HDR alpha");

        // Switch the same live raster pixel to the builtin NPR execution row.
        // This exercises the real identity reconstruction and Native composite
        // path; it is not a source-string or synthetic response check.
        let (npr_header, npr_heap) = canonical_npr_surface(transparent_albedo, 1.0);
        let physical_heap_words = u32::try_from(
            f.pass
                .composite_material_buffers
                .expect("canonical material fixture has a parameter binding")
                .parameters_size_bytes
                / core::mem::size_of::<u32>() as u64,
        )
        .expect("fixture parameter binding fits GPU word offsets");
        let npr_identity = SurfaceMaterial {
            index: 1,
            generation: npr_header.generation,
            revision: npr_header.revision,
            execution_plan_index: npr_header.execution_plan_index,
        };
        let mut npr_rows = [GpuMaterialHeader::default(); 4];
        npr_rows[1] = npr_header;
        queue.write_buffer(headers, 0, cast_slice(&npr_rows));
        queue.write_buffer(parameters, 0, cast_slice(&npr_heap));
        queue.write_buffer(material, 0, bytes_of(&npr_identity));
        queue.submit(core::slice::from_ref(&commands));
        assert!(queue.wait_idle());
        let npr_hdr = queue
            .read_texture_rgba16f(target.texture(), WIDTH, HEIGHT)
            .expect("NPR lighting HDR readback must complete");
        let npr_response = queue
            .read_buffer(f.pass.response_output, f.pass.response_output_size_bytes)
            .expect("NPR ResponseOutput readback must complete");
        let npr_response_words = npr_response
            .chunks_exact(core::mem::size_of::<f32>())
            .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("f32 response word")))
            .collect::<Vec<_>>();
        let npr_reference = canonical_stylized_reference(
            core::array::from_fn(|channel| f32::from_bits(center_word(channel))),
            core::array::from_fn(|channel| f32::from_bits(center_word(4 + channel))),
            core::array::from_fn(|channel| f32::from_bits(center_word(8 + channel))),
        );
        for (channel, expected) in npr_reference.into_iter().enumerate() {
            assert!(
                (npr_hdr[center][channel] - expected).abs() <= 0.002,
                "NPR direct channel {channel}: GPU {} != CPU {expected}",
                npr_hdr[center][channel]
            );
            assert!(
                (npr_response_words[center * 16 + channel] - expected).abs() <= 0.002,
                "NPR ResponseOutput direct channel {channel}: GPU {} != CPU {expected}",
                npr_response_words[center * 16 + channel]
            );
        }
        for channel in 3..15 {
            assert_eq!(
                npr_response_words[center * 16 + channel],
                0.0,
                "NPR must not populate unrelated response lane {channel}"
            );
        }
        assert_eq!(npr_response_words[center * 16 + 15], 1.0);
        assert_eq!(npr_hdr[center][3], 1.0);

        // Select a canonical fused-builtin MaskBlend plan. Both endpoints are
        // Lit programs, and the dynamic wetness channel supplies a 0.5 mask.
        // Readback proves that the identity prepass and the response-channel
        // composition both consume the same plan row; split-only NPR is not
        // allowed to masquerade as this family.
        let mut blend_header = npr_header;
        blend_header.execution_plan_index = 2;
        blend_header.execution_program_index = 0;
        blend_header.dynamic_wetness = 0.5_f32.to_bits();
        let blend_identity = SurfaceMaterial {
            index: 1,
            generation: blend_header.generation,
            revision: blend_header.revision,
            execution_plan_index: blend_header.execution_plan_index,
        };
        let mut blend_rows = [GpuMaterialHeader::default(); 4];
        blend_rows[1] = blend_header;
        queue.write_buffer(headers, 0, cast_slice(&blend_rows));
        queue.write_buffer(parameters, 0, cast_slice(&npr_heap));
        queue.write_buffer(material, 0, bytes_of(&blend_identity));
        queue.submit(core::slice::from_ref(&commands));
        assert!(queue.wait_idle());
        let blend_hdr = queue
            .read_texture_rgba16f(target.texture(), WIDTH, HEIGHT)
            .expect("MaskBlend lighting HDR readback must complete");
        let blend_response = queue
            .read_buffer(f.pass.response_output, f.pass.response_output_size_bytes)
            .expect("MaskBlend ResponseOutput readback must complete");
        let blend_response_words = blend_response
            .chunks_exact(core::mem::size_of::<f32>())
            .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("f32 response word")))
            .collect::<Vec<_>>();
        for channel in 0..3 {
            let expected = valid_hdr[center][channel];
            assert!(
                (blend_hdr[center][channel] - expected).abs() <= 0.002,
                "MaskBlend HDR channel {channel}: GPU {} != CPU {expected}",
                blend_hdr[center][channel]
            );
            assert!(
                (blend_response_words[center * 16 + channel] - expected).abs() <= 0.002,
                "MaskBlend ResponseOutput channel {channel}: GPU {} != CPU {expected}",
                blend_response_words[center * 16 + channel]
            );
        }
        for channel in 3..15 {
            assert_eq!(
                blend_response_words[center * 16 + channel],
                0.0,
                "direct-only MaskBlend must preserve unrelated response lane {channel}"
            );
        }
        assert_eq!(blend_response_words[center * 16 + 15], 1.0);
        assert_eq!(blend_hdr[center][3], 1.0);

        // An out-of-range dynamic mask is malformed input, not a value to
        // clamp into a plausible composition. The consumer must clear both
        // public outputs.
        blend_header.dynamic_wetness = 1.5_f32.to_bits();
        queue.write_buffer(
            headers,
            0,
            cast_slice(&[
                GpuMaterialHeader::default(),
                blend_header,
                GpuMaterialHeader::default(),
                GpuMaterialHeader::default(),
            ]),
        );
        queue.submit(core::slice::from_ref(&commands));
        assert!(queue.wait_idle());
        let invalid_mask_hdr = queue
            .read_texture_rgba16f(target.texture(), WIDTH, HEIGHT)
            .expect("invalid MaskBlend mask HDR readback must complete");
        let invalid_mask_response = queue
            .read_buffer(f.pass.response_output, f.pass.response_output_size_bytes)
            .expect("invalid MaskBlend mask ResponseOutput readback must complete");
        assert_eq!(invalid_mask_hdr[center], [0.0; 4]);
        assert!(invalid_mask_response
            .chunks_exact(core::mem::size_of::<f32>())
            .skip(center * 16)
            .take(16)
            .all(|word| f32::from_le_bytes(word.try_into().unwrap()) == 0.0));

        upload_material(
            GpuMaterialHeader {
                lobe_mask: 0,
                parameter_size: core_size,
                ..valid_header
            },
            identity,
        );
        assert_eq!(
            queue
                .read_buffer(probe, probe_bytes)
                .expect("core-only lighting probe readback must complete"),
            valid_probe,
            "a core-only row with trailing heap words is valid"
        );
        assert_eq!(
            queue
                .read_texture_rgba16f(target.texture(), WIDTH, HEIGHT)
                .expect("core-only lighting HDR readback must complete"),
            valid_hdr,
            "absent emission must not change the surface-encode core"
        );
        // These inputs must reject independently of rendering/clearing state.
        // Each malformed draw is followed by the same live row, so a stuck
        // discard path or stale buffer/bind-group contents cannot pass.
        for case in [
            "generation",
            "generation_high_bit",
            "revision",
            "revision_high_bit",
            "plan",
            "plan_high_bit",
            "plan_sentinel",
            "inactive",
            "index",
            "index_at_header_count",
            "dormant_header_row",
            "size",
            "size_oversized_word",
            "size_short_byte",
            "size_extra_byte",
            "size_zero",
            "size_max",
            "size_max_aligned",
            "offset",
            "heap_end",
            "past_heap_end",
            "heap_one_word_short",
            "unknown_lobe_with_valid_size",
            "unknown_high_lobe_with_valid_size",
            "unknown_lobe_only_with_core_size",
            "known_lobe_with_core_size",
        ] {
            let mut header = valid_header;
            let mut draw = identity;
            match case {
                "generation" => draw.generation ^= 1,
                "generation_high_bit" => draw.generation ^= 1 << 31,
                "revision" => draw.revision ^= 1,
                "revision_high_bit" => draw.revision ^= 1 << 31,
                "plan" => draw.execution_plan_index ^= 1,
                "plan_high_bit" => draw.execution_plan_index ^= 1 << 31,
                "plan_sentinel" => draw.execution_plan_index = u32::MAX,
                "inactive" => header.is_active = 0,
                "index" => draw.index = u32::MAX,
                "index_at_header_count" => draw.index = 4,
                "dormant_header_row" => draw.index = 0,
                "size" => header.parameter_size -= 4,
                "size_oversized_word" => header.parameter_size += 4,
                "size_short_byte" => header.parameter_size -= 1,
                "size_extra_byte" => header.parameter_size += 1,
                "size_zero" => header.parameter_size = 0,
                "size_max" => header.parameter_size = u32::MAX,
                "size_max_aligned" => header.parameter_size = u32::MAX - 3,
                "offset" => header.parameter_offset = u32::MAX,
                "heap_end" => header.parameter_offset = physical_heap_words,
                "past_heap_end" => header.parameter_offset = physical_heap_words + 1,
                // This fixture's storage buffer is large enough for the NPR
                // variant, while the current row is Lit. Exercise the GPU
                // binding's physical tail; the CPU fail-closed validator
                // separately covers a logical heap shorter than that binding.
                "heap_one_word_short" => {
                    let packed_words = header.parameter_size / 4;
                    header.parameter_offset = physical_heap_words
                        .checked_sub(packed_words)
                        .expect("fixture physical heap must fit the Lit block")
                        + 1;
                }
                // Keep the known mask, exact packed size and in-range heap
                // untouched: only the unknown-bit guard can reject this row.
                "unknown_lobe_with_valid_size" => header.lobe_mask |= unknown_lobe_bit,
                "unknown_high_lobe_with_valid_size" => {
                    header.lobe_mask |= 1_u32 << (31 - unknown_lobes.leading_zeros());
                }
                // The recognized mask is now empty and its size is correct.
                // This catches consumers that silently mask unknown bits out.
                "unknown_lobe_only_with_core_size" => {
                    header.lobe_mask = unknown_lobe_bit;
                    header.parameter_size = core_size;
                }
                "known_lobe_with_core_size" => header.parameter_size = core_size,
                _ => unreachable!(),
            }
            upload_material(header, draw);
            let rejected_probe = queue
                .read_buffer(probe, probe_bytes)
                .expect("rejected lighting probe readback must complete");
            assert_eq!(rejected_probe.len(), probe_bytes as usize);
            assert!(
                rejected_probe.iter().all(|byte| *byte == 0),
                "canonical material {case} must leave every GBuffer attachment cleared"
            );
            let hdr = queue
                .read_texture_rgba16f(target.texture(), WIDTH, HEIGHT)
                .expect("rejected lighting HDR readback must complete");
            assert!(
                hdr.iter().all(|pixel| *pixel == [0.0; 4]),
                "canonical material {case} must discard and leave no coverage or lighting"
            );
            upload_material(valid_header, identity);
            assert_eq!(
                queue
                    .read_buffer(probe, probe_bytes)
                    .expect("recovered lighting probe readback must complete"),
                valid_probe,
                "canonical material must recover after {case}"
            );
            assert_eq!(
                queue
                    .read_texture_rgba16f(target.texture(), WIDTH, HEIGHT)
                    .expect("recovered lighting HDR readback must complete"),
                valid_hdr,
                "canonical material lighting must recover after {case}"
            );
        }

        // Origin is a valid covered position; id zero is valid too. Populate
        // every fixture header row so ids 0..=2 exercise valid material rows,
        // while the later large ids still test the bounds guard.
        queue.write_buffer(headers, 0, cast_slice(&[valid_header; 4]));

        // Coverage, GI count bounds and finite checks must be independent of
        // both position and material-id values.
        let cases = [
            (false, 0, [0.0; 3]),
            (true, 0, [0.0; 3]),
            (true, 1, [0.0; 3]),
            (true, 2, [0.0; 3]),
            (true, u32::MAX, [0.0; 3]),
            (true, 0xf123_4567, [0.0; 3]),
            (true, 0, [f32::NAN, 0.0, 0.0]),
            (true, 0, [0.0, f32::INFINITY, 0.0]),
            (true, 0, [0.0, 0.0, f32::NEG_INFINITY]),
        ];
        for (x, (covered, id, position)) in cases.into_iter().enumerate() {
            let upload = |texture, bytes: &[u8]| {
                queue.write_texture(
                    rhi::TextureWrite {
                        texture,
                        mip_level: 0,
                        origin: [x as u32, 0, 0],
                        size: rhi::Extent3d::new_2d(1, 1),
                    },
                    bytes,
                    rhi::ImageDataLayout {
                        offset: 0,
                        bytes_per_row: Some(bytes.len() as u32),
                        rows_per_image: Some(1),
                    },
                )
            };
            for (texture, value) in [
                target.position_x_texture(),
                target.position_y_texture(),
                target.position_z_texture(),
            ]
            .into_iter()
            .zip(position)
            {
                upload(texture, &value.to_le_bytes());
            }
            upload(
                target.normal_texture(),
                &[0_u16, 0, 0x3c00, if covered { 0x3c00 } else { 0 }]
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect::<Vec<_>>(),
            );
            upload(target.surface_id_texture(), &id.to_le_bytes());
            // The composite contract rejects missing SurfaceData and sampled
            // material planes independently of coverage. Keep these inputs
            // valid so this loop isolates coverage and material-id bounds.
            upload(
                target.surface_data_texture(),
                &[0_u16, 0, 0, 0x3c00]
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect::<Vec<_>>(),
            );
            upload(
                target.surface_material_a_texture(),
                &[0_u16, 0, 0, 0]
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect::<Vec<_>>(),
            );
            upload(
                target.surface_material_b_texture(),
                &[0x34cd_u16, 0x3c00, 0, 0]
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect::<Vec<_>>(),
            );
            upload(
                target.surface_material_c_texture(),
                &0x13008080_u32.to_le_bytes(),
            );
        }
        let mut identity = CommandEncoder::new();
        identity.push_compute_pass(
            None,
            vec![
                ComputeCommand::SetPipeline(f.pass.surface_identity_pipeline),
                ComputeCommand::SetBindGroup {
                    index: 0,
                    bind_group: f.pass.surface_identity_bind_group.unwrap(),
                    dynamic_offsets: vec![],
                },
                ComputeCommand::Dispatch {
                    x: WIDTH.div_ceil(COMPOSITE_WORKGROUP_X),
                    y: HEIGHT.div_ceil(COMPOSITE_WORKGROUP_Y),
                    z: 1,
                },
            ],
        );
        queue.submit(&[identity.finish()]);
        assert!(queue.wait_idle());
        let boundary_identity = queue
            .read_buffer(target.surface_identity_buffer(), 4 * 64)
            .expect("boundary identity readback must complete");
        let boundary_ids = boundary_identity
            .chunks_exact(64)
            .map(|row| u32::from_le_bytes(row[0..4].try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(
            boundary_ids,
            vec![u32::MAX, 0, 1, 2],
            "identity prepass must preserve valid zero-based rows and reject clear"
        );

        // Composite intentionally aliases the identity buffer and overwrites
        // it with the canonical response. Read the prepass before that handoff.
        let mut composite = CommandEncoder::new();
        composite.push_compute_pass(
            None,
            vec![
                ComputeCommand::SetPipeline(f.pass.composite_pipeline),
                ComputeCommand::SetBindGroup {
                    index: 0,
                    bind_group: f.pass.composite_bind_group,
                    dynamic_offsets: vec![],
                },
                ComputeCommand::SetBindGroup {
                    index: 1,
                    bind_group: f.pass.composite_target_bind_group.unwrap(),
                    dynamic_offsets: vec![],
                },
                ComputeCommand::SetBindGroup {
                    index: 2,
                    bind_group: f.pass.composite_material_bind_group.unwrap(),
                    dynamic_offsets: vec![],
                },
                ComputeCommand::SetBindGroup {
                    index: LightingGpuPass::composite_shadow_group(),
                    bind_group: f.pass.composite_shadow_bind_group,
                    dynamic_offsets: vec![],
                },
                ComputeCommand::Dispatch {
                    x: WIDTH.div_ceil(COMPOSITE_WORKGROUP_X),
                    y: HEIGHT.div_ceil(COMPOSITE_WORKGROUP_Y),
                    z: 1,
                },
            ],
        );
        queue.submit(&[composite.finish()]);
        assert!(queue.wait_idle());
        let hdr = queue
            .read_texture_rgba16f(target.texture(), WIDTH, HEIGHT)
            .expect("lighting composite HDR readback must complete");
        for (index, pixel) in hdr[..WIDTH as usize].iter().enumerate() {
            assert_eq!(
                *pixel,
                match index {
                    // These covered probes use a normal orthogonal to the
                    // configured directional light. Arbitrary/high surface
                    // IDs are still valid direct pixels and stay black.
                    1..=3 => [0.0, 0.0, 0.0, 1.0],
                    _ => [0.0; 4],
                },
                "composite boundary case {index}"
            );
        }
    }

    /// Intentionally uses the host's actual FrameGraph clear, not the explicit
    /// transparent producer clear above. A BLACK/alpha=1 clear must fail this
    /// regression; it cannot be repaired by changing only shader assertions.
    #[test]
    fn physical_gpu_frame_graph_clear_leaves_no_gbuffer_coverage_or_surface_zero_light() {
        let Some(f) = fixture() else {
            return;
        };
        // Poison existing contents so a missing clear/dispatch cannot pass by
        // observing newly allocated, zero-initialized textures. Position zero
        // and id zero are valid and select the nonzero lighting table row.
        for (texture, texel) in [
            (f.target.normal_texture(), [0_u16, 0, 0x3c00, 0x3c00]),
            (f.target.texture(), [0x3c00_u16; 4]),
        ] {
            let bytes: Vec<u8> = (0..WIDTH * HEIGHT)
                .flat_map(|_| texel)
                .flat_map(u16::to_le_bytes)
                .collect();
            f.runtime.queue().write_texture(
                rhi::TextureWrite {
                    texture,
                    mip_level: 0,
                    origin: [0, 0, 0],
                    size: rhi::Extent3d::new_2d(WIDTH, HEIGHT),
                },
                &bytes,
                rhi::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(WIDTH * 8),
                    rows_per_image: Some(HEIGHT),
                },
            );
        }
        let graph = crate::frame::target_graph(
            &f.target,
            &crate::RenderQueues::new(),
            &crate::DrawFunctions::new(),
            Some(f.pass),
        );
        let realized = graph
            .execute(f.runtime.device(), f.runtime.queue())
            .unwrap();
        assert!(f.runtime.queue().wait_idle());
        let normals = f
            .runtime
            .queue()
            .read_texture_rgba16f(f.target.normal_texture(), WIDTH, HEIGHT)
            .expect("lighting normal attachment readback must complete");
        let hdr = f
            .runtime
            .queue()
            .read_texture_rgba16f(f.target.texture(), WIDTH, HEIGHT)
            .expect("lighting HDR attachment readback must complete");
        realized.release(f.runtime.device());
        assert!(normals.iter().all(|pixel| *pixel == [0.0; 4]) && hdr.iter().all(|pixel| *pixel == [0.0; 4]),
            "empty GBuffer must clear normal/coverage to zero and reject valid surface 0: normal={:?}, HDR={:?}", normals[0], hdr[0]);
    }

    mod reference_pt_parity_tests {
        include!("lighting_gpu_reference_pt_parity_tests.rs");
    }

    mod directional_layered_tests {
        include!("../text/unit/lighting_gpu_directional.rs");
    }
}

/// The GPU objects used by one lighting execution bundle.
pub struct LightingGpuBundle {
    /// Initial GI reservoir output.
    pub gi_output: prism_render_driver::BufferId,
    /// Uniform surface and light counts.
    pub params: prism_render_driver::BufferId,
    /// Packed directional, punctual, and area light storage buffer.
    pub lights: prism_render_driver::BufferId,
    /// GI candidate storage buffer.
    pub candidates: prism_render_driver::BufferId,
    /// Packed, shader-aligned surface sample storage buffer.
    pub surfaces: prism_render_driver::BufferId,
    /// Sorted explicit material-slot to lighting-surface mapping.
    pub material_lighting_surfaces: prism_render_driver::BufferId,
    /// Per-packed-triangle outgoing radiance used by trace candidate build.
    pub radiance: prism_render_driver::BufferId,
    /// GI pipeline and bind group.
    pub gi_pipeline: prism_render_driver::ComputePipelineId,
    pub gi_bind_group: prism_render_driver::BindGroupId,
    /// Layout of the GI dispatch group, shared by every per-view output lane.
    pub gi_layout: BindGroupLayoutId,
    /// Uniform `(surface_count, sample_cap, reset, unused)` of the temporal blend.
    ///
    /// Frame-global on purpose: every view blends the same published surface set
    /// with the same cap, so only the per-view history differs.
    pub gi_temporal_params: prism_render_driver::BufferId,
    /// Layout of the temporal blend group: one view's history and output, the
    /// published surface table (its `candidate_range.zw` words are the stable
    /// identity), and the frame-global parameters.
    pub gi_temporal_layout: BindGroupLayoutId,
    /// Temporal blend pipeline shared by every view lane.
    pub gi_temporal_pipeline: prism_render_driver::ComputePipelineId,
    /// Layout of the GI spatial filter group: one view's radiance table as the
    /// read side and its scratch table as the write side, the published surface
    /// table, and one level's parameters.
    ///
    /// The filter never enters the composite's group: it is a separate pass over
    /// the cell table, so the composite's storage budget (`row = 8`,
    /// `bindless = 9`) is untouched.
    pub gi_denoise_layout: BindGroupLayoutId,
    /// À-trous spatial filter pipeline shared by every view lane and level.
    ///
    /// One pipeline serves all three levels because the level only decides which
    /// two buffers the bind group names and which stride the parameters carry;
    /// compiling a pipeline per level would triple the bundle's shader cost for a
    /// pass that is off by default.
    pub gi_denoise_pipeline: prism_render_driver::ComputePipelineId,
    /// Composite pipeline and bind group.
    pub composite_pipeline: prism_render_driver::ComputePipelineId,
    /// Composite variant that also writes the AOV plane stack.
    ///
    /// `None` unless the state was created through
    /// [`LightingGpuState::new_with_aov`]. The plain variant above is then the
    /// only pipeline a bundle ever compiles, so an AOV-free build pays nothing
    /// for the extra store block.
    pub composite_pipeline_aov: Option<prism_render_driver::ComputePipelineId>,
    /// 1x1 AOV placeholder bound at group 1 binding 8 when the target carries no
    /// plane stack (see [`Self::composite_aov_placeholder_view`]).
    ///
    /// The id itself is never read: the texture exists only so that the view
    /// below has a live resource, and device resources are released with the
    /// runtime rather than by this bundle.
    #[allow(dead_code)]
    pub composite_aov_placeholder: prism_render_driver::TextureId,
    /// Reserved 1x1 view of [`Self::composite_aov_placeholder`].
    pub composite_aov_placeholder_view: prism_render_driver::TextureViewId,
    /// 1x1 `R32Uint` bound at group 1 binding 13 on frames that do not cull.
    pub light_cull_placeholder: prism_render_driver::TextureId,
    /// Reserved 1x1 view of [`Self::light_cull_placeholder`].
    pub light_cull_placeholder_view: prism_render_driver::TextureViewId,
    /// Forward+ tile cull pipeline, shared by every target of this bundle.
    pub light_cull_pipeline: prism_render_driver::ComputePipelineId,
    /// Group-0 layout of [`Self::light_cull_pipeline`].
    pub light_cull_layout: BindGroupLayoutId,
    /// GI screen-cell build pipeline, shared by every target of this bundle.
    ///
    /// Its group-0 layout is its own: `params` and the light tables (the shared
    /// block declares them), the five GBuffer planes a cell samples, and the
    /// cell-record buffer. Keeping it out of the composite's four-group layout
    /// is what lets the pass exist without moving a single composite binding.
    pub gi_cell_pipeline: prism_render_driver::ComputePipelineId,
    /// Group-0 layout of [`Self::gi_cell_pipeline`].
    pub gi_cell_layout: BindGroupLayoutId,
    /// Shared pipeline layout for both the builtin and linked registered
    /// composite variants. Keeping the layout in the replay bundle lets a
    /// registered response pipeline swap only its shader module and pipeline.
    pub composite_pipeline_layout: prism_render_driver::PipelineLayoutId,
    /// Post-raster identity reconstruction pipeline.
    pub surface_identity_pipeline: prism_render_driver::ComputePipelineId,
    /// Static composite group-0 layout: direct, GI, and params.
    pub composite_static_layout: BindGroupLayoutId,
    /// Per-target composite group-1 layout: GBuffer reads and HDR write.
    pub composite_target_layout: BindGroupLayoutId,
    /// Layout used by the identity reconstruction pass.
    pub surface_identity_layout: BindGroupLayoutId,
    /// Canonical material group-2 layout consumed by the composite resolver.
    pub composite_material_layout: BindGroupLayoutId,
    /// Group-3 layout of the directional cascade shadow sampling contract.
    ///
    /// Declared unconditionally, so the composite pipeline layout never depends
    /// on whether a shadow map exists this frame: an absent map binds
    /// [`Self::composite_shadow_fallback_bind_group`] instead of an incomplete
    /// bind group, and the shader reports `visibility = 1.0`.
    pub composite_shadow_layout: BindGroupLayoutId,
    /// The group-3 binding used when no shadow map is resident: a 1×1 depth
    /// array, the comparison sampler, and zeroed uniforms (`cascade_count = 0`,
    /// so every lookup returns unshadowed).
    pub composite_shadow_fallback_bind_group: prism_render_driver::BindGroupId,
    /// Whether group 2 includes the direct bindless texture/sampler arrays.
    pub composite_material_bindless: bool,
    /// Native shading-quality budget consumed by the composite lobe helpers.
    pub lobe_sample_budget: BufferId,
    pub camera_view: BufferId,
    pub composite_bind_group: prism_render_driver::BindGroupId,
    /// Published material resources are supplied per frame after admission.
    pub composite_material_resources: Option<LightingCompositeMaterialResourceIds>,
    /// Reflection-lane allocations (cubes, `DFG` lattice, uniforms) owned by
    /// this bundle. Always bindable: the initial contents are a black
    /// environment with an absent uniform.
    pub reflection: crate::reflection::resources::ReflectionTargets,
}

/// A graph-ready view of the current lighting GPU bundle.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LightingGpuPass {
    pub gi_output: prism_render_driver::BufferId,
    pub params: prism_render_driver::BufferId,
    pub lights: prism_render_driver::BufferId,
    pub candidates: prism_render_driver::BufferId,
    pub surfaces: prism_render_driver::BufferId,
    pub material_lighting_surfaces: prism_render_driver::BufferId,
    pub radiance: prism_render_driver::BufferId,
    pub gi_pipeline: prism_render_driver::ComputePipelineId,
    pub gi_bind_group: prism_render_driver::BindGroupId,
    pub composite_pipeline: prism_render_driver::ComputePipelineId,
    /// Whether this pass resolves into the AOV plane stack. Only the AOV shader
    /// variant stores planes, so a caller that replaces the composite pipeline
    /// (a registered response source) must keep the variant.
    aov: bool,
    /// Per-tile punctual-light list this view must dispatch before the
    /// composite, or `None` when the frame keeps the untouched full punctual
    /// loop. See [`LightCullTarget`].
    pub(crate) light_cull: Option<LightCullTarget>,
    /// AOV-writing composite variant, when the state was built with one.
    pub composite_pipeline_aov: Option<prism_render_driver::ComputePipelineId>,
    /// Placeholder bound at group 1 binding 8 when no AOV target is attached.
    pub composite_aov_placeholder_view: prism_render_driver::TextureViewId,
    /// Placeholder bound at group 1 binding 13 when this view does not cull.
    pub composite_light_cull_placeholder_view: prism_render_driver::TextureViewId,
    pub composite_pipeline_layout: prism_render_driver::PipelineLayoutId,
    pub surface_identity_pipeline: prism_render_driver::ComputePipelineId,
    pub composite_static_layout: BindGroupLayoutId,
    pub composite_target_layout: BindGroupLayoutId,
    pub surface_identity_layout: BindGroupLayoutId,
    pub composite_material_layout: BindGroupLayoutId,
    /// Group-3 shadow sampling layout (always declared).
    pub composite_shadow_layout: BindGroupLayoutId,
    /// Group-3 binding to record when no shadow map is resident.
    pub composite_shadow_fallback_bind_group: BindGroupId,
    /// Group-3 binding this view records when no shadow caster pass runs for
    /// the plan. The target pass prepares the plan from the camera position,
    /// but only the frame graph knows whether it inserts the caster passes
    /// that clear and fill the map, so it upgrades this to the live map's
    /// group when it does; a composite recorded outside the graph keeps the
    /// neutral fallback.
    pub composite_shadow_bind_group: BindGroupId,
    /// Cascade plan this view renders and samples.
    pub shadow_plan: crate::shadow::ShadowFramePlan,
    /// Depth array of the live cascade map, for the caster's layer imports.
    pub shadow_texture: Option<prism_render_driver::TextureId>,
    /// Per-cascade edge length in texels (`0` when no map is resident).
    pub shadow_resolution: u32,
    /// Single-layer attachment views, indexed `set * CASCADE_COUNT + cascade`.
    pub shadow_layer_views:
        [Option<prism_render_driver::TextureViewId>; crate::shadow::SHADOW_TOTAL_SLOTS],
    pub composite_material_bindless: bool,
    pub composite_bind_group: prism_render_driver::BindGroupId,
    pub lobe_sample_budget: BufferId,
    pub camera_view: BufferId,
    pub composite_material_resources: Option<LightingCompositeMaterialResourceIds>,
    /// Group-0 reflection bindings (cubes, sampler, `DFG`, uniforms) this view
    /// records. Copied from the bundle and refreshed from
    /// [`crate::reflection::resources::ReflectionGpuState::sync`] per frame.
    pub reflection: crate::reflection::resources::ReflectionBindings,
    /// Why the reflection lane reads zero for this view, if it does.
    pub reflection_fallback: Option<crate::reflection::resources::ReflectionFallback>,
    /// This view's temporal blend dispatch, when the view owns a history lane.
    ///
    /// `None` also covers "nothing to blend this frame": a camera whose GI pass
    /// did not run has no fresh radiance to accumulate, and blending the zeroed
    /// output into history would fade the image instead of reusing it.
    pub gi_temporal: Option<GiTemporalPass>,
    /// This view's three à-trous denoise dispatches, in level order.
    ///
    /// `None` unless the frame admitted denoise *and* the view owns a lane: the
    /// chain writes a scratch table that only exists per lane, so a partially
    /// resolved chain would leave an unpublished intermediate in the composite.
    /// A caller that composites [`Self::gi_denoise_output`] must have recorded
    /// all three levels first.
    pub gi_denoise: Option<[GiDenoisePass; GI_DENOISE_LEVELS]>,
    /// The scratch table the denoise chain leaves its result in.
    ///
    /// `Some` exactly when [`Self::gi_denoise`] is: the composite binds this
    /// instead of [`Self::gi_output`] for a denoised view, and binds the traced
    /// table otherwise. Publishing it here keeps the frame graph from having to
    /// know the lane's identity.
    pub gi_denoise_output: Option<BufferId>,
    /// Target-specific group-1 binding. It is populated only by the
    /// canonical material-aware target pass.
    pub composite_target_bind_group: Option<BindGroupId>,
    /// Target-sized canonical response storage written by the composite.
    pub response_output: BufferId,
    pub response_output_size_bytes: u64,
    /// Target/material binding used to reconstruct the per-pixel identity
    /// tuple before the composite reads it.
    pub surface_identity_bind_group: Option<BindGroupId>,
    /// Group-2 bind group for one published material generation.
    pub composite_material_bind_group: Option<BindGroupId>,
    composite_material_buffers: Option<LightingCompositeMaterialBuffers>,
    pub run_direct: bool,
    pub run_gi: bool,
    /// This view's `prism-lighting-gi-cell-build` dispatch, when the frame
    /// admits screen cells.
    ///
    /// `None` is the default frame: `params.gi.z == 0`, every pixel keeps its
    /// per-material GI slot and the graph records no cell pass. Both the graph
    /// and the stage receipt read this one field, so a frame that builds cells
    /// cannot record the pass without counting it.
    pub(crate) gi_cell_build: Option<GiCellBuildDispatch>,
    pub candidate_source: GiCandidateSource,
    pub candidate_surface_count: u32,
    pub candidate_rays_per_surface: u32,
    pub workgroups: u32,
}

/// One frame's GI screen-cell build dispatch for a single target.
///
/// The frame graph records a compute pass that walks each planned cell, reads
/// the centre texel of the G-buffer, and writes one record per cell. The host
/// reads those records back a frame later and publishes them as GI receivers;
/// that round trip is why this pass exists at all — it is the only way a screen
/// cell acquires a world position.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GiCellBuildDispatch {
    /// Cell-build pipeline from the current lighting bundle.
    pub(crate) pipeline: prism_render_driver::ComputePipelineId,
    /// Group-0 binding: params, light tables, six G-buffer planes, records.
    pub(crate) bind_group: prism_render_driver::BindGroupId,
    /// Record buffer this dispatch writes and the readback copies.
    pub(crate) cells: prism_render_driver::BufferId,
    /// Bytes of [`Self::cells`].
    pub(crate) bytes: u64,
    /// Dispatch size; `z` is always `1`.
    pub(crate) dispatch: [u32; 3],
}

/// One frame's forward+ light-cull dispatch for a single target.
///
/// The frame graph records a compute pass that walks each 16x16 tile, bounds it
/// by the positions the tile actually shades, and writes the punctual lights
/// whose attenuation cannot be zero there. The composite then visits only the
/// listed indices.
///
/// The list lives in one `R32Uint` storage texture laid out flat: tile `t` owns
/// words `[t * S, t * S + S)` where `S` is
/// [`LIGHT_CULL_TILE_STRIDE`] (`cap + 1`). Word `t * S` is the listed count, or
/// [`LIGHT_CULL_TILE_FULL`] when the tile has more than `cap` relevant lights
/// and the composite must fall back to the full loop for it. The flat layout
/// keeps a 4K frame (32400 tiles, 2.1M words) inside
/// `max_texture_dimension_2d`, which a `(cap + 1, tiles)` layout would not.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LightCullTarget {
    /// Cull compute pipeline, created once per lighting bundle.
    pub pipeline: prism_render_driver::ComputePipelineId,
    /// Group-0 binding for the tile pass: params, light tables, the four
    /// GBuffer planes the tile bound reads, and the tile texture itself.
    pub bind_group: prism_render_driver::BindGroupId,
    /// Flat tile-list storage texture, owned by the target cache.
    pub tiles: prism_render_driver::TextureId,
    /// The view the composite binds at group 1 binding 13.
    pub tiles_view: prism_render_driver::TextureViewId,
    /// Four-byte counter the cull pass increments once per tile that fell back
    /// to the full loop (either not boundable or over the cap). Read-only for
    /// every consumer of [`LightingGpuPass::light_cull_overflow_counter`]; the
    /// engine zeroes it before each dispatch and never blocks on it.
    pub overflow: prism_render_driver::BufferId,
    /// Allocated texture width in texels (always [`LIGHT_CULL_TEX_WIDTH`]).
    pub texture_width: u32,
    /// Allocated texture height in texels.
    pub texture_height: u32,
    /// Tiles along x for this target extent.
    pub tiles_x: u32,
    /// Tiles along y for this target extent.
    pub tiles_y: u32,
    /// `tiles_x * tiles_y`.
    pub tile_count: u32,
    /// Per-tile list capacity this dispatch was sized for.
    pub cap: u32,
}

impl LightCullTarget {
    /// Tiles along each axis for `extent`, the exact formula both shaders use.
    #[must_use]
    pub(crate) const fn tiles_for(extent: u32) -> u32 {
        extent.div_ceil(LIGHT_CULL_TILE)
    }

    /// Workgroups the cull dispatch needs: one invocation per tile, 16x16 tiles
    /// per workgroup, so one workgroup covers a 256x256 pixel block.
    #[must_use]
    pub(crate) const fn workgroups_x(self) -> u32 {
        self.tiles_x.div_ceil(LIGHT_CULL_TILE)
    }

    /// See [`Self::workgroups_x`].
    #[must_use]
    pub(crate) const fn workgroups_y(self) -> u32 {
        self.tiles_y.div_ceil(LIGHT_CULL_TILE)
    }
}

impl LightingGpuPass {
    /// Returns whether this pass resolves into the AOV plane stack.
    #[must_use]
    pub(crate) const fn is_aov(self) -> bool {
        self.aov
    }

    /// Buffer the cull pass increments once per tile that fell back to the full
    /// loop, or `None` when this frame keeps the untouched loop.
    ///
    /// Read-only by contract: the engine zeroes the counter before the dispatch
    /// and never waits for it, so a host that wants the number reads this buffer
    /// after the submission completes. `0` therefore means "no tile degraded",
    /// and any other value means the composite visited every punctual light for
    /// that many tiles — the conservative outcome, not a dropped light.
    #[must_use]
    pub const fn light_cull_overflow_counter(self) -> Option<prism_render_driver::BufferId> {
        match self.light_cull {
            Some(cull) => Some(cull.overflow),
            None => None,
        }
    }

    /// Tiles this frame's cull pass covered, or `0` when it does not cull.
    #[must_use]
    pub const fn light_cull_tile_count(self) -> u32 {
        match self.light_cull {
            Some(cull) => cull.tile_count,
            None => 0,
        }
    }

    #[must_use]
    pub(crate) const fn pass_count(self) -> u64 {
        (self.run_gi as u64) + 1
    }

    /// Returns the persistent buffers shared by trace candidate-build and GI.
    pub(crate) const fn gi_candidate_target(self) -> LightingGiCandidateTarget {
        LightingGiCandidateTarget {
            candidates: self.candidates,
            candidates_size_bytes: GI_CANDIDATE_BUFFER_BYTES,
            surface_count: self.candidate_surface_count,
            rays_per_surface: self.candidate_rays_per_surface,
            surfaces: self.surfaces,
            surfaces_size_bytes: LIGHTING_SURFACE_BUFFER_BYTES,
            params: self.params,
            params_size_bytes: LIGHTING_PARAMS_BYTES,
            radiance: self.radiance,
            radiance_size_bytes: TRACE_RADIANCE_BYTES,
        }
    }

    /// Returns the exact group-1 layout required by the per-target factory.
    #[must_use]
    pub(crate) const fn composite_target_layout(self) -> BindGroupLayoutId {
        self.composite_target_layout
    }

    /// Returns the fixed group index for the optional canonical material set.
    #[must_use]
    pub(crate) const fn composite_material_group() -> u32 {
        COMPOSITE_MATERIAL_GROUP
    }

    /// Returns the fixed group index of the directional cascade shadow set.
    #[must_use]
    pub(crate) const fn composite_shadow_group() -> u32 {
        crate::shadow::map::SHADOW_GROUP
    }

    /// Returns the group-3 shadow layout (always declared by the pipeline).
    #[must_use]
    pub(crate) const fn composite_shadow_layout(self) -> BindGroupLayoutId {
        self.composite_shadow_layout
    }

    /// Returns the group-3 binding to record.
    ///
    /// The frame graph always records this group instead of skipping it,
    /// because an absent binding would fail pipeline-layout validation and take
    /// the whole composite down for a shadow-map gap. When no map is resident
    /// this is the bundle's 1x1 fallback, whose zeroed uniforms make the shader
    /// return an unshadowed `1.0`.
    #[must_use]
    pub(crate) const fn composite_shadow_bind_group(self) -> BindGroupId {
        self.composite_shadow_bind_group
    }

    /// Returns this view's shadow plan, bind group and layer views.
    #[must_use]
    pub(crate) fn shadow_prepared(self) -> crate::shadow::ShadowPrepared {
        crate::shadow::ShadowPrepared {
            plan: self.shadow_plan,
            bind_group: self.composite_shadow_bind_group,
            texture: self.shadow_texture,
            resolution: self.shadow_resolution,
            layer_views: self.shadow_layer_views,
            diagnostics: crate::shadow::ShadowDiagnostics::from_plan(&self.shadow_plan),
        }
    }

    /// Returns the exact layout required by the canonical material factory.
    #[must_use]
    pub(crate) const fn composite_material_layout(self) -> BindGroupLayoutId {
        self.composite_material_layout
    }

    pub(crate) fn create_composite_material_bind_group_with_resources<
        D: prism_render_driver::RenderDevice,
    >(
        self,
        device: &D,
        buffers: LightingCompositeMaterialBuffers,
        resources: LightingCompositeMaterialResourceIds,
        direct_owner: Option<&crate::material::NativeMaterialTextureBindingOwner>,
    ) -> Result<BindGroupId, LightingCompositeMaterialBindingError> {
        validate_composite_material_resources(resources)?;
        validate_composite_material_generation(buffers, resources)?;
        let [(headers, headers_size), (parameters, parameters_size), (execution_plans, execution_plans_size)] =
            validate_composite_material_buffers(buffers)?;
        let mut entries = vec![
            buffer_binding(0, headers, headers_size),
            buffer_binding(1, parameters, parameters_size),
            buffer_binding(2, resources.texture_rows, resources.texture_rows_size_bytes),
            buffer_binding(10, execution_plans, execution_plans_size),
            buffer_binding(
                5,
                resources.vt_page_table,
                resources.vt_page_table_size_bytes,
            ),
            buffer_binding(6, resources.vt_config, resources.vt_config_size_bytes),
            BindGroupEntry {
                binding: 7,
                resource: BindingResource::TextureView(resources.vt_atlas_view),
            },
            BindGroupEntry {
                binding: 8,
                resource: BindingResource::Sampler(resources.vt_sampler),
            },
        ];
        if self.composite_material_bindless {
            let owner = direct_owner.ok_or(LightingCompositeMaterialBindingError::MissingTextureOwner)?;
            if owner.slot_count() != MATERIAL_TEXTURE_HEAP_CAPACITY {
                return Err(LightingCompositeMaterialBindingError::GenerationMismatch {
                    field: "texture_slot_count",
                });
            }
            let generation_buffer = owner
                .generation_buffer()
                .ok_or(LightingCompositeMaterialBindingError::MissingTextureOwner)?;
            entries.extend([
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::TextureViewArray(owner.views().to_vec()),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::SamplerArray(owner.samplers().to_vec()),
                },
                BindGroupEntry {
                    binding: 9,
                    resource: BindingResource::Buffer {
                        buffer: generation_buffer,
                        offset: 0,
                        size: None,
                    },
                },
            ]);
        }
        Ok(device.create_bind_group(&BindGroupDescriptor {
            label: Some("lighting-composite-material-bind-group".into()),
            layout: Some(self.composite_material_layout),
            entries,
        }))
    }

    /// Returns a pass carrying both the group and the exact buffer IDs used to
    /// create it, so frame-graph declarations cannot accidentally describe a
    /// different generation than the bound group.
    pub(crate) fn with_composite_material_bindings<D: prism_render_driver::RenderDevice>(
        mut self,
        device: &D,
        buffers: LightingCompositeMaterialBuffers,
        resources: LightingCompositeMaterialResourceIds,
        direct_owner: Option<&crate::material::NativeMaterialTextureBindingOwner>,
    ) -> Result<Self, LightingCompositeMaterialBindingError> {
        self.composite_material_bind_group = Some(
            self.create_composite_material_bind_group_with_resources(
                device,
                buffers,
                resources,
                direct_owner,
            )?);
        self.composite_material_buffers = Some(buffers);
        self.composite_material_resources = Some(resources);
        Ok(self)
    }

    /// The material resources to declare as reads when this pass has a
    /// material group. The caller must retain the snapshot owner through GPU
    /// completion; this value intentionally carries IDs only.
    #[must_use]
    pub(crate) const fn composite_material_buffers(
        self,
    ) -> Option<LightingCompositeMaterialBuffers> {
        self.composite_material_buffers
    }

    #[must_use]
    pub(crate) const fn composite_material_resources(
        self,
    ) -> Option<LightingCompositeMaterialResourceIds> {
        self.composite_material_resources
    }

    /// Creates the real screen-space composite bindings for one target.
    ///
    /// The backend validates each view against the fixed layout. This method
    /// never manufactures a missing view, substitutes a buffer, or reuses the
    /// static lighting group. The returned group must be bound at group 1;
    /// [`Self::composite_bind_group`] is bound at group 0.
    pub(crate) fn create_composite_target_bind_group<D: prism_render_driver::RenderDevice>(
        self,
        device: &D,
        target: LightingCompositeTarget,
        aov_view: TextureViewId,
        cull_view: TextureViewId,
    ) -> Result<BindGroupId, LightingCompositeTargetError> {
        validate_composite_target(target)?;
        Ok(device.create_bind_group(&BindGroupDescriptor {
            label: Some("lighting-composite-target-bind-group".into()),
            layout: Some(self.composite_target_layout),
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(target.position_x_view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(target.position_y_view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::TextureView(target.position_z_view),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::TextureView(target.normal_view),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::TextureView(target.albedo_view),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: BindingResource::TextureView(target.surface_id_view),
                },
                BindGroupEntry {
                    binding: 9,
                    resource: BindingResource::TextureView(target.surface_data_view),
                },
                BindGroupEntry {
                    binding: 10,
                    resource: BindingResource::TextureView(target.sampled_material_a_view),
                },
                BindGroupEntry {
                    binding: 11,
                    resource: BindingResource::TextureView(target.sampled_material_b_view),
                },
                BindGroupEntry {
                    binding: 12,
                    resource: BindingResource::TextureView(target.sampled_material_c_view),
                },
                BindGroupEntry {
                    binding: 6,
                    resource: BindingResource::Buffer {
                        buffer: target.surface_identity_buffer,
                        offset: 0,
                        size: Some(target.surface_identity_size_bytes),
                    },
                },
                BindGroupEntry {
                    binding: 7,
                    resource: BindingResource::TextureView(target.hdr_target_view),
                },
                BindGroupEntry {
                    binding: 8,
                    resource: BindingResource::TextureView(aov_view),
                },
                BindGroupEntry {
                    binding: 13,
                    resource: BindingResource::TextureView(cull_view),
                },
            ],
        }))
    }

    pub(crate) fn create_composite_static_bind_group<D: prism_render_driver::RenderDevice>(
        self,
        device: &D,
        camera_view: BufferId,
    ) -> BindGroupId {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("lighting-composite-static-bind-group".into()),
            layout: Some(self.composite_static_layout),
            entries: composite_static_bind_group_entries(
                self.params,
                self.lights,
                self.gi_output,
                self.lobe_sample_budget,
                camera_view,
                self.reflection,
            ),
        })
    }

    /// Creates the post-raster identity reconstruction bindings for one target
    /// and one published material-header generation.
    pub(crate) fn create_surface_identity_bind_group<D: prism_render_driver::RenderDevice>(
        self,
        device: &D,
        target: LightingCompositeTarget,
        headers: BufferId,
        headers_size_bytes: u64,
        execution_plans: BufferId,
        execution_plans_size_bytes: u64,
        execution_programs: BufferId,
        execution_programs_size_bytes: u64,
        optical_programs: BufferId,
        optical_programs_size_bytes: u64,
        optical_nodes: BufferId,
        optical_nodes_size_bytes: u64,
    ) -> BindGroupId {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("lighting-surface-identity-bind-group".into()),
            layout: Some(self.surface_identity_layout),
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(target.normal_view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(target.surface_id_view),
                },
                buffer_binding(2, headers, headers_size_bytes),
                buffer_binding(3, execution_plans, execution_plans_size_bytes),
                buffer_binding(4, execution_programs, execution_programs_size_bytes),
                buffer_binding(8, optical_programs, optical_programs_size_bytes),
                buffer_binding(9, optical_nodes, optical_nodes_size_bytes),
                BindGroupEntry {
                    binding: 5,
                    resource: BindingResource::Buffer {
                        buffer: target.surface_identity_buffer,
                        offset: 0,
                        size: Some(target.surface_identity_size_bytes),
                    },
                },
                // The identity shader resolves the material slot to the
                // lighting-surface index used by the GI response channel.
                // These resources belong to the identity ABI, not composite
                // group 2.
                buffer_binding(
                    6,
                    self.material_lighting_surfaces,
                    MATERIAL_LIGHTING_SURFACE_BYTES,
                ),
                buffer_binding(7, self.params, PARAM_BYTES),
            ],
        })
    }

    /// Returns the dispatch dimensions for the target's exact pixel extent.
    #[must_use]
    pub(crate) const fn composite_workgroups(target: LightingCompositeTarget) -> [u32; 3] {
        [
            target.width.div_ceil(COMPOSITE_WORKGROUP_X),
            target.height.div_ceil(COMPOSITE_WORKGROUP_Y),
            1,
        ]
    }
}

/// Render-world ownership of lighting GPU resources with device-loss replay.
pub struct LightingGpuState<I>
where
    I: prism_render_driver::Instance + 'static,
{
    bundle: ReplayHandle<LightingGpuBundle>,
    prepared: Mutex<PreparedLightingFrame>,
    radiance_upload: Mutex<RadianceUploadCache>,
    light_upload: Mutex<LightUploadCache>,
    composite_targets: Mutex<CompositeTargetCache>,
    /// Per-view GI output streams for the current bundle and device.
    view_lanes: Mutex<GiViewLaneCache>,
    composite_material_resources: Mutex<Option<LightingCompositeMaterialResourceIds>>,
    composite_texture_owner:
        Mutex<Option<Arc<crate::material::NativeMaterialTextureBindingOwner>>>,
    /// Directional cascade shadow maps, owned per device generation.
    shadow: crate::shadow::ShadowGpuResources,
    /// The directional lights and frame epoch the shadow planner reads.
    shadow_inputs: Mutex<ShadowPlannerInputs>,
    /// Scene-level baked environment for the composite reflection lane.
    reflection: crate::reflection::resources::ReflectionGpuState,
    /// Deferred reading of the cull pass's tile-fallback counter.
    light_cull_overflow: Mutex<LightCullOverflowState>,
    /// Deferred reading of the GI cell-build pass's per-cell surface records.
    gi_cell_readback: Mutex<GiCellReadbackState>,
    marker: core::marker::PhantomData<fn() -> I>,
}

/// The cell-record buffer of the frame being watched, read back one frame late.
///
/// The records are GPU-written, so nothing host-side may wait for them inside a
/// frame: [`LightingGpuState::request_gi_cell_readback`] submits one copy and
/// [`LightingGpuState::poll_gi_cells`] publishes whatever completed. `targets`
/// collects every lit view's buffer with the grid it was sized for, because the
/// bytes alone do not say how many cells there are — unlike the cull counter,
/// which is a single word.
#[derive(Default)]
struct GiCellReadbackState {
    /// Cell buffers the frame being watched dispatched, with their grids.
    targets: alloc::vec::Vec<(prism_render_driver::BufferId, GiCellGrid)>,
    /// The copy in flight, if any.
    pending: Option<GiCellReadback>,
    /// Device generation the pending copy belongs to.
    generation: u64,
    /// Newest completed reading; sticky until a newer one lands or the frame's
    /// records stop being trustworthy.
    latest: Option<alloc::vec::Vec<GiCellSample>>,
}

/// One in-flight copy of a frame's cell records, with the grids to parse them.
///
/// The grids travel with the copy rather than with the state: a later frame may
/// plan a different grid, and a completion must be parsed with the grid whose
/// bytes it actually holds.
struct GiCellReadback {
    readback: Box<dyn prism_render_driver::BufferReadback>,
    grids: alloc::vec::Vec<GiCellGrid>,
}

/// The cull fallback counter, read back one frame late.
///
/// The counter is GPU-written, so no host code may wait for it inside a frame:
/// [`LightingGpuState::request_light_cull_overflow_readback`] submits a copy and
/// [`LightingGpuState::poll_light_cull_overflow`] publishes whatever completed.
/// `buffers` collects every lit view's counter for the frame being watched, so
/// a multi-view frame reports the summed fallback tile count rather than only
/// the last view's.
#[derive(Default)]
struct LightCullOverflowState {
    /// Counters the frame being watched dispatched, one per lit view.
    buffers: alloc::vec::Vec<prism_render_driver::BufferId>,
    /// The copy in flight, if any.
    pending: Option<Box<dyn prism_render_driver::BufferReadback>>,
    /// Device generation the pending copy belongs to.
    generation: u64,
    /// Newest completed reading; sticky until a newer one lands.
    latest: Option<u32>,
}

/// Read ranges covering one frame's cull fallback counters.
///
/// Each counter is a single `u32`, so a frame with several lit views asks for
/// several four-byte ranges in one request and pays one staging copy rather
/// than one per view.
pub(crate) fn light_cull_overflow_ranges(
    counters: &[BufferId],
) -> alloc::vec::Vec<BufferReadbackRange> {
    counters
        .iter()
        .map(|&buffer| BufferReadbackRange {
            buffer,
            offset: 0,
            size: LIGHT_CULL_OVERFLOW_BYTES,
        })
        .collect()
}

/// Sums a completed reading into the frame's fallback tile count.
///
/// Every view's counter holds "tiles that kept the full light list"; the frame's
/// degradation is the sum, because a tile is per view. Bytes shorter than a
/// `u32` are skipped rather than read out of bounds, and saturation keeps a
/// pathological count from wrapping to zero.
pub(crate) fn sum_light_cull_overflow(ranges: &[alloc::vec::Vec<u8>]) -> u32 {
    let mut total = 0u32;
    for bytes in ranges {
        if let Some(word) = bytes.get(..core::mem::size_of::<u32>()) {
            total = total.saturating_add(u32::from_ne_bytes([word[0], word[1], word[2], word[3]]));
        }
    }
    total
}

/// Parses a completed cell reading into samples, grids in request order.
///
/// The pass writes a fixed [`GI_CELL_RECORD_WORDS`]-word record per cell, so cell
/// `n` starts at `n * GI_CELL_RECORD_BYTES`. A short buffer yields fewer samples
/// rather than a panic: a backend that truncated the copy must not take the
/// frame's reporting down with it, and the caller can compare `len()` against
/// `grid.cell_count` to see the truncation.
pub(crate) fn parse_gi_cell_records(
    grids: &[GiCellGrid],
    ranges: &[alloc::vec::Vec<u8>],
) -> alloc::vec::Vec<GiCellSample> {
    let mut samples = alloc::vec::Vec::new();
    for (grid, bytes) in grids.iter().zip(ranges) {
        for cell in 0..grid.cell_count {
            let base = cell as usize * GI_CELL_RECORD_BYTES as usize;
            let Some(record) = bytes.get(base..) else {
                break;
            };
            if let Some(sample) = GiCellSample::from_record(cell, record) {
                samples.push(sample);
            }
        }
    }
    samples
}

/// Directional lights in composite order, published once per frame.
///
/// `prepare` runs before any target pass, so the shadow planner never reads a
/// half-published light table.
#[derive(Default)]
struct ShadowPlannerInputs {
    epoch: u64,
    directionals: alloc::vec::Vec<crate::shadow::ShadowDirectional>,
    spots: alloc::vec::Vec<crate::shadow::ShadowSpotLight>,
    areas: alloc::vec::Vec<crate::shadow::ShadowAreaLight>,
    points: alloc::vec::Vec<crate::shadow::ShadowPointLight>,
}

/// Maps one composite punctual light into the shadow planner's view of it.
///
/// Returns a **placeholder for every punctual light**, not only the spots: the
/// slice it fills is indexed by the composite's table index
/// (`lights.punctuals[i]`), so shortening it would shift every later light onto
/// the wrong slot. A point light, and a spot light whose cone cannot be fitted,
/// therefore take [`crate::shadow::ShadowSpotLight::inactive`] — same index, no
/// layer.
///
/// The axis is the light's own `direction`, which the scene builder documents as
/// pointing from the emitter into the scene, and that is exactly the direction
/// the shader's cone test measures (`dot(axis, -direction_to_receiver)`); see
/// [`crate::shadow::ShadowSpotLight::new`] for the derivation.
fn shadow_spot_light_from(
    light: &crate::lighting::LightingPunctualInput,
) -> crate::shadow::ShadowSpotLight {
    let cast_shadows = light.visibility > 0.0;
    // Both coefficients are read from the *shader's* words, so a light that the
    // composite would treat as a point light (scale 0) cannot acquire a cone
    // here.
    let mut planner = crate::shadow::ShadowSpotLight::new(
        prism_math::Vec3::new(light.position[0], light.position[1], light.position[2]),
        prism_math::Vec3::new(light.direction[0], light.direction[1], light.direction[2]),
        light.spot_scale,
        light.spot_offset,
        light.range,
        // Rank by emitted power, like the area lights: a bright graphical spot
        // wins its layer over a dim one when the atlas runs out of slots.
        prism_math::Vec3::new(light.intensity[0], light.intensity[1], light.intensity[2]).length(),
    );
    if let Some(light) = planner.as_mut() {
        light.cast_shadows = cast_shadows;
    }
    planner.unwrap_or_else(crate::shadow::ShadowSpotLight::inactive)
}

/// Maps one composite punctual light into the shadow planner's point-light view.
///
/// Like [`shadow_spot_light_from`] this returns **one entry per punctual light**,
/// so the slice stays indexed by the composite's table index; a spot light takes
/// [`crate::shadow::ShadowPointLight::inactive`] and owns no face. The two slices
/// are therefore the same length and a light can own a cone layer and no cube, a
/// cube and no cone layer, or neither — never both.
///
/// A light with a cone is refused here rather than in the planner because the
/// cone is exactly what makes it a spot: `spot_scale != 0` is the same word the
/// shader's `shadow_spot_visibility` gates on (`intensity_spot_scale.w != 0`), so
/// the two paths cannot both claim one light.
fn shadow_point_light_from(
    light: &crate::lighting::LightingPunctualInput,
) -> crate::shadow::ShadowPointLight {
    if light.spot_scale != 0.0 || light.visibility <= 0.0 {
        return crate::shadow::ShadowPointLight::inactive();
    }
    let mut planner = crate::shadow::ShadowPointLight::new(
        prism_math::Vec3::new(light.position[0], light.position[1], light.position[2]),
        light.range,
        // Rank by emitted power like the spot and area paths: one cube is all the
        // reserve holds, so a bright lamp must win it over a dim one.
        prism_math::Vec3::new(light.intensity[0], light.intensity[1], light.intensity[2]).length(),
    );
    planner.cast_shadows = true;
    planner
}

/// Maps one composite area light into the shadow planner's view of it.
///
/// All three outlines fit one bounding sphere, and one perspective slab is
/// built around that sphere, so a capsule gets a real map instead of the scalar
/// visibility it used to keep.
///
/// **The capsule's map is an approximation.** A tube emits over the full 360°
/// around its axis, while one slab covers one 90° cone, so the constructor is
/// handed the hemisphere the map should cover — down for the usual horizontal
/// tube, sideways for a vertical one — and occlusion on the far side of the
/// tube does not reach this map. The transmission diagnostic is unaffected: it
/// counts samples that had no slot or fell outside the slab, not samples on the
/// far hemisphere.
fn shadow_area_light_from(
    light: &crate::lighting::LightingAreaInput,
) -> Option<crate::shadow::ShadowAreaLight> {
    let kind = light.shape_kind[0];
    let half_x = light.shape[0].max(0.0);
    let half_y = light.shape[1].max(0.0);
    let radiance = prism_math::Vec3::new(light.radiance[0], light.radiance[1], light.radiance[2]);
    // `origin` is the centre for a rect/disc and endpoint A for a capsule;
    // `vector_a` is the propagation direction for the first two and endpoint B
    // for the capsule.
    let center = prism_math::Vec3::new(light.origin[0], light.origin[1], light.origin[2]);
    let direction =
        prism_math::Vec3::new(light.vector_a[0], light.vector_a[1], light.vector_a[2]);
    let cast_shadows = light.shape_kind[1] != 0
        && (radiance.x > 0.0 || radiance.y > 0.0 || radiance.z > 0.0);
    // Rank by emitted power, so a big bright window wins its layer over a
    // small dim one when the atlas runs out. The measure is only a common
    // factor of every candidate's importance (and of the reference
    // quadrature's weights), so it never moves a visibility ratio.
    let power = radiance.length();
    match kind {
        0 => crate::shadow::ShadowAreaLight::rect(
            center,
            direction,
            [half_x, half_y],
            power * (4.0 * half_x * half_y),
            cast_shadows,
        ),
        1 => crate::shadow::ShadowAreaLight::disk(
            center,
            direction,
            // A disc carries one radius in `shape[0]`; the second semi-axis is
            // the same value, and `shape[1]` is unused for it.
            [half_x, half_x],
            power * (core::f32::consts::PI * half_x * half_x),
            cast_shadows,
        ),
        2 => {
            let axis = direction - center;
            let length = axis.length();
            let downward = prism_math::Vec3::new(0.0, -1.0, 0.0);
            // A tube with no direction of its own: aim the single map down, and
            // sideways when the tube itself is vertical (a parallel normal is
            // refused by the constructor).
            let normal = if length > 0.0 && axis.dot(downward).abs() > 0.999 * length {
                prism_math::Vec3::new(0.0, 0.0, -1.0)
            } else {
                downward
            };
            crate::shadow::ShadowAreaLight::capsule(
                center,
                direction,
                half_x,
                normal,
                // The tube's surface area, the same expression
                // `lighting_scene` uses for its power: `2πrL + 4πr²`.
                power
                    * (2.0 * core::f32::consts::PI * half_x * length
                        + 4.0 * core::f32::consts::PI * half_x * half_x),
                cast_shadows,
            )
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct CompositeTargetKey {
    position_x_view: TextureViewId,
    position_y_view: TextureViewId,
    position_z_view: TextureViewId,
    normal_view: TextureViewId,
    albedo_view: TextureViewId,
    surface_id_view: TextureViewId,
    surface_data_view: TextureViewId,
    sampled_material_a_view: TextureViewId,
    sampled_material_b_view: TextureViewId,
    sampled_material_c_view: TextureViewId,
    surface_identity_buffer: BufferId,
    hdr_target_view: TextureViewId,
    /// AOV plane stack bound at binding 8. Part of the identity so a target
    /// rendered once with and once without AOV never shares a bind group.
    aov_view: Option<TextureViewId>,
    /// Per-tile light list bound at binding 13. Part of the identity for the
    /// same reason as `aov_view`: the frame that culls binds the real tile
    /// texture, and every frame that does not must bind the 1x1 placeholder,
    /// so the two forms can never share a cached bind group.
    cull_view: Option<TextureViewId>,
    width: u32,
    height: u32,
}

impl CompositeTargetKey {
    /// Returns this key with the AOV plane stack attached.
    ///
    /// The plain [`From<&RenderTarget>`] conversion cannot see an AOV target
    /// (it is not part of [`RenderTarget`]), so the target pass stamps it.
    fn with_aov_view(self, aov_view: Option<TextureViewId>) -> Self {
        Self { aov_view, ..self }
    }

    /// Returns this key with the light-cull tile texture attached.
    fn with_light_cull_view(self, cull_view: Option<TextureViewId>) -> Self {
        Self { cull_view, ..self }
    }

    /// This key with every optional slot cleared, i.e. the target identity.
    ///
    /// Cache eviction matches on this form so one `evict_target` call drops the
    /// plain, AOV and culled bind groups of a target in one sweep.
    fn target_identity(self) -> Self {
        Self {
            aov_view: None,
            cull_view: None,
            ..self
        }
    }
}

impl From<&RenderTarget> for CompositeTargetKey {
    fn from(target: &RenderTarget) -> Self {
        Self {
            position_x_view: target.position_x_view(),
            position_y_view: target.position_y_view(),
            position_z_view: target.position_z_view(),
            normal_view: target.normal_view(),
            albedo_view: target.albedo_view(),
            surface_id_view: target.surface_id_view(),
            surface_data_view: target.surface_data_view(),
            sampled_material_a_view: target.surface_material_a_view(),
            sampled_material_b_view: target.surface_material_b_view(),
            sampled_material_c_view: target.surface_material_c_view(),
            surface_identity_buffer: target.surface_identity_buffer(),
            hdr_target_view: target.view(),
            aov_view: None,
            cull_view: None,
            width: target.viewport().extent().width,
            height: target.viewport().extent().height,
        }
    }
}

#[derive(Default)]
struct CompositeTargetCache {
    bundle: Option<Arc<LightingGpuBundle>>,
    device_generation: Option<u64>,
    device: Option<Arc<dyn RenderDevice + Send + Sync>>,
    groups: BTreeMap<CompositeTargetKey, BindGroupId>,
    // The per-view GI output is embedded in the static group, so the view key
    // is part of the cache identity: one view must never composite another
    // view's reservoir output.
    camera_groups:
        BTreeMap<(CompositeTargetKey, [u32; 3], Option<GiViewKey>), (BindGroupId, BufferId)>,
    /// Reflection revision the cached camera groups were built for; a change
    /// invalidates all of them because they embed cube views and the uniform.
    reflection_revision: Option<u64>,
    identity_groups: BTreeMap<
        (
            CompositeTargetKey,
            BufferId,
            BufferId,
            BufferId,
            BufferId,
            BufferId,
        ),
        BindGroupId,
    >,
    /// Per-target tile list and cull dispatch, keyed by the target identity.
    ///
    /// AOV and non-AOV variants of one target share it, exactly like the
    /// response buffer: the list is written by a pass that never reads the AOV
    /// planes, and both variants read the same tiles during one composite.
    light_cull: BTreeMap<CompositeTargetKey, LightCullTarget>,
    /// Per-target GI cell records, keyed by the target identity.
    ///
    /// Only populated on frames that admit cells, which is why the default path
    /// allocates no record buffer at all.
    gi_cells: BTreeMap<CompositeTargetKey, GiCellTarget>,
    material_buffers: Option<LightingCompositeMaterialBuffers>,
    material_resources: Option<LightingCompositeMaterialResourceIds>,
    material_group: Option<BindGroupId>,
    material_owner: Option<Arc<crate::material::NativeMaterialTextureBindingOwner>>,
    registered_pipeline: Option<RegisteredCompositePipeline>,
    /// AOV-writing twin of `registered_pipeline`, kept in its own slot because
    /// the plain variant folds every AOV store away: reusing it for a capture
    /// frame would leave the channel stack at zero.
    registered_pipeline_aov: Option<RegisteredCompositePipeline>,
}

/// One per-view GI output stream: the buffer the GI dispatch writes and the
/// composite reads, plus the group that binds it to the shared frame scene.
struct GiViewLane {
    output: prism_render_driver::BufferId,
    bind_group: prism_render_driver::BindGroupId,
    /// This view's GI history: one [`GI_HISTORY_SLOT_BYTES`] slot per surface.
    history: prism_render_driver::BufferId,
    /// Temporal blend group bound to `history` and `output`.
    blend_bind_group: prism_render_driver::BindGroupId,
    /// The epochs this lane's history was accumulated under.
    epochs: prism_render_architecture::history::HistoryEpochs,
    /// The blend shader version the history was accumulated with.
    shader_version: u32,
    /// The spatial filter's buffers and groups, allocated on the first frame that
    /// asks for them.
    ///
    /// `None` is the default path: a lane that never filters owns no scratch
    /// table and no extra parameters, so a frame with the filter off pays for the
    /// bundle's pipeline (created once, shared) and nothing else.
    denoise: Option<GiDenoiseLane>,
}

/// One view's spatial filter state: the scratch table it ping-pongs through and
/// three groups, one per à-trous level.
///
/// The three levels must not run from one group, because the group names an input
/// and an output and the ping-pong flips them; keeping one group per level means
/// the frame graph can dispatch them as three separate passes without rebinding.
struct GiDenoiseLane {
    /// The read/write partner of [`GiViewLane::output`].
    ///
    /// Full [`OUTPUT_BYTES`], not `cell_count * 16`: the result has to be
    /// publishable through the same `gi_layout` binding the composite reads, whose
    /// `min_binding_size` is the whole table.
    scratch: prism_render_driver::BufferId,
    /// One parameter record per level (grid, stride and gates).
    params: [prism_render_driver::BufferId; GI_DENOISE_LEVELS],
    /// Level groups, in dispatch order.
    groups: [prism_render_driver::BindGroupId; GI_DENOISE_LEVELS],
    /// The grid and stride the parameters were written for.
    ///
    /// `None` until the first write; a frame that plans a different grid rewrites
    /// all three records before dispatching, so a stale record can never outlive
    /// the frame that made it.
    grid: Option<GiCellGrid>,
}

/// Per-view GI output lanes, owned per device and per lighting bundle.
#[derive(Default)]
struct GiViewLaneCache {
    bundle: Option<Arc<LightingGpuBundle>>,
    device_generation: Option<u64>,
    device: Option<Arc<dyn RenderDevice + Send + Sync>>,
    lanes: BTreeMap<GiViewKey, GiViewLane>,
}

/// Builds the tile list storage texture and the cull bind group for one target.
///
/// The texture is `LIGHT_CULL_TEX_WIDTH` wide and as tall as the frame's tile
/// list needs. The width is a fixed constant rather than `words` so the shader's
/// flat-texel mapping (`word % LIGHT_CULL_TEX_WIDTH`) is exact for every extent,
/// including small windows that need a single row.
fn create_light_cull_target<D: RenderDevice>(
    device: &D,
    bundle: &LightingGpuBundle,
    key: CompositeTargetKey,
) -> LightCullTarget {
    let tiles_x = LightCullTarget::tiles_for(key.width);
    let tiles_y = LightCullTarget::tiles_for(key.height);
    let tile_count = tiles_x * tiles_y;
    let words = tile_count * LIGHT_CULL_TILE_STRIDE;
    let texture_width = LIGHT_CULL_TEX_WIDTH;
    let texture_height = words.div_ceil(texture_width).max(1);
    let tiles = device.create_texture(&TextureDescriptor {
        label: Some("lighting-light-cull-tiles".into()),
        size: Extent3d::new_2d(texture_width, texture_height),
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: LIGHT_CULL_TILE_FORMAT,
        usage: TextureUsages::STORAGE_BINDING,
    });
    let tiles_view = device.create_texture_view(tiles, &TextureViewDescriptor::default());
    let overflow = device.create_buffer(&BufferDescriptor::new(
        LIGHT_CULL_OVERFLOW_BYTES,
        BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
    ));
    let bind_group = device.create_bind_group(&BindGroupDescriptor {
        label: Some("lighting-light-cull-bind-group".into()),
        layout: Some(bundle.light_cull_layout),
        entries: vec![
            buffer_binding(0, bundle.params, PARAM_BYTES),
            buffer_binding(1, bundle.lights, LIGHT_TABLES_BYTES),
            BindGroupEntry {
                binding: 2,
                resource: BindingResource::TextureView(key.position_x_view),
            },
            BindGroupEntry {
                binding: 3,
                resource: BindingResource::TextureView(key.position_y_view),
            },
            BindGroupEntry {
                binding: 4,
                resource: BindingResource::TextureView(key.position_z_view),
            },
            BindGroupEntry {
                binding: 5,
                resource: BindingResource::TextureView(key.normal_view),
            },
            BindGroupEntry {
                binding: 6,
                resource: BindingResource::TextureView(tiles_view),
            },
            buffer_binding(7, overflow, LIGHT_CULL_OVERFLOW_BYTES),
        ],
    });
    LightCullTarget {
        pipeline: bundle.light_cull_pipeline,
        bind_group,
        tiles,
        tiles_view,
        overflow,
        texture_width,
        texture_height,
        tiles_x,
        tiles_y,
        tile_count,
        cap: LIGHT_CULL_TOKEN_CAP,
    }
}

/// One target's GI cell records and the bind group that writes them.
///
/// Like [`LightCullTarget`] this is per target rather than per frame, because the
/// records live in the target's own GBuffer planes and a second target would
/// otherwise read the first target's surfaces. The buffer is allocated on first
/// use, so a frame that admits no cell allocates nothing.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GiCellTarget {
    /// Cell-build pipeline, created once per lighting bundle.
    pub(crate) pipeline: prism_render_driver::ComputePipelineId,
    /// Group-0 bind group: params, light tables, six GBuffer planes, records.
    pub(crate) bind_group: prism_render_driver::BindGroupId,
    /// `GI_CELL_RECORD_WORDS` `vec4<f32>` per cell.
    pub(crate) cells: prism_render_driver::BufferId,
    /// The grid these records were sized for.
    pub(crate) grid: GiCellGrid,
    /// Bytes of [`Self::cells`].
    pub(crate) bytes: u64,
    /// Workgroup counts of the dispatch (`z` is always `1`).
    pub(crate) dispatch: [u32; 3],
}

/// Builds the cell-record buffer and the build bind group for one target.
///
/// The buffer is `STORAGE | COPY_DST | COPY_SRC`: the pass writes it, a host may
/// clear it before a dispatch (a refused grid must not replay last frame's
/// records), and the readback copy needs it as a source.
fn create_gi_cell_target<D: RenderDevice>(
    device: &D,
    bundle: &LightingGpuBundle,
    key: CompositeTargetKey,
    grid: GiCellGrid,
) -> GiCellTarget {
    let bytes = gi_cell_bytes(grid);
    let cells = device.create_buffer(&BufferDescriptor::new(
        bytes,
        BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
    ));
    let bind_group = device.create_bind_group(&BindGroupDescriptor {
        label: Some("lighting-gi-cell-build-bind-group".into()),
        layout: Some(bundle.gi_cell_layout),
        entries: vec![
            buffer_binding(0, bundle.params, PARAM_BYTES),
            buffer_binding(1, bundle.lights, LIGHT_TABLES_BYTES),
            BindGroupEntry {
                binding: 2,
                resource: BindingResource::TextureView(key.position_x_view),
            },
            BindGroupEntry {
                binding: 3,
                resource: BindingResource::TextureView(key.position_y_view),
            },
            BindGroupEntry {
                binding: 4,
                resource: BindingResource::TextureView(key.position_z_view),
            },
            BindGroupEntry {
                binding: 5,
                resource: BindingResource::TextureView(key.normal_view),
            },
            BindGroupEntry {
                binding: 6,
                resource: BindingResource::TextureView(key.albedo_view),
            },
            BindGroupEntry {
                binding: 7,
                resource: BindingResource::TextureView(key.surface_id_view),
            },
            buffer_binding(8, cells, bytes),
        ],
    });
    GiCellTarget {
        pipeline: bundle.gi_cell_pipeline,
        bind_group,
        cells,
        grid,
        bytes,
        dispatch: [grid.cell_count.div_ceil(GI_CELL_WORKGROUP_X), 1, 1],
    }
}

struct RegisteredCompositePipeline {
    source: Arc<str>,
    shader: ShaderModuleId,
    pipeline: prism_render_driver::ComputePipelineId,
}

impl CompositeTargetCache {
    fn retire_registered_pipeline<Q: FrameSync>(&mut self, queue: &Q, aov: bool) {
        let slot = if aov {
            &mut self.registered_pipeline_aov
        } else {
            &mut self.registered_pipeline
        };
        let Some(pipeline) = slot.take() else {
            return;
        };
        let Some(device) = self.device.as_ref().map(Arc::clone) else {
            return;
        };
        queue.on_submitted_work_done(Box::new(move || {
            device.destroy_compute_pipeline(pipeline.pipeline);
            device.destroy_shader_module(pipeline.shader);
        }));
    }

    fn evict(
        &mut self,
        key: CompositeTargetKey,
        device: &Arc<dyn RenderDevice + Send + Sync>,
        generation: u64,
    ) {
        // Resource IDs and generation counters are local to a device. Two
        // independent runtimes may produce identical values for both.
        if self.device_generation != Some(generation)
            || !self
                .device
                .as_ref()
                .is_some_and(|owner| Arc::ptr_eq(owner, device))
        {
            return;
        }
        // A target may have been composited both with and without an AOV plane
        // stack, so drop every group keyed by this target, not only the plain
        // one the caller passes in.
        let group_keys = self
            .groups
            .keys()
            .copied()
            .filter(|target_key| target_key.target_identity() == key)
            .collect::<Vec<_>>();
        for group_key in group_keys {
            if let Some(group) = self.groups.remove(&group_key) {
                device.destroy_bind_group(group);
            }
        }
        if let Some(cull) = self.light_cull.remove(&key.target_identity()) {
            device.destroy_bind_group(cull.bind_group);
            device.destroy_texture(cull.tiles);
        }
        if let Some(cells) = self.gi_cells.remove(&key.target_identity()) {
            device.destroy_bind_group(cells.bind_group);
            device.destroy_buffer(cells.cells);
        }
        let camera_keys = self
            .camera_groups
            .keys()
            .copied()
            .filter(|(target_key, _, _)| *target_key == key)
            .collect::<Vec<_>>();
        for camera_key in camera_keys {
            if let Some((group, buffer)) = self.camera_groups.remove(&camera_key) {
                device.destroy_bind_group(group);
                device.destroy_buffer(buffer);
            }
        }
        let identity_keys = self
            .identity_groups
            .keys()
            .copied()
            .filter(|(target_key, _, _, _, _, _)| *target_key == key)
            .collect::<Vec<_>>();
        for identity_key in identity_keys {
            if let Some(group) = self.identity_groups.remove(&identity_key) {
                device.destroy_bind_group(group);
            }
        }
    }

    fn clear(&mut self) {
        if let Some(device) = &self.device {
            for group in self.groups.values().copied() {
                device.destroy_bind_group(group);
            }
            for (group, buffer) in self.camera_groups.values().copied() {
                device.destroy_bind_group(group);
                device.destroy_buffer(buffer);
            }
            for group in self.identity_groups.values().copied() {
                device.destroy_bind_group(group);
            }
            for cull in self.light_cull.values().copied() {
                device.destroy_bind_group(cull.bind_group);
                device.destroy_texture(cull.tiles);
            }
            for cells in self.gi_cells.values().copied() {
                device.destroy_bind_group(cells.bind_group);
                device.destroy_buffer(cells.cells);
            }
            if let Some(group) = self.material_group.take() {
                device.destroy_bind_group(group);
            }
            if let Some(pipeline) = self
                .registered_pipeline
                .take()
                .or_else(|| self.registered_pipeline_aov.take())
            {
                device.destroy_compute_pipeline(pipeline.pipeline);
                device.destroy_shader_module(pipeline.shader);
            }
        } else {
            self.material_group = None;
            self.registered_pipeline = None;
            self.registered_pipeline_aov = None;
        }
        self.groups.clear();
        self.camera_groups.clear();
        self.identity_groups.clear();
        self.light_cull.clear();
        self.gi_cells.clear();
        self.material_buffers = None;
        self.material_resources = None;
        self.material_owner = None;
        self.bundle = None;
        self.device_generation = None;
        self.device = None;
    }
}

fn ensure_registered_composite_pipeline<D, Q>(
    cache: &mut CompositeTargetCache,
    device: &D,
    queue: &Q,
    pass: LightingGpuPass,
    response_link: &str,
    aov: bool,
) -> prism_render_driver::ComputePipelineId
where
    D: RenderDevice,
    Q: FrameSync,
{
    let slot = if aov {
        &cache.registered_pipeline_aov
    } else {
        &cache.registered_pipeline
    };
    if let Some(existing) = slot
        .as_ref()
        .filter(|existing| existing.source.as_ref() == response_link)
    {
        return existing.pipeline;
    }

    cache.retire_registered_pipeline(queue, aov);
    let shader_source =
        native_registered_shader_source(response_link, pass.composite_material_bindless, aov);
    let shader = device.create_shader_module(&ShaderModuleDescriptor {
        label: Some("lighting-composite-registered-shader".into()),
        source: ShaderSource::Wgsl(Cow::Owned(shader_source)),
    });
    let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some("lighting-composite-registered-compute".into()),
        layout: Some(pass.composite_pipeline_layout),
        module: shader,
        entry_point: "main".into(),
    });
    let registered = RegisteredCompositePipeline {
        source: Arc::<str>::from(response_link),
        shader,
        pipeline,
    };
    if aov {
        cache.registered_pipeline_aov = Some(registered);
    } else {
        cache.registered_pipeline = Some(registered);
    }
    pipeline
}

impl Drop for CompositeTargetCache {
    fn drop(&mut self) {
        self.clear();
    }
}

#[cfg(test)]
#[path = "lighting_target_cache_tests.rs"]
mod target_cache_tests;

#[derive(Default)]
struct PreparedLightingFrame {
    // Cleared before validation, without changing the last published counts.
    // Holding this lock across prepare also prevents pass from observing a
    // mixture of the previous frame's counts and the current frame's writes.
    bundle: Option<Arc<LightingGpuBundle>>,
    surface_count: u32,
    candidate_rays_per_surface: u32,
    candidate_source: GiCandidateSource,
    execution_flags: u32,
    /// Punctual lights in the published table. The light-cull pass is gated on
    /// this and [`Self::area_count`]: at or below [`LIGHT_CULL_TOKEN_CAP`] every
    /// tile would list every light anyway, so the frame keeps the untouched full
    /// loops and stays bit-identical.
    punctual_count: u32,
    /// Area lights in the published table; they share the punctual token budget.
    area_count: u32,
    /// The admitted cell grid, when this frame published cell receivers.
    ///
    /// The target pass reads it to decide whether the frame records a
    /// `prism-lighting-gi-cell-build` dispatch; `None` is the material frame and
    /// records no such pass.
    gi_cells: Option<GiCellGrid>,
    /// Whether this frame admitted the optional à-trous denoise.
    ///
    /// Denoise is layered on top of the cell grid and only meaningful with one:
    /// the pass filters *cell* radiance, so a material frame that turns the
    /// switch on still records nothing. The target pass reads this to decide
    /// whether to resolve the three level dispatches for a view; frame recording
    /// then either runs all three or none, never a partial chain.
    gi_denoise: bool,
}

#[derive(Default)]
struct RadianceUploadCache {
    bundle: Option<Arc<LightingGpuBundle>>,
    bvh: Option<Arc<prism_render_architecture::ray_scene::GpuBvhBuffers>>,
    packed: Option<Arc<[[f32; 4]]>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct LightUploadToken(u64);

#[derive(Clone, Debug)]
struct PendingLightUpload {
    token: LightUploadToken,
    expected_submission: SubmissionProof,
    directional: UploadPlan,
    punctual: UploadPlan,
    area: UploadPlan,
}

#[derive(Default)]
struct LightUploadCache {
    bundle: Option<Arc<LightingGpuBundle>>,
    directionals: IncrementalGpuTable<LightingDirectionalInput>,
    punctuals: IncrementalGpuTable<LightingPunctualInput>,
    areas: IncrementalGpuTable<LightingAreaInput>,
    directional_slots: BTreeMap<LightSceneHandle, GpuTableHandle>,
    punctual_slots: BTreeMap<LightSceneHandle, GpuTableHandle>,
    area_slots: BTreeMap<LightSceneHandle, GpuTableHandle>,
    next_upload_token: u64,
    pending: Option<PendingLightUpload>,
}

pub(crate) const fn lighting_submission_domain(device_generation: u64) -> GpuSubmissionDomain {
    GpuSubmissionDomain::new(device_generation, LIGHTING_QUEUE_DOMAIN)
}

/// A frame could not prepare a valid lighting upload. No queue writes or new
/// counts are published on error, and `pass` remains unavailable until retry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LightingGpuPrepareError {
    /// The frame-level NPR controls cannot be represented by the native ABI.
    InvalidStylizedParams,
    /// Surface samples exceed the persistent GPU allocation.
    SurfaceCapacityExceeded { requested: usize, capacity: usize },
    /// Host batches must be one-to-one with surface samples.
    HostCandidateBatchCountMismatch { surfaces: usize, batches: usize },
    /// A host batch exceeds the candidate allocation for one surface.
    HostCandidateCapacityExceeded {
        surface_index: usize,
        requested: usize,
        capacity: usize,
    },
    /// Software tracing requires between one and `capacity` rays per surface.
    SoftwareRayCapacityExceeded { requested: u32, capacity: u32 },
    /// The selected trace input could not be packed into a valid radiance table.
    TracePreparation(TracePreparationError),
    /// The packed radiance table exceeds the resident allocation (in records).
    RadianceCapacityExceeded { requested: usize, capacity: usize },
    /// The light ABI payload and its canonical identities were misaligned.
    IdentityPayloadMismatch,
    /// The per-surface material mapping is not aligned with the GI surface
    /// table, so a material slot cannot be resolved to a lighting surface.
    SurfaceMaterialMappingCountMismatch { surfaces: usize, mappings: usize },
    /// A surface mapping used the invalid material sentinel.
    InvalidSurfaceMaterialMapping {
        surface_index: usize,
        material_index: u32,
    },
    /// One material slot mapped to more than one lighting surface. Choosing
    /// one would make the result depend on ordering, so preparation rejects it.
    DuplicateSurfaceMaterialMapping { material_index: u32 },
    /// A rare capacity-pressure compaction could not drain the queue safely.
    QueueCompletionUnconfirmed,
}

struct StagedLightingInputs {
    surfaces: Vec<GpuLightingSurface>,
    material_lighting_surfaces: Vec<GpuMaterialLightingSurface>,
    candidates: Vec<LightingGiCandidateInput>,
    radiance: Option<Arc<[[f32; 4]]>>,
    rays_per_surface: u32,
}

fn lighting_execution_flags(plan: &LightingPlan) -> u32 {
    u32::from(plan.recipes.contains(&RecipeId::SpecializedDeterministic))
        | (u32::from(plan.recipes.contains(&RecipeId::WorldRestir)) << 1)
}

/// Whether this frame dispatches the light-cull pass.
///
/// Two conditions, and the second is the acceptance contract: at or below
/// [`LIGHT_CULL_TOKEN_CAP`] punctual lights a 64-entry tile list is provably
/// lossless but still costs a dispatch, a read and an indirection per pixel, so
/// the frame keeps the untouched full loop instead — same shader, same light
/// order, same `to_bits()` output. The direct lane must also be running;
/// without it the composite never enters a punctual loop and the list would be
/// dead work.
///
/// The decision is published to the shader in `params.cull.x` by the same
/// caller that writes `params.counts`, so the composite and the dispatcher can
/// never disagree.
///
/// Punctual and area lights share one token budget, so the gate is their sum.
/// Directional lights are excluded: they never take a token, so they can never
/// push a tile into overflow.
pub(crate) fn light_cull_active(
    execution_flags: u32,
    punctual_count: u32,
    area_count: u32,
) -> bool {
    const DIRECT_LANE: u32 = 1;
    execution_flags & DIRECT_LANE != 0
        && punctual_count.saturating_add(area_count) > LIGHT_CULL_TOKEN_CAP
}

fn validate_radiance_capacity(
    requested: usize,
    capacity: usize,
) -> Result<(), LightingGpuPrepareError> {
    if requested > capacity {
        return Err(LightingGpuPrepareError::RadianceCapacityExceeded {
            requested,
            capacity,
        });
    }
    Ok(())
}

// Stage every bounded payload before touching light-table state or the queue.
// The explicit radiance capacity also allows small boundary tests without
// allocating a multi-million-triangle scene.
fn stage_lighting_inputs(
    plan: &LightingPlan,
    inputs: &ExtractedLightingInputs,
    cells: Option<&GiCellSurfaces>,
    radiance_capacity: usize,
) -> Result<StagedLightingInputs, LightingGpuPrepareError> {
    // Cell receivers are sized by the cell capacity, material receivers by the
    // material capacity: a frame that publishes cells must not be refused by
    // the per-material bound, and a frame that does not must keep exactly the
    // bound it had before cells existed.
    let (surface_samples, capacity) = match cells {
        Some(cells) => (&cells.surfaces[..], MAX_GI_SURFACES),
        None => (&inputs.surfaces[..], MAX_LIGHTING_SURFACES),
    };
    let surface_count = surface_samples.len();
    if surface_count > capacity {
        return Err(LightingGpuPrepareError::SurfaceCapacityExceeded {
            requested: surface_count,
            capacity,
        });
    }
    // A cell receiver is resolved by its grid slot, not through the material
    // table, so cell frames publish whatever mapping the frame still carries and
    // never fail on a count they cannot satisfy.
    let mapping = match cells {
        Some(_) => &[][..],
        None => &inputs.surface_material_indices[..],
    };
    if !mapping.is_empty() && mapping.len() != surface_count {
        return Err(
            LightingGpuPrepareError::SurfaceMaterialMappingCountMismatch {
                surfaces: surface_count,
                mappings: mapping.len(),
            },
        );
    }
    let mapping_required = plan.candidate_source != GiCandidateSource::Disabled
        && plan.recipes.contains(&RecipeId::WorldRestir)
        && surface_count != 0
        && cells.is_none();
    if mapping_required && mapping.len() != surface_count {
        return Err(
            LightingGpuPrepareError::SurfaceMaterialMappingCountMismatch {
                surfaces: surface_count,
                mappings: mapping.len(),
            },
        );
    }
    let mut material_lighting_surfaces = mapping
        .iter()
        .copied()
        .enumerate()
        .map(|(lighting_surface_index, material_index)| {
            if material_index == INVALID_LIGHTING_SURFACE_INDEX {
                return Err(LightingGpuPrepareError::InvalidSurfaceMaterialMapping {
                    surface_index: lighting_surface_index,
                    material_index,
                });
            }
            Ok(GpuMaterialLightingSurface {
                material_index,
                lighting_surface_index: lighting_surface_index as u32,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    material_lighting_surfaces.sort_unstable_by_key(|entry| entry.material_index);
    for pair in material_lighting_surfaces.windows(2) {
        if pair[0].material_index == pair[1].material_index {
            return Err(LightingGpuPrepareError::DuplicateSurfaceMaterialMapping {
                material_index: pair[0].material_index,
            });
        }
    }
    let trace = if plan.candidate_source == GiCandidateSource::SoftwareBvhGpu {
        let trace =
            inputs
                .trace_scene
                .as_ref()
                .ok_or(LightingGpuPrepareError::TracePreparation(
                    TracePreparationError::NoScene,
                ))?;
        if trace.rays_per_surface == 0 || trace.rays_per_surface > GI_CANDIDATES_PER_SURFACE as u32
        {
            return Err(LightingGpuPrepareError::SoftwareRayCapacityExceeded {
                requested: trace.rays_per_surface,
                capacity: GI_CANDIDATES_PER_SURFACE as u32,
            });
        }
        if trace.surface_ids.len() != surface_count {
            return Err(LightingGpuPrepareError::TracePreparation(
                TracePreparationError::SurfaceIdCountMismatch {
                    surfaces: surface_count,
                    ids: trace.surface_ids.len(),
                },
            ));
        }
        Some(trace)
    } else {
        None
    };
    if plan.candidate_source == GiCandidateSource::HostProvided {
        if inputs.gi_candidates.len() != surface_count {
            return Err(LightingGpuPrepareError::HostCandidateBatchCountMismatch {
                surfaces: surface_count,
                batches: inputs.gi_candidates.len(),
            });
        }
        for (surface_index, candidates) in inputs.gi_candidates.iter().enumerate() {
            if candidates.len() > GI_CANDIDATES_PER_SURFACE {
                return Err(LightingGpuPrepareError::HostCandidateCapacityExceeded {
                    surface_index,
                    requested: candidates.len(),
                    capacity: GI_CANDIDATES_PER_SURFACE,
                });
            }
        }
    }
    let radiance = trace
        .map(|trace| trace.packed_outgoing_radiance())
        .transpose()
        .map_err(LightingGpuPrepareError::TracePreparation)?;
    if let Some(packed) = &radiance {
        validate_radiance_capacity(packed.len(), radiance_capacity)?;
    }
    let rays_per_surface = trace.map_or(0, |trace| trace.rays_per_surface);
    // One candidate run per receiver. The material path reserves the whole
    // 64-candidate block per surface; the cell path reserves the cell ray budget
    // so the table keeps exactly `MAX_HOST_TRACE_RAYS` runs (16 384 x 4) instead
    // of 16 384 x 64, which would be an 59 MiB write into a 4 MiB table.
    let candidate_stride = match cells {
        Some(_) => GI_MAX_RAYS_PER_CELL as usize,
        None => GI_CANDIDATES_PER_SURFACE,
    };
    debug_assert!(
        surface_count.saturating_mul(candidate_stride) <= MAX_HOST_TRACE_RAYS,
        "the published receivers must fit the candidate table",
    );
    let mut candidates = Vec::new();
    let surfaces = surface_samples
        .iter()
        .enumerate()
        .map(|(surface_index, surface)| {
            let candidate_start = surface_index * candidate_stride;
            let candidate_count = match plan.candidate_source {
                GiCandidateSource::HostProvided => {
                    let batch = &inputs.gi_candidates[surface_index];
                    candidates.extend_from_slice(batch);
                    candidates.resize(
                        candidate_start + candidate_stride,
                        LightingGiCandidateInput::default(),
                    );
                    batch.len() as u32
                }
                GiCandidateSource::SoftwareBvhGpu => rays_per_surface,
                GiCandidateSource::Disabled => 0,
            };
            let stable_id = trace.map_or(0, |trace| trace.surface_ids[surface_index]);
            GpuLightingSurface {
                position: [
                    surface.position[0],
                    surface.position[1],
                    surface.position[2],
                    0.0,
                ],
                normal: [surface.normal[0], surface.normal[1], surface.normal[2], 0.0],
                albedo: [surface.albedo[0], surface.albedo[1], surface.albedo[2], 0.0],
                ambient: [
                    surface.ambient[0],
                    surface.ambient[1],
                    surface.ambient[2],
                    0.0,
                ],
                candidate_range: [
                    candidate_start as u32,
                    candidate_count,
                    stable_id as u32,
                    (stable_id >> 32) as u32,
                ],
            }
        })
        .collect();
    Ok(StagedLightingInputs {
        surfaces,
        material_lighting_surfaces,
        candidates,
        radiance,
        rays_per_surface,
    })
}

impl<I> LightingGpuState<I>
where
    I: prism_render_driver::Instance + 'static,
{
    /// Publishes the exact material resource lease selected for the next
    /// target pass. The lease owner itself is retained by the frame bundle;
    /// this cache carries only IDs and generation proofs.
    pub(crate) fn set_composite_material_resources(
        &self,
        resources: Option<LightingCompositeMaterialResourceIds>,
    ) {
        *self
            .composite_material_resources
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = resources;
    }

    /// Retains the direct texture-array owner for every in-flight composite
    /// bind group. Replacing the published material heap cannot destroy an
    /// array that a submitted frame still references.
    pub(crate) fn set_composite_texture_owner(
        &self,
        owner: Option<Arc<crate::material::NativeMaterialTextureBindingOwner>>,
    ) {
        *self
            .composite_texture_owner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = owner;
    }

    /// Returns the shared directional-cascade shadow resources.
    ///
    /// The frame graph borrows these to insert the caster passes; they are the
    /// same objects `target_pass` plans and binds, so caster and composite can
    /// never disagree about which layers exist.
    #[must_use]
    pub(crate) const fn shadow(&self) -> &crate::shadow::ShadowGpuResources {
        &self.shadow
    }

    /// Installs (or clears) the baked environment the composite reflection lane
    /// samples.
    ///
    /// `None` reverts to the absent uniform, so the lane contributes exactly
    /// zero and the frame is bit-identical to one wired before reflection
    /// existed. The upload happens lazily on the next target pass, where the
    /// bundle's textures are known; this call only validates the bake geometry
    /// and publishes the revision.
    ///
    /// # Errors
    ///
    /// Returns [`crate::reflection::bake::EnvironmentBakeError`] when the bake
    /// does not match the production `128`/`8`/`16`/`32` allocation. The
    /// previous environment stays resident, the next frame reports
    /// [`crate::reflection::resources::ReflectionFallback::GeometryMismatch`],
    /// and the reflection lane keeps the old radiance instead of sampling a
    /// resized cube.
    pub fn set_environment(
        &self,
        environment: Option<crate::reflection::bake::BakedEnvironment>,
    ) -> Result<(), crate::reflection::bake::EnvironmentBakeError> {
        self.reflection.set_environment(environment)
    }

    /// Snapshot of the reflection lane for logs and acceptance output.
    #[must_use]
    pub fn reflection_diagnostics(&self) -> crate::reflection::resources::ReflectionDiagnostics {
        self.reflection.diagnostics()
    }

    /// Creates the initial resource bundle and registers its replay recipe.
    pub fn new(
        runtime: &mut RenderRuntime<I>,
    ) -> Result<Self, prism_render_runtime::ReplayFailure> {
        Self::new_with_quality(runtime, ShadingQuality::High)
    }

    /// Creates the lighting bundle with the native composite's initial
    /// expensive-lobe quality policy. The policy is part of the replay recipe
    /// so device replacement recreates both the buffer and its initial upload.
    pub fn new_with_quality(
        runtime: &mut RenderRuntime<I>,
        shading_quality: ShadingQuality,
    ) -> Result<Self, prism_render_runtime::ReplayFailure> {
        Self::new_with_options(runtime, shading_quality, false)
    }

    /// Creates the lighting bundle for frames that export AOV channels.
    ///
    /// Builds both composite variants: the shipped one, and the variant whose
    /// shader also writes [`crate::aov::AovChannel`] planes to the stack bound
    /// at group 1 binding 8. Everything else — the layouts, the bind groups, and
    /// the production pipeline — is identical to [`Self::new`], so a caller
    /// that never attaches an AOV target renders exactly what it renders today.
    /// The flag lives in the replay recipe, so a device replacement rebuilds the
    /// same pair of pipelines.
    pub fn new_with_aov(
        runtime: &mut RenderRuntime<I>,
    ) -> Result<Self, prism_render_runtime::ReplayFailure> {
        Self::new_with_aov_with_quality(runtime, ShadingQuality::High)
    }

    /// Creates the lighting bundle for frames that export AOV channels at an
    /// explicit expensive-lobe quality policy.
    ///
    /// [`Self::new_with_aov`] pins [`ShadingQuality::High`]; a caller that
    /// configures a different quality would otherwise silently lose it as soon
    /// as it enables capture. Both the quality and the AOV flag live in the
    /// replay recipe, so device replacement rebuilds the same pair of pipelines.
    pub fn new_with_aov_with_quality(
        runtime: &mut RenderRuntime<I>,
        shading_quality: ShadingQuality,
    ) -> Result<Self, prism_render_runtime::ReplayFailure> {
        Self::new_with_options(runtime, shading_quality, true)
    }

    fn new_with_options(
        runtime: &mut RenderRuntime<I>,
        shading_quality: ShadingQuality,
        aov: bool,
    ) -> Result<Self, prism_render_runtime::ReplayFailure> {
        let bundle = runtime.register_replay("lighting-kernels", move |device, queue| {
            Ok(build_bundle(device, queue, shading_quality, aov))
        })?;
        Ok(Self {
            bundle,
            prepared: Mutex::new(PreparedLightingFrame::default()),
            radiance_upload: Mutex::new(RadianceUploadCache::default()),
            light_upload: Mutex::new(LightUploadCache::default()),
            composite_targets: Mutex::new(CompositeTargetCache::default()),
            view_lanes: Mutex::new(GiViewLaneCache::default()),
            composite_material_resources: Mutex::new(None),
            composite_texture_owner: Mutex::new(None),
            shadow: crate::shadow::ShadowGpuResources::new(),
            shadow_inputs: Mutex::new(ShadowPlannerInputs::default()),
            reflection: crate::reflection::resources::ReflectionGpuState::new(),
            light_cull_overflow: Mutex::new(LightCullOverflowState::default()),
            gi_cell_readback: Mutex::new(GiCellReadbackState::default()),
            marker: core::marker::PhantomData,
        })
    }

    /// Uploads the current immutable lighting snapshot before dispatch.
    pub fn prepare(
        &self,
        plan: &LightingPlan,
        inputs: &ExtractedLightingInputs,
        frame_index: u64,
        runtime: &RenderRuntime<I>,
    ) -> Result<(), LightingGpuPrepareError>
    where
        I::Queue: FrameSync,
    {
        self.prepare_with_gi_cells(plan, inputs, None, false, frame_index, runtime)
    }

    /// Uploads a frame whose GI receivers are screen cells.
    ///
    /// `cells` is the previous frame's completed cell reading, rebuilt against
    /// this frame's extent. Passing `None` — or a set the frame cannot admit —
    /// leaves `params.gi.z == 0` and publishes the material table exactly as
    /// [`Self::prepare`] does, so the cell path can never change a frame that
    /// did not opt in.
    pub(crate) fn prepare_with_gi_cells(
        &self,
        plan: &LightingPlan,
        inputs: &ExtractedLightingInputs,
        cells: Option<&GiCellSurfaces>,
        denoise: bool,
        frame_index: u64,
        runtime: &RenderRuntime<I>,
    ) -> Result<(), LightingGpuPrepareError>
    where
        I::Queue: FrameSync,
    {
        // Cells are only a receiver set when this frame also traces: the cell
        // identity rides the trace's `surface_ids`, and a frame without a trace
        // has nowhere to carry it.
        let cells =
            cells.filter(|cells| plan.candidate_source == GiCandidateSource::SoftwareBvhGpu);
        let mut prepared = self
            .prepared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // The published prefix of the *previous* frame, read before it is
        // overwritten: shrinking the set must clear the slots the old frame
        // published, or a readback would find last frame's radiance where this
        // frame has no cell.
        let previous_surface_count = prepared.surface_count;
        prepared.bundle = None;
        // Counters are collected by the target passes of the frame that is
        // starting. A frame that failed before submission must not leave its
        // counters queued for a later frame's reading.
        self.light_cull_overflow
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .buffers
            .clear();
        // Same rule for the cell records: a frame that failed before submission
        // must not leave its cell buffers queued for a later frame's reading.
        self.gi_cell_readback
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .targets
            .clear();
        if !inputs.stylized.is_valid() {
            return Err(LightingGpuPrepareError::InvalidStylizedParams);
        }
        let staged = stage_lighting_inputs(
            plan,
            inputs,
            cells,
            TRACE_RADIANCE_BYTES as usize / core::mem::size_of::<[f32; 4]>(),
        )?;
        let bundle = self.bundle.current();
        // This is the final fallible operation. It validates all three light
        // tables before issuing their writes; no payload writes precede it.
        let (directional_count, punctual_count, area_count) =
            self.prepare_light_tables(runtime, &bundle, inputs)?;
        let queue = runtime.queue();
        if let Some(packed) = &staged.radiance {
            let trace = inputs.trace_scene.as_ref().expect("staged trace scene");
            let mut cache = self
                .radiance_upload
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let unchanged = cache
                .bundle
                .as_ref()
                .is_some_and(|cached| Arc::ptr_eq(cached, &bundle))
                && cache
                    .bvh
                    .as_ref()
                    .is_some_and(|bvh| Arc::ptr_eq(bvh, &trace.bvh))
                && cache
                    .packed
                    .as_ref()
                    .is_some_and(|table| Arc::ptr_eq(table, packed));
            if !unchanged {
                queue.write_buffer(bundle.radiance, 0, cast_slice(packed));
                cache.bvh = Some(Arc::clone(&trace.bvh));
                cache.bundle = Some(Arc::clone(&bundle));
                cache.packed = Some(Arc::clone(packed));
            }
        }
        let surface_count = staged.surfaces.len() as u32;
        let execution_flags = lighting_execution_flags(plan);
        // The tile list only pays off once a tile cannot list every ranged
        // light. Below the cap the composite's per-pixel loops and the tile loops
        // would visit the same lights in the same order, so the frame keeps the
        // untouched loops, dispatches no cull pass and stays bit-identical.
        let light_cull =
            light_cull_active(execution_flags, punctual_count as u32, area_count as u32);
        // Plan the GI screen-cell grid from the frame extent the graph resolves
        // against. The grid is published but not admitted: `gi.z` stays `0`, so
        // every pixel keeps its per-material GI slot exactly as before. Admission
        // is P2's step, and it is one word precisely so that publishing the grid
        // cannot move a pixel on its own.
        let gi_cells = cells.map_or_else(
            || GiCellGrid::for_extent(runtime.extent().width, runtime.extent().height),
            |cells| cells.grid,
        );
        // The admission word is the number of published cell receivers, which is
        // the grid's own cell count: slot `i` is cell `i`. `0` keeps the
        // per-material route.
        let admitted_cells = cells.map_or(0, |cells| cells.surfaces.len() as u32);
        let params = GpuLightingParams {
            counts: [
                surface_count,
                directional_count as u32,
                punctual_count as u32,
                staged.rays_per_surface,
            ],
            flags: [
                execution_flags,
                area_count as u32,
                frame_index as u32,
                staged
                    .radiance
                    .as_ref()
                    .map_or(0, |packed| packed.len() as u32),
            ],
            stylized: inputs.stylized,
            gi: [
                gi_cells.cells_x,
                gi_cells.cells_y,
                admitted_cells,
                gi_cells.cell_size,
            ],
            cull: [u32::from(light_cull), LIGHT_CULL_TOKEN_CAP, 0, 0],
        };
        queue.write_buffer(bundle.params, 0, bytes_of(&params));
        if !staged.surfaces.is_empty() {
            queue.write_buffer(bundle.surfaces, 0, cast_slice(&staged.surfaces));
        }
        if !staged.candidates.is_empty() {
            queue.write_buffer(bundle.candidates, 0, cast_slice(&staged.candidates));
        }
        let mut material_lighting_surfaces = [GpuMaterialLightingSurface {
            material_index: INVALID_LIGHTING_SURFACE_INDEX,
            lighting_surface_index: INVALID_LIGHTING_SURFACE_INDEX,
        }; MAX_LIGHTING_SURFACES];
        material_lighting_surfaces[..staged.material_lighting_surfaces.len()]
            .copy_from_slice(&staged.material_lighting_surfaces);
        queue.write_buffer(
            bundle.material_lighting_surfaces,
            0,
            cast_slice(&material_lighting_surfaces),
        );
        // Only the slots this frame publishes are cleared: a pixel's GI slot is
        // always below the published count, so a slot beyond it is never read,
        // and clearing the capacity would turn a 16 KiB write into a MiB one on
        // the default path. A frame that *shrinks* the set also clears the span
        // the previous frame published, so switching from cells back to
        // materials cannot leave readable-looking cell radiance past the new
        // count; when the two counts agree this is exactly the old write.
        let zeroed_slots = (staged.surfaces.len() as u64).max(previous_surface_count as u64);
        zero_fill(queue, bundle.gi_output, zeroed_slots * GI_OUTPUT_SLOT_BYTES);
        // Surface count, sample cap, and a clear reset word. Every view blends
        // the same published surface set, so the parameters are frame-global and
        // only the per-view history differs.
        let temporal_counts = [
            staged.surfaces.len() as u32,
            crate::lighting::GI_TEMPORAL_SAMPLE_CAP,
            0,
            0,
        ];
        queue.write_buffer(bundle.gi_temporal_params, 0, cast_slice(&temporal_counts));
        // Publish one coherent frame only after every validation and write.
        *prepared = PreparedLightingFrame {
            bundle: Some(bundle),
            surface_count,
            candidate_rays_per_surface: staged.rays_per_surface,
            candidate_source: plan.candidate_source,
            execution_flags,
            punctual_count: punctual_count as u32,
            area_count: area_count as u32,
            gi_cells: cells.map(|cells| cells.grid),
            gi_denoise: denoise && cells.is_some(),
        };
        Ok(())
    }

    fn prepare_light_tables(
        &self,
        runtime: &RenderRuntime<I>,
        bundle: &Arc<LightingGpuBundle>,
        inputs: &ExtractedLightingInputs,
    ) -> Result<(usize, usize, usize), LightingGpuPrepareError>
    where
        I::Queue: FrameSync,
    {
        if inputs.directional_handles.len() != inputs.directionals.len()
            || inputs.punctual_handles.len() != inputs.punctuals.len()
            || inputs.area_handles.len() != inputs.areas.len()
        {
            return Err(LightingGpuPrepareError::IdentityPayloadMismatch);
        }
        // The bundle owns fixed-size buffers. Preserve the renderer's existing
        // deterministic first-N admission policy before stable-slot
        // reconciliation; compaction below may remove historical holes, but it
        // must never rebuild more live entries than the physical buffer holds.
        let directional_count = inputs.directionals.len().min(MAX_DIRECTIONALS);
        let punctual_count = inputs.punctuals.len().min(MAX_PUNCTUALS);
        let area_count = inputs.areas.len().min(MAX_AREAS);
        let directional_handles = &inputs.directional_handles[..directional_count];
        let directionals = &inputs.directionals[..directional_count];
        // Publish the shadow planner's view of the same, already-truncated
        // directional table: set `n` of the cascade maps must address light `n`
        // of the composite's ABI, so both sides have to cut at the same index.
        {
            let mut planner = self
                .shadow_inputs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            planner.directionals.clear();
            planner.directionals.extend(directionals.iter().map(|light| {
                let to_light = prism_math::Vec3::new(
                    light.direction_to_light[0],
                    light.direction_to_light[1],
                    light.direction_to_light[2],
                );
                crate::shadow::ShadowDirectional {
                    direction_to_light: to_light,
                    // A light the artist dimmed to nothing, or one the canonical
                    // scene rejected, must not pay for a cascade set: an
                    // all-zero illuminance cannot produce a visible shadow.
                    cast_shadows: light.visibility > 0.0
                        && light.illuminance.iter().any(|channel| *channel > 0.0),
                }
            }));
            // The same slice convention for the area table: slot `n` names the
            // composite's `lights.areas[n]`, so both sides cut at `area_count`.
            planner.areas.clear();
            planner.areas.extend(
                inputs.areas[..area_count]
                    .iter()
                    .filter_map(shadow_area_light_from),
            );
            // And for the punctual table: `mapped`, not `filter_map`, because
            // slot `n` must name `lights.punctuals[n]`. A point light (or a
            // spot whose cone cannot be fitted) takes the index with no layer,
            // which is the same shape the directional planner uses for a light
            // that failed its cascade fit.
            planner.spots.clear();
            planner.spots.extend(
                inputs.punctuals[..punctual_count]
                    .iter()
                    .map(shadow_spot_light_from),
            );
            // The point table shares that convention and that index space: the
            // cube slots are found by light index, so a shortened slice would
            // make `lights.punctuals[i]` sample light `j`'s cube. The two slices
            // are the same length by construction, and `shadow_point_light_from`
            // hands the cone lights back as inactive.
            planner.points.clear();
            planner.points.extend(
                inputs.punctuals[..punctual_count]
                    .iter()
                    .map(shadow_point_light_from),
            );
            planner.epoch = planner.epoch.wrapping_add(1).max(1);
            self.shadow.begin_frame(planner.epoch);
        }
        let punctual_handles = &inputs.punctual_handles[..punctual_count];
        let punctuals = &inputs.punctuals[..punctual_count];
        let area_handles = &inputs.area_handles[..area_count];
        let areas = &inputs.areas[..area_count];

        let mut cache = self
            .light_upload
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let same_bundle = cache
            .bundle
            .as_ref()
            .is_some_and(|cached| Arc::ptr_eq(cached, bundle));
        let domain = lighting_submission_domain(runtime.device_generation());
        let reset_gpu_copy = !same_bundle
            || cache.directionals.submission_domain() != domain
            || cache.punctuals.submission_domain() != domain;
        let reset_gpu_copy = reset_gpu_copy || cache.areas.submission_domain() != domain;
        let completed = domain.completion(runtime.completed_value());
        let expected_submission = domain
            .submission(runtime.next_completion_value())
            .expect("the runtime's next completion value is nonzero");
        let (directional_count, punctual_count, area_count, token) =
            prepare_light_upload_transaction(
                &mut cache,
                domain,
                completed,
                reset_gpu_copy,
                expected_submission,
                directional_handles,
                directionals,
                punctual_handles,
                punctuals,
                area_handles,
                areas,
                || runtime.wait_idle(),
            )?;
        cache.bundle = Some(Arc::clone(bundle));
        let pending = cache
            .pending
            .as_ref()
            .filter(|pending| pending.token == token)
            .expect("the prepared light upload transaction is current");
        let directional_plan = pending.directional.clone();
        let punctual_plan = pending.punctual.clone();
        let area_plan = pending.area.clone();
        write_table_plan(
            runtime.queue(),
            bundle.lights,
            &cache.directionals,
            &directional_plan,
            0,
        );
        write_table_plan(
            runtime.queue(),
            bundle.lights,
            &cache.punctuals,
            &punctual_plan,
            PUNCTUAL_LIGHTS_OFFSET,
        );
        write_table_plan(
            runtime.queue(),
            bundle.lights,
            &cache.areas,
            &area_plan,
            AREA_LIGHTS_OFFSET,
        );
        Ok((directional_count, punctual_count, area_count))
    }

    /// Confirms the current table writes with the exact successful submission.
    pub(crate) fn acknowledge_light_upload(&self, submission: SubmissionProof) {
        let mut cache = self
            .light_upload
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(token) = cache
            .pending
            .as_ref()
            .filter(|pending| pending.expected_submission == submission)
            .map(|pending| pending.token)
        else {
            return;
        };
        acknowledge_pending_light_uploads(&mut cache, token, submission);
    }

    /// Returns kernels only for a successfully prepared matching plan/bundle.
    /// Callers must discard any previously captured pass when prepare fails.
    #[must_use]
    pub(crate) fn pass(&self, plan: &LightingPlan) -> Option<LightingGpuPass> {
        let run_direct = plan.recipes.contains(&RecipeId::SpecializedDeterministic);
        let requested_gi = plan.recipes.contains(&RecipeId::WorldRestir)
            && plan.candidate_source != GiCandidateSource::Disabled;
        let prepared = self
            .prepared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prepared_bundle = prepared.bundle.as_ref()?;
        let surface_count = prepared.surface_count;
        // The composite is also the native response consumer for Unlit and
        // other zero-light frames. It must remain admitted after a successful
        // prepare even when no direct/GI recipe was selected or when the CPU
        // lighting surface list is empty. GI still requires a non-empty
        // surface mapping and is disabled independently below.
        let run_gi = requested_gi && surface_count != 0;
        let bundle = self.bundle.current();
        if !Arc::ptr_eq(prepared_bundle, &bundle)
            || prepared.candidate_source != plan.candidate_source
            || prepared.execution_flags != lighting_execution_flags(plan)
        {
            return None;
        }
        Some(LightingGpuPass {
            gi_output: bundle.gi_output,
            params: bundle.params,
            lights: bundle.lights,
            candidates: bundle.candidates,
            surfaces: bundle.surfaces,
            material_lighting_surfaces: bundle.material_lighting_surfaces,
            radiance: bundle.radiance,
            gi_pipeline: bundle.gi_pipeline,
            gi_bind_group: bundle.gi_bind_group,
            composite_pipeline: bundle.composite_pipeline,
            aov: false,
            composite_pipeline_aov: bundle.composite_pipeline_aov,
            composite_aov_placeholder_view: bundle.composite_aov_placeholder_view,
            composite_light_cull_placeholder_view: bundle.light_cull_placeholder_view,
            light_cull: None,
            composite_pipeline_layout: bundle.composite_pipeline_layout,
            surface_identity_pipeline: bundle.surface_identity_pipeline,
            composite_static_layout: bundle.composite_static_layout,
            composite_target_layout: bundle.composite_target_layout,
            surface_identity_layout: bundle.surface_identity_layout,
            composite_material_layout: bundle.composite_material_layout,
            composite_shadow_layout: bundle.composite_shadow_layout,
            composite_shadow_fallback_bind_group: bundle.composite_shadow_fallback_bind_group,
            composite_shadow_bind_group: bundle.composite_shadow_fallback_bind_group,
            shadow_plan: crate::shadow::ShadowFramePlan::empty(
                crate::shadow::ShadowFallback::Disabled,
            ),
            shadow_texture: None,
            shadow_resolution: 0,
            shadow_layer_views: [None; crate::shadow::SHADOW_TOTAL_SLOTS],
            composite_material_bindless: bundle.composite_material_bindless,
            composite_bind_group: bundle.composite_bind_group,
            lobe_sample_budget: bundle.lobe_sample_budget,
            camera_view: bundle.camera_view,
            composite_material_resources: bundle.composite_material_resources,
            reflection: bundle.reflection.bindings,
            reflection_fallback: None,
            gi_temporal: None,
            gi_denoise: None,
            gi_denoise_output: None,
            composite_target_bind_group: None,
            response_output: BufferId::from_parts(0, 0),
            response_output_size_bytes: 0,
            surface_identity_bind_group: None,
            composite_material_bind_group: None,
            composite_material_buffers: None,
            run_direct,
            run_gi,
            gi_cell_build: None,
            candidate_source: plan.candidate_source,
            candidate_surface_count: surface_count,
            candidate_rays_per_surface: prepared.candidate_rays_per_surface,
            workgroups: surface_count.div_ceil(WORKGROUP_SIZE),
        })
    }

    /// Returns a graph-ready pass with a cached group-1 binding for `target`.
    ///
    /// The cache is keyed by every view and the target extent. A resize or
    /// replacement target therefore creates one new binding. Its owner must
    /// call `evict_target` after completion and before destroying attachments.
    /// A device-generation change drops the old cache without
    /// issuing destruction calls against the replacement device.
    #[must_use]
    fn target_pass_core(
        &self,
        plan: &LightingPlan,
        target: &RenderTarget,
        runtime: &RenderRuntime<I>,
        camera_view_position: [f32; 3],
        view: Option<GiViewKey>,
        aov: Option<&crate::aov::AovTarget>,
    ) -> Option<LightingGpuPass>
    where
        I::Device: Send + Sync + 'static,
    {
        if !camera_view_position.iter().all(|value| value.is_finite()) {
            return None;
        }
        let plain_key = CompositeTargetKey::from(target);
        // Only the group-1 bind group and the pipeline depend on the AOV target,
        // so the AOV view enters this one key and nothing else.
        let key = plain_key.with_aov_view(aov.map(crate::aov::AovTarget::view));
        let response_output_size_bytes = target.surface_identity_size_bytes();
        validate_composite_target(LightingCompositeTarget {
            position_x_view: key.position_x_view,
            position_y_view: key.position_y_view,
            position_z_view: key.position_z_view,
            normal_view: key.normal_view,
            albedo_view: key.albedo_view,
            surface_id_view: key.surface_id_view,
            surface_data_view: key.surface_data_view,
            sampled_material_a_view: key.sampled_material_a_view,
            sampled_material_b_view: key.sampled_material_b_view,
            sampled_material_c_view: key.sampled_material_c_view,
            surface_identity_buffer: key.surface_identity_buffer,
            surface_identity_size_bytes: target.surface_identity_size_bytes(),
            hdr_target_view: key.hdr_target_view,
            response_output_buffer: key.surface_identity_buffer,
            response_output_size_bytes,
            width: key.width,
            height: key.height,
        })
        .ok()?;
        let mut pass = match view {
            Some(view) => self.pass_for_view(plan, view)?,
            None => self.pass(plan)?,
        };
        // The list is only worth a dispatch once a tile cannot hold every ranged
        // light; below the cap the composite keeps its untouched loops.
        let light_cull_requested = {
            let prepared = self
                .prepared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            light_cull_active(
                prepared.execution_flags,
                prepared.punctual_count,
                prepared.area_count,
            )
        };
        let bundle = self.bundle.current();
        let device = runtime.device_handle();
        let device_dyn: Arc<dyn RenderDevice + Send + Sync> = device.clone();
        let generation = runtime.device_generation();
        // Refresh the reflection lane before the static group is (re)created:
        // the group embeds the cube views and the uniform buffer, so an
        // environment change must be visible to this frame's bind group. The
        // upload is a no-op unless the bake or the bundle's targets changed.
        let reflection_revision = self.reflection.revision();
        let (reflection, reflection_fallback) = self.reflection.sync(runtime.queue(), &bundle.reflection);
        pass.reflection = reflection;
        pass.reflection_fallback = reflection_fallback;
        // Group 0 carries no AOV view, so the camera group is shared by the
        // plain and AOV passes of one target instead of being built twice.
        let camera_key = (plain_key, camera_view_position.map(f32::to_bits), view);
        let mut cache = self
            .composite_targets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let bundle_changed = cache
            .bundle
            .as_ref()
            .is_some_and(|cached| !Arc::ptr_eq(cached, &bundle));
        let generation_changed = cache.device_generation != Some(generation)
            || !cache
                .device
                .as_ref()
                .is_some_and(|owner| Arc::ptr_eq(owner, &device_dyn));
        if bundle_changed || generation_changed {
            if generation_changed {
                cache.groups.clear();
                cache.camera_groups.clear();
                cache.identity_groups.clear();
                cache.light_cull.clear();
                cache.gi_cells.clear();
                cache.material_group = None;
                cache.material_buffers = None;
                cache.material_resources = None;
                // The old device owns the registered module/pipeline. Do not
                // reuse its IDs after recovery; device teardown owns cleanup.
                cache.registered_pipeline = None;
                cache.registered_pipeline_aov = None;
                cache.device = None;
            } else {
                cache.clear();
            }
            cache.bundle = Some(Arc::clone(&bundle));
            cache.device_generation = Some(generation);
            cache.device = Some(device_dyn);
        }
        // A new reflection revision re-binds different cube views and a new
        // uniform buffer, so every cached camera group is stale. The group only
        // varies with the camera position and the reflection resources, so
        // dropping them here is cheaper than widening the cache key (and keeps
        // `evict_target`'s two-element key intact).
        if cache.reflection_revision != Some(reflection_revision) {
            if let Some(device) = &cache.device {
                for (group, buffer) in cache.camera_groups.values().copied() {
                    device.destroy_bind_group(group);
                    device.destroy_buffer(buffer);
                }
            }
            cache.camera_groups.clear();
            cache.reflection_revision = Some(reflection_revision);
        }
        // One tile list per target, shared by its plain and AOV variants: the
        // cull pass never reads the AOV planes and both variants composite the
        // same tiles. Frames that do not cull bind the 1x1 placeholder instead,
        // which is why the view is part of the group key below.
        let light_cull = if light_cull_requested {
            let target_key = plain_key;
            let existing = cache.light_cull.get(&target_key).copied();
            match existing {
                Some(existing) => Some(existing),
                None => {
                    let created = create_light_cull_target(&*device, &bundle, target_key);
                    cache.light_cull.insert(target_key, created);
                    Some(created)
                }
            }
        } else {
            None
        };
        let cull_view = light_cull.map_or(pass.composite_light_cull_placeholder_view, |cull| {
            cull.tiles_view
        });
        if let Some(cull) = light_cull {
            // The counter is per dispatch, not per target: a cached list must not
            // carry a previous frame's degradation into this frame's reading.
            runtime.queue().write_buffer(
                cull.overflow,
                0,
                &[0u8; LIGHT_CULL_OVERFLOW_BYTES as usize],
            );
            // Remember which counters this frame dispatched so the readback
            // request can cover every lit view rather than the last one built.
            let mut state = self
                .light_cull_overflow
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !state.buffers.contains(&cull.overflow) {
                state.buffers.push(cull.overflow);
            }
        }
        let key = key.with_light_cull_view(light_cull.map(|cull| cull.tiles_view));
        let (camera_group, camera_buffer) =
            if let Some(binding) = cache.camera_groups.get(&camera_key).copied() {
                binding
            } else {
                let camera_buffer = device.create_buffer(&BufferDescriptor::new(
                    CAMERA_VIEW_BYTES,
                    BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                ));
                let payload = GpuCameraView {
                    position: camera_view_position,
                    _padding: 0.0,
                };
                runtime
                    .queue()
                    .write_buffer(camera_buffer, 0, bytes_of(&payload));
                let camera_group = pass.create_composite_static_bind_group(&*device, camera_buffer);
                cache
                    .camera_groups
                    .insert(camera_key, (camera_group, camera_buffer));
                (camera_group, camera_buffer)
            };
        pass.composite_bind_group = camera_group;
        pass.camera_view = camera_buffer;
        let response_output = key.surface_identity_buffer;
        let group = if let Some(group) = cache.groups.get(&key).copied() {
            group
        } else {
            let group = pass
                .create_composite_target_bind_group(
                    &*device,
                    LightingCompositeTarget {
                        position_x_view: key.position_x_view,
                        position_y_view: key.position_y_view,
                        position_z_view: key.position_z_view,
                        normal_view: key.normal_view,
                        albedo_view: key.albedo_view,
                        surface_id_view: key.surface_id_view,
                        surface_data_view: key.surface_data_view,
                        sampled_material_a_view: key.sampled_material_a_view,
                        sampled_material_b_view: key.sampled_material_b_view,
                        sampled_material_c_view: key.sampled_material_c_view,
                        surface_identity_buffer: key.surface_identity_buffer,
                        surface_identity_size_bytes: target.surface_identity_size_bytes(),
                        hdr_target_view: key.hdr_target_view,
                        response_output_buffer: response_output,
                        response_output_size_bytes,
                        width: key.width,
                        height: key.height,
                    },
                    key.aov_view.unwrap_or(pass.composite_aov_placeholder_view),
                    cull_view,
                )
                .ok()?;
            cache.groups.insert(key, group);
            group
        };
        pass.composite_target_bind_group = Some(group);
        // The cell build is resolved only after every cached group has been
        // taken: `gi_cell_build_target` owns this same cache and would deadlock
        // against a still-held guard.
        drop(cache);
        pass.gi_cell_build = self.gi_cell_build_dispatch(target, runtime);
        pass.light_cull = light_cull;
        pass.response_output = response_output;
        pass.response_output_size_bytes = response_output_size_bytes;
        // AOV output needs the AOV-writing pipeline. A state built without AOV
        // support has no such variant, so the request fails instead of silently
        // rendering a frame whose channel stack stays zero.
        if key.aov_view.is_some() {
            pass.composite_pipeline = pass.composite_pipeline_aov?;
            pass.aov = true;
        }
        Some(pass)
    }

    /// Returns the only target-aware production pass. Its material bindings
    /// must reference one completion-published canonical generation; the
    /// optional source is used only for registered response programs.
    /// Test-only seam: publishes light counts larger than the staged light
    /// tables, so a GPU test can exercise the Forward+ cull path on a small
    /// fixture without staging hundreds of real emitters.
    ///
    /// The counts only move the *gate* and the shader's loop bounds; the tables
    /// themselves still hold the staged entries, which is exactly what a test
    /// wants when it stages a handful of lights and asks the composite to walk
    /// the culled path.
    #[cfg(test)]
    pub(crate) fn force_light_counts_for_test(&self, punctual_count: u32, area_count: u32) {
        let mut prepared = self
            .prepared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        prepared.punctual_count = punctual_count;
        prepared.area_count = area_count;
    }

    pub(crate) fn target_pass(
        &self,
        plan: &LightingPlan,
        target: &RenderTarget,
        runtime: &RenderRuntime<I>,
        camera_view_position: [f32; 3],
        buffers: LightingCompositeMaterialBuffers,
        registered_response_wgsl: Option<&str>,
    ) -> Option<LightingGpuPass>
    where
        I::Device: Send + Sync + 'static,
        I::Queue: FrameSync,
    {
        self.target_pass_impl(
            plan,
            target,
            runtime,
            camera_view_position,
            buffers,
            registered_response_wgsl,
            None,
            None,
        )
    }

    /// Returns the production pass plus the [`crate::aov::AovChannel`] planes.
    ///
    /// Identical to [`Self::target_pass`] except that group 1 binding 8 carries
    /// `aov`'s plane stack and the composite runs the AOV-writing pipeline, so
    /// one dispatch produces the combined HDR frame *and* the channel stack from
    /// the same shading work. Returns `None` when the state was built without
    /// [`Self::new_with_aov`], because such a state has no AOV pipeline to run.
    ///
    /// `registered_response_wgsl` is threaded through unchanged: an AOV pipeline
    /// is cached per (response link, variant)
    /// ([`ensure_registered_composite_pipeline`]), so a frame whose response
    /// comes from a registered program still writes the planes.
    pub(crate) fn target_pass_with_aov(
        &self,
        plan: &LightingPlan,
        target: &RenderTarget,
        runtime: &RenderRuntime<I>,
        camera_view_position: [f32; 3],
        buffers: LightingCompositeMaterialBuffers,
        registered_response_wgsl: Option<&str>,
        aov: &crate::aov::AovTarget,
    ) -> Option<LightingGpuPass>
    where
        I::Device: Send + Sync + 'static,
        I::Queue: FrameSync,
    {
        self.target_pass_impl(
            plan,
            target,
            runtime,
            camera_view_position,
            buffers,
            registered_response_wgsl,
            None,
            Some(aov),
        )
    }

    /// Returns the target-aware pass of one GI view, compositing that view's own
    /// reservoir output lane instead of the frame-global one.
    ///
    /// `aov` requests the AOV variant of the same pass. Every lighting pass of
    /// one output graph must composite with the same variant (the surface-view
    /// graph rejects a frame with `InconsistentLighting` otherwise), so a caller
    /// that captures passes `Some` here exactly when the graph's canonical pass
    /// carries the same stack.
    pub(crate) fn target_pass_for_view(
        &self,
        plan: &LightingPlan,
        view: GiViewKey,
        target: &RenderTarget,
        runtime: &RenderRuntime<I>,
        camera_view_position: [f32; 3],
        buffers: LightingCompositeMaterialBuffers,
        registered_response_wgsl: Option<&str>,
        aov: Option<&crate::aov::AovTarget>,
    ) -> Option<LightingGpuPass>
    where
        I::Device: Send + Sync + 'static,
        I::Queue: FrameSync,
    {
        self.target_pass_impl(
            plan,
            target,
            runtime,
            camera_view_position,
            buffers,
            registered_response_wgsl,
            Some(view),
            aov,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn target_pass_impl(
        &self,
        plan: &LightingPlan,
        target: &RenderTarget,
        runtime: &RenderRuntime<I>,
        camera_view_position: [f32; 3],
        buffers: LightingCompositeMaterialBuffers,
        registered_response_wgsl: Option<&str>,
        view: Option<GiViewKey>,
        aov: Option<&crate::aov::AovTarget>,
    ) -> Option<LightingGpuPass>
    where
        I::Device: Send + Sync + 'static,
        I::Queue: FrameSync,
    {
        let configured_resources = self
            .composite_material_resources
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .copied()
            .filter(|resources| resources.device_generation == runtime.device_generation());
        let composite_material_resources = configured_resources
            .filter(|resources| validate_composite_material_resources(*resources).is_ok())?;
        validate_composite_material_generation(buffers, composite_material_resources).ok()?;
        validate_material_buffers(buffers).ok()?;
        let mut pass =
            self.target_pass_core(plan, target, runtime, camera_view_position, view, aov)?;
        let device = runtime.device_handle();
        pass.composite_material_resources = Some(composite_material_resources);
        let device_owner: Arc<dyn RenderDevice + Send + Sync> = device.clone();
        let generation = runtime.device_generation();
        // The identity bind group does not touch binding 8, so it is keyed by the
        // plain target and is shared with the AOV pass of the same frame.
        let key = CompositeTargetKey::from(target);
        let mut cache = self
            .composite_targets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let direct_owner = self
            .composite_texture_owner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(response_link) =
            registered_response_wgsl.filter(|source| !source.trim().is_empty())
        {
            pass.composite_pipeline = ensure_registered_composite_pipeline(
                &mut cache,
                &*device,
                runtime.queue(),
                pass,
                response_link,
                pass.is_aov(),
            );
        }
        let owner_matches = cache.device_generation == Some(generation)
            && cache
                .device
                .as_ref()
                .is_some_and(|owner| Arc::ptr_eq(owner, &device_owner));
        let material_owner_matches = match (&cache.material_owner, &direct_owner) {
            (Some(cached), Some(current)) => Arc::ptr_eq(cached, current),
            (None, None) => true,
            _ => false,
        };
        let group = if owner_matches
            && material_owner_matches
            && cache.material_buffers == Some(buffers)
            && cache.material_resources == Some(composite_material_resources)
        {
            cache.material_group?
        } else {
            let group = pass
                .create_composite_material_bind_group_with_resources(
                    &*device,
                    buffers,
                    composite_material_resources,
                    direct_owner.as_deref(),
                )
                .ok()?;
            if owner_matches {
                if let Some(old_group) = cache.material_group.replace(group) {
                    let Some(old_device) = cache.device.as_ref().map(Arc::clone) else {
                        return None;
                    };
                    runtime.queue().on_submitted_work_done(Box::new(move || {
                        old_device.destroy_bind_group(old_group);
                    }));
                }
            } else {
                cache.material_group = Some(group);
            }
            cache.material_buffers = Some(buffers);
            cache.material_resources = Some(composite_material_resources);
            cache.material_owner = direct_owner;
            group
        };
        pass.composite_material_bind_group = Some(group);
        pass.composite_material_buffers = Some(buffers);

        let headers = buffers.headers?;
        let execution_plans = buffers.execution_plans?;
        let execution_programs = buffers.execution_programs?;
        let optical_programs = buffers.optical_programs?;
        let optical_nodes = buffers.optical_nodes?;
        let identity_key = (
            key,
            headers,
            execution_plans,
            execution_programs,
            optical_programs,
            optical_nodes,
        );
        let identity_group = if let Some(group) = cache.identity_groups.get(&identity_key).copied()
        {
            group
        } else {
            let group = pass.create_surface_identity_bind_group(
                &*device,
                LightingCompositeTarget {
                    position_x_view: key.position_x_view,
                    position_y_view: key.position_y_view,
                    position_z_view: key.position_z_view,
                    normal_view: key.normal_view,
                    albedo_view: key.albedo_view,
                    surface_id_view: key.surface_id_view,
                    surface_data_view: key.surface_data_view,
                    sampled_material_a_view: key.sampled_material_a_view,
                    sampled_material_b_view: key.sampled_material_b_view,
                    sampled_material_c_view: key.sampled_material_c_view,
                    surface_identity_buffer: key.surface_identity_buffer,
                    surface_identity_size_bytes: target.surface_identity_size_bytes(),
                    hdr_target_view: key.hdr_target_view,
                    response_output_buffer: pass.response_output,
                    response_output_size_bytes: pass.response_output_size_bytes,
                    width: key.width,
                    height: key.height,
                },
                headers,
                buffers.headers_size_bytes,
                execution_plans,
                buffers.execution_plans_size_bytes,
                execution_programs,
                buffers.execution_programs_size_bytes,
                optical_programs,
                buffers.optical_programs_size_bytes,
                optical_nodes,
                buffers.optical_nodes_size_bytes,
            );
            let old_keys = cache
                .identity_groups
                .keys()
                .copied()
                .filter(
                    |(
                        target_key,
                        old_headers,
                        old_plans,
                        old_programs,
                        old_optical_programs,
                        old_optical_nodes,
                    )| {
                        *target_key == key
                            && (*old_headers != headers
                                || *old_plans != execution_plans
                                || *old_programs != execution_programs
                                || *old_optical_programs != optical_programs
                                || *old_optical_nodes != optical_nodes)
                    },
                )
                .collect::<Vec<_>>();
            for old_key in old_keys {
                if let Some(old_group) = cache.identity_groups.remove(&old_key) {
                    let old_device = Arc::clone(cache.device.as_ref().expect("cache owner"));
                    runtime.queue().on_submitted_work_done(Box::new(move || {
                        old_device.destroy_bind_group(old_group);
                    }));
                }
            }
            cache.identity_groups.insert(identity_key, group);
            group
        };
        pass.surface_identity_bind_group = Some(identity_group);

        // Directional cascades are planned here because this is the first point
        // that holds the camera position, the device and the frame's already
        // validated directional table at once. `prepare` never fails: an absent
        // map degrades to the 1x1 fallback group with a named reason, so the
        // composite stays admissible.
        let (directionals, spots, areas, points) = {
            let planner = self
                .shadow_inputs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (
                planner.directionals.clone(),
                planner.spots.clone(),
                planner.areas.clone(),
                planner.points.clone(),
            )
        };
        let shadow = self.shadow.prepare(
            &*device,
            runtime.queue(),
            generation,
            prism_math::Vec3::new(
                camera_view_position[0],
                camera_view_position[1],
                camera_view_position[2],
            ),
            &directionals,
            &spots,
            &areas,
            &points,
            &crate::shadow::ShadowFramePolicy::default(),
        );
        // Default to the neutral fallback. The map only becomes valid once the
        // frame graph inserts the caster passes that clear and fill it, so the
        // graph upgrades this binding to `shadow.bind_group`; a composite
        // recorded without those passes (headless readback, direct compute
        // submission) must not sample the uninitialised depth array.
        pass.composite_shadow_bind_group = pass.composite_shadow_fallback_bind_group;
        pass.shadow_plan = shadow.plan;
        pass.shadow_texture = shadow.texture;
        pass.shadow_resolution = shadow.resolution;
        pass.shadow_layer_views = shadow.layer_views;

        // The à-trous chain is resolved last: it needs the view's lane and the
        // grid the frame published, and a frame that admitted either of them
        // only partially must record no chain at all.
        let (denoise_enabled, admitted_grid) = {
            let prepared = self
                .prepared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (prepared.gi_denoise, prepared.gi_cells)
        };
        if denoise_enabled
            && let (Some(view), Some(grid)) = (view, admitted_grid)
        {
            pass.gi_denoise = self.denoise_passes_for_view(view, grid, runtime);
            let chain = pass.gi_denoise;
            pass.gi_denoise_output = chain.and_then(|_| self.denoise_output(view));
        }
        Some(pass)
    }

    /// Retires only this target's binding on its creating device/generation.
    ///
    /// The caller must first prove that every submission referencing the
    /// target has completed. An already absent binding (including an old
    /// generation discarded during recovery) is an idempotent success. This
    /// never destroys resource IDs through a replacement or unrelated device.
    pub(crate) fn evict_target(
        &self,
        target: &RenderTarget,
        device: &Arc<I::Device>,
        generation: u64,
    ) -> bool
    where
        I::Device: Send + Sync + 'static,
    {
        let device: Arc<dyn RenderDevice + Send + Sync> = device.clone();
        self.composite_targets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .evict(CompositeTargetKey::from(target), &device, generation);
        true
    }

    /// Returns the GI signal buffer for diagnostics and estimator tests.
    #[must_use]
    pub fn gi_output_buffer(&self) -> prism_render_driver::BufferId {
        self.bundle.current().gi_output
    }

    /// Asks the backend to copy this frame's cull fallback counters out.
    ///
    /// Call this after the frame is submitted: the counters are GPU-written by
    /// the cull dispatch, so a request before it would capture the zeros the
    /// plan writes. At most one copy is in flight, and a frame that runs faster
    /// than the readback simply gets no new reading instead of queuing copies.
    /// Backends without asynchronous readback leave the count unknown, which is
    /// why the caller publishes `Option<u32>` rather than a fabricated zero.
    pub(crate) fn request_light_cull_overflow_readback(&self, runtime: &RenderRuntime<I>) {
        let mut state = self
            .light_cull_overflow
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.pending.is_some() {
            return;
        }
        let counters = core::mem::take(&mut state.buffers);
        if counters.is_empty() {
            return;
        }
        let ranges = light_cull_overflow_ranges(&counters);
        let budget = LIGHT_CULL_OVERFLOW_BYTES * counters.len() as u64;
        match runtime.queue().request_buffer_readback(&ranges, budget) {
            Ok(readback) => {
                state.pending = Some(readback);
                state.generation = runtime.device_generation();
            }
            // A backend that cannot read back is not an error here: the frame is
            // already correct, it just cannot report its own degradation.
            Err(_) => {}
        }
    }

    /// Resolves this frame's cell-build dispatch, if it publishes cells.
    ///
    /// The frame's prepared record carries the grid it published; a frame that
    /// admitted no cell carries none and records no pass, so a half-published
    /// plan can never build a partial table. The admission rule is re-run over
    /// the same four words the publisher used, which keeps the publisher and the
    /// dispatcher from disagreeing.
    ///
    /// The caller must not hold the composite-target cache: this method takes it
    /// through [`Self::gi_cell_build_target`], which reuses the same cache.
    pub(crate) fn gi_cell_build_dispatch(
        &self,
        target: &RenderTarget,
        runtime: &RenderRuntime<I>,
    ) -> Option<GiCellBuildDispatch>
    where
        I::Device: Send + Sync + 'static,
    {
        let admitted_grid = {
            let prepared = self
                .prepared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            prepared.gi_cells
        };
        let cell = self.gi_cell_build_target(
            target,
            runtime,
            admitted_grid.and_then(gi_cell_grid_admission)?,
        )?;
        Some(GiCellBuildDispatch {
            pipeline: cell.pipeline,
            bind_group: cell.bind_group,
            cells: cell.cells,
            bytes: cell.bytes,
            dispatch: cell.dispatch,
        })
    }

    /// Builds, or reuses, the cell records for one target under `grid`.
    ///
    /// The caller gates this on [`gi_cell_admission`] over the very words it
    /// published in `params.gi`: a frame that admits no cell never reaches this
    /// method, and therefore allocates no buffer, dispatches no pass and queues
    /// no readback. Reserving the target here is also what makes the readback
    /// request cover exactly the views that built cells this frame.
    pub(crate) fn gi_cell_build_target(
        &self,
        target: &RenderTarget,
        runtime: &RenderRuntime<I>,
        grid: GiCellGrid,
    ) -> Option<GiCellTarget>
    where
        I::Device: Send + Sync + 'static,
    {
        if grid.cell_count == 0 || grid.cell_count as usize > MAX_GI_CELLS {
            return None;
        }
        let key = CompositeTargetKey::from(target);
        let bundle = self.bundle.current();
        let device = runtime.device_handle();
        let device_dyn: Arc<dyn RenderDevice + Send + Sync> = device.clone();
        let generation = runtime.device_generation();
        let created = {
            let mut cache = self
                .composite_targets
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let bundle_changed = cache
                .bundle
                .as_ref()
                .is_some_and(|cached| !Arc::ptr_eq(cached, &bundle));
            let generation_changed = cache.device_generation != Some(generation)
                || !cache
                    .device
                    .as_ref()
                    .is_some_and(|owner| Arc::ptr_eq(owner, &device_dyn));
            if bundle_changed || generation_changed {
                if generation_changed {
                    cache.groups.clear();
                    cache.camera_groups.clear();
                    cache.identity_groups.clear();
                    cache.light_cull.clear();
                    cache.gi_cells.clear();
                    cache.material_group = None;
                    cache.material_buffers = None;
                    cache.material_resources = None;
                    cache.registered_pipeline = None;
                    cache.registered_pipeline_aov = None;
                    cache.device = None;
                } else {
                    cache.clear();
                }
                cache.bundle = Some(Arc::clone(&bundle));
                cache.device_generation = Some(generation);
                cache.device = Some(device_dyn);
            }
            match cache.gi_cells.get(&key).copied() {
                Some(existing) if existing.grid == grid => existing,
                existing => {
                    if let Some(stale) = existing {
                        if let Some(owner) = &cache.device {
                            owner.destroy_bind_group(stale.bind_group);
                            owner.destroy_buffer(stale.cells);
                        }
                    }
                    let created = create_gi_cell_target(&*device, &bundle, key, grid);
                    cache.gi_cells.insert(key, created);
                    created
                }
            }
        };
        // Remember the buffer for this frame's readback request. A view that
        // reuses its target across frames still has to be listed once per frame,
        // because the request is what captures *this* frame's bytes.
        let mut state = self
            .gi_cell_readback
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !state
            .targets
            .iter()
            .any(|(buffer, _)| *buffer == created.cells)
        {
            state.targets.push((created.cells, created.grid));
        }
        Some(created)
    }

    /// Asks the backend to copy this frame's cell records out.
    ///
    /// Call this after the frame is submitted: the records are GPU-written by the
    /// cell dispatch, so a request before it would capture whatever the buffer
    /// held (zeros on a fresh allocation). At most one copy is in flight, and a
    /// frame that runs faster than the readback gets no new reading instead of
    /// queuing copies. Backends without asynchronous readback leave the samples
    /// unknown, which is why [`Self::poll_gi_cells`] publishes `Option` rather
    /// than a fabricated table.
    pub(crate) fn request_gi_cell_readback(&self, runtime: &RenderRuntime<I>) {
        let mut state = self
            .gi_cell_readback
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.pending.is_some() {
            return;
        }
        let targets = core::mem::take(&mut state.targets);
        if targets.is_empty() {
            return;
        }
        let mut budget = 0u64;
        let mut grids = alloc::vec::Vec::with_capacity(targets.len());
        let ranges = targets
            .into_iter()
            .map(|(buffer, grid)| {
                budget = budget.saturating_add(gi_cell_bytes(grid));
                grids.push(grid);
                BufferReadbackRange {
                    buffer,
                    offset: 0,
                    size: gi_cell_bytes(grid),
                }
            })
            .collect::<alloc::vec::Vec<_>>();
        match runtime.queue().request_buffer_readback(&ranges, budget) {
            Ok(readback) => {
                state.pending = Some(GiCellReadback { readback, grids });
                state.generation = runtime.device_generation();
            }
            // A backend that cannot read back is not an error here: the frame is
            // already correct, it just cannot report its own cells.
            Err(_) => {}
        }
    }

    /// Publishes the newest completed cell reading.
    ///
    /// The reading is sticky while it stays valid, so a caller that polls once
    /// per frame keeps seeing the last built table instead of `None` on frames
    /// where no copy landed. It is *not* sticky across a device generation or a
    /// failed copy: those bytes belong to a device or a buffer that no longer
    /// describes this frame, so the reading is dropped and the caller sees
    /// `None` until a newer copy completes.
    pub(crate) fn poll_gi_cells(
        &self,
        device_generation: u64,
    ) -> Option<alloc::vec::Vec<GiCellSample>> {
        let mut state = self
            .gi_cell_readback
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // A reading belongs to the device that produced it. Comparing the
        // generation before looking at the copy is what makes a recovered device
        // stop serving the old one's bytes: a published table would otherwise
        // outlive the buffer it was parsed from.
        if state.generation != device_generation {
            state.pending = None;
            state.latest = None;
            return None;
        }
        let Some(pending) = state.pending.take() else {
            return state.latest.clone();
        };
        let GiCellReadback {
            mut readback,
            grids,
        } = pending;
        match readback.try_complete() {
            Ok(None) => {
                state.pending = Some(GiCellReadback { readback, grids });
                state.latest.clone()
            }
            Ok(Some(ranges)) => {
                state.latest = Some(parse_gi_cell_records(&grids, &ranges));
                state.latest.clone()
            }
            Err(_) => {
                state.latest = None;
                None
            }
        }
    }

    /// Publishes the newest completed fallback-counter reading.
    ///
    /// The value is sticky so a caller that reads it once per frame keeps seeing
    /// the last known degradation instead of `None` on the frames where no copy
    /// landed. Readings from a previous device generation are dropped, because a
    /// counter buffer does not survive device replacement.
    pub(crate) fn poll_light_cull_overflow(&self, device_generation: u64) -> Option<u32> {
        let mut state = self
            .light_cull_overflow
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(mut pending) = state.pending.take() else {
            return state.latest;
        };
        if state.generation != device_generation {
            return state.latest;
        }
        match pending.try_complete() {
            Ok(None) => {
                state.pending = Some(pending);
            }
            Ok(Some(ranges)) => {
                state.latest = Some(sum_light_cull_overflow(&ranges));
            }
            Err(_) => {}
        }
        state.latest
    }

    /// Allocates one GI output lane per requested view, reusing existing lanes.
    ///
    /// The candidate, surface and parameter buffers stay frame-global: every
    /// view traces the same published scene snapshot, so one upload per frame
    /// is enough. The reservoir output does *not*: a view must composite its
    /// own trace, never whatever view happened to dispatch last. Lanes of views
    /// that disappeared are retired after the work that may still read them
    /// completes, and a device or bundle replacement drops them without issuing
    /// destruction against the old device.
    pub(crate) fn prepare_view_lanes(&self, views: &[GiViewKey], runtime: &RenderRuntime<I>)
    where
        I::Device: Send + Sync + 'static,
        I::Queue: FrameSync,
    {
        // One lane per view, each with its own output and history buffer: the
        // capacity arithmetic in `lighting::candidate_availability` multiplies
        // one lane by this same ceiling, so a caller that exceeded it here would
        // make that check a lie (`docs/...` §22.5).
        debug_assert!(
            views.len() <= crate::lighting_trace_gpu::GiViewBudget::default().max_views,
            "one GI lane per view, at most the trace view ceiling",
        );
        let bundle = self.bundle.current();
        let device_dyn: Arc<dyn RenderDevice + Send + Sync> = runtime.device_handle();
        let generation = runtime.device_generation();
        let mut cache = self
            .view_lanes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let generation_changed = cache.device_generation != Some(generation)
            || !cache
                .device
                .as_ref()
                .is_some_and(|owner| Arc::ptr_eq(owner, &device_dyn));
        if generation_changed {
            // The old device owns its lane objects; recovery must not destroy
            // them through the replacement device.
            cache.lanes.clear();
            cache.bundle = None;
            cache.device = Some(Arc::clone(&device_dyn));
            cache.device_generation = Some(generation);
        }
        let mut retired: Vec<GiViewLane> = Vec::new();
        if !cache
            .bundle
            .as_ref()
            .is_some_and(|cached| Arc::ptr_eq(cached, &bundle))
        {
            cache.bundle = Some(Arc::clone(&bundle));
            let dropped = core::mem::take(&mut cache.lanes);
            retired.extend(dropped.into_iter().map(|(_, lane)| lane));
        }
        let absent: Vec<GiViewKey> = cache
            .lanes
            .keys()
            .copied()
            .filter(|key| !views.contains(key))
            .collect();
        for key in absent {
            if let Some(lane) = cache.lanes.remove(&key) {
                retired.push(lane);
            }
        }
        for key in views {
            if cache.lanes.contains_key(key) {
                continue;
            }
            let output = device_dyn.create_buffer(&BufferDescriptor::new(
                OUTPUT_BYTES,
                BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            ));
            // A lane is created before its first frame publishes anything, so
            // there is no published extent to bound the clear by: this is the
            // one-shot full-capacity case, and it happens once per lane.
            zero_fill(runtime.queue(), output, OUTPUT_BYTES);
            let bind_group = device_dyn.create_bind_group(&BindGroupDescriptor {
                label: Some("lighting-gi-view-bind-group".into()),
                layout: Some(bundle.gi_layout),
                entries: vec![
                    buffer_binding(0, output, OUTPUT_BYTES),
                    buffer_binding(1, bundle.params, PARAM_BYTES),
                    buffer_binding(2, bundle.candidates, GI_CANDIDATE_BYTES),
                    buffer_binding(3, bundle.surfaces, SURFACE_BYTES),
                ],
            });
            let history = device_dyn.create_buffer(&BufferDescriptor::new(
                GI_HISTORY_BYTES,
                BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            ));
            zero_history(runtime.queue(), history);
            let blend_bind_group = device_dyn.create_bind_group(&BindGroupDescriptor {
                label: Some("lighting-gi-temporal-bind-group".into()),
                layout: Some(bundle.gi_temporal_layout),
                entries: vec![
                    buffer_binding(0, history, GI_HISTORY_BYTES),
                    buffer_binding(1, output, OUTPUT_BYTES),
                    buffer_binding(2, bundle.surfaces, SURFACE_BYTES),
                    buffer_binding(3, bundle.gi_temporal_params, GI_TEMPORAL_PARAM_BYTES),
                ],
            });
            cache.lanes.insert(
                *key,
                GiViewLane {
                    output,
                    bind_group,
                    history,
                    blend_bind_group,
                    epochs: prism_render_architecture::history::HistoryEpochs::ZERO,
                    shader_version: 0,
                    denoise: None,
                },
            );
        }
        drop(cache);
        if !retired.is_empty() {
            let device = Arc::clone(&device_dyn);
            runtime.queue().on_submitted_work_done(Box::new(move || {
                for lane in retired {
                    device.destroy_bind_group(lane.bind_group);
                    device.destroy_bind_group(lane.blend_bind_group);
                    if let Some(denoise) = lane.denoise {
                        for group in denoise.groups {
                            device.destroy_bind_group(group);
                        }
                        for params in denoise.params {
                            device.destroy_buffer(params);
                        }
                        device.destroy_buffer(denoise.scratch);
                    }
                    device.destroy_buffer(lane.output);
                    device.destroy_buffer(lane.history);
                }
            }));
        }
    }

    /// Returns the GI pass of one view, bound to that view's output lane.
    ///
    /// Returns `None` when the view has no lane yet, so a caller can never
    /// silently composite a frame-global buffer in place of a missing view.
    pub(crate) fn pass_for_view(
        &self,
        plan: &LightingPlan,
        view: GiViewKey,
    ) -> Option<LightingGpuPass> {
        let mut pass = self.pass(plan)?;
        let cache = self
            .view_lanes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let lane = cache.lanes.get(&view)?;
        pass.gi_output = lane.output;
        pass.gi_bind_group = lane.bind_group;
        // Resolved under the same lock as the lane itself: a second acquisition
        // would deadlock, and the two must agree on the lane anyway.
        pass.gi_temporal = (pass.candidate_surface_count != 0).then(|| GiTemporalPass {
            pipeline: self.bundle.current().gi_temporal_pipeline,
            bind_group: lane.blend_bind_group,
            history: lane.history,
            params: self.bundle.current().gi_temporal_params,
            surfaces: pass.candidate_surface_count,
        });
        Some(pass)
    }

    /// Returns this view's temporal blend dispatch, if the view owns a lane.
    ///
    /// Returns `None` for a view without a lane and for an empty surface set:
    /// dispatching zero workgroups is not the same thing as "nothing to blend",
    /// it would still record a pass that touches no history.
    pub(crate) fn temporal_pass_for_view(
        &self,
        view: GiViewKey,
        surfaces: u32,
    ) -> Option<GiTemporalPass> {
        if surfaces == 0 {
            return None;
        }
        let bundle = self.bundle.current();
        let cache = self
            .view_lanes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let lane = cache.lanes.get(&view)?;
        Some(GiTemporalPass {
            pipeline: bundle.gi_temporal_pipeline,
            bind_group: lane.blend_bind_group,
            history: lane.history,
            params: bundle.gi_temporal_params,
            surfaces,
        })
    }

    /// This view's raw GI radiance table, the buffer the trace and the temporal
    /// blend write and the spatial filter reads.
    ///
    /// Exposed so a caller can snapshot the pre-filter frame (the pass's "off"
    /// evidence is that this buffer is bit-for-bit what the frame without the pass
    /// wrote) and so a test can seed it directly.
    pub(crate) fn gi_view_output(&self, view: GiViewKey) -> Option<prism_render_driver::BufferId> {
        let cache = self
            .view_lanes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.lanes.get(&view).map(|lane| lane.output)
    }

    /// The buffer that holds this view's filtered radiance, or `None` while the
    /// filter has not been prepared for the view.
    ///
    /// The returned table is only current on a frame that dispatched
    /// [`Self::denoise_passes_for_view`]; a caller that composites
    /// [`Self::gi_view_output`] instead must gate on the same switch that gated the
    /// dispatch, because the scratch table is never written when the pass is off.
    pub(crate) fn denoise_output(&self, view: GiViewKey) -> Option<prism_render_driver::BufferId> {
        let cache = self
            .view_lanes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache
            .lanes
            .get(&view)
            .and_then(|lane| lane.denoise.as_ref())
            .map(|denoise| denoise.scratch)
    }

    /// Whether the frame that just prepared admitted the denoise chain.
    ///
    /// This is the fold the frame recording relies on: `with_gi_denoise()` alone
    /// is not enough, because the filter reads *cell* radiance and a material
    /// frame publishes no cells. Reported for tests so the rule can be asserted
    /// without a full frame graph.
    #[cfg(test)]
    pub(crate) fn gi_denoise_admitted(&self) -> bool {
        self.prepared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .gi_denoise
    }

    /// Prepares this view's three à-trous dispatches, in level order.
    ///
    /// Returns `None` when the frame has nothing to filter (a grid with no cells)
    /// or the view owns no lane, so a caller cannot dispatch a filter over a table
    /// that was never allocated. The resources are allocated on the first call for
    /// a view and reused until the lane is retired, and the parameters are only
    /// re-uploaded when the planned grid changes: a steady frame re-records three
    /// compute passes and no uploads.
    ///
    /// The three dispatches must run as three separate passes, in order: each
    /// level reads what the previous one wrote (the ping-pong flips the two
    /// tables), and a barrier between passes is what makes the read observe the
    /// write. After the last level the filtered result is in
    /// [`Self::denoise_output`].
    pub(crate) fn denoise_passes_for_view(
        &self,
        view: GiViewKey,
        grid: GiCellGrid,
        runtime: &RenderRuntime<I>,
    ) -> Option<[GiDenoisePass; GI_DENOISE_LEVELS]>
    where
        I::Device: Send + Sync + 'static,
        I::Queue: FrameSync,
    {
        let cell_count = grid.cell_count;
        if grid.cells_x == 0
            || grid.cells_y == 0
            || grid.cell_size == 0
            || cell_count == 0
            || cell_count > MAX_GI_SURFACES as u32
        {
            return None;
        }
        let bundle = self.bundle.current();
        let device: Arc<dyn RenderDevice + Send + Sync> = runtime.device_handle();
        let mut cache = self
            .view_lanes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let lane = cache.lanes.get_mut(&view)?;
        if lane.denoise.is_none() {
            lane.denoise = Some(create_denoise_lane(
                &*device,
                runtime.queue(),
                &bundle,
                lane.output,
            ));
        }
        let denoise = lane.denoise.as_mut()?;
        if denoise.grid != Some(grid) {
            for (level, params) in denoise.params.iter().enumerate() {
                runtime.queue().write_buffer(
                    *params,
                    0,
                    &gi_denoise_param_record(grid, gi_denoise_stride(level)),
                );
            }
            denoise.grid = Some(grid);
        }
        let workgroups = cell_count.div_ceil(GI_DENOISE_WORKGROUP_X);
        Some(core::array::from_fn(|level| GiDenoisePass {
            pipeline: bundle.gi_denoise_pipeline,
            bind_group: denoise.groups[level],
            workgroups,
        }))
    }

    /// Drops the accumulated GI of `views` so their next blend restarts from the
    /// current frame.
    ///
    /// This is the cheap whole-view form of epoch invalidation: the history pass
    /// already restarts a slot whose identity moved, so an epoch that changes
    /// every surface's meaning (scene, lighting, material, shader version) only
    /// needs its slots zeroed.
    pub(crate) fn invalidate_gi_history(&self, views: &[GiViewKey], runtime: &RenderRuntime<I>)
    where
        I::Device: Send + Sync + 'static,
        I::Queue: FrameSync,
    {
        let cache = self
            .view_lanes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for key in views {
            let Some(lane) = cache.lanes.get(key) else {
                continue;
            };
            zero_history(runtime.queue(), lane.history);
        }
    }

    /// Restarts the history of every lane whose cached epochs no longer
    /// describe `epochs`, and stamps the rest so the next diff stays honest.
    ///
    /// The restart is an explicit zeroing upload rather than a blend weight:
    /// a lane that kept its samples would fade the frame's radiance in at
    /// `1/(n+1)`, which is exactly the stale-energy leak this gate exists to
    /// prevent.
    pub(crate) fn reconcile_gi_history_epochs(
        &self,
        views: &[GiViewKey],
        epochs: prism_render_architecture::history::HistoryEpochs,
        runtime: &RenderRuntime<I>,
    ) where
        I::Device: Send + Sync + 'static,
        I::Queue: FrameSync,
    {
        let mut cache = self
            .view_lanes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for key in views {
            let Some(lane) = cache.lanes.get_mut(key) else {
                continue;
            };
            if !crate::lighting::gi_history_is_current(epochs, lane.epochs, lane.shader_version) {
                zero_history(runtime.queue(), lane.history);
            }
            lane.epochs = epochs;
            lane.shader_version = crate::lighting::GI_TEMPORAL_SHADER_VERSION;
        }
    }
}

/// One view's GI temporal blend dispatch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GiTemporalPass {
    /// Pipeline shared by every lane.
    pub pipeline: prism_render_driver::ComputePipelineId,
    /// Group bound to this view's history and output.
    pub bind_group: prism_render_driver::BindGroupId,
    /// This view's history buffer, so the frame graph can order the write.
    pub history: prism_render_driver::BufferId,
    /// Frame-global blend parameters (surface count, cap, reset).
    pub params: prism_render_driver::BufferId,
    /// Number of surfaces to blend.
    pub surfaces: u32,
}

impl GiTemporalPass {
    /// Workgroups of [`WORKGROUP_SIZE`] invocations that cover `surfaces`.
    pub(crate) fn workgroups(&self) -> u32 {
        self.surfaces.div_ceil(WORKGROUP_SIZE)
    }
}

/// One à-trous level of the GI spatial filter, for one view.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GiDenoisePass {
    /// Pipeline shared by every lane and level.
    pub pipeline: prism_render_driver::ComputePipelineId,
    /// Group bound to this level's read table, write table, the published surface
    /// table and this level's parameters.
    pub bind_group: prism_render_driver::BindGroupId,
    /// Workgroups of [`GI_DENOISE_WORKGROUP_X`] invocations that cover `cell_count`.
    pub workgroups: u32,
}

/// The parameter record of one à-trous level: `counts` and `gates`, both `vec4`.
///
/// Mirrors `DenoiseParams` in [`GI_DENOISE_WGSL`]. The gates are uploaded rather
/// than compiled in so a frame can retune them without a shader permutation, and
/// so the CPU mirror and the shader are fed the same numbers from one place.
fn gi_denoise_param_record(grid: GiCellGrid, stride: u32) -> [u8; GI_DENOISE_PARAM_BYTES as usize] {
    let counts = [grid.cells_x, grid.cells_y, grid.cell_count, stride];
    let gates = [
        GI_DENOISE_PLANE_METRES,
        GI_DENOISE_NORMAL_COS,
        GI_DENOISE_NORMAL_POWER,
        GI_DENOISE_PLANE_SIGMA_SCALE,
    ];
    let mut record = [0u8; GI_DENOISE_PARAM_BYTES as usize];
    record[..16].copy_from_slice(bytemuck::cast_slice(&counts));
    record[16..].copy_from_slice(bytemuck::cast_slice(&gates));
    record
}

/// Allocates one view's scratch table, its three parameter records and the three
/// level groups.
///
/// Called once per lane, on the first frame that asks for the filter: a world that
/// never opts in allocates none of it. The scratch table is zeroed here so an
/// uncovered cell reads as the zero radiance the trace left, even before the first
/// dispatch writes over it.
fn create_denoise_lane(
    device: &(dyn RenderDevice + Send + Sync),
    queue: &dyn RenderQueue,
    bundle: &LightingGpuBundle,
    output: prism_render_driver::BufferId,
) -> GiDenoiseLane {
    let scratch = device.create_buffer(&BufferDescriptor::new(
        OUTPUT_BYTES,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    ));
    zero_fill(queue, scratch, OUTPUT_BYTES);
    // One record per level rather than one buffer with three offsets: a wgpu
    // uniform binding's offset must be 256-byte aligned, and a 32-byte stride can
    // never satisfy that.
    let params = core::array::from_fn(|_| {
        device.create_buffer(&BufferDescriptor {
            label: Some("lighting-gi-denoise-params".into()),
            size: GI_DENOISE_PARAM_BYTES,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });
    let groups = core::array::from_fn(|level| {
        // Level 0 and 2 read the traced table and write the scratch; level 1 reads
        // the scratch back and writes the traced table. An odd number of levels
        // therefore ends in the scratch, which is exactly the table
        // `denoise_output` publishes.
        let (source, destination) = if level % 2 == 0 {
            (output, scratch)
        } else {
            (scratch, output)
        };
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("lighting-gi-denoise-bind-group".into()),
            layout: Some(bundle.gi_denoise_layout),
            entries: vec![
                buffer_binding(0, source, OUTPUT_BYTES),
                buffer_binding(1, destination, OUTPUT_BYTES),
                buffer_binding(2, bundle.surfaces, SURFACE_BYTES),
                buffer_binding(3, params[level], GI_DENOISE_PARAM_BYTES),
            ],
        })
    });
    GiDenoiseLane {
        scratch,
        params,
        groups,
        grid: None,
    }
}

impl<I> Resource for LightingGpuState<I> where I: prism_render_driver::Instance + 'static {}

#[derive(Debug)]
struct LightTableReconciliation {
    removed: Vec<LightSceneHandle>,
    insertions: usize,
}

fn validate_light_table_reconciliation<T>(
    table: &IncrementalGpuTable<T>,
    slots: &BTreeMap<LightSceneHandle, GpuTableHandle>,
    handles: &[LightSceneHandle],
    payloads: &[T],
) -> Result<LightTableReconciliation, LightingGpuPrepareError>
where
    T: GpuTablePayload,
{
    if handles.len() != payloads.len() {
        return Err(LightingGpuPrepareError::IdentityPayloadMismatch);
    }
    let incoming = handles.iter().copied().collect::<BTreeSet<_>>();
    if incoming.len() != handles.len()
        || slots
            .values()
            .copied()
            .any(|gpu_handle| table.get(gpu_handle).is_none())
    {
        return Err(LightingGpuPrepareError::IdentityPayloadMismatch);
    }
    Ok(LightTableReconciliation {
        removed: slots
            .keys()
            .filter(|handle| !incoming.contains(handle))
            .copied()
            .collect(),
        insertions: handles
            .iter()
            .filter(|handle| !slots.contains_key(handle))
            .count(),
    })
}

fn apply_light_table_reconciliation<T>(
    table: &mut IncrementalGpuTable<T>,
    slots: &mut BTreeMap<LightSceneHandle, GpuTableHandle>,
    reconciliation: LightTableReconciliation,
    handles: &[LightSceneHandle],
    payloads: &[T],
) where
    T: GpuTablePayload + Copy,
{
    for handle in reconciliation.removed {
        let gpu_handle = slots
            .remove(&handle)
            .expect("validated light slot must remain present until commit");
        assert!(
            table.retire(gpu_handle),
            "validated light slot must remain live until commit"
        );
    }
    for (&handle, &payload) in handles.iter().zip(payloads) {
        if let Some(&gpu_handle) = slots.get(&handle) {
            assert!(
                table.update(gpu_handle, payload),
                "validated light slot must remain live until commit"
            );
        } else {
            slots.insert(handle, table.insert(payload));
        }
    }
}

fn reconcile_light_table<T>(
    table: &mut IncrementalGpuTable<T>,
    slots: &mut BTreeMap<LightSceneHandle, GpuTableHandle>,
    handles: &[LightSceneHandle],
    payloads: &[T],
) -> Result<(), LightingGpuPrepareError>
where
    T: GpuTablePayload + Copy,
{
    let reconciliation = validate_light_table_reconciliation(table, slots, handles, payloads)?;
    apply_light_table_reconciliation(table, slots, reconciliation, handles, payloads);
    Ok(())
}

fn rebuild_light_tables(
    cache: &mut LightUploadCache,
    domain: GpuSubmissionDomain,
    directional_handles: &[LightSceneHandle],
    directionals: &[LightingDirectionalInput],
    punctual_handles: &[LightSceneHandle],
    punctuals: &[LightingPunctualInput],
    area_handles: &[LightSceneHandle],
    areas: &[LightingAreaInput],
) {
    cache.directionals = IncrementalGpuTable::default();
    cache.punctuals = IncrementalGpuTable::default();
    cache.areas = IncrementalGpuTable::default();
    cache.directionals.invalidate_gpu_copy(domain);
    cache.punctuals.invalidate_gpu_copy(domain);
    cache.areas.invalidate_gpu_copy(domain);
    cache.directional_slots.clear();
    cache.punctual_slots.clear();
    cache.area_slots.clear();
    for (&handle, &payload) in directional_handles.iter().zip(directionals) {
        let gpu_handle = cache.directionals.insert(payload);
        cache.directional_slots.insert(handle, gpu_handle);
    }
    for (&handle, &payload) in punctual_handles.iter().zip(punctuals) {
        let gpu_handle = cache.punctuals.insert(payload);
        cache.punctual_slots.insert(handle, gpu_handle);
    }
    for (&handle, &payload) in area_handles.iter().zip(areas) {
        let gpu_handle = cache.areas.insert(payload);
        cache.area_slots.insert(handle, gpu_handle);
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_light_upload_transaction<F>(
    cache: &mut LightUploadCache,
    domain: GpuSubmissionDomain,
    completed: CompletionProof,
    reset_gpu_copy: bool,
    expected_submission: SubmissionProof,
    directional_handles: &[LightSceneHandle],
    directionals: &[LightingDirectionalInput],
    punctual_handles: &[LightSceneHandle],
    punctuals: &[LightingPunctualInput],
    area_handles: &[LightSceneHandle],
    areas: &[LightingAreaInput],
    wait_idle: F,
) -> Result<(usize, usize, usize, LightUploadToken), LightingGpuPrepareError>
where
    F: FnOnce() -> bool,
{
    assert_eq!(expected_submission.domain(), domain);
    let directional_reconciliation = validate_light_table_reconciliation(
        &cache.directionals,
        &cache.directional_slots,
        directional_handles,
        directionals,
    )?;
    let punctual_reconciliation = validate_light_table_reconciliation(
        &cache.punctuals,
        &cache.punctual_slots,
        punctual_handles,
        punctuals,
    )?;
    let area_reconciliation =
        validate_light_table_reconciliation(&cache.areas, &cache.area_slots, area_handles, areas)?;

    let compact = !reset_gpu_copy
        && (cache
            .directionals
            .projected_capacity_after_reclaim(completed, directional_reconciliation.insertions)
            > MAX_DIRECTIONALS
            || cache
                .punctuals
                .projected_capacity_after_reclaim(completed, punctual_reconciliation.insertions)
                > MAX_PUNCTUALS
            || cache
                .areas
                .projected_capacity_after_reclaim(completed, area_reconciliation.insertions)
                > MAX_AREAS);
    if compact && !wait_idle() {
        return Err(LightingGpuPrepareError::QueueCompletionUnconfirmed);
    }

    if reset_gpu_copy || compact {
        rebuild_light_tables(
            cache,
            domain,
            directional_handles,
            directionals,
            punctual_handles,
            punctuals,
            area_handles,
            areas,
        );
    } else {
        cache.directionals.reclaim_completed(completed);
        cache.punctuals.reclaim_completed(completed);
        cache.areas.reclaim_completed(completed);
        apply_light_table_reconciliation(
            &mut cache.directionals,
            &mut cache.directional_slots,
            directional_reconciliation,
            directional_handles,
            directionals,
        );
        apply_light_table_reconciliation(
            &mut cache.punctuals,
            &mut cache.punctual_slots,
            punctual_reconciliation,
            punctual_handles,
            punctuals,
        );
        apply_light_table_reconciliation(
            &mut cache.areas,
            &mut cache.area_slots,
            area_reconciliation,
            area_handles,
            areas,
        );
    }

    cache.next_upload_token = cache
        .next_upload_token
        .checked_add(1)
        .expect("light upload token exhausted");
    let token = LightUploadToken(cache.next_upload_token);
    cache.pending = Some(PendingLightUpload {
        token,
        expected_submission,
        directional: cache.directionals.plan_upload(),
        punctual: cache.punctuals.plan_upload(),
        area: cache.areas.plan_upload(),
    });
    Ok((
        cache.directionals.live_len(),
        cache.punctuals.live_len(),
        cache.areas.live_len(),
        token,
    ))
}

fn acknowledge_pending_light_uploads(
    cache: &mut LightUploadCache,
    token: LightUploadToken,
    submission: SubmissionProof,
) -> bool {
    let Some(pending) = cache.pending.as_ref() else {
        return false;
    };
    if pending.token != token
        || pending.expected_submission != submission
        || !cache
            .directionals
            .can_acknowledge_upload(&pending.directional, submission)
        || !cache
            .punctuals
            .can_acknowledge_upload(&pending.punctual, submission)
        || !cache
            .areas
            .can_acknowledge_upload(&pending.area, submission)
    {
        return false;
    }

    let pending = cache
        .pending
        .take()
        .expect("validated light upload transaction must remain pending until commit");
    assert!(cache
        .directionals
        .acknowledge_upload(&pending.directional, submission));
    assert!(cache
        .punctuals
        .acknowledge_upload(&pending.punctual, submission));
    assert!(cache.areas.acknowledge_upload(&pending.area, submission));
    true
}

#[cfg(test)]
mod prepare_tests {
    use super::*;
    use crate::lighting::{
        LightingReceiverFootprints, LightingSurfaceInput, LightingTraceSceneInput,
        LightingTriangleRadiance,
    };
    use prism_render_architecture::lighting::contract::{FrameResourceBudget, Tier};
    use prism_render_architecture::ray_scene::{Bvh, GpuBvhBuffers, Triangle};
    use prism_render_driver::{self as rhi, Instance};
    use prism_render_driver_null::{NullAdapter, NullDevice, NullInstance, NullQueue, NullSurface};

    struct BufferWrite {
        buffer: rhi::BufferId,
        offset: u64,
        data: Vec<u8>,
    }

    // Observe host uploads only: these tests do not execute any GPU shader.
    #[derive(Default)]
    struct RecordingQueue {
        writes: Mutex<Vec<BufferWrite>>,
        reject_idle: core::sync::atomic::AtomicBool,
    }

    impl RenderQueue for RecordingQueue {
        fn write_buffer(&self, buffer: rhi::BufferId, offset: u64, data: &[u8]) {
            self.writes.lock().unwrap().push(BufferWrite {
                buffer,
                offset,
                data: data.to_vec(),
            });
        }

        fn write_texture(
            &self,
            destination: rhi::TextureWrite,
            data: &[u8],
            layout: rhi::ImageDataLayout,
        ) {
            NullQueue::new().write_texture(destination, data, layout);
        }

        fn submit(&self, buffers: &[rhi::CommandBuffer]) {
            NullQueue::new().submit(buffers);
        }
    }

    impl FrameSync for RecordingQueue {
        fn submit_tracked(&self, buffers: &[rhi::CommandBuffer]) -> rhi::CompletionToken {
            NullQueue::new().submit_tracked(buffers)
        }

        fn wait_for(&self, token: &(dyn core::any::Any + Send + Sync)) -> bool {
            NullQueue::new().wait_for(token)
        }

        fn wait_idle(&self) -> bool {
            !self.reject_idle.load(core::sync::atomic::Ordering::Relaxed)
                && NullQueue::new().wait_idle()
        }

        fn on_submitted_work_done(&self, callback: Box<dyn FnOnce() + Send + 'static>) {
            NullQueue::new().on_submitted_work_done(callback);
        }
    }

    struct RecordingInstance;

    impl Instance for RecordingInstance {
        type Adapter = NullAdapter;
        type Device = NullDevice;
        type Queue = RecordingQueue;
        type Surface = NullSurface;

        fn enumerate_adapters(&self) -> Vec<Self::Adapter> {
            NullInstance::new().enumerate_adapters()
        }

        fn request_adapter(&self, options: &rhi::RequestAdapterOptions) -> Option<Self::Adapter> {
            NullInstance::new().request_adapter(options)
        }

        fn request_adapter_for_surface(
            &self,
            options: &rhi::RequestAdapterOptions,
            surface: &Self::Surface,
        ) -> Option<Self::Adapter> {
            NullInstance::new().request_adapter_for_surface(options, surface)
        }

        fn create_device(
            &self,
            adapter: &Self::Adapter,
            descriptor: &rhi::DeviceDescriptor,
        ) -> Result<(Self::Device, Self::Queue), rhi::DeviceError> {
            let (device, _) = NullInstance::new().create_device(adapter, descriptor)?;
            Ok((device, RecordingQueue::default()))
        }

        fn create_surface<W>(
            &self,
            window: Arc<W>,
            device: &Self::Device,
            _queue: &Self::Queue,
        ) -> Result<Self::Surface, rhi::SurfaceError>
        where
            W: raw_window_handle::HasWindowHandle
                + raw_window_handle::HasDisplayHandle
                + Send
                + Sync
                + 'static,
        {
            NullInstance::new().create_surface(window, device, &NullQueue::new())
        }
    }

    fn setup() -> (
        RenderRuntime<RecordingInstance>,
        LightingGpuState<RecordingInstance>,
    ) {
        let mut runtime =
            RenderRuntime::headless(RecordingInstance, rhi::Extent3d::new_2d(4, 4)).unwrap();
        let state = LightingGpuState::new(&mut runtime).unwrap();
        runtime.queue().writes.lock().unwrap().clear();
        (runtime, state)
    }

    fn plan(candidate_source: GiCandidateSource) -> LightingPlan {
        LightingPlan {
            tier: Tier::Balanced,
            recipes: vec![RecipeId::SpecializedDeterministic, RecipeId::WorldRestir],
            candidate_source,
            partition: Default::default(),
            budget: FrameResourceBudget::default(),
            rejected: Vec::new(),
        }
    }

    fn surfaces(count: usize) -> ExtractedLightingInputs {
        ExtractedLightingInputs {
            surfaces: vec![LightingSurfaceInput::default(); count],
            // WorldRestir now requires an explicit, one-to-one material slot
            // mapping. Keep the low-level lighting fixtures canonical instead
            // of making the production staging path silently accept an
            // unresolvable GI identity.
            surface_material_indices: (0..count as u32).collect(),
            ..Default::default()
        }
    }

    fn trace_inputs(surface_count: usize, rays_per_surface: u32) -> ExtractedLightingInputs {
        let triangle = Triangle::new([-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [0.0, 1.0, -1.0], 7);
        let mut inputs = surfaces(surface_count);
        inputs.trace_scene = Some(LightingTraceSceneInput::new(
            Arc::new(GpuBvhBuffers::from_bvh(&Bvh::build(&[triangle]))),
            (0..surface_count)
                .map(|index| (1_u64 << 40) + index as u64)
                .collect(),
            LightingReceiverFootprints::Explicit(vec![None; surface_count].into()),
            rays_per_surface,
            0.001,
            10.0,
            Arc::from([LightingTriangleRadiance {
                primitive_id: 7,
                rgb: [2.0, 3.0, 4.0],
            }]),
            1,
        ));
        inputs
    }

    fn assert_rejected_atomically(
        rejected_plan: &LightingPlan,
        rejected_inputs: &ExtractedLightingInputs,
        expected: LightingGpuPrepareError,
    ) {
        let (runtime, state) = setup();
        let valid_plan = plan(GiCandidateSource::SoftwareBvhGpu);
        let valid_inputs = trace_inputs(2, 3);
        state
            .prepare(&valid_plan, &valid_inputs, 1, &runtime)
            .unwrap();
        assert!(state.pass(&valid_plan).is_some());
        let previous_token = state
            .light_upload
            .lock()
            .unwrap()
            .pending
            .as_ref()
            .unwrap()
            .token;
        let previous_radiance = state
            .radiance_upload
            .lock()
            .unwrap()
            .packed
            .clone()
            .unwrap();
        runtime.queue().writes.lock().unwrap().clear();

        assert_eq!(
            state.prepare(rejected_plan, rejected_inputs, 2, &runtime),
            Err(expected)
        );
        assert!(runtime.queue().writes.lock().unwrap().is_empty());
        {
            let prepared = state.prepared.lock().unwrap();
            assert_eq!(prepared.surface_count, 2);
            assert_eq!(prepared.candidate_rays_per_surface, 3);
            assert!(prepared.bundle.is_none());
        }
        assert!(state.pass(&valid_plan).is_none());
        assert!(state.pass(rejected_plan).is_none());
        assert_eq!(
            state
                .light_upload
                .lock()
                .unwrap()
                .pending
                .as_ref()
                .unwrap()
                .token,
            previous_token
        );
        assert!(Arc::ptr_eq(
            state
                .radiance_upload
                .lock()
                .unwrap()
                .packed
                .as_ref()
                .unwrap(),
            &previous_radiance,
        ));

        state
            .prepare(&valid_plan, &valid_inputs, 3, &runtime)
            .unwrap();
        assert!(state.pass(&valid_plan).is_some());
        assert!(!runtime.queue().writes.lock().unwrap().is_empty());
    }

    #[test]
    fn prepare_surface_capacity_accepts_neighbors_and_rejects_overflow_atomically() {
        let plan = plan(GiCandidateSource::Disabled);
        let (runtime, state) = setup();
        assert!(state.pass(&plan).is_none());
        for count in [0, 1, MAX_LIGHTING_SURFACES - 1, MAX_LIGHTING_SURFACES] {
            state.prepare(&plan, &surfaces(count), 1, &runtime).unwrap();
            assert_eq!(state.prepared.lock().unwrap().surface_count, count as u32);
            assert_eq!(
                state.pass(&plan).map(|pass| pass.candidate_surface_count),
                Some(count as u32)
            );
        }
        assert_rejected_atomically(
            &plan,
            &surfaces(MAX_LIGHTING_SURFACES + 1),
            LightingGpuPrepareError::SurfaceCapacityExceeded {
                requested: MAX_LIGHTING_SURFACES + 1,
                capacity: MAX_LIGHTING_SURFACES,
            },
        );
    }

    #[test]
    fn prepare_host_candidate_capacity_preserves_tail_and_valid_neighbors() {
        let plan = plan(GiCandidateSource::HostProvided);
        let (runtime, state) = setup();
        for count in [
            0,
            1,
            GI_CANDIDATES_PER_SURFACE - 1,
            GI_CANDIDATES_PER_SURFACE,
        ] {
            let mut inputs = surfaces(3);
            inputs.gi_candidates = vec![
                vec![],
                vec![LightingGiCandidateInput::default(); count],
                vec![LightingGiCandidateInput::default()],
            ];
            if let Some(last) = inputs.gi_candidates[1].last_mut() {
                last.radiance = [17.0, 19.0, 23.0];
            }
            let staged = stage_lighting_inputs(&plan, &inputs, None, 0).unwrap();
            assert_eq!(staged.candidates.len(), 3 * GI_CANDIDATES_PER_SURFACE);
            assert_eq!(staged.surfaces[0].candidate_range[..2], [0, 0]);
            assert_eq!(staged.surfaces[1].candidate_range[..2], [64, count as u32]);
            assert_eq!(staged.surfaces[2].candidate_range[..2], [128, 1]);
            if count > 0 {
                assert_eq!(
                    staged.candidates[GI_CANDIDATES_PER_SURFACE + count - 1].radiance,
                    [17.0, 19.0, 23.0]
                );
            }
            runtime.queue().writes.lock().unwrap().clear();
            state.prepare(&plan, &inputs, 1, &runtime).unwrap();
            let bundle = state.bundle.current();
            let writes = runtime.queue().writes.lock().unwrap();
            let uploaded = writes
                .iter()
                .find(|write| write.buffer == bundle.candidates)
                .unwrap();
            assert_eq!(uploaded.offset, 0);
            assert_eq!(
                uploaded.data.as_slice(),
                cast_slice::<_, u8>(&staged.candidates)
            );
        }
        let mut overflow = surfaces(3);
        overflow.gi_candidates = vec![
            vec![],
            vec![LightingGiCandidateInput::default(); 65],
            vec![LightingGiCandidateInput::default()],
        ];
        assert_rejected_atomically(
            &plan,
            &overflow,
            LightingGpuPrepareError::HostCandidateCapacityExceeded {
                surface_index: 1,
                requested: 65,
                capacity: 64,
            },
        );
    }

    #[test]
    fn prepare_host_candidate_batch_alignment_rejects_missing_and_extra_batches() {
        let plan = plan(GiCandidateSource::HostProvided);
        for batches in [0, 2] {
            let mut inputs = surfaces(1);
            inputs.gi_candidates = vec![vec![]; batches];
            assert_rejected_atomically(
                &plan,
                &inputs,
                LightingGpuPrepareError::HostCandidateBatchCountMismatch {
                    surfaces: 1,
                    batches,
                },
            );
        }
    }

    #[test]
    fn stage_material_surface_mapping_is_sorted_for_shader_lookup() {
        let plan = plan(GiCandidateSource::HostProvided);
        let mut inputs = surfaces(3);
        inputs.surface_material_indices = vec![42, 7, 19];
        inputs.gi_candidates = vec![vec![]; 3];

        let staged = stage_lighting_inputs(&plan, &inputs, None, 0).unwrap();

        assert_eq!(
            staged
                .material_lighting_surfaces
                .iter()
                .map(|entry| (entry.material_index, entry.lighting_surface_index))
                .collect::<Vec<_>>(),
            vec![(7, 1), (19, 2), (42, 0)]
        );
    }

    #[test]
    fn stage_material_surface_mapping_requires_a_complete_active_gi_relation() {
        let plan = plan(GiCandidateSource::HostProvided);
        let mut inputs = surfaces(2);
        inputs.surface_material_indices.clear();
        inputs.gi_candidates = vec![Vec::new(); 2];

        match stage_lighting_inputs(&plan, &inputs, None, 0) {
            Err(error) => assert_eq!(
                error,
                LightingGpuPrepareError::SurfaceMaterialMappingCountMismatch {
                    surfaces: 2,
                    mappings: 0,
                }
            ),
            Ok(_) => panic!("mapping is required"),
        }
    }

    #[test]
    fn stage_material_surface_mapping_rejects_invalid_and_duplicate_slots() {
        let plan = plan(GiCandidateSource::Disabled);

        let mut invalid = surfaces(1);
        invalid.surface_material_indices = vec![INVALID_LIGHTING_SURFACE_INDEX];
        match stage_lighting_inputs(&plan, &invalid, None, 0) {
            Err(error) => assert_eq!(
                error,
                LightingGpuPrepareError::InvalidSurfaceMaterialMapping {
                    surface_index: 0,
                    material_index: INVALID_LIGHTING_SURFACE_INDEX,
                }
            ),
            Ok(_) => panic!("invalid sentinel must be rejected"),
        }

        let mut duplicate = surfaces(2);
        duplicate.surface_material_indices = vec![11, 11];
        match stage_lighting_inputs(&plan, &duplicate, None, 0) {
            Err(error) => assert_eq!(
                error,
                LightingGpuPrepareError::DuplicateSurfaceMaterialMapping { material_index: 11 }
            ),
            Ok(_) => panic!("duplicate slot must be rejected"),
        }
    }

    #[test]
    fn prepare_software_ray_capacity_accepts_neighbors_and_rejects_zero_or_overflow() {
        let plan = plan(GiCandidateSource::SoftwareBvhGpu);
        let (runtime, state) = setup();
        for rays in [1, 63, 64] {
            let inputs = trace_inputs(1, rays);
            let staged = stage_lighting_inputs(&plan, &inputs, None, 1).unwrap();
            assert_eq!(staged.surfaces[0].candidate_range, [0, rays, 0, 256]);
            state.prepare(&plan, &inputs, 1, &runtime).unwrap();
            assert_eq!(state.pass(&plan).unwrap().candidate_rays_per_surface, rays);
        }
        for rays in [0, 65] {
            assert_rejected_atomically(
                &plan,
                &trace_inputs(1, rays),
                LightingGpuPrepareError::SoftwareRayCapacityExceeded {
                    requested: rays,
                    capacity: 64,
                },
            );
        }
    }

    #[test]
    fn prepare_trace_requires_scene_and_aligned_surface_ids() {
        let plan = plan(GiCandidateSource::SoftwareBvhGpu);
        assert_rejected_atomically(
            &plan,
            &surfaces(1),
            LightingGpuPrepareError::TracePreparation(TracePreparationError::NoScene),
        );
        let mut inputs = trace_inputs(1, 1);
        inputs.trace_scene.as_mut().unwrap().surface_ids.clear();
        assert_rejected_atomically(
            &plan,
            &inputs,
            LightingGpuPrepareError::TracePreparation(
                TracePreparationError::SurfaceIdCountMismatch {
                    surfaces: 1,
                    ids: 0,
                },
            ),
        );
    }

    #[test]
    fn prepare_radiance_pack_errors_are_structured_and_atomic() {
        let plan = plan(GiCandidateSource::SoftwareBvhGpu);
        let mut malformed = trace_inputs(1, 1);
        Arc::make_mut(&mut malformed.trace_scene.as_mut().unwrap().bvh)
            .triangles
            .push(0);
        assert_rejected_atomically(
            &plan,
            &malformed,
            LightingGpuPrepareError::TracePreparation(TracePreparationError::Trace(
                crate::lighting_trace_gpu::TraceGpuError::MalformedPackedLength,
            )),
        );
        let mut missing = trace_inputs(1, 1);
        missing.trace_scene.as_mut().unwrap().outgoing_radiance = Arc::from([]);
        assert_rejected_atomically(
            &plan,
            &missing,
            LightingGpuPrepareError::TracePreparation(
                TracePreparationError::RadianceCountMismatch {
                    triangles: 1,
                    radiance: 0,
                },
            ),
        );
        for invalid in [f32::NAN, f32::INFINITY, -1.0] {
            let mut inputs = trace_inputs(1, 1);
            inputs.trace_scene.as_mut().unwrap().outgoing_radiance =
                Arc::from([LightingTriangleRadiance {
                    primitive_id: 7,
                    rgb: [invalid, 0.0, 0.0],
                }]);
            assert_rejected_atomically(
                &plan,
                &inputs,
                LightingGpuPrepareError::TracePreparation(TracePreparationError::InvalidRadiance(
                    0,
                )),
            );
        }
        let mut wrong_id = trace_inputs(1, 1);
        wrong_id.trace_scene.as_mut().unwrap().outgoing_radiance =
            Arc::from([LightingTriangleRadiance {
                primitive_id: 9,
                rgb: [1.0; 3],
            }]);
        assert_rejected_atomically(
            &plan,
            &wrong_id,
            LightingGpuPrepareError::TracePreparation(
                TracePreparationError::RadiancePrimitiveSetMismatch {
                    radiance_id: 9,
                    packed_id: 7,
                },
            ),
        );
    }

    #[test]
    fn prepare_radiance_capacity_checks_exact_limit_and_cached_packing() {
        let capacity = TRACE_RADIANCE_BYTES as usize / core::mem::size_of::<[f32; 4]>();
        for count in [0, capacity - 1, capacity] {
            assert_eq!(validate_radiance_capacity(count, capacity), Ok(()));
        }
        assert_eq!(
            validate_radiance_capacity(capacity + 1, capacity),
            Err(LightingGpuPrepareError::RadianceCapacityExceeded {
                requested: capacity + 1,
                capacity
            },)
        );
        let plan = plan(GiCandidateSource::SoftwareBvhGpu);
        let inputs = trace_inputs(1, 1);
        let packed = inputs
            .trace_scene
            .as_ref()
            .unwrap()
            .packed_outgoing_radiance()
            .unwrap();
        assert!(Arc::ptr_eq(
            &packed,
            stage_lighting_inputs(&plan, &inputs, None, 1)
                .unwrap()
                .radiance
                .as_ref()
                .unwrap()
        ));
        assert!(matches!(
            stage_lighting_inputs(&plan, &inputs, None, 0),
            Err(LightingGpuPrepareError::RadianceCapacityExceeded {
                requested: 1,
                capacity: 0
            },)
        ));
        assert!(stage_lighting_inputs(&plan, &inputs, None, 1).is_ok());
    }

    #[test]
    fn prepare_light_identity_error_does_not_upload_valid_radiance_first() {
        let mut inputs = trace_inputs(1, 1);
        inputs
            .directionals
            .push(LightingDirectionalInput::default());
        assert_rejected_atomically(
            &plan(GiCandidateSource::SoftwareBvhGpu),
            &inputs,
            LightingGpuPrepareError::IdentityPayloadMismatch,
        );
        inputs.directionals.clear();
        inputs.punctuals.push(LightingPunctualInput::default());
        assert_rejected_atomically(
            &plan(GiCandidateSource::SoftwareBvhGpu),
            &inputs,
            LightingGpuPrepareError::IdentityPayloadMismatch,
        );
        inputs.punctuals.clear();
        inputs.areas.push(LightingAreaInput::default());
        assert_rejected_atomically(
            &plan(GiCandidateSource::SoftwareBvhGpu),
            &inputs,
            LightingGpuPrepareError::IdentityPayloadMismatch,
        );
        // Equal lengths still require canonical identity validation inside the
        // light-table transaction, before even a valid radiance upload.
        inputs.areas.push(LightingAreaInput::default());
        inputs.area_handles = vec![LightSceneHandle::new(5, 1); 2];
        assert_rejected_atomically(
            &plan(GiCandidateSource::SoftwareBvhGpu),
            &inputs,
            LightingGpuPrepareError::IdentityPayloadMismatch,
        );
    }

    #[test]
    fn prepare_compaction_wait_failure_blocks_stale_pass_without_uploads() {
        let (runtime, state) = setup();
        let plan = plan(GiCandidateSource::SoftwareBvhGpu);
        let mut full = trace_inputs(2, 3);
        full.directionals = vec![LightingDirectionalInput::default(); MAX_DIRECTIONALS];
        full.directional_handles = (0..MAX_DIRECTIONALS)
            .map(|index| LightSceneHandle::new(index as u32, 1))
            .collect();
        state.prepare(&plan, &full, 1, &runtime).unwrap();
        let previous_token = state
            .light_upload
            .lock()
            .unwrap()
            .pending
            .as_ref()
            .unwrap()
            .token;
        let mut replacement = trace_inputs(1, 1);
        replacement.directionals = vec![LightingDirectionalInput::default()];
        replacement.directional_handles = vec![LightSceneHandle::new(10_000, 1)];
        runtime.queue().writes.lock().unwrap().clear();
        runtime
            .queue()
            .reject_idle
            .store(true, core::sync::atomic::Ordering::Relaxed);
        assert_eq!(
            state.prepare(&plan, &replacement, 2, &runtime),
            Err(LightingGpuPrepareError::QueueCompletionUnconfirmed),
        );
        assert!(runtime.queue().writes.lock().unwrap().is_empty());
        assert!(state.pass(&plan).is_none());
        {
            let prepared = state.prepared.lock().unwrap();
            assert_eq!(prepared.surface_count, 2);
            assert_eq!(prepared.candidate_rays_per_surface, 3);
            assert!(prepared.bundle.is_none());
        }
        {
            let cache = state.light_upload.lock().unwrap();
            assert_eq!(cache.pending.as_ref().unwrap().token, previous_token);
            assert_eq!(cache.directional_slots.len(), MAX_DIRECTIONALS);
            assert!(cache
                .directional_slots
                .contains_key(&full.directional_handles[0]));
        }
        runtime
            .queue()
            .reject_idle
            .store(false, core::sync::atomic::Ordering::Relaxed);
        state.prepare(&plan, &replacement, 3, &runtime).unwrap();
        assert_eq!(state.pass(&plan).unwrap().candidate_surface_count, 1);
        assert_eq!(state.prepared.lock().unwrap().candidate_rays_per_surface, 1);
    }

    #[test]
    fn prepare_ignores_inactive_candidate_sources_and_reuses_valid_radiance_upload() {
        let (runtime, state) = setup();
        let mut inputs = trace_inputs(1, 65);
        inputs.gi_candidates = vec![vec![LightingGiCandidateInput::default(); 65]];
        let disabled = plan(GiCandidateSource::Disabled);
        state.prepare(&disabled, &inputs, 1, &runtime).unwrap();
        let host = plan(GiCandidateSource::HostProvided);
        inputs.gi_candidates[0].clear();
        state.prepare(&host, &inputs, 2, &runtime).unwrap();
        let software = plan(GiCandidateSource::SoftwareBvhGpu);
        inputs.gi_candidates[0].resize(65, LightingGiCandidateInput::default());
        inputs.trace_scene.as_mut().unwrap().rays_per_surface = 1;
        state.prepare(&software, &inputs, 3, &runtime).unwrap();
        let bundle = state.bundle.current();
        assert!(runtime
            .queue()
            .writes
            .lock()
            .unwrap()
            .iter()
            .any(|write| write.buffer == bundle.radiance));
        runtime.queue().writes.lock().unwrap().clear();
        state.prepare(&software, &inputs, 4, &runtime).unwrap();
        assert!(!runtime
            .queue()
            .writes
            .lock()
            .unwrap()
            .iter()
            .any(|write| write.buffer == bundle.radiance));
    }

    #[test]
    fn prepare_pass_rejects_mismatched_plan_and_replayed_bundle_until_reprepare() {
        let (mut runtime, state) = setup();
        let inputs = trace_inputs(1, 1);
        let software = plan(GiCandidateSource::SoftwareBvhGpu);
        state.prepare(&software, &inputs, 1, &runtime).unwrap();
        assert!(state.pass(&software).is_some());
        assert!(state.pass(&plan(GiCandidateSource::HostProvided)).is_none());
        let mut other_recipes = software.clone();
        other_recipes.recipes = vec![RecipeId::WorldRestir];
        assert!(state.pass(&other_recipes).is_none());
        runtime.recover_device().unwrap();
        assert!(state.pass(&software).is_none());
        state.prepare(&software, &inputs, 2, &runtime).unwrap();
        assert!(state.pass(&software).is_some());
        let bundle = state.bundle.current();
        assert!(runtime
            .queue()
            .writes
            .lock()
            .unwrap()
            .iter()
            .any(|write| write.buffer == bundle.radiance));
    }

    #[test]
    fn target_pass_rejects_non_finite_camera_view_position() {
        let (runtime, state) = setup();
        let plan = plan(GiCandidateSource::HostProvided);
        let mut inputs = surfaces(1);
        inputs.gi_candidates = vec![Vec::new()];
        state.prepare(&plan, &inputs, 1, &runtime).unwrap();
        let target = RenderTarget::new(runtime.device(), rhi::Extent3d::new_2d(4, 4));
        assert!(state
            .target_pass(
                &plan,
                &target,
                &runtime,
                [f32::NAN, 0.0, 0.0],
                LightingCompositeMaterialBuffers::default(),
                None,
            )
            .is_none());
    }

    #[test]
    fn native_response_bindings_are_target_sized_on_null_backend() {
        let (runtime, state) = setup();
        let plan = plan(GiCandidateSource::Disabled);
        state
            .prepare(&plan, &surfaces(1), 1, &runtime)
            .expect("native lighting preparation on Null");
        let target = RenderTarget::new(runtime.device(), rhi::Extent3d::new_2d(4, 4));
        let device = runtime.device();
        let headers = device.create_buffer(&rhi::BufferDescriptor::new(
            MATERIAL_HEADER_BYTES,
            rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_DST,
        ));
        let parameters = device.create_buffer(&rhi::BufferDescriptor::new(
            MATERIAL_PARAMETER_WORD_BYTES,
            rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_DST,
        ));
        let execution_plans = device.create_buffer(&rhi::BufferDescriptor::new(
            MATERIAL_PLAN_ROW_BYTES,
            rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_DST,
        ));
        let execution_programs = device.create_buffer(&rhi::BufferDescriptor::new(
            MATERIAL_PROGRAM_ROW_BYTES,
            rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_DST,
        ));
        state.set_composite_material_resources(Some(LightingCompositeMaterialResourceIds {
            headers,
            parameters,
            execution_plans,
            execution_programs,
            optical_programs: execution_plans,
            optical_programs_size_bytes: MATERIAL_OPTICAL_PROGRAM_ROW_BYTES,
            optical_nodes: execution_programs,
            optical_nodes_size_bytes: MATERIAL_OPTICAL_NODE_ROW_BYTES,
            texture_rows: headers,
            texture_rows_size_bytes: MATERIAL_TEXTURE_ROW_BYTES,
            vt_page_table: parameters,
            vt_page_table_size_bytes: MATERIAL_VT_PAGE_TABLE_BYTES,
            vt_config: execution_plans,
            vt_config_size_bytes: MATERIAL_VT_CONFIG_BYTES,
            vt_atlas_view: target.view(),
            vt_sampler: device.create_sampler(&rhi::SamplerDescriptor::default()),
            device_generation: runtime.device_generation(),
            publication_generation: 1,
            material_version: 1,
            execution_version: 1,
            material_epoch: 1,
            vt_publication_generation: 1,
            texture_binding_version: 1,
            texture_image_version: 1,
        }));
        let pass = state
            .target_pass(
                &plan,
                &target,
                &runtime,
                [0.0; 3],
                LightingCompositeMaterialBuffers {
                    headers: Some(headers),
                    headers_size_bytes: MATERIAL_HEADER_BYTES,
                    parameters: Some(parameters),
                    parameters_size_bytes: MATERIAL_PARAMETER_WORD_BYTES,
                    texture_rows: Some(headers),
                    texture_rows_size_bytes: MATERIAL_TEXTURE_ROW_BYTES,
                    execution_plans: Some(execution_plans),
                    execution_plans_size_bytes: MATERIAL_PLAN_ROW_BYTES,
                    execution_programs: Some(execution_programs),
                    execution_programs_size_bytes: MATERIAL_PROGRAM_ROW_BYTES,
                    optical_programs: Some(execution_plans),
                    optical_programs_size_bytes: MATERIAL_OPTICAL_PROGRAM_ROW_BYTES,
                    optical_nodes: Some(execution_programs),
                    optical_nodes_size_bytes: MATERIAL_OPTICAL_NODE_ROW_BYTES,
                    material_version: 1,
                    execution_version: 1,
                    material_epoch: 1,
                    vt_publication_generation: 1,
                    texture_binding_version: 1,
                    texture_image_version: 1,
                },
                None,
            )
            .expect("native response bindings are admitted on Null");

        assert!(pass.composite_target_bind_group.is_some());
        assert!(pass.surface_identity_bind_group.is_some());
        assert!(pass.composite_material_bind_group.is_some());
        assert_ne!(pass.response_output, BufferId::from_parts(0, 0));
        assert_eq!(
            pass.response_output,
            target.surface_identity_buffer(),
            "SurfaceIdentity and canonical response must share one physical target buffer"
        );
        assert_eq!(
            pass.response_output_size_bytes,
            16 * COMPOSITE_RESPONSE_BYTES_PER_PIXEL
        );
        assert!(
            !pass.run_gi,
            "disabled GI must not add a second response producer"
        );
    }
}

#[cfg(test)]
mod light_table_tests {
    use super::*;
    use prism_render_architecture::lighting::UploadPolicy;

    fn canonical(slot: u32, generation: u32) -> LightSceneHandle {
        LightSceneHandle::new(slot, generation)
    }

    fn submission(value: u64) -> SubmissionProof {
        lighting_submission_domain(0)
            .submission(value)
            .expect("test submission is nonzero")
    }

    fn directional(value: f32) -> LightingDirectionalInput {
        LightingDirectionalInput {
            illuminance: [value, value, value],
            ..LightingDirectionalInput::default()
        }
    }

    fn area(value: f32) -> LightingAreaInput {
        LightingAreaInput {
            origin: [value, 1.0, 0.0, 0.0],
            vector_a: [0.0, -1.0, 0.0, 0.0],
            vector_b: [1.0, 0.0, 0.0, 0.0],
            vector_c: [0.0, 0.0, 1.0, 0.0],
            radiance: [value, value, value, 0.0],
            shape: [0.5, 0.5, 0.0, 0.0],
            shape_kind: [0, 1, 0, 0],
        }
    }

    #[test]
    fn area_payload_abi_matches_the_wgsl_vec4_layout() {
        assert_eq!(
            core::mem::size_of::<LightingAreaInput>(),
            7 * core::mem::size_of::<[f32; 4]>()
        );
        assert_eq!(core::mem::align_of::<LightingAreaInput>(), 4);
        assert_eq!(
            bytemuck::bytes_of(&area(2.0)).len(),
            AREA_BYTES as usize / MAX_AREAS
        );
    }

    #[test]
    fn area_edits_preserve_gpu_slots_and_remove_to_neutral() {
        let mut table = IncrementalGpuTable::new(UploadPolicy::default()).unwrap();
        let mut slots = BTreeMap::new();
        let first = canonical(20, 1);
        let second = canonical(21, 1);
        reconcile_light_table(
            &mut table,
            &mut slots,
            &[first, second],
            &[area(1.0), area(2.0)],
        )
        .unwrap();
        let first_gpu = slots[&first];
        let second_gpu = slots[&second];
        assert_eq!((first_gpu.slot(), second_gpu.slot()), (0, 1));
        let initial = table.plan_upload();
        assert_eq!(initial.ranges()[0].elements, 0..2);
        assert!(table.acknowledge_upload(&initial, submission(1)));

        reconcile_light_table(
            &mut table,
            &mut slots,
            &[first, second],
            &[area(3.0), area(2.0)],
        )
        .unwrap();
        let update = table.plan_upload();
        assert_eq!(update.ranges()[0].elements, 0..1);
        assert!(table.acknowledge_upload(&update, submission(2)));

        reconcile_light_table(&mut table, &mut slots, &[second], &[area(2.0)]).unwrap();
        assert!(!slots.contains_key(&first));
        assert_eq!(
            table.payloads()[first_gpu.slot() as usize],
            LightingAreaInput::default()
        );
        assert_eq!(slots[&second], second_gpu);
    }

    #[test]
    fn malformed_area_table_does_not_mutate_directional_or_punctual_tables() {
        let mut cache = LightUploadCache::default();
        let directional_handle = canonical(30, 1);
        let punctual_handle = canonical(31, 1);
        let area_handle = canonical(32, 1);
        let result = prepare_light_upload_transaction(
            &mut cache,
            lighting_submission_domain(0),
            lighting_submission_domain(0).completion(0),
            false,
            submission(1),
            &[directional_handle],
            &[directional(1.0)],
            &[punctual_handle],
            &[LightingPunctualInput::default()],
            &[area_handle],
            &[],
            || panic!("malformed area input must fail before compaction"),
        );
        assert_eq!(
            result,
            Err(LightingGpuPrepareError::IdentityPayloadMismatch)
        );
        assert!(cache.directional_slots.is_empty());
        assert!(cache.punctual_slots.is_empty());
        assert!(cache.area_slots.is_empty());
    }

    #[test]
    fn area_table_rejection_keeps_the_three_table_transaction_pending() {
        let mut cache = LightUploadCache::default();
        cache.directionals.insert(directional(1.0));
        cache.punctuals.insert(LightingPunctualInput::default());
        cache.areas.insert(area(1.0));
        let token = LightUploadToken(1);
        cache.pending = Some(PendingLightUpload {
            token,
            expected_submission: submission(1),
            directional: cache.directionals.plan_upload(),
            punctual: cache.punctuals.plan_upload(),
            area: cache.areas.plan_upload(),
        });
        cache
            .areas
            .invalidate_gpu_copy(GpuSubmissionDomain::new(1, LIGHTING_QUEUE_DOMAIN));

        assert!(!acknowledge_pending_light_uploads(
            &mut cache,
            token,
            submission(1)
        ));
        assert!(cache.pending.is_some());
        assert!(!cache.directionals.plan_upload().is_empty());
        assert!(!cache.punctuals.plan_upload().is_empty());
        assert!(!cache.areas.plan_upload().is_empty());
    }

    #[test]
    fn canonical_edits_preserve_gpu_slots_and_remove_to_neutral() {
        let mut table = IncrementalGpuTable::new(UploadPolicy::default()).unwrap();
        let mut slots = BTreeMap::new();
        let first = canonical(10, 1);
        let second = canonical(11, 1);
        reconcile_light_table(
            &mut table,
            &mut slots,
            &[first, second],
            &[directional(1.0), directional(2.0)],
        )
        .unwrap();
        let first_gpu = slots[&first];
        let second_gpu = slots[&second];
        assert_eq!((first_gpu.slot(), second_gpu.slot()), (0, 1));

        let initial = table.plan_upload();
        assert_eq!(initial.ranges()[0].elements, 0..2);
        assert!(table.acknowledge_upload(&initial, submission(1)));
        reconcile_light_table(
            &mut table,
            &mut slots,
            &[first, second],
            &[directional(1.0), directional(3.0)],
        )
        .unwrap();
        let update = table.plan_upload();
        assert_eq!(update.ranges()[0].elements, 1..2);
        assert!(table.acknowledge_upload(&update, submission(2)));

        reconcile_light_table(&mut table, &mut slots, &[second], &[directional(3.0)]).unwrap();
        assert!(!slots.contains_key(&first));
        assert_eq!(table.live_len(), 1);
        assert_eq!(
            table.payloads()[first_gpu.slot() as usize],
            LightingDirectionalInput::default()
        );
        assert_eq!(slots[&second], second_gpu);
    }

    #[test]
    fn malformed_identity_payload_pairs_are_rejected_atomically() {
        let mut table = IncrementalGpuTable::default();
        let mut slots = BTreeMap::new();
        let handle = canonical(3, 1);
        assert_eq!(
            reconcile_light_table(&mut table, &mut slots, &[handle], &[]),
            Err(LightingGpuPrepareError::IdentityPayloadMismatch)
        );
        assert_eq!(table.live_len(), 0);
        assert_eq!(
            reconcile_light_table(
                &mut table,
                &mut slots,
                &[handle, handle],
                &[directional(1.0), directional(2.0)],
            ),
            Err(LightingGpuPrepareError::IdentityPayloadMismatch)
        );
        assert_eq!(table.live_len(), 0);
    }

    #[test]
    fn malformed_second_table_does_not_mutate_the_first_table() {
        let mut cache = LightUploadCache::default();
        let directional_handle = canonical(10, 1);
        let punctual_handle = canonical(11, 1);
        let result = prepare_light_upload_transaction(
            &mut cache,
            lighting_submission_domain(0),
            lighting_submission_domain(0).completion(0),
            false,
            submission(1),
            &[directional_handle],
            &[directional(1.0)],
            &[punctual_handle],
            &[],
            &[],
            &[],
            || panic!("malformed input must fail before compaction"),
        );
        assert_eq!(
            result,
            Err(LightingGpuPrepareError::IdentityPayloadMismatch)
        );
        assert!(cache.directional_slots.is_empty());
        assert!(cache.punctual_slots.is_empty());
        assert_eq!(cache.directionals.capacity(), 0);
        assert_eq!(cache.punctuals.capacity(), 0);
    }

    #[test]
    fn light_upload_acknowledgement_is_all_or_nothing_when_one_table_rejects() {
        let mut cache = LightUploadCache::default();
        cache.directionals.insert(directional(1.0));
        cache.punctuals.insert(LightingPunctualInput::default());
        let directional = cache.directionals.plan_upload();
        let punctual = cache.punctuals.plan_upload();
        let token = LightUploadToken(1);
        cache.pending = Some(PendingLightUpload {
            token,
            expected_submission: submission(1),
            directional,
            punctual,
            area: cache.areas.plan_upload(),
        });

        cache
            .punctuals
            .invalidate_gpu_copy(GpuSubmissionDomain::new(1, LIGHTING_QUEUE_DOMAIN));
        assert!(!acknowledge_pending_light_uploads(
            &mut cache,
            token,
            submission(1)
        ));

        assert!(cache.pending.is_some());
        assert!(!cache.directionals.plan_upload().is_empty());
        assert!(!cache.punctuals.plan_upload().is_empty());
    }

    #[test]
    fn acknowledgement_validates_both_tables_before_committing_either() {
        let mut cache = LightUploadCache::default();
        cache.directionals.insert(directional(1.0));
        cache.punctuals.insert(LightingPunctualInput::default());
        let token = LightUploadToken(1);
        cache.pending = Some(PendingLightUpload {
            token,
            expected_submission: submission(1),
            directional: cache.directionals.plan_upload(),
            punctual: cache.punctuals.plan_upload(),
            area: cache.areas.plan_upload(),
        });
        cache
            .punctuals
            .invalidate_gpu_copy(GpuSubmissionDomain::new(1, LIGHTING_QUEUE_DOMAIN));

        assert!(!acknowledge_pending_light_uploads(
            &mut cache,
            token,
            submission(1)
        ));
        assert!(!cache.directionals.plan_upload().is_empty());
        assert!(cache.pending.is_some());
    }

    #[test]
    fn old_submission_cannot_acknowledge_a_new_upload_token() {
        let mut cache = LightUploadCache::default();
        cache.directionals.insert(directional(1.0));
        let first = cache.directionals.plan_upload();
        cache.pending = Some(PendingLightUpload {
            token: LightUploadToken(1),
            expected_submission: submission(1),
            directional: first,
            punctual: cache.punctuals.plan_upload(),
            area: cache.areas.plan_upload(),
        });
        cache.pending = Some(PendingLightUpload {
            token: LightUploadToken(2),
            expected_submission: submission(1),
            directional: cache.directionals.plan_upload(),
            punctual: cache.punctuals.plan_upload(),
            area: cache.areas.plan_upload(),
        });

        assert!(
            acknowledge_pending_light_uploads(&mut cache, LightUploadToken(1), submission(1))
                == false
        );
        assert!(cache.pending.is_some());
        assert!(!cache.directionals.plan_upload().is_empty());
    }

    #[test]
    fn compaction_wait_failure_keeps_both_tables_and_slot_maps_unchanged() {
        let mut cache = LightUploadCache::default();
        let old_directional_handles = (0..MAX_DIRECTIONALS)
            .map(|index| canonical(index as u32, 1))
            .collect::<Vec<_>>();
        let old_punctual_handles = (MAX_DIRECTIONALS..MAX_PUNCTUALS * 2)
            .map(|index| canonical(index as u32, 1))
            .collect::<Vec<_>>();
        let directional_payloads = vec![directional(1.0); MAX_DIRECTIONALS];
        let punctual_payloads = vec![LightingPunctualInput::default(); MAX_PUNCTUALS];
        reconcile_light_table(
            &mut cache.directionals,
            &mut cache.directional_slots,
            &old_directional_handles,
            &directional_payloads,
        )
        .unwrap();
        reconcile_light_table(
            &mut cache.punctuals,
            &mut cache.punctual_slots,
            &old_punctual_handles,
            &punctual_payloads,
        )
        .unwrap();
        let new_directional = canonical(10_000, 1);
        let new_punctual = canonical(20_000, 1);
        let result = prepare_light_upload_transaction(
            &mut cache,
            lighting_submission_domain(0),
            lighting_submission_domain(0).completion(0),
            false,
            submission(1),
            &[new_directional],
            &[directional(2.0)],
            &[new_punctual],
            &[LightingPunctualInput::default()],
            &[],
            &[],
            || false,
        );
        assert_eq!(
            result,
            Err(LightingGpuPrepareError::QueueCompletionUnconfirmed)
        );
        assert_eq!(cache.directionals.capacity() as usize, MAX_DIRECTIONALS);
        assert_eq!(cache.punctuals.capacity() as usize, MAX_PUNCTUALS);
        assert!(cache
            .directional_slots
            .contains_key(&old_directional_handles[0]));
        assert!(cache.punctual_slots.contains_key(&old_punctual_handles[0]));
        assert!(!cache.directional_slots.contains_key(&new_directional));
        assert!(!cache.punctual_slots.contains_key(&new_punctual));
    }

    #[test]
    fn empty_table_recovery_stages_an_empty_rebuild_transaction() {
        let mut cache = LightUploadCache::default();
        let (_, _, _, token) = prepare_light_upload_transaction(
            &mut cache,
            lighting_submission_domain(1),
            lighting_submission_domain(1).completion(0),
            true,
            lighting_submission_domain(1).submission(1).unwrap(),
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            || panic!("recovery must not wait for idle"),
        )
        .unwrap();
        let pending = cache.pending.as_ref().unwrap();
        assert!(pending.directional.is_empty());
        assert!(pending.punctual.is_empty());
        assert!(acknowledge_pending_light_uploads(
            &mut cache,
            token,
            lighting_submission_domain(1).submission(1).unwrap(),
        ));
        assert!(cache.pending.is_none());
    }

    #[test]
    fn light_upload_transaction_returns_live_counts_not_allocated_capacity() {
        let mut cache = LightUploadCache::default();
        let domain = lighting_submission_domain(1);
        let first = canonical(1, 1);
        let second = canonical(2, 1);

        let (_, _, _, first_token) = prepare_light_upload_transaction(
            &mut cache,
            domain,
            domain.completion(0),
            true,
            domain.submission(1).unwrap(),
            &[first, second],
            &[directional(1.0), directional(2.0)],
            &[],
            &[],
            &[],
            &[],
            || panic!("initial light upload must not wait for idle"),
        )
        .unwrap();
        assert!(acknowledge_pending_light_uploads(
            &mut cache,
            first_token,
            domain.submission(1).unwrap(),
        ));

        let (directional_count, punctual_count, area_count, second_token) =
            prepare_light_upload_transaction(
                &mut cache,
                domain,
                domain.completion(1),
                false,
                domain.submission(2).unwrap(),
                &[first],
                &[directional(3.0)],
                &[],
                &[],
                &[],
                &[],
                || panic!("stable light-table update must not compact"),
            )
            .unwrap();
        assert_eq!((directional_count, punctual_count, area_count), (1, 0, 0));
        assert_eq!(cache.directionals.capacity(), 2);
        assert_eq!(cache.directionals.live_len(), 1);
        assert!(acknowledge_pending_light_uploads(
            &mut cache,
            second_token,
            domain.submission(2).unwrap(),
        ));
    }

    #[test]
    fn replacing_pending_plans_after_a_skipped_submit_preserves_dirty_work() {
        let mut cache = LightUploadCache::default();
        cache.directionals.insert(directional(1.0));
        cache.pending = Some(PendingLightUpload {
            token: LightUploadToken(1),
            expected_submission: submission(1),
            directional: cache.directionals.plan_upload(),
            punctual: cache.punctuals.plan_upload(),
            area: cache.areas.plan_upload(),
        });
        cache.pending = Some(PendingLightUpload {
            token: LightUploadToken(2),
            expected_submission: submission(1),
            directional: cache.directionals.plan_upload(),
            punctual: cache.punctuals.plan_upload(),
            area: cache.areas.plan_upload(),
        });

        assert!(!acknowledge_pending_light_uploads(
            &mut cache,
            LightUploadToken(1),
            submission(1),
        ));
        assert!(cache.pending.is_some());
        assert!(!cache.directionals.plan_upload().is_empty());
    }
}

fn write_table_plan<T, Q>(
    queue: &Q,
    buffer: prism_render_driver::BufferId,
    table: &IncrementalGpuTable<T>,
    plan: &UploadPlan,
    base_offset: u64,
) where
    T: GpuTablePayload,
    Q: RenderQueue,
{
    for range in plan.ranges() {
        let bytes = table
            .payload_bytes(range.elements.clone())
            .expect("upload plan range must be within the table payload");
        debug_assert_eq!(bytes.len() as u64, range.byte_len);
        queue.write_buffer(buffer, base_offset + range.byte_offset, bytes);
    }
}

fn storage_layout(binding: u32, min_binding_size: u64, read_only: bool) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: Some(min_binding_size),
        },
        count: None,
    }
}

/// Uniform binding of a fixed minimum size.
///
/// `min_binding_size` is a contract, not a hint: a smaller buffer fails group
/// creation instead of reading past the end of a uniform in a shader.
fn uniform_layout_of(binding: u32, min_binding_size: u64) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: Some(min_binding_size),
        },
        count: None,
    }
}

fn uniform_layout(binding: u32) -> BindGroupLayoutEntry {
    uniform_layout_of(binding, PARAM_BYTES)
}

fn uniform_buffer_layout(binding: u32, min_binding_size: u64) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: Some(min_binding_size),
        },
        count: None,
    }
}

fn camera_view_layout(binding: u32) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: Some(CAMERA_VIEW_BYTES),
        },
        count: None,
    }
}

fn lobe_budget_layout(binding: u32) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: Some(LOBE_SAMPLE_BUDGET_BYTES),
        },
        count: None,
    }
}

fn buffer_binding(
    binding: u32,
    buffer: prism_render_driver::BufferId,
    size: u64,
) -> BindGroupEntry {
    BindGroupEntry {
        binding,
        resource: BindingResource::Buffer {
            buffer,
            offset: 0,
            size: Some(size),
        },
    }
}

/// Builds the composite group-0 entries, including the reflection lane.
///
/// One builder feeds both the per-frame camera bind group and the bundle's
/// initial group, so the reflection bindings cannot be present in one and
/// missing in the other. Every reflection entry is a texture, a sampler or the
/// 16-byte uniform — never a storage buffer — which keeps
/// [`composite_storage_buffer_count`] at the baseline `8` (`9` bindless).
fn composite_static_bind_group_entries(
    params: BufferId,
    lights: BufferId,
    gi_output: BufferId,
    lobe_sample_budget: BufferId,
    camera_view: BufferId,
    reflection: crate::reflection::resources::ReflectionBindings,
) -> Vec<BindGroupEntry> {
    vec![
        buffer_binding(0, params, PARAM_BYTES),
        buffer_binding(1, lights, LIGHT_TABLES_BYTES),
        BindGroupEntry {
            binding: crate::reflection::ENV_CUBE_BINDING,
            resource: BindingResource::TextureView(reflection.environment),
        },
        BindGroupEntry {
            binding: crate::reflection::IRRADIANCE_CUBE_BINDING,
            resource: BindingResource::TextureView(reflection.irradiance),
        },
        buffer_binding(4, gi_output, OUTPUT_BYTES),
        buffer_binding(5, camera_view, CAMERA_VIEW_BYTES),
        buffer_binding(6, lobe_sample_budget, LOBE_SAMPLE_BUDGET_BYTES),
        BindGroupEntry {
            binding: crate::reflection::ENV_SAMPLER_BINDING,
            resource: BindingResource::Sampler(reflection.sampler),
        },
        BindGroupEntry {
            binding: crate::reflection::DFG_LUT_BINDING,
            resource: BindingResource::TextureView(reflection.dfg),
        },
        BindGroupEntry {
            binding: crate::reflection::REFLECTION_UNIFORM_BINDING,
            resource: BindingResource::Buffer {
                buffer: reflection.uniforms,
                offset: 0,
                size: Some(crate::reflection::REFLECTION_UNIFORM_BYTES),
            },
        },
    ]
}

fn build_bundle<D: prism_render_driver::RenderDevice, Q: RenderQueue>(
    device: &D,
    queue: &Q,
    shading_quality: ShadingQuality,
    aov: bool,
) -> LightingGpuBundle {
    let gi_output = device.create_buffer(&BufferDescriptor {
        label: Some("lighting-gi-output".into()),
        size: OUTPUT_BYTES,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    // `COPY_SRC` exists so a test can read back the one word that decides
    // whether the frame publishes cells or material slots (`params.gi`); it does
    // not change what the pass writes.
    let params = device.create_buffer(&BufferDescriptor {
        label: Some("lighting-params".into()),
        size: PARAM_BYTES,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let camera_view = device.create_buffer(&BufferDescriptor {
        label: Some("lighting-camera-view".into()),
        size: CAMERA_VIEW_BYTES,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let lobe_sample_budget = device.create_buffer(&BufferDescriptor {
        label: Some("lighting-lobe-sample-budget".into()),
        size: LOBE_SAMPLE_BUDGET_BYTES,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let lobe_budget = GpuLobeSampleBudget::for_quality(shading_quality);
    queue.write_buffer(lobe_sample_budget, 0, bytes_of(&lobe_budget));
    // The reflection lane is allocated with the bundle and starts in its
    // absent state (black cubes, flags = 0), so the very first frame is
    // bindable and its reflection contribution is exactly zero.
    let reflection = crate::reflection::resources::ReflectionTargets::create(device, queue);
    let lights = device.create_buffer(&BufferDescriptor {
        label: Some("lighting-light-tables".into()),
        size: LIGHT_TABLES_BYTES,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let candidates = device.create_buffer(&BufferDescriptor {
        label: Some("lighting-gi-candidates".into()),
        size: GI_CANDIDATE_BYTES,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let surfaces = device.create_buffer(&BufferDescriptor {
        label: Some("lighting-surfaces".into()),
        size: SURFACE_BYTES,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let material_lighting_surfaces = device.create_buffer(&BufferDescriptor {
        label: Some("lighting-material-surface-map".into()),
        size: MATERIAL_LIGHTING_SURFACE_BYTES,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let radiance = device.create_buffer(&BufferDescriptor {
        label: Some("lighting-trace-radiance".into()),
        size: TRACE_RADIANCE_BYTES,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let gi_shader = device.create_shader_module(&ShaderModuleDescriptor::wgsl(GI_SHADER));
    let gi_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("lighting-gi-layout".into()),
        entries: vec![
            storage_layout(0, OUTPUT_BYTES, false),
            uniform_layout(1),
            storage_layout(2, GI_CANDIDATE_BYTES, true),
            storage_layout(3, SURFACE_BYTES, true),
        ],
    });
    let gi_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("lighting-gi-pipeline-layout".into()),
        bind_group_layouts: vec![gi_layout],
        push_constant_ranges: Vec::new(),
    });
    let gi_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some("lighting-gi-compute".into()),
        layout: Some(gi_pipeline_layout),
        module: gi_shader,
        entry_point: "main".into(),
    });
    let gi_bind_group = device.create_bind_group(&BindGroupDescriptor {
        label: Some("lighting-gi-bind-group".into()),
        layout: Some(gi_layout),
        entries: vec![
            buffer_binding(0, gi_output, OUTPUT_BYTES),
            buffer_binding(1, params, PARAM_BYTES),
            buffer_binding(2, candidates, GI_CANDIDATE_BYTES),
            buffer_binding(3, surfaces, SURFACE_BYTES),
        ],
    });
    let gi_temporal_params = device.create_buffer(&BufferDescriptor {
        label: Some("lighting-gi-temporal-params".into()),
        size: GI_TEMPORAL_PARAM_BYTES,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let gi_temporal_shader =
        device.create_shader_module(&ShaderModuleDescriptor::wgsl(GI_TEMPORAL_BLEND_WGSL));
    let gi_temporal_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("lighting-gi-temporal-layout".into()),
        entries: vec![
            storage_layout(0, GI_HISTORY_BYTES, false),
            storage_layout(1, OUTPUT_BYTES, false),
            storage_layout(2, SURFACE_BYTES, true),
            uniform_layout_of(3, GI_TEMPORAL_PARAM_BYTES),
        ],
    });
    let gi_temporal_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("lighting-gi-temporal-pipeline-layout".into()),
        bind_group_layouts: vec![gi_temporal_layout],
        push_constant_ranges: Vec::new(),
    });
    let gi_temporal_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some("lighting-gi-temporal-compute".into()),
        layout: Some(gi_temporal_pipeline_layout),
        module: gi_temporal_shader,
        entry_point: "main".into(),
    });
    // The spatial filter runs on the same two lane buffers the temporal blend
    // owns, one as the read side and one as the write side, plus the published
    // surface table and one level's parameters: four storage buffers and no
    // sampled texture.
    let gi_denoise_shader =
        device.create_shader_module(&ShaderModuleDescriptor::wgsl(GI_DENOISE_WGSL));
    let gi_denoise_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("lighting-gi-denoise-layout".into()),
        entries: vec![
            storage_layout(0, OUTPUT_BYTES, true),
            storage_layout(1, OUTPUT_BYTES, false),
            storage_layout(2, SURFACE_BYTES, true),
            uniform_layout_of(3, GI_DENOISE_PARAM_BYTES),
        ],
    });
    let gi_denoise_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("lighting-gi-denoise-pipeline-layout".into()),
        bind_group_layouts: vec![gi_denoise_layout],
        push_constant_ranges: Vec::new(),
    });
    let gi_denoise_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some("lighting-gi-denoise-compute".into()),
        layout: Some(gi_denoise_pipeline_layout),
        module: gi_denoise_shader,
        entry_point: "main".into(),
    });

    let capabilities = device.capabilities();
    let max_storage_buffers = capabilities
        .limits
        .max_storage_buffers_per_shader_stage;
    let composite_material_bindless = composite_bindless_admissible(
        capabilities
            .features
            .contains(prism_render_driver::Features::BINDLESS),
        max_storage_buffers,
    );
    let composite_shader_source =
        build_composite_shader_source(None, composite_material_bindless);
    let composite_shader = device.create_shader_module(&ShaderModuleDescriptor {
        label: Some("lighting-composite-shader".into()),
        source: ShaderSource::Wgsl(Cow::Owned(composite_shader_source)),
    });
    // AOV plane stack bound at group 1 binding 8. The plain variant never reads
    // it, but the group still has to satisfy the layout entry, so it always
    // binds this 1x1 placeholder instead of an incomplete group.
    let composite_aov_placeholder = device.create_texture(&TextureDescriptor {
        label: Some("lighting-composite-aov-placeholder".into()),
        size: Extent3d::new_2d(1, 1),
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: COMPOSITE_HDR_FORMAT,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
    });
    let composite_aov_placeholder_view =
        device.create_texture_view(composite_aov_placeholder, &TextureViewDescriptor::default());
    let composite_shader_aov = aov.then(|| {
        device.create_shader_module(&ShaderModuleDescriptor {
            label: Some("lighting-composite-shader-aov".into()),
            source: ShaderSource::Wgsl(Cow::Owned(build_composite_shader_source_with_aov(
                None,
                composite_material_bindless,
                true,
            ))),
        })
    });
    // Checked before any layout object exists: a violation must be a readable
    // panic naming the count, not a wgpu validation error from
    // `create_pipeline_layout` that kills every frame.
    check_composite_storage_budget(composite_material_bindless, max_storage_buffers);
    let composite_static_layout =
        device.create_bind_group_layout(&composite_static_layout_descriptor());
    let composite_target_layout =
        device.create_bind_group_layout(&composite_target_layout_descriptor());
    let composite_material_layout = device.create_bind_group_layout(
        &composite_material_layout_descriptor_for(composite_material_bindless),
    );
    // The shadow contract is group 3. Its layout is always declared so the
    // pipeline layout is independent of per-frame shadow availability; the
    // fallback binding below makes the group always bindable.
    let composite_shadow_layout =
        device.create_bind_group_layout(&crate::shadow::map::shadow_bind_group_layout_descriptor());
    let composite_shadow_fallback_bind_group = {
        let texture =
            device.create_texture(&crate::shadow::map::shadow_texture_descriptor(1, 1));
        let view = device.create_texture_view(
            texture,
            &crate::shadow::map::shadow_array_view_descriptor(1),
        );
        let sampler = device.create_sampler(&crate::shadow::map::shadow_sampler_descriptor());
        let uniforms = device.create_buffer(&prism_render_driver::BufferDescriptor {
            label: Some("lighting-composite-shadow-fallback-uniforms".into()),
            size: crate::shadow::composite::SHADOW_UNIFORM_BYTES as u64,
            usage: prism_render_driver::BufferUsages::UNIFORM
                | prism_render_driver::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            uniforms,
            0,
            &vec![0u8; crate::shadow::composite::SHADOW_UNIFORM_BYTES],
        );
        let matrices = device.create_buffer(&prism_render_driver::BufferDescriptor {
            label: Some("lighting-composite-shadow-fallback-matrices".into()),
            size: (crate::shadow::composite::SHADOW_MATRIX_COUNT
                * crate::shadow::composite::SHADOW_MATRIX_STRIDE) as u64,
            usage: prism_render_driver::BufferUsages::UNIFORM
                | prism_render_driver::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            matrices,
            0,
            &vec![
                0u8;
                crate::shadow::composite::SHADOW_MATRIX_COUNT
                    * crate::shadow::composite::SHADOW_MATRIX_STRIDE
            ],
        );
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("lighting-composite-shadow-fallback-bind-group".into()),
            layout: Some(composite_shadow_layout),
            entries: vec![
                buffer_binding(
                    0,
                    uniforms,
                    crate::shadow::composite::SHADOW_UNIFORM_BYTES as u64,
                ),
                buffer_binding(
                    1,
                    matrices,
                    (crate::shadow::composite::SHADOW_MATRIX_COUNT
                        * crate::shadow::composite::SHADOW_MATRIX_STRIDE)
                        as u64,
                ),
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::TextureView(view),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::Sampler(sampler),
                },
            ],
        })
    };
    let composite_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("lighting-composite-pipeline-layout".into()),
        bind_group_layouts: vec![
            composite_static_layout,
            composite_target_layout,
            composite_material_layout,
            composite_shadow_layout,
        ],
        push_constant_ranges: Vec::new(),
    });
    let composite_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some("lighting-composite-compute".into()),
        layout: Some(composite_pipeline_layout),
        module: composite_shader,
        entry_point: "main".into(),
    });
    // Same layout, same entry point: only the injected `AOV_ENABLED` constant
    // differs, so the AOV variant cannot drift from the shipped composite.
    let composite_pipeline_aov = composite_shader_aov.map(|module| {
        device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("lighting-composite-compute-aov".into()),
            layout: Some(composite_pipeline_layout),
            module,
            entry_point: "main".into(),
        })
    });
    // Forward+ light cull. Group 0 is its own layout rather than the
    // composite's: the pass reads `params`, the light tables, four GBuffer
    // planes and the tile list, and nothing else. Keeping it separate leaves
    // the composite's four-group pipeline layout — already at the portability
    // floor of `max_bind_groups` — and its pinned storage-buffer count exactly
    // as they were.
    let light_cull_shader = device.create_shader_module(&ShaderModuleDescriptor {
        label: Some("lighting-light-cull-shader".into()),
        source: ShaderSource::Wgsl(Cow::Owned(light_cull_shader_source())),
    });
    let light_cull_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("lighting-light-cull-layout".into()),
        entries: vec![
            uniform_layout(0),
            storage_layout(1, LIGHT_TABLES_BYTES, true),
            texture_layout(2, COMPOSITE_POSITION_X_FORMAT.sample_type()),
            texture_layout(3, COMPOSITE_POSITION_Y_FORMAT.sample_type()),
            texture_layout(4, COMPOSITE_POSITION_Z_FORMAT.sample_type()),
            texture_layout(5, COMPOSITE_NORMAL_FORMAT.sample_type()),
            storage_texture_read_write_layout(6, LIGHT_CULL_TILE_FORMAT),
            storage_layout(7, LIGHT_CULL_OVERFLOW_BYTES, false),
        ],
    });
    let light_cull_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("lighting-light-cull-pipeline-layout".into()),
        bind_group_layouts: vec![light_cull_layout],
        push_constant_ranges: Vec::new(),
    });
    let light_cull_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some("lighting-light-cull-compute".into()),
        layout: Some(light_cull_pipeline_layout),
        module: light_cull_shader,
        entry_point: "main".into(),
    });
    // GI screen-cell build. Same separation argument as the cull above: the
    // pass samples five GBuffer planes and writes one record buffer, so it gets
    // its own group-0 layout and leaves the composite's four-group pipeline
    // layout, its pinned storage-buffer count and its eight bindings untouched.
    let gi_cell_shader = device.create_shader_module(&ShaderModuleDescriptor {
        label: Some("lighting-gi-cell-build-shader".into()),
        source: ShaderSource::Wgsl(Cow::Owned(gi_cell_shader_source())),
    });
    let gi_cell_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("lighting-gi-cell-build-layout".into()),
        entries: vec![
            uniform_layout(0),
            storage_layout(1, LIGHT_TABLES_BYTES, true),
            texture_layout(2, COMPOSITE_POSITION_X_FORMAT.sample_type()),
            texture_layout(3, COMPOSITE_POSITION_Y_FORMAT.sample_type()),
            texture_layout(4, COMPOSITE_POSITION_Z_FORMAT.sample_type()),
            texture_layout(5, COMPOSITE_NORMAL_FORMAT.sample_type()),
            texture_layout(6, COMPOSITE_ALBEDO_FORMAT.sample_type()),
            texture_layout(7, COMPOSITE_SURFACE_ID_FORMAT.sample_type()),
            // `read_write`, not `read`: the same pipeline writes a cell's three
            // words and a background cell's zeros, and one entry has to cover
            // both.
            storage_layout(8, GI_CELL_RECORD_BYTES, false),
        ],
    });
    let gi_cell_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("lighting-gi-cell-build-pipeline-layout".into()),
        bind_group_layouts: vec![gi_cell_layout],
        push_constant_ranges: Vec::new(),
    });
    let gi_cell_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some("lighting-gi-cell-build-compute".into()),
        layout: Some(gi_cell_pipeline_layout),
        module: gi_cell_shader,
        entry_point: "main".into(),
    });
    // Group 1 binding 13 must be bound on every frame, culling or not, because
    // a bind group has to satisfy every entry of its layout. Frames at or below
    // the cap bind this 1x1 placeholder and never read it.
    let light_cull_placeholder = device.create_texture(&TextureDescriptor {
        label: Some("lighting-light-cull-placeholder".into()),
        size: Extent3d::new_2d(1, 1),
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: LIGHT_CULL_TILE_FORMAT,
        usage: TextureUsages::STORAGE_BINDING,
    });
    let light_cull_placeholder_view =
        device.create_texture_view(light_cull_placeholder, &TextureViewDescriptor::default());
    let surface_identity_shader = device.create_shader_module(&ShaderModuleDescriptor {
        label: Some("lighting-surface-identity-shader".into()),
        source: ShaderSource::Wgsl(Cow::Borrowed(include_str!(concat!(
            env!("OUT_DIR"),
            "/surface_identity.wgsl"
        )))),
    });
    let surface_identity_layout =
        device.create_bind_group_layout(&surface_identity_layout_descriptor());
    let surface_identity_pipeline_layout =
        device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("lighting-surface-identity-pipeline-layout".into()),
            bind_group_layouts: vec![surface_identity_layout],
            push_constant_ranges: Vec::new(),
        });
    let surface_identity_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some("lighting-surface-identity-compute".into()),
        layout: Some(surface_identity_pipeline_layout),
        module: surface_identity_shader,
        entry_point: "main".into(),
    });
    let composite_bind_group = device.create_bind_group(&BindGroupDescriptor {
        label: Some("lighting-composite-static-bind-group".into()),
        layout: Some(composite_static_layout),
        entries: composite_static_bind_group_entries(
            params,
            lights,
            gi_output,
            lobe_sample_budget,
            camera_view,
            reflection.bindings,
        ),
    });

    LightingGpuBundle {
        gi_output,
        params,
        lights,
        candidates,
        surfaces,
        material_lighting_surfaces,
        radiance,
        gi_pipeline,
        gi_bind_group,
        gi_layout,
        gi_temporal_params,
        gi_temporal_layout,
        gi_temporal_pipeline,
        gi_denoise_layout,
        gi_denoise_pipeline,
        composite_pipeline,
        composite_pipeline_aov,
        composite_aov_placeholder,
        composite_aov_placeholder_view,
        light_cull_placeholder,
        light_cull_placeholder_view,
        light_cull_pipeline,
        light_cull_layout,
        gi_cell_pipeline,
        gi_cell_layout,
        composite_pipeline_layout,
        surface_identity_pipeline,
        composite_static_layout,
        composite_target_layout,
        surface_identity_layout,
        composite_material_layout,
        composite_shadow_layout,
        composite_shadow_fallback_bind_group,
        composite_material_bindless,
        lobe_sample_budget,
        camera_view,
        composite_bind_group,
        composite_material_resources: None,
        reflection,
    }
}

#[cfg(test)]
mod composite_storage_budget_tests {
    //! Guards the composite compute stage against the storage-buffer ceiling.
    //!
    //! The regression these tests pin: binding the directional cascade matrices
    //! as a storage array pushed the group layouts to nine compute storage
    //! buffers, so `create_pipeline_layout` failed on every adapter that
    //! reports the portability floor and every frame died with it.

    use super::{composite_storage_buffer_count, COMPOSITE_STORAGE_BUFFER_LIMIT};

    #[test]
    fn the_row_form_stays_within_the_storage_buffer_ceiling() {
        let declared = composite_storage_buffer_count(false);
        assert!(
            declared <= COMPOSITE_STORAGE_BUFFER_LIMIT,
            "the row form declares {declared} storage buffers, above the portability floor of \
             {COMPOSITE_STORAGE_BUFFER_LIMIT}"
        );
    }

    #[test]
    fn bindless_is_only_admitted_when_the_adapter_pays_for_its_extra_slot() {
        let row = composite_storage_buffer_count(false);
        let bindless = composite_storage_buffer_count(true);
        assert_eq!(
            bindless,
            row + 1,
            "the bindless form must cost exactly the heap generation table"
        );
        assert!(
            bindless > COMPOSITE_STORAGE_BUFFER_LIMIT,
            "this test only means something while the bindless form is over the floor"
        );
        assert!(
            !super::composite_bindless_admissible(true, COMPOSITE_STORAGE_BUFFER_LIMIT),
            "an adapter at the floor must fall back to the row form"
        );
        assert!(
            super::composite_bindless_admissible(true, bindless),
            "an adapter that can pay for the extra slot must get the bindless form"
        );
        assert!(
            !super::composite_bindless_admissible(false, 64),
            "the feature flag alone is not enough"
        );
    }

    #[test]
    fn the_shadow_group_spends_no_storage_buffer_slots() {
        let with_shadow = composite_storage_buffer_count(false);
        let without_shadow = {
            let groups = [
                super::composite_static_layout_descriptor(),
                super::composite_target_layout_descriptor(),
                super::composite_material_layout_descriptor_for(false),
            ];
            groups
                .iter()
                .flat_map(|group| group.entries.iter())
                .filter(|entry| {
                    entry
                        .visibility
                        .contains(prism_render_driver::ShaderStages::COMPUTE)
                })
                .filter(|entry| {
                    matches!(
                        entry.ty,
                        prism_render_driver::BindingType::Buffer {
                            ty: prism_render_driver::BufferBindingType::Storage { .. },
                            ..
                        }
                    )
                })
                .count() as u32
        };
        assert_eq!(
            with_shadow, without_shadow,
            "the group 3 shadow contract must not consume a storage buffer slot"
        );
    }
}

// The environment-reflection acceptance gates read the real composite pipeline
// (target layout, material group, shadow group, ResponseOutput) through their
// own fixture, so they only need the production pipeline handles. Their bodies
// live in `text/unit` per the repository's test layout rule.
#[cfg(test)]
mod reflection_acceptance_tests {
    include!("../text/unit/lighting_reflection_gpu.rs");
}

#[cfg(test)]
mod reflection_layout_tests {
    include!("../text/unit/lighting_reflection_layout.rs");
}

#[cfg(test)]
mod gi_view_lane_tests {
    include!("../text/unit/lighting_gpu_view_lanes.rs");
}

#[cfg(test)]
mod gi_temporal_lane_tests {
    include!("../text/unit/lighting_gpu_gi_temporal.rs");
}

#[cfg(test)]
mod gi_cell_tests {
    include!("../text/unit/lighting_gpu_gi_cells.rs");
}

#[cfg(test)]
mod gi_cell_build_tests {
    include!("../text/unit/gi_cell_build.rs");
}

#[cfg(test)]
mod gi_cell_publish_tests {
    include!("../text/unit/lighting_gpu_gi_cell_publish.rs");
}

// The bilateral upsample gate: the pure weight function (D1) and the real
// composite reading a cell grid back from the target's HDR attachment (D2).
#[cfg(test)]
mod gi_bilateral_tests {
    include!("../text/unit/gi_bilateral.rs");
}

// What the cell route's four-tap upsample costs a 1080p frame, measured on the
// real composite rather than counted from the source.
#[cfg(test)]
mod gi_cell_perf_tests {
    include!("../text/unit/gi_cell_perf.rs");
}

// The spatial filter: the à-trous gate as a pure function (D1) and the real pass
// over a physical GPU's cell table, including what an off frame costs it (D2).
#[cfg(test)]
mod gi_denoise_tests {
    include!("../text/unit/gi_denoise.rs");
}
