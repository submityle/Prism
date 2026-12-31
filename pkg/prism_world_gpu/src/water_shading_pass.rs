//! Executable render-graph lowering for the water shading attributes.
//!
//! [`crate::water_shading`] computes one [`WaterShadingRecord`] per wet cell —
//! unit normal, view cosine and Schlick Fresnel — and uploads them as a 32-byte
//! storage buffer. [`crate::water_surface`] decides what water exists and welds
//! it into one vertex buffer, one index buffer and one strip per draw. Neither
//! of them can change a pixel on its own. This module is the missing consumer:
//! it declares one raster pass over the water geometry that *reads* those
//! records and writes a colour, so the shading attributes finally modulate the
//! product image instead of sitting in a buffer nobody samples.
//!
//! Nothing is created, uploaded or submitted here. Callers import the physical
//! RHI resources from the device that will record the graph and keep them alive
//! until submission completes, mirroring [`crate::water_render_graph`] and
//! [`crate::planet_terrain_render_graph`].
//!
//! # Records are addressed through a grid, not through vertex order
//!
//! The shading field stores its records in `BTreeMap` order over the lattice
//! coordinates, not in mesh draw order, and the mesh may cover a bounding box
//! with dry holes in it. Indexing records by vertex index would therefore read
//! the wrong cell, and interpolating a record across a quad would smear one
//! cell's normal onto its neighbour. [`WaterShadingCellGrid`] is the explicit
//! bridge: one `u32` per lattice slot inside the wet bounding box, holding the
//! record index **biased by one** so that zero means "no water here". The
//! fragment shader floors the world position to a lattice coordinate, looks the
//! slot up, and `discard`s when it is dry — the earlier pass keeps the pixel.
//!
//! # Command stream
//!
//! Per cell the shading kernel runs a compute dispatch; this pass runs one
//! raster pass. The stream is [`WATER_SHADING_PASS_BIND_COMMANDS`] bindings
//! followed by one `draw_indexed` per mesh strip, exactly as the water-surface
//! lowering prices it: a strip *is* a draw. The five imported buffers are frame
//! invariants — the records, the grid and the two uniforms are bound once, not
//! once per strip — so the command count depends only on the strip count, never
//! on the record count, the wet-cell count or the grid size. A frame with a
//! million records and a frame with one record record the same commands.
//!
//! # Colour and depth
//!
//! Water shading is an overlay on top of the terrain that earlier passes already
//! shaded, so the pass **loads** both attachments:
//!
//! - colour: `color_attachment_load(color, LoadOp::Load)`. The builder's plain
//!   `color_attachment` defaults to `LoadOp::Clear`; using it here would wipe the
//!   terrain, the water-surface pass and every earlier overlay. This is the
//!   regression this module exists to prevent, so the test asserts the recorded
//!   descriptor's load operation rather than trusting the call site.
//! - depth: `depth_attachment_load(depth, DepthLoadOp::Load)`. Submerged terrain
//!   keeps occluding the water recorded above it.
//!
//! # Fail-closed budgets
//!
//! Every size, range and budget is validated before the first graph mutation, so
//! a rejected frame leaves no partial graph. [`WaterShadingPassBudget`] adds the
//! four dimensions this pass is priced in — records, vertices, total bytes and
//! draws — and is admitted *before* a caller allocates anything: the natural
//! place to call [`build_water_shading_render_graph`] is between planning and
//! the first `create_buffer`, and the error variants name the dimension that
//! failed so the caller can refuse the frame instead of shrinking it.
//!
//! # Empty frames
//!
//! A frame with no shading record or no strip is a valid product frame: "nothing
//! is wet" needs no composite, and the pass is not recorded at all. The lowering
//! returns an empty [`RenderGraph`] without importing or binding a zero-length
//! buffer, and the caller's previous frame survives untouched. A strip whose
//! index range is empty is still rejected: that is a malformed strip, not a
//! visibility decision.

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

use crate::water_shading::{WaterShadingField, WATER_SHADING_RECORD_BYTES};
use crate::water_surface::math::WATER_SURFACE_VERTEX_BYTES;
use crate::water_surface::record::WATER_SURFACE_STRIP_KINDS;
use crate::water_surface::topology::WaterSurfaceMesh;

/// The WGSL source of the shading composite, as the crate ships it.
///
/// Re-exported so the device-free compile gate and a renderer that builds its own
/// pipeline read exactly the shader this module's ABI describes.
pub const WATER_SHADING_PASS_WGSL: &str = include_str!("shaders/water_shading_pass.wgsl");

/// The name of the single raster pass the lowering declares.
pub const WATER_SHADING_PASS_NAME: &str = "water shading";

/// Vertex entry point of [`WATER_SHADING_PASS_WGSL`].
pub const WATER_SHADING_PASS_VERTEX_ENTRY: &str = "water_shading_pass_vs";

/// Fragment entry point of [`WATER_SHADING_PASS_WGSL`].
pub const WATER_SHADING_PASS_FRAGMENT_ENTRY: &str = "water_shading_pass_fs";

/// Commands recorded before the first indexed draw.
///
/// One `set_render_pipeline`, one `set_render_bind_group`, one
/// `set_vertex_buffer`, one `set_index_buffer`. Every other binding is part of
/// the bind group, so this count is independent of the record count.
pub const WATER_SHADING_PASS_BIND_COMMANDS: u64 = 4;

/// Physical buffers a non-empty shading frame imports: vertices, indices,
/// shading records, the cell grid and the parameter uniform.
///
/// Aliasing is rejected, so this is also the unique-buffer count.
pub const WATER_SHADING_PASS_BUFFERS: u64 = 5;

/// Bytes per cell in the shading-record buffer (the `water_shading` ABI).
pub const WATER_SHADING_PASS_RECORD_BYTES: u64 = WATER_SHADING_RECORD_BYTES as u64;

/// Bytes per cell in the cell grid: one biased record index.
pub const WATER_SHADING_PASS_GRID_BYTES: u64 = 4;

/// Bytes per index word; a fact about [`IndexFormat::Uint32`], not the mesh.
pub const WATER_SHADING_PASS_INDEX_BYTES: u64 = 4;

/// Bytes of the parameter uniform block.
pub const WATER_SHADING_PASS_UNIFORM_BYTES: u64 = 128;

/// Bytes of one uniform lane; a uniform buffer's lanes are 16-byte aligned.
pub const WATER_SHADING_PASS_UNIFORM_LANE_BYTES: u64 = 16;

/// A grid slot that holds no water.
///
/// Record indices are stored biased by one so that zero is the dry value and a
/// freshly zeroed buffer is a grid with no water rather than a grid whose every
/// slot points at record zero.
pub const WATER_SHADING_PASS_DRY_SLOT: u32 = 0;

/// Q16.16 one, for the style constants below.
pub const WATER_SHADING_PASS_Q16_ONE: i32 = 65_536;

/// Default base colour: `(1/16, 1/4, 3/8)`.
pub const WATER_SHADING_PASS_BASE_Q16: [u32; 3] = [4_096, 16_384, 24_576];

/// Default sky colour: `(1/2, 3/4, 7/8)`.
pub const WATER_SHADING_PASS_SKY_Q16: [u32; 3] = [32_768, 49_152, 57_344];

/// Default ambient term: `3/4`.
pub const WATER_SHADING_PASS_AMBIENT_Q16: u32 = 49_152;

/// Default diffuse term: `1/4`.
pub const WATER_SHADING_PASS_DIFFUSE_Q16: u32 = 16_384;

/// Name used for the imported colour target, in errors and graph diagnostics.
const COLOR_TARGET: &str = "water shading colour target";
/// Name used for the imported depth target.
const DEPTH_TARGET: &str = "water shading depth target";
/// Name used for the imported, welded vertex buffer.
const VERTICES: &str = "water shading vertices";
/// Name used for the imported index buffer.
const INDICES: &str = "water shading indices";
/// Name used for the imported shading-record buffer.
const RECORDS: &str = "water shading records";
/// Name used for the imported cell grid.
const GRID: &str = "water shading grid";
/// Name used for the imported parameter uniform.
const PARAMS: &str = "water shading parameters uniform";

/// The fixed light the diffuse term is measured against, matching the shader's
/// `LIGHT_Q16`.
///
/// Straight up, in Q16.16: the diffuse term measures how far the surface has
/// tilted away from the sky, not towards a scene light. Exposed as an ABI
/// constant so the host twin can be checked against it rather than restating the
/// vector.
pub const WATER_SHADING_PASS_LIGHT_Q16: [i32; 3] = [0, 65_536, 0];

/// Minimum cell size the shading ABI admits, in millimetres.
const MIN_CELL_MM: u32 = 16;

/// Maximum cell size the shading ABI admits, in millimetres.
const MAX_CELL_MM: u32 = 4_096;

/// Closes the loop between draw count and command count without building a
/// graph.
///
/// The stream is [`WATER_SHADING_PASS_BIND_COMMANDS`] bindings followed by one
/// `draw_indexed` per strip.
#[must_use]
pub fn water_shading_pass_command_count(draws: u64) -> u64 {
    WATER_SHADING_PASS_BIND_COMMANDS.saturating_add(draws)
}

/// The material constants of one shading frame, in Q16.16.
///
/// These are deliberately not per-cell data: a frame shades from one base/sky
/// pair, and the per-cell record supplies the Fresnel and the normal that blend
/// them.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WaterShadingPassStyle {
    /// Base (water body) colour, rgb in Q16.16.
    pub base_q16: [u32; 3],
    /// Sky colour the Fresnel term reflects, rgb in Q16.16.
    pub sky_q16: [u32; 3],
    /// Ambient fraction of the light term, in Q16.16.
    pub ambient_q16: u32,
    /// Diffuse fraction of the light term, in Q16.16.
    pub diffuse_q16: u32,
}

impl WaterShadingPassStyle {
    /// The documented default palette: deep teal water under a bright sky, with
    /// a `3/4` ambient and `1/4` diffuse light split.
    pub const DEFAULT: Self = Self {
        base_q16: WATER_SHADING_PASS_BASE_Q16,
        sky_q16: WATER_SHADING_PASS_SKY_Q16,
        ambient_q16: WATER_SHADING_PASS_AMBIENT_Q16,
        diffuse_q16: WATER_SHADING_PASS_DIFFUSE_Q16,
    };

    /// Checks that every channel is at most one and that the light terms sum to
    /// at most one, so `shade_q16` cannot leave `[0, 1]` before its clamp.
    ///
    /// # Errors
    ///
    /// [`WaterShadingPassError::ColourOutOfDomain`] for a channel above one,
    /// [`WaterShadingPassError::LightOutOfDomain`] when ambient plus diffuse
    /// exceeds one.
    pub fn validate(&self) -> Result<(), WaterShadingPassError> {
        for (channel, value) in self.base_q16.iter().chain(self.sky_q16.iter()).enumerate() {
            if *value > WATER_SHADING_PASS_Q16_ONE as u32 {
                return Err(WaterShadingPassError::ColourOutOfDomain {
                    channel: if channel < 3 { "base" } else { "sky" },
                    value: *value,
                });
            }
        }
        if self.ambient_q16 > WATER_SHADING_PASS_Q16_ONE as u32
            || self.diffuse_q16 > WATER_SHADING_PASS_Q16_ONE as u32
            || u64::from(self.ambient_q16) + u64::from(self.diffuse_q16)
                > WATER_SHADING_PASS_Q16_ONE as u64
        {
            return Err(WaterShadingPassError::LightOutOfDomain {
                ambient: self.ambient_q16,
                diffuse: self.diffuse_q16,
            });
        }
        Ok(())
    }
}

impl Default for WaterShadingPassStyle {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The 128-byte parameter uniform, in the layout the shader documents.
///
/// Lane order is little endian, four bytes per lane, and the view-projection is
/// **row major**: `view_projection[i]` is row `i`, so the shader can take a dot
/// product with each row instead of depending on a transpose convention.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterShadingPassUniform {
    /// Row-major view-projection: lane `i` is row `i`.
    pub view_projection: [[f32; 4]; 4],
    /// Base colour rgb and the ambient term in `w`.
    pub base_color_q16: [u32; 4],
    /// Sky colour rgb and the diffuse term in `w`.
    pub sky_color_q16: [u32; 4],
    /// `[origin_x, origin_z, width, height]` of the cell grid.
    pub grid: [i32; 4],
    /// `[cell_mm, record_count, abi, reserved]`.
    pub meta: [u32; 4],
}

/// The uniform must be exactly one 128-byte block, or the shader reads a lane
/// the host never wrote.
const _: () = assert!(
    core::mem::size_of::<WaterShadingPassUniform>() == WATER_SHADING_PASS_UNIFORM_BYTES as usize
);

impl WaterShadingPassUniform {
    /// Assembles the uniform for one frame.
    ///
    /// # Errors
    ///
    /// [`WaterShadingPassStyle::validate`]'s errors, and
    /// [`WaterShadingPassError::CellSizeOutOfDomain`] when `cell_mm` is outside
    /// the shading ABI's even `16..=4096` millimetre domain (the shader divides
    /// the world position by it, so a zero would be a division by zero).
    pub fn try_new(
        view_projection: [[f32; 4]; 4],
        style: WaterShadingPassStyle,
        cell_mm: u32,
        grid: &WaterShadingCellGrid,
        record_count: u32,
    ) -> Result<Self, WaterShadingPassError> {
        style.validate()?;
        if !(MIN_CELL_MM..=MAX_CELL_MM).contains(&cell_mm) || !cell_mm.is_multiple_of(2) {
            return Err(WaterShadingPassError::CellSizeOutOfDomain { cell_mm });
        }
        Ok(Self {
            view_projection,
            base_color_q16: [
                style.base_q16[0],
                style.base_q16[1],
                style.base_q16[2],
                style.ambient_q16,
            ],
            sky_color_q16: [
                style.sky_q16[0],
                style.sky_q16[1],
                style.sky_q16[2],
                style.diffuse_q16,
            ],
            grid: [
                grid.origin()[0],
                grid.origin()[1],
                grid.width() as i32,
                grid.height() as i32,
            ],
            meta: [
                cell_mm,
                record_count,
                crate::water_shading::WATER_SHADING_ABI_VERSION,
                0,
            ],
        })
    }

    /// The wire form: [`WATER_SHADING_PASS_UNIFORM_BYTES`] little-endian bytes.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; WATER_SHADING_PASS_UNIFORM_BYTES as usize] {
        let mut bytes = [0_u8; WATER_SHADING_PASS_UNIFORM_BYTES as usize];
        let mut offset = 0;
        for row in &self.view_projection {
            for lane in row {
                offset = put(&mut bytes, offset, lane.to_bits());
            }
        }
        for lane in self.base_color_q16 {
            offset = put(&mut bytes, offset, lane);
        }
        for lane in self.sky_color_q16 {
            offset = put(&mut bytes, offset, lane);
        }
        for lane in self.grid {
            offset = put(&mut bytes, offset, lane as u32);
        }
        for lane in self.meta {
            offset = put(&mut bytes, offset, lane);
        }
        debug_assert_eq!(offset, bytes.len());
        bytes
    }
}

/// Writes one little-endian lane and returns the next offset.
fn put(bytes: &mut [u8], offset: usize, word: u32) -> usize {
    if let Some(slot) = bytes.get_mut(offset..offset + 4) {
        slot.copy_from_slice(&word.to_le_bytes());
    }
    offset + 4
}

/// One `u32` per lattice slot inside the wet bounding box: the biased record
/// index, or [`WATER_SHADING_PASS_DRY_SLOT`].
///
/// The grid exists because the shading field's record order is `BTreeMap` order
/// over the lattice, and the mesh's draw order is neither that order nor a dense
/// rectangle (a reach and a pond in the same frame leave dry cells between them).
/// Addressing records by vertex index would read a different cell's normal;
/// addressing them by this look-up is the only mapping both sides can agree on.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WaterShadingCellGrid {
    /// `[x, z]` lattice coordinate of slot zero.
    origin: [i32; 2],
    /// Slots per row.
    width: u32,
    /// Slot rows.
    height: u32,
    /// Records the grid was built from.
    records: u32,
    /// `width * height` biased record indices.
    slots: Vec<u32>,
}

impl WaterShadingCellGrid {
    /// The grid of a frame with no water: no slots, no records.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            origin: [0, 0],
            width: 0,
            height: 0,
            records: 0,
            slots: Vec::new(),
        }
    }

    /// Builds the look-up for every cell of `field`.
    ///
    /// The bounding box is derived from the cells themselves, so the grid can be
    /// no larger than the wet rectangle the field spans and no smaller than the
    /// coordinates it must answer for.
    ///
    /// # Errors
    ///
    /// [`WaterShadingPassError::CellGridMismatch`] when the field's cell and
    /// record lists disagree, and [`WaterShadingPassError::CellGridTooLarge`]
    /// when the bounding box would not fit a `u32` slot index.
    pub fn build(field: &WaterShadingField) -> Result<Self, WaterShadingPassError> {
        let cells = field.cells();
        let records = field.attributes().len();
        if cells.len() != records {
            return Err(WaterShadingPassError::CellGridMismatch {
                cells: cells.len(),
                records,
            });
        }
        let Some(first) = cells.first() else {
            return Ok(Self::empty());
        };
        let mut min_x = first.x;
        let mut max_x = first.x;
        let mut min_z = first.z;
        let mut max_z = first.z;
        for cell in cells {
            min_x = min_x.min(cell.x);
            max_x = max_x.max(cell.x);
            min_z = min_z.min(cell.z);
            max_z = max_z.max(cell.z);
        }
        let width = u32::try_from(i64::from(max_x) - i64::from(min_x) + 1).map_err(|_| {
            WaterShadingPassError::CellGridTooLarge {
                width: i64::from(max_x) - i64::from(min_x) + 1,
                height: i64::from(max_z) - i64::from(min_z) + 1,
            }
        })?;
        let height = u32::try_from(i64::from(max_z) - i64::from(min_z) + 1).map_err(|_| {
            WaterShadingPassError::CellGridTooLarge {
                width: i64::from(width),
                height: i64::from(max_z) - i64::from(min_z) + 1,
            }
        })?;
        let count = usize::try_from(u64::from(width) * u64::from(height))
            .map_err(|_| WaterShadingPassError::AllocationFailed)?;
        let mut slots = vec![WATER_SHADING_PASS_DRY_SLOT; count];
        for (index, cell) in cells.iter().enumerate() {
            let local_x = i64::from(cell.x) - i64::from(min_x);
            let local_z = i64::from(cell.z) - i64::from(min_z);
            let slot = usize::try_from(local_z * i64::from(width) + local_x)
                .map_err(|_| WaterShadingPassError::AllocationFailed)?;
            let biased =
                u32::try_from(index + 1).map_err(|_| WaterShadingPassError::AllocationFailed)?;
            if let Some(entry) = slots.get_mut(slot) {
                *entry = biased;
            }
        }
        Ok(Self {
            origin: [min_x, min_z],
            width,
            height,
            records: u32::try_from(records).map_err(|_| WaterShadingPassError::AllocationFailed)?,
            slots,
        })
    }

    /// `[x, z]` lattice coordinate of slot zero.
    #[must_use]
    pub const fn origin(&self) -> [i32; 2] {
        self.origin
    }

    /// Slots per row.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Slot rows.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Records the grid was built from.
    #[must_use]
    pub const fn records(&self) -> u32 {
        self.records
    }

    /// Total slots, `width * height`.
    #[must_use]
    pub fn cells(&self) -> u32 {
        self.slots.len() as u32
    }

    /// Footprint of the wire form in bytes.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.slots.len() as u64 * WATER_SHADING_PASS_GRID_BYTES
    }

    /// The biased slot value at a lattice coordinate, or
    /// [`WATER_SHADING_PASS_DRY_SLOT`] outside the grid or over dry water.
    #[must_use]
    pub fn slot(&self, x: i32, z: i32) -> u32 {
        let local_x = i64::from(x) - i64::from(self.origin[0]);
        let local_z = i64::from(z) - i64::from(self.origin[1]);
        if local_x < 0
            || local_z < 0
            || local_x >= i64::from(self.width)
            || local_z >= i64::from(self.height)
        {
            return WATER_SHADING_PASS_DRY_SLOT;
        }
        let slot = usize::try_from(local_z * i64::from(self.width) + local_x).ok();
        slot.and_then(|slot| self.slots.get(slot).copied())
            .unwrap_or(WATER_SHADING_PASS_DRY_SLOT)
    }

    /// The zero-based record index at a lattice coordinate, if it holds water.
    #[must_use]
    pub fn record_index(&self, x: i32, z: i32) -> Option<u32> {
        let biased = self.slot(x, z);
        (biased != WATER_SHADING_PASS_DRY_SLOT).then(|| biased - 1)
    }

    /// The wire form: [`Self::bytes`] little-endian slots.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.slots.len() * 4);
        for slot in &self.slots {
            bytes.extend_from_slice(&slot.to_le_bytes());
        }
        bytes
    }
}

/// The closed-form size account of one shading frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WaterShadingPassPlan {
    /// Shading records the frame reads.
    pub records: u64,
    /// Welded vertices the frame draws.
    pub vertices: u64,
    /// Indexed draws, one per strip.
    pub draws: u64,
    /// Total bytes the frame binds: records, vertices, indices, grid, uniform.
    pub bytes: u64,
}

impl WaterShadingPassPlan {
    /// Prices a frame without building a graph.
    ///
    /// `bytes` is the sum of every buffer the frame binds, which is the number a
    /// caller compares against a memory ceiling before allocating.
    ///
    /// # Errors
    ///
    /// [`WaterShadingPassError::AllocationFailed`] when a count does not fit the
    /// byte account.
    pub fn count(
        records: usize,
        vertices: usize,
        draws: usize,
        grid_cells: usize,
        indices: usize,
    ) -> Result<Self, WaterShadingPassError> {
        let scale = |count: usize, stride: u64| -> Result<u64, WaterShadingPassError> {
            u64::try_from(count)
                .map_err(|_| WaterShadingPassError::AllocationFailed)?
                .checked_mul(stride)
                .ok_or(WaterShadingPassError::AllocationFailed)
        };
        let records =
            u64::try_from(records).map_err(|_| WaterShadingPassError::AllocationFailed)?;
        let vertices =
            u64::try_from(vertices).map_err(|_| WaterShadingPassError::AllocationFailed)?;
        let draws = u64::try_from(draws).map_err(|_| WaterShadingPassError::AllocationFailed)?;
        let bytes = records
            .checked_mul(WATER_SHADING_PASS_RECORD_BYTES)
            .ok_or(WaterShadingPassError::AllocationFailed)?
            .saturating_add(
                vertices
                    .checked_mul(WATER_SURFACE_VERTEX_BYTES)
                    .ok_or(WaterShadingPassError::AllocationFailed)?,
            )
            .saturating_add(scale(indices, WATER_SHADING_PASS_INDEX_BYTES)?)
            .saturating_add(scale(grid_cells, WATER_SHADING_PASS_GRID_BYTES)?)
            .saturating_add(WATER_SHADING_PASS_UNIFORM_BYTES);
        Ok(Self {
            records,
            vertices,
            draws,
            bytes,
        })
    }
}

/// Fail-closed ceilings for one shading frame.
///
/// Every field is an inclusive maximum: a frame exactly at the limit is
/// admitted, one unit over is rejected.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WaterShadingPassBudget {
    /// Maximum number of shading records read.
    pub max_records: u64,
    /// Maximum number of drawn vertices.
    pub max_vertices: u64,
    /// Maximum total bytes bound, from [`WaterShadingPassPlan::bytes`].
    pub max_bytes: u64,
    /// Maximum number of indexed draws, one per strip.
    pub max_draws: u64,
}

impl WaterShadingPassBudget {
    /// A budget that admits nothing.
    pub const ZERO: Self = Self {
        max_records: 0,
        max_vertices: 0,
        max_bytes: 0,
        max_draws: 0,
    };

    /// A frame-sized default: a million records, four million vertices, 64 MiB
    /// bound and 4096 strips.
    pub const DEFAULT: Self = Self {
        max_records: 1_048_576,
        max_vertices: 4_194_304,
        max_bytes: 64 * 1024 * 1024,
        max_draws: 4_096,
    };

    /// A budget that admits every frame whose byte account fits.
    #[must_use]
    pub const fn unlimited() -> Self {
        Self {
            max_records: u64::MAX,
            max_vertices: u64::MAX,
            max_bytes: u64::MAX,
            max_draws: u64::MAX,
        }
    }

    /// Builds a budget from four ceilings.
    ///
    /// # Errors
    ///
    /// [`WaterShadingPassError::DegenerateBudget`], naming the dimension, when
    /// any ceiling is zero: a zero ceiling is indistinguishable from an
    /// unconfigured budget, and admitting it would silently draw nothing.
    pub fn try_new(
        max_records: u64,
        max_vertices: u64,
        max_bytes: u64,
        max_draws: u64,
    ) -> Result<Self, WaterShadingPassError> {
        for (dimension, value) in [
            ("max_records", max_records),
            ("max_vertices", max_vertices),
            ("max_bytes", max_bytes),
            ("max_draws", max_draws),
        ] {
            if value == 0 {
                return Err(WaterShadingPassError::DegenerateBudget { dimension });
            }
        }
        Ok(Self {
            max_records,
            max_vertices,
            max_bytes,
            max_draws,
        })
    }

    /// Admits an exactly-at-the-limit plan and refuses one unit over, checking
    /// the dimensions in declaration order.
    ///
    /// # Errors
    ///
    /// [`WaterShadingPassError::RecordBudgetExceeded`],
    /// [`WaterShadingPassError::VertexBudgetExceeded`],
    /// [`WaterShadingPassError::ByteBudgetExceeded`] or
    /// [`WaterShadingPassError::DrawBudgetExceeded`].
    pub fn admit(&self, plan: &WaterShadingPassPlan) -> Result<(), WaterShadingPassError> {
        if plan.records > self.max_records {
            return Err(WaterShadingPassError::RecordBudgetExceeded {
                records: plan.records,
                limit: self.max_records,
            });
        }
        if plan.vertices > self.max_vertices {
            return Err(WaterShadingPassError::VertexBudgetExceeded {
                vertices: plan.vertices,
                limit: self.max_vertices,
            });
        }
        if plan.bytes > self.max_bytes {
            return Err(WaterShadingPassError::ByteBudgetExceeded {
                bytes: plan.bytes,
                limit: self.max_bytes,
            });
        }
        if plan.draws > self.max_draws {
            return Err(WaterShadingPassError::DrawBudgetExceeded {
                draws: plan.draws,
                limit: self.max_draws,
            });
        }
        Ok(())
    }
}

impl Default for WaterShadingPassBudget {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// One imported buffer together with its physical byte footprint.
///
/// The footprint is validated against the field and mesh before the graph is
/// built; the graph itself cannot see a native allocation size.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WaterShadingImportedBuffer {
    /// Physical RHI buffer and entry state.
    pub imported: ImportedBuffer,
    /// Physical byte size used by validation and diagnostics.
    pub bytes: u64,
}

/// One imported render target with the descriptor the caller declared for it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WaterShadingTarget {
    /// Symbolic target description; it must match the imported native texture.
    pub descriptor: TextureDesc,
    /// Native texture/view and entry/exit states.
    pub imported: ImportedTexture,
}

/// Imported colour and depth targets for the shading pass.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WaterShadingPassTargets {
    /// Colour target. The pass composes into it and never clears it.
    pub color: WaterShadingTarget,
    /// Depth target. The pass loads existing depth so terrain recorded earlier
    /// keeps occluding the water above it.
    pub depth: WaterShadingTarget,
}

/// Renderer-owned pipeline and bind group used for every strip draw.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WaterShadingPassStage {
    /// Registered render pipeline compatible with the water vertex ABI and
    /// [`WATER_SHADING_PASS_WGSL`].
    ///
    /// It must compare depth `LessEqual` against the loaded depth, leave depth
    /// writes off and cull no face, so a surface seen from below still shades.
    pub pipeline: RenderPipelineId,
    /// Registered bind group (group 0) matching the shader's three bindings.
    pub bind_group: BindGroupId,
}

/// The frame uniform of the shading pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WaterShadingPassFrame {
    /// Native buffer holding [`WaterShadingPassUniform::to_bytes`].
    pub uniforms: WaterShadingImportedBuffer,
}

/// The attributes, the geometry, and the buffers the caller uploaded them into.
///
/// The references stay the source of truth: the lowering reads the field's
/// record count, the grid's slot count and the mesh's strips from them and never
/// takes a caller-supplied range list, so the recorded commands cannot disagree
/// with the data the kernel wrote.
#[derive(Clone, Copy, Debug)]
pub struct WaterShadingSource<'a> {
    /// Shading field the record buffer was uploaded from.
    pub field: &'a WaterShadingField,
    /// Grid built from `field`, uploaded to `grid`.
    pub grid: &'a WaterShadingCellGrid,
    /// Mesh whose strips become the frame's draws.
    pub mesh: &'a WaterSurfaceMesh,
    /// Native buffer holding `mesh.vertices()`, in ABI order.
    pub vertices: WaterShadingImportedBuffer,
    /// Native buffer holding `mesh.indices()`, as little-endian `u32`.
    pub indices: WaterShadingImportedBuffer,
    /// Native buffer holding `field.attributes_bytes()`.
    pub records: WaterShadingImportedBuffer,
    /// Native buffer holding `grid.to_bytes()`.
    pub grid_buffer: WaterShadingImportedBuffer,
}

/// Errors raised before the graph is returned to the renderer.
#[derive(Clone, Debug, PartialEq)]
pub enum WaterShadingPassError {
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
    /// The colour and depth targets name the same native texture.
    AliasedTexture,
    /// Two roles claim the same physical buffer.
    AliasedBuffer {
        /// Role that failed validation.
        resource: &'static str,
        /// Role that already claimed the buffer.
        other: &'static str,
    },
    /// A buffer a non-empty frame binds has no bytes.
    EmptyBuffer {
        /// Which buffer.
        resource: &'static str,
    },
    /// The vertex buffer is not a whole number of vertex records.
    MisalignedVertexBuffer {
        /// Declared footprint.
        bytes: u64,
    },
    /// The index buffer is not a whole number of `u32` indices.
    MisalignedIndexBuffer {
        /// Declared footprint.
        bytes: u64,
    },
    /// The record buffer is not a whole number of 32-byte shading records.
    MisalignedRecordBuffer {
        /// Declared footprint.
        bytes: u64,
    },
    /// The grid buffer is not a whole number of `u32` slots.
    MisalignedGridBuffer {
        /// Declared footprint.
        bytes: u64,
    },
    /// The uniform buffer is not a whole number of 16-byte uniform lanes.
    MisalignedUniformBuffer {
        /// Declared footprint.
        bytes: u64,
    },
    /// A buffer is smaller than the data the frame must bind.
    BufferSizeMismatch {
        /// Which buffer.
        resource: &'static str,
        /// Declared footprint.
        buffer_bytes: u64,
        /// Bytes the frame needs.
        required: u64,
    },
    /// A strip names a surface kind this ABI does not have.
    StripKindOutOfRange {
        /// Strip position in the list.
        strip: u32,
        /// Requested kind.
        kind: u32,
    },
    /// A strip cuts an empty index range.
    EmptyIndexRange {
        /// Strip position in the list.
        strip: u32,
    },
    /// A strip ends past the index buffer.
    StripOutOfBounds {
        /// Strip position in the list.
        strip: u32,
        /// Exclusive end index.
        end: u32,
        /// Indices available.
        available: u32,
    },
    /// A strip does not start where the previous one ended.
    StripNotContiguous {
        /// Strip position in the list.
        strip: u32,
        /// Expected first index.
        expected: u32,
        /// Declared first index.
        actual: u32,
    },
    /// The strips leave a tail of the index buffer undrawn.
    UncoveredIndices {
        /// Indices the strips cover.
        covered: u32,
        /// Indices available.
        available: u32,
    },
    /// The field's cells and records are not one-to-one.
    CellGridMismatch {
        /// Cells in the field.
        cells: usize,
        /// Records in the field.
        records: usize,
    },
    /// The wet bounding box does not fit a `u32` slot index.
    CellGridTooLarge {
        /// Computed width.
        width: i64,
        /// Computed height.
        height: i64,
    },
    /// A style channel is above one.
    ColourOutOfDomain {
        /// Which palette.
        channel: &'static str,
        /// Offending value.
        value: u32,
    },
    /// The ambient and diffuse terms do not sum to at most one.
    LightOutOfDomain {
        /// Ambient term.
        ambient: u32,
        /// Diffuse term.
        diffuse: u32,
    },
    /// The cell size is outside the shading ABI's even `16..=4096` millimetre
    /// domain.
    CellSizeOutOfDomain {
        /// Offending size in millimetres.
        cell_mm: u32,
    },
    /// A budget ceiling is zero.
    DegenerateBudget {
        /// Which ceiling.
        dimension: &'static str,
    },
    /// The frame reads more shading records than the budget admits.
    RecordBudgetExceeded {
        /// Records required.
        records: u64,
        /// Admitted records.
        limit: u64,
    },
    /// The frame draws more vertices than the budget admits.
    VertexBudgetExceeded {
        /// Vertices required.
        vertices: u64,
        /// Admitted vertices.
        limit: u64,
    },
    /// The frame binds more bytes than the budget admits.
    ByteBudgetExceeded {
        /// Bytes required.
        bytes: u64,
        /// Admitted bytes.
        limit: u64,
    },
    /// The frame records more draws than the budget admits.
    DrawBudgetExceeded {
        /// Draws required.
        draws: u64,
        /// Admitted draws.
        limit: u64,
    },
    /// A count did not fit the plan's byte account.
    AllocationFailed,
    /// The render graph refused the declaration.
    Graph(CompileError),
}

impl fmt::Display for WaterShadingPassError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidExtent {
                width,
                height,
                layers,
            } => write!(
                formatter,
                "water shading extent {width}x{height}x{layers} is not a single-layer 2D target"
            ),
            Self::InvalidTarget { resource } => {
                write!(formatter, "{resource} is not a single-layer 2D attachment")
            }
            Self::AliasedTexture => {
                write!(formatter, "water shading colour and depth targets alias")
            }
            Self::AliasedBuffer { resource, other } => {
                write!(formatter, "{resource} aliases {other}")
            }
            Self::EmptyBuffer { resource } => write!(formatter, "{resource} has no bytes"),
            Self::MisalignedVertexBuffer { bytes } => write!(
                formatter,
                "water shading vertex buffer is {bytes} bytes, not a whole vertex record"
            ),
            Self::MisalignedIndexBuffer { bytes } => write!(
                formatter,
                "water shading index buffer is {bytes} bytes, not a whole u32 index"
            ),
            Self::MisalignedRecordBuffer { bytes } => write!(
                formatter,
                "water shading record buffer is {bytes} bytes, not a whole 32-byte record"
            ),
            Self::MisalignedGridBuffer { bytes } => write!(
                formatter,
                "water shading grid buffer is {bytes} bytes, not a whole u32 slot"
            ),
            Self::MisalignedUniformBuffer { bytes } => write!(
                formatter,
                "water shading uniform is {bytes} bytes, not a whole 16-byte lane"
            ),
            Self::BufferSizeMismatch {
                resource,
                buffer_bytes,
                required,
            } => write!(
                formatter,
                "{resource} is {buffer_bytes} bytes but the frame binds {required}"
            ),
            Self::StripKindOutOfRange { strip, kind } => {
                write!(formatter, "strip {strip} names surface kind {kind}")
            }
            Self::EmptyIndexRange { strip } => {
                write!(formatter, "strip {strip} cuts an empty index range")
            }
            Self::StripOutOfBounds {
                strip,
                end,
                available,
            } => write!(
                formatter,
                "strip {strip} ends at {end} with only {available} indices"
            ),
            Self::StripNotContiguous {
                strip,
                expected,
                actual,
            } => write!(
                formatter,
                "strip {strip} starts at {actual} but the previous strip ended at {expected}"
            ),
            Self::UncoveredIndices { covered, available } => write!(
                formatter,
                "strips cover {covered} of {available} indices, leaving a tail undrawn"
            ),
            Self::CellGridMismatch { cells, records } => write!(
                formatter,
                "water shading field has {cells} cells but {records} records"
            ),
            Self::CellGridTooLarge { width, height } => write!(
                formatter,
                "water shading grid {width}x{height} does not fit a u32 slot index"
            ),
            Self::ColourOutOfDomain { channel, value } => {
                write!(
                    formatter,
                    "water shading {channel} channel {value} is above one"
                )
            }
            Self::LightOutOfDomain { ambient, diffuse } => write!(
                formatter,
                "water shading ambient {ambient} plus diffuse {diffuse} exceeds one"
            ),
            Self::CellSizeOutOfDomain { cell_mm } => write!(
                formatter,
                "water shading cell size {cell_mm} mm is outside the even 16..=4096 domain"
            ),
            Self::DegenerateBudget { dimension } => {
                write!(
                    formatter,
                    "water shading budget ceiling {dimension} is zero"
                )
            }
            Self::RecordBudgetExceeded { records, limit } => {
                write!(
                    formatter,
                    "water shading reads {records} records, over {limit}"
                )
            }
            Self::VertexBudgetExceeded { vertices, limit } => {
                write!(
                    formatter,
                    "water shading draws {vertices} vertices, over {limit}"
                )
            }
            Self::ByteBudgetExceeded { bytes, limit } => {
                write!(formatter, "water shading binds {bytes} bytes, over {limit}")
            }
            Self::DrawBudgetExceeded { draws, limit } => {
                write!(
                    formatter,
                    "water shading draws {draws} strips, over {limit}"
                )
            }
            Self::AllocationFailed => {
                write!(
                    formatter,
                    "water shading frame does not fit its byte account"
                )
            }
            Self::Graph(error) => write!(formatter, "water shading graph refused: {error}"),
        }
    }
}

impl std::error::Error for WaterShadingPassError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Graph(error) => Some(error),
            _ => None,
        }
    }
}

impl From<CompileError> for WaterShadingPassError {
    fn from(error: CompileError) -> Self {
        Self::Graph(error)
    }
}

/// Prices and validates a shading frame without building a graph.
///
/// This is the fail-closed hook a renderer calls *before* it allocates the five
/// buffers: it runs the same buffer, alignment, strip-partition and aliasing
/// validation as [`build_water_shading_render_graph`], admits the resulting
/// [`WaterShadingPassPlan`] against `budget`, and returns the account so the
/// caller can compare it to its own memory ceiling. An empty frame yields a zero
/// plan instead of an error, matching the lowering's empty-frame rule.
///
/// # Errors
///
/// Every variant of [`WaterShadingPassError`] that
/// [`build_water_shading_render_graph`] raises for the buffers and the budget.
pub fn plan_water_shading_frame(
    source: &WaterShadingSource<'_>,
    frame: &WaterShadingPassFrame,
    budget: WaterShadingPassBudget,
) -> Result<WaterShadingPassPlan, WaterShadingPassError> {
    validate_budget(budget)?;
    if source.field.attributes().is_empty() || source.mesh.strips().is_empty() {
        return Ok(WaterShadingPassPlan {
            records: 0,
            vertices: 0,
            draws: 0,
            bytes: 0,
        });
    }
    let plan = plan_frame(source, frame)?;
    budget.admit(&plan.plan)?;
    Ok(plan.plan)
}

/// Lowers one shading frame into an executable render graph.
///
/// The pass declares one `draw_indexed` per mesh strip over the imported
/// geometry, reads the shading records and the cell grid through one bind group,
/// and composes into the colour target against the depth target without clearing
/// either.
///
/// # Errors
///
/// Every variant of [`WaterShadingPassError`]. All validation — extent, targets,
/// style, buffer sizes, alignment, the strip partition, aliasing and the budget —
/// happens before the first graph mutation, so a rejected frame leaves no
/// partial graph and nothing has been allocated. A frame with no shading record
/// or no strip is not an error: it yields a pass-free graph.
pub fn build_water_shading_render_graph(
    extent: Extent3d,
    targets: WaterShadingPassTargets,
    stage: WaterShadingPassStage,
    frame: WaterShadingPassFrame,
    source: WaterShadingSource<'_>,
    budget: WaterShadingPassBudget,
) -> Result<RenderGraph, WaterShadingPassError> {
    validate_extent(extent)?;
    validate_target(&targets.color, COLOR_TARGET, false)?;
    validate_target(&targets.depth, DEPTH_TARGET, true)?;
    if targets.color.imported.texture == targets.depth.imported.texture {
        return Err(WaterShadingPassError::AliasedTexture);
    }
    validate_budget(budget)?;
    // No record or no strip is a valid frame: there is no attribute to composite
    // and no geometry to composite it onto.
    if source.field.attributes().is_empty() || source.mesh.strips().is_empty() {
        return Ok(RenderGraph::new(extent));
    }
    let plan = plan_frame(&source, &frame)?;
    budget.admit(&plan.plan)?;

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
    let vertex = import_buffer(&mut graph, VERTICES, source.vertices)?;
    let index = import_buffer(&mut graph, INDICES, source.indices)?;
    let records = import_buffer(&mut graph, RECORDS, source.records)?;
    let grid = import_buffer(&mut graph, GRID, source.grid_buffer)?;
    let uniforms = import_buffer(&mut graph, PARAMS, frame.uniforms)?;
    let vertex_size = nonzero(source.vertices.bytes, VERTICES)?;
    let index_size = nonzero(source.indices.bytes, INDICES)?;
    let draws = plan.draws;

    graph.try_add_raster_pass(
        WATER_SHADING_PASS_NAME,
        PassFlags::NEVER_CULL,
        move |builder| {
            let _ = builder.read_uniform(uniforms);
            // The attributes and the look-up are read-only storage: the pass
            // shades from them and never writes.
            let _ = builder.read_storage_buffer(records);
            let _ = builder.read_storage_buffer(grid);
            let _ = builder.read_vertex(vertex);
            let _ = builder.read_index(index);
            // Shading is an overlay on terrain that earlier passes already
            // shaded: clearing either attachment would erase that work.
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

/// The validated draw set and size account of one frame.
struct FramePlan {
    /// One index range per strip, in strip order.
    draws: Vec<Range<u32>>,
    /// What the frame will bind, before the budget admits it.
    plan: WaterShadingPassPlan,
}

/// Validates the extent of the frame.
fn validate_extent(extent: Extent3d) -> Result<(), WaterShadingPassError> {
    if extent.width == 0 || extent.height == 0 || extent.depth_or_array_layers != 1 {
        return Err(WaterShadingPassError::InvalidExtent {
            width: extent.width,
            height: extent.height,
            layers: extent.depth_or_array_layers,
        });
    }
    Ok(())
}

/// Validates one imported attachment.
///
/// `depth` is which half of the pass the attachment plays: a colour target must
/// not be a depth-stencil format and a depth target must be one. The render graph
/// cannot see that mistake — the descriptor is opaque to it — and it would only
/// surface as a pipeline-creation failure once the frame was already recording.
fn validate_target(
    target: &WaterShadingTarget,
    resource: &'static str,
    depth: bool,
) -> Result<(), WaterShadingPassError> {
    let descriptor = &target.descriptor;
    let invalid = descriptor.dimension != TextureDimension::D2
        || descriptor.mip_level_count == 0
        || !descriptor.usage.contains(TextureUsages::RENDER_ATTACHMENT)
        || descriptor.format.is_depth_stencil() != depth
        || target.imported.array_layers != 1
        || target.imported.mip_levels == 0;
    if invalid {
        return Err(WaterShadingPassError::InvalidTarget { resource });
    }
    Ok(())
}

/// Validates the budget ceilings themselves.
fn validate_budget(budget: WaterShadingPassBudget) -> Result<(), WaterShadingPassError> {
    for (dimension, value) in [
        ("max_records", budget.max_records),
        ("max_vertices", budget.max_vertices),
        ("max_bytes", budget.max_bytes),
        ("max_draws", budget.max_draws),
    ] {
        if value == 0 {
            return Err(WaterShadingPassError::DegenerateBudget { dimension });
        }
    }
    Ok(())
}

/// Validates every buffer, the strip partition and aliasing, and prices the
/// frame; the budget is admitted by the caller so both entry points report the
/// same error.
fn plan_frame(
    source: &WaterShadingSource<'_>,
    frame: &WaterShadingPassFrame,
) -> Result<FramePlan, WaterShadingPassError> {
    let mesh = source.mesh;
    let records = u64::try_from(source.field.attributes().len())
        .map_err(|_| WaterShadingPassError::AllocationFailed)?;
    let grid_cells = u64::from(source.grid.cells());
    let vertices = u64::try_from(mesh.vertices().len())
        .map_err(|_| WaterShadingPassError::AllocationFailed)?;
    let indices = mesh.indices();
    let available =
        u32::try_from(indices.len()).map_err(|_| WaterShadingPassError::AllocationFailed)?;

    for (resource, bytes) in [
        (VERTICES, source.vertices.bytes),
        (INDICES, source.indices.bytes),
        (RECORDS, source.records.bytes),
        (GRID, source.grid_buffer.bytes),
        (PARAMS, frame.uniforms.bytes),
    ] {
        if bytes == 0 {
            return Err(WaterShadingPassError::EmptyBuffer { resource });
        }
    }
    if !source
        .vertices
        .bytes
        .is_multiple_of(WATER_SURFACE_VERTEX_BYTES)
    {
        return Err(WaterShadingPassError::MisalignedVertexBuffer {
            bytes: source.vertices.bytes,
        });
    }
    if !source
        .indices
        .bytes
        .is_multiple_of(WATER_SHADING_PASS_INDEX_BYTES)
    {
        return Err(WaterShadingPassError::MisalignedIndexBuffer {
            bytes: source.indices.bytes,
        });
    }
    if !source
        .records
        .bytes
        .is_multiple_of(WATER_SHADING_PASS_RECORD_BYTES)
    {
        return Err(WaterShadingPassError::MisalignedRecordBuffer {
            bytes: source.records.bytes,
        });
    }
    if !source
        .grid_buffer
        .bytes
        .is_multiple_of(WATER_SHADING_PASS_GRID_BYTES)
    {
        return Err(WaterShadingPassError::MisalignedGridBuffer {
            bytes: source.grid_buffer.bytes,
        });
    }
    // A uniform buffer's lanes are 16-byte aligned, so a block that is not a
    // whole number of lanes cannot be bound as one.
    if !frame
        .uniforms
        .bytes
        .is_multiple_of(WATER_SHADING_PASS_UNIFORM_LANE_BYTES)
    {
        return Err(WaterShadingPassError::MisalignedUniformBuffer {
            bytes: frame.uniforms.bytes,
        });
    }
    if frame.uniforms.bytes < WATER_SHADING_PASS_UNIFORM_BYTES {
        return Err(WaterShadingPassError::BufferSizeMismatch {
            resource: PARAMS,
            buffer_bytes: frame.uniforms.bytes,
            required: WATER_SHADING_PASS_UNIFORM_BYTES,
        });
    }
    // The grid is the record index mapping, so it must describe exactly the
    // field this frame shades.
    if u64::from(source.grid.records()) != records {
        return Err(WaterShadingPassError::CellGridMismatch {
            cells: usize::try_from(grid_cells).unwrap_or(0),
            records: source.field.attributes().len(),
        });
    }
    let required_vertex_bytes = vertices.saturating_mul(WATER_SURFACE_VERTEX_BYTES);
    if source.vertices.bytes < required_vertex_bytes {
        return Err(WaterShadingPassError::BufferSizeMismatch {
            resource: VERTICES,
            buffer_bytes: source.vertices.bytes,
            required: required_vertex_bytes,
        });
    }
    let required_record_bytes = records.saturating_mul(WATER_SHADING_PASS_RECORD_BYTES);
    if source.records.bytes < required_record_bytes {
        return Err(WaterShadingPassError::BufferSizeMismatch {
            resource: RECORDS,
            buffer_bytes: source.records.bytes,
            required: required_record_bytes,
        });
    }
    let required_grid_bytes = grid_cells.saturating_mul(WATER_SHADING_PASS_GRID_BYTES);
    if source.grid_buffer.bytes < required_grid_bytes {
        return Err(WaterShadingPassError::BufferSizeMismatch {
            resource: GRID,
            buffer_bytes: source.grid_buffer.bytes,
            required: required_grid_bytes,
        });
    }
    let required_index_bytes = u64::from(available).saturating_mul(WATER_SHADING_PASS_INDEX_BYTES);
    if source.indices.bytes < required_index_bytes {
        return Err(WaterShadingPassError::BufferSizeMismatch {
            resource: INDICES,
            buffer_bytes: source.indices.bytes,
            required: required_index_bytes,
        });
    }

    let strips = mesh.strips();
    let mut draws = Vec::with_capacity(strips.len());
    let mut cursor = 0_u32;
    for (position, strip) in strips.iter().enumerate() {
        let index = u32::try_from(position).map_err(|_| WaterShadingPassError::AllocationFailed)?;
        if strip.kind >= WATER_SURFACE_STRIP_KINDS {
            return Err(WaterShadingPassError::StripKindOutOfRange {
                strip: index,
                kind: strip.kind,
            });
        }
        if strip.index_count == 0 {
            return Err(WaterShadingPassError::EmptyIndexRange { strip: index });
        }
        let end = strip.end_index();
        if end > available {
            return Err(WaterShadingPassError::StripOutOfBounds {
                strip: index,
                end,
                available,
            });
        }
        if strip.first_index != cursor {
            return Err(WaterShadingPassError::StripNotContiguous {
                strip: index,
                expected: cursor,
                actual: strip.first_index,
            });
        }
        cursor = end;
        draws.push(strip.first_index..end);
    }
    if cursor != available {
        return Err(WaterShadingPassError::UncoveredIndices {
            covered: cursor,
            available,
        });
    }

    let roles = [
        (VERTICES, source.vertices.imported.buffer),
        (INDICES, source.indices.imported.buffer),
        (RECORDS, source.records.imported.buffer),
        (GRID, source.grid_buffer.imported.buffer),
        (PARAMS, frame.uniforms.imported.buffer),
    ];
    for (position, (resource, buffer)) in roles.iter().enumerate() {
        if let Some((other, _)) = roles
            .iter()
            .take(position)
            .find(|(_, claimed)| claimed == buffer)
        {
            return Err(WaterShadingPassError::AliasedBuffer { resource, other });
        }
    }

    let plan = WaterShadingPassPlan::count(
        usize::try_from(records).map_err(|_| WaterShadingPassError::AllocationFailed)?,
        usize::try_from(vertices).map_err(|_| WaterShadingPassError::AllocationFailed)?,
        draws.len(),
        usize::try_from(grid_cells).map_err(|_| WaterShadingPassError::AllocationFailed)?,
        indices.len(),
    )?;
    Ok(FramePlan { draws, plan })
}

/// Imports one buffer into the graph.
fn import_buffer(
    graph: &mut RenderGraph,
    name: &'static str,
    buffer: WaterShadingImportedBuffer,
) -> Result<BufferHandle, WaterShadingPassError> {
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
fn nonzero(bytes: u64, resource: &'static str) -> Result<NonZeroU64, WaterShadingPassError> {
    NonZeroU64::new(bytes).ok_or(WaterShadingPassError::EmptyBuffer { resource })
}
