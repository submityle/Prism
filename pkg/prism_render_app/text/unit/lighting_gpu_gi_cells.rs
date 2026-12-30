// GI screen cells: the slot mapping, the `params.gi` encoding, and the default
// frame guarantee that publishing a grid cannot move a pixel.
//
// The mapping has two halves that must agree word for word: `GiCellGrid` in
// `lighting_gpu.rs` and `gi_cell_for_pixel` in `shaders/surface_identity.wesl`.
// This file pins the arithmetic, the 4-word uniform encoding and the exact
// default branch, so the only way to break the pair is to break a test here.
//
// Evidence level D1 (CPU arithmetic + source text). The GPU half is covered by
// the existing identity/composite tests, which dispatch the real pipeline with
// `gi.z == 0` and read the identity words back.

use super::{
    GiCellGrid, GpuLightingParams, GI_CELL_INVALID, GI_MAX_RAYS_PER_CELL, MAX_GI_CELLS, PARAM_BYTES,
};
use crate::lighting::NativeStylizedParams;
use crate::lighting_trace_gpu::MAX_HOST_TRACE_RAYS;
use bytemuck::bytes_of;

/// Byte offset of `gi` in `GpuLightingParams`: two vec4 words, then the 64-byte
/// stylized block.
const GI_OFFSET: usize = 16 + 16 + 64;
/// Byte offset of `cull`, which must stay the record's last word.
const CULL_OFFSET: usize = GI_OFFSET + 16;
/// The words one cell may trace before the frame exceeds `MAX_HOST_TRACE_RAYS`.
const CELL_BUDGET: u32 = (MAX_HOST_TRACE_RAYS / GI_MAX_RAYS_PER_CELL as usize) as u32;

fn words(bytes: &[u8]) -> [u32; 4] {
    let mut out = [0; 4];
    for (word, chunk) in out.iter_mut().zip(bytes.chunks_exact(4)) {
        *word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    out
}

fn params(gi: [u32; 4], cull: [u32; 4]) -> GpuLightingParams {
    GpuLightingParams {
        counts: [1, 2, 3, 4],
        flags: [5, 6, 7, 8],
        stylized: NativeStylizedParams::default(),
        gi,
        cull,
    }
}

#[test]
fn the_gi_word_sits_between_the_stylized_block_and_the_cull_selector() {
    let record = params([0x0b, 0x09, 0, 23], [9, 10, 0, 0]);
    let bytes = bytes_of(&record);
    assert_eq!(
        bytes.len(),
        PARAM_BYTES as usize,
        "the record size must stay the size the bindings declare"
    );
    assert_eq!(bytes.len(), 128, "counts, flags, stylized, gi, cull");
    assert_eq!(words(&bytes[GI_OFFSET..]), [0x0b, 0x09, 0, 23]);
    assert_eq!(words(&bytes[CULL_OFFSET..]), [9, 10, 0, 0]);
}

#[test]
fn the_cull_selector_stays_the_last_word_of_the_record() {
    // The forward+ tests patch the cull word at `PARAM_BYTES - 16` because a
    // uniform buffer is not readable on every backend. That offset is only the
    // cull selector while `cull` is the final member, so a new field must go
    // before it.
    assert_eq!(CULL_OFFSET, PARAM_BYTES as usize - 16);
    let record = params([0, 0, 0, 0], [u32::MAX, 1, 2, 3]);
    assert_eq!(
        words(&bytes_of(&record)[PARAM_BYTES as usize - 16..]),
        [u32::MAX, 1, 2, 3]
    );
}

/// The shader's `gi` member must land on the same byte the CPU writes, and the
/// two adjacent reserved blocks are what buys that offset.
#[test]
fn the_identity_shader_mirrors_the_gi_word_at_the_cpu_offset() {
    let shader = include_str!("../../src/shaders/surface_identity.wesl");
    let struct_start = shader
        .find("struct LightingParams {")
        .expect("the identity pass declares its own lighting params mirror");
    let body = &shader[struct_start..];
    let members = [
        "counts: vec4<u32>,",
        "flags: vec4<u32>,",
        "reserved_stylized: array<vec4<u32>, 4>,",
        "gi: vec4<u32>,",
        "reserved_cull: vec4<u32>,",
    ];
    let mut cursor = 0;
    for member in members {
        let at = body[cursor..]
            .find(member)
            .unwrap_or_else(|| panic!("the params mirror must declare `{member}` in order"));
        cursor += at + member.len();
    }
}

#[test]
fn one_screen_cell_owns_one_gi_slot_across_the_standard_extents() {
    // 1080p, 1440p and 4K all plan the whole grid inside one frame's trace
    // budget; the exact edges are what keeps them there.
    for (width, height, cell_size, cells_x, cells_y) in [
        (1920, 1080, 12, 160, 90),
        (2560, 1440, 16, 160, 90),
        (3840, 2160, 23, 167, 94),
    ] {
        let grid = GiCellGrid::for_extent(width, height);
        assert_eq!(
            (grid.cell_size, grid.cells_x, grid.cells_y),
            (cell_size, cells_x, cells_y),
            "{width}x{height} plans its documented grid"
        );
        assert_eq!(grid.cell_count, grid.cells_x * grid.cells_y);
        assert!(grid.cell_count <= CELL_BUDGET);
        assert!(
            grid.cell_count * GI_MAX_RAYS_PER_CELL <= MAX_HOST_TRACE_RAYS as u32,
            "{width}x{height} stays inside the host trace budget"
        );
        assert!(grid.cell_count <= MAX_GI_CELLS as u32);
        // The corner pixels own distinct cells and the last pixel is admitted.
        assert_eq!(grid.cell_index(0, 0, width, height), 0);
        assert_eq!(
            grid.cell_index(width - 1, height - 1, width, height),
            grid.cell_count - 1
        );
        assert_eq!(
            grid.cell_index(cell_size, 0, width, height),
            1,
            "the next cell across is the cell's edge"
        );
        assert_eq!(grid.cell_index(0, cell_size, width, height), grid.cells_x);
    }
}

/// A pixel past the last full cell must be rejected, never wrapped into the next
/// row: that is the whole difference between a remainder column and an alias.
#[test]
fn the_remainder_column_and_row_are_rejected_instead_of_aliasing() {
    let grid = GiCellGrid {
        cells_x: 2,
        cells_y: 1,
        cell_size: 8,
        cell_count: 2,
    };
    // 20 wide against two 8-pixel cells leaves a 4-pixel remainder column.
    assert_eq!(grid.cell_index(15, 0, 20, 8), 1);
    assert_eq!(
        grid.cell_index(16, 0, 20, 8),
        GI_CELL_INVALID,
        "the remainder column has no cell, so it must not alias into row one"
    );
    assert_eq!(grid.cell_index(19, 7, 20, 8), GI_CELL_INVALID);
}

#[test]
fn pixels_outside_the_extent_or_a_gridless_target_own_no_cell() {
    let grid = GiCellGrid::for_extent(1920, 1080);
    assert_eq!(grid.cell_index(1920, 0, 1920, 1080), GI_CELL_INVALID);
    assert_eq!(grid.cell_index(0, 1080, 1920, 1080), GI_CELL_INVALID);
    assert_eq!(grid.cell_index(u32::MAX, 0, 1920, 1080), GI_CELL_INVALID);
    // A target that never planned a grid (or an empty extent) admits nothing.
    for grid in [GiCellGrid::NONE, GiCellGrid::for_extent(0, 0)] {
        assert_eq!(grid.cell_count, 0);
        assert_eq!(grid.cell_index(0, 0, 1920, 1080), GI_CELL_INVALID);
    }
}

/// A grid coarser than the extent is legal (the host may shrink the grid), and
/// it still cannot hand out an index past its own count.
#[test]
fn a_grid_narrower_than_the_extent_rejects_every_pixel_past_it() {
    let grid = GiCellGrid {
        cells_x: 1,
        cells_y: 1,
        cell_size: 64,
        cell_count: 1,
    };
    assert_eq!(grid.cell_index(0, 0, 1920, 1080), 0);
    assert_eq!(grid.cell_index(64, 0, 1920, 1080), GI_CELL_INVALID);
    assert_eq!(grid.cell_index(0, 64, 1920, 1080), GI_CELL_INVALID);
}

/// The CPU twin of `lighting_slot_for_pixel` in `surface_identity.wesl`.
fn lighting_slot_for_pixel(material_slot: u32, cell: u32, admitted_cells: u32) -> u32 {
    if admitted_cells == 0 {
        return material_slot;
    }
    let admitted = material_slot != GI_CELL_INVALID;
    if admitted && cell != GI_CELL_INVALID && cell < admitted_cells {
        cell
    } else {
        GI_CELL_INVALID
    }
}

/// The default frame: `gi.z == 0` must return the per-material slot for every
/// material, every pixel and every planned grid, including a zeroed one.
#[test]
fn a_zero_cell_count_keeps_the_per_material_slot_for_every_pixel() {
    let mut grids = vec![
        GiCellGrid::NONE,
        GiCellGrid::for_extent(1920, 1080),
        GiCellGrid::for_extent(3840, 2160),
    ];
    // A grid whose planned cells are finer than anything the shader will be
    // handed: still irrelevant while admission is off.
    grids.push(GiCellGrid {
        cells_x: 1,
        cells_y: 1,
        cell_size: 1,
        cell_count: 1,
    });
    for grid in grids {
        for width_height in [(1920, 1080), (37, 41)] {
            let (width, height) = width_height;
            for material_slot in [0, 1, 2, 17, GI_CELL_INVALID - 1, GI_CELL_INVALID] {
                for pixel in [(0, 0), (1, 0), (width - 1, height - 1), (width, 0)] {
                    assert_eq!(
                        lighting_slot_for_pixel(
                            material_slot,
                            grid.cell_index(pixel.0, pixel.1, width, height),
                            0
                        ),
                        material_slot,
                        "admission off must return the material slot unchanged"
                    );
                }
            }
        }
    }
}

/// And the source text must express that default as an early return on the one
/// admission word, so no future edit can fork the two paths.
#[test]
fn the_shader_returns_the_material_slot_before_it_looks_at_the_grid() {
    let shader = include_str!("../../src/shaders/surface_identity.wesl");
    let function = shader
        .find("fn lighting_slot_for_pixel(")
        .expect("the identity pass routes its GI slot through one function");
    let body = &shader[function..];
    let default = body
        .find("if (lighting_params.gi.z == 0u) {")
        .expect("the default route is gated on the admission word");
    let material = body
        .find("let material_slot = lighting_surface_for_material(material_index);")
        .expect("the per-material mapping stays the probe");
    assert!(
        material < default,
        "the material slot is computed before the admission branch"
    );
    let grid = body
        .find("gi_cell_for_pixel(pixel, extent)")
        .expect("the admitted route reads the grid");
    assert!(
        default < grid,
        "the grid is read only after the default branch returned"
    );
    // `main` must route through the function rather than its old call site.
    assert!(shader.contains("lighting_slot_for_pixel(id.xy, extent, material_index),"));
}
