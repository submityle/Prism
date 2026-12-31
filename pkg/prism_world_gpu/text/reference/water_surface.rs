//! Golden twin for `water_surface.wgsl`.
//!
//! This is the CPU mirror of the vertex-expansion kernel. Per
//! `docs/CODE_RULES.md` §8.1/§8.2 it exists only for parity, determinism and
//! layout checks; the kernel stays the production path and nothing in `src/`
//! depends on this file outside `cfg(test)`.
//!
//! It reads **nothing but the device words**: a cell-record byte array laid out
//! as documented in `docs/water_surface_geometry_zh.md` §5.3, from which it
//! re-derives the record fields itself. It imports no type from
//! `prism_world_gpu` and calls none of the crate's helpers, so it cannot agree
//! with the packer by construction — agreement means the two implementations of
//! the same integer arithmetic produced the same bytes.
//!
//! The kernel has no float and no atomic, so the comparison is **exact**: the
//! twin's bytes must equal the device's bytes, not approximate them.

// Each test target uses a different subset of the twin.
#![allow(dead_code)]

/// Bytes of one cell record; identical to the WGSL `16u` stride.
pub const CELL_BYTES: usize = 64;

/// Words of one cell record.
pub const CELL_WORDS: usize = CELL_BYTES / 4;

/// Bytes of one vertex.
pub const VERTEX_BYTES: usize = 16;

/// Corners of one cell record, and therefore vertices per cell.
pub const CORNERS: usize = 4;

/// Word offsets inside a cell record, from the documented layout.
pub const WORD_X: usize = 0;
/// Word offset of the lattice `z`.
pub const WORD_Z: usize = 1;
/// Word offset of the cell's own level.
pub const WORD_LEVEL_MM: usize = 2;
/// Word offset of the four corner levels, in corner order.
pub const WORD_CORNER_0_MM: usize = 4;
/// Word offset of the ABI version, the last word of the record.
pub const WORD_ABI: usize = 15;

/// The twin's own error type: a static description, so the file needs no import.
pub type TwinError = &'static str;

/// Reads one little-endian word at `index`.
fn word(bytes: &[u8], index: usize) -> Result<u32, TwinError> {
    let offset = index * 4;
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or("twin: record bytes are shorter than the layout")?;
    let mut out = [0_u8; 4];
    out.copy_from_slice(slice);
    Ok(u32::from_le_bytes(out))
}

/// Expands one corner of one cell into the four vertex words the kernel writes.
///
/// Mirrors `write_corner` step by step: `dx = corner & 1`, `dz = corner >> 1`,
/// `x_mm = (x + dx) * cell_mm`, `z_mm = (z + dz) * cell_mm`, level copied
/// verbatim, flags word zero. Every product is checked rather than wrapped, so a
/// domain escape surfaces as an error instead of a silent difference.
///
/// # Errors
///
/// `"twin: corner out of range"` above corner 3 and
/// `"twin: millimetre product does not fit an i32"` when a product overflows.
pub fn vertex_words(
    x: i32,
    z: i32,
    corner: u32,
    level_mm: i32,
    cell_mm: i32,
) -> Result<[u32; 4], TwinError> {
    if corner as usize >= CORNERS {
        return Err("twin: corner out of range");
    }
    let dx = (corner & 1) as i32;
    let dz = ((corner >> 1) & 1) as i32;
    let x_mm = x
        .checked_add(dx)
        .and_then(|sum| sum.checked_mul(cell_mm))
        .ok_or("twin: millimetre product does not fit an i32")?;
    let z_mm = z
        .checked_add(dz)
        .and_then(|sum| sum.checked_mul(cell_mm))
        .ok_or("twin: millimetre product does not fit an i32")?;
    // The flags word is reserved and the kernel writes 0: welding merges every
    // referent of a lattice corner into one vertex, so the corner index must not
    // leak into the bytes.
    Ok([x_mm as u32, level_mm as u32, z_mm as u32, 0])
}

/// Expands `cells` records into the vertex words the kernel produces, in order.
///
/// The order is cell major then corner, exactly the order the kernel writes, so
/// the result is comparable with the device readback word for word. The ABI word
/// is checked first: a record from another layout must fail here rather than be
/// read as if it were this one.
///
/// # Errors
///
/// `"twin: record bytes are shorter than the layout"`,
/// `"twin: foreign abi"`, `"twin: reserved word is not zero"` and any error of
/// [`vertex_words`].
pub fn vertices(records: &[u8], cells: usize, cell_mm: i32) -> Result<Vec<[u32; 4]>, TwinError> {
    let needed = cells
        .checked_mul(CELL_BYTES)
        .ok_or("twin: record byte count overflows")?;
    if records.len() < needed {
        return Err("twin: record bytes are shorter than the layout");
    }
    let mut out = Vec::with_capacity(cells.saturating_mul(CORNERS));
    for cell in 0..cells {
        let base = cell * CELL_BYTES;
        let record = &records[base..base + CELL_BYTES];
        if word(record, WORD_ABI)? != 1 {
            return Err("twin: foreign abi");
        }
        if word(record, 14)? != 0 {
            return Err("twin: reserved word is not zero");
        }
        let x = word(record, WORD_X)? as i32;
        let z = word(record, WORD_Z)? as i32;
        for corner in 0..CORNERS {
            let level = word(record, WORD_CORNER_0_MM + corner)? as i32;
            out.push(vertex_words(x, z, corner as u32, level, cell_mm)?);
        }
    }
    Ok(out)
}

/// Expands `cells` records into the contiguous little-endian vertex bytes.
///
/// # Errors
///
/// Any error of [`vertices`].
pub fn bytes(records: &[u8], cells: usize, cell_mm: i32) -> Result<Vec<u8>, TwinError> {
    let words = vertices(records, cells, cell_mm)?;
    let mut out = Vec::with_capacity(words.len().saturating_mul(VERTEX_BYTES));
    for vertex in words {
        for value in vertex {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(out)
}
