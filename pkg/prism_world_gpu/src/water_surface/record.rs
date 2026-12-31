//! Byte and word layout of the water-surface records.
//!
//! Three records make up the ABI, all little-endian on the wire and all
//! described by fixed word offsets, so decoding is a byte shuffle rather than a
//! reinterpretation of a host struct:
//!
//! * [`WaterSurfaceVertex`] — 16 bytes, `[x_mm, height_mm, z_mm, flags]`.
//! * [`WaterSurfaceStrip`] — 16 bytes, one draw: `[first_index, index_count,
//!   reach, kind]`.
//! * [`WaterSurfaceCellRecord`] — 64 bytes, the kernel's per-invocation input;
//!   one record emits the four vertices of one cell quad.
//!
//! The layout is endian independent because every field is an `i32`/`u32` word
//! written with `to_le_bytes` and read back with `from_le_bytes`; the byte order
//! of the host never decides the byte order of the buffer, and a big-endian
//! consumer reads the same values.

use crate::water_surface::math::{
    WaterCellCoord, WATER_SURFACE_ABI_VERSION, WATER_SURFACE_CELL_WORDS, WATER_SURFACE_STRIP_WORDS,
    WATER_SURFACE_VERTEX_FLAGS, WATER_SURFACE_VERTEX_WORDS,
};
use crate::water_surface::WaterSurfaceError;

/// `reach` value of a strip that belongs to no single reach.
pub const WATER_SURFACE_STRIP_NO_REACH: u32 = u32::MAX;

/// Strip kind: a run of river reach cells.
pub const WATER_SURFACE_STRIP_KIND_REACH: u32 = 0;

/// Strip kind: the pond cell patches.
pub const WATER_SURFACE_STRIP_KIND_POND: u32 = 1;

/// All strip kinds this ABI defines.
pub const WATER_SURFACE_STRIP_KINDS: u32 = 2;

/// Cell flag: the cell belongs to a river reach.
pub const WATER_SURFACE_CELL_FLAG_CHANNEL: u32 = 1 << 0;

/// Cell flag: the cell belongs to a pond patch.
pub const WATER_SURFACE_CELL_FLAG_POND: u32 = 1 << 1;

/// Every cell flag bit this ABI defines.
pub const WATER_SURFACE_CELL_FLAGS: u32 =
    WATER_SURFACE_CELL_FLAG_CHANNEL | WATER_SURFACE_CELL_FLAG_POND;

/// One water-surface vertex: position plus the flags a shader branches on.
///
/// Field offsets are fixed: `x_mm` at 0, `height_mm` at 4, `z_mm` at 8, `flags`
/// at 12. The record is `#[repr(C)]` so the device mirror is one `vec4<i32>`
/// with no padding, and [`Self::to_bytes`] makes the wire form explicit rather
/// than relying on the host struct layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
pub struct WaterSurfaceVertex {
    /// Position along the lattice `x` axis, in millimetres.
    pub x_mm: i32,
    /// Water surface height, in millimetres.
    pub height_mm: i32,
    /// Position along the lattice `z` axis, in millimetres.
    pub z_mm: i32,
    /// Reserved, must be zero.
    ///
    /// Neither the corner index nor the patch kind is stored here: welding merges
    /// every referent of a lattice corner into one vertex, so any per-referent
    /// value would make the seam depend on which cell ran first. The patch kind
    /// lives on the strip.
    pub flags: u32,
}

impl WaterSurfaceVertex {
    /// Creates a vertex.
    #[must_use]
    pub const fn new(x_mm: i32, height_mm: i32, z_mm: i32, flags: u32) -> Self {
        Self {
            x_mm,
            height_mm,
            z_mm,
            flags,
        }
    }

    /// The vertex as four little-endian words.
    #[must_use]
    pub const fn words(&self) -> [u32; WATER_SURFACE_VERTEX_WORDS] {
        [
            self.x_mm as u32,
            self.height_mm as u32,
            self.z_mm as u32,
            self.flags,
        ]
    }

    /// The vertex as the 16 bytes the device writes.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; WATER_SURFACE_VERTEX_BYTES] {
        let mut out = [0_u8; WATER_SURFACE_VERTEX_BYTES];
        for (index, word) in self.words().iter().enumerate() {
            let offset = index * 4;
            out[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
        }
        out
    }

    /// Decodes one vertex from exactly 16 bytes.
    ///
    /// # Errors
    ///
    /// [`WaterSurfaceError::ShortSlice`] when fewer than 16 bytes are available
    /// and [`WaterSurfaceError::ReservedWordNotZero`] when `flags` carries a bit
    /// this ABI does not define.
    pub fn decode(bytes: &[u8]) -> Result<Self, WaterSurfaceError> {
        let words = read_words::<WATER_SURFACE_VERTEX_WORDS>(bytes)?;
        let vertex = Self {
            x_mm: words[0] as i32,
            height_mm: words[1] as i32,
            z_mm: words[2] as i32,
            flags: words[3],
        };
        vertex.validate()?;
        Ok(vertex)
    }

    /// Checks the flags for undefined bits.
    ///
    /// # Errors
    ///
    /// [`WaterSurfaceError::ReservedWordNotZero`] for a bit outside
    /// [`WATER_SURFACE_VERTEX_FLAGS`].
    pub fn validate(&self) -> Result<(), WaterSurfaceError> {
        let stray = self.flags & !WATER_SURFACE_VERTEX_FLAGS;
        if stray != 0 {
            return Err(WaterSurfaceError::ReservedWordNotZero { word: stray });
        }
        Ok(())
    }

    /// Decodes every complete vertex in `bytes`, ignoring a trailing partial.
    ///
    /// # Errors
    ///
    /// [`WaterSurfaceError::ReservedWordNotZero`] for any malformed flags word.
    pub fn decode_all(bytes: &[u8]) -> Result<Vec<Self>, WaterSurfaceError> {
        let mut vertices = Vec::with_capacity(bytes.len() / WATER_SURFACE_VERTEX_BYTES);
        for chunk in bytes.chunks_exact(WATER_SURFACE_VERTEX_BYTES) {
            vertices.push(Self::decode(chunk)?);
        }
        Ok(vertices)
    }
}

/// Bytes of one water-surface vertex.
pub const WATER_SURFACE_VERTEX_BYTES: usize =
    crate::water_surface::math::WATER_SURFACE_VERTEX_BYTES as usize;

/// One draw: a run of indices into the shared vertex buffer.
///
/// A reach contributes one strip covering all of its cells, all pond cells share
/// one further strip, so a frame's draw count is the wet-reach count plus at most
/// one.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WaterSurfaceStrip {
    /// First index of the run.
    pub first_index: u32,
    /// Number of indices in the run; a multiple of three.
    pub index_count: u32,
    /// Reach this run belongs to, or [`WATER_SURFACE_STRIP_NO_REACH`].
    pub reach: u32,
    /// [`WATER_SURFACE_STRIP_KIND_REACH`] or [`WATER_SURFACE_STRIP_KIND_POND`].
    pub kind: u32,
}

impl WaterSurfaceStrip {
    /// Creates a strip record.
    #[must_use]
    pub const fn new(first_index: u32, index_count: u32, reach: u32, kind: u32) -> Self {
        Self {
            first_index,
            index_count,
            reach,
            kind,
        }
    }

    /// The strip as four little-endian words.
    #[must_use]
    pub const fn words(&self) -> [u32; WATER_SURFACE_STRIP_WORDS] {
        [self.first_index, self.index_count, self.reach, self.kind]
    }

    /// The strip as the 16 bytes a draw reads.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; 16] {
        let mut out = [0_u8; 16];
        for (index, word) in self.words().iter().enumerate() {
            let offset = index * 4;
            out[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
        }
        out
    }

    /// Decodes one strip from exactly 16 bytes.
    ///
    /// # Errors
    ///
    /// [`WaterSurfaceError::ShortSlice`] when fewer than 16 bytes are available
    /// and [`WaterSurfaceError::StripKindOutOfRange`] for an unknown kind.
    pub fn decode(bytes: &[u8]) -> Result<Self, WaterSurfaceError> {
        let words = read_words::<WATER_SURFACE_STRIP_WORDS>(bytes)?;
        let strip = Self::new(words[0], words[1], words[2], words[3]);
        strip.validate()?;
        Ok(strip)
    }

    /// Checks the kind tag.
    ///
    /// # Errors
    ///
    /// [`WaterSurfaceError::StripKindOutOfRange`] at or above
    /// [`WATER_SURFACE_STRIP_KINDS`].
    pub fn validate(&self) -> Result<(), WaterSurfaceError> {
        if self.kind >= WATER_SURFACE_STRIP_KINDS {
            return Err(WaterSurfaceError::StripKindOutOfRange { kind: self.kind });
        }
        Ok(())
    }

    /// Index one past the last index of the run.
    #[must_use]
    pub const fn end_index(&self) -> u32 {
        self.first_index.saturating_add(self.index_count)
    }
}

/// One kernel invocation's input: a cell and the four corner levels of its quad.
///
/// The corner levels are resolved on the host by [`crate::water_surface::corner_levels`],
/// which takes the maximum over the wet cells touching the corner. Two cells that
/// share a corner therefore carry the same value for it, which is what makes the
/// welded mesh crack free.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WaterSurfaceCellRecord {
    /// Lattice `x` of the cell.
    pub x: i32,
    /// Lattice `z` of the cell.
    pub z: i32,
    /// Surface level of the cell itself, in millimetres.
    pub level_mm: i32,
    /// Water depth of the cell, in millimetres.
    pub depth_mm: i32,
    /// Corner surface level of corner 0, in millimetres.
    pub corner_0_mm: i32,
    /// Corner surface level of corner 1, in millimetres.
    pub corner_1_mm: i32,
    /// Corner surface level of corner 2, in millimetres.
    pub corner_2_mm: i32,
    /// Corner surface level of corner 3, in millimetres.
    pub corner_3_mm: i32,
    /// [`WATER_SURFACE_CELL_FLAG_CHANNEL`] or
    /// [`WATER_SURFACE_CELL_FLAG_POND`].
    pub flags: u32,
    /// Flow accumulation of the cell, saturated at the record's domain.
    pub accumulation: u32,
    /// Total stored water of the cell, in hydrology units.
    pub water: u32,
    /// Capacity of the cell, in hydrology units.
    pub capacity: u32,
    /// Terrain elevation of the cell, in elevation units.
    pub elevation: i32,
    /// Flow-derived half width of the channel section, in millimetres.
    ///
    /// The quad mesh derives its width from the cell lattice, so the kernel does
    /// not read this word: it travels with the record so a widening pass has the
    /// hydrology-derived width on the device without a second upload.
    pub half_width_mm: i32,
    /// Reserved, must be zero.
    pub reserved_1: u32,
}

impl WaterSurfaceCellRecord {
    /// The four corner levels in corner order.
    #[must_use]
    pub const fn corners(&self) -> [i32; 4] {
        [
            self.corner_0_mm,
            self.corner_1_mm,
            self.corner_2_mm,
            self.corner_3_mm,
        ]
    }

    /// The cell coordinate this record describes.
    #[must_use]
    pub const fn coord(&self) -> WaterCellCoord {
        WaterCellCoord::new(self.x, self.z)
    }

    /// Whether the cell belongs to a pond patch.
    #[must_use]
    pub const fn is_pond(&self) -> bool {
        self.flags & WATER_SURFACE_CELL_FLAG_POND != 0
    }

    /// The section as the sixteen little-endian words the kernel reads.
    ///
    /// Layout: `[x, z, level_mm, depth_mm, corner_0..corner_3, flags,
    /// accumulation, water, capacity, elevation, half_width_mm, 0, abi]`.
    #[must_use]
    pub const fn words(&self) -> [u32; WATER_SURFACE_CELL_WORDS] {
        [
            self.x as u32,
            self.z as u32,
            self.level_mm as u32,
            self.depth_mm as u32,
            self.corner_0_mm as u32,
            self.corner_1_mm as u32,
            self.corner_2_mm as u32,
            self.corner_3_mm as u32,
            self.flags,
            self.accumulation,
            self.water,
            self.capacity,
            self.elevation as u32,
            self.half_width_mm as u32,
            self.reserved_1,
            WATER_SURFACE_ABI_VERSION,
        ]
    }

    /// The record as the 64 bytes the kernel reads.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; 64] {
        let mut out = [0_u8; 64];
        for (index, word) in self.words().iter().enumerate() {
            let offset = index * 4;
            out[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
        }
        out
    }

    /// Decodes one record from exactly 64 bytes.
    ///
    /// # Errors
    ///
    /// [`WaterSurfaceError::ShortSlice`] when fewer than 64 bytes are available,
    /// [`WaterSurfaceError::AbiMismatch`] for a foreign ABI version and
    /// [`WaterSurfaceError::ReservedWordNotZero`] for a non-zero reserved word or
    /// an undefined flag bit.
    pub fn decode(bytes: &[u8]) -> Result<Self, WaterSurfaceError> {
        let words = read_words::<WATER_SURFACE_CELL_WORDS>(bytes)?;
        if words[15] != WATER_SURFACE_ABI_VERSION {
            return Err(WaterSurfaceError::AbiMismatch { abi: words[15] });
        }
        let record = Self {
            x: words[0] as i32,
            z: words[1] as i32,
            level_mm: words[2] as i32,
            depth_mm: words[3] as i32,
            corner_0_mm: words[4] as i32,
            corner_1_mm: words[5] as i32,
            corner_2_mm: words[6] as i32,
            corner_3_mm: words[7] as i32,
            flags: words[8],
            accumulation: words[9],
            water: words[10],
            capacity: words[11],
            elevation: words[12] as i32,
            half_width_mm: words[13] as i32,
            reserved_1: words[14],
        };
        record.validate()?;
        Ok(record)
    }

    /// Checks the reserved words and the flag bits.
    ///
    /// # Errors
    ///
    /// [`WaterSurfaceError::ReservedWordNotZero`] for a non-zero reserved word or
    /// an undefined flag bit.
    pub fn validate(&self) -> Result<(), WaterSurfaceError> {
        if self.reserved_1 != 0 {
            return Err(WaterSurfaceError::ReservedWordNotZero {
                word: self.reserved_1,
            });
        }
        let stray = self.flags & !WATER_SURFACE_CELL_FLAGS;
        if stray != 0 {
            return Err(WaterSurfaceError::ReservedWordNotZero { word: stray });
        }
        Ok(())
    }

    /// Decodes every complete record in `bytes`, ignoring a trailing partial.
    ///
    /// # Errors
    ///
    /// Any error [`Self::decode`] reports.
    pub fn decode_all(bytes: &[u8]) -> Result<Vec<Self>, WaterSurfaceError> {
        let mut records = Vec::with_capacity(bytes.len() / 64);
        for chunk in bytes.chunks_exact(64) {
            records.push(Self::decode(chunk)?);
        }
        Ok(records)
    }
}

/// Bytes of one cell record.
pub const WATER_SURFACE_CELL_RECORD_BYTES: usize =
    crate::water_surface::math::WATER_SURFACE_CELL_BYTES as usize;

/// Reads `COUNT` little-endian words from the head of `bytes`.
///
/// # Errors
///
/// [`WaterSurfaceError::ShortSlice`] when `bytes` is shorter than `COUNT * 4`.
fn read_words<const COUNT: usize>(bytes: &[u8]) -> Result<[u32; COUNT], WaterSurfaceError> {
    let required = COUNT * 4;
    if bytes.len() < required {
        return Err(WaterSurfaceError::ShortSlice {
            required: required as u64,
            available: bytes.len() as u64,
        });
    }
    let mut words = [0_u32; COUNT];
    for (index, word) in words.iter_mut().enumerate() {
        let offset = index * 4;
        let mut raw = [0_u8; 4];
        raw.copy_from_slice(&bytes[offset..offset + 4]);
        *word = u32::from_le_bytes(raw);
    }
    Ok(words)
}
