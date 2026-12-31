//! Host twin of the water-shading composite.
//!
//! This is a second, independent implementation of the arithmetic that
//! `src/shaders/water_shading_pass.wgsl` performs, written from the documented
//! byte layout rather than by calling the library: it reads the *uploaded*
//! uniform bytes and the *uploaded* record bytes, decodes them at the documented
//! offsets, and produces the eight-bit colour a pixel must have. Nothing here
//! shares code with `prism_world_gpu::water_shading_pass`, so a device readback
//! that matches this file proves the shader, the ABI and the lowering agree
//! rather than proving a formula equals itself.
//!
//! The arithmetic is integer Q16.16 because that is what the shader runs:

#![allow(dead_code)]
//!
//! ```text
//! fresnel = record word 4
//! normal  = record words 0..2
//! light   = ambient + ((diffuse * max(n · UP, 0)) >> 16)
//! mixed   = base + (((sky - base) * fresnel) >> 16)
//! shade   = clamp((mixed * light) >> 16, 0, 65536)
//! byte    = (shade * 255 + 32768) >> 16
//! ```
//!
//! Byte offsets mirror the shader's uniform table: `0` view-projection (64 B,
//! row major), `64` base rgb + ambient in `w`, `80` sky rgb + diffuse in `w`,
//! `96` grid `[origin_x, origin_z, width, height]`, `112` meta
//! `[cell_mm, record_count, abi, reserved]`.

/// Q16.16 one.
pub const Q16_ONE: i32 = 65_536;

/// Little-endian words per shading record (32 bytes).
pub const RECORD_WORDS: usize = 8;

/// Bytes per shading record.
pub const RECORD_BYTES: usize = RECORD_WORDS * 4;

/// Bytes per cell-grid slot.
pub const GRID_BYTES: usize = 4;

/// Bytes of the parameter uniform.
pub const UNIFORM_BYTES: usize = 128;

/// Record word index of the normal `x` component.
pub const WORD_NORMAL_X: usize = 0;
/// Record word index of the normal `y` component.
pub const WORD_NORMAL_Y: usize = 1;
/// Record word index of the normal `z` component.
pub const WORD_NORMAL_Z: usize = 2;
/// Record word index of the Fresnel reflectance.
pub const WORD_FRESNEL: usize = 4;

/// The light the diffuse term is measured against, matching the shader.
pub const LIGHT_Q16: [i32; 3] = [0, 65_536, 0];

/// A grid slot that holds no water.
pub const DRY_SLOT: u32 = 0;

/// `(x * y) >> 16` for `y` in `[0, 65536]`, without 32-bit overflow.
///
/// The shader splits the product exactly this way, so both sides floor
/// identically. `x * y` reaches `2^32` for the documented palette, one bit past
/// `i32`, so `x` is taken as `high * 2^16 + low` and only `low * y` needs the
/// wider type — and that stays inside `u32` because `y` is a Q16.16 fraction.
#[must_use]
pub fn mul_q16(x: i32, y: i32) -> i32 {
    assert!(
        (0..=Q16_ONE).contains(&y),
        "mul_q16 second operand must be a Q16.16 fraction: {y}"
    );
    let high = x >> 16;
    let low = (x & 0xFFFF) as u32;
    let product = low * y as u32;
    high * y + (product >> 16) as i32
}

/// Q16.16 dot product; every component of `b` must be in `[0, 65536]`.
#[must_use]
pub fn dot_q16(a: [i32; 3], b: [i32; 3]) -> i32 {
    mul_q16(a[0], b[0]) + mul_q16(a[1], b[1]) + mul_q16(a[2], b[2])
}

/// Linear blend of two Q16.16 channels.
#[must_use]
pub fn mix_q16(base: i32, sky: i32, fresnel: i32) -> i32 {
    base + mul_q16(sky - base, fresnel)
}

/// Ambient plus the Lambert term against [`LIGHT_Q16`].
#[must_use]
pub fn light_q16(normal: [i32; 3], ambient: i32, diffuse: i32) -> i32 {
    let cosine = dot_q16(normal, LIGHT_Q16).clamp(0, Q16_ONE);
    ambient + mul_q16(diffuse, cosine)
}

/// Scales a mixed channel by the light term, clamped to one.
#[must_use]
pub fn shade_q16(mixed: i32, light: i32) -> i32 {
    mul_q16(mixed, light).clamp(0, Q16_ONE)
}

/// Q16.16 to an eight-bit unorm code, rounding to nearest.
#[must_use]
pub fn quantise_q16(value: i32) -> u8 {
    u8::try_from((value * 255 + 32_768) >> 16).unwrap_or(255)
}

/// The material palette decoded from the uniform bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Palette {
    /// Base colour, rgb in Q16.16.
    pub base: [i32; 3],
    /// Sky colour, rgb in Q16.16.
    pub sky: [i32; 3],
    /// Ambient light fraction.
    pub ambient: i32,
    /// Diffuse light fraction.
    pub diffuse: i32,
}

impl Palette {
    /// Decodes the palette at the documented offsets.
    ///
    /// # Panics
    ///
    /// When `uniform` is shorter than [`UNIFORM_BYTES`].
    #[must_use]
    pub fn decode(uniform: &[u8]) -> Self {
        assert!(
            uniform.len() >= UNIFORM_BYTES,
            "uniform is {} bytes, need {UNIFORM_BYTES}",
            uniform.len()
        );
        Self {
            base: [
                read_word(uniform, 64) as i32,
                read_word(uniform, 68) as i32,
                read_word(uniform, 72) as i32,
            ],
            sky: [
                read_word(uniform, 80) as i32,
                read_word(uniform, 84) as i32,
                read_word(uniform, 88) as i32,
            ],
            ambient: read_word(uniform, 76) as i32,
            diffuse: read_word(uniform, 92) as i32,
        }
    }
}

/// The cell grid decoded from the wire form and the uniform's grid lane.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Grid {
    /// `[x, z]` lattice coordinate of slot zero.
    pub origin: [i32; 2],
    /// Slots per row.
    pub width: u32,
    /// Slot rows.
    pub height: u32,
    /// Biased record indices.
    pub slots: Vec<u32>,
}

impl Grid {
    /// Decodes the grid lane and the slot buffer.
    ///
    /// # Panics
    ///
    /// When `uniform` is short, or `slots` is shorter than `width * height`
    /// slots: both are ABI violations, not conditions this twin silently repairs.
    #[must_use]
    pub fn decode(uniform: &[u8], slots: &[u8]) -> Self {
        assert!(uniform.len() >= UNIFORM_BYTES, "short uniform");
        let grid = [
            read_word(uniform, 96) as i32,
            read_word(uniform, 100) as i32,
            read_word(uniform, 104) as i32,
            read_word(uniform, 108) as i32,
        ];
        let width = u32::try_from(grid[2]).expect("grid width");
        let height = u32::try_from(grid[3]).expect("grid height");
        let count = usize::try_from(u64::from(width) * u64::from(height)).expect("slot count");
        assert!(
            slots.len() >= count * GRID_BYTES,
            "grid buffer is {} bytes, need {}",
            slots.len(),
            count * GRID_BYTES
        );
        let mut decoded = Vec::with_capacity(count);
        for slot in 0..count {
            decoded.push(read_word(slots, slot * GRID_BYTES));
        }
        Self {
            origin: [grid[0], grid[1]],
            width,
            height,
            slots: decoded,
        }
    }

    /// The zero-based record index at a lattice coordinate, if any water.
    #[must_use]
    pub fn record_index(&self, x: i32, z: i32) -> Option<usize> {
        let local_x = i64::from(x) - i64::from(self.origin[0]);
        let local_z = i64::from(z) - i64::from(self.origin[1]);
        if local_x < 0
            || local_z < 0
            || local_x >= i64::from(self.width)
            || local_z >= i64::from(self.height)
        {
            return None;
        }
        let slot = usize::try_from(local_z * i64::from(self.width) + local_x).ok()?;
        let biased = *self.slots.get(slot)?;
        (biased != DRY_SLOT).then(|| usize::try_from(biased - 1).expect("record index"))
    }
}

/// Shading colour of one record, as the target stores it.
///
/// # Panics
///
/// When `record` is not a whole [`RECORD_BYTES`] record.
#[must_use]
pub fn shade_record(record: &[u8], palette: &Palette) -> [u8; 4] {
    assert!(
        record.len() >= RECORD_BYTES,
        "record is {} bytes, need {RECORD_BYTES}",
        record.len()
    );
    let normal = [
        read_word(record, WORD_NORMAL_X * 4) as i32,
        read_word(record, WORD_NORMAL_Y * 4) as i32,
        read_word(record, WORD_NORMAL_Z * 4) as i32,
    ];
    let fresnel = read_word(record, WORD_FRESNEL * 4) as i32;
    let light = light_q16(normal, palette.ambient, palette.diffuse);
    let channel = |index: usize| -> u8 {
        quantise_q16(shade_q16(
            mix_q16(palette.base[index], palette.sky[index], fresnel),
            light,
        ))
    };
    [channel(0), channel(1), channel(2), 255]
}

/// The record index a world position falls on, exactly as the fragment shader
/// resolves it: floor the millimetre position by the cell size, then look the
/// lattice coordinate up.
#[must_use]
pub fn record_at(uniform: &[u8], slots: &[u8], world_mm: [f32; 2]) -> Option<usize> {
    let grid = Grid::decode(uniform, slots);
    // `meta.x` is an unsigned *integer* count of millimetres, not an `f32` bit
    // pattern: it is compared against the shading ABI's `16..=4096` domain.
    let cell_mm = read_word(uniform, 112) as f32;
    assert!(cell_mm > 0.0, "cell size must be positive");
    let lattice = [
        (world_mm[0] / cell_mm).floor() as i32,
        (world_mm[1] / cell_mm).floor() as i32,
    ];
    grid.record_index(lattice[0], lattice[1])
}

/// The colour a pixel at `world_mm` must have, or `None` when the fragment is
/// discarded (outside the grid, or over a dry slot).
#[must_use]
pub fn shade_world(
    uniform: &[u8],
    records: &[u8],
    slots: &[u8],
    world_mm: [f32; 2],
) -> Option<[u8; 4]> {
    let index = record_at(uniform, slots, world_mm)?;
    let start = index * RECORD_BYTES;
    let end = start + RECORD_BYTES;
    let record = records.get(start..end)?;
    Some(shade_record(record, &Palette::decode(uniform)))
}

/// Reads one little-endian word.
fn read_word(bytes: &[u8], offset: usize) -> u32 {
    let end = offset + 4;
    let lane = bytes.get(offset..end).expect("lane in range");
    u32::from_le_bytes([lane[0], lane[1], lane[2], lane[3]])
}
