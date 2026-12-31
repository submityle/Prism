//! Reference twin for the water-surface shading kernel.
//!
//! `pkg/prism_world_gpu/src/shaders/water_shading.wgsl` derives a unit normal, a
//! cosine and a Schlick Fresnel term from a 40-byte cell record; this file derives
//! the same 32-byte record from the same bytes without importing the crate, so a
//! disagreement is a transcription or ABI defect rather than a shared helper
//! agreeing with itself. It re-derives the arithmetic in `i64`/`u64` and applies
//! the same rounding rules (restoring square root rounded to nearest, division half
//! away from zero, exact power-of-two pre-scale, truncated reciprocal-square-root
//! series), because the claim under test is *byte identity* with the device, not a
//! loose error bound.
//!
//! Word layouts, little-endian, four-byte scalars, no padding:
//!
//! | cell word | field | | record word | field |
//! | --- | --- | --- | --- | --- |
//! | 0 | `x` | | 0 | `normal_x_q16` |
//! | 1 | `z` | | 1 | `normal_y_q16` |
//! | 2 | `centre_mm` | | 2 | `normal_z_q16` |
//! | 3 | `x_minus_mm` | | 3 | `cos_theta_q16` |
//! | 4 | `x_plus_mm` | | 4 | `fresnel_q16` |
//! | 5 | `z_minus_mm` | | 5 | `edge_mask` |
//! | 6 | `z_plus_mm` | | 6 | `reserved_1` |
//! | 7 | `presence` | | 7 | ABI |
//! | 8 | `reserved_1` | | | |
//! | 9 | ABI | | | |
//!
//! A cell record whose ABI word, presence mask, absent-side level or neighbour
//! delta is outside the documented domain is refused here exactly as the host stage
//! refuses it, so a test can compare the two on admitted input alone.

#![allow(dead_code)]

/// Twin error: the refusing condition, as a short static string.
pub type TwinError = &'static str;

/// Bytes in one cell record.
pub const CELL_BYTES: usize = 40;
/// Words in one cell record.
pub const CELL_WORDS: usize = 10;
/// Bytes in one shading record.
pub const RECORD_BYTES: usize = 32;
/// Words in one shading record.
pub const RECORD_WORDS: usize = 8;
/// Water-shading ABI version.
pub const ABI: u32 = 1;
/// `1.0` in Q16.16.
pub const Q16_ONE: i32 = 1 << 16;
/// Largest admitted absolute gradient, in millimetres.
pub const MAX_GRADIENT: i64 = 16384;
/// Largest admitted neighbour level delta, in millimetres.
pub const MAX_DELTA: i64 = 8192;
/// Largest admitted absolute lattice coordinate.
pub const MAX_ABS_COORD: i32 = 1 << 16;
/// Largest admitted cell edge, in millimetres.
pub const MAX_CELL_MM: i32 = 4096;
/// Smallest admitted cell edge, in millimetres.
pub const MIN_CELL_MM: i32 = 16;
/// Largest admitted view-direction component in Q1.15.
///
/// `1.0` is not representable in Q1.15, so the largest component is `32767` — the
/// same ceiling `WaterShadingView::validate` applies. (An earlier revision capped
/// this at 16384, which silently refused the canonical straight-up view and would
/// have made the device/twin byte-identity test skip the most common case.)
pub const MAX_VIEW: i64 = 32_767;

const WORD_X: usize = 0;
const WORD_Z: usize = 1;
const WORD_CENTRE_MM: usize = 2;
const WORD_X_MINUS_MM: usize = 3;
const WORD_X_PLUS_MM: usize = 4;
const WORD_Z_MINUS_MM: usize = 5;
const WORD_Z_PLUS_MM: usize = 6;
const WORD_PRESENCE: usize = 7;
const WORD_RESERVED: usize = 8;
const WORD_ABI: usize = 9;

/// Reads one little-endian `u32` word of a record.
fn word(bytes: &[u8], index: usize) -> Result<u32, TwinError> {
    let start = index.checked_mul(4).ok_or("word offset overflow")?;
    let end = start.checked_add(4).ok_or("word offset overflow")?;
    let slice = bytes.get(start..end).ok_or("short slice")?;
    let mut value = [0_u8; 4];
    value.copy_from_slice(slice);
    Ok(u32::from_le_bytes(value))
}

/// Square root of a `u32` rounded to nearest, by the restoring method.
///
/// `value` must be below `2^31`; the admitted normal domain gives
/// `S <= 2 * 16384^2 + 8192^2 = 6.0e8`.
fn isqrt_rounded(value: u32) -> Result<u32, TwinError> {
    if value > i32::MAX as u32 {
        return Err("square root out of domain");
    }
    let mut remainder = u64::from(value);
    let mut root = 0_u64;
    let mut bit = 1_u64 << 30;
    while bit != 0 {
        let trial = root + bit;
        if remainder >= trial {
            remainder -= trial;
            root = (root >> 1) | bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    // `root` is `floor(sqrt(value))` and `remainder` is `value - root^2`, so
    // rounding up is exact iff `remainder > root + 0.5`, i.e. `remainder > root`.
    if remainder > root {
        u32::try_from(root + 1).map_err(|_| "square root out of domain")
    } else {
        u32::try_from(root).map_err(|_| "square root out of domain")
    }
}

/// Rounds `num / den` to the nearest integer, half away from zero.
fn div_round(num: i64, den: u64) -> Result<i64, TwinError> {
    if den == 0 {
        return Err("division by zero");
    }
    let magnitude = num
        .unsigned_abs()
        .checked_add(den / 2)
        .ok_or("division overflow")?;
    let quotient = i64::try_from(magnitude / den).map_err(|_| "division overflow")?;
    Ok(if num < 0 { -quotient } else { quotient })
}

/// One Q16.16 component of `component / sqrt(squares)`.
fn component_q16(component: i64, root: u64, scale_q15: u64, limit: i64) -> Result<i32, TwinError> {
    let magnitude = component.unsigned_abs();
    let shifted = magnitude.checked_mul(1 << 16).ok_or("component overflow")?;
    let quotient = div_round(
        i64::try_from(shifted).map_err(|_| "component overflow")?,
        root,
    )?;
    let quotient = u64::try_from(quotient).map_err(|_| "component overflow")?;
    let scaled = quotient
        .checked_mul(scale_q15)
        .ok_or("component overflow")?
        >> 15;
    let stored = i32::try_from(scaled.min(limit as u64)).map_err(|_| "component overflow")?;
    Ok(if component < 0 { -stored } else { stored })
}

/// Smallest squared length the twin normalises at; see the host normaliser.
const PRESCALE_SQUARED: u64 = 1_024;

/// Normalises a lattice normal in millimetres to Q16.16.
///
/// Mirrors the host's `normalise_direction` step for step: pre-scale to
/// `S >= 1024`, restoring root, `u/2` in Q16.16, `1 - u/2 + 3u^2/8`, then the
/// truncating Q1.15 scale.
fn unit_normal_q16(normal: [i64; 3]) -> Result<[i32; 3], TwinError> {
    if normal == [0, 0, 0] {
        return Err("zero normal");
    }
    let mut lattice = normal;
    let mut squares = 0_u64;
    for component in lattice {
        let magnitude = component.unsigned_abs();
        squares += magnitude.checked_mul(magnitude).ok_or("normal overflow")?;
    }
    if squares > i32::MAX as u64 {
        return Err("normal out of domain");
    }
    while squares < PRESCALE_SQUARED {
        let mut scaled = 0_u64;
        for component in &mut lattice {
            *component = component.checked_mul(2).ok_or("normal overflow")?;
            let magnitude = component.unsigned_abs();
            scaled += magnitude.checked_mul(magnitude).ok_or("normal overflow")?;
        }
        squares = scaled;
    }
    let squared = u32::try_from(squares).map_err(|_| "normal out of domain")?;
    let root_u32 = isqrt_rounded(squared)?;
    let root = u64::from(root_u32);
    let anchored = root.checked_mul(root).ok_or("root overflow")?;
    let residual = i64::try_from(squares).map_err(|_| "normal out of domain")?
        - i64::try_from(anchored).map_err(|_| "root overflow")?;
    let plain = div_round(
        residual.checked_mul(32768).ok_or("epsilon overflow")?,
        anchored,
    )?;
    let squared_plain = plain.checked_mul(plain).ok_or("epsilon overflow")?;
    let correction = (3 * squared_plain) >> 17;
    let scale_q16 = i64::from(Q16_ONE) - plain + correction;
    let scale_q15 = u64::try_from(scale_q16 >> 1).map_err(|_| "scale out of domain")?;
    Ok([
        component_q16(lattice[0], root, scale_q15, i64::from(Q16_ONE))?,
        component_q16(lattice[1], root, scale_q15, i64::from(Q16_ONE))?,
        component_q16(lattice[2], root, scale_q15, i64::from(Q16_ONE))?,
    ])
}

/// Cosine between a Q16.16 normal and a Q1.15 view direction, in Q16.16.
fn cos_theta_q16(normal: [i32; 3], view: [i32; 3]) -> Result<i32, TwinError> {
    let mut cosine = 0_i64;
    for index in 0..3 {
        let product = i64::from(normal[index])
            .checked_mul(i64::from(view[index]))
            .ok_or("cosine overflow")?;
        cosine += product >> 15;
    }
    Ok(cosine.clamp(-i64::from(Q16_ONE), i64::from(Q16_ONE)) as i32)
}

/// Schlick reflectance in Q16.16.
fn schlick_fresnel_q16(cosine: i32, f0_q16: u32) -> u32 {
    let one = Q16_ONE as u32;
    let base = f0_q16.min(one);
    let clamped = u32::try_from(cosine.clamp(0, Q16_ONE)).unwrap_or(0);
    let grazing = one - clamped;
    let half = grazing >> 1;
    let squared = (half * half) >> 15;
    let cubed = (squared * half) >> 15;
    let fifth = (cubed * squared) >> 15;
    base + (((one - base) * fifth) >> 15)
}

/// Clamps a gradient to the kernel's defended range.
fn clamp_gradient(gradient: i64) -> i64 {
    gradient.clamp(-MAX_GRADIENT, MAX_GRADIENT)
}

/// Derives one shading record's words from one cell record's words.
///
/// `levels` is `[centre, x_minus, x_plus, z_minus, z_plus]` in millimetres.
pub fn record_words(
    cell: [u32; CELL_WORDS],
    cell_mm: i32,
    view: [i32; 3],
    f0_q16: u32,
) -> Result<[u32; RECORD_WORDS], TwinError> {
    if cell[WORD_ABI] != ABI {
        return Err("cell ABI mismatch");
    }
    if cell[WORD_RESERVED] != 0 {
        return Err("cell reserved word not zero");
    }
    if !(MIN_CELL_MM..=MAX_CELL_MM).contains(&cell_mm) || cell_mm % 2 != 0 {
        return Err("cell edge out of domain");
    }
    if view == [0, 0, 0] {
        return Err("zero view direction");
    }
    for component in view {
        if i64::from(component).abs() > MAX_VIEW {
            return Err("view direction out of domain");
        }
    }
    if f0_q16 > Q16_ONE as u32 {
        return Err("f0 out of domain");
    }
    let presence = cell[WORD_PRESENCE];
    if presence & !0xF != 0 {
        return Err("presence mask out of range");
    }
    for index in [WORD_X, WORD_Z] {
        let value = cell[index] as i32;
        if value.unsigned_abs() > MAX_ABS_COORD.unsigned_abs() {
            return Err("coordinate out of domain");
        }
    }
    let levels = [
        cell[WORD_CENTRE_MM] as i32,
        cell[WORD_X_MINUS_MM] as i32,
        cell[WORD_X_PLUS_MM] as i32,
        cell[WORD_Z_MINUS_MM] as i32,
        cell[WORD_Z_PLUS_MM] as i32,
    ];
    for side in 0..4 {
        let present = presence & (1 << side) != 0;
        if !present && levels[side + 1] != 0 {
            return Err("absent neighbour level not zero");
        }
        if present {
            let delta = i64::from(levels[side + 1]) - i64::from(levels[0]);
            if delta.abs() > MAX_DELTA {
                return Err("neighbour delta out of domain");
            }
        }
    }
    let centre = i64::from(levels[0]);
    let has = |side: usize| presence & (1 << side) != 0;
    let gradient_x = if has(0) && has(1) {
        i64::from(levels[2]) - i64::from(levels[1])
    } else if has(1) {
        2 * (i64::from(levels[2]) - centre)
    } else if has(0) {
        2 * (centre - i64::from(levels[1]))
    } else {
        0
    };
    let gradient_z = if has(2) && has(3) {
        i64::from(levels[4]) - i64::from(levels[3])
    } else if has(3) {
        2 * (i64::from(levels[4]) - centre)
    } else if has(2) {
        2 * (centre - i64::from(levels[3]))
    } else {
        0
    };
    let normal = unit_normal_q16([
        -clamp_gradient(gradient_x),
        i64::from(cell_mm) * 2,
        -clamp_gradient(gradient_z),
    ])?;
    let cosine = cos_theta_q16(normal, view)?;
    Ok([
        normal[0] as u32,
        normal[1] as u32,
        normal[2] as u32,
        cosine as u32,
        schlick_fresnel_q16(cosine, f0_q16),
        (!presence) & 0xF,
        0,
        ABI,
    ])
}

/// Derives the shading-record words of `count` cell records.
///
/// `cells` holds the wire form of `count` 40-byte cell records.
pub fn words(
    cells: &[u8],
    count: usize,
    cell_mm: i32,
    view: [i32; 3],
    f0_q16: u32,
) -> Result<Vec<[u32; RECORD_WORDS]>, TwinError> {
    let required = count.checked_mul(CELL_BYTES).ok_or("cell count overflow")?;
    if cells.len() < required {
        return Err("short slice");
    }
    let mut out = Vec::with_capacity(count);
    for index in 0..count {
        let start = index * CELL_BYTES;
        let end = start + CELL_BYTES;
        let slice = cells.get(start..end).ok_or("short slice")?;
        let mut cell = [0_u32; CELL_WORDS];
        for (word_index, slot) in cell.iter_mut().enumerate() {
            *slot = word(slice, word_index)?;
        }
        out.push(record_words(cell, cell_mm, view, f0_q16)?);
    }
    Ok(out)
}

/// Derives the shading-record bytes of `count` cell records.
pub fn bytes(
    cells: &[u8],
    count: usize,
    cell_mm: i32,
    view: [i32; 3],
    f0_q16: u32,
) -> Result<Vec<u8>, TwinError> {
    let records = words(cells, count, cell_mm, view, f0_q16)?;
    let mut out = Vec::with_capacity(records.len() * RECORD_BYTES);
    for record in records {
        for word_value in record {
            out.extend_from_slice(&word_value.to_le_bytes());
        }
    }
    Ok(out)
}
