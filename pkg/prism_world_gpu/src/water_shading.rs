//! Water-surface shading attributes: an integer normal, the view and Fresnel
//! terms derived from it, and the per-cell ABI that carries them to a device.
//!
//! [`WaterSurfaceMesh`] carries geometry only — a welded vertex buffer, an index
//! buffer and the 64-byte per-cell records. A renderer that wants more than one
//! flat colour needs three further quantities per cell, and all three are
//! derivable from the integer hydrology state this crate already owns:
//!
//! * the **surface normal**, from the level difference between the axial
//!   neighbours of a cell and the lattice spacing;
//! * the **cosine** between that normal and the view direction;
//! * the **Schlick Fresnel** reflectance at that cosine.
//!
//! ```text
//! mesh.records()                  level_mm per covered cell
//!   -> WaterShadingCellRecord     centre + 4 neighbour levels + presence mask
//!   -> WaterShadingAttributes     normal / cos / fresnel (integer only)
//!   -> WaterShadingRecord         the 32-byte device record
//! ```
//!
//! ## Fixed-point contract
//!
//! Every quantity is an integer and every scale is declared here rather than
//! negotiated at a call site:
//!
//! | quantity | type | scale | admitted domain |
//! | --- | --- | --- | --- |
//! | water level, position | `i32` | 1 mm | ±[`WATER_SHADING_MAX_ABS_COORD`] lattice |
//! | normal component | `i32` | Q16.16 | `[-65536, 65536]` |
//! | view direction component | `i32` | Q1.15 | `[-32767, 32767]` |
//! | `cos_theta_q16` | `i32` | Q16.16 | `[-65536, 65536]` |
//! | `fresnel_q16` | `u32` | Q16.16 | `[f0_q16, 65536]` |
//! | neighbour level delta | `i32` | 1 mm | ±[`WATER_SHADING_MAX_NEIGHBOUR_DELTA_MM`] |
//!
//! The normal is Q16.16 rather than Q1.15 because a flat water surface is exactly
//! `(0, 1, 0)` and `1.0` is not representable in Q1.15: the largest i16 is
//! `32767/32768`, so a Q1.15 normal could not be *exactly* vertical, and
//! `text/unit/water_shading.rs` asserts that a flat field is bit-identically
//! vertical. Q16.16 costs 12 bytes instead of 6 and keeps that property.
//!
//! The view direction is Q1.15 because the cosine is accumulated as
//! `(normal_q16 * view_q15) >> 15` per axis: the product of a Q16.16 component
//! (≤ 65536) and a Q1.15 component (≤ 32767) is at most `2147418112`, which fits
//! `i32` with no 64-bit intermediate, and WGSL has no 64-bit integers.
//!
//! ## Integer normalisation
//!
//! For the unnormalised lattice normal `n = (n_x, n_y, n_z)` in millimetres
//! (`|n_i| ≤ 16384`, so `S = n·n ≤ 6.05e8` stays inside `i32`) the unit normal is
//! `n_i / sqrt(S)` in Q16.16. The kernel cannot afford a division by an irrational,
//! and `sqrt` in `f32` is forbidden (zero-float kernel), so the reciprocal square
//! root is evaluated with integer operations only:
//!
//! 1. pre-scale `n` by powers of two until `S ≥ 1024`; the scaled vector has the
//!    *same* unit vector (the scale cancels between numerator and `sqrt(S)`), so
//!    this is exact, and it lifts `d` to at least 32;
//! 2. `d = isqrt(S)` rounded to nearest, `r = S - d²` (`|r| ≤ d + 1/4`), so
//!    `S = d²(1 + u)` with `u = r/d²` and `|u| ≤ 1/32` after step 1;
//! 3. `p = r·2¹⁵/d²` is `u/2` in Q16.16, and
//!    `1/sqrt(1+u) = 1 - u/2 + 3u²/8 - …`, so
//!    `scale_q16 = 65536 - p + (3p² >> 17)`; the first neglected term is
//!    `5u³/16 ≤ 1e-5`, i.e. below one ulp;
//! 4. `n_i = round(|n_i| · 65536 / d) · (scale_q16 >> 1) >> 15`, sign restored.
//!
//! Step 1 is what makes step 3 safe: without it a short lattice normal (`S < 1024`,
//! e.g. the Q1.15 view `(1, 1, 0)` with `S = 2`) would have `|u| = O(1)` and the
//! truncated series would be off by percent, not by ulps. Step 4 is exact integer
//! division of an integer product, so the only losses are one rounding per division
//! and one truncation per shift; the derivation of the resulting bounds is in
//! `docs/water_shading_zh.md` §5.3 and summarised by
//! [`WATER_SHADING_NORMAL_COMPONENT_ERROR_Q16`] and
//! [`WATER_SHADING_NORMAL_LENGTH_ERROR_Q16`].
//!
//! ## Edges and absent neighbours
//!
//! A cell on the rim of the covered region has fewer than four wet axial
//! neighbours. "Absent" is never a zero-height neighbour: every side carries an
//! explicit presence bit, the gradient of a side with one present neighbour is the
//! one-sided difference `2·(present - centre)` (the same `2·cell` denominator as
//! the central difference, so one `2·cell_mm` y component serves both), and a side
//! with none keeps `0` **and** is reported in the record's edge mask. Absent
//! neighbour levels are canonically `0`, and [`WaterShadingCellRecord::validate`]
//! rejects a record whose absent side carries a non-zero level, so a stale height
//! cannot be read by accident.
//!
//! The neighbour lookup is a `BTreeMap` lookup by lattice coordinate, so an
//! out-of-domain neighbour is a miss, never an out-of-bounds read.
//!
//! The design record — ABI tables, the error derivation, the measured worst case
//! and the open boundaries — is `docs/water_shading_zh.md`; the device stage is
//! [`crate::GpuWaterShading`].
//!
//! [`WaterSurfaceMesh`]: crate::water_surface::WaterSurfaceMesh

use std::collections::BTreeMap;
use std::fmt;

use crate::water_surface::{WaterCellCoord, WaterSurfaceMesh, WATER_SURFACE_MAX_ABS_COORD};

/// Version of the water-shading record ABI.
///
/// Bumped whenever a word of [`WaterShadingCellRecord`] or
/// [`WaterShadingRecord`] changes meaning, in either direction. The device kernel
/// writes this word into every output record so a caller can reject a buffer
/// produced by an older build.
pub const WATER_SHADING_ABI_VERSION: u32 = 1;

/// Compute entry point of the water-shading kernel.
pub const WATER_SHADING_ENTRY: &str = "water_shading_main";

/// Invocations per workgroup of the water-shading kernel.
pub const WATER_SHADING_WORKGROUP: u32 = 64;

/// Lattice coordinates are admitted on this magnitude, in cells.
///
/// The same domain as [`crate::water_surface::WATER_SURFACE_MAX_ABS_COORD`]; a
/// neighbour one step outside it is a map miss, which is exactly the "absent"
/// case the ABI encodes.
pub const WATER_SHADING_MAX_ABS_COORD: i32 = WATER_SURFACE_MAX_ABS_COORD;

/// Largest admitted difference between a cell's level and a neighbour's, in mm.
///
/// 8192 mm across one cell. The bound exists for arithmetic, not for looks: the
/// central difference is at most `2·8192` and the one-sided difference at most
/// `2·8192`, so every gradient component stays within
/// [`WATER_SHADING_MAX_GRADIENT_MM`] and `S = n·n` stays inside `i32`. A steeper
/// step is refused ([`WaterShadingError::NeighbourDeltaOutOfDomain`]) rather than
/// clamped, because clamping would silently flatten a water wall.
pub const WATER_SHADING_MAX_NEIGHBOUR_DELTA_MM: i32 = 8192;

/// Largest admitted magnitude of a normal or view component, in mm.
///
/// `2·cell_mm ≤ 8192` for the vertical component and `|gradient| ≤ 16384` for the
/// horizontal ones, so one bound covers both vectors and one normalisation
/// routine serves both.
pub const WATER_SHADING_MAX_DIRECTION_MM: i32 = 16384;

/// `1.0` in Q16.16: the scale of every normal, cosine and Fresnel word.
pub const WATER_SHADING_Q16_ONE: i32 = 1 << 16;

/// `1.0` in Q1.15 as stored: the largest representable Q1.15 component.
pub const WATER_SHADING_Q15_ONE: i32 = (1 << 15) - 1;

/// Declared upper bound of one normal component's error, in Q16.16 units.
///
/// Derived in `docs/water_shading_zh.md` §5.3 as the sum of the division rounding
/// (0.5 ulp), the residual-correction truncations (≤ 3 ulp) and the final
/// `>> 15` (1 ulp); the measured worst case over the admitted domain is printed by
/// `text/unit/water_shading.rs` and is smaller.
pub const WATER_SHADING_NORMAL_COMPONENT_ERROR_Q16: i32 = 6;

/// Declared upper bound of `| |n| - 1 |` for a stored normal, in Q16.16 units.
///
/// `sqrt(3)` times the per-component bound, rounded up.
pub const WATER_SHADING_NORMAL_LENGTH_ERROR_Q16: i32 = 12;

/// Declared upper bound of `cos_theta_q16`'s error, in Q16.16 units.
///
/// Three component errors contribute at most one ulp each through the Q1.15
/// view component, plus one truncation per `>> 15`.
pub const WATER_SHADING_COS_ERROR_Q16: i32 = 24;

/// Declared upper bound of `fresnel_q16`'s error against exact Schlick, in Q16.16.
///
/// Five multiply-truncate steps in Q1.15 plus the final shift.
pub const WATER_SHADING_FRESNEL_ERROR_Q16: u32 = 16;

/// Schlick base reflectance of water in Q16.16 (`0.02`).
pub const WATER_SHADING_DEFAULT_F0_Q16: u32 = 1311;

/// Bytes of one [`WaterShadingCellRecord`] on the wire.
pub const WATER_SHADING_CELL_RECORD_BYTES: usize = 40;

/// Words of one [`WaterShadingCellRecord`], ABI word included.
pub const WATER_SHADING_CELL_WORDS: usize = 10;

/// Bytes of one [`WaterShadingRecord`] on the wire.
pub const WATER_SHADING_RECORD_BYTES: usize = 32;

/// Words of one [`WaterShadingRecord`], ABI word included.
pub const WATER_SHADING_RECORD_WORDS: usize = 8;

/// Bytes of the dispatch uniform: three view components plus five words.
pub const WATER_SHADING_UNIFORM_BYTES: u64 = 32;

/// Quad corners one cell's attributes are consumed by.
///
/// The shading record is per cell, but a consumer binds it per corner of the cell
/// quad, so the budget charges the corner count exactly as
/// [`crate::water_surface::WaterSurfaceBudget`] charges `4 · cells` vertices.
pub const WATER_SHADING_VERTICES_PER_CELL: u64 = 4;

/// Lattice levels one cell's gradient reads: the centre plus four neighbours.
pub const WATER_SHADING_LEVELS_PER_CELL: u64 = 5;

/// Iterations of the restoring integer square root.
pub const WATER_SHADING_SQRT_STEPS: u64 = 16;

/// Work one cell costs, in the unit [`WaterShadingBudget::max_work`] prices.
///
/// `5` level reads + `16` square-root steps + `3` axis quotients + `3` cosine
/// terms + `5` Fresnel multiply-truncates + `1` record write. The model follows
/// the kernel's per-invocation work rather than an abstract cell count, so a
/// caller can compare it against `water_surface`'s model on the same mesh.
pub const WATER_SHADING_WORK_PER_CELL: u64 =
    WATER_SHADING_LEVELS_PER_CELL + WATER_SHADING_SQRT_STEPS + 3 + 3 + 5 + 1;

/// Presence bit and edge flag of the `x-1` side.
pub const WATER_SHADING_SIDE_X_MINUS: u32 = 1 << 0;

/// Presence bit and edge flag of the `x+1` side.
pub const WATER_SHADING_SIDE_X_PLUS: u32 = 1 << 1;

/// Presence bit and edge flag of the `z-1` side.
pub const WATER_SHADING_SIDE_Z_MINUS: u32 = 1 << 2;

/// Presence bit and edge flag of the `z+1` side.
pub const WATER_SHADING_SIDE_Z_PLUS: u32 = 1 << 3;

/// Every side bit this ABI defines.
pub const WATER_SHADING_SIDES: u32 = WATER_SHADING_SIDE_X_MINUS
    | WATER_SHADING_SIDE_X_PLUS
    | WATER_SHADING_SIDE_Z_MINUS
    | WATER_SHADING_SIDE_Z_PLUS;

/// Number of axial sides of a cell.
pub const WATER_SHADING_SIDE_COUNT: usize = 4;

/// Lattice step of each side, indexed like the side bits.
pub const WATER_SHADING_SIDE_STEPS: [[i32; 2]; WATER_SHADING_SIDE_COUNT] =
    [[-1, 0], [1, 0], [0, -1], [0, 1]];

/// Bits [`WaterShadingRecord::flags`] may carry: the missing sides.
pub const WATER_SHADING_RECORD_FLAGS: u32 = WATER_SHADING_SIDES;

/// Everything that can make a water-shading build or dispatch fail closed.
///
/// One enum rather than a per-stage error so a caller can match on a single type;
/// the record, budget and device variants keep the same names they have in
/// [`crate::water_surface::WaterSurfaceError`] where the meaning is the same.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WaterShadingError {
    /// A record carried an ABI word this build does not speak.
    AbiMismatch {
        /// ABI version of this build.
        expected: u32,
        /// ABI word found in the bytes.
        found: u32,
    },
    /// A byte slice was shorter than one record.
    ShortSlice {
        /// Bytes the record needs.
        required: usize,
        /// Bytes the slice holds.
        available: usize,
    },
    /// A reserved word was not zero.
    ReservedWordNotZero {
        /// The offending word.
        word: u32,
    },
    /// The lattice cell edge is outside `[16, 4096]` or odd.
    CellMmOutOfDomain {
        /// The refused edge.
        cell_mm: i32,
    },
    /// A lattice coordinate is outside [`WATER_SHADING_MAX_ABS_COORD`].
    CoordinateOutOfDomain {
        /// Lattice `x` of the refused cell.
        x: i32,
        /// Lattice `z` of the refused cell.
        z: i32,
    },
    /// The presence mask had a bit outside [`WATER_SHADING_SIDES`].
    SideMaskOutOfRange {
        /// The refused mask.
        mask: u32,
    },
    /// An absent side carried a non-zero level, so a stale height could be read.
    AbsentNeighbourLevelNotZero {
        /// The side bit.
        side: u32,
        /// The level word found there.
        level_mm: i32,
    },
    /// A neighbour level differs from the centre by more than the admitted bound.
    NeighbourDeltaOutOfDomain {
        /// The side bit.
        side: u32,
        /// The refused difference, in millimetres.
        delta_mm: i32,
    },
    /// A direction component is outside [`WATER_SHADING_MAX_DIRECTION_MM`].
    DirectionOutOfDomain {
        /// The refused component.
        component: i32,
    },
    /// The view direction is the zero vector.
    ///
    /// An explicit error rather than a division: a zero direction has no cosine
    /// with any normal, and normalising it would divide by zero.
    ZeroViewDirection,
    /// The normal is the zero vector.
    ZeroNormal,
    /// The squared length of a direction does not fit the integer normaliser.
    NormalOutOfDomain {
        /// The refused squared length.
        squares: u64,
    },
    /// The Schlick base reflectance is above `1.0`.
    F0OutOfDomain {
        /// The refused value in Q16.16.
        f0_q16: u32,
    },
    /// An integer operation overflowed its word.
    ArithmeticOverflow {
        /// Name of the operation.
        operation: &'static str,
    },
    /// A planning dimension exceeded its budget.
    BudgetExceeded {
        /// Dimension name.
        dimension: &'static str,
        /// Value the plan requires.
        required: u64,
        /// Value the budget allows.
        limit: u64,
    },
    /// A budget dimension was zero, which admits nothing.
    DegenerateBudget {
        /// Dimension name.
        dimension: &'static str,
    },
    /// The built record count differs from the admitted plan.
    PlanMismatch {
        /// Cells the plan admitted.
        planned: u64,
        /// Cells the build produced.
        built: u64,
    },
    /// An upload or dispatch exceeds the stage's fixed capacity.
    CapacityExceeded {
        /// Records the caller asked for.
        required: u32,
        /// Records the stage owns.
        capacity: u32,
    },
    /// The owned buffers would exceed the caller's byte ceiling.
    BufferBudgetExceeded {
        /// Bytes the stage would own.
        required: u64,
        /// Bytes the caller allows.
        limit: u64,
    },
    /// One storage buffer would exceed the adapter's binding limit.
    DeviceLimitExceeded {
        /// Which buffer.
        limit: &'static str,
        /// Bytes required.
        required: u64,
        /// Bytes the adapter allows.
        allowed: u64,
    },
    /// The readback destination is shorter than the copy.
    ReadbackTooShort {
        /// Bytes the copy needs.
        required: u64,
        /// Bytes the destination holds.
        available: u64,
    },
}

impl fmt::Display for WaterShadingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AbiMismatch { expected, found } => {
                write!(f, "water shading ABI {expected} expected, {found} found")
            }
            Self::ShortSlice {
                required,
                available,
            } => write!(
                f,
                "water shading record needs {required} bytes, {available} available"
            ),
            Self::ReservedWordNotZero { word } => {
                write!(f, "water shading reserved word {word} is not zero")
            }
            Self::CellMmOutOfDomain { cell_mm } => {
                write!(f, "water shading cell edge {cell_mm} mm is out of domain")
            }
            Self::CoordinateOutOfDomain { x, z } => {
                write!(f, "water shading cell ({x}, {z}) is out of domain")
            }
            Self::SideMaskOutOfRange { mask } => {
                write!(f, "water shading side mask {mask:#x} is out of range")
            }
            Self::AbsentNeighbourLevelNotZero { side, level_mm } => write!(
                f,
                "water shading side {side:#x} is absent but carries level {level_mm} mm"
            ),
            Self::NeighbourDeltaOutOfDomain { side, delta_mm } => write!(
                f,
                "water shading side {side:#x} differs by {delta_mm} mm, over the admitted bound"
            ),
            Self::DirectionOutOfDomain { component } => {
                write!(
                    f,
                    "water shading direction component {component} mm is out of domain"
                )
            }
            Self::ZeroViewDirection => write!(f, "water shading view direction is zero"),
            Self::ZeroNormal => write!(f, "water shading normal is zero"),
            Self::NormalOutOfDomain { squares } => {
                write!(f, "water shading squared length {squares} is out of domain")
            }
            Self::F0OutOfDomain { f0_q16 } => {
                write!(f, "water shading f0 {f0_q16} is above 1.0 in Q16.16")
            }
            Self::ArithmeticOverflow { operation } => {
                write!(f, "water shading arithmetic overflow in {operation}")
            }
            Self::BudgetExceeded {
                dimension,
                required,
                limit,
            } => write!(
                f,
                "water shading budget {dimension}: {required} required, {limit} allowed"
            ),
            Self::DegenerateBudget { dimension } => {
                write!(f, "water shading budget {dimension} is zero")
            }
            Self::PlanMismatch { planned, built } => {
                write!(
                    f,
                    "water shading plan admitted {planned} cells, built {built}"
                )
            }
            Self::CapacityExceeded { required, capacity } => write!(
                f,
                "water shading stage holds {capacity} records, {required} requested"
            ),
            Self::BufferBudgetExceeded { required, limit } => write!(
                f,
                "water shading stage needs {required} bytes, {limit} allowed"
            ),
            Self::DeviceLimitExceeded {
                limit,
                required,
                allowed,
            } => write!(
                f,
                "water shading {limit} needs {required} bytes, adapter allows {allowed}"
            ),
            Self::ReadbackTooShort {
                required,
                available,
            } => write!(
                f,
                "water shading readback needs {required} bytes, destination holds {available}"
            ),
        }
    }
}

impl std::error::Error for WaterShadingError {}

/// Maps an overflowing operation onto [`WaterShadingError::ArithmeticOverflow`].
const fn overflow(operation: &'static str) -> WaterShadingError {
    WaterShadingError::ArithmeticOverflow { operation }
}

/// Checks a lattice cell edge.
///
/// # Errors
///
/// [`WaterShadingError::CellMmOutOfDomain`] outside `[16, 4096]` or for an odd
/// edge; odd edges would make the half-cell used by the centred difference
/// non-integral.
pub fn validate_cell_mm(cell_mm: i32) -> Result<(), WaterShadingError> {
    if !(crate::water_surface::WATER_SURFACE_MIN_CELL_MM
        ..=crate::water_surface::WATER_SURFACE_MAX_CELL_MM)
        .contains(&cell_mm)
        || cell_mm % 2 != 0
    {
        return Err(WaterShadingError::CellMmOutOfDomain { cell_mm });
    }
    Ok(())
}

/// Checks a Schlick base reflectance.
///
/// # Errors
///
/// [`WaterShadingError::F0OutOfDomain`] above `1.0`.
pub fn validate_f0_q16(f0_q16: u32) -> Result<(), WaterShadingError> {
    if f0_q16 > u32::try_from(WATER_SHADING_Q16_ONE).unwrap_or(0) {
        return Err(WaterShadingError::F0OutOfDomain { f0_q16 });
    }
    Ok(())
}

/// Smallest squared length the normaliser works at.
///
/// Pre-scaling to `S >= 1024` means `sqrt(S) >= 32`, which bounds the residual
/// ratio `u = r / d^2` by `1/32` and keeps the truncated reciprocal-square-root
/// series below one ulp; `docs/water_shading_zh.md` §5.2 derives both.
const NORMAL_PRESCALE_SQUARED: u32 = 1_024;

/// Classical restoring square root: sixteen iterations on the even bit
/// positions from `2^30` down, each restoring one root bit. `value` must be below
/// `2^32`, which for the admitted normal domain is guaranteed by
/// `S = n·n ≤ 2·2^28 + 2^26 = 6.05e8`.
fn isqrt_round(value: u32) -> u32 {
    let mut remainder = value;
    let mut root = 0_u32;
    let mut bit = 1_u32 << 30;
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
    // `root` is `floor(sqrt(value))` and `remainder` is `value - root^2`; rounding
    // up is exact iff `remainder > root + 0.5`, which for integers is
    // `remainder > root`.
    if remainder > root {
        root + 1
    } else {
        root
    }
}

/// Rounds `num / den` to the nearest integer, half away from zero.
///
/// `num.abs() + den/2` stays below `2^31` for every caller in this module, and the
/// kernel performs the identical operation, so both agree bit for bit.
fn div_round(num: i32, den: u32) -> Result<i32, WaterShadingError> {
    let magnitude = num
        .unsigned_abs()
        .checked_add(den / 2)
        .ok_or_else(|| overflow("shading.div_round"))?;
    let quotient = i32::try_from(magnitude / den).map_err(|_| overflow("shading.quotient"))?;
    Ok(if num < 0 { -quotient } else { quotient })
}

/// Normalises an integer direction to a fixed-point unit vector.
///
/// `scale` is `1.0` in the target representation (`65536` for Q16.16, `32768` for
/// Q1.15) and `limit` is the largest component the representation can store
/// (`65536` for Q16.16, `32767` for Q1.15, where `1.0` is not representable and
/// saturates one ulp short).
///
/// # Errors
///
/// [`WaterShadingError::ZeroNormal`] for the zero vector,
/// [`WaterShadingError::DirectionOutOfDomain`] for a component beyond
/// [`WATER_SHADING_MAX_DIRECTION_MM`], [`WaterShadingError::NormalOutOfDomain`]
/// when the squared length does not fit `i32`, and
/// [`WaterShadingError::ArithmeticOverflow`] for an intermediate that does not fit.
fn normalise_direction(
    direction: [i32; 3],
    scale: u32,
    limit: u32,
) -> Result<[i32; 3], WaterShadingError> {
    if direction == [0, 0, 0] {
        return Err(WaterShadingError::ZeroNormal);
    }
    let mut squares = 0_u64;
    for component in direction {
        if component.unsigned_abs() > WATER_SHADING_MAX_DIRECTION_MM.unsigned_abs() {
            return Err(WaterShadingError::DirectionOutOfDomain { component });
        }
        let magnitude = u64::from(component.unsigned_abs());
        squares += magnitude * magnitude;
    }
    if squares > u64::from(i32::MAX.cast_unsigned()) {
        return Err(WaterShadingError::NormalOutOfDomain { squares });
    }
    let mut lattice = direction;
    let mut squared = u32::try_from(squares).map_err(|_| overflow("shading.squared_length"))?;
    // Exact pre-scale: `2n` and `n` have the same unit vector, and reaching
    // `S >= 1024` guarantees `d >= 32`, which is what bounds `|u| = |r|/d^2` by
    // `1/32` and keeps the step-3 truncation under one ulp. While `S < 1024` every
    // component is below 32 in magnitude, so one doubling cannot overflow.
    while squared < NORMAL_PRESCALE_SQUARED {
        let mut scaled_squares = 0_u64;
        for component in &mut lattice {
            *component = component
                .checked_mul(2)
                .ok_or_else(|| overflow("shading.prescale"))?;
            let magnitude = u64::from(component.unsigned_abs());
            scaled_squares += magnitude * magnitude;
        }
        squared = u32::try_from(scaled_squares).map_err(|_| overflow("shading.prescale"))?;
    }
    let root = isqrt_round(squared);
    let anchored = root
        .checked_mul(root)
        .ok_or_else(|| overflow("shading.root"))?;
    // `residual = S - d^2` is the part the integer root dropped; it is at most
    // `d + 1/4`, so `u = residual / d^2` is at most `1/32` after the pre-scale.
    let residual = i32::try_from(squared).map_err(|_| overflow("shading.residual"))?
        - i32::try_from(anchored).map_err(|_| overflow("shading.residual"))?;
    // `plain = u / 2` in Q16.16: `residual / (2 d^2)` scaled by 65536.
    let numerator = residual
        .checked_mul(32768)
        .ok_or_else(|| overflow("shading.epsilon"))?;
    let plain = div_round(numerator, anchored)?;
    // `1 / sqrt(1 + u) = 1 - u/2 + 3u^2/8 - 5u^3/16 + ...`; `3 * plain^2 / 2` in
    // Q16.16 is `(3 plain^2) >> 17`, and the first neglected term is below one ulp.
    let squared_plain = plain
        .checked_mul(plain)
        .ok_or_else(|| overflow("shading.epsilon"))?;
    let correction = (3 * squared_plain) >> 17;
    let scale_q16 = WATER_SHADING_Q16_ONE - plain + correction;
    let scale_q15 = u32::try_from(scale_q16 >> 1).map_err(|_| overflow("shading.scale"))?;

    let mut unit = [0_i32; 3];
    for (slot, component) in unit.iter_mut().zip(lattice) {
        let magnitude = component.unsigned_abs();
        let shifted = magnitude
            .checked_mul(scale)
            .ok_or_else(|| overflow("shading.component"))?;
        let quotient = div_round(
            i32::try_from(shifted).map_err(|_| overflow("shading.component"))?,
            root,
        )?;
        let quotient = u32::try_from(quotient).map_err(|_| overflow("shading.component"))?;
        let scaled = quotient
            .checked_mul(scale_q15)
            .ok_or_else(|| overflow("shading.component"))?
            >> 15;
        let stored = i32::try_from(scaled.min(limit)).map_err(|_| overflow("shading.component"))?;
        *slot = if component < 0 { -stored } else { stored };
    }
    Ok(unit)
}

/// Normalises a lattice normal in millimetres to a Q16.16 unit vector.
///
/// The input is the unnormalised lattice normal `n = (n_x, n_y, n_z)` — for water,
/// `(-gradient_x, 2·cell_mm, -gradient_z)`. The output is within
/// [`WATER_SHADING_NORMAL_COMPONENT_ERROR_Q16`] of the exact unit vector per
/// component and within [`WATER_SHADING_NORMAL_LENGTH_ERROR_Q16`] of unit length,
/// and a vertical input is reproduced bit-exactly as `(0, 65536, 0)`.
///
/// # Errors
///
/// [`WaterShadingError::ZeroNormal`] for the zero vector,
/// [`WaterShadingError::DirectionOutOfDomain`] beyond
/// [`WATER_SHADING_MAX_DIRECTION_MM`], and the normaliser's overflow errors.
pub fn unit_normal_q16(normal_mm: [i32; 3]) -> Result<[i32; 3], WaterShadingError> {
    normalise_direction(
        normal_mm,
        u32::try_from(WATER_SHADING_Q16_ONE).unwrap_or(0),
        u32::try_from(WATER_SHADING_Q16_ONE).unwrap_or(0),
    )
}

/// A normalised view direction in Q1.15 per component.
///
/// Zero is representable but never valid: a view direction without length has no
/// cosine with any normal, so every consumer of this type returns
/// [`WaterShadingError::ZeroViewDirection`] instead of dividing.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WaterShadingView {
    /// `x` component in Q1.15.
    pub x: i32,
    /// `y` component in Q1.15.
    pub y: i32,
    /// `z` component in Q1.15.
    pub z: i32,
}

impl WaterShadingView {
    /// The zero direction, which no consumer accepts.
    pub const ZERO: Self = Self::new(0, 0, 0);

    /// Straight up: the canonical "camera above the water" view.
    ///
    /// The cosine is the plain dot product of the normal with this vector, so this
    /// is the unit vector **from the surface towards the eye**, not the ray the eye
    /// casts. A camera above a flat pond therefore uses `UP` and gets `cos = 1`
    /// (`fresnel = f0`); a camera *below* the surface would use `-UP` and get
    /// `cos < 0`, which Schlick saturates to `fresnel = 1`.
    pub const UP: Self = Self::new(0, WATER_SHADING_Q15_ONE, 0);

    /// Creates a view direction from its three Q1.15 components.
    #[must_use]
    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        Self { x, y, z }
    }

    /// The three components in axis order.
    #[must_use]
    pub const fn components(self) -> [i32; 3] {
        [self.x, self.y, self.z]
    }

    /// Whether this is the zero direction.
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.x == 0 && self.y == 0 && self.z == 0
    }

    /// Normalises a direction given in millimetres to Q1.15.
    ///
    /// The 1.0 component saturates at [`WATER_SHADING_Q15_ONE`]; the missing
    /// half-ulp is inside [`WATER_SHADING_COS_ERROR_Q16`].
    ///
    /// # Errors
    ///
    /// [`WaterShadingError::ZeroViewDirection`] for the zero vector and the
    /// normaliser's domain and overflow errors.
    pub fn from_mm(direction: [i32; 3]) -> Result<Self, WaterShadingError> {
        if direction == [0, 0, 0] {
            return Err(WaterShadingError::ZeroViewDirection);
        }
        let unit = normalise_direction(
            direction,
            1 << 15,
            u32::try_from(WATER_SHADING_Q15_ONE).unwrap_or(0),
        )?;
        Ok(Self::new(unit[0], unit[1], unit[2]))
    }

    /// Checks that this direction can be used as a view direction.
    ///
    /// # Errors
    ///
    /// [`WaterShadingError::ZeroViewDirection`] for the zero vector and
    /// [`WaterShadingError::DirectionOutOfDomain`] for a component outside the
    /// Q1.15 range.
    pub fn validate(self) -> Result<Self, WaterShadingError> {
        if self.is_zero() {
            return Err(WaterShadingError::ZeroViewDirection);
        }
        for component in self.components() {
            if component.unsigned_abs() > WATER_SHADING_Q15_ONE.unsigned_abs() {
                return Err(WaterShadingError::DirectionOutOfDomain { component });
            }
        }
        Ok(self)
    }
}

/// Cosine between a Q16.16 unit normal and a Q1.15 view direction, in Q16.16.
///
/// Each axis contributes `(n_i · v_i) >> 15`: the product of a Q16.16 and a Q1.15
/// component is already Q31.31, so one arithmetic shift lands in Q16.16, and its
/// magnitude stays below `2147418112`, inside `i32`.
///
/// # Errors
///
/// [`WaterShadingError::ZeroNormal`] and
/// [`WaterShadingError::ZeroViewDirection`] for the two degenerate inputs — a
/// cosine is then undefined and refuses to divide — plus the domain errors of
/// [`WaterShadingView::validate`] and any intermediate that overflows.
pub fn cos_theta_q16(
    normal_q16: [i32; 3],
    view: WaterShadingView,
) -> Result<i32, WaterShadingError> {
    if normal_q16 == [0, 0, 0] {
        return Err(WaterShadingError::ZeroNormal);
    }
    let view = view.validate()?;
    let mut cosine = 0_i32;
    for (normal, direction) in normal_q16.iter().zip(view.components()) {
        let product = normal
            .checked_mul(direction)
            .ok_or_else(|| overflow("shading.cos"))?;
        cosine = cosine
            .checked_add(product >> 15)
            .ok_or_else(|| overflow("shading.cos"))?;
    }
    Ok(cosine.clamp(-WATER_SHADING_Q16_ONE, WATER_SHADING_Q16_ONE))
}

/// Schlick reflectance at `cos_theta_q16` with base reflectance `f0_q16`.
///
/// `F = f0 + (1 - f0)(1 - cos)^5`, evaluated as five multiply-truncate steps in
/// Q1.15 so every intermediate stays inside `u32`: the largest product is
/// `65536 · 32768 = 2^31`. A cosine at or below zero is the grazing limit and
/// returns `1.0` — the view direction points below the water plane there, and
/// clamping up to the grazing value is never smaller than the true reflectance on
/// the visible side.
///
/// The result is within [`WATER_SHADING_FRESNEL_ERROR_Q16`] of exact Schlick at the
/// same cosine.
#[must_use]
pub fn schlick_fresnel_q16(cos_theta_q16: i32, f0_q16: u32) -> u32 {
    let one = u32::try_from(WATER_SHADING_Q16_ONE).unwrap_or(0);
    let base = f0_q16.min(one);
    let cosine = u32::try_from(cos_theta_q16.clamp(0, WATER_SHADING_Q16_ONE)).unwrap_or(0);
    let grazing = one - cosine;
    let half = grazing >> 1;
    let squared = (half * half) >> 15;
    let cubed = (squared * half) >> 15;
    let fifth = (cubed * squared) >> 15;
    base + (((one - base) * fifth) >> 15)
}

/// The shading attributes of one cell.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WaterShadingAttributes {
    /// Unit surface normal in Q16.16 per component.
    pub normal_q16: [i32; 3],
    /// Cosine between the normal and the view direction, in Q16.16.
    pub cos_theta_q16: i32,
    /// Schlick reflectance in Q16.16.
    pub fresnel_q16: u32,
    /// Sides without a present neighbour, mirroring
    /// [`WaterShadingCellRecord::presence`].
    pub edge_mask: u32,
}

impl WaterShadingAttributes {
    /// Derives the attributes of one cell record.
    ///
    /// This is the definition the kernel implements; the device path is
    /// [`crate::water_shading_gpu::GpuWaterShading`], and
    /// `text/reference/water_shading.rs` re-derives the same words from the record
    /// bytes as an independent twin.
    ///
    /// # Errors
    ///
    /// Any [`WaterShadingCellRecord::validate`] error, plus
    /// [`WaterShadingError::CellMmOutOfDomain`],
    /// [`WaterShadingError::ZeroViewDirection`] and
    /// [`WaterShadingError::F0OutOfDomain`].
    pub fn compute(
        cell: &WaterShadingCellRecord,
        cell_mm: i32,
        view: WaterShadingView,
        f0_q16: u32,
    ) -> Result<Self, WaterShadingError> {
        cell.validate()?;
        validate_cell_mm(cell_mm)?;
        view.validate()?;
        validate_f0_q16(f0_q16)?;
        let gradient_x = cell.gradient_x()?;
        let gradient_z = cell.gradient_z()?;
        let vertical = cell_mm
            .checked_mul(2)
            .ok_or_else(|| overflow("shading.vertical"))?;
        let normal_q16 = unit_normal_q16([-gradient_x, vertical, -gradient_z])?;
        let cos_theta_q16 = cos_theta_q16(normal_q16, view)?;
        Ok(Self {
            normal_q16,
            cos_theta_q16,
            fresnel_q16: schlick_fresnel_q16(cos_theta_q16, f0_q16),
            edge_mask: cell.edge_mask(),
        })
    }
}

/// One cell's shading input: the centre level and its four axial neighbours.
///
/// Wire layout, ten little-endian words, four-byte scalars, no padding:
///
/// | word | field | meaning |
/// | --- | --- | --- |
/// | 0 | `x` | lattice `x` |
/// | 1 | `z` | lattice `z` |
/// | 2 | `centre_mm` | this cell's surface level |
/// | 3 | `x_minus_mm` | level of `(x-1, z)`, `0` when absent |
/// | 4 | `x_plus_mm` | level of `(x+1, z)`, `0` when absent |
/// | 5 | `z_minus_mm` | level of `(x, z-1)`, `0` when absent |
/// | 6 | `z_plus_mm` | level of `(x, z+1)`, `0` when absent |
/// | 7 | `presence` | [`WATER_SHADING_SIDES`] bits, one per side |
/// | 8 | `reserved_1` | must be zero |
/// | 9 | ABI | [`WATER_SHADING_ABI_VERSION`] |
///
/// The record is `#[repr(C)]` over `i32`/`u32` only, so its size and field offsets
/// are the same on every target; [`Self::to_bytes`] writes the wire form
/// explicitly rather than reinterpreting the struct.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WaterShadingCellRecord {
    /// Lattice `x` of the cell.
    pub x: i32,
    /// Lattice `z` of the cell.
    pub z: i32,
    /// Surface level of the cell itself, in millimetres.
    pub centre_mm: i32,
    /// Surface level of `(x-1, z)`, zero when [`Self::presence`] clears that side.
    pub x_minus_mm: i32,
    /// Surface level of `(x+1, z)`, zero when absent.
    pub x_plus_mm: i32,
    /// Surface level of `(x, z-1)`, zero when absent.
    pub z_minus_mm: i32,
    /// Surface level of `(x, z+1)`, zero when absent.
    pub z_plus_mm: i32,
    /// One [`WATER_SHADING_SIDES`] bit per present neighbour.
    pub presence: u32,
    /// Reserved, must be zero.
    pub reserved_1: u32,
}

impl WaterShadingCellRecord {
    /// Builds a record from explicit neighbour levels.
    ///
    /// `neighbours` is indexed like [`WATER_SHADING_SIDE_STEPS`]
    /// (`x-1, x+1, z-1, z+1`); `None` means "no water here", which stores a zero
    /// level and clears the side's presence bit. The record is validated, so a
    /// neighbour further than [`WATER_SHADING_MAX_NEIGHBOUR_DELTA_MM`] from the
    /// centre is refused instead of clamped.
    ///
    /// # Errors
    ///
    /// [`WaterShadingCellRecord::validate`]'s errors.
    pub fn from_levels(
        x: i32,
        z: i32,
        centre_mm: i32,
        neighbours: [Option<i32>; WATER_SHADING_SIDE_COUNT],
    ) -> Result<Self, WaterShadingError> {
        let mut presence = 0_u32;
        let mut levels = [0_i32; WATER_SHADING_SIDE_COUNT];
        for (index, level) in neighbours.into_iter().enumerate() {
            if let Some(level) = level {
                presence |= 1 << index;
                levels[index] = level;
            }
        }
        let record = Self {
            x,
            z,
            centre_mm,
            x_minus_mm: levels[0],
            x_plus_mm: levels[1],
            z_minus_mm: levels[2],
            z_plus_mm: levels[3],
            presence,
            reserved_1: 0,
        };
        record.validate()?;
        Ok(record)
    }

    /// The neighbour levels in [`WATER_SHADING_SIDE_STEPS`] order.
    #[must_use]
    pub const fn join_levels(&self) -> [i32; WATER_SHADING_SIDE_COUNT] {
        [
            self.x_minus_mm,
            self.x_plus_mm,
            self.z_minus_mm,
            self.z_plus_mm,
        ]
    }

    /// Whether the given side has a present neighbour.
    #[must_use]
    pub const fn has_side(&self, side: u32) -> bool {
        self.presence & side != 0
    }

    /// Sides without a present neighbour: the complement of [`Self::presence`].
    #[must_use]
    pub const fn edge_mask(&self) -> u32 {
        !self.presence & WATER_SHADING_SIDES
    }

    /// The `x` gradient in millimetres, scaled so that the vertical normal
    /// component is `2·cell_mm` for both the central and the one-sided rule.
    ///
    /// * both sides present: `h(x+1) - h(x-1)`;
    /// * one side present: `2·(h(present) - h(centre))`;
    /// * neither present: `0`, and [`Self::edge_mask`] reports the side pair.
    ///
    /// # Errors
    ///
    /// [`WaterShadingError::ArithmeticOverflow`] if a difference does not fit.
    pub fn gradient_x(&self) -> Result<i32, WaterShadingError> {
        Self::gradient(
            self.has_side(WATER_SHADING_SIDE_X_MINUS),
            self.has_side(WATER_SHADING_SIDE_X_PLUS),
            self.centre_mm,
            self.x_minus_mm,
            self.x_plus_mm,
        )
    }

    /// The `z` gradient in millimetres, by the same rule as [`Self::gradient_x`].
    ///
    /// # Errors
    ///
    /// [`WaterShadingError::ArithmeticOverflow`] if a difference does not fit.
    pub fn gradient_z(&self) -> Result<i32, WaterShadingError> {
        Self::gradient(
            self.has_side(WATER_SHADING_SIDE_Z_MINUS),
            self.has_side(WATER_SHADING_SIDE_Z_PLUS),
            self.centre_mm,
            self.z_minus_mm,
            self.z_plus_mm,
        )
    }

    /// The shared one-dimensional gradient rule.
    fn gradient(
        minus_present: bool,
        plus_present: bool,
        centre_mm: i32,
        minus_mm: i32,
        plus_mm: i32,
    ) -> Result<i32, WaterShadingError> {
        let gradient = match (minus_present, plus_present) {
            (true, true) => plus_mm
                .checked_sub(minus_mm)
                .ok_or_else(|| overflow("shading.gradient"))?,
            (false, true) => plus_mm
                .checked_sub(centre_mm)
                .and_then(|delta| delta.checked_mul(2))
                .ok_or_else(|| overflow("shading.gradient"))?,
            (true, false) => centre_mm
                .checked_sub(minus_mm)
                .and_then(|delta| delta.checked_mul(2))
                .ok_or_else(|| overflow("shading.gradient"))?,
            (false, false) => 0,
        };
        Ok(gradient)
    }

    /// Checks the record against the admitted domain.
    ///
    /// # Errors
    ///
    /// [`WaterShadingError::CoordinateOutOfDomain`],
    /// [`WaterShadingError::SideMaskOutOfRange`],
    /// [`WaterShadingError::AbsentNeighbourLevelNotZero`],
    /// [`WaterShadingError::NeighbourDeltaOutOfDomain`] and
    /// [`WaterShadingError::ReservedWordNotZero`].
    pub fn validate(&self) -> Result<(), WaterShadingError> {
        if self.x.abs() > WATER_SHADING_MAX_ABS_COORD || self.z.abs() > WATER_SHADING_MAX_ABS_COORD
        {
            return Err(WaterShadingError::CoordinateOutOfDomain {
                x: self.x,
                z: self.z,
            });
        }
        if self.presence & !WATER_SHADING_SIDES != 0 {
            return Err(WaterShadingError::SideMaskOutOfRange {
                mask: self.presence,
            });
        }
        if self.reserved_1 != 0 {
            return Err(WaterShadingError::ReservedWordNotZero {
                word: self.reserved_1,
            });
        }
        for (index, level) in self.join_levels().into_iter().enumerate() {
            let side = 1_u32 << index;
            if !self.has_side(side) {
                if level != 0 {
                    return Err(WaterShadingError::AbsentNeighbourLevelNotZero {
                        side,
                        level_mm: level,
                    });
                }
                continue;
            }
            let delta = level
                .checked_sub(self.centre_mm)
                .ok_or_else(|| overflow("shading.level_delta"))?;
            if delta.unsigned_abs() > WATER_SHADING_MAX_NEIGHBOUR_DELTA_MM.unsigned_abs() {
                return Err(WaterShadingError::NeighbourDeltaOutOfDomain {
                    side,
                    delta_mm: delta,
                });
            }
        }
        Ok(())
    }

    /// The record as the ten little-endian words the kernel reads.
    ///
    /// Layout: `[x, z, centre, x_minus, x_plus, z_minus, z_plus, presence,
    /// reserved_1, abi]`.
    #[must_use]
    pub const fn words(&self) -> [u32; WATER_SHADING_CELL_WORDS] {
        [
            self.x as u32,
            self.z as u32,
            self.centre_mm as u32,
            self.x_minus_mm as u32,
            self.x_plus_mm as u32,
            self.z_minus_mm as u32,
            self.z_plus_mm as u32,
            self.presence,
            self.reserved_1,
            WATER_SHADING_ABI_VERSION,
        ]
    }

    /// The wire form: [`WATER_SHADING_CELL_RECORD_BYTES`] little-endian bytes.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; WATER_SHADING_CELL_RECORD_BYTES] {
        let mut bytes = [0_u8; WATER_SHADING_CELL_RECORD_BYTES];
        for (chunk, word) in bytes.chunks_exact_mut(4).zip(self.words()) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    /// Decodes and validates one wire record.
    ///
    /// # Errors
    ///
    /// [`WaterShadingError::ShortSlice`] for a slice shorter than one record,
    /// [`WaterShadingError::AbiMismatch`] for a foreign ABI word, and
    /// [`Self::validate`]'s errors. Bytes past the first record are ignored.
    pub fn decode(bytes: &[u8]) -> Result<Self, WaterShadingError> {
        let words = read_words::<WATER_SHADING_CELL_WORDS>(bytes)?;
        let abi = words[WATER_SHADING_CELL_WORDS - 1];
        if abi != WATER_SHADING_ABI_VERSION {
            return Err(WaterShadingError::AbiMismatch {
                expected: WATER_SHADING_ABI_VERSION,
                found: abi,
            });
        }
        let record = Self {
            x: words[0] as i32,
            z: words[1] as i32,
            centre_mm: words[2] as i32,
            x_minus_mm: words[3] as i32,
            x_plus_mm: words[4] as i32,
            z_minus_mm: words[5] as i32,
            z_plus_mm: words[6] as i32,
            presence: words[7],
            reserved_1: words[8],
        };
        record.validate()?;
        Ok(record)
    }
}

/// The shading attributes of one cell as the device record.
///
/// Wire layout, eight little-endian words, four-byte scalars, no padding:
///
/// | word | field | meaning |
/// | --- | --- | --- |
/// | 0 | `normal_x_q16` | normal `x`, Q16.16 |
/// | 1 | `normal_y_q16` | normal `y`, Q16.16 |
/// | 2 | `normal_z_q16` | normal `z`, Q16.16 |
/// | 3 | `cos_theta_q16` | normal · view, Q16.16, signed |
/// | 4 | `fresnel_q16` | Schlick reflectance, Q16.16 |
/// | 5 | `flags` | [`WATER_SHADING_RECORD_FLAGS`]: the missing sides |
/// | 6 | `reserved_1` | must be zero |
/// | 7 | ABI | [`WATER_SHADING_ABI_VERSION`] |
///
/// Thirty-two bytes is two 16-byte aligned halves, so a consumer can bind the
/// record as a `vec4<i32>` pair with no stride padding. The record is
/// `#[repr(C)]` over `i32`/`u32` only; [`Self::to_bytes`] is the wire form.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WaterShadingRecord {
    /// Unit normal `x` in Q16.16.
    pub normal_x_q16: i32,
    /// Unit normal `y` in Q16.16.
    pub normal_y_q16: i32,
    /// Unit normal `z` in Q16.16.
    pub normal_z_q16: i32,
    /// Cosine between the normal and the view direction, in Q16.16.
    pub cos_theta_q16: i32,
    /// Schlick reflectance in Q16.16.
    pub fresnel_q16: u32,
    /// [`WATER_SHADING_RECORD_FLAGS`]: the sides without a neighbour.
    pub flags: u32,
    /// Reserved, must be zero.
    pub reserved_1: u32,
}

impl WaterShadingRecord {
    /// Wraps computed attributes into their wire record.
    #[must_use]
    pub const fn new(attributes: WaterShadingAttributes) -> Self {
        Self {
            normal_x_q16: attributes.normal_q16[0],
            normal_y_q16: attributes.normal_q16[1],
            normal_z_q16: attributes.normal_q16[2],
            cos_theta_q16: attributes.cos_theta_q16,
            fresnel_q16: attributes.fresnel_q16,
            flags: attributes.edge_mask,
            reserved_1: 0,
        }
    }

    /// The unit normal in axis order.
    #[must_use]
    pub const fn normal_q16(&self) -> [i32; 3] {
        [self.normal_x_q16, self.normal_y_q16, self.normal_z_q16]
    }

    /// Checks the record against the admitted domain.
    ///
    /// # Errors
    ///
    /// [`WaterShadingError::SideMaskOutOfRange`] for a flag bit outside
    /// [`WATER_SHADING_RECORD_FLAGS`], [`WaterShadingError::NormalOutOfDomain`] for
    /// a component beyond `±1.0`, [`WaterShadingError::F0OutOfDomain`] for a
    /// Fresnel word above `1.0`, and
    /// [`WaterShadingError::ReservedWordNotZero`].
    pub fn validate(&self) -> Result<(), WaterShadingError> {
        if self.flags & !WATER_SHADING_RECORD_FLAGS != 0 {
            return Err(WaterShadingError::SideMaskOutOfRange { mask: self.flags });
        }
        if self.reserved_1 != 0 {
            return Err(WaterShadingError::ReservedWordNotZero {
                word: self.reserved_1,
            });
        }
        for component in self.normal_q16() {
            if component.unsigned_abs() > WATER_SHADING_Q16_ONE.unsigned_abs() {
                return Err(WaterShadingError::DirectionOutOfDomain { component });
            }
        }
        if self.cos_theta_q16.unsigned_abs() > WATER_SHADING_Q16_ONE.unsigned_abs() {
            return Err(WaterShadingError::DirectionOutOfDomain {
                component: self.cos_theta_q16,
            });
        }
        validate_f0_q16(self.fresnel_q16)
    }

    /// The record as the eight little-endian words the kernel writes.
    ///
    /// Layout: `[nx, ny, nz, cos_theta, fresnel, flags, reserved_1, abi]`.
    #[must_use]
    pub const fn words(&self) -> [u32; WATER_SHADING_RECORD_WORDS] {
        [
            self.normal_x_q16 as u32,
            self.normal_y_q16 as u32,
            self.normal_z_q16 as u32,
            self.cos_theta_q16 as u32,
            self.fresnel_q16,
            self.flags,
            self.reserved_1,
            WATER_SHADING_ABI_VERSION,
        ]
    }

    /// The wire form: [`WATER_SHADING_RECORD_BYTES`] little-endian bytes.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; WATER_SHADING_RECORD_BYTES] {
        let mut bytes = [0_u8; WATER_SHADING_RECORD_BYTES];
        for (chunk, word) in bytes.chunks_exact_mut(4).zip(self.words()) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    /// Decodes and validates one wire record.
    ///
    /// # Errors
    ///
    /// [`WaterShadingError::ShortSlice`], [`WaterShadingError::AbiMismatch`] and
    /// [`Self::validate`]'s errors.
    pub fn decode(bytes: &[u8]) -> Result<Self, WaterShadingError> {
        let words = read_words::<WATER_SHADING_RECORD_WORDS>(bytes)?;
        let abi = words[WATER_SHADING_RECORD_WORDS - 1];
        if abi != WATER_SHADING_ABI_VERSION {
            return Err(WaterShadingError::AbiMismatch {
                expected: WATER_SHADING_ABI_VERSION,
                found: abi,
            });
        }
        let record = Self {
            normal_x_q16: words[0] as i32,
            normal_y_q16: words[1] as i32,
            normal_z_q16: words[2] as i32,
            cos_theta_q16: words[3] as i32,
            fresnel_q16: words[4],
            flags: words[5],
            reserved_1: words[6],
        };
        record.validate()?;
        Ok(record)
    }
}

/// Reads `COUNT` little-endian words from the front of a byte slice.
///
/// # Errors
///
/// [`WaterShadingError::ShortSlice`] when the slice is shorter than the words.
fn read_words<const COUNT: usize>(bytes: &[u8]) -> Result<[u32; COUNT], WaterShadingError> {
    let required = COUNT * 4;
    if bytes.len() < required {
        return Err(WaterShadingError::ShortSlice {
            required,
            available: bytes.len(),
        });
    }
    let mut words = [0_u32; COUNT];
    for (word, chunk) in words.iter_mut().zip(bytes.chunks_exact(4)) {
        *word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok(words)
}

/// The four dimensions a water-shading build is admitted against.
///
/// Every dimension is fail-closed: a plan that requires *more* than the limit is
/// refused, and a zero limit admits nothing. The four are checked in declaration
/// order before anything is allocated, so a refused build leaves the caller's
/// previous field intact.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WaterShadingBudget {
    /// Maximum covered cells.
    pub max_cells: u64,
    /// Maximum quad corners the attributes are consumed by (`4 · cells`).
    pub max_vertices: u64,
    /// Maximum owned record bytes (input plus output records).
    pub max_bytes: u64,
    /// Maximum work units, priced by [`WATER_SHADING_WORK_PER_CELL`].
    pub max_work: u64,
}

impl WaterShadingBudget {
    /// A budget that admits nothing; every dimension must be raised.
    pub const ZERO: Self = Self {
        max_cells: 0,
        max_vertices: 0,
        max_bytes: 0,
        max_work: 0,
    };

    /// Creates a budget, refusing a zero in any dimension.
    ///
    /// # Errors
    ///
    /// [`WaterShadingError::DegenerateBudget`] naming the first zero dimension.
    pub fn try_new(
        max_cells: u64,
        max_vertices: u64,
        max_bytes: u64,
        max_work: u64,
    ) -> Result<Self, WaterShadingError> {
        for (dimension, value) in [
            ("max_cells", max_cells),
            ("max_vertices", max_vertices),
            ("max_bytes", max_bytes),
            ("max_work", max_work),
        ] {
            if value == 0 {
                return Err(WaterShadingError::DegenerateBudget { dimension });
            }
        }
        Ok(Self {
            max_cells,
            max_vertices,
            max_bytes,
            max_work,
        })
    }

    /// A budget that admits every representable plan.
    #[must_use]
    pub const fn unlimited() -> Self {
        Self {
            max_cells: u64::MAX,
            max_vertices: u64::MAX,
            max_bytes: u64::MAX,
            max_work: u64::MAX,
        }
    }

    /// Admits or refuses one plan.
    ///
    /// # Errors
    ///
    /// [`WaterShadingError::BudgetExceeded`] for the first dimension the plan
    /// exceeds, checked in declaration order.
    pub fn admit(&self, plan: &WaterShadingPlan) -> Result<(), WaterShadingError> {
        for (dimension, required, limit) in [
            ("max_cells", plan.cells, self.max_cells),
            ("max_vertices", plan.vertices, self.max_vertices),
            ("max_bytes", plan.bytes, self.max_bytes),
            ("max_work", plan.work, self.max_work),
        ] {
            if required > limit {
                return Err(WaterShadingError::BudgetExceeded {
                    dimension,
                    required,
                    limit,
                });
            }
        }
        Ok(())
    }
}

/// What a water-shading build of a given cell count costs.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WaterShadingPlan {
    /// Covered cells, one shading record each.
    pub cells: u64,
    /// Quad corners the attributes are consumed by.
    pub vertices: u64,
    /// Input plus output record bytes.
    pub bytes: u64,
    /// Work units, priced by [`WATER_SHADING_WORK_PER_CELL`].
    pub work: u64,
}

impl WaterShadingPlan {
    /// Counts a plan for `cells` covered cells, allocating nothing.
    ///
    /// # Errors
    ///
    /// [`WaterShadingError::ArithmeticOverflow`] if a dimension does not fit a
    /// `u64`.
    pub fn count(cells: usize) -> Result<Self, WaterShadingError> {
        let cells = u64::try_from(cells).map_err(|_| overflow("plan.cells"))?;
        let vertices = cells
            .checked_mul(WATER_SHADING_VERTICES_PER_CELL)
            .ok_or_else(|| overflow("plan.vertices"))?;
        let record_bytes =
            u64::try_from(WATER_SHADING_CELL_RECORD_BYTES + WATER_SHADING_RECORD_BYTES)
                .map_err(|_| overflow("plan.record_bytes"))?;
        let bytes = cells
            .checked_mul(record_bytes)
            .ok_or_else(|| overflow("plan.bytes"))?;
        let work = cells
            .checked_mul(WATER_SHADING_WORK_PER_CELL)
            .ok_or_else(|| overflow("plan.work"))?;
        Ok(Self {
            cells,
            vertices,
            bytes,
            work,
        })
    }
}

/// The per-cell shading input and output of one admitted build.
///
/// Built from a [`WaterSurfaceMesh`] by [`Self::build`]: the mesh supplies the
/// covered cells and their levels, this module supplies the neighbour presence
/// mask (a lattice lookup, never an out-of-bounds read) and the integer
/// attributes. Both vectors stay in mesh record order, so two builds over the same
/// mesh produce the same bytes.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct WaterShadingField {
    cells: Vec<WaterShadingCellRecord>,
    attributes: Vec<WaterShadingRecord>,
    plan: WaterShadingPlan,
}

impl WaterShadingField {
    /// Builds the shading field of `mesh` for one view direction and base
    /// reflectance.
    ///
    /// The four axial neighbours of a cell are looked up by lattice coordinate, so
    /// a neighbour that is dry, out of the reach or out of the domain is a miss and
    /// takes the explicit absent path; the mesh is never indexed.
    ///
    /// # Errors
    ///
    /// [`WaterShadingError::CellMmOutOfDomain`], the view and `f0` domain errors,
    /// any [`WaterShadingError::BudgetExceeded`] from `budget`, and any
    /// [`WaterShadingCellRecord::validate`] or
    /// [`WaterShadingAttributes::compute`] error. Nothing is allocated before the
    /// plan is admitted.
    pub fn build(
        mesh: &WaterSurfaceMesh,
        cell_mm: i32,
        view: WaterShadingView,
        f0_q16: u32,
        budget: &WaterShadingBudget,
    ) -> Result<Self, WaterShadingError> {
        validate_cell_mm(cell_mm)?;
        view.validate()?;
        validate_f0_q16(f0_q16)?;
        let plan = WaterShadingPlan::count(mesh.records().len())?;
        budget.admit(&plan)?;

        // A lattice map rather than an index into the record vector: the neighbour
        // of a rim cell is a miss, which is the absent case, not an out-of-bounds
        // read into the next cell's level.
        let mut levels: BTreeMap<(i32, i32), i32> = BTreeMap::new();
        for record in mesh.records() {
            levels.insert((record.x, record.z), record.level_mm);
        }

        let mut cells = Vec::with_capacity(mesh.records().len());
        let mut attributes = Vec::with_capacity(mesh.records().len());
        for record in mesh.records() {
            let coord = record.coord();
            let mut neighbours = [None; WATER_SHADING_SIDE_COUNT];
            for (slot, step) in neighbours.iter_mut().zip(WATER_SHADING_SIDE_STEPS) {
                let Some(x) = coord.x.checked_add(step[0]) else {
                    continue;
                };
                let Some(z) = coord.z.checked_add(step[1]) else {
                    continue;
                };
                *slot = levels.get(&(x, z)).copied();
            }
            let cell =
                WaterShadingCellRecord::from_levels(coord.x, coord.z, record.level_mm, neighbours)?;
            attributes.push(WaterShadingRecord::new(WaterShadingAttributes::compute(
                &cell, cell_mm, view, f0_q16,
            )?));
            cells.push(cell);
        }

        let built = u64::try_from(cells.len()).map_err(|_| overflow("build.cells"))?;
        if built != plan.cells {
            return Err(WaterShadingError::PlanMismatch {
                planned: plan.cells,
                built,
            });
        }
        Ok(Self {
            cells,
            attributes,
            plan,
        })
    }

    /// The admitted plan.
    #[must_use]
    pub const fn plan(&self) -> WaterShadingPlan {
        self.plan
    }

    /// The per-cell kernel inputs, in mesh record order.
    #[must_use]
    pub fn cells(&self) -> &[WaterShadingCellRecord] {
        &self.cells
    }

    /// The per-cell device records, in mesh record order.
    #[must_use]
    pub fn attributes(&self) -> &[WaterShadingRecord] {
        &self.attributes
    }

    /// The kernel inputs as one contiguous wire buffer.
    #[must_use]
    pub fn cells_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.cells.len() * WATER_SHADING_CELL_RECORD_BYTES);
        for cell in &self.cells {
            bytes.extend_from_slice(&cell.to_bytes());
        }
        bytes
    }

    /// The device records as one contiguous wire buffer.
    #[must_use]
    pub fn attributes_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.attributes.len() * WATER_SHADING_RECORD_BYTES);
        for record in &self.attributes {
            bytes.extend_from_slice(&record.to_bytes());
        }
        bytes
    }

    /// The lattice coordinate of each cell, for a consumer that binds per vertex.
    #[must_use]
    pub fn coordinates(&self) -> Vec<WaterCellCoord> {
        self.cells
            .iter()
            .map(|cell| WaterCellCoord::new(cell.x, cell.z))
            .collect()
    }
}
