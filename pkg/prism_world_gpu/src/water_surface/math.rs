//! Deterministic integer conversion from a hydrology cell to a water surface.
//!
//! The input is the integer hydrology state of `prism_world_sim`
//! (`elevation`, `water + ice`, `capacity`, flow `accumulation`) and the output
//! is a surface height, a water depth and a channel half width, all in
//! millimetres. Nothing in this module is floating point, so the conversion is a
//! function of integer inputs only and two runs over the same input produce the
//! same bits.
//!
//! ## Why integers are bit-reproducible
//!
//! Every operation used here is an IEEE-754-free integer operation with a
//! single well-defined result for a given pair of operands: `+`, `-`, `*`,
//! truncating `/`, `>>`, `min`/`max` and saturating arithmetic. Rust defines
//! truncating division on signed integers exactly (quotient truncated toward
//! zero, remainder carries the dividend's sign), and `>>` on a non-negative left
//! operand is a floor shift, so the same operands give the same result on every
//! target the engine builds for. There is no rounding mode, no denormal flush, no
//! fused multiply-add contraction and no transcendental function, which is
//! exactly the latitude an `f32`/`f64` pipeline leaves to the vendor and the
//! optimiser.
//!
//! Bit-reproducibility then follows by induction over the expression tree: leaf
//! values come from the stored integer state (identical by definition of "same
//! input"), each internal node is one of the operations above (single-valued),
//! and no node reads a clock, a hash iteration order, an address, or thread
//! identity. The WGSL kernel in `src/shaders/water_surface.wgsl` evaluates the
//! same words with the same integer operations, and WGSL integer division also
//! truncates toward zero, so the device twin lands on the same bits rather than
//! on a rounded copy.
//!
//! Overflow is not papered over: every operand range is admitted up front
//! against the constants below, so the products and sums cannot leave `i64` on
//! the host or `i32` in the kernel inside the admitted domain, and a sample
//! outside the domain is a typed error instead of a wrapped value.

use crate::water_surface::WaterSurfaceError;

/// ABI version shared by the host twin, the record layout and the kernel.
pub const WATER_SURFACE_ABI_VERSION: u32 = 1;

/// Bytes of one water-surface vertex.
pub const WATER_SURFACE_VERTEX_BYTES: u64 = 16;

/// 32-bit words of one water-surface vertex.
pub const WATER_SURFACE_VERTEX_WORDS: usize = 4;

/// Bytes of one strip (draw) record.
pub const WATER_SURFACE_STRIP_BYTES: u64 = 16;

/// 32-bit words of one strip record.
pub const WATER_SURFACE_STRIP_WORDS: usize = 4;

/// Bytes of one cell record, i.e. the kernel's per-invocation input.
pub const WATER_SURFACE_CELL_BYTES: u64 = 64;

/// 32-bit words of one cell record.
pub const WATER_SURFACE_CELL_WORDS: usize = 16;

/// Bytes of the dispatch uniform that precedes the two storage bindings.
pub const WATER_SURFACE_UNIFORM_BYTES: u64 = 16;

/// Workgroup size of the surface kernel; identical to the WGSL attribute.
pub const WATER_SURFACE_WORKGROUP: u32 = 64;

/// Entry point of the surface kernel, identical to the WGSL function name.
pub const WATER_SURFACE_ENTRY: &str = "water_surface_main";

/// Vertices one invocation emits: the four corners of one cell quad.
pub const WATER_SURFACE_VERTICES_PER_CELL: u32 = 4;

/// Indices one invocation emits: two triangles per cell quad.
pub const WATER_SURFACE_INDICES_PER_CELL: u32 = 6;

/// Corners of a lattice cell, in counter-clockwise order seen from `+y`.
pub const WATER_SURFACE_CORNER_COUNT: u8 = 4;

/// Local triangle list of one cell quad, in corner indices.
///
/// `[0, 2, 1, 1, 2, 3]` splits the quad along the `0..3` diagonal and winds both
/// triangles counter-clockwise seen from above, so every water triangle faces
/// `+y` and back-face culling keeps it. With the corner order of
/// [`corner_lattice`] (`0` and `3` diagonally opposite), the first triangle is
/// `(0, 2, 1)` and the second `(1, 2, 3)`: both have a positive `y` component of
/// `e1 × e2`.
pub const WATER_SURFACE_QUAD_INDICES: [u8; 6] = [0, 2, 1, 1, 2, 3];

/// Smallest admitted lattice cell edge, in millimetres.
pub const WATER_SURFACE_MIN_CELL_MM: i32 = 16;

/// Largest admitted lattice cell edge, in millimetres.
pub const WATER_SURFACE_MAX_CELL_MM: i32 = 4_096;

/// Largest admitted millimetres per elevation unit.
pub const WATER_SURFACE_MAX_ELEVATION_MM: i32 = 1 << 15;

/// Largest admitted full-capacity water column, in millimetres.
pub const WATER_SURFACE_MAX_DEPTH_MM: i32 = 2_048;

/// Largest admitted stored water volume of one cell, in hydrology units.
///
/// The bound is what keeps `water * max_depth_mm` inside the kernel's `i32`:
/// `2^18 * 2^11 = 2^29`.
pub const WATER_SURFACE_MAX_WATER_UNITS: u32 = 1 << 18;

/// Largest flow accumulation a half width reads; larger values are saturated.
pub const WATER_SURFACE_MAX_ACCUMULATION: u64 = 1 << 16;

/// Largest admitted cross-section half width, in millimetres.
pub const WATER_SURFACE_MAX_HALF_WIDTH_MM: i32 = 4_096;

/// Largest admitted flow gain, in millimetres per 256 accumulation units.
pub const WATER_SURFACE_MAX_FLOW_GAIN_MM: i32 = 256;

/// Largest accepted `|lattice coordinate|`.
pub const WATER_SURFACE_MAX_ABS_COORD: i32 = 1 << 16;

/// Largest accepted `|elevation|`.
pub const WATER_SURFACE_MAX_ABS_ELEVATION: i32 = 1 << 15;

/// Work charged per hydrology cell a plan reads.
pub const WATER_SURFACE_WORK_PER_SAMPLE: u64 = 1;

/// Work charged per covered cell (one record, one kernel invocation).
pub const WATER_SURFACE_WORK_PER_CELL: u64 = 6;

/// Work charged per emitted triangle.
pub const WATER_SURFACE_WORK_PER_TRIANGLE: u64 = 3;

/// Every vertex flag bit this ABI defines.
///
/// No bit is defined: the word is reserved and must be zero. The corner a quad
/// reached a vertex from is exactly the information welding destroys — four cells
/// share one corner and only one of them inserted it — so storing it would make
/// the vertex bytes depend on iteration order and break the seam guarantee. The
/// patch kind lives on the strip instead, where it is per draw rather than per
/// vertex, and the corner order is implied by the index buffer.
pub const WATER_SURFACE_VERTEX_FLAGS: u32 = 0;

/// One horizontal lattice coordinate.
///
/// The lattice is the `x`/`z` plane of the hydrology domain; `y` is the vertical
/// axis of the cell space and the surface height comes from the cell's elevation
/// field, not from the coordinate.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct WaterCellCoord {
    /// Lattice `x`.
    pub x: i32,
    /// Lattice `z`.
    pub z: i32,
}

impl WaterCellCoord {
    /// Creates a lattice coordinate.
    #[must_use]
    pub const fn new(x: i32, z: i32) -> Self {
        Self { x, z }
    }

    /// The two components in `(x, z)` order.
    #[must_use]
    pub const fn components(self) -> [i32; 2] {
        [self.x, self.z]
    }

    /// The step from `self` to `other`, or `None` when the cells are farther
    /// apart than one lattice step on either axis.
    ///
    /// A neighbour differs by one lattice step on one axis, by one on both
    /// (diagonal), or is the cell itself.
    #[must_use]
    pub const fn step_to(self, other: Self) -> Option<[i32; 2]> {
        let dx = other.x.wrapping_sub(self.x);
        let dz = other.z.wrapping_sub(self.z);
        if dx.abs() > 1 || dz.abs() > 1 {
            None
        } else {
            Some([dx, dz])
        }
    }

    /// Whether `other` is an axis neighbour: one step on exactly one axis.
    #[must_use]
    pub const fn is_axis_neighbour(self, other: Self) -> bool {
        let dx = other.x.wrapping_sub(self.x);
        let dz = other.z.wrapping_sub(self.z);
        (dx == 0 && (dz == 1 || dz == -1)) || (dz == 0 && (dx == 1 || dx == -1))
    }

    /// Whether every component lies inside the admitted lattice range.
    #[must_use]
    pub const fn is_in_domain(self) -> bool {
        self.x.abs() <= WATER_SURFACE_MAX_ABS_COORD && self.z.abs() <= WATER_SURFACE_MAX_ABS_COORD
    }
}

/// Integer parameters of the cell-to-surface conversion.
///
/// `cell_mm` must be even, because a corner of the lattice sits at a whole
/// number of cells and the half-cell used by the level fit must stay integral.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WaterSurfaceProfile {
    /// Edge of one lattice cell, in millimetres.
    pub cell_mm: i32,
    /// Millimetres per elevation unit.
    pub elevation_mm: i32,
    /// Water column of a cell filled to its capacity, in millimetres.
    pub max_depth_mm: i32,
    /// Half width of a reach with no flow accumulation, in millimetres.
    pub min_half_width_mm: i32,
    /// Half-width gain per 256 accumulation units, in millimetres.
    pub flow_gain_mm: i32,
    /// Half width the flow gain saturates at, in millimetres.
    pub max_half_width_mm: i32,
}

impl WaterSurfaceProfile {
    /// The default profile: one metre cells, half a metre per elevation unit, a
    /// one metre column, a 300 mm base half width growing 8 mm per 256 cells of
    /// accumulation and saturating at 2 m.
    #[must_use]
    pub const fn baseline() -> Self {
        Self {
            cell_mm: 1_000,
            elevation_mm: 500,
            max_depth_mm: 1_000,
            min_half_width_mm: 300,
            flow_gain_mm: 8,
            max_half_width_mm: 2_000,
        }
    }

    /// Creates a profile, rejecting values outside the admitted domain.
    ///
    /// # Errors
    ///
    /// [`WaterSurfaceError::ProfileOutOfDomain`] for any field outside its
    /// range, [`WaterSurfaceError::ProfileCellNotEven`] for an odd `cell_mm`,
    /// and [`WaterSurfaceError::ProfileWidthInverted`] when the minimum half
    /// width exceeds the maximum.
    pub fn try_new(
        cell_mm: i32,
        elevation_mm: i32,
        max_depth_mm: i32,
        min_half_width_mm: i32,
        flow_gain_mm: i32,
        max_half_width_mm: i32,
    ) -> Result<Self, WaterSurfaceError> {
        let profile = Self {
            cell_mm,
            elevation_mm,
            max_depth_mm,
            min_half_width_mm,
            flow_gain_mm,
            max_half_width_mm,
        };
        profile.validate()?;
        Ok(profile)
    }

    /// Re-validates a profile that may have been built field by field.
    ///
    /// # Errors
    ///
    /// Same set as [`Self::try_new`].
    pub fn validate(&self) -> Result<(), WaterSurfaceError> {
        for (field, value, min, max) in [
            (
                "cell_mm",
                i64::from(self.cell_mm),
                i64::from(WATER_SURFACE_MIN_CELL_MM),
                i64::from(WATER_SURFACE_MAX_CELL_MM),
            ),
            (
                "elevation_mm",
                i64::from(self.elevation_mm),
                1,
                i64::from(WATER_SURFACE_MAX_ELEVATION_MM),
            ),
            (
                "max_depth_mm",
                i64::from(self.max_depth_mm),
                1,
                i64::from(WATER_SURFACE_MAX_DEPTH_MM),
            ),
            (
                "min_half_width_mm",
                i64::from(self.min_half_width_mm),
                0,
                i64::from(WATER_SURFACE_MAX_HALF_WIDTH_MM),
            ),
            (
                "flow_gain_mm",
                i64::from(self.flow_gain_mm),
                0,
                i64::from(WATER_SURFACE_MAX_FLOW_GAIN_MM),
            ),
            (
                "max_half_width_mm",
                i64::from(self.max_half_width_mm),
                0,
                i64::from(WATER_SURFACE_MAX_HALF_WIDTH_MM),
            ),
        ] {
            if value < min || value > max {
                return Err(WaterSurfaceError::ProfileOutOfDomain {
                    field,
                    value,
                    min,
                    max,
                });
            }
        }
        if self.cell_mm % 2 != 0 {
            return Err(WaterSurfaceError::ProfileCellNotEven {
                cell_mm: self.cell_mm,
            });
        }
        if self.min_half_width_mm > self.max_half_width_mm {
            return Err(WaterSurfaceError::ProfileWidthInverted {
                min: self.min_half_width_mm,
                max: self.max_half_width_mm,
            });
        }
        Ok(())
    }

    /// Half a lattice cell, in millimetres; exact because `cell_mm` is even.
    #[must_use]
    pub const fn half_cell_mm(&self) -> i32 {
        self.cell_mm / 2
    }
}

/// The integer hydrology state one cell contributes to the surface.
///
/// The fields mirror `prism_world_sim::HydrologyCell` plus the flow
/// accumulation of `RiverNetwork`, so an adapter layer copies values instead of
/// taking a dependency on the simulation crate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WaterCellSample {
    /// Lattice coordinate of the cell.
    pub coord: WaterCellCoord,
    /// Terrain elevation, in elevation units.
    pub elevation: i32,
    /// Liquid water volume, in hydrology units.
    pub water: u32,
    /// Frozen water volume, in hydrology units.
    pub ice: u32,
    /// Maximum water volume the cell retains, in hydrology units.
    pub capacity: u32,
    /// Flow accumulation at this cell.
    pub accumulation: u64,
}

impl WaterCellSample {
    /// Creates a sample from the hydrology fields.
    #[must_use]
    pub const fn new(
        coord: WaterCellCoord,
        elevation: i32,
        water: u32,
        ice: u32,
        capacity: u32,
        accumulation: u64,
    ) -> Self {
        Self {
            coord,
            elevation,
            water,
            ice,
            capacity,
            accumulation,
        }
    }

    /// Total stored water, `liquid + ice`.
    ///
    /// The frozen part counts toward the surface level: an ice-covered channel
    /// still has a surface at the same height, and the phase identity of the
    /// hydrology tick keeps `water + ice` constant across a freeze/thaw.
    #[must_use]
    pub const fn total_water(self) -> u32 {
        self.water.saturating_add(self.ice)
    }

    /// Checks the sample against the admitted conversion domain.
    ///
    /// # Errors
    ///
    /// [`WaterSurfaceError::SampleOutOfDomain`] for a coordinate, elevation,
    /// water volume or capacity outside its range.
    pub fn validate(&self) -> Result<(), WaterSurfaceError> {
        if !self.coord.is_in_domain() {
            return Err(WaterSurfaceError::SampleOutOfDomain {
                coord: self.coord,
                field: "coord",
                value: i64::from(self.coord.x.abs().max(self.coord.z.abs())),
                min: 0,
                max: i64::from(WATER_SURFACE_MAX_ABS_COORD),
            });
        }
        if self.elevation.abs() > WATER_SURFACE_MAX_ABS_ELEVATION {
            return Err(WaterSurfaceError::SampleOutOfDomain {
                coord: self.coord,
                field: "elevation",
                value: i64::from(self.elevation),
                min: -i64::from(WATER_SURFACE_MAX_ABS_ELEVATION),
                max: i64::from(WATER_SURFACE_MAX_ABS_ELEVATION),
            });
        }
        let total = self.total_water();
        if total > WATER_SURFACE_MAX_WATER_UNITS {
            return Err(WaterSurfaceError::SampleOutOfDomain {
                coord: self.coord,
                field: "water",
                value: i64::from(total),
                min: 0,
                max: i64::from(WATER_SURFACE_MAX_WATER_UNITS),
            });
        }
        if self.capacity > WATER_SURFACE_MAX_WATER_UNITS {
            return Err(WaterSurfaceError::SampleOutOfDomain {
                coord: self.coord,
                field: "capacity",
                value: i64::from(self.capacity),
                min: 0,
                max: i64::from(WATER_SURFACE_MAX_WATER_UNITS),
            });
        }
        Ok(())
    }

    /// Whether the cell holds water and therefore produces surface geometry.
    #[must_use]
    pub const fn is_wet(self) -> bool {
        self.total_water() > 0
    }
}

/// What one cell contributes to the surface: level, depth and half width.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WaterCellSurface {
    /// Water surface height of the cell, in millimetres.
    pub level_mm: i32,
    /// Water depth of the cell, in millimetres.
    pub depth_mm: i32,
    /// Half width of the channel cross-section, in millimetres.
    pub half_width_mm: i32,
}

/// Water column of a cell holding `total_water`, in millimetres.
///
/// A cell holding more than its capacity floods: the column keeps growing in
/// proportion, which is what makes a pond spill into its neighbours instead of
/// being clamped flat. A cell with no capacity holds no column at all.
#[must_use]
pub fn column_mm(profile: &WaterSurfaceProfile, total_water: u32, capacity: u32) -> i32 {
    if capacity == 0 {
        return 0;
    }
    let product = i64::from(total_water) * i64::from(profile.max_depth_mm);
    let column = product / i64::from(capacity);
    let limit = i64::from(WATER_SURFACE_MAX_DEPTH_MM) * 4;
    if column > limit {
        i32::try_from(limit).unwrap_or(i32::MAX)
    } else if column < 0 {
        0
    } else {
        i32::try_from(column).unwrap_or(i32::MAX)
    }
}

/// Half width of a channel section from its flow accumulation, in millimetres.
///
/// `min + (accumulation * gain >> 8)` saturated at `max`, with the accumulation
/// first saturated at [`WATER_SURFACE_MAX_ACCUMULATION`] so the product stays in
/// range.
#[must_use]
pub fn half_width_mm(profile: &WaterSurfaceProfile, accumulation: u64) -> i32 {
    let capped = accumulation.min(WATER_SURFACE_MAX_ACCUMULATION);
    let capped = i32::try_from(capped).unwrap_or(i32::MAX);
    let gained = (capped.saturating_mul(profile.flow_gain_mm)) >> 8;
    let half = profile.min_half_width_mm.saturating_add(gained);
    if half > profile.max_half_width_mm {
        profile.max_half_width_mm
    } else if half < 0 {
        0
    } else {
        half
    }
}

/// Converts one cell's hydrology state to its surface level, depth and half
/// width.
///
/// The level is `elevation * elevation_mm + column`, the depth is the column,
/// and the half width is `min_half_width + (accumulation * flow_gain >> 8)`
/// saturated at `max_half_width`. All three are pure integer expressions.
///
/// # Errors
///
/// [`WaterSurfaceError::SampleOutOfDomain`] when the sample leaves the admitted
/// domain, [`WaterSurfaceError::ArithmeticOverflow`] when the level does not fit
/// an `i32`.
pub fn cell_surface(
    profile: &WaterSurfaceProfile,
    sample: &WaterCellSample,
) -> Result<WaterCellSurface, WaterSurfaceError> {
    sample.validate()?;
    let depth = column_mm(profile, sample.total_water(), sample.capacity);
    let base = i64::from(sample.elevation) * i64::from(profile.elevation_mm);
    let level = base + i64::from(depth);
    if level > i64::from(i32::MAX) || level < i64::from(i32::MIN) {
        return Err(WaterSurfaceError::ArithmeticOverflow {
            operation: "level_mm",
        });
    }
    Ok(WaterCellSurface {
        level_mm: i32::try_from(level).unwrap_or(i32::MAX),
        depth_mm: depth,
        half_width_mm: half_width_mm(profile, sample.accumulation),
    })
}

/// The lattice corner `corner` of `coord`, as a lattice index pair.
///
/// Corners enumerate as `0 = (x, z)`, `1 = (x + 1, z)`, `2 = (x, z + 1)`,
/// `3 = (x + 1, z + 1)`, so `corner & 1` selects the `x` step and `corner >> 1`
/// the `z` step. Two cells that share an edge therefore name the same corner with
/// the same pair, which is what makes the weld a coordinate identity rather than
/// a tolerance test.
///
/// # Errors
///
/// [`WaterSurfaceError::CornerOutOfRange`] for `corner >= 4` and
/// [`WaterSurfaceError::ArithmeticOverflow`] when the corner leaves the admitted
/// lattice domain.
pub fn corner_lattice(coord: WaterCellCoord, corner: u8) -> Result<[i32; 2], WaterSurfaceError> {
    if corner >= WATER_SURFACE_CORNER_COUNT {
        return Err(WaterSurfaceError::CornerOutOfRange { corner });
    }
    let dx = (corner & 1) as i32;
    let dz = (corner >> 1) as i32;
    let x = coord.x.wrapping_add(dx);
    let z = coord.z.wrapping_add(dz);
    if x.abs() > WATER_SURFACE_MAX_ABS_COORD || z.abs() > WATER_SURFACE_MAX_ABS_COORD {
        return Err(WaterSurfaceError::ArithmeticOverflow {
            operation: "corner_lattice",
        });
    }
    Ok([x, z])
}

/// The millimetre position of one lattice corner.
///
/// # Errors
///
/// The variants of [`corner_lattice`] plus
/// [`WaterSurfaceError::ArithmeticOverflow`] when the scaled position leaves
/// `i32`; unreachable inside the admitted coordinate and cell domain.
pub fn corner_mm(
    profile: &WaterSurfaceProfile,
    coord: WaterCellCoord,
    corner: u8,
) -> Result<[i32; 2], WaterSurfaceError> {
    let lattice = corner_lattice(coord, corner)?;
    let mut out = [0_i32; 2];
    for (slot, value) in out.iter_mut().zip(lattice) {
        let scaled = i64::from(value).checked_mul(i64::from(profile.cell_mm));
        let scaled = scaled.ok_or(WaterSurfaceError::ArithmeticOverflow {
            operation: "corner_mm",
        })?;
        if scaled > i64::from(i32::MAX) || scaled < i64::from(i32::MIN) {
            return Err(WaterSurfaceError::ArithmeticOverflow {
                operation: "corner_mm",
            });
        }
        *slot = i32::try_from(scaled).unwrap_or(i32::MAX);
    }
    Ok(out)
}
