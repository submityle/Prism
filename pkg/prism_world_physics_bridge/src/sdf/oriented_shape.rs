//! Fixed-point oriented shapes for the World SDF narrow phase.
//!
//! The World SDF field is quantized to integer millimetres, so an oriented
//! box that samples it should not reintroduce an `f32` authority in the
//! decision path. This module keeps the two authoring values in integers:
//!
//! - the box is six integer half extents in millimetres;
//! - the orientation is a right-handed orthonormal basis whose nine components
//!   are `Q16.16` integers (one unit vector component is
//!   [`SDF_ORIENTATION_ONE`]).
//!
//! A live body stores its orientation as a quaternion. [`SdfFixedBasis::from_quat`]
//! is the only bridge: it rejects a non-finite or non-unit quaternion, then
//! quantizes the rotation matrix once with round-to-nearest and validates the
//! *quantized* basis for orthonormality and positive determinant. Everything
//! downstream reads the integer basis, so a replayed pose produces the same
//! integers and therefore the same contact points. Widths and positions are
//! widened to `f64` only when a corner is placed, matching the narrow phase's
//! `i128`-widened millimetre arithmetic; the final manifold still converts to
//! `f32` at the physics-core boundary, exactly like the sphere path.
//!
//! # Failure
//!
//! [`SdfShapeError`] is independent of [`super::SdfContactCacheError`]: shape
//! authoring cannot fail the contact cache directly, and the box batch maps it
//! with `From`. Every rejection happens in a constructor, before a batch
//! reserves scratch memory or a cache writes a contact.

use glam::{Mat3, Quat};

/// Fixed-point scale of one unit-vector component: `2^16`.
pub const SDF_ORIENTATION_ONE: i32 = 65_536;

/// Largest accepted box half extent, in millimetres (one kilometre).
///
/// The cap keeps every corner computation inside the `f64` exact-integer range
/// and rejects an obviously mistyped authoring value before any use.
pub const SDF_MAX_HALF_EXTENT_MM: u32 = 1_000_000;

/// Tolerance on a quantized basis column length, in `Q16.16` squared units.
///
/// Quantization moves a component by at most `0.5`, so a summed squared-length
/// error of `4 * ONE` is already an order of magnitude above the arithmetic
/// noise and still far below a real authoring mistake.
const LENGTH_TOLERANCE_Q32: i64 = 4 * (SDF_ORIENTATION_ONE as i64);

/// Tolerance on the dot product of two quantized basis columns.
const DOT_TOLERANCE_Q32: i64 = 4 * (SDF_ORIENTATION_ONE as i64);

/// Tolerance on the determinant of the quantized basis, around `ONE^3`.
const DETERMINANT_TOLERANCE_Q32: i64 =
    8 * (SDF_ORIENTATION_ONE as i64) * (SDF_ORIENTATION_ONE as i64);

/// Rejection of a shape or orientation value.
///
/// The enum is `Copy + Eq` and carries only integers, so it can be compared
/// bit-for-bit in a test and stored without allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfShapeError {
    /// The quaternion contained a non-finite component.
    NonFiniteOrientation,
    /// The quaternion length was not unit within the accepted tolerance.
    NonUnitOrientation {
        /// `length_squared * 1000`, rounded; `1000` is a unit quaternion.
        length_squared_milli: i32,
    },
    /// A quantized basis column did not have unit length.
    NonUnitBasis {
        /// Offending local axis, `0..=2`.
        axis: u8,
    },
    /// Two quantized basis columns were not orthogonal.
    NonOrthogonalBasis {
        /// Lower axis of the offending pair.
        first: u8,
        /// Higher axis of the offending pair.
        second: u8,
    },
    /// The quantized basis was left-handed or degenerate.
    DegenerateBasis,
    /// A half extent was zero, which is not a box.
    ZeroHalfExtent {
        /// Offending local axis, `0..=2`.
        axis: u8,
    },
    /// A half extent exceeded [`SDF_MAX_HALF_EXTENT_MM`].
    HalfExtentOutOfRange {
        /// Offending local axis, `0..=2`.
        axis: u8,
    },
}

impl core::fmt::Display for SdfShapeError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(formatter, "SDF shape error: {self:?}")
    }
}

impl std::error::Error for SdfShapeError {}

/// A right-handed orientation basis quantized to `Q16.16` integers.
///
/// Column `axis` is the world-space direction of the box's local axis `axis`,
/// so `basis.rotate(local)` is `sum(local[axis] * column(axis))`. The basis is
/// validated on construction and cannot be mutated afterwards, so a consumer
/// never has to re-check it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfFixedBasis {
    columns: [[i32; 3]; 3],
}

impl SdfFixedBasis {
    /// The identity basis, i.e. a box aligned with the world axes.
    pub const IDENTITY: Self = Self {
        columns: [
            [SDF_ORIENTATION_ONE, 0, 0],
            [0, SDF_ORIENTATION_ONE, 0],
            [0, 0, SDF_ORIENTATION_ONE],
        ],
    };

    /// Quantizes a unit quaternion into a validated fixed-point basis.
    ///
    /// The quaternion is accepted only while its squared length is within
    /// `1e-2` of one; anything else is a caller bug or a corrupted body state
    /// and is rejected instead of silently normalized. The rotation matrix is
    /// quantized with round-to-nearest, and the *quantized* columns must still
    /// be orthonormal within a tolerance two orders of magnitude above the
    /// quantization step.
    pub fn from_quat(orientation: Quat) -> Result<Self, SdfShapeError> {
        if !orientation.is_finite() {
            return Err(SdfShapeError::NonFiniteOrientation);
        }
        let length_squared = orientation.length_squared();
        if !((1.0 - 1.0e-2)..=(1.0 + 1.0e-2)).contains(&length_squared) {
            return Err(SdfShapeError::NonUnitOrientation {
                length_squared_milli: (length_squared * 1_000.0).round() as i32,
            });
        }
        let rotation = Mat3::from_quat(orientation);
        let mut columns = [[0_i32; 3]; 3];
        for (axis, column) in columns.iter_mut().enumerate() {
            let source = rotation.col(axis);
            for (row, component) in column.iter_mut().enumerate() {
                let scaled = f64::from(source[row]) * f64::from(SDF_ORIENTATION_ONE);
                if !scaled.is_finite()
                    || scaled < f64::from(i32::MIN)
                    || scaled > f64::from(i32::MAX)
                {
                    return Err(SdfShapeError::NonFiniteOrientation);
                }
                *component = scaled.round() as i32;
            }
        }
        let basis = Self { columns };
        basis.validate()?;
        Ok(basis)
    }

    /// Returns the nine quantized components, columns by local axis.
    #[must_use]
    pub const fn columns(self) -> [[i32; 3]; 3] {
        self.columns
    }

    /// Returns one quantized local axis in world space.
    #[must_use]
    pub const fn column(self, axis: usize) -> [i32; 3] {
        self.columns[axis]
    }

    /// Returns the basis as `f64` unit directions.
    ///
    /// This is the only widening step in the shape pipeline and it is exact for
    /// every `Q16.16` value.
    #[must_use]
    pub fn to_f64(self) -> [[f64; 3]; 3] {
        let scale = f64::from(SDF_ORIENTATION_ONE);
        self.columns
            .map(|column| column.map(|component| f64::from(component) / scale))
    }

    /// Checks the quantized basis for unit columns, orthogonality, and a
    /// positive determinant.
    pub fn validate(self) -> Result<(), SdfShapeError> {
        for (axis, column) in self.columns.iter().copied().enumerate() {
            let mut length = 0_i64;
            for component in column {
                let value = i64::from(component);
                length = length
                    .checked_add(value.saturating_mul(value))
                    .ok_or(SdfShapeError::DegenerateBasis)?;
            }
            let target = i64::from(SDF_ORIENTATION_ONE) * i64::from(SDF_ORIENTATION_ONE);
            if (length - target).abs() > LENGTH_TOLERANCE_Q32 {
                return Err(SdfShapeError::NonUnitBasis { axis: axis as u8 });
            }
        }
        for (first, second) in [(0_usize, 1_usize), (0, 2), (1, 2)] {
            let dot = dot_i64(self.columns[first], self.columns[second]);
            if dot.abs() > DOT_TOLERANCE_Q32 {
                return Err(SdfShapeError::NonOrthogonalBasis {
                    first: first as u8,
                    second: second as u8,
                });
            }
        }
        let determinant = determinant_i64(self.columns);
        let target = i64::from(SDF_ORIENTATION_ONE)
            * i64::from(SDF_ORIENTATION_ONE)
            * i64::from(SDF_ORIENTATION_ONE);
        if determinant <= 0 || (determinant - target).abs() > DETERMINANT_TOLERANCE_Q32 {
            return Err(SdfShapeError::DegenerateBasis);
        }
        Ok(())
    }

    /// Rotates a local-space millimetre offset into world-space millimetres.
    #[must_use]
    pub fn rotate(self, local_mm: [f64; 3]) -> [f64; 3] {
        let basis = self.to_f64();
        let mut world = [0.0_f64; 3];
        for (axis, basis_axis) in basis.iter().enumerate() {
            for (row, component) in basis_axis.iter().enumerate() {
                world[row] += component * local_mm[axis];
            }
        }
        world
    }

    /// Rotates a world-space millimetre offset back into the local frame.
    ///
    /// The basis is orthonormal, so the inverse is the transpose.
    #[must_use]
    pub fn inverse_rotate(self, world_mm: [f64; 3]) -> [f64; 3] {
        let basis = self.to_f64();
        let mut local = [0.0_f64; 3];
        for (axis, basis_axis) in basis.iter().enumerate() {
            let mut value = 0.0_f64;
            for (row, component) in basis_axis.iter().enumerate() {
                value += component * world_mm[row];
            }
            local[axis] = value;
        }
        local
    }
}

/// An integer-millimetre oriented box with a fixed-point orientation.
///
/// The centre is not stored: it is the live body position each tick, so the
/// shape descriptor stays immutable while the body moves.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfOrientedBox {
    half_extents_mm: [u32; 3],
    basis: SdfFixedBasis,
}

impl SdfOrientedBox {
    /// Creates a box, rejecting a zero or oversized half extent and a basis
    /// that is not a validated fixed-point rotation.
    pub fn new(half_extents_mm: [u32; 3], basis: SdfFixedBasis) -> Result<Self, SdfShapeError> {
        for (axis, &extent) in half_extents_mm.iter().enumerate() {
            if extent == 0 {
                return Err(SdfShapeError::ZeroHalfExtent { axis: axis as u8 });
            }
            if extent > SDF_MAX_HALF_EXTENT_MM {
                return Err(SdfShapeError::HalfExtentOutOfRange { axis: axis as u8 });
            }
        }
        basis.validate()?;
        Ok(Self {
            half_extents_mm,
            basis,
        })
    }

    /// Returns the six half extents in millimetres.
    #[must_use]
    pub const fn half_extents_mm(self) -> [u32; 3] {
        self.half_extents_mm
    }

    /// Returns the fixed-point orientation.
    #[must_use]
    pub const fn basis(self) -> SdfFixedBasis {
        self.basis
    }

    /// Returns the bounding radius, i.e. the half diagonal, in millimetres.
    #[must_use]
    pub fn bounding_radius_mm(self) -> f64 {
        let mut squared = 0.0_f64;
        for extent in self.half_extents_mm {
            let value = f64::from(extent);
            squared += value * value;
        }
        squared.sqrt()
    }

    /// Selects the box face whose outward direction is most aligned with
    /// `direction`.
    ///
    /// The result is `(local_axis, sign)` and is a pure function of the
    /// quantized basis and `direction`, with ties resolved toward the lowest
    /// axis and the positive sign, so two calls with the same pose agree.
    #[must_use]
    pub fn support_face(self, direction: [f64; 3]) -> (u8, i8) {
        let basis = self.basis.to_f64();
        let mut best_axis = 0_u8;
        let mut best_sign = 1_i8;
        let mut best = f64::NEG_INFINITY;
        for (axis, column) in basis.iter().enumerate() {
            let dot =
                column[0] * direction[0] + column[1] * direction[1] + column[2] * direction[2];
            let sign = if dot >= 0.0 { 1_i8 } else { -1_i8 };
            let magnitude = dot.abs();
            if magnitude > best {
                best = magnitude;
                best_axis = axis as u8;
                best_sign = sign;
            }
        }
        (best_axis, best_sign)
    }

    /// Returns the four corners of one support face as world-space offsets from
    /// the box centre, in millimetres.
    ///
    /// Corner order is fixed: `[(-,-), (-,+), (+,+), (+,-)]` over the two
    /// axes that are not the face normal. That order never depends on the pose,
    /// so a caller can use the array index as a stable contact feature.
    #[must_use]
    pub fn support_face_corners_mm(self, face_axis: u8, sign: i8) -> [[f64; 3]; 4] {
        let face_axis = usize::from(face_axis.min(2));
        let others = [(face_axis + 1) % 3, (face_axis + 2) % 3];
        let signs = [[-1_i8, -1_i8], [-1, 1], [1, 1], [1, -1]];
        let mut corners = [[0.0_f64; 3]; 4];
        for (corner, pair) in corners.iter_mut().zip(signs.iter()) {
            let mut local = [0.0_f64; 3];
            local[face_axis] = f64::from(sign) * f64::from(self.half_extents_mm[face_axis]);
            local[others[0]] = f64::from(pair[0]) * f64::from(self.half_extents_mm[others[0]]);
            local[others[1]] = f64::from(pair[1]) * f64::from(self.half_extents_mm[others[1]]);
            *corner = self.basis.rotate(local);
        }
        corners
    }
}

fn dot_i64(first: [i32; 3], second: [i32; 3]) -> i64 {
    let mut value = 0_i64;
    for axis in 0..3 {
        value += i64::from(first[axis]) * i64::from(second[axis]);
    }
    value
}

fn determinant_i64(columns: [[i32; 3]; 3]) -> i64 {
    let [x, y, z] = columns.map(|column| column.map(i64::from));
    x[0] * (y[1] * z[2] - y[2] * z[1]) - y[0] * (x[1] * z[2] - x[2] * z[1])
        + z[0] * (x[1] * y[2] - x[2] * y[1])
}
