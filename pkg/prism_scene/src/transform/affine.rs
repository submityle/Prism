//! Fixed-point affine transforms for the scene transform hierarchy.
//!
//! An [`Affine3`] is a 3x4 matrix in Q16.16 fixed point: a 3x3 linear part plus a
//! millimetre translation, both `i64`. Composition and point mapping use integer
//! arithmetic only (`i128` accumulator, round half away from zero), so two runs
//! over the same inputs produce bitwise identical values on every platform — no
//! floating point enters the transform path.
//!
//! The representable range is deliberate and checked:
//!
//! - a basis coefficient is at most [`MAX_BASIS_Q16`] in magnitude, i.e. `±256`
//!   in real terms, which covers any scene-scale rotation or scale;
//! - a translation and a transformed point stay within
//!   [`MAX_COORD_MM`](crate::spatial_index::MAX_COORD_MM), the same millimetre
//!   range the spatial index accepts.
//!
//! Every constructor, [`Affine3::compose`] and [`Affine3::transform_point`]
//! returns `None` instead of wrapping when a result would leave that range, so an
//! out-of-range hierarchy is an explicit error rather than a silent coordinate
//! wrap.
//!
//! Rotation is offered exactly for quarter turns
//! ([`Affine3::from_quarter_turns`]): those basis entries are `0` or `±1`, so
//! rotating a box by 90° never rounds. Arbitrary angles are the caller's
//! business: pass a basis built from its own fixed-point sine/cosine table
//! through [`Affine3::new`].

use crate::spatial_index::{Aabb3, MAX_COORD_MM};

/// Number of fractional bits of a Q16.16 scalar.
pub const FIXED_FRACTION_BITS: u32 = 16;

/// The Q16.16 representation of `1.0`.
pub const FIXED_ONE: i64 = 1 << FIXED_FRACTION_BITS;

/// Largest legal basis coefficient in magnitude, i.e. `±256` in real terms.
pub const MAX_BASIS_Q16: i64 = 1 << 24;

/// The three axes a quarter-turn rotation can name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis3 {
    /// The x axis.
    X,
    /// The y axis.
    Y,
    /// The z axis.
    Z,
}

/// A 3x4 affine transform in Q16.16 fixed point.
///
/// The linear part is stored row-major (`basis[row][column]`), the translation is
/// in millimetres. `world = parent ∘ local` maps a local point `p` to
/// `basis * p + translation` in the parent's space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Affine3 {
    basis: [[i64; 3]; 3],
    translation: [i64; 3],
}

impl Affine3 {
    /// The identity transform.
    pub const IDENTITY: Self = Self {
        basis: [[FIXED_ONE, 0, 0], [0, FIXED_ONE, 0], [0, 0, FIXED_ONE]],
        translation: [0, 0, 0],
    };

    /// Builds a transform, rejecting a basis or translation outside the
    /// representable range.
    #[must_use]
    pub fn new(basis: [[i64; 3]; 3], translation: [i64; 3]) -> Option<Self> {
        let basis_ok = basis
            .iter()
            .flatten()
            .all(|&value| (-MAX_BASIS_Q16..=MAX_BASIS_Q16).contains(&value));
        if !basis_ok || !translation.iter().all(|&value| in_coord_range(value)) {
            return None;
        }
        Some(Self { basis, translation })
    }

    /// Builds a pure translation in millimetres.
    #[must_use]
    pub fn from_translation(translation: [i64; 3]) -> Option<Self> {
        Self::new(Self::IDENTITY.basis, translation)
    }

    /// Builds a diagonal scale, each factor in Q16.16.
    #[must_use]
    pub fn from_scale_q16(scale: [i64; 3]) -> Option<Self> {
        let basis = [[scale[0], 0, 0], [0, scale[1], 0], [0, 0, scale[2]]];
        Self::new(basis, [0, 0, 0])
    }

    /// Builds a rotation by `turns` quarter turns around `axis`.
    ///
    /// The basis entries are exactly `0` or `±1`, so this is the only rotation
    /// the transform path applies without rounding; the result is always in
    /// range and therefore not an `Option`.
    #[must_use]
    pub fn from_quarter_turns(axis: Axis3, turns: u32) -> Self {
        // One quarter turn as an exact 0/±1 matrix for each axis. Rotation by
        // `k` quarter turns is that matrix raised to `k`, and raising an
        // integral 0/±1 matrix to an integer power keeps it integral, so the
        // composition below is exact integer arithmetic with no rounding at all.
        let quarter = match axis {
            Axis3::X => [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
            Axis3::Y => [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
            Axis3::Z => [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
        };
        let mut integral = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
        for _ in 0..(turns % 4) {
            let mut product = [[0_i64; 3]; 3];
            for (row, product_row) in product.iter_mut().enumerate() {
                for (column, target) in product_row.iter_mut().enumerate() {
                    let mut sum = 0_i64;
                    for (value, quarter_row) in integral[row].iter().zip(quarter.iter()) {
                        sum += value * quarter_row[column];
                    }
                    *target = sum;
                }
            }
            integral = product;
        }
        let mut basis = [[0_i64; 3]; 3];
        for (row, basis_row) in basis.iter_mut().enumerate() {
            for (column, target) in basis_row.iter_mut().enumerate() {
                *target = integral[row][column] * FIXED_ONE;
            }
        }
        Self {
            basis,
            translation: [0, 0, 0],
        }
    }

    /// The linear part, row-major.
    #[must_use]
    pub fn basis(&self) -> [[i64; 3]; 3] {
        self.basis
    }

    /// The translation in millimetres.
    #[must_use]
    pub fn translation(&self) -> [i64; 3] {
        self.translation
    }

    /// Whether this is exactly the identity transform.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        *self == Self::IDENTITY
    }

    /// Composes `self ∘ child`, i.e. the transform that applies `child` first and
    /// then `self`.
    ///
    /// Returns `None` when a coefficient leaves the representable range.
    #[must_use]
    pub fn compose(&self, child: &Self) -> Option<Self> {
        let mut basis = [[0_i64; 3]; 3];
        for (row, parent_row) in self.basis.iter().enumerate() {
            for (column, target) in basis[row].iter_mut().enumerate() {
                let mut sum = 0_i128;
                for (parent_value, child_row) in parent_row.iter().zip(child.basis.iter()) {
                    sum += i128::from(*parent_value) * i128::from(child_row[column]);
                }
                *target = basis_coefficient(sum)?;
            }
        }
        let mut translation = [0_i64; 3];
        for (row, target) in translation.iter_mut().enumerate() {
            let mut sum = 0_i128;
            for (parent_value, child_value) in self.basis[row].iter().zip(child.translation.iter())
            {
                sum += i128::from(*parent_value) * i128::from(*child_value);
            }
            *target = coordinate(round_shift(sum) + i128::from(self.translation[row]))?;
        }
        Some(Self { basis, translation })
    }

    /// Maps one millimetre point through this transform.
    ///
    /// Returns `None` when the input or the result is outside the millimetre
    /// range.
    #[must_use]
    pub fn transform_point(&self, point: [i64; 3]) -> Option<[i64; 3]> {
        if !point.iter().all(|&value| in_coord_range(value)) {
            return None;
        }
        let mut result = [0_i64; 3];
        for (row, target) in result.iter_mut().enumerate() {
            let mut sum = 0_i128;
            for (value, point_value) in self.basis[row].iter().zip(point.iter()) {
                sum += i128::from(*value) * i128::from(*point_value);
            }
            *target = coordinate(round_shift(sum) + i128::from(self.translation[row]))?;
        }
        Some(result)
    }

    /// Maps an axis-aligned box through this transform, returning the box that
    /// contains all eight mapped corners.
    ///
    /// This is exact for any affine map: an affine image of a box is a
    /// parallelepiped whose axis-aligned hull is given by its corners. Returns
    /// `None` when any corner leaves the representable range.
    #[must_use]
    pub fn transform_aabb(&self, bounds: &Aabb3) -> Option<Aabb3> {
        let min = bounds.min();
        let max = bounds.max();
        let mut low = [i64::MAX; 3];
        let mut high = [i64::MIN; 3];
        for x in [min[0], max[0]] {
            for y in [min[1], max[1]] {
                for z in [min[2], max[2]] {
                    let corner = self.transform_point([x, y, z])?;
                    for ((low_value, high_value), value) in
                        low.iter_mut().zip(high.iter_mut()).zip(corner.iter())
                    {
                        *low_value = (*low_value).min(*value);
                        *high_value = (*high_value).max(*value);
                    }
                }
            }
        }
        Aabb3::new(low, high)
    }
}

impl Default for Affine3 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Whether `value` is an acceptable millimetre coordinate.
fn in_coord_range(value: i64) -> bool {
    (-MAX_COORD_MM..=MAX_COORD_MM).contains(&value)
}

/// Rounds a Q16.16 sum to an integer, half away from zero.
fn round_shift(sum: i128) -> i128 {
    const HALF: i128 = 1 << (FIXED_FRACTION_BITS - 1);
    if sum >= 0 {
        (sum + HALF) >> FIXED_FRACTION_BITS
    } else {
        -((-sum + HALF) >> FIXED_FRACTION_BITS)
    }
}

/// Converts a Q16.16 sum to a basis coefficient, rejecting an out-of-range one.
fn basis_coefficient(sum: i128) -> Option<i64> {
    let value = round_shift(sum);
    let limit = i128::from(MAX_BASIS_Q16);
    if (-limit..=limit).contains(&value) {
        i64::try_from(value).ok()
    } else {
        None
    }
}

/// Converts a millimetre sum to a coordinate, rejecting an out-of-range one.
fn coordinate(value: i128) -> Option<i64> {
    let limit = i128::from(MAX_COORD_MM);
    if (-limit..=limit).contains(&value) {
        i64::try_from(value).ok()
    } else {
        None
    }
}
