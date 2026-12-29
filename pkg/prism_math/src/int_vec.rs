//! Integer vectors used for grid, pixel, and voxel coordinates.

use core::ops::{Add, AddAssign, Index, IndexMut, Sub, SubAssign};

/// A 2-component signed integer vector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[repr(C)]
pub struct IVec2 {
    /// X component.
    pub x: i32,
    /// Y component.
    pub y: i32,
}

/// A 3-component signed integer vector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[repr(C)]
pub struct IVec3 {
    /// X component.
    pub x: i32,
    /// Y component.
    pub y: i32,
    /// Z component.
    pub z: i32,
}

/// A 2-component unsigned integer vector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[repr(C)]
pub struct UVec2 {
    /// X component.
    pub x: u32,
    /// Y component.
    pub y: u32,
}

/// A 3-component unsigned integer vector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[repr(C)]
pub struct UVec3 {
    /// X component.
    pub x: u32,
    /// Y component.
    pub y: u32,
    /// Z component.
    pub z: u32,
}

macro_rules! impl_int_vec {
    ($type:ident, $scalar:ty, $n:literal, $($field:ident),+ $(,)?) => {
        impl $type {
            /// All-zero vector.
            pub const ZERO: Self = Self { $($field: 0),+ };
            /// All-one vector.
            pub const ONE: Self = Self { $($field: 1),+ };

            /// Creates a vector from its components.
            #[inline]
            pub const fn new($($field: $scalar),+) -> Self { Self { $($field),+ } }

            /// Broadcasts `value` to every component.
            #[inline]
            pub const fn splat(value: $scalar) -> Self { Self { $($field: value),+ } }

            /// Returns the components in field order.
            #[inline]
            pub const fn to_array(self) -> [$scalar; $n] { [$(self.$field),+] }

            /// Creates a vector from components in field order.
            #[inline]
            pub const fn from_array(values: [$scalar; $n]) -> Self {
                let mut i = 0;
                $(let $field = { let value = values[i]; i += 1; value };)+
                let _ = i;
                Self { $($field),+ }
            }
        }

        impl From<[$scalar; $n]> for $type {
            #[inline]
            fn from(value: [$scalar; $n]) -> Self { Self::from_array(value) }
        }

        impl From<$type> for [$scalar; $n] {
            #[inline]
            fn from(value: $type) -> Self { value.to_array() }
        }

    };
}

// Index implementations are written explicitly to keep the public layout and
// out-of-range behaviour straightforward and independent of macro tricks.
macro_rules! impl_index2 {
    ($type:ident, $scalar:ty) => {
        impl Index<usize> for $type {
            type Output = $scalar;
            #[inline]
            fn index(&self, index: usize) -> &Self::Output {
                match index {
                    0 => &self.x,
                    1 => &self.y,
                    _ => panic!("vector index out of bounds"),
                }
            }
        }
        impl IndexMut<usize> for $type {
            #[inline]
            fn index_mut(&mut self, index: usize) -> &mut Self::Output {
                match index {
                    0 => &mut self.x,
                    1 => &mut self.y,
                    _ => panic!("vector index out of bounds"),
                }
            }
        }
    };
}
macro_rules! impl_index3 {
    ($type:ident, $scalar:ty) => {
        impl Index<usize> for $type {
            type Output = $scalar;
            #[inline]
            fn index(&self, index: usize) -> &Self::Output {
                match index {
                    0 => &self.x,
                    1 => &self.y,
                    2 => &self.z,
                    _ => panic!("vector index out of bounds"),
                }
            }
        }
        impl IndexMut<usize> for $type {
            #[inline]
            fn index_mut(&mut self, index: usize) -> &mut Self::Output {
                match index {
                    0 => &mut self.x,
                    1 => &mut self.y,
                    2 => &mut self.z,
                    _ => panic!("vector index out of bounds"),
                }
            }
        }
    };
}

macro_rules! impl_ops2 {
    ($type:ident, $scalar:ty) => {
        impl Add for $type {
            type Output = Self;
            #[inline]
            fn add(self, r: Self) -> Self {
                Self::new(self.x + r.x, self.y + r.y)
            }
        }
        impl Sub for $type {
            type Output = Self;
            #[inline]
            fn sub(self, r: Self) -> Self {
                Self::new(self.x - r.x, self.y - r.y)
            }
        }
        impl AddAssign for $type {
            #[inline]
            fn add_assign(&mut self, r: Self) {
                self.x += r.x;
                self.y += r.y;
            }
        }
        impl SubAssign for $type {
            #[inline]
            fn sub_assign(&mut self, r: Self) {
                self.x -= r.x;
                self.y -= r.y;
            }
        }
        impl_index2!($type, $scalar);
    };
}
macro_rules! impl_ops3 {
    ($type:ident, $scalar:ty) => {
        impl Add for $type {
            type Output = Self;
            #[inline]
            fn add(self, r: Self) -> Self {
                Self::new(self.x + r.x, self.y + r.y, self.z + r.z)
            }
        }
        impl Sub for $type {
            type Output = Self;
            #[inline]
            fn sub(self, r: Self) -> Self {
                Self::new(self.x - r.x, self.y - r.y, self.z - r.z)
            }
        }
        impl AddAssign for $type {
            #[inline]
            fn add_assign(&mut self, r: Self) {
                self.x += r.x;
                self.y += r.y;
                self.z += r.z;
            }
        }
        impl SubAssign for $type {
            #[inline]
            fn sub_assign(&mut self, r: Self) {
                self.x -= r.x;
                self.y -= r.y;
                self.z -= r.z;
            }
        }
        impl_index3!($type, $scalar);
    };
}

impl_int_vec!(IVec2, i32, 2, x, y);
impl_int_vec!(IVec3, i32, 3, x, y, z);
impl_int_vec!(UVec2, u32, 2, x, y);
impl_int_vec!(UVec3, u32, 3, x, y, z);
impl_ops2!(IVec2, i32);
impl_ops3!(IVec3, i32);
impl_ops2!(UVec2, u32);
impl_ops3!(UVec3, u32);

impl IVec2 {
    /// Converts components to `f32` without changing their numeric values when representable.
    #[inline]
    pub const fn as_vec2(self) -> crate::Vec2 {
        crate::Vec2::new(self.x as f32, self.y as f32)
    }
}

impl IVec3 {
    /// Converts components to `f32` without changing their numeric values when representable.
    #[inline]
    pub const fn as_vec3(self) -> crate::Vec3 {
        crate::Vec3::new(self.x as f32, self.y as f32, self.z as f32)
    }
}

impl UVec2 {
    /// Converts components to `f32` without changing their numeric values when representable.
    #[inline]
    pub const fn as_vec2(self) -> crate::Vec2 {
        crate::Vec2::new(self.x as f32, self.y as f32)
    }
}

impl UVec2 {
    /// Component-wise minimum.
    #[inline]
    pub const fn min(self, rhs: Self) -> Self {
        Self::new(
            if self.x < rhs.x { self.x } else { rhs.x },
            if self.y < rhs.y { self.y } else { rhs.y },
        )
    }
    /// Component-wise maximum.
    #[inline]
    pub const fn max(self, rhs: Self) -> Self {
        Self::new(
            if self.x > rhs.x { self.x } else { rhs.x },
            if self.y > rhs.y { self.y } else { rhs.y },
        )
    }
}

impl UVec3 {
    /// Converts components to `f32` without changing their numeric values when representable.
    #[inline]
    pub const fn as_vec3(self) -> crate::Vec3 {
        crate::Vec3::new(self.x as f32, self.y as f32, self.z as f32)
    }

    /// Component-wise minimum.
    #[inline]
    pub const fn min(self, rhs: Self) -> Self {
        Self::new(
            if self.x < rhs.x { self.x } else { rhs.x },
            if self.y < rhs.y { self.y } else { rhs.y },
            if self.z < rhs.z { self.z } else { rhs.z },
        )
    }
    /// Component-wise maximum.
    #[inline]
    pub const fn max(self, rhs: Self) -> Self {
        Self::new(
            if self.x > rhs.x { self.x } else { rhs.x },
            if self.y > rhs.y { self.y } else { rhs.y },
            if self.z > rhs.z { self.z } else { rhs.z },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet, HashSet};

    #[test]
    fn integer_vectors_construct_convert_compare_and_hash() {
        let signed = IVec2::from_array([-4, 7]);
        assert_eq!(signed, IVec2::new(-4, 7));
        assert_eq!(signed.to_array(), [-4, 7]);
        assert_eq!(signed.as_vec2(), crate::Vec2::new(-4.0, 7.0));
        assert_eq!(IVec2::ZERO, IVec2::splat(0));
        let mut ordered = BTreeSet::new();
        ordered.insert(IVec2::new(2, 0));
        ordered.insert(IVec2::new(1, 9));
        assert_eq!(
            ordered.iter().copied().collect::<Vec<_>>(),
            [IVec2::new(1, 9), IVec2::new(2, 0)]
        );
        let mut hashed = HashSet::new();
        hashed.insert(UVec3::new(1, 2, 3));
        assert!(hashed.contains(&UVec3::from([1, 2, 3])));
        let mut map = BTreeMap::new();
        map.insert(IVec3::new(1, 2, 3), 9);
        assert_eq!(map.get(&IVec3::new(1, 2, 3)), Some(&9));
    }

    #[test]
    fn integer_vector_arithmetic_and_component_extrema() {
        assert_eq!(IVec2::new(4, -2) - IVec2::splat(1), IVec2::new(3, -3));
        assert_eq!(IVec3::ONE + IVec3::new(2, 3, 4), IVec3::new(3, 4, 5));
        assert_eq!(
            UVec3::new(3, 8, 1).max(UVec3::splat(2)),
            UVec3::new(3, 8, 2)
        );
        assert_eq!(UVec2::new(3, 8).min(UVec2::splat(4)), UVec2::new(3, 4));
    }

    #[test]
    fn vector_compatibility_conversions_and_deterministic_floor() {
        assert_eq!(
            crate::Vec2::new(-1.2, 2.9).floor(),
            crate::Vec2::new(-2.0, 2.0)
        );
        assert_eq!(
            crate::Vec3::new(1.9, -2.1, 0.0).floor(),
            crate::Vec3::new(1.0, -3.0, 0.0)
        );
        assert_eq!(crate::Vec2::new(-1.9, 2.9).as_ivec2(), IVec2::new(-1, 2));
        assert_eq!(IVec2::new(-3, 4).as_vec2(), crate::Vec2::new(-3.0, 4.0));
        assert_eq!(
            IVec3::new(-3, 4, 5).as_vec3(),
            crate::Vec3::new(-3.0, 4.0, 5.0)
        );
        assert_eq!(UVec2::new(3, 4).as_vec2(), crate::Vec2::new(3.0, 4.0));
        assert_eq!(
            UVec3::new(3, 4, 5).as_vec3(),
            crate::Vec3::new(3.0, 4.0, 5.0)
        );
        assert_eq!(
            crate::Vec3::from([1.0, 2.0, 3.0]),
            crate::Vec3::new(1.0, 2.0, 3.0)
        );
    }

    #[test]
    fn mat4_row_column_and_column_major_array_round_trip() {
        let values = [
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
        ];
        let matrix = crate::Mat4::from_cols_array(&values);
        assert_eq!(matrix.to_cols_array(), values);
        assert_eq!(matrix.row(2), crate::Vec4::new(2.0, 6.0, 10.0, 14.0));
        assert_eq!(matrix.col(1), crate::Vec4::new(4.0, 5.0, 6.0, 7.0));
    }
}
