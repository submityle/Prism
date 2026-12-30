//! Fixed-point oriented capsule for the World SDF narrow phase.
//!
//! A capsule is a segment swept by a ball: the solid is every point within
//! `radius_mm` of the segment
//! `[centre - half_segment_mm * axis, centre + half_segment_mm * axis]`. The
//! module stores only the authoring values, exactly like
//! [`super::SdfOrientedBox`] stores half extents; the centre arrives with the
//! live body pose.
//!
//! - `half_segment_mm` is the half length of the segment along local `X`;
//! - `radius_mm` is the sweep radius;
//! - `basis` is the validated `Q16.16` [`SdfFixedBasis`] shared with the box,
//!   so a replayed pose reproduces the same integers field for field.
//!
//! # Units and error bounds
//!
//! Lengths are authored in millimetres and converted to integer micrometres on
//! use, so the geometry below never accumulates floating point drift over a
//! replay. Two quantisations bound the kernels that consume a capsule:
//!
//! - the placed centre lands on the micrometre grid, `<= 0.5 µm` per axis;
//! - the orientation is `Q16.16`, so a direction is exact to
//!   `1 / 65536 ≈ 1.53e-5` per component, `<= 1.33e-5 rad` in angle. Over a
//!   segment half length of `1 km` (the shape limit) that is `13.3 µm` of
//!   endpoint displacement, and at metre scale below `1 µm`.
//!
//! Both stay far below the `100 µm` contact tolerance
//! ([`super::SDF_PAIR_TOLERANCE_UM`]), and the `f64` arithmetic of a single
//! kernel evaluation adds less than `1 µm` at the `1 km` coordinate limit.
//!
//! # Degenerate authoring values
//!
//! Both radii may be zero on purpose, because the pair channel supports the
//! two limits of the shape and callers use them as explicit test geometry:
//!
//! - `half_segment_mm == 0` collapses the solid to the ball of `radius_mm`
//!   around the centre; the pair channel then behaves exactly like
//!   [`super::SdfPairSphere`] of the same radius;
//! - `radius_mm == 0` leaves the bare segment
//!   `[centre - half_segment_mm * axis, centre + half_segment_mm * axis]`,
//!   which is a lowered-dimension convex body: a kernel only reports a contact
//!   when the segment truly penetrates the other solid, so a merely touching
//!   segment produces no manifold instead of a zero-depth one;
//! - both zero is a single point and has no separating volume, so it is
//!   rejected rather than silently turned into a "contact at every tick".
//!
//! The fallback normal of a degenerate capsule is documented on
//! [`super::capsule_capsule_contacts`] and friends: the segment axis, then the
//! basis radial, then world `+X`.

use core::fmt;

use glam::Quat;

use super::{SdfFixedBasis, SdfShapeError, SDF_MAX_HALF_EXTENT_MM};

/// Local axis that carries the capsule segment: local `X`, index `0`.
pub const SDF_CAPSULE_AXIS: usize = 0;

/// Local axis that carries the first radial direction, used when a contact
/// normal has to fall back to a perpendicular of the segment.
pub(crate) const SDF_CAPSULE_RADIAL_AXIS: usize = 1;

/// Micrometres in one millimetre.
const UM_PER_MM: i64 = 1_000;

/// Rejection of a capsule's authoring values.
///
/// The variants are deliberately separate from [`SdfShapeError`]: the `From`
/// implementation maps each case onto the box-shaped error so the pair error
/// enum keeps its shape and does not grow a capsule-specific arm.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfCapsuleError {
    /// Half segment and radius were both zero, leaving a single point.
    ///
    /// One zero alone is admitted as the documented sphere or segment limit;
    /// two zeros leave a body with no volume whose separating-axis test would
    /// degenerate to "touching at one point", which is not a useful contact.
    DegenerateCapsule,
    /// The half segment exceeds [`SDF_MAX_HALF_EXTENT_MM`].
    HalfSegmentOutOfRange {
        /// Requested half segment, in millimetres.
        half_segment_mm: u32,
        /// Admitted maximum, in millimetres.
        limit_mm: u32,
    },
    /// The radius exceeds [`SDF_MAX_HALF_EXTENT_MM`].
    RadiusOutOfRange {
        /// Requested radius, in millimetres.
        radius_mm: u32,
        /// Admitted maximum, in millimetres.
        limit_mm: u32,
    },
    /// The orientation basis was rejected by [`SdfFixedBasis::validate`].
    Basis(SdfShapeError),
}

impl fmt::Display for SdfCapsuleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "SDF capsule error: {self:?}")
    }
}

impl std::error::Error for SdfCapsuleError {}

impl From<SdfCapsuleError> for SdfShapeError {
    fn from(error: SdfCapsuleError) -> Self {
        match error {
            SdfCapsuleError::DegenerateCapsule => Self::ZeroHalfExtent { axis: 0 },
            SdfCapsuleError::HalfSegmentOutOfRange { .. } => Self::HalfExtentOutOfRange {
                axis: SDF_CAPSULE_AXIS as u8,
            },
            SdfCapsuleError::RadiusOutOfRange { .. } => Self::HalfExtentOutOfRange {
                axis: SDF_CAPSULE_RADIAL_AXIS as u8,
            },
            SdfCapsuleError::Basis(error) => error,
        }
    }
}

/// Immutable capsule description in the body frame.
///
/// The solid is the Minkowski sum of the segment
/// `[-half_segment_mm, half_segment_mm]` on local `X` and a ball of
/// `radius_mm`, so the shape is symmetric under a sign flip of the segment and
/// the two cap centres are the segment endpoints.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfOrientedCapsule {
    half_segment_mm: u32,
    radius_mm: u32,
    basis: SdfFixedBasis,
}

impl SdfOrientedCapsule {
    /// Builds a capsule from its authoring values.
    ///
    /// # Errors
    ///
    /// Returns [`SdfCapsuleError::DegenerateCapsule`] when both lengths are
    /// zero, [`SdfCapsuleError::HalfSegmentOutOfRange`] or
    /// [`SdfCapsuleError::RadiusOutOfRange`] above the shape limit, and the
    /// basis variant of [`SdfFixedBasis::validate`] for a bad orientation.
    ///
    /// A single zero is admitted: see the module section on degenerate
    /// authoring values.
    pub fn new(
        half_segment_mm: u32,
        radius_mm: u32,
        basis: SdfFixedBasis,
    ) -> Result<Self, SdfCapsuleError> {
        if half_segment_mm == 0 && radius_mm == 0 {
            return Err(SdfCapsuleError::DegenerateCapsule);
        }
        if half_segment_mm > SDF_MAX_HALF_EXTENT_MM {
            return Err(SdfCapsuleError::HalfSegmentOutOfRange {
                half_segment_mm,
                limit_mm: SDF_MAX_HALF_EXTENT_MM,
            });
        }
        if radius_mm > SDF_MAX_HALF_EXTENT_MM {
            return Err(SdfCapsuleError::RadiusOutOfRange {
                radius_mm,
                limit_mm: SDF_MAX_HALF_EXTENT_MM,
            });
        }
        basis.validate().map_err(SdfCapsuleError::Basis)?;
        Ok(Self {
            half_segment_mm,
            radius_mm,
            basis,
        })
    }

    /// Builds a capsule from a rotation quaternion.
    ///
    /// # Errors
    ///
    /// Returns [`SdfCapsuleError::Basis`] for a non-finite, non-unit or
    /// unquantisable orientation, plus the value errors of [`Self::new`].
    pub fn from_quat(
        half_segment_mm: u32,
        radius_mm: u32,
        orientation: Quat,
    ) -> Result<Self, SdfCapsuleError> {
        let basis = SdfFixedBasis::from_quat(orientation).map_err(SdfCapsuleError::Basis)?;
        Self::new(half_segment_mm, radius_mm, basis)
    }

    /// Half length of the segment along local `X`, in millimetres.
    #[must_use]
    pub const fn half_segment_mm(&self) -> u32 {
        self.half_segment_mm
    }

    /// Sweep radius, in millimetres.
    #[must_use]
    pub const fn radius_mm(&self) -> u32 {
        self.radius_mm
    }

    /// Orientation columns as the shared `Q16.16` basis.
    #[must_use]
    pub const fn basis(&self) -> SdfFixedBasis {
        self.basis
    }

    /// Half length of the segment in integer micrometres.
    #[must_use]
    pub const fn half_segment_um(&self) -> i64 {
        self.half_segment_mm as i64 * UM_PER_MM
    }

    /// Sweep radius in integer micrometres.
    #[must_use]
    pub const fn radius_um(&self) -> i64 {
        self.radius_mm as i64 * UM_PER_MM
    }

    /// Unit direction of the segment in the body frame, as `f64`.
    #[must_use]
    pub fn axis_f64(&self) -> [f64; 3] {
        column_f64(&self.basis, SDF_CAPSULE_AXIS)
    }

    /// Unit direction perpendicular to the segment in the body frame, as
    /// `f64`.
    ///
    /// This is the basis column used whenever a contact normal has to be
    /// invented for a degenerate overlap: the basis is orthonormal by
    /// construction, so the fallback is always perpendicular to the segment.
    #[must_use]
    pub fn radial_f64(&self) -> [f64; 3] {
        column_f64(&self.basis, SDF_CAPSULE_RADIAL_AXIS)
    }

    /// Radius of the ball centred on the capsule centre that contains the
    /// whole solid, in millimetres.
    #[must_use]
    pub fn bounding_radius_mm(&self) -> f64 {
        f64::from(self.half_segment_mm) + f64::from(self.radius_mm)
    }

    /// Whether the segment collapsed and the body is a ball of `radius_mm`.
    #[must_use]
    pub const fn degenerates_to_sphere(&self) -> bool {
        self.half_segment_mm == 0
    }

    /// Whether the radius collapsed and the body is the bare segment.
    #[must_use]
    pub const fn degenerates_to_segment(&self) -> bool {
        self.radius_mm == 0
    }
}

/// Column `axis` of a basis as an `f64` vector.
fn column_f64(basis: &SdfFixedBasis, axis: usize) -> [f64; 3] {
    let column = basis.columns()[axis % 3];
    let one = f64::from(super::SDF_ORIENTATION_ONE);
    [
        f64::from(column[0]) / one,
        f64::from(column[1]) / one,
        f64::from(column[2]) / one,
    ]
}

/// Closest approach between a segment and an axis-aligned box in one frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SegmentBoxClosest {
    /// Parameter of the closest segment point, in `[-half_segment, half_segment]`.
    pub(crate) parameter: f64,
    /// Distance from that segment point to the box; `0` when the segment
    /// enters the box.
    pub(crate) distance: f64,
}

/// Closest approach between a segment and an axis-aligned box, without
/// iteration.
///
/// `center` is the segment midpoint in the box frame, `axis` its unit
/// direction, `half_segment` its half length and `half_extents` the box half
/// extents; all four use the same linear unit (the kernels pass micrometres).
///
/// The squared distance is convex and piecewise quadratic: each coordinate
/// contributes `max(|p_k(t)| - h_k, 0)^2`. The six slab crossings split
/// `[-half_segment, half_segment]` into at most seven intervals on which the
/// set of *outside* axes is constant, and on such an interval the minimiser is
/// the closed form `t = -b / a` clamped to the interval. That makes the result
/// exact up to `f64` rounding: no golden section, no fixed iteration count, no
/// tolerance that could make a replay depend on the step size.
///
/// Ties keep the smallest `t` and the earliest interval, so a flat minimum
/// (a segment lying parallel to a face) always resolves to the same witness.
///
/// When the segment misses the box, `distance` is the true minimum and
/// `parameter` locates the closest segment point; when the segment intersects
/// the box, `distance` is exactly zero and the parameter is the first crossing
/// interval, which the callers only use to prove the intersection.
pub(crate) fn segment_box_closest(
    center: [f64; 3],
    axis: [f64; 3],
    half_segment: f64,
    half_extents: [f64; 3],
) -> SegmentBoxClosest {
    let mut breaks = [0.0f64; 8];
    breaks[0] = -half_segment;
    breaks[1] = half_segment;
    let mut count = 2usize;
    for axis_index in 0..3 {
        if axis[axis_index] == 0.0 {
            continue;
        }
        for sign in [-1.0f64, 1.0] {
            let crossing =
                (sign * half_extents[axis_index] - center[axis_index]) / axis[axis_index];
            if crossing > -half_segment && crossing < half_segment && count < breaks.len() {
                breaks[count] = crossing;
                count += 1;
            }
        }
    }
    breaks[..count].sort_by(f64::total_cmp);
    let mut best = SegmentBoxClosest {
        parameter: -half_segment,
        distance: f64::INFINITY,
    };
    let mut start = 0usize;
    while start + 1 < count {
        let lower = breaks[start];
        let upper = breaks[start + 1];
        let middle = 0.5 * (lower + upper);
        let mut curvature = 0.0f64;
        let mut gradient = 0.0f64;
        let mut outside = false;
        for axis_index in 0..3 {
            let value = center[axis_index] + middle * axis[axis_index];
            let sign = if value > half_extents[axis_index] {
                1.0
            } else if value < -half_extents[axis_index] {
                -1.0
            } else {
                0.0
            };
            if sign == 0.0 {
                continue;
            }
            outside = true;
            let excess = sign * center[axis_index] - half_extents[axis_index];
            curvature += axis[axis_index] * axis[axis_index];
            gradient += excess * sign * axis[axis_index];
        }
        let parameter = if !outside || curvature <= 0.0 {
            lower
        } else {
            (-gradient / curvature).clamp(lower, upper)
        };
        let distance = segment_box_distance(center, axis, parameter, half_extents);
        if distance < best.distance || (distance == best.distance && parameter < best.parameter) {
            best = SegmentBoxClosest {
                parameter,
                distance,
            };
        }
        start += 1;
    }
    best
}

/// Distance from the segment point at `parameter` to the axis-aligned box.
pub(crate) fn segment_box_distance(
    center: [f64; 3],
    axis: [f64; 3],
    parameter: f64,
    half_extents: [f64; 3],
) -> f64 {
    let mut squared = 0.0f64;
    for axis_index in 0..3 {
        let coordinate = center[axis_index] + parameter * axis[axis_index];
        let outside = (coordinate.abs() - half_extents[axis_index]).max(0.0);
        squared += outside * outside;
    }
    squared.sqrt()
}
