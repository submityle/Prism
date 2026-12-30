//! Rigid-body orientation integration for the contact solver.
//!
//! The solver always expressed the *velocity* level of a contact as an angular
//! impulse (`r × j` through [`super::SdfContactCache::solve`]), so a resting box
//! received real angular velocity. Nothing ever turned that velocity into a
//! rotation, so an inclined body kept its authored orientation for the whole
//! simulation: it could slide, but it could never topple, roll, or settle onto a
//! face. This module closes that loop.
//!
//! Three operations are needed, and all three are total functions of their
//! arguments, so a tick stays a pure function of its input state:
//!
//! - [`integrate_orientation`] advances the orientation by the angular velocity
//!   of one tick, the rotational counterpart of `x += v * dt`.
//! - [`position_rotation`] turns the positional correction of one contact into
//!   the rotation that removes the residual overlap, so the position pass moves
//!   a body the same way the velocity pass already spins it.
//! - [`rotated`] is the shared exponential-map step both of them use.
//!
//! # Numeric layer
//!
//! The contact solver integrates linear velocity in `f32` and keeps its
//! remainder of the world in `f32` too, so the orientation lives in the same
//! layer instead of introducing a second one: the decision path of this crate is
//! the integer SDF field, and the rigid-body state is `f32` all the way down
//! (`Vec3`, `Quat`, `MassProperties`). Determinism within that layer comes from
//! the same properties the velocity integration already relies on: a fixed
//! iteration order over an ordered contact set, no threads, no clock, no
//! randomness, and no fast-math. Two runs of the same input therefore produce
//! bit-identical orientations, which [`rotated`] guarantees by using only
//! `+`, `*`, `sqrt`, and a single division.
//!
//! The fixed-point basis [`super::SdfFixedBasis`] is *authoring* state: it is a
//! `Q16.16` rotation matrix validated against a quantized orthonormality
//! tolerance, and it has no inverse to a quaternion. Using it here would quantize
//! a slow spin of `1e-4 rad/s` to a constant, so a resting stack could never
//! settle. The basis is derived *from* the quaternion this module maintains, not
//! the other way round, and the contact geometry that needs orthonormality
//! (`super::SdfOrientedBox`) keeps consuming it unchanged.
//!
//! # Stability
//!
//! Every step is bounded before it is applied:
//!
//! - a rotation whose norm is not finite, or a degenerate quaternion, leaves the
//!   orientation untouched;
//! - the exponential-map step is renormalized, so an accumulated orientation can
//!   never drift off the unit sphere in a way that would make the world inverse
//!   inertia non-symmetric;
//! - [`SdfOrientationConfig::max_position_angle_rad`] caps the angle of one
//!   positional rotation and [`SdfOrientationConfig::max_bodies`] caps the number
//!   of bodies one tick may turn, failing closed before the first write.

use glam::{Mat3, Quat, Vec3};

use super::SdfContactCacheError;

/// Largest rotation one position-pass correction may apply to one body, in radians.
///
/// The positional channel is a split impulse: it resolves the residual overlap of
/// the current tick without feeding the reaction back into the velocities. Its
/// rotational half must be bounded for the same reason the translational half is
/// bounded by `max_correction_speed_m_s`: one deep, badly-conditioned contact must
/// not be able to snap a body over in a single pass. `0.35 rad` (about 20°) is
/// large enough to stand a box up from a 15° lean in four rounds of a solve and
/// small enough that a spurious lever arm cannot throw a resting body.
pub const SDF_ORIENTATION_MAX_POSITION_ANGLE_RAD: f32 = 0.35;

/// Largest number of per-witness positional rotations one solve may apply.
///
/// The positional channel used to accumulate the rotation of every witness of a
/// body and turn the body once per round, so one body cost one write no matter
/// how many witnesses it had. It now turns the body at the witness it is
/// resolving, which is what makes the later witnesses of the same manifold see
/// the orientation the earlier ones produced. That is one write per *witness
/// side* instead of one per body, so the channel needs a cap of its own.
///
/// The bound is an upper limit and not a measurement: at most one rotation per
/// movable witness side per position round, i.e.
/// `matched_contacts * 2 * position_rounds`. It is checked before the wake pass
/// writes anything, so an over-budget tick leaves every pose bit-identical.
///
/// `1_048_576` admits the shipped resident contact limit of 65 536 contacts with
/// the shipped three position rounds (393 216 candidates) with room to spare,
/// which is the same relationship `max_work` has to the sweep count.
pub const SDF_ORIENTATION_MAX_POSITION_ROTATIONS: usize = 1_048_576;

/// Applies one rotation vector to `orientation` and renormalizes the result.
///
/// `rotation` is an axis-angle vector in the world frame, in radians, so the step
/// is the exponential map at first order, `q' = normalize(q + 0.5 * (ω, 0) ⊗ q)`.
/// The step is pre-multiplied because the angular velocity of a rigid body in
/// [`super::SdfContactCache`] is a world-frame vector; a body-frame velocity would
/// have to be post-multiplied.
///
/// The function is total: a non-finite or degenerate input returns `orientation`
/// unchanged, so a corrupted body state can never poison the whole pose. It is
/// also the single code path both the velocity integration and the positional
/// correction use, so the two can never disagree about what a rotation means.
#[must_use]
pub fn rotated(orientation: Quat, rotation: Vec3) -> Quat {
    if !orientation.is_finite() || !rotation.is_finite() {
        return orientation;
    }
    if rotation == Vec3::ZERO {
        return orientation;
    }
    let half = Quat::from_xyzw(0.5 * rotation.x, 0.5 * rotation.y, 0.5 * rotation.z, 0.0);
    let candidate = orientation + half * orientation;
    if !candidate.is_finite() {
        return orientation;
    }
    // `Quat::normalize` rather than a hand-rolled reciprocal square root: the two
    // differ in the last bit, and a vertical stack amplifies a last-bit difference
    // to millimetres over ten seconds (see the stack-stability module docs).
    let normalized = candidate.normalize();
    if !normalized.is_finite() {
        return orientation;
    }
    normalized
}

/// Advances `orientation` by `angular_velocity` for `dt` seconds.
///
/// This is the rotational counterpart of `position += velocity * dt`. A
/// non-finite or non-positive `dt`, a non-finite velocity, and a zero velocity all
/// return the orientation unchanged and allocate nothing, so a body at rest
/// accumulates no drift at all: the rotation is exactly zero, not "zero to within
/// rounding".
#[must_use]
pub fn integrate_orientation(orientation: Quat, angular_velocity: Vec3, dt: f32) -> Quat {
    if !dt.is_finite() || dt <= 0.0 {
        return orientation;
    }
    if !angular_velocity.is_finite() || angular_velocity == Vec3::ZERO {
        return orientation;
    }
    rotated(orientation, angular_velocity * dt)
}

/// Turns a positional correction into the rotation that removes the same overlap.
///
/// A contact whose witness sits at lever `r` from the centre of mass removes a
/// displacement `d` of that witness by the rotation `θ = I⁻¹ (r × d)`, which is
/// the rotational half of the split impulse. The result is clamped to
/// `max_angle` (see [`SDF_ORIENTATION_MAX_POSITION_ANGLE_RAD`]) so a single
/// contact can never over-rotate a body, and a non-finite or non-positive cap
/// disables the rotation instead of producing a NaN pose.
#[must_use]
pub fn raw_rotation(inverse_inertia: Mat3, lever: Vec3, displacement: Vec3) -> Vec3 {
    if !lever.is_finite() || !displacement.is_finite() {
        return Vec3::ZERO;
    }
    let rotation = inverse_inertia * lever.cross(displacement);
    if rotation.is_finite() {
        rotation
    } else {
        Vec3::ZERO
    }
}

/// [`raw_rotation`], shortened to `max_angle`.
///
/// The length of the vector is the angle, so the cap is a single scale factor.
#[must_use]
pub fn clamp_rotation(rotation: Vec3, max_angle: f32) -> Vec3 {
    if !rotation.is_finite() || !max_angle.is_finite() || max_angle <= 0.0 {
        return Vec3::ZERO;
    }
    let angle = rotation.length();
    if angle > max_angle {
        rotation * (max_angle / angle)
    } else {
        rotation
    }
}

/// [`raw_rotation`] scaled so it cannot move the witness further than `limit`.
///
/// An angle is unbounded evidence of a large rotational response: a body whose
/// inverse inertia dwarfs its inverse mass answers every millimetre of overlap
/// with radians of turn. A rigid body has one orientation for all the witnesses
/// of a manifold, so no single witness may claim more than its own share of the
/// overlap through rotation; the rest is left for the next pass.
#[must_use]
pub fn limit_rotation_displacement(rotation: Vec3, lever_length: f32, limit: f32) -> Vec3 {
    if !rotation.is_finite() || !lever_length.is_finite() || !limit.is_finite() {
        return Vec3::ZERO;
    }
    if lever_length <= 0.0 || limit <= 0.0 {
        return Vec3::ZERO;
    }
    let allowed = limit / lever_length;
    let angle = rotation.length();
    if angle > allowed {
        rotation * (allowed / angle)
    } else {
        rotation
    }
}

/// Rotation that moves one witness by `displacement`, capped at `max_angle`.
#[must_use]
pub fn position_rotation(
    inverse_inertia: Mat3,
    lever: Vec3,
    displacement: Vec3,
    max_angle: f32,
) -> Vec3 {
    clamp_rotation(
        raw_rotation(inverse_inertia, lever, displacement),
        max_angle,
    )
}

/// Orientation-integration settings of [`super::SdfContactCache::solve`].
///
/// The channel is a sub-structure of
/// [`super::SdfContactSolverConfig`] for the same reason the rolling channel is:
/// it owns a budget of its own, and a caller that does not care about rotation
/// keeps the shipped defaults without restating them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfOrientationConfig {
    /// Whether the solver turns bodies at all.
    ///
    /// `false` reproduces the v0.2.0 behaviour exactly: the velocity level still
    /// produces angular velocity, but the orientation never changes.
    pub enabled: bool,
    /// Whether the velocity level of the solve advances the orientation.
    ///
    /// This is the first half of the channel: every tick, each movable body with
    /// a solved contact turns by `omega * dt`. It is separate from
    /// [`Self::max_position_angle_rad`] (the second half, the rotational position
    /// correction) so an ablation can switch one half off and measure what the
    /// other contributes. With both halves off the pose is frozen, which is what
    /// [`Self::enabled`]` == false` already does; enabling this switch without the
    /// other one keeps a body from settling onto a face but lets the velocity
    /// level produce angular momentum, which is only useful as a control.
    pub velocity_integration: bool,
    /// Hard cap on the bodies one solve may rotate, checked before the first write.
    ///
    /// The solver integrates one orientation per *distinct movable body* that has a
    /// solved contact, not per contact, so this is a body budget and not a contact
    /// budget. An over-budget tick fails closed with
    /// [`SdfContactCacheError::OrientationBudgetExceeded`] and leaves every
    /// orientation untouched.
    pub max_bodies: usize,
    /// Largest angle one position-pass correction may apply, in radians.
    ///
    /// See [`SDF_ORIENTATION_MAX_POSITION_ANGLE_RAD`]. Zero disables the
    /// rotational half of the position pass while keeping the velocity-level
    /// integration, which is the configuration to use when a scene needs the
    /// position pass to stay a pure translation.
    pub max_position_angle_rad: f32,
    /// Hard cap on the per-witness positional rotations one solve may apply.
    ///
    /// The position pass turns a body at the witness it is resolving instead of
    /// batching the rotations of a whole manifold, so the number of rotations of
    /// one tick is the number of movable witness sides times the position
    /// rounds. That is a quantity the solver can compute from the contact set
    /// before it writes anything, so the cap fails closed exactly like
    /// [`Self::max_bodies`]: an over-budget tick leaves the world bit-identical.
    ///
    /// See [`SDF_ORIENTATION_MAX_POSITION_ROTATIONS`]. Zero is legal only while
    /// [`Self::max_position_angle_rad`] is zero, because a zero cap would
    /// otherwise reject every scene that has a single contact.
    pub max_position_rotations: usize,
}

impl SdfOrientationConfig {
    /// The v0.2.0 behaviour: orientations never change.
    pub const DISABLED: Self = Self {
        enabled: false,
        velocity_integration: false,
        max_bodies: 0,
        max_position_angle_rad: 0.0,
        max_position_rotations: 0,
    };

    /// The shipped configuration: rotation on, bounded by a body budget and an angle cap.
    pub const ENABLED: Self = Self {
        enabled: true,
        velocity_integration: true,
        max_bodies: 4096,
        max_position_angle_rad: SDF_ORIENTATION_MAX_POSITION_ANGLE_RAD,
        max_position_rotations: SDF_ORIENTATION_MAX_POSITION_ROTATIONS,
    };

    /// Creates a validated, enabled configuration.
    pub fn new(
        max_bodies: usize,
        max_position_angle_rad: f32,
    ) -> Result<Self, SdfContactCacheError> {
        let config = Self {
            enabled: true,
            velocity_integration: true,
            max_bodies,
            max_position_angle_rad,
            max_position_rotations: SDF_ORIENTATION_MAX_POSITION_ROTATIONS,
        };
        config.validate()?;
        Ok(config)
    }

    /// Replaces the per-witness positional-rotation cap.
    ///
    /// The value is validated when the solver runs, like every other field, so a
    /// cap of `0` on a rotating channel is rejected by [`Self::validate`] rather
    /// than here.
    #[must_use]
    pub const fn with_position_rotation_budget(mut self, max_position_rotations: usize) -> Self {
        self.max_position_rotations = max_position_rotations;
        self
    }

    /// Switches the velocity-level half of the channel on or off.
    ///
    /// The positional half keeps its own angle cap, so the two halves can be
    /// ablated independently for measurement. See
    /// [`Self::velocity_integration`].
    #[must_use]
    pub const fn with_velocity_integration(mut self, enabled: bool) -> Self {
        self.velocity_integration = enabled;
        self
    }

    /// Checks the budget and the angle cap; a disabled channel is always valid.
    pub fn validate(&self) -> Result<(), SdfContactCacheError> {
        if !self.enabled {
            return Ok(());
        }
        if self.max_bodies == 0 {
            return Err(SdfContactCacheError::InvalidSolverConfig {
                field: "orientation.max_bodies",
            });
        }
        if !self.max_position_angle_rad.is_finite() || self.max_position_angle_rad < 0.0 {
            return Err(SdfContactCacheError::InvalidSolverConfig {
                field: "orientation.max_position_angle_rad",
            });
        }
        // A zero cap is only meaningful while the rotational half of the position
        // pass is off; otherwise the first contact of any scene would be rejected.
        if self.max_position_angle_rad > 0.0 && self.max_position_rotations == 0 {
            return Err(SdfContactCacheError::InvalidSolverConfig {
                field: "orientation.max_position_rotations",
            });
        }
        Ok(())
    }
}

impl Default for SdfOrientationConfig {
    fn default() -> Self {
        Self::ENABLED
    }
}
