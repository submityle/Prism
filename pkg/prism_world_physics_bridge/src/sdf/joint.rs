//! Rigid-body joints for the SDF bridge, solved as an integer channel.
//!
//! # Scope and isolation
//!
//! A joint is a kinematic link between two bodies: it removes degrees of
//! freedom, it does not generate contact manifolds. This module therefore keeps
//! its own [`SdfJointChannel`], its own keys, its own impulse cache, and its own
//! work budget. It never pushes rows into the contact stream and it never spends
//! the contact work budget. [`SdfContactCache`](super::SdfContactCache) drives the
//! channel as a **parallel** pass: joint rows are evaluated once per velocity
//! iteration and once per position round, after the contact rows of the same
//! iteration, so a joint always has the last word on the degrees of freedom it
//! owns.
//!
//! # Numeric layer
//!
//! Every geometric decision is integer. Anchors are authored in millimetres and
//! stored in micrometres ([`SdfJointAnchor`]); world anchors are reconstructed in
//! **nanometres** by rotating the local anchor with the body's quantized
//! [`SdfFixedBasis`] and adding the quantized body position, with `i128`
//! intermediates. Joint errors, slops, correction steps, angular limits
//! (milli-degrees, converted to Q16.16 thresholds by [`sin_cos_milli_degrees`])
//! and linear limits (micrometres) are all integers, and so is every number
//! reported by [`SdfJointSolveReport`]. The angular limit test never calls
//! `acos` or `atan2`: it compares the signed sine of `angle - limit` against
//! zero.
//!
//! The impulse response stays in the `f32` mass and velocity representation the
//! rest of this crate already solves in: [`MassProperties`] is `f32`, and a joint
//! row computes its effective mass from those values exactly like a contact row
//! does. That boundary is deliberate and is the only place where a joint touches
//! floating point. There is no clock, no randomness, and no hash iteration
//! anywhere in the channel; every ordered container is a sorted `Vec` keyed by
//! [`SdfJointKey`], which orders by `(index, generation)` and never by an entity
//! id.
//!
//! # One solve per tick
//!
//! `set_joints` publishes the joint set for the tick, the velocity and position
//! passes run inside the host solver loop, and `end_tick` ages the impulse cache.
//! A joint that is missing from the next `set_joints` keeps its cached impulse
//! for `ttl_ticks` ticks, so a re-added joint warm starts instead of restarting,
//! but a missing joint is **not** solved while it is missing: it is retained, not
//! active.
//!
//! # Budgets are fail-closed
//!
//! Registration validates the whole set before anything is stored, and the solve
//! preflight plans every row, checks the joint work budget, and verifies that the
//! bodies exist and hold finite, quantizable poses **before** the first impulse
//! is applied. A rejected registration or a rejected solve leaves the channel and
//! the world unchanged.

use core::cmp::Ordering;
use core::fmt;

use glam::{Mat3, Quat, Vec3};
use prism_physics_core::{BodyHandle, MassProperties, PhysicsWorld};

use super::orientation::rotated;
use super::oriented_shape::{SdfFixedBasis, SDF_ORIENTATION_ONE};

/// Nanometres in one millimetre.
pub const SDF_JOINT_NM_PER_MM: i64 = 1_000_000;
/// Nanometres in one micrometre.
pub const SDF_JOINT_NM_PER_UM: i64 = 1_000;
/// Nanometres in one metre.
pub const SDF_JOINT_NM_PER_M: i64 = 1_000_000_000;
/// Nanoseconds in one second.
pub const SDF_JOINT_NS_PER_S: i64 = 1_000_000_000;
/// Fixed-point one for a Q16.16 angle.
pub const SDF_JOINT_Q16_ONE: i64 = SDF_ORIENTATION_ONE as i64;
/// Milli-degrees in one full turn.
pub const SDF_JOINT_MILLI_DEGREES_PER_TURN: i32 = 360_000;
/// Largest accepted anchor component magnitude, in micrometres (1000 m).
pub const SDF_JOINT_MAX_ABS_ANCHOR_UM: i64 = 1_000_000_000;
/// Largest accepted world coordinate magnitude, in nanometres (1000 km).
pub const SDF_JOINT_MAX_ABS_COORD_NM: i64 = 1_000_000_000_000_000;
/// Largest accepted linear limit magnitude, in micrometres (1000 m).
pub const SDF_JOINT_MAX_ABS_LINEAR_LIMIT_UM: i64 = 1_000_000_000;
/// Largest accepted angular limit magnitude, in milli-degrees.
pub const SDF_JOINT_MAX_ABS_ANGULAR_LIMIT_MD: i32 = 360_000;
/// Largest accepted time step, in nanoseconds (one second).
pub const SDF_JOINT_MAX_DT_NS: i64 = 1_000_000_000;
/// Work charged per active joint per tick.
pub const SDF_JOINT_WORK_PER_JOINT: u64 = 4;
/// Work charged per row per velocity iteration.
pub const SDF_JOINT_WORK_PER_ROW: u64 = 2;
/// Work charged per row per position round.
pub const SDF_JOINT_WORK_PER_POSITION_ROW: u64 = 1;
/// Impulse change below which a velocity sweep counts as converged, in N·s.
pub const SDF_JOINT_IMPULSE_TOLERANCE: f32 = 1.0e-5;
/// Default number of resident joints.
pub const SDF_JOINT_DEFAULT_MAX_JOINTS: usize = 512;
/// Largest accepted warm-start retention window, in ticks.
pub const SDF_JOINT_MAX_TTL_TICKS: u32 = 64;
/// Scaling factor of the internal trigonometric helper.
const SDF_JOINT_TRIG_SCALE: i128 = 1_000_000_000;
/// `pi` scaled by [`SDF_JOINT_TRIG_SCALE`].
const SDF_JOINT_PI_SCALED: i128 = 3_141_592_654;
/// `pi / 2` scaled by [`SDF_JOINT_TRIG_SCALE`].
const SDF_JOINT_HALF_PI_SCALED: i128 = 1_570_796_327;

/// Returns `(cos, sin)` of `milli_degrees`, both in Q16.16.
///
/// This is the integer threshold table behind [`SdfAngularLimit`]. The series is
/// evaluated to eleven terms in `i128` at a scale of `1e-9`, which keeps the
/// result within one Q16.16 count of the exact value, and the quadrant folding is
/// exact integer arithmetic, so two hosts agree bit for bit.
#[must_use]
pub fn sin_cos_milli_degrees(milli_degrees: i32) -> (i64, i64) {
    let mut milli = i128::from(milli_degrees) % i128::from(SDF_JOINT_MILLI_DEGREES_PER_TURN);
    if milli < 0 {
        milli += i128::from(SDF_JOINT_MILLI_DEGREES_PER_TURN);
    }
    let radians = milli * SDF_JOINT_PI_SCALED / 180_000;
    let quadrant = radians / SDF_JOINT_HALF_PI_SCALED;
    let remainder = radians - quadrant * SDF_JOINT_HALF_PI_SCALED;
    let sine = sin_scaled(remainder);
    let cosine = cos_scaled(remainder);
    let (cosine, sine) = match quadrant {
        0 => (cosine, sine),
        1 => (-sine, cosine),
        2 => (-cosine, -sine),
        _ => (sine, -cosine),
    };
    (scaled_to_q16(cosine), scaled_to_q16(sine))
}

fn sin_scaled(x: i128) -> i128 {
    let squared = x * x / SDF_JOINT_TRIG_SCALE;
    let mut sum = SDF_JOINT_TRIG_SCALE;
    let mut term = 5_i128;
    while term >= 1 {
        let denominator = (2 * term) * (2 * term + 1);
        sum = SDF_JOINT_TRIG_SCALE - squared * sum / (SDF_JOINT_TRIG_SCALE * denominator);
        term -= 1;
    }
    x * sum / SDF_JOINT_TRIG_SCALE
}

fn cos_scaled(x: i128) -> i128 {
    let squared = x * x / SDF_JOINT_TRIG_SCALE;
    let mut sum = SDF_JOINT_TRIG_SCALE;
    let mut term = 5_i128;
    while term >= 1 {
        let denominator = (2 * term - 1) * (2 * term);
        sum = SDF_JOINT_TRIG_SCALE - squared * sum / (SDF_JOINT_TRIG_SCALE * denominator);
        term -= 1;
    }
    sum
}

fn scaled_to_q16(value: i128) -> i64 {
    i64::try_from(value * i128::from(SDF_JOINT_Q16_ONE) / SDF_JOINT_TRIG_SCALE).unwrap_or(0)
}

/// An anchor in body-local space, authored in millimetres.
///
/// The anchor is stored in micrometres, so a millimetre-authored joint keeps
/// exactly the precision that was written down and the nanometre world transform
/// stays an exact multiply instead of a rounding step.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SdfJointAnchor {
    micrometres: [i64; 3],
}

impl SdfJointAnchor {
    /// The body origin.
    pub const ZERO: Self = Self {
        micrometres: [0; 3],
    };

    /// Builds an anchor from micrometres.
    #[must_use]
    pub const fn from_micrometres(micrometres: [i64; 3]) -> Self {
        Self { micrometres }
    }

    /// Builds an anchor from millimetres, the authoring unit of this module.
    #[must_use]
    pub const fn from_millimetres(millimetres: [i32; 3]) -> Self {
        Self {
            micrometres: [
                millimetres[0] as i64 * SDF_JOINT_NM_PER_UM,
                millimetres[1] as i64 * SDF_JOINT_NM_PER_UM,
                millimetres[2] as i64 * SDF_JOINT_NM_PER_UM,
            ],
        }
    }

    /// Returns the anchor components in micrometres.
    #[must_use]
    pub const fn micrometres(self) -> [i64; 3] {
        self.micrometres
    }

    /// Returns the anchor components in nanometres.
    #[must_use]
    pub const fn nanometres(self) -> [i64; 3] {
        [
            self.micrometres[0] * SDF_JOINT_NM_PER_UM,
            self.micrometres[1] * SDF_JOINT_NM_PER_UM,
            self.micrometres[2] * SDF_JOINT_NM_PER_UM,
        ]
    }

    fn validate(self) -> Result<(), SdfJointError> {
        for component in self.micrometres {
            if component.abs() > SDF_JOINT_MAX_ABS_ANCHOR_UM {
                return Err(SdfJointError::InvalidAnchor {
                    field: "micrometres",
                });
            }
        }
        Ok(())
    }
}

/// An angular limit for a hinge, in milli-degrees.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfAngularLimit {
    min_milli_degrees: i32,
    max_milli_degrees: i32,
}

impl SdfAngularLimit {
    /// Builds an angular limit, rejecting an inverted or out-of-range span.
    pub fn new(min_milli_degrees: i32, max_milli_degrees: i32) -> Result<Self, SdfJointError> {
        let limit = Self {
            min_milli_degrees,
            max_milli_degrees,
        };
        limit.validate()?;
        Ok(limit)
    }

    /// Builds a symmetric limit `[-half, +half]` in milli-degrees.
    pub fn symmetric(half_milli_degrees: i32) -> Result<Self, SdfJointError> {
        Self::new(half_milli_degrees.saturating_neg(), half_milli_degrees)
    }

    /// Returns the lower bound in milli-degrees.
    #[must_use]
    pub const fn min_milli_degrees(self) -> i32 {
        self.min_milli_degrees
    }

    /// Returns the upper bound in milli-degrees.
    #[must_use]
    pub const fn max_milli_degrees(self) -> i32 {
        self.max_milli_degrees
    }

    /// Returns `(cos, sin)` of both bounds, in Q16.16.
    #[must_use]
    pub fn sin_cos(self) -> ([i64; 2], [i64; 2]) {
        let (min_cos, min_sin) = sin_cos_milli_degrees(self.min_milli_degrees);
        let (max_cos, max_sin) = sin_cos_milli_degrees(self.max_milli_degrees);
        ([min_cos, max_cos], [min_sin, max_sin])
    }

    fn validate(self) -> Result<(), SdfJointError> {
        if self.min_milli_degrees > self.max_milli_degrees
            || self.min_milli_degrees.abs() > SDF_JOINT_MAX_ABS_ANGULAR_LIMIT_MD
            || self.max_milli_degrees.abs() > SDF_JOINT_MAX_ABS_ANGULAR_LIMIT_MD
        {
            return Err(SdfJointError::InvalidAngularLimit {
                min_milli_degrees: self.min_milli_degrees,
                max_milli_degrees: self.max_milli_degrees,
            });
        }
        Ok(())
    }
}

/// A linear limit for a slider, in micrometres along the free axis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfLinearLimit {
    min_micrometres: i64,
    max_micrometres: i64,
}

impl SdfLinearLimit {
    /// Builds a linear limit, rejecting an inverted or out-of-range span.
    pub fn new(min_micrometres: i64, max_micrometres: i64) -> Result<Self, SdfJointError> {
        let limit = Self {
            min_micrometres,
            max_micrometres,
        };
        limit.validate()?;
        Ok(limit)
    }

    /// Builds a symmetric limit `[-half, +half]` in micrometres.
    pub fn symmetric(half_micrometres: i64) -> Result<Self, SdfJointError> {
        Self::new(half_micrometres.saturating_neg(), half_micrometres)
    }

    /// Returns the lower bound in micrometres.
    #[must_use]
    pub const fn min_micrometres(self) -> i64 {
        self.min_micrometres
    }

    /// Returns the upper bound in micrometres.
    #[must_use]
    pub const fn max_micrometres(self) -> i64 {
        self.max_micrometres
    }

    /// Returns the bounds in nanometres, the internal length unit.
    #[must_use]
    pub const fn nanometres(self) -> [i64; 2] {
        [
            self.min_micrometres * SDF_JOINT_NM_PER_UM,
            self.max_micrometres * SDF_JOINT_NM_PER_UM,
        ]
    }

    fn validate(self) -> Result<(), SdfJointError> {
        if self.min_micrometres > self.max_micrometres
            || self.min_micrometres.abs() > SDF_JOINT_MAX_ABS_LINEAR_LIMIT_UM
            || self.max_micrometres.abs() > SDF_JOINT_MAX_ABS_LINEAR_LIMIT_UM
        {
            return Err(SdfJointError::InvalidLinearLimit {
                min_micrometres: self.min_micrometres,
                max_micrometres: self.max_micrometres,
            });
        }
        Ok(())
    }
}

/// The degrees of freedom a joint keeps.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfJointKind {
    /// Locks all three translations and all three rotations.
    Fixed,
    /// Keeps the point and one rotation axis of body A, constrains the other two
    /// rotations, and optionally limits the swing about the free axis.
    Hinge {
        /// Free rotation axis in body A's local frame, `0..3`.
        axis: u8,
        /// Optional angular limit about the free axis.
        limit: Option<SdfAngularLimit>,
    },
    /// Keeps one translation axis of body A, constrains the remaining
    /// translations and all rotations, and optionally limits the travel along the
    /// free axis.
    Slider {
        /// Free translation axis in body A's local frame, `0..3`.
        axis: u8,
        /// Optional linear limit along the free axis.
        limit: Option<SdfLinearLimit>,
    },
}

impl SdfJointKind {
    /// Returns the number of rows the kind evaluates per iteration.
    #[must_use]
    pub const fn row_count(self) -> usize {
        match self {
            Self::Hinge { limit: None, .. } | Self::Slider { limit: None, .. } => 5,
            Self::Fixed
            | Self::Hinge { limit: Some(_), .. }
            | Self::Slider { limit: Some(_), .. } => 6,
        }
    }

    /// Returns the free axis, or `0` for a fixed joint.
    #[must_use]
    pub const fn axis(self) -> u8 {
        match self {
            Self::Fixed => 0,
            Self::Hinge { axis, .. } | Self::Slider { axis, .. } => axis,
        }
    }
}

/// The identity of a joint.
///
/// Handles are normalized so `body_a` orders before `body_b` by
/// `(index, generation)`; `slot` distinguishes several joints between the same
/// pair. An entity id is never part of a key.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfJointKey {
    body_a: BodyHandle,
    body_b: BodyHandle,
    slot: u32,
}

impl SdfJointKey {
    /// Builds a key, normalizing the body order.
    #[must_use]
    pub fn new(body_a: BodyHandle, body_b: BodyHandle, slot: u32) -> Self {
        if body_order(body_a) <= body_order(body_b) {
            Self {
                body_a,
                body_b,
                slot,
            }
        } else {
            Self {
                body_a: body_b,
                body_b: body_a,
                slot,
            }
        }
    }

    /// Returns the first body in canonical order.
    #[must_use]
    pub const fn body_a(self) -> BodyHandle {
        self.body_a
    }

    /// Returns the second body in canonical order.
    #[must_use]
    pub const fn body_b(self) -> BodyHandle {
        self.body_b
    }

    /// Returns the slot that separates joints sharing a body pair.
    #[must_use]
    pub const fn slot(self) -> u32 {
        self.slot
    }

    fn validate(self) -> Result<(), SdfJointError> {
        if self.body_a == BodyHandle::INVALID {
            return Err(SdfJointError::InvalidBody(self.body_a));
        }
        if self.body_b == BodyHandle::INVALID {
            return Err(SdfJointError::InvalidBody(self.body_b));
        }
        if self.body_a == self.body_b {
            return Err(SdfJointError::DegenerateJoint { key: self });
        }
        Ok(())
    }
}

impl PartialOrd for SdfJointKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SdfJointKey {
    fn cmp(&self, other: &Self) -> Ordering {
        body_order(self.body_a)
            .cmp(&body_order(other.body_a))
            .then_with(|| body_order(self.body_b).cmp(&body_order(other.body_b)))
            .then_with(|| self.slot.cmp(&other.slot))
    }
}

impl fmt::Display for SdfJointKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "({}, {}, slot {})",
            self.body_a.index(),
            self.body_b.index(),
            self.slot
        )
    }
}

/// One joint between two bodies.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfJoint {
    key: SdfJointKey,
    kind: SdfJointKind,
    anchor_a: SdfJointAnchor,
    anchor_b: SdfJointAnchor,
}

impl SdfJoint {
    /// Builds a fixed joint.
    #[must_use]
    pub const fn fixed(
        key: SdfJointKey,
        anchor_a: SdfJointAnchor,
        anchor_b: SdfJointAnchor,
    ) -> Self {
        Self {
            key,
            kind: SdfJointKind::Fixed,
            anchor_a,
            anchor_b,
        }
    }

    /// Builds a joint of any kind from its parts.
    ///
    /// The kind is validated exactly like the kind-specific constructors, so a
    /// host that carries the kind as data (the ECS component does) cannot slip an
    /// out-of-range axis or an empty limit past validation.
    ///
    /// # Errors
    ///
    /// Returns [`SdfJointError::InvalidAxis`] for an axis above `2` and whatever
    /// the limit constructor validates.
    pub fn new(
        key: SdfJointKey,
        kind: SdfJointKind,
        anchor_a: SdfJointAnchor,
        anchor_b: SdfJointAnchor,
    ) -> Result<Self, SdfJointError> {
        match kind {
            SdfJointKind::Fixed => Ok(Self::fixed(key, anchor_a, anchor_b)),
            SdfJointKind::Hinge { axis, limit } => {
                Self::hinge(key, anchor_a, anchor_b, axis, limit)
            }
            SdfJointKind::Slider { axis, limit } => {
                Self::slider(key, anchor_a, anchor_b, axis, limit)
            }
        }
    }

    /// Builds a hinge about body A's local `axis`.
    pub fn hinge(
        key: SdfJointKey,
        anchor_a: SdfJointAnchor,
        anchor_b: SdfJointAnchor,
        axis: u8,
        limit: Option<SdfAngularLimit>,
    ) -> Result<Self, SdfJointError> {
        if axis > 2 {
            return Err(SdfJointError::InvalidAxis { axis });
        }
        if let Some(limit) = limit {
            limit.validate()?;
        }
        let joint = Self {
            key,
            kind: SdfJointKind::Hinge { axis, limit },
            anchor_a,
            anchor_b,
        };
        joint.validate()?;
        Ok(joint)
    }

    /// Builds a slider along body A's local `axis`.
    pub fn slider(
        key: SdfJointKey,
        anchor_a: SdfJointAnchor,
        anchor_b: SdfJointAnchor,
        axis: u8,
        limit: Option<SdfLinearLimit>,
    ) -> Result<Self, SdfJointError> {
        if axis > 2 {
            return Err(SdfJointError::InvalidAxis { axis });
        }
        if let Some(limit) = limit {
            limit.validate()?;
        }
        let joint = Self {
            key,
            kind: SdfJointKind::Slider { axis, limit },
            anchor_a,
            anchor_b,
        };
        joint.validate()?;
        Ok(joint)
    }

    /// Returns the key.
    #[must_use]
    pub const fn key(&self) -> SdfJointKey {
        self.key
    }

    /// Returns the kind.
    #[must_use]
    pub const fn kind(&self) -> SdfJointKind {
        self.kind
    }

    /// Returns the anchor on the first body, in body-local space.
    #[must_use]
    pub const fn anchor_a(&self) -> SdfJointAnchor {
        self.anchor_a
    }

    /// Returns the anchor on the second body, in body-local space.
    #[must_use]
    pub const fn anchor_b(&self) -> SdfJointAnchor {
        self.anchor_b
    }

    /// Validates the key, the anchors, and the kind.
    pub fn validate(&self) -> Result<(), SdfJointError> {
        self.key.validate()?;
        self.anchor_a.validate()?;
        self.anchor_b.validate()?;
        if self.kind.axis() > 2 {
            return Err(SdfJointError::InvalidAxis {
                axis: self.kind.axis(),
            });
        }
        Ok(())
    }
}

/// Registration limits of an [`SdfJointChannel`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfJointLimits {
    max_joints: usize,
    ttl_ticks: u32,
}

impl SdfJointLimits {
    /// Builds limits from a capacity and a warm-start retention window.
    #[must_use]
    pub const fn new(max_joints: usize, ttl_ticks: u32) -> Self {
        Self {
            max_joints,
            ttl_ticks,
        }
    }

    /// Returns the maximum number of resident joints.
    #[must_use]
    pub const fn max_joints(self) -> usize {
        self.max_joints
    }

    /// Returns the number of ticks an unregistered joint keeps its impulse.
    #[must_use]
    pub const fn ttl_ticks(self) -> u32 {
        self.ttl_ticks
    }

    /// Validates the limits.
    pub fn validate(self) -> Result<(), SdfJointError> {
        if self.max_joints == 0 {
            return Err(SdfJointError::InvalidLimits {
                field: "max_joints",
            });
        }
        if self.ttl_ticks > SDF_JOINT_MAX_TTL_TICKS {
            return Err(SdfJointError::InvalidLimits { field: "ttl_ticks" });
        }
        Ok(())
    }
}

impl Default for SdfJointLimits {
    fn default() -> Self {
        Self {
            max_joints: SDF_JOINT_DEFAULT_MAX_JOINTS,
            ttl_ticks: 2,
        }
    }
}

/// Tuning of the joint channel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfJointSolverConfig {
    warm_start: bool,
    linear_slop_nm: i64,
    max_linear_correction_nm: i64,
    angular_slop_q16: i64,
    max_angular_correction_q16: i64,
    bias_q16: i64,
    position_bias_q16: i64,
    restitution_q16: i64,
    velocity_iterations: u32,
    position_rounds: u32,
    max_work: u64,
}

impl SdfJointSolverConfig {
    /// Builds a configuration from the slops and the correction bias.
    pub fn new(
        linear_slop_nm: i64,
        angular_slop_q16: i64,
        bias_q16: i64,
    ) -> Result<Self, SdfJointError> {
        let config = Self {
            linear_slop_nm,
            angular_slop_q16,
            bias_q16,
            ..Self::DEFAULT
        };
        config.validate()?;
        Ok(config)
    }

    /// Disables warm starting.
    pub fn without_warm_start(mut self) -> Result<Self, SdfJointError> {
        self.warm_start = false;
        self.validate()?;
        Ok(self)
    }

    /// Sets the restitution applied at a limit stop, in Q16.16.
    pub fn with_restitution(mut self, restitution_q16: i64) -> Result<Self, SdfJointError> {
        self.restitution_q16 = restitution_q16;
        self.validate()?;
        Ok(self)
    }

    /// Sets the per-pass correction limits, in nanometres and Q16.16 radians.
    pub fn with_correction_limits(
        mut self,
        max_linear_correction_nm: i64,
        max_angular_correction_q16: i64,
    ) -> Result<Self, SdfJointError> {
        self.max_linear_correction_nm = max_linear_correction_nm;
        self.max_angular_correction_q16 = max_angular_correction_q16;
        self.validate()?;
        Ok(self)
    }

    /// Sets the iteration counts used by [`SdfJointChannel::solve`].
    pub fn with_iterations(
        mut self,
        velocity_iterations: u32,
        position_rounds: u32,
    ) -> Result<Self, SdfJointError> {
        self.velocity_iterations = velocity_iterations;
        self.position_rounds = position_rounds;
        self.validate()?;
        Ok(self)
    }

    /// Sets the joint work budget.
    pub fn with_work_budget(mut self, max_work: u64) -> Result<Self, SdfJointError> {
        self.max_work = max_work;
        self.validate()?;
        Ok(self)
    }

    /// Returns whether cached impulses are applied at the start of a solve.
    #[must_use]
    pub const fn warm_start(self) -> bool {
        self.warm_start
    }

    /// Returns the linear slop, in nanometres.
    #[must_use]
    pub const fn linear_slop_nm(self) -> i64 {
        self.linear_slop_nm
    }

    /// Returns the largest linear correction a single position pass may apply.
    #[must_use]
    pub const fn max_linear_correction_nm(self) -> i64 {
        self.max_linear_correction_nm
    }

    /// Returns the angular slop, in Q16.16 radians.
    #[must_use]
    pub const fn angular_slop_q16(self) -> i64 {
        self.angular_slop_q16
    }

    /// Returns the largest angular correction a single position pass may apply.
    #[must_use]
    pub const fn max_angular_correction_q16(self) -> i64 {
        self.max_angular_correction_q16
    }

    /// Returns the fraction of the position error fed back as a closing velocity
    /// target by the velocity rows.
    ///
    /// It only shapes the velocity solve; the position error itself is removed by
    /// [`Self::position_bias_q16`].
    #[must_use]
    pub const fn bias_q16(self) -> i64 {
        self.bias_q16
    }

    /// Returns the fraction of the remaining error removed per position pass.
    ///
    /// Unlike [`Self::bias_q16`], which only shapes the velocity target, this one
    /// decides how much of the *position* error a single pass removes. It defaults
    /// to [`SDF_JOINT_Q16_ONE`], i.e. full projection: the slop is the only error a
    /// projected joint keeps, so the drift bound does not depend on the number of
    /// rounds.
    #[must_use]
    pub const fn position_bias_q16(self) -> i64 {
        self.position_bias_q16
    }

    /// Sets the fraction of the remaining error removed per position pass.
    pub fn with_position_bias(mut self, position_bias_q16: i64) -> Result<Self, SdfJointError> {
        self.position_bias_q16 = position_bias_q16;
        self.validate()?;
        Ok(self)
    }

    /// Returns the restitution applied at a limit stop, in Q16.16.
    #[must_use]
    pub const fn restitution_q16(self) -> i64 {
        self.restitution_q16
    }

    /// Returns the velocity iterations used by [`SdfJointChannel::solve`].
    #[must_use]
    pub const fn velocity_iterations(self) -> u32 {
        self.velocity_iterations
    }

    /// Returns the position rounds used by [`SdfJointChannel::solve`].
    #[must_use]
    pub const fn position_rounds(self) -> u32 {
        self.position_rounds
    }

    /// Returns the joint work budget.
    #[must_use]
    pub const fn max_work(self) -> u64 {
        self.max_work
    }

    /// Validates every field.
    pub fn validate(self) -> Result<(), SdfJointError> {
        if self.linear_slop_nm < 0 || self.linear_slop_nm > SDF_JOINT_MAX_ABS_COORD_NM {
            return Err(SdfJointError::InvalidConfig {
                field: "linear_slop_nm",
            });
        }
        if self.max_linear_correction_nm <= 0
            || self.max_linear_correction_nm > SDF_JOINT_MAX_ABS_COORD_NM
        {
            return Err(SdfJointError::InvalidConfig {
                field: "max_linear_correction_nm",
            });
        }
        if self.angular_slop_q16 < 0 || self.angular_slop_q16 > SDF_JOINT_Q16_ONE {
            return Err(SdfJointError::InvalidConfig {
                field: "angular_slop_q16",
            });
        }
        if self.max_angular_correction_q16 <= 0
            || self.max_angular_correction_q16 > SDF_JOINT_Q16_ONE
        {
            return Err(SdfJointError::InvalidConfig {
                field: "max_angular_correction_q16",
            });
        }
        if self.bias_q16 <= 0 || self.bias_q16 > SDF_JOINT_Q16_ONE {
            return Err(SdfJointError::InvalidConfig { field: "bias_q16" });
        }
        if self.position_bias_q16 <= 0 || self.position_bias_q16 > SDF_JOINT_Q16_ONE {
            return Err(SdfJointError::InvalidConfig {
                field: "position_bias_q16",
            });
        }
        if self.restitution_q16 < 0 || self.restitution_q16 > SDF_JOINT_Q16_ONE {
            return Err(SdfJointError::InvalidConfig {
                field: "restitution_q16",
            });
        }
        if self.velocity_iterations == 0 {
            return Err(SdfJointError::InvalidConfig {
                field: "velocity_iterations",
            });
        }
        if self.position_rounds == 0 {
            return Err(SdfJointError::InvalidConfig {
                field: "position_rounds",
            });
        }
        if self.max_work == 0 {
            return Err(SdfJointError::InvalidConfig { field: "max_work" });
        }
        Ok(())
    }

    /// The configuration used when a host does not tune anything.
    ///
    /// The slops are one micrometre and one milliradian, a position pass removes
    /// the whole remaining error down to its slop (a partial bias leaves order
    /// `(1 - bias)^rounds` of the error behind, which is what made a long chain
    /// creep), and a limit stop is inelastic, so a hinge that reaches its limit
    /// stops dead instead of crossing it.
    pub const DEFAULT: Self = Self {
        warm_start: true,
        linear_slop_nm: 1_000,
        max_linear_correction_nm: 20_000_000,
        angular_slop_q16: 65,
        max_angular_correction_q16: 10_922,
        bias_q16: 32_768,
        position_bias_q16: SDF_JOINT_Q16_ONE,
        restitution_q16: 0,
        velocity_iterations: 8,
        position_rounds: 4,
        max_work: 262_144,
    };
}

impl Default for SdfJointSolverConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Per-tick joint counters, in the same shape as the contact report.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfJointSolveReport {
    /// Active joints solved this tick.
    pub joints: usize,
    /// Joints whose cached impulse was applied at the start of the solve.
    pub warm_started: usize,
    /// Linear rows evaluated per velocity iteration.
    pub linear_rows: usize,
    /// Angular rows evaluated per velocity iteration.
    pub angular_rows: usize,
    /// Limit rows evaluated per velocity iteration.
    pub limit_rows: usize,
    /// Joints that reached a limit this tick.
    pub limited: usize,
    /// Limit rows that found a violation, summed over the tick.
    pub limit_violations: usize,
    /// Joints skipped because both bodies are immovable.
    pub immovable: usize,
    /// Velocity iterations that ran.
    pub iterations: u32,
    /// Position rounds that ran.
    pub position_passes: u32,
    /// Joint work charged this tick, separate from the contact work.
    pub work: u64,
    /// Work the preflight planned for this tick and charged against
    /// [`SdfJointSolverConfig::max_work`].
    ///
    /// It is reported so a host can size the budget from a real tick instead of
    /// guessing: `max_work == planned_work` solves, `max_work == planned_work - 1`
    /// is rejected.
    pub planned_work: u64,
    /// Whether the last velocity iteration was below
    /// [`SDF_JOINT_IMPULSE_TOLERANCE`].
    pub converged: bool,
    /// Largest impulse change of the last velocity iteration, in N·s.
    pub max_impulse_delta: f32,
    /// Largest absolute linear joint error seen this tick, in nanometres.
    pub max_linear_error_nm: i64,
    /// Largest absolute angular joint error seen this tick, in Q16.16 radians.
    pub max_angular_error_q16: i64,
    /// Largest limit overshoot seen this tick, in Q16.16 radians or nanometres.
    pub max_limit_violation: i64,
    /// Joints evicted by the last `end_tick`.
    pub evicted: usize,
}

impl Default for SdfJointSolveReport {
    fn default() -> Self {
        Self {
            joints: 0,
            warm_started: 0,
            linear_rows: 0,
            angular_rows: 0,
            limit_rows: 0,
            limited: 0,
            limit_violations: 0,
            immovable: 0,
            iterations: 0,
            position_passes: 0,
            work: 0,
            planned_work: 0,
            converged: true,
            max_impulse_delta: 0.0,
            max_linear_error_nm: 0,
            max_angular_error_q16: 0,
            max_limit_violation: 0,
            evicted: 0,
        }
    }
}

/// A cached joint impulse, exposed for diagnostics and warm-start assertions.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SdfJointImpulse {
    /// Accumulated world-space linear impulse, in N·s.
    pub linear_impulse: [f32; 3],
    /// Accumulated world-space angular impulse, in N·m·s.
    pub angular_impulse: [f32; 3],
    /// Accumulated unilateral impulse of the active limit side.
    pub limit_impulse: f32,
    /// Ticks the joint has been missing from the registered set.
    pub age: u32,
}

impl SdfJointImpulse {
    /// Returns whether the record holds no impulse at all.
    #[must_use]
    pub fn is_zero(self) -> bool {
        self.linear_impulse == [0.0; 3]
            && self.angular_impulse == [0.0; 3]
            && self.limit_impulse == 0.0
    }
}

/// Errors of the joint channel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfJointError {
    /// A registration limit is out of range.
    InvalidLimits {
        /// Offending field.
        field: &'static str,
    },
    /// A solver configuration field is out of range.
    InvalidConfig {
        /// Offending field.
        field: &'static str,
    },
    /// An anchor component is out of range.
    InvalidAnchor {
        /// Offending field.
        field: &'static str,
    },
    /// The free axis is not `0..3`.
    InvalidAxis {
        /// Offending axis.
        axis: u8,
    },
    /// An angular limit is inverted or out of range.
    InvalidAngularLimit {
        /// Requested lower bound, in milli-degrees.
        min_milli_degrees: i32,
        /// Requested upper bound, in milli-degrees.
        max_milli_degrees: i32,
    },
    /// A linear limit is inverted or out of range.
    InvalidLinearLimit {
        /// Requested lower bound, in micrometres.
        min_micrometres: i64,
        /// Requested upper bound, in micrometres.
        max_micrometres: i64,
    },
    /// A joint links a body to itself.
    DegenerateJoint {
        /// Offending key.
        key: SdfJointKey,
    },
    /// Two joints were registered with the same key.
    DuplicateJoint {
        /// Duplicated key.
        key: SdfJointKey,
    },
    /// The registered set exceeds the channel capacity.
    CapacityExceeded {
        /// Requested joints.
        required: usize,
        /// Configured capacity.
        limit: usize,
    },
    /// The planned joint work exceeds the joint work budget.
    WorkBudgetExceeded {
        /// Planned work.
        required: u64,
        /// Configured budget.
        limit: u64,
    },
    /// A registered body is not present in the world.
    InvalidBody(BodyHandle),
    /// A body holds a non-finite or unquantizable pose or velocity.
    InvalidBodyState(BodyHandle),
    /// A body orientation is not a usable quantized basis.
    InvalidOrientation(BodyHandle),
    /// The time step is not a positive finite duration.
    InvalidTimeStep,
    /// A velocity, position, or orientation write was rejected.
    SolverImpulseRejected(BodyHandle),
    /// An intermediate value left the representable range.
    ArithmeticOverflow,
    /// A buffer could not be allocated.
    AllocationFailed,
}

impl fmt::Display for SdfJointError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLimits { field } => write!(formatter, "invalid joint limits: {field}"),
            Self::InvalidConfig { field } => write!(formatter, "invalid joint config: {field}"),
            Self::InvalidAnchor { field } => write!(formatter, "invalid joint anchor: {field}"),
            Self::InvalidAxis { axis } => write!(formatter, "invalid joint axis: {axis}"),
            Self::InvalidAngularLimit {
                min_milli_degrees,
                max_milli_degrees,
            } => write!(
                formatter,
                "invalid angular limit [{min_milli_degrees}, {max_milli_degrees}] md"
            ),
            Self::InvalidLinearLimit {
                min_micrometres,
                max_micrometres,
            } => write!(
                formatter,
                "invalid linear limit [{min_micrometres}, {max_micrometres}] um"
            ),
            Self::DegenerateJoint { key } => write!(formatter, "degenerate joint {key}"),
            Self::DuplicateJoint { key } => write!(formatter, "duplicate joint {key}"),
            Self::CapacityExceeded { required, limit } => {
                write!(formatter, "joint capacity exceeded: {required} > {limit}")
            }
            Self::WorkBudgetExceeded { required, limit } => {
                write!(
                    formatter,
                    "joint work budget exceeded: {required} > {limit}"
                )
            }
            Self::InvalidBody(body) => write!(
                formatter,
                "invalid joint body ({}, {})",
                body.index(),
                body.generation()
            ),
            Self::InvalidBodyState(body) => write!(
                formatter,
                "invalid joint body state ({}, {})",
                body.index(),
                body.generation()
            ),
            Self::InvalidOrientation(body) => write!(
                formatter,
                "invalid joint body orientation ({}, {})",
                body.index(),
                body.generation()
            ),
            Self::InvalidTimeStep => write!(formatter, "invalid joint time step"),
            Self::SolverImpulseRejected(body) => write!(
                formatter,
                "joint write rejected by ({}, {})",
                body.index(),
                body.generation()
            ),
            Self::ArithmeticOverflow => write!(formatter, "joint arithmetic overflow"),
            Self::AllocationFailed => write!(formatter, "joint allocation failed"),
        }
    }
}

impl std::error::Error for SdfJointError {}

/// A world-space direction with its exact quantized form.
#[derive(Clone, Copy, Debug)]
struct JointAxis {
    q16: [i32; 3],
    unit: Vec3,
}

impl JointAxis {
    const X: Self = Self {
        q16: [SDF_ORIENTATION_ONE, 0, 0],
        unit: Vec3::X,
    };
    const Y: Self = Self {
        q16: [0, SDF_ORIENTATION_ONE, 0],
        unit: Vec3::Y,
    };
    const Z: Self = Self {
        q16: [0, 0, SDF_ORIENTATION_ONE],
        unit: Vec3::Z,
    };

    fn from_basis(column: [i32; 3]) -> Self {
        let scale = SDF_JOINT_Q16_ONE as f32;
        Self {
            q16: column,
            unit: Vec3::new(
                column[0] as f32 / scale,
                column[1] as f32 / scale,
                column[2] as f32 / scale,
            ),
        }
    }
}

const fn world_axis(index: usize) -> JointAxis {
    match index {
        0 => JointAxis::X,
        1 => JointAxis::Y,
        _ => JointAxis::Z,
    }
}

/// The geometry and mass response of one body, snapshotted for a row sweep.
#[derive(Clone, Copy, Debug)]
struct JointPose {
    position: Vec3,
    position_nm: [i64; 3],
    basis: SdfFixedBasis,
    inverse_mass: f32,
    inverse_inertia: Mat3,
    movable: bool,
}

impl JointPose {
    fn read(world: &PhysicsWorld, body: BodyHandle) -> Result<Self, SdfJointError> {
        let properties = world
            .bodies
            .mass_properties(body)
            .ok_or(SdfJointError::InvalidBody(body))?;
        let position = world
            .bodies
            .position(body)
            .ok_or(SdfJointError::InvalidBody(body))?;
        let orientation = world
            .bodies
            .orientation(body)
            .ok_or(SdfJointError::InvalidBody(body))?;
        let position_nm =
            quantize_position(position).ok_or(SdfJointError::InvalidBodyState(body))?;
        let basis = SdfFixedBasis::from_quat(orientation)
            .map_err(|_| SdfJointError::InvalidOrientation(body))?;
        Ok(Self {
            position,
            position_nm,
            basis,
            inverse_mass: properties.inv_mass,
            inverse_inertia: inverse_inertia_world(orientation, properties.inv_inertia),
            movable: is_movable(properties),
        })
    }

    fn velocity(world: &PhysicsWorld, body: BodyHandle) -> Result<(Vec3, Vec3), SdfJointError> {
        let linear = world
            .bodies
            .linear_velocity(body)
            .ok_or(SdfJointError::InvalidBody(body))?;
        let angular = world
            .bodies
            .angular_velocity(body)
            .ok_or(SdfJointError::InvalidBody(body))?;
        if !linear.is_finite() || !angular.is_finite() {
            return Err(SdfJointError::InvalidBodyState(body));
        }
        Ok((linear, angular))
    }

    fn linear_share(&self, other: &Self) -> f64 {
        let total = f64::from(self.inverse_mass) + f64::from(other.inverse_mass);
        if total <= 0.0 {
            0.0
        } else {
            f64::from(self.inverse_mass) / total
        }
    }

    fn angular_share(&self, other: &Self) -> f64 {
        let total = matrix_trace(self.inverse_inertia) + matrix_trace(other.inverse_inertia);
        if total <= 0.0 {
            0.0
        } else {
            matrix_trace(self.inverse_inertia) / total
        }
    }
}

/// The integer geometry of one joint at the current poses.
#[derive(Clone, Copy, Debug)]
struct JointGeometry {
    anchor_a: Vec3,
    anchor_b: Vec3,
    separation_nm: [i64; 3],
    lever_a: Vec3,
    lever_b: Vec3,
    axes: [JointAxis; 3],
    rotation_q16: [i64; 3],
    cosine_q16: i64,
}

impl JointGeometry {
    fn resolve(
        joint: &SdfJoint,
        pose_a: &JointPose,
        pose_b: &JointPose,
    ) -> Result<Self, SdfJointError> {
        let anchor_a_nm = world_anchor_nm(pose_a, joint.anchor_a())?;
        let anchor_b_nm = world_anchor_nm(pose_b, joint.anchor_b())?;
        let mut separation_nm = [0_i64; 3];
        for axis in 0..3 {
            separation_nm[axis] = anchor_b_nm[axis]
                .checked_sub(anchor_a_nm[axis])
                .ok_or(SdfJointError::ArithmeticOverflow)?;
        }
        let anchor_a = metres(anchor_a_nm);
        let anchor_b = metres(anchor_b_nm);
        let (rotation_q16, cosine_q16) = relative_rotation(pose_a.basis, pose_b.basis);
        Ok(Self {
            anchor_a,
            anchor_b,
            separation_nm,
            lever_a: anchor_a - pose_a.position,
            lever_b: anchor_b - pose_b.position,
            axes: [
                JointAxis::from_basis(pose_a.basis.column(0)),
                JointAxis::from_basis(pose_a.basis.column(1)),
                JointAxis::from_basis(pose_a.basis.column(2)),
            ],
            rotation_q16,
            cosine_q16,
        })
    }

    fn separation_along(&self, axis: JointAxis) -> i64 {
        let mut sum = 0_i128;
        for index in 0..3 {
            sum += i128::from(self.separation_nm[index]) * i128::from(axis.q16[index]);
        }
        clamp_i128(sum >> 16)
    }

    fn linear_error_nm(&self) -> i64 {
        let squared = self
            .separation_nm
            .iter()
            .fold(0_i128, |accumulator, value| {
                accumulator + i128::from(*value) * i128::from(*value)
            });
        clamp_i128(integer_sqrt(squared))
    }
}

/// The resolved limits of a registered joint.
#[derive(Clone, Copy, Debug, Default)]
struct JointPlan {
    cos_min_q16: i64,
    sin_min_q16: i64,
    cos_max_q16: i64,
    sin_max_q16: i64,
}

impl JointPlan {
    fn resolve(joint: &SdfJoint) -> Self {
        match joint.kind() {
            SdfJointKind::Hinge {
                limit: Some(limit), ..
            } => {
                let ([cos_min, cos_max], [sin_min, sin_max]) = limit.sin_cos();
                Self {
                    cos_min_q16: cos_min,
                    sin_min_q16: sin_min,
                    cos_max_q16: cos_max,
                    sin_max_q16: sin_max,
                }
            }
            _ => Self::default(),
        }
    }
}

/// State cached between ticks for one joint.
#[derive(Clone, Copy, Debug, Default)]
struct SdfJointRecord {
    linear_impulse: Vec3,
    angular_impulse: Vec3,
    limit_impulse: f32,
    limit_side: i8,
    age: u32,
}

impl SdfJointRecord {
    fn is_zero(self) -> bool {
        self.linear_impulse == Vec3::ZERO
            && self.angular_impulse == Vec3::ZERO
            && self.limit_impulse == 0.0
    }

    fn impulse(self) -> SdfJointImpulse {
        SdfJointImpulse {
            linear_impulse: self.linear_impulse.to_array(),
            angular_impulse: self.angular_impulse.to_array(),
            limit_impulse: self.limit_impulse,
            age: self.age,
        }
    }
}

/// One registered joint with its plan and its cached impulse.
#[derive(Clone, Copy, Debug)]
struct SdfJointEntry {
    joint: SdfJoint,
    plan: JointPlan,
    record: SdfJointRecord,
    matched: bool,
}

impl SdfJointEntry {
    fn new(joint: SdfJoint) -> Self {
        Self {
            joint,
            plan: JointPlan::resolve(&joint),
            record: SdfJointRecord::default(),
            matched: true,
        }
    }
}

/// What one joint contributed to a single sweep.
#[derive(Clone, Copy, Debug, Default)]
struct JointOutcome {
    max_delta: f32,
    work: u64,
    linear_rows: usize,
    angular_rows: usize,
    limit_rows: usize,
    limited: bool,
    violations: usize,
    max_linear_error_nm: i64,
    max_angular_error_q16: i64,
    max_limit_violation: i64,
}

impl JointOutcome {
    fn absorb(&mut self, other: Self) {
        self.max_delta = self.max_delta.max(other.max_delta);
        self.work = self.work.saturating_add(other.work);
        self.linear_rows += other.linear_rows;
        self.angular_rows += other.angular_rows;
        self.limit_rows += other.limit_rows;
        self.limited |= other.limited;
        self.violations += other.violations;
        self.max_linear_error_nm = self.max_linear_error_nm.max(other.max_linear_error_nm);
        self.max_angular_error_q16 = self.max_angular_error_q16.max(other.max_angular_error_q16);
        self.max_limit_violation = self.max_limit_violation.max(other.max_limit_violation);
    }
}

/// A parallel joint channel with its own keys, impulses, and work budget.
#[derive(Clone, Debug)]
pub struct SdfJointChannel {
    limits: SdfJointLimits,
    config: SdfJointSolverConfig,
    entries: Vec<SdfJointEntry>,
    staged: Vec<SdfJoint>,
    scratch: Vec<SdfJoint>,
    merged: Vec<SdfJointEntry>,
    report: SdfJointSolveReport,
    dt_ns: i64,
    last_evicted: usize,
}

impl SdfJointChannel {
    /// Builds a channel with no registered joints.
    pub fn new(
        limits: SdfJointLimits,
        config: SdfJointSolverConfig,
    ) -> Result<Self, SdfJointError> {
        limits.validate()?;
        config.validate()?;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(limits.max_joints())
            .map_err(|_| SdfJointError::AllocationFailed)?;
        let mut staged = Vec::new();
        staged
            .try_reserve_exact(limits.max_joints())
            .map_err(|_| SdfJointError::AllocationFailed)?;
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(limits.max_joints())
            .map_err(|_| SdfJointError::AllocationFailed)?;
        let mut merged = Vec::new();
        merged
            .try_reserve_exact(limits.max_joints())
            .map_err(|_| SdfJointError::AllocationFailed)?;
        Ok(Self {
            limits,
            config,
            entries,
            staged,
            scratch,
            merged,
            report: SdfJointSolveReport::default(),
            dt_ns: 0,
            last_evicted: 0,
        })
    }

    /// Returns the registration limits.
    #[must_use]
    pub const fn limits(&self) -> SdfJointLimits {
        self.limits
    }

    /// Returns the solver configuration.
    #[must_use]
    pub const fn config(&self) -> SdfJointSolverConfig {
        self.config
    }

    /// Replaces the solver configuration.
    pub fn set_config(&mut self, config: SdfJointSolverConfig) -> Result<(), SdfJointError> {
        config.validate()?;
        self.config = config;
        Ok(())
    }

    /// Returns the joints published for the current tick, ordered by key.
    #[must_use]
    pub fn joints(&self) -> &[SdfJoint] {
        &self.staged
    }

    /// Returns the number of active joints, i.e. joints supplied this tick.
    #[must_use]
    pub fn joint_count(&self) -> usize {
        self.entries.iter().filter(|entry| entry.matched).count()
    }

    /// Returns the number of resident entries, including retained ones.
    #[must_use]
    pub fn resident(&self) -> usize {
        self.entries.len()
    }

    /// Returns the number of bytes the channel holds.
    #[must_use]
    pub fn footprint_bytes(&self) -> usize {
        self.entries.capacity() * size_of::<SdfJointEntry>()
            + self.staged.capacity() * size_of::<SdfJoint>()
            + self.scratch.capacity() * size_of::<SdfJoint>()
            + self.merged.capacity() * size_of::<SdfJointEntry>()
    }

    /// Returns the cached impulse of `key`, if the joint is resident.
    #[must_use]
    pub fn impulse(&self, key: SdfJointKey) -> Option<SdfJointImpulse> {
        self.entries
            .binary_search_by(|entry| entry.joint.key().cmp(&key))
            .ok()
            .map(|index| self.entries[index].record.impulse())
    }

    /// Returns the report of the last completed solve.
    #[must_use]
    pub const fn last_report(&self) -> SdfJointSolveReport {
        self.report
    }

    /// Returns the time step of the current solve, in nanoseconds.
    ///
    /// This is the quantized value `begin_solve` accepted, so a driver that runs
    /// the piecewise passes spends the same integer duration the preflight and the
    /// position pass were planned with.
    #[must_use]
    pub const fn time_step_ns(&self) -> i64 {
        self.dt_ns
    }

    /// Publishes the joint set for the coming tick.
    ///
    /// The whole set is validated before anything is stored, so a rejected call
    /// leaves the previous set and every cached impulse untouched. Records of
    /// keys that stay registered are preserved, which is what makes warm starting
    /// work across ticks. Keys that disappear keep their impulse, but they are not
    /// solved until they are registered again.
    pub fn set_joints(&mut self, joints: &[SdfJoint]) -> Result<(), SdfJointError> {
        if joints.len() > self.limits.max_joints() {
            return Err(SdfJointError::CapacityExceeded {
                required: joints.len(),
                limit: self.limits.max_joints(),
            });
        }
        for joint in joints {
            joint.validate()?;
        }
        // Validate into a scratch buffer and only then commit, so a rejected call
        // leaves both the registered set and the impulse cache untouched.
        self.scratch.clear();
        self.scratch.extend_from_slice(joints);
        self.scratch.sort_by_key(SdfJoint::key);
        for pair in self.scratch.windows(2) {
            if pair[0].key() == pair[1].key() {
                return Err(SdfJointError::DuplicateJoint { key: pair[0].key() });
            }
        }
        self.staged.clear();
        self.staged.extend_from_slice(&self.scratch);

        self.merged.clear();
        let mut previous = 0_usize;
        for joint in &self.staged {
            let mut entry = SdfJointEntry::new(*joint);
            while previous < self.entries.len()
                && self.entries[previous].joint.key() < entry.joint.key()
            {
                let mut retained = self.entries[previous];
                retained.matched = false;
                self.merged.push(retained);
                previous += 1;
            }
            if previous < self.entries.len()
                && self.entries[previous].joint.key() == entry.joint.key()
            {
                let cached = self.entries[previous].record;
                if cached.limit_side != 0 {
                    entry.record.limit_impulse = cached.limit_impulse;
                    entry.record.limit_side = cached.limit_side;
                }
                entry.record.linear_impulse = cached.linear_impulse;
                entry.record.angular_impulse = cached.angular_impulse;
                previous += 1;
            }
            self.merged.push(entry);
        }
        while previous < self.entries.len() {
            let mut retained = self.entries[previous];
            retained.matched = false;
            self.merged.push(retained);
            previous += 1;
        }
        self.merged.sort_by_key(|entry| entry.joint.key());
        core::mem::swap(&mut self.entries, &mut self.merged);
        Ok(())
    }

    /// Ages the impulse cache and drops entries past the retention window.
    ///
    /// A registered joint keeps its impulse indefinitely; a joint that the last
    /// `set_joints` dropped keeps its impulse for `ttl_ticks` more ticks and is
    /// then evicted. Registration therefore survives ticks: a host publishes a
    /// joint set when the set changes, not once per tick.
    ///
    /// Returns the number of evicted joints.
    pub fn end_tick(&mut self) -> usize {
        for entry in &mut self.entries {
            if entry.matched {
                entry.record.age = 0;
            } else {
                entry.record.age = entry.record.age.saturating_add(1);
            }
        }
        let ttl = self.limits.ttl_ticks();
        let before = self.entries.len();
        self.entries
            .retain(|entry| entry.matched || entry.record.age <= ttl);
        let evicted = before - self.entries.len();
        self.report.evicted = evicted;
        self.last_evicted = evicted;
        evicted
    }

    /// Drops every resident joint and cached impulse.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.staged.clear();
        self.merged.clear();
        self.report = SdfJointSolveReport::default();
        self.dt_ns = 0;
    }

    /// Plans the joint rows and checks every budget without touching the world.
    ///
    /// The preflight reads poses, builds the integer geometry, counts rows, and
    /// compares the planned work against [`SdfJointSolverConfig::max_work`].
    /// Nothing is written and no impulse is applied, so a rejection leaves both
    /// the channel and the world unchanged.
    pub fn begin_solve(
        &mut self,
        world: &PhysicsWorld,
        dt: f32,
        velocity_iterations: u32,
        position_rounds: u32,
    ) -> Result<(), SdfJointError> {
        let dt_ns = quantize_time_step(dt)?;
        self.dt_ns = dt_ns;
        self.report = SdfJointSolveReport::default();
        // The eviction count belongs to `end_tick`, which ran before this solve
        // began, so the fresh report keeps it instead of zeroing it.
        self.report.evicted = self.last_evicted;
        if self.entries.is_empty() {
            return Ok(());
        }

        let mut joints = 0_u64;
        let mut rows = 0_u64;
        let mut max_linear_error_nm = 0_i64;
        let mut max_angular_error_q16 = 0_i64;
        for entry in &self.entries {
            if !entry.matched {
                continue;
            }
            let key = entry.joint.key();
            let pose_a = JointPose::read(world, key.body_a())?;
            let pose_b = JointPose::read(world, key.body_b())?;
            let _ = JointPose::velocity(world, key.body_a())?;
            let _ = JointPose::velocity(world, key.body_b())?;
            let geometry = JointGeometry::resolve(&entry.joint, &pose_a, &pose_b)?;
            max_linear_error_nm = max_linear_error_nm.max(geometry.linear_error_nm());
            for value in geometry.rotation_q16 {
                max_angular_error_q16 = max_angular_error_q16.max(value.abs());
            }
            joints += 1;
            rows += entry.joint.kind().row_count() as u64;
            if !pose_a.movable && !pose_b.movable {
                self.report.immovable += 1;
            }
        }
        if joints == 0 {
            return Ok(());
        }
        let sweeps =
            u64::from(position_rounds.max(1)).saturating_mul(u64::from(velocity_iterations.max(1)));
        let planned = joints
            .saturating_mul(SDF_JOINT_WORK_PER_JOINT)
            .saturating_add(
                rows.saturating_mul(SDF_JOINT_WORK_PER_ROW)
                    .saturating_mul(sweeps),
            )
            .saturating_add(
                rows.saturating_mul(SDF_JOINT_WORK_PER_POSITION_ROW)
                    .saturating_mul(u64::from(position_rounds.max(1))),
            );
        if planned > self.config.max_work() {
            return Err(SdfJointError::WorkBudgetExceeded {
                required: planned,
                limit: self.config.max_work(),
            });
        }
        self.report.planned_work = planned;
        self.report.joints = usize::try_from(joints).unwrap_or(usize::MAX);
        self.report.max_linear_error_nm = max_linear_error_nm;
        self.report.max_angular_error_q16 = max_angular_error_q16;
        Ok(())
    }

    /// Applies the cached impulses of every active joint and wakes both bodies.
    ///
    /// A joint is a kinematic link, so its bodies cannot sleep independently: the
    /// warm start wakes both ends before the first row runs.
    pub fn warm_start(&mut self, world: &mut PhysicsWorld) -> Result<(), SdfJointError> {
        self.report.warm_started = 0;
        for index in 0..self.entries.len() {
            if !self.entries[index].matched {
                continue;
            }
            let key = self.entries[index].joint.key();
            let _ = world.bodies.wake(key.body_a());
            let _ = world.bodies.wake(key.body_b());
            if !self.config.warm_start() || self.entries[index].record.is_zero() {
                continue;
            }
            apply_cached_impulse(&self.entries[index], world)?;
            self.report.warm_started += 1;
            self.report.work = self.report.work.saturating_add(SDF_JOINT_WORK_PER_ROW);
        }
        Ok(())
    }

    /// Runs one joint velocity sweep and returns the largest impulse change.
    pub fn step_velocity(
        &mut self,
        world: &mut PhysicsWorld,
        dt_ns: i64,
    ) -> Result<f32, SdfJointError> {
        if dt_ns <= 0 {
            return Err(SdfJointError::InvalidTimeStep);
        }
        self.dt_ns = dt_ns;
        let config = self.config;
        let mut outcome = JointOutcome::default();
        let mut active = 0_usize;
        for index in 0..self.entries.len() {
            if !self.entries[index].matched {
                continue;
            }
            active += 1;
            let entry_outcome =
                solve_velocity_rows(&mut self.entries[index], world, config, dt_ns)?;
            outcome.absorb(entry_outcome);
        }
        if active == 0 {
            return Ok(0.0);
        }
        self.report.iterations = self.report.iterations.saturating_add(1);
        self.report.linear_rows = self.report.linear_rows.max(outcome.linear_rows);
        self.report.angular_rows = self.report.angular_rows.max(outcome.angular_rows);
        self.report.limit_rows = self.report.limit_rows.max(outcome.limit_rows);
        self.report.work = self.report.work.saturating_add(outcome.work);
        self.report.max_impulse_delta = outcome.max_delta;
        self.report.converged = outcome.max_delta <= SDF_JOINT_IMPULSE_TOLERANCE;
        self.report.limited = self.report.limited.max(outcome.limited as usize);
        self.report.limit_violations += outcome.violations;
        self.report.max_linear_error_nm = self
            .report
            .max_linear_error_nm
            .max(outcome.max_linear_error_nm);
        self.report.max_angular_error_q16 = self
            .report
            .max_angular_error_q16
            .max(outcome.max_angular_error_q16);
        self.report.max_limit_violation = self
            .report
            .max_limit_violation
            .max(outcome.max_limit_violation);
        Ok(outcome.max_delta)
    }

    /// Runs one joint position pass and returns whether anything moved.
    pub fn step_position(&mut self, world: &mut PhysicsWorld) -> Result<bool, SdfJointError> {
        let config = self.config;
        let mut corrected = false;
        let mut work = 0_u64;
        for index in 0..self.entries.len() {
            if !self.entries[index].matched {
                continue;
            }
            let moved = project_entry(&mut self.entries[index], world, config)?;
            work = work.saturating_add(
                SDF_JOINT_WORK_PER_POSITION_ROW
                    .saturating_mul(self.entries[index].joint.kind().row_count() as u64),
            );
            corrected |= moved;
        }
        if work > 0 {
            self.report.work = self.report.work.saturating_add(work);
            self.report.position_passes = self.report.position_passes.saturating_add(1);
        }
        Ok(corrected)
    }

    /// Solves one tick standalone, without a contact solver driving the loop.
    ///
    /// This is the entry point for tests and for hosts that own their own
    /// integration loop: it applies the warm start, runs
    /// [`SdfJointSolverConfig::velocity_iterations`] sweeps inside
    /// [`SdfJointSolverConfig::position_rounds`] rounds, and returns the report. A
    /// host that already runs an iterative solver should call the piecewise passes
    /// instead, so joints and contacts alternate inside the same loop.
    pub fn solve(
        &mut self,
        world: &mut PhysicsWorld,
        dt: f32,
    ) -> Result<SdfJointSolveReport, SdfJointError> {
        let config = self.config;
        self.begin_solve(
            world,
            dt,
            config.velocity_iterations(),
            config.position_rounds(),
        )?;
        if self.report.joints == 0 {
            return Ok(self.report);
        }
        self.warm_start(world)?;
        let dt_ns = self.dt_ns;
        for round in 0..config.position_rounds() {
            for _ in 0..config.velocity_iterations() {
                let delta = self.step_velocity(world, dt_ns)?;
                if delta <= SDF_JOINT_IMPULSE_TOLERANCE {
                    break;
                }
            }
            let corrected = self.step_position(world)?;
            if !corrected && self.report.converged {
                break;
            }
            if round + 1 == config.position_rounds() {
                break;
            }
        }
        Ok(self.report)
    }
}

// -------------------------------------------------------------------------
// Row evaluation
// -------------------------------------------------------------------------

fn solve_velocity_rows(
    entry: &mut SdfJointEntry,
    world: &mut PhysicsWorld,
    config: SdfJointSolverConfig,
    dt_ns: i64,
) -> Result<JointOutcome, SdfJointError> {
    let key = entry.joint.key();
    let pose_a = JointPose::read(world, key.body_a())?;
    let pose_b = JointPose::read(world, key.body_b())?;
    let geometry = JointGeometry::resolve(&entry.joint, &pose_a, &pose_b)?;
    let mut outcome = JointOutcome {
        max_linear_error_nm: geometry.linear_error_nm(),
        max_angular_error_q16: geometry
            .rotation_q16
            .iter()
            .map(|value| value.abs())
            .max()
            .unwrap_or(0),
        ..JointOutcome::default()
    };
    if !pose_a.movable && !pose_b.movable {
        return Ok(outcome);
    }
    let movable = MovableBodies {
        a: pose_a.movable,
        b: pose_b.movable,
    };

    match entry.joint.kind() {
        SdfJointKind::Slider { axis, .. } => {
            for offset in 1..3 {
                let index = (axis as usize + offset) % 3;
                let direction = geometry.axes[index];
                let error_nm = geometry.separation_along(direction);
                outcome.work += SDF_JOINT_WORK_PER_ROW;
                outcome.linear_rows += 1;
                let delta = solve_linear_row(
                    entry, world, config, dt_ns, &pose_a, &pose_b, &geometry, direction, error_nm,
                    movable,
                )?;
                outcome.max_delta = outcome.max_delta.max(delta);
            }
        }
        _ => {
            for index in 0..3 {
                let direction = world_axis(index);
                let error_nm = geometry.separation_along(direction);
                outcome.work += SDF_JOINT_WORK_PER_ROW;
                outcome.linear_rows += 1;
                let delta = solve_linear_row(
                    entry, world, config, dt_ns, &pose_a, &pose_b, &geometry, direction, error_nm,
                    movable,
                )?;
                outcome.max_delta = outcome.max_delta.max(delta);
            }
        }
    }

    match entry.joint.kind() {
        SdfJointKind::Hinge { axis, .. } => {
            for offset in 1..3 {
                let index = (axis as usize + offset) % 3;
                let direction = geometry.axes[index];
                let error_q16 = geometry.rotation_q16[index];
                outcome.work += SDF_JOINT_WORK_PER_ROW;
                outcome.angular_rows += 1;
                let delta = solve_angular_row(
                    entry, world, config, dt_ns, &pose_a, &pose_b, direction, error_q16, movable,
                )?;
                outcome.max_delta = outcome.max_delta.max(delta);
            }
        }
        _ => {
            for index in 0..3 {
                let direction = world_axis(index);
                let error_q16 = geometry.rotation_q16[index];
                outcome.work += SDF_JOINT_WORK_PER_ROW;
                outcome.angular_rows += 1;
                let delta = solve_angular_row(
                    entry, world, config, dt_ns, &pose_a, &pose_b, direction, error_q16, movable,
                )?;
                outcome.max_delta = outcome.max_delta.max(delta);
            }
        }
    }

    match entry.joint.kind() {
        SdfJointKind::Hinge {
            axis,
            limit: Some(_),
        } => {
            let sine = geometry.rotation_q16[axis as usize];
            let cosine = geometry.cosine_q16;
            let above = (sine * entry.plan.cos_max_q16 - cosine * entry.plan.sin_max_q16) >> 16;
            let below = (sine * entry.plan.cos_min_q16 - cosine * entry.plan.sin_min_q16) >> 16;
            // The row stays engaged inside a one-slop band below the bound: the
            // position pass parks the joint exactly on the bound, and a row that
            // let go at that exact point would hand a stopped joint back to the
            // integrator on the next tick.
            let slop = config.angular_slop_q16();
            let (side, violation) = if above >= -slop {
                (1_i8, above.max(0))
            } else if below <= slop {
                (-1_i8, (-below).max(0))
            } else {
                (0_i8, 0_i64)
            };
            outcome.work += SDF_JOINT_WORK_PER_ROW;
            outcome.limit_rows += 1;
            if side == 0 {
                if entry.record.limit_side != 0 {
                    entry.record.limit_side = 0;
                    entry.record.limit_impulse = 0.0;
                }
                return Ok(outcome);
            }
            outcome.limited = true;
            if violation > 0 {
                outcome.violations += 1;
            }
            outcome.max_limit_violation = outcome.max_limit_violation.max(violation);
            if entry.record.limit_side != side {
                entry.record.limit_side = side;
                entry.record.limit_impulse = 0.0;
            }
            let Some((direction, angular)) = limit_direction(&entry.joint, &geometry, side) else {
                return Ok(outcome);
            };
            let delta = solve_limit_row(
                entry, world, config, &pose_a, &pose_b, &geometry, direction, angular, movable,
            )?;
            outcome.max_delta = outcome.max_delta.max(delta);
        }
        SdfJointKind::Slider {
            axis,
            limit: Some(limit),
        } => {
            let free = geometry.axes[axis as usize];
            let travel_nm = geometry.separation_along(free);
            let [min_nm, max_nm] = limit.nanometres();
            let slop = config.linear_slop_nm();
            let (side, violation) = if travel_nm >= max_nm - slop {
                (1_i8, (travel_nm - max_nm).max(0))
            } else if travel_nm <= min_nm + slop {
                (-1_i8, (min_nm - travel_nm).max(0))
            } else {
                (0_i8, 0_i64)
            };
            outcome.work += SDF_JOINT_WORK_PER_ROW;
            outcome.limit_rows += 1;
            if side == 0 {
                if entry.record.limit_side != 0 {
                    entry.record.limit_side = 0;
                    entry.record.limit_impulse = 0.0;
                }
                return Ok(outcome);
            }
            outcome.limited = true;
            if violation > 0 {
                outcome.violations += 1;
            }
            outcome.max_limit_violation = outcome.max_limit_violation.max(violation);
            if entry.record.limit_side != side {
                entry.record.limit_side = side;
                entry.record.limit_impulse = 0.0;
            }
            let direction = free.unit * -(side as f32);
            let delta = solve_limit_row(
                entry, world, config, &pose_a, &pose_b, &geometry, direction, false, movable,
            )?;
            outcome.max_delta = outcome.max_delta.max(delta);
        }
        _ => {}
    }
    Ok(outcome)
}

/// World direction of the unilateral limit row for `side`, and whether that row is
/// an angular one.
///
/// `side` is `+1` when the joint sits at its upper bound and `-1` at its lower one.
/// A positive impulse along the returned direction pushes the joint back inside the
/// limit, so the same direction serves the solver and the warm start.
fn limit_direction(joint: &SdfJoint, geometry: &JointGeometry, side: i8) -> Option<(Vec3, bool)> {
    let sign = -(f32::from(side));
    match joint.kind() {
        SdfJointKind::Hinge {
            axis,
            limit: Some(_),
        } => Some((geometry.axes[axis as usize].unit * sign, true)),
        SdfJointKind::Slider {
            axis,
            limit: Some(_),
        } => Some((geometry.axes[axis as usize].unit * sign, false)),
        _ => None,
    }
}

/// Which ends of a joint may receive an impulse.
#[derive(Clone, Copy, Debug)]
struct MovableBodies {
    a: bool,
    b: bool,
}

#[expect(
    clippy::too_many_arguments,
    reason = "the row solvers take the entry, the world, the config and the resolved pose; bundling them into a struct would only rename the arguments"
)]
fn solve_linear_row(
    entry: &mut SdfJointEntry,
    world: &mut PhysicsWorld,
    config: SdfJointSolverConfig,
    dt_ns: i64,
    pose_a: &JointPose,
    pose_b: &JointPose,
    geometry: &JointGeometry,
    direction: JointAxis,
    error_nm: i64,
    movable: MovableBodies,
) -> Result<f32, SdfJointError> {
    let key = entry.joint.key();
    let (velocity_a, angular_a) = JointPose::velocity(world, key.body_a())?;
    let (velocity_b, angular_b) = JointPose::velocity(world, key.body_b())?;
    let relative = (velocity_b + angular_b.cross(geometry.lever_b))
        - (velocity_a + angular_a.cross(geometry.lever_a));
    let current = relative.dot(direction.unit);
    let bias = bias_velocity(config, dt_ns, error_nm);
    let effective = effective_linear_mass(pose_a, pose_b, geometry, direction.unit);
    let applied = effective * (bias - current);
    if applied == 0.0 {
        return Ok(0.0);
    }
    let impulse = direction.unit * applied;
    apply_linear_impulse(entry, world, geometry, impulse, movable)?;
    entry.record.linear_impulse += impulse;
    Ok(applied.abs())
}

#[expect(
    clippy::too_many_arguments,
    reason = "the row solvers take the entry, the world, the config and the resolved pose; bundling them into a struct would only rename the arguments"
)]
fn solve_angular_row(
    entry: &mut SdfJointEntry,
    world: &mut PhysicsWorld,
    config: SdfJointSolverConfig,
    dt_ns: i64,
    pose_a: &JointPose,
    pose_b: &JointPose,
    direction: JointAxis,
    error_q16: i64,
    movable: MovableBodies,
) -> Result<f32, SdfJointError> {
    let key = entry.joint.key();
    let (_, angular_a) = JointPose::velocity(world, key.body_a())?;
    let (_, angular_b) = JointPose::velocity(world, key.body_b())?;
    let current = (angular_b - angular_a).dot(direction.unit);
    let bias = bias_angular(config, dt_ns, error_q16);
    let effective = effective_angular_mass(pose_a, pose_b, direction.unit);
    let applied = effective * (bias - current);
    if applied == 0.0 {
        return Ok(0.0);
    }
    let impulse = direction.unit * applied;
    apply_angular_impulse(entry, world, impulse, movable)?;
    entry.record.angular_impulse += impulse;
    Ok(applied.abs())
}

#[expect(
    clippy::too_many_arguments,
    reason = "the row solvers take the entry, the world, the config and the resolved pose; bundling them into a struct would only rename the arguments"
)]
fn solve_limit_row(
    entry: &mut SdfJointEntry,
    world: &mut PhysicsWorld,
    config: SdfJointSolverConfig,
    pose_a: &JointPose,
    pose_b: &JointPose,
    geometry: &JointGeometry,
    direction: Vec3,
    angular: bool,
    movable: MovableBodies,
) -> Result<f32, SdfJointError> {
    let key = entry.joint.key();
    let effective;
    let current;
    if angular {
        let (_, angular_a) = JointPose::velocity(world, key.body_a())?;
        let (_, angular_b) = JointPose::velocity(world, key.body_b())?;
        current = (angular_b - angular_a).dot(direction);
        effective = effective_angular_mass(pose_a, pose_b, direction);
    } else {
        let (velocity_a, angular_a) = JointPose::velocity(world, key.body_a())?;
        let (velocity_b, angular_b) = JointPose::velocity(world, key.body_b())?;
        let relative = (velocity_b + angular_b.cross(geometry.lever_b))
            - (velocity_a + angular_a.cross(geometry.lever_a));
        current = relative.dot(direction);
        effective = effective_linear_mass(pose_a, pose_b, geometry, direction);
    }
    // A limit row is a unilateral *velocity* row: it removes the approach velocity
    // and stops, and the position pass pushes the joint back inside the limit. It
    // deliberately does not drive a closing velocity proportional to the violation
    // -- that injects energy on every engagement and turns a stopped joint into an
    // oscillator.
    let restitution = config.restitution_q16() as f32 / SDF_JOINT_Q16_ONE as f32;
    let target = -restitution * current;
    let delta = effective * (target - current);
    let accumulated = entry.record.limit_impulse;
    let applied = (accumulated + delta).max(0.0) - accumulated;
    if applied == 0.0 {
        return Ok(0.0);
    }
    // The impulse is *not* added to the bilateral accumulators: a limit impulse is
    // unilateral, and folding it into `linear_impulse` would replay it as a
    // bilateral impulse at the next warm start, launching a stopped joint.
    let impulse = direction * applied;
    if angular {
        apply_angular_impulse(entry, world, impulse, movable)?;
    } else {
        apply_linear_impulse(entry, world, geometry, impulse, movable)?;
    }
    entry.record.limit_impulse = accumulated + applied;
    Ok(applied.abs())
}

fn apply_linear_impulse(
    entry: &SdfJointEntry,
    world: &mut PhysicsWorld,
    geometry: &JointGeometry,
    impulse: Vec3,
    movable: MovableBodies,
) -> Result<(), SdfJointError> {
    let key = entry.joint.key();
    if movable.b && !world.apply_impulse(key.body_b(), impulse, geometry.anchor_b) {
        return Err(SdfJointError::SolverImpulseRejected(key.body_b()));
    }
    if movable.a && !world.apply_impulse(key.body_a(), -impulse, geometry.anchor_a) {
        return Err(SdfJointError::SolverImpulseRejected(key.body_a()));
    }
    Ok(())
}

fn apply_angular_impulse(
    entry: &SdfJointEntry,
    world: &mut PhysicsWorld,
    impulse: Vec3,
    movable: MovableBodies,
) -> Result<(), SdfJointError> {
    let key = entry.joint.key();
    if movable.b && !world.apply_torque_impulse(key.body_b(), impulse) {
        return Err(SdfJointError::SolverImpulseRejected(key.body_b()));
    }
    if movable.a && !world.apply_torque_impulse(key.body_a(), -impulse) {
        return Err(SdfJointError::SolverImpulseRejected(key.body_a()));
    }
    Ok(())
}

fn apply_cached_impulse(
    entry: &SdfJointEntry,
    world: &mut PhysicsWorld,
) -> Result<(), SdfJointError> {
    let key = entry.joint.key();
    let pose_a = JointPose::read(world, key.body_a())?;
    let pose_b = JointPose::read(world, key.body_b())?;
    let movable = MovableBodies {
        a: pose_a.movable,
        b: pose_b.movable,
    };
    if !movable.a && !movable.b {
        return Ok(());
    }
    let geometry = JointGeometry::resolve(&entry.joint, &pose_a, &pose_b)?;
    if entry.record.linear_impulse != Vec3::ZERO {
        apply_linear_impulse(
            entry,
            world,
            &geometry,
            entry.record.linear_impulse,
            movable,
        )?;
    }
    if entry.record.angular_impulse != Vec3::ZERO {
        apply_angular_impulse(entry, world, entry.record.angular_impulse, movable)?;
    }
    if entry.record.limit_side != 0
        && entry.record.limit_impulse > 0.0
        && let Some((direction, angular)) =
            limit_direction(&entry.joint, &geometry, entry.record.limit_side)
    {
        let impulse = direction * entry.record.limit_impulse;
        if angular {
            apply_angular_impulse(entry, world, impulse, movable)?;
        } else {
            apply_linear_impulse(entry, world, &geometry, impulse, movable)?;
        }
    }
    Ok(())
}

/// Projects one joint back onto its constraint manifold.
///
/// The linear, angular, and limit corrections are *composed* into one step per
/// body and applied once. Applying them one after another would be wrong: each of
/// them reads the pose this pass started from, so the later write would silently
/// discard the earlier correction.
fn project_entry(
    entry: &mut SdfJointEntry,
    world: &mut PhysicsWorld,
    config: SdfJointSolverConfig,
) -> Result<bool, SdfJointError> {
    let key = entry.joint.key();
    let pose_a = JointPose::read(world, key.body_a())?;
    let pose_b = JointPose::read(world, key.body_b())?;
    if !pose_a.movable && !pose_b.movable {
        return Ok(false);
    }
    let geometry = JointGeometry::resolve(&entry.joint, &pose_a, &pose_b)?;
    let share_a = pose_a.linear_share(&pose_b);
    let share_b = pose_b.linear_share(&pose_a);
    let angular_share_a = pose_a.angular_share(&pose_b);
    let angular_share_b = pose_b.angular_share(&pose_a);

    let mut step_a_nm = [0_i64; 3];
    let mut step_b_nm = [0_i64; 3];
    let mut turn_a = Vec3::ZERO;
    let mut turn_b = Vec3::ZERO;

    if let Some(step_nm) = project_linear(&geometry, &entry.joint, config) {
        step_a_nm = scale_step(step_nm, share_a);
        step_b_nm = scale_step(step_nm, -share_b);
    }
    if let Some(rotation) = project_angular(&geometry, &entry.joint, config) {
        turn_a += rotation * angular_share_a as f32;
        turn_b -= rotation * angular_share_b as f32;
    }
    match project_limit(&geometry, &entry.joint, entry.plan, config) {
        Some(LimitCorrection::Linear(step_nm)) => {
            let a = scale_step(step_nm, share_a);
            let b = scale_step(step_nm, -share_b);
            for index in 0..3 {
                step_a_nm[index] = step_a_nm[index].saturating_add(a[index]);
                step_b_nm[index] = step_b_nm[index].saturating_add(b[index]);
            }
        }
        Some(LimitCorrection::Angular(rotation)) => {
            turn_a += rotation * angular_share_a as f32;
            turn_b -= rotation * angular_share_b as f32;
        }
        None => {}
    }

    let moved_position = step_a_nm != [0_i64; 3] || step_b_nm != [0_i64; 3];
    if step_a_nm != [0_i64; 3] {
        set_position(world, key.body_a(), pose_a.position, step_a_nm)?;
    }
    if step_b_nm != [0_i64; 3] {
        set_position(world, key.body_b(), pose_b.position, step_b_nm)?;
    }
    let moved_rotation = turn_a != Vec3::ZERO || turn_b != Vec3::ZERO;
    if turn_a != Vec3::ZERO {
        turn_body(world, key.body_a(), turn_a)?;
    }
    if turn_b != Vec3::ZERO {
        turn_body(world, key.body_b(), turn_b)?;
    }
    Ok(moved_position || moved_rotation)
}

/// A positional correction produced by a limit row.
#[derive(Clone, Copy, Debug)]
enum LimitCorrection {
    Linear([i64; 3]),
    Angular(Vec3),
}

fn project_linear(
    geometry: &JointGeometry,
    joint: &SdfJoint,
    config: SdfJointSolverConfig,
) -> Option<[i64; 3]> {
    let mut target = geometry.separation_nm;
    if let SdfJointKind::Slider { axis, .. } = joint.kind() {
        let free = geometry.axes[axis as usize];
        let along = geometry.separation_along(free);
        for (index, component) in target.iter_mut().enumerate() {
            let projection = (i128::from(free.q16[index]) * i128::from(along)) >> 16;
            *component = clamp_i128(i128::from(*component) - projection);
        }
    }
    let squared = target.iter().fold(0_i128, |accumulator, value| {
        accumulator + i128::from(*value) * i128::from(*value)
    });
    let magnitude = integer_sqrt(squared);
    let slop = i128::from(config.linear_slop_nm());
    if magnitude <= slop {
        return None;
    }
    let excess = magnitude - slop;
    let mut step = [0_i64; 3];
    for index in 0..3 {
        let scaled = i128::from(target[index]) * excess * i128::from(config.position_bias_q16())
            / (magnitude * i128::from(SDF_JOINT_Q16_ONE));
        step[index] = clamp_i128(scaled);
    }
    Some(step)
}

fn project_angular(
    geometry: &JointGeometry,
    joint: &SdfJoint,
    config: SdfJointSolverConfig,
) -> Option<Vec3> {
    let mut constrained = [true, true, true];
    if let SdfJointKind::Hinge { axis, .. } = joint.kind() {
        constrained[axis as usize] = false;
    }
    let mut local = [0_i64; 3];
    let mut squared = 0_i128;
    for index in 0..3 {
        if constrained[index] {
            local[index] = geometry.rotation_q16[index];
            squared += i128::from(local[index]) * i128::from(local[index]);
        }
    }
    let magnitude = integer_sqrt(squared);
    let slop = i128::from(config.angular_slop_q16());
    if magnitude <= slop {
        return None;
    }
    let excess = magnitude - slop;
    let mut rotation = Vec3::ZERO;
    for index in 0..3 {
        if !constrained[index] {
            continue;
        }
        let scaled = i128::from(local[index]) * excess * i128::from(config.position_bias_q16())
            / (magnitude * i128::from(SDF_JOINT_Q16_ONE));
        rotation += geometry.axes[index].unit * q16_to_radians(clamp_i128(scaled));
    }
    Some(clamp_rotation(
        rotation,
        config.max_angular_correction_q16(),
    ))
}

fn project_limit(
    geometry: &JointGeometry,
    joint: &SdfJoint,
    plan: JointPlan,
    config: SdfJointSolverConfig,
) -> Option<LimitCorrection> {
    let bias = config.position_bias_q16();
    match joint.kind() {
        SdfJointKind::Hinge {
            axis,
            limit: Some(_),
        } => {
            let free = geometry.axes[axis as usize];
            let sine = geometry.rotation_q16[axis as usize];
            let cosine = geometry.cosine_q16;
            let above = (sine * plan.cos_max_q16 - cosine * plan.sin_max_q16) >> 16;
            let below = (sine * plan.cos_min_q16 - cosine * plan.sin_min_q16) >> 16;
            let (side, violation) = if above > 0 {
                (1_i64, above)
            } else if below < 0 {
                (-1_i64, -below)
            } else {
                return None;
            };
            let scaled = clamp_i128(
                i128::from(violation) * i128::from(bias) / i128::from(SDF_JOINT_Q16_ONE),
            );
            let magnitude =
                q16_to_radians(scaled).min(q16_to_radians(config.max_angular_correction_q16()));
            Some(LimitCorrection::Angular(
                free.unit * (side as f32) * magnitude,
            ))
        }
        SdfJointKind::Slider {
            axis,
            limit: Some(limit),
        } => {
            let free = geometry.axes[axis as usize];
            let travel_nm = geometry.separation_along(free);
            let [min_nm, max_nm] = limit.nanometres();
            let (side, violation) = if travel_nm > max_nm {
                (1_i64, travel_nm - max_nm)
            } else if travel_nm < min_nm {
                (-1_i64, min_nm - travel_nm)
            } else {
                return None;
            };
            let step = clamp_i128(
                i128::from(violation) * i128::from(bias) / i128::from(SDF_JOINT_Q16_ONE),
            )
            .min(config.max_linear_correction_nm());
            let mut displacement = [0_i64; 3];
            for (axis_index, component) in displacement.iter_mut().enumerate() {
                *component =
                    clamp_i128((i128::from(free.q16[axis_index]) * i128::from(step)) >> 16);
            }
            Some(LimitCorrection::Linear(
                displacement.map(|component| component * side),
            ))
        }
        _ => None,
    }
}

fn set_position(
    world: &mut PhysicsWorld,
    body: BodyHandle,
    base: Vec3,
    step_nm: [i64; 3],
) -> Result<(), SdfJointError> {
    let target = base
        + Vec3::new(
            nanometres_to_metres(step_nm[0]),
            nanometres_to_metres(step_nm[1]),
            nanometres_to_metres(step_nm[2]),
        );
    if !target.is_finite() {
        return Err(SdfJointError::InvalidBodyState(body));
    }
    if !world.bodies.set_position(body, target) {
        return Err(SdfJointError::SolverImpulseRejected(body));
    }
    Ok(())
}

fn turn_body(
    world: &mut PhysicsWorld,
    body: BodyHandle,
    rotation: Vec3,
) -> Result<(), SdfJointError> {
    if rotation == Vec3::ZERO {
        return Ok(());
    }
    let Some(orientation) = world.bodies.orientation(body) else {
        return Err(SdfJointError::InvalidBody(body));
    };
    let next = rotated(orientation, rotation);
    if !next.is_finite() {
        return Err(SdfJointError::InvalidBodyState(body));
    }
    if !world.bodies.set_orientation(body, next) {
        return Err(SdfJointError::InvalidBodyState(body));
    }
    Ok(())
}

fn scale_step(step_nm: [i64; 3], share: f64) -> [i64; 3] {
    step_nm.map(|component| clamp_i128((component as f64 * share).round() as i128))
}

// -------------------------------------------------------------------------
// Numeric helpers
// -------------------------------------------------------------------------

fn world_anchor_nm(pose: &JointPose, anchor: SdfJointAnchor) -> Result<[i64; 3], SdfJointError> {
    let local_nm = anchor.nanometres();
    let mut world = [0_i64; 3];
    for (row, slot) in world.iter_mut().enumerate() {
        let mut sum = 0_i128;
        for (axis, component) in local_nm.iter().enumerate() {
            sum += i128::from(pose.basis.column(axis)[row]) * i128::from(*component);
        }
        let value = i128::from(pose.position_nm[row]) + (sum >> 16);
        if value.abs() > i128::from(SDF_JOINT_MAX_ABS_COORD_NM) {
            return Err(SdfJointError::ArithmeticOverflow);
        }
        *slot = clamp_i128(value);
    }
    Ok(world)
}

fn relative_rotation(basis_a: SdfFixedBasis, basis_b: SdfFixedBasis) -> ([i64; 3], i64) {
    let mut matrix = [[0_i64; 3]; 3];
    for (row, cells) in matrix.iter_mut().enumerate() {
        for (column, cell) in cells.iter_mut().enumerate() {
            let mut sum = 0_i128;
            for (axis, component) in basis_b.column(column).iter().enumerate() {
                sum += i128::from(basis_a.column(row)[axis]) * i128::from(*component);
            }
            *cell = clamp_i128(sum >> 16);
        }
    }
    let rotation = [
        (matrix[2][1] - matrix[1][2]) / 2,
        (matrix[0][2] - matrix[2][0]) / 2,
        (matrix[1][0] - matrix[0][1]) / 2,
    ];
    let trace = matrix[0][0] + matrix[1][1] + matrix[2][2];
    (rotation, (trace - SDF_JOINT_Q16_ONE) / 2)
}

fn bias_velocity(config: SdfJointSolverConfig, dt_ns: i64, error_nm: i64) -> f32 {
    let scaled =
        i128::from(error_nm) * i128::from(config.bias_q16()) / i128::from(SDF_JOINT_Q16_ONE);
    let metres = scaled as f64 / SDF_JOINT_NM_PER_M as f64;
    -(metres / (dt_ns as f64 / SDF_JOINT_NS_PER_S as f64)) as f32
}

fn bias_angular(config: SdfJointSolverConfig, dt_ns: i64, error_q16: i64) -> f32 {
    let scaled =
        i128::from(error_q16) * i128::from(config.bias_q16()) / i128::from(SDF_JOINT_Q16_ONE);
    -(scaled as f64 / SDF_JOINT_Q16_ONE as f64 / (dt_ns as f64 / SDF_JOINT_NS_PER_S as f64)) as f32
}

fn effective_linear_mass(
    pose_a: &JointPose,
    pose_b: &JointPose,
    geometry: &JointGeometry,
    direction: Vec3,
) -> f32 {
    let inverse = pose_a.inverse_mass
        + pose_b.inverse_mass
        + rotational_mass(pose_a.inverse_inertia, geometry.lever_a, direction)
        + rotational_mass(pose_b.inverse_inertia, geometry.lever_b, direction);
    if inverse > 0.0 {
        1.0 / inverse
    } else {
        0.0
    }
}

fn effective_angular_mass(pose_a: &JointPose, pose_b: &JointPose, direction: Vec3) -> f32 {
    let inverse = direction.dot((pose_a.inverse_inertia + pose_b.inverse_inertia) * direction);
    if inverse > 0.0 {
        1.0 / inverse
    } else {
        0.0
    }
}

fn rotational_mass(inertia: Mat3, lever: Vec3, direction: Vec3) -> f32 {
    direction.dot((inertia * lever.cross(direction)).cross(lever))
}

fn inverse_inertia_world(orientation: Quat, inertia: Vec3) -> Mat3 {
    let rotation = Mat3::from_quat(orientation);
    rotation * Mat3::from_diagonal(inertia.max(Vec3::ZERO)) * rotation.transpose()
}

fn matrix_trace(matrix: Mat3) -> f64 {
    f64::from(matrix.x_axis.x) + f64::from(matrix.y_axis.y) + f64::from(matrix.z_axis.z)
}

fn is_movable(properties: MassProperties) -> bool {
    properties.inv_mass != 0.0 || properties.inv_inertia != Vec3::ZERO
}

const fn body_order(body: BodyHandle) -> (u32, u32) {
    (body.index(), body.generation())
}

fn quantize_time_step(dt: f32) -> Result<i64, SdfJointError> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err(SdfJointError::InvalidTimeStep);
    }
    let nanoseconds = f64::from(dt) * SDF_JOINT_NS_PER_S as f64;
    if !nanoseconds.is_finite() || nanoseconds < 1.0 || nanoseconds > SDF_JOINT_MAX_DT_NS as f64 {
        return Err(SdfJointError::InvalidTimeStep);
    }
    Ok((nanoseconds.round() as i64).max(1))
}

fn quantize_position(position: Vec3) -> Option<[i64; 3]> {
    let mut quantized = [0_i64; 3];
    for index in 0..3 {
        let value = f64::from(position[index]) * SDF_JOINT_NM_PER_M as f64;
        if !value.is_finite() || value.abs() > SDF_JOINT_MAX_ABS_COORD_NM as f64 {
            return None;
        }
        quantized[index] = value.round() as i64;
    }
    Some(quantized)
}

fn metres(value_nm: [i64; 3]) -> Vec3 {
    Vec3::new(
        nanometres_to_metres(value_nm[0]),
        nanometres_to_metres(value_nm[1]),
        nanometres_to_metres(value_nm[2]),
    )
}

fn nanometres_to_metres(value: i64) -> f32 {
    (value as f64 / SDF_JOINT_NM_PER_M as f64) as f32
}

fn q16_to_radians(value: i64) -> f32 {
    (value as f64 / SDF_JOINT_Q16_ONE as f64) as f32
}

fn clamp_rotation(rotation: Vec3, limit_q16: i64) -> Vec3 {
    let limit = q16_to_radians(limit_q16);
    let length = rotation.length();
    if length > limit && length > 0.0 {
        rotation * (limit / length)
    } else {
        rotation
    }
}

fn clamp_i128(value: i128) -> i64 {
    i64::try_from(value).unwrap_or(if value > 0 { i64::MAX } else { i64::MIN })
}

fn integer_sqrt(value: i128) -> i128 {
    if value <= 0 {
        return 0;
    }
    let mut remainder = value;
    let mut root = 0_i128;
    let mut bit = 1_i128 << 126;
    while bit > remainder {
        bit >>= 2;
    }
    while bit != 0 {
        if remainder >= root + bit {
            remainder -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    root
}
