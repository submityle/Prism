//! Physics-side components consumed by the ECS-driven contact pipeline.
//!
//! The layer is deliberately plain data: nothing here knows about
//! [`PhysicsWorld`](prism_physics_core::PhysicsWorld), the contact cache, or the
//! schedule. Extraction (see [`crate::SdfPhysicsRuntime`]) is the only reader,
//! and write-back is the only writer apart from the authoring side, which keeps
//! the ownership boundary unambiguous:
//!
//! * authored by the game: [`SdfRigidBody`], [`SdfColliderShape`];
//! * authored and integrated by the game: [`SdfBodyState`];
//! * owned by the physics tick (write-back only): [`SdfSleepFlag`].
//!
//! Every body that participates must carry [`SdfRigidBody`],
//! [`SdfColliderShape`], and [`SdfBodyState`]. A body without
//! [`SdfColliderShape`] is invisible to the physics tick, which is the supported
//! way to tag simulation-excluded entities.

use prism_ecs::component::Component;
use prism_ecs::entity::Entity;

use crate::sdf::{SdfJointAnchor, SdfJointKind};

/// Inverse mass and inverse principal inertia of one simulated body.
///
/// The values use the physics kernel's inverse convention, so a static body is
/// exactly `inv_mass == 0.0` with a zero inverse inertia. Storing inverses keeps
/// extraction allocation-free and makes the immovable test exact rather than a
/// floating-point comparison against a large mass.
///
/// The fields are validated during extraction: a non-finite or negative value is
/// rejected before the contact cache sees it, so a malformed component can never
/// turn into a silently ignored body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfRigidBody {
    /// Inverse mass in `1/kg`; exactly `0.0` marks an immovable body.
    pub inv_mass: f32,
    /// Inverse principal inertia on the body axes, in `1/(kg*m^2)`.
    pub inv_inertia: [f32; 3],
    /// Linear velocity damping applied by the integrator, per second.
    pub linear_damping: f32,
    /// Angular velocity damping applied by the integrator, per second.
    pub angular_damping: f32,
}

impl SdfRigidBody {
    /// An immovable body: infinite mass, infinite inertia, no damping.
    ///
    /// A body with this component still generates contacts; it simply never
    /// receives an impulse, which is what the solver means by `immovable`.
    #[must_use]
    pub const fn immovable() -> Self {
        Self {
            inv_mass: 0.0,
            inv_inertia: [0.0; 3],
            linear_damping: 0.0,
            angular_damping: 0.0,
        }
    }

    /// Whether the body is immovable under the solver's exact-zero rule.
    #[must_use]
    pub fn is_immovable(&self) -> bool {
        self.inv_mass == 0.0 && self.inv_inertia == [0.0; 3]
    }

    /// Linear damping as stored; convenience for extraction.
    #[must_use]
    pub const fn damping(&self) -> (f32, f32) {
        (self.linear_damping, self.angular_damping)
    }
}

impl Default for SdfRigidBody {
    fn default() -> Self {
        Self::immovable()
    }
}

impl Component for SdfRigidBody {}

/// Collision shape of one body, in millimetres on the body frame.
///
/// One enum instead of three marker components keeps the shape unambiguous: an
/// entity can never carry a box and a sphere at the same time, so extraction
/// needs no precedence rule and the published pair descriptors are a pure
/// function of the component set.
///
/// Variants are ordered, and the ordering is load-bearing: extraction sorts by
/// shape first, so a scene registered in any order extracts the same canonical
/// sequence.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum SdfColliderShape {
    /// Oriented box with the given half extents on the body axes.
    OrientedBox {
        /// Half extents on the body `X`, `Y`, `Z` axes, in millimetres.
        half_extents_mm: [u32; 3],
    },
    /// Sphere centred on the body origin; feeds the sphere-batch channel.
    SphereBatch {
        /// Sphere radius in millimetres; must be non-zero.
        radius_mm: u32,
    },
    /// Capsule swept around the local `X` segment.
    Capsule {
        /// Half length of the segment along local `X`, in millimetres.
        half_segment_mm: u32,
        /// Sweep radius in millimetres.
        radius_mm: u32,
    },
}

impl SdfColliderShape {
    /// Builds an oriented-box shape.
    #[must_use]
    pub const fn oriented_box(half_extents_mm: [u32; 3]) -> Self {
        Self::OrientedBox { half_extents_mm }
    }

    /// Builds a sphere-batch shape.
    #[must_use]
    pub const fn sphere_batch(radius_mm: u32) -> Self {
        Self::SphereBatch { radius_mm }
    }

    /// Builds a capsule shape.
    #[must_use]
    pub const fn capsule(half_segment_mm: u32, radius_mm: u32) -> Self {
        Self::Capsule {
            half_segment_mm,
            radius_mm,
        }
    }

    /// Radius of a sphere or capsule shape, in millimetres; `None` for a box.
    #[must_use]
    pub const fn radius_mm(&self) -> Option<u32> {
        match *self {
            Self::OrientedBox { .. } => None,
            Self::SphereBatch { radius_mm } | Self::Capsule { radius_mm, .. } => Some(radius_mm),
        }
    }

    /// Number of bounding-box corners used by coarse rejection; `None` means the
    /// shape is not expressible as a box.
    #[must_use]
    pub const fn half_extents_mm(&self) -> Option<[u32; 3]> {
        match *self {
            Self::OrientedBox { half_extents_mm } => Some(half_extents_mm),
            Self::SphereBatch { radius_mm } => Some([radius_mm; 3]),
            Self::Capsule {
                half_segment_mm,
                radius_mm,
            } => Some([
                half_segment_mm.saturating_add(radius_mm),
                radius_mm,
                radius_mm,
            ]),
        }
    }
}

impl Component for SdfColliderShape {}

/// Pose and velocity of one body, in metres and radians per second.
///
/// This component is authoritative: every tick extracts it into the mirror
/// [`PhysicsWorld`](prism_physics_core::PhysicsWorld), and the tick writes the
/// post-solve result back into it at exactly one point. Because the mirror is
/// rebuilt from this component each tick, an unwritten tick leaves the
/// simulation state untouched rather than half-advanced.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfBodyState {
    /// Body origin in world metres.
    pub position: [f32; 3],
    /// Body orientation as a `[x, y, z, w]` unit quaternion.
    pub orientation: [f32; 4],
    /// Linear velocity in metres per second.
    pub linear_velocity: [f32; 3],
    /// Angular velocity in radians per second.
    pub angular_velocity: [f32; 3],
}

impl SdfBodyState {
    /// A body at rest at the world origin, with identity orientation.
    #[must_use]
    pub const fn at_rest(position: [f32; 3]) -> Self {
        Self {
            position,
            orientation: [0.0, 0.0, 0.0, 1.0],
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
        }
    }

    /// A body at the given pose, at rest.
    #[must_use]
    pub const fn with_position(position: [f32; 3]) -> Self {
        Self::at_rest(position)
    }

    /// Whether every stored component is finite.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        let quaternion_ok =
            self.orientation.iter().all(|value| value.is_finite()) && self.orientation != [0.0; 4];
        quaternion_ok
            && self.position.iter().all(|value| value.is_finite())
            && self.linear_velocity.iter().all(|value| value.is_finite())
            && self.angular_velocity.iter().all(|value| value.is_finite())
    }

    /// Linear speed without a square root, for exact threshold tests.
    #[must_use]
    pub fn linear_speed_squared(&self) -> f32 {
        let [x, y, z] = self.linear_velocity;
        x * x + y * y + z * z
    }
}

impl Default for SdfBodyState {
    fn default() -> Self {
        Self::at_rest([0.0; 3])
    }
}

impl Component for SdfBodyState {}

/// Mirror of the contact cache's sleep bookkeeping for one body.
///
/// The flag is written back by the physics tick and must not be authored: the
/// cache owns the decision, and a stale authored value would desynchronise the
/// two views without affecting the simulation. Entities without this component
/// are still simulated; they simply get no readable sleep state.
///
/// The thresholds behind `quiet_ticks` come from
/// [`SdfSleepConfig`](crate::SdfSleepConfig): a body sleeps once it keeps at
/// least one contact while its linear speed stays at or below
/// `linear_speed_m_s`, its angular speed at or below `angular_speed_rad_s`, and
/// its penetration neither grows nor recovers faster than `penetration_drift_m`
/// for `quiet_ticks` consecutive ticks.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SdfSleepFlag {
    /// Whether the cache currently treats the body as asleep.
    pub sleeping: bool,
    /// Consecutive quiet ticks observed by the cache for this body.
    pub quiet_ticks: u32,
}

impl Component for SdfSleepFlag {}

/// Authoring record for one joint between two simulated bodies.
///
/// This is the entity-space half of [`SdfJoint`](crate::SdfJoint): the author
/// names the two entities, and the tick maps them to a canonical
/// [`BodyHandle`](prism_physics_core::BodyHandle) rank before the joint ever
/// reaches the solver. Entity ids are therefore a *lookup* here and never a
/// cache key — the solver keys joints by handle pair and slot, which keeps the
/// solve independent of the order entities were spawned in.
///
/// A joint whose endpoints are not both extracted this tick is rejected, not
/// skipped: silently dropping a constraint would let the bodies separate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfJoint {
    /// One endpoint.
    pub first: Entity,
    /// The other endpoint.
    pub second: Entity,
    /// Disambiguates several joints over the same pair of bodies.
    pub slot: u32,
    /// The degrees of freedom this joint keeps.
    pub kind: SdfJointKind,
    /// Anchor on `first`, in its body-local frame.
    pub anchor_a: SdfJointAnchor,
    /// Anchor on `second`, in its body-local frame.
    pub anchor_b: SdfJointAnchor,
}

impl SdfJoint {
    /// Builds a joint record.
    #[must_use]
    pub const fn new(
        first: Entity,
        second: Entity,
        slot: u32,
        kind: SdfJointKind,
        anchor_a: SdfJointAnchor,
        anchor_b: SdfJointAnchor,
    ) -> Self {
        Self {
            first,
            second,
            slot,
            kind,
            anchor_a,
            anchor_b,
        }
    }
}

impl Component for SdfJoint {}
