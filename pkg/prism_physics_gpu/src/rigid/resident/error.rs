//! Typed failures of the device-resident rigid stepper.
//!
//! Every failure mode of [`GpuResidentRigidWorld`](super::GpuResidentRigidWorld)
//! is a variant here: nothing is signalled by a log line, a silently clamped
//! count, or a `NaN` that propagates into the world. Construction failures are
//! reported synchronously, and the two runtime failures — a capacity overflow
//! and a contact pair the narrow phase cannot represent — are deliberately
//! *latched*: the device records the condition while the frame is being
//! recorded, the host observes it on a later non-blocking poll, and every later
//! [`step`](super::GpuResidentRigidWorld::step) returns
//! [`ResidentRigidError::WorldPoisoned`] until the caller rebuilds. That keeps
//! the step path free of host synchronisation points without ever continuing
//! from a frame whose contacts were truncated.
//!
//! Device-level failures — a lost adapter, a refused allocation, an
//! unobservable wait — are a third kind: they are not a property of the scene,
//! so they are reported as [`ResidentRigidError::DeviceFault`] carrying the
//! [`GpuFault`] the context latched. Like the other two they are terminal for
//! this world: no partially-solved frame is continued, and recovery means
//! rebuilding from `CPU`-authoritative state on a new context.

use core::fmt;
use std::error::Error;

use crate::context::GpuFault;

/// A failure of the device-resident rigid pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentRigidError {
    /// The world was built with fewer than two bodies.
    ///
    /// The resident hierarchy needs at least two leaves; a one-body world has
    /// no traversal and would never produce a contact.
    TooFewBodies {
        /// The body count supplied.
        bodies: usize,
    },
    /// The world was built with more bodies than the `u32` index space allows.
    TooManyBodies {
        /// The body count supplied.
        bodies: usize,
    },
    /// A configuration or body field was outside its supported domain.
    InvalidInput {
        /// Which input was rejected, as a short static description.
        what: &'static str,
        /// Why it was rejected.
        reason: &'static str,
    },
    /// A body carried a shape the narrow phase has no exact manifold for.
    ///
    /// Supported shapes are spheres, boxes, and halfspaces; anything else
    /// (capsules, convex hulls, triangle meshes) belongs to the host-side
    /// narrow phase, which produces manifolds the resident path does not consume.
    UnsupportedShape {
        /// Human-readable name of the rejected shape.
        shape: &'static str,
    },
    /// The scene contains a shape *pair* the resident narrow phase cannot solve.
    ///
    /// Currently every non-halfspace pair is rejected: the resident kernel
    /// solves sphere/sphere, sphere/halfspace, and box/halfspace exactly, and a
    /// box/sphere or box/box pair would need a feature-clipped manifold.
    /// Rejecting the scene is the fail-closed alternative to inventing contacts.
    UnsupportedPair {
        /// Shape of the first body, as a short static name.
        a: &'static str,
        /// Shape of the second body, as a short static name.
        b: &'static str,
    },
    /// The scene carried more joints than the configuration reserved slots for.
    ///
    /// Joint capacity defaults to zero, which is how the feature stays off for
    /// a caller that never asked for it: an empty list at zero capacity is
    /// legal, any joint at all is this error.
    JointCapacityExceeded {
        /// The number of joints supplied.
        joints: usize,
        /// The configured joint capacity.
        capacity: u32,
    },
    /// A joint named a body index that is not in the scene.
    JointBodyOutOfRange {
        /// Index of the offending joint in the authored list.
        joint: usize,
        /// The body index it named.
        body: usize,
        /// The number of bodies in the scene.
        bodies: usize,
    },
    /// A joint connected two bodies that can neither move.
    ///
    /// Such a constraint has nothing to solve — both ends are immovable — and
    /// the solver would discard it every iteration, so it is a modelling error
    /// rather than a silently ignored joint.
    JointBetweenStaticBodies {
        /// Index of the offending joint in the authored list.
        joint: usize,
        /// The first body index.
        body_a: usize,
        /// The second body index.
        body_b: usize,
    },
    /// A revolute joint's axis had no direction.
    ///
    /// Without an axis the hinge plane is undefined and any two perpendicular
    /// directions would be an invented constraint.
    DegenerateJointAxis {
        /// Index of the offending joint in the authored list.
        joint: usize,
    },
    /// A joint field was outside its supported domain.
    JointInvalid {
        /// Index of the offending joint in the authored list.
        joint: usize,
        /// Which field was rejected, as a short static description.
        what: &'static str,
        /// Why it was rejected.
        reason: &'static str,
    },
    /// A joint handle addressed a slot this world never handed out.
    ///
    /// Handles are minted by
    /// [`add_joint`](super::GpuResidentRigidWorld::add_joint); a slot index at or
    /// past the configured joint capacity is not one of them. This is what a
    /// handle from a *different* world, or a forged one, looks like.
    JointHandleUnknown {
        /// The slot the handle named.
        slot: u32,
    },
    /// A joint handle named a slot that is not live at that generation.
    ///
    /// A handle is a `(slot, generation)` pair. Removing a joint bumps the slot's
    /// generation, so the same handle used twice — the duplicate case — and a
    /// handle whose slot has since been reused by a *different* joint are both
    /// this error rather than a silent removal of the wrong joint.
    JointHandleReleased {
        /// The slot the handle named.
        slot: u32,
        /// The generation the handle was minted at.
        generation: u32,
    },
    /// A body handle addressed a slot this world never handed out.
    ///
    /// Handles are minted by
    /// [`add_body`](super::GpuResidentRigidWorld::add_body); a slot index at or
    /// past the configured body capacity is not one of them. This is what a
    /// handle from a *different* world, or a forged one, looks like.
    BodyHandleUnknown {
        /// The slot the handle named.
        slot: u32,
    },
    /// A body handle named a slot that is not live at that generation.
    ///
    /// A handle is a `(slot, generation)` pair. Removing a body bumps the slot's
    /// generation, so the same handle used twice — the duplicate case — and a
    /// handle whose slot has since been reused by a *different* body are both
    /// this error rather than a silent removal of the wrong body.
    BodyHandleReleased {
        /// The slot the handle named.
        slot: u32,
        /// The generation the handle was minted at.
        generation: u32,
    },
    /// A body could not be added because every configured slot is live.
    ///
    /// Body capacity is fixed at construction so the bind groups, the joint row
    /// table, and the hierarchy's leaf set survive mutation; growing it means
    /// rebuilding the world. Nothing is mutated by the refused add.
    BodyCapacityExceeded {
        /// The number of live bodies the add would have produced.
        bodies: usize,
        /// The configured body capacity.
        capacity: u32,
    },
    /// The per-frame pair capacity was exceeded.
    ///
    /// The frame that overflowed is not continued: the device clamps its work
    /// to capacity so the recorded passes stay in bounds, and the host latches
    /// this error once it observes the counter.
    PairCapacityExceeded {
        /// The configured pair capacity.
        capacity: u32,
    },
    /// The per-frame contact-point incidence capacity was exceeded.
    ///
    /// This indicates more contact points among the bodies than the buffer can
    /// address; it is a modelling error (too many simultaneous contacts for the
    /// configured capacity), not a numerical one.
    IncidenceCapacityExceeded {
        /// The configured incidence capacity.
        capacity: u32,
    },
    /// The narrow phase met a pair it could not represent at runtime.
    ///
    /// Construction rejects unsupported *shape pairs*, so this can only fire if
    /// a body's shape kind changed underneath the world, which the resident
    /// path does not permit.
    UnsupportedPairAtRuntime,
    /// The device that owns this world failed.
    ///
    /// The payload is the typed, first-wins [`GpuFault`] the context latched, so
    /// the message names the pass that observed the failure (a readback map, the
    /// metrics poll) and distinguishes a lost device from an allocation refusal.
    /// The world cannot continue on that device: the correct response is to drop
    /// it and rebuild on a fresh context, not to retry the step.
    DeviceFault {
        /// The fault the context latched.
        fault: GpuFault,
    },
    /// A previous frame latched a failure, and the world refuses to advance.
    ///
    /// The payload names the first latched condition. The caller must rebuild a
    /// world (for example with a larger capacity) to continue.
    WorldPoisoned {
        /// The first failure the world latched.
        first: LatchedFailure,
    },
}

/// The condition that poisoned a resident world.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LatchedFailure {
    /// The frame's candidate pair count exceeded the pair capacity.
    PairCapacity,
    /// The frame's contact point count exceeded the incidence capacity.
    IncidenceCapacity,
    /// The narrow phase met an unsupported shape pair.
    UnsupportedPair,
}

impl LatchedFailure {
    /// A short static description, used in error messages and assertions.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            LatchedFailure::PairCapacity => "candidate pair capacity exceeded",
            LatchedFailure::IncidenceCapacity => "contact incidence capacity exceeded",
            LatchedFailure::UnsupportedPair => "unsupported contact shape pair",
        }
    }
}

impl fmt::Display for ResidentRigidError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ResidentRigidError::TooFewBodies { bodies } => write!(
                f,
                "resident rigid world needs at least two bodies, got {bodies}"
            ),
            ResidentRigidError::TooManyBodies { bodies } => write!(
                f,
                "resident rigid world body count {bodies} exceeds the u32 index space"
            ),
            ResidentRigidError::InvalidInput { what, reason } => {
                write!(f, "invalid {what}: {reason}")
            }
            ResidentRigidError::UnsupportedShape { shape } => {
                write!(f, "unsupported body shape: {shape}")
            }
            ResidentRigidError::UnsupportedPair { a, b } => write!(
                f,
                "unsupported contact pair: {a} against {b} has no resident manifold kernel"
            ),
            ResidentRigidError::JointCapacityExceeded { joints, capacity } => write!(
                f,
                "scene authored {joints} joints but the configured joint capacity is {capacity}"
            ),
            ResidentRigidError::JointBodyOutOfRange {
                joint,
                body,
                bodies,
            } => write!(
                f,
                "joint {joint} names body {body}, but the scene has {bodies} bodies"
            ),
            ResidentRigidError::JointBetweenStaticBodies {
                joint,
                body_a,
                body_b,
            } => write!(
                f,
                "joint {joint} connects two immovable bodies ({body_a} and {body_b})"
            ),
            ResidentRigidError::DegenerateJointAxis { joint } => {
                write!(f, "joint {joint} has a revolute axis with no direction")
            }
            ResidentRigidError::JointInvalid {
                joint,
                what,
                reason,
            } => write!(f, "invalid {what} on joint {joint}: {reason}"),
            ResidentRigidError::JointHandleUnknown { slot } => write!(
                f,
                "joint handle names slot {slot}, which this world never issued"
            ),
            ResidentRigidError::JointHandleReleased { slot, generation } => write!(
                f,
                "joint handle for slot {slot} at generation {generation} has already been removed"
            ),
            ResidentRigidError::BodyHandleUnknown { slot } => write!(
                f,
                "body handle names slot {slot}, which this world never issued"
            ),
            ResidentRigidError::BodyHandleReleased { slot, generation } => write!(
                f,
                "body handle for slot {slot} at generation {generation} has already been removed"
            ),
            ResidentRigidError::BodyCapacityExceeded { bodies, capacity } => write!(
                f,
                "adding a body would hold {bodies} bodies but the configured body capacity is \
                 {capacity}"
            ),
            ResidentRigidError::PairCapacityExceeded { capacity } => write!(
                f,
                "candidate pairs exceeded the resident capacity of {capacity}"
            ),
            ResidentRigidError::IncidenceCapacityExceeded { capacity } => {
                write!(
                    f,
                    "contact incidence exceeded the resident capacity of {capacity}"
                )
            }
            ResidentRigidError::UnsupportedPairAtRuntime => {
                f.write_str("narrow phase met an unsupported contact shape pair")
            }
            ResidentRigidError::DeviceFault { fault } => {
                write!(f, "resident rigid world cannot continue: {fault}")
            }
            ResidentRigidError::WorldPoisoned { first } => write!(
                f,
                "resident rigid world is poisoned after {} and refuses to step",
                first.as_str()
            ),
        }
    }
}

impl Error for ResidentRigidError {}
