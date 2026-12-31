//! Joints between resident bodies, and the runtime slot table they live in.
//!
//! A joint is either authored with the scene or added later by
//! [`add_joint`](super::GpuResidentRigidWorld::add_joint), which mints a
//! [`ResidentJointHandle`]; [`remove_joint`](super::GpuResidentRigidWorld::remove_joint)
//! retires one. Both mutate the world *between* frames: the joint table is a slot
//! table of `joint_capacity` entries, a retired slot is tagged
//! [`JOINT_KIND_DEAD`] and skipped by every joint kernel, and the connectivity
//! the sleep stage walks is re-baked from the live set. Nothing here retargets a
//! live joint: a joint's reference pose is the pose it was authored in, so
//! changing its anchors means removing it and adding it again.
//!
//! Two kinds exist, both of which remove three translational degrees of freedom
//! by driving two local anchors to the same world point:
//!
//! * [`ResidentJoint::Ball`] leaves all three rotations free, with an optional
//!   cone limit on the relative swing of the two bodies.
//! * [`ResidentJoint::Revolute`] additionally keeps the two hinge axes
//!   collinear, leaving one rotation free, with an optional angular limit about
//!   that axis and an optional effort-capped motor.
//!
//! # Reference pose
//!
//! Both limits are measured against the pose the scene was authored in, so the
//! packed joint table carries each body's construction orientation. A cone limit
//! of zero therefore means "hold the authored relative orientation", not "hold
//! the identity rotation", and a revolute limit of `(-0.1, 0.1)` is a stop ten
//! degrees either side of the authored hinge angle.
//!
//! # What is rejected
//!
//! Validation runs before any device allocation, so a rejected scene allocates
//! nothing. See [`validate_joints`] for the exact list.

use glam::{Quat, Vec3};

use super::error::ResidentRigidError;
use super::layout::{
    GpuJoint, JOINT_FLAG_LIMIT, JOINT_FLAG_MOTOR, JOINT_KIND_BALL, JOINT_KIND_REVOLUTE,
};
use super::scene::ResidentBody;

/// One full turn, the widest interval a revolute limit may name.
const FULL_TURN: f32 = core::f32::consts::TAU;

/// A bounded angular drive on a [`ResidentJoint::Revolute`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResidentJointMotor {
    /// Target relative angular velocity about the hinge axis, in radians per
    /// second. The drive pushes toward this value in either direction.
    pub target_velocity: f32,
    /// Largest torque the drive may apply, in newton-metres.
    ///
    /// The solver clamps the accumulated motor impulse to `max_effort * h` per
    /// substep, so the drive can be overpowered by a load heavier than it.
    pub max_effort: f32,
}

/// A validated passive damping coefficient for one joint.
///
/// The coefficient is a physical viscous-damping term, not a solver knob and not
/// a decay factor: it maps the joint's *free* relative motion to a generalized
/// force, so a ball joint feels `c` newton-metres per radian per second of
/// relative swing and a revolute joint feels `c` about its free hinge axis. The
/// solve below is backward Euler, so the discrete decay of a single substep is
/// `1 / (1 + h * c / W)` — bounded by one for every non-negative `c`, which is
/// why a large coefficient damps hard instead of flipping the velocity sign.
///
/// Zero is a valid, and the default, coefficient: it costs one row of zeros and
/// leaves a scene bit-identical to a world built before this term existed.
///
/// Damping acts only on the degrees of freedom the joint *leaves free*. A ball
/// joint's three rotations and a revolute joint's hinge are free; the point
/// constraint they both carry is not, so damping cannot pull an anchor apart.
/// See the [damping contract](super) for the exact formula.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct ResidentJointDamping {
    coefficient: f32,
}

impl ResidentJointDamping {
    /// No damping. Bit-identical to a world built without the term.
    pub const ZERO: Self = Self { coefficient: 0.0 };

    /// Constructs a damping coefficient.
    ///
    /// # Errors
    ///
    /// Returns [`ResidentRigidError::InvalidInput`] unless the coefficient is
    /// finite and non-negative: a negative coefficient would pump energy into the
    /// joint, and a non-finite one would poison every body it touches.
    pub fn new(coefficient: f32) -> Result<Self, ResidentRigidError> {
        if !coefficient.is_finite() || coefficient < 0.0 {
            return Err(ResidentRigidError::InvalidInput {
                what: "joint damping",
                reason: "coefficient must be finite and non-negative",
            });
        }
        Ok(Self { coefficient })
    }

    /// The physical damping coefficient, in `N*m*s/rad`.
    #[must_use]
    pub const fn coefficient(self) -> f32 {
        self.coefficient
    }

    /// Reconstructs a coefficient the world already validated.
    ///
    /// Only the host mirror of the device table uses this: every value it holds
    /// arrived through [`new`](Self::new), so re-validating would turn an
    /// infallible read into an impossible error.
    pub(crate) const fn from_coefficient(coefficient: f32) -> Self {
        Self { coefficient }
    }
}

/// Which kind of joint a [`ResidentJoint`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentJointKind {
    /// Point coincidence: three rotational degrees of freedom remain.
    Ball,
    /// Point coincidence plus a shared axis: one rotation remains.
    Revolute,
}

impl ResidentJointKind {
    /// A short static name, used in error messages and assertions.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            ResidentJointKind::Ball => "ball joint",
            ResidentJointKind::Revolute => "revolute joint",
        }
    }

    /// The device-side kind tag.
    #[must_use]
    pub(crate) const fn tag(self) -> u32 {
        match self {
            ResidentJointKind::Ball => JOINT_KIND_BALL,
            ResidentJointKind::Revolute => JOINT_KIND_REVOLUTE,
        }
    }
}

/// A joint authored at world construction.
///
/// Anchors are in each body's local frame, and both are driven to one world
/// point. They do not have to coincide when the scene is authored: a joint whose
/// anchors start apart closes the gap on the first substep, which is a
/// legitimate way to author a "snap together" mechanism but produces a visible
/// velocity spike. The resident stepper does not reject it, because the same
/// pose is a normal transient when a scene is restarted mid-motion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ResidentJoint {
    /// A ball joint: the anchors coincide, all rotations are free.
    Ball {
        /// Index of the first body in the scene.
        body_a: u32,
        /// Index of the second body in the scene.
        body_b: u32,
        /// Anchor in body `a`'s local frame, in metres.
        anchor_a: Vec3,
        /// Anchor in body `b`'s local frame, in metres.
        anchor_b: Vec3,
        /// Optional cone half-angle in radians, measured from the authored
        /// relative orientation. Must be within `[0, PI]`.
        cone_limit: Option<f32>,
    },
    /// A revolute joint: the anchors coincide and the axes stay collinear.
    Revolute {
        /// Index of the first body in the scene.
        body_a: u32,
        /// Index of the second body in the scene.
        body_b: u32,
        /// Anchor in body `a`'s local frame, in metres.
        anchor_a: Vec3,
        /// Anchor in body `b`'s local frame, in metres.
        anchor_b: Vec3,
        /// Hinge axis in body `a`'s local frame. Need not be normalised, but
        /// must have a direction.
        ///
        /// Body `b`'s matching axis is derived from the two construction
        /// orientations, so the hinge is collinear by construction rather than
        /// by a coincidence the caller has to maintain.
        axis: Vec3,
        /// Optional angular stop `(lower, upper)` in radians about the hinge
        /// axis, relative to the authored hinge angle.
        limit: Option<(f32, f32)>,
        /// Optional effort-capped drive about the hinge axis.
        motor: Option<ResidentJointMotor>,
    },
}

impl ResidentJoint {
    /// The index of the first body this joint connects.
    #[must_use]
    pub const fn body_a(&self) -> u32 {
        match *self {
            ResidentJoint::Ball { body_a, .. } | ResidentJoint::Revolute { body_a, .. } => body_a,
        }
    }

    /// The index of the second body this joint connects.
    #[must_use]
    pub const fn body_b(&self) -> u32 {
        match *self {
            ResidentJoint::Ball { body_b, .. } | ResidentJoint::Revolute { body_b, .. } => body_b,
        }
    }

    /// Which kind of joint this is.
    #[must_use]
    pub const fn kind(&self) -> ResidentJointKind {
        match *self {
            ResidentJoint::Ball { .. } => ResidentJointKind::Ball,
            ResidentJoint::Revolute { .. } => ResidentJointKind::Revolute,
        }
    }

    /// The anchors and the axis, in the order the validator and packer read
    /// them.
    fn anchors(&self) -> (Vec3, Vec3) {
        match *self {
            ResidentJoint::Ball {
                anchor_a, anchor_b, ..
            }
            | ResidentJoint::Revolute {
                anchor_a, anchor_b, ..
            } => (anchor_a, anchor_b),
        }
    }
}

/// A minted reference to one live slot of the world's joint table.
///
/// A handle is the only way to name a joint that was added at runtime, and it is
/// minted by [`add_joint`](super::GpuResidentRigidWorld::add_joint) — a caller
/// cannot construct one from an index, so it cannot name a slot the world never
/// issued.
///
/// # What it promises
///
/// * The handle names one joint, not one slot forever. Removing the joint bumps
///   the slot's generation, so a stale handle is rejected by
///   [`remove_joint`](super::GpuResidentRigidWorld::remove_joint) with
///   [`ResidentRigidError::JointHandleReleased`] instead of removing the joint
///   that later took the slot.
/// * The handle names one joint in one world. It carries the id of the world that
///   minted it, so handing it to a different world is rejected with
///   [`ResidentRigidError::JointHandleUnknown`] rather than removing whatever
///   joint happens to occupy the same slot there.
/// * Slots are reused last-in-first-out, so an add/remove/add cycle reuses the
///   same slot deterministically rather than depending on allocation order.
/// * Generation numbers are `u32` and wrap after 2^32 removals of one slot. The
///   world makes no attempt to detect that: a handle used 4 billion removals
///   later is indistinguishable from a fresh one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ResidentJointHandle {
    slot: u32,
    generation: u32,
    world: u64,
}

impl ResidentJointHandle {
    /// The slot this handle names, for diagnostics.
    #[must_use]
    pub const fn slot(&self) -> u32 {
        self.slot
    }

    /// The generation this handle was minted at, for diagnostics.
    #[must_use]
    pub const fn generation(&self) -> u32 {
        self.generation
    }

    /// The id of the world that minted this handle, for diagnostics.
    #[must_use]
    pub const fn world(&self) -> u64 {
        self.world
    }

    /// Mints a handle for `slot` at `generation` in `world`.
    pub(crate) const fn new(slot: u32, generation: u32, world: u64) -> Self {
        Self {
            slot,
            generation,
            world,
        }
    }
}

/// A joint as the device holds it, read back by
/// [`GpuResidentRigidWorld::read_joints`](super::GpuResidentRigidWorld::read_joints).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResidentJointSnapshot {
    /// Which kind of joint this is.
    pub kind: ResidentJointKind,
    /// Index of the first body.
    pub body_a: u32,
    /// Index of the second body.
    pub body_b: u32,
    /// Anchor in body `a`'s local frame.
    pub anchor_a: Vec3,
    /// Anchor in body `b`'s local frame.
    pub anchor_b: Vec3,
    /// Hinge axis in body `a`'s frame; zero for a ball joint.
    pub axis_a: Vec3,
    /// The same world axis in body `b`'s frame; zero for a ball joint.
    pub axis_b: Vec3,
    /// The revolute stop, if the joint has one.
    pub limit: Option<(f32, f32)>,
    /// The ball cone half-angle, if the joint has one.
    pub cone_limit: Option<f32>,
    /// The motor drive, if the joint has one.
    pub motor: Option<ResidentJointMotor>,
}

impl ResidentJointSnapshot {
    /// Decodes one packed joint.
    pub(crate) fn from_gpu(
        joint: &GpuJoint,
        index: usize,
    ) -> Result<ResidentJointSnapshot, ResidentRigidError> {
        // The table is written by `pack_joints` from validated input, so a kind
        // tag outside the two supported values can only mean the buffer was
        // overwritten by something else. Report it as a device-consistency
        // failure rather than inventing a joint.
        let kind = match joint.ab[2] {
            JOINT_KIND_BALL => ResidentJointKind::Ball,
            JOINT_KIND_REVOLUTE => ResidentJointKind::Revolute,
            _ => {
                return Err(ResidentRigidError::JointInvalid {
                    joint: index,
                    what: "packed joint kind",
                    reason: "is neither ball nor revolute",
                });
            }
        };
        let has_limit = joint.ab[3] & JOINT_FLAG_LIMIT != 0;
        let has_motor = joint.ab[3] & JOINT_FLAG_MOTOR != 0;
        Ok(ResidentJointSnapshot {
            kind,
            body_a: joint.ab[0],
            body_b: joint.ab[1],
            anchor_a: Vec3::from_array([joint.anchor_a[0], joint.anchor_a[1], joint.anchor_a[2]]),
            anchor_b: Vec3::from_array([joint.anchor_b[0], joint.anchor_b[1], joint.anchor_b[2]]),
            axis_a: Vec3::from_array([joint.axis_a[0], joint.axis_a[1], joint.axis_a[2]]),
            axis_b: Vec3::from_array([joint.axis_b[0], joint.axis_b[1], joint.axis_b[2]]),
            limit: (has_limit && kind == ResidentJointKind::Revolute)
                .then_some((joint.limit[0], joint.limit[1])),
            cone_limit: (has_limit && kind == ResidentJointKind::Ball).then(|| joint.limit[2]),
            motor: has_motor.then_some(ResidentJointMotor {
                target_velocity: joint.motor[0],
                max_effort: joint.motor[1],
            }),
        })
    }
}

/// Validates a joint list against the scene it belongs to, without a device.
///
/// # Errors
///
/// * [`ResidentRigidError::JointCapacityExceeded`] when the list is longer than
///   the configured capacity — including the default capacity of zero, which is
///   how a caller that never opted in is told the feature is off.
/// * [`ResidentRigidError::JointBodyOutOfRange`] for a body index at or past the
///   body count.
/// * [`ResidentRigidError::JointBetweenStaticBodies`] for a joint whose two
///   bodies both have zero inverse mass. Such a joint has nothing to solve: it
///   would be an expensive way to assert two immovable bodies are where they
///   already are.
/// * [`ResidentRigidError::DegenerateJointAxis`] for a revolute axis with no
///   direction, which leaves the hinge plane undefined.
/// * [`ResidentRigidError::JointInvalid`] for a non-finite anchor, a cone
///   half-angle outside `[0, PI]`, a limit pair with `lower > upper` or wider
///   than one full turn, or a motor with a non-finite target or a negative or
///   non-finite effort cap.
pub(crate) fn validate_joints(
    joints: &[ResidentJoint],
    bodies: &[ResidentBody],
    capacity: u32,
) -> Result<(), ResidentRigidError> {
    if joints.len() > capacity as usize {
        return Err(ResidentRigidError::JointCapacityExceeded {
            joints: joints.len(),
            capacity,
        });
    }
    for (index, joint) in joints.iter().enumerate() {
        check_body_range(index, joint, bodies.len())?;
        let (body_a, body_b) = (joint.body_a(), joint.body_b());
        let static_a = bodies[body_a as usize].is_static();
        let static_b = bodies[body_b as usize].is_static();
        if static_a && static_b {
            return Err(ResidentRigidError::JointBetweenStaticBodies {
                joint: index,
                body_a: body_a as usize,
                body_b: body_b as usize,
            });
        }
        validate_joint_geometry(index, joint)?;
    }
    Ok(())
}

/// Rejects a joint that names a body index the scene does not have.
///
/// Shared by the construction-time list validation and by
/// [`GpuResidentRigidWorld::add_joint`](super::GpuResidentRigidWorld::add_joint),
/// so a runtime joint is rejected by exactly the same rule as an authored one.
///
/// # Errors
///
/// [`ResidentRigidError::JointBodyOutOfRange`] when either endpoint is at or past
/// `body_count`.
pub(crate) fn check_body_range(
    index: usize,
    joint: &ResidentJoint,
    body_count: usize,
) -> Result<(), ResidentRigidError> {
    for body in [joint.body_a(), joint.body_b()] {
        if body as usize >= body_count {
            return Err(ResidentRigidError::JointBodyOutOfRange {
                joint: index,
                body: body as usize,
                bodies: body_count,
            });
        }
    }
    Ok(())
}

/// Rejects a joint whose own fields are outside their supported domain.
///
/// This half of the validation never looks at a body, so a runtime add can run it
/// against the host-side body count before it pays for a device readback, and the
/// static-pair rule — which needs the masses — is checked separately once the
/// device table is in hand.
///
/// # Errors
///
/// [`ResidentRigidError::DegenerateJointAxis`] for a revolute axis with no
/// direction, and [`ResidentRigidError::JointInvalid`] for a non-finite anchor, a
/// cone half-angle outside `[0, PI]`, a limit pair with `lower > upper` or wider
/// than one full turn, or a motor with a non-finite target or a negative or
/// non-finite effort cap.
pub(crate) fn validate_joint_geometry(
    index: usize,
    joint: &ResidentJoint,
) -> Result<(), ResidentRigidError> {
    let (anchor_a, anchor_b) = joint.anchors();
    if !anchor_a.is_finite() {
        return Err(ResidentRigidError::JointInvalid {
            joint: index,
            what: "joint anchor on body a",
            reason: "must be finite",
        });
    }
    if !anchor_b.is_finite() {
        return Err(ResidentRigidError::JointInvalid {
            joint: index,
            what: "joint anchor on body b",
            reason: "must be finite",
        });
    }

    match *joint {
        ResidentJoint::Ball { cone_limit, .. } => {
            if let Some(half_angle) = cone_limit
                && (!half_angle.is_finite() || !(0.0..=core::f32::consts::PI).contains(&half_angle))
            {
                return Err(ResidentRigidError::JointInvalid {
                    joint: index,
                    what: "ball cone limit",
                    reason: "must be finite and within [0, PI] radians",
                });
            }
        }
        ResidentJoint::Revolute {
            axis, limit, motor, ..
        } => {
            if !axis.is_finite() || axis.length_squared() <= 0.0 {
                return Err(ResidentRigidError::DegenerateJointAxis { joint: index });
            }
            if let Some((lower, upper)) = limit {
                if !lower.is_finite() || !upper.is_finite() {
                    return Err(ResidentRigidError::JointInvalid {
                        joint: index,
                        what: "revolute limit",
                        reason: "both stops must be finite",
                    });
                }
                if lower > upper {
                    return Err(ResidentRigidError::JointInvalid {
                        joint: index,
                        what: "revolute limit",
                        reason: "the lower stop is above the upper stop",
                    });
                }
                if upper - lower > FULL_TURN {
                    return Err(ResidentRigidError::JointInvalid {
                        joint: index,
                        what: "revolute limit",
                        reason: "must span at most one full turn",
                    });
                }
            }
            if let Some(motor) = motor {
                if !motor.target_velocity.is_finite() {
                    return Err(ResidentRigidError::JointInvalid {
                        joint: index,
                        what: "motor target velocity",
                        reason: "must be finite",
                    });
                }
                if !motor.max_effort.is_finite() || motor.max_effort < 0.0 {
                    return Err(ResidentRigidError::JointInvalid {
                        joint: index,
                        what: "motor maximum effort",
                        reason: "must be finite and non-negative",
                    });
                }
            }
        }
    }
    Ok(())
}

/// Packs the authored joints into the device table.
///
/// The caller must have run [`validate_joints`] first; the body indices are
/// re-checked here rather than assumed, because this is the last place a wrong
/// index could turn into an out-of-bounds device read.
pub(crate) fn pack_joints(
    joints: &[ResidentJoint],
    bodies: &[ResidentBody],
    damping: ResidentJointDamping,
) -> Result<Vec<GpuJoint>, ResidentRigidError> {
    joints
        .iter()
        .enumerate()
        .map(|(index, joint)| pack_joint(index, joint, bodies, damping))
        .collect()
}

/// The connectivity of the immutable joint table, in the form the articulation
/// kernels walk.
///
/// Sleeping and waking are island properties, and an island is a joint-connected
/// component of the packed table. The decomposition is a construction-time
/// property of an immutable table, so it is computed once here rather than
/// re-derived on device every frame: the alternative is a per-frame labelling pass
/// over the joint table, which costs more than baking it and — worse — would have
/// to agree with itself across frames for the sleep timers to mean anything.
///
/// Two flat integer lists carry the result, both in a fixed order so a kernel can
/// walk them without an atomic deciding anything:
///
/// * the per-body incident-joint slab (`body_joints` / `body_joint_offsets`), which
///   the quiet test reads to find the anchors a body shares with its neighbours;
/// * the per-island body slab (`component_bodies` / `component_offsets`), which the
///   wake and promotion passes walk.
///
/// Islands are ordered by their smallest body index and bodies inside an island by
/// ascending index, so the decomposition depends on the joint *set*, not on the
/// order the joints were authored in.
pub(crate) struct ArticulationLists {
    /// Every body exactly once, ascending within an island.
    pub component_bodies: Vec<u32>,
    /// `island count + 1` boundaries into [`Self::component_bodies`].
    pub component_offsets: Vec<u32>,
    /// The island each body belongs to, indexed by body.
    ///
    /// The same partition as [`Self::component_bodies`], transposed: a mutation
    /// that has to wake "the island body `a` is in" reads it directly instead of
    /// searching the slabs. A retired body slot holds [`ISLAND_NONE`]: it is in no
    /// island, so a wake addressed to it has nowhere to go.
    pub body_island: Vec<u32>,
    /// Incident joint indices, ascending per body.
    pub body_joints: Vec<u32>,
    /// `body stride + 1` boundaries into [`Self::body_joints`].
    pub body_joint_offsets: Vec<u32>,
}

/// The island id of a body slot that is in no island.
///
/// Retired body slots are not islands of their own: an island of one is still
/// something the sleep and wake passes test, and a retired slot must not be.
pub(crate) const ISLAND_NONE: u32 = u32::MAX;

/// Builds the connectivity lists for the joint slot table over `stride` body lanes.
///
/// `slots` is the packed slot table, so the body pair of each live joint is
/// already validated and in range; a retired slot (`None`, or a slot the device
/// has been told to tag [`JOINT_KIND_DEAD`]) contributes no edge. A body with no
/// incident joint is an island of one: it keeps the unarticulated sleep rule and
/// can be woken by contacts alone.
///
/// `live` marks which body lanes are in use. A retired lane appears in no list: it
/// is in no island (its [`ArticulationLists::body_island`] entry is [`ISLAND_NONE`]),
/// so neither the island walks nor the island count see it, and it has no incident
/// joints by construction — removing a body kills them.
///
/// The lists are a pure function of the live *set* — not of the slot indices, and
/// not of the order the joints were authored or re-added in — so a world that
/// added a joint in a different order gets the same islands.
pub(crate) fn articulation_lists(
    slots: &[Option<GpuJoint>],
    body_stride: u32,
    live: &[bool],
) -> ArticulationLists {
    let count = body_stride as usize;
    let is_live = |index: u32| live.get(index as usize).copied().unwrap_or(false);
    let live_count = (0..body_stride).filter(|index| is_live(*index)).count();
    let edges: Vec<(u32, &GpuJoint)> = slots
        .iter()
        .enumerate()
        .filter_map(|(slot, joint)| {
            joint
                .as_ref()
                .map(|joint| (u32::try_from(slot).unwrap_or(u32::MAX), joint))
        })
        .collect();
    // Union-find over the joint edges. Path halving with the smaller root winning
    // keeps the representative of an island equal to its smallest body index, so
    // the island numbering below is a function of the body set alone.
    let mut parent: Vec<u32> = (0..body_stride).collect();
    fn find(parent: &mut [u32], mut index: u32) -> u32 {
        while parent[index as usize] != index {
            let grandparent = parent[parent[index as usize] as usize];
            parent[index as usize] = grandparent;
            index = grandparent;
        }
        index
    }
    for (_, joint) in &edges {
        let (a, b) = (joint.ab[0], joint.ab[1]);
        let (root_a, root_b) = (find(&mut parent, a), find(&mut parent, b));
        if root_a != root_b {
            let (low, high) = if root_a < root_b {
                (root_a, root_b)
            } else {
                (root_b, root_a)
            };
            parent[high as usize] = low;
        }
    }
    // A retired lane is in no island. No live joint can name one — removing a body
    // kills its incident joints — so an edge onto a retired lane would be a
    // contradiction; skipping such a lane drops the edge, which keeps the islands a
    // function of the live set rather than of a stale row.
    let mut island_of = vec![ISLAND_NONE; count];
    let mut island_count = 0u32;
    for index in 0..body_stride {
        if !is_live(index) {
            continue;
        }
        let root = find(&mut parent, index);
        if root == index {
            island_of[index as usize] = island_count;
            island_count += 1;
        } else {
            // The representative is a smaller live body index (the smaller root
            // always wins), whose island id is already assigned: the sweep is
            // ascending.
            island_of[index as usize] = island_of[root as usize];
        }
    }
    let mut island_offsets = vec![0u32; island_count as usize + 1];
    for index in 0..body_stride {
        if is_live(index) {
            island_offsets[island_of[index as usize] as usize + 1] += 1;
        }
    }
    for island in 0..island_count as usize {
        island_offsets[island + 1] += island_offsets[island];
    }
    let mut cursor = island_offsets[..island_count as usize].to_vec();
    let mut component_bodies = vec![0u32; live_count];
    for index in 0..body_stride {
        if !is_live(index) {
            continue;
        }
        let slot = &mut cursor[island_of[index as usize] as usize];
        component_bodies[*slot as usize] = index;
        *slot += 1;
    }

    let mut body_joint_offsets = vec![0u32; count + 1];
    for (_, joint) in &edges {
        body_joint_offsets[joint.ab[0] as usize + 1] += 1;
        if joint.ab[1] != joint.ab[0] {
            body_joint_offsets[joint.ab[1] as usize + 1] += 1;
        }
    }
    for index in 0..count {
        body_joint_offsets[index + 1] += body_joint_offsets[index];
    }
    let mut tails = body_joint_offsets[..count].to_vec();
    let mut body_joints = vec![0u32; body_joint_offsets[count] as usize];
    for (index, joint) in &edges {
        let (a, b) = (joint.ab[0], joint.ab[1]);
        // A body's slab lists each incident joint once; a self-joint would list
        // its body twice, and validation rejects one, but the slab stays
        // consistent either way.
        let slot = &mut tails[a as usize];
        body_joints[*slot as usize] = *index;
        *slot += 1;
        if b != a {
            let slot = &mut tails[b as usize];
            body_joints[*slot as usize] = *index;
            *slot += 1;
        }
    }

    ArticulationLists {
        component_bodies,
        component_offsets: island_offsets,
        body_island: island_of,
        body_joints,
        body_joint_offsets,
    }
}

/// Packs one joint, deriving body `b`'s hinge axis from the construction poses.
fn pack_joint(
    index: usize,
    joint: &ResidentJoint,
    bodies: &[ResidentBody],
    damping: ResidentJointDamping,
) -> Result<GpuJoint, ResidentRigidError> {
    let (body_a, body_b) = (joint.body_a(), joint.body_b());
    let rest_a = bodies
        .get(body_a as usize)
        .ok_or(ResidentRigidError::JointBodyOutOfRange {
            joint: index,
            body: body_a as usize,
            bodies: bodies.len(),
        })?;
    let rest_b = bodies
        .get(body_b as usize)
        .ok_or(ResidentRigidError::JointBodyOutOfRange {
            joint: index,
            body: body_b as usize,
            bodies: bodies.len(),
        })?;
    // `validated` normalises every orientation, so these are unit quaternions
    // and their conjugates are their inverses.
    Ok(pack_joint_from_poses(
        joint,
        rest_a.orientation().normalize(),
        rest_b.orientation().normalize(),
        damping,
    ))
}

/// Packs one joint against the two body poses it is authored in.
///
/// The pose is the joint's *reference* frame, not merely the pose at authoring
/// time: a revolute joint's local axes are stored in each body's frame and its
/// limits are measured from here, and a ball joint's cone is measured from here
/// too. Both callers therefore pass the pose the bodies were in when the joint
/// was created — the construction list uses the validated scene's orientations,
/// and [`add_joint`](super::GpuResidentRigidWorld::add_joint) uses the pose the
/// device last reported, because that is the pose the new joint is authored
/// against.
///
/// `orientation_a` and `orientation_b` must be unit quaternions; both callers
/// produce them from a normalised orientation, so their conjugates are inverses.
pub(crate) fn pack_joint_from_poses(
    joint: &ResidentJoint,
    orientation_a: Quat,
    orientation_b: Quat,
    damping: ResidentJointDamping,
) -> GpuJoint {
    let (body_a, body_b) = (joint.body_a(), joint.body_b());
    let (anchor_a, anchor_b) = joint.anchors();
    let mut packed = GpuJoint {
        ab: [body_a, body_b, joint.kind().tag(), 0],
        anchor_a: [anchor_a.x, anchor_a.y, anchor_a.z, 0.0],
        anchor_b: [anchor_b.x, anchor_b.y, anchor_b.z, 0.0],
        axis_a: [0.0; 4],
        axis_b: [0.0; 4],
        rest_a: [
            orientation_a.x,
            orientation_a.y,
            orientation_a.z,
            orientation_a.w,
        ],
        rest_b: [
            orientation_b.x,
            orientation_b.y,
            orientation_b.z,
            orientation_b.w,
        ],
        limit: [0.0, 0.0, 0.0, damping.coefficient()],
        motor: [0.0; 4],
    };

    match *joint {
        ResidentJoint::Ball { cone_limit, .. } => {
            if let Some(half_angle) = cone_limit {
                packed.ab[3] |= JOINT_FLAG_LIMIT;
                packed.limit[2] = half_angle;
            }
        }
        ResidentJoint::Revolute {
            axis, limit, motor, ..
        } => {
            // The world axis the caller asked for, expressed in each body's
            // frame. Both are needed because the solver measures the relative
            // rotation of the two bodies, not of one against the world.
            let local_axis = axis.normalize_or_zero();
            let world_axis = orientation_a * local_axis;
            let axis_b = orientation_b.conjugate() * world_axis;
            packed.axis_a = [local_axis.x, local_axis.y, local_axis.z, 0.0];
            packed.axis_b = [axis_b.x, axis_b.y, axis_b.z, 0.0];
            if let Some((lower, upper)) = limit {
                packed.ab[3] |= JOINT_FLAG_LIMIT;
                packed.limit[0] = lower;
                packed.limit[1] = upper;
            }
            if let Some(motor) = motor {
                packed.ab[3] |= JOINT_FLAG_MOTOR;
                packed.motor[0] = motor.target_velocity;
                packed.motor[1] = motor.max_effort;
            }
        }
    }
    packed
}

#[cfg(test)]
mod tests {
    use glam::Quat;

    use super::*;

    fn ground() -> ResidentBody {
        ResidentBody::halfspace(Vec3::Y, 0.0)
    }

    fn dynamic_sphere(x: f32) -> ResidentBody {
        ResidentBody::solid_sphere(Vec3::new(x, 2.0, 0.0), 0.5, 1000.0)
    }

    fn ball(a: u32, b: u32) -> ResidentJoint {
        ResidentJoint::Ball {
            body_a: a,
            body_b: b,
            anchor_a: Vec3::new(0.0, -0.5, 0.0),
            anchor_b: Vec3::new(0.0, 0.5, 0.0),
            cone_limit: None,
        }
    }

    fn revolute(a: u32, b: u32) -> ResidentJoint {
        ResidentJoint::Revolute {
            body_a: a,
            body_b: b,
            anchor_a: Vec3::new(0.0, -0.5, 0.0),
            anchor_b: Vec3::new(0.0, 0.5, 0.0),
            axis: Vec3::Z,
            limit: None,
            motor: None,
        }
    }

    #[test]
    fn a_consistent_scene_validates() {
        let bodies = [ground(), dynamic_sphere(0.0), dynamic_sphere(1.0)];
        let joints = [ball(1, 2), revolute(1, 2), ball(0, 1)];
        validate_joints(&joints, &bodies, 8).expect("a grounded two-body articulation is legal");
    }

    #[test]
    fn the_default_capacity_rejects_any_joint() {
        let bodies = [ground(), dynamic_sphere(0.0)];
        assert_eq!(
            validate_joints(&[ball(0, 1)], &bodies, 0),
            Err(ResidentRigidError::JointCapacityExceeded {
                joints: 1,
                capacity: 0,
            })
        );
        // ... but an empty list at zero capacity is the feature working off.
        validate_joints(&[], &bodies, 0).expect("no joints is always legal");
    }

    #[test]
    fn a_joint_past_the_capacity_is_rejected() {
        let bodies = [ground(), dynamic_sphere(0.0)];
        assert_eq!(
            validate_joints(&[ball(0, 1), ball(0, 1)], &bodies, 1),
            Err(ResidentRigidError::JointCapacityExceeded {
                joints: 2,
                capacity: 1,
            })
        );
    }

    #[test]
    fn a_body_index_past_the_scene_is_rejected() {
        let bodies = [ground(), dynamic_sphere(0.0)];
        assert_eq!(
            validate_joints(&[ball(0, 2)], &bodies, 4),
            Err(ResidentRigidError::JointBodyOutOfRange {
                joint: 0,
                body: 2,
                bodies: 2,
            })
        );
    }

    #[test]
    fn a_joint_between_two_immovable_bodies_is_rejected() {
        let bodies = [
            ground(),
            ResidentBody::static_box(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE),
        ];
        assert_eq!(
            validate_joints(&[ball(0, 1)], &bodies, 4),
            Err(ResidentRigidError::JointBetweenStaticBodies {
                joint: 0,
                body_a: 0,
                body_b: 1,
            })
        );
    }

    #[test]
    fn a_revolute_axis_with_no_direction_is_rejected() {
        let bodies = [ground(), dynamic_sphere(0.0)];
        let joint = ResidentJoint::Revolute {
            body_a: 0,
            body_b: 1,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            axis: Vec3::ZERO,
            limit: None,
            motor: None,
        };
        assert_eq!(
            validate_joints(&[joint], &bodies, 4),
            Err(ResidentRigidError::DegenerateJointAxis { joint: 0 })
        );
    }

    #[test]
    fn non_finite_anchors_and_limits_are_rejected() {
        let bodies = [ground(), dynamic_sphere(0.0)];
        let nan_anchor = ResidentJoint::Ball {
            body_a: 0,
            body_b: 1,
            anchor_a: Vec3::new(f32::NAN, 0.0, 0.0),
            anchor_b: Vec3::ZERO,
            cone_limit: None,
        };
        assert!(matches!(
            validate_joints(&[nan_anchor], &bodies, 4),
            Err(ResidentRigidError::JointInvalid {
                what: "joint anchor on body a",
                ..
            })
        ));

        let wide_cone = ResidentJoint::Ball {
            body_a: 0,
            body_b: 1,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            cone_limit: Some(core::f32::consts::PI + 0.1),
        };
        assert!(matches!(
            validate_joints(&[wide_cone], &bodies, 4),
            Err(ResidentRigidError::JointInvalid {
                what: "ball cone limit",
                ..
            })
        ));

        let infinite_effort = ResidentJoint::Revolute {
            body_a: 0,
            body_b: 1,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            axis: Vec3::Y,
            limit: None,
            motor: Some(ResidentJointMotor {
                target_velocity: 1.0,
                max_effort: f32::INFINITY,
            }),
        };
        assert!(matches!(
            validate_joints(&[infinite_effort], &bodies, 4),
            Err(ResidentRigidError::JointInvalid {
                what: "motor maximum effort",
                ..
            })
        ));
    }

    #[test]
    fn an_inverted_or_oversized_limit_is_rejected() {
        let bodies = [ground(), dynamic_sphere(0.0)];
        let inverted = ResidentJoint::Revolute {
            body_a: 0,
            body_b: 1,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            axis: Vec3::Y,
            limit: Some((0.5, -0.5)),
            motor: None,
        };
        assert!(matches!(
            validate_joints(&[inverted], &bodies, 4),
            Err(ResidentRigidError::JointInvalid {
                joint: 0,
                what: "revolute limit",
                reason: "the lower stop is above the upper stop",
            })
        ));

        let wrapped = ResidentJoint::Revolute {
            body_a: 0,
            body_b: 1,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            axis: Vec3::Y,
            limit: Some((0.0, FULL_TURN + 1.0)),
            motor: None,
        };
        assert!(matches!(
            validate_joints(&[wrapped], &bodies, 4),
            Err(ResidentRigidError::JointInvalid {
                joint: 0,
                what: "revolute limit",
                reason: "must span at most one full turn",
            })
        ));
    }

    #[test]
    fn packing_derives_the_second_hinge_axis_from_the_construction_pose() {
        // Body b is rotated a quarter turn about Y; body a is upright. The
        // hinge axis is +Z in a's frame, so in b's frame it must come back as
        // the inverse rotation applied to +Z: R_y(-90) * +Z = -X.
        let a = ResidentBody::solid_box(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE, 1000.0);
        let b = ResidentBody::solid_box(
            Vec3::X,
            Quat::from_rotation_y(core::f32::consts::FRAC_PI_2),
            Vec3::ONE,
            1000.0,
        );
        let bodies = [a, b];
        let joint = revolute(0, 1);
        let packed = pack_joints(&[joint], &bodies, ResidentJointDamping::ZERO)
            .expect("the axis has a direction");
        assert_eq!(packed.len(), 1);
        let packed = packed[0];
        assert_eq!(packed.ab[0], 0);
        assert_eq!(packed.ab[1], 1);
        assert_eq!(packed.ab[2], JOINT_KIND_REVOLUTE);
        let axis_a = Vec3::from_array([packed.axis_a[0], packed.axis_a[1], packed.axis_a[2]]);
        let axis_b = Vec3::from_array([packed.axis_b[0], packed.axis_b[1], packed.axis_b[2]]);
        assert!((axis_a - Vec3::Z).length() < 1e-6, "{axis_a:?}");
        assert!((axis_b - Vec3::NEG_X).length() < 1e-6, "{axis_b:?}");

        // Both describe the same world direction, which is the invariant the
        // solver relies on.
        let orientation_a = Quat::IDENTITY;
        let orientation_b = Quat::from_rotation_y(core::f32::consts::FRAC_PI_2);
        let world_a = orientation_a * axis_a;
        let world_b = orientation_b * axis_b;
        assert!(
            (world_a - world_b).length() < 1e-6,
            "{world_a:?} {world_b:?}"
        );
    }

    #[test]
    fn packing_flags_follow_the_authored_features() {
        let bodies = [ground(), dynamic_sphere(0.0)];
        let driven = ResidentJoint::Revolute {
            body_a: 0,
            body_b: 1,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            axis: Vec3::Y,
            limit: Some((-0.25, 0.5)),
            motor: Some(ResidentJointMotor {
                target_velocity: 3.0,
                max_effort: 12.0,
            }),
        };
        let packed =
            pack_joints(&[driven], &bodies, ResidentJointDamping::ZERO).expect("valid joint");
        assert_eq!(packed[0].ab[3], JOINT_FLAG_LIMIT | JOINT_FLAG_MOTOR);
        assert_eq!(packed[0].limit[0], -0.25);
        assert_eq!(packed[0].limit[1], 0.5);
        assert_eq!(packed[0].motor[0], 3.0);
        assert_eq!(packed[0].motor[1], 12.0);

        let plain =
            pack_joints(&[ball(0, 1)], &bodies, ResidentJointDamping::ZERO).expect("valid joint");
        assert_eq!(plain[0].ab[3], 0);
        assert_eq!(plain[0].limit, [0.0; 4]);
        assert_eq!(plain[0].motor, [0.0; 4]);
    }

    #[test]
    fn a_snapshot_round_trips_through_the_packed_table() {
        let bodies = [ground(), dynamic_sphere(0.0)];
        let joint = ResidentJoint::Ball {
            body_a: 0,
            body_b: 1,
            anchor_a: Vec3::new(0.1, 0.2, 0.3),
            anchor_b: Vec3::new(-0.1, -0.2, -0.3),
            cone_limit: Some(0.75),
        };
        let packed =
            pack_joints(&[joint], &bodies, ResidentJointDamping::ZERO).expect("valid joint");
        let snapshot = ResidentJointSnapshot::from_gpu(&packed[0], 0).expect("decodable");
        assert_eq!(snapshot.kind, ResidentJointKind::Ball);
        assert_eq!(snapshot.body_a, 0);
        assert_eq!(snapshot.body_b, 1);
        assert_eq!(snapshot.anchor_a, Vec3::new(0.1, 0.2, 0.3));
        assert_eq!(snapshot.anchor_b, Vec3::new(-0.1, -0.2, -0.3));
        assert_eq!(snapshot.cone_limit, Some(0.75));
        assert_eq!(snapshot.limit, None);
        assert_eq!(snapshot.motor, None);
    }

    #[test]
    fn a_packed_kind_outside_the_supported_set_is_a_typed_failure() {
        let packed = GpuJoint {
            ab: [0, 1, 7, 0],
            ..GpuJoint::default()
        };
        assert!(matches!(
            ResidentJointSnapshot::from_gpu(&packed, 3),
            Err(ResidentRigidError::JointInvalid {
                joint: 3,
                what: "packed joint kind",
                ..
            })
        ));
    }
}
