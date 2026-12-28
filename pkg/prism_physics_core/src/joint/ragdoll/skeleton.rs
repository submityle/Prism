//! Character assets: a pure-data bone tree that becomes a live ragdoll rig.
//!
//! This is the general authoring path. A [`RagdollAsset`] is plain data that a
//! toolchain can produce from any skeleton format: one [`RagdollBone`] per
//! bone, each with a parent index, the bone's rest pose relative to that
//! parent, its collision shape, its mass, and its joint limits. No part of an
//! asset refers to a live world.
//!
//! # Conversion rule
//!
//! [`RagdollAsset::validate`] is the only fallible step. It produces a
//! [`RagdollSkeleton`], which is immutable and proven to satisfy the invariants
//! below, together with the generic [`RagdollDefinition`] that
//! [`RagdollBinding`] consumes:
//!
//! * one body per bone, with part id `RagdollPartId::new(bone_index)` and the
//!   bone frame as body frame: the collider is centred on the bone origin and
//!   the body pose is the accumulated rest pose, so orientation and mass
//!   properties come straight from the bone with no offsets;
//! * one joint per parent-child edge, pivoting at the *shared bone head*
//!   `bone.head_offset` expressed in the child frame, with an axis pair
//!   derived from the relative rest rotation
//!   (`twist_axis_b = Y`, `reference_b = Z`, `twist_axis_a = R_rest * Y`,
//!   `reference_a = R_rest * Z`) so the rest pose measures exactly zero swing
//!   and zero twist for any authored rest rotation, which makes every authored
//!   limit rest-relative;
//! * [`SelfCollisionPolicy::ExcludeAdjacent`], so the adjacency set is derived
//!   from the definition itself rather than re-stated by the caller.
//!
//! The root bone has no parent joint, so its limit and effort fields are
//! ignored.
//!
//! # Invariants (checked once, relied on everywhere)
//!
//! 1. exactly one root bone (`parent: None`) and every bone is reachable from
//!    it;
//! 2. no parent cycle, no self-parent, no out-of-range parent;
//! 3. every rest transform is finite with a unit rotation: scale lives on the
//!    bone, never in the transform;
//! 4. every shape, after its bone scale, is representable and has an extent of
//!    at least [`MIN_EXTENT`] on every authored axis;
//! 5. every bone has a finite positive mass, hence a finite inverse mass and a
//!    finite positive inverse inertia;
//! 6. every non-root bone's joint is accepted by [`SwingTwistJoint::try_new`].
//!
//! # Atomic setup
//!
//! Validation never touches a world and [`RagdollSkeleton::instantiate`] is
//! infallible, so a world is either completely unchanged or completely built.
//! [`RagdollAsset::instantiate`] pins that with the whole-world hash.

use std::collections::VecDeque;

use glam::Vec3;

use crate::collider::ColliderShape;
use crate::collision_filter::CollisionExclusionGroupId;
use crate::joint::{
    JointFriction, SwingTwistConfig, SwingTwistConfigError, SwingTwistJoint,
};
use crate::math::transform::Isometry;
use crate::state::body::{BodyDesc, MassProperties};
use crate::state::handle::BodyHandle;
use crate::world::PhysicsWorld;

use super::{
    RagdollBinding, RagdollBuildError, RagdollBuilder, RagdollDefinition, RagdollLink,
    RagdollPart, RagdollPartId, SelfCollisionPolicy,
};

/// Smallest accepted extent (half-extent, half-height or radius), in metres.
pub const MIN_EXTENT: f32 = 1.0e-4;

/// Default linear velocity damping of a spawned bone body, per second.
pub const DEFAULT_LINEAR_DAMPING: f32 = 0.2;

/// Default angular velocity damping of a spawned bone body, per second.
pub const DEFAULT_ANGULAR_DAMPING: f32 = 0.6;
/// Smallest accepted elliptical swing half-angle, in radians.
pub const MIN_SWING_LIMIT: f32 = 1.0e-6;
/// Largest accepted bone scale component.
pub const MAX_SCALE: f32 = 1.0e3;
/// Relative tolerance for a radially uniform sphere or capsule scale.
const SCALE_TOLERANCE: f32 = 1.0e-3;
/// Tolerance on the authored rest rotation's unit length.
const ROTATION_TOLERANCE: f32 = 1.0e-3;

/// The bone's local axis: every bone extends along +Y in its own frame.
pub const BONE_AXIS: Vec3 = Vec3::Y;

/// Bone-local zero-twist reference for the child side of every joint.
pub const BONE_REFERENCE: Vec3 = Vec3::Z;

/// An analytic collision shape centred on the bone frame origin.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
pub enum BoneShape {
    /// A solid sphere, used for heads and other ball-like bones.
    Sphere {
        /// Sphere radius.
        radius: f32,
    },
    /// A capsule along the bone's +Y axis, used for limbs and torsos.
    Capsule {
        /// Half the length of the central cylinder, excluding the caps.
        half_height: f32,
        /// Cylinder and cap radius.
        radius: f32,
    },
    /// An axis-aligned box in the bone frame.
    Cuboid {
        /// Half extent along each bone-local axis.
        half_extents: Vec3,
    },
}

impl BoneShape {
    /// Extent of the shape along each bone-local axis, before scaling.
    #[must_use]
    pub fn size(self) -> Vec3 {
        match self {
            Self::Sphere { radius } => Vec3::splat(2.0 * radius),
            Self::Capsule {
                half_height,
                radius,
            } => Vec3::new(2.0 * radius, 2.0 * (half_height + radius), 2.0 * radius),
            Self::Cuboid { half_extents } => half_extents * 2.0,
        }
    }

    /// Applies a per-axis bone scale.
    ///
    /// A scale is representable only when it keeps the shape's radial
    /// symmetry, so a sphere requires a uniform scale and a capsule requires
    /// equal radial components. `None` means the pair is not representable.
    #[must_use]
    pub fn scaled(self, scale: Vec3) -> Option<ColliderShape> {
        if !scale.is_finite() || scale.min_element() <= 0.0 || scale.max_element() > MAX_SCALE {
            return None;
        }
        match self {
            Self::Sphere { radius } => radially_uniform(scale).then_some(ColliderShape::Sphere {
                radius: radius * scale.x,
            }),
            Self::Capsule {
                half_height,
                radius,
            } => radially_uniform(scale).then_some(ColliderShape::Capsule {
                half_height: half_height * scale.y,
                radius: radius * scale.x,
            }),
            Self::Cuboid { half_extents } => Some(ColliderShape::Cuboid {
                half_extents: half_extents * scale,
            }),
        }
    }
}

fn radially_uniform(scale: Vec3) -> bool {
    let radial = scale.x.max(scale.z);
    (scale.x - scale.z).abs() <= SCALE_TOLERANCE * radial
}

/// One authored bone: body frame, shape, mass, and joint limits.
///
/// The frame origin is the bone's centre of mass and the centre of its
/// collider. [`RagdollBone::head_offset`] points from that origin to the shared
/// joint head, which is where the parent-child pivot sits.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
pub struct RagdollBone {
    /// Index of the parent bone; exactly one bone in an asset has `None`.
    pub parent: Option<u16>,
    /// Bone frame relative to the parent bone frame.
    pub rest: Isometry,
    /// Shared joint head in this bone's frame, measured from the frame origin.
    pub head_offset: Vec3,
    /// Collision shape centred on the frame origin.
    pub shape: BoneShape,
    /// Per-axis shape scale, [`Vec3::ONE`] by default.
    pub scale: Vec3,
    /// Bone mass in kilograms.
    pub mass: f32,
    /// Elliptical swing half-angle along the joint reference direction.
    pub swing_1: f32,
    /// Elliptical swing half-angle along the orthogonal swing direction.
    pub swing_2: f32,
    /// Inclusive signed twist lower bound, in radians.
    pub twist_min: f32,
    /// Inclusive signed twist upper bound, in radians.
    pub twist_max: f32,
    /// Swing and twist friction laws.
    pub friction: JointFriction,
    /// Active torque budget for this bone's parent joint, in newton-metres.
    ///
    /// Zero disables posture drive for that joint; a servo may never exceed it.
    pub effort: f32,
    /// Linear velocity damping of the spawned body, per second.
    ///
    /// Passive tissue and air drag: a limb hanging from a joint must not swing
    /// forever, and damping is the cheapest physically honest way to stop it.
    pub linear_damping: f32,
    /// Angular velocity damping of the spawned body, per second.
    pub angular_damping: f32,
}

impl RagdollBone {
    /// A root bone with the given shape and mass.
    #[must_use]
    pub fn root(shape: BoneShape, mass: f32) -> Self {
        Self {
            parent: None,
            shape,
            mass,
            ..Self::default()
        }
    }

    /// A child bone placed at `rest` relative to `parent`.
    #[must_use]
    pub fn child(parent: u16, rest: Isometry, shape: BoneShape, mass: f32) -> Self {
        Self {
            parent: Some(parent),
            rest,
            shape,
            mass,
            ..Self::default()
        }
    }

    /// Sets the shared joint head in the bone frame.
    #[must_use]
    pub const fn with_head_offset(mut self, head_offset: Vec3) -> Self {
        self.head_offset = head_offset;
        self
    }

    /// Sets the per-axis shape scale.
    #[must_use]
    pub const fn with_scale(mut self, scale: Vec3) -> Self {
        self.scale = scale;
        self
    }

    /// Sets the elliptical swing and signed twist limits, in radians.
    #[must_use]
    pub const fn with_limits(
        mut self,
        swing_1: f32,
        swing_2: f32,
        twist_min: f32,
        twist_max: f32,
    ) -> Self {
        self.swing_1 = swing_1;
        self.swing_2 = swing_2;
        self.twist_min = twist_min;
        self.twist_max = twist_max;
        self
    }

    /// Sets the joint friction laws.
    #[must_use]
    pub const fn with_friction(mut self, friction: JointFriction) -> Self {
        self.friction = friction;
        self
    }

    /// Sets the active torque budget in newton-metres.
    #[must_use]
    pub const fn with_effort(mut self, effort: f32) -> Self {
        self.effort = effort;
        self
    }

    /// Sets the linear and angular velocity damping, per second.
    #[must_use]
    pub const fn with_damping(mut self, linear_damping: f32, angular_damping: f32) -> Self {
        self.linear_damping = linear_damping;
        self.angular_damping = angular_damping;
        self
    }
}

impl Default for RagdollBone {
    fn default() -> Self {
        Self {
            parent: None,
            rest: Isometry::IDENTITY,
            head_offset: Vec3::ZERO,
            shape: BoneShape::Capsule {
                half_height: 0.2,
                radius: 0.05,
            },
            scale: Vec3::ONE,
            mass: 1.0,
            swing_1: 0.5,
            swing_2: 0.5,
            twist_min: -0.3,
            twist_max: 0.3,
            friction: JointFriction::default(),
            effort: 0.0,
            linear_damping: DEFAULT_LINEAR_DAMPING,
            angular_damping: DEFAULT_ANGULAR_DAMPING,
        }
    }
}

/// A pure-data bone hierarchy, in authoring order.
#[derive(Clone, Debug, PartialEq, Default)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
pub struct RagdollAsset {
    /// One entry per bone; the index is the part id.
    pub bones: Vec<RagdollBone>,
}

impl RagdollAsset {
    /// An empty asset.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns this asset with one more bone.
    #[must_use]
    pub fn with_bone(mut self, bone: RagdollBone) -> Self {
        self.bones.push(bone);
        self
    }

    /// Appends one bone in place.
    pub fn push_bone(&mut self, bone: RagdollBone) -> &mut Self {
        self.bones.push(bone);
        self
    }

    /// Number of authored bones.
    #[must_use]
    pub fn bone_count(&self) -> usize {
        self.bones.len()
    }

    /// Validates the asset and converts it into a spawnable skeleton.
    ///
    /// Nothing outside this value is touched, so a rejected asset cannot leave
    /// a world half-built.
    ///
    /// Checks run in a fixed order: per-bone checks in authoring order, then
    /// root count, parent range, reachability, and finally joint construction.
    /// The first violation is returned.
    ///
    /// # Errors
    ///
    /// Returns the first [`RagdollAssetError`] violation.
    pub fn validate(self) -> Result<RagdollSkeleton, RagdollAssetError> {
        let count = self.bones.len();
        if count == 0 {
            return Err(RagdollAssetError::Empty);
        }
        if count > usize::from(u16::MAX) {
            return Err(RagdollAssetError::BoneCountOverflow { count });
        }

        let mut shapes = Vec::with_capacity(count);
        let mut mass_properties = Vec::with_capacity(count);
        for (index, bone) in self.bones.iter().enumerate() {
            let id = bone_index(index, count);
            if !rest_is_valid(bone) {
                return Err(RagdollAssetError::NonFiniteTransform { bone: id });
            }
            let Some(shape) = bone.shape.scaled(bone.scale) else {
                return Err(RagdollAssetError::DegenerateScale { bone: id });
            };
            if !shape_is_valid(&shape) {
                return Err(RagdollAssetError::ZeroLengthBone { bone: id });
            }
            if !bone.mass.is_finite() || bone.mass <= 0.0 {
                return Err(RagdollAssetError::MasslessBone { bone: id });
            }
            let Some(properties) = scaled_mass_properties(&shape, bone.mass) else {
                return Err(RagdollAssetError::ZeroLengthBone { bone: id });
            };
            if !joint_inputs_are_valid(bone) {
                return Err(RagdollAssetError::InvalidLimits { bone: id });
            }
            if !damping_is_valid(bone) {
                return Err(RagdollAssetError::InvalidDamping { bone: id });
            }
            shapes.push(shape);
            mass_properties.push(properties);
        }

        let mut root = None;
        let mut root_count = 0usize;
        for (index, bone) in self.bones.iter().enumerate() {
            if bone.parent.is_none() {
                root_count += 1;
                root.get_or_insert(index);
            }
        }
        if root_count == 0 {
            return Err(RagdollAssetError::MissingRoot);
        }
        if root_count > 1 {
            return Err(RagdollAssetError::MultipleRoots { count: root_count });
        }
        let root = root.expect("exactly one root was counted");
        for (index, bone) in self.bones.iter().enumerate() {
            let id = bone_index(index, count);
            if let Some(parent) = bone.parent {
                if parent == id {
                    return Err(RagdollAssetError::SelfParent { bone: id });
                }
                if usize::from(parent) >= count {
                    return Err(RagdollAssetError::ParentOutOfRange { bone: id, parent });
                }
            }
        }

        // Every bone has at most one parent, so "every bone is reachable from
        // the single root" is equivalent to "the parent links form a tree". The
        // breadth-first order it produces is also the order used to accumulate
        // rest poses, so the topology check and the pose accumulation cannot
        // disagree.
        let mut children = vec![Vec::new(); count];
        for (index, bone) in self.bones.iter().enumerate() {
            if let Some(parent) = bone.parent {
                children[usize::from(parent)].push(index);
            }
        }
        let mut order = Vec::with_capacity(count);
        let mut queue = VecDeque::with_capacity(count);
        queue.push_back(root);
        while let Some(index) = queue.pop_front() {
            order.push(index);
            for &child in &children[index] {
                queue.push_back(child);
            }
        }
        if order.len() != count {
            let mut reached = vec![false; count];
            for &index in &order {
                reached[index] = true;
            }
            let unreached = reached
                .iter()
                .position(|visited| !visited)
                .expect("an unreached bone exists");
            return Err(RagdollAssetError::Cycle {
                bone: bone_index(unreached, count),
            });
        }

        let mut world_rest = vec![Isometry::IDENTITY; count];
        world_rest[root] = self.bones[root].rest;
        for &index in order.iter().skip(1) {
            let parent = self.bones[index].parent.expect("non-root bone has a parent");
            world_rest[index] = world_rest[usize::from(parent)].mul(&self.bones[index].rest);
        }

        let mut builder = RagdollBuilder::new();
        for index in 0..count {
            let pose = world_rest[index];
            let bone = &self.bones[index];
            let mut body = BodyDesc::dynamic_at(pose.translation);
            body.orientation = pose.rotation;
            body.mass_properties = mass_properties[index];
            body.linear_damping = bone.linear_damping;
            body.angular_damping = bone.angular_damping;
            builder
                .add_part(RagdollPart {
                    id: part_id(index, count),
                    body,
                    local_pose: pose,
                })
                .expect("a validated bone always yields a valid part");
        }
        for index in 0..count {
            let Some(parent) = self.bones[index].parent else {
                continue;
            };
            let bone = &self.bones[index];
            let joint = swing_twist_joint(bone_index(index, count), bone)?;
            let head = bone.head_offset;
            builder
                .add_link(RagdollLink {
                    parent: part_id(usize::from(parent), count),
                    child: part_id(index, count),
                    anchor_parent: bone.rest.translation + bone.rest.rotation * head,
                    anchor_child: head,
                    joint,
                })
                .expect("a validated tree always yields distinct links");
        }
        let definition = builder
            .with_self_collision_policy(SelfCollisionPolicy::ExcludeAdjacent)
            .build()
            .map_err(RagdollAssetError::Structure)?;

        Ok(RagdollSkeleton {
            definition,
            shapes,
            efforts: self.bones.iter().map(|bone| bone.effort).collect(),
        })
    }

    /// Validates the asset, then spawns it; a rejected asset leaves the world
    /// bit-identically unchanged.
    ///
    /// # Errors
    ///
    /// Returns the validation error without touching the world.
    pub fn instantiate(
        self,
        world: &mut PhysicsWorld,
        root: Isometry,
    ) -> Result<RagdollRig, RagdollAssetError> {
        Ok(self.validate()?.instantiate(world, root))
    }

    /// A conventional 16-bone humanoid, built on the general bone path.
    ///
    /// Same constructor every other asset uses: no parallel rig code, only a
    /// curated bone table. See [`super::HumanoidPreset`].
    #[must_use]
    pub fn humanoid() -> Self {
        super::humanoid::asset()
    }
}

fn bone_index(index: usize, count: usize) -> u16 {
    debug_assert!(index < count);
    u16::try_from(index).expect("bone count was validated to fit in u16")
}

fn part_id(index: usize, count: usize) -> RagdollPartId {
    RagdollPartId::new(bone_index(index, count))
}

fn rest_is_valid(bone: &RagdollBone) -> bool {
    bone.rest.translation.is_finite()
        && bone.rest.rotation.is_finite()
        && (bone.rest.rotation.length_squared() - 1.0).abs() <= ROTATION_TOLERANCE
        && bone.head_offset.is_finite()
}

fn shape_is_valid(shape: &ColliderShape) -> bool {
    match *shape {
        ColliderShape::Sphere { radius } => radius.is_finite() && radius >= MIN_EXTENT,
        ColliderShape::Capsule {
            half_height,
            radius,
        } => {
            radius.is_finite()
                && radius >= MIN_EXTENT
                && half_height.is_finite()
                && half_height >= 0.0
                && half_height + radius >= MIN_EXTENT
        }
        ColliderShape::Cuboid { half_extents } => {
            half_extents.is_finite() && half_extents.min_element() >= MIN_EXTENT
        }
        _ => false,
    }
}

/// Checks the joint fields that [`SwingTwistJoint::try_new`] would reject, so
/// the structural pass never has to fail late.
fn damping_is_valid(bone: &RagdollBone) -> bool {
    bone.linear_damping.is_finite()
        && bone.linear_damping >= 0.0
        && bone.angular_damping.is_finite()
        && bone.angular_damping >= 0.0
}

fn joint_inputs_are_valid(bone: &RagdollBone) -> bool {
    if bone.parent.is_none() {
        return true;
    }
    bone.swing_1.is_finite()
        && bone.swing_1 > MIN_SWING_LIMIT
        && bone.swing_2.is_finite()
        && bone.swing_2 > MIN_SWING_LIMIT
        && bone.twist_min.is_finite()
        && bone.twist_max.is_finite()
        && bone.twist_min <= bone.twist_max
        && bone.effort.is_finite()
        && bone.effort >= 0.0
        // `JointFriction`'s fields are public, so a bone can be built with a
        // struct literal that bypasses `AngularFriction::new`. A NaN coefficient
        // would make the friction law silently inert rather than visibly wrong.
        // Out-of-contract coefficients (negative, zero `static_speed`) are left
        // to the joint constructor below, which reports which one was wrong.
        && bone.friction.swing.coefficients_are_finite()
        && bone.friction.twist.coefficients_are_finite()
}

/// Rescales a unit-density shape to a declared bone mass.
///
/// Inverse inertia scales inversely with density, so a bone of mass `m` whose
/// unit-density mass is `m0` has `inv_inertia = inv_inertia_unit * m0 / m`.
/// The shape's inertia distribution is preserved and the authored mass wins.
fn scaled_mass_properties(shape: &ColliderShape, mass: f32) -> Option<MassProperties> {
    let unit = shape.mass_properties(1.0);
    if !unit.inv_mass.is_finite() || unit.inv_mass <= 0.0 {
        return None;
    }
    if !unit.inv_inertia.is_finite() || unit.inv_inertia.min_element() <= 0.0 {
        return None;
    }
    let unit_mass = unit.inv_mass.recip();
    Some(MassProperties {
        inv_mass: mass.recip(),
        inv_inertia: unit.inv_inertia * (unit_mass / mass),
    })
}

/// Builds the joint of one bone: head pivot with a rest-derived axis pair.
fn swing_twist_joint(id: u16, bone: &RagdollBone) -> Result<SwingTwistJoint, RagdollAssetError> {
    // The parent-side axes are the child-side axes carried through the relative
    // rest rotation, so the rest pose measures zero swing and zero twist for
    // any authored rest rotation. Y and Z are orthogonal, so neither reference
    // can project onto its axis and the configuration is always well posed.
    let rest = bone.rest.rotation.normalize();
    let mut config = SwingTwistConfig::symmetric(
        rest * BONE_AXIS,
        BONE_AXIS,
        rest * BONE_REFERENCE,
        BONE_REFERENCE,
        bone.swing_1,
        bone.twist_max.abs().max(bone.twist_min.abs()),
    )
    .with_swing_limits(bone.swing_1, bone.swing_2)
    .with_twist_limits(bone.twist_min, bone.twist_max);
    config.friction = bone.friction;
    SwingTwistJoint::try_new(config).map_err(|error| RagdollAssetError::JointRejected {
        bone: id,
        error,
    })
}

/// A validated asset: immutable, spawnable, and free of failure modes.
#[derive(Clone, Debug, PartialEq)]
pub struct RagdollSkeleton {
    definition: RagdollDefinition,
    shapes: Vec<ColliderShape>,
    efforts: Vec<f32>,
}

impl RagdollSkeleton {
    /// Number of bones, equal to the number of bodies a rig spawns.
    #[must_use]
    pub fn bone_count(&self) -> usize {
        self.shapes.len()
    }

    /// The generic definition this skeleton converts to.
    #[must_use]
    pub fn definition(&self) -> &RagdollDefinition {
        &self.definition
    }

    /// The part id of a bone index.
    #[must_use]
    pub fn part(&self, bone: u16) -> RagdollPartId {
        RagdollPartId::new(bone)
    }

    /// The parent bone index of a bone.
    #[must_use]
    pub fn parent(&self, bone: u16) -> Option<u16> {
        self.definition
            .links
            .iter()
            .find(|link| link.child == RagdollPartId::new(bone))
            .map(|link| link.parent.get())
    }

    /// The rest pose of a bone relative to the rig root.
    #[must_use]
    pub fn rest(&self, bone: u16) -> Option<Isometry> {
        self.definition
            .part(RagdollPartId::new(bone))
            .map(|part| part.local_pose)
    }

    /// The collider shape of a bone, centred on the bone frame origin.
    #[must_use]
    pub fn shape(&self, bone: u16) -> Option<ColliderShape> {
        self.shapes.get(usize::from(bone)).copied()
    }

    /// The mass properties of a bone.
    #[must_use]
    pub fn mass_properties(&self, bone: u16) -> Option<MassProperties> {
        self.definition
            .part(RagdollPartId::new(bone))
            .map(|part| part.body.mass_properties)
    }

    /// The lowest point of the rest pose, in metres.
    ///
    /// The humanoid rest pose is authored around the pelvis origin, so its feet
    /// sit at about `-1.15` and its head top at `+1.23`. A caller that wants a
    /// standing ragdoll offsets the root by `-rest_floor()`; see
    /// [`super::scene::RagdollScene::spawn_standing`].
    #[must_use]
    pub fn rest_floor(&self) -> f32 {
        self.definition
            .parts
            .iter()
            .zip(&self.shapes)
            .fold(f32::INFINITY, |lowest, (part, shape)| {
                let extent = match shape {
                    ColliderShape::Sphere { radius } => *radius,
                    ColliderShape::Capsule {
                        half_height,
                        radius,
                    } => half_height + radius,
                    ColliderShape::Cuboid { half_extents } => half_extents.y,
                    _ => 0.0,
                };
                lowest.min(part.local_pose.translation.y - extent)
            })
    }

    /// The bone's active torque budget in newton-metres.
    #[must_use]
    pub fn effort(&self, bone: u16) -> Option<f32> {
        self.efforts.get(usize::from(bone)).copied()
    }

    /// The shared joint head of a bone, in its own frame.
    #[must_use]
    pub fn head_offset(&self, bone: u16) -> Option<Vec3> {
        self.definition
            .links
            .iter()
            .find(|link| link.child == RagdollPartId::new(bone))
            .map(|link| link.anchor_child)
    }

    /// Rebuilds a generic builder from this skeleton.
    ///
    /// Used by [`super::HumanoidPreset`] so the preset is a convenience
    /// constructor over the general path rather than a second implementation.
    #[must_use]
    pub fn into_builder(self) -> RagdollBuilder {
        let mut builder =
            RagdollBuilder::new().with_self_collision_policy(self.definition.self_collision.policy());
        for part in &self.definition.parts {
            builder
                .add_part(*part)
                .expect("a validated definition holds unique part ids");
        }
        for link in &self.definition.links {
            builder
                .add_link(*link)
                .expect("a validated definition holds distinct links");
        }
        builder
    }

    /// Spawns one body per bone under `root` and binds them into a live rig.
    ///
    /// Every step is infallible for a validated skeleton, so the world is only
    /// ever left in one of two states: completely unchanged, or fully built.
    #[must_use]
    pub fn instantiate(&self, world: &mut PhysicsWorld, root: Isometry) -> RagdollRig {
        let count = self.bone_count();
        let mut bodies = Vec::with_capacity(count);
        for (index, part) in self.definition.parts.iter().enumerate() {
            debug_assert_eq!(part.id, RagdollPartId::new(bone_index(index, count)));
            let shape = self.shapes[index];
            let pose = root.mul(&part.local_pose);
            let collider = world.shapes.insert(shape);
            let mut body = part.body;
            body.position = pose.translation;
            body.orientation = pose.rotation;
            body.collider = Some(collider);
            bodies.push(world.spawn(body));
        }
        let binding = RagdollBinding::try_new(self.definition.clone(), bodies.clone())
            .expect("a skeleton spawns exactly one body per part");
        // The rig never collides with itself through the stock pipeline: every
        // member opts out of same-group self collision, which removes all
        // intra-rig pairs at once. Policy-driven self contacts are re-added by
        // `super::scene::RagdollScene`.
        let members: Vec<(BodyHandle, bool)> =
            bodies.iter().copied().map(|body| (body, false)).collect();
        let group = world
            .install_collision_exclusion_group(&members)
            .expect("freshly spawned rig bodies cannot already be grouped");
        RagdollRig {
            definition: self.definition.clone(),
            bodies,
            shapes: self.shapes.clone(),
            efforts: self.efforts.clone(),
            binding,
            group,
        }
    }
}

/// A live rig: bodies, colliders, binding, and its exclusion group.
#[derive(Clone, Debug)]
pub struct RagdollRig {
    definition: RagdollDefinition,
    bodies: Vec<BodyHandle>,
    shapes: Vec<ColliderShape>,
    efforts: Vec<f32>,
    binding: RagdollBinding,
    group: CollisionExclusionGroupId,
}

impl RagdollRig {
    /// The definition the rig was spawned from.
    #[must_use]
    pub fn definition(&self) -> &RagdollDefinition {
        &self.definition
    }

    /// The binding that maps parts to live bodies.
    #[must_use]
    pub fn binding(&self) -> &RagdollBinding {
        &self.binding
    }

    /// Every spawned body, in part-id order.
    #[must_use]
    pub fn bodies(&self) -> &[BodyHandle] {
        &self.bodies
    }

    /// Every spawned collider, in part-id order.
    #[must_use]
    pub fn shapes(&self) -> &[ColliderShape] {
        &self.shapes
    }

    /// The authored effort budget of every part, in N·m, in part-id order.
    #[must_use]
    pub fn efforts(&self) -> &[f32] {
        &self.efforts
    }

    /// The live part a body belongs to.
    #[must_use]
    pub fn part_of(&self, body: BodyHandle) -> Option<RagdollPartId> {
        self.bodies
            .iter()
            .position(|candidate| *candidate == body)
            .and_then(|index| self.definition.parts.get(index))
            .map(|part| part.id)
    }

    /// The effort budget of a part, in N·m.
    #[must_use]
    pub fn effort(&self, part: RagdollPartId) -> Option<f32> {
        let index = self.definition.parts.iter().position(|p| p.id == part)?;
        self.efforts.get(index).copied()
    }

    /// The world-local exclusion group every member opted out of.
    #[must_use]
    pub fn group(&self) -> CollisionExclusionGroupId {
        self.group
    }

    /// Number of bodies in the rig.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bodies.len()
    }

    /// Whether the rig has no bodies; a validated skeleton never allows that.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bodies.is_empty()
    }

    /// The live body of a part.
    #[must_use]
    pub fn body(&self, part: RagdollPartId) -> Option<BodyHandle> {
        self.binding.body(part)
    }

    /// The collider shape of a part.
    #[must_use]
    pub fn shape(&self, part: RagdollPartId) -> Option<ColliderShape> {
        let index = self
            .definition
            .parts
            .binary_search_by_key(&part, |part| part.id)
            .ok()?;
        self.shapes.get(index).copied()
    }

    /// Whether two parts are directly linked, so their pair is the joint itself.
    #[must_use]
    pub fn is_adjacent(&self, a: RagdollPartId, b: RagdollPartId) -> bool {
        self.definition.links.iter().any(|link| {
            (link.parent == a && link.child == b) || (link.parent == b && link.child == a)
        })
    }
}

/// An asset could not be converted into a rig.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RagdollAssetError {
    /// The asset has no bones.
    Empty,
    /// More bones than a part id can address.
    BoneCountOverflow {
        /// Number of authored bones.
        count: usize,
    },
    /// No bone is a root.
    MissingRoot,
    /// More than one bone claims to be a root.
    MultipleRoots {
        /// Number of root bones.
        count: usize,
    },
    /// A bone lists itself as its parent.
    SelfParent {
        /// Offending bone index.
        bone: u16,
    },
    /// A parent index is not a bone index.
    ParentOutOfRange {
        /// Offending bone index.
        bone: u16,
        /// The out-of-range parent index.
        parent: u16,
    },
    /// A bone is not reachable from the root because the parent links form a
    /// cycle.
    Cycle {
        /// Lowest unreachable bone index.
        bone: u16,
    },
    /// A rest transform is non-finite, not a unit rotation, or has a non-finite
    /// head offset.
    NonFiniteTransform {
        /// Offending bone index.
        bone: u16,
    },
    /// A bone scale is non-finite, non-positive, too large, or cannot represent
    /// the bone's shape.
    DegenerateScale {
        /// Offending bone index.
        bone: u16,
    },
    /// A bone's shape has no measurable extent on at least one axis.
    ZeroLengthBone {
        /// Offending bone index.
        bone: u16,
    },
    /// A bone mass is non-finite or not positive.
    MasslessBone {
        /// Offending bone index.
        bone: u16,
    },
    /// A bone's linear or angular damping is not a finite, non-negative rate.
    InvalidDamping {
        /// Offending bone index.
        bone: u16,
    },
    /// A joint limit set or effort budget is not usable.
    InvalidLimits {
        /// Offending bone index.
        bone: u16,
    },
    /// [`SwingTwistJoint::try_new`] rejected the derived joint.
    JointRejected {
        /// Offending bone index.
        bone: u16,
        /// The rejection reason.
        error: SwingTwistConfigError,
    },
    /// The generic definition builder rejected the validated structure.
    ///
    /// Validation is complete, so this is a safety net for a future relaxation
    /// of the checks above rather than a reachable outcome.
    Structure(RagdollBuildError),
}

impl core::fmt::Display for RagdollAssetError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Empty => write!(formatter, "ragdoll asset has no bones"),
            Self::BoneCountOverflow { count } => write!(
                formatter,
                "ragdoll asset has {count} bones, more than a part id can address"
            ),
            Self::MissingRoot => write!(formatter, "ragdoll asset has no root bone"),
            Self::MultipleRoots { count } => {
                write!(formatter, "ragdoll asset has {count} root bones")
            }
            Self::SelfParent { bone } => write!(formatter, "bone {bone} is its own parent"),
            Self::ParentOutOfRange { bone, parent } => {
                write!(formatter, "bone {bone} has out-of-range parent {parent}")
            }
            Self::Cycle { bone } => {
                write!(formatter, "bone {bone} is not reachable from the root")
            }
            Self::NonFiniteTransform { bone } => {
                write!(formatter, "bone {bone} has a non-finite rest transform")
            }
            Self::DegenerateScale { bone } => {
                write!(formatter, "bone {bone} has a degenerate shape scale")
            }
            Self::ZeroLengthBone { bone } => {
                write!(formatter, "bone {bone} has a zero-length shape")
            }
            Self::MasslessBone { bone } => write!(formatter, "bone {bone} has no positive mass"),
            Self::InvalidDamping { bone } => {
                write!(formatter, "bone {bone} has invalid damping")
            }
            Self::InvalidLimits { bone } => {
                write!(formatter, "bone {bone} has unusable joint limits")
            }
            Self::JointRejected { bone, error } => {
                write!(formatter, "bone {bone} joint rejected: {error:?}")
            }
            Self::Structure(error) => write!(formatter, "ragdoll structure rejected: {error:?}"),
        }
    }
}

impl std::error::Error for RagdollAssetError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::joint::AngularFriction;

    fn bone(mass: f32) -> RagdollBone {
        RagdollBone::root(BoneShape::Capsule {
            half_height: 0.2,
            radius: 0.08,
        }, mass)
    }

    fn child(parent: u16, mass: f32) -> RagdollBone {
        RagdollBone::child(
            parent,
            Isometry::from_translation(Vec3::new(0.0, -0.4, 0.0)),
            BoneShape::Capsule {
                half_height: 0.15,
                radius: 0.06,
            },
            mass,
        )
        .with_head_offset(Vec3::new(0.0, 0.2, 0.0))
        .with_effort(10.0)
        .with_limits(0.5, 0.4, -0.2, 0.2)
    }

    fn two_bone_asset() -> RagdollAsset {
        RagdollAsset::new().with_bone(bone(5.0)).with_bone(child(0, 2.0))
    }

    #[test]
    fn a_valid_asset_converts_to_one_body_and_one_joint_per_bone() {
        let skeleton = two_bone_asset().validate().unwrap();
        assert_eq!(skeleton.bone_count(), 2);
        assert_eq!(skeleton.definition().part_count(), 2);
        assert_eq!(skeleton.definition().link_count(), 1);
        assert_eq!(skeleton.parent(0), None);
        assert_eq!(skeleton.parent(1), Some(0));
        assert_eq!(skeleton.head_offset(1), Some(Vec3::new(0.0, 0.2, 0.0)));
        assert_eq!(skeleton.rest(1).unwrap().translation, Vec3::new(0.0, -0.4, 0.0));
        assert_eq!(skeleton.effort(1), Some(10.0));
    }

    #[test]
    fn the_derived_joint_measures_zero_at_the_rest_pose() {
        // Any authored rest rotation must be invisible to the joint: swing and
        // twist are measured relative to the pose the character was built in.
        let rest = Isometry::new(
            Vec3::new(0.1, -0.4, 0.0),
            glam::Quat::from_rotation_z(0.7) * glam::Quat::from_rotation_x(-0.3),
        );
        let asset = RagdollAsset::new().with_bone(bone(5.0)).with_bone(
            RagdollBone::child(
                0,
                rest,
                BoneShape::Capsule {
                    half_height: 0.15,
                    radius: 0.06,
                },
                2.0,
            )
            .with_head_offset(Vec3::new(0.0, 0.2, 0.0)),
        );
        let skeleton = asset.validate().unwrap();
        let joint = skeleton.definition().links[0].joint;
        let measurement = joint.measure(glam::Quat::IDENTITY, rest.rotation);
        assert!(measurement.swing_angle.abs() < 1.0e-5);
        assert!(measurement.twist_angle.abs() < 1.0e-5);
    }

    #[test]
    fn joints_pivot_at_the_shared_bone_head() {
        let skeleton = two_bone_asset().validate().unwrap();
        let link = skeleton.definition().links[0];
        let head = Vec3::new(0.0, 0.2, 0.0);
        assert_eq!(link.anchor_child, head);
        let expected = Vec3::new(0.0, -0.4, 0.0)
            + glam::Quat::IDENTITY * head;
        assert_eq!(link.anchor_parent, expected);
    }

    #[test]
    fn mass_properties_follow_the_shape_and_the_declared_mass() {
        let skeleton = two_bone_asset().validate().unwrap();
        let properties = skeleton.mass_properties(0).unwrap();
        assert!((properties.inv_mass - 0.2).abs() < 1.0e-6);
        let shape = skeleton.shape(0).unwrap();
        // The same shape at the density that yields the declared mass must agree.
        let density = 5.0 * shape.mass_properties(1.0).inv_mass;
        let reference = shape.mass_properties(density);
        let tolerance = 1.0e-5 * reference.inv_inertia.max_element();
        assert!((properties.inv_inertia - reference.inv_inertia).length() <= tolerance);
        assert!((properties.inv_mass - reference.inv_mass).abs() < 1.0e-6);
    }

    #[test]
    fn self_collision_policy_excludes_adjacent_parts_only() {
        let asset = RagdollAsset::new()
            .with_bone(bone(5.0))
            .with_bone(child(0, 2.0))
            .with_bone(
                RagdollBone::child(
                    1,
                    Isometry::from_translation(Vec3::new(0.0, -0.5, 0.0)),
                    BoneShape::Sphere { radius: 0.08 },
                    1.0,
                )
                .with_head_offset(Vec3::new(0.0, 0.3, 0.0)),
            );
        let skeleton = asset.validate().unwrap();
        let filter = &skeleton.definition().self_collision;
        assert!(!filter.should_collide(RagdollPartId::new(0), RagdollPartId::new(1)));
        assert!(filter.should_collide(RagdollPartId::new(0), RagdollPartId::new(2)));
    }

    #[test]
    fn every_rejection_is_typed_and_names_the_bone() {
        assert_eq!(RagdollAsset::new().validate(), Err(RagdollAssetError::Empty));
        assert_eq!(
            RagdollAsset::new()
                .with_bone(child(0, 1.0)) // parent never authored as root
                .with_bone(child(1, 1.0))
                .validate(),
            Err(RagdollAssetError::MissingRoot)
        );
        assert_eq!(
            RagdollAsset::new()
                .with_bone(bone(1.0))
                .with_bone(bone(1.0))
                .validate(),
            Err(RagdollAssetError::MultipleRoots { count: 2 })
        );
        assert_eq!(
            RagdollAsset::new()
                .with_bone(bone(1.0))
                .with_bone({
                    let mut bone = child(0, 1.0);
                    bone.parent = Some(1);
                    bone
                })
                .validate(),
            Err(RagdollAssetError::SelfParent { bone: 1 })
        );
        assert_eq!(
            RagdollAsset::new()
                .with_bone(bone(1.0))
                .with_bone({
                    let mut bone = child(0, 1.0);
                    bone.parent = Some(4);
                    bone
                })
                .validate(),
            Err(RagdollAssetError::ParentOutOfRange {
                bone: 1,
                parent: 4
            })
        );
        assert_eq!(
            RagdollAsset::new()
                .with_bone(bone(1.0))
                .with_bone(child(2, 1.0))
                .with_bone(child(1, 1.0))
                .validate(),
            Err(RagdollAssetError::Cycle { bone: 1 })
        );
        assert_eq!(
            RagdollAsset::new()
                .with_bone({
                    let mut bone = bone(1.0);
                    bone.rest.translation = Vec3::new(f32::NAN, 0.0, 0.0);
                    bone
                })
                .validate(),
            Err(RagdollAssetError::NonFiniteTransform { bone: 0 })
        );
        assert_eq!(
            RagdollAsset::new()
                .with_bone({
                    let mut bone = bone(1.0);
                    bone.rest.rotation = glam::Quat::from_xyzw(2.0, 0.0, 0.0, 0.0);
                    bone
                })
                .validate(),
            Err(RagdollAssetError::NonFiniteTransform { bone: 0 })
        );
        assert_eq!(
            RagdollAsset::new()
                .with_bone({
                    let mut bone = bone(1.0);
                    bone.scale = Vec3::new(2.0, 1.0, 1.0);
                    bone
                })
                .validate(),
            Err(RagdollAssetError::DegenerateScale { bone: 0 })
        );
        assert_eq!(
            RagdollAsset::new()
                .with_bone({
                    let mut bone = bone(1.0);
                    bone.scale = Vec3::new(0.0, 1.0, 1.0);
                    bone
                })
                .validate(),
            Err(RagdollAssetError::DegenerateScale { bone: 0 })
        );
        assert_eq!(
            RagdollAsset::new()
                .with_bone({
                    let mut bone = bone(1.0);
                    bone.shape = BoneShape::Capsule {
                        half_height: -1.0,
                        radius: 0.1,
                    };
                    bone
                })
                .validate(),
            Err(RagdollAssetError::ZeroLengthBone { bone: 0 })
        );
        assert_eq!(
            RagdollAsset::new()
                .with_bone({
                    let mut bone = bone(1.0);
                    bone.mass = 0.0;
                    bone
                })
                .validate(),
            Err(RagdollAssetError::MasslessBone { bone: 0 })
        );
        assert_eq!(
            RagdollAsset::new()
                .with_bone(bone(1.0))
                .with_bone({
                    let mut bone = child(0, 1.0);
                    bone.swing_1 = 0.0;
                    bone
                })
                .validate(),
            Err(RagdollAssetError::InvalidLimits { bone: 1 })
        );
        // The root has no parent joint, so its joint fields are ignored.
        assert!(RagdollAsset::new()
            .with_bone({
                let mut bone = bone(1.0);
                bone.swing_1 = -3.0;
                bone.friction.swing = AngularFriction {
                    viscous: -1.0,
                    coulomb: 0.0,
                    static_speed: 1.0e-3,
                };
                bone
            })
            .validate()
            .is_ok());
    }

    #[test]
    fn a_rejected_joint_is_reported_with_its_reason() {
        let asset = RagdollAsset::new().with_bone(bone(1.0)).with_bone({
            let mut bone = child(0, 1.0);
            bone.friction.twist = AngularFriction {
                viscous: 0.0,
                coulomb: 0.0,
                static_speed: 0.0,
            };
            bone
        });
        assert!(matches!(
            asset.validate(),
            Err(RagdollAssetError::JointRejected { bone: 1, .. })
        ));
    }

    #[test]
    fn mass_ratio_diagnostics_survive_the_general_path() {
        let asset = RagdollAsset::new().with_bone(bone(0.01)).with_bone(child(0, 5.0));
        let skeleton = asset.validate().unwrap();
        assert_eq!(skeleton.definition().diagnostics.mass_ratio_warnings.len(), 1);
    }

    #[test]
    fn humanoid_is_one_convenience_constructor_over_this_path() {
        let skeleton = RagdollAsset::humanoid().validate().unwrap();
        assert_eq!(skeleton.bone_count(), 16);
        assert_eq!(skeleton.definition().part_count(), 16);
        assert_eq!(skeleton.definition().link_count(), 15);
        assert!(skeleton
            .definition()
            .diagnostics
            .mass_ratio_warnings
            .is_empty());
        // The same asset is what the preset builder exposes.
        let preset = super::super::HumanoidPreset::builder();
        assert_eq!(preset.build().unwrap(), *skeleton.definition());
    }
}
