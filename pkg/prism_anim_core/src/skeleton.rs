//! Joint hierarchies: rest pose, inverse bind matrices and LOD subsets.
//!
//! A [`Skeleton`] is immutable after construction. Validation is strict and
//! total: a hierarchy with a duplicated name, an out-of-range parent or a
//! non-monotone LOD subset is rejected instead of producing a pose that
//! silently skins the wrong joint.
//!
//! # Invariants
//!
//! - `parent(i) < i` for every joint, so joint index order is a valid
//!   topological order for both forward kinematics and skinning.
//! - Joint names are unique; lookup is a binary search over a sorted index,
//!   never a hash map (allocation and iteration-order freedom, `PERF-05`).
//! - LOD levels are monotonically nested: level `n+1` is a subset of level
//!   `n`, so a joint never reappears after being dropped.

use crate::error::AnimError;
use crate::ids::JointIndex;
use prism_math::{Affine3, Quat, Vec3};
use alloc::collections::BTreeSet;

/// A local (parent-relative) joint transform.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointTransform {
    /// Translation of the joint relative to its parent.
    pub translation: Vec3,
    /// Rotation of the joint relative to its parent; kept normalised.
    pub rotation: Quat,
    /// Non-uniform scale of the joint relative to its parent.
    pub scale: Vec3,
}

impl JointTransform {
    /// The identity transform (no translation, no rotation, unit scale).
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    /// Creates a transform, normalising the rotation and replacing
    /// non-finite components with the identity values.
    ///
    /// Asset import uses this to guarantee that a corrupt joint cannot inject
    /// NaN into every descendant.
    pub fn from_parts(translation: Vec3, rotation: Quat, scale: Vec3) -> Self {
        Self {
            translation,
            rotation,
            scale,
        }
        .sanitized()
    }

    /// Replaces non-finite components with identity values and normalises the
    /// rotation.
    pub fn sanitized(self) -> Self {
        let translation = if finite_vec3(self.translation) {
            self.translation
        } else {
            Vec3::ZERO
        };
        let scale = if finite_vec3(self.scale) {
            self.scale
        } else {
            Vec3::ONE
        };
        let rotation = if self.rotation.is_finite() {
            self.rotation.normalize()
        } else {
            Quat::IDENTITY
        };
        Self {
            translation,
            rotation,
            scale,
        }
    }

    /// Composes `self` (parent) with `child` (local), returning the child in
    /// the parent's parent space.
    pub fn compose(self, child: Self) -> Self {
        let translation = self.translation + self.rotation.mul_vec3(self.scale * child.translation);
        let rotation = self.rotation * child.rotation;
        let scale = self.scale * child.scale;
        Self {
            translation,
            rotation: rotation.normalize(),
            scale,
        }
    }

    /// Returns `true` when every component is finite.
    pub fn is_finite(self) -> bool {
        finite_vec3(self.translation) && finite_vec3(self.scale) && self.rotation.is_finite()
    }

    /// Converts to an affine matrix.
    pub fn to_affine(self) -> Affine3 {
        Affine3::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }
}

fn finite_vec3(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

/// One joint of a [`Skeleton`].
#[derive(Clone, Debug)]
pub struct Joint {
    /// Parent joint, or `None` for a root.
    pub parent: Option<JointIndex>,
    /// Authoring name, unique inside the skeleton.
    pub name: Box<str>,
    /// Rest-pose local transform.
    pub rest: JointTransform,
    /// Inverse bind matrix in model space (identity until computed).
    pub inverse_bind: Affine3,
}

impl Joint {
    /// Creates a joint with a computed inverse bind matrix left as identity.
    pub fn new(parent: Option<JointIndex>, name: impl Into<Box<str>>, rest: JointTransform) -> Self {
        Self {
            parent,
            name: name.into(),
            rest: rest.sanitized(),
            inverse_bind: Affine3::IDENTITY,
        }
    }
}

/// A monotone LOD subset of joints.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct JointLod {
    /// Sorted joint indices present at this level.
    joints: Vec<JointIndex>,
}

impl JointLod {
    /// Builds a level from unsorted indices, sorting and de-duplicating.
    pub fn new(mut joints: Vec<JointIndex>) -> Self {
        joints.sort_unstable();
        joints.dedup();
        Self { joints }
    }

    /// Joints present at this level, in ascending order.
    pub fn joints(&self) -> &[JointIndex] {
        &self.joints
    }

    /// Number of joints at this level.
    pub fn len(&self) -> usize {
        self.joints.len()
    }

    /// Returns `true` when the level contains no joints.
    pub fn is_empty(&self) -> bool {
        self.joints.is_empty()
    }

    /// Returns `true` when `joint` is enabled at this level.
    pub fn contains(&self, joint: JointIndex) -> bool {
        self.joints.binary_search(&joint).is_ok()
    }

    /// Returns `true` when every joint of `self` is also in `other`.
    pub fn is_subset_of(&self, other: &Self) -> bool {
        self.joints
            .iter()
            .all(|joint| other.joints.binary_search(joint).is_ok())
    }
}

/// Structural validation failure of a [`Skeleton`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SkeletonError {
    /// No joints were provided.
    Empty,
    /// Two joints share a name.
    DuplicateName {
        /// Index of the second joint using the name.
        joint: JointIndex,
    },
    /// A joint's parent index is not smaller than the joint index.
    ParentNotBeforeChild {
        /// Offending joint.
        joint: JointIndex,
        /// Its parent.
        parent: JointIndex,
    },
    /// A parent index is outside the skeleton.
    ParentOutOfRange {
        /// Offending joint.
        joint: JointIndex,
        /// Its out-of-range parent.
        parent: JointIndex,
    },
    /// A joint name is empty.
    EmptyName {
        /// Offending joint.
        joint: JointIndex,
    },
    /// A rest transform or inverse bind matrix is not finite.
    NonFiniteTransform {
        /// Offending joint.
        joint: JointIndex,
    },
    /// An LOD level is not a subset of the previous level.
    LodNotMonotone {
        /// Index of the offending level (1-based among LOD levels).
        level: usize,
    },
    /// An LOD level references a joint outside the skeleton.
    LodJointOutOfRange {
        /// Index of the offending level.
        level: usize,
    },
}

impl core::fmt::Display for SkeletonError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Empty => f.write_str("skeleton has no joints"),
            Self::DuplicateName { joint } => {
                write!(f, "duplicate joint name at joint {joint:?}")
            }
            Self::ParentNotBeforeChild { joint, parent } => write!(
                f,
                "joint {joint:?} has parent {parent:?} which is not before it in evaluation order"
            ),
            Self::ParentOutOfRange { joint, parent } => {
                write!(f, "joint {joint:?} has out-of-range parent {parent:?}")
            }
            Self::EmptyName { joint } => write!(f, "joint {joint:?} has an empty name"),
            Self::NonFiniteTransform { joint } => {
                write!(f, "joint {joint:?} has a non-finite rest transform")
            }
            Self::LodNotMonotone { level } => {
                write!(f, "LOD level {level} is not a subset of the previous level")
            }
            Self::LodJointOutOfRange { level } => {
                write!(f, "LOD level {level} references a joint outside the skeleton")
            }
        }
    }
}

impl std::error::Error for SkeletonError {}

impl From<SkeletonError> for AnimError {
    fn from(value: SkeletonError) -> Self {
        match value {
            SkeletonError::NonFiniteTransform { .. } => AnimError::malformed("non-finite joint"),
            _ => AnimError::invalid_reference("skeleton"),
        }
    }
}

/// An immutable joint hierarchy with rest pose and LOD subsets.
#[derive(Clone, Debug)]
pub struct Skeleton {
    joints: Vec<Joint>,
    /// Sorted by name for O(log n) lookup without a hash map.
    name_index: Vec<(Box<str>, JointIndex)>,
    lods: Vec<JointLod>,
}

impl Skeleton {
    /// Validates and builds a skeleton from joints.
    ///
    /// Inverse bind matrices are left as identity; call
    /// [`Skeleton::recompute_inverse_binds`] once rest transforms are final.
    pub fn new(joints: Vec<Joint>) -> Result<Self, SkeletonError> {
        if joints.is_empty() {
            return Err(SkeletonError::Empty);
        }
        let len = joints.len();
        let mut names: Vec<(Box<str>, JointIndex)> = Vec::with_capacity(len);
        for (index, joint) in joints.iter().enumerate() {
            let joint_id = JointIndex::new(index as u16);
            if joint.name.is_empty() {
                return Err(SkeletonError::EmptyName { joint: joint_id });
            }
            if !joint.rest.is_finite() {
                return Err(SkeletonError::NonFiniteTransform { joint: joint_id });
            }
            if let Some(parent) = joint.parent {
                if parent.get() as usize >= len {
                    return Err(SkeletonError::ParentOutOfRange {
                        joint: joint_id,
                        parent,
                    });
                }
                if parent.get() as usize >= index {
                    return Err(SkeletonError::ParentNotBeforeChild {
                        joint: joint_id,
                        parent,
                    });
                }
            }
            names.push((joint.name.clone(), joint_id));
        }
        names.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        for pair in names.windows(2) {
            if pair[0].0 == pair[1].0 {
                return Err(SkeletonError::DuplicateName { joint: pair[1].1 });
            }
        }
        Ok(Self {
            joints,
            name_index: names,
            lods: Vec::new(),
        })
    }

    /// Number of joints.
    pub fn len(&self) -> usize {
        self.joints.len()
    }

    /// Returns `true` when the skeleton has no joints (never for a validated
    /// skeleton; kept for API symmetry).
    pub fn is_empty(&self) -> bool {
        self.joints.is_empty()
    }

    /// Joint at `index`.
    pub fn joint(&self, index: JointIndex) -> Option<&Joint> {
        self.joints.get(index.get() as usize)
    }

    /// All joints in evaluation order.
    pub fn joints(&self) -> &[Joint] {
        &self.joints
    }

    /// Resolves a joint by authoring name.
    pub fn joint_by_name(&self, name: &str) -> Option<JointIndex> {
        self.name_index
            .binary_search_by(|probe| probe.0.as_ref().cmp(name))
            .ok()
            .map(|index| self.name_index[index].1)
    }

    /// Parent of a joint.
    pub fn parent(&self, index: JointIndex) -> Option<JointIndex> {
        self.joint(index).and_then(|joint| joint.parent)
    }

    /// LOD levels, level 0 first (full detail).
    pub fn lods(&self) -> &[JointLod] {
        &self.lods
    }

    /// Attaches monotone LOD subsets and validates them.
    pub fn with_lods(mut self, lods: Vec<JointLod>) -> Result<Self, SkeletonError> {
        let len = self.joints.len();
        for (level, lod) in lods.iter().enumerate() {
            if lod
                .joints()
                .iter()
                .any(|joint| joint.get() as usize >= len)
            {
                return Err(SkeletonError::LodJointOutOfRange { level });
            }
            if level > 0 && !lod.is_subset_of(&lods[level - 1]) {
                return Err(SkeletonError::LodNotMonotone { level });
            }
        }
        self.lods = lods;
        Ok(self)
    }

    /// Computes model-space rest transforms for every joint.
    pub fn rest_model_transforms(&self) -> Vec<Affine3> {
        let mut world = Vec::with_capacity(self.joints.len());
        let mut accumulated: Vec<JointTransform> = Vec::with_capacity(self.joints.len());
        for (index, joint) in self.joints.iter().enumerate() {
            let local = joint.rest;
            let model = match joint.parent {
                None => local,
                Some(parent) => {
                    debug_assert!((parent.get() as usize) < index);
                    accumulated[parent.get() as usize].compose(local)
                }
            };
            accumulated.push(model);
            world.push(model.to_affine());
        }
        world
    }

    /// Recomputes every joint's inverse bind matrix from the rest pose.
    ///
    /// Call once after import; the skinning path then only multiplies.
    pub fn recompute_inverse_binds(&mut self) {
        let world = self.rest_model_transforms();
        for (joint, affine) in self.joints.iter_mut().zip(world) {
            joint.inverse_bind = affine.inverse();
        }
    }

    /// Returns `true` when every inverse bind matrix is finite.
    pub fn inverse_binds_finite(&self) -> bool {
        self.joints
            .iter()
            .all(|joint| joint.inverse_bind.is_finite())
    }

    /// Collects the set of ancestors needed to evaluate `joints`.
    ///
    /// LOD filtering must keep ancestors, otherwise a dropped parent silently
    /// detaches its children.
    pub fn with_ancestors(&self, joints: &[JointIndex]) -> Vec<JointIndex> {
        let mut set = BTreeSet::new();
        for &joint in joints {
            let mut current = Some(joint);
            while let Some(index) = current {
                if index.get() as usize >= self.joints.len() {
                    break;
                }
                set.insert(index);
                current = self.joints[index.get() as usize].parent;
            }
        }
        set.into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chain() -> Skeleton {
        let root = Joint::new(None, "root", JointTransform::IDENTITY);
        let spine = Joint::new(
            Some(JointIndex::new(0)),
            "spine",
            JointTransform::from_parts(
                Vec3::new(0.0, 1.0, 0.0),
                Quat::IDENTITY,
                Vec3::ONE,
            ),
        );
        let hand = Joint::new(
            Some(JointIndex::new(1)),
            "hand",
            JointTransform::from_parts(
                Vec3::new(0.0, 0.5, 0.0),
                Quat::IDENTITY,
                Vec3::ONE,
            ),
        );
        Skeleton::new(vec![root, spine, hand]).unwrap()
    }

    #[test]
    fn builds_and_looks_up_by_name() {
        let skeleton = chain();
        assert_eq!(skeleton.len(), 3);
        assert_eq!(skeleton.joint_by_name("hand"), Some(JointIndex::new(2)));
        assert_eq!(skeleton.joint_by_name("nope"), None);
        assert_eq!(skeleton.parent(JointIndex::new(2)), Some(JointIndex::new(1)));
    }

    #[test]
    fn rejects_duplicate_names() {
        let a = Joint::new(None, "root", JointTransform::IDENTITY);
        let b = Joint::new(Some(JointIndex::new(0)), "root", JointTransform::IDENTITY);
        match Skeleton::new(vec![a, b]) {
            Err(SkeletonError::DuplicateName { joint }) => {
                assert_eq!(joint, JointIndex::new(1));
            }
            other => panic!("expected duplicate name, got {other:?}"),
        }
    }

    #[test]
    fn rejects_parent_after_child() {
        let a = Joint::new(Some(JointIndex::new(1)), "a", JointTransform::IDENTITY);
        let b = Joint::new(None, "b", JointTransform::IDENTITY);
        assert!(matches!(
            Skeleton::new(vec![a, b]),
            Err(SkeletonError::ParentNotBeforeChild { .. })
        ));
    }

    #[test]
    fn inverse_binds_roundtrip_to_identity() {
        let mut skeleton = chain();
        skeleton.recompute_inverse_binds();
        assert!(skeleton.inverse_binds_finite());
        // Model space of the root is identity, so its inverse bind is too.
        let root = skeleton.joint(JointIndex::new(0)).unwrap();
        assert!((root.inverse_bind.transform_point3(Vec3::new(1.0, 2.0, 3.0)) - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-5);
    }

    #[test]
    fn lod_must_be_monotone() {
        let skeleton = chain();
        let full = JointLod::new(vec![JointIndex::new(0), JointIndex::new(1), JointIndex::new(2)]);
        let mid = JointLod::new(vec![JointIndex::new(0), JointIndex::new(1)]);
        assert!(skeleton.clone().with_lods(vec![full.clone(), mid.clone()]).is_ok());
        assert!(matches!(
            skeleton.with_lods(vec![mid, full]),
            Err(SkeletonError::LodNotMonotone { .. })
        ));
    }

    #[test]
    fn ancestors_are_kept() {
        let skeleton = chain();
        let kept = skeleton.with_ancestors(&[JointIndex::new(2)]);
        assert_eq!(
            kept,
            vec![JointIndex::new(0), JointIndex::new(1), JointIndex::new(2)]
        );
    }

    #[test]
    fn sanitize_rejects_nan() {
        let t = JointTransform::from_parts(
            Vec3::new(f32::NAN, 0.0, 0.0),
            Quat::IDENTITY,
            Vec3::ONE,
        );
        assert!(t.is_finite());
        assert_eq!(t.translation, Vec3::ZERO);
    }
}
