//! The morph-target table and the facial rig that owns it.
//!
//! A [`FaceRig`] is the immutable runtime shape of a face:
//!
//! - the neutral mesh (one `Vec3` per vertex),
//! - up to [`MAX_MORPH_TARGETS`] morph targets, each with a stable
//!   [`MorphId`] and a per-vertex neutral-space delta,
//! - an optional [`JawBone`] and optional [`prism_anim_core::JointIndex`]
//!   pair for the eyes (see [`crate::gaze::EyeRig`]).
//!
//! Deltas are stored target-major in three contiguous `f32` planes (x, y, z),
//! the `SoA` layout the solver walks: for target `t` and vertex `v` the index
//! is `t * vertex_count + v`. Target ids are dense (`id == index`), which is
//! what lets a weight array be indexed by [`MorphId`] directly and keeps the
//! solve allocation free.
//!
//! Registration is strict: duplicate names, non-finite deltas, a mismatched
//! vertex count and a full target table are rejected with a typed
//! [`FaceError`] instead of producing a face that silently skins wrong.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::mem::{size_of, size_of_val};

use prism_anim_core::JointIndex;
use prism_math::Vec3;

use crate::error::FaceError;
use crate::gaze::EyeRig;

/// Upper bound on morph targets per rig (design §11.1: channels ≤ 1024).
pub const MAX_MORPH_TARGETS: usize = 1024;

/// Upper bound on vertices a face mesh may have (`2^18`).
pub const MAX_VERTICES: usize = 1 << 18;

/// Upper bound on pose-space corrective rules per rig (design §11.1).
pub const MAX_CORRECTIVES: usize = 32;

/// Stable identifier of a morph target inside a [`FaceRig`].
///
/// Ids are dense: `id.index()` is the index into both the target table and
/// every per-target weight slice. They never change when targets are added,
/// so authored correctives and tracks can store them.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(transparent)]
pub struct MorphId(u16);

impl MorphId {
    /// Sentinel meaning "no target".
    pub const SENTINEL: Self = Self(u16::MAX);

    /// Creates an id from its dense index.
    pub const fn new(raw: u16) -> Self {
        Self(raw)
    }

    /// Raw dense index.
    pub const fn get(self) -> u16 {
        self.0
    }

    /// Index into weight slices and the target table.
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Returns `true` when this id was never assigned.
    pub const fn is_sentinel(self) -> bool {
        self.0 == u16::MAX
    }
}

impl fmt::Debug for MorphId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_sentinel() {
            f.write_str("MorphId(sentinel)")
        } else {
            write!(f, "MorphId({})", self.0)
        }
    }
}

/// One registered morph target (name plus its stable id).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MorphTarget {
    id: MorphId,
    name: String,
}

impl MorphTarget {
    /// Stable id of this target.
    pub const fn id(&self) -> MorphId {
        self.id
    }

    /// Authoring-visible name (unique inside the rig).
    pub fn name(&self) -> &str {
        &self.name
    }
}

/// A structure-of-arrays view of one target's per-vertex deltas.
///
/// `xs[i]`, `ys[i]` and `zs[i]` are the components of vertex `i`'s delta.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaView<'a> {
    /// X components, one per vertex.
    pub xs: &'a [f32],
    /// Y components, one per vertex.
    pub ys: &'a [f32],
    /// Z components, one per vertex.
    pub zs: &'a [f32],
}

impl DeltaView<'_> {
    /// Number of vertices covered.
    pub fn len(&self) -> usize {
        self.xs.len().min(self.ys.len()).min(self.zs.len())
    }

    /// Returns `true` when the view covers no vertices.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Reconstructs vertex `index`'s delta, or `None` when out of range.
    pub fn vertex(&self, index: usize) -> Option<Vec3> {
        Some(Vec3::new(
            *self.xs.get(index)?,
            *self.ys.get(index)?,
            *self.zs.get(index)?,
        ))
    }
}

/// The jaw channel of a face rig.
///
/// Opening the jaw is a rotation of [`JawBone::joint`] about
/// [`JawBone::axis`] (in the joint's local space) by
/// `open * max_open_deg` degrees. The axis is normalised at construction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JawBone {
    joint: JointIndex,
    axis: Vec3,
    max_open_deg: f32,
}

impl JawBone {
    /// Upper bound accepted for [`JawBone::max_open_deg`].
    pub const MAX_OPEN_DEG: f32 = 80.0;

    /// Validates and builds a jaw channel.
    pub fn new(joint: JointIndex, axis: Vec3, max_open_deg: f32) -> Result<Self, FaceError> {
        if !axis.is_finite() || axis.length_squared() <= 1.0e-12 {
            return Err(FaceError::InvalidJawAxis);
        }
        if !max_open_deg.is_finite() || max_open_deg <= 0.0 || max_open_deg > Self::MAX_OPEN_DEG {
            return Err(FaceError::InvalidJawLimit);
        }
        Ok(Self {
            joint,
            axis: axis.normalize(),
            max_open_deg,
        })
    }

    /// Joint the channel drives.
    pub const fn joint(&self) -> JointIndex {
        self.joint
    }

    /// Normalised rotation axis in joint-local space.
    pub const fn axis(&self) -> Vec3 {
        self.axis
    }

    /// Fully open angle in degrees.
    pub const fn max_open_deg(&self) -> f32 {
        self.max_open_deg
    }
}

/// A validated face: neutral mesh, morph targets and optional bone channels.
///
/// Construction is fallible; once built the rig is read-only for the
/// per-frame path, which is why the solver can borrow it every frame without
/// locking or copying.
#[derive(Clone, Debug)]
pub struct FaceRig {
    neutral: Vec<Vec3>,
    targets: Vec<MorphTarget>,
    /// Sorted by name for `O(log n)` lookup without a hash map.
    names: Vec<(String, MorphId)>,
    delta_x: Vec<f32>,
    delta_y: Vec<f32>,
    delta_z: Vec<f32>,
    jaw: Option<JawBone>,
    eyes: Option<EyeRig>,
}

impl FaceRig {
    /// Creates a rig around a neutral mesh, with no targets registered yet.
    ///
    /// Fails when the mesh is empty, exceeds [`MAX_VERTICES`], or contains a
    /// non-finite position. A non-finite neutral would poison every blended
    /// vertex, so it is rejected at the boundary.
    pub fn new(neutral: Vec<Vec3>) -> Result<Self, FaceError> {
        if neutral.is_empty() {
            return Err(FaceError::EmptyMesh);
        }
        if neutral.len() > MAX_VERTICES {
            return Err(FaceError::VertexLimit {
                limit: MAX_VERTICES,
                actual: neutral.len(),
            });
        }
        for (vertex, position) in neutral.iter().enumerate() {
            if !position.is_finite() {
                return Err(FaceError::NonFiniteNeutral { vertex });
            }
        }
        Ok(Self {
            neutral,
            targets: Vec::new(),
            names: Vec::new(),
            delta_x: Vec::new(),
            delta_y: Vec::new(),
            delta_z: Vec::new(),
            jaw: None,
            eyes: None,
        })
    }

    /// Number of vertices in the face mesh.
    pub fn vertex_count(&self) -> usize {
        self.neutral.len()
    }

    /// Number of registered morph targets.
    pub fn target_count(&self) -> usize {
        self.targets.len()
    }

    /// Neutral (rest) positions, one per vertex.
    pub fn neutral_positions(&self) -> &[Vec3] {
        &self.neutral
    }

    /// Registered targets in id order.
    pub fn targets(&self) -> &[MorphTarget] {
        &self.targets
    }

    /// Looks up a target by id.
    pub fn target(&self, id: MorphId) -> Option<&MorphTarget> {
        self.targets.get(id.index())
    }

    /// Looks up a target id by name (case-sensitive, `O(log n)`).
    pub fn target_by_name(&self, name: &str) -> Option<MorphId> {
        self.names
            .binary_search_by(|(candidate, _)| candidate.as_str().cmp(name))
            .ok()
            .map(|index| self.names[index].1)
    }

    /// Registers a target under the next free id.
    ///
    /// Fails on an empty or duplicate name, a delta block whose length does
    /// not match the neutral mesh, a non-finite delta, or a full table.
    pub fn add_target(&mut self, name: &str, deltas: &[Vec3]) -> Result<MorphId, FaceError> {
        if self.targets.len() >= MAX_MORPH_TARGETS {
            return Err(FaceError::TargetLimit {
                limit: MAX_MORPH_TARGETS,
                actual: self.targets.len() + 1,
            });
        }
        let id = MorphId::new(self.targets.len() as u16);
        if name.is_empty() {
            return Err(FaceError::EmptyTargetName { target: id });
        }
        if self.target_by_name(name).is_some() {
            return Err(FaceError::DuplicateName { target: id });
        }
        if deltas.len() != self.neutral.len() {
            return Err(FaceError::VertexCountMismatch {
                expected: self.neutral.len(),
                actual: deltas.len(),
            });
        }
        for (vertex, delta) in deltas.iter().enumerate() {
            if !delta.is_finite() {
                return Err(FaceError::NonFiniteDelta { target: id, vertex });
            }
        }

        let offset = id.index() * self.neutral.len();
        debug_assert_eq!(offset, self.delta_x.len());
        self.delta_x
            .extend(deltas.iter().map(|delta| delta.x));
        self.delta_y
            .extend(deltas.iter().map(|delta| delta.y));
        self.delta_z
            .extend(deltas.iter().map(|delta| delta.z));

        self.targets.push(MorphTarget {
            id,
            name: String::from(name),
        });
        let position = self
            .names
            .binary_search_by(|(candidate, _)| candidate.as_str().cmp(name))
            .unwrap_or_else(|position| position);
        self.names.insert(position, (String::from(name), id));
        Ok(id)
    }

    /// Returns a target's deltas as three contiguous planes.
    pub fn delta_view(&self, id: MorphId) -> Option<DeltaView<'_>> {
        let count = self.neutral.len();
        let start = id.index().checked_mul(count)?;
        let end = start.checked_add(count)?;
        if id.index() >= self.targets.len() || count == 0 {
            return None;
        }
        Some(DeltaView {
            xs: self.delta_x.get(start..end)?,
            ys: self.delta_y.get(start..end)?,
            zs: self.delta_z.get(start..end)?,
        })
    }

    /// Reconstructs one vertex's delta for a target, or `None` when either
    /// index is out of range.
    pub fn delta(&self, id: MorphId, vertex: usize) -> Option<Vec3> {
        self.delta_view(id)?.vertex(vertex)
    }

    /// Installs (or replaces) the jaw channel.
    pub fn set_jaw(&mut self, jaw: JawBone) {
        self.jaw = Some(jaw);
    }

    /// Clears the jaw channel.
    pub fn clear_jaw(&mut self) {
        self.jaw = None;
    }

    /// The jaw channel, if the rig has one.
    pub const fn jaw(&self) -> Option<JawBone> {
        self.jaw
    }

    /// Installs (or replaces) the eye rig.
    pub fn set_eyes(&mut self, eyes: EyeRig) {
        self.eyes = Some(eyes);
    }

    /// Clears the eye rig.
    pub fn clear_eyes(&mut self) {
        self.eyes = None;
    }

    /// The eye rig, if the rig has one.
    pub const fn eyes(&self) -> Option<EyeRig> {
        self.eyes
    }

    /// Total bytes the rig holds, for the memory budget report.
    pub fn bytes_held(&self) -> usize {
        let vertices = self.neutral.len();
        let planes = vertices * self.targets.len() * 3 * size_of::<f32>();
        size_of_val(&self.neutral)
            + planes
            + self
                .names
                .iter()
                .map(|(name, _)| name.len() + size_of::<MorphId>())
                .sum::<usize>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mesh(count: usize) -> Vec<Vec3> {
        (0..count)
            .map(|index| Vec3::new(index as f32, 0.0, 0.0))
            .collect()
    }

    #[test]
    fn rejects_bad_meshes_and_targets() {
        assert_eq!(FaceRig::new(Vec::new()).unwrap_err(), FaceError::EmptyMesh);
        let bad = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(f32::NAN, 0.0, 0.0)];
        assert_eq!(
            FaceRig::new(bad).unwrap_err(),
            FaceError::NonFiniteNeutral { vertex: 1 }
        );

        let mut rig = FaceRig::new(mesh(4)).unwrap();
        let deltas = vec![Vec3::ZERO; 4];
        let smile = rig.add_target("smile", &deltas).unwrap();
        assert_eq!(smile, MorphId::new(0));
        assert_eq!(rig.target_count(), 1);
        assert_eq!(rig.delta_view(smile).unwrap().len(), 4);

        assert_eq!(
            rig.add_target("smile", &deltas).unwrap_err(),
            FaceError::DuplicateName {
                target: MorphId::new(1)
            }
        );
        assert_eq!(
            rig.add_target("", &deltas).unwrap_err(),
            FaceError::EmptyTargetName {
                target: MorphId::new(1)
            }
        );
        assert!(matches!(
            rig.add_target("blink", &deltas[..3]).unwrap_err(),
            FaceError::VertexCountMismatch {
                expected: 4,
                actual: 3
            }
        ));
        let mut broken = deltas.clone();
        broken[2] = Vec3::new(0.0, f32::INFINITY, 0.0);
        assert_eq!(
            rig.add_target("broken", &broken).unwrap_err(),
            FaceError::NonFiniteDelta {
                target: MorphId::new(1),
                vertex: 2
            }
        );
        assert_eq!(rig.target_count(), 1);
    }

    #[test]
    fn delta_planes_are_target_major() {
        let mut rig = FaceRig::new(mesh(3)).unwrap();
        let first = vec![Vec3::new(1.0, 2.0, 3.0); 3];
        let second = vec![Vec3::new(-1.0, -2.0, -3.0); 3];
        let a = rig.add_target("a", &first).unwrap();
        let b = rig.add_target("b", &second).unwrap();
        assert_eq!(rig.delta(a, 0), Some(Vec3::new(1.0, 2.0, 3.0)));
        assert_eq!(rig.delta(b, 2), Some(Vec3::new(-1.0, -2.0, -3.0)));
        assert_eq!(rig.delta(MorphId::new(9), 0), None);
        assert_eq!(rig.delta(a, 9), None);
        let view = rig.delta_view(b).unwrap();
        assert_eq!(view.xs, &[-1.0, -1.0, -1.0]);
        assert_eq!(view.zs, &[-3.0, -3.0, -3.0]);
        assert_eq!(rig.target_by_name("a"), Some(a));
        assert_eq!(rig.target_by_name("missing"), None);
    }

    #[test]
    fn target_limit_is_enforced() {
        let mut rig = FaceRig::new(mesh(1)).unwrap();
        let deltas = vec![Vec3::ZERO; 1];
        for index in 0..MAX_MORPH_TARGETS {
            let name = alloc::format!("t{index}");
            rig.add_target(&name, &deltas).unwrap();
        }
        assert_eq!(rig.target_count(), MAX_MORPH_TARGETS);
        assert_eq!(
            rig.add_target("overflow", &deltas).unwrap_err(),
            FaceError::TargetLimit {
                limit: MAX_MORPH_TARGETS,
                actual: MAX_MORPH_TARGETS + 1
            }
        );
    }

    #[test]
    fn jaw_validation() {
        assert_eq!(
            JawBone::new(JointIndex::new(0), Vec3::ZERO, 20.0).unwrap_err(),
            FaceError::InvalidJawAxis
        );
        assert_eq!(
            JawBone::new(JointIndex::new(0), Vec3::X, 0.0).unwrap_err(),
            FaceError::InvalidJawLimit
        );
        let jaw = JawBone::new(JointIndex::new(4), Vec3::new(0.0, 0.0, 2.0), 22.0).unwrap();
        assert_eq!(jaw.axis(), Vec3::Z);
        assert_eq!(jaw.max_open_deg(), 22.0);
        let mut rig = FaceRig::new(mesh(1)).unwrap();
        rig.set_jaw(jaw);
        assert_eq!(rig.jaw(), Some(jaw));
        rig.clear_jaw();
        assert_eq!(rig.jaw(), None);
    }
}
