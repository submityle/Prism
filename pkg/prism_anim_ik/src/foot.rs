//! Contact-marker-driven foot placement.
//!
//! This is the `FootContact` node of the post chain (design §9.2/§9.3). The rule
//! that matters: **the author owns contact timing**. A clip says when a foot is
//! planted, and the solver may only correct the geometry of a foot the clip
//! already marks as planted. An airborne foot is never "fixed": no ground snap,
//! no vertical drift, the pose is returned untouched.
//!
//! # Invariants
//!
//! - No [`ContactMarker`] covering the sample tick (or a `Lift` marker) means the
//!   pose is not written at all, and [`FootCorrection::applied`] is `false`.
//!   Authored air time survives the solver.
//! - A ground-query miss degrades to a zero correction (design §9.3: query miss
//!   => node alpha 0), never to an error and never to a fallback height.
//! - Corrections are vertical only. Horizontal foot sliding is the clip's
//!   business; the solver must not invent translation along the ground.
//! - Lift and drop are clamped to the configured band before the weight is
//!   applied, so a huge terrain mismatch can never teleport the foot.
//! - The reported [`FootCorrection::correction`] is the vector actually applied
//!   to the pose, and the pose is only written when it is non-negligible.
//!
//! Rotation is untouched here: the chain is expected to be re-solved afterwards
//! with [`crate::TwoBoneIk`] (`hip -> knee -> ankle`), which is exactly the post
//! order the design prescribes (`TwoBoneIK` before `FootContact`).

use prism_anim_core::{JointIndex, Pose, Skeleton, Tick};
use prism_math::Vec3;

use crate::error::{IkError, IkResult};
use crate::math::finite_vec3;
use crate::space::{ModelSpace, model_delta_to_local};

/// Author-authored contact classification for a stretch of clip time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContactKind {
    /// The foot is stuck to the ground: correct it.
    Plant,
    /// The foot is in the air: never correct it.
    Lift,
    /// The foot touches the ground but is meant to slide: correct vertically.
    Slide,
}

impl ContactKind {
    /// `true` for kinds that are in contact with the ground.
    pub const fn contacts_ground(self) -> bool {
        matches!(self, Self::Plant | Self::Slide)
    }
}

/// Resolved state of one foot at one tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContactState {
    /// A `Plant` marker covers the tick.
    Planted,
    /// A `Slide` marker covers the tick.
    Sliding,
    /// A `Lift` marker covers the tick.
    Airborne,
    /// No marker covers the tick; the foot has no authored authority.
    Untracked,
}

impl ContactState {
    /// `true` when the state permits a geometric correction.
    pub const fn is_contacting(self) -> bool {
        matches!(self, Self::Planted | Self::Sliding)
    }
}

/// One authored contact interval: `[start, end)` on `joint`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContactMarker {
    /// Foot (or ball) joint the interval applies to.
    pub joint: JointIndex,
    /// First tick covered by the interval.
    pub start: Tick,
    /// First tick *not* covered by the interval.
    pub end: Tick,
    /// Authored classification.
    pub kind: ContactKind,
}

impl ContactMarker {
    /// Creates a contact interval.
    ///
    /// # Errors
    ///
    /// [`IkError::InvalidLimit`] when `end < start`.
    pub fn new(joint: JointIndex, start: Tick, end: Tick, kind: ContactKind) -> IkResult<Self> {
        if end < start {
            return Err(IkError::InvalidLimit {
                what: "contact interval",
            });
        }
        Ok(Self {
            joint,
            start,
            end,
            kind,
        })
    }

    /// `true` when `tick` falls inside `[start, end)`.
    pub fn contains(&self, tick: Tick) -> bool {
        self.start <= tick && tick < self.end
    }
}

/// Resolves the authored state of `joint` at `tick` from a marker slice.
///
/// Later markers override earlier ones, so an author can refine a broad interval
/// with a narrower one. Returns [`ContactState::Untracked`] when nothing covers
/// the tick.
pub fn resolve_state(markers: &[ContactMarker], joint: JointIndex, tick: Tick) -> ContactState {
    let mut state = ContactState::Untracked;
    for marker in markers {
        if marker.joint != joint || !marker.contains(tick) {
            continue;
        }
        state = match marker.kind {
            ContactKind::Plant => ContactState::Planted,
            ContactKind::Lift => ContactState::Airborne,
            ContactKind::Slide => ContactState::Sliding,
        };
    }
    state
}

/// Owned, validated collection of [`ContactMarker`]s (one leg or both).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ContactTrack {
    markers: Vec<ContactMarker>,
}

impl ContactTrack {
    /// Validates and takes ownership of the markers.
    ///
    /// # Errors
    ///
    /// [`IkError::InvalidLimit`] for an inverted or non-finite interval.
    pub fn new(markers: Vec<ContactMarker>) -> IkResult<Self> {
        for marker in &markers {
            if marker.end < marker.start {
                return Err(IkError::InvalidLimit {
                    what: "contact interval",
                });
            }
        }
        Ok(Self { markers })
    }

    /// The validated markers, in authoring order.
    pub fn markers(&self) -> &[ContactMarker] {
        &self.markers
    }

    /// Number of authored intervals.
    pub fn len(&self) -> usize {
        self.markers.len()
    }

    /// `true` when nothing is authored.
    pub fn is_empty(&self) -> bool {
        self.markers.is_empty()
    }

    /// Resolves the state of `joint` at `tick` (see [`resolve_state`]).
    pub fn state_at(&self, joint: JointIndex, tick: Tick) -> ContactState {
        resolve_state(&self.markers, joint, tick)
    }
}

/// Terrain height lookup used by the foot solver.
///
/// Implementations must return the ground height at a world `(x, z)` sample, or
/// `None` when the sample is not covered (outside a navmesh tile, no physics
/// hit). A `None` degrades the node to alpha 0; it is never an error.
pub trait GroundQuery {
    /// Ground height at `(x, z)`, in the pose's model space.
    fn height_at(&self, x: f32, z: f32) -> Option<f32>;
}

/// A perfectly flat ground plane at a constant height.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FlatGround {
    /// Plane height in model space.
    pub height: f32,
}

impl FlatGround {
    /// Creats a plane at `height`.
    pub const fn new(height: f32) -> Self {
        Self { height }
    }

    /// A plane at `y = 0`.
    pub const fn at_origin() -> Self {
        Self { height: 0.0 }
    }
}

impl GroundQuery for FlatGround {
    fn height_at(&self, _x: f32, _z: f32) -> Option<f32> {
        Some(self.height)
    }
}

/// Adapter turning any `Fn(x, z) -> Option<f32>` into a [`GroundQuery`].
///
/// Use it to bridge a physics trace or a heightmap sampler without defining a
/// new type:
///
/// ```
/// use prism_anim_ik::{ClosureGround, GroundQuery};
/// let terrain = ClosureGround::new(|_x: f32, _z: f32| Some(0.25));
/// assert_eq!(terrain.height_at(3.0, 4.0), Some(0.25));
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct ClosureGround<F> {
    f: F,
}

impl<F> ClosureGround<F> {
    /// Wraps a closure or function pointer.
    pub const fn new(f: F) -> Self {
        Self { f }
    }

    /// Returns the wrapped closure.
    pub fn into_inner(self) -> F {
        self.f
    }
}

impl<F> GroundQuery for ClosureGround<F>
where
    F: Fn(f32, f32) -> Option<f32>,
{
    fn height_at(&self, x: f32, z: f32) -> Option<f32> {
        (self.f)(x, z).filter(|height| height.is_finite())
    }
}

/// Tuning for [`FootPlacement`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FootPlacementConfig {
    /// Maximum upward correction in metres (default `0.10`, i.e. 10 cm).
    pub max_lift: f32,
    /// Maximum downward correction in metres (default `0.25`, i.e. 25 cm).
    pub max_drop: f32,
    /// Blend weight in `[0, 1]` applied after clamping.
    pub weight: f32,
    /// Corrections smaller than this (metres) are ignored to avoid jitter.
    pub tolerance: f32,
    /// Desired clearance of the contact point above the ground (metres).
    pub sole_offset: f32,
}

impl Default for FootPlacementConfig {
    fn default() -> Self {
        Self {
            max_lift: 0.10,
            max_drop: 0.25,
            weight: 1.0,
            tolerance: 5.0e-4,
            sole_offset: 0.0,
        }
    }
}

impl FootPlacementConfig {
    /// Validates the tuning values.
    ///
    /// # Errors
    ///
    /// [`IkError::NonFinite`] for non-finite values and [`IkError::InvalidLimit`]
    /// for negative limits, a weight outside `[0, 1]` or a negative tolerance.
    pub fn validate(&self) -> IkResult<()> {
        let values = [
            self.max_lift,
            self.max_drop,
            self.weight,
            self.tolerance,
            self.sole_offset,
        ];
        if !values.iter().all(|value| value.is_finite()) {
            return Err(IkError::non_finite("foot placement config"));
        }
        if self.max_lift < 0.0
            || self.max_drop < 0.0
            || self.tolerance < 0.0
            || !(0.0..=1.0).contains(&self.weight)
        {
            return Err(IkError::InvalidLimit {
                what: "foot placement",
            });
        }
        Ok(())
    }
}

/// What the foot solver did, and why.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FootCorrection {
    /// The corrected foot joint.
    pub foot: JointIndex,
    /// Authored state at the sampled tick.
    pub state: ContactState,
    /// `true` when the ground query answered.
    pub ground_hit: bool,
    /// Height of the contact point before correction.
    pub current_height: f32,
    /// Ground height the contact point was driven to (0 when the query missed).
    pub target_height: f32,
    /// Requested vertical delta before clamping and weighing.
    pub requested_delta: f32,
    /// Model-space correction actually applied (zero when nothing was written).
    pub correction: Vec3,
    /// `true` when the lift/drop band cut the requested delta.
    pub clamped: bool,
    /// `true` when the pose was written.
    pub applied: bool,
}

/// Contact-driven vertical foot solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FootPlacement {
    config: FootPlacementConfig,
    toe_offset: Vec3,
}

impl Default for FootPlacement {
    fn default() -> Self {
        Self {
            config: FootPlacementConfig::default(),
            toe_offset: Vec3::ZERO,
        }
    }
}

impl FootPlacement {
    /// Creates a solver from validated tuning.
    ///
    /// # Errors
    ///
    /// Propagates [`FootPlacementConfig::validate`].
    pub fn new(config: FootPlacementConfig) -> IkResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            toe_offset: Vec3::ZERO,
        })
    }

    /// Sets the ankle-to-toe offset, in the foot joint's local frame (builder).
    ///
    /// The offset is rotated by the foot's model rotation each solve, so a
    /// rolled ankle moves the contact point with it.
    ///
    /// # Errors
    ///
    /// [`IkError::NonFinite`] for a non-finite offset.
    pub fn with_toe_offset(mut self, offset: Vec3) -> IkResult<Self> {
        if !finite_vec3(offset) {
            return Err(IkError::non_finite("toe offset"));
        }
        self.toe_offset = offset;
        Ok(self)
    }

    /// The active tuning.
    pub const fn config(&self) -> FootPlacementConfig {
        self.config
    }

    /// The ankle-to-toe offset in the foot's local frame.
    pub const fn toe_offset(&self) -> Vec3 {
        self.toe_offset
    }

    /// Computes the correction against an already evaluated pose.
    ///
    /// Does not write anything; use [`Self::apply`] to also modify the pose.
    ///
    /// # Errors
    ///
    /// [`IkError::JointOutOfRange`] when `foot` is not in `skeleton`, and
    /// [`IkError::NonFinite`] when the foot's transform is not finite.
    pub fn solve(
        &self,
        model: &ModelSpace,
        skeleton: &Skeleton,
        foot: JointIndex,
        markers: &[ContactMarker],
        ground: &dyn GroundQuery,
        tick: Tick,
    ) -> IkResult<FootCorrection> {
        if skeleton.joint(foot).is_none() {
            return Err(IkError::JointOutOfRange { joint: foot });
        }
        let position = model.position(foot)?;
        let rotation = model.rotation(foot)?;
        if !position.is_finite() || !rotation.is_finite() {
            return Err(IkError::non_finite("foot transform"));
        }
        let contact = position + rotation.mul_vec3(self.toe_offset);
        if !finite_vec3(contact) {
            return Err(IkError::non_finite("contact point"));
        }
        let state = resolve_state(markers, foot, tick);

        let mut correction = FootCorrection {
            foot,
            state,
            ground_hit: false,
            current_height: contact.y,
            target_height: contact.y,
            requested_delta: 0.0,
            correction: Vec3::ZERO,
            clamped: false,
            applied: false,
        };
        if !state.is_contacting() {
            return Ok(correction);
        }
        let Some(ground_height) = ground.height_at(contact.x, contact.z) else {
            // Design §9.3: a query miss means alpha 0, not a fallback height.
            return Ok(correction);
        };
        if !ground_height.is_finite() {
            return Ok(correction);
        }
        correction.ground_hit = true;
        let target = ground_height + self.config.sole_offset;
        correction.target_height = target;

        let requested = target - contact.y;
        correction.requested_delta = requested;
        let mut bounded = if requested >= 0.0 {
            requested.min(self.config.max_lift)
        } else {
            requested.max(-self.config.max_drop)
        };
        correction.clamped = bounded != requested;
        bounded *= self.config.weight;
        if bounded.abs() < self.config.tolerance {
            return Ok(correction);
        }
        correction.correction = Vec3::new(0.0, bounded, 0.0);
        correction.applied = true;
        Ok(correction)
    }

    /// Solves and writes the vertical correction into `pose`.
    ///
    /// Only the foot joint's translation changes (converted into its parent's
    /// space, so scale-aware parents behave); rotations are left alone. This is
    /// the shortcut for rigs whose foot has no leg-IK node above it.
    ///
    /// # Caveat
    ///
    /// A translation moves the end effector, so the last bone grows by exactly
    /// the applied correction (`|knee→foot|` = authored length + delta). When
    /// the chain must stay rigid, prefer [`Self::solve`] — it is read-only —
    /// and fold [`FootCorrection::correction`] into the limb target:
    ///
    /// ```text
    /// let correction = foot.solve(&model, &skeleton, ankle, &markers, &ground, tick)?;
    /// ik.solve_pose(&mut pose, &skeleton, chain, target + correction.correction, pole)?;
    /// ```
    ///
    /// Re-solving after this call cannot undo the stretch: the solver measures
    /// its limb lengths from the pose it is handed.
    ///
    /// # Errors
    ///
    /// As [`Self::solve`], plus [`IkError::PoseTooSmall`] when `pose` is shorter
    /// than the skeleton.
    pub fn apply(
        &self,
        pose: &mut Pose,
        skeleton: &Skeleton,
        foot: JointIndex,
        markers: &[ContactMarker],
        ground: &dyn GroundQuery,
        tick: Tick,
    ) -> IkResult<FootCorrection> {
        let model = ModelSpace::from_pose(skeleton, pose)?;
        let correction = self.solve(&model, skeleton, foot, markers, ground, tick)?;
        if !correction.applied {
            return Ok(correction);
        }
        let local = pose
            .get(foot)
            .ok_or(IkError::JointOutOfRange { joint: foot })?;
        let (parent_rotation, parent_scale) = match skeleton.parent(foot) {
            Some(parent) => (model.rotation(parent)?, model.scale(parent)?),
            None => (prism_math::Quat::IDENTITY, Vec3::ONE),
        };
        let local_delta = model_delta_to_local(parent_rotation, parent_scale, correction.correction);
        if !finite_vec3(local_delta) {
            return Err(IkError::non_finite("foot correction"));
        }
        if !pose.set(
            foot,
            prism_anim_core::JointTransform {
                translation: local.translation + local_delta,
                ..local
            },
        ) {
            return Err(IkError::JointOutOfRange { joint: foot });
        }
        Ok(correction)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_anim_core::{Joint, JointTransform};
    use prism_math::Quat;

    const TICK: Tick = Tick::new(500);

    fn foot_skeleton(translation: Vec3) -> Skeleton {
        match Skeleton::new(vec![Joint::new(
            None,
            "ball",
            JointTransform::from_parts(translation, Quat::IDENTITY, Vec3::ONE),
        )]) {
            Ok(skeleton) => skeleton,
            Err(error) => panic!("test skeleton rejected: {error:?}"),
        }
    }

    fn planted() -> ContactMarker {
        ContactMarker::new(JointIndex::new(0), Tick::ZERO, Tick::new(1000), ContactKind::Plant)
            .unwrap()
    }

    fn lifted() -> ContactMarker {
        ContactMarker::new(JointIndex::new(0), Tick::ZERO, Tick::new(1000), ContactKind::Lift)
            .unwrap()
    }

    fn solver() -> FootPlacement {
        FootPlacement::new(FootPlacementConfig::default()).unwrap()
    }

    #[test]
    fn planted_foot_snaps_to_the_ground() {
        let skeleton = foot_skeleton(Vec3::new(0.0, 0.05, 0.0));
        let mut pose = Pose::from_skeleton(&skeleton);
        let ground = FlatGround::at_origin();
        let correction = solver()
            .apply(&mut pose, &skeleton, JointIndex::new(0), &[planted()], &ground, TICK)
            .unwrap();
        assert!(correction.applied);
        assert_eq!(correction.state, ContactState::Planted);
        assert!(!correction.clamped);
        let model = ModelSpace::from_pose(&skeleton, &pose).unwrap();
        let height = model.position(JointIndex::new(0)).unwrap().y;
        assert!(height.abs() <= 5.0e-4, "height {height}");
        assert!((correction.correction.y - -0.05).abs() < 1.0e-5);
    }

    #[test]
    fn airborne_foot_is_untouched() {
        let skeleton = foot_skeleton(Vec3::new(0.0, 0.4, 0.0));
        let mut pose = Pose::from_skeleton(&skeleton);
        let before = pose.clone();
        let ground = FlatGround::at_origin();
        let correction = solver()
            .apply(&mut pose, &skeleton, JointIndex::new(0), &[lifted()], &ground, TICK)
            .unwrap();
        assert!(!correction.applied);
        assert_eq!(correction.state, ContactState::Airborne);
        assert_eq!(correction.correction, Vec3::ZERO);
        assert_eq!(pose, before);
    }

    #[test]
    fn untracked_foot_is_untouched() {
        let skeleton = foot_skeleton(Vec3::new(0.0, 0.4, 0.0));
        let mut pose = Pose::from_skeleton(&skeleton);
        let before = pose.clone();
        let correction = solver()
            .apply(
                &mut pose,
                &skeleton,
                JointIndex::new(0),
                &[],
                &FlatGround::at_origin(),
                TICK,
            )
            .unwrap();
        assert!(!correction.applied);
        assert_eq!(correction.state, ContactState::Untracked);
        assert_eq!(pose, before);
    }

    #[test]
    fn drop_is_clamped_to_the_configured_band() {
        let skeleton = foot_skeleton(Vec3::new(0.0, 0.6, 0.0));
        let mut pose = Pose::from_skeleton(&skeleton);
        let ground = FlatGround::new(-1.0);
        let correction = solver()
            .apply(&mut pose, &skeleton, JointIndex::new(0), &[planted()], &ground, TICK)
            .unwrap();
        assert!(correction.clamped);
        assert!((correction.correction.y + 0.25).abs() < 1.0e-5, "correction {:?}", correction.correction);
        let model = ModelSpace::from_pose(&skeleton, &pose).unwrap();
        let height = model.position(JointIndex::new(0)).unwrap().y;
        assert!((height - 0.35).abs() < 1.0e-5, "height {height}");
    }

    #[test]
    fn lift_is_clamped_to_the_configured_band() {
        let skeleton = foot_skeleton(Vec3::new(0.0, -0.5, 0.0));
        let mut pose = Pose::from_skeleton(&skeleton);
        let correction = solver()
            .apply(
                &mut pose,
                &skeleton,
                JointIndex::new(0),
                &[planted()],
                &FlatGround::new(0.5),
                TICK,
            )
            .unwrap();
        assert!(correction.clamped);
        assert!((correction.correction.y - 0.10).abs() < 1.0e-6, "correction {:?}", correction.correction);
    }

    #[test]
    fn weight_blends_the_correction() {
        let config = FootPlacementConfig {
            weight: 0.5,
            ..FootPlacementConfig::default()
        };
        let solver = FootPlacement::new(config).unwrap();
        let skeleton = foot_skeleton(Vec3::new(0.0, 0.2, 0.0));
        let mut pose = Pose::from_skeleton(&skeleton);
        let correction = solver
            .apply(
                &mut pose,
                &skeleton,
                JointIndex::new(0),
                &[planted()],
                &FlatGround::at_origin(),
                TICK,
            )
            .unwrap();
        assert!((correction.correction.y + 0.1).abs() < 1.0e-6);
        let model = ModelSpace::from_pose(&skeleton, &pose).unwrap();
        let height = model.position(JointIndex::new(0)).unwrap().y;
        assert!((height - 0.1).abs() < 1.0e-6, "height {height}");
    }

    #[test]
    fn a_ground_query_miss_degrades_to_zero() {
        struct Missing;
        impl GroundQuery for Missing {
            fn height_at(&self, _x: f32, _z: f32) -> Option<f32> {
                None
            }
        }
        let skeleton = foot_skeleton(Vec3::new(0.0, 0.3, 0.0));
        let mut pose = Pose::from_skeleton(&skeleton);
        let before = pose.clone();
        let correction = solver()
            .apply(&mut pose, &skeleton, JointIndex::new(0), &[planted()], &Missing, TICK)
            .unwrap();
        assert!(!correction.ground_hit);
        assert!(!correction.applied);
        assert_eq!(pose, before);
    }

    #[test]
    fn a_tiny_delta_is_ignored() {
        let skeleton = foot_skeleton(Vec3::new(0.0, 0.0001, 0.0));
        let mut pose = Pose::from_skeleton(&skeleton);
        let before = pose.clone();
        let correction = solver()
            .apply(
                &mut pose,
                &skeleton,
                JointIndex::new(0),
                &[planted()],
                &FlatGround::at_origin(),
                TICK,
            )
            .unwrap();
        assert!(!correction.applied);
        assert_eq!(pose, before);
    }

    #[test]
    fn contact_authority_follows_the_tick() {
        let markers = vec![
            ContactMarker::new(
                JointIndex::new(0),
                Tick::ZERO,
                Tick::new(400),
                ContactKind::Plant,
            )
            .unwrap(),
            ContactMarker::new(
                JointIndex::new(0),
                Tick::new(400),
                Tick::new(900),
                ContactKind::Lift,
            )
            .unwrap(),
        ];
        assert_eq!(
            resolve_state(&markers, JointIndex::new(0), Tick::new(200)),
            ContactState::Planted
        );
        assert_eq!(
            resolve_state(&markers, JointIndex::new(0), Tick::new(400)),
            ContactState::Airborne
        );
        assert_eq!(
            resolve_state(&markers, JointIndex::new(0), Tick::new(900)),
            ContactState::Untracked
        );
        // A later marker overrides an overlapping earlier one.
        let overlapping = vec![
            planted(),
            ContactMarker::new(
                JointIndex::new(0),
                Tick::new(400),
                Tick::new(600),
                ContactKind::Slide,
            )
            .unwrap(),
        ];
        assert_eq!(
            resolve_state(&overlapping, JointIndex::new(0), Tick::new(500)),
            ContactState::Sliding
        );
    }

    #[test]
    fn slide_is_corrected_and_lift_is_not() {
        assert!(ContactKind::Slide.contacts_ground());
        assert!(ContactKind::Plant.contacts_ground());
        assert!(!ContactKind::Lift.contacts_ground());
        assert!(ContactState::Sliding.is_contacting());
        assert!(!ContactState::Airborne.is_contacting());
    }

    #[test]
    fn the_toe_offset_moves_the_contact_point() {
        let skeleton = foot_skeleton(Vec3::new(0.0, 0.1, 0.0));
        let mut pose = Pose::from_skeleton(&skeleton);
        let solver = FootPlacement::new(FootPlacementConfig::default())
            .unwrap()
            .with_toe_offset(Vec3::new(0.0, -0.1, 0.2))
            .unwrap();
        let correction = solver
            .apply(
                &mut pose,
                &skeleton,
                JointIndex::new(0),
                &[planted()],
                &FlatGround::at_origin(),
                TICK,
            )
            .unwrap();
        // The contact point was already on the ground, so nothing moves.
        assert!(!correction.applied, "correction {correction:?}");
        assert!(correction.current_height.abs() < 1.0e-6);
    }

    #[test]
    fn closure_ground_adapter_samples_the_terrain() {
        let terrain = ClosureGround::new(|x: f32, z: f32| Some(0.1 * x + 0.05 * z));
        assert_eq!(terrain.height_at(2.0, 4.0), Some(0.4));
        let skeleton = foot_skeleton(Vec3::new(0.0, 0.5, 0.0));
        let mut pose = Pose::from_skeleton(&skeleton);
        let solver = solver()
            .with_toe_offset(Vec3::new(2.0, 0.0, 4.0))
            .unwrap();
        let correction = solver
            .apply(&mut pose, &skeleton, JointIndex::new(0), &[planted()], &terrain, TICK)
            .unwrap();
        assert!(correction.applied);
        assert!((correction.target_height - 0.4).abs() < 1.0e-6);
        assert!((correction.correction.y + 0.1).abs() < 1.0e-6);
    }

    #[test]
    fn invalid_config_and_markers_are_rejected() {
        assert!(FootPlacement::new(FootPlacementConfig {
            weight: 2.0,
            ..FootPlacementConfig::default()
        })
        .is_err());
        assert!(FootPlacement::new(FootPlacementConfig {
            max_drop: -0.1,
            ..FootPlacementConfig::default()
        })
        .is_err());
        assert!(FootPlacement::new(FootPlacementConfig {
            tolerance: f32::NAN,
            ..FootPlacementConfig::default()
        })
        .is_err());
        assert!(
            ContactMarker::new(
                JointIndex::new(0),
                Tick::new(10),
                Tick::new(5),
                ContactKind::Plant
            )
            .is_err()
        );
        assert!(solver().with_toe_offset(Vec3::new(f32::NAN, 0.0, 0.0)).is_err());
        assert!(ContactTrack::new(vec![lifted()]).unwrap().len() == 1);
    }

    #[test]
    fn apply_is_bit_deterministic() {
        let skeleton = foot_skeleton(Vec3::new(0.13, 0.37, -0.21));
        let mut first = Pose::from_skeleton(&skeleton);
        let mut second = Pose::from_skeleton(&skeleton);
        let ground = FlatGround::new(0.05);
        let a = solver()
            .apply(&mut first, &skeleton, JointIndex::new(0), &[planted()], &ground, TICK)
            .unwrap();
        let b = solver()
            .apply(&mut second, &skeleton, JointIndex::new(0), &[planted()], &ground, TICK)
            .unwrap();
        assert_eq!(a.correction.to_array().map(f32::to_bits), b.correction.to_array().map(f32::to_bits));
        assert_eq!(first, second);
    }

    #[test]
    fn apply_moves_the_foot_by_the_delta_and_lengthens_the_last_bone() {
        let skeleton = foot_skeleton(Vec3::new(0.0, 0.2, 0.0));
        let mut pose = Pose::from_skeleton(&skeleton);
        let foot = JointIndex::new(0);
        let before = ModelSpace::from_pose(&skeleton, &pose).unwrap();
        let correction = solver()
            .apply(&mut pose, &skeleton, foot, &[planted()], &FlatGround::at_origin(), TICK)
            .unwrap();
        let after = ModelSpace::from_pose(&skeleton, &pose).unwrap();
        let joint = skeleton.joint(foot).unwrap();
        let parent_rotation = joint.parent.map_or(Quat::IDENTITY, |parent| {
            before.rotation(parent).unwrap_or(Quat::IDENTITY)
        });
        let parent_space = parent_rotation.inverse().mul_vec3(correction.correction);
        let written = pose.get(foot).unwrap().translation - joint.rest.translation;
        assert!(written.abs_diff_eq(parent_space, 1.0e-6), "written {written:?}");
        let moved = after.position(foot).unwrap() - before.position(foot).unwrap();
        assert!(moved.abs_diff_eq(correction.correction, 1.0e-5), "moved {moved:?}");
    }

    #[test]
    fn out_of_range_foot_is_rejected() {
        let skeleton = foot_skeleton(Vec3::ZERO);
        let mut pose = Pose::from_skeleton(&skeleton);
        assert!(matches!(
            solver().apply(
                &mut pose,
                &skeleton,
                JointIndex::new(4),
                &[planted()],
                &FlatGround::at_origin(),
                TICK
            ),
            Err(IkError::JointOutOfRange { .. })
        ));
    }
}
