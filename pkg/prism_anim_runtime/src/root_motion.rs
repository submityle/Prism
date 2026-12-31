//! Root motion extraction (design §9.5).
//!
//! Root motion is the part of a clip's motion that must move the character
//! capsule instead of the skeleton: a walk cycle's forward travel, a turn's
//! yaw, a roll's displacement. The runtime never applies it directly to the
//! joint pose — gameplay owns the transform of the character entity, and the
//! animation system only reports the delta that gameplay should apply.
//!
//! Extraction is therefore split in two:
//!
//! - [`extract_into`] turns a tick range into a [`RootMotionDelta`] in the root
//!   joint's parent space, sampling the clip twice.
//! - [`RootMotionDelta::apply_to`] folds that delta into a character transform.
//!
//! The delta carries translation and **yaw only**. Pitch and roll are dropped
//! on purpose: a capsule cannot roll, and letting a clip tilt the character
//! root corrupts ground contact and camera stabilisation. Clips that need
//! vertical displacement (stairs, vaults) must author it into the root
//! translation, which this module forwards verbatim.
//!
//! # Loop wrap
//!
//! A range that crosses a looping clip's wrap point is composed from two
//! sub-ranges rather than sampled across the discontinuity:
//! `delta(from → to) = delta(from → duration) ∘ delta(0 → to)`. Translation
//! sums and yaw adds, so a clip whose last frame does not equal its first still
//! produces the correct motion for the range that actually played.
//!
//! # Contract
//!
//! - Only clips authored with [`RootMotionMode::Extract`] may be queried; any
//!   other mode is a content error, not a silent zero.
//! - The root joint must carry a translation or rotation track, otherwise the
//!   extraction has no source and reports a malformed clip.
//! - Both sampling passes reuse the caller's scratch pose, so a steady-state
//!   extraction allocates nothing.

use prism_anim_core::{AnimError, AnimResult, JointIndex, Pose, RootMotionMode, Tick};
use prism_math::ops;
use prism_math::{Quat, Vec3};

use crate::clip::{Channel, PoseClip};

/// The motion a clip added to the character transform over a tick range.
///
/// Translation is in the root joint's parent space; yaw is radians about the
/// parent's +Y axis and normalised to `(-π, π]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RootMotionDelta {
    translation: Vec3,
    yaw: f32,
}

impl RootMotionDelta {
    /// A delta that moves nothing.
    pub const ZERO: Self = Self {
        translation: Vec3::ZERO,
        yaw: 0.0,
    };

    /// Builds a delta from its parts.
    #[must_use]
    pub const fn new(translation: Vec3, yaw: f32) -> Self {
        Self { translation, yaw }
    }

    /// Returns the translation part.
    #[must_use]
    pub const fn translation(self) -> Vec3 {
        self.translation
    }

    /// Returns the yaw part in radians.
    #[must_use]
    pub const fn yaw(self) -> f32 {
        self.yaw
    }

    /// Reports whether the delta is exactly zero.
    #[must_use]
    pub fn is_zero(self) -> bool {
        self.translation == Vec3::ZERO && self.yaw == 0.0
    }

    /// Reports whether every component is finite.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.translation.is_finite() && self.yaw.is_finite()
    }

    /// Composes two consecutive deltas: `self` first, then `next`.
    ///
    /// Translation is summed in parent space and yaw is added and wrapped, so
    /// the composition is associative up to floating-point rounding.
    #[must_use]
    pub fn compose(self, next: Self) -> Self {
        let translation =
            Vec3::new(self.translation.x + next.translation.x,
                      self.translation.y + next.translation.y,
                      self.translation.z + next.translation.z);
        let yaw = wrap_angle(self.yaw + next.yaw);
        Self { translation, yaw }
    }

    /// Applies the delta to a character transform.
    ///
    /// The translation is rotated by the character's *current* rotation before
    /// being added, so a delta authored in the character's local frame moves
    /// the character along its facing direction. Yaw is post-multiplied:
    /// `rotation = rotation * yaw_quat`.
    pub fn apply_to(self, translation: &mut Vec3, rotation: &mut Quat) {
        let local = yaw_quat(self.yaw);
        let moved = rotate(*rotation, self.translation);
        *translation = Vec3::new(
            translation.x + moved.x,
            translation.y + moved.y,
            translation.z + moved.z,
        );
        *rotation = normalize(mul(*rotation, local));
    }
}

/// Extracts the root motion of `clip` between two ticks into a delta.
///
/// `scratch` must be at least as large as the clip's joint count; it is used
/// for both sampling passes and its previous contents are overwritten.
///
/// # Errors
///
/// Returns [`AnimError::malformed`] when the clip's [`RootMotionMode`] is not
/// [`RootMotionMode::Extract`], when `root` is outside the clip, when the
/// clip has no root track, or when `scratch` is too small.
pub fn extract_into(
    clip: &PoseClip,
    root: JointIndex,
    from: Tick,
    to: Tick,
    scratch: &mut Pose,
) -> AnimResult<RootMotionDelta> {
    if clip.header().root_motion != RootMotionMode::Extract {
        return Err(AnimError::malformed(
            "root motion extraction requires a clip authored with root_motion=Extract",
        ));
    }
    if usize::from(root.get()) >= clip.joint_count() {
        return Err(AnimError::malformed(
            "root motion joint index is outside the clip's joint range",
        ));
    }
    if scratch.len() < clip.joint_count() {
        return Err(AnimError::malformed(
            "root motion scratch pose is smaller than the clip",
        ));
    }
    if from == to {
        return Ok(RootMotionDelta::ZERO);
    }
    let duration = clip.duration();
    if from < to {
        return delta_between(clip, root, from, to, scratch);
    }
    if !clip.is_looped() {
        // A backwards-range query on a non-looping clip is a content error:
        // the clip never played that path.
        return Err(AnimError::malformed(
            "root motion range runs backwards on a non-looping clip",
        ));
    }
    let tail = delta_between(clip, root, from, duration, scratch)?;
    let head = delta_between(clip, root, Tick::new(0), to, scratch)?;
    Ok(tail.compose(head))
}

/// Extracts the root motion of `clip` between two ticks.
///
/// Convenience wrapper over [`extract_into`] that allocates its own scratch
/// pose. Use [`extract_into`] on a hot path.
///
/// # Errors
///
/// Same as [`extract_into`].
pub fn extract(
    clip: &PoseClip,
    root: JointIndex,
    from: Tick,
    to: Tick,
) -> AnimResult<RootMotionDelta> {
    let mut scratch = Pose::new(clip.joint_count());
    extract_into(clip, root, from, to, &mut scratch)
}

fn delta_between(
    clip: &PoseClip,
    root: JointIndex,
    from: Tick,
    to: Tick,
    scratch: &mut Pose,
) -> AnimResult<RootMotionDelta> {
    let (start_translation, start_rotation) = sample_root(clip, root, from, scratch)?;
    let (end_translation, end_rotation) = sample_root(clip, root, to, scratch)?;
    let translation = Vec3::new(
        end_translation.x - start_translation.x,
        end_translation.y - start_translation.y,
        end_translation.z - start_translation.z,
    );
    // Swing-twist decomposition about +Y: for the twist part q = (w, 0, y, 0),
    // the angle is 2*atan2(y, w). This is the yaw a capsule can follow.
    let relative = mul(end_rotation, conjugate(start_rotation));
    let yaw = wrap_angle(2.0 * ops::atan2(relative.y, relative.w));
    Ok(RootMotionDelta { translation, yaw })
}

fn sample_root(
    clip: &PoseClip,
    root: JointIndex,
    tick: Tick,
    scratch: &mut Pose,
) -> AnimResult<(Vec3, Quat)> {
    scratch.reset();
    // Each call samples exactly one channel; ask for both so a clip that only
    // animates rotation still contributes yaw.
    let mut touched = clip.sample_channel_to(tick, root, Channel::TRANSLATION, scratch);
    touched |= clip.sample_channel_to(tick, root, Channel::ROTATION, scratch);
    if !touched {
        return Err(AnimError::malformed(
            "root motion joint has no translation or rotation track",
        ));
    }
    let joint = scratch
        .get(root)
        .ok_or_else(|| AnimError::malformed("root joint is outside the scratch pose"))?;
    Ok((joint.translation, joint.rotation))
}

/// Wraps an angle into `(-π, π]`.
fn wrap_angle(angle: f32) -> f32 {
    use core::f32::consts::{PI, TAU};
    if !angle.is_finite() {
        return angle;
    }
    let mut wrapped = angle - TAU * ((angle + PI) / TAU).floor();
    if wrapped <= -PI {
        wrapped += TAU;
    }
    if wrapped > PI {
        wrapped -= TAU;
    }
    wrapped
}

fn yaw_quat(yaw: f32) -> Quat {
    let half = yaw * 0.5;
    let (sin, cos) = ops::sin_cos(half);
    Quat::from_xyzw(0.0, sin, 0.0, cos)
}

fn conjugate(q: Quat) -> Quat {
    Quat::from_xyzw(-q.x, -q.y, -q.z, q.w)
}

fn mul(a: Quat, b: Quat) -> Quat {
    Quat::from_xyzw(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    )
}

fn rotate(q: Quat, v: Vec3) -> Vec3 {
    // v' = v + 2 * q.xyz × (q.xyz × v + q.w * v)
    let u = Vec3::new(q.x, q.y, q.z);
    let t = cross(u, v) + scale(v, q.w);
    v + scale(cross(u, t), 2.0)
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )
}

fn scale(v: Vec3, s: f32) -> Vec3 {
    Vec3::new(v.x * s, v.y * s, v.z * s)
}

fn normalize(q: Quat) -> Quat {
    let length = ops::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if length == 0.0 || !length.is_finite() {
        return Quat::IDENTITY;
    }
    let inverse = 1.0 / length;
    Quat::from_xyzw(q.x * inverse, q.y * inverse, q.z * inverse, q.w * inverse)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clip::ClipTrack;
    use prism_anim_core::{ClipHeader, Key, QuatKey, QuatCurve, Vec3Curve};

    const ROOT: JointIndex = JointIndex::new(0);
    const DURATION: Tick = Tick::new(60);

    fn yaw(degrees: f32) -> Quat {
        let radians = degrees * core::f32::consts::PI / 180.0;
        Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), radians)
    }

    fn clip(
        translation: Option<Vec3Curve>,
        rotation: Option<QuatCurve>,
        looped: bool,
        extract: bool,
    ) -> PoseClip {
        let header = ClipHeader::new("root-motion-test", DURATION, 1)
            .unwrap()
            .with_root_motion(if extract {
                RootMotionMode::Extract
            } else {
                RootMotionMode::None
            })
            .with_looped(looped);
        let mut track = ClipTrack::new(ROOT);
        if let Some(curve) = translation {
            track = track.with_translation(curve);
        }
        if let Some(curve) = rotation {
            track = track.with_rotation(curve);
        }
        PoseClip::new(header, vec![track]).unwrap()
    }

    fn yaw_clip(degrees: f32) -> PoseClip {
        let curve = QuatCurve::new(vec![
            QuatKey::new(Tick::ZERO, Quat::IDENTITY),
            QuatKey::new(DURATION, yaw(degrees)),
        ])
        .unwrap();
        clip(None, Some(curve), false, true)
    }

    fn looped_yaw_clip(degrees: f32) -> PoseClip {
        let curve = QuatCurve::new(vec![
            QuatKey::new(Tick::ZERO, Quat::IDENTITY),
            QuatKey::new(DURATION, yaw(degrees)),
        ])
        .unwrap();
        clip(None, Some(curve), true, true)
    }

    fn walk_clip() -> PoseClip {
        let curve = Vec3Curve::new(vec![
            Key::new(Tick::ZERO, Vec3::ZERO),
            Key::new(DURATION, Vec3::new(1.0, 0.0, 0.0)),
        ])
        .unwrap();
        clip(Some(curve), None, false, true)
    }

    fn two_joint_clip() -> PoseClip {
        let curve = Vec3Curve::new(vec![
            Key::new(Tick::ZERO, Vec3::ZERO),
            Key::new(DURATION, Vec3::new(1.0, 0.0, 0.0)),
        ])
        .unwrap();
        let header = ClipHeader::new("two-joint", DURATION, 2)
            .unwrap()
            .with_root_motion(RootMotionMode::Extract);
        PoseClip::new(header, vec![ClipTrack::new(ROOT).with_translation(curve)]).unwrap()
    }

    fn without_root_motion() -> PoseClip {
        let curve = Vec3Curve::new(vec![
            Key::new(Tick::ZERO, Vec3::ZERO),
            Key::new(DURATION, Vec3::new(1.0, 0.0, 0.0)),
        ])
        .unwrap();
        clip(Some(curve), None, true, false)
    }

    #[test]
    fn a_pure_yaw_turn_extracts_as_yaw() {
        let clip = yaw_clip(90.0);
        let delta = extract(&clip, ROOT, Tick::new(0), Tick::new(60)).unwrap();
        assert!((delta.yaw().to_degrees() - 90.0).abs() < 1e-3, "{delta:?}");
        assert!(delta.translation().length() < 1e-6);
    }

    #[test]
    fn translation_is_forwarded_in_parent_space() {
        let clip = walk_clip();
        let delta = extract(&clip, ROOT, Tick::new(0), Tick::new(60)).unwrap();
        assert!((delta.translation().x - 1.0).abs() < 1e-5, "{delta:?}");
        assert!(delta.translation().y.abs() < 1e-6);
    }

    #[test]
    fn the_same_tick_extracts_nothing() {
        let clip = walk_clip();
        let delta = extract(&clip, ROOT, Tick::new(17), Tick::new(17)).unwrap();
        assert!(delta.is_zero());
    }

    #[test]
    fn a_clip_without_extract_mode_is_rejected() {
        let clip = without_root_motion();
        let error = extract(&clip, ROOT, Tick::new(0), Tick::new(10)).unwrap_err();
        assert!(error.to_string().contains("root_motion=Extract"), "{error}");
    }

    #[test]
    fn a_wrapped_range_composes_the_two_halves() {
        let clip = looped_yaw_clip(90.0);
        let whole = extract(&clip, ROOT, Tick::new(50), Tick::new(10)).unwrap();
        let tail = extract(&clip, ROOT, Tick::new(50), Tick::new(60)).unwrap();
        let head = extract(&clip, ROOT, Tick::new(0), Tick::new(10)).unwrap();
        let expected = tail.compose(head);
        assert!((whole.yaw() - expected.yaw()).abs() < 1e-5);
    }

    #[test]
    fn a_backwards_range_on_a_non_looping_clip_is_an_error() {
        let clip = walk_clip();
        let error = extract(&clip, ROOT, Tick::new(50), Tick::new(10)).unwrap_err();
        assert!(error.to_string().contains("backwards"), "{error}");
    }

    #[test]
    fn yaw_is_normalised_into_minus_pi_pi() {
        let clip = yaw_clip(350.0);
        let delta = extract(&clip, ROOT, Tick::new(0), Tick::new(60)).unwrap();
        assert!(delta.yaw() <= core::f32::consts::PI);
        assert!((delta.yaw().to_degrees() + 10.0).abs() < 1e-3, "{delta:?}");
    }

    #[test]
    fn applying_a_delta_moves_and_turns_the_character() {
        let mut translation = Vec3::ZERO;
        let mut rotation = Quat::IDENTITY;
        RootMotionDelta::new(Vec3::new(1.0, 0.0, 0.0), core::f32::consts::FRAC_PI_2)
            .apply_to(&mut translation, &mut rotation);
        assert!((translation.x - 1.0).abs() < 1e-6);
        let forward = rotate(rotation, Vec3::new(1.0, 0.0, 0.0));
        assert!((forward.z + 1.0).abs() < 1e-6, "{forward:?}");
    }

    #[test]
    fn composition_is_associative_for_yaw() {
        let a = RootMotionDelta::new(Vec3::ZERO, 0.9);
        let b = RootMotionDelta::new(Vec3::ZERO, 1.2);
        let c = RootMotionDelta::new(Vec3::ZERO, -2.0);
        let left = a.compose(b).compose(c);
        let right = a.compose(b.compose(c));
        assert!((left.yaw() - right.yaw()).abs() < 1e-6);
    }

    #[test]
    fn scratch_pose_reuse_matches_the_allocating_path() {
        let clip = walk_clip();
        let mut scratch = Pose::new(clip.joint_count());
        let reused =
            extract_into(&clip, ROOT, Tick::new(3), Tick::new(29), &mut scratch).unwrap();
        let fresh = extract(&clip, ROOT, Tick::new(3), Tick::new(29)).unwrap();
        assert!((reused.translation().x - fresh.translation().x).abs() < 1e-6);
        assert_eq!(reused.yaw(), fresh.yaw());
    }

    #[test]
    fn a_root_joint_outside_the_clip_is_rejected() {
        let clip = walk_clip();
        let error = extract(&clip, JointIndex::new(7), Tick::new(0), Tick::new(10)).unwrap_err();
        assert!(error.to_string().contains("outside the clip's joint range"), "{error}");
    }

    #[test]
    fn a_scratch_pose_must_cover_the_whole_clip() {
        let clip = two_joint_clip();
        let mut scratch = Pose::new(1);
        let error =
            extract_into(&clip, ROOT, Tick::new(0), Tick::new(10), &mut scratch)
                .unwrap_err();
        assert!(error.to_string().contains("scratch pose"), "{error}");
    }
}
