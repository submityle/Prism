//! The runtime-facing sampled clip.
//!
//! [`prism_anim_core`] owns the *trusted header* of a clip but deliberately not
//! its payload: the evaluator has to know how to turn a tick into a pose. This
//! module supplies that payload shape, [`PoseClip`], and the sampling entry
//! point used by [`Instr::SampleClip`](crate::plan::Instr::SampleClip).
//!
//! # Invariants
//!
//! - A clip's joint count is at most its header's `joint_count`, every track
//!   index is inside that range, and no joint appears in two tracks.
//! - Sampling **only writes the channels a track owns**; it never resets the
//!   rest of the pose. That lets the evaluator seed a slot from the rest pose and
//!   then let the clip override exactly what it animates.
//! - Sampling never allocates. All curves are preallocated at load time.
//! - A looping clip wraps its local time into `[0, duration)`; a non-looping
//!   clip clamps, so sampling past the end holds the last key instead of
//!   snapping back to the first.
//! - Sampling a clip whose joint count exceeds the destination pose is an error,
//!   never a truncated write.

use prism_anim_core::{
    AnimError, AnimResult, ClipHeader, JointIndex, Pose, QuatCurve, Tick, Vec3Curve,
};

/// Bit flags for the three pose channels a track can animate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Channel(u8);

impl Channel {
    /// The translation channel.
    pub const TRANSLATION: Self = Self(1 << 0);
    /// The rotation channel.
    pub const ROTATION: Self = Self(1 << 1);
    /// The scale channel.
    pub const SCALE: Self = Self(1 << 2);
    /// Every channel.
    pub const ALL: Self = Self(0b111);

    /// Wraps raw bits.
    #[must_use]
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits & Self::ALL.0)
    }

    /// Returns the raw bits.
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Reports whether every flag of `other` is set.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Reports whether no flag is set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl core::ops::BitOr for Channel {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

/// One joint's animated channels.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipTrack {
    /// Joint this track animates.
    pub joint: JointIndex,
    /// Translation curve, if animated.
    pub translation: Option<Vec3Curve>,
    /// Rotation curve, if animated.
    pub rotation: Option<QuatCurve>,
    /// Scale curve, if animated.
    pub scale: Option<Vec3Curve>,
}

impl ClipTrack {
    /// Creates an empty track for `joint`.
    #[must_use]
    pub fn new(joint: JointIndex) -> Self {
        Self {
            joint,
            translation: None,
            rotation: None,
            scale: None,
        }
    }

    /// Attaches a translation curve.
    #[must_use]
    pub fn with_translation(mut self, curve: Vec3Curve) -> Self {
        self.translation = Some(curve);
        self
    }

    /// Attaches a rotation curve.
    #[must_use]
    pub fn with_rotation(mut self, curve: QuatCurve) -> Self {
        self.rotation = Some(curve);
        self
    }

    /// Attaches a scale curve.
    #[must_use]
    pub fn with_scale(mut self, curve: Vec3Curve) -> Self {
        self.scale = Some(curve);
        self
    }

    /// The channels this track animates.
    #[must_use]
    pub fn channels(&self) -> Channel {
        let mut channels = Channel::default();
        if self.translation.is_some() {
            channels = channels | Channel::TRANSLATION;
        }
        if self.rotation.is_some() {
            channels = channels | Channel::ROTATION;
        }
        if self.scale.is_some() {
            channels = channels | Channel::SCALE;
        }
        channels
    }

    /// Reports whether the track animates `channel`.
    #[must_use]
    pub fn has_channel(&self, channel: Channel) -> bool {
        self.channels().contains(channel)
    }

    /// Reports whether the track animates nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.channels().is_empty()
    }
}

/// A clip's payload: one track per animated joint plus the trusted header.
#[derive(Clone, Debug, PartialEq)]
pub struct PoseClip {
    header: ClipHeader,
    tracks: Vec<ClipTrack>,
}

impl PoseClip {
    /// Validates and wraps tracks under a header.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::malformed`] when the header is invalid, a track index
    /// is outside the header's joint count, a joint appears twice, or a track
    /// animates no channel. Returns [`AnimError::BudgetExceeded`] when the joint
    /// count exceeds the plan limit.
    pub fn new(header: ClipHeader, tracks: Vec<ClipTrack>) -> AnimResult<Self> {
        header.validate()?;
        let joints = usize::from(header.joint_count);
        if joints > crate::plan::MAX_JOINTS {
            return Err(AnimError::BudgetExceeded {
                limit: crate::plan::MAX_JOINTS as u64,
                actual: joints as u64,
                unit: "joints",
            });
        }
        let mut seen = vec![false; joints];
        for track in &tracks {
            let index = usize::from(track.joint.get());
            if index >= joints {
                return Err(AnimError::InvalidReference {
                    kind: "clip track joint",
                });
            }
            if let Some(slot) = seen.get_mut(index) {
                if *slot {
                    return Err(AnimError::malformed("clip has duplicate joint tracks"));
                }
                *slot = true;
            }
            if track.is_empty() {
                return Err(AnimError::malformed("clip track animates no channel"));
            }
        }
        Ok(Self { header, tracks })
    }

    /// The trusted header.
    #[must_use]
    pub fn header(&self) -> &ClipHeader {
        &self.header
    }

    /// Clip duration.
    #[must_use]
    pub fn duration(&self) -> Tick {
        self.header.duration
    }

    /// Number of joints the clip can write.
    #[must_use]
    pub fn joint_count(&self) -> usize {
        usize::from(self.header.joint_count)
    }

    /// The tracks, in authored order.
    #[must_use]
    pub fn tracks(&self) -> &[ClipTrack] {
        &self.tracks
    }

    /// Reports whether the clip loops.
    #[must_use]
    pub fn is_looped(&self) -> bool {
        self.header.looped
    }

    /// Maps an absolute tick onto the clip's local timeline.
    #[must_use]
    pub fn local_tick(&self, tick: Tick) -> Tick {
        let duration = self.header.duration;
        if duration <= Tick::ZERO {
            return Tick::ZERO;
        }
        if self.header.looped {
            tick.wrap(duration)
        } else {
            tick.max(Tick::ZERO).min(duration)
        }
    }

    /// Samples the clip into `out`, writing only the animated channels.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::malformed`] when `out` has fewer joints than the clip
    /// declares.
    pub fn sample_to(&self, tick: Tick, out: &mut Pose) -> AnimResult<()> {
        let joints = self.joint_count();
        if out.len() < joints {
            return Err(AnimError::malformed(
                "clip pose is larger than the destination pose",
            ));
        }
        let local = self.local_tick(tick);
        let (translations, rotations, scales) = out.as_soa_mut();
        for track in &self.tracks {
            let index = usize::from(track.joint.get());
            if index >= joints {
                continue;
            }
            if let Some(curve) = &track.translation
                && let Some(cell) = translations.get_mut(index) {
                    *cell = curve.sample(local);
                }
            if let Some(curve) = &track.rotation
                && let Some(cell) = rotations.get_mut(index) {
                    *cell = curve.sample(local);
                }
            if let Some(curve) = &track.scale
                && let Some(cell) = scales.get_mut(index) {
                    *cell = curve.sample(local);
                }
        }
        Ok(())
    }

    /// Samples one channel of one joint into `out`.
    ///
    /// Returns `false` when the joint has no track for `channel` or when either
    /// index is out of range; the pose is then left untouched.
    pub fn sample_channel_to(
        &self,
        tick: Tick,
        joint: JointIndex,
        channel: Channel,
        out: &mut Pose,
    ) -> bool {
        if channel == Channel::ALL || channel.is_empty() {
            return false;
        }
        let Some(track) = self
            .tracks
            .iter()
            .find(|track| track.joint == joint)
        else {
            return false;
        };
        let local = self.local_tick(tick);
        let index = usize::from(joint.get());
        let (translations, rotations, scales) = out.as_soa_mut();
        if channel.contains(Channel::TRANSLATION) {
            if let (Some(curve), Some(cell)) = (&track.translation, translations.get_mut(index)) {
                *cell = curve.sample(local);
                return true;
            }
            return false;
        }
        if channel.contains(Channel::ROTATION) {
            if let (Some(curve), Some(cell)) = (&track.rotation, rotations.get_mut(index)) {
                *cell = curve.sample(local);
                return true;
            }
            return false;
        }
        if let (Some(curve), Some(cell)) = (&track.scale, scales.get_mut(index)) {
            *cell = curve.sample(local);
            return true;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_anim_core::{
        AdditiveMode, FloatCurve, HermiteCurve, Key, QuatKey, RootMotionMode,
    };
    use prism_math::{Quat, Vec3};

    fn translate_curve(from: Vec3, to: Vec3, duration: Tick) -> Vec3Curve {
        HermiteCurve::new(vec![
            Key::new(Tick::ZERO, from),
            Key::new(duration, to),
        ])
        .expect("curve")
    }

    fn rotation_curve(duration: Tick) -> QuatCurve {
        QuatCurve::new(vec![
            QuatKey::new(Tick::ZERO, Quat::IDENTITY),
            QuatKey::new(
                duration,
                Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_2),
            ),
        ])
        .expect("curve")
    }

    fn clip(looped: bool) -> PoseClip {
        let duration = Tick::from_seconds(1.0);
        let header = ClipHeader::new("walk", duration, 3)
            .expect("header")
            .with_looped(looped);
        let tracks = vec![
            ClipTrack::new(JointIndex::new(0))
                .with_translation(translate_curve(Vec3::ZERO, Vec3::X, duration)),
            ClipTrack::new(JointIndex::new(2)).with_rotation(rotation_curve(duration)),
        ];
        PoseClip::new(header, tracks).expect("clip")
    }

    #[test]
    fn rejects_out_of_range_track() {
        let header = ClipHeader::new("bad", Tick::from_seconds(1.0), 2).expect("header");
        let tracks = vec![ClipTrack::new(JointIndex::new(5))
            .with_translation(HermiteCurve::new(vec![Key::new(Tick::ZERO, Vec3::ZERO)]).expect("c"))];
        assert!(PoseClip::new(header, tracks).is_err());
    }

    #[test]
    fn rejects_duplicate_tracks() {
        let header = ClipHeader::new("dup", Tick::from_seconds(1.0), 2).expect("header");
        let curve = || HermiteCurve::new(vec![Key::new(Tick::ZERO, Vec3::ZERO)]).expect("c");
        let tracks = vec![
            ClipTrack::new(JointIndex::new(0)).with_translation(curve()),
            ClipTrack::new(JointIndex::new(0)).with_scale(curve()),
        ];
        assert!(PoseClip::new(header, tracks).is_err());
    }

    #[test]
    fn rejects_empty_track() {
        let header = ClipHeader::new("empty", Tick::from_seconds(1.0), 2).expect("header");
        let tracks = vec![ClipTrack::new(JointIndex::new(0))];
        assert!(PoseClip::new(header, tracks).is_err());
    }

    #[test]
    fn samples_only_owned_channels() {
        let clip = clip(false);
        let mut pose = Pose::new(3);
        pose.reset();
        pose.set(
            JointIndex::new(1),
            prism_anim_core::JointTransform::from_parts(Vec3::new(7.0, 8.0, 9.0), Quat::IDENTITY, Vec3::ONE),
        );
        clip.sample_to(Tick::ZERO, &mut pose).expect("sample");
        let joint0 = pose.get(JointIndex::new(0)).expect("joint0");
        let joint1 = pose.get(JointIndex::new(1)).expect("joint1");
        assert_eq!(joint0.translation, Vec3::ZERO);
        assert_eq!(joint1.translation, Vec3::new(7.0, 8.0, 9.0));
        assert_eq!(joint1.rotation, Quat::IDENTITY);
    }

    #[test]
    fn clamps_when_not_looped() {
        let clip = clip(false);
        let mut pose = Pose::new(3);
        clip.sample_to(Tick::from_seconds(3.0), &mut pose)
            .expect("sample");
        let joint0 = pose.get(JointIndex::new(0)).expect("joint0");
        assert!((joint0.translation.x - 1.0).abs() < 1.0e-5, "{joint0:?}");
        assert_eq!(clip.local_tick(Tick::from_seconds(3.0)), Tick::from_seconds(1.0));
    }

    #[test]
    fn wraps_when_looped() {
        let clip = clip(true);
        assert_eq!(clip.local_tick(Tick::from_seconds(1.5)), Tick::from_seconds(0.5));
        let mut pose = Pose::new(3);
        clip.sample_to(Tick::from_seconds(1.5), &mut pose)
            .expect("sample");
        let joint0 = pose.get(JointIndex::new(0)).expect("joint0");
        assert!((joint0.translation.x - 0.5).abs() < 1.0e-4, "{joint0:?}");
    }

    #[test]
    fn rejects_small_destination() {
        let clip = clip(false);
        let mut pose = Pose::new(2);
        assert!(clip.sample_to(Tick::ZERO, &mut pose).is_err());
    }

    #[test]
    fn channel_sampling_is_isolated() {
        let clip = clip(false);
        let mut pose = Pose::new(3);
        pose.reset();
        assert!(clip.sample_channel_to(
            Tick::from_seconds(0.5),
            JointIndex::new(0),
            Channel::TRANSLATION,
            &mut pose
        ));
        let joint0 = pose.get(JointIndex::new(0)).expect("joint0");
        assert!((joint0.translation.x - 0.5).abs() < 1.0e-4);
        assert_eq!(joint0.rotation, Quat::IDENTITY);
        assert!(!clip.sample_channel_to(
            Tick::ZERO,
            JointIndex::new(0),
            Channel::ROTATION,
            &mut pose
        ));
        assert!(!clip.sample_channel_to(
            Tick::ZERO,
            JointIndex::new(1),
            Channel::SCALE,
            &mut pose
        ));
    }

    #[test]
    fn header_metadata_is_exposed() {
        let clip = clip(true);
        assert!(clip.is_looped());
        assert_eq!(clip.joint_count(), 3);
        assert_eq!(clip.duration(), Tick::from_seconds(1.0));
        assert_eq!(clip.tracks().len(), 2);
        assert_eq!(clip.header().additive, AdditiveMode::Absolute);
        assert_eq!(clip.header().root_motion, RootMotionMode::None);
        assert!(clip.tracks()[0].has_channel(Channel::TRANSLATION));
        assert!(!clip.tracks()[0].has_channel(Channel::ROTATION));
        assert_eq!(
            clip.tracks()[1].channels(),
            Channel::ROTATION
        );
    }

    #[test]
    fn float_curve_type_alias_is_usable() {
        let curve: FloatCurve = HermiteCurve::new(vec![Key::new(Tick::ZERO, 0.0_f32)]).expect("c");
        assert_eq!(curve.sample(Tick::ZERO), 0.0);
    }
}
