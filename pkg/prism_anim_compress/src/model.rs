//! The authoring-side model the compressor consumes.
//!
//! A [`SourceClip`] is a clip header plus one [`SourceTrack`] per animated
//! joint channel. It is deliberately the *uncompressed* shape: dense keys in,
//! a self-describing bitstream out.
//!
//! # Invariants
//!
//! - [`SourceClip::validate`] is the single gate for the encoder: keys are
//!   strictly increasing in tick, lie inside `[0, duration]`, hold finite
//!   values, and each `(joint, kind)` pair appears at most once.
//! - Rotations may be given at any non-degenerate magnitude; the encoder
//!   normalises them, so `q` and `2q` compress to identical bytes.
//! - Track order in [`SourceClip::tracks`] does not affect the output: the
//!   encoder sorts channels by `(joint, kind)` before writing.

use crate::format::{ChannelKind, MAX_JOINTS};
use prism_anim_core::{AdditiveMode, AnimError, AnimResult, QuatKey, RootMotionMode, Tick};
use prism_math::Vec3;

/// One keyframe of a translation or scale channel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vec3Key {
    /// Position on the timeline.
    pub tick: Tick,
    /// Value at `tick`.
    pub value: Vec3,
}

impl Vec3Key {
    /// Creates a keyframe.
    pub const fn new(tick: Tick, value: Vec3) -> Self {
        Self { tick, value }
    }
}

/// One animated channel of a clip.
#[derive(Clone, Debug, PartialEq)]
pub enum SourceTrack {
    /// Joint-local translation keys.
    Translation {
        /// Joint this channel drives.
        joint: u16,
        /// Dense keys, strictly increasing in tick.
        keys: Vec<Vec3Key>,
    },
    /// Joint-local rotation keys.
    Rotation {
        /// Joint this channel drives.
        joint: u16,
        /// Dense keys, strictly increasing in tick.
        keys: Vec<QuatKey>,
    },
    /// Joint-local scale keys.
    Scale {
        /// Joint this channel drives.
        joint: u16,
        /// Dense keys, strictly increasing in tick.
        keys: Vec<Vec3Key>,
    },
}

impl SourceTrack {
    /// Joint this track drives.
    pub const fn joint(&self) -> u16 {
        match self {
            Self::Translation { joint, .. }
            | Self::Rotation { joint, .. }
            | Self::Scale { joint, .. } => *joint,
        }
    }

    /// Channel kind of this track.
    pub const fn kind(&self) -> ChannelKind {
        match self {
            Self::Translation { .. } => ChannelKind::Translation,
            Self::Rotation { .. } => ChannelKind::Rotation,
            Self::Scale { .. } => ChannelKind::Scale,
        }
    }

    /// Number of source keys.
    pub fn key_count(&self) -> usize {
        match self {
            Self::Translation { keys, .. } | Self::Scale { keys, .. } => keys.len(),
            Self::Rotation { keys, .. } => keys.len(),
        }
    }

    /// Bytes this track occupies in the reference (uncompressed) layout.
    pub fn source_bytes(&self) -> usize {
        let count = self.key_count();
        count.saturating_mul(self.kind().source_value_bytes() + ChannelKind::SOURCE_TICK_BYTES)
    }

    /// Tick of the first key, if any.
    pub fn first_tick(&self) -> Option<Tick> {
        match self {
            Self::Translation { keys, .. } | Self::Scale { keys, .. } => {
                keys.first().map(|key| key.tick)
            }
            Self::Rotation { keys, .. } => keys.first().map(|key| key.tick),
        }
    }

    fn validate(&self, duration: Tick, joint_count: u16) -> AnimResult<()> {
        if self.joint() >= joint_count {
            return Err(AnimError::invalid_reference("channel joint"));
        }
        if self.key_count() == 0 {
            return Err(AnimError::malformed("channel has no keys"));
        }
        match self {
            Self::Translation { keys, .. } | Self::Scale { keys, .. } => {
                let mut previous: Option<Tick> = None;
                for key in keys {
                    if !key.value.is_finite() {
                        return Err(AnimError::malformed("vector key is not finite"));
                    }
                    validate_tick(key.tick, previous, duration)?;
                    previous = Some(key.tick);
                }
            }
            Self::Rotation { keys, .. } => {
                let mut previous: Option<Tick> = None;
                for key in keys {
                    if !key.value.is_finite() {
                        return Err(AnimError::malformed("rotation key is not finite"));
                    }
                    if key.value.length_squared() < 1e-12 {
                        return Err(AnimError::malformed("rotation key is degenerate"));
                    }
                    validate_tick(key.tick, previous, duration)?;
                    previous = Some(key.tick);
                }
            }
        }
        Ok(())
    }
}

fn validate_tick(tick: Tick, previous: Option<Tick>, duration: Tick) -> AnimResult<()> {
    if tick < Tick::ZERO {
        return Err(AnimError::malformed("key precedes tick zero"));
    }
    if tick > duration {
        return Err(AnimError::malformed("key beyond the clip duration"));
    }
    if let Some(previous) = previous
        && tick <= previous
    {
        return Err(AnimError::malformed("keys are not strictly increasing"));
    }
    Ok(())
}

/// An uncompressed clip: header fields plus one track per joint channel.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceClip {
    /// Clip length in ticks; must be positive.
    pub duration: Tick,
    /// Joint count the clip was authored against.
    pub joint_count: u16,
    /// Whether the clip is meant to loop seamlessly.
    pub looped: bool,
    /// Absolute or additive semantics.
    pub additive: AdditiveMode,
    /// Root-motion policy.
    pub root_motion: RootMotionMode,
    /// One track per animated channel.
    pub tracks: Vec<SourceTrack>,
}

impl SourceClip {
    /// Builds and validates a clip.
    pub fn new(duration: Tick, joint_count: u16, tracks: Vec<SourceTrack>) -> AnimResult<Self> {
        let clip = Self {
            duration,
            joint_count,
            looped: false,
            additive: AdditiveMode::Absolute,
            root_motion: RootMotionMode::None,
            tracks,
        };
        clip.validate()?;
        Ok(clip)
    }

    /// Marks the clip as looping (builder).
    pub const fn with_looped(mut self, looped: bool) -> Self {
        self.looped = looped;
        self
    }

    /// Sets the additive mode (builder).
    pub const fn with_additive(mut self, additive: AdditiveMode) -> Self {
        self.additive = additive;
        self
    }

    /// Sets the root-motion policy (builder).
    pub const fn with_root_motion(mut self, root_motion: RootMotionMode) -> Self {
        self.root_motion = root_motion;
        self
    }

    /// Validates header fields, track uniqueness and every key.
    pub fn validate(&self) -> AnimResult<()> {
        if self.duration <= Tick::ZERO {
            return Err(AnimError::malformed("clip duration must be positive"));
        }
        if self.joint_count == 0 {
            return Err(AnimError::malformed("clip declares zero joints"));
        }
        if u32::from(self.joint_count) > MAX_JOINTS {
            return Err(AnimError::BudgetExceeded {
                limit: u64::from(MAX_JOINTS),
                actual: u64::from(self.joint_count),
                unit: "joints",
            });
        }
        if self.additive == AdditiveMode::Additive && self.root_motion == RootMotionMode::Extract {
            return Err(AnimError::malformed(
                "additive clips cannot extract root motion",
            ));
        }
        for track in &self.tracks {
            track.validate(self.duration, self.joint_count)?;
        }
        // Uniqueness of (joint, kind) without allocating a hash set.
        let mut pairs: Vec<(u16, u8)> = self
            .tracks
            .iter()
            .map(|track| (track.joint(), track.kind().code()))
            .collect();
        pairs.sort_unstable();
        for window in pairs.windows(2) {
            if window[0] == window[1] {
                return Err(AnimError::malformed("duplicate channel for one joint"));
            }
        }
        Ok(())
    }

    /// Total number of source keys.
    pub fn key_count(&self) -> usize {
        self.tracks.iter().map(SourceTrack::key_count).sum()
    }

    /// Size of the reference (uncompressed) encoding in bytes.
    pub fn source_bytes(&self) -> usize {
        self.tracks.iter().map(SourceTrack::source_bytes).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_math::Quat;

    fn seconds(value: f64) -> Tick {
        Tick::from_seconds(value)
    }

    fn vec3_track(joint: u16, keys: usize) -> SourceTrack {
        let keys = (0..keys)
            .map(|index| {
                let tick = Tick::new(index as i64 * 1000);
                Vec3Key::new(tick, Vec3::new(index as f32, 0.0, 0.0))
            })
            .collect();
        SourceTrack::Translation { joint, keys }
    }

    #[test]
    fn validate_accepts_a_well_formed_clip() {
        let clip = SourceClip::new(seconds(1.0), 4, vec![vec3_track(0, 3)]).unwrap();
        assert_eq!(clip.key_count(), 3);
        assert_eq!(clip.source_bytes(), 3 * 16);
    }

    #[test]
    fn validate_rejects_duplicate_channels() {
        let clip = SourceClip {
            duration: seconds(1.0),
            joint_count: 4,
            looped: false,
            additive: AdditiveMode::Absolute,
            root_motion: RootMotionMode::None,
            tracks: vec![vec3_track(1, 2), vec3_track(1, 3)],
        };
        assert!(clip.validate().is_err());
    }

    #[test]
    fn validate_rejects_unsorted_duplicate_and_out_of_range_ticks() {
        let mut keys = vec![
            Vec3Key::new(seconds(0.5), Vec3::ZERO),
            Vec3Key::new(seconds(0.5), Vec3::ZERO),
        ];
        let clip = SourceClip {
            duration: seconds(1.0),
            joint_count: 1,
            looped: false,
            additive: AdditiveMode::Absolute,
            root_motion: RootMotionMode::None,
            tracks: vec![SourceTrack::Translation { joint: 0, keys }],
        };
        assert!(clip.validate().is_err());

        keys = vec![Vec3Key::new(seconds(2.0), Vec3::ZERO)];
        let clip = SourceClip {
            duration: seconds(1.0),
            joint_count: 1,
            looped: false,
            additive: AdditiveMode::Absolute,
            root_motion: RootMotionMode::None,
            tracks: vec![SourceTrack::Translation { joint: 0, keys }],
        };
        assert!(clip.validate().is_err());
    }

    #[test]
    fn validate_rejects_empty_channel_and_nan() {
        let clip = SourceClip {
            duration: seconds(1.0),
            joint_count: 1,
            looped: false,
            additive: AdditiveMode::Absolute,
            root_motion: RootMotionMode::None,
            tracks: vec![SourceTrack::Translation {
                joint: 0,
                keys: Vec::new(),
            }],
        };
        assert!(clip.validate().is_err());

        let clip = SourceClip {
            duration: seconds(1.0),
            joint_count: 1,
            looped: false,
            additive: AdditiveMode::Absolute,
            root_motion: RootMotionMode::None,
            tracks: vec![SourceTrack::Rotation {
                joint: 0,
                keys: vec![QuatKey::new(
                    Tick::ZERO,
                    Quat::from_xyzw(f32::NAN, 0.0, 0.0, 1.0),
                )],
            }],
        };
        assert!(clip.validate().is_err());
    }

    #[test]
    fn joint_beyond_the_skeleton_is_a_dangling_reference() {
        let clip = SourceClip {
            duration: seconds(1.0),
            joint_count: 2,
            looped: false,
            additive: AdditiveMode::Absolute,
            root_motion: RootMotionMode::None,
            tracks: vec![vec3_track(2, 2)],
        };
        assert!(matches!(
            clip.validate(),
            Err(AnimError::InvalidReference { .. })
        ));
    }

    #[test]
    fn zero_joint_clip_is_rejected() {
        assert!(SourceClip::new(seconds(1.0), 0, Vec::new()).is_err());
        assert!(SourceClip::new(Tick::ZERO, 1, Vec::new()).is_err());
    }
}
