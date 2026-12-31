//! Clip headers: the trusted, cheap-to-validate description of a motion clip.
//!
//! A [`ClipHeader`] is what a loader can verify before touching payload
//! bytes: duration, joint count, whether the clip is additive, whether it
//! carries root motion and whether it loops. Compressed payloads, cooked
//! assets and imported FBX takes all share this header so the runtime has one
//! shape to reason about.

use crate::error::{AnimError, AnimResult};
use crate::time::Tick;

/// What the runtime should do with a clip's root-motion channels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RootMotionMode {
    /// The clip has no root motion; the root joint is driven by gameplay.
    #[default]
    None,
    /// Root motion is present and must be extracted as a delta transform per
    /// tick, then removed from the pose so the capsule can consume it.
    Extract,
    /// Root motion channels exist but are intentionally ignored (in-place
    /// variant of a clip that also ships a root-motion version).
    Ignore,
}

impl RootMotionMode {
    /// Stable diagnostic name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Extract => "extract",
            Self::Ignore => "ignore",
        }
    }
}

/// How a clip's pose is interpreted relative to its base.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AdditiveMode {
    /// The clip is an absolute pose.
    #[default]
    Absolute,
    /// The clip stores a delta relative to the reference pose baked at cook
    /// time; it must be applied with additive blending, never blended to 0 at
    /// weight 0.5 as if it were absolute.
    Additive,
}

impl AdditiveMode {
    /// Stable diagnostic name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Absolute => "absolute",
            Self::Additive => "additive",
        }
    }
}

/// Descriptive header of an animation clip.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipHeader {
    /// Authoring name, used by diagnostics and montage lookups.
    pub name: Box<str>,
    /// Length in ticks; must be positive.
    pub duration: Tick,
    /// Joint count the clip was authored against.
    pub joint_count: u16,
    /// Absolute or additive semantics.
    pub additive: AdditiveMode,
    /// Root-motion policy.
    pub root_motion: RootMotionMode,
    /// Authoring frame rate, for import diagnostics only.
    pub source_fps: f32,
    /// Whether the clip is intended to loop seamlessly.
    pub looped: bool,
}

impl ClipHeader {
    /// Builds a header and validates it.
    pub fn new(
        name: impl Into<Box<str>>,
        duration: Tick,
        joint_count: u16,
    ) -> AnimResult<Self> {
        let header = Self {
            name: name.into(),
            duration,
            joint_count,
            additive: AdditiveMode::Absolute,
            root_motion: RootMotionMode::None,
            source_fps: 30.0,
            looped: false,
        };
        header.validate()?;
        Ok(header)
    }

    /// Sets the additive mode (builder).
    pub fn with_additive(mut self, additive: AdditiveMode) -> Self {
        self.additive = additive;
        self
    }

    /// Sets the root-motion policy (builder).
    pub fn with_root_motion(mut self, root_motion: RootMotionMode) -> Self {
        self.root_motion = root_motion;
        self
    }

    /// Marks the clip as looping (builder).
    pub fn with_looped(mut self, looped: bool) -> Self {
        self.looped = looped;
        self
    }

    /// Rejects headers that cannot describe a sane clip.
    pub fn validate(&self) -> AnimResult<()> {
        if self.name.is_empty() {
            return Err(AnimError::malformed("clip name is empty"));
        }
        if self.duration <= Tick::ZERO {
            return Err(AnimError::malformed("clip duration must be positive"));
        }
        if self.joint_count == 0 {
            return Err(AnimError::malformed("clip declares zero joints"));
        }
        if !self.source_fps.is_finite() || self.source_fps <= 0.0 {
            return Err(AnimError::malformed("clip source frame rate is invalid"));
        }
        if self.additive == AdditiveMode::Additive && self.root_motion == RootMotionMode::Extract {
            return Err(AnimError::malformed(
                "additive clips cannot extract root motion",
            ));
        }
        Ok(())
    }

    /// Duration in seconds, for UI and diagnostics.
    pub fn duration_seconds(&self) -> f64 {
        self.duration.to_seconds()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_header_roundtrips() {
        let header = ClipHeader::new("run", Tick::from_seconds(1.0), 64).unwrap();
        assert_eq!(header.joint_count, 64);
        assert_eq!(header.additive, AdditiveMode::Absolute);
        assert!((header.duration_seconds() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn rejects_zero_duration_and_joints() {
        assert!(ClipHeader::new("x", Tick::ZERO, 1).is_err());
        assert!(ClipHeader::new("x", Tick::from_seconds(1.0), 0).is_err());
        assert!(ClipHeader::new("", Tick::from_seconds(1.0), 1).is_err());
    }

    #[test]
    fn additive_cannot_extract_root_motion() {
        let header = ClipHeader::new("aim", Tick::from_seconds(1.0), 32)
            .unwrap()
            .with_additive(AdditiveMode::Additive)
            .with_root_motion(RootMotionMode::Extract);
        assert!(header.validate().is_err());
    }

    #[test]
    fn non_finite_fps_is_rejected() {
        let mut header = ClipHeader::new("x", Tick::from_seconds(1.0), 1).unwrap();
        header.source_fps = f32::NAN;
        assert!(header.validate().is_err());
    }
}
