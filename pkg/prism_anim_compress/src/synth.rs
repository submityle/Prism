//! Deterministic synthetic clips.
//!
//! These clips exist so tests, benchmarks and tools share one non-trivial
//! workload: mixed translation/rotation/scale channels, smooth and fast
//! motion, constant channels and a single-key channel. Nothing here is
//! random at runtime — the "noise" is a fixed splitmix64 sequence keyed by the
//! joint index, so two calls with the same [`SynthSpec`] produce identical
//! clips.
//!
//! # Invariants
//!
//! - Key ticks are `i * duration / frames` in integer arithmetic, strictly
//!   increasing and never beyond `duration`.
//! - Every generated clip passes [`SourceClip::validate`].
//! - The default spec is 60 joints, 2 s at 30 fps (61 keys per channel).

use crate::model::{SourceClip, SourceTrack, Vec3Key};
use prism_anim_core::{QuatKey, Tick};
use prism_math::{ops, Quat, Vec3};
use std::f32::consts::TAU;

/// Shape of a synthetic clip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SynthSpec {
    /// Number of joints to animate.
    pub joints: u16,
    /// Clip duration in ticks.
    pub duration: Tick,
    /// Number of key intervals; a channel gets `frames + 1` keys.
    pub frames: u32,
}

impl Default for SynthSpec {
    fn default() -> Self {
        Self {
            joints: 60,
            duration: Tick::new(2_000_000),
            frames: 60,
        }
    }
}

impl SynthSpec {
    /// 60 joints, 2 s, 30 fps.
    pub const fn standard() -> Self {
        Self {
            joints: 60,
            duration: Tick::new(2_000_000),
            frames: 60,
        }
    }

    /// Tick of frame `index`.
    pub fn tick(&self, index: u32) -> Tick {
        let duration = self.duration.raw().max(1);
        Tick::new((i64::from(index) * duration) / i64::from(self.frames.max(1)))
    }
}

/// Fixed splitmix64 step, used to derive per-joint constants.
const fn mix(mut state: u64) -> u64 {
    state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic value in `[0, 1)` for a `(joint, salt)` pair.
fn random_unit(joint: u16, salt: u64) -> f32 {
    let seed = mix(mix(u64::from(joint)) ^ salt);
    (seed >> 11) as f32 / (1u64 << 53) as f32
}

/// Builds the standard mixed-channel clip.
pub fn synthetic_clip(spec: &SynthSpec) -> SourceClip {
    let frames = spec.frames.max(1);
    let mut tracks = Vec::with_capacity(usize::from(spec.joints) * 3);
    for joint in 0..spec.joints {
        let phase = random_unit(joint, 0x51) * TAU;
        // Dominant motion is slow (0.3–0.5 cycles across a 2 s clip) with a
        // small higher-frequency accent, which is what makes key reduction
        // pay off the way it does on real character animation.
        let speed = 0.3 + random_unit(joint, 0x52) * 0.2;
        let accent_speed = 2.5 + random_unit(joint, 0x57) * 1.5;
        let accent_phase = random_unit(joint, 0x58) * TAU;
        let axis = Vec3::new(
            random_unit(joint, 0x53) - 0.5,
            random_unit(joint, 0x54) - 0.5,
            random_unit(joint, 0x55) - 0.5,
        )
        .normalize();
        let lean = random_unit(joint, 0x56) - 0.5;

        let mut translation = Vec::with_capacity(frames as usize + 1);
        let mut rotation = Vec::with_capacity(frames as usize + 1);
        let mut scale = Vec::with_capacity(frames as usize + 1);
        for index in 0..=frames {
            let tick = spec.tick(index);
            let t = index as f32 / frames as f32;
            let wave = ops::sin(phase + t * TAU * speed);
            let accent = ops::sin(accent_phase + t * TAU * accent_speed);
            let fast = ops::cos(phase * 1.7 + t * TAU * speed);
            translation.push(Vec3Key::new(
                tick,
                Vec3::new(
                    0.35 * wave + 0.02 * accent + 0.05 * lean,
                    0.12 * fast + 0.015 * accent,
                    0.02 * t,
                ),
            ));
            let angle = 1.1 * wave + 0.12 * accent + 0.25 * fast;
            rotation.push(QuatKey::new(tick, Quat::from_axis_angle(axis, angle)));
            // Every fifth joint keeps a rigid scale so constant folding and
            // its diagnostics are exercised by the default clip.
            let scale_value = if joint % 5 == 0 {
                Vec3::ONE
            } else {
                Vec3::new(1.0 + 0.08 * wave, 1.0 + 0.05 * fast, 1.0 + 0.03 * wave)
            };
            scale.push(Vec3Key::new(tick, scale_value));
        }
        tracks.push(SourceTrack::Translation {
            joint,
            keys: translation,
        });
        tracks.push(SourceTrack::Rotation {
            joint,
            keys: rotation,
        });
        tracks.push(SourceTrack::Scale { joint, keys: scale });
    }
    SourceClip {
        duration: spec.duration,
        joint_count: spec.joints.max(1),
        looped: false,
        additive: prism_anim_core::AdditiveMode::Absolute,
        root_motion: prism_anim_core::RootMotionMode::None,
        tracks,
    }
}

/// Builds the standard clip and validates it, panicking only in tests.
pub fn checked_synthetic_clip(spec: &SynthSpec) -> SourceClip {
    let clip = synthetic_clip(spec);
    assert!(clip.validate().is_ok(), "synthetic clip must validate");
    clip
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_spec_is_sixty_joints_two_seconds() {
        let spec = SynthSpec::standard();
        assert_eq!(spec.joints, 60);
        assert_eq!(spec.duration.to_seconds(), 2.0);
        assert_eq!(spec.tick(30), Tick::new(1_000_000));
        assert_eq!(spec.tick(60), spec.duration);
    }

    #[test]
    fn clips_are_deterministic_and_valid() {
        let spec = SynthSpec::default();
        let a = checked_synthetic_clip(&spec);
        let b = checked_synthetic_clip(&spec);
        assert_eq!(a, b);
        assert_eq!(a.tracks.len(), usize::from(spec.joints) * 3);
        assert_eq!(a.key_count(), 61 * 3 * usize::from(spec.joints));
    }

    #[test]
    fn constant_channels_are_present() {
        let clip = checked_synthetic_clip(&SynthSpec::standard());
        let constant = clip
            .tracks
            .iter()
            .filter(|track| match track {
                SourceTrack::Scale { keys, .. } => keys
                    .iter()
                    .all(|key| key.value.x == keys[0].value.x && key.value.y == keys[0].value.y),
                _ => false,
            })
            .count();
        assert_eq!(constant, 12);
    }

    #[test]
    fn ticks_are_strictly_increasing() {
        let spec = SynthSpec::standard();
        for index in 0..spec.frames {
            assert!(spec.tick(index) < spec.tick(index + 1));
        }
    }
}
