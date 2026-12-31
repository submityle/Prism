//! The jaw channel: open/close rotation plus an audio-amplitude helper.
//!
//! Lip-sync drives the jaw through [`JawSolver`]: a viseme weight (already
//! smoothed by [`crate::viseme::VisemeTrack`]) opens the jaw, an optional
//! authored [`FloatCurve`] shapes that opening, and the result becomes a
//! rotation about the rig's [`JawBone`] axis.
//!
//! [`AmplitudeJaw`] is the fallback path for sources that only have audio: it
//! maps RMS level to an opening with a noise gate and an asymmetric one-pole
//! smoother (fast attack, slower release) so the jaw does not chatter on
//! consonants.

use prism_anim_core::{FloatCurve, Tick};
use prism_math::{ops, Quat};

use crate::error::FaceError;
use crate::rig::JawBone;
use crate::util::clamp_unit;

const DEG_TO_RAD: f32 = core::f32::consts::PI / 180.0;

/// The jaw state produced by a solve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JawPose {
    /// Opening in `[0, 1]` (`0` closed, `1` fully open).
    pub open: f32,
    /// Rotation to apply to the jaw joint.
    pub rotation: Quat,
}

impl JawPose {
    /// The closed pose.
    pub const CLOSED: Self = Self {
        open: 0.0,
        rotation: Quat::IDENTITY,
    };
}

/// Stateless jaw evaluator.
#[derive(Clone, Copy, Debug, Default)]
pub struct JawSolver;

impl JawSolver {
    /// Evaluates the jaw opening for one frame.
    ///
    /// `viseme_open` is clipped into `[0, 1]`. When a curve is supplied its
    /// sampled value (clipped, non-finite treated as `0`) scales the opening,
    /// which is how an authored curve can leave the mouth slightly ajar during
    /// silence. The rotation is `open · max_open_deg` degrees about the bone
    /// axis.
    pub fn solve(
        jaw: &JawBone,
        viseme_open: f32,
        curve: Option<&FloatCurve>,
        tick: Tick,
    ) -> JawPose {
        Self::pose(jaw, Self::open(viseme_open, curve, tick))
    }

    /// Opening in `[0, 1]` without building the rotation.
    pub fn open(viseme_open: f32, curve: Option<&FloatCurve>, tick: Tick) -> f32 {
        let base = clamp_unit(viseme_open);
        match curve {
            Some(curve) => clamp_unit(base * clamp_unit(curve.sample(tick))),
            None => base,
        }
    }

    /// Converts an opening into a [`JawPose`] for `jaw`.
    pub fn pose(jaw: &JawBone, open: f32) -> JawPose {
        let open = clamp_unit(open);
        let angle = open * jaw.max_open_deg() * DEG_TO_RAD;
        JawPose {
            open,
            rotation: Quat::from_axis_angle(jaw.axis(), angle),
        }
    }
}

/// Audio-RMS to jaw-opening mapper with a noise gate and one-pole smoothing.
///
/// `map` is the instantaneous mapping
///
/// ```text
/// level = clamp((rms − gate) / (1 − gate), 0, 1)
/// open  = clamp(level · gain, 0, 1)
/// ```
///
/// and [`AmplitudeJaw::update`] follows it with an asymmetric one-pole filter
/// (`attack` while the target rises, `release` while it falls). When the frame
/// delta is at least eight time constants the filter snaps to the target, so a
/// long frame cannot leave a stale jaw behind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmplitudeJaw {
    gain: f32,
    gate: f32,
    attack: f32,
    release: f32,
    value: f32,
}

impl AmplitudeJaw {
    /// Builds a mapper.
    ///
    /// `gate` must be in `[0, 1)`, `gain` finite and non-negative, and both
    /// time constants positive (seconds). A `gain` of `0` disables the jaw.
    pub fn new(gain: f32, gate: f32, attack: f32, release: f32) -> Result<Self, FaceError> {
        if !gain.is_finite() || gain < 0.0 {
            return Err(FaceError::InvalidTimeConstant { field: "gain" });
        }
        if !gate.is_finite() || !(0.0..1.0).contains(&gate) {
            return Err(FaceError::InvalidTimeConstant { field: "gate" });
        }
        for (field, value) in [("attack", attack), ("release", release)] {
            if !value.is_finite() || value <= 0.0 {
                return Err(FaceError::InvalidTimeConstant { field });
            }
        }
        Ok(Self {
            gain,
            gate,
            attack,
            release,
            value: 0.0,
        })
    }

    /// A speech-friendly default (`gain 6`, `gate 0.02`, `35 ms` attack,
    /// `120 ms` release).
    pub fn speech() -> Self {
        Self {
            gain: 6.0,
            gate: 0.02,
            attack: 0.035,
            release: 0.120,
            value: 0.0,
        }
    }

    /// Output gain.
    pub const fn gain(&self) -> f32 {
        self.gain
    }

    /// Noise gate threshold in RMS units.
    pub const fn gate(&self) -> f32 {
        self.gate
    }

    /// Attack time constant in seconds.
    pub const fn attack(&self) -> f32 {
        self.attack
    }

    /// Release time constant in seconds.
    pub const fn release(&self) -> f32 {
        self.release
    }

    /// Current smoothed opening.
    pub const fn value(&self) -> f32 {
        self.value
    }

    /// Forces the smoothed value (useful when seeking or when the source
    /// restarts).
    pub fn reset(&mut self, value: f32) {
        self.value = clamp_unit(value);
    }

    /// Instantaneous mapping, without smoothing.
    ///
    /// Returns `0.0` for a non-finite `rms`.
    pub fn map(&self, rms: f32) -> f32 {
        if !rms.is_finite() {
            return 0.0;
        }
        let span = 1.0 - self.gate;
        let level = clamp_unit((rms - self.gate) / span);
        clamp_unit(level * self.gain)
    }

    /// Advances the smoother by `delta_seconds` and returns the new opening.
    ///
    /// A non-finite or non-positive `delta_seconds` leaves the value
    /// unchanged; a delta of at least `8 · τ` snaps to the mapped target.
    pub fn update(&mut self, rms: f32, delta_seconds: f32) -> f32 {
        let target = self.map(rms);
        if !delta_seconds.is_finite() || delta_seconds <= 0.0 {
            return self.value;
        }
        let tau = if target > self.value {
            self.attack
        } else {
            self.release
        };
        if delta_seconds >= 8.0 * tau {
            self.value = target;
            return self.value;
        }
        let alpha = 1.0 - ops::exp(-delta_seconds / tau);
        self.value = clamp_unit(self.value + (target - self.value) * alpha);
        self.value
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_anim_core::{Key, JointIndex};
    use prism_math::Vec3;

    fn jaw() -> JawBone {
        JawBone::new(JointIndex::new(3), Vec3::X, 30.0).unwrap()
    }

    #[test]
    fn open_is_clamped_and_rotates_by_the_limit() {
        let bone = jaw();
        let pose = JawSolver::solve(&bone, 2.0, None, Tick::ZERO);
        assert_eq!(pose.open, 1.0);
        let expected = Quat::from_axis_angle(Vec3::X, 30.0 * DEG_TO_RAD);
        assert!((pose.rotation.dot(expected).abs() - 1.0).abs() < 1.0e-6);

        let negative = JawSolver::solve(&bone, -1.0, None, Tick::ZERO);
        assert_eq!(negative.open, 0.0);
        assert_eq!(negative.rotation, Quat::IDENTITY);
        let nan = JawSolver::solve(&bone, f32::NAN, None, Tick::ZERO);
        assert_eq!(nan, JawPose::CLOSED);
    }

    #[test]
    fn curve_scales_the_opening() {
        let bone = jaw();
        let curve = FloatCurve::new(vec![
            Key::new(Tick::ZERO, 0.5),
            Key::new(Tick::ONE_SECOND, 1.0),
        ])
        .unwrap();
        let open = JawSolver::open(1.0, Some(&curve), Tick::ZERO);
        assert!((open - 0.5).abs() < 1.0e-4, "open was {open}");
        let open = JawSolver::open(0.4, Some(&curve), Tick::ONE_SECOND);
        assert!((open - 0.4).abs() < 1.0e-4, "open was {open}");
        let half = JawSolver::solve(&bone, 1.0, Some(&curve), Tick::ZERO);
        assert!((half.open - 0.5).abs() < 1.0e-4);
        assert!((half.rotation.dot(
            Quat::from_axis_angle(Vec3::X, 15.0 * DEG_TO_RAD)
        )
        .abs()
            - 1.0)
            .abs()
            < 1.0e-5);
    }

    #[test]
    fn amplitude_maps_gates_and_saturates() {
        let amp = AmplitudeJaw::new(6.0, 0.02, 0.035, 0.12).unwrap();
        assert_eq!(amp.map(0.0), 0.0);
        assert_eq!(amp.map(0.02), 0.0);
        assert_eq!(amp.map(f32::NAN), 0.0);
        let quiet = amp.map(0.05);
        assert!(quiet > 0.0 && quiet < 1.0);
        assert_eq!(amp.map(0.9), 1.0);
        assert_eq!(amp.value(), 0.0);
    }

    #[test]
    fn smoothing_is_asymmetric_and_snaps_on_long_frames() {
        let mut amp = AmplitudeJaw::new(6.0, 0.0, 0.05, 0.20).unwrap();
        let first = amp.update(1.0, 0.016);
        assert!(first > 0.0 && first < 0.3, "first was {first}");
        let second = amp.update(1.0, 0.016);
        assert!(second > first);
        assert!((amp.map(1.0) - 1.0).abs() < 1.0e-6);

        // Release is slower than attack.
        let mut fast = AmplitudeJaw::new(1.0, 0.0, 0.05, 0.05).unwrap();
        fast.reset(1.0);
        let attacked = fast.update(1.0, 0.05);
        assert!((attacked - 1.0).abs() < 1.0e-6);
        fast.reset(1.0);
        let released = fast.update(0.0, 0.05);
        assert!(released < 1.0);

        // A frame longer than 8 τ snaps instead of lagging.
        let mut snapping = AmplitudeJaw::new(1.0, 0.0, 0.05, 0.05).unwrap();
        assert_eq!(snapping.update(1.0, 1.0), 1.0);
        assert_eq!(snapping.update(0.0, 1.0), 0.0);

        // Zero / invalid deltas leave the value alone.
        snapping.reset(0.5);
        assert_eq!(snapping.update(1.0, 0.0), 0.5);
        assert_eq!(snapping.update(1.0, f32::NAN), 0.5);
        assert_eq!(snapping.update(f32::NAN, 0.01), snapping.value());
    }

    #[test]
    fn amplitude_parameters_validate() {
        assert_eq!(
            AmplitudeJaw::new(-1.0, 0.0, 0.1, 0.1).unwrap_err(),
            FaceError::InvalidTimeConstant { field: "gain" }
        );
        assert_eq!(
            AmplitudeJaw::new(1.0, 1.0, 0.1, 0.1).unwrap_err(),
            FaceError::InvalidTimeConstant { field: "gate" }
        );
        assert_eq!(
            AmplitudeJaw::new(1.0, 0.0, 0.0, 0.1).unwrap_err(),
            FaceError::InvalidTimeConstant { field: "attack" }
        );
        assert_eq!(
            AmplitudeJaw::new(1.0, 0.0, 0.1, f32::INFINITY).unwrap_err(),
            FaceError::InvalidTimeConstant { field: "release" }
        );
        assert!(AmplitudeJaw::speech().gain() > 0.0);
    }
}
