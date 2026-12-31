//! Inertialization: the "no pop" transition between two poses.
//!
//! When a state machine switches animation the target pose jumps; playing a
//! cross-fade costs a second clip and hides the jump behind a fixed ramp. This
//! module instead carries the *difference* between where the character was and
//! where the new target wants it, and decays that difference to zero with a
//! curve that is smooth at both ends. The result is a transition that inherits
//! the character's velocity, so a run-to-stop keeps moving forward for a moment
//! instead of freezing.
//!
//! # The basis (design §7.2)
//!
//! The scalar basis `s(x)` is the degree-5 polynomial that satisfies
//!
//! ```text
//! s(0) = 0,  s'(0) = 0
//! s(1) = 1,  s'(1) = 0,  s''(1) = 0
//! ```
//!
//! Solving those five conditions on `a·x³ + b·x⁴ + c·x⁵` gives
//!
//! ```text
//! s(x) = 10x³ − 15x⁴ + 6x⁵        s'(x) = 30x²(1 − x)²
//! ```
//!
//! which is the quintic "smootherstep". Because `s''(1) = 0`, the transition
//! ends with zero *acceleration* and not merely zero velocity, so inertializing
//! into a clip that is itself accelerating does not produce a visible kink at
//! the hand-off.
//!
//! The velocity term uses a separate basis
//!
//! ```text
//! b(x) = x(1 − x)²                b(0) = 0, b'(0) = 1, b(1) = 0, b'(1) = 0
//! ```
//!
//! whose unit slope at zero is what makes the generated pose start with exactly
//! the source velocity, while `b(1) = b'(1) = 0` guarantees the term is gone by
//! the end and can never overshoot the target.
//!
//! # The pose
//!
//! ```text
//! p(x) = target + (source − target)·d(x) + v_source·(T·b(x))
//! d(x) = 1 − s(x)
//! ```
//!
//! `d(0) = 1` reproduces the source, `d(1) = 0` reproduces the target, and
//! `d'(0) = 0` means the only velocity at the start is the inherited one — so
//! the first frame is value- and first-derivative-continuous with the previous
//! output. Rotations compose as `q = ω(T·b)·(q_target · slerp(1, q_target⁻¹q_source, d))`;
//! slerping from identity is exact for a single-axis offset and an
//! `O(θ³)` approximation of the matrix exponential for a general one, which is
//! documented here rather than hidden because it is the only approximation in
//! the kernel.
//!
//! # Interruptions
//!
//! Calling [`Inertializer::begin`] while a transition is running is legal and is
//! what makes the system feel continuous: the new source pose is the *current
//! output* (taken from the pose history), so the new transition starts where the
//! old one had got to, and the inherited velocity comes from the last two output
//! frames — which already include the previous transition's velocity. Stacking
//! therefore never restarts from a stale pose and never spikes the velocity
//! (`TEST-04`).

use prism_anim_core::{JointIndex, Pose, PoseHistory, Tick};
use prism_math::{Quat, Vec3};

/// Default inertialization duration: 0.18 s.
///
/// Long enough to hide a pose change, short enough that a responsive game does
/// not feel like it is skating. Design §7.2 pins this value.
pub const DEFAULT_DURATION: Tick = Tick::new(180_000);

/// Longest duration the adaptive rule may stretch to: 0.6 s.
pub const MAX_DURATION: Tick = Tick::new(600_000);

/// Shortest duration that still reads as a transition: 32 ms.
pub const MIN_DURATION: Tick = Tick::new(32_000);

/// Clamp applied to inherited linear velocity (metres per second).
pub const MAX_LINEAR_SPEED: f32 = 20.0;

/// Clamp applied to inherited angular velocity (radians per second).
pub const MAX_ANGULAR_SPEED: f32 = 40.0;

/// Tuning for one inertialization transition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InertializeSettings {
    /// Nominal duration of a transition.
    pub duration: Tick,
    /// Upper bound the adaptive rule may stretch to.
    pub max_duration: Tick,
    /// Lower bound the remaining clip time may not squeeze below.
    pub min_duration: Tick,
    /// Linear speed (m/s) above which the duration is allowed to stretch.
    pub velocity_threshold: f32,
}

impl Default for InertializeSettings {
    fn default() -> Self {
        Self {
            duration: DEFAULT_DURATION,
            max_duration: MAX_DURATION,
            min_duration: MIN_DURATION,
            velocity_threshold: 0.05,
        }
    }
}

impl InertializeSettings {
    /// Settings with a specific nominal duration.
    #[must_use]
    pub fn with_duration(duration: Tick) -> Self {
        Self {
            duration,
            ..Self::default()
        }
    }
}

/// The quintic decay basis `s(x)`: 0 at `x = 0`, 1 at `x = 1`.
///
/// The argument is clamped to `[0, 1]`; outside that range the basis holds at
/// its endpoint, so a caller that overshoots the duration cannot produce a pose
/// beyond the target.
#[must_use]
pub fn basis(x: f32) -> f32 {
    let x = clamp_unit(x);
    x * x * x * (10.0 + x * (-15.0 + 6.0 * x))
}

/// `s'(x) = 30x²(1 − x)²`, the derivative of [`basis`].
#[must_use]
pub fn basis_derivative(x: f32) -> f32 {
    let x = clamp_unit(x);
    let one_minus = 1.0 - x;
    30.0 * x * x * one_minus * one_minus
}

/// The second derivative `s''(x) = 60x(1 − 3x + 2x²)`.
///
/// Written in this factored form on purpose: `s''(1)` evaluates to exactly zero
/// in floating point, which is the endpoint condition a decay basis has to
/// satisfy if it is to land on the target with no acceleration.
#[must_use]
pub fn basis_second_derivative(x: f32) -> f32 {
    let x = clamp_unit(x);
    60.0 * x * (1.0 - 3.0 * x + 2.0 * x * x)
}

/// The residual weight `d(x) = 1 − s(x)`: 1 at the source, 0 at the target.
///
/// This is the coefficient on `(source − target)` in the pose formula, which is
/// why it "decays": the initial offset is full at the start and gone at the end.
#[must_use]
pub fn decay(x: f32) -> f32 {
    1.0 - basis(x)
}

/// `d'(x) = −s'(x)`, zero at both endpoints.
#[must_use]
pub fn decay_derivative(x: f32) -> f32 {
    -basis_derivative(x)
}

/// The velocity basis `b(x) = x(1 − x)²`.
///
/// `b'(0) = 1` is what makes the inherited velocity appear exactly once at the
/// start; `b(1) = b'(1) = 0` is what makes it disappear without an overshoot.
#[must_use]
pub fn velocity_basis(x: f32) -> f32 {
    let x = clamp_unit(x);
    let one_minus = 1.0 - x;
    x * one_minus * one_minus
}

/// `b'(x) = 1 − 4x + 3x²`, the derivative of [`velocity_basis`].
#[must_use]
pub fn velocity_basis_derivative(x: f32) -> f32 {
    let x = clamp_unit(x);
    1.0 - 4.0 * x + 3.0 * x * x
}

fn clamp_unit(x: f32) -> f32 {
    if x.is_finite() { x.clamp(0.0, 1.0) } else { 0.0 }
}

/// One inertialization state, owned by the evaluator and preallocated at plan
/// build.
///
/// The buffers are sized once in [`Inertializer::new`]; [`Inertializer::begin`]
/// and [`Inertializer::evaluate`] only write into them, so a running transition
/// never allocates (`PERF-01`).
#[derive(Clone, Debug)]
pub struct Inertializer {
    source: Pose,
    linear_velocity: Vec<Vec3>,
    angular_velocity: Vec<Vec3>,
    scale_velocity: Vec<Vec3>,
    elapsed_seconds: f32,
    duration_seconds: f32,
    active: bool,
}

impl Inertializer {
    /// Builds an inactive state for a pose with `joint_count` joints.
    #[must_use]
    pub fn new(joint_count: usize) -> Self {
        Self {
            source: Pose::new(joint_count),
            linear_velocity: vec![Vec3::ZERO; joint_count],
            angular_velocity: vec![Vec3::ZERO; joint_count],
            scale_velocity: vec![Vec3::ZERO; joint_count],
            elapsed_seconds: 0.0,
            duration_seconds: 0.0,
            active: false,
        }
    }

    /// Number of joints this state covers.
    #[must_use]
    pub fn joint_count(&self) -> usize {
        self.source.len()
    }

    /// Whether a transition is currently running.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Time elapsed inside the current transition, in seconds.
    #[must_use]
    pub fn elapsed_seconds(&self) -> f32 {
        self.elapsed_seconds
    }

    /// Duration of the current transition, in seconds.
    #[must_use]
    pub fn duration_seconds(&self) -> f32 {
        self.duration_seconds
    }

    /// Normalised progress in `[0, 1]`.
    #[must_use]
    pub fn progress(&self) -> f32 {
        if self.duration_seconds <= 0.0 {
            1.0
        } else {
            clamp_unit(self.elapsed_seconds / self.duration_seconds)
        }
    }

    /// Cancels any running transition and forgets the captured velocities.
    pub fn reset(&mut self) {
        self.active = false;
        self.elapsed_seconds = 0.0;
        self.duration_seconds = 0.0;
        for velocity in &mut self.linear_velocity {
            *velocity = Vec3::ZERO;
        }
        for velocity in &mut self.angular_velocity {
            *velocity = Vec3::ZERO;
        }
        for velocity in &mut self.scale_velocity {
            *velocity = Vec3::ZERO;
        }
    }

    /// Starts (or restarts) a transition toward `target`.
    ///
    /// `history` supplies the pose to start from (its newest entry is the last
    /// evaluated output, so an interruption starts from the blended pose rather
    /// than from the stale pre-transition one) and the velocity to inherit
    /// (finite difference of its two newest entries). `remaining` is the clip
    /// time left for the target; when it is shorter than the nominal duration
    /// the transition is shortened so it finishes before the clip loops.
    ///
    /// Returns the duration that was chosen.
    pub fn begin(
        &mut self,
        history: &PoseHistory,
        target: &Pose,
        settings: &InertializeSettings,
        remaining: Option<Tick>,
    ) -> Tick {
        self.reset();
        let Some((source, _)) = history.latest() else {
            // Nothing has been evaluated yet: there is no offset to decay, so
            // the caller's target is already correct.
            return Tick::ZERO;
        };
        if source.len() != self.source.len() {
            // A pose of the wrong width cannot be inertialized into this state;
            // refusing to start keeps the state consistent instead of writing a
            // prefix of the wrong pose.
            return Tick::ZERO;
        }
        self.source.copy_from(source);

        let span = history.tick_span(0, 1);
        let mut max_linear = 0.0_f32;
        if let Some(span) = span {
            let seconds = span.to_seconds() as f32;
            if seconds > 0.0 {
                let joint_count = self.linear_velocity.len();
                for index in 0..joint_count {
                    let joint = JointIndex::new(u16::try_from(index).unwrap_or(u16::MAX));
                    let linear = history
                        .translation_velocity(joint, 0, 1)
                        .map_or(Vec3::ZERO, clamp_linear);
                    if let Some(slot) = self.linear_velocity.get_mut(index) {
                        *slot = linear;
                    }
                    max_linear = max_linear.max(linear.length());
                    if let (Some(newer), Some(older)) = (history.get(0), history.get(1))
                        && let (Some(newer), Some(older)) = (
                            newer.0.get(joint),
                            older.0.get(joint),
                        ) {
                            let angular = angular_velocity_between(older.rotation, newer.rotation, seconds);
                            if let Some(slot) = self.angular_velocity.get_mut(index) {
                                *slot = angular;
                            }
                            let scale = (newer.scale - older.scale) * (1.0 / seconds);
                            if let Some(slot) = self.scale_velocity.get_mut(index) {
                                *slot = finite_or_zero(scale);
                            }
                        }
                }
            }
        }

        let duration = choose_duration(
            settings,
            remaining,
            max_linear,
            self.source.max_translation_delta(target),
        );
        let duration_seconds = duration.to_seconds() as f32;
        if duration_seconds.is_nan() || duration_seconds <= 0.0 || !duration_seconds.is_finite()
        {
            return Tick::ZERO;
        }
        // Pre-scale the velocity so `evaluate` multiplies by the basis only.
        self.elapsed_seconds = 0.0;
        self.duration_seconds = duration_seconds;
        self.active = true;
        duration
    }

    /// Advances the transition clock by `delta`.
    pub fn advance(&mut self, delta: Tick) {
        if !self.active {
            return;
        }
        let seconds = delta.to_seconds() as f32;
        if seconds.is_nan() || seconds <= 0.0 {
            return;
        }
        self.elapsed_seconds += seconds;
        if self.elapsed_seconds >= self.duration_seconds {
            self.elapsed_seconds = self.duration_seconds;
            self.active = false;
        }
    }

    /// Writes the inertialized pose for `target` into `out`.
    ///
    /// At `progress() == 0` the output equals the captured source pose; once the
    /// transition has finished the output is a bit-exact copy of `target`.
    /// Joints beyond the shortest of the three poses are left untouched.
    pub fn evaluate(&self, target: &Pose, out: &mut Pose) {
        if !self.active || self.duration_seconds.is_nan() || self.duration_seconds <= 0.0 {
            out.copy_from(target);
            return;
        }
        let progress = self.progress();
        if progress >= 1.0 {
            out.copy_from(target);
            return;
        }
        let residual = decay(progress);
        let span = self.duration_seconds * velocity_basis(progress);
        let count = target.len().min(out.len()).min(self.source.len());
        let (source_t, source_r, source_s) = self.source.as_soa();
        let (target_t, target_r, target_s) = target.as_soa();
        let (out_t, out_r, out_s) = out.as_soa_mut();
        for index in 0..count {
            if let (Some(dst), Some(source), Some(target)) =
                (out_t.get_mut(index), source_t.get(index), target_t.get(index))
            {
                let linear = self.linear_velocity.get(index).copied().unwrap_or(Vec3::ZERO);
                *dst = *target + (*source - *target) * residual + linear * span;
            }
            if let (Some(dst), Some(source), Some(target)) =
                (out_r.get_mut(index), source_r.get(index), target_r.get(index))
            {
                let angular = self
                    .angular_velocity
                    .get(index)
                    .copied()
                    .unwrap_or(Vec3::ZERO);
                // Source rotation expressed in the target's frame, decayed, then
                // composed back onto the target. The world-space spin is applied
                // on the left so its derivative at `span = 0` is the inherited
                // angular velocity.
                let relative = target.conjugate() * *source;
                let decayed = Quat::IDENTITY.slerp(safe_normalize(relative), residual);
                let spin = spin_rotation(angular, span);
                *dst = safe_normalize(spin * *target * decayed);
            }
            if let (Some(dst), Some(source), Some(target)) =
                (out_s.get_mut(index), source_s.get(index), target_s.get(index))
            {
                let scale = self.scale_velocity.get(index).copied().unwrap_or(Vec3::ZERO);
                *dst = *target + (*source - *target) * residual + scale * span;
            }
        }
    }
}

fn choose_duration(
    settings: &InertializeSettings,
    remaining: Option<Tick>,
    max_linear_speed: f32,
    offset: f32,
) -> Tick {
    let mut duration = if settings.duration.raw() > 0 {
        settings.duration
    } else {
        DEFAULT_DURATION
    };

    // A fast source would otherwise snap the residual offset to zero in a few
    // frames; stretch the transition until the offset can plausibly be covered
    // at the inherited speed. `offset / speed` is exactly the time a
    // constant-velocity continuation needs to travel the offset.
    if max_linear_speed > settings.velocity_threshold && offset.is_finite() && offset > 0.0 {
        let natural = Tick::from_seconds(f64::from(offset) / f64::from(max_linear_speed));
        if natural > duration {
            duration = natural;
        }
    }

    let max_duration = if settings.max_duration.raw() > 0 {
        settings.max_duration
    } else {
        MAX_DURATION
    };
    duration = duration.min(max_duration);

    // Never outlive the clip: the target loops or ends, and a transition that
    // outlives it would keep blending toward a pose that no longer exists.
    if let Some(remaining) = remaining
        && remaining.raw() > 0 {
            duration = duration.min(remaining);
        }

    let min_duration = settings.min_duration.max(Tick::ZERO);
    if duration < min_duration {
        // Honour the floor, but never extend past the clip either.
        duration = match remaining {
            Some(remaining) if remaining.raw() > 0 => min_duration.min(remaining),
            _ => min_duration,
        };
    }
    duration.max(Tick::ZERO)
}

fn clamp_linear(velocity: Vec3) -> Vec3 {
    let velocity = finite_or_zero(velocity);
    let speed = velocity.length();
    if speed > MAX_LINEAR_SPEED {
        velocity * (MAX_LINEAR_SPEED / speed)
    } else {
        velocity
    }
}

fn finite_or_zero(value: Vec3) -> Vec3 {
    if value.is_finite() { value } else { Vec3::ZERO }
}

fn safe_normalize(rotation: Quat) -> Quat {
    let rotation = if rotation.is_finite() {
        rotation
    } else {
        Quat::IDENTITY
    };
    let length = rotation.length();
    if length > 0.0 && length.is_finite() {
        rotation.normalize()
    } else {
        Quat::IDENTITY
    }
}

/// Rotation vector (`axis · angle`, radians) that takes `from` to `to` in `seconds`.
fn angular_velocity_between(from: Quat, to: Quat, seconds: f32) -> Vec3 {
    if seconds.is_nan() || seconds <= 0.0 {
        return Vec3::ZERO;
    }
    let delta = safe_normalize(to) * safe_normalize(from).conjugate();
    // Pick the shorter of the two double-cover representatives.
    let delta = if delta.w < 0.0 { -delta } else { delta };
    let sin_half = Vec3::new(delta.x, delta.y, delta.z).length();
    let angle = 2.0 * f64::from(delta.w).clamp(-1.0, 1.0).acos() as f32;
    if sin_half <= 1.0e-6 || angle <= 0.0 {
        return Vec3::ZERO;
    }
    let axis = Vec3::new(delta.x, delta.y, delta.z) * (1.0 / sin_half);
    let angular = axis * (angle / seconds);
    let speed = angular.length();
    if speed > MAX_ANGULAR_SPEED {
        angular * (MAX_ANGULAR_SPEED / speed)
    } else {
        finite_or_zero(angular)
    }
}

fn spin_rotation(angular: Vec3, span: f32) -> Quat {
    if span.is_nan() || span <= 0.0 {
        return Quat::IDENTITY;
    }
    let angular = finite_or_zero(angular);
    let speed = angular.length();
    if speed.is_nan() || speed <= 0.0 {
        return Quat::IDENTITY;
    }
    let axis = angular * (1.0 / speed);
    Quat::from_axis_angle(axis, speed * span)
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_anim_core::JointTransform;

    fn pose_at(x: f32, joints: usize) -> Pose {
        let mut pose = Pose::new(joints);
        for index in 0..joints {
            pose.set(
                JointIndex::new(u16::try_from(index).unwrap_or(0)),
                JointTransform::from_parts(Vec3::new(x, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE),
            );
        }
        pose
    }

    fn translation(pose: &Pose, joint: u16) -> Vec3 {
        pose.get(JointIndex::new(joint)).expect("joint").translation
    }

    #[test]
    fn basis_satisfies_all_five_endpoint_conditions() {
        assert!((basis(0.0)).abs() < 1.0e-7);
        assert!((basis(1.0) - 1.0).abs() < 1.0e-7);
        assert!((basis_derivative(0.0)).abs() < 1.0e-6);
        assert!((basis_derivative(1.0)).abs() < 1.0e-6);
        // s''(0) = s''(1) = 0, exactly.
        assert!(basis_second_derivative(0.0).abs() < 1.0e-7);
        assert!(basis_second_derivative(1.0).abs() < 1.0e-7);
        // The finite difference agrees, up to truncation error.
        let h = 1.0e-3;
        let second = (basis_derivative(1.0) - basis_derivative(1.0 - h)) / h;
        assert!(second.abs() < 0.05, "s''(1) = {second}");
        // s is monotone: no overshoot past the target.
        let mut previous = 0.0;
        for step in 0..=100 {
            let x = step as f32 / 100.0;
            let value = basis(x);
            assert!(value >= previous - 1.0e-7, "not monotone at {x}");
            assert!((0.0..=1.0).contains(&value));
            previous = value;
        }
    }

    #[test]
    fn decay_is_the_complement_of_basis() {
        for step in 0..=10 {
            let x = step as f32 / 10.0;
            assert!((decay(x) + basis(x) - 1.0).abs() < 1.0e-6);
            assert!((decay_derivative(x) + basis_derivative(x)).abs() < 1.0e-6);
        }
        assert!((decay(0.0) - 1.0).abs() < 1.0e-6);
        assert!(decay(1.0).abs() < 1.0e-6);
    }

    #[test]
    fn velocity_basis_starts_with_unit_slope_and_ends_flat() {
        assert!(velocity_basis(0.0).abs() < 1.0e-7);
        assert!((velocity_basis_derivative(0.0) - 1.0).abs() < 1.0e-6);
        assert!(velocity_basis(1.0).abs() < 1.0e-7);
        assert!(velocity_basis_derivative(1.0).abs() < 1.0e-6);
        // Finite-difference check of the analytic derivative.
        let h = 1.0e-4;
        for step in 1..10 {
            let x = step as f32 / 10.0;
            let numeric = (velocity_basis(x + h) - velocity_basis(x - h)) / (2.0 * h);
            assert!(
                (numeric - velocity_basis_derivative(x)).abs() < 1.0e-3,
                "x = {x}, numeric = {numeric}"
            );
        }
    }

    #[test]
    fn basis_is_clamped_outside_the_unit_interval() {
        assert_eq!(basis(-3.0), basis(0.0));
        assert_eq!(basis(7.0), basis(1.0));
        assert_eq!(decay(f32::NAN), 1.0);
    }

    fn history_with(poses: &[(Tick, Pose)]) -> PoseHistory {
        let joints = poses.first().map_or(1, |(_, pose)| pose.len());
        let mut history = PoseHistory::with_depth(joints, 4);
        for (tick, pose) in poses {
            history.push(*tick, pose);
        }
        history
    }

    #[test]
    fn transition_starts_at_source_and_ends_at_target() {
        let source = pose_at(0.0, 2);
        let target = pose_at(10.0, 2);
        let history = history_with(&[(Tick::ZERO, source.clone())]);
        let mut state = Inertializer::new(2);
        let settings = InertializeSettings::default();
        state.begin(&history, &target, &settings, None);

        let mut out = Pose::new(2);
        state.evaluate(&target, &mut out);
        assert!(
            (translation(&out, 0).x - 0.0).abs() < 1.0e-6,
            "start = {:?}",
            translation(&out, 0)
        );

        state.advance(DEFAULT_DURATION);
        assert!(!state.is_active());
        state.evaluate(&target, &mut out);
        assert_eq!(translation(&out, 0).x, 10.0);
    }

    #[test]
    fn transition_with_no_history_is_a_no_op() {
        let history = PoseHistory::new(2);
        let target = pose_at(3.0, 2);
        let mut state = Inertializer::new(2);
        let duration = state.begin(&history, &target, &InertializeSettings::default(), None);
        assert_eq!(duration, Tick::ZERO);
        assert!(!state.is_active());
        let mut out = Pose::new(2);
        state.evaluate(&target, &mut out);
        assert_eq!(translation(&out, 0).x, 3.0);
    }

    #[test]
    fn transition_is_monotone_toward_the_target() {
        let source = pose_at(0.0, 1);
        let target = pose_at(4.0, 1);
        let history = history_with(&[(Tick::ZERO, source)]);
        let mut state = Inertializer::new(1);
        let settings = InertializeSettings::default();
        state.begin(&history, &target, &settings, None);
        let mut out = Pose::new(1);
        let mut previous = -1.0;
        for _ in 0..20 {
            state.evaluate(&target, &mut out);
            let x = translation(&out, 0).x;
            assert!(x >= previous - 1.0e-6, "{x} after {previous}");
            assert!(x <= 4.0 + 1.0e-5, "overshoot {x}");
            previous = x;
            state.advance(Tick::from_seconds(0.01));
        }
        state.evaluate(&target, &mut out);
        assert!((translation(&out, 0).x - 4.0).abs() < 1.0e-5);
    }

    #[test]
    fn inherited_velocity_sets_the_initial_slope() {
        // Two history frames 10 ms apart, 0.02 m further each: 2 m/s.
        let first = pose_at(0.0, 1);
        let second = pose_at(0.02, 1);
        let history = history_with(&[
            (Tick::ZERO, first),
            (Tick::from_seconds(0.01), second),
        ]);
        let target = pose_at(1.0, 1);
        let mut state = Inertializer::new(1);
        let settings = InertializeSettings::default();
        state.begin(&history, &target, &settings, None);
        let mut out = Pose::new(1);
        let mut later = Pose::new(1);
        state.evaluate(&target, &mut out);
        state.advance(Tick::from_seconds(1.0e-3));
        state.evaluate(&target, &mut later);
        let measured = (translation(&later, 0).x - translation(&out, 0).x) / 1.0e-3;
        assert!((measured - 2.0).abs() < 0.05, "measured {measured}");
    }

    #[test]
    fn duration_is_clamped_to_the_remaining_clip_time() {
        let history = history_with(&[(Tick::ZERO, pose_at(0.0, 1))]);
        let target = pose_at(1.0, 1);
        let mut state = Inertializer::new(1);
        let remaining = Tick::from_seconds(0.05);
        let duration = state.begin(
            &history,
            &target,
            &InertializeSettings::default(),
            Some(remaining),
        );
        assert!(duration <= remaining, "{duration:?}");
        assert!(duration > Tick::ZERO);
    }

    #[test]
    fn duration_stretches_for_a_fast_source() {
        let slow = Inertializer::new(1);
        assert_eq!(slow.duration_seconds(), 0.0);

        // 4 m/s across a 10 m offset needs 2.5 s, so the cap must kick in.
        let history = history_with(&[
            (Tick::ZERO, pose_at(0.0, 1)),
            (Tick::from_seconds(0.01), pose_at(0.04, 1)),
        ]);
        let target = pose_at(10.0, 1);
        let mut state = Inertializer::new(1);
        let duration = state.begin(&history, &target, &InertializeSettings::default(), None);
        assert!(duration > DEFAULT_DURATION, "{duration:?}");
        assert!(duration <= MAX_DURATION, "{duration:?}");
    }

    #[test]
    fn interrupting_preserves_position_and_velocity() {
        let history = history_with(&[(Tick::ZERO, pose_at(0.0, 1))]);
        let mut state = Inertializer::new(1);
        let settings = InertializeSettings::default();
        let mut out = Pose::new(1);
        let mut next = Pose::new(1);

        // Walk a transition part-way, feeding the output back as the history
        // the way the evaluator does.
        let target_a = pose_at(8.0, 1);
        state.begin(&history, &target_a, &settings, None);
        let mut clock = Tick::ZERO;
        let mut history = PoseHistory::with_depth(1, 4);
        history.push(clock, &pose_at(0.0, 1));
        for step in 0..6 {
            state.advance(Tick::from_seconds(0.01));
            clock = clock.saturating_add(Tick::from_seconds(0.01));
            state.evaluate(&target_a, &mut out);
            history.push(clock, &out);
            if step == 3 {
                break;
            }
        }

        let before = out.clone();
        state.advance(Tick::from_seconds(0.001));
        clock = clock.saturating_add(Tick::from_seconds(0.001));
        state.evaluate(&target_a, &mut next);
        history.push(clock, &next);
        let speed_before = {
            let (newer, older) = (next.get(JointIndex::new(0)).expect("joint"), before.get(JointIndex::new(0)).expect("joint"));
            (newer.translation.x - older.translation.x).abs() / 0.001
        };

        // Interrupt with a different target mid-flight.
        let target_b = pose_at(-6.0, 1);
        state.begin(&history, &target_b, &settings, None);
        state.evaluate(&target_b, &mut out);
        let gap = (translation(&out, 0).x - translation(&next, 0).x).abs();
        assert!(gap < 1.0e-4, "interrupt jumped {gap}");

        // And once more: the second interruption must also be continuous.
        let target_c = pose_at(2.0, 1);
        state.advance(Tick::from_seconds(0.002));
        clock = clock.saturating_add(Tick::from_seconds(0.002));
        state.evaluate(&target_b, &mut next);
        history.push(clock, &next);
        state.begin(&history, &target_c, &settings, None);
        state.evaluate(&target_c, &mut out);
        let gap = (translation(&out, 0).x - translation(&next, 0).x).abs();
        assert!(gap < 1.0e-4, "second interrupt jumped {gap}");

        // The velocity after the interruption is the measured one, not a spike.
        let mut later = Pose::new(1);
        state.advance(Tick::from_seconds(0.001));
        state.evaluate(&target_c, &mut later);
        let speed_after = (translation(&later, 0).x - translation(&out, 0).x).abs() / 0.001;
        assert!(
            speed_after <= speed_before * 1.5 + 0.05,
            "speed spiked: before {speed_before}, after {speed_after}"
        );
    }

    #[test]
    fn rotation_is_inertialized_toward_the_target() {
        let mut source = Pose::new(1);
        source.set(
            JointIndex::new(0),
            JointTransform::from_parts(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE),
        );
        let mut target = Pose::new(1);
        target.set(
            JointIndex::new(0),
            JointTransform::from_parts(
                Vec3::ZERO,
                Quat::from_axis_angle(Vec3::Z, core::f32::consts::FRAC_PI_2),
                Vec3::ONE,
            ),
        );
        let history = history_with(&[(Tick::ZERO, source)]);
        let mut state = Inertializer::new(1);
        state.begin(&history, &target, &InertializeSettings::default(), None);
        let mut out = Pose::new(1);
        state.evaluate(&target, &mut out);
        let start = out.get(JointIndex::new(0)).expect("joint").rotation;
        assert!(start.abs_diff_eq(Quat::IDENTITY, 1.0e-3), "{start:?}");
        state.advance(DEFAULT_DURATION);
        state.evaluate(&target, &mut out);
        let end = out.get(JointIndex::new(0)).expect("joint").rotation;
        assert!(end.abs_diff_eq(target.get(JointIndex::new(0)).expect("joint").rotation, 1.0e-5));
    }

    #[test]
    fn wrong_width_source_is_rejected() {
        let history = history_with(&[(Tick::ZERO, pose_at(0.0, 3))]);
        let target = pose_at(1.0, 2);
        let mut state = Inertializer::new(2);
        let duration = state.begin(&history, &target, &InertializeSettings::default(), None);
        assert_eq!(duration, Tick::ZERO);
        assert!(!state.is_active());
    }

    #[test]
    fn reset_clears_the_state() {
        let history = history_with(&[(Tick::ZERO, pose_at(0.0, 1))]);
        let target = pose_at(5.0, 1);
        let mut state = Inertializer::new(1);
        state.begin(&history, &target, &InertializeSettings::default(), None);
        assert!(state.is_active());
        state.reset();
        assert!(!state.is_active());
        assert_eq!(state.progress(), 1.0);
    }

    #[test]
    fn angular_velocity_matches_a_quarter_turn() {
        let from = Quat::IDENTITY;
        let to = Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_2);
        let angular = angular_velocity_between(from, to, 0.5);
        assert!((angular.y - core::f32::consts::FRAC_PI_2 / 0.5).abs() < 1.0e-3, "{angular:?}");
        assert!(angular.x.abs() < 1.0e-5);
    }
}
