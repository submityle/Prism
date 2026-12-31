//! Sorted keyframe curves.
//!
//! Curves are the authoring and decompression target for every animated
//! channel that is not bones: scalar weights, translation/scale vectors and
//! quaternion rotations.
//!
//! - [`HermiteCurve`] is a cubic Hermite spline over `f32` or `Vec3` with
//!   explicit in/out tangents. Tangents are expressed in **value units per
//!   tick**, so retiming a clip (scaling every tick) keeps the same shape.
//! - [`QuatCurve`] stores unit quaternions on a timeline and samples them with
//!   shortest-arc slerp, optionally eased with a cubic smoothstep so a
//!   key-to-key walk has zero velocity at the keys. Production compressed
//!   rotations use log-quaternion deltas instead; this is the reference path
//!   the decompressor is verified against.
//!
//! # Contract
//!
//! - Keys are strictly increasing in tick; [`HermiteCurve::new`] rejects
//!   duplicates and out-of-order keys.
//! - Sampling is total: ticks before the first key return the first value,
//!   ticks after the last return the last value, and cyclic curves wrap
//!   modulo their duration.
//! - Values are always finite: a curve containing a NaN is rejected at
//!   construction rather than contaminating a pose at runtime.

use crate::error::{AnimError, AnimResult};
use crate::time::Tick;
use prism_math::{Quat, Vec3};
use std::ops::{Mul, Sub};

/// A value type that can be interpolated by [`HermiteCurve`].
///
/// Implemented for `f32` and [`Vec3`]; the trait is intentionally closed by
/// the private-module pattern in the engine's next revision, but stays public
/// here so future channels (colour, dual quaternions) can opt in.
pub trait SampleValue:
    Copy + core::fmt::Debug + Default + Sub<Output = Self> + Mul<f32, Output = Self> + std::ops::Add<Output = Self>
{
    /// Returns `true` when every component is finite.
    fn is_finite(self) -> bool;

    /// Linear interpolation, used by the near-equal branch of Hermite.
    fn lerp(self, other: Self, t: f32) -> Self;
}

impl SampleValue for f32 {
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }

    fn lerp(self, other: Self, t: f32) -> Self {
        self + (other - self) * t
    }
}

impl SampleValue for Vec3 {
    fn is_finite(self) -> bool {
        Vec3::is_finite(self)
    }

    fn lerp(self, other: Self, t: f32) -> Self {
        self.lerp(other, t)
    }
}

/// One keyframe of a [`HermiteCurve`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Key<T> {
    /// Position on the timeline.
    pub tick: Tick,
    /// Value at `tick`.
    pub value: T,
    /// Incoming tangent, in value units per tick.
    pub tangent_in: T,
    /// Outgoing tangent, in value units per tick.
    pub tangent_out: T,
}

impl<T: Default> Key<T> {
    /// Creates a key with zero tangents (piecewise linear with smooth easing
    /// only if tangents are filled in later).
    pub fn new(tick: Tick, value: T) -> Self {
        Self {
            tick,
            value,
            tangent_in: T::default(),
            tangent_out: T::default(),
        }
    }

    /// Creates a key with explicit tangents.
    pub fn with_tangents(tick: Tick, value: T, tangent_in: T, tangent_out: T) -> Self {
        Self {
            tick,
            value,
            tangent_in,
            tangent_out,
        }
    }
}

/// A cubic Hermite spline over sorted keys.
#[derive(Clone, Debug, PartialEq)]
pub struct HermiteCurve<T> {
    keys: Vec<Key<T>>,
    cyclic: bool,
    duration: Option<Tick>,
}

impl<T: SampleValue> HermiteCurve<T> {
    /// Validates and builds a non-cyclic curve.
    pub fn new(keys: Vec<Key<T>>) -> AnimResult<Self> {
        let curve = Self {
            keys,
            cyclic: false,
            duration: None,
        };
        curve.validate()?;
        Ok(curve)
    }

    /// Validates and builds a cyclic curve of the given duration.
    ///
    /// The first key must sit at tick zero and the duration must be longer
    /// than the last key, so the wrap segment has positive length.
    pub fn cyclic(keys: Vec<Key<T>>, duration: Tick) -> AnimResult<Self> {
        let curve = Self {
            keys,
            cyclic: true,
            duration: Some(duration),
        };
        curve.validate()?;
        Ok(curve)
    }

    /// Keys in timeline order.
    pub fn keys(&self) -> &[Key<T>] {
        &self.keys
    }

    /// Returns `true` when the curve wraps around.
    pub fn is_cyclic(&self) -> bool {
        self.cyclic
    }

    /// Curve duration: the explicit cyclic duration, else the last key tick.
    pub fn duration(&self) -> Tick {
        match self.duration {
            Some(duration) => duration,
            None => self
                .keys
                .last()
                .map(|key| key.tick)
                .unwrap_or(Tick::ZERO),
        }
    }

    /// Number of keys.
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// Returns `true` when the curve has no keys (never for a valid curve).
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Samples the curve at `tick`, clamping or wrapping as documented.
    pub fn sample(&self, tick: Tick) -> T {
        let Some(first) = self.keys.first() else {
            return T::default();
        };
        if self.keys.len() == 1 {
            return first.value;
        }
        let local = if self.cyclic {
            tick.wrap(self.duration())
        } else {
            tick.clamp(first.tick, self.keys[self.keys.len() - 1].tick)
        };
        self.sample_local(local)
    }

    /// Computes Catmull-Rom style tangents from the key values.
    ///
    /// Central differences in the interior, one-sided at the ends, with the
    /// neighbours wrapped for cyclic curves. Call once after building an
    /// authoring curve; the decompressor writes exact tangents instead.
    pub fn with_auto_tangents(mut self) -> Self {
        let len = self.keys.len();
        if len < 2 {
            return self;
        }
        let duration = self.duration();
        let mut tangents = vec![T::default(); len];
        #[expect(clippy::needless_range_loop, reason = "the index addresses keys and tangents together")]
        for i in 0..len {
            let (prev, next) = if self.cyclic {
                (
                    i.checked_sub(1).map_or(len - 1, |p| p),
                    if i + 1 == len { 0 } else { i + 1 },
                )
            } else {
                (i.saturating_sub(1), (i + 1).min(len - 1))
            };
            let prev_tick = if self.cyclic && i == 0 {
                self.keys[prev].tick - duration
            } else {
                self.keys[prev].tick
            };
            let next_tick = if self.cyclic && i + 1 == len {
                self.keys[next].tick + duration
            } else {
                self.keys[next].tick
            };
            let span = (next_tick - prev_tick).raw() as f32;
            if span > 0.0 {
                tangents[i] = (self.keys[next].value - self.keys[prev].value) * (1.0 / span);
            }
        }
        for (key, tangent) in self.keys.iter_mut().zip(tangents) {
            key.tangent_in = tangent;
            key.tangent_out = tangent;
        }
        self
    }

    fn sample_local(&self, tick: Tick) -> T {
        let len = self.keys.len();
        let duration = self.duration();
        // First key strictly after `tick`.
        let upper = self.keys.partition_point(|key| key.tick <= tick);
        let (t0, t1, p0, p1, m0, m1);
        if upper == 0 {
            let first = &self.keys[0];
            return first.value;
        }
        if upper >= len {
            if self.cyclic {
                // Wrap segment: last key -> first key (at duration).
                let last = &self.keys[len - 1];
                let first = &self.keys[0];
                t0 = last.tick;
                t1 = first.tick + duration;
                p0 = last.value;
                p1 = first.value;
                m0 = last.tangent_out;
                m1 = first.tangent_in;
            } else {
                return self.keys[len - 1].value;
            }
        } else {
            let lower = upper - 1;
            let a = &self.keys[lower];
            let b = &self.keys[upper];
            t0 = a.tick;
            t1 = b.tick;
            p0 = a.value;
            p1 = b.value;
            m0 = a.tangent_out;
            m1 = b.tangent_in;
        }
        // A duplicate-key curve is rejected at construction; guard anyway.
        let span = t1.raw() - t0.raw();
        if span <= 0 {
            return p0;
        }
        let u = ((tick.raw() - t0.raw()) as f64 / span as f64) as f32;
        self.hermite(p0, m0, p1, m1, span as f32, u)
    }

    fn hermite(&self, p0: T, m0: T, p1: T, m1: T, span: f32, u: f32) -> T {
        let u2 = u * u;
        let u3 = u2 * u;
        let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
        let h10 = u3 - 2.0 * u2 + u;
        let h01 = -2.0 * u3 + 3.0 * u2;
        let h11 = u3 - u2;
        p0 * h00 + m0 * (h10 * span) + p1 * h01 + m1 * (h11 * span)
    }

    fn validate(&self) -> AnimResult<()> {
        if self.keys.is_empty() {
            return Err(AnimError::malformed("curve has no keys"));
        }
        let mut previous: Option<Tick> = None;
        for key in &self.keys {
            if !key.value.is_finite()
                || !key.tangent_in.is_finite()
                || !key.tangent_out.is_finite()
            {
                return Err(AnimError::malformed("curve key holds a non-finite value"));
            }
            if key.tick.raw() < 0 {
                return Err(AnimError::malformed("curve key precedes tick zero"));
            }
            if let Some(prev) = previous
                && key.tick <= prev
            {
                return Err(AnimError::malformed("curve keys are not strictly increasing"));
            }
            previous = Some(key.tick);
        }
        if self.cyclic {
            let duration = self
                .duration
                .ok_or(AnimError::malformed("cyclic curve without a duration"))?;
            if self.keys[0].tick != Tick::ZERO {
                return Err(AnimError::malformed("cyclic curve must start at tick zero"));
            }
            if duration <= self.keys[self.keys.len() - 1].tick {
                return Err(AnimError::malformed(
                    "cyclic duration must exceed the last key tick",
                ));
            }
        }
        Ok(())
    }
}

/// A float-valued Hermite curve.
pub type FloatCurve = HermiteCurve<f32>;

/// A 3D-vector-valued Hermite curve.
pub type Vec3Curve = HermiteCurve<Vec3>;

/// One rotation keyframe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuatKey {
    /// Position on the timeline.
    pub tick: Tick,
    /// Unit quaternion at `tick`.
    pub value: Quat,
}

impl QuatKey {
    /// Creates a rotation key.
    pub fn new(tick: Tick, value: Quat) -> Self {
        Self { tick, value }
    }
}

/// A quaternion timeline sampled with shortest-arc slerp.
#[derive(Clone, Debug, PartialEq)]
pub struct QuatCurve {
    keys: Vec<QuatKey>,
    cyclic: bool,
    duration: Option<Tick>,
    smooth: bool,
}

impl QuatCurve {
    /// Builds a non-cyclic rotation curve.
    pub fn new(keys: Vec<QuatKey>) -> AnimResult<Self> {
        Self::build(keys, false, None, false)
    }

    /// Builds a cyclic rotation curve.
    pub fn cyclic(keys: Vec<QuatKey>, duration: Tick) -> AnimResult<Self> {
        Self::build(keys, true, Some(duration), false)
    }

    /// Enables or disables cubic smoothstep easing between keys.
    pub fn with_smooth(mut self, smooth: bool) -> Self {
        self.smooth = smooth;
        self
    }

    /// Keys in timeline order.
    pub fn keys(&self) -> &[QuatKey] {
        &self.keys
    }

    /// Curve duration.
    pub fn duration(&self) -> Tick {
        match self.duration {
            Some(duration) => duration,
            None => self.keys.last().map(|key| key.tick).unwrap_or(Tick::ZERO),
        }
    }

    /// Samples the rotation at `tick`.
    pub fn sample(&self, tick: Tick) -> Quat {
        let Some(first) = self.keys.first() else {
            return Quat::IDENTITY;
        };
        if self.keys.len() == 1 {
            return first.value;
        }
        let local = if self.cyclic {
            tick.wrap(self.duration())
        } else {
            tick.clamp(first.tick, self.keys[self.keys.len() - 1].tick)
        };
        let len = self.keys.len();
        let duration = self.duration();
        let upper = self.keys.partition_point(|key| key.tick <= local);
        let (t0, t1, q0, q1);
        if upper == 0 {
            return self.keys[0].value;
        }
        if upper >= len {
            if self.cyclic {
                let last = &self.keys[len - 1];
                let first = &self.keys[0];
                t0 = last.tick;
                t1 = first.tick + duration;
                q0 = last.value;
                q1 = first.value;
            } else {
                return self.keys[len - 1].value;
            }
        } else {
            let a = &self.keys[upper - 1];
            let b = &self.keys[upper];
            t0 = a.tick;
            t1 = b.tick;
            q0 = a.value;
            q1 = b.value;
        }
        let span = t1.raw() - t0.raw();
        if span <= 0 {
            return q0;
        }
        let mut u = ((local.raw() - t0.raw()) as f64 / span as f64) as f32;
        if self.smooth {
            u = u * u * (3.0 - 2.0 * u);
        }
        q0.slerp(q1, u).normalize()
    }

    fn build(
        keys: Vec<QuatKey>,
        cyclic: bool,
        duration: Option<Tick>,
        smooth: bool,
    ) -> AnimResult<Self> {
        let curve = Self {
            keys,
            cyclic,
            duration,
            smooth,
        };
        if curve.keys.is_empty() {
            return Err(AnimError::malformed("rotation curve has no keys"));
        }
        let mut previous: Option<Tick> = None;
        for key in &curve.keys {
            if !key.value.is_finite() {
                return Err(AnimError::malformed("rotation key is not finite"));
            }
            if key.value.length_squared() < 1e-6 {
                return Err(AnimError::malformed("rotation key is degenerate"));
            }
            if let Some(prev) = previous
                && key.tick <= prev
            {
                return Err(AnimError::malformed(
                    "rotation keys are not strictly increasing",
                ));
            }
            previous = Some(key.tick);
        }
        if cyclic {
            let duration = duration.ok_or(AnimError::malformed("cyclic curve without duration"))?;
            if curve.keys[0].tick != Tick::ZERO {
                return Err(AnimError::malformed("cyclic curve must start at tick zero"));
            }
            if duration <= curve.keys[curve.keys.len() - 1].tick {
                return Err(AnimError::malformed(
                    "cyclic duration must exceed the last key tick",
                ));
            }
        }
        Ok(curve)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seconds(value: f64) -> Tick {
        Tick::from_seconds(value)
    }

    #[test]
    fn linear_zero_tangent_curve_matches_lerp() {
        let curve = FloatCurve::new(vec![
            Key::new(seconds(0.0), 0.0),
            Key::new(seconds(1.0), 10.0),
        ])
        .unwrap();
        let mid = curve.sample(seconds(0.5));
        assert!((mid - 5.0).abs() < 1e-3, "mid={mid}");
    }

    #[test]
    fn clamps_outside_key_range() {
        let curve = FloatCurve::new(vec![
            Key::new(seconds(1.0), 1.0),
            Key::new(seconds(2.0), 2.0),
        ])
        .unwrap();
        assert_eq!(curve.sample(seconds(0.0)), 1.0);
        assert_eq!(curve.sample(seconds(5.0)), 2.0);
    }

    #[test]
    fn cyclic_curve_wraps() {
        let curve = FloatCurve::cyclic(
            vec![
                Key::new(seconds(0.0), 0.0),
                Key::new(seconds(1.0), 4.0),
            ],
            seconds(2.0),
        )
        .unwrap();
        // At 1.5s we are halfway through the wrap segment back to 0.
        let value = curve.sample(seconds(1.5));
        assert!((value - 2.0).abs() < 1e-3, "value={value}");
        // Sampling at 2.5s equals sampling at 0.5s.
        assert_eq!(curve.sample(seconds(2.5)), curve.sample(seconds(0.5)));
    }

    #[test]
    fn rejects_unsorted_and_non_finite() {
        assert!(FloatCurve::new(vec![
            Key::new(seconds(1.0), 0.0),
            Key::new(seconds(1.0), 1.0),
        ])
        .is_err());
        assert!(FloatCurve::new(vec![Key::new(seconds(0.0), f32::NAN)]).is_err());
    }

    #[test]
    fn auto_tangents_produce_smooth_curve() {
        let curve = FloatCurve::new(vec![
            Key::new(seconds(0.0), 0.0),
            Key::new(seconds(1.0), 1.0),
            Key::new(seconds(2.0), 0.0),
        ])
        .unwrap()
        .with_auto_tangents();
        let quarter = curve.sample(seconds(0.25));
        // A smoothed curve overshoots above a straight segment's 0.25.
        assert!(quarter > 0.2, "quarter={quarter}");
    }

    #[test]
    fn vec3_curve_interpolates_components() {
        let curve = Vec3Curve::new(vec![
            Key::new(seconds(0.0), Vec3::ZERO),
            Key::new(seconds(1.0), Vec3::new(2.0, 4.0, 6.0)),
        ])
        .unwrap();
        let mid = curve.sample(seconds(0.5));
        assert!((mid.x - 1.0).abs() < 1e-3);
        assert!((mid.z - 3.0).abs() < 1e-3);
    }

    #[test]
    fn quat_curve_slerps_midpoint() {
        let curve = QuatCurve::new(vec![
            QuatKey::new(seconds(0.0), Quat::IDENTITY),
            QuatKey::new(
                seconds(1.0),
                Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), core::f32::consts::FRAC_PI_2),
            ),
        ])
        .unwrap();
        let mid = curve.sample(seconds(0.5));
        let expected = Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), core::f32::consts::FRAC_PI_4);
        assert!((mid.dot(expected).abs() - 1.0).abs() < 1e-4, "mid={mid:?}");
    }

    #[test]
    fn quat_curve_rejects_degenerate_keys() {
        assert!(
            QuatCurve::new(vec![QuatKey::new(
                Tick::ZERO,
                Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
            )])
            .is_err()
        );
    }

    #[test]
    fn single_key_curve_is_constant() {
        let curve = FloatCurve::new(vec![Key::new(seconds(3.0), 7.0)]).unwrap();
        assert_eq!(curve.sample(Tick::ZERO), 7.0);
        assert_eq!(curve.sample(seconds(30.0)), 7.0);
    }
}
