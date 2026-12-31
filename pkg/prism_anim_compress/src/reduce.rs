//! Key reduction and curve construction.
//!
//! Reduction is Douglas–Peucker over the dense source keys: split at the
//! worst-deviating key until every dropped key lies within the tolerance of
//! the straight segment that replaced it. The stack is explicit, so a
//! pathological channel cannot overflow the call stack.
//!
//! Reconstruction deliberately uses **per-segment slopes**: the outgoing
//! tangent of a key is the slope of the segment that starts at it, and its
//! incoming tangent is the slope of the segment that ends at it. A cubic
//! Hermite spline with those tangents reproduces the polyline exactly, which
//! makes every segment's error depend only on the two keys that bound it.
//!
//! # Invariants
//!
//! - The first and last source keys are always kept, so a decoded curve hits
//!   the authored endpoints exactly (and a cyclic wrap segment stays linear).
//! - Reduced keys are a subsequence of the source keys and remain strictly
//!   increasing in tick, so every constructed curve validates.
//! - Error is measured with the same functions the decoder's curves use; the
//!   returned maximum is a real measurement, never a nominal bound.
//! - Rotation error is the angle between rotations in radians, in `[0, π]`.

use crate::model::Vec3Key;
use crate::quantize::angle_between;
use prism_anim_core::{AnimResult, Key, QuatCurve, QuatKey, Tick, Vec3Curve};
use prism_math::{Quat, Vec3};

/// Maximum number of Douglas–Peucker split rounds before the pass is declared
/// converged. Each round adds at least one key, so this only bounds a
/// pathological metric.
pub const MAX_ROUNDS: usize = 4096;

/// Reduced keys plus the measured worst-case error of the reduced polyline.
#[derive(Clone, Debug)]
pub struct Vec3Reduction {
    /// Kept keys, in timeline order.
    pub keys: Vec<Vec3Key>,
    /// Largest deviation from the source polyline, in scene units.
    pub max_error: f32,
}

/// Reduced rotation keys plus their measured worst-case angular error.
#[derive(Clone, Debug)]
pub struct QuatReduction {
    /// Kept keys, in timeline order.
    pub keys: Vec<QuatKey>,
    /// Largest angular deviation from the source rotation, in radians.
    pub max_error: f32,
}

/// Which interpolation mode a channel's curve must use.
///
/// A curve may only be cyclic when the clip loops, the first key sits at tick
/// zero and the last key leaves a positive wrap segment.
pub fn curve_is_cyclic(first: Tick, last: Tick, duration: Tick, looped: bool) -> bool {
    looped && first == Tick::ZERO && last < duration
}

/// Normalised position of `tick` between `t0` and `t1`, matching the core
/// sampler's `f64` ratio so reconstructed curves are bit-comparable.
fn span_ratio(tick: Tick, t0: Tick, t1: Tick) -> f32 {
    let span = t1.raw() - t0.raw();
    if span <= 0 {
        return 0.0;
    }
    ((tick.raw() - t0.raw()) as f64 / span as f64) as f32
}

/// Largest absolute component difference between two vectors.
pub fn vec3_error(a: Vec3, b: Vec3) -> f32 {
    (a.x - b.x)
        .abs()
        .max((a.y - b.y).abs())
        .max((a.z - b.z).abs())
}

/// Builds a curve from reduced keys using per-segment slope tangents.
pub fn build_vec3_curve(keys: &[Vec3Key], cyclic: bool, duration: Tick) -> AnimResult<Vec3Curve> {
    let len = keys.len();
    if len == 0 {
        return Vec3Curve::new(Vec::new());
    }
    let wrap_slope = if cyclic && len >= 2 {
        let first = keys[0];
        let last = keys[len - 1];
        let span = (duration.raw() - last.tick.raw()) as f32 + first.tick.raw() as f32;
        if span > 0.0 {
            Some((first.value - last.value) * (1.0 / span))
        } else {
            None
        }
    } else {
        None
    };
    let mut output = Vec::with_capacity(len);
    for index in 0..len {
        let key = keys[index];
        let tangent_out = if index + 1 < len {
            let next = keys[index + 1];
            let span = (next.tick.raw() - key.tick.raw()) as f32;
            (next.value - key.value) * (1.0 / span)
        } else {
            wrap_slope.unwrap_or(Vec3::ZERO)
        };
        let tangent_in = if index > 0 {
            let previous = keys[index - 1];
            let span = (key.tick.raw() - previous.tick.raw()) as f32;
            (key.value - previous.value) * (1.0 / span)
        } else {
            wrap_slope.unwrap_or(Vec3::ZERO)
        };
        output.push(Key::with_tangents(
            key.tick,
            key.value,
            tangent_in,
            tangent_out,
        ));
    }
    if cyclic {
        Vec3Curve::cyclic(output, duration)
    } else {
        Vec3Curve::new(output)
    }
}

/// Builds a rotation curve from reduced keys.
pub fn build_quat_curve(keys: &[QuatKey], cyclic: bool, duration: Tick) -> AnimResult<QuatCurve> {
    let owned: Vec<QuatKey> = keys.to_vec();
    if cyclic {
        QuatCurve::cyclic(owned, duration)
    } else {
        QuatCurve::new(owned)
    }
}

/// Samples the source polyline, matching the reduced curve's semantics.
///
/// `keys` must be non-empty and sorted. When `cyclic` wraps and `tick` falls
/// past the last key, the wrap segment (last key to first key at `duration`)
/// is sampled.
pub fn vec3_source_at(keys: &[Vec3Key], tick: Tick, cyclic: bool, duration: Tick) -> Vec3 {
    let len = keys.len();
    if len == 0 {
        return Vec3::ZERO;
    }
    if len == 1 {
        return keys[0].value;
    }
    let mut local = tick;
    if cyclic {
        if duration > Tick::ZERO {
            local = tick.wrap(duration);
        }
    } else {
        local = tick.clamp(keys[0].tick, keys[len - 1].tick);
    }
    sample_vec3_polyline(keys, local, cyclic, duration)
}

fn sample_vec3_polyline(keys: &[Vec3Key], local: Tick, cyclic: bool, duration: Tick) -> Vec3 {
    let len = keys.len();
    let upper = keys.partition_point(|key| key.tick <= local);
    if upper == 0 {
        return keys[0].value;
    }
    if upper >= len {
        if cyclic {
            let last = keys[len - 1];
            let first = keys[0];
            let t1 = first.tick + duration;
            let u = span_ratio(local, last.tick, t1);
            return last.value.lerp(first.value, u);
        }
        return keys[len - 1].value;
    }
    let a = keys[upper - 1];
    let b = keys[upper];
    let u = span_ratio(local, a.tick, b.tick);
    a.value.lerp(b.value, u)
}

/// Samples the source rotation timeline with the core's slerp semantics.
pub fn quat_source_at(keys: &[QuatKey], tick: Tick, cyclic: bool, duration: Tick) -> Quat {
    let len = keys.len();
    if len == 0 {
        return Quat::IDENTITY;
    }
    if len == 1 {
        return keys[0].value;
    }
    let local = if cyclic {
        if duration > Tick::ZERO {
            tick.wrap(duration)
        } else {
            tick
        }
    } else {
        tick.clamp(keys[0].tick, keys[len - 1].tick)
    };
    sample_quat_polyline(keys, local, cyclic, duration)
}

fn sample_quat_polyline(keys: &[QuatKey], local: Tick, cyclic: bool, duration: Tick) -> Quat {
    let len = keys.len();
    let upper = keys.partition_point(|key| key.tick <= local);
    if upper == 0 {
        return keys[0].value;
    }
    if upper >= len {
        if cyclic {
            let last = keys[len - 1];
            let first = keys[0];
            let t1 = first.tick + duration;
            let u = span_ratio(local, last.tick, t1);
            return last.value.slerp(first.value, u).normalize();
        }
        return keys[len - 1].value;
    }
    let a = keys[upper - 1];
    let b = keys[upper];
    let u = span_ratio(local, a.tick, b.tick);
    a.value.slerp(b.value, u).normalize()
}

/// Worst deviation of the straight segment `i -> j` from the source keys it
/// skips, plus the index of the offending key.
fn vec3_segment_error(keys: &[Vec3Key], i: usize, j: usize) -> (f32, usize) {
    let a = keys[i];
    let b = keys[j];
    let mut worst = 0.0f32;
    let mut worst_index = i + 1;
    for (offset, key) in keys[i + 1..j].iter().enumerate() {
        let u = span_ratio(key.tick, a.tick, b.tick);
        let predicted = a.value.lerp(b.value, u);
        let error = vec3_error(predicted, key.value);
        if error > worst {
            worst = error;
            worst_index = i + 1 + offset;
        }
    }
    (worst, worst_index)
}

/// Worst angular deviation of the slerp segment `i -> j` from the source keys
/// it skips, plus the index of the offending key.
fn quat_segment_error(keys: &[QuatKey], i: usize, j: usize) -> (f32, usize) {
    let a = keys[i];
    let b = keys[j];
    let mut worst = 0.0f32;
    let mut worst_index = i + 1;
    for (offset, key) in keys[i + 1..j].iter().enumerate() {
        let u = span_ratio(key.tick, a.tick, b.tick);
        let predicted = a.value.slerp(b.value, u).normalize();
        let error = angle_between(predicted, key.value);
        if error > worst {
            worst = error;
            worst_index = i + 1 + offset;
        }
    }
    (worst, worst_index)
}

/// Douglas–Peucker over a dense vector track.
///
/// `cyclic` and `duration` describe the channel's curve mode; they only affect
/// the reported error, never which keys are kept.
pub fn reduce_vec3(
    source: &[Vec3Key],
    cyclic: bool,
    duration: Tick,
    tolerance: f32,
) -> Vec3Reduction {
    let len = source.len();
    if len <= 2 {
        return Vec3Reduction {
            keys: source.to_vec(),
            max_error: 0.0,
        };
    }
    let mut keep = vec![false; len];
    keep[0] = true;
    keep[len - 1] = true;
    let mut stack = vec![(0usize, len - 1)];
    let mut rounds = 0usize;
    while let Some((start, end)) = stack.pop() {
        rounds += 1;
        if rounds > MAX_ROUNDS {
            break;
        }
        if end <= start + 1 {
            continue;
        }
        let (error, split) = vec3_segment_error(source, start, end);
        if error <= tolerance {
            continue;
        }
        let split = split.clamp(start + 1, end - 1);
        keep[split] = true;
        stack.push((start, split));
        stack.push((split, end));
    }
    let keys: Vec<Vec3Key> = source
        .iter()
        .zip(keep.iter())
        .filter_map(|(key, keep)| if *keep { Some(*key) } else { None })
        .collect();
    let max_error = measure_vec3_error(source, &keys, cyclic, duration);
    Vec3Reduction { keys, max_error }
}

/// Douglas–Peucker over a dense rotation track.
pub fn reduce_quat(
    source: &[QuatKey],
    cyclic: bool,
    duration: Tick,
    tolerance: f32,
) -> QuatReduction {
    let len = source.len();
    if len <= 2 {
        return QuatReduction {
            keys: source.to_vec(),
            max_error: 0.0,
        };
    }
    let mut keep = vec![false; len];
    keep[0] = true;
    keep[len - 1] = true;
    let mut stack = vec![(0usize, len - 1)];
    let mut rounds = 0usize;
    while let Some((start, end)) = stack.pop() {
        rounds += 1;
        if rounds > MAX_ROUNDS {
            break;
        }
        if end <= start + 1 {
            continue;
        }
        let (error, split) = quat_segment_error(source, start, end);
        if error <= tolerance {
            continue;
        }
        let split = split.clamp(start + 1, end - 1);
        keep[split] = true;
        stack.push((start, split));
        stack.push((split, end));
    }
    let keys: Vec<QuatKey> = source
        .iter()
        .zip(keep.iter())
        .filter_map(|(key, keep)| if *keep { Some(*key) } else { None })
        .collect();
    let max_error = measure_quat_error(source, &keys, cyclic, duration);
    QuatReduction { keys, max_error }
}

/// Ticks the encoder measures at: every source key, every midpoint between
/// neighbouring keys and, for cyclic clips, the wrap midpoint and the duration.
pub fn measurement_ticks(ticks: &[Tick], cyclic: bool, duration: Tick) -> Vec<Tick> {
    let mut output = Vec::with_capacity(ticks.len() * 2 + 2);
    for (index, tick) in ticks.iter().enumerate() {
        output.push(*tick);
        if let Some(next) = ticks.get(index + 1) {
            output.push(midpoint(*tick, *next));
        }
    }
    if cyclic && let (Some(first), Some(last)) = (ticks.first(), ticks.last()) {
        let wrap_end = *first + duration;
        if wrap_end > *last {
            output.push(midpoint(*last, wrap_end));
            output.push(duration);
        }
    }
    output
}

fn midpoint(a: Tick, b: Tick) -> Tick {
    Tick::new(a.raw() + (b.raw() - a.raw()) / 2)
}

/// Measures the worst deviation of a reduced vector track from the source
/// polyline, sampling keys, midpoints and (for cyclic clips) the wrap.
pub fn measure_vec3_error(
    source: &[Vec3Key],
    reduced: &[Vec3Key],
    cyclic: bool,
    duration: Tick,
) -> f32 {
    if source.is_empty() || reduced.is_empty() {
        return 0.0;
    }
    let ticks: Vec<Tick> = source.iter().map(|key| key.tick).collect();
    let mut worst = 0.0f32;
    for tick in measurement_ticks(&ticks, cyclic, duration) {
        let truth = vec3_source_at(source, tick, cyclic, duration);
        let actual = vec3_source_at(reduced, tick, cyclic, duration);
        let error = vec3_error(truth, actual);
        if error > worst {
            worst = error;
        }
    }
    worst
}

/// Measures the worst angular deviation of a reduced rotation track from the
/// source timeline.
pub fn measure_quat_error(
    source: &[QuatKey],
    reduced: &[QuatKey],
    cyclic: bool,
    duration: Tick,
) -> f32 {
    if source.is_empty() || reduced.is_empty() {
        return 0.0;
    }
    let ticks: Vec<Tick> = source.iter().map(|key| key.tick).collect();
    let mut worst = 0.0f32;
    for tick in measurement_ticks(&ticks, cyclic, duration) {
        let truth = quat_source_at(source, tick, cyclic, duration);
        let actual = quat_source_at(reduced, tick, cyclic, duration);
        let error = angle_between(truth, actual);
        if error > worst {
            worst = error;
        }
    }
    worst
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_math::ops;
    use prism_math::Vec3;

    fn dense(count: usize, f: impl Fn(usize) -> Vec3) -> Vec<Vec3Key> {
        (0..count)
            .map(|index| Vec3Key::new(Tick::new(index as i64 * 1000), f(index)))
            .collect()
    }

    #[test]
    fn a_straight_line_reduces_to_two_keys() {
        let source = dense(16, |index| Vec3::new(index as f32, 0.0, 0.0));
        let reduced = reduce_vec3(&source, false, Tick::new(16000), 0.001);
        assert_eq!(reduced.keys.len(), 2);
        assert_eq!(reduced.keys[0], source[0]);
        assert_eq!(reduced.keys[1], source[15]);
        assert!(reduced.max_error < 1e-4);
    }

    #[test]
    fn reduction_keeps_endpoints_and_stays_sorted() {
        let source = dense(30, |index| {
            Vec3::new(ops::sin(index as f32 * 0.7), 0.0, 0.0)
        });
        let reduced = reduce_vec3(&source, false, Tick::new(30000), 0.01);
        assert_eq!(reduced.keys.first(), source.first());
        assert_eq!(reduced.keys.last(), source.last());
        assert!(reduced
            .keys
            .windows(2)
            .all(|pair| pair[0].tick < pair[1].tick));
        assert!(reduced.keys.len() < source.len());
        assert!(reduced.max_error <= 0.02);
    }

    #[test]
    fn curvature_forces_more_keys() {
        let flat = dense(30, |index| Vec3::new(index as f32, 0.0, 0.0));
        let bendy = dense(30, |index| {
            Vec3::new(index as f32, ops::sin(index as f32 * 0.9), 0.0)
        });
        let flat_keys = reduce_vec3(&flat, false, Tick::new(30000), 0.02).keys.len();
        let bendy_keys = reduce_vec3(&bendy, false, Tick::new(30000), 0.02)
            .keys
            .len();
        assert!(bendy_keys > flat_keys);
    }

    #[test]
    fn tolerances_are_monotonic() {
        let source = dense(40, |index| {
            Vec3::new(
                ops::cos(index as f32 * 0.31),
                0.0,
                ops::sin(index as f32 * 0.11),
            )
        });
        let loose = reduce_vec3(&source, false, Tick::new(40000), 0.2)
            .keys
            .len();
        let tight = reduce_vec3(&source, false, Tick::new(40000), 0.0005)
            .keys
            .len();
        assert!(tight >= loose);
    }

    #[test]
    fn rotations_reduce_with_angular_error_bounded() {
        let source: Vec<QuatKey> = (0..40)
            .map(|index| {
                let angle = index as f32 * 0.08;
                QuatKey::new(
                    Tick::new(index as i64 * 1000),
                    Quat::from_axis_angle(Vec3::Y, angle),
                )
            })
            .collect();
        let reduced = reduce_quat(&source, false, Tick::new(40000), 0.01);
        assert!(reduced.keys.len() < source.len());
        assert!(reduced.max_error <= 0.02);
        assert_eq!(reduced.keys.first(), source.first());
    }

    #[test]
    fn curve_reconstruction_hits_the_source_polyline() {
        let source = dense(5, |index| Vec3::new(index as f32, index as f32 * 0.5, 0.0));
        let curve = build_vec3_curve(&source, false, Tick::new(4000)).unwrap();
        for tick in [0i64, 500, 1000, 2500, 3999, 4000] {
            let expected = vec3_source_at(&source, Tick::new(tick), false, Tick::new(4000));
            let actual = curve.sample(Tick::new(tick));
            assert!(
                vec3_error(expected, actual) < 1e-5,
                "tick={tick} expected={expected:?} actual={actual:?}"
            );
        }
    }

    #[test]
    fn cyclic_wrap_segment_is_linear() {
        let source = dense(4, |index| Vec3::new(0.0, index as f32, 0.0));
        let duration = Tick::new(5000);
        let curve = build_vec3_curve(&source, true, duration).unwrap();
        for tick in [3000i64, 4200, 5000 - 1, 5000] {
            let expected = vec3_source_at(&source, Tick::new(tick), true, duration);
            let actual = curve.sample(Tick::new(tick));
            assert!(vec3_error(expected, actual) < 1e-5, "tick={tick}");
        }
    }

    #[test]
    fn cyclic_requires_first_key_at_zero_and_room_to_wrap() {
        assert!(curve_is_cyclic(
            Tick::ZERO,
            Tick::new(900),
            Tick::new(1000),
            true
        ));
        assert!(!curve_is_cyclic(
            Tick::ZERO,
            Tick::new(1000),
            Tick::new(1000),
            true
        ));
        assert!(!curve_is_cyclic(
            Tick::ONE_SECOND,
            Tick::new(900),
            Tick::new(1000),
            true
        ));
        assert!(!curve_is_cyclic(
            Tick::ZERO,
            Tick::new(900),
            Tick::new(1000),
            false
        ));
    }

    #[test]
    fn single_key_tracks_reduce_to_themselves() {
        let source = vec![Vec3Key::new(Tick::ZERO, Vec3::ONE)];
        let reduced = reduce_vec3(&source, false, Tick::ZERO, 0.1);
        assert_eq!(reduced.keys.len(), 1);
        assert_eq!(reduced.max_error, 0.0);
    }

    #[test]
    fn quat_source_sampling_matches_the_core_curve() {
        let keys: Vec<QuatKey> = (0..4)
            .map(|index| {
                QuatKey::new(
                    Tick::new(index * 500),
                    Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.3).normalize(), index as f32 * 0.5),
                )
            })
            .collect();
        let curve = build_quat_curve(&keys, false, Tick::new(2000)).unwrap();
        for tick in 0..2000i64 {
            let expected = curve.sample(Tick::new(tick));
            let actual = quat_source_at(&keys, Tick::new(tick), false, Tick::new(2000));
            assert!((expected.dot(actual).abs() - 1.0).abs() < 1e-5);
        }
    }
}
