//! Re-construction of planned channels, and the error measurement built on it.
//!
//! Every measurement here decodes the *planned* payload exactly as the decoder
//! would (quantise, then expand) and samples the reconstructed curve on the
//! same ticks the reduction stage uses. Reported errors are therefore
//! measurements of the bytes that will actually be written, not nominal
//! estimates derived from code widths.
//!
//! Rotation error is the geodesic angle between two unit quaternions. It is
//! computed as `2 * atan2(|imag(a⁻¹ b)|, |w|)`, exactly what
//! [`crate::quantize::angle_between`] does: a `2 * acos(dot)` formulation would
//! be limited by the f32 resolution of `dot` (~1e-3 rad near identity) and
//! could never measure the Q0 budget of 8.7e-4 rad.
//!
//! # Invariants
//!
//! - No allocation per sample: the curve is built once, then sampled.
//! - A curve that cannot be built measures as infinity, never as zero.
//! - Everything is pure and deterministic; no caches, no global state.

use crate::encode::SegmentPlan;
use crate::model::Vec3Key;
use crate::quantize::{pack_quat, unpack_quat, VectorBounds};
use crate::reduce::{build_quat_curve, build_vec3_curve, vec3_error};
use prism_anim_core::{QuatKey, Tick};

pub(crate) fn decode_vector_keys(
    keys: &[Vec3Key],
    segments: &[SegmentPlan],
    bounds: VectorBounds,
) -> Vec<Vec3Key> {
    let mut output = Vec::with_capacity(keys.len());
    for segment in segments {
        for key in &keys[segment.first_key..segment.first_key + segment.key_count] {
            let codes = bounds.quantize(key.value, segment.width);
            output.push(Vec3Key::new(
                key.tick,
                bounds.dequantize(codes, segment.width),
            ));
        }
    }
    output
}

pub(crate) fn decode_rotation_keys(keys: &[QuatKey], segments: &[SegmentPlan]) -> Vec<QuatKey> {
    let mut output = Vec::with_capacity(keys.len());
    for segment in segments {
        for key in &keys[segment.first_key..segment.first_key + segment.key_count] {
            let packed = pack_quat(key.value, segment.width);
            output.push(QuatKey::new(key.tick, unpack_quat(&packed, segment.width)));
        }
    }
    output
}

pub(crate) fn measure_vector(
    decoded: &[Vec3Key],
    source: &[Vec3Key],
    ticks: &[Tick],
    cyclic: bool,
    duration: Tick,
) -> f32 {
    let Ok(curve) = build_vec3_curve(decoded, cyclic, duration) else {
        return f32::INFINITY;
    };
    let mut worst = 0.0f32;
    for tick in ticks {
        let expected = crate::reduce::vec3_source_at(source, *tick, cyclic, duration);
        let actual = curve.sample(*tick);
        worst = worst.max(vec3_error(expected, actual));
    }
    worst
}

pub(crate) fn measure_rotation(
    decoded: &[QuatKey],
    source: &[QuatKey],
    ticks: &[Tick],
    cyclic: bool,
    duration: Tick,
) -> f32 {
    let Ok(curve) = build_quat_curve(decoded, cyclic, duration) else {
        return f32::INFINITY;
    };
    let mut worst = 0.0f32;
    for tick in ticks {
        let expected = crate::reduce::quat_source_at(source, *tick, cyclic, duration);
        let actual = curve.sample(*tick);
        worst = worst.max(crate::quantize::angle_between(expected, actual));
    }
    worst
}

pub(crate) fn worst_tick_vector(
    decoded: &[Vec3Key],
    source: &[Vec3Key],
    ticks: &[Tick],
    cyclic: bool,
    duration: Tick,
) -> Option<Tick> {
    let curve = build_vec3_curve(decoded, cyclic, duration).ok()?;
    let mut worst = -1.0f32;
    let mut worst_tick = None;
    for tick in ticks {
        let expected = crate::reduce::vec3_source_at(source, *tick, cyclic, duration);
        let error = vec3_error(expected, curve.sample(*tick));
        if error > worst {
            worst = error;
            worst_tick = Some(*tick);
        }
    }
    worst_tick
}

pub(crate) fn worst_tick_rotation(
    decoded: &[QuatKey],
    source: &[QuatKey],
    ticks: &[Tick],
    cyclic: bool,
    duration: Tick,
) -> Option<Tick> {
    let curve = build_quat_curve(decoded, cyclic, duration).ok()?;
    let mut worst = -1.0f32;
    let mut worst_tick = None;
    for tick in ticks {
        let expected = crate::reduce::quat_source_at(source, *tick, cyclic, duration);
        let error = crate::quantize::angle_between(expected, curve.sample(*tick));
        if error > worst {
            worst = error;
            worst_tick = Some(*tick);
        }
    }
    worst_tick
}
