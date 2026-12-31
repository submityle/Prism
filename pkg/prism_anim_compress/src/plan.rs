//! Error-driven search for the cheapest segment layout of one channel.
//!
//! A plan is a list of segments: each covers up to `segment_len` keys and
//! stores its codes at one width. The search runs on the *measured* error, not
//! on a nominal bound:
//!
//! 1. every segment starts at the narrowest candidate width, and only grows
//!    where that segment's own quantization error exceeds its share of the
//!    budget ([`QUANTIZATION_BUDGET_FRACTION`]);
//! 2. the reconstructed curve is measured against the source on the reduction
//!    ticks; while it is out of budget the segment holding the worst tick is
//!    widened;
//! 3. once it passes, a narrowing pass walks each segment back down while the
//!    whole curve still measures inside the budget.
//!
//! Segment lengths from [`SEGMENT_KEY_CANDIDATES`] are tried independently and
//! the cheapest passing plan wins.
//!
//! # Invariants
//!
//! - Every loop is bounded by the number of segments times the number of
//!   candidate widths, so the search always terminates.
//! - A plan never widens a segment past the last candidate, and a channel that
//!   cannot pass returns `None` (the caller then reports the budget error).
//! - Deterministic: candidates are scanned in order and comparisons are strict,
//!   so equal-cost plans resolve the same way on every run.

use crate::encode::{time_bytes, Prepared, SegmentPlan};
use crate::format::{
    ChannelKind, QUANTIZATION_BUDGET_FRACTION, ROTATION_CODE_WIDTHS, SEGMENT_KEY_CANDIDATES,
    VECTOR_CODE_WIDTHS,
};
use crate::measure::{
    decode_rotation_keys, decode_vector_keys, measure_rotation, measure_vector,
    worst_tick_rotation, worst_tick_vector,
};
use crate::model::Vec3Key;
use crate::quantize::{pack_quat, unpack_quat, VectorBounds};
use crate::reduce::vec3_error;
use prism_anim_core::{QuatKey, Tick};

#[expect(
    clippy::too_many_arguments,
    reason = "the plan tuple is a single
    // internal call site; splitting it would obscure the search"
)]
pub(crate) fn search_vector_plan(
    keys: &[Vec3Key],
    source: &[Vec3Key],
    bounds: VectorBounds,
    measure_ticks: &[Tick],
    cyclic: bool,
    duration: Tick,
    budget: f32,
    kind: ChannelKind,
) -> Option<Prepared> {
    let mut best: Option<(usize, Prepared)> = None;
    for segment_len in SEGMENT_KEY_CANDIDATES {
        let Some((segments, measured)) = fit_vector_widths(
            keys,
            source,
            bounds,
            measure_ticks,
            cyclic,
            duration,
            budget,
            segment_len,
        ) else {
            continue;
        };
        let cost = vector_cost(keys, &segments, kind);
        if best.as_ref().is_none_or(|(best_cost, _)| cost < *best_cost) {
            best = Some((
                cost,
                Prepared::Vector {
                    keys: keys.to_vec(),
                    bounds,
                    segments,
                    segment_len,
                    measured,
                },
            ));
        }
    }
    best.map(|(_, prepared)| prepared)
}

pub(crate) fn search_rotation_plan(
    keys: &[QuatKey],
    source: &[QuatKey],
    measure_ticks: &[Tick],
    cyclic: bool,
    duration: Tick,
    budget: f32,
) -> Option<Prepared> {
    let mut best: Option<(usize, Prepared)> = None;
    for segment_len in SEGMENT_KEY_CANDIDATES {
        let Some((segments, measured)) = fit_rotation_widths(
            keys,
            source,
            measure_ticks,
            cyclic,
            duration,
            budget,
            segment_len,
        ) else {
            continue;
        };
        let cost = rotation_cost(keys, &segments);
        if best.as_ref().is_none_or(|(best_cost, _)| cost < *best_cost) {
            best = Some((
                cost,
                Prepared::Rotation {
                    keys: keys.to_vec(),
                    segments,
                    segment_len,
                    measured,
                },
            ));
        }
    }
    best.map(|(_, prepared)| prepared)
}

/// Chooses per-segment code widths for a vector channel.
///
/// Widths start at the narrowest candidate and only grow where a segment's own
/// measured quantization error exceeds its share of the budget; once a plan
/// passes, a narrowing pass walks every segment back down while the whole
/// curve still measures inside the budget.
#[expect(
    clippy::too_many_arguments,
    reason = "the fit needs the keys, their source, the measurement ticks and the
    // budget; a struct used once would not make it clearer"
)]
fn fit_vector_widths(
    keys: &[Vec3Key],
    source: &[Vec3Key],
    bounds: VectorBounds,
    measure_ticks: &[Tick],
    cyclic: bool,
    duration: Tick,
    budget: f32,
    segment_len: u16,
) -> Option<(Vec<SegmentPlan>, f32)> {
    let segment_count = keys.len().div_ceil(usize::from(segment_len));
    if segment_count == 0 {
        return None;
    }
    let quant_target = budget * QUANTIZATION_BUDGET_FRACTION;
    let widest = *VECTOR_CODE_WIDTHS.last()?;
    let mut widths = vec![VECTOR_CODE_WIDTHS[0]; segment_count];
    for (index, width) in widths.iter_mut().enumerate() {
        let (first, count) = segment_span(segment_len, keys.len(), index);
        while vector_quant_error(keys, bounds, first, count, *width) > quant_target {
            match next_width(*width, &VECTOR_CODE_WIDTHS) {
                Some(next) => *width = next,
                None => {
                    *width = widest;
                    break;
                }
            }
        }
    }
    let mut rounds = segment_count * VECTOR_CODE_WIDTHS.len() + 8;
    loop {
        let segments = plan_from_widths(keys.len(), segment_len, &widths);
        let decoded = decode_vector_keys(keys, &segments, bounds);
        let measured = measure_vector(&decoded, source, measure_ticks, cyclic, duration);
        if measured <= budget {
            let mut measure = |candidate: &[u8]| {
                let plan = plan_from_widths(keys.len(), segment_len, candidate);
                let decoded = decode_vector_keys(keys, &plan, bounds);
                Some(measure_vector(
                    &decoded,
                    source,
                    measure_ticks,
                    cyclic,
                    duration,
                ))
            };
            narrow_pass(&mut widths, &VECTOR_CODE_WIDTHS, budget, &mut measure);
            let segments = plan_from_widths(keys.len(), segment_len, &widths);
            let decoded = decode_vector_keys(keys, &segments, bounds);
            let measured = measure_vector(&decoded, source, measure_ticks, cyclic, duration);
            return (measured <= budget).then_some((segments, measured));
        }
        if rounds == 0 {
            return None;
        }
        rounds -= 1;
        let key_index =
            worst_key_index_vector(&decoded, source, measure_ticks, cyclic, duration, keys);
        let segment = (key_index / usize::from(segment_len)).min(segment_count - 1);
        if !bump_any(&mut widths, segment, &VECTOR_CODE_WIDTHS) {
            return None;
        }
    }
}

/// Rotation counterpart of [`fit_vector_widths`].
fn fit_rotation_widths(
    keys: &[QuatKey],
    source: &[QuatKey],
    measure_ticks: &[Tick],
    cyclic: bool,
    duration: Tick,
    budget: f32,
    segment_len: u16,
) -> Option<(Vec<SegmentPlan>, f32)> {
    let segment_count = keys.len().div_ceil(usize::from(segment_len));
    if segment_count == 0 {
        return None;
    }
    let quant_target = budget * QUANTIZATION_BUDGET_FRACTION;
    let mut widths = vec![ROTATION_CODE_WIDTHS[0]; segment_count];
    for (index, width) in widths.iter_mut().enumerate() {
        let (first, count) = segment_span(segment_len, keys.len(), index);
        while rotation_quant_error(keys, first, count, *width) > quant_target {
            match next_width(*width, &ROTATION_CODE_WIDTHS) {
                Some(next) => *width = next,
                None => break,
            }
        }
    }
    let mut rounds = segment_count * ROTATION_CODE_WIDTHS.len() + 8;
    loop {
        let segments = plan_from_widths(keys.len(), segment_len, &widths);
        let decoded = decode_rotation_keys(keys, &segments);
        let measured = measure_rotation(&decoded, source, measure_ticks, cyclic, duration);
        if measured <= budget {
            let mut measure = |candidate: &[u8]| {
                let plan = plan_from_widths(keys.len(), segment_len, candidate);
                let decoded = decode_rotation_keys(keys, &plan);
                Some(measure_rotation(
                    &decoded,
                    source,
                    measure_ticks,
                    cyclic,
                    duration,
                ))
            };
            narrow_pass(&mut widths, &ROTATION_CODE_WIDTHS, budget, &mut measure);
            let segments = plan_from_widths(keys.len(), segment_len, &widths);
            let decoded = decode_rotation_keys(keys, &segments);
            let measured = measure_rotation(&decoded, source, measure_ticks, cyclic, duration);
            return (measured <= budget).then_some((segments, measured));
        }
        if rounds == 0 {
            return None;
        }
        rounds -= 1;
        let key_index =
            worst_key_index_rotation(&decoded, source, measure_ticks, cyclic, duration, keys);
        let segment = (key_index / usize::from(segment_len)).min(segment_count - 1);
        if !bump_any(&mut widths, segment, &ROTATION_CODE_WIDTHS) {
            return None;
        }
    }
}

/// Walks every segment's width back down while the plan still meets `budget`.
fn narrow_pass(
    widths: &mut [u8],
    candidates: &[u8],
    budget: f32,
    measure: &mut impl FnMut(&[u8]) -> Option<f32>,
) {
    let mut improved = true;
    let mut guard = widths.len() * candidates.len() + 8;
    while improved && guard > 0 {
        improved = false;
        for index in 0..widths.len() {
            let Some(narrower) = previous_width(widths[index], candidates) else {
                continue;
            };
            let saved = widths[index];
            widths[index] = narrower;
            guard -= 1;
            match measure(widths) {
                Some(error) if error <= budget => improved = true,
                _ => widths[index] = saved,
            }
            if guard == 0 {
                return;
            }
        }
    }
}

/// Key range owned by segment `index`.
fn segment_span(segment_len: u16, key_count: usize, index: usize) -> (usize, usize) {
    let segment_len = usize::from(segment_len);
    let first = index * segment_len;
    let count = segment_len.min(key_count.saturating_sub(first));
    (first, count)
}

/// Worst quantization-only error inside one vector segment.
fn vector_quant_error(
    keys: &[Vec3Key],
    bounds: VectorBounds,
    first: usize,
    count: usize,
    width: u8,
) -> f32 {
    keys[first..first + count]
        .iter()
        .fold(0.0f32, |worst, key| {
            let codes = bounds.quantize(key.value, width);
            worst.max(vec3_error(bounds.dequantize(codes, width), key.value))
        })
}

/// Worst quantization-only error inside one rotation segment.
fn rotation_quant_error(keys: &[QuatKey], first: usize, count: usize, width: u8) -> f32 {
    keys[first..first + count]
        .iter()
        .fold(0.0f32, |worst, key| {
            let packed = pack_quat(key.value, width);
            worst.max(crate::quantize::angle_between(
                unpack_quat(&packed, width),
                key.value,
            ))
        })
}

/// Widens `preferred` if possible, else the first segment that can still grow.
fn bump_any(widths: &mut [u8], preferred: usize, candidates: &[u8]) -> bool {
    if let Some(next) = next_width(widths[preferred], candidates) {
        widths[preferred] = next;
        return true;
    }
    for width in widths.iter_mut() {
        if let Some(next) = next_width(*width, candidates) {
            *width = next;
            return true;
        }
    }
    false
}

fn previous_width(current: u8, candidates: &[u8]) -> Option<u8> {
    candidates
        .iter()
        .copied()
        .take_while(|width| *width < current)
        .last()
}

fn worst_key_index_vector(
    decoded: &[Vec3Key],
    source: &[Vec3Key],
    ticks: &[Tick],
    cyclic: bool,
    duration: Tick,
    keys: &[Vec3Key],
) -> usize {
    worst_tick_vector(decoded, source, ticks, cyclic, duration)
        .and_then(|tick| keys.iter().position(|key| key.tick >= tick))
        .unwrap_or(0)
        .min(keys.len().saturating_sub(1))
}

fn worst_key_index_rotation(
    decoded: &[QuatKey],
    source: &[QuatKey],
    ticks: &[Tick],
    cyclic: bool,
    duration: Tick,
    keys: &[QuatKey],
) -> usize {
    worst_tick_rotation(decoded, source, ticks, cyclic, duration)
        .and_then(|tick| keys.iter().position(|key| key.tick >= tick))
        .unwrap_or(0)
        .min(keys.len().saturating_sub(1))
}

fn next_width(current: u8, candidates: &[u8]) -> Option<u8> {
    candidates.iter().copied().find(|width| *width > current)
}

fn plan_from_widths(key_count: usize, segment_len: u16, widths: &[u8]) -> Vec<SegmentPlan> {
    let segment_len = usize::from(segment_len);
    let mut segments = Vec::with_capacity(widths.len());
    let mut first = 0usize;
    for width in widths {
        if first >= key_count {
            break;
        }
        let count = segment_len.min(key_count - first);
        segments.push(SegmentPlan {
            first_key: first,
            key_count: count,
            width: *width,
        });
        first += count;
    }
    segments
}

pub(crate) fn vector_cost(keys: &[Vec3Key], segments: &[SegmentPlan], kind: ChannelKind) -> usize {
    let mut cost = 0;
    for segment in segments {
        cost += 1 + segment.payload_bytes(kind);
    }
    cost += 24; // bounds: 3 × min + 3 × range, f32
    cost += 1; // segment length
    cost += time_bytes(keys.iter().map(|key| key.tick));
    cost
}

pub(crate) fn rotation_cost(keys: &[QuatKey], segments: &[SegmentPlan]) -> usize {
    let mut cost = 0;
    for segment in segments {
        cost += 1 + segment.payload_bytes(ChannelKind::Rotation);
    }
    cost += 1; // segment length
    cost += time_bytes(keys.iter().map(|key| key.tick));
    cost
}
