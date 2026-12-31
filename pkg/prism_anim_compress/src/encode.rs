//! Clip encoder: source tracks in, `PRSAC1` bytes out.
//!
//! Per channel the encoder runs the same pipeline:
//!
//! 1. normalise rotations and validate the channel;
//! 2. fold the channel into a constant when its whole spread fits inside the
//!    reduction tolerance;
//! 3. drop keys with Douglas–Peucker at the tier's reduction tolerance, retrying
//!    a few looser tolerances and keeping the cheapest plan whose *measured*
//!    error still fits the budget;
//! 4. optionally resample the reduced curve onto a uniform tick grid
//!    ([`TimeMode::Uniform`]) when that is cheaper to describe;
//! 5. search segment lengths `L ∈ {8, 16, 32, 64}` and, inside each, the
//!    narrowest code width that keeps the measured error inside the tier
//!    budget — widening one segment at a time until the curve passes, then
//!    narrowing again while it still passes;
//! 6. for every segment pick the smallest payload codec (raw packed codes, or
//!    the order 0/1/2 adaptive coder from [`crate::arith`]) and record the
//!    choice in [`SegmentReport`].
//!
//! The channel body is then cut into 4 KiB pages, each with its own CRC32, and
//! the page table is written before the body.
//!
//! # Invariants
//!
//! - Output is deterministic: channels are sorted by `(joint, kind)`, segments
//!   are scanned in index order, and every tie-break prefers the smaller
//!   cost, so re-encoding a clip yields byte-identical output.
//! - Reported errors are measured by decoding the planned payload (quantizing
//!   and re-expanding every key) and sampling the reconstructed curve; they
//!   are never nominal estimates.
//! - With [`EncodeOptions::enforce_budget`] enabled a channel whose measured
//!   error exceeds the tier budget is an error, not a silent downgrade.
//! - Every varint and payload length written is derived from validated keys,
//!   so the matching decoder can bound each read.

use crate::arith;
use crate::bits::{BitWriter, ByteWriter};
use crate::crc::crc32;
use crate::format::{
    codec_field_widths, ChannelKind, CodecMode, QualityTier, TimeMode, FLAG_ADDITIVE, FLAG_LOOPED,
    FLAG_ROOT_EXTRACT, FLAG_ROOT_IGNORE, FORMAT_VERSION, MAGIC, PAGE_SIZE,
    REDUCTION_TOLERANCE_SCALES, SEGMENT_CODEC_SHIFT,
};
use crate::model::{SourceClip, SourceTrack, Vec3Key};
use crate::plan::{rotation_cost, search_rotation_plan, search_vector_plan, vector_cost};
use crate::quantize::{pack_quat, VectorBounds};
use crate::reduce::{
    curve_is_cyclic, measurement_ticks, quat_source_at, reduce_quat, reduce_vec3, vec3_source_at,
};
use prism_anim_core::{AdditiveMode, AnimError, AnimResult, QuatKey, RootMotionMode, Tick};
use prism_math::{Quat, Vec3};

/// How many reduction tolerances a channel tries before it gives up on the
/// tier budget.
pub const MAX_REDUCTION_ATTEMPTS: u32 = REDUCTION_TOLERANCE_SCALES.len() as u32;

/// Encoder knobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodeOptions {
    /// Target quality tier.
    pub tier: QualityTier,
    /// Reject channels that cannot meet the tier's measured error budget.
    pub enforce_budget: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            tier: QualityTier::Q1,
            enforce_budget: true,
        }
    }
}

/// Diagnostics for one stored segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentReport {
    /// Keys the segment stores.
    pub keys: usize,
    /// Code width in bits.
    pub width: u8,
    /// Payload codec the segment chose.
    pub codec: CodecMode,
    /// Bytes the segment occupies, header byte included.
    pub bytes: usize,
}

/// Per-channel diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackReport {
    /// Joint this channel drives.
    pub joint: u16,
    /// Channel kind.
    pub kind: ChannelKind,
    /// Source key count.
    pub keys_before: usize,
    /// Key count actually stored.
    pub keys_after: usize,
    /// Whether the channel was folded into a constant.
    pub constant: bool,
    /// Bytes this channel occupies, header included.
    pub bytes: usize,
    /// Measured worst error, in the channel's natural unit: scene units for
    /// translation and scale, radians for rotation.
    pub max_error: f32,
    /// Number of segments written (zero for constants).
    pub segments: usize,
    /// How the channel stores its key times.
    pub time_mode: TimeMode,
    /// Per-segment diagnostics, in written order.
    pub segment_reports: Vec<SegmentReport>,
}

/// Clip-level diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct EncodeReport {
    /// Tier the clip was encoded at.
    pub tier: QualityTier,
    /// Encoded size in bytes.
    pub bytes: usize,
    /// Size of the reference (uncompressed) layout.
    pub source_bytes: usize,
    /// Number of channels written.
    pub tracks: usize,
    /// Number of channels folded into constants.
    pub constant_tracks: usize,
    /// Number of source keys across all channels.
    pub keys_before: usize,
    /// Number of keys written across all channels.
    pub keys_after: usize,
    /// Bytes of segment headers and payloads.
    pub segments: usize,
    /// Worst measured rotation error, in degrees.
    pub max_rotation_error_degrees: f32,
    /// Worst measured rotation error, in radians.
    pub max_rotation_error_radians: f32,
    /// Worst measured translation error, in scene units.
    pub max_translation_error: f32,
    /// Worst measured scale error, in scene units.
    pub max_scale_error: f32,
    /// Per-channel diagnostics, in written order.
    pub per_track: Vec<TrackReport>,
}

impl EncodeReport {
    /// Encoded-to-source size ratio (`source_bytes / bytes`).
    pub fn compression_ratio(&self) -> f32 {
        if self.bytes == 0 {
            return 0.0;
        }
        self.source_bytes as f32 / self.bytes as f32
    }

    /// Fraction of source keys that survived reduction.
    pub fn key_ratio(&self) -> f32 {
        if self.keys_before == 0 {
            return 0.0;
        }
        self.keys_after as f32 / self.keys_before as f32
    }

    /// Returns `true` when every channel met its tier budget.
    pub fn within_budget(&self) -> bool {
        self.per_track.iter().all(|track| {
            let budget = self.tier.error_budget(track.kind);
            // A 1 % slack absorbs the f32 round-trip in the degree conversion.
            track.max_error <= budget * 1.01
        })
    }
}

/// An encoded clip: the stream plus its diagnostics.
#[derive(Clone, Debug)]
pub struct EncodedClip {
    /// Serialized `PRSAC1` stream.
    pub bytes: Vec<u8>,
    /// Diagnostics gathered while encoding.
    pub report: EncodeReport,
}

/// Encodes a clip at the given tier with budget enforcement on.
pub fn encode(clip: &SourceClip, tier: QualityTier) -> AnimResult<EncodedClip> {
    encode_with(
        clip,
        &EncodeOptions {
            tier,
            enforce_budget: true,
        },
    )
}

/// Encodes a clip with explicit options.
pub fn encode_with(clip: &SourceClip, options: &EncodeOptions) -> AnimResult<EncodedClip> {
    clip.validate()?;
    let mut order: Vec<usize> = (0..clip.tracks.len()).collect();
    order.sort_by_key(|index| {
        let track = &clip.tracks[*index];
        (track.joint(), track.kind().code())
    });
    let mut writer = ByteWriter::with_capacity(64);
    writer.write_bytes(&MAGIC);
    writer.write_u16_le(FORMAT_VERSION);
    writer.write_u16_le(flags_of(clip));
    writer.write_u8(options.tier.code());
    writer.write_u8(0);
    writer.write_uvarint(u64::from(clip.joint_count));
    writer.write_uvarint(clip.duration.raw() as u64);
    writer.write_uvarint(order.len() as u64);

    let mut body = ByteWriter::with_capacity(1 << 12);
    let mut report = EncodeReport {
        tier: options.tier,
        bytes: 0,
        source_bytes: clip.source_bytes(),
        tracks: order.len(),
        constant_tracks: 0,
        keys_before: clip.key_count(),
        keys_after: 0,
        segments: 0,
        max_rotation_error_degrees: 0.0,
        max_rotation_error_radians: 0.0,
        max_translation_error: 0.0,
        max_scale_error: 0.0,
        per_track: Vec::with_capacity(order.len()),
    };
    for index in order {
        let before = body.len();
        let track_report = encode_track(&clip.tracks[index], clip, options, &mut body)?;
        let written = body.len() - before;
        report.keys_after += track_report.keys_after;
        report.segments += track_report.segments;
        if track_report.constant {
            report.constant_tracks += 1;
        }
        match track_report.kind {
            ChannelKind::Rotation => {
                if track_report.max_error > report.max_rotation_error_radians {
                    report.max_rotation_error_radians = track_report.max_error;
                    report.max_rotation_error_degrees = track_report.max_error.to_degrees();
                }
            }
            ChannelKind::Translation => {
                report.max_translation_error =
                    report.max_translation_error.max(track_report.max_error);
            }
            ChannelKind::Scale => {
                report.max_scale_error = report.max_scale_error.max(track_report.max_error);
            }
        }
        report.per_track.push(TrackReport {
            bytes: written,
            ..track_report
        });
    }

    // The channel body is cut into fixed-size pages, each with its own CRC32,
    // so a reader can validate (and stream) a page at a time.
    let body = body.into_inner();
    let page_count = body.len().div_ceil(PAGE_SIZE).max(1);
    writer.write_uvarint(page_count as u64);
    for page in 0..page_count {
        let start = page * PAGE_SIZE;
        let end = (start + PAGE_SIZE).min(body.len());
        let slice = &body[start.min(body.len())..end];
        writer.write_uvarint(slice.len() as u64);
        writer.write_u32_le(crc32(slice));
    }
    writer.write_bytes(&body);

    report.bytes = writer.len();
    Ok(EncodedClip {
        bytes: writer.into_inner(),
        report,
    })
}

/// The flag word for a clip.
pub const fn flags_of(clip: &SourceClip) -> u16 {
    let mut flags = 0u16;
    if clip.looped {
        flags |= FLAG_LOOPED;
    }
    if matches!(clip.additive, AdditiveMode::Additive) {
        flags |= FLAG_ADDITIVE;
    }
    match clip.root_motion {
        RootMotionMode::None => {}
        RootMotionMode::Extract => flags |= FLAG_ROOT_EXTRACT,
        RootMotionMode::Ignore => flags |= FLAG_ROOT_IGNORE,
    }
    flags
}

/// A planned segment: which keys it covers and how wide their codes are.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SegmentPlan {
    pub(crate) first_key: usize,
    pub(crate) key_count: usize,
    pub(crate) width: u8,
}

impl SegmentPlan {
    pub(crate) fn bits_per_key(self, kind: ChannelKind) -> usize {
        if kind.is_vector() {
            3 * usize::from(self.width)
        } else {
            3 + 3 * usize::from(self.width)
        }
    }

    pub(crate) fn payload_bytes(self, kind: ChannelKind) -> usize {
        (self.key_count * self.bits_per_key(kind)).div_ceil(8)
    }
}

/// What a channel will store.
pub(crate) enum Prepared {
    ConstantVector(Vec3),
    ConstantRotation(Quat),
    Vector {
        keys: Vec<Vec3Key>,
        bounds: VectorBounds,
        segments: Vec<SegmentPlan>,
        segment_len: u16,
        measured: f32,
    },
    Rotation {
        keys: Vec<QuatKey>,
        segments: Vec<SegmentPlan>,
        segment_len: u16,
        measured: f32,
    },
}

fn encode_track(
    track: &SourceTrack,
    clip: &SourceClip,
    options: &EncodeOptions,
    writer: &mut ByteWriter,
) -> AnimResult<TrackReport> {
    let tier = options.tier;
    let kind = track.kind();
    let joint = track.joint();
    let budget = tier.error_budget(kind);
    let tolerance = tier.reduction_tolerance(kind);
    let prepared = match track {
        SourceTrack::Translation { keys, .. } | SourceTrack::Scale { keys, .. } => {
            prepare_vector(keys, kind, clip, options, budget, tolerance)?
        }
        SourceTrack::Rotation { keys, .. } => {
            prepare_rotation(keys, clip, options, budget, tolerance)?
        }
    };
    let (constant, keys_after, segments, max_error) = match &prepared {
        Prepared::ConstantVector(_) | Prepared::ConstantRotation(_) => {
            (true, 1usize, 0usize, 0.0f32)
        }
        Prepared::Vector {
            keys,
            segments,
            measured,
            ..
        } => (false, keys.len(), segments.len(), *measured),
        Prepared::Rotation {
            keys,
            segments,
            measured,
            ..
        } => (false, keys.len(), segments.len(), *measured),
    };
    if !constant && options.enforce_budget && max_error > budget {
        return Err(budget_error(kind, budget, max_error));
    }
    let (time_mode, segment_reports) = write_track(writer, kind, joint, &prepared)?;
    Ok(TrackReport {
        joint,
        kind,
        keys_before: track.key_count(),
        keys_after,
        constant,
        bytes: 0,
        max_error,
        segments,
        time_mode,
        segment_reports,
    })
}

fn budget_error(kind: ChannelKind, budget: f32, measured: f32) -> AnimError {
    let (limit, actual, unit) = if kind == ChannelKind::Rotation {
        (
            (budget * 1e6).round() as u64,
            (measured * 1e6).round() as u64,
            "rotation error (microradians)",
        )
    } else {
        (
            (budget * 1e6).round() as u64,
            (measured * 1e6).round() as u64,
            "vector error (microunits)",
        )
    };
    AnimError::BudgetExceeded {
        limit,
        actual,
        unit,
    }
}

fn prepare_vector(
    source: &[Vec3Key],
    kind: ChannelKind,
    clip: &SourceClip,
    options: &EncodeOptions,
    budget: f32,
    tolerance: f32,
) -> AnimResult<Prepared> {
    let bounds = VectorBounds::fit(source.iter().map(|key| &key.value));
    if !bounds.is_finite() {
        return Err(AnimError::malformed("channel bounds are not finite"));
    }
    let cyclic = curve_is_cyclic(
        source[0].tick,
        source[source.len() - 1].tick,
        clip.duration,
        clip.looped,
    );
    let spread = bounds
        .range()
        .iter()
        .fold(0.0f32, |acc, range| acc.max(*range));
    if spread <= tolerance {
        let midpoint = Vec3::new(
            bounds.min()[0] + bounds.range()[0] * 0.5,
            bounds.min()[1] + bounds.range()[1] * 0.5,
            bounds.min()[2] + bounds.range()[2] * 0.5,
        );
        return Ok(Prepared::ConstantVector(midpoint));
    }
    let ticks: Vec<Tick> = source.iter().map(|key| key.tick).collect();
    let measure_ticks = measurement_ticks(&ticks, cyclic, clip.duration);
    let mut best_passing: Option<Prepared> = None;
    let mut best_over: Option<Prepared> = None;
    for scale in REDUCTION_TOLERANCE_SCALES {
        let local_tolerance = (tolerance * scale).min(budget * 0.9);
        let reduction = reduce_vec3(source, cyclic, clip.duration, local_tolerance);
        if reduction.keys.len() == 1 {
            keep_cheaper(
                &mut best_passing,
                &mut best_over,
                Prepared::ConstantVector(reduction.keys[0].value),
                budget,
                kind,
            );
            continue;
        }
        let mut candidates: Vec<Vec<Vec3Key>> = vec![reduction.keys.clone()];
        if let Some(uniform) = resample_uniform_vec3(&reduction.keys, clip.duration, cyclic) {
            candidates.push(uniform);
        }
        for keys in candidates {
            let Some(plan) = search_vector_plan(
                &keys,
                source,
                bounds,
                &measure_ticks,
                cyclic,
                clip.duration,
                budget,
                kind,
            ) else {
                continue;
            };
            keep_cheaper(&mut best_passing, &mut best_over, plan, budget, kind);
        }
    }
    finish_channel(best_passing, best_over, options, kind, budget)
}

/// Records `prepared` in the cheap-passing / cheap-any slots.
fn keep_cheaper(
    passing: &mut Option<Prepared>,
    over: &mut Option<Prepared>,
    prepared: Prepared,
    budget: f32,
    kind: ChannelKind,
) {
    let cost = prepared_cost(&prepared, kind);
    let measured = prepared_measured(&prepared);
    let slot = if measured <= budget { passing } else { over };
    if slot
        .as_ref()
        .is_none_or(|current| cost < prepared_cost(current, kind))
    {
        *slot = Some(prepared);
    }
}

/// Turns the two candidate slots into a channel result.
fn finish_channel(
    passing: Option<Prepared>,
    over: Option<Prepared>,
    options: &EncodeOptions,
    kind: ChannelKind,
    budget: f32,
) -> AnimResult<Prepared> {
    match (passing, over) {
        (Some(prepared), _) => Ok(prepared),
        (None, Some(prepared)) if !options.enforce_budget => Ok(prepared),
        (None, Some(prepared)) => Err(budget_error(kind, budget, prepared_measured(&prepared))),
        (None, None) => Err(AnimError::malformed("channel cannot be quantized")),
    }
}

/// Measured worst error of a prepared channel.
fn prepared_measured(prepared: &Prepared) -> f32 {
    match prepared {
        Prepared::ConstantVector(_) | Prepared::ConstantRotation(_) => 0.0,
        Prepared::Vector { measured, .. } | Prepared::Rotation { measured, .. } => *measured,
    }
}

/// Exact serialized cost of a prepared channel, used to pick the cheapest of
/// several reduction tolerances.
fn prepared_cost(prepared: &Prepared, kind: ChannelKind) -> usize {
    match prepared {
        Prepared::ConstantVector(_) => 13,
        Prepared::ConstantRotation(_) => 8,
        Prepared::Vector { keys, segments, .. } => vector_cost(keys, segments, kind),
        Prepared::Rotation { keys, segments, .. } => rotation_cost(keys, segments),
    }
}

fn prepare_rotation(
    source: &[QuatKey],
    clip: &SourceClip,
    options: &EncodeOptions,
    budget: f32,
    tolerance: f32,
) -> AnimResult<Prepared> {
    let normalized: Vec<QuatKey> = source
        .iter()
        .map(|key| QuatKey::new(key.tick, crate::quantize::canonicalize(key.value)))
        .collect();
    let cyclic = curve_is_cyclic(
        normalized[0].tick,
        normalized[normalized.len() - 1].tick,
        clip.duration,
        clip.looped,
    );
    let first = normalized[0].value;
    let spread = normalized
        .iter()
        .map(|key| crate::quantize::angle_between(first, key.value))
        .fold(0.0f32, f32::max);
    if spread <= tolerance {
        return Ok(Prepared::ConstantRotation(first));
    }
    let ticks: Vec<Tick> = normalized.iter().map(|key| key.tick).collect();
    let measure_ticks = measurement_ticks(&ticks, cyclic, clip.duration);
    let mut best_passing: Option<Prepared> = None;
    let mut best_over: Option<Prepared> = None;
    for scale in REDUCTION_TOLERANCE_SCALES {
        let local_tolerance = (tolerance * scale).min(budget * 0.9);
        let reduction = reduce_quat(&normalized, cyclic, clip.duration, local_tolerance);
        if reduction.keys.len() == 1 {
            keep_cheaper(
                &mut best_passing,
                &mut best_over,
                Prepared::ConstantRotation(reduction.keys[0].value),
                budget,
                ChannelKind::Rotation,
            );
            continue;
        }
        let mut candidates: Vec<Vec<QuatKey>> = vec![reduction.keys.clone()];
        if let Some(uniform) = resample_uniform_quat(&reduction.keys, clip.duration, cyclic) {
            candidates.push(uniform);
        }
        for keys in candidates {
            let Some(plan) = search_rotation_plan(
                &keys,
                &normalized,
                &measure_ticks,
                cyclic,
                clip.duration,
                budget,
            ) else {
                continue;
            };
            keep_cheaper(
                &mut best_passing,
                &mut best_over,
                plan,
                budget,
                ChannelKind::Rotation,
            );
        }
    }
    finish_channel(
        best_passing,
        best_over,
        options,
        ChannelKind::Rotation,
        budget,
    )
}

fn uvarint_len(mut value: u64) -> usize {
    let mut len = 1;
    while value >= 0x80 {
        value >>= 7;
        len += 1;
    }
    len
}

fn write_track(
    writer: &mut ByteWriter,
    kind: ChannelKind,
    joint: u16,
    prepared: &Prepared,
) -> AnimResult<(TimeMode, Vec<SegmentReport>)> {
    writer.write_u8(kind.code());
    writer.write_uvarint(u64::from(joint));
    match prepared {
        Prepared::ConstantVector(value) => {
            writer.write_uvarint(1);
            for component in [value.x, value.y, value.z] {
                writer.write_f32_le(component);
            }
            Ok((TimeMode::Deltas, Vec::new()))
        }
        Prepared::ConstantRotation(value) => {
            writer.write_uvarint(1);
            let packed = pack_quat(*value, crate::format::CONSTANT_ROTATION_WIDTH);
            let symbol = packed.largest | (u8::from(packed.sign) << 2);
            writer.write_u8(symbol);
            for code in packed.codes {
                writer.write_u16_le(code as u16);
            }
            Ok((TimeMode::Deltas, Vec::new()))
        }
        Prepared::Vector {
            keys,
            bounds,
            segments,
            segment_len,
            ..
        } => {
            writer.write_uvarint(keys.len() as u64);
            let time_mode = write_time(writer, keys.iter().map(|key| key.tick));
            writer.write_u8(*segment_len as u8);
            for component in bounds.min() {
                writer.write_f32_le(component);
            }
            for component in bounds.range() {
                writer.write_f32_le(component);
            }
            let mut reports = Vec::with_capacity(segments.len());
            for segment in segments {
                let (codec, payload) = vector_segment_payload(*bounds, keys, *segment);
                let written = write_segment(writer, *segment, codec, &payload);
                reports.push(SegmentReport {
                    keys: segment.key_count,
                    width: segment.width,
                    codec,
                    bytes: written,
                });
            }
            Ok((time_mode, reports))
        }
        Prepared::Rotation {
            keys,
            segments,
            segment_len,
            ..
        } => {
            writer.write_uvarint(keys.len() as u64);
            let time_mode = write_time(writer, keys.iter().map(|key| key.tick));
            writer.write_u8(*segment_len as u8);
            let mut reports = Vec::with_capacity(segments.len());
            for segment in segments {
                let (codec, payload) = rotation_segment_payload(keys, *segment);
                let written = write_segment(writer, *segment, codec, &payload);
                reports.push(SegmentReport {
                    keys: segment.key_count,
                    width: segment.width,
                    codec,
                    bytes: written,
                });
            }
            Ok((time_mode, reports))
        }
    }
}

/// Writes one segment header byte and its payload, returning bytes written.
fn write_segment(
    writer: &mut ByteWriter,
    segment: SegmentPlan,
    codec: CodecMode,
    payload: &[u8],
) -> usize {
    writer.write_u8(segment.width | (codec.code() << SEGMENT_CODEC_SHIFT));
    if codec.is_coded() {
        writer.write_uvarint(payload.len() as u64);
        writer.write_bytes(payload);
        1 + uvarint_len(payload.len() as u64) + payload.len()
    } else {
        writer.write_bytes(payload);
        1 + payload.len()
    }
}

/// Writes the tick run of a channel: the first tick, the first delta, then
/// delta-of-delta zigzag varints.
///
/// Reduced keys are irregularly spaced, so a second-order delta collapses most
/// of the timeline to one byte per key.
fn write_key_ticks<I>(writer: &mut ByteWriter, ticks: I)
where
    I: IntoIterator<Item = Tick>,
{
    let list: Vec<Tick> = ticks.into_iter().collect();
    let Some(first) = list.first() else {
        return;
    };
    writer.write_uvarint(first.raw() as u64);
    let Some(second) = list.get(1) else {
        return;
    };
    let mut delta = second.raw() - first.raw();
    writer.write_uvarint(delta as u64);
    for pair in list.windows(2).skip(1) {
        let next = pair[1].raw() - pair[0].raw();
        writer.write_svarint(next - delta);
        delta = next;
    }
}

/// Exact byte cost of [`write_key_ticks`] for a tick run.
fn ticks_bytes<I>(ticks: I) -> usize
where
    I: IntoIterator<Item = Tick>,
{
    let list: Vec<Tick> = ticks.into_iter().collect();
    let Some(first) = list.first() else {
        return 0;
    };
    let mut cost = uvarint_len(first.raw() as u64);
    let Some(second) = list.get(1) else {
        return cost;
    };
    let mut delta = second.raw() - first.raw();
    cost += uvarint_len(delta as u64);
    for pair in list.windows(2).skip(1) {
        let next = pair[1].raw() - pair[0].raw();
        cost += uvarint_len(zigzag(next - delta));
        delta = next;
    }
    cost
}

/// Writes the key times of a channel and reports the mode it chose.
///
/// A channel whose reduced keys sit on an exact arithmetic grid stores two
/// numbers instead of a delta stream; everything else keeps the second-order
/// delta run, which is the cheaper option for irregular spacing.
fn write_time<I>(writer: &mut ByteWriter, ticks: I) -> TimeMode
where
    I: IntoIterator<Item = Tick>,
{
    let list: Vec<Tick> = ticks.into_iter().collect();
    match uniform_plan(&list) {
        Some((first, step)) => {
            writer.write_u8(TimeMode::Uniform.code());
            writer.write_uvarint(first as u64);
            writer.write_uvarint(step as u64);
            TimeMode::Uniform
        }
        None => {
            writer.write_u8(TimeMode::Deltas.code());
            write_key_ticks(writer, list);
            TimeMode::Deltas
        }
    }
}

/// Exact byte cost of [`write_time`].
pub(crate) fn time_bytes<I>(ticks: I) -> usize
where
    I: IntoIterator<Item = Tick>,
{
    let list: Vec<Tick> = ticks.into_iter().collect();
    match uniform_plan(&list) {
        Some((first, step)) => 1 + uvarint_len(first as u64) + uvarint_len(step as u64),
        None => 1 + ticks_bytes(list),
    }
}

/// Returns `(first, step)` when every tick is `first + index * step`.
fn uniform_plan(ticks: &[Tick]) -> Option<(i64, i64)> {
    let first = ticks.first()?.raw();
    if first < 0 {
        return None;
    }
    let step = ticks.get(1)?.raw() - first;
    if step <= 0 {
        return None;
    }
    for (index, tick) in ticks.iter().enumerate() {
        if tick.raw() != first + step * index as i64 {
            return None;
        }
    }
    Some((first, step))
}

/// Builds an equally spaced tick grid covering `keys`' span with `count` keys.
///
/// Returns `None` when the span cannot be split evenly, or when the last grid
/// tick would leave the clip (cyclic curves always need room to wrap).
fn uniform_grid(
    count: usize,
    first: Tick,
    last: Tick,
    duration: Tick,
    cyclic: bool,
) -> Option<Vec<Tick>> {
    if count < 2 {
        return None;
    }
    let step = (last.raw() - first.raw()) / (count as i64 - 1);
    if step <= 0 {
        return None;
    }
    let snapped_last = first.raw() + step * (count as i64 - 1);
    if snapped_last > duration.raw() || (cyclic && snapped_last >= duration.raw()) {
        return None;
    }
    Some(
        (0..count as i64)
            .map(|index| Tick::new(first.raw() + step * index))
            .collect(),
    )
}

/// Resamples a reduced vector curve onto an equally spaced grid.
///
/// The time stream then costs a handful of bytes instead of one varint per key,
/// and the resampling error is measured against the source like every other
/// error, so a grid that loses too much detail is simply rejected.
fn resample_uniform_vec3(keys: &[Vec3Key], duration: Tick, cyclic: bool) -> Option<Vec<Vec3Key>> {
    let grid = uniform_grid(
        keys.len(),
        keys[0].tick,
        keys[keys.len() - 1].tick,
        duration,
        cyclic,
    )?;
    Some(
        grid.into_iter()
            .map(|tick| Vec3Key::new(tick, vec3_source_at(keys, tick, cyclic, duration)))
            .collect(),
    )
}

/// Resamples a reduced rotation curve onto an equally spaced grid.
fn resample_uniform_quat(keys: &[QuatKey], duration: Tick, cyclic: bool) -> Option<Vec<QuatKey>> {
    let grid = uniform_grid(
        keys.len(),
        keys[0].tick,
        keys[keys.len() - 1].tick,
        duration,
        cyclic,
    )?;
    Some(
        grid.into_iter()
            .map(|tick| QuatKey::new(tick, quat_source_at(keys, tick, cyclic, duration)))
            .collect(),
    )
}

fn zigzag(value: i64) -> u64 {
    ((value << 1) ^ (value >> 63)) as u64
}

/// Packs or entropy codes one vector segment, keeping whichever is smaller.
fn vector_segment_payload(
    bounds: VectorBounds,
    keys: &[Vec3Key],
    segment: SegmentPlan,
) -> (CodecMode, Vec<u8>) {
    let mut bits = BitWriter::new();
    let width = u32::from(segment.width);
    let mut records = Vec::with_capacity(segment.key_count);
    for key in &keys[segment.first_key..segment.first_key + segment.key_count] {
        let codes = bounds.quantize(key.value, segment.width);
        for code in codes {
            bits.write_bits(code, width);
        }
        records.push([codes[0], codes[1], codes[2], 0, 0]);
    }
    let (widths, count) = codec_field_widths(ChannelKind::Translation, segment.width);
    choose_codec(bits.finish(), &records, &widths[..count])
}

/// Rotation counterpart of [`vector_segment_payload`].
fn rotation_segment_payload(keys: &[QuatKey], segment: SegmentPlan) -> (CodecMode, Vec<u8>) {
    let mut bits = BitWriter::new();
    let width = u32::from(segment.width);
    let mut records = Vec::with_capacity(segment.key_count);
    for key in &keys[segment.first_key..segment.first_key + segment.key_count] {
        let packed = pack_quat(key.value, segment.width);
        bits.write_bits(u32::from(packed.largest), 2);
        bits.write_bits(u32::from(packed.sign), 1);
        for code in packed.codes {
            bits.write_bits(code, width);
        }
        records.push([
            u32::from(packed.largest),
            u32::from(packed.sign),
            packed.codes[0],
            packed.codes[1],
            packed.codes[2],
        ]);
    }
    let (widths, count) = codec_field_widths(ChannelKind::Rotation, segment.width);
    choose_codec(bits.finish(), &records, &widths[..count])
}

/// Picks the smallest of the packed, range-coded and delta-coded payloads.
///
/// Ties prefer the packed payload so a stream keeps random access whenever the
/// coder wins nothing.
fn choose_codec(
    packed: Vec<u8>,
    records: &[[u32; arith::MAX_FIELDS]],
    field_widths: &[u8],
) -> (CodecMode, Vec<u8>) {
    let mut best = (CodecMode::Raw, packed);
    let mut best_len = best.1.len();
    for mode in [
        CodecMode::AdaptiveAbsolute,
        CodecMode::AdaptiveDelta,
        CodecMode::AdaptiveDelta2,
    ] {
        let coded = arith::encode_fields(records, field_widths, mode.delta_order());
        let cost = uvarint_len(coded.len() as u64) + coded.len();
        if cost < best_len {
            best_len = cost;
            best = (mode, coded);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::HEADER_LEN;
    use crate::model::Vec3Key;
    use prism_math::ops;

    fn track(count: usize) -> SourceTrack {
        let keys = (0..count)
            .map(|index| {
                Vec3Key::new(
                    Tick::new(index as i64 * 10_000),
                    Vec3::new(index as f32 * 0.01, 0.0, 0.0),
                )
            })
            .collect();
        SourceTrack::Translation { joint: 0, keys }
    }

    fn clip(tracks: Vec<SourceTrack>, duration: Tick) -> SourceClip {
        SourceClip::new(duration, 4, tracks).unwrap()
    }

    #[test]
    fn straight_translation_folds_to_two_keys() {
        let source = clip(vec![track(20)], Tick::new(200_000));
        let encoded = encode(&source, QualityTier::Q1).unwrap();
        assert_eq!(encoded.report.tracks, 1);
        assert!(!encoded.report.per_track[0].constant);
        assert_eq!(encoded.report.per_track[0].keys_after, 2);
        assert!(encoded.report.within_budget());
    }

    #[test]
    fn encoding_is_deterministic() {
        let source = clip(vec![track(30)], Tick::new(300_000));
        let first = encode(&source, QualityTier::Q1).unwrap();
        let second = encode(&source, QualityTier::Q1).unwrap();
        assert_eq!(first.bytes, second.bytes);
        assert_eq!(first.report, second.report);
    }

    #[test]
    fn header_declares_the_format() {
        let source = clip(vec![track(2)], Tick::new(100_000));
        let bytes = encode(&source, QualityTier::Q0).unwrap().bytes;
        assert_eq!(&bytes[..6], &MAGIC);
        assert!(bytes.len() > HEADER_LEN);
        assert_eq!(u16::from_le_bytes([bytes[6], bytes[7]]), FORMAT_VERSION);
    }

    #[test]
    fn channel_order_is_normalised() {
        let mut a = track(6);
        let mut b = track(6);
        if let SourceTrack::Translation { joint, .. } = &mut a {
            *joint = 2;
        }
        if let SourceTrack::Translation { joint, .. } = &mut b {
            *joint = 1;
        }
        let forward = encode(
            &clip(vec![a.clone(), b.clone()], Tick::new(60_000)),
            QualityTier::Q1,
        )
        .unwrap();
        let backward = encode(&clip(vec![b, a], Tick::new(60_000)), QualityTier::Q1).unwrap();
        assert_eq!(forward.bytes, backward.bytes);
        assert_eq!(forward.report.per_track[0].joint, 1);
    }

    #[test]
    fn constant_channel_is_folded() {
        let keys = (0..8)
            .map(|index| Vec3Key::new(Tick::new(index * 1000), Vec3::new(0.5, 0.25, 0.125)))
            .collect();
        let source = clip(
            vec![SourceTrack::Translation { joint: 0, keys }],
            Tick::new(8000),
        );
        let encoded = encode(&source, QualityTier::Q1).unwrap();
        assert!(encoded.report.per_track[0].constant);
        assert_eq!(encoded.report.per_track[0].keys_after, 1);
        assert_eq!(encoded.report.per_track[0].segments, 0);
    }

    #[test]
    fn tight_tiers_use_more_bits_than_loose_ones() {
        let keys = (0..40)
            .map(|index| {
                Vec3Key::new(
                    Tick::new(index * 5000),
                    Vec3::new(ops::sin(index as f32 * 0.41) * 0.1, 0.0, 0.0),
                )
            })
            .collect();
        let source = clip(
            vec![SourceTrack::Translation { joint: 0, keys }],
            Tick::new(200_000),
        );
        let q0 = encode(&source, QualityTier::Q0).unwrap();
        let q2 = encode(&source, QualityTier::Q2).unwrap();
        assert!(q0.report.bytes >= q2.report.bytes);
        assert!(q0.report.max_translation_error <= QualityTier::Q0.max_translation());
        assert!(q2.report.max_translation_error <= QualityTier::Q2.max_translation());
        assert!(q0.report.within_budget());
        assert!(q2.report.within_budget());
    }

    #[test]
    fn ratio_helpers_are_consistent() {
        let source = clip(vec![track(10)], Tick::new(100_000));
        let report = encode(&source, QualityTier::Q1).unwrap().report;
        assert!(report.compression_ratio() > 0.0);
        assert!(report.key_ratio() <= 1.0);
    }
}
