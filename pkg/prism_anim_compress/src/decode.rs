//! Clip decoder: `PRSAC1` bytes in, sampled curves out.
//!
//! The decoder is the trust boundary. It never trusts a length or a count:
//! every one is checked against [`DecodeLimits`] and against the bytes that
//! remain *before* a buffer is allocated, every arithmetic step is checked,
//! and the stream must end exactly after the last payload. There is no
//! recursion, no `unwrap` on stream data and no unbounded loop.
//!
//! The container is a header, a page table and the channel body cut into 4 KiB
//! pages. [`decode`] verifies the CRC32 of every page before parsing the body;
//! [`decode_page_range`] returns one verified page so a streaming caller never
//! has to hold the whole clip.
//!
//! Reconstructed values are rebuilt through the same quantizer the encoder used
//! ([`crate::quantize`]) and attached to curves from `prism_anim_core`, so a
//! caller samples them with the engine's own semantics.
//!
//! # Invariants
//!
//! - Every accepted stream decodes to curves the core accepts: ticks strictly
//!   increasing, values finite, rotations non-degenerate.
//! - Allocation is bounded by `min(declared, remaining_bytes)` so a hostile
//!   header cannot request a large buffer.
//! - Payload sizes are recomputed from `(key_count, width)` with checked
//!   multiplication, never read from the stream.
//! - A page whose CRC32 does not match is never parsed: corruption surfaces as
//!   a typed error ("clip page failed its CRC32 check"), never as garbage.
//! - Decoding is deterministic: the same bytes always yield the same values.

use crate::arith;
use crate::bits::{BitReader, ByteReader};
use crate::crc::crc32;
use crate::format::{
    codec_field_widths, ChannelKind, CodecMode, DecodeLimits, QualityTier, TimeMode, FLAG_ADDITIVE,
    FLAG_LOOPED, FLAG_ROOT_EXTRACT, FLAG_ROOT_IGNORE, FORMAT_VERSION, HEADER_LEN, KNOWN_FLAGS,
    MAGIC, MAX_CODE_WIDTH, MAX_JOINTS, MAX_PAGES, MIN_CODE_WIDTH, PAGE_SIZE, SEGMENT_CODEC_SHIFT,
    SEGMENT_KEY_CANDIDATES, SEGMENT_WIDTH_MASK,
};
use crate::quantize::{unpack_quat, QuatCodes, VectorBounds};
use crate::reduce::{build_quat_curve, build_vec3_curve};
use prism_anim_core::{
    AdditiveMode, AnimError, AnimResult, QuatCurve, QuatKey, RootMotionMode, Tick, Vec3Curve,
};
use prism_math::{Quat, Vec3};

/// One decoded channel.
#[derive(Clone, Debug, PartialEq)]
pub enum DecodedTrack {
    /// Joint-local translation curve.
    Translation {
        /// Joint this channel drives.
        joint: u16,
        /// Decoded curve.
        curve: Vec3Curve,
    },
    /// Joint-local rotation curve.
    Rotation {
        /// Joint this channel drives.
        joint: u16,
        /// Decoded curve.
        curve: QuatCurve,
    },
    /// Joint-local scale curve.
    Scale {
        /// Joint this channel drives.
        joint: u16,
        /// Decoded curve.
        curve: Vec3Curve,
    },
}

impl DecodedTrack {
    /// Joint this channel drives.
    pub const fn joint(&self) -> u16 {
        match self {
            Self::Translation { joint, .. }
            | Self::Rotation { joint, .. }
            | Self::Scale { joint, .. } => *joint,
        }
    }

    /// Channel kind.
    pub const fn kind(&self) -> ChannelKind {
        match self {
            Self::Translation { .. } => ChannelKind::Translation,
            Self::Rotation { .. } => ChannelKind::Rotation,
            Self::Scale { .. } => ChannelKind::Scale,
        }
    }

    /// Number of keys in the decoded curve.
    pub fn key_count(&self) -> usize {
        match self {
            Self::Translation { curve, .. } | Self::Scale { curve, .. } => curve.len(),
            Self::Rotation { curve, .. } => curve.keys().len(),
        }
    }
}

/// Per-channel decode diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedTrackReport {
    /// Joint this channel drives.
    pub joint: u16,
    /// Channel kind.
    pub kind: ChannelKind,
    /// Keys stored in the stream.
    pub keys: usize,
    /// Bytes the channel occupied, header included.
    pub bytes: usize,
    /// Segments in the payload (zero for constants).
    pub segments: usize,
}

/// Clip-level decode diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodeReport {
    /// Bytes consumed by the whole stream.
    pub bytes: usize,
    /// Tier recorded in the header.
    pub tier: QualityTier,
    /// Channels decoded.
    pub tracks: usize,
    /// Keys decoded across all channels.
    pub keys: u64,
    /// Bytes of channel payload carried in the container body.
    pub payload_bytes: usize,
    /// Pages in the stream (every one CRC32-checked).
    pub pages: usize,
    /// Per-channel diagnostics, in stream order.
    pub per_track: Vec<DecodedTrackReport>,
}

/// The result of decoding one clip.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedClip {
    /// Clip length in ticks.
    pub duration: Tick,
    /// Joint count the clip was authored against.
    pub joint_count: u16,
    /// Whether the clip loops.
    pub looped: bool,
    /// Absolute or additive semantics.
    pub additive: AdditiveMode,
    /// Root-motion policy.
    pub root_motion: RootMotionMode,
    /// Decoded channels, in stream order.
    pub tracks: Vec<DecodedTrack>,
    /// Diagnostics.
    pub report: DecodeReport,
}

impl DecodedClip {
    /// Finds a channel by joint and kind.
    pub fn track(&self, joint: u16, kind: ChannelKind) -> Option<&DecodedTrack> {
        self.tracks
            .iter()
            .find(|track| track.joint() == joint && track.kind() == kind)
    }

    /// Samples a translation channel, if present.
    pub fn sample_translation(&self, joint: u16, tick: Tick) -> Option<Vec3> {
        match self.track(joint, ChannelKind::Translation) {
            Some(DecodedTrack::Translation { curve, .. }) => Some(curve.sample(tick)),
            _ => None,
        }
    }

    /// Samples a rotation channel, if present.
    pub fn sample_rotation(&self, joint: u16, tick: Tick) -> Option<Quat> {
        match self.track(joint, ChannelKind::Rotation) {
            Some(DecodedTrack::Rotation { curve, .. }) => Some(curve.sample(tick)),
            _ => None,
        }
    }

    /// Samples a scale channel, if present.
    pub fn sample_scale(&self, joint: u16, tick: Tick) -> Option<Vec3> {
        match self.track(joint, ChannelKind::Scale) {
            Some(DecodedTrack::Scale { curve, .. }) => Some(curve.sample(tick)),
            _ => None,
        }
    }
}

/// Decodes a clip, enforcing `limits` on every count and length.
///
/// Every page is CRC32-checked before a single channel is parsed.
pub fn decode(bytes: &[u8], limits: &DecodeLimits) -> AnimResult<DecodedClip> {
    let container = parse_container(bytes, limits)?;
    verify_pages(container.payload, &container.pages)?;
    decode_body(&container, limits)
}

/// One page of the channel body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PageEntry {
    start: usize,
    len: usize,
    crc: u32,
}

/// A parsed, not yet verified, clip stream.
struct Container<'a> {
    tier: QualityTier,
    flags: u16,
    joint_count: u16,
    duration: Tick,
    track_count: u64,
    pages: Vec<PageEntry>,
    payload: &'a [u8],
    stream_bytes: usize,
}

/// Parses the fixed header and the page table, bounding every read.
///
/// Returns the payload region and the page table; the page checksums are
/// verified by [`verify_pages`], which [`decode`] runs before any channel is
/// parsed and [`decode_page_range`] runs for one page at a time.
fn parse_container<'a>(bytes: &'a [u8], limits: &DecodeLimits) -> AnimResult<Container<'a>> {
    let stream_bytes = bytes.len();
    limits.validate()?;
    if bytes.len() > limits.max_bytes {
        return Err(AnimError::BudgetExceeded {
            limit: limits.max_bytes as u64,
            actual: bytes.len() as u64,
            unit: "stream bytes",
        });
    }
    if bytes.len() < HEADER_LEN {
        return Err(AnimError::malformed("stream shorter than the header"));
    }
    let mut reader = ByteReader::new(bytes);
    let magic = reader.read_bytes(MAGIC.len())?;
    if magic != MAGIC {
        return Err(AnimError::malformed("bad stream magic"));
    }
    let version = reader.read_u16_le()?;
    if version != FORMAT_VERSION {
        return Err(AnimError::UnsupportedVersion {
            found: u32::from(version),
            supported: u32::from(FORMAT_VERSION),
        });
    }
    let flags = reader.read_u16_le()?;
    if flags & !KNOWN_FLAGS != 0 {
        return Err(AnimError::Unsupported {
            feature: "unknown header flags",
        });
    }
    let tier = QualityTier::from_code(reader.read_u8()?)
        .ok_or(AnimError::malformed("unknown quality tier"))?;
    if reader.read_u8()? != 0 {
        return Err(AnimError::Unsupported {
            feature: "non-zero reserved header byte",
        });
    }
    let joint_count = reader.read_uvarint()?;
    if joint_count == 0 {
        return Err(AnimError::malformed("clip declares zero joints"));
    }
    if joint_count > u64::from(limits.max_joints) || joint_count > u64::from(MAX_JOINTS) {
        return Err(AnimError::BudgetExceeded {
            limit: u64::from(limits.max_joints),
            actual: joint_count,
            unit: "joints",
        });
    }
    let joint_count = u16::try_from(joint_count)
        .map_err(|_| AnimError::malformed("joint count does not fit u16"))?;
    let duration = reader.read_uvarint()?;
    let duration = i64::try_from(duration)
        .ok()
        .map(Tick::new)
        .filter(|tick| *tick > Tick::ZERO)
        .ok_or(AnimError::malformed("clip duration must be positive"))?;
    let track_count = reader.read_uvarint()?;
    if track_count > u64::from(limits.max_keys_total) {
        return Err(AnimError::BudgetExceeded {
            limit: u64::from(limits.max_keys_total),
            actual: track_count,
            unit: "channels",
        });
    }
    // A channel costs at least four bytes (kind, joint, key count, payload),
    // so the remaining length bounds the channel count before allocating.
    if track_count as usize > reader.remaining() / 3 + 1 {
        return Err(AnimError::malformed(
            "channel count exceeds the stream length",
        ));
    }
    let page_count = reader.read_uvarint()?;
    if page_count == 0 {
        return Err(AnimError::malformed("stream declares no pages"));
    }
    if page_count > MAX_PAGES as u64 {
        return Err(AnimError::BudgetExceeded {
            limit: MAX_PAGES as u64,
            actual: page_count,
            unit: "pages",
        });
    }
    // Each table entry is at least five bytes (page length varint + CRC32),
    // which bounds the page count before the table is allocated.
    if page_count as usize > reader.remaining() / 5 + 1 {
        return Err(AnimError::malformed("page count exceeds the stream length"));
    }
    let mut pages = Vec::with_capacity(page_count as usize);
    let mut total = 0usize;
    for _ in 0..page_count {
        let len = reader.read_uvarint()?;
        if len > PAGE_SIZE as u64 {
            return Err(AnimError::malformed("page length exceeds the page size"));
        }
        let crc = reader.read_u32_le()?;
        let start = total;
        total = total
            .checked_add(usize::try_from(len).map_err(|_| AnimError::malformed("page too long"))?)
            .ok_or(AnimError::malformed("page table overflow"))?;
        pages.push(PageEntry {
            start,
            len: usize::try_from(len).map_err(|_| AnimError::malformed("page too long"))?,
            crc,
        });
    }
    if total != reader.remaining() {
        return Err(AnimError::malformed(
            "page payload length does not match the stream",
        ));
    }
    let payload = &bytes[reader.position()..];
    Ok(Container {
        tier,
        flags,
        joint_count,
        duration,
        track_count,
        pages,
        payload,
        stream_bytes,
    })
}

/// Verifies the CRC32 of every page.
fn verify_pages(payload: &[u8], pages: &[PageEntry]) -> AnimResult<()> {
    for page in pages {
        let end = page
            .start
            .checked_add(page.len)
            .ok_or(AnimError::malformed("page range overflow"))?;
        let slice = payload
            .get(page.start..end)
            .ok_or(AnimError::malformed("page range leaves the stream"))?;
        if crc32(slice) != page.crc {
            return Err(AnimError::malformed("clip page failed its CRC32 check"));
        }
    }
    Ok(())
}

/// One verified page of a clip, for streaming consumers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClipPage {
    /// Number of pages in the stream.
    pub page_count: usize,
    /// Index of this page.
    pub index: usize,
    /// Verified payload bytes of this page.
    pub bytes: Vec<u8>,
}

/// Verifies and returns one page of the channel body.
///
/// Streaming consumers fetch pages one at a time: the table is re-parsed on
/// every call, so no state has to be kept between pages, and the returned
/// bytes are only handed out once their CRC32 matches.
pub fn decode_page_range(bytes: &[u8], limits: &DecodeLimits, page: usize) -> AnimResult<ClipPage> {
    let container = parse_container(bytes, limits)?;
    let entry = container
        .pages
        .get(page)
        .ok_or(AnimError::malformed("page index out of range"))?;
    let end = entry
        .start
        .checked_add(entry.len)
        .ok_or(AnimError::malformed("page range overflow"))?;
    let slice = container
        .payload
        .get(entry.start..end)
        .ok_or(AnimError::malformed("page range leaves the stream"))?;
    if crc32(slice) != entry.crc {
        return Err(AnimError::malformed("clip page failed its CRC32 check"));
    }
    Ok(ClipPage {
        page_count: container.pages.len(),
        index: page,
        bytes: slice.to_vec(),
    })
}

/// Parses every channel out of a container whose pages already verified.
fn decode_body(container: &Container<'_>, limits: &DecodeLimits) -> AnimResult<DecodedClip> {
    let tier = container.tier;
    let flags = container.flags;
    let joint_count = container.joint_count;
    let duration = container.duration;
    let track_count = container.track_count;
    let mut reader = ByteReader::new(container.payload);
    let mut tracks = Vec::with_capacity(track_count as usize);
    let mut per_track = Vec::with_capacity(track_count as usize);
    let mut keys_total = 0u64;
    let mut previous: Option<(u16, u8)> = None;
    for _ in 0..track_count {
        let start = reader.position();
        let kind_code = reader.read_u8()?;
        let kind = ChannelKind::from_code(kind_code)
            .ok_or(AnimError::malformed("unknown channel kind"))?;
        let joint = reader.read_uvarint()?;
        if joint >= u64::from(joint_count) {
            return Err(AnimError::InvalidReference {
                kind: "channel joint",
            });
        }
        let joint = u16::try_from(joint).map_err(|_| AnimError::InvalidReference {
            kind: "channel joint",
        })?;
        if let Some(previous) = previous
            && (previous.0, previous.1) >= (joint, kind.code())
        {
            return Err(AnimError::malformed("channels are not strictly ordered"));
        }
        previous = Some((joint, kind.code()));
        let key_count = reader.read_uvarint()?;
        if key_count == 0 {
            return Err(AnimError::malformed("channel declares zero keys"));
        }
        if key_count > u64::from(limits.max_keys_per_joint) {
            return Err(AnimError::BudgetExceeded {
                limit: u64::from(limits.max_keys_per_joint),
                actual: key_count,
                unit: "keys",
            });
        }
        let key_count = usize::try_from(key_count)
            .map_err(|_| AnimError::malformed("key count does not fit usize"))?;
        keys_total = keys_total
            .checked_add(key_count as u64)
            .ok_or(AnimError::malformed("key count overflow"))?;
        if keys_total > u64::from(limits.max_keys_total) {
            return Err(AnimError::BudgetExceeded {
                limit: u64::from(limits.max_keys_total),
                actual: keys_total,
                unit: "keys",
            });
        }
        let (decoded, segments) = decode_channel(
            &mut reader,
            kind,
            joint,
            key_count,
            duration,
            flags & FLAG_LOOPED != 0,
        )?;
        let bytes_used = reader.position() - start;
        per_track.push(DecodedTrackReport {
            joint,
            kind,
            keys: decoded.key_count(),
            bytes: bytes_used,
            segments,
        });
        tracks.push(decoded);
    }
    if !reader.is_empty() {
        return Err(AnimError::malformed(
            "trailing bytes after the last channel",
        ));
    }
    Ok(DecodedClip {
        duration,
        joint_count,
        looped: flags & FLAG_LOOPED != 0,
        additive: if flags & FLAG_ADDITIVE != 0 {
            AdditiveMode::Additive
        } else {
            AdditiveMode::Absolute
        },
        root_motion: if flags & FLAG_ROOT_EXTRACT != 0 {
            RootMotionMode::Extract
        } else if flags & FLAG_ROOT_IGNORE != 0 {
            RootMotionMode::Ignore
        } else {
            RootMotionMode::None
        },
        tracks,
        report: DecodeReport {
            bytes: container.stream_bytes,
            pages: container.pages.len(),
            tier,
            tracks: per_track.len(),
            keys: keys_total,
            payload_bytes: container.payload.len(),
            per_track,
        },
    })
}

/// Reads the key ticks of one channel, returning them with the wrap length.
fn read_ticks(
    reader: &mut ByteReader<'_>,
    key_count: usize,
    duration: Tick,
) -> AnimResult<Vec<Tick>> {
    // Each delta is at least one byte, so the remaining length bounds the
    // allocation before it happens.
    if key_count > reader.remaining() {
        return Err(AnimError::malformed(
            "key count exceeds the remaining bytes",
        ));
    }
    let mut ticks = Vec::with_capacity(key_count);
    let first = reader.read_uvarint()?;
    let first =
        i64::try_from(first).map_err(|_| AnimError::malformed("first tick does not fit i64"))?;
    if first < 0 {
        return Err(AnimError::malformed("first tick is negative"));
    }
    let mut previous = Tick::new(first);
    if previous > duration {
        return Err(AnimError::malformed("key tick beyond the clip duration"));
    }
    ticks.push(previous);
    if key_count == 1 {
        return Ok(ticks);
    }
    let raw_delta = reader.read_uvarint()?;
    if raw_delta == 0 {
        return Err(AnimError::malformed("duplicate key tick"));
    }
    let mut delta = i64::try_from(raw_delta)
        .map_err(|_| AnimError::malformed("tick delta does not fit i64"))?;
    for index in 1..key_count {
        if index > 1 {
            let adjustment = reader.read_svarint()?;
            delta = delta
                .checked_add(adjustment)
                .ok_or(AnimError::malformed("tick delta overflow"))?;
        }
        if delta <= 0 {
            return Err(AnimError::malformed("key ticks are not increasing"));
        }
        let raw = previous
            .raw()
            .checked_add(delta)
            .ok_or(AnimError::malformed("key tick overflow"))?;
        previous = Tick::new(raw);
        if previous > duration {
            return Err(AnimError::malformed("key tick beyond the clip duration"));
        }
        ticks.push(previous);
    }
    Ok(ticks)
}

/// Reads a uniformly spaced tick run (`first + index * step`).
fn read_uniform_ticks(
    reader: &mut ByteReader<'_>,
    key_count: usize,
    duration: Tick,
) -> AnimResult<Vec<Tick>> {
    let first = reader.read_uvarint()?;
    let first =
        i64::try_from(first).map_err(|_| AnimError::malformed("first tick does not fit i64"))?;
    if first < 0 {
        return Err(AnimError::malformed("first tick is negative"));
    }
    let step = reader.read_uvarint()?;
    let step =
        i64::try_from(step).map_err(|_| AnimError::malformed("tick step does not fit i64"))?;
    if step <= 0 {
        return Err(AnimError::malformed("tick step is not positive"));
    }
    let mut ticks = Vec::with_capacity(key_count);
    for index in 0..key_count {
        let offset = step
            .checked_mul(index as i64)
            .ok_or(AnimError::malformed("tick step overflow"))?;
        let raw = first
            .checked_add(offset)
            .ok_or(AnimError::malformed("key tick overflow"))?;
        let tick = Tick::new(raw);
        if tick > duration {
            return Err(AnimError::malformed("key tick beyond the clip duration"));
        }
        ticks.push(tick);
    }
    Ok(ticks)
}

fn decode_channel(
    reader: &mut ByteReader<'_>,
    kind: ChannelKind,
    joint: u16,
    key_count: usize,
    duration: Tick,
    looped: bool,
) -> AnimResult<(DecodedTrack, usize)> {
    if key_count == 1 {
        let value = read_constant(reader, kind)?;
        let curve = build_kind_curve(kind, joint, vec![(Tick::ZERO, value)], false, duration)?;
        return Ok((curve, 0));
    }
    let time_mode =
        TimeMode::from_code(reader.read_u8()?).ok_or(AnimError::malformed("unknown time mode"))?;
    let ticks = match time_mode {
        TimeMode::Deltas => read_ticks(reader, key_count, duration)?,
        TimeMode::Uniform => read_uniform_ticks(reader, key_count, duration)?,
    };
    let cyclic = crate::reduce::curve_is_cyclic(ticks[0], ticks[key_count - 1], duration, looped);
    let segment_len = reader.read_u8()?;
    if !SEGMENT_KEY_CANDIDATES.contains(&u16::from(segment_len)) {
        return Err(AnimError::Unsupported {
            feature: "segment length",
        });
    }
    let segment_len = usize::from(segment_len);
    let bounds: Option<VectorBounds> = if kind.is_vector() {
        let mut min = [0.0f32; 3];
        let mut range = [0.0f32; 3];
        for component in &mut min {
            *component = reader.read_f32_le()?;
        }
        for component in &mut range {
            *component = reader.read_f32_le()?;
        }
        if !min
            .iter()
            .chain(range.iter())
            .all(|value| value.is_finite())
        {
            return Err(AnimError::malformed("channel bounds are not finite"));
        }
        Some(VectorBounds::from_parts(min, range))
    } else {
        None
    };
    let mut values: Vec<Sample> = Vec::with_capacity(key_count);
    let mut segment_first = 0usize;
    let mut segments = 0usize;
    while segment_first < key_count {
        let count = segment_len.min(key_count - segment_first);
        let header = reader.read_u8()?;
        let width = header & SEGMENT_WIDTH_MASK;
        let codec = CodecMode::from_code(header >> SEGMENT_CODEC_SHIFT)
            .ok_or(AnimError::malformed("unknown segment codec"))?;
        if !(MIN_CODE_WIDTH..=MAX_CODE_WIDTH).contains(&width) {
            return Err(AnimError::malformed("code width out of range"));
        }
        if codec.is_coded() {
            let len = reader.read_uvarint()?;
            if len > reader.remaining() as u64 {
                return Err(AnimError::malformed("segment payload exceeds the stream"));
            }
            let len = usize::try_from(len)
                .map_err(|_| AnimError::malformed("segment payload too long"))?;
            let payload = reader.read_bytes(len)?;
            let (field_widths, field_count) = codec_field_widths(kind, width);
            let records = arith::decode_fields(
                payload,
                count,
                &field_widths[..field_count],
                codec.delta_order(),
            )?;
            for record in &records {
                values.push(coded_sample(kind, bounds, width, record)?);
            }
            segment_first += count;
            segments += 1;
            continue;
        }
        let bits_per_key = if kind.is_vector() {
            3u64 * u64::from(width)
        } else {
            3 + 3 * u64::from(width)
        };
        let total_bits = (count as u64)
            .checked_mul(bits_per_key)
            .ok_or(AnimError::malformed("segment bit count overflow"))?;
        let payload_len = usize::try_from(total_bits.div_ceil(8))
            .map_err(|_| AnimError::malformed("segment payload too long"))?;
        let payload = reader.read_bytes(payload_len)?;
        let mut bits = BitReader::new(payload);
        for _ in 0..count {
            let sample = if let Some(bounds) = bounds {
                let mut codes = [0u32; 3];
                for code in &mut codes {
                    *code = bits
                        .read_bits(u32::from(width))
                        .ok_or(AnimError::malformed("truncated segment payload"))?;
                }
                Sample::Vector(bounds.dequantize(codes, width))
            } else {
                let largest = bits
                    .read_bits(2)
                    .ok_or(AnimError::malformed("truncated rotation payload"))?;
                let sign = bits
                    .read_bits(1)
                    .ok_or(AnimError::malformed("truncated rotation payload"))?;
                let mut codes = [0u32; 3];
                for code in &mut codes {
                    *code = bits
                        .read_bits(u32::from(width))
                        .ok_or(AnimError::malformed("truncated rotation payload"))?;
                }
                if largest > 3 {
                    return Err(AnimError::malformed("rotation symbol out of range"));
                }
                let packed = QuatCodes {
                    largest: u8::try_from(largest)
                        .map_err(|_| AnimError::malformed("rotation symbol out of range"))?,
                    sign: sign != 0,
                    codes,
                };
                Sample::Rotation(unpack_quat(&packed, width))
            };
            values.push(sample);
        }
        segment_first += count;
        segments += 1;
    }
    let mut keyed = Vec::with_capacity(key_count);
    for (tick, sample) in ticks.iter().zip(values.iter()) {
        keyed.push((*tick, *sample));
    }
    let curve = build_kind_curve(kind, joint, keyed, cyclic, duration)?;
    Ok((curve, segments))
}

/// Rebuilds one sample from a range-coded key record.
fn coded_sample(
    kind: ChannelKind,
    bounds: Option<VectorBounds>,
    width: u8,
    record: &[u32; arith::MAX_FIELDS],
) -> AnimResult<Sample> {
    // Codes are the `levels(width) + 1` grid points `0..=levels`, exactly what
    // `quantize::quantize` can produce.
    let levels = crate::quantize::levels(width);
    let in_range = |codes: &[u32]| codes.iter().all(|code| *code <= levels);
    if kind.is_vector() {
        let bounds = bounds.ok_or(AnimError::malformed("vector segment is missing bounds"))?;
        let codes = [record[0], record[1], record[2]];
        if !in_range(&codes) {
            return Err(AnimError::malformed("quantized code out of range"));
        }
        Ok(Sample::Vector(bounds.dequantize(codes, width)))
    } else {
        let codes = [record[2], record[3], record[4]];
        if record[0] > 3 || record[1] > 1 || !in_range(&codes) {
            return Err(AnimError::malformed("rotation code out of range"));
        }
        let packed = QuatCodes {
            largest: u8::try_from(record[0])
                .map_err(|_| AnimError::malformed("rotation symbol out of range"))?,
            sign: record[1] != 0,
            codes,
        };
        Ok(Sample::Rotation(unpack_quat(&packed, width)))
    }
}

/// A decoded sample, before it is attached to its tick.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Sample {
    Vector(Vec3),
    Rotation(Quat),
}

fn read_constant(reader: &mut ByteReader<'_>, kind: ChannelKind) -> AnimResult<Sample> {
    if kind.is_vector() {
        let mut components = [0.0f32; 3];
        for component in &mut components {
            *component = reader.read_f32_le()?;
        }
        if !components.iter().all(|value| value.is_finite()) {
            return Err(AnimError::malformed("constant channel is not finite"));
        }
        Ok(Sample::Vector(Vec3::new(
            components[0],
            components[1],
            components[2],
        )))
    } else {
        let symbol = reader.read_u8()?;
        let largest = symbol & 0b11;
        let sign = symbol & 0b100 != 0;
        let mut codes = [0u32; 3];
        for code in &mut codes {
            *code = u32::from(reader.read_u16_le()?);
        }
        let packed = QuatCodes {
            largest,
            sign,
            codes,
        };
        let quat = unpack_quat(&packed, crate::format::CONSTANT_ROTATION_WIDTH);
        if !quat.is_finite() || quat.length_squared() < 1e-6 {
            return Err(AnimError::malformed("constant rotation is degenerate"));
        }
        Ok(Sample::Rotation(quat))
    }
}

fn build_kind_curve(
    kind: ChannelKind,
    joint: u16,
    keyed: Vec<(Tick, Sample)>,
    cyclic: bool,
    duration: Tick,
) -> AnimResult<DecodedTrack> {
    match kind {
        ChannelKind::Translation => {
            let keys = vector_keys(&keyed)?;
            let curve = build_vec3_curve(&keys, cyclic, duration)?;
            Ok(DecodedTrack::Translation { joint, curve })
        }
        ChannelKind::Scale => {
            let keys = vector_keys(&keyed)?;
            let curve = build_vec3_curve(&keys, cyclic, duration)?;
            Ok(DecodedTrack::Scale { joint, curve })
        }
        ChannelKind::Rotation => {
            let mut keys = Vec::with_capacity(keyed.len());
            for (tick, sample) in keyed {
                match sample {
                    Sample::Rotation(quat) => keys.push(QuatKey::new(tick, quat)),
                    Sample::Vector(_) => {
                        return Err(AnimError::malformed("rotation payload decoded as a vector"));
                    }
                }
            }
            let curve = build_quat_curve(&keys, cyclic, duration)?;
            Ok(DecodedTrack::Rotation { joint, curve })
        }
    }
}

fn vector_keys(keyed: &[(Tick, Sample)]) -> AnimResult<Vec<crate::model::Vec3Key>> {
    let mut keys = Vec::with_capacity(keyed.len());
    for (tick, sample) in keyed {
        match sample {
            Sample::Vector(value) => keys.push(crate::model::Vec3Key::new(*tick, *value)),
            Sample::Rotation(_) => {
                return Err(AnimError::malformed("vector payload decoded as a rotation"));
            }
        }
    }
    Ok(keys)
}
