//! Wire format constants, quality tiers and decode limits.
//!
//! The stream is self-describing: a fixed magic/version/flags prologue, then
//! varint counts, then a channel table, then one keyed payload per channel.
//! Every integer is little-endian, and every count is validated against
//! [`DecodeLimits`] *before* a buffer is allocated.
//!
//! # Invariants
//!
//! - `HEADER_LEN` is exactly the number of fixed bytes preceding the first
//!   varint, so a truncated stream can be rejected without reading counts.
//! - Quality tiers are the only source of error budgets; the decoder never
//!   re-derives them, it reads the tier byte it was given and reports it.
//! - Limits are strictly positive; a zero limit would make every stream
//!   invalid, so [`DecodeLimits::validate`] rejects it.
//! - Segment key counts are capped at [`MAX_SEGMENT_KEYS`] and code widths at
//!   [`MAX_CODE_WIDTH`], which bounds every segment payload to
//!   `MAX_SEGMENT_KEYS * 3 * MAX_CODE_WIDTH` bits.

use prism_anim_core::{AnimError, AnimResult};

/// Stream magic: `P` `R` `S` `A` `C` `1`.
pub const MAGIC: [u8; 6] = *b"PRSAC1";

/// Highest stream version this build can read.
pub const FORMAT_VERSION: u16 = 1;

/// Fixed prologue length: magic, version, flags, tier, reserved byte.
pub const HEADER_LEN: usize = MAGIC.len() + 2 + 2 + 1 + 1;

/// Hard joint ceiling shared with the skeleton model.
pub const MAX_JOINTS: u32 = 1024;

/// Largest number of keys a single segment may carry.
pub const MAX_SEGMENT_KEYS: u16 = 64;

/// Segment lengths the encoder searches over, in keys.
pub const SEGMENT_KEY_CANDIDATES: [u16; 4] = [8, 16, 32, 64];

/// Mask of the code-width bits in a segment header byte.
pub const SEGMENT_WIDTH_MASK: u8 = 0x3F;
/// Shift of the codec selector inside a segment header byte.
pub const SEGMENT_CODEC_SHIFT: u8 = 6;
/// Payload size of one clip page.
pub const PAGE_SIZE: usize = 4096;
/// Upper bound on the number of pages a stream may declare.
pub const MAX_PAGES: usize = 1 << 16;

/// Payload codec of one segment.
///
/// Segments pick a codec independently: quantized codes either stay as packed
/// fixed-width bits, or are entropy coded by the adaptive range coder in
/// [`crate::arith`], either absolute or delta coded against the previous key.
/// Raw segments keep random access; coded segments trade it for size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodecMode {
    /// Fixed-width packed bits, indexable without decoding the segment.
    Raw = 0,
    /// Range coded absolute codes.
    AdaptiveAbsolute = 1,
    /// Range coded delta codes (zigzag difference from the previous key).
    AdaptiveDelta = 2,
    /// Range coded second differences, which fit a smooth channel best.
    AdaptiveDelta2 = 3,
}

impl CodecMode {
    /// On-wire selector.
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Parses the on-wire selector.
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Raw),
            1 => Some(Self::AdaptiveAbsolute),
            2 => Some(Self::AdaptiveDelta),
            3 => Some(Self::AdaptiveDelta2),
            _ => None,
        }
    }

    /// Whether the payload is range coded.
    pub const fn is_coded(self) -> bool {
        !matches!(self, Self::Raw)
    }

    /// Whether the payload is delta coded.
    pub const fn is_delta(self) -> bool {
        !matches!(self, Self::Raw | Self::AdaptiveAbsolute)
    }

    /// Difference order the payload is coded with (zero for absolute modes).
    pub const fn delta_order(self) -> u32 {
        match self {
            Self::Raw | Self::AdaptiveAbsolute => 0,
            Self::AdaptiveDelta => 1,
            Self::AdaptiveDelta2 => 2,
        }
    }

    /// Stable name for diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::AdaptiveAbsolute => "adaptive-absolute",
            Self::AdaptiveDelta => "adaptive-delta",
            Self::AdaptiveDelta2 => "adaptive-delta2",
        }
    }
}

/// How a channel stores its key times.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeMode {
    /// First tick, first delta, then delta-of-delta zigzag varints.
    Deltas = 0,
    /// First tick and a constant step; the key count comes from the channel.
    Uniform = 1,
}

impl TimeMode {
    /// On-wire selector.
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Parses the on-wire selector.
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Deltas),
            1 => Some(Self::Uniform),
            _ => None,
        }
    }

    /// Stable name for diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Deltas => "delta",
            Self::Uniform => "uniform",
        }
    }
}

/// Field widths the range coder uses for one key record.
///
/// Vector records carry three code fields; rotation records carry the
/// two-bit largest-component index, the sign bit, then three code fields.
/// Returns the widths and how many of them are used.
pub fn codec_field_widths(kind: ChannelKind, width: u8) -> ([u8; 5], usize) {
    match kind {
        ChannelKind::Rotation => ([2, 1, width, width, width], 5),
        ChannelKind::Translation | ChannelKind::Scale => ([width, width, width, 0, 0], 3),
    }
}

/// Smallest permitted quantized code width, in bits.
pub const MIN_CODE_WIDTH: u8 = 1;

/// Largest permitted quantized code width, in bits.
pub const MAX_CODE_WIDTH: u8 = 32;

/// Vector code widths the encoder searches over, narrowest first.
pub const VECTOR_CODE_WIDTHS: [u8; 9] = [8, 10, 12, 14, 16, 18, 20, 24, 32];

/// Rotation code widths the encoder searches over, narrowest first.
///
/// The set follows the design's `{8, 10, 11, 12, 14, 16}` candidate list plus
/// `20`, `24` and `32` so pathological clips can still meet Q0.
pub const ROTATION_CODE_WIDTHS: [u8; 9] = [8, 10, 11, 12, 14, 16, 20, 24, 32];

/// Code width used for the single rotation of a folded constant channel.
///
/// Constants are emitted at a fixed width so the payload needs no width byte;
/// 16 bits keeps a constant rotation within Q0's budget.
pub const CONSTANT_ROTATION_WIDTH: u8 = 16;

/// Flag bit: the clip is intended to loop.
pub const FLAG_LOOPED: u16 = 1 << 0;

/// Flag bit: the clip is additive rather than absolute.
pub const FLAG_ADDITIVE: u16 = 1 << 1;

/// Flag bit: root motion must be extracted by the runtime.
pub const FLAG_ROOT_EXTRACT: u16 = 1 << 2;

/// Flag bit: root motion channels exist but are ignored.
pub const FLAG_ROOT_IGNORE: u16 = 1 << 3;

/// Every flag bit this version defines.
pub const KNOWN_FLAGS: u16 = FLAG_LOOPED | FLAG_ADDITIVE | FLAG_ROOT_EXTRACT | FLAG_ROOT_IGNORE;

/// Fraction of a tier's budget the key reducer is allowed to spend.
///
/// The remainder of the budget is left for quantization and for the
/// reduction-versus-smoothstep mismatch, so the measured end-to-end error
/// stays inside the tier.
pub const REDUCTION_BUDGET_FRACTION: f32 = 0.35;

/// Reduction tolerances the encoder tries, as multiples of
/// [`QualityTier::reduction_tolerance`].
///
/// Key reduction is greedy, so a looser tolerance can drop far more keys and
/// still pass the *measured* budget check. The encoder keeps the cheapest plan
/// that measures inside the budget, so escalating is free in quality terms.
pub const REDUCTION_TOLERANCE_SCALES: [f32; 4] = [1.0, 1.4, 2.0, 2.8];

/// Share of a channel's error budget that quantization alone may consume.
///
/// The rest is left for key reduction, so a segment's width is chosen from its
/// own measured quantization error instead of a global constant.
pub const QUANTIZATION_BUDGET_FRACTION: f32 = 0.25;

/// Divisor turning the grid step into the largest drift a key may show when the
/// encoder snaps it onto a uniform time grid.
pub const UNIFORM_DRIFT_DIVISOR: i64 = 128;
/// Hard cap, in ticks (1 tick = 1 us), on the drift accepted by the grid.
pub const MAX_UNIFORM_DRIFT_TICKS: i64 = 512;

/// A quality tier: the error budget a build must actually meet.
///
/// The budgets mirror the design's table (chapter 13.1), converted from
/// centimetres to scene units at 1 unit = 1 m:
///
/// | tier | rotation | translation | scale |
/// |------|----------|-------------|-------|
/// | Q0   | 0.05°    | 0.0002      | 0.0002 |
/// | Q1   | 0.3°     | 0.001       | 0.001  |
/// | Q2   | 1.0°     | 0.005       | 0.005  |
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u8)]
pub enum QualityTier {
    /// Near-lossless: hero close-ups and cinematics.
    Q0 = 0,
    /// Default: regular characters.
    #[default]
    Q1 = 1,
    /// Distant: NPCs and crowds.
    Q2 = 2,
}

impl QualityTier {
    /// Every tier, widest budget last.
    pub const ALL: [Self; 3] = [Self::Q0, Self::Q1, Self::Q2];

    /// Stable numeric code used in the stream.
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Parses a numeric code.
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Q0),
            1 => Some(Self::Q1),
            2 => Some(Self::Q2),
            _ => None,
        }
    }

    /// Stable diagnostic name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Q0 => "Q0",
            Self::Q1 => "Q1",
            Self::Q2 => "Q2",
        }
    }

    /// Maximum permitted rotation error, in degrees.
    pub const fn max_rotation_degrees(self) -> f32 {
        match self {
            Self::Q0 => 0.05,
            Self::Q1 => 0.3,
            Self::Q2 => 1.0,
        }
    }

    /// Maximum permitted rotation error, in radians.
    pub fn max_rotation_radians(self) -> f32 {
        self.max_rotation_degrees().to_radians()
    }

    /// Maximum permitted translation error, in scene units.
    pub const fn max_translation(self) -> f32 {
        match self {
            Self::Q0 => 0.0002,
            Self::Q1 => 0.001,
            Self::Q2 => 0.005,
        }
    }

    /// Maximum permitted scale error, in scene units.
    pub const fn max_scale(self) -> f32 {
        self.max_translation()
    }

    /// Error budget the key reducer may consume for a channel kind.
    pub fn reduction_tolerance(self, kind: ChannelKind) -> f32 {
        let budget = match kind {
            ChannelKind::Rotation => self.max_rotation_radians(),
            ChannelKind::Translation => self.max_translation(),
            ChannelKind::Scale => self.max_scale(),
        };
        budget * REDUCTION_BUDGET_FRACTION
    }

    /// Error budget the measured end-to-end error must stay inside.
    pub fn error_budget(self, kind: ChannelKind) -> f32 {
        match kind {
            ChannelKind::Rotation => self.max_rotation_radians(),
            ChannelKind::Translation => self.max_translation(),
            ChannelKind::Scale => self.max_scale(),
        }
    }
}

/// The three animatable channel kinds carried by a clip.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum ChannelKind {
    /// Joint-local translation.
    Translation = 0,
    /// Joint-local rotation.
    Rotation = 1,
    /// Joint-local scale.
    Scale = 2,
}

impl ChannelKind {
    /// Every kind, in wire order.
    pub const ALL: [Self; 3] = [Self::Translation, Self::Rotation, Self::Scale];

    /// Stable numeric code used in the stream.
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Parses a numeric code.
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Translation),
            1 => Some(Self::Rotation),
            2 => Some(Self::Scale),
            _ => None,
        }
    }

    /// Stable diagnostic name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Translation => "translation",
            Self::Rotation => "rotation",
            Self::Scale => "scale",
        }
    }

    /// Returns `true` for the kinds encoded as a quantized `Vec3`.
    pub const fn is_vector(self) -> bool {
        !matches!(self, Self::Rotation)
    }

    /// Bytes one key of this kind occupies in the reference (uncompressed)
    /// layout: three or four `f32` components.
    pub const fn source_value_bytes(self) -> usize {
        match self {
            Self::Rotation => 16,
            Self::Translation | Self::Scale => 12,
        }
    }

    /// Bytes the raw tick stamp occupies in the reference layout.
    pub const SOURCE_TICK_BYTES: usize = 4;
}

/// Resource ceilings enforced by the decoder.
///
/// Every field is checked against the header and the accumulated counts
/// before anything is allocated, so a hostile stream cannot request a
/// multi-gigabyte `Vec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeLimits {
    /// Largest accepted stream size, in bytes.
    pub max_bytes: usize,
    /// Largest accepted joint count.
    pub max_joints: u32,
    /// Largest accepted key count summed over every channel.
    pub max_keys_total: u32,
    /// Largest accepted key count for a single joint (all its channels).
    pub max_keys_per_joint: u32,
}

impl Default for DecodeLimits {
    fn default() -> Self {
        Self {
            // 64 MiB, matching the per-clip memory budget (SAF-11).
            max_bytes: 64 * 1024 * 1024,
            max_joints: MAX_JOINTS,
            max_keys_total: 1 << 20,
            max_keys_per_joint: 1 << 18,
        }
    }
}

impl DecodeLimits {
    /// Creates a limit set from explicit ceilings.
    pub const fn new(
        max_bytes: usize,
        max_joints: u32,
        max_keys_total: u32,
        max_keys_per_joint: u32,
    ) -> Self {
        Self {
            max_bytes,
            max_joints,
            max_keys_total,
            max_keys_per_joint,
        }
    }

    /// Rejects degenerate limit sets.
    pub const fn validate(&self) -> AnimResult<()> {
        if self.max_bytes == 0
            || self.max_joints == 0
            || self.max_keys_total == 0
            || self.max_keys_per_joint == 0
        {
            return Err(AnimError::malformed("decode limits must be non-zero"));
        }
        if self.max_joints > MAX_JOINTS {
            return Err(AnimError::malformed(
                "decode limits allow more joints than the model supports",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier_codes_are_stable_and_reversible() {
        for tier in QualityTier::ALL {
            assert_eq!(QualityTier::from_code(tier.code()), Some(tier));
        }
        assert_eq!(QualityTier::from_code(3), None);
    }

    #[test]
    fn tier_budgets_are_monotonic() {
        assert!(QualityTier::Q0.max_rotation_degrees() < QualityTier::Q1.max_rotation_degrees());
        assert!(QualityTier::Q1.max_rotation_degrees() < QualityTier::Q2.max_rotation_degrees());
        assert!(QualityTier::Q0.max_translation() < QualityTier::Q1.max_translation());
        assert!(QualityTier::Q1.max_translation() < QualityTier::Q2.max_translation());
    }

    #[test]
    fn default_limits_are_valid() {
        assert!(DecodeLimits::default().validate().is_ok());
        assert!(DecodeLimits::new(0, 1, 1, 1).validate().is_err());
        assert!(DecodeLimits::new(1, MAX_JOINTS + 1, 1, 1)
            .validate()
            .is_err());
    }

    #[test]
    fn header_len_matches_the_prologue() {
        assert_eq!(HEADER_LEN, 12);
    }

    #[test]
    fn code_widths_are_sorted_and_non_zero() {
        assert!(VECTOR_CODE_WIDTHS.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(ROTATION_CODE_WIDTHS
            .windows(2)
            .all(|pair| pair[0] < pair[1]));
        assert!(VECTOR_CODE_WIDTHS
            .iter()
            .all(|width| *width >= MIN_CODE_WIDTH));
        assert!(ROTATION_CODE_WIDTHS
            .iter()
            .all(|width| *width <= MAX_CODE_WIDTH));
    }
}
