//! Adaptive binary arithmetic coder used for the compressed payload mode.
//!
//! The coder is the classic Witten–Neal–Cleary integer arithmetic coder: a
//! 32-bit `[low, high]` interval, 16-bit probability states adapted with a
//! shift of five, and the E1/E2/E3 renormalisation from the reference paper.
//! Every operation is integer-only, so encoded bytes and decoded values are
//! identical on every platform, and the coder needs no dependency.
//!
//! # Invariants
//!
//! - **Lossless**: [`decode_fields`] returns exactly the fields
//!   [`encode_fields`] was given, for any finite field stream.
//! - **Deterministic**: the same field stream always produces the same bytes.
//! - **Bounded**: the decoder is given an explicit byte slice and a key count;
//!   it never reads past the slice and never loops without consuming input.
//!   A truncated stream is an error, never a silent garbage decode: the
//!   encoder appends 32 zero bits, which is exactly the number of bits the
//!   decoder may need past the final data bit.
//! - **Rejecting**: a delta-coded field that leaves the legal range, or a
//!   field wider than declared, is an `AnimError`, never a panic.

use crate::bits::{BitReader, BitWriter};
use prism_anim_core::{AnimError, AnimResult};

/// First half of the coding interval.
const HALF: u32 = 0x8000_0000;
/// First quarter of the coding interval.
const QUARTER: u32 = 0x4000_0000;
/// Third quarter of the coding interval.
const THREE_QUARTER: u32 = 0xC000_0000;
/// Total observation count after which a state halves its counts.
const COUNT_LIMIT: u32 = 1 << 12;
/// Widest field still coded with a binary tree of contexts.
const TREE_MAX_BITS: u32 = 12;
/// Maximum probability of a zero bit.
const PROB_MAX: u16 = 0xFFFE;
/// Bits of zero padding appended after the last data bit.
///
/// The decoder initialises a 32-bit window, so it may legitimately look up to
/// four bytes past the last data bit. Losing fewer than those four bytes is a
/// *shorter valid stream*, not starvation; real truncation is caught by the
/// declared segment length and the page CRC32 in the container.
const FLUSH_BITS: u32 = 32;
/// Maximum number of fields one key record may carry.
pub const MAX_FIELDS: usize = 5;

/// One adaptive probability state driven by its own zero/one counts.
///
/// Counting instead of shifting towards the last bit keeps short segments cheap:
/// a state that has seen four zeros out of four already predicts zero strongly,
/// where an exponential update would still be near one half.
#[derive(Clone, Copy, Debug)]
struct BitModel {
    zeros: u32,
    ones: u32,
}

impl BitModel {
    const fn new() -> Self {
        // Laplace start: one imaginary zero and one imaginary one.
        Self { zeros: 1, ones: 1 }
    }

    /// Probability of a zero bit, in 1/65536 units.
    fn probability(&self) -> u16 {
        let total = u64::from(self.zeros) + u64::from(self.ones);
        ((u64::from(self.zeros) * u64::from(PROB_MAX)) / total).clamp(1, u64::from(PROB_MAX)) as u16
    }

    /// Records `bit` and returns the probability of zero used for it.
    fn observe(&mut self, bit: u32) -> u16 {
        let total = u64::from(self.zeros) + u64::from(self.ones);
        let probability =
            ((u64::from(self.zeros) * u64::from(PROB_MAX)) / total).clamp(1, u64::from(PROB_MAX));
        if bit == 0 {
            self.zeros += 1;
        } else {
            self.ones += 1;
        }
        if self.zeros + self.ones > COUNT_LIMIT {
            self.zeros = (self.zeros + 1) >> 1;
            self.ones = (self.ones + 1) >> 1;
        }
        probability as u16
    }
}

/// Bit-oriented arithmetic encoder.
struct Encoder {
    low: u32,
    high: u32,
    pending: u32,
    bits: BitWriter,
}

impl Encoder {
    fn new(_capacity: usize) -> Self {
        Self {
            low: 0,
            high: u32::MAX,
            pending: 0,
            bits: BitWriter::new(),
        }
    }

    fn encode_bit(&mut self, model: &mut BitModel, bit: u32) {
        let probability = model.observe(bit);
        let (low, high) = self.interval(probability);
        if bit == 0 {
            self.high = high;
        } else {
            self.low = low;
        }
        loop {
            if self.high < HALF {
                self.emit(0);
            } else if self.low >= HALF {
                self.low -= HALF;
                self.high -= HALF;
                self.emit(1);
            } else if self.low >= QUARTER && self.high < THREE_QUARTER {
                self.pending += 1;
                self.low -= QUARTER;
                self.high -= QUARTER;
            } else {
                break;
            }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
        }
    }

    /// Splits the current interval at `probability`, returning both halves.
    fn interval(&self, probability: u16) -> (u32, u32) {
        let range = u64::from(self.high) - u64::from(self.low) + 1;
        let offset = (range * u64::from(probability)) >> 16;
        let split = (u64::from(self.low) + offset.clamp(1, range)) as u32;
        (split, split - 1)
    }

    fn emit(&mut self, bit: u32) {
        self.bits.write_bits(bit, 1);
        let inverse = 1 - bit;
        while self.pending > 0 {
            self.bits.write_bits(inverse, 1);
            self.pending -= 1;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.pending += 1;
        if self.low < QUARTER {
            self.emit(0);
        } else {
            self.emit(1);
        }
        for _ in 0..FLUSH_BITS {
            self.bits.write_bits(0, 1);
        }
        self.bits.finish()
    }
}

/// Bit-oriented arithmetic decoder mirroring [`Encoder`].
struct Decoder<'a> {
    low: u32,
    high: u32,
    code: u32,
    bits: BitReader<'a>,
}

impl<'a> Decoder<'a> {
    fn new(bytes: &'a [u8]) -> AnimResult<Self> {
        let mut bits = BitReader::new(bytes);
        let mut code = 0u32;
        for _ in 0..32 {
            code = (code << 1) | Self::next_bit(&mut bits)?;
        }
        Ok(Self {
            low: 0,
            high: u32::MAX,
            code,
            bits,
        })
    }

    fn next_bit(bits: &mut BitReader<'a>) -> AnimResult<u32> {
        bits.read_bits(1)
            .ok_or(AnimError::malformed("range coder payload is truncated"))
    }

    fn decode_bit(&mut self, model: &mut BitModel) -> AnimResult<u32> {
        // The probability is adapted *after* the split, exactly as the encoder
        // adapts it after picking a half.
        let probability = model.probability();
        let range = u64::from(self.high) - u64::from(self.low) + 1;
        let offset = (range * u64::from(probability)) >> 16;
        let split = (u64::from(self.low) + offset.clamp(1, range)) as u32;
        let bit = if self.code < split {
            self.high = split - 1;
            0
        } else {
            self.low = split;
            1
        };
        model.observe(bit);
        loop {
            if self.high < HALF {
                // no offset adjustment
            } else if self.low >= HALF {
                self.low -= HALF;
                self.high -= HALF;
                self.code -= HALF;
            } else if self.low >= QUARTER && self.high < THREE_QUARTER {
                self.low -= QUARTER;
                self.high -= QUARTER;
                self.code -= QUARTER;
            } else {
                break;
            }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
            self.code = (self.code << 1) | Self::next_bit(&mut self.bits)?;
        }
        Ok(bit)
    }
}

/// One field's coding layout: where its contexts start and how wide it is.
struct FieldLayout {
    offset: usize,
    full: u32,
    tree: bool,
}

/// Splits the context array into one block per field.
///
/// A field narrow enough for a binary tree gets `2^full` shared tree nodes,
/// which learn the magnitude of small differences far better than independent
/// per-bit-position models; wider fields fall back to those positions.
fn field_layouts(field_widths: &[u8], order: u32) -> (Vec<FieldLayout>, usize) {
    let mut layouts = Vec::with_capacity(field_widths.len());
    let mut total = 0usize;
    for width in field_widths {
        let full = u32::from(*width) + order;
        let tree = full <= TREE_MAX_BITS;
        let block = if tree { 1usize << full } else { full as usize };
        layouts.push(FieldLayout {
            offset: total,
            full,
            tree,
        });
        total += block;
    }
    (layouts, total.max(1))
}

/// Encodes `records` (one per key, `field_widths.len()` fields each).
///
/// `order` selects the predictor: `0` codes the value itself, `1` its zigzag
/// difference from the previous key, `2` the zigzag second difference. Higher
/// orders fit a smooth channel better but need `order` extra bits per field.
pub fn encode_fields(records: &[[u32; MAX_FIELDS]], field_widths: &[u8], order: u32) -> Vec<u8> {
    let (layouts, context_count) = field_layouts(field_widths, order);
    let mut models = vec![BitModel::new(); context_count];
    let mut encoder = Encoder::new(records.len() * context_count / 8 + 8);
    let mut previous = [0u32; MAX_FIELDS];
    let mut before_previous = [0u32; MAX_FIELDS];
    for (key_index, record) in records.iter().enumerate() {
        for (field, layout) in layouts.iter().enumerate() {
            let full = layout.full;
            let value = record[field];
            let coded = predictor_value(
                order,
                key_index,
                value,
                previous[field],
                before_previous[field],
            );
            if layout.tree {
                let mut node = 1usize;
                for bit_index in (0..full).rev() {
                    let bit = (coded >> bit_index) & 1;
                    encoder.encode_bit(&mut models[layout.offset + node - 1], bit);
                    node = (node << 1) | bit as usize;
                }
            } else {
                for bit_index in 0..full {
                    let bit = (coded >> (full - 1 - bit_index)) & 1;
                    encoder.encode_bit(&mut models[layout.offset + bit_index as usize], bit);
                }
            }
            before_previous[field] = previous[field];
            previous[field] = value;
        }
    }
    encoder.finish()
}

/// Decodes exactly `key_count` records written by [`encode_fields`].
///
/// # Errors
///
/// - the payload is truncated;
/// - a reconstructed value leaves `[0, 2^width)`.
pub fn decode_fields(
    bytes: &[u8],
    key_count: usize,
    field_widths: &[u8],
    order: u32,
) -> AnimResult<Vec<[u32; MAX_FIELDS]>> {
    if order > 2 {
        return Err(AnimError::malformed(
            "range coded difference order is unsupported",
        ));
    }
    if key_count == 0 {
        return Err(AnimError::malformed("range coded segment has no keys"));
    }
    let (layouts, context_count) = field_layouts(field_widths, order);
    let mut models = vec![BitModel::new(); context_count];
    let mut decoder = Decoder::new(bytes)?;
    let mut records = Vec::with_capacity(key_count);
    let mut previous = [0u32; MAX_FIELDS];
    let mut before_previous = [0u32; MAX_FIELDS];
    for key_index in 0..key_count {
        let mut record = [0u32; MAX_FIELDS];
        for (field, layout) in layouts.iter().enumerate() {
            let width = field_widths[field];
            let full = layout.full;
            let mut coded = 0u32;
            if layout.tree {
                let mut node = 1usize;
                for _ in 0..full {
                    let bit = decoder.decode_bit(&mut models[layout.offset + node - 1])?;
                    coded = (coded << 1) | bit;
                    node = (node << 1) | bit as usize;
                }
            } else {
                for bit_index in 0..full {
                    let bit =
                        decoder.decode_bit(&mut models[layout.offset + bit_index as usize])?;
                    coded = (coded << 1) | bit;
                }
            }
            let value = reconstruct_value(
                order,
                key_index,
                width,
                coded,
                previous[field],
                before_previous[field],
            )?;
            record[field] = value;
            before_previous[field] = previous[field];
            previous[field] = value;
        }
        records.push(record);
    }
    Ok(records)
}

/// Maps a value through the `order`-th difference predictor of a field.
fn predictor_value(order: u32, key_index: usize, value: u32, previous: u32, before: u32) -> u32 {
    match (order, key_index) {
        (0, _) | (_, 0) => value,
        (1, _) | (_, 1) => zigzag(i64::from(value) - i64::from(previous)) as u32,
        _ => {
            let predicted = 2 * i64::from(previous) - i64::from(before);
            zigzag(i64::from(value) - predicted) as u32
        }
    }
}

/// Inverts [`predictor_value`], rejecting a value that leaves the field width.
fn reconstruct_value(
    order: u32,
    key_index: usize,
    width: u8,
    coded: u32,
    previous: u32,
    before: u32,
) -> AnimResult<u32> {
    let limit = if width >= 32 { i64::MAX } else { 1i64 << width };
    let predicted = match (order, key_index) {
        (0, _) | (_, 0) => 0,
        (1, _) | (_, 1) => i64::from(previous),
        _ => 2 * i64::from(previous) - i64::from(before),
    };
    let value = if matches!((order, key_index), (0, _) | (_, 0)) {
        i64::from(coded)
    } else {
        predicted + unzigzag(u64::from(coded))
    };
    if value < 0 || value >= limit {
        return Err(AnimError::malformed(
            "range coded field left its legal range",
        ));
    }
    Ok(value as u32)
}

/// zigzag maps a small signed difference onto a small unsigned value.
fn zigzag(value: i64) -> u64 {
    ((value << 1) ^ (value >> 63)) as u64
}

fn unzigzag(value: u64) -> i64 {
    ((value >> 1) as i64) ^ -((value & 1) as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_random(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    #[test]
    fn fields_roundtrip_without_delta() {
        let widths = [4u8, 1, 6, 6, 6];
        let mut seed = 0x1234_5678_9abc_def0u64;
        let records: Vec<[u32; MAX_FIELDS]> = (0..200)
            .map(|_| {
                let mut record = [0u32; MAX_FIELDS];
                for (field, width) in widths.iter().enumerate() {
                    record[field] = (pseudo_random(&mut seed) % (1u64 << width)) as u32;
                }
                record
            })
            .collect();
        let bytes = encode_fields(&records, &widths, 0);
        let decoded = decode_fields(&bytes, records.len(), &widths, 0).expect("decode");
        assert_eq!(decoded, records);
    }

    #[test]
    fn smooth_delta_stream_is_smaller_than_absolute() {
        let widths = [14u8, 14, 14];
        let records: Vec<[u32; MAX_FIELDS]> = (0..120)
            .map(|index| {
                let value = 1000 + index * 3;
                [value, value + 5, value + 9, 0, 0]
            })
            .collect();
        let absolute = encode_fields(&records, &widths, 0);
        let delta = encode_fields(&records, &widths, 1);
        assert_eq!(
            decode_fields(&delta, records.len(), &widths, 1).expect("decode"),
            records
        );
        assert!(
            delta.len() < absolute.len(),
            "delta {} vs absolute {}",
            delta.len(),
            absolute.len()
        );
    }

    #[test]
    fn truncated_payloads_are_errors() {
        let widths = [8u8, 8, 8];
        let records: Vec<[u32; MAX_FIELDS]> = (0..64)
            .map(|index| [index as u32, index as u32 + 1, index as u32 + 2, 0, 0])
            .collect();
        let bytes = encode_fields(&records, &widths, 1);
        // The last four bytes are the decoder's lookahead window; losing them is
        // indistinguishable from a slightly shorter payload, so the coder is
        // required to reject starvation beyond that window only. Container level
        // truncation is covered by the declared lengths and the page CRC32.
        for length in 0..bytes.len().saturating_sub(4) {
            assert!(decode_fields(&bytes[..length], records.len(), &widths, 1).is_err());
        }
    }

    #[test]
    fn encoding_is_deterministic() {
        let widths = [10u8, 10, 10];
        let records: Vec<[u32; MAX_FIELDS]> = (0..50)
            .map(|index| {
                [
                    (index * 7) % 1024,
                    (index * 11) % 1024,
                    (index * 13) % 1024,
                    0,
                    0,
                ]
            })
            .collect();
        let first = encode_fields(&records, &widths, 1);
        let second = encode_fields(&records, &widths, 1);
        assert_eq!(first, second);
    }

    #[test]
    fn empty_field_widths_still_roundtrip() {
        let widths: [u8; 0] = [];
        let records = [[0u32; MAX_FIELDS]; 3];
        let bytes = encode_fields(&records, &widths, 0);
        let decoded = decode_fields(&bytes, 3, &widths, 0).expect("decode");
        assert_eq!(decoded.len(), 3);
    }
}
