//! Bounded little-endian byte and bit I/O for the `PRSAC1` stream.
//!
//! Writers are append-only and never fail; readers are the only place where
//! sizes come from untrusted bytes, so every read is bounds checked and
//! reports [`AnimError::Malformed`] instead of panicking.
//!
//! # Invariants
//!
//! - A reader never advances past the end of its slice: a short read returns
//!   `Err` and leaves the position unchanged for the failed field.
//! - Bit order inside a packed region is least-significant-bit first, which
//!   keeps `write_bits(x, 8)` byte-compatible with `write_u8(x)` and makes
//!   packed integers little-endian at the byte level too.
//! - `read_bits` accepts at most 32 bits per call and `write_bits` writes at
//!   most 32 bits, so no intermediate ever exceeds a `u64`.

use prism_anim_core::{AnimError, AnimResult};

/// Longest legal LEB128 encoding of a 64-bit integer.
pub const MAX_VARINT_BYTES: usize = 10;

/// Append-only little-endian byte writer.
#[derive(Clone, Debug, Default)]
pub struct ByteWriter {
    buf: Vec<u8>,
}

impl ByteWriter {
    /// Creates an empty writer.
    pub const fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Creates a writer with room for `bytes` bytes.
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            buf: Vec::with_capacity(bytes),
        }
    }

    /// Number of bytes written so far.
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Returns `true` when nothing has been written.
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Appends one byte.
    pub fn write_u8(&mut self, value: u8) {
        self.buf.push(value);
    }

    /// Appends a `u16` in little-endian order.
    pub fn write_u16_le(&mut self, value: u16) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    /// Appends a `u32` in little-endian order.
    pub fn write_u32_le(&mut self, value: u32) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    /// Appends an `f32` as its little-endian IEEE-754 bit pattern.
    pub fn write_f32_le(&mut self, value: f32) {
        self.write_u32_le(value.to_bits());
    }

    /// Appends an unsigned LEB128 varint.
    pub fn write_uvarint(&mut self, mut value: u64) {
        loop {
            let byte = (value & 0x7f) as u8;
            value >>= 7;
            if value == 0 {
                self.buf.push(byte);
                return;
            }
            self.buf.push(byte | 0x80);
        }
    }

    /// Writes a signed integer as a zigzag LEB128 varint.
    ///
    /// Zigzag maps small magnitudes of either sign to small unsigned values,
    /// so delta-of-delta tick streams cost one byte per key.
    pub fn write_svarint(&mut self, value: i64) {
        let zigzag = ((value << 1) ^ (value >> 63)) as u64;
        self.write_uvarint(zigzag);
    }

    /// Appends raw bytes.
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    /// Borrows the written bytes.
    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }

    /// Consumes the writer and returns the bytes.
    pub fn into_inner(self) -> Vec<u8> {
        self.buf
    }
}

/// Bounds-checked little-endian byte reader.
#[derive(Clone, Debug)]
pub struct ByteReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    /// Wraps a byte slice.
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    /// Offset of the next unread byte.
    pub const fn position(&self) -> usize {
        self.pos
    }

    /// Bytes left to read.
    pub const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    /// Returns `true` when every byte has been consumed.
    pub const fn is_empty(&self) -> bool {
        self.remaining() == 0
    }

    /// Reads one byte.
    pub fn read_u8(&mut self) -> AnimResult<u8> {
        let byte = *self
            .bytes
            .get(self.pos)
            .ok_or_else(|| AnimError::malformed("stream truncated at a byte field"))?;
        self.pos += 1;
        Ok(byte)
    }

    /// Reads a `u16` little-endian.
    pub fn read_u16_le(&mut self) -> AnimResult<u16> {
        let raw = self.read_array::<2>()?;
        Ok(u16::from_le_bytes(*raw))
    }

    /// Reads a `u32` little-endian.
    pub fn read_u32_le(&mut self) -> AnimResult<u32> {
        let raw = self.read_array::<4>()?;
        Ok(u32::from_le_bytes(*raw))
    }

    /// Reads an `f32` from its little-endian bit pattern.
    pub fn read_f32_le(&mut self) -> AnimResult<f32> {
        Ok(f32::from_bits(self.read_u32_le()?))
    }

    /// Reads an unsigned LEB128 varint.
    pub fn read_uvarint(&mut self) -> AnimResult<u64> {
        let mut value: u64 = 0;
        let mut shift: u32 = 0;
        for index in 0..MAX_VARINT_BYTES {
            let byte = self.read_u8()?;
            let payload = u64::from(byte & 0x7f);
            if shift == 63 && payload > 1 {
                return Err(AnimError::malformed("varint overflows 64 bits"));
            }
            value |= payload << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
            if index + 1 == MAX_VARINT_BYTES {
                break;
            }
            shift += 7;
        }
        Err(AnimError::malformed("varint is longer than ten bytes"))
    }

    /// Reads a zigzag LEB128 varint.
    pub fn read_svarint(&mut self) -> AnimResult<i64> {
        let zigzag = self.read_uvarint()?;
        let value = ((zigzag >> 1) as i64) ^ -((zigzag & 1) as i64);
        Ok(value)
    }

    /// Reads exactly `len` bytes.
    pub fn read_bytes(&mut self, len: usize) -> AnimResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| AnimError::malformed("byte slice length overflows"))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| AnimError::malformed("stream truncated at a byte slice"))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_array<const N: usize>(&mut self) -> AnimResult<&'a [u8; N]> {
        let slice = self.read_bytes(N)?;
        <&[u8; N]>::try_from(slice)
            .map_err(|_| AnimError::malformed("internal slice length mismatch"))
    }
}

/// Append-only bit writer, least-significant-bit first.
#[derive(Clone, Debug, Default)]
pub struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    acc_bits: u32,
    bit_len: usize,
}

impl BitWriter {
    /// Creates an empty bit writer.
    pub const fn new() -> Self {
        Self {
            buf: Vec::new(),
            acc: 0,
            acc_bits: 0,
            bit_len: 0,
        }
    }

    /// Number of bits written so far (before final padding).
    pub const fn bit_len(&self) -> usize {
        self.bit_len
    }

    /// Appends the low `bits` bits of `value`.
    ///
    /// `bits` above 32 is clamped to 32; the values written by the encoder
    /// never exceed that.
    pub fn write_bits(&mut self, value: u32, bits: u32) {
        let bits = bits.min(32);
        if bits == 0 {
            return;
        }
        let masked = if bits == 32 {
            u64::from(value)
        } else {
            u64::from(value) & ((1u64 << bits) - 1)
        };
        self.acc |= masked << self.acc_bits;
        self.acc_bits += bits;
        self.bit_len += bits as usize;
        while self.acc_bits >= 8 {
            self.buf.push((self.acc & 0xff) as u8);
            self.acc >>= 8;
            self.acc_bits -= 8;
        }
    }

    /// Flushes the partial byte (zero padded) and returns the buffer.
    pub fn finish(mut self) -> Vec<u8> {
        if self.acc_bits > 0 {
            self.buf.push((self.acc & 0xff) as u8);
        }
        self.acc = 0;
        self.acc_bits = 0;
        self.buf
    }
}

/// Bounds-checked bit reader, least-significant-bit first.
#[derive(Clone, Debug)]
pub struct BitReader<'a> {
    bytes: &'a [u8],
    bit: usize,
}

impl<'a> BitReader<'a> {
    /// Wraps a packed byte slice.
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, bit: 0 }
    }

    /// Bits left to read.
    pub fn remaining_bits(&self) -> usize {
        self.bytes.len().saturating_mul(8).saturating_sub(self.bit)
    }

    /// Reads `bits` bits, or `None` when the slice is exhausted.
    ///
    /// `bits` above 32 is clamped to 32 for symmetry with
    /// [`BitWriter::write_bits`].
    pub fn read_bits(&mut self, bits: u32) -> Option<u32> {
        let bits = bits.min(32) as usize;
        if bits == 0 {
            return Some(0);
        }
        let end = self.bit.checked_add(bits)?;
        if end > self.bytes.len().checked_mul(8)? {
            return None;
        }
        let mut out: u64 = 0;
        let mut got = 0usize;
        while got < bits {
            let absolute = self.bit + got;
            let index = absolute / 8;
            let offset = absolute % 8;
            let take = (8 - offset).min(bits - got);
            let chunk = u64::from(self.bytes[index] >> offset) & ((1u64 << take) - 1);
            out |= chunk << got;
            got += take;
        }
        self.bit = end;
        Some(out as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varint_roundtrips_boundaries() {
        let values = [0u64, 1, 127, 128, 300, u32::MAX as u64, u64::MAX];
        let mut writer = ByteWriter::new();
        for value in values {
            writer.write_uvarint(value);
        }
        let bytes = writer.into_inner();
        let mut reader = ByteReader::new(&bytes);
        for value in values {
            assert_eq!(reader.read_uvarint().unwrap(), value);
        }
        assert!(reader.is_empty());
    }

    #[test]
    fn signed_varints_roundtrip_small_magnitudes_in_one_byte() {
        let values = [
            0i64,
            1,
            -1,
            2,
            -2,
            63,
            -64,
            64,
            -65,
            512_000,
            -512_000,
            i64::MIN,
            i64::MAX,
        ];
        let mut writer = ByteWriter::new();
        for value in values {
            writer.write_svarint(value);
        }
        let bytes = writer.into_inner();
        let mut reader = ByteReader::new(&bytes);
        for value in values {
            assert_eq!(reader.read_svarint().unwrap(), value);
        }
        assert!(reader.is_empty());
    }

    #[test]
    fn signed_varint_uses_one_byte_for_tick_noise() {
        let mut writer = ByteWriter::new();
        writer.write_svarint(3);
        writer.write_svarint(-3);
        assert_eq!(writer.len(), 2);
    }

    #[test]
    fn truncated_varint_is_an_error() {
        let bytes = [0x80u8, 0x80];
        let mut reader = ByteReader::new(&bytes);
        assert!(reader.read_uvarint().is_err());
    }

    #[test]
    fn overlong_varint_is_an_error() {
        let bytes = [0xffu8; 12];
        let mut reader = ByteReader::new(&bytes);
        assert!(reader.read_uvarint().is_err());
    }

    #[test]
    fn short_byte_read_is_an_error() {
        let bytes = [1u8];
        let mut reader = ByteReader::new(&bytes);
        assert!(reader.read_u16_le().is_err());
        assert_eq!(reader.position(), 0);
    }

    #[test]
    fn bits_are_little_endian_across_byte_boundaries() {
        let mut writer = BitWriter::new();
        writer.write_bits(0b1011, 4);
        writer.write_bits(0b1111_0000, 8);
        writer.write_bits(0xdead_beef, 32);
        assert_eq!(writer.bit_len(), 44);
        let bytes = writer.finish();
        let mut reader = BitReader::new(&bytes);
        assert_eq!(reader.read_bits(4).unwrap(), 0b1011);
        assert_eq!(reader.read_bits(8).unwrap(), 0b1111_0000);
        assert_eq!(reader.read_bits(32).unwrap(), 0xdead_beef);
        assert!(reader.remaining_bits() < 8);
    }

    #[test]
    fn byte_aligned_bit_reads_match_byte_reads() {
        let mut writer = ByteWriter::new();
        writer.write_u8(0x12);
        writer.write_u32_le(0xdead_beef);
        let bytes = writer.into_inner();
        let mut reader = BitReader::new(&bytes);
        assert_eq!(reader.read_bits(8).unwrap(), 0x12);
        // Least-significant byte first: 0xef.
        assert_eq!(reader.read_bits(8).unwrap(), 0xef);
        assert_eq!(reader.read_bits(24).unwrap(), 0xdeadbe);
    }

    #[test]
    fn reading_past_the_end_fails_without_advancing() {
        let bytes = [0u8; 1];
        let mut reader = BitReader::new(&bytes);
        assert_eq!(reader.read_bits(8).unwrap(), 0);
        assert!(reader.read_bits(1).is_none());
        assert_eq!(reader.remaining_bits(), 0);
    }

    #[test]
    fn zero_width_reads_are_free() {
        let bytes = [0u8; 1];
        let mut reader = BitReader::new(&bytes);
        assert_eq!(reader.read_bits(0).unwrap(), 0);
        assert_eq!(reader.remaining_bits(), 8);
    }
}
