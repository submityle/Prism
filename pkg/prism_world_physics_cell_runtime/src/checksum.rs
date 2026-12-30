//! Deterministic frame checksums shared by the cell codecs.
//!
//! Two digests with different jobs:
//!
//! * [`crc32`] guards every encoded frame. It detects corruption, not malicious
//!   alteration, so a frame that passes it is still treated as untrusted input.
//! * [`Fnv1a64`] is the canonical content hash of a decoded payload: stable
//!   across processes, platforms and runs, and independent of the header. Two
//!   cells with the same hash carry byte-identical geometry.
//!
//! Neither digest is a security primitive.

// A compile-time table keeps large derived-cell CRC scans to one lookup/byte.
const CRC_TABLE: [u32; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut value = i as u32;
        let mut bit = 0;
        while bit < 8 {
            value = (value >> 1) ^ if value & 1 != 0 { 0xedb8_8320 } else { 0 };
            bit += 1;
        }
        table[i] = value;
        i += 1;
    }
    table
};

/// Returns the CRC32 (IEEE) of `bytes`.
pub(crate) fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for byte in bytes {
        crc = (crc >> 8) ^ CRC_TABLE[((crc ^ u32::from(*byte)) & 255) as usize];
    }
    !crc
}

/// Incremental FNV-1a 64-bit hash.
///
/// Fed field by field in wire order, it is the identity of the payload body: the
/// encoder hashes the bytes it just wrote and the decoder hashes the bytes it
/// just read, so the two can never drift.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fnv1a64 {
    state: u64,
}

impl Fnv1a64 {
    /// FNV-1a 64-bit offset basis.
    const BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    /// FNV-1a 64-bit prime.
    const PRIME: u64 = 0x100_0000_01b3;

    /// Starts a fresh hash.
    pub(crate) const fn new() -> Self {
        Self { state: Self::BASIS }
    }

    /// Feeds one byte run.
    pub(crate) fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.state ^= u64::from(*byte);
            self.state = self.state.wrapping_mul(Self::PRIME);
        }
    }

    /// Returns the final digest.
    pub(crate) const fn finish(self) -> u64 {
        self.state
    }
}
