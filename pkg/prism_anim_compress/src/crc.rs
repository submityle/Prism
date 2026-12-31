//! CRC-32 over the clip pages.
//!
//! The polynomial is the reflected IEEE 802.3 one (`0xEDB8_8320`) used by
//! Ethernet, PNG and zlib: bitwise identical on every platform, no tables
//! loaded at runtime, no dependencies.
//!
//! # Invariants
//!
//! - `crc32(&[]) == 0` and `crc32` is deterministic and endian-independent.
//! - A single flipped bit changes the checksum (the standard guarantees any
//!   burst of up to 32 bits is detected).

/// Reflected IEEE 802.3 polynomial.
const POLYNOMIAL: u32 = 0xEDB8_8320;

/// Builds the byte-at-a-time lookup table at compile time.
const fn build_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut index = 0usize;
    while index < 256 {
        let mut value = index as u32;
        let mut bit = 0;
        while bit < 8 {
            value = if value & 1 == 1 {
                POLYNOMIAL ^ (value >> 1)
            } else {
                value >> 1
            };
            bit += 1;
        }
        table[index] = value;
        index += 1;
    }
    table
}

/// Lookup table for [`crc32`].
static TABLE: [u32; 256] = build_table();

/// CRC-32 (IEEE) of `bytes`.
pub fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for byte in bytes {
        let index = ((crc ^ u32::from(*byte)) & 0xFF) as usize;
        crc = TABLE[index] ^ (crc >> 8);
    }
    crc ^ 0xFFFF_FFFF
}

#[cfg(test)]
mod tests {
    use super::crc32;

    #[test]
    fn matches_the_reference_vectors() {
        assert_eq!(crc32(b""), 0);
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(
            crc32(b"The quick brown fox jumps over the lazy dog"),
            0x414F_A339
        );
    }

    #[test]
    fn every_single_bit_flip_is_detected() {
        let data: Vec<u8> = (0..64u8).collect();
        let baseline = crc32(&data);
        for index in 0..data.len() {
            for bit in 0..8 {
                let mut mutated = data.clone();
                mutated[index] ^= 1 << bit;
                assert_ne!(crc32(&mutated), baseline, "bit {bit} of byte {index}");
            }
        }
    }
}
