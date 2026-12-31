//! Host-shareable layout helpers shared by the animation kernels.
//!
//! `WGSL` has no 16-bit integer scalar type — the portable core subset defines
//! only `i32`, `u32` and `f32` — so a `u16x4` joint-index or VAT-code tuple
//! cannot be declared as `vec4<u16>` in the shader. Rather than widening every
//! index to four `u32` lanes (doubling the upload bandwidth of the exact data
//! the design doc budgets at 2 MiB/frame), the kernels keep the *authored* tuple
//! at its natural `u16x4` size — eight bytes — and read it as two packed `u32`
//! words, decoding lanes with shifts and masks.
//!
//! That keeps three properties the design depends on:
//!
//! * The byte layout stays exactly `u16x4` (8 bytes per vertex), so the host
//!   side can upload an authored index buffer unchanged in size.
//! * No alignment hazard: the packed words are `u32`, four-byte aligned, so a
//!   `Vec<u32>` upload is valid without depending on the source tuple's
//!   alignment.
//! * The decode is integer-only (`&`, `>>`), so it is exact and identical on
//!   `CPU` and `GPU` — unlike a float round-trip it cannot introduce drift.
//!
//! [`pack_u16x4`] is the host-side packer; [`unpack_u16x4`] is its inverse, kept
//! for tests and for diagnosing a readback. Both kernels (see [`crate::skinning`]
//! and [`crate::vat_decode`]) read the packed stream the same way: lane `i` of
//! vertex `v` lives in word `v * 2 + i / 2`, low half for even `i`, high half for
//! odd `i`.
//!
//! [`palette_columns`] flattens a model-space joint palette into the column
//! order `WGSL`'s `mat4x4<f32>` expects, so the host never has to know how the
//! shader lays a matrix out.
//!
//! Provenance: standard `u16` lane packing plus `wgpu` storage-buffer layout
//! rules; no Unreal Engine source or derived code.

use prism_math::Mat4;

/// Number of `u32` words one packed `u16x4` tuple occupies.
pub const WORDS_PER_U16X4: usize = 2;

/// Packs a batch of `u16x4` tuples into the `u32` word stream the kernels read.
///
/// Tuple `v` becomes words `2v` (lanes 0 and 1) and `2v + 1` (lanes 2 and 3),
/// low half first, which is the layout [`unpack_u16x4`] and the shaders' shared
/// `packed_lane` helper both assume. The result is exactly half the tuple count
/// in bytes (`words.len() * 4 == tuples.len() * 8`), so an eight-byte `u16x4`
/// vertex stays an eight-byte vertex on the wire.
///
/// # Examples
///
/// ```
/// use prism_anim_gpu::layout::pack_u16x4;
///
/// let words = pack_u16x4(&[[1, 2, 3, 4], [5, 6, 7, 8]]);
/// assert_eq!(words.len(), 4);
/// assert_eq!(words[0] & 0xffff, 1);
/// assert_eq!(words[0] >> 16, 2);
/// assert_eq!(words[3] >> 16, 8);
/// ```
#[must_use]
pub fn pack_u16x4(tuples: &[[u16; 4]]) -> Vec<u32> {
    let mut words = Vec::with_capacity(tuples.len() * WORDS_PER_U16X4);
    for tuple in tuples {
        words.push(u32::from(tuple[0]) | (u32::from(tuple[1]) << 16));
        words.push(u32::from(tuple[2]) | (u32::from(tuple[3]) << 16));
    }
    words
}

/// Unpacks one `u16x4` tuple out of the word stream [`pack_u16x4`] produced.
///
/// Returns [`None`] when `tuple` is out of range for `words`, so a truncated
/// buffer degrades to an omitted vertex instead of a panic.
#[must_use]
pub fn unpack_u16x4(words: &[u32], tuple: usize) -> Option<[u16; 4]> {
    let lo = *words.get(tuple * WORDS_PER_U16X4)?;
    let hi = *words.get(tuple * WORDS_PER_U16X4 + 1)?;
    Some([lane(lo, 0), lane(lo, 1), lane(hi, 0), lane(hi, 1)])
}

/// Extracts 16-bit lane `i` of a packed word: low half for even `i`, high for odd.
fn lane(word: u32, i: u32) -> u16 {
    if i.is_multiple_of(2) {
        (word & 0xffff) as u16
    } else {
        (word >> 16) as u16
    }
}

/// Flattens a model-space joint palette into `WGSL` `mat4x4<f32>` columns.
///
/// Each input matrix becomes four consecutive `vec4` columns in the returned
/// stream, so the whole `Vec` casts straight into an `array<mat4x4<f32>>`
/// storage buffer (64 bytes per joint) which the shader multiplies on the left
/// (`m * v`, column-major), matching [`Mat4`]'s own convention. Composing the
/// columns here keeps the `Mat4` -> buffer conversion in one documented place
/// instead of being re-derived inside every kernel.
#[must_use]
pub fn palette_columns(palette: &[Mat4]) -> Vec<[[f32; 4]; 4]> {
    palette
        .iter()
        .map(|m| {
            [
                m.x_axis.to_array(),
                m.y_axis.to_array(),
                m.z_axis.to_array(),
                m.w_axis.to_array(),
            ]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_preserves_every_lane() {
        let tuples = [
            [0u16, 1, 2, 3],
            [65535, 32768, 7, 513],
            [65535, 65535, 0, 0],
        ];
        let words = pack_u16x4(&tuples);
        assert_eq!(words.len(), tuples.len() * WORDS_PER_U16X4);
        for (i, &tuple) in tuples.iter().enumerate() {
            assert_eq!(unpack_u16x4(&words, i), Some(tuple));
        }
    }

    #[test]
    fn packing_is_eight_bytes_per_tuple() {
        let tuples = [[1u16, 2, 3, 4]];
        assert_eq!(
            pack_u16x4(&tuples).len() * size_of::<u32>(),
            tuples.len() * size_of::<[u16; 4]>(),
        );
    }

    #[test]
    fn unpacking_a_truncated_stream_yields_none() {
        let words = pack_u16x4(&[[9u16, 8, 7, 6]]);
        assert_eq!(unpack_u16x4(&words, 0), Some([9, 8, 7, 6]));
        assert_eq!(unpack_u16x4(&words, 1), None);
        assert_eq!(unpack_u16x4(&[], 0), None);
    }

    #[test]
    fn palette_columns_round_trips_a_known_matrix() {
        let m = Mat4::from_cols_array(&[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
        ]);
        let cols = palette_columns(&[m]);
        assert_eq!(cols.len(), 1);
        assert_eq!(cols[0][0], [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(cols[0][1], [5.0, 6.0, 7.0, 8.0]);
        assert_eq!(cols[0][2], [9.0, 10.0, 11.0, 12.0]);
        assert_eq!(cols[0][3], [13.0, 14.0, 15.0, 16.0]);
    }
}
