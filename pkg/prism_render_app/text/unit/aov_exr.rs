//! CPU-side acceptance for the AOV set and its OpenEXR export (D1).
//!
//! Two things are proven here without a GPU: the radiance channels of an
//! [`AovSet`] sum to the combined image (the contract the composite also obeys),
//! and a set survives a write/read cycle — bit-exactly at `FLOAT` precision and
//! within half precision at `HALF`. The remaining tests are structural checks on
//! the emitted bytes, so a file that opens in an EXR reader is proven by the
//! container layout rather than by our own reader agreeing with our own writer.

use crate::aov::{AovChannel, AovError, AovSet, ExrPixelFormat};

/// A deterministic generator, so a failing case is always the same case.
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The next value in `[-4, 4)` with three decimal places of variety.
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let unit = ((self.0 >> 40) as f32) / (1_u32 << 24) as f32;
        unit * 8.0 - 4.0
    }
}

/// A set whose every sample is distinct, including alpha.
fn sample_set(width: u32, height: u32, seed: u64) -> AovSet {
    let mut random = Lcg::new(seed);
    let mut set = AovSet::new(width, height);
    for channel in AovChannel::ALL {
        let plane = set.layer_mut(channel);
        for texel in plane.iter_mut() {
            if channel.is_scalar() {
                // A scalar plane is replicated by construction, so the round-trip
                // can be bit-exact for it too.
                let value = random.next();
                *texel = [value, value, value, 1.0];
                continue;
            }
            for component in texel.iter_mut() {
                *component = random.next();
            }
        }
    }
    set
}

/// A set built so the radiance channels sum to a known combined image.
fn combining_set(width: u32, height: u32) -> (AovSet, Vec<[f32; 4]>) {
    let mut set = AovSet::new(width, height);
    let mut expected = vec![[0.0_f32; 4]; (width * height) as usize];
    for (layer_index, channel) in AovChannel::RADIANCE.into_iter().enumerate() {
        let scale = layer_index as f32 + 0.25;
        for (pixel, texel) in set.layer_mut(channel).iter_mut().enumerate() {
            let base = pixel as f32 * 0.5;
            *texel = [
                (base + scale) * 0.125,
                (base - scale) * 0.0625,
                base.mul_add(0.25, scale),
                if layer_index == 0 { 1.0 } else { 0.0 },
            ];
            expected[pixel][0] += texel[0];
            expected[pixel][1] += texel[1];
            expected[pixel][2] += texel[2];
            expected[pixel][3] = (expected[pixel][3] + texel[3]).min(1.0);
        }
    }
    (set, expected)
}

#[test]
fn radiance_layers_sum_to_combined() {
    let (set, expected) = combining_set(5, 3);
    let combined = set.combined();
    assert_eq!(combined.len(), expected.len());
    let mut max_deviation = 0.0_f32;
    for (actual, expected) in combined.iter().zip(&expected) {
        for component in 0..4 {
            max_deviation = max_deviation.max((actual[component] - expected[component]).abs());
        }
    }
    assert!(
        max_deviation <= 1e-6,
        "combined image deviates from the channel sum by {max_deviation}"
    );
}

#[test]
fn shadow_visibility_is_not_part_of_the_combined_sum() {
    let mut set = AovSet::new(4, 4);
    set.layer_mut(AovChannel::DirectDiffuse)[0] = [0.5, 0.25, 0.0, 1.0];
    for (pixel, texel) in set.layer_mut(AovChannel::ShadowVisibility).iter_mut().enumerate() {
        *texel = [pixel as f32, 1.0, 2.0, 3.0];
    }
    let combined = set.combined();
    assert_eq!(combined[0], [0.5, 0.25, 0.0, 1.0], "scalar plane leaked into the sum");
    for texel in &combined[1..] {
        assert_eq!(*texel, [0.0; 4], "an empty radiance plane contributed radiance");
    }
}

#[test]
fn float_roundtrip_is_bit_exact() {
    let set = sample_set(7, 5, 0xa01);
    let bytes = set.encode_exr(ExrPixelFormat::Float).expect("encode");
    let restored = AovSet::decode_exr(&bytes).expect("decode");
    assert_eq!((restored.width(), restored.height()), (set.width(), set.height()));
    for channel in AovChannel::ALL {
        let before = set.layer(channel);
        let after = restored.layer(channel);
        assert_eq!(before.len(), after.len());
        for (pixel, (before, after)) in before.iter().zip(after).enumerate() {
            for component in 0..4 {
                assert_eq!(
                    before[component].to_bits(),
                    after[component].to_bits(),
                    "{} pixel {pixel} component {component} changed bits: {} -> {}",
                    channel.name(),
                    before[component],
                    after[component]
                );
            }
        }
    }
}

#[test]
fn half_roundtrip_is_within_half_precision() {
    let set = sample_set(6, 4, 0x5eed);
    let bytes = set.encode_exr(ExrPixelFormat::Half).expect("encode");
    let restored = AovSet::decode_exr(&bytes).expect("decode");
    let mut max_relative = 0.0_f32;
    for channel in AovChannel::ALL {
        for (before, after) in set.layer(channel).iter().zip(restored.layer(channel)) {
            for component in 0..4 {
                let magnitude = before[component].abs().max(1e-3);
                max_relative =
                    max_relative.max((before[component] - after[component]).abs() / magnitude);
            }
        }
    }
    // Half floats keep 11 bits of mantissa: 2^-11 relative, plus one for rounding.
    assert!(max_relative <= 1e-3, "half round-trip deviated by {max_relative}");
}

#[test]
fn scalar_channel_uses_the_v_suffix_and_radiance_channels_use_rgba() {
    let set = sample_set(2, 2, 11);
    let bytes = set.encode_exr(ExrPixelFormat::Float).expect("encode");
    let text = |needle: &[u8]| bytes.windows(needle.len()).any(|window| window == needle);
    assert!(text(b"direct_diffuse.R\0"), "missing the direct diffuse red channel");
    assert!(text(b"direct_diffuse.A\0"), "missing the direct diffuse alpha channel");
    assert!(text(b"shadow_visibility.V\0"), "missing the scalar visibility channel");
    assert!(
        !text(b"shadow_visibility.R\0"),
        "the scalar channel must not be split into RGB(A)"
    );
    // 6 radiance channels x 4 components + 1 scalar channel.
    assert!(text(b"emission.B\0"));
}

/// Walks the header attributes and returns where the header terminator sits.
fn header_end(bytes: &[u8]) -> usize {
    let mut at = 8; // magic + version
    loop {
        let name_start = at;
        while bytes[at] != 0 {
            at += 1;
        }
        if at == name_start {
            return at + 1;
        }
        at += 1; // NUL
        while bytes[at] != 0 {
            at += 1;
        }
        at += 1; // NUL of the type name
        let size = i32::from_le_bytes(bytes[at..at + 4].try_into().expect("size")) as usize;
        at += 4 + size;
    }
}

#[test]
fn header_is_a_legal_single_part_scanline_image() {
    let width = 3_u32;
    let height = 2_u32;
    let set = sample_set(width, height, 7);
    let bytes = set.encode_exr(ExrPixelFormat::Float).expect("encode");

    assert_eq!(&bytes[0..4], &[0x76, 0x2f, 0x31, 0x01], "little-endian magic");
    assert_eq!(
        u32::from_le_bytes(bytes[4..8].try_into().expect("version")),
        2,
        "single-part scanline version"
    );

    let text = |needle: &[u8]| bytes.windows(needle.len()).any(|window| window == needle);
    assert!(text(b"channels\0chlist\0"), "channels attribute");
    assert!(text(b"compression\0compression\0\x01\0\0\0\x00"), "uncompressed attribute");
    assert!(text(b"dataWindow\0box2i\0"), "data window attribute");
    assert!(text(b"displayWindow\0box2i\0"), "display window attribute");
    assert!(text(b"lineOrder\0lineOrder\0"), "line order attribute");
    assert!(text(b"pixelAspectRatio\0float\0"), "pixel aspect attribute");
    assert!(text(b"screenWindowCenter\0v2f\0"), "screen window center attribute");
    assert!(text(b"screenWindowWidth\0float\0"), "screen window width attribute");

    // `channels` must be sorted by name, which the specification requires of a
    // writer. Check the payload by walking the channel list from its attribute.
    let channels_at = bytes
        .windows(b"channels\0chlist\0".len())
        .position(|window| window == b"channels\0chlist\0")
        .expect("channels attribute position")
        + b"channels\0chlist\0".len()
        + 4;
    let mut names = Vec::new();
    let mut cursor = channels_at;
    loop {
        let start = cursor;
        while bytes[cursor] != 0 {
            cursor += 1;
        }
        if cursor == start {
            break;
        }
        names.push(String::from_utf8(bytes[start..cursor].to_vec()).expect("channel name"));
        cursor += 1; // name NUL
        cursor += 4; // pixelType
        cursor += 4; // pLinear + 3 reserved
        cursor += 8; // x/y sampling
    }
    let expected = {
        let mut expected: Vec<String> = Vec::new();
        for channel in AovChannel::ALL {
            if channel.is_scalar() {
                expected.push(format!("{}.V", channel.name()));
            } else {
                for component in ["R", "G", "B", "A"] {
                    expected.push(format!("{}.{component}", channel.name()));
                }
            }
        }
        expected.sort();
        expected
    };
    assert_eq!(names, expected, "channel list is not the sorted AOV set");

    // Offset table: one absolute file offset per row, each pointing at a block
    // whose leading `i32` is that row and whose size field matches the row bytes.
    let table_at = header_end(&bytes);
    let channels = names.len();
    let row_bytes = width as usize * channels * 4;
    let block_bytes = 8 + row_bytes;
    let first_block = table_at + height as usize * 8;
    for row in 0..height as usize {
        let offset = u64::from_le_bytes(
            bytes[table_at + row * 8..table_at + row * 8 + 8]
                .try_into()
                .expect("offset"),
        ) as usize;
        assert_eq!(offset, first_block + row * block_bytes, "offset table row {row}");
        let y = i32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("y"));
        assert_eq!(y, row as i32, "scanline block says row {y} for row {row}");
        let size = i32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().expect("size"));
        assert_eq!(size as usize, row_bytes, "scanline block size at row {row}");
    }
    assert_eq!(
        bytes.len(),
        first_block + height as usize * block_bytes,
        "file length does not match the declared blocks"
    );
}

#[test]
fn file_roundtrip_through_the_filesystem() {
    let set = sample_set(4, 3, 99);
    let directory = std::env::temp_dir().join("prism-aov-exr-d1");
    std::fs::create_dir_all(&directory).expect("temp dir");
    let path = directory.join("roundtrip.exr");
    set.write_exr(&path).expect("write");
    let restored = AovSet::read_exr(&path).expect("read");
    assert_eq!(restored, set);
    let _ = std::fs::remove_file(&path);
}

/// Writes a sample file for an external EXR tool when `PRISM_AOV_EXR_SAMPLE` is
/// set to a path. The container is validated structurally above; a third-party
/// reader (`exrheader`, `oiiotool`, OpenImageIO) is the one check this test
/// cannot make from inside the process, so the bytes have to leave it.
#[test]
fn writes_a_sample_for_external_inspection() {
    let Some(path) = std::env::var_os("PRISM_AOV_EXR_SAMPLE") else {
        return;
    };
    let mut set = AovSet::new(4, 2);
    for (index, channel) in AovChannel::ALL.into_iter().enumerate() {
        for (pixel, texel) in set.layer_mut(channel).iter_mut().enumerate() {
            let value = (pixel as f32 + 1.0) * (index as f32 + 1.0) * 0.125;
            *texel = if channel.is_scalar() {
                [value, value, value, 1.0]
            } else {
                [value, value * 2.0, value * 4.0, 1.0]
            };
        }
    }
    set.write_exr(path).expect("write sample");
}

#[test]
fn wrong_magic_is_rejected() {
    let mut bytes = AovSet::new(1, 1).encode_exr(ExrPixelFormat::Float).expect("encode");
    bytes[0] = 0;
    match AovSet::decode_exr(&bytes) {
        Err(AovError::InvalidMagic(_)) => {}
        other => panic!("expected InvalidMagic, got {other:?}"),
    }
}

#[test]
fn multi_part_version_is_rejected() {
    let mut bytes = AovSet::new(1, 1).encode_exr(ExrPixelFormat::Float).expect("encode");
    bytes[4..8].copy_from_slice(&(2_u32 | 0x1000).to_le_bytes());
    match AovSet::decode_exr(&bytes) {
        Err(AovError::UnsupportedVersion(_)) => {}
        other => panic!("expected UnsupportedVersion, got {other:?}"),
    }
}

#[test]
fn compressed_file_is_rejected() {
    let mut bytes = AovSet::new(1, 1).encode_exr(ExrPixelFormat::Float).expect("encode");
    let at = bytes
        .windows(b"compression\0compression\0".len())
        .position(|window| window == b"compression\0compression\0")
        .expect("compression attribute")
        + b"compression\0compression\0".len()
        + 4;
    bytes[at] = 3; // ZIP_COMPRESSION
    match AovSet::decode_exr(&bytes) {
        Err(AovError::Unsupported(_)) => {}
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn truncated_file_is_rejected() {
    let bytes = AovSet::new(2, 2).encode_exr(ExrPixelFormat::Float).expect("encode");
    match AovSet::decode_exr(&bytes[..bytes.len() / 2]) {
        Err(AovError::Truncated { .. }) | Err(AovError::InvalidScanlineBlock { .. }) => {}
        other => panic!("expected a truncation error, got {other:?}"),
    }
}

#[test]
fn empty_extent_is_rejected() {
    match AovSet::new(0, 4).encode_exr(ExrPixelFormat::Float) {
        Err(AovError::InvalidDataWindow) => {}
        other => panic!("expected InvalidDataWindow, got {other:?}"),
    }
}
