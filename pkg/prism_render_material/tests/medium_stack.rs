//! Integration tests for the absolute medium-stack IR.
//!
//! These exercise only the public surface of
//! [`prism_render_material::medium_stack`]: the record encoding, the identity
//! hash, the bound and field contracts, and the `Beer-Lambert` quantities. The
//! numbers are hand-computable on purpose — every expected value below is
//! written down next to the arithmetic that produced it.

use prism_render_material::medium_stack::{
    MAX_MEDIUM_STACK_BYTES, MAX_MEDIUM_STACK_LAYERS, MAX_MEDIUM_STACK_NAME_BYTES, MEDIUM_LAYER_BYTES,
    MEDIUM_STACK_VERSION, MediumField, MediumLayer, MediumStack, MediumStackError, MediumSubstrate,
    MediumTarget,
};
use prism_render_material::optical::ExteriorMedium;

/// Relative tolerance for float comparisons that are not exact by construction.
const TOLERANCE: f32 = 1.0e-6;

#[track_caller]
fn close(actual: f32, expected: f32, tolerance: f32, what: &str) {
    let difference = (actual - expected).abs();
    assert!(
        difference <= tolerance * expected.abs().max(1.0),
        "{what}: got {actual}, expected {expected} (difference {difference})"
    );
}

/// Air or vacuum exterior, the common case in these tests.
fn air() -> ExteriorMedium {
    ExteriorMedium::new(1.0, [0.0; 3], 0.0).expect("vacuum exterior")
}

/// A glass layer with the given coefficients and thickness.
fn glass(sigma_a: [f32; 3], sigma_s: [f32; 3], thickness: f32) -> MediumLayer {
    MediumLayer::new(1.5, sigma_a, sigma_s, thickness).expect("valid glass layer")
}

/// A one-layer stack: glass over an opaque substrate, in air.
fn glass_stack(name: &str) -> MediumStack {
    let mut stack = MediumStack::new(
        name,
        air(),
        MediumSubstrate::Opaque { ior: 1.5 },
    )
    .expect("valid stack");
    stack
        .push(glass([0.1, 0.2, 0.3], [0.4, 0.5, 0.6], 2.0))
        .expect("valid layer");
    stack
}

/// Byte offset where a record's name field starts.
const NAME_OFFSET: usize = 5;
/// Byte offset of the name-length prefix.
const NAME_LENGTH_OFFSET: usize = 1;

/// Byte offset of the substrate tag for a record with `name_bytes` name bytes.
fn substrate_tag_offset(name_bytes: usize) -> usize {
    NAME_OFFSET + name_bytes + 4 + 12 + 4
}

/// Byte offset of the layer-count byte for a record with `name_bytes` name
/// bytes and an opaque (4-byte index) substrate.
fn layer_count_offset_opaque(name_bytes: usize) -> usize {
    substrate_tag_offset(name_bytes) + 1 + 4
}

#[test]
fn layer_derived_quantities_match_hand_computed_values() {
    // sigma_t = sigma_a + sigma_s = (0.5, 0.7, 0.9); albedo = sigma_s / sigma_t;
    // mean free path = 1 / sigma_t; d = 2 m so the normal-incidence optical
    // depth is (1.0, 1.4, 1.8) and exp(-x) is the transmittance.
    let layer = glass([0.1, 0.2, 0.3], [0.4, 0.5, 0.6], 2.0);
    assert_eq!(layer.ior(), 1.5);
    assert_eq!(layer.thickness(), 2.0);
    // sigma_a + sigma_s in f32 leaves 0.90000004 in the blue channel, so this is
    // compared per channel rather than bitwise.
    let sigma_t = layer.sigma_t();
    for (channel, expected) in [0.5f32, 0.7, 0.9].into_iter().enumerate() {
        close(sigma_t[channel], expected, TOLERANCE, "sigma_t");
    }
    close(layer.albedo()[0], 0.8, TOLERANCE, "albedo red");
    close(layer.albedo()[1], 0.714_285_7, TOLERANCE, "albedo green");
    close(layer.albedo()[2], 0.666_666_7, TOLERANCE, "albedo blue");
    close(layer.mean_free_path()[0], 2.0, TOLERANCE, "mfp red");
    close(layer.mean_free_path()[1], 1.428_571_4, TOLERANCE, "mfp green");
    close(layer.mean_free_path()[2], 1.111_111_1, TOLERANCE, "mfp blue");
    assert!(!layer.is_non_scattering());
    assert!(!layer.is_lossless());
    assert!(!layer.is_infinitesimal());

    let normal = layer.attenuation(1.0);
    close(normal[0], 0.367_879_44, TOLERANCE, "T red at normal");
    close(normal[1], 0.246_596_96, TOLERANCE, "T green at normal");
    close(normal[2], 0.165_298_89, TOLERANCE, "T blue at normal");

    // A cosine of 0.5 doubles the path, so the exponent is -4 * sigma_t:
    // exp(-2, -2.8, -3.6) = (0.13533528, 0.06081006, 0.02732372).
    let oblique = layer.attenuation(0.5);
    close(oblique[0], 0.135_335_28, TOLERANCE, "T red at 0.5");
    close(oblique[1], 0.060_810_06, TOLERANCE, "T green at 0.5");
    close(oblique[2], 0.027_323_72, TOLERANCE, "T blue at 0.5");

    // Degenerate limits: a cosine at or past normal is treated as normal, a
    // cosine at or below zero is the infinite-path limit, and a zero-thickness
    // layer transmits everything.
    assert_eq!(layer.attenuation(1.5), normal);
    assert_eq!(layer.attenuation(0.0), [0.0; 3]);
    assert_eq!(layer.attenuation(-1.0), [0.0; 3]);
    assert_eq!(layer.attenuation(f32::NAN), [0.0; 3]);

    let empty = glass([0.0; 3], [0.0; 3], 0.0);
    assert!(empty.is_lossless());
    assert!(empty.is_non_scattering());
    assert!(empty.is_infinitesimal());
    assert_eq!(empty.attenuation(0.25), [1.0; 3]);
    assert_eq!(empty.mean_free_path(), [f32::INFINITY; 3]);
    assert_eq!(empty.albedo(), [0.0; 3]);
}

#[test]
fn invalid_layer_fields_report_stable_codes() {
    // NaN is detected with is_finite, never with ==, so a NaN payload cannot
    // slip past the comparison-based checks.
    assert_eq!(
        MediumLayer::new(f32::NAN, [0.0; 3], [0.0; 3], 1.0).expect_err("NaN index"),
        MediumStackError::NonFinite {
            target: MediumTarget::Layer(0),
            field: MediumField::Ior,
        }
    );
    // A valid layer revalidates clean; the error shape above is the same one a
    // caller gets from `validate` on a layer it did not build itself.
    let valid = MediumLayer::new(1.5, [0.0; 3], [0.0; 3], 1.0).expect("valid");
    assert!(valid.validate().is_ok());
    assert_eq!(
        MediumLayer::new(f32::INFINITY, [0.0; 3], [0.0; 3], 1.0)
            .expect_err("infinite index"),
        MediumStackError::NonFinite {
            target: MediumTarget::Layer(0),
            field: MediumField::Ior,
        }
    );

    let zero_index = MediumLayer::new(0.0, [0.0; 3], [0.0; 3], 1.0).expect_err("zero index");
    assert_eq!(zero_index.code(), "non_positive_ior");
    assert_eq!(
        zero_index,
        MediumStackError::NonPositiveIor {
            target: MediumTarget::Layer(0),
            value: 0.0,
        }
    );

    // -0.0 compares equal to 0.0 but encodes to different bytes, so it is
    // rejected to keep the record and the hash canonical.
    let negative_zero = MediumLayer::new(1.5, [0.0; 3], [0.0; 3], -0.0).expect_err("-0.0 thickness");
    assert_eq!(negative_zero.code(), "negative_zero");
    assert_eq!(
        negative_zero,
        MediumStackError::NegativeZero {
            target: MediumTarget::Layer(0),
            field: MediumField::Thickness,
        }
    );

    let negative_absorption = MediumLayer::new(1.5, [-0.1, 0.0, 0.0], [0.0; 3], 1.0)
        .expect_err("negative absorption");
    assert_eq!(negative_absorption.code(), "negative_coefficient");
    assert_eq!(
        negative_absorption,
        MediumStackError::NegativeCoefficient {
            target: MediumTarget::Layer(0),
            field: MediumField::Absorption,
            value: -0.1,
        }
    );

    let infinite_scattering = MediumLayer::new(1.5, [0.0; 3], [0.0, f32::INFINITY, 0.0], 1.0)
        .expect_err("infinite scattering");
    assert_eq!(
        infinite_scattering,
        MediumStackError::NonFinite {
            target: MediumTarget::Layer(0),
            field: MediumField::Scattering,
        }
    );

    let negative_thickness =
        MediumLayer::new(1.5, [0.0; 3], [0.0; 3], -1.0).expect_err("negative thickness");
    assert_eq!(
        negative_thickness,
        MediumStackError::NegativeThickness {
            target: MediumTarget::Layer(0),
            value: -1.0,
        }
    );

    // A layer does not know where it will live, so the stack rewrites the
    // target index when it reports a layer it rejected. `at_layer` is that
    // rewrite, and it preserves the reason and the value.
    let mut stack = MediumStack::new("two", air(), MediumSubstrate::Transmissive).expect("stack");
    stack.push(glass([1.0; 3], [0.0; 3], 1.0)).expect("first");
    assert_eq!(
        MediumStackError::NegativeThickness {
            target: MediumTarget::Layer(0),
            value: -2.0,
        }
        .at_layer(1),
        MediumStackError::NegativeThickness {
            target: MediumTarget::Layer(1),
            value: -2.0,
        }
    );
    // A layer cannot be built invalid (the constructor validates), so the only
    // insertion the stack itself can refuse is the layer-count cap; that case is
    // covered in `layer_count_is_capped_at_sixty_four`.
    stack.push(glass([1.0; 3], [0.0; 3], 1.0)).expect("second");
    assert_eq!(stack.len(), 2);
}

#[test]
fn stack_identity_bounds_are_enforced() {
    assert_eq!(
        MediumStack::new("", air(), MediumSubstrate::Transmissive).expect_err("empty name"),
        MediumStackError::EmptyStackName
    );
    let longest = "a".repeat(MAX_MEDIUM_STACK_NAME_BYTES);
    MediumStack::new(longest, air(), MediumSubstrate::Transmissive).expect("96-byte name fits");

    let too_long = "a".repeat(MAX_MEDIUM_STACK_NAME_BYTES + 1);
    let error =
        MediumStack::new(too_long, air(), MediumSubstrate::Transmissive).expect_err("97 bytes");
    assert_eq!(error.code(), "stack_name_too_long");
    assert_eq!(
        error,
        MediumStackError::StackNameTooLong {
            found: MAX_MEDIUM_STACK_NAME_BYTES + 1,
            max: MAX_MEDIUM_STACK_NAME_BYTES,
        }
    );
    assert_eq!(error.limit_name(), Some("max_name_bytes"));
    assert!(error.to_string().contains("stack_name_too_long"));

    // A rejected substrate index is reported against the substrate, not a layer.
    let bad_substrate = MediumSubstrate::Opaque { ior: 0.0 }.validate().expect_err("zero index");
    assert_eq!(bad_substrate.code(), "non_positive_ior");
    assert_eq!(
        bad_substrate,
        MediumStackError::NonPositiveIor {
            target: MediumTarget::Substrate,
            value: 0.0,
        }
    );
    assert!(MediumSubstrate::Transmissive.validate().is_ok());
    assert_eq!(
        MediumSubstrate::Opaque { ior: 1.5 }.ior(),
        Some(1.5)
    );
    assert_eq!(MediumSubstrate::Transmissive.ior(), None);
    assert!(MediumSubstrate::Transmissive.is_transmissive());
    assert_eq!(MediumSubstrate::Transmissive.tag(), 1);
    assert_eq!(MediumSubstrate::Opaque { ior: 1.5 }.tag(), 0);
}

#[test]
fn layer_count_is_capped_at_sixty_four() {
    let mut stack = MediumStack::new("cap", air(), MediumSubstrate::Transmissive).expect("stack");
    for index in 0..MAX_MEDIUM_STACK_LAYERS {
        stack
            .push(glass([0.01 * index as f32, 0.0, 0.0], [0.0; 3], 0.001))
            .expect("within the cap");
    }
    assert_eq!(stack.len(), MAX_MEDIUM_STACK_LAYERS);
    let error = stack
        .push(glass([0.0; 3], [0.0; 3], 0.001))
        .expect_err("the sixty-fifth layer is refused");
    assert_eq!(error.code(), "too_many_layers");
    assert_eq!(error.limit_name(), Some("max_layers"));
    assert_eq!(
        error,
        MediumStackError::TooManyLayers {
            found: MAX_MEDIUM_STACK_LAYERS + 1,
            max: MAX_MEDIUM_STACK_LAYERS,
        }
    );
    assert_eq!(stack.len(), MAX_MEDIUM_STACK_LAYERS, "the cap is not overshot");

    // A maximal record still fits the byte budget: version(1) + name length(4)
    // + "cap"(3) + exterior(4 + 12 + 4) + transmissive tag(1) + layer count(1)
    // + 64 * 32 = 2078, well under the 64 KiB cap.
    let bytes = stack.to_bytes().expect("encodes");
    assert_eq!(
        bytes.len(),
        1 + 4 + 3 + 4 + 12 + 4 + 1 + 1 + MEDIUM_LAYER_BYTES * MAX_MEDIUM_STACK_LAYERS
    );
    assert!(bytes.len() <= MAX_MEDIUM_STACK_BYTES);
}

#[test]
fn content_hash_is_stable_rename_invariant_and_order_sensitive() {
    let first = glass_stack("first");
    let same = glass_stack("first");
    let renamed = glass_stack("second");
    assert_eq!(
        first.content_hash(),
        same.content_hash(),
        "identical content hashes identically"
    );
    assert_eq!(
        first.content_hash(),
        renamed.content_hash(),
        "the authoring name is not physical content"
    );
    assert_ne!(first.content_hash(), 0, "the fingerprint is not degenerate");

    // Order matters: swapping two layers changes the physical volume.
    let mut swapped = MediumStack::new("first", air(), MediumSubstrate::Opaque { ior: 1.5 })
        .expect("stack");
    swapped
        .push(glass([0.4, 0.5, 0.6], [0.1, 0.2, 0.3], 2.0))
        .expect("layer");
    let mut reverse = MediumStack::new("first", air(), MediumSubstrate::Opaque { ior: 1.5 })
        .expect("stack");
    reverse
        .push(glass([0.4, 0.5, 0.6], [0.1, 0.2, 0.3], 2.0))
        .expect("layer");
    assert_eq!(
        swapped.content_hash(),
        reverse.content_hash(),
        "the same content hashes the same regardless of construction path"
    );
    // Same two layers, opposite order: the fingerprint must differ.
    let mut ordered = MediumStack::new("first", air(), MediumSubstrate::Opaque { ior: 1.5 })
        .expect("stack");
    ordered.push(glass([0.1, 0.2, 0.3], [0.4, 0.5, 0.6], 2.0)).expect("a");
    ordered.push(glass([0.7; 3], [0.0; 3], 1.0)).expect("b");
    let mut flipped = MediumStack::new("first", air(), MediumSubstrate::Opaque { ior: 1.5 })
        .expect("stack");
    flipped.push(glass([0.7; 3], [0.0; 3], 1.0)).expect("b");
    flipped.push(glass([0.1, 0.2, 0.3], [0.4, 0.5, 0.6], 2.0)).expect("a");
    assert_eq!(ordered.len(), flipped.len());
    assert_ne!(
        ordered.content_hash(),
        flipped.content_hash(),
        "layer order is part of the content"
    );

    // Every physical field participates: change one coefficient by one ulp-ish
    // step and the hash must change.
    let mut perturbed = MediumStack::new("first", air(), MediumSubstrate::Opaque { ior: 1.5 })
        .expect("stack");
    perturbed
        .push(glass([0.1, 0.2, 0.300_000_1], [0.4, 0.5, 0.6], 2.0))
        .expect("layer");
    assert_ne!(first.content_hash(), perturbed.content_hash());

    // The substrate tag participates too.
    let mut transmissive = MediumStack::new("first", air(), MediumSubstrate::Transmissive)
        .expect("stack");
    transmissive
        .push(glass([0.1, 0.2, 0.3], [0.4, 0.5, 0.6], 2.0))
        .expect("layer");
    assert_ne!(first.content_hash(), transmissive.content_hash());
}

#[test]
fn serialization_round_trips_with_the_documented_length() {
    let stack = glass_stack("glass"); // 5 name bytes, opaque substrate, 1 layer
    let bytes = stack.to_bytes().expect("encodes");
    // version(1) | name length(4) | name(5) | exterior ior(4) | exterior
    // absorption(12) | exterior thickness(4) | substrate tag(1) | substrate
    // ior(4) | layer count(1) | 1 layer(32) = 68.
    assert_eq!(bytes.len(), 1 + 4 + 5 + 4 + 12 + 4 + 1 + 4 + 1 + MEDIUM_LAYER_BYTES);
    assert_eq!(bytes[0], MEDIUM_STACK_VERSION);
    assert_eq!(
        u32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]) as usize,
        5
    );
    assert_eq!(&bytes[NAME_OFFSET..NAME_OFFSET + 5], b"glass");
    assert_eq!(bytes[substrate_tag_offset(5)], 0, "opaque substrate tag");
    assert_eq!(bytes[layer_count_offset_opaque(5)], 1, "one layer");

    let decoded = MediumStack::from_bytes(&bytes).expect("decodes");
    assert_eq!(decoded.stack_name(), stack.stack_name());
    assert_eq!(decoded.layers(), stack.layers());
    assert_eq!(decoded.substrate(), stack.substrate());
    assert_eq!(decoded.exterior().ior(), stack.exterior().ior());
    assert_eq!(
        decoded.exterior().absorption(),
        stack.exterior().absorption()
    );
    assert_eq!(decoded.content_hash(), stack.content_hash());
    assert_eq!(decoded.to_bytes().expect("re-encodes"), bytes);

    // A transmissive substrate drops the 4-byte index but is otherwise the same.
    let mut clear = MediumStack::new("glass", air(), MediumSubstrate::Transmissive)
        .expect("stack");
    clear
        .push(glass([0.1, 0.2, 0.3], [0.4, 0.5, 0.6], 2.0))
        .expect("layer");
    let clear_bytes = clear.to_bytes().expect("encodes");
    assert_eq!(clear_bytes.len(), bytes.len() - 4);
    assert_eq!(clear_bytes[substrate_tag_offset(5)], 1);
    let clear_decoded = MediumStack::from_bytes(&clear_bytes).expect("decodes");
    assert_eq!(clear_decoded.substrate(), MediumSubstrate::Transmissive);
    assert_eq!(clear_decoded.content_hash(), clear.content_hash());
}

#[test]
fn malformed_records_are_rejected_without_panics() {
    // An empty input needs one byte and has none.
    assert_eq!(
        MediumStack::from_bytes(&[]).expect_err("empty input"),
        MediumStackError::Truncated {
            needed: 1,
            available: 0
        }
    );

    // A future version is refused rather than guessed at.
    let mut future = glass_stack("glass").to_bytes().expect("encodes");
    future[0] = 2;
    assert_eq!(
        MediumStack::from_bytes(&future).expect_err("version 2"),
        MediumStackError::UnsupportedVersion { found: 2 }
    );

    // The byte budget is checked before anything is parsed, so an oversized
    // record cannot be used to exhaust memory.
    let oversized = vec![0u8; MAX_MEDIUM_STACK_BYTES + 1];
    assert_eq!(
        MediumStack::from_bytes(&oversized).expect_err("oversized"),
        MediumStackError::ByteLimitExceeded {
            found: MAX_MEDIUM_STACK_BYTES + 1,
            max: MAX_MEDIUM_STACK_BYTES,
        }
    );

    // A declared name length past the cap is refused before it is used.
    let mut huge_name = vec![MEDIUM_STACK_VERSION, 0xFF, 0xFF, 0xFF, 0xFF];
    assert_eq!(
        MediumStack::from_bytes(&huge_name).expect_err("huge name"),
        MediumStackError::StackNameTooLong {
            found: u32::MAX as usize,
            max: MAX_MEDIUM_STACK_NAME_BYTES,
        }
    );

    // A name that promises more bytes than the record holds is truncated.
    huge_name = vec![MEDIUM_STACK_VERSION, 5, 0, 0, 0, b'a'];
    assert_eq!(
        MediumStack::from_bytes(&huge_name).expect_err("short name"),
        MediumStackError::Truncated {
            needed: 5,
            available: 1
        }
    );

    // Invalid UTF-8 in the name is named as such, not silently dropped.
    let bad_utf8 = vec![MEDIUM_STACK_VERSION, 2, 0, 0, 0, 0xFF, 0xFE];
    assert_eq!(
        MediumStack::from_bytes(&bad_utf8).expect_err("bad utf8"),
        MediumStackError::InvalidUtf8Name
    );

    // An unknown substrate discriminator is reported with the value found.
    let mut bad_tag = glass_stack("glass").to_bytes().expect("encodes");
    bad_tag[substrate_tag_offset(5)] = 7;
    assert_eq!(
        MediumStack::from_bytes(&bad_tag).expect_err("tag 7"),
        MediumStackError::InvalidSubstrateTag { found: 7 }
    );

    // More layers than the cap is refused from the count byte alone, without
    // requiring the bytes to be present.
    let mut too_many = glass_stack("glass").to_bytes().expect("encodes");
    too_many[layer_count_offset_opaque(5)] = 65;
    assert_eq!(
        MediumStack::from_bytes(&too_many).expect_err("65 layers"),
        MediumStackError::TooManyLayers {
            found: 65,
            max: MAX_MEDIUM_STACK_LAYERS,
        }
    );

    // A layer count that claims more bytes than remain is truncated with the
    // exact shortfall.
    let mut short_layers = glass_stack("glass").to_bytes().expect("encodes");
    short_layers.truncate(short_layers.len() - 4);
    assert_eq!(
        MediumStack::from_bytes(&short_layers).expect_err("short layer"),
        MediumStackError::Truncated {
            needed: MEDIUM_LAYER_BYTES,
            available: MEDIUM_LAYER_BYTES - 4,
        }
    );

    // A NaN payload is re-validated on decode and reported against the layer
    // index, so a hostile record cannot install a NaN into the volume.
    let mut nan_layer = glass_stack("glass").to_bytes().expect("encodes");
    let layer_start = layer_count_offset_opaque(5) + 1;
    nan_layer[layer_start..layer_start + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert_eq!(
        MediumStack::from_bytes(&nan_layer).expect_err("NaN layer index"),
        MediumStackError::NonFinite {
            target: MediumTarget::Layer(0),
            field: MediumField::Ior,
        }
    );

    // A negative -0.0 thickness is canonicalised away on decode as well.
    let mut negative_zero = glass_stack("glass").to_bytes().expect("encodes");
    let thickness_start = layer_start + 4 + 12 + 12;
    negative_zero[thickness_start..thickness_start + 4]
        .copy_from_slice(&(-0.0f32).to_le_bytes());
    assert_eq!(
        MediumStack::from_bytes(&negative_zero).expect_err("-0.0 thickness"),
        MediumStackError::NegativeZero {
            target: MediumTarget::Layer(0),
            field: MediumField::Thickness,
        }
    );

    // An exterior index of zero cannot come from the safe constructor, so it is
    // only reachable through raw bytes; it is reported as such.
    let mut zero_exterior = glass_stack("glass").to_bytes().expect("encodes");
    let exterior_ior = NAME_OFFSET + 5;
    zero_exterior[exterior_ior..exterior_ior + 4].copy_from_slice(&0.0f32.to_le_bytes());
    assert_eq!(
        MediumStack::from_bytes(&zero_exterior).expect_err("zero exterior"),
        MediumStackError::InvalidExteriorMedium
    );

    // Trailing bytes are refused so decoding stays injective.
    let mut trailing = glass_stack("glass").to_bytes().expect("encodes");
    trailing.push(0);
    assert_eq!(
        MediumStack::from_bytes(&trailing).expect_err("trailing byte"),
        MediumStackError::TrailingBytes { remaining: 1 }
    );
}

/// A deterministic 64-bit linear congruential generator for the byte fuzz.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}

#[test]
fn from_bytes_survives_deterministic_fuzz() {
    // 2000 fixed-seed inputs: half pure noise, half one or two mutated bytes of
    // a valid record. The decoder must never panic, and anything it accepts must
    // re-encode to exactly the bytes it came from, which is what makes the
    // encoding canonical.
    let base = glass_stack("fuzz").to_bytes().expect("encodes");
    let mut generator = Lcg(0x5EED_1234_5678_9ABC);
    let mut accepted = 0usize;
    for case in 0..2_000 {
        let bytes = if case % 2 == 0 {
            let length = generator.below(220);
            (0..length).map(|_| generator.next() as u8).collect::<Vec<u8>>()
        } else {
            let mut mutated = base.clone();
            for _ in 0..=generator.below(2) {
                let index = generator.below(mutated.len());
                mutated[index] = generator.next() as u8;
            }
            mutated
        };
        match MediumStack::from_bytes(&bytes) {
            Ok(stack) => {
                accepted += 1;
                assert_eq!(
                    stack.to_bytes().expect("an accepted record re-encodes"),
                    bytes,
                    "accepted record must be its own canonical encoding"
                );
            }
            Err(error) => {
                // Every refusal carries a stable, non-empty code.
                assert!(!error.code().is_empty());
            }
        }
    }
    // The mutation stream should still admit some records (mutating the name
    // keeps a stack valid), otherwise this test would only prove the decoder
    // rejects everything.
    assert!(
        accepted > 0,
        "the fuzz corpus must contain at least one accepted record"
    );
}

#[test]
fn attenuation_matches_beer_lambert_per_channel() {
    // Two layers sharing one index, so a single propagation cosine is exact:
    // layer A (sigma_t = (1, 2, 3), d = 0.5) and layer B (sigma_t = (4, 5, 6),
    // d = 0.25). At cosine 0.5 the path lengths double, giving optical depths
    //   (1*0.5 + 4*0.25) * 2 = 3, (2*0.5 + 5*0.25) * 2 = 4.5, (3*0.5 + 6*0.25) * 2 = 6.
    let mut stack = MediumStack::new("beer", air(), MediumSubstrate::Transmissive).expect("stack");
    stack.push(glass([1.0, 2.0, 3.0], [0.0; 3], 0.5)).expect("A");
    stack.push(glass([4.0, 5.0, 6.0], [0.0; 3], 0.25)).expect("B");
    close(stack.total_thickness(), 0.75, TOLERANCE, "total thickness");

    let attenuation = stack.attenuation(0.5);
    close(attenuation[0], (-3.0f32).exp(), TOLERANCE, "T red");
    close(attenuation[1], (-4.5f32).exp(), TOLERANCE, "T green");
    close(attenuation[2], (-6.0f32).exp(), TOLERANCE, "T blue");
    // Beer-Lambert is multiplicative, so the stack value is the product of the
    // per-layer values at the same cosine.
    let product = [0usize, 1, 2].map(|channel| {
        stack.layers()[0].attenuation(0.5)[channel] * stack.layers()[1].attenuation(0.5)[channel]
    });
    for channel in 0..3 {
        close(attenuation[channel], product[channel], TOLERANCE, "layer product");
    }
    // An empty declaration and a zero-thickness stack both transmit everything.
    let mut thin = MediumStack::new("thin", air(), MediumSubstrate::Transmissive).expect("stack");
    thin.push(glass([1.0; 3], [1.0; 3], 0.0)).expect("layer");
    assert_eq!(thin.attenuation(0.25), [1.0; 3]);
    assert_eq!(stack.attenuation(0.0), [0.0; 3]);
}

#[test]
fn attenuation_for_incident_refracts_through_the_chain() {
    // exterior n = 1.0, layers n = 1.5 (d = 0.01) and n = 1.33 (d = 0.02), all
    // with sigma_t = (1, 2, 4). At cos_exterior = 0.6 Snell gives
    //   sin^2_1 = 0.64 / 2.25  = 0.2844444 -> cos_1 = sqrt(0.7155555) = 0.8459053
    //   sin^2_2 = 0.64 / 1.7689 = 0.3618057 -> cos_2 = sqrt(0.6381943) = 0.7988723
    // so the optical depth is sigma_t * (0.01 / cos_1 + 0.02 / cos_2).
    let mut stack = MediumStack::new("chain", air(), MediumSubstrate::Transmissive).expect("stack");
    stack
        .push(MediumLayer::new(1.5, [1.0, 2.0, 4.0], [0.0; 3], 0.01).expect("glass"))
        .expect("layer 0");
    stack
        .push(MediumLayer::new(1.33, [1.0, 2.0, 4.0], [0.0; 3], 0.02).expect("water"))
        .expect("layer 1");

    let cos_exterior = 0.6f32;
    let sin2_exterior = 1.0 - cos_exterior * cos_exterior;
    let mut expected = [0.0f32; 3];
    let mut path = 0.0f32;
    for (ior, thickness) in [(1.5f32, 0.01f32), (1.33, 0.02)] {
        let ratio = 1.0 / ior;
        let sin2 = ratio * ratio * sin2_exterior;
        let cosine = (1.0 - sin2).sqrt();
        path += thickness / cosine;
    }
    for (channel, sigma_t) in [1.0f32, 2.0, 4.0].into_iter().enumerate() {
        expected[channel] = (-sigma_t * path).exp();
    }
    let refracted = stack
        .attenuation_for_incident(cos_exterior)
        .expect("the ray enters both layers");
    // The two-layer path is 0.011821 + 0.025035 = 0.036856 m, so the red optical
    // depth is 0.036856 and the blue one is 0.147425.
    close(path, 0.036_856, 1.0e-5, "refracted path length");
    for channel in 0..3 {
        close(refracted[channel], expected[channel], TOLERANCE, "refracted T");
    }
    // Without refraction (the single-cosine convention) the same stack gives a
    // different answer, which is exactly why both entry points exist.
    let flat = stack.attenuation(cos_exterior);
    for channel in 0..3 {
        assert!(
            (flat[channel] - refracted[channel]).abs() > 1.0e-4,
            "the refracting and flat conventions must differ for channel {channel}"
        );
    }
    // Normal incidence makes both conventions agree: cos = 1 everywhere.
    let normal_refracted = stack.attenuation_for_incident(1.0).expect("normal");
    let normal_flat = stack.attenuation(1.0);
    for channel in 0..3 {
        close(normal_refracted[channel], normal_flat[channel], TOLERANCE, "normal");
    }
    // A cosine outside (0, 1] is refused at both entry points.
    assert_eq!(
        stack.attenuation_for_incident(0.0).expect_err("zero cosine"),
        MediumStackError::InvalidCosine { value: 0.0 }
    );
    assert_eq!(
        stack.attenuation_for_incident(1.5).expect_err("past normal"),
        MediumStackError::InvalidCosine { value: 1.5 }
    );
}

#[test]
fn supercritical_incidence_reports_total_internal_reflection() {
    // A dense exterior (n = 1.5) over a rare first layer (n = 1.0): at
    // cos_exterior = 0.1, Snell wants sin^2 = 2.25 * 0.99 = 2.2275 > 1, so the
    // ray cannot enter layer 0 at all.
    let mut stack = MediumStack::new(
        "tir",
        ExteriorMedium::new(1.5, [0.0; 3], 0.0).expect("dense exterior"),
        MediumSubstrate::Transmissive,
    )
    .expect("stack");
    stack
        .push(MediumLayer::new(1.0, [1.0; 3], [1.0; 3], 0.1).expect("air layer"))
        .expect("layer 0");
    stack
        .push(MediumLayer::new(1.5, [1.0; 3], [1.0; 3], 0.1).expect("glass layer"))
        .expect("layer 1");
    assert_eq!(
        stack.attenuation_for_incident(0.1).expect_err("TIR"),
        MediumStackError::TotalInternalReflection { layer: 0 }
    );
    // The grazing limit still refracts when the first layer is dense instead.
    let mut dense = MediumStack::new("ok", air(), MediumSubstrate::Transmissive).expect("stack");
    dense
        .push(MediumLayer::new(1.5, [1.0; 3], [1.0; 3], 0.1).expect("glass"))
        .expect("layer");
    // sin^2 = 0.99 / 2.25 = 0.44, so the ray enters with cos = 0.748331 and
    // travels 0.133627 m per metre of slab. The layer's sigma_t is 2, so the
    // grazing transmittance is exp(-0.267255) = 0.765473.
    let attenuation = dense.attenuation_for_incident(0.1).expect("enters");
    close(attenuation[0], 0.765_473, 1.0e-5, "grazing transmission");
}

#[test]
fn absolute_ior_chain_is_checked_not_rescaled() {
    // A stack whose exterior is glass, evaluated by a consumer that assumed air,
    // must be refused rather than silently rescaled: mixed ratio/absolute
    // conventions are the failure this API exists to prevent.
    let stack = MediumStack::new(
        "dense",
        ExteriorMedium::new(1.5, [0.0; 3], 0.0).expect("glass exterior"),
        MediumSubstrate::Transmissive,
    )
    .expect("stack");
    assert_eq!(
        stack.validate_incident_ior(1.33).expect_err("wrong medium"),
        MediumStackError::ExteriorIorMismatch {
            declared: 1.5,
            supplied: 1.33,
        }
    );
    assert_eq!(
        stack.validate_incident_ior(1.33).expect_err("wrong").code(),
        "exterior_ior_mismatch"
    );
    stack.validate_incident_ior(1.5).expect("exact match");
    // The shared tolerance is relative: 1.5 * 1e-4 = 1.5e-4, so 1.500075 is
    // inside and 1.501 is not.
    stack.validate_incident_ior(1.500_075).expect("inside tolerance");
    assert!(stack.validate_incident_ior(1.501).is_err());
    assert!(stack.validate_incident_ior(f32::NAN).is_err());
}

#[test]
fn interface_reflectance_uses_the_absolute_chain() {
    // exterior 1.0 -> glass 1.5 at normal incidence is F = ((1-1.5)/(1+1.5))^2
    // = 0.04 exactly. There is no ratio argument to get wrong: both indices are
    // the stack's.
    let stack = glass_stack("glass");
    assert_eq!(stack.interface_count(), 1);
    close(
        stack.interface_reflectance(0, 1.0).expect("F"),
        0.04,
        1.0e-6,
        "F exterior to glass",
    );
    assert_eq!(stack.interface_ior(0), Some((1.0, 1.5)));
    assert_eq!(stack.interface_ior(1), None);
    assert_eq!(
        stack.interface_reflectance(1, 1.0).expect_err("past the end"),
        MediumStackError::InterfaceOutOfRange {
            found: 1,
            count: 1,
        }
    );
    assert_eq!(
        stack.interface_reflectance(0, 0.0).expect_err("zero cosine"),
        MediumStackError::InvalidCosine { value: 0.0 }
    );
    // An oblique entry (cos 0.6 in air) is the unpolarized 0.064525, which is
    // the same absolute chain the reference implementation uses.
    close(
        stack.interface_reflectance(0, 0.6).expect("F"),
        0.064_525,
        1.0e-5,
        "F at 0.6",
    );

    // The far interface: glass over an opaque glass substrate is index matched
    // (F = 0), glass over an opaque air substrate reflects 0.04 from inside.
    let matched = glass_stack("matched");
    close(
        matched.exit_reflectance(1.0).expect("Ok").expect("Some"),
        0.0,
        0.0,
        "matched substrate",
    );
    let mut air_substrate = MediumStack::new("air", air(), MediumSubstrate::Opaque { ior: 1.0 })
        .expect("stack");
    air_substrate
        .push(glass([0.0; 3], [0.0; 3], 1.0))
        .expect("layer");
    close(
        air_substrate.exit_reflectance(1.0).expect("Ok").expect("Some"),
        0.04,
        1.0e-6,
        "glass to air from inside",
    );
    assert_eq!(air_substrate.exit_ior(), Some(1.0));
    assert_eq!(matched.exit_ior(), Some(1.5));

    // A transmissive substrate closes onto the exterior index.
    let mut clear = MediumStack::new("clear", air(), MediumSubstrate::Transmissive).expect("stack");
    clear.push(glass([0.0; 3], [0.0; 3], 1.0)).expect("layer");
    assert_eq!(clear.exit_ior(), Some(1.0));
    close(
        clear.exit_reflectance(1.0).expect("Ok").expect("Some"),
        0.04,
        1.0e-6,
        "exit onto exterior",
    );
}

#[test]
fn empty_stack_declares_no_participating_volume() {
    // An empty stack is the "no volume" declaration: no layer, hence no
    // interface, no attenuation and no mean free path. It does not promote the
    // substrate marker into a surface, and it still validates and encodes.
    let stack =
        MediumStack::new("void", air(), MediumSubstrate::Transmissive).expect("valid empty stack");
    assert!(stack.is_empty());
    assert_eq!(stack.len(), 0);
    assert_eq!(stack.layers(), &[]);
    assert_eq!(stack.layer(0), None);
    assert_eq!(stack.interface_count(), 0);
    assert_eq!(stack.interface_ior(0), None);
    assert_eq!(
        stack.interface_reflectance(0, 1.0).expect_err("no interface"),
        MediumStackError::InterfaceOutOfRange {
            found: 0,
            count: 0,
        }
    );
    assert_eq!(stack.exit_ior(), None);
    assert_eq!(stack.exit_reflectance(1.0), Ok(None));
    assert_eq!(stack.total_thickness(), 0.0);
    assert_eq!(stack.attenuation(0.5), [1.0; 3]);
    assert_eq!(stack.attenuation_for_incident(0.5), Ok([1.0; 3]));
    assert_eq!(stack.mean_free_path(), [f32::INFINITY; 3]);
    assert_eq!(stack.albedo(), [0.0; 3]);
    assert!(stack.is_lossless());
    assert!(stack.is_non_scattering());
    assert!(stack.validate().is_ok());

    // 1 + 4 + 4 ("void") + 4 + 12 + 4 + 1 + 1 = 31 bytes, and the round trip
    // preserves the empty declaration.
    let bytes = stack.to_bytes().expect("encodes");
    assert_eq!(bytes.len(), 1 + 4 + 4 + 4 + 12 + 4 + 1 + 1);
    let decoded = MediumStack::from_bytes(&bytes).expect("decodes");
    assert!(decoded.is_empty());
    assert_eq!(decoded.content_hash(), stack.content_hash());
    // An empty stack's hash still depends on the exterior and substrate.
    let mut dense = MediumStack::new(
        "void",
        ExteriorMedium::new(1.5, [0.0; 3], 0.0).expect("glass"),
        MediumSubstrate::Transmissive,
    )
    .expect("stack");
    assert_ne!(dense.content_hash(), stack.content_hash());
    dense = MediumStack::new("void", air(), MediumSubstrate::Opaque { ior: 1.5 }).expect("stack");
    assert_ne!(dense.content_hash(), stack.content_hash());
}

#[test]
fn homogenised_quantities_are_thickness_weighted() {
    // Layer A: sigma_a = (1, 0, 0), d = 1 m. Layer B: sigma_a = (0, 3, 0),
    // d = 1 m. Both are non-scattering, so sigma_t = sigma_a and the
    // homogenised extinction is sigma_a * d / total_d:
    //   red  1 * 1 / 2 = 0.5   -> mfp 2
    //   green 3 * 1 / 2 = 1.5  -> mfp 0.6666667
    //   blue  0                -> mfp infinity
    let mut stack = MediumStack::new("weighted", air(), MediumSubstrate::Transmissive)
        .expect("stack");
    stack
        .push(MediumLayer::new(1.5, [1.0, 0.0, 0.0], [0.0; 3], 1.0).expect("A"))
        .expect("layer A");
    stack
        .push(MediumLayer::new(1.5, [0.0, 3.0, 0.0], [0.0; 3], 1.0).expect("B"))
        .expect("layer B");
    close(stack.total_thickness(), 2.0, TOLERANCE, "total thickness");
    let mean_free_path = stack.mean_free_path();
    close(mean_free_path[0], 2.0, TOLERANCE, "mfp red");
    close(mean_free_path[1], 0.666_666_7, TOLERANCE, "mfp green");
    assert_eq!(mean_free_path[2], f32::INFINITY, "no blue extinction");
    assert_eq!(stack.albedo(), [0.0; 3], "nothing scatters");
    assert!(stack.is_non_scattering());
    assert!(!stack.is_lossless(), "absorption is present");

    // A scattering stack reports sigma_s / sigma_t, again thickness weighted:
    // layer A sigma_s = (1, 1, 1) over sigma_t = (2, 2, 2) contributes 0.5.
    let mut scattering = MediumStack::new("scatter", air(), MediumSubstrate::Transmissive)
        .expect("stack");
    scattering
        .push(MediumLayer::new(1.5, [1.0; 3], [1.0; 3], 3.0).expect("A"))
        .expect("layer");
    for channel in 0..3 {
        close(scattering.albedo()[channel], 0.5, TOLERANCE, "stack albedo");
        close(
            scattering.mean_free_path()[channel],
            0.5,
            TOLERANCE,
            "stack mfp",
        );
    }
    assert!(!scattering.is_non_scattering());
    assert!(!scattering.is_lossless());
    // Zero total thickness has no volume to homogenise, so it reports infinity
    // rather than dividing by zero.
    let mut thin = MediumStack::new("thin", air(), MediumSubstrate::Transmissive).expect("stack");
    thin.push(glass([1.0; 3], [0.0; 3], 0.0)).expect("layer");
    assert_eq!(thin.mean_free_path(), [f32::INFINITY; 3]);
}
