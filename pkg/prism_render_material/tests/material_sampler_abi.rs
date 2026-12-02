use core::mem::{align_of, offset_of, size_of};
use prism_render_material::{
    GpuMaterialTexture, MaterialSamplerPolicy as Policy, MaterialSamplerPolicyError as Error,
    MATERIAL_ABI_VERSION,
};

const POLICY: Policy = Policy::new(
    Policy::ADDRESS_REPEAT
        | (Policy::ADDRESS_MIRROR << Policy::ADDRESS_V_SHIFT)
        | Policy::LINEAR_FILTER_MASK
        | Policy::BORDER_OPAQUE_WHITE,
    0.5f32.to_bits(),
    8.0f32.to_bits(),
    16,
);
const ROW: GpuMaterialTexture =
    GpuMaterialTexture::non_virtual(1, 2, 3, 4).with_sampler_policy(POLICY);
const ROUND_TRIP: Policy = ROW.sampler_policy();
const VALID: bool = POLICY.is_valid();
const VALIDATION: Result<(), Error> = POLICY.validate();

#[test]
fn policy_and_texture_rows_have_exact_abi10_words_and_array_stride() {
    assert_eq!(MATERIAL_ABI_VERSION, 10);
    assert_eq!(size_of::<Policy>(), 16);
    assert_eq!(align_of::<Policy>(), 4);
    assert_eq!(offset_of!(Policy, flags), 0);
    assert_eq!(offset_of!(Policy, lod_min_bits), 4);
    assert_eq!(offset_of!(Policy, lod_max_bits), 8);
    assert_eq!(offset_of!(Policy, anisotropy), 12);
    assert_eq!(size_of::<GpuMaterialTexture>(), 48);
    assert_eq!(align_of::<GpuMaterialTexture>(), 4);
    assert_eq!(offset_of!(GpuMaterialTexture, sampler_flags), 32);
    assert_eq!(offset_of!(GpuMaterialTexture, sampler_lod_min), 36);
    assert_eq!(offset_of!(GpuMaterialTexture, sampler_lod_max), 40);
    assert_eq!(offset_of!(GpuMaterialTexture, sampler_anisotropy), 44);
    assert_eq!(ROUND_TRIP, POLICY);
    assert!(VALID);
    assert_eq!(VALIDATION, Ok(()));
    let rows = [
        ROW,
        GpuMaterialTexture::with_virtual_texture(5, 6, 7, 8, 9, 1024, 512, 128),
    ];
    let words: &[u32] = bytemuck::cast_slice(&rows);
    assert_eq!(words.len(), 24);
    assert_eq!(&words[..4], &[1, 2, 3, 4]);
    assert_eq!(
        &words[8..12],
        &[POLICY.flags, POLICY.lod_min_bits, POLICY.lod_max_bits, 16]
    );
    assert_eq!(&words[12..20], &[5, 6, 7, 8, 9, 1024, 512, 128]);
    assert_eq!(&words[20..], &[0, 0, 32.0f32.to_bits(), 1]);
    assert_eq!(bytemuck::bytes_of(&POLICY).len(), 16);
}

#[test]
fn every_texture_constructor_initializes_the_default_policy() {
    assert_eq!(Policy::default(), Policy::DEFAULT);
    assert_eq!(Policy::DEFAULT, Policy::new(0, 0, 32.0f32.to_bits(), 1));
    assert!(Policy::DEFAULT.is_valid());
    for row in [
        GpuMaterialTexture::default(),
        GpuMaterialTexture::non_virtual(1, 2, 3, 4),
        GpuMaterialTexture::with_portable_atlas(1, 2, 3, 4, 1024, 512, 128),
        GpuMaterialTexture::with_virtual_texture(1, 2, 3, 4, 5, 1024, 512, 128),
    ] {
        assert_eq!(row.sampler_policy(), Policy::DEFAULT);
        let changed = row.with_sampler_policy(POLICY);
        assert_eq!(changed.sampler_policy(), POLICY);
        let original: &[u32] = bytemuck::cast_slice(core::slice::from_ref(&row));
        let updated: &[u32] = bytemuck::cast_slice(core::slice::from_ref(&changed));
        assert_eq!(&original[..8], &updated[..8]);
    }
}

#[test]
fn every_flag_encoding_is_checked_including_reserved_bits_and_border_three() {
    for flags in 0..=Policy::VALID_FLAGS_MASK {
        let policy = Policy {
            flags,
            ..Policy::DEFAULT
        };
        assert_eq!(
            policy.is_valid(),
            flags & Policy::BORDER_MASK != Policy::BORDER_MASK
        );
    }
    for bit in 9..32 {
        let policy = Policy {
            flags: 1 << bit,
            ..Policy::DEFAULT
        };
        assert_eq!(policy.validate(), Err(Error::ReservedFlags));
    }
    assert_eq!(
        Policy {
            flags: Policy::BORDER_MASK,
            ..Policy::DEFAULT
        }
        .validate(),
        Err(Error::InvalidBorderColor)
    );
    assert_eq!(
        Policy::ADDRESS_U_MASK
            | Policy::ADDRESS_V_MASK
            | Policy::LINEAR_FILTER_MASK
            | Policy::BORDER_MASK,
        Policy::VALID_FLAGS_MASK
    );
}

#[test]
fn lod_bounds_must_be_finite_nonnegative_and_ordered() {
    for (min, max) in [
        (f32::NAN, 32.0),
        (0.0, f32::NAN),
        (f32::INFINITY, f32::INFINITY),
        (0.0, f32::INFINITY),
        (f32::NEG_INFINITY, 32.0),
        (0.0, f32::NEG_INFINITY),
        (-0.01, 32.0),
        (0.0, -0.01),
        (2.0, 1.0),
    ] {
        assert_eq!(
            Policy::new(0, min.to_bits(), max.to_bits(), 1).validate(),
            Err(Error::InvalidLodRange)
        );
    }
    for (min, max) in [(0.0f32, 0.0f32), (-0.0, 0.0), (32.0, 32.0), (0.0, f32::MAX)] {
        assert!(Policy::new(0, min.to_bits(), max.to_bits(), 1).is_valid());
    }
}

#[test]
fn anisotropy_requires_all_three_linear_filters() {
    for anisotropy in 0..=17 {
        for filter in 0..8 {
            let policy = Policy {
                flags: filter << 4,
                anisotropy,
                ..Policy::DEFAULT
            };
            assert_eq!(
                policy.is_valid(),
                (1..=16).contains(&anisotropy) && (anisotropy == 1 || filter == 7)
            );
        }
    }
    assert_eq!(
        Policy {
            anisotropy: u32::MAX,
            ..POLICY
        }
        .validate(),
        Err(Error::InvalidAnisotropy)
    );
}
