//! Canonical 2D color-sampler capture for native material texture rows.

use prism_render_driver::{AddressMode, FilterMode, SamplerBorderColor, SamplerDescriptor};
use prism_render_material::MaterialSamplerPolicy;

use super::NativeVtError;

pub(crate) fn capture_sampler(
    sampler: &SamplerDescriptor,
) -> Result<MaterialSamplerPolicy, NativeVtError> {
    if sampler.compare.is_some() {
        return Err(NativeVtError::InvalidSampler);
    }
    // Labels and W addressing do not affect sampling a 2D image (or an array
    // layer). Unused border colors and signed zero must not churn identity.
    let border = if sampler.address_mode_u == AddressMode::ClampToBorder
        || sampler.address_mode_v == AddressMode::ClampToBorder
    {
        match sampler.border_color.unwrap_or_default() {
            SamplerBorderColor::TransparentBlack => 0,
            SamplerBorderColor::OpaqueBlack => 1,
            SamplerBorderColor::OpaqueWhite => 2,
        }
    } else {
        0
    };
    let policy = MaterialSamplerPolicy {
        flags: address(sampler.address_mode_u)
            | (address(sampler.address_mode_v) << 2)
            | (u32::from(sampler.mag_filter == FilterMode::Linear) << 4)
            | (u32::from(sampler.min_filter == FilterMode::Linear) << 5)
            | (u32::from(sampler.mipmap_filter == FilterMode::Linear) << 6)
            | (border << 7),
        lod_min_bits: canonical_lod(sampler.lod_min_clamp),
        lod_max_bits: canonical_lod(sampler.lod_max_clamp),
        anisotropy: u32::from(sampler.anisotropy_clamp),
    };
    if !policy.is_valid() {
        return Err(NativeVtError::InvalidSampler);
    }
    Ok(policy)
}

fn address(mode: AddressMode) -> u32 {
    match mode {
        AddressMode::ClampToEdge => 0,
        AddressMode::Repeat => 1,
        AddressMode::MirrorRepeat => 2,
        AddressMode::ClampToBorder => 3,
    }
}

fn canonical_lod(lod: f32) -> u32 {
    if lod == 0.0 {
        0
    } else {
        lod.to_bits()
    }
}
