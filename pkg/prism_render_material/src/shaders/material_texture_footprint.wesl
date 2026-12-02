// Resource-free texture footprint shared by material sampling and VT feedback.
// gradients.xy = dUV/dx; gradients.zw = dUV/dy, in UV units per pixel.
// A valid plan always has 1..16 equal-weight taps. Sampler LOD clamps belong
// to the per-tap sampler, not this geometric plan.
struct PrismTextureFootprint {
    valid: bool,
    lod: f32,
    major_axis: vec2<f32>,
    tap_count: u32,
}

fn prism_texture_footprint_finite(value: f32) -> bool {
    // Bit tests also survive backend fast-math assumptions about NaN/Inf.
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

// Overflow-safe hypot. A negative result rejects an unrepresentable length.
fn prism_texture_footprint_length(axis: vec2<f32>) -> f32 {
    let scale = max(abs(axis.x), abs(axis.y));
    if scale == 0.0 { return 0.0; }
    // Match RayDifferential's arithmetic in the normal squared-length range.
    // Normalize extreme axes to avoid both overflow and backend-dependent
    // flushing of subnormal squared lengths.
    if scale >= 1.0e-18 && scale <= 1.0e19 { return sqrt(dot(axis, axis)); }
    // Keep reciprocal normalization in the normal range too. Metal fast-math
    // may flush 1/scale for huge axes, or overflow it for tiny axes, even
    // though each quotient should be bounded by one. Powers of two preserve
    // the axis ratio without introducing that reciprocal hazard.
    let rescale = select(5.42101086e-20, 1.8446744e19, scale < 1.0e-18);
    let safe_axis = axis * rescale;
    let normalized = safe_axis / max(abs(safe_axis.x), abs(safe_axis.y));
    let factor = sqrt(dot(normalized, normalized));
    if scale > 3.402823e38 / factor { return -1.0; }
    return scale * factor;
}

fn prism_texture_footprint(
    dimensions: vec2<u32>,
    max_anisotropy: u32,
    scalar_footprint: f32,
    gradients: vec4<f32>,
) -> PrismTextureFootprint {
    var out: PrismTextureFootprint;
    if any(dimensions == vec2<u32>(0u))
        || max_anisotropy < 1u || max_anisotropy > 16u {
        return out;
    }
    let size = vec2<f32>(dimensions);
    if max_anisotropy == 1u {
        // Preserve the existing Native scalar LOD and exact centre sample.
        // Gradients are deliberately unused for this specialization.
        let extent = max(size.x, size.y);
        if !prism_texture_footprint_finite(scalar_footprint)
            || scalar_footprint < 0.0 || scalar_footprint > 3.402823e38 / extent {
            return out;
        }
        out.lod = log2(max(scalar_footprint * extent, 1.0));
        out.tap_count = 1u;
        out.valid = true;
        return out;
    }
    // Directional plans depend only on the actual gradients. The scalar path
    // remains available separately for consumers with unknown ray footprints.
    if any((bitcast<vec4<u32>>(gradients) & vec4<u32>(0x7f800000u)) == vec4<u32>(0x7f800000u))
        || any(abs(gradients.xy) > vec2<f32>(3.402823e38) / size)
        || any(abs(gradients.zw) > vec2<f32>(3.402823e38) / size) {
        return out;
    }
    let len_x = prism_texture_footprint_length(gradients.xy * size);
    let len_y = prism_texture_footprint_length(gradients.zw * size);
    if len_x < 0.0 || len_y < 0.0 { return out; }
    // Mip 0 already covers one texel per tap. Floor both effective lengths
    // before choosing the ratio: magnification needs one centre sample, and
    // a subtexel minor axis must not add taps beyond the major texel extent.
    // Keep the original UV derivative below for the actual tap positions.
    let major = max(max(len_x, len_y), 1.0);
    let minor = max(min(len_x, len_y), 1.0);
    let cap = f32(max_anisotropy);
    // Divide the major first to keep the ratio calculation bounded by cap.
    var ratio = cap;
    if minor > major / cap { ratio = clamp(major / minor, 1.0, cap); }
    out.lod = log2(max(major / ratio, 1.0));
    out.major_axis = select(gradients.zw, gradients.xy, len_x >= len_y);
    out.tap_count = u32(ceil(ratio));
    out.valid = true;
    return out;
}

fn prism_texture_footprint_uv(
    plan: PrismTextureFootprint,
    uv: vec2<f32>,
    index: u32,
) -> vec2<f32> {
    // Finite poison outside the material sampler's supported UV range. The
    // callers reject it before direct or VT sampling; never issue a NaN fetch.
    let invalid = vec2<f32>(3.402823e38);
    if !plan.valid || plan.tap_count < 1u || plan.tap_count > 16u || index >= plan.tap_count
        || any((bitcast<vec2<u32>>(uv) & vec2<u32>(0x7f800000u)) == vec2<u32>(0x7f800000u))
        || any((bitcast<vec2<u32>>(plan.major_axis) & vec2<u32>(0x7f800000u)) == vec2<u32>(0x7f800000u)) {
        return invalid;
    }
    if plan.tap_count == 1u { return uv; }
    // Algebraically ((i + .5) / N - .5), with exact zero at the middle
    // tap of odd N even when the backend approximates reciprocal division.
    let position = (f32(index) + 0.5 - 0.5 * f32(plan.tap_count)) / f32(plan.tap_count);
    let offset = position * plan.major_axis;
    if any(abs(uv) > vec2<f32>(3.402823e38) - abs(offset)) { return invalid; }
    return uv + offset;
}
