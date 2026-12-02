// Geometric coverage shared by Native raster, GI and shadow consumers.
// CPU twin: prism_render_shading::coverage. No resources or entry points.

struct PrismMaterialCoverage {
    valid: bool,
    source_opacity: f32,
    coverage: f32,
}

fn prism_coverage_hash(value: u32) -> u32 {
    var x = value;
    x = (x ^ (x >> 17u)) * 0xed5ad4bbu;
    x = (x ^ (x >> 11u)) * 0xac4c1b51u;
    x = (x ^ (x >> 15u)) * 0x31848babu;
    return x ^ (x >> 14u);
}

fn prism_coverage_cell(value: f32) -> u32 {
    return bitcast<u32>(i32(clamp(floor(value * 96.0), -16777216.0, 16777216.0)));
}

fn prism_dissolve_mask(cell: vec2<f32>) -> f32 {
    let u = prism_coverage_hash(prism_coverage_cell(cell.x));
    let h = prism_coverage_hash(u + 0x9e3779b9u + prism_coverage_hash(prism_coverage_cell(cell.y)));
    return f32(h >> 8u) * (1.0 / 16777216.0);
}

fn prism_dissolve_coverage(dissolve: f32, cell: vec2<f32>) -> f32 {
    let progress = clamp(dissolve, 0.0, 1.0);
    if progress <= 0.0 { return 1.0; }
    return clamp((prism_dissolve_mask(cell) - progress) / 0.12, 0.0, 1.0);
}

fn prism_coverage_unit(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u && value >= 0.0 && value <= 1.0;
}

fn prism_material_coverage(
    render_class: u32,
    base_alpha: f32,
    geometry_opacity: f32,
    optical_coverage: f32,
    alpha_cutoff: f32,
    dissolve: f32,
    cell: vec2<f32>,
) -> PrismMaterialCoverage {
    var out: PrismMaterialCoverage;
    if render_class > 6u || !prism_coverage_unit(base_alpha)
        || !prism_coverage_unit(geometry_opacity) || !prism_coverage_unit(optical_coverage)
        || !prism_coverage_unit(alpha_cutoff) || !prism_coverage_unit(dissolve)
        || any((bitcast<vec2<u32>>(cell) & vec2<u32>(0x7f800000u)) == vec2<u32>(0x7f800000u)) {
        return out;
    }
    out.source_opacity = base_alpha * geometry_opacity;
    let dissolve_mask = prism_dissolve_coverage(dissolve, cell);
    let mask = optical_coverage * dissolve_mask;
    if render_class <= 1u {
        out.coverage = select(0.0, optical_coverage, dissolve_mask > 0.0 && dissolve_mask >= alpha_cutoff);
    } else if render_class <= 3u {
        let alpha = out.source_opacity * mask;
        out.coverage = select(0.0, 1.0, alpha > 0.0 && alpha >= alpha_cutoff);
    } else {
        out.coverage = out.source_opacity * mask;
    }
    out.valid = true;
    return out;
}
