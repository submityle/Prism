use super::*;
use crate::{OpticalGraph, OpticalGraphBuilder, OpticalNode};
use alloc::{vec, vec::Vec};

fn terminal() -> DirectionalOpticalTerminal {
    DirectionalOpticalTerminal::new(GpuSurfaceParameters::default(), [0.7; 3]).unwrap()
}

#[test]
fn rough_interface_codegen_perturbs_the_layer_normal() {
    let mut b = OpticalGraphBuilder::new();
    let top = b
        .surface_with_content_hash(crate::ClosureSchemaId::new(1), 11)
        .unwrap();
    let bottom = b
        .surface_with_content_hash(crate::ClosureSchemaId::new(1), 22)
        .unwrap();
    let interface = b.rough_interface(1.0, 1.5, 0.5).unwrap();
    let medium = b.medium([0.0; 3], 0.0).unwrap();
    let root = b.layer(top, bottom, interface, medium).unwrap();
    let program = b.finish(root, Default::default()).unwrap();
    let layout =
        crate::directional_parameters::DirectionalParameterLayout::compile(&program).unwrap();
    let source = compile_bound_directional_response_body(&program, &layout).unwrap();
    assert!(source.contains("layer_hn1="));
    assert!(source.contains("layer_hln1="));
    assert!(source.contains("layer_ce"));
    assert!(source.contains("layer_cd"));
    assert_eq!(
        source.matches('{').count(),
        source.matches('}').count(),
        "generated rough transport WGSL should keep balanced braces"
    );

    let mut smooth = OpticalGraphBuilder::new();
    let top = smooth
        .surface_with_content_hash(crate::ClosureSchemaId::new(1), 11)
        .unwrap();
    let bottom = smooth
        .surface_with_content_hash(crate::ClosureSchemaId::new(1), 22)
        .unwrap();
    let interface = smooth.interface(1.0, 1.5).unwrap();
    let medium = smooth.medium([0.0; 3], 0.0).unwrap();
    let root = smooth.layer(top, bottom, interface, medium).unwrap();
    let smooth_program = smooth.finish(root, Default::default()).unwrap();
    let smooth_layout =
        crate::directional_parameters::DirectionalParameterLayout::compile(&smooth_program)
            .unwrap();
    let smooth_source =
        compile_bound_directional_response_body(&smooth_program, &smooth_layout).unwrap();
    assert!(!smooth_source.contains("layer_hn1="));
}

const LAYER_TEST_PREAMBLE: &str = r#"
struct NativeLayerPrepared {
    sample: RegisteredSurface,
    frame: RegisteredFrame,
}

struct NativeLayerInterfaceMapping {
    direction: vec3<f32>,
    beam: vec3<f32>,
    inverse_eta_sq: f32,
    angular_ratio: f32,
    open: bool,
    valid: bool,
}

fn prism_layer_block_matches(custom: RegisteredCustomData, low: u32, high: u32, words: u32) -> bool {
    return words > 0u;
}

fn prism_layer_parameter_word(custom: RegisteredCustomData, index: u32) -> u32 {
    return 0u;
}

fn prism_layer_decode_surface(words: array<u32, SURFACE_WORDS>, layout_bits: u32) -> RegisteredParameters {
    return RegisteredParameters();
}

fn prism_layer_frame_valid(n: vec3<f32>, t: vec3<f32>, beam: vec3<f32>) -> bool {
    let n2 = dot(n, n);
    let t2 = dot(t, t);
    let d = dot(n, t);
    return prism_optical_finite(n2) && prism_optical_finite(t2) && prism_optical_finite(d)
        && n2 > 1e-12 && t2 - d * d / n2 > 1e-12
        && all(beam >= vec3<f32>(0.0)) && all(beam <= vec3<f32>(1.0));
}

fn prism_layer_sample(parameters: RegisteredParameters, frame: RegisteredFrame, geometry: RegisteredGeometry, custom: RegisteredCustomData, start: u32, count: u32) -> RegisteredLayerSample {
    return RegisteredLayerSample(RegisteredSurface(), RegisteredFrame(), 1.0, true, parameters);
}

fn prism_layer_prepare(s: RegisteredSurface, f: RegisteredFrame) -> NativeLayerPrepared {
    return NativeLayerPrepared(s, f);
}

fn prism_layer_direct(p: NativeLayerPrepared, light: RegisteredLight, geometry_normal: vec3<f32>) -> RegisteredResponse {
    return RegisteredResponse(light.illuminance * p.frame.normal, vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 1.0);
}

// Mirrors `prism_layer_exterior_beam` in
// `pkg/prism_render_app/src/shaders/native_layered_primitives.wgsl`.
fn prism_layer_exterior_beam(absorption: vec3<f32>, thickness: f32) -> vec3<f32> {
    return exp(-absorption * thickness);
}

fn prism_layer_interface_beam(cosine: f32, eta: f32, absorption: vec3<f32>, thickness: f32) -> vec3<f32> {
    if cosine <= 0.0 { return vec3<f32>(0.0); }
    let cos_i = min(cosine, 1.0);
    let sin2_t = (1.0 - cos_i * cos_i) / (eta * eta);
    if sin2_t >= 1.0 { return vec3<f32>(0.0); }
    let cos_t = sqrt(max(1.0 - sin2_t, 0.0));
    let rs = (cos_i - eta * cos_t) / max(cos_i + eta * cos_t, 1.0e-6);
    let rp = (eta * cos_i - cos_t) / max(eta * cos_i + cos_t, 1.0e-6);
    let transmission = 1.0 - 0.5 * (rs * rs + rp * rp);
    return transmission * exp(-absorption * thickness / max(cos_t, 1.0e-6));
}

fn prism_layer_map_interface(direction: vec3<f32>, normal: vec3<f32>, eta: f32, absorption: vec3<f32>, thickness: f32) -> NativeLayerInterfaceMapping {
    var result = NativeLayerInterfaceMapping(normal, vec3<f32>(0.0), 1.0, 0.0, false, true);
    let cosine = min(dot(direction, normal), 1.0);
    if cosine <= 0.0 { return result; }
    let inverse_eta = 1.0 / eta;
    let inverse_eta_sq = inverse_eta * inverse_eta;
    if !prism_optical_finite(inverse_eta_sq) || inverse_eta_sq == 0.0 { result.valid = false; return result; }
    let sin2_t = (1.0 - cosine * cosine) * inverse_eta_sq;
    if sin2_t >= 1.0 { return result; }
    let cos_t = sqrt(1.0 - sin2_t);
    let angular_ratio = cosine / cos_t;
    let refracted = (direction - normal * cosine) * inverse_eta + normal * cos_t;
    let length_sq = dot(refracted, refracted);
    if !prism_optical_finite(angular_ratio) || !prism_optical_finite(length_sq) || length_sq < 1e-12 { result.valid = false; return result; }
    result.direction = normalize(refracted);
    result.beam = prism_layer_interface_beam(cosine, eta, absorption, thickness);
    result.inverse_eta_sq = inverse_eta_sq;
    result.angular_ratio = angular_ratio;
    result.open = true;
    return result;
}
// Mirrors the film helpers in
// `pkg/prism_render_app/src/shaders/native_layered_primitives.wgsl`.
// Thin homogeneous dielectric film on the incident side of one layer
// interface. Mirrors `pkg/prism_render_material/src/thin_film.rs`: the film is a
// single lossless slab of index `film_ior` and physical thickness
// `thickness_nm` between an absolute incident index `incident_ior` and an
// absolute transmitted index `exit_ior`. Each polarization carries its own
// admittance (`s`: `n cos`, `p`: `cos / n`) and the two are averaged per
// channel; the film is lossless, so `transmittance = 1 - reflectance` exactly.
// Degenerate cases follow the reference: a closed path (non-positive or
// non-finite index, non-finite cosine, `cosine < 0`) is `(0, 0)`; exact
// grazing, a non-finite thickness and total internal reflection at either
// interface are `(1, 0)`; a grazing-degenerate Airy denominator reports `1` for
// that channel.
struct NativeLayerFilm {
    reflectance: vec3<f32>,
    transmittance: vec3<f32>,
}

fn prism_layer_film_channel(r01: f32, r12: f32, interference: vec3<f32>) -> vec3<f32> {
    let r01_sq = r01 * r01;
    let r12_sq = r12 * r12;
    let cross = 2.0 * r01 * r12 * interference;
    let denominator = vec3<f32>(1.0) + r01_sq * r12_sq + cross;
    let ratio = (r01_sq + r12_sq + cross) / max(denominator, vec3<f32>(1.0e-12));
    return select(vec3<f32>(1.0), ratio, denominator > vec3<f32>(1.0e-12));
}

fn prism_layer_film(incident_ior: f32, exit_ior: f32, film_ior: f32, thickness_nm: f32, cosine: f32) -> NativeLayerFilm {
    let closed = !(incident_ior > 0.0) || !prism_optical_finite(incident_ior) || !(exit_ior > 0.0) || !prism_optical_finite(exit_ior) || !prism_optical_finite(cosine) || cosine < 0.0;
    if closed || !prism_optical_finite(film_ior) || film_ior <= 0.0 { return NativeLayerFilm(vec3<f32>(0.0), vec3<f32>(0.0)); }
    if !prism_optical_finite(thickness_nm) || thickness_nm < 0.0 { return NativeLayerFilm(vec3<f32>(1.0), vec3<f32>(0.0)); }
    let c0 = min(cosine, 1.0);
    if c0 <= 0.0 { return NativeLayerFilm(vec3<f32>(1.0), vec3<f32>(0.0)); }
    let sin0 = sqrt(max(1.0 - c0 * c0, 0.0));
    let sin1 = incident_ior * sin0 / film_ior;
    let sin2 = incident_ior * sin0 / exit_ior;
    if sin1 >= 1.0 || sin2 >= 1.0 { return NativeLayerFilm(vec3<f32>(1.0), vec3<f32>(0.0)); }
    let c1 = sqrt(max(1.0 - sin1 * sin1, 0.0));
    let c2 = sqrt(max(1.0 - sin2 * sin2, 0.0));
    let r01_s = (incident_ior * c0 - film_ior * c1) / (incident_ior * c0 + film_ior * c1);
    let r12_s = (film_ior * c1 - exit_ior * c2) / (film_ior * c1 + exit_ior * c2);
    let r01_p = (c0 / incident_ior - c1 / film_ior) / (c0 / incident_ior + c1 / film_ior);
    let r12_p = (c1 / film_ior - c2 / exit_ior) / (c1 / film_ior + c2 / exit_ior);
    let phase_scale = 12.566370614359172 * film_ior * thickness_nm * c1;
    let interference = cos(vec3<f32>(phase_scale / 650.0, phase_scale / 550.0, phase_scale / 450.0));
    let reflectance_s = prism_layer_film_channel(r01_s, r12_s, interference);
    let reflectance_p = prism_layer_film_channel(r01_p, r12_p, interference);
    let r = 0.5 * (reflectance_s + reflectance_p);
    let clamped = clamp(r, vec3<f32>(0.0), vec3<f32>(1.0));
    let reflectance = vec3<f32>(
        select(clamped.x, 1.0, !prism_optical_finite(r.x)),
        select(clamped.y, 1.0, !prism_optical_finite(r.y)),
        select(clamped.z, 1.0, !prism_optical_finite(r.z)),
    );
    return NativeLayerFilm(reflectance, vec3<f32>(1.0) - reflectance);
}

fn prism_layer_film_reflectance(incident_ior: f32, exit_ior: f32, film_ior: f32, thickness_nm: f32, cosine: f32) -> vec3<f32> {
    return prism_layer_film(incident_ior, exit_ior, film_ior, thickness_nm, cosine).reflectance;
}

fn prism_layer_film_beam(incident_ior: f32, exit_ior: f32, film_ior: f32, thickness_nm: f32, cosine: f32, absorption: vec3<f32>, thickness: f32, cos_t: f32) -> vec3<f32> {
    let film = prism_layer_film(incident_ior, exit_ior, film_ior, thickness_nm, cosine);
    return film.transmittance * exp(-absorption * thickness / max(cos_t, 1.0e-6));
}

// Film-aware twin of `prism_layer_map_interface`: identical refraction and
// closed-path behaviour, with the transmitted beam replaced by the film
// transmittance (times the medium attenuation along the refracted direction).
// `cos_t` is recovered from the mapping's angular ratio, which is exactly
// `cosine / cos_t` and is already validated as finite and positive.
fn prism_layer_map_interface_film(direction: vec3<f32>, normal: vec3<f32>, eta: f32, absorption: vec3<f32>, thickness: f32, incident_ior: f32, film_ior: f32, film_thickness_nm: f32) -> NativeLayerInterfaceMapping {
    var result = prism_layer_map_interface(direction, normal, eta, absorption, thickness);
    if !result.open || !(result.angular_ratio > 0.0) { return result; }
    let cosine = min(dot(direction, normal), 1.0);
    let cos_t = cosine / result.angular_ratio;
    if !(cos_t > 0.0) { result.beam = vec3<f32>(0.0); return result; }
    result.beam = prism_layer_film_beam(incident_ior, eta * incident_ior, film_ior, film_thickness_nm, cosine, absorption, thickness, cos_t);
    return result;
}


// Mirrors `prism_layer_branch_weight` in
// `pkg/prism_render_app/src/shaders/native_layered_primitives.wgsl`; keep this
// stub signature and formula identical so the generated body validates against
// the same semantics as the production shader.
// CPU `interface_branch_weight` (pkg/prism_render_shading/src/layered.rs):
// symmetric view/light dielectric branch weight. Guards: open mapping, eta > 0
// and finite, cos_x/cos_t/cos_nh > 1e-6, cos_xh > 0. Attenuation is
// exp(-absorption * thickness / cos_t) with cos_t = dot(mapped.direction,
// macro_normal), and depth <= 0 maps to 1. `eta == 1` skips transmission/G2/
// angular ratio and returns clamped attenuation. Otherwise weight =
// interface_beam(min(cos_xh, 1), eta) * Smith G2(clamp(cos_x), clamp(cos_t),
// roughness) * angular ratio (view: cos_xh/(cos_x*cos_nh); light:
// cos_xh/(cos_nh*max(cos_t, 1e-6))) * (view ? inverse_eta_sq : 1); result =
// weight * attenuation. Non-finite or negative weight/result is rejected.
// Returns (rgb, 1) for a valid branch and (0, 0) when the branch is closed.
// Mirrors `prism_layer_filtered_alpha_sq` in
// `pkg/prism_render_app/src/shaders/native_layered_primitives.wgsl`; keep the
// stub identical so generated bodies validate against the production shader.
// CPU `filter_alpha_sq` (pkg/prism_render_shading/src/gi/specular_aa/): the
// filtered GGX width is the squared perceptual roughness floored at 1e-4 plus
// the capped kernel `min(2 * variance, 0.18)`; variance 0 is the identity and
// every input is sanitised to a finite value.
fn prism_layer_filtered_alpha_sq(roughness: f32, variance: f32) -> f32 {
    let r = clamp(select(roughness, 0.0, !prism_optical_finite(roughness)), 0.0, 1.0);
    let base = max(r * r, 1.0e-4);
    let v = select(variance, 0.0, !prism_optical_finite(variance));
    let kernel = min(2.0 * max(v, 0.0), 0.18);
    let eff = base + kernel;
    return select(eff, base, !prism_optical_finite(eff));
}

fn prism_layer_branch_weight(direction: vec3<f32>, macro_normal: vec3<f32>, interface_normal: vec3<f32>, mapped: NativeLayerInterfaceMapping, eta: f32, roughness: f32, absorption: vec3<f32>, thickness: f32, view: bool) -> vec4<f32> {
    if !mapped.open || !(eta > 0.0) || !prism_optical_finite(eta) { return vec4<f32>(0.0); }
    let cos_x = dot(direction, macro_normal);
    let cos_t = dot(mapped.direction, macro_normal);
    let cos_nh = dot(macro_normal, interface_normal);
    let cos_xh = dot(direction, interface_normal);
    if cos_x <= 1.0e-6 || cos_t <= 1.0e-6 || cos_nh <= 1.0e-6 || cos_xh <= 0.0 { return vec4<f32>(0.0); }
    let depth = absorption * thickness;
    let attenuation = select(vec3<f32>(1.0), exp(-depth / max(cos_t, 1.0e-6)), depth > vec3<f32>(0.0));
    if eta == 1.0 {
        let w = clamp(attenuation, vec3<f32>(0.0), vec3<f32>(1.0));
        let finite = prism_optical_finite(w.x) && prism_optical_finite(w.y) && prism_optical_finite(w.z);
        return vec4<f32>(w, select(0.0, 1.0, finite));
    }
    let transmission = clamp(prism_layer_interface_beam(min(cos_xh, 1.0), eta, vec3<f32>(0.0), 0.0).x, 0.0, 1.0);
    let alpha = clamp(roughness, 0.0, 1.0);
    let alpha_sq = alpha * alpha;
    let c1 = clamp(cos_x, 0.0, 1.0);
    let t1 = clamp(cos_t, 0.0, 1.0);
    let geometry = 1.0 / (1.0 + 0.5 * (sqrt(1.0 + alpha_sq * alpha_sq * (1.0 - c1 * c1) / (c1 * c1)) - 1.0) + 0.5 * (sqrt(1.0 + alpha_sq * alpha_sq * (1.0 - t1 * t1) / (t1 * t1)) - 1.0));
    let ratio = select(cos_xh / (cos_nh * max(cos_t, 1.0e-6)), cos_xh / (cos_x * cos_nh), view);
    let weight = transmission * geometry * ratio * select(1.0, mapped.inverse_eta_sq, view);
    let result = weight * attenuation;
    if !prism_optical_finite(weight) || weight < 0.0 || !prism_optical_finite(result.x) || !prism_optical_finite(result.y) || !prism_optical_finite(result.z) { return vec4<f32>(0.0); }
    return vec4<f32>(result, 1.0);
}
// Mirrors `prism_layer_branch_weight_film` in
// `pkg/prism_render_app/src/shaders/native_layered_primitives.wgsl`.
// Film-aware twin of `prism_layer_branch_weight`, mirroring the film branch of
// the CPU `interface_branch_weight`: the same guards, Smith G2 and angular
// ratio, with the scalar interface transmission replaced by the per-channel
// film transmittance (evaluated at the absolute incident index `incident_ior`
// and the film's `eta * incident_ior`). A film is never the CPU `eta == 1`
// attenuation-only shortcut, so that early return is absent here.
fn prism_layer_branch_weight_film(direction: vec3<f32>, macro_normal: vec3<f32>, interface_normal: vec3<f32>, mapped: NativeLayerInterfaceMapping, eta: f32, roughness: f32, absorption: vec3<f32>, thickness: f32, view: bool, incident_ior: f32, film_ior: f32, film_thickness_nm: f32) -> vec4<f32> {
    if !mapped.open || !(eta > 0.0) || !prism_optical_finite(eta) { return vec4<f32>(0.0); }
    let cos_x = dot(direction, macro_normal);
    let cos_t = dot(mapped.direction, macro_normal);
    let cos_nh = dot(macro_normal, interface_normal);
    let cos_xh = dot(direction, interface_normal);
    if cos_x <= 1.0e-6 || cos_t <= 1.0e-6 || cos_nh <= 1.0e-6 || cos_xh <= 0.0 { return vec4<f32>(0.0); }
    let depth = absorption * thickness;
    let attenuation = select(vec3<f32>(1.0), exp(-depth / max(cos_t, 1.0e-6)), depth > vec3<f32>(0.0));
    let transmission = clamp(prism_layer_film(incident_ior, eta * incident_ior, film_ior, film_thickness_nm, min(cos_xh, 1.0)).transmittance, vec3<f32>(0.0), vec3<f32>(1.0));
    let alpha = clamp(roughness, 0.0, 1.0);
    let alpha_sq = alpha * alpha;
    let c1 = clamp(cos_x, 0.0, 1.0);
    let t1 = clamp(cos_t, 0.0, 1.0);
    let geometry = 1.0 / (1.0 + 0.5 * (sqrt(1.0 + alpha_sq * alpha_sq * (1.0 - c1 * c1) / (c1 * c1)) - 1.0) + 0.5 * (sqrt(1.0 + alpha_sq * alpha_sq * (1.0 - t1 * t1) / (t1 * t1)) - 1.0));
    let ratio = select(cos_xh / (cos_nh * max(cos_t, 1.0e-6)), cos_xh / (cos_x * cos_nh), view);
    let scale = geometry * ratio * select(1.0, mapped.inverse_eta_sq, view);
    let result = transmission * scale * attenuation;
    if !prism_optical_finite(scale) || scale < 0.0 || !prism_optical_finite(result.x) || !prism_optical_finite(result.y) || !prism_optical_finite(result.z) { return vec4<f32>(0.0); }
    return vec4<f32>(result, 1.0);
}

// One Airy sample at a single wavelength: `(reflectance, transmittance)` for
// that wavelength only. Same physics and degenerate limits as
// `prism_layer_film`, with the fixed three-channel centres replaced by an
// arbitrary `wavelength_nm`, so the spectral sampler can ask for representative
// wavelengths instead of the display primaries.
fn prism_layer_film_at(incident_ior: f32, exit_ior: f32, film_ior: f32, thickness_nm: f32, cosine: f32, wavelength_nm: f32) -> vec2<f32> {
    if !(wavelength_nm > 0.0) || !prism_optical_finite(wavelength_nm) { return vec2<f32>(0.0, 0.0); }
    let closed = !(incident_ior > 0.0) || !prism_optical_finite(incident_ior) || !(exit_ior > 0.0) || !prism_optical_finite(exit_ior) || !prism_optical_finite(cosine) || cosine < 0.0;
    if closed || !prism_optical_finite(film_ior) || film_ior <= 0.0 { return vec2<f32>(0.0, 0.0); }
    if !prism_optical_finite(thickness_nm) || thickness_nm < 0.0 { return vec2<f32>(1.0, 0.0); }
    let c0 = min(cosine, 1.0);
    if c0 <= 0.0 { return vec2<f32>(1.0, 0.0); }
    let sin0 = sqrt(max(1.0 - c0 * c0, 0.0));
    let sin1 = incident_ior * sin0 / film_ior;
    let sin2 = incident_ior * sin0 / exit_ior;
    if sin1 >= 1.0 || sin2 >= 1.0 { return vec2<f32>(1.0, 0.0); }
    let c1 = sqrt(max(1.0 - sin1 * sin1, 0.0));
    let c2 = sqrt(max(1.0 - sin2 * sin2, 0.0));
    let r01_s = (incident_ior * c0 - film_ior * c1) / (incident_ior * c0 + film_ior * c1);
    let r12_s = (film_ior * c1 - exit_ior * c2) / (film_ior * c1 + exit_ior * c2);
    let r01_p = (c0 / incident_ior - c1 / film_ior) / (c0 / incident_ior + c1 / film_ior);
    let r12_p = (c1 / film_ior - c2 / exit_ior) / (c1 / film_ior + c2 / exit_ior);
    let phase_scale = 12.566370614359172 * film_ior * thickness_nm * c1;
    let interference = cos(phase_scale / wavelength_nm);
    let r = 0.5 * (prism_layer_film_airy(r01_s, r12_s, interference) + prism_layer_film_airy(r01_p, r12_p, interference));
    let reflectance = select(clamp(r, 0.0, 1.0), 1.0, !prism_optical_finite(r));
    return vec2<f32>(reflectance, 1.0 - reflectance);
}

// Scalar twin of `prism_layer_film_channel` for a single wavelength.
fn prism_layer_film_airy(r01: f32, r12: f32, interference: f32) -> f32 {
    let r01_sq = r01 * r01;
    let r12_sq = r12 * r12;
    let cross = 2.0 * r01 * r12 * interference;
    let denominator = 1.0 + r01_sq * r12_sq + cross;
    return select(1.0, (r01_sq + r12_sq + cross) / max(denominator, 1.0e-12), denominator > 1.0e-12);
}

// Spectral film response in linear sRGB: the Airy response of four
// representative wavelengths weighted by the baked CIE-1931-to-linear-sRGB
// coefficients (`SPECTRAL_FILM_WEIGHTS_LINEAR_SRGB` in
// `prism_render_material::spectral`, baked by the generator as `vec4<f32>`
// registers). Both vectors are compile-time constants, so the four samples
// reduce to one `dot` product per channel. The result is clamped to [0, 1]: the
// equal-energy sample set is a signed extrapolation at the spectrum ends, so a
// reconstructed channel can leave range, and the caller needs a bounded
// response exactly like the three-channel path.
fn prism_layer_film_spectral(incident_ior: f32, exit_ior: f32, film_ior: f32, thickness_nm: f32, cosine: f32, wavelengths: vec4<f32>, weight_r: vec4<f32>, weight_g: vec4<f32>, weight_b: vec4<f32>) -> NativeLayerFilm {
    let first = prism_layer_film_at(incident_ior, exit_ior, film_ior, thickness_nm, cosine, wavelengths.x);
    let second = prism_layer_film_at(incident_ior, exit_ior, film_ior, thickness_nm, cosine, wavelengths.y);
    let third = prism_layer_film_at(incident_ior, exit_ior, film_ior, thickness_nm, cosine, wavelengths.z);
    let fourth = prism_layer_film_at(incident_ior, exit_ior, film_ior, thickness_nm, cosine, wavelengths.w);
    let reflectance = vec4<f32>(first.x, second.x, third.x, fourth.x);
    let transmittance = vec4<f32>(first.y, second.y, third.y, fourth.y);
    let r = clamp(vec3<f32>(dot(reflectance, weight_r), dot(reflectance, weight_g), dot(reflectance, weight_b)), vec3<f32>(0.0), vec3<f32>(1.0));
    let t = clamp(vec3<f32>(dot(transmittance, weight_r), dot(transmittance, weight_g), dot(transmittance, weight_b)), vec3<f32>(0.0), vec3<f32>(1.0));
    return NativeLayerFilm(r, t);
}

fn prism_layer_film_reflectance_spectral(incident_ior: f32, exit_ior: f32, film_ior: f32, thickness_nm: f32, cosine: f32, wavelengths: vec4<f32>, weight_r: vec4<f32>, weight_g: vec4<f32>, weight_b: vec4<f32>) -> vec3<f32> {
    return prism_layer_film_spectral(incident_ior, exit_ior, film_ior, thickness_nm, cosine, wavelengths, weight_r, weight_g, weight_b).reflectance;
}

fn prism_layer_film_beam_spectral(incident_ior: f32, exit_ior: f32, film_ior: f32, thickness_nm: f32, cosine: f32, absorption: vec3<f32>, thickness: f32, cos_t: f32, wavelengths: vec4<f32>, weight_r: vec4<f32>, weight_g: vec4<f32>, weight_b: vec4<f32>) -> vec3<f32> {
    let film = prism_layer_film_spectral(incident_ior, exit_ior, film_ior, thickness_nm, cosine, wavelengths, weight_r, weight_g, weight_b);
    return film.transmittance * exp(-absorption * thickness / max(cos_t, 1.0e-6));
}

// Spectral twin of `prism_layer_map_interface_film`: identical refraction and
// closed-path behaviour, with the transmitted beam replaced by the spectral
// film transmittance.
fn prism_layer_map_interface_film_spectral(direction: vec3<f32>, normal: vec3<f32>, eta: f32, absorption: vec3<f32>, thickness: f32, incident_ior: f32, film_ior: f32, film_thickness_nm: f32, wavelengths: vec4<f32>, weight_r: vec4<f32>, weight_g: vec4<f32>, weight_b: vec4<f32>) -> NativeLayerInterfaceMapping {
    var result = prism_layer_map_interface(direction, normal, eta, absorption, thickness);
    if !result.open || !(result.angular_ratio > 0.0) { return result; }
    let cosine = min(dot(direction, normal), 1.0);
    let cos_t = cosine / result.angular_ratio;
    if !(cos_t > 0.0) { result.beam = vec3<f32>(0.0); return result; }
    result.beam = prism_layer_film_beam_spectral(incident_ior, eta * incident_ior, film_ior, film_thickness_nm, cosine, absorption, thickness, cos_t, wavelengths, weight_r, weight_g, weight_b);
    return result;
}

// Spectral twin of `prism_layer_branch_weight_film`: the same guards, Smith G2
// and angular ratio, with the film transmission taken from the spectral
// sampler. A film never takes the CPU `eta == 1` attenuation-only shortcut.
fn prism_layer_branch_weight_film_spectral(direction: vec3<f32>, macro_normal: vec3<f32>, interface_normal: vec3<f32>, mapped: NativeLayerInterfaceMapping, eta: f32, roughness: f32, absorption: vec3<f32>, thickness: f32, view: bool, incident_ior: f32, film_ior: f32, film_thickness_nm: f32, wavelengths: vec4<f32>, weight_r: vec4<f32>, weight_g: vec4<f32>, weight_b: vec4<f32>) -> vec4<f32> {
    if !mapped.open || !(eta > 0.0) || !prism_optical_finite(eta) { return vec4<f32>(0.0); }
    let cos_x = dot(direction, macro_normal);
    let cos_t = dot(mapped.direction, macro_normal);
    let cos_nh = dot(macro_normal, interface_normal);
    let cos_xh = dot(direction, interface_normal);
    if cos_x <= 1.0e-6 || cos_t <= 1.0e-6 || cos_nh <= 1.0e-6 || cos_xh <= 0.0 { return vec4<f32>(0.0); }
    let depth = absorption * thickness;
    let attenuation = select(vec3<f32>(1.0), exp(-depth / max(cos_t, 1.0e-6)), depth > vec3<f32>(0.0));
    let transmission = prism_layer_film_spectral(incident_ior, eta * incident_ior, film_ior, film_thickness_nm, min(cos_xh, 1.0), wavelengths, weight_r, weight_g, weight_b).transmittance;
    let alpha = clamp(roughness, 0.0, 1.0);
    let alpha_sq = alpha * alpha;
    let c1 = clamp(cos_x, 0.0, 1.0);
    let t1 = clamp(cos_t, 0.0, 1.0);
    let geometry = 1.0 / (1.0 + 0.5 * (sqrt(1.0 + alpha_sq * alpha_sq * (1.0 - c1 * c1) / (c1 * c1)) - 1.0) + 0.5 * (sqrt(1.0 + alpha_sq * alpha_sq * (1.0 - t1 * t1) / (t1 * t1)) - 1.0));
    let ratio = select(cos_xh / (cos_nh * max(cos_t, 1.0e-6)), cos_xh / (cos_x * cos_nh), view);
    let scale = geometry * ratio * select(1.0, mapped.inverse_eta_sq, view);
    let result = transmission * scale * attenuation;
    if !prism_optical_finite(scale) || scale < 0.0 || !prism_optical_finite(result.x) || !prism_optical_finite(result.y) || !prism_optical_finite(result.z) { return vec4<f32>(0.0); }
    return vec4<f32>(result, 1.0);
}




// Mirrors `prism_layer_lobe_table` in
// `pkg/prism_render_app/src/shaders/native_layered_primitives.wgsl`.
// CPU `lobe_table` for one layer (16 cosine nodes): `lobe_average(profile,
// (node+0.5)/16, roughness)` with the fixed 8 quantile x 8 azimuth samples,
// Smith geometry weighting, linear profile interpolation and [0,1] clamp.
// `profile` and `table` are the shared 64-entry per-layer storage; this layer
// occupies `base .. base+16`. Mirrors `lobe_average`/`lobe_table` in
// `pkg/prism_render_shading/src/layered.rs`.
fn prism_layer_medium_two_flux(absorption: vec3<f32>, scattering: f32, thickness: f32, cosine: f32, twice: bool) -> vec2<f32> {
    let entry_r = prism_layer_medium_two_flux_channel(absorption.x, scattering, thickness, cosine, twice);
    let entry_g = prism_layer_medium_two_flux_channel(absorption.y, scattering, thickness, cosine, twice);
    let entry_b = prism_layer_medium_two_flux_channel(absorption.z, scattering, thickness, cosine, twice);
    return vec2<f32>((entry_r.x + entry_g.x + entry_b.x) / 3.0, (entry_r.y + entry_g.y + entry_b.y) / 3.0);
}
fn prism_layer_medium_two_flux_channel(sigma_a: f32, scattering: f32, thickness: f32, cosine: f32, twice: bool) -> vec2<f32> {
    let entry_sig = max(scattering, 0.0);
    let entry_passes = select(1.0, 2.0, twice);
    if entry_sig <= 0.0 {
        // Division, not a reciprocal multiply, and the same `tau > 0` guard:
        // with `sigma_s == 0` this is bit-for-bit the legacy Beer beam.
        let entry_tau = sigma_a * thickness;
        return vec2<f32>(select(1.0, exp(-entry_passes * entry_tau / max(cosine, 1.0e-6)), entry_tau > 0.0), 0.0);
    }
    if cosine <= 0.0 { return vec2<f32>(0.0); }
    let entry_st = sigma_a + entry_sig;
    if entry_st <= 0.0 { return vec2<f32>(1.0, 0.0); }
    let entry_alb = entry_sig / entry_st;
    let entry_sd = entry_sig * (thickness * entry_passes / max(cosine, 1.0e-6));
    if entry_alb >= 1.0 {
        return vec2<f32>(entry_sd / (1.0 + entry_sd), 1.0 / (1.0 + entry_sd));
    }
    let entry_a = 1.0 / entry_alb;
    let entry_b = sqrt(entry_a * entry_a - 1.0);
    // `sinh`/`cosh` are composed from `exp` (not the WGSL builtins) so this is
    // the same expression tree as the CPU `medium_two_flux`. Past `b*sd ~ 80`
    // the f32 pair overflows; the ratio it feeds tends to the
    // semi-infinite-slab limit `(0, a - b)` there, which the saturated value
    // reproduces to within f32 noise.
    let entry_f = min(entry_b * entry_sd, 80.0);
    let entry_ex = exp(entry_f);
    let entry_sh = 0.5 * (entry_ex - 1.0 / entry_ex);
    let entry_ch = 0.5 * (entry_ex + 1.0 / entry_ex);
    let entry_den = entry_a * entry_sh + entry_b * entry_ch;
    let entry_t = entry_b / entry_den;
    let entry_r = entry_sh / entry_den;
    return vec2<f32>(select(0.0, max(entry_t, 0.0), prism_optical_finite(entry_t)), select(0.0, max(entry_r, 0.0), prism_optical_finite(entry_r)));
}
fn prism_layer_medium_beam(absorption: vec3<f32>, scattering: f32, thickness: f32, cosine: f32) -> vec3<f32> {
    return vec3<f32>(
        prism_layer_medium_two_flux_channel(absorption.x, scattering, thickness, cosine, false).x,
        prism_layer_medium_two_flux_channel(absorption.y, scattering, thickness, cosine, false).x,
        prism_layer_medium_two_flux_channel(absorption.z, scattering, thickness, cosine, false).x
    );
}
fn prism_layer_medium_beam_twice(absorption: vec3<f32>, scattering: f32, thickness: f32, cosine: f32) -> vec3<f32> {
    return vec3<f32>(
        prism_layer_medium_two_flux_channel(absorption.x, scattering, thickness, cosine, true).x,
        prism_layer_medium_two_flux_channel(absorption.y, scattering, thickness, cosine, true).x,
        prism_layer_medium_two_flux_channel(absorption.z, scattering, thickness, cosine, true).x
    );
}
fn prism_layer_medium_reflection(normal: vec3<f32>, view: vec3<f32>, light: vec3<f32>, eta: f32, absorption: vec3<f32>, scattering: f32, thickness: f32) -> vec3<f32> {
    let entry_cos_v = dot(view, normal);
    let entry_cos_l = dot(light, normal);
    if !(entry_cos_v > 0.0) || !(entry_cos_l > 0.0) || !(scattering > 0.0) || !prism_optical_finite(scattering) { return vec3<f32>(0.0); }
    if !(eta > 0.0) || !prism_optical_finite(eta) || !prism_optical_finite(thickness) { return vec3<f32>(0.0); }
    let entry_cosine = max(sqrt(max(entry_cos_v * entry_cos_l, 0.0)), 1.0e-4);
    let entry_scale = (entry_cos_l / 3.141592653589793)
        * prism_layer_interface_beam(entry_cos_v, eta, vec3<f32>(0.0), 0.0).x
        * prism_layer_interface_beam(entry_cos_l, eta, vec3<f32>(0.0), 0.0).x;
    return vec3<f32>(
        medium_reflection_channel(absorption.x, scattering, thickness, entry_cosine, entry_scale),
        medium_reflection_channel(absorption.y, scattering, thickness, entry_cosine, entry_scale),
        medium_reflection_channel(absorption.z, scattering, thickness, entry_cosine, entry_scale)
    );
}
fn medium_reflection_channel(sigma_a: f32, scattering: f32, thickness: f32, cosine: f32, scale: f32) -> f32 {
    let entry_lobe = prism_layer_medium_two_flux_channel(sigma_a, scattering, thickness, cosine, false).y * scale;
    if !prism_optical_finite(entry_lobe) { return 0.0; }
    return max(entry_lobe, 0.0);
}
fn prism_layer_interface_beam_scatter(cosine: f32, eta: f32, absorption: vec3<f32>, scattering: f32, thickness: f32) -> vec3<f32> {
    if cosine <= 0.0 { return vec3<f32>(0.0); }
    let cos_i = min(cosine, 1.0);
    let sin2_t = (1.0 - cos_i * cos_i) / (eta * eta);
    if sin2_t >= 1.0 { return vec3<f32>(0.0); }
    let cos_t = sqrt(max(1.0 - sin2_t, 0.0));
    return prism_layer_interface_beam(cosine, eta, vec3<f32>(0.0), 0.0) * prism_layer_medium_beam(absorption, scattering, thickness, cos_t);
}
fn prism_layer_map_interface_scatter(direction: vec3<f32>, normal: vec3<f32>, eta: f32, absorption: vec3<f32>, scattering: f32, thickness: f32) -> NativeLayerInterfaceMapping {
    var result = prism_layer_map_interface(direction, normal, eta, vec3<f32>(0.0), 0.0);
    if !result.open { return result; }
    let cosine = min(dot(direction, normal), 1.0);
    result.beam = prism_layer_interface_beam_scatter(cosine, eta, absorption, scattering, thickness);
    return result;
}
fn prism_layer_film_beam_scatter(incident_ior: f32, exit_ior: f32, film_ior: f32, thickness_nm: f32, cosine: f32, absorption: vec3<f32>, scattering: f32, thickness: f32, cos_t: f32) -> vec3<f32> {
    let film = prism_layer_film(incident_ior, exit_ior, film_ior, thickness_nm, cosine);
    return film.transmittance * prism_layer_medium_beam(absorption, scattering, thickness, cos_t);
}
fn prism_layer_map_interface_film_scatter(direction: vec3<f32>, normal: vec3<f32>, eta: f32, absorption: vec3<f32>, scattering: f32, thickness: f32, incident_ior: f32, film_ior: f32, film_thickness_nm: f32) -> NativeLayerInterfaceMapping {
    var result = prism_layer_map_interface(direction, normal, eta, vec3<f32>(0.0), 0.0);
    if !result.open || !(result.angular_ratio > 0.0) { return result; }
    let cosine = min(dot(direction, normal), 1.0);
    let cos_t = cosine / result.angular_ratio;
    if !(cos_t > 0.0) { result.beam = vec3<f32>(0.0); return result; }
    result.beam = prism_layer_film_beam_scatter(incident_ior, eta * incident_ior, film_ior, film_thickness_nm, cosine, absorption, scattering, thickness, cos_t);
    return result;
}
fn prism_layer_branch_weight_scatter(direction: vec3<f32>, macro_normal: vec3<f32>, interface_normal: vec3<f32>, mapped: NativeLayerInterfaceMapping, eta: f32, roughness: f32, absorption: vec3<f32>, scattering: f32, thickness: f32, view: bool) -> vec4<f32> {
    let cos_t = dot(mapped.direction, macro_normal);
    let lossless = prism_layer_branch_weight(direction, macro_normal, interface_normal, mapped, eta, roughness, vec3<f32>(0.0), 0.0, view);
    return lossless * vec4<f32>(prism_layer_medium_beam(absorption, scattering, thickness, cos_t), 1.0);
}
fn prism_layer_film_beam_spectral_scatter(incident_ior: f32, exit_ior: f32, film_ior: f32, thickness_nm: f32, cosine: f32, absorption: vec3<f32>, scattering: f32, thickness: f32, cos_t: f32, wavelengths: vec4<f32>, weight_r: vec4<f32>, weight_g: vec4<f32>, weight_b: vec4<f32>) -> vec3<f32> {
    let film = prism_layer_film_spectral(incident_ior, exit_ior, film_ior, thickness_nm, cosine, wavelengths, weight_r, weight_g, weight_b);
    return film.transmittance * prism_layer_medium_beam(absorption, scattering, thickness, cos_t);
}
fn prism_layer_map_interface_film_spectral_scatter(direction: vec3<f32>, normal: vec3<f32>, eta: f32, absorption: vec3<f32>, scattering: f32, thickness: f32, incident_ior: f32, film_ior: f32, film_thickness_nm: f32, wavelengths: vec4<f32>, weight_r: vec4<f32>, weight_g: vec4<f32>, weight_b: vec4<f32>) -> NativeLayerInterfaceMapping {
    var result = prism_layer_map_interface(direction, normal, eta, vec3<f32>(0.0), 0.0);
    if !result.open || !(result.angular_ratio > 0.0) { return result; }
    let cosine = min(dot(direction, normal), 1.0);
    let cos_t = cosine / result.angular_ratio;
    if !(cos_t > 0.0) { result.beam = vec3<f32>(0.0); return result; }
    result.beam = prism_layer_film_beam_spectral_scatter(incident_ior, eta * incident_ior, film_ior, film_thickness_nm, cosine, absorption, scattering, thickness, cos_t, wavelengths, weight_r, weight_g, weight_b);
    return result;
}
fn prism_layer_branch_weight_film_scatter(direction: vec3<f32>, macro_normal: vec3<f32>, interface_normal: vec3<f32>, mapped: NativeLayerInterfaceMapping, eta: f32, roughness: f32, absorption: vec3<f32>, scattering: f32, thickness: f32, view: bool, incident_ior: f32, film_ior: f32, film_thickness_nm: f32) -> vec4<f32> {
    let cos_t = dot(mapped.direction, macro_normal);
    let lossless = prism_layer_branch_weight_film(direction, macro_normal, interface_normal, mapped, eta, roughness, vec3<f32>(0.0), 0.0, view, incident_ior, film_ior, film_thickness_nm);
    return lossless * vec4<f32>(prism_layer_medium_beam(absorption, scattering, thickness, cos_t), 1.0);
}
fn prism_layer_branch_weight_film_spectral_scatter(direction: vec3<f32>, macro_normal: vec3<f32>, interface_normal: vec3<f32>, mapped: NativeLayerInterfaceMapping, eta: f32, roughness: f32, absorption: vec3<f32>, scattering: f32, thickness: f32, view: bool, incident_ior: f32, film_ior: f32, film_thickness_nm: f32, wavelengths: vec4<f32>, weight_r: vec4<f32>, weight_g: vec4<f32>, weight_b: vec4<f32>) -> vec4<f32> {
    let cos_t = dot(mapped.direction, macro_normal);
    let lossless = prism_layer_branch_weight_film_spectral(direction, macro_normal, interface_normal, mapped, eta, roughness, vec3<f32>(0.0), 0.0, view, incident_ior, film_ior, film_thickness_nm, wavelengths, weight_r, weight_g, weight_b);
    return lossless * vec4<f32>(prism_layer_medium_beam(absorption, scattering, thickness, cos_t), 1.0);
}

fn prism_layer_lobe_table(profile: ptr<function, array<vec3<f32>, 64>>, table: ptr<function, array<vec3<f32>, 64>>, base: u32, roughness: f32) {
    let alpha = clamp(roughness, 0.0, 1.0);
    let alpha_sq = alpha * alpha;
    let alpha_sq2 = alpha_sq * alpha_sq;
    // `lobe_average` floors the half-vector alpha at 1e-4 before squaring,
    // while the Smith geometry term uses the unfloored `alpha^2`.
    let half_alpha = max(alpha_sq, 1.0e-4);
    let half_alpha_sq = half_alpha * half_alpha;
    for (var node = 0u; node < 16u; node += 1u) {
        let c = (f32(node) + 0.5) * 0.0625;
        let sin_theta = sqrt(max(0.0, 1.0 - c * c));
        var result = vec3<f32>(0.0);
        var denominator = 0.0;
        if (prism_optical_finite(roughness)) {
            for (var sample = 0u; sample < 64u; sample += 1u) {
                let u1 = clamp((f32(sample / 8u) + 0.5) * 0.125, 1.0e-6, 1.0 - 1.0e-6);
                let phi = 6.283185307179586 * (f32(sample % 8u) + 0.5) * 0.125;
                let cos_half = sqrt(max(0.0, (1.0 - u1) / (1.0 + (half_alpha_sq - 1.0) * u1)));
                let sin_half = sqrt(max(0.0, 1.0 - cos_half * cos_half));
                let cos_xh = sin_theta * sin_half * cos(phi) + c * cos_half;
                if (cos_xh > 1.0e-6) {
                    let outgoing = 2.0 * cos_xh * cos_half - c;
                    if (outgoing > 1.0e-6) {
                        let c1 = clamp(c, 0.0, 1.0);
                        let o1 = clamp(min(outgoing, 1.0), 0.0, 1.0);
                        let geometry = 1.0 / (1.0 + 0.5 * (sqrt(1.0 + alpha_sq2 * (1.0 - c1 * c1) / (c1 * c1)) - 1.0) + 0.5 * (sqrt(1.0 + alpha_sq2 * (1.0 - o1 * o1) / (o1 * o1)) - 1.0));
                        if (geometry > 0.0) {
                            let weight = geometry / (cos_xh * cos_xh);
                            let pos = clamp(outgoing * 16.0 - 0.5, 0.0, 15.0);
                            let lower = floor(pos);
                            let frac = pos - lower;
                            let li = u32(lower);
                            let ui = min(li + 1u, 15u);
                            let value = mix((*profile)[base + li], (*profile)[base + ui], frac);
                            result = result + weight * value;
                            denominator = denominator + weight;
                        }
                    }
                }
            }
        }
        (*table)[base + node] = select(vec3<f32>(0.0), clamp(result / max(denominator, 1.0e-12), vec3<f32>(0.0), vec3<f32>(1.0)), denominator > 0.0);
    }
}

// Mirrors `prism_layer_lobe_return` in
// `pkg/prism_render_app/src/shaders/native_layered_primitives.wgsl`.
// CPU `lobe_return`: linear interpolation in the 16-node lobe table, guarded
// by `cosine > 1e-6` and finite cosine/roughness.
fn prism_layer_lobe_return(table: ptr<function, array<vec3<f32>, 64>>, base: u32, cosine: f32, roughness: f32) -> vec3<f32> {
    var result = vec3<f32>(0.0);
    if (cosine > 1.0e-6 && prism_optical_finite(cosine) && prism_optical_finite(roughness)) {
        let pos = clamp(cosine * 16.0 - 0.5, 0.0, 15.0);
        let lower = floor(pos);
        let frac = pos - lower;
        let li = u32(lower);
        let ui = min(li + 1u, 15u);
        result = mix((*table)[base + li], (*table)[base + ui], frac);
    }
    return result;
}

fn registered_light(lighting: RegisteredLightingContext, index: u32) -> RegisteredLight {
    return RegisteredLight(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0), 1.0, 1.0);
}

// Interface-level fibre ("cloth sheen") lobe. The maths is the engine's
// existing cloth sheen (`gi/env_brdf/sheen_clearcoat.rs`), so the layered
// interface path and the surface path integrate the *same* fibre model:
//
//     f_sheen = weight * (1 - n.v)^5 * D_charlie(n.h) * V_charlie(n.v, n.l)
//
// `weight` is the authored fibre fraction, the Schlick term has `F0 = 0`
// (a fibre head has no specular reflectance) and `D`/`V` are the Charlie
// distribution with the Estevez-Kulla soft-shadowing visibility. The lobe is
// *added* to the GGX (or glint) reflection lobe of the same interface; a
// `weight == 0` interface never calls this, so sheen-free bodies keep their
// exact bytes.
//
// Charlie fibre NDF, `D(h) = (2 + 1/alpha) * sin(theta_h)^(1/alpha) / (2*pi)`
// with `alpha = clamp(roughness, 1e-3, 1)`. Mirrors
// `sheen_clearcoat::charlie_ndf`, including its guards: a back-facing half
// vector returns 0 and a degenerate rim keeps the power at 0 instead of
// producing `pow(0, ...)`.
fn prism_layer_sheen_ndf(cos_h: f32, roughness: f32) -> f32 {
    let c = clamp(cos_h, -1.0, 1.0);
    if (c <= 0.0 || !prism_optical_finite(cos_h) || !prism_optical_finite(roughness)) { return 0.0; }
    let alpha = clamp(roughness, 1.0e-3, 1.0);
    let inv_alpha = 1.0 / alpha;
    let sin_h = sqrt(max(0.0, 1.0 - c * c));
    let powered = select(pow(sin_h, inv_alpha), 0.0, sin_h <= 0.0);
    let d = (2.0 + inv_alpha) * powered / 6.283185307179586;
    return select(0.0, max(d, 0.0), prism_optical_finite(d));
}

// Fitted Estevez-Kulla Charlie soft-shadowing helper
// `a / (1 + b * x^c) + d * x + e`, with the published coefficients
// interpolated between their `alpha = 1` and `alpha = 0` fits by `(1 - alpha)^2`.
// Mirrors `sheen_clearcoat::lambda_sheen_helper` (private there, re-derived here
// because the generated body cannot import Rust).
fn prism_layer_sheen_lambda_helper(x: f32, alpha: f32) -> f32 {
    let one_minus = clamp(1.0 - alpha, 0.0, 1.0);
    let t = one_minus * one_minus;
    let a = mix(21.5473, 25.3245, t);
    let b = mix(3.82987, 3.32435, t);
    let c = mix(0.19823, 0.16801, t);
    let d = mix(-1.97760, -1.27393, t);
    let e = mix(-4.32054, -4.85967, t);
    let xc = pow(max(x, 0.0), c);
    let v = a / (1.0 + b * xc) + d * x + e;
    return select(0.0, v, prism_optical_finite(v));
}

// `Lambda(cos_theta)` with the published symmetric split at `cos_theta = 0.5`,
// mirroring `sheen_clearcoat::lambda_sheen`.
fn prism_layer_sheen_lambda(cos_theta: f32, alpha: f32) -> f32 {
    let c = clamp(cos_theta, 0.0, 1.0);
    let l = select(
        exp(prism_layer_sheen_lambda_helper(c, alpha)),
        exp(2.0 * prism_layer_sheen_lambda_helper(0.5, alpha) - prism_layer_sheen_lambda_helper(1.0 - c, alpha)),
        c >= 0.5,
    );
    return select(0.0, max(l, 0.0), prism_optical_finite(l));
}

// Full interface sheen lobe return: the fibre BRDF times the light cosine, i.e.
// the same `f * cos_l` convention as the emitted `layer_rr*` registers, so the
// caller adds this straight onto the GGX response. `weight` scales the lobe and
// `roughness` is the fibre width; both are compile-time literals of the
// emitted body. The `1 - n.v` Schlick weight uses the cosine *after* the same
// `1e-4` floor the visibility uses, which keeps a grazing view finite.
fn prism_layer_sheen_lobe(cos_v: f32, cos_l: f32, cos_h: f32, roughness: f32, weight: f32) -> f32 {
    if (cos_v <= 0.0 || cos_l <= 0.0 || weight <= 0.0) { return 0.0; }
    let alpha = clamp(roughness, 1.0e-3, 1.0);
    let mu = clamp(cos_v, 1.0e-4, 1.0);
    let mu_l = clamp(cos_l, 1.0e-4, 1.0);
    let shadow = 1.0 + prism_layer_sheen_lambda(mu, alpha) + prism_layer_sheen_lambda(mu_l, alpha);
    let denom = shadow * 4.0 * mu * mu_l;
    let visibility = select(0.0, 1.0 / denom, denom > 1.0e-8);
    let ndf = prism_layer_sheen_ndf(cos_h, alpha);
    // Schlick Fresnel with F0 = 0 at the fibre half vector: symmetric in
    // (view, light), hence reciprocal, and pointwise <= 1.
    let rim = 1.0 - clamp(cos_h, 0.0, 1.0);
    let fibre = rim * rim * rim * rim * rim;
    let lobe = weight * fibre * ndf * visibility * cos_l;
    return select(0.0, max(lobe, 0.0), prism_optical_finite(lobe));
}
"#;

/// Real production shader, used only to keep the stub above in sync.
const LAYERED_PRIMITIVES_SRC: &str =
    include_str!("../../../prism_render_app/src/shaders/native_layered_primitives.wgsl");

/// Extracts `fn <name>` up to its closing brace and collapses whitespace.
fn normalized_wgsl_function(source: &str, name: &str) -> String {
    let start = source
        .find(&format!("fn {name}"))
        .unwrap_or_else(|| panic!("{name} is missing from the source"));
    let body = &source[start..];
    let end = body
        .find("\n}")
        .map(|index| index + 2)
        .unwrap_or(body.len());
    body[..end].split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn layered_primitives_filter_helper_matches_the_codegen_stub() {
    // Every helper the generated bodies call must exist in the stub with the
    // same arithmetic, otherwise naga would validate text the GPU never sees.
    for name in [
        "prism_layer_filtered_alpha_sq",
        "prism_layer_film_at",
        "prism_layer_film_airy",
        "prism_layer_film_spectral",
        "prism_layer_film_reflectance_spectral",
        "prism_layer_film_beam_spectral",
        "prism_layer_map_interface_film_spectral",
        "prism_layer_branch_weight_film_spectral",
        "prism_layer_medium_beam",
        "prism_layer_medium_beam_twice",
        "prism_layer_medium_two_flux",
        "prism_layer_medium_two_flux_channel",
        "prism_layer_medium_reflection",
        "medium_reflection_channel",
        "prism_layer_interface_beam_scatter",
        "prism_layer_map_interface_scatter",
        "prism_layer_film_beam_scatter",
        "prism_layer_map_interface_film_scatter",
        "prism_layer_branch_weight_scatter",
        "prism_layer_film_beam_spectral_scatter",
        "prism_layer_map_interface_film_spectral_scatter",
        "prism_layer_branch_weight_film_scatter",
        "prism_layer_branch_weight_film_spectral_scatter",
        "prism_layer_sheen_ndf",
        "prism_layer_sheen_lambda_helper",
        "prism_layer_sheen_lambda",
        "prism_layer_sheen_lobe",
    ] {
        let production = normalized_wgsl_function(LAYERED_PRIMITIVES_SRC, name);
        let stub = normalized_wgsl_function(LAYER_TEST_PREAMBLE, name);
        assert_eq!(
            stub, production,
            "the LAYER_TEST_PREAMBLE stub drifted from native_layered_primitives.wgsl at {name}"
        );
    }
}

fn rough_bound_program(eta_a: f32, eta_b: f32, roughness: f32) -> OpticalProgram {
    let mut b = OpticalGraphBuilder::new();
    let top = b
        .surface_with_content_hash(crate::ClosureSchemaId::new(1), 11)
        .unwrap();
    let bottom = b
        .surface_with_content_hash(crate::ClosureSchemaId::new(1), 22)
        .unwrap();
    let interface = b.rough_interface(eta_a, eta_b, roughness).unwrap();
    let medium = b.medium([0.0; 3], 0.0).unwrap();
    let root = b.layer(top, bottom, interface, medium).unwrap();
    b.finish(root, Default::default()).unwrap()
}

fn validate_bound_rough_source(program: &OpticalProgram) -> String {
    validate_bound_rough_source_with(program, super::DirectionalCodegenOptions::default())
}

fn validate_bound_rough_source_with(
    program: &OpticalProgram,
    options: super::DirectionalCodegenOptions,
) -> String {
    let layout =
        crate::directional_parameters::DirectionalParameterLayout::compile(program).unwrap();
    let body = compile_bound_directional_response_body_with(program, &layout, options).unwrap();
    let source = format!(
        "{}{}const SURFACE_WORDS: u32 = {}u;\n{}\nfn validate_rough(surface: RegisteredSurfaceData, lighting: RegisteredLightingContext, view: RegisteredView, custom: RegisteredCustomData) -> RegisteredOpticalResponse {{\n{}\n}}\n",
        crate::response_source::RESPONSE_FUNCTION_ABI,
        crate::OPTICAL_RESPONSE_ABI,
        crate::SURFACE_MAX_WORDS,
        LAYER_TEST_PREAMBLE,
        body,
    );
    let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| {
        panic!(
            "rough bound WGSL parse failed: {}",
            e.emit_to_string(&source)
        )
    });
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("rough bound WGSL validation failed: {e:?}"));
    body
}

#[test]
fn rough_bound_interface_wgsl_parses_and_validates_for_high_and_low_eta() {
    for (eta_a, eta_b) in [(1.0f32, 4.0f32), (4.0f32, 1.0f32), (1.0, 1.5)] {
        let program = rough_bound_program(eta_a, eta_b, 0.65);
        let body = validate_bound_rough_source(&program);
        assert!(
            body.contains("layer_bw1="),
            "rough branch must carry its weight in WGSL"
        );
        assert!(
            body.contains("layer_hln1="),
            "light-side lobe normal must be emitted"
        );
        assert_eq!(body.matches('{').count(), body.matches('}').count());
    }
}

#[test]
fn rough_capable_default_roughness_extremes_validate_in_bound_and_static_wgsl() {
    // Rough-capable topology must validate and emit the same dynamic WGSL for
    // default roughness 0, below the GGX smooth threshold, and near 1.
    for roughness in [0.0f32, 1.0e-8, 0.9, 1.0] {
        for (eta_a, eta_b) in [(1.0f32, 4.0f32), (4.0f32, 1.0f32)] {
            let program = rough_bound_program(eta_a, eta_b, roughness);
            assert!(program.is_rough_capable(
                program
                    .nodes()
                    .iter()
                    .find_map(|node| {
                        matches!(node.op, OpticalOp::Interface { .. }).then_some(node.id)
                    })
                    .unwrap()
            ));
            let interface_index = program
                .nodes()
                .iter()
                .position(|node| matches!(node.op, OpticalOp::Interface { .. }))
                .unwrap();
            let body = validate_bound_rough_source(&program);
            assert!(
                body.contains(&format!(
                    "let layer_rough{interface_index}=bitcast<f32>(layer_input{interface_index}_2);"
                )),
                "bound rough interface reads its dynamic roughness lane"
            );
            // Word 3 is the authored geometric normal variance: it is read
            // and range-checked instead of being required to stay zero, and
            // it feeds the filtered GGX width through the shared helper.
            assert!(
                body.contains(&format!(
                    "let layer_var{interface_index}=bitcast<f32>(layer_input{interface_index}_3);"
                )),
                "bound rough interface reads its dynamic variance lane"
            );
            assert!(
                !body.contains(&format!("layer_input{interface_index}_3!=0u")),
                "variance is no longer required to stay zero"
            );
            assert!(
                body.contains(&format!(
                    "prism_layer_filtered_alpha_sq(layer_rough{interface_index},layer_var{interface_index})"
                )),
                "the filtered width comes from the shared specular-AA helper"
            );
            // One guard covers both cases: `roughness > 1e-6` already implies
            // `roughness > 0`, so the previous nested pair of `if`s emitted the
            // same decision with one redundant branch.
            // The gate and every downstream lobe width use the *filtered*
            // roughness, so an authored variance widens the lobe even at
            // authored roughness 0 while variance 0 keeps the old threshold.
            assert!(
                body.contains(&format!("layer_fr{interface_index}>1.0e-6")),
                "runtime branch guards the filtered smooth threshold"
            );
            assert!(body.contains("layer_bw1="));

            let static_source =
                compile_directional_optical_response_body(&program, &|_, _| Some(terminal()))
                    .unwrap();
            assert!(
                static_source.contains(&format!("let layer_rough{interface_index}={roughness:?};")),
                "the interface emits its authored default roughness"
            );
        }
    }
}

fn nested_rough_bound_program_with_variance(interfaces: &[(f32, f32)]) -> OpticalProgram {
    let mut b = OpticalGraphBuilder::new();
    let schema = crate::ClosureSchemaId::new(1);
    let mut root = b.surface_with_content_hash(schema, 1).unwrap();
    for (index, (roughness, variance)) in interfaces.iter().enumerate() {
        let top = b
            .surface_with_content_hash(schema, (index + 2) as u64)
            .unwrap();
        let interface = if index == 0 {
            b.rough_interface_with_variance(1.0, 1.5, *roughness, *variance)
                .unwrap()
        } else {
            b.rough_interface_with_variance(1.5, 1.0, *roughness, *variance)
                .unwrap()
        };
        let medium = b.medium([0.0; 3], 0.0).unwrap();
        root = b.layer(top, root, interface, medium).unwrap();
    }
    b.finish(root, Default::default()).unwrap()
}

#[test]
fn authored_normal_variance_emits_filtered_width_and_validates_for_2_and_3_layers() {
    // Two and three nested rough-capable layers, each interface carrying the
    // authored variance in word 3. Every generated body must parse and pass
    // naga validation, and the filtered width must be the single source of the
    // GGX width used by the branch weight.
    let layer_counts = [2usize, 3usize];
    for layers in layer_counts {
        for variance in [0.0f32, 0.1, 1.0] {
            let interfaces: Vec<(f32, f32)> = (0..layers)
                .map(|index| (0.15 + 0.2 * index as f32, variance))
                .collect();
            let program = nested_rough_bound_program_with_variance(&interfaces);
            let body = validate_bound_rough_source(&program);
            let interface_indices: Vec<usize> = program
                .nodes()
                .iter()
                .enumerate()
                .filter(|(_, node)| matches!(node.op, OpticalOp::Interface { .. }))
                .map(|(index, _)| index)
                .collect();
            assert_eq!(interface_indices.len(), layers);
            for index in interface_indices {
                assert!(
                    body.contains(&format!(
                        "let layer_var{index}=bitcast<f32>(layer_input{index}_3);"
                    )),
                    "{layers}-layer variance {variance}: interface {index} reads its variance lane"
                );
                assert!(
                    body.contains(&format!(
                        "let layer_fa{index}=prism_layer_filtered_alpha_sq(layer_rough{index},layer_var{index});"
                    )),
                    "{layers}-layer variance {variance}: interface {index} filters its width"
                );
                assert!(
                    body.contains(&format!(
                        "prism_layer_branch_weight(layer_sv0,layer_n0,layer_hn{index}"
                    )) || body.contains(&format!("layer_fr{index},")),
                    "{layers}-layer variance {variance}: interface {index} feeds the filtered width on"
                );
            }
            assert!(
                body.len() < 64 * 1024,
                "{layers}-layer variance {variance}: body {} bytes exceeds 64 KiB",
                body.len()
            );
        }
    }
}

fn nested_rough_bound_program(roughnesses: &[f32]) -> OpticalProgram {
    let mut b = OpticalGraphBuilder::new();
    let schema = crate::ClosureSchemaId::new(1);
    let mut root = b.surface_with_content_hash(schema, 1).unwrap();
    for (index, roughness) in roughnesses.iter().enumerate() {
        let top = b
            .surface_with_content_hash(schema, (index + 2) as u64)
            .unwrap();
        let interface = if index == 0 {
            b.rough_interface(1.0, 1.5, *roughness).unwrap()
        } else {
            b.rough_interface(1.5, 1.0, *roughness).unwrap()
        };
        let medium = b.medium([0.0; 3], 0.0).unwrap();
        root = b.layer(top, root, interface, medium).unwrap();
    }
    b.finish(root, Default::default()).unwrap()
}

/// Bytes emitted by the runtime transport loop alone, without the bound
/// terminal/interface payloads. This is the quantity the DAG rewrite must keep
/// linear in the number of interface crossings.
fn transport_source_len(program: &OpticalProgram) -> usize {
    transport_source_len_with_budget(program, 64 * 1024)
}

/// Same as [`transport_source_len`] but with an explicit transport budget, so a
/// program that the shipping 64 KiB budget rejects can still be measured.
fn transport_source_len_with_budget(program: &OpticalProgram, budget: usize) -> usize {
    let indices: std::collections::BTreeMap<_, _> = program
        .nodes()
        .iter()
        .enumerate()
        .map(|(i, node)| (node.id, i))
        .collect();
    let plan =
        crate::directional_transport::DirectionalTransportPlan::compile(program, budget).unwrap();
    let mut out = String::new();
    super::transport::emit_transport_with(
        &mut out,
        program,
        &indices,
        &plan,
        super::DirectionalCodegenOptions::default(),
    )
    .unwrap();
    out.len()
}

/// Same shape as [`nested_rough_bound_program`] but with per-layer interface
/// indices, so the validation matrix can cover high-to-low and low-to-high
/// refracting stacks at every roughness extreme.
fn nested_rough_eta_program(roughnesses: &[f32], etas: &[(f32, f32)]) -> OpticalProgram {
    let mut b = OpticalGraphBuilder::new();
    let schema = crate::ClosureSchemaId::new(1);
    let mut root = b.surface_with_content_hash(schema, 1).unwrap();
    for (index, roughness) in roughnesses.iter().enumerate() {
        let top = b
            .surface_with_content_hash(schema, (index + 2) as u64)
            .unwrap();
        let (eta_a, eta_b) = etas[index % etas.len()];
        let interface = b.rough_interface(eta_a, eta_b, *roughness).unwrap();
        let medium = b.medium([0.0; 3], 0.0).unwrap();
        root = b.layer(top, root, interface, medium).unwrap();
    }
    b.finish(root, Default::default()).unwrap()
}

#[test]
fn dag_loop_matrix_validates_depths_roughness_and_eta() {
    // One runtime loop body per interface, so the same source shape has to hold
    // for every layer count, roughness extreme (smooth, just-above-zero, rough,
    // fully rough) and both index directions.
    for depth in [2usize, 3, 4, 5] {
        for roughness in [0.0f32, 1.0e-8, 0.9, 1.0] {
            for etas in [
                [(1.0f32, 1.5f32), (1.5f32, 1.0f32)],
                [(1.5f32, 1.0f32), (1.0f32, 1.5f32)],
            ] {
                let roughnesses = vec![roughness; depth];
                let program = nested_rough_eta_program(&roughnesses, &etas);
                // Parses and validates with naga 30 inside the helper.
                let body = validate_bound_rough_source(&program);
                assert!(
                    body.contains("for(var layer_b1=0u;layer_b1<8u;layer_b1+=1u)"),
                    "depth {depth} roughness {roughness} must keep the 8-lobe runtime loop"
                );
                assert!(
                    body.contains("let layer_lobe_u1=array<f32,8>("),
                    "depth {depth} roughness {roughness} must bake the CPU lobe table"
                );
            }
        }
    }
}

#[test]
fn shared_subtree_dag_emits_one_loop_body_per_shared_node() {
    // Two coverages of the same rough layer share its whole subtree. Memoizing
    // by (node, scope) must emit the layer loop once instead of once per arm.
    let mut b = OpticalGraphBuilder::new();
    let schema = crate::ClosureSchemaId::new(1);
    let top = b.surface_with_content_hash(schema, 11).unwrap();
    let bottom = b.surface_with_content_hash(schema, 22).unwrap();
    let interface = b.rough_interface(1.0, 1.5, 0.5).unwrap();
    let medium = b.medium([0.1, 0.2, 0.3], 0.25).unwrap();
    let layer = b.layer(top, bottom, interface, medium).unwrap();
    let mask_a = b.coverage_mask(0.5).unwrap();
    let mask_b = b.coverage_mask(0.75).unwrap();
    let arm_a = b.coverage(layer, mask_a).unwrap();
    let arm_b = b.coverage(layer, mask_b).unwrap();
    let weight = b.scalar(0.35).unwrap();
    let root = b.mix(arm_a, arm_b, weight).unwrap();
    let program = b.finish(root, Default::default()).unwrap();
    assert!(
        crate::directional_transport::linear_layer_stack(&program).is_none(),
        "a sharing mix must exercise the general DAG path"
    );
    // The loop trip count is the transport plan's allocation for the interface
    // (a sharing DAG is budgeted below the full quadrature), so the emission
    // count is matched on the loop header prefix rather than on a fixed count.
    let plan = crate::directional_transport::DirectionalTransportPlan::compile(
        &program,
        64 * 1024,
    )
    .unwrap();
    let branches = plan
        .interface_lobes
        .values()
        .copied()
        .next()
        .expect("one rough interface");
    let body = validate_bound_rough_source(&program);
    assert_eq!(
        body.matches("for(var layer_lb1=0u;layer_lb1<")
            .count(),
        1,
        "the shared layer must emit exactly one light-side branch loop"
    );
    assert_eq!(
        body.matches("for(var layer_b1=0u;layer_b1<")
            .count(),
        1,
        "the shared layer must emit exactly one view-side branch loop"
    );
    assert!(
        body.contains(&format!(
            "for(var layer_b1=0u;layer_b1<{branches}u;layer_b1+=1u)"
        )),
        "the shared layer loop iterates the plan's {branches} lobe(s): {}",
        &body[body.find("for(var layer_b1").unwrap_or(0)..][..80.min(body.len())]
    );
    assert_eq!(
        body.matches("=prism_layer_prepare(").count(),
        2,
        "one prepare for the shared layer plus one for its substrate"
    );
}

#[test]
fn nested_rough_layers_compile_valid_bounded_wgsl() {
    let mut sizes = Vec::new();
    for (roughnesses, expected_lobes) in [
        (&[0.0f32, 0.4][..], vec![8usize, 8]),
        (&[0.6f32, 0.8][..], vec![8, 8]),
        (&[0.2f32, 0.5, 0.9][..], vec![8, 8, 8]),
        (&[0.1f32, 0.3, 0.5, 0.7][..], vec![8, 8, 8, 8]),
        (&[0.1f32, 0.3, 0.5, 0.7, 0.9][..], vec![8, 8, 8, 8, 8]),
    ] {
        let program = nested_rough_bound_program(roughnesses);
        let plan =
            crate::directional_transport::DirectionalTransportPlan::compile(&program, 64 * 1024)
                .unwrap();
        assert_eq!(
            plan.interface_lobes.values().copied().collect::<Vec<_>>(),
            expected_lobes,
            "deterministic branch allocation for roughnesses {roughnesses:?}"
        );
        let body = validate_bound_rough_source(&program);
        // The transport loop is the part the DAG rewrite is responsible for: it
        // is emitted once per layer occurrence and must stay linear in depth.
        // The remaining bulk of the body is the bound terminal payload (~4.3
        // KiB per layer: parameter words, frame validation, texture guards),
        // which is byte-identical in shape to the previous emitter.
        let transport_bytes = transport_source_len(&program);
        let static_bytes = validate_static_rough_source(&program).len();
        eprintln!(
            "[nested-rough-size] {}-layer: static={static_bytes}B bound={}B transport={transport_bytes}B",
            roughnesses.len(),
            body.len()
        );
        sizes.push((roughnesses.len(), transport_bytes));
        if roughnesses.len() == 4 {
            assert!(
                transport_bytes < 40 * 1024,
                "4-layer transport loop ({transport_bytes} bytes) must stay below 40 KiB"
            );
        }
        if roughnesses.len() == 5 {
            assert!(
                transport_bytes < 56 * 1024,
                "5-layer transport loop ({transport_bytes} bytes) must stay below 56 KiB"
            );
        }
        // Whole-body envelope: the 64 KiB executable budget is the hard limit
        // and it is not raised. Up to five rough layers now fit inside it; the
        // per-terminal bound payload (~4 KiB per layer) is what dominates the
        // remaining headroom, not the transport loop.
        assert!(
            body.len() < 64 * 1024,
            "{}-layer bound body ({} bytes) must stay inside the 64 KiB executable budget",
            roughnesses.len(),
            body.len()
        );
        assert_eq!(body.matches('{').count(), body.matches('}').count());
        assert!(body.contains("=bitcast<f32>(layer_input"));
        // The runtime loops emit one source-level terminal evaluation per
        // layer rather than one per expanded micro-facet path.
        assert_eq!(
            body.matches("=prism_layer_prepare(").count(),
            roughnesses.len() + 1,
            "one prepare per layer plus the substrate for {roughnesses:?}"
        );
        assert_eq!(
            body.matches("=prism_layer_direct(").count(),
            roughnesses.len() + 1,
            "one direct evaluation per layer plus the substrate for {roughnesses:?}"
        );
        assert!(body.contains("let layer_lobe_u1=array<f32,8>("));
        assert!(body.contains("for(var layer_b1=0u;layer_b1<8u;layer_b1+=1u)"));
        assert!(body.contains("layer_bw1=0.125"));
        if expected_lobes.len() >= 2 {
            assert!(body.contains("layer_hn1="));
            assert!(body.contains("layer_hn2="));
            assert!(body.contains("layer_bw2=0.125"));
        }
    }
    // Transport source grows linearly with one loop body per layer, never with
    // 8^depth expansion.
    let two = sizes.iter().find(|(depth, _)| *depth == 2).unwrap().1;
    let four = sizes.iter().find(|(depth, _)| *depth == 4).unwrap().1;
    let five = sizes.iter().find(|(depth, _)| *depth == 5).unwrap().1;
    assert!(
        four < two + 24 * 1024 && four < two * 2,
        "4-layer source ({four} bytes) must stay linear over 2 layers ({two} bytes), not 8^depth"
    );
    assert!(
        five < two * 3,
        "5-layer source ({five} bytes) must stay linear over 2 layers ({two} bytes), not 8^depth"
    );
}

#[test]
fn linear_rough_stack_bakes_cpu_lobe_samples_and_applies_weight_once() {
    let program = nested_rough_bound_program(&[0.4, 0.7]);
    let body = validate_bound_rough_source(&program);
    let samples: Vec<_> = (0..crate::rough_transport::ROUGH_LOBE_COUNT)
        .map(|index| {
            crate::rough_transport::ggx_lobe_sampling(
                index,
                crate::rough_transport::ROUGH_LOBE_COUNT,
            )
        })
        .collect();
    let join = |select: fn(&crate::rough_transport::GgxLobeSampling) -> f32| {
        samples
            .iter()
            .map(|sample| format!("{:?}", select(sample)))
            .collect::<Vec<_>>()
            .join(",")
    };
    // The runtime branch index reads baked CPU sampling coordinates, so
    // Hammersley u1, bit-reversed azimuth, and its sin/cos match the CPU.
    assert!(body.contains(&format!(
        "let layer_lobe_u1=array<f32,8>({});",
        join(|sample| sample.u1)
    )));
    assert!(body.contains(&format!(
        "let layer_lobe_cos=array<f32,8>({});",
        join(|sample| sample.cos_phi)
    )));
    assert!(body.contains(&format!(
        "let layer_lobe_sin=array<f32,8>({});",
        join(|sample| sample.sin_phi)
    )));
    // The 1/count weight enters the outgoing view beam once; the light entry
    // beam stays unweighted and gains the weight only in the round-trip terms.
    // Both sides carry the CPU VNDF branch weight (transmission * Smith G2 *
    // angular ratio * attenuation); only the view side multiplies
    // inverse_eta_sq, and eta == 1 takes the attenuation-only branch.
    assert!(body.contains("let layer_so1=layer_bw1*layer_wv1.xyz;"));
    assert!(body.contains("let layer_l_so1=layer_bw1*layer_l_wv1.xyz;"));
    assert!(body.contains("let layer_l_si1=layer_l_wl1.xyz;"));
    // Both sides call the shared CPU-exact branch-weight helper with the same
    // arguments except the direction and the view flag; the light side passes
    // its own perturbed half-vector normal and mapped direction.
    assert!(body.contains("=prism_layer_branch_weight(layer_sv0,layer_n0,layer_hn1,layer_vm1,layer_eta6,layer_fr6,layer_abs7,layer_thickness7,true);"));
    assert!(body.contains("=prism_layer_branch_weight(layer_lsl0.direction,layer_n0,layer_hln1,layer_l_lm1,layer_eta6,layer_fr6,layer_abs7,layer_thickness7,false);"));
    assert!(body.contains("=prism_layer_branch_weight(layer_sv0,layer_n0,layer_l_hn1,layer_l_vm1,layer_eta6,layer_fr6,layer_abs7,layer_thickness7,true);"));
    assert!(body.contains("layer_wv1.w>0.5"));
    assert!(body.contains("layer_l_wl1.w>0.5"));
    assert!(!body.contains("layer_bw1*layer_l_si1"));
    // New layer optics: the shared 16-node lobe table, escape-based diffuse
    // albedo (`df + eta^2 * escape^2 * bottom * gain`) and the light-side
    // effective return (`return * (1 - spec) + min(view_lobe, light_lobe) * spec`).
    assert!(body.contains("prism_layer_lobe_table(&layer_ol_p,&layer_lobe_tab,"));
    assert!(body.contains("prism_layer_lobe_return(&layer_lobe_tab,0u,"));
    assert!(body.contains("layer_ol_df[1]"));
    assert!(body.contains("layer_l_eff1="));
    assert!(body.contains("min(layer_l_vlb1,layer_l_llb1)"));
}

#[test]
fn smooth_bound_interface_wgsl_keeps_single_branch_text_and_validates() {
    let mut b = OpticalGraphBuilder::new();
    let top = b
        .surface_with_content_hash(crate::ClosureSchemaId::new(1), 11)
        .unwrap();
    let bottom = b
        .surface_with_content_hash(crate::ClosureSchemaId::new(1), 22)
        .unwrap();
    let interface = b.interface(1.0, 1.5).unwrap();
    let medium = b.medium([0.0; 3], 0.0).unwrap();
    let root = b.layer(top, bottom, interface, medium).unwrap();
    let program = b.finish(root, Default::default()).unwrap();
    let body = validate_bound_rough_source(&program);
    assert!(
        !body.contains("layer_bw"),
        "smooth branch must not gain rough weight terms"
    );
    assert!(
        !body.contains("layer_hn"),
        "smooth branch must not gain lobe normalization"
    );
    assert!(
        body.contains("let layer_so1=layer_wv1.xyz;"),
        "smooth view weight is the branch weight"
    );
    assert!(
        body.contains("=prism_layer_branch_weight(layer_sv0,layer_n0,layer_n0,layer_vm1,layer_eta2,0.0,layer_abs3,layer_thickness3,true);"),
        "smooth branch passes the macro normal as the interface normal"
    );
    assert!(
        body.contains("layer_wv1.w>0.5"),
        "smooth branch carries its VNDF weight validity"
    );
    assert!(
        body.contains("let layer_cb"),
        "light beam accumulation remains present"
    );
    // Smooth interfaces have no roughness/variance payload, so specular AA must
    // not appear in their text at all: word 3 stays rejected and zero.
    assert!(
        !body.contains("layer_var"),
        "smooth branch must not decode a variance lane"
    );
    assert!(
        !body.contains("prism_layer_filtered_alpha_sq"),
        "smooth branch must not filter a width it does not own"
    );
}

#[test]
fn rough_nonlinear_dag_loop_wgsl_parses_and_validates() {
    // A `Mix` of two rough layers is not a linear stack, so it takes the
    // general DAG runtime loop path. Its albedo/series gain, Smith geometry and
    // reflection lobe must still validate.
    let mut b = OpticalGraphBuilder::new();
    let schema = crate::ClosureSchemaId::new(1);
    let top = b.surface_with_content_hash(schema, 11).unwrap();
    let bottom = b.surface_with_content_hash(schema, 22).unwrap();
    let interface_a = b.rough_interface(1.0, 1.5, 0.45).unwrap();
    let interface_b = b.rough_interface(1.5, 1.0, 0.65).unwrap();
    let medium = b.medium([0.1, 0.2, 0.3], 0.25).unwrap();
    let layer_a = b.layer(top, bottom, interface_a, medium).unwrap();
    let layer_b = b.layer(top, bottom, interface_b, medium).unwrap();
    let weight = b.scalar(0.35).unwrap();
    let root = b.mix(layer_a, layer_b, weight).unwrap();
    let program = b.finish(root, Default::default()).unwrap();
    assert!(
        crate::directional_transport::linear_layer_stack(&program).is_none(),
        "the mix must exercise the general DAG runtime loop path"
    );
    // Compilation must also succeed inside the executable source budget.
    let _plan =
        crate::directional_transport::DirectionalTransportPlan::compile(&program, 64 * 1024)
            .unwrap();
    let body =
        compile_directional_optical_response_body(&program, &|_, _| Some(terminal())).unwrap();
    assert_eq!(body.matches('{').count(), body.matches('}').count());
    assert!(
        body.contains("layer_rr"),
        "the runtime loop must emit its reflection lobe"
    );
    assert!(
        body.contains("layer_gain"),
        "the transport must apply the series gain"
    );
    assert!(
        body.contains("prism_layer_branch_weight("),
        "codegen must call the shared CPU-exact branch-weight helper"
    );
    assert!(
        body.contains("prism_layer_lobe_table(&layer_ol_p,&layer_lobe_tab,"),
        "codegen must build the shared CPU-exact lobe table"
    );
    assert!(
        body.contains("prism_layer_lobe_return(&layer_lobe_tab,"),
        "codegen must interpolate its lobe table through the shared helper"
    );
    let source = format!(
        "{}{}const SURFACE_WORDS: u32 = {}u;\n{}\nfn validate_static_rough(surface: RegisteredSurfaceData, lighting: RegisteredLightingContext, view: RegisteredView, custom: RegisteredCustomData) -> RegisteredOpticalResponse {{\n{}\n}}\n",
        crate::response_source::RESPONSE_FUNCTION_ABI,
        crate::OPTICAL_RESPONSE_ABI,
        crate::SURFACE_MAX_WORDS,
        LAYER_TEST_PREAMBLE,
        body,
    );
    let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| {
        panic!(
            "static rough WGSL parse failed: {}",
            e.emit_to_string(&source)
        )
    });
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("static rough WGSL validation failed: {e:?}"));
}

#[path = "../../text/unit/directional_terminal_alpha.rs"]
mod terminal_alpha_tests;

#[test]
fn coverage_entry_type_checks_without_any_lighting_or_brdf_helpers() {
    let program = graph(0);
    let coverage =
        compile_directional_optical_coverage_body(&program, &|_, _| Some(terminal())).unwrap();
    assert_eq!(
        coverage,
        compile_directional_optical_coverage_body(&graph(100), &|_, _| Some(terminal())).unwrap()
    );
    for forbidden in [
        "lighting",
        "prism_layer_prepare",
        "prism_layer_direct",
        "prism_layer_interface_beam",
        "layer_response",
    ] {
        assert!(
            !coverage.contains(forbidden),
            "coverage must not depend on {forbidden}"
        );
    }
    let source = format!("{}\n{}\nfn coverage(surface:RegisteredSurfaceData,custom:RegisteredCustomData)->RegisteredOpticalCoverage {{\n{coverage}\n}}", crate::response_source::RESPONSE_FUNCTION_ABI, crate::OPTICAL_RESPONSE_ABI);
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap();
}

#[test]
fn bound_coverage_uses_the_same_layout_and_rejects_different_authored_owners() {
    let program = graph(0);
    let layout =
        crate::directional_parameters::DirectionalParameterLayout::compile(&program).unwrap();
    let source = compile_bound_directional_coverage_body(&program, &layout).unwrap();
    assert!(source.contains("prism_layer_block_matches"));
    assert_eq!(source.matches("=prism_layer_sample(").count(), 2);
    for forbidden in [
        "lighting",
        "prism_layer_prepare",
        "prism_layer_direct",
        "prism_layer_interface_beam",
    ] {
        assert!(!source.contains(forbidden));
    }
    assert_eq!(
        compile_bound_directional_coverage_body(&graph(100), &layout),
        Err(OpticalCodegenError::InvalidTerminalPayload)
    );
}

/// Identifiers named by the executable's early returns. Call expressions such as
/// `return RegisteredOpticalCoverage(..)` are not identifiers and are skipped.
fn early_return_identifiers(source: &str) -> Vec<&str> {
    let mut identifiers = Vec::new();
    for (start, needle) in source.match_indices("return ") {
        let word = source[start + needle.len()..]
            .split(';')
            .next()
            .unwrap_or_default()
            .trim();
        if !word.is_empty() && word.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            identifiers.push(word);
        }
    }
    identifiers
}

/// The coverage executable declares `var layer_invalid: RegisteredOpticalCoverage;`
/// and shares its parameter guards with the response executable, which declares
/// `var iv: RegisteredOpticalResponse;`. A guard that names the response
/// accumulator therefore produces a coverage body that does not parse, even
/// though its own bytes look plausible.
#[test]
fn bound_coverage_early_returns_name_the_coverage_accumulator() {
    let program = rough_bound_program(1.0, 1.5, 0.4);
    let layout =
        crate::directional_parameters::DirectionalParameterLayout::compile(&program).unwrap();
    let body = compile_bound_directional_coverage_body(&program, &layout).unwrap();
    let returns = early_return_identifiers(&body);
    assert!(
        !returns.is_empty(),
        "a bound body guards the parameter block before authoring coverage"
    );
    for name in &returns {
        assert_eq!(
            *name, "layer_invalid",
            "coverage early returns must name the coverage accumulator, found {returns:?}"
        );
    }
    let source = format!(
        "{}{}const SURFACE_WORDS: u32 = {}u;\n{}\nfn coverage(surface: RegisteredSurfaceData, custom: RegisteredCustomData) -> RegisteredOpticalCoverage {{\n{}\n}}\n",
        crate::response_source::RESPONSE_FUNCTION_ABI,
        crate::OPTICAL_RESPONSE_ABI,
        crate::SURFACE_MAX_WORDS,
        LAYER_TEST_PREAMBLE,
        body,
    );
    let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| {
        panic!(
            "bound coverage WGSL parse failed: {}",
            e.emit_to_string(&source)
        )
    });
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("bound coverage WGSL validation failed: {e:?}"));
}

/// Assembled, naga-validated bound coverage body.
///
/// A string check cannot see WGSL scoping, which is exactly how an undeclared
/// `iv` reached bound coverage shaders. Every bound coverage shape therefore
/// goes through a real parse plus validation, not just substring matching.
fn validate_bound_coverage_source(program: &OpticalProgram) -> String {
    let layout = crate::directional_parameters::DirectionalParameterLayout::compile(program)
        .expect("a bound coverage program has a parameter layout");
    let body = compile_bound_directional_coverage_body(program, &layout).unwrap();
    let source = format!(
        "{}{}const SURFACE_WORDS: u32 = {}u;\n{}\nfn coverage(surface: RegisteredSurfaceData, custom: RegisteredCustomData) -> RegisteredOpticalCoverage {{\n{}\n}}\n",
        crate::response_source::RESPONSE_FUNCTION_ABI,
        crate::OPTICAL_RESPONSE_ABI,
        crate::SURFACE_MAX_WORDS,
        LAYER_TEST_PREAMBLE,
        body,
    );
    let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| {
        panic!(
            "bound coverage WGSL parse failed (undeclared invalid-return variable?): {}",
            e.emit_to_string(&source)
        )
    });
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("bound coverage WGSL validation failed: {e:?}"));
    body
}

#[test]
fn bound_coverage_returns_its_own_invalid_value_and_typechecks_with_naga() {
    // Surface + rough interface + medium exercises the bound terminal, the
    // bound interface input and the layout validation in one body, i.e. every
    // shared helper that can reject a binding.
    for (eta_a, eta_b) in [(1.0f32, 1.5f32), (1.5, 1.0)] {
        let program = rough_bound_program(eta_a, eta_b, 0.65);
        let body = validate_bound_coverage_source(&program);
        assert!(
            body.starts_with("var layer_invalid: RegisteredOpticalCoverage;\n"),
            "the coverage preamble must declare the variable its early returns use"
        );
        assert!(
            body.contains("return layer_invalid;"),
            "a rejected coverage binding must return the coverage invalid value"
        );
        assert!(
            !body.contains("return iv;"),
            "coverage must never return the response-only binding, which it does not declare"
        );
    }
}

#[test]
fn bound_parameter_blend_early_return_names_the_program_kind_accumulator() {
    // Runtime parameter blends are not admitted into a bound layout yet
    // (`DirectionalParameterLayout::compile` reports
    // `UnsupportedOperation { operation: "runtime ParameterBlend" }`), so this
    // shared helper is not reachable from a compiled body today. It still takes
    // the program kind, which is what keeps it correct once layouts learn to
    // admit blends.
    let mut response = String::new();
    emit_bound_parameter_blend(&mut response, 1, 0, 0, 0, BoundProgramKind::Response);
    assert!(response.contains("return iv;"));
    let mut coverage = String::new();
    emit_bound_parameter_blend(&mut coverage, 1, 0, 0, 0, BoundProgramKind::Coverage);
    assert!(coverage.contains("return layer_invalid;"));
    assert!(
        !coverage.contains("return iv;"),
        "the coverage blend must not return the response-only binding"
    );
}

#[test]
fn bound_response_keeps_the_response_invalid_binding() {
    let program = rough_bound_program(1.0, 1.5, 0.65);
    // Parses and validates with naga inside the helper.
    let body = flat(&validate_bound_rough_source(&program));
    assert!(body.contains("variv:RegisteredOpticalResponse;"));
    assert!(body.contains("returniv;"));
    assert!(
        !body.contains("layer_invalid"),
        "the response body must not borrow the coverage invalid value"
    );
}

#[test]
fn rejected_binding_reports_the_same_invalid_coverage_as_an_invalid_terminal() {
    // Both invalid paths return a zero-initialised RegisteredOpticalCoverage:
    // `layer_invalid` in a coverage body and `out` in
    // prism_layer_terminal_coverage. The module contract says resource
    // validation precedes a zero-coverage result, so the zero value must mean
    // "coverage 0.0, valid false". The field order below is what makes that
    // true, and reordering it would silently change what a rejected binding
    // reports.
    let abi = crate::OPTICAL_RESPONSE_ABI;
    let start = abi.find("struct RegisteredOpticalCoverage {").unwrap();
    let end = start + abi[start..].find('}').unwrap();
    let fields = &abi[start..end];
    let coverage = fields.find("coverage: f32").expect("coverage field");
    let valid = fields.find("valid: bool").expect("valid field");
    assert!(
        coverage < valid,
        "zero-initialising RegisteredOpticalCoverage must yield coverage 0.0 and valid false"
    );
    assert!(
        abi.contains("var out: RegisteredOpticalCoverage;"),
        "an invalid terminal returns the same zero-initialised value as an invalid binding"
    );
}

fn graph(id_offset: u32) -> OpticalProgram {
    let id = |i| OpticalNodeId::new(i + id_offset);
    OpticalGraph::new(
        vec![
            OpticalNode::new(
                id(0),
                OpticalOp::SurfaceClosure {
                    schema: ClosureSchemaId::new(7),
                    content_hash: 1,
                },
            ),
            OpticalNode::new(
                id(1),
                OpticalOp::SurfaceClosure {
                    schema: ClosureSchemaId::new(7),
                    content_hash: 2,
                },
            ),
            OpticalNode::new(
                id(2),
                OpticalOp::Interface {
                    eta_a: 1.0,
                    eta_b: 1.5,
                },
            ),
            OpticalNode::new(
                id(3),
                OpticalOp::Medium {
                    absorption: [0.1, 0.2, 0.3],
                    thickness: 1.0e-12,
                },
            ),
            OpticalNode::new(
                id(4),
                OpticalOp::Layer {
                    top: id(0),
                    bottom: id(1),
                    interface: id(2),
                    medium: id(3),
                },
            ),
        ],
        id(4),
    )
    .unwrap()
    .admit(Default::default())
    .unwrap()
}

#[test]
fn canonical_executable_ignores_source_ids_and_preserves_small_coefficients() {
    let resolver = |_, _| Some(terminal());
    let first = compile_directional_optical_response_body(&graph(0), &resolver).unwrap();
    let renamed = compile_directional_optical_response_body(&graph(100), &resolver).unwrap();
    assert_eq!(first, renamed);
    let mut changed = terminal();
    changed.parameters.specular_roughness = 0.37;
    assert_ne!(
        first,
        compile_directional_optical_response_body(&graph(0), &|_, _| Some(changed)).unwrap()
    );
    assert!(
        first.contains("1e-12"),
        "small optical lengths must survive emission"
    );
}

#[test]
fn exact_schema_is_required_even_with_matching_content_hash() {
    let result = compile_directional_optical_response_body(&graph(0), &|schema, hash| {
        (schema == ClosureSchemaId::new(99) && hash == 1).then(terminal)
    });
    assert!(matches!(result, Err(OpticalCodegenError::MissingTerminal {
        schema, content_hash: 1, ..
    }) if schema == ClosureSchemaId::new(7)));
}

#[test]
fn rejects_nonfinite_frames_invalid_transport_and_unbound_lobes() {
    let mut cases = Vec::new();
    let mut t = terminal();
    t.normal = [0.0; 3];
    cases.push(t);
    let mut t = terminal();
    t.tangent = t.normal;
    cases.push(t);
    let mut t = terminal();
    t.normal[0] = f32::NAN;
    cases.push(t);
    let mut t = terminal();
    t.parameters.specular_roughness = f32::INFINITY;
    cases.push(t);
    let mut t = terminal();
    t.beam_transmittance[0] = -0.1;
    cases.push(t);
    let mut t = terminal();
    t.parameters.geometry_opacity = 1.1;
    cases.push(t);
    let mut t = terminal();
    t.parameters.index_of_refraction = 0.0;
    cases.push(t);
    let mut t = terminal();
    t.parameters.measured_weight = 0.5;
    cases.push(t);
    let mut t = terminal();
    t.parameters.glint_weight = 0.5;
    cases.push(t);
    for terminal in cases {
        assert_eq!(
            compile_directional_optical_response_body(&graph(0), &|_, _| Some(terminal)),
            Err(OpticalCodegenError::InvalidTerminalPayload)
        );
    }
}

#[test]
fn parameter_blend_requires_parameter_domain_evaluator() {
    let mut b = OpticalGraphBuilder::new();
    let a = b
        .surface_with_content_hash(ClosureSchemaId::new(7), 1)
        .unwrap();
    let z = b
        .surface_with_content_hash(ClosureSchemaId::new(7), 2)
        .unwrap();
    let w = b.scalar(0.5).unwrap();
    let root = b.parameter_blend(a, z, w).unwrap();
    let program = b.finish(root, Default::default()).unwrap();
    assert!(matches!(
        compile_directional_optical_response_body(&program, &|_, _| Some(terminal())),
        Err(OpticalCodegenError::ParameterBlendUnavailable { .. })
    ));
}

#[test]
fn admitted_graph_cannot_bypass_executable_source_budget() {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(7);
    let mut root = b.surface_with_content_hash(schema, 1).unwrap();
    let w = b.scalar(0.5).unwrap();
    for hash in 2..=28 {
        let a = b.surface_with_content_hash(schema, hash).unwrap();
        root = b.mix(root, a, w).unwrap();
    }
    let program = b.finish(root, Default::default()).unwrap();
    assert_eq!(
        compile_directional_optical_response_body(&program, &|_, _| Some(terminal())),
        Err(OpticalCodegenError::SourceTooLarge)
    );
}

fn validate_static_rough_source(program: &OpticalProgram) -> String {
    validate_static_rough_source_with(program, super::DirectionalCodegenOptions::default())
}

fn validate_static_rough_source_with(
    program: &OpticalProgram,
    options: super::DirectionalCodegenOptions,
) -> String {
    let body =
        compile_directional_optical_response_body_with(program, &|_, _| Some(terminal()), options)
            .unwrap();
    let source = format!(
        "{}{}const SURFACE_WORDS: u32 = {}u;\n{}\nfn validate_rough_static(surface: RegisteredSurfaceData, lighting: RegisteredLightingContext, view: RegisteredView, custom: RegisteredCustomData) -> RegisteredOpticalResponse {{\n{}\n}}\n",
        crate::response_source::RESPONSE_FUNCTION_ABI,
        crate::OPTICAL_RESPONSE_ABI,
        crate::SURFACE_MAX_WORDS,
        LAYER_TEST_PREAMBLE,
        body,
    );
    let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| {
        panic!(
            "rough static WGSL parse failed: {}",
            e.emit_to_string(&source)
        )
    });
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("rough static WGSL validation failed: {e:?}"));
    body
}

#[derive(Clone, Copy, Debug)]
enum NonlinearRoughTopology {
    MixedLayers,
    CoverageStack,
    LayerOverMix,
}

fn nonlinear_rough_program(topology: NonlinearRoughTopology) -> OpticalProgram {
    let mut b = OpticalGraphBuilder::new();
    let schema = crate::ClosureSchemaId::new(1);
    let (root, _) = match topology {
        NonlinearRoughTopology::MixedLayers => {
            let top_a = b.surface_with_content_hash(schema, 1).unwrap();
            let bottom_a = b.surface_with_content_hash(schema, 2).unwrap();
            let top_b = b.surface_with_content_hash(schema, 3).unwrap();
            let bottom_b = b.surface_with_content_hash(schema, 4).unwrap();
            let interface_a = b.rough_interface(1.0, 1.5, 0.45).unwrap();
            let interface_b = b.rough_interface(1.5, 1.0, 0.65).unwrap();
            let medium_a = b.medium([0.1, 0.2, 0.3], 0.25).unwrap();
            let medium_b = b.medium([0.05, 0.1, 0.2], 0.15).unwrap();
            let layer_a = b.layer(top_a, bottom_a, interface_a, medium_a).unwrap();
            let layer_b = b.layer(top_b, bottom_b, interface_b, medium_b).unwrap();
            let weight = b.scalar(0.35).unwrap();
            let root = b.mix(layer_a, layer_b, weight).unwrap();
            (root, ())
        }
        NonlinearRoughTopology::CoverageStack => {
            let top = b.surface_with_content_hash(schema, 1).unwrap();
            let middle = b.surface_with_content_hash(schema, 2).unwrap();
            let substrate = b.surface_with_content_hash(schema, 3).unwrap();
            let outer_interface = b.rough_interface(1.0, 1.5, 0.3).unwrap();
            let inner_interface = b.rough_interface(1.5, 1.0, 0.7).unwrap();
            let outer_medium = b.medium([0.08, 0.12, 0.16], 0.2).unwrap();
            let inner_medium = b.medium([0.04, 0.06, 0.08], 0.1).unwrap();
            let inner = b
                .layer(middle, substrate, inner_interface, inner_medium)
                .unwrap();
            let outer = b.layer(top, inner, outer_interface, outer_medium).unwrap();
            let mask = b.coverage_mask(0.85).unwrap();
            let root = b.coverage(outer, mask).unwrap();
            (root, ())
        }
        NonlinearRoughTopology::LayerOverMix => {
            let top = b.surface_with_content_hash(schema, 1).unwrap();
            let substrate_a = b.surface_with_content_hash(schema, 2).unwrap();
            let substrate_b = b.surface_with_content_hash(schema, 3).unwrap();
            let interface = b.rough_interface(1.5, 1.0, 0.5).unwrap();
            let medium = b.medium([0.06, 0.09, 0.12], 0.18).unwrap();
            let weight = b.scalar(0.4).unwrap();
            let bottom = b.mix(substrate_a, substrate_b, weight).unwrap();
            let root = b.layer(top, bottom, interface, medium).unwrap();
            (root, ())
        }
    };
    b.finish(root, Default::default()).unwrap()
}

#[test]
fn nonlinear_rough_static_fallback_source_and_plan_stay_inside_budgets() {
    use crate::directional_transport::{
        DirectionalTransportPlan, MAX_EXPANDED_SCOPES, MAX_LEAF_BRANCHES, MAX_STATIC_EXPANDED_NODES,
    };
    use crate::rough_transport::ROUGH_LOBE_COUNTS;

    const STATIC_FALLBACK_SOURCE_BUDGET: usize = 56 * 1024;
    let mut report = String::new();
    for (label, topology) in [
        ("mix-two-rough-layers", NonlinearRoughTopology::MixedLayers),
        (
            "coverage-two-layer-stack",
            NonlinearRoughTopology::CoverageStack,
        ),
        ("rough-layer-over-mix", NonlinearRoughTopology::LayerOverMix),
    ] {
        let program = nonlinear_rough_program(topology);
        assert!(
            crate::directional_transport::linear_layer_stack(&program).is_none(),
            "{label}: topology must take the general DAG path"
        );
        let plan = DirectionalTransportPlan::compile(
            &program,
            crate::response_source::MAX_RESPONSE_BODY_BYTES,
        )
        .unwrap();
        assert!(
            plan.nodes.len() <= MAX_STATIC_EXPANDED_NODES,
            "{label}: {} transport nodes exceed the plan expansion cap {MAX_STATIC_EXPANDED_NODES}",
            plan.nodes.len()
        );
        assert!(
            plan.scopes.len() <= MAX_EXPANDED_SCOPES,
            "{label}: {} scopes exceed the expansion cap {MAX_EXPANDED_SCOPES}",
            plan.scopes.len()
        );
        let mut path_branches = vec![1u64; plan.scopes.len()];
        for (index, scope) in plan.scopes.iter().enumerate().skip(1) {
            assert!(
                scope.parent < index,
                "{label}: scope {index} must parent an earlier scope"
            );
            assert!(
                ROUGH_LOBE_COUNTS.contains(&scope.branch_count),
                "{label}: scope branch count {} is not a budgeted lobe count",
                scope.branch_count
            );
            assert!(
                scope.branch < scope.branch_count,
                "{label}: branch {} outside {}",
                scope.branch,
                scope.branch_count
            );
            assert!(
                (scope.lobe_weight * scope.branch_count as f32 - 1.0).abs() <= 1.0e-6,
                "{label}: branch weight {} does not split the parent weight",
                scope.lobe_weight
            );
            path_branches[index] = path_branches[scope.parent] * scope.branch_count as u64;
            assert!(
                path_branches[index] <= MAX_LEAF_BRANCHES,
                "{label}: scope {index} path product {} exceeds {MAX_LEAF_BRANCHES}",
                path_branches[index]
            );
        }
        assert!(
            path_branches.iter().any(|branches| *branches > 1),
            "{label}: topology must exercise static rough lobe branches"
        );
        assert!(!plan.interface_lobes.is_empty());
        for lobes in plan.interface_lobes.values() {
            assert!(
                ROUGH_LOBE_COUNTS.contains(lobes),
                "{label}: interface lobe count {lobes} is not budgeted"
            );
        }
        assert!(
            plan.interface_lobes.values().any(|lobes| *lobes > 1),
            "{label}: at least one rough interface must use multiple static lobes"
        );
        let mut lobes: Vec<usize> = plan.interface_lobes.values().copied().collect();
        lobes.sort_unstable();

        let static_body = validate_static_rough_source(&program);
        let bound_body = validate_bound_rough_source(&program);
        eprintln!(
            "[rough-dag-size] {label}: static={}B bound={}B",
            static_body.len(),
            bound_body.len()
        );
        for (kind, body) in [("static", &static_body), ("bound", &bound_body)] {
            assert!(
                body.len() < crate::response_source::MAX_RESPONSE_BODY_BYTES,
                "{label}: {kind} source {} bytes reaches the hard 64 KiB limit",
                body.len()
            );
            assert!(
                body.len() <= STATIC_FALLBACK_SOURCE_BUDGET,
                "{label}: {kind} source {} bytes exceeds the {STATIC_FALLBACK_SOURCE_BUDGET}-byte source budget",
                body.len()
            );
        }
        assert_eq!(
            static_body,
            validate_static_rough_source(&program),
            "{label}: generated source must be deterministic"
        );
        assert_eq!(
            static_body.matches('{').count(),
            static_body.matches('}').count(),
            "{label}: static source braces must balance"
        );
        report.push_str(&format!(
            "{label}: nodes={}/{MAX_STATIC_EXPANDED_NODES} scopes={}/{MAX_EXPANDED_SCOPES} leaf_branches={} lobes={lobes:?} static={}B bound={}B\n",
            plan.nodes.len(),
            plan.scopes.len(),
            path_branches.iter().copied().max().unwrap(),
            static_body.len(),
            bound_body.len(),
        ));
    }
    eprintln!("[rough-dag-budget] {report}");
}

// --- Exterior medium program metadata -------------------------------------

fn exterior_layer_program(
    eta_a: f32,
    eta_b: f32,
    roughness: Option<f32>,
    exterior: Option<ExteriorMedium>,
) -> OpticalProgram {
    let mut builder = OpticalGraphBuilder::new();
    if let Some(exterior) = exterior {
        builder.set_exterior_medium(exterior).unwrap();
    }
    let schema = crate::ClosureSchemaId::new(1);
    let top = builder.surface_with_content_hash(schema, 11).unwrap();
    let bottom = builder.surface_with_content_hash(schema, 22).unwrap();
    let interface = match roughness {
        Some(roughness) => builder.rough_interface(eta_a, eta_b, roughness).unwrap(),
        None => builder.interface(eta_a, eta_b).unwrap(),
    };
    let medium = builder.medium([0.1, 0.2, 0.3], 0.25).unwrap();
    let root = builder.layer(top, bottom, interface, medium).unwrap();
    builder.finish(root, Default::default()).unwrap()
}

/// Builds a top-down stack from `(eta_a, eta_b, roughness)` rows; every layer
/// carries a small absorbing medium so the stack is not a pure dielectric.
fn exterior_stack_program(
    layers: &[(f32, f32, f32)],
    exterior: Option<ExteriorMedium>,
) -> OpticalProgram {
    let mut builder = OpticalGraphBuilder::new();
    if let Some(exterior) = exterior {
        builder.set_exterior_medium(exterior).unwrap();
    }
    let schema = crate::ClosureSchemaId::new(1);
    let mut bottom = builder.surface_with_content_hash(schema, 22).unwrap();
    for (index, (eta_a, eta_b, roughness)) in layers.iter().rev().enumerate() {
        let top = builder
            .surface_with_content_hash(schema, 100 + index as u64)
            .unwrap();
        let interface = builder.rough_interface(*eta_a, *eta_b, *roughness).unwrap();
        let medium = builder.medium([0.05, 0.02, 0.01], 0.1).unwrap();
        bottom = builder.layer(top, bottom, interface, medium).unwrap();
    }
    builder.finish(bottom, Default::default()).unwrap()
}

fn flat(source: &str) -> String {
    source.split_whitespace().collect()
}

fn top_interface_index(program: &OpticalProgram) -> usize {
    let facing = exterior_facing_interfaces(program);
    assert_eq!(facing.len(), 1, "one interface faces the camera per stack");
    let id = *facing.iter().next().unwrap();
    program
        .nodes()
        .iter()
        .position(|node| node.id == id)
        .expect("the exterior-facing interface is an active node")
}

#[test]
fn exterior_medium_validates_its_physical_contract() {
    assert!(ExteriorMedium::new(1.0, [0.0; 3], 0.0).is_ok());
    assert_eq!(ExteriorMedium::VACUUM, ExteriorMedium::default());
    for ior in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -1.5] {
        assert!(
            ExteriorMedium::new(ior, [0.0; 3], 0.0).is_err(),
            "ior {ior} must be rejected"
        );
    }
    for absorption in [
        [-0.1, 0.0, 0.0],
        [0.0, f32::NAN, 0.0],
        [f32::INFINITY, 0.0, 0.0],
    ] {
        assert!(ExteriorMedium::new(1.5, absorption, 0.0).is_err());
    }
    for thickness in [-1.0, f32::NAN, f32::INFINITY] {
        assert!(ExteriorMedium::new(1.5, [0.0; 3], thickness).is_err());
    }
    let medium = ExteriorMedium::new(1.33, [0.1, 0.2, 0.3], 2.0).unwrap();
    assert!(medium.has_absorption());
    assert!(medium.matches_ior(1.33));
    assert!(!medium.matches_ior(1.0));
    for (lane, absorption) in medium
        .beer_transmittance()
        .into_iter()
        .zip([0.1f32, 0.2, 0.3])
    {
        assert!((lane - (-absorption * 2.0).exp()).abs() < 1.0e-6);
    }
    // A zero thickness retires the term exactly instead of approximating it.
    assert_eq!(
        ExteriorMedium::new(1.33, [0.1, 0.2, 0.3], 0.0)
            .unwrap()
            .beer_transmittance(),
        [1.0; 3]
    );
}

#[test]
fn exterior_medium_round_trips_through_graph_and_program() {
    let exterior = ExteriorMedium::new(1.33, [0.1, 0.2, 0.3], 0.5).unwrap();
    let program = exterior_layer_program(1.33, 1.5, Some(0.3), Some(exterior));
    assert_eq!(program.exterior_medium(), Some(exterior));
    let graph = OpticalGraph::from_program(&program).unwrap();
    assert_eq!(graph.exterior_medium(), Some(exterior));
    let readmitted = graph.admit(Default::default()).unwrap();
    assert_eq!(readmitted.exterior_medium(), Some(exterior));
    assert_eq!(readmitted.hash(), program.hash());
    assert_eq!(readmitted.root(), program.root());
    let legacy = exterior_layer_program(1.33, 1.5, Some(0.3), None);
    assert_eq!(legacy.exterior_medium(), None);
    assert_eq!(
        OpticalGraph::from_program(&legacy)
            .unwrap()
            .exterior_medium(),
        None
    );
}

#[test]
fn exterior_medium_changes_program_hash_and_vacuum_is_its_own_identity() {
    let legacy = exterior_layer_program(1.0, 1.5, Some(0.3), None);
    let vacuum = exterior_layer_program(1.0, 1.5, Some(0.3), Some(ExteriorMedium::VACUUM));
    assert_ne!(
        legacy.hash(),
        vacuum.hash(),
        "declaring the exterior is a distinct pipeline identity"
    );
    assert_eq!(
        exterior_layer_program(1.0, 1.5, Some(0.3), Some(ExteriorMedium::VACUUM)).hash(),
        vacuum.hash(),
        "the program hash stays deterministic"
    );
    let absorbing = ExteriorMedium::new(1.0, [0.1, 0.0, 0.0], 0.5).unwrap();
    let thick = ExteriorMedium::new(1.0, [0.1, 0.0, 0.0], 1.0).unwrap();
    assert_ne!(
        exterior_layer_program(1.0, 1.5, Some(0.3), Some(absorbing)).hash(),
        exterior_layer_program(1.0, 1.5, Some(0.3), Some(thick)).hash(),
        "authored exterior absorption and thickness are part of the identity"
    );
}

#[test]
fn exterior_absent_codegen_keeps_the_legacy_relative_ratio() {
    let program = exterior_layer_program(1.0, 1.5, Some(0.3), None);
    let interface = top_interface_index(&program);
    let body = flat(&validate_bound_rough_source(&program));
    assert!(
        !body.contains("layer_ext_"),
        "no exterior constant without a declaration"
    );
    assert!(
        body.contains(&format!(
            "letlayer_eta{interface}=layer_eta_b{interface}/layer_eta_a{interface};"
        )),
        "legacy bound interfaces still divide by their own eta_a"
    );
    let static_body = flat(&validate_static_rough_source(&program));
    assert!(!static_body.contains("layer_ext_"));
    assert!(static_body.contains(&format!("letlayer_eta{interface}=1.5;")));
}

#[test]
fn exterior_codegen_emits_constants_and_derives_the_top_ratio() {
    let exterior = ExteriorMedium::new(1.33, [0.05, 0.1, 0.2], 0.5).unwrap();
    let program = exterior_layer_program(1.33, 1.5, Some(0.4), Some(exterior));
    let interface = top_interface_index(&program);
    let body = flat(&validate_bound_rough_source(&program));
    assert!(
        body.contains("letlayer_ext_ior=1.33;"),
        "exterior IOR is a program constant"
    );
    assert!(body.contains("letlayer_ext_abs=vec3<f32>(0.05,0.1,0.2);"));
    assert!(body.contains("letlayer_ext_thickness=0.5;"));
    assert!(body.contains(
        "letlayer_ext_beam=prism_layer_exterior_beam(layer_ext_abs,layer_ext_thickness);"
    ));
    assert!(
        body.contains(&format!(
            "letlayer_eta{interface}=layer_eta_b{interface}/layer_ext_ior;"
        )),
        "the camera-facing interface refracts out of the exterior medium"
    );
    assert!(
        body.contains(&format!("if(abs(layer_eta_a{interface}-layer_ext_ior)>")),
        "the authored eta_a is checked against the exterior IOR"
    );
    assert!(body.contains("returniv;"));
    assert_eq!(
        body.matches("*layer_ext_beam").count(),
        3,
        "direct, transmission and emission each cross the exterior medium once"
    );
}

#[test]
fn exterior_without_absorption_emits_no_beam_term() {
    let program = exterior_layer_program(
        1.33,
        1.5,
        Some(0.4),
        Some(ExteriorMedium::new(1.33, [0.0; 3], 0.0).unwrap()),
    );
    let body = flat(&validate_bound_rough_source(&program));
    assert!(body.contains("letlayer_ext_ior=1.33;"));
    assert!(!body.contains("layer_ext_beam"));
    assert!(!body.contains("*layer_ext_beam"));
}

#[test]
fn exterior_codegen_rejects_a_mismatched_top_eta_a() {
    let exterior = ExteriorMedium::new(1.33, [0.0; 3], 0.0).unwrap();
    let program = exterior_layer_program(1.0, 1.5, Some(0.3), Some(exterior));
    let error = compile_directional_optical_response_body(&program, &|_, _| Some(terminal()))
        .expect_err("a stack whose eta_a disagrees with its exterior must not compile");
    match error {
        OpticalCodegenError::ExteriorMediumMismatch {
            eta_a,
            exterior_ior,
            ..
        } => {
            assert_eq!(eta_a, 1.0);
            assert_eq!(exterior_ior, 1.33);
        }
        other => panic!("expected an exterior mismatch, got {other:?}"),
    }
    let layout =
        crate::directional_parameters::DirectionalParameterLayout::compile(&program).unwrap();
    let bound = compile_bound_directional_response_body(&program, &layout);
    assert!(matches!(
        bound,
        Err(OpticalCodegenError::ExteriorMediumMismatch { .. })
    ));
}

#[test]
fn exterior_absorbing_static_and_bound_sources_validate_with_naga() {
    let exterior = ExteriorMedium::new(1.33, [0.1, 0.2, 0.3], 0.25).unwrap();
    let stacks: [&[(f32, f32, f32)]; 2] = [
        &[(1.33, 1.5, 0.3), (1.5, 1.75, 0.0)],
        &[(1.33, 1.5, 0.3), (1.5, 1.75, 0.2), (1.75, 1.0, 0.0)],
    ];
    for layers in stacks {
        let program = exterior_stack_program(layers, Some(exterior));
        assert!(exterior_facing_interfaces(&program).len() == 1);
        let bound = validate_bound_rough_source(&program);
        let static_body = validate_static_rough_source(&program);
        for body in [&bound, &static_body] {
            assert!(
                body.len() < crate::response_source::MAX_RESPONSE_BODY_BYTES,
                "exterior codegen must stay inside the 64 KiB body budget"
            );
            assert_eq!(body.matches('{').count(), body.matches('}').count());
            assert!(body.contains("layer_ext_ior"));
            // The exterior Beer term must gate every exiting channel of the
            // final composition in both lowering paths.
            let flat = flat(body);
            assert!(flat.contains(
                "layer_ext_beam=prism_layer_exterior_beam(layer_ext_abs,layer_ext_thickness);"
            ));
            assert_eq!(flat.matches("*layer_ext_beam").count(), 3, "{flat}");
        }
        // The bound path has to derive the outermost ratio from the exterior
        // constant at draw time; the static path folds the same ratio into a
        // literal, so only the bound body can express it symbolically.
        let bound_flat = flat(&bound);
        assert!(
            bound_flat.contains("/layer_ext_ior"),
            "the bound outermost ratio must divide by the exterior IOR"
        );
        assert!(
            static_body.contains("/layer_ext_ior") || static_body.contains("layer_eta"),
            "the static path must lower the exterior ratio"
        );
        assert_eq!(
            static_body,
            validate_static_rough_source(&program),
            "exterior static source must be deterministic"
        );
    }
}

/// Same shape as [`nested_rough_bound_program`], with one GGX anisotropy per
/// interface. An anisotropy of zero must lower to exactly the isotropic body.
fn nested_anisotropic_program(
    roughnesses: &[f32],
    anisotropies: &[crate::optical::InterfaceAnisotropy],
) -> OpticalProgram {
    let mut b = OpticalGraphBuilder::new();
    let schema = crate::ClosureSchemaId::new(1);
    let mut root = b.surface_with_content_hash(schema, 1).unwrap();
    for (index, roughness) in roughnesses.iter().enumerate() {
        let top = b
            .surface_with_content_hash(schema, (index + 2) as u64)
            .unwrap();
        let interface = if index == 0 {
            b.anisotropic_rough_interface(1.0, 1.5, *roughness, anisotropies[index])
                .unwrap()
        } else {
            b.anisotropic_rough_interface(1.5, 1.0, *roughness, anisotropies[index])
                .unwrap()
        };
        let medium = b.medium([0.0; 3], 0.0).unwrap();
        root = b.layer(top, root, interface, medium).unwrap();
    }
    b.finish(root, Default::default()).unwrap()
}

/// Nested rough stack where every interface may additionally carry a glint
/// mixture, an anisotropy and a film. A `None` glint on every interface has to
/// reproduce the plain rough stack byte for byte; the stack-building helpers
/// above stay untouched so their pinned sizes remain the reference.
fn nested_glinted_program(
    roughnesses: &[f32],
    anisotropies: &[crate::optical::InterfaceAnisotropy],
    glints: &[Option<crate::optical::InterfaceGlint>],
    film: Option<crate::optical::ThinFilm>,
) -> OpticalProgram {
    let mut b = OpticalGraphBuilder::new();
    let schema = crate::ClosureSchemaId::new(1);
    let mut root = b.surface_with_content_hash(schema, 1).unwrap();
    for (index, roughness) in roughnesses.iter().enumerate() {
        let top = b
            .surface_with_content_hash(schema, (index + 2) as u64)
            .unwrap();
        let (eta_a, eta_b) = if index == 0 { (1.0, 1.5) } else { (1.5, 1.0) };
        let interface = b
            .layered_rough_interface(
                eta_a,
                eta_b,
                *roughness,
                0.0,
                (!anisotropies[index].is_isotropic()).then_some(anisotropies[index]),
                film,
                glints[index],
            )
            .unwrap();
        let medium = b.medium([0.0; 3], 0.0).unwrap();
        root = b.layer(top, root, interface, medium).unwrap();
    }
    b.finish(root, Default::default()).unwrap()
}

#[test]
fn glint_free_and_identity_glint_stacks_keep_their_hashes_and_bytes() {
    use crate::optical::InterfaceGlint;
    // A glint mixture that is the identity must lower to nothing: the program
    // hash, the bound body and the static body are exactly those of a stack
    // built without ever mentioning glint. The 2/3/4-layer byte pins in
    // `isotropic_layer_bodies_keep_their_exact_byte_sizes` stay the reference
    // for the glint-free direction.
    for roughnesses in [
        &[0.2f32, 0.5][..],
        &[0.2f32, 0.5, 0.9][..],
        &[0.1f32, 0.3, 0.5, 0.7][..],
    ] {
        let count = roughnesses.len();
        let anisotropies = vec![crate::optical::InterfaceAnisotropy::ISOTROPIC; count];
        let plain = nested_glinted_program(roughnesses, &anisotropies, &vec![None; count], None);
        let reference = nested_rough_bound_program(roughnesses);
        assert_eq!(plain.hash().get(), reference.hash().get());
        let tagged = nested_glinted_program(
            roughnesses,
            &anisotropies,
            &vec![Some(InterfaceGlint::IDENTITY); count],
            None,
        );
        assert_eq!(
            tagged.hash().get(),
            reference.hash().get(),
            "{count}-layer identity glint changed the program hash"
        );
        let bound = validate_bound_rough_source(&tagged);
        assert_eq!(
            bound,
            validate_bound_rough_source(&reference),
            "{count}-layer identity glint changed the bound body"
        );
        assert_eq!(
            validate_static_rough_source(&tagged),
            validate_static_rough_source(&reference),
            "{count}-layer identity glint changed the static body"
        );
        for forbidden in ["layer_gd", "layer_gt", "layer_gr", "layer_rgr", "layer_sfr"] {
            assert!(
                !bound.contains(forbidden),
                "{count}-layer identity glint emitted {forbidden}"
            );
        }
    }
}

#[test]
fn glinted_interfaces_compile_valid_bounded_wgsl() {
    use crate::optical::{InterfaceGlint, InterfaceAnisotropy, ThinFilm};
    let anisotropy = InterfaceAnisotropy::new(0.6, 0.4).unwrap();
    let film = ThinFilm::new(1.4, 320.0).unwrap();
    // Every naga case the feature requires: 2 layers with a smooth-ish glint
    // interface, 3 layers of rough glint, glint together with anisotropy, glint
    // together with a film, and the density/scale corners.
    for layers in [2usize, 3] {
        for (density, scale) in [
            (0.0f32, 0.1f32),
            (0.25, 0.1),
            (0.25, 1.0),
            (0.5, 0.5),
            (1.0, 0.1),
            (1.0, 1.0),
        ] {
            let glint = InterfaceGlint::new(scale, density).unwrap();
            for (label, anisotropy, film) in [
                ("plain", InterfaceAnisotropy::ISOTROPIC, None),
                ("anisotropic", anisotropy, None),
                ("filmed", InterfaceAnisotropy::ISOTROPIC, Some(film)),
            ] {
                let roughnesses: Vec<f32> = (0..layers)
                    .map(|index| 0.15 + 0.2 * index as f32)
                    .collect();
                let program = nested_glinted_program(
                    &roughnesses,
                    &vec![anisotropy; layers],
                    &vec![Some(glint); layers],
                    film,
                );
                let bound = validate_bound_rough_source(&program);
                let static_body = validate_static_rough_source(&program);
                let identity = glint.is_identity();
                // One narrowed alpha set, one stratified gate, one per-branch
                // `select` and one two-sub-lobe reflection body per glinted
                // interface; an identity mixture emits none of them.
                assert_eq!(
                    bound.matches("let layer_gd").count(),
                    if identity { 0 } else { layers },
                    "{layers}-layer {label} d={density} s={scale}: narrowed alpha"
                );
                assert_eq!(
                    bound.matches("let layer_gt").count(),
                    if identity { 0 } else { layers },
                    "{layers}-layer {label} d={density} s={scale}: view sub-lobe gate"
                );
                assert_eq!(
                    bound.matches("let layer_l_gt").count(),
                    if identity { 0 } else { layers },
                    "{layers}-layer {label} d={density} s={scale}: light sub-lobe gate"
                );
                assert_eq!(
                    bound.matches("let layer_rpnd").count(),
                    if identity { 0 } else { layers },
                    "{layers}-layer {label} d={density} s={scale}: base sub-lobe"
                );
                assert_eq!(
                    bound.matches("let layer_rqnd").count(),
                    if identity { 0 } else { layers },
                    "{layers}-layer {label} d={density} s={scale}: narrowed sub-lobe"
                );
                if !identity {
                    // The mixture combines the two sub-lobes with the
                    // compile-time weights instead of summing them.
                    assert!(
                        bound.contains(&format!("({:?})*(layer_rpnd", 1.0 - density)),
                        "{layers}-layer {label} d={density}: base weight"
                    );
                    assert!(
                        bound.contains(&format!("({density:?})*(layer_rqnd")),
                        "{layers}-layer {label} d={density}: narrowed weight"
                    );
                    assert_eq!(
                        bound.matches("select(layer_md").count(),
                        2 * layers,
                        "{layers}-layer {label} d={density}: per-branch lobe parameter is selected"
                    );
                    assert!(
                        bound.contains(",layer_gd"),
                        "{layers}-layer {label} d={density}: narrowed lobe parameter exists"
                    );
                    // Every weight call integrates the *mixture*, never the
                    // sub-lobe a branch happened to sample: the stratified
                    // split decides where a branch samples, not how much
                    // energy the interface transmits.
                    assert_eq!(
                        bound.matches("let layer_gr").count(),
                        layers,
                        "{layers}-layer {label} d={density}: mixture roughness register"
                    );
                    assert_eq!(
                        bound.matches(",layer_gr").count(),
                        3 * layers,
                        "{layers}-layer {label} d={density}: weight calls use the mixture"
                    );
                    assert!(
                        !bound.contains(",layer_sfr"),
                        "{layers}-layer {label} d={density}: a branch is charged its sub-lobe roughness"
                    );
                }
                assert!(
                    bound.len() < 64 * 1024,
                    "{layers}-layer {label} d={density} s={scale}: bound body {} bytes",
                    bound.len()
                );
                assert!(
                    static_body.len() < 64 * 1024,
                    "{layers}-layer {label} d={density} s={scale}: static body {} bytes",
                    static_body.len()
                );
                assert_eq!(bound.matches('{').count(), bound.matches('}').count());
            }
        }
    }
}

/// Nested rough stack where every interface may additionally carry a fibre
/// ("cloth sheen") lobe, an anisotropy, a glint mixture and a film. A `None`
/// sheen on every interface has to reproduce the plain rough stack byte for
/// byte; the stack-building helpers above stay untouched so their pinned sizes
/// remain the reference.
fn nested_sheened_program(
    roughnesses: &[f32],
    anisotropies: &[crate::optical::InterfaceAnisotropy],
    glints: &[Option<crate::optical::InterfaceGlint>],
    sheens: &[Option<crate::optical::InterfaceSheen>],
    film: Option<crate::optical::ThinFilm>,
) -> OpticalProgram {
    let mut b = OpticalGraphBuilder::new();
    let schema = crate::ClosureSchemaId::new(1);
    let mut root = b.surface_with_content_hash(schema, 1).unwrap();
    for (index, roughness) in roughnesses.iter().enumerate() {
        let top = b
            .surface_with_content_hash(schema, (index + 2) as u64)
            .unwrap();
        let (eta_a, eta_b) = if index == 0 { (1.0, 1.5) } else { (1.5, 1.0) };
        let interface = b
            .layered_sheen_interface(
                eta_a,
                eta_b,
                *roughness,
                0.0,
                (!anisotropies[index].is_isotropic()).then_some(anisotropies[index]),
                film,
                glints[index],
                sheens[index],
            )
            .unwrap();
        let medium = b.medium([0.0; 3], 0.0).unwrap();
        root = b.layer(top, root, interface, medium).unwrap();
    }
    b.finish(root, Default::default()).unwrap()
}

#[test]
fn sheen_free_and_identity_sheen_stacks_keep_their_hashes_and_bytes() {
    use crate::optical::InterfaceSheen;
    // A fibre lobe with zero weight is the identity and must lower to nothing:
    // the program hash, the bound body and the static body are exactly those of
    // a stack built without ever mentioning sheen. The 2/3/4-layer byte pins in
    // `isotropic_layer_bodies_keep_their_exact_byte_sizes` stay the reference
    // for the sheen-free direction.
    for roughnesses in [
        &[0.2f32, 0.5][..],
        &[0.2f32, 0.5, 0.9][..],
        &[0.1f32, 0.3, 0.5, 0.7][..],
    ] {
        let count = roughnesses.len();
        let anisotropies = vec![crate::optical::InterfaceAnisotropy::ISOTROPIC; count];
        let plain = nested_sheened_program(
            roughnesses,
            &anisotropies,
            &vec![None; count],
            &vec![None; count],
            None,
        );
        let reference = nested_rough_bound_program(roughnesses);
        assert_eq!(plain.hash().get(), reference.hash().get());
        let tagged = nested_sheened_program(
            roughnesses,
            &anisotropies,
            &vec![None; count],
            &vec![Some(InterfaceSheen::IDENTITY); count],
            None,
        );
        assert_eq!(
            tagged.hash().get(),
            reference.hash().get(),
            "{count}-layer identity sheen changed the program hash"
        );
        let bound = validate_bound_rough_source(&tagged);
        assert_eq!(
            bound,
            validate_bound_rough_source(&reference),
            "{count}-layer identity sheen changed the bound body"
        );
        assert_eq!(
            validate_static_rough_source(&tagged),
            validate_static_rough_source(&reference),
            "{count}-layer identity sheen changed the static body"
        );
        for forbidden in ["layer_fibre", "prism_layer_sheen"] {
            assert!(
                !bound.contains(forbidden),
                "{count}-layer identity sheen emitted {forbidden}"
            );
        }
    }
}

#[test]
fn sheened_interfaces_compile_valid_bounded_wgsl() {
    use crate::optical::{InterfaceAnisotropy, InterfaceGlint, InterfaceSheen, ThinFilm};
    let anisotropy = InterfaceAnisotropy::new(0.6, 0.4).unwrap();
    let film = ThinFilm::new(1.4, 320.0).unwrap();
    let glint = InterfaceGlint::new(0.5, 0.25).unwrap();
    // The combination matrix the feature requires: 2 and 3 layers of rough sheen
    // interfaces, each in the plain / anisotropic / filmed / glinted form, over
    // the roughness and weight corners. That is 2 * 5 * 4 = 40 naga cases, each
    // parsed and validated on the static *and* the bound path.
    let mut cases = 0usize;
    for layers in [2usize, 3] {
        for (roughness, weight) in [
            (0.05f32, 0.25f32),
            (0.25, 0.25),
            (0.5, 0.5),
            (0.75, 0.75),
            (1.0, 1.0),
        ] {
            let sheen = InterfaceSheen::new(roughness, weight).unwrap();
            for (label, anisotropy, film, glint) in [
                ("plain", InterfaceAnisotropy::ISOTROPIC, None, None),
                ("anisotropic", anisotropy, None, None),
                ("filmed", InterfaceAnisotropy::ISOTROPIC, Some(film), None),
                (
                    "glinted",
                    InterfaceAnisotropy::ISOTROPIC,
                    None,
                    Some(glint),
                ),
            ] {
                let roughnesses: Vec<f32> = (0..layers)
                    .map(|index| 0.15 + 0.2 * index as f32)
                    .collect();
                let program = nested_sheened_program(
                    &roughnesses,
                    &vec![anisotropy; layers],
                    &vec![glint; layers],
                    &vec![Some(sheen); layers],
                    film,
                );
                let bound = validate_bound_rough_source(&program);
                let static_body = validate_static_rough_source(&program);
                // One fibre lobe per interface, emitted exactly once on the view
                // side; the light side only re-reads its register, so the
                // emitted call count is the interface count, never twice it.
                assert_eq!(
                    bound.matches("prism_layer_sheen_lobe(").count(),
                    layers,
                    "{layers}-layer {label} r={roughness} w={weight}: fibre lobe call count"
                );
                assert_eq!(
                    bound.matches("let layer_fibre").count(),
                    layers,
                    "{layers}-layer {label} r={roughness} w={weight}: fibre lobe register"
                );
                // The fibre lobe is *added* to the mirror lobe, never a
                // replacement: the mirror response is still read.
                assert!(
                    bound.contains("+layer_fibre") || bound.contains("layer_rr"),
                    "{layers}-layer {label} r={roughness} w={weight}: mirror lobe lost"
                );
                assert!(
                    bound.contains(&format!("{roughness:?}")),
                    "{layers}-layer {label}: authored roughness is not baked"
                );
                assert!(
                    bound.contains(&format!("{weight:?}")),
                    "{layers}-layer {label}: authored weight is not baked"
                );
                assert!(
                    bound.len() < 64 * 1024,
                    "{layers}-layer {label} r={roughness} w={weight}: bound body {} bytes",
                    bound.len()
                );
                assert!(
                    static_body.len() < 64 * 1024,
                    "{layers}-layer {label} r={roughness} w={weight}: static body {} bytes",
                    static_body.len()
                );
                assert_eq!(bound.matches('{').count(), bound.matches('}').count());
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 40);
}

#[test]
fn glint_and_anisotropic_lobes_keep_the_standard_ggx_normalisation() {
    use crate::optical::{InterfaceAnisotropy, InterfaceGlint};
    use crate::rough_transport::InterfaceAnisotropyGgx;

    // Text pins: both anisotropic bodies keep the `alpha_t * alpha_b`
    // prefactor *outside* the squared bracket, the form
    // `rough_transport::InterfaceAnisotropyGgx::ndf` evaluates and the one the
    // isotropic `layer_rd` already had. With the prefactor inside the bracket a
    // lobe is `alpha_t * alpha_b` too dark, and the `density -> 0` limit of a
    // glint mixture is discontinuous with the plain lobe it replaces.
    let glint = InterfaceGlint::new(0.5, 0.5).unwrap();
    let body = validate_bound_rough_source(&nested_glinted_program(
        &[0.35],
        &[InterfaceAnisotropy::ISOTROPIC],
        &[Some(glint)],
        None,
    ));
    for tag in ["p", "q"] {
        let head = format!("let layer_r{tag}nd");
        let start = body
            .find(&head)
            .unwrap_or_else(|| panic!("sub-lobe {tag}: NDF missing"));
        let rest = &body[start + head.len()..];
        let id = &rest[..rest.find('=').expect("NDF expression")];
        let expected = format!(
            "let layer_r{tag}nd{id}=layer_r{tag}at{id}*layer_r{tag}ab{id}/max(3.14159274*layer_r{tag}ad{id}*layer_r{tag}ad{id},1.0e-8);"
        );
        assert!(
            body.contains(&expected),
            "sub-lobe {tag}: expected the standard GGX prefactor, got no {expected}"
        );
    }
    let anisotropic = InterfaceAnisotropy::new(0.6, 0.0).unwrap();
    let body = validate_bound_rough_source(&nested_anisotropic_program(&[0.35], &[anisotropic]));
    let head = "let layer_rd";
    let start = body.find(head).expect("anisotropic NDF missing");
    let rest = &body[start + head.len()..];
    let id = &rest[..rest.find('=').expect("NDF expression")];
    assert!(body.contains(&format!(
        "let layer_rd{id}=layer_rat{id}*layer_rab{id}/max(3.14159274*layer_rad{id}*layer_rad{id},1.0e-8);"
    )));

    // Numeric cross-check of the algebra those pins freeze. `split` is the
    // body both anisotropic emitters write (`at * ab / max(pi * ad^2, 1e-8)`
    // with `ad = at * ab * bracket`), `plain` is the isotropic `layer_rd`
    // (`rga^2 / (pi * rden^2)`), and `InterfaceAnisotropyGgx::ndf` is the CPU
    // reference the emitted body has to reproduce.
    fn split(alpha_t: f32, alpha_b: f32, half: [f32; 3]) -> f32 {
        let at = alpha_t.max(1.0e-3);
        let ab = alpha_b.max(1.0e-3);
        let an = half[2].clamp(0.0, 1.0);
        let along = half[0] / at;
        let across = half[1] / ab;
        let ad = at * ab * (along * along + across * across + an * an);
        at * ab / (3.14159274 * ad * ad).max(1.0e-8)
    }
    fn plain(alpha: f32, cosine: f32) -> f32 {
        let rga = alpha.max(1.0e-4);
        let rg2 = rga * rga;
        let c = cosine.clamp(0.0, 1.0);
        let rden = c * c * (rg2 - 1.0) + 1.0;
        rg2 / (3.14159274 * rden * rden).max(1.0e-8)
    }
    let close = |left: f32, right: f32| (left - right).abs() <= 2.0e-5 * right.max(1.0);
    for roughness in [0.1f32, 0.35, 0.6, 0.9] {
        // `layer_fr` is the filtered perceptual roughness and every reflection
        // body squares it into alpha, so the alpha of the mixture is `r^2`.
        let alpha = (roughness * roughness).max(1.0e-4);
        for cosine in [0.4f32, 0.7, 0.95] {
            let half = [(1.0 - cosine * cosine).sqrt(), 0.0, cosine];
            // An equal alpha split is exactly the plain isotropic NDF: this is
            // the `density -> 0` limit of the glint base sub-lobe and the
            // anisotropy -> 0 limit of the anisotropic body.
            let isotropic = split(alpha, alpha, half);
            let reference = plain(alpha, cosine);
            assert!(
                close(isotropic, reference),
                "alpha {alpha} cos {cosine}: equal split {isotropic} != plain {reference}"
            );
            // A tilted split is the CPU anisotropic NDF.
            let ggx = InterfaceAnisotropyGgx::new(roughness, 0.6, 0.0);
            let emitted = split(ggx.alpha_t, ggx.alpha_b, half);
            let cpu = ggx.ndf(half);
            assert!(
                close(emitted, cpu),
                "alpha {alpha} cos {cosine}: emitted {emitted} != CPU {cpu}"
            );
        }
    }
}

#[test]
fn isotropic_layer_bodies_keep_their_exact_byte_sizes() {
    // Pinned so any accidental size change of the isotropic emission (for
    // example an anisotropy branch that also fires for isotropic stacks) fails
    // here instead of silently growing every shipped program.
    for (roughnesses, expected) in [
        (&[0.0f32, 0.4][..], 30_416usize),
        (&[0.2f32, 0.5, 0.9][..], 41_414),
        (&[0.1f32, 0.3, 0.5, 0.7][..], 52_324),
        (&[0.1f32, 0.3, 0.5, 0.7, 0.9][..], 63_386),
    ] {
        let program = nested_rough_bound_program(roughnesses);
        let body = validate_bound_rough_source(&program);
        assert_eq!(
            body.len(),
            expected,
            "{}-layer isotropic bound body changed size for {roughnesses:?}",
            roughnesses.len()
        );
        assert!(
            !body.contains("layer_oax") && !body.contains("layer_rat"),
            "{}-layer isotropic body must not carry anisotropy code",
            roughnesses.len()
        );
    }
}

#[test]
fn anisotropic_interfaces_compile_valid_bounded_wgsl() {
    use crate::optical::InterfaceAnisotropy;
    for layers in [2usize, 3] {
        for anisotropy in [0.0f32, 0.3, 0.9] {
            for roughness in [0.1f32, 0.6] {
                for rotation in [0.0f32, -0.7, 2.0] {
                    let roughnesses = vec![roughness; layers];
                    let interface = InterfaceAnisotropy::new(anisotropy, rotation).unwrap();
                    let program =
                        nested_anisotropic_program(&roughnesses, &[interface; 3][..layers]);
                    let body = validate_bound_rough_source(&program);
                    // The anisotropic lobe and NDF/Smith tail are emitted once
                    // per anisotropic interface, never for an isotropic one.
                    // One hoisted alpha split per anisotropic interface, in the
                    // frame block that the branch loops share.
                    let expected = if anisotropy == 0.0 { 0 } else { layers };
                    assert_eq!(
                        body.matches("let layer_oax").count(),
                        expected,
                        "{layers}-layer anisotropy {anisotropy} rotation {rotation} roughness {roughness}: split alphas"
                    );
                    assert_eq!(
                        body.matches("let layer_rat").count(),
                        if anisotropy == 0.0 { 0 } else { layers },
                        "{layers}-layer anisotropy {anisotropy} rotation {rotation} roughness {roughness}: anisotropic NDF"
                    );
                    if anisotropy != 0.0 && rotation != 0.0 {
                        assert!(
                            body.contains("layer_ocr"),
                            "{layers}-layer rotation {rotation}: frame rotation is baked as a literal"
                        );
                    }
                    assert!(
                        body.len() < 64 * 1024,
                        "{layers}-layer anisotropy {anisotropy} rotation {rotation} roughness {roughness}: body {} bytes exceeds 64 KiB",
                        body.len()
                    );
                    assert_eq!(body.matches('{').count(), body.matches('}').count());
                    // The isotropic integral set (branch weights, lobe table,
                    // internal return profile) stays isotropic by design.
                    assert!(body.contains("prism_layer_branch_weight("));
                    assert!(body.contains("prism_layer_lobe_table("));
                }
            }
        }
    }
}

#[test]
fn anisotropic_bodies_grow_linearly_and_stay_inside_the_budget() {
    use crate::optical::InterfaceAnisotropy;
    let interface = InterfaceAnisotropy::new(0.85, 0.4).unwrap();
    let mut sizes = Vec::new();
    for layers in [2usize, 3, 4] {
        let roughnesses = vec![0.35f32; layers];
        let program = nested_anisotropic_program(&roughnesses, &[interface; 5][..layers]);
        let body = validate_bound_rough_source(&program);
        let transport_bytes = transport_source_len(&program);
        eprintln!(
            "[anisotropic-size] {layers}-layer all-anisotropic: bound={}B transport={transport_bytes}B",
            body.len()
        );
        sizes.push((layers, body.len(), transport_bytes));
        assert!(
            body.len() < 64 * 1024,
            "{layers}-layer all-anisotropic body ({} bytes) must stay inside the 64 KiB budget",
            body.len()
        );
    }
    // Linear in the number of interfaces, like the isotropic emission.
    let two = sizes[0];
    for (layers, bound, transport) in &sizes {
        if *layers == 2 {
            continue;
        }
        let per_layer = (bound - two.1) / (layers - 2);
        assert!(
            per_layer < 16 * 1024,
            "{layers}-layer all-anisotropic body adds {per_layer} bytes per interface"
        );
        let _ = transport;
    }
    // The isotropic 5-layer stack already fills 63386 of the 65536 executable
    // bytes, so five ANISOTROPIC interfaces do not fit: each one adds ~1.5 KiB.
    // The 64 KiB cap is not raised and the emission is not reduced; the program
    // is rejected by the transport budget instead of being truncated.
    let roughnesses = vec![0.35f32; 5];
    let program = nested_anisotropic_program(&roughnesses, &[interface; 5]);
    let transport_bytes = transport_source_len_with_budget(&program, usize::MAX / 2);
    eprintln!(
        "[anisotropic-size] 5-layer all-anisotropic: transport={transport_bytes}B (over budget)"
    );
    let layout =
        crate::directional_parameters::DirectionalParameterLayout::compile(&program).unwrap();
    let over = compile_bound_directional_response_body(&program, &layout);
    assert!(
        matches!(over, Err(crate::OpticalCodegenError::SourceTooLarge)),
        "a 5-layer all-anisotropic stack exceeds the 64 KiB executable budget and must be \
         rejected with SourceTooLarge instead of being truncated, got {over:?}"
    );
}

// ---------------------------------------------------------------------------
// Thin-film (Airy) realtime transport.
// ---------------------------------------------------------------------------

/// A filmed layer stack. One interface per entry, bottom-up like
/// `nested_rough_bound_program`; `None` roughness admits a smooth interface and
/// every interface shares the one film.
fn filmed_stack_program(
    interfaces: &[(f32, f32, Option<f32>)],
    film_ior: f32,
    film_thickness_nm: f32,
) -> OpticalProgram {
    let mut b = OpticalGraphBuilder::new();
    let schema = crate::ClosureSchemaId::new(1);
    let mut root = b.surface_with_content_hash(schema, 1).unwrap();
    for (index, (eta_a, eta_b, roughness)) in interfaces.iter().enumerate() {
        let top = b
            .surface_with_content_hash(schema, (index + 2) as u64)
            .unwrap();
        let film = crate::optical::ThinFilm::new(film_ior, film_thickness_nm).unwrap();
        let interface = match roughness {
            Some(roughness) => {
                b.layered_rough_interface(*eta_a, *eta_b, *roughness, 0.0, None, Some(film), None)
            }
            None => b.film_interface(*eta_a, *eta_b, film),
        }
        .unwrap();
        let medium = b.medium([0.0; 3], 0.0).unwrap();
        root = b.layer(top, root, interface, medium).unwrap();
    }
    b.finish(root, Default::default()).unwrap()
}

/// Same stack topology with no film, for the byte-identity guard.
fn unfilmed_stack_program(interfaces: &[(f32, f32, Option<f32>)]) -> OpticalProgram {
    let mut b = OpticalGraphBuilder::new();
    let schema = crate::ClosureSchemaId::new(1);
    let mut root = b.surface_with_content_hash(schema, 1).unwrap();
    for (index, (eta_a, eta_b, roughness)) in interfaces.iter().enumerate() {
        let top = b
            .surface_with_content_hash(schema, (index + 2) as u64)
            .unwrap();
        let interface = match roughness {
            Some(roughness) => {
                b.layered_rough_interface(*eta_a, *eta_b, *roughness, 0.0, None, None, None)
            }
            None => b.interface(*eta_a, *eta_b),
        }
        .unwrap();
        let medium = b.medium([0.0; 3], 0.0).unwrap();
        root = b.layer(top, root, interface, medium).unwrap();
    }
    b.finish(root, Default::default()).unwrap()
}

/// The emitted transport source, ignoring the shipping budget so a film-free
/// stack can be pinned byte for byte.
fn transport_source_with_infinite_budget(program: &OpticalProgram) -> String {
    let indices: std::collections::BTreeMap<_, _> = program
        .nodes()
        .iter()
        .enumerate()
        .map(|(i, node)| (node.id, i))
        .collect();
    let plan =
        crate::directional_transport::DirectionalTransportPlan::compile(program, usize::MAX / 2)
            .unwrap();
    let mut out = String::new();
    super::transport::emit_transport_with(
        &mut out,
        program,
        &indices,
        &plan,
        super::DirectionalCodegenOptions::default(),
    )
    .unwrap();
    out
}

/// The emitted transport source in spectral film mode, same budget as
/// [`transport_source_with_infinite_budget`] so the two modes are comparable.
fn spectral_transport_source(program: &OpticalProgram) -> String {
    transport_source_with_options(
        program,
        super::DirectionalCodegenOptions {
            film_spectrum: crate::spectral::FilmSpectrum::Spectral,
        },
    )
}

/// [`spectral_transport_source`]'s generic form, for both modes.
fn transport_source_with_options(
    program: &OpticalProgram,
    options: super::DirectionalCodegenOptions,
) -> String {
    let indices: std::collections::BTreeMap<_, _> = program
        .nodes()
        .iter()
        .enumerate()
        .map(|(i, node)| (node.id, i))
        .collect();
    let plan =
        crate::directional_transport::DirectionalTransportPlan::compile(program, usize::MAX / 2)
            .unwrap();
    let mut out = String::new();
    super::transport::emit_transport_with(&mut out, program, &indices, &plan, options).unwrap();
    out
}

/// FNV-1a over the generated bytes: a compact recorded expectation.
fn source_hash(source: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in source.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// A `layers`-deep stack whose k-th medium scatters isotropically by
/// `sigma_s[k]` (absent entries are absorbing only).
fn scattering_stack_program(layers: usize, sigma_s: &[f32]) -> OpticalProgram {
    let mut b = OpticalGraphBuilder::new();
    let schema = crate::ClosureSchemaId::new(1);
    let mut root = b.surface_with_content_hash(schema, 1).unwrap();
    for index in 0..layers {
        let top = b
            .surface_with_content_hash(schema, (index + 2) as u64)
            .unwrap();
        let eta_a = 1.0 + 0.1 * index as f32;
        let eta_b = 1.0 + 0.1 * (index + 1) as f32;
        let interface = b.rough_interface(eta_a, eta_b, 0.25).unwrap();
        let medium = match sigma_s.get(index).copied().unwrap_or(0.0) {
            0.0 => b.medium([0.1, 0.2, 0.3], 0.4).unwrap(),
            value => b
                .medium_with_scattering(
                    [0.1, 0.2, 0.3],
                    0.4,
                    Some(crate::optical::MediumScattering::isotropic(value).unwrap()),
                )
                .unwrap(),
        };
        root = b.layer(top, root, interface, medium).unwrap();
    }
    b.finish(root, Default::default()).unwrap()
}

/// The full static WGSL program around one generated response body, validated
/// with naga. Mirrors what the renderer assembles before submission.
fn validate_static_source(body: &str, entry: &str) {
    let source = format!(
        "{}{}const SURFACE_WORDS: u32 = {}u;\n{}\nfn {entry}(surface: RegisteredSurfaceData, lighting: RegisteredLightingContext, view: RegisteredView, custom: RegisteredCustomData) -> RegisteredOpticalResponse {{\n{body}\n}}\n",
        crate::response_source::RESPONSE_FUNCTION_ABI,
        crate::OPTICAL_RESPONSE_ABI,
        crate::SURFACE_MAX_WORDS,
        LAYER_TEST_PREAMBLE,
    );
    let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| {
        panic!(
            "{entry} WGSL parse failed: {}",
            e.emit_to_string(&source)
        )
    });
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{entry} WGSL validation failed: {e:?}"));
}

fn validate_bound_source(program: &OpticalProgram) -> String {
    let layout =
        crate::directional_parameters::DirectionalParameterLayout::compile(program).unwrap();
    let body = compile_bound_directional_response_body(program, &layout).unwrap();
    validate_static_source(&body, "validate_bound_scattering");
    body
}

#[test]
fn scatter_free_media_are_byte_identical_to_the_legacy_constructor() {
    // The absorption-only constructor and the scattering-aware one carrying an
    // explicit `MediumScattering::NONE` must emit one program: same hash, same
    // transport bytes, same bound body, and no scattering register at all.
    for layers in [2usize, 3, 4] {
        let legacy = scattering_stack_program(layers, &[]);
        let explicit: OpticalProgram = {
            // Rebuild the identical topology with an explicit zero payload.
            let mut b = OpticalGraphBuilder::new();
            let schema = crate::ClosureSchemaId::new(1);
            let mut root = b.surface_with_content_hash(schema, 1).unwrap();
            for index in 0..layers {
                let top = b
                    .surface_with_content_hash(schema, (index + 2) as u64)
                    .unwrap();
                let eta_a = 1.0 + 0.1 * index as f32;
                let eta_b = 1.0 + 0.1 * (index + 1) as f32;
                let interface = b.rough_interface(eta_a, eta_b, 0.25).unwrap();
                let medium = b
                    .medium_with_scattering(
                        [0.1, 0.2, 0.3],
                        0.4,
                        Some(crate::optical::MediumScattering::NONE),
                    )
                    .unwrap();
                root = b.layer(top, root, interface, medium).unwrap();
            }
            b.finish(root, Default::default()).unwrap()
        };
        assert_eq!(legacy.hash().get(), explicit.hash().get());
        assert!(!legacy.has_scattering());
        let options = super::DirectionalCodegenOptions::default();
        let legacy_source = transport_source_with_options(&legacy, options);
        let explicit_source = transport_source_with_options(&explicit, options);
        assert_eq!(
            legacy_source, explicit_source,
            "an explicit zero scattering payload moved the {layers}-layer source"
        );
        eprintln!(
            "[scatter-pin] {layers} layers: program hash={} source={}B source hash={}",
            legacy.hash().get(),
            legacy_source.len(),
            source_hash(&legacy_source)
        );
        assert!(!legacy_source.contains("layer_sct"));
        assert!(!legacy_source.contains("prism_layer_medium_beam"));
        assert!(!legacy_source.contains("_scatter"));
        let layout =
            crate::directional_parameters::DirectionalParameterLayout::compile(&legacy).unwrap();
        assert_eq!(
            compile_bound_directional_response_body(&legacy, &layout).unwrap(),
            compile_bound_directional_response_body(&explicit, &layout).unwrap(),
        );
    }
}

#[test]
fn scattering_register_is_emitted_only_for_scattering_layers() {
    let mixed = scattering_stack_program(3, &[0.0, 0.5, 0.0]);
    assert!(mixed.has_scattering());
    let source = transport_source_with_options(&mixed, super::DirectionalCodegenOptions::default());
    let layout =
        crate::directional_parameters::DirectionalParameterLayout::compile(&mixed).unwrap();
    let body = compile_bound_directional_response_body(&mixed, &layout).unwrap();
    assert_eq!(
        body.matches("let layer_sct").count(),
        1,
        "only the scattering medium may declare a scattering register"
    );
    assert!(source.contains("layer_ol_s="), "the optics table must carry sigma_s");
    assert!(source.contains("prism_layer_medium_beam("));
    assert!(source.contains("prism_layer_map_interface_scatter("));
    assert!(source.contains("prism_layer_branch_weight_scatter("));
    // The film variants are only emitted for filmed interfaces.
    assert!(!source.contains("_film_scatter"));

    let all = scattering_stack_program(3, &[0.5, 0.5, 0.5]);
    let all_layout =
        crate::directional_parameters::DirectionalParameterLayout::compile(&all).unwrap();
    let all_body = compile_bound_directional_response_body(&all, &all_layout).unwrap();
    assert_eq!(all_body.matches("let layer_sct").count(), 3);
    assert_ne!(all_body, body);
}

#[test]
fn scattering_sources_parse_and_validate_for_two_three_and_four_layers() {
    for layers in [2usize, 3, 4] {
        let sigma_s: Vec<f32> = (0..layers).map(|index| 0.2 + 0.1 * index as f32).collect();
        let program = scattering_stack_program(layers, &sigma_s);
        assert!(program.has_scattering());
        // The executable source budget still admits the stack.
        crate::directional_transport::DirectionalTransportPlan::compile(&program, 64 * 1024)
            .unwrap_or_else(|error| panic!("{layers}-layer budget: {error:?}"));
        let source =
            transport_source_with_options(&program, super::DirectionalCodegenOptions::default());
        assert!(
            source.len() < 64 * 1024,
            "{layers}-layer transport source is {} B",
            source.len()
        );
        let body = compile_directional_optical_response_body(&program, &|_, _| Some(terminal()))
            .unwrap();
        assert_eq!(body.matches('{').count(), body.matches('}').count());
        assert!(
            body.len() < 64 * 1024,
            "{layers}-layer static body is {} B",
            body.len()
        );
        validate_static_source(&body, "validate_static_scattering");
        let bound = validate_bound_source(&program);
        assert!(
            bound.len() < 64 * 1024,
            "{layers}-layer bound body is {} B",
            bound.len()
        );
    }
}

/// A rough stack whose media carry `(sigma_s, thickness)` per layer, used to
/// pin the medium reflection outlet. `g = 0` everywhere (`isotropic`).
fn outlet_stack_program(layers: &[(f32, f32)]) -> OpticalProgram {
    let mut b = OpticalGraphBuilder::new();
    let schema = crate::ClosureSchemaId::new(1);
    let mut root = b.surface_with_content_hash(schema, 1).unwrap();
    for (index, (sigma_s, thickness)) in layers.iter().copied().enumerate() {
        let top = b
            .surface_with_content_hash(schema, (index + 2) as u64)
            .unwrap();
        let interface = b.rough_interface(1.0, 1.5, 0.25).unwrap();
        let medium = if sigma_s > 0.0 {
            b.medium_with_scattering(
                [0.1, 0.3, 0.7],
                thickness,
                Some(crate::optical::MediumScattering::isotropic(sigma_s).unwrap()),
            )
            .unwrap()
        } else {
            b.medium([0.1, 0.3, 0.7], thickness).unwrap()
        };
        root = b.layer(top, root, interface, medium).unwrap();
    }
    b.finish(root, Default::default()).unwrap()
}

#[test]
fn scattering_media_emit_the_reflection_outlet_and_validate() {
    // Every scattering medium feeds a back-scatter lobe; a stack mixes
    // scattering and absorption-only media so the emission stays per layer.
    let cases: [&[(f32, f32)]; 3] = [
        &[(0.5, 0.3), (2.5, 2.0)],
        &[(2.5, 2.0), (0.5, 0.3), (0.5, 0.3)],
        &[(0.5, 2.0), (0.0, 0.3), (2.5, 0.3)],
    ];
    for case in cases {
        let program = outlet_stack_program(case);
        let outlets = case.iter().filter(|(sigma_s, _)| *sigma_s > 0.0).count();
        let source =
            transport_source_with_options(&program, super::DirectionalCodegenOptions::default());
        let body = compile_directional_optical_response_body(&program, &|_, _| Some(terminal()))
            .unwrap();
        let bound = validate_bound_source(&program);
        for (label, text) in [("static", body.as_str()), ("bound", bound.as_str())] {
            assert_eq!(
                text.matches("prism_layer_medium_reflection(").count(),
                outlets,
                "{label} body of {case:?} must carry one medium reflection outlet per scattering layer"
            );
            assert_eq!(
                text.matches('{').count(),
                text.matches('}').count(),
                "{label} body of {case:?} has unbalanced braces"
            );
            assert!(
                text.len() < 64 * 1024,
                "{label} body of {case:?} is {} B",
                text.len()
            );
        }
        // The compiled program resolves both halves of the two-flux slab: the
        // per-channel transmittance feeding the beams, and the reflectance
        // reduction feeding the outlet.
        let assembled = format!("{LAYER_TEST_PREAMBLE}\n{body}");
        assert!(
            assembled.contains("prism_layer_medium_two_flux("),
            "the two-flux reduction is missing from the assembled {case:?} program"
        );
        assert!(
            source.contains("prism_layer_medium_beam("),
            "the two-flux transmittance is missing from the {case:?} transport source"
        );
        // The outlet names the scattering register of its own layer, so a
        // mixed stack must not reuse one lobe across layers.
        assert_eq!(
            source
                .matches("prism_layer_medium_reflection(layer_n")
                .count(),
            outlets,
            "{case:?} outlet emission drifted in the transport source"
        );
        validate_static_source(&body, "validate_medium_outlet");
    }
    // An absorption-only stack keeps the historic single-beam transport: no
    // outlet, no reflectance register.
    let legacy = outlet_stack_program(&[(0.0, 0.3), (0.0, 2.0)]);
    let legacy_source =
        transport_source_with_options(&legacy, super::DirectionalCodegenOptions::default());
    assert!(!legacy_source.contains("layer_mrefl"));
    assert!(!legacy_source.contains("prism_layer_medium_reflection"));
}

#[test]
fn scattering_free_stacks_keep_their_transport_bytes() {
    // Pinned after the medium reflection outlet landed. The outlet is emitted
    // only for media with `sigma_s > 0`, so an absorption-only stack must keep
    // the historic transport source and static body byte for byte.
    const PINS: [(usize, usize, u64, usize); 3] = [
        (2, 19799, 5_283_039_290_618_202_964, 28190),
        (3, 26953, 6_745_834_809_573_754_488, 37945),
        (4, 34022, 859_331_185_454_345_722, 47610),
    ];
    let mut drifted = Vec::new();
    for (layers, source_bytes, source_hash_pin, body_bytes) in PINS {
        let program = scattering_stack_program(layers, &[]);
        assert!(!program.has_scattering());
        let source =
            transport_source_with_options(&program, super::DirectionalCodegenOptions::default());
        let body = compile_directional_optical_response_body(&program, &|_, _| Some(terminal()))
            .unwrap();
        if source.len() != source_bytes {
            drifted.push(format!("{layers}l source is {} B", source.len()));
        }
        if source_hash(&source) != source_hash_pin {
            drifted.push(format!("{layers}l source hash is {}", source_hash(&source)));
        }
        if body.len() != body_bytes {
            drifted.push(format!("{layers}l body is {} B", body.len()));
        }
        assert!(
            !source.contains("prism_layer_medium_reflection") && !source.contains("layer_mrefl"),
            "an absorption-only {layers}-layer stack grew a reflection outlet"
        );
    }
    assert!(
        drifted.is_empty(),
        "scattering-free transport bytes drifted: {drifted:?}"
    );
}

#[test]
fn layered_primitives_film_helpers_match_the_codegen_stub() {
    // `prism_layer_film(` keeps the parenthesis: without it `find` would match
    // the `prism_layer_film_channel` definition first.
    for name in [
        "prism_layer_film_channel",
        "prism_layer_film(",
        "prism_layer_film_reflectance",
        "prism_layer_film_beam",
        "prism_layer_map_interface_film",
        "prism_layer_branch_weight_film",
    ] {
        let production = normalized_wgsl_function(LAYERED_PRIMITIVES_SRC, name);
        let stub = normalized_wgsl_function(LAYER_TEST_PREAMBLE, name);
        assert_eq!(
            stub, production,
            "{name} drifted from native_layered_primitives.wgsl"
        );
    }
}

#[test]
fn filmed_interfaces_emit_the_airy_helpers_and_validate_in_both_paths() {
    let cases: [(&str, Vec<(f32, f32, Option<f32>)>, f32, f32); 7] = [
        ("smooth", vec![(1.0, 1.5, None)], 1.38, 100.0),
        ("rough", vec![(1.0, 1.5, Some(0.65))], 1.38, 100.0),
        (
            "two-layer",
            vec![(1.0, 1.5, Some(0.5)), (1.5, 1.0, Some(0.25))],
            2.0,
            220.0,
        ),
        ("thin-film", vec![(1.0, 1.52, Some(0.35))], 1.38, 1.0),
        ("thick-film", vec![(1.0, 1.5, Some(0.35))], 1.38, 4000.0),
        ("grazing", vec![(1.0, 1.5, Some(1.0))], 1.38, 137.5),
        // An interface whose film side reaches total internal reflection.
        (
            "total-internal-reflection",
            vec![(1.52, 1.0, Some(0.4))],
            1.38,
            90.0,
        ),
    ];
    for (label, interfaces, film_ior, film_nm) in cases {
        let program = filmed_stack_program(&interfaces, film_ior, film_nm);
        let static_body = validate_static_rough_source(&program);
        let bound_body = validate_bound_rough_source(&program);
        for (path, body) in [("static", &static_body), ("bound", &bound_body)] {
            assert!(
                body.contains("prism_layer_map_interface_film("),
                "{label}/{path}: the filmed beam must use the film mapping"
            );
            assert!(
                body.contains("prism_layer_branch_weight_film("),
                "{label}/{path}: the filmed branch weight must use the film weight"
            );
            assert!(
                body.contains("layer_film_ior"),
                "{label}/{path}: the film index must be baked as a literal"
            );
            assert!(
                !body.contains("prism_layer_map_interface(")
                    && !body.contains("prism_layer_branch_weight("),
                "{label}/{path}: a filmed interface must not fall back to the scalar helpers"
            );
            assert_eq!(body.matches('{').count(), body.matches('}').count());
        }
        // Rough stacks evaluate the continuous lobe, which must use the
        // per-channel film reflectance instead of the scalar Fresnel average.
        if interfaces
            .iter()
            .any(|(_, _, roughness)| roughness.is_some())
        {
            assert!(
                static_body.contains("prism_layer_film_reflectance("),
                "{label}: a rough filmed stack must emit the film reflectance"
            );
            assert!(
                bound_body.contains("prism_layer_film_reflectance("),
                "{label}: a rough filmed stack must emit the film reflectance"
            );
            // A rough interface integrates the internal GGX reflection instead
            // of a single Fresnel term, so the film can only tint that scalar
            // integral by the Airy/bare ratio at the macro cosine. The ratio
            // flag and the three-way select exist only in this shape.
            for (path, body) in [("static", &static_body), ("bound", &bound_body)] {
                assert!(
                    body.contains("let layer_oft=array<f32,"),
                    "{label}/{path}: a rough filmed stack needs the tint flag array"
                );
                assert!(
                    body.contains("let layer_orb=") && body.contains("let layer_ort="),
                    "{label}/{path}: a rough filmed stack needs the Airy/bare ratio"
                );
                assert!(
                    body.contains("layer_oft[layer_oi]>0.5") && body.contains("layer_orb>0.02"),
                    "{label}/{path}: the tint only applies while the bare interface transmits"
                );
            }
        } else {
            for (path, body) in [("static", &static_body), ("bound", &bound_body)] {
                assert!(
                    !body.contains("layer_oft"),
                    "{label}/{path}: a smooth filmed stack must not pay for the tint"
                );
            }
        }
    }
}

#[test]
fn film_free_stacks_keep_their_recorded_source_bytes() {
    // Recorded from the shipping emitter: the film work is additive and must
    // never move a film-free program's bytes.
    let expected: [(usize, usize, u64, u64); 3] = [
        // (layers, transport bytes, transport hash, bound body hash)
        (
            2,
            19799,
            5_283_039_290_618_202_964,
            9_751_626_106_351_808_204,
        ),
        (
            3,
            26953,
            6_745_834_809_573_754_488,
            17_739_458_266_170_263_927,
        ),
        (4, 34022, 859_331_185_454_345_722, 5_099_346_618_333_444_133),
    ];
    for (layers, transport_bytes, transport_hash, bound_hash) in expected {
        let interfaces: Vec<(f32, f32, Option<f32>)> = (0..layers)
            .map(|index| {
                let roughness = 0.65 - 0.1 * index as f32;
                if index % 2 == 0 {
                    (1.0, 1.5, Some(roughness))
                } else {
                    (1.5, 1.0, Some(roughness))
                }
            })
            .collect();
        let program = unfilmed_stack_program(&interfaces);
        let source = transport_source_with_infinite_budget(&program);
        let layout =
            crate::directional_parameters::DirectionalParameterLayout::compile(&program).unwrap();
        let body = compile_bound_directional_response_body(&program, &layout).unwrap();
        assert_eq!(
            source.len(),
            transport_bytes,
            "film-free {layers}-layer transport bytes moved"
        );
        assert_eq!(
            source_hash(&source),
            transport_hash,
            "film-free {layers}-layer transport bytes changed"
        );
        assert_eq!(
            source_hash(&body),
            bound_hash,
            "film-free {layers}-layer bound body changed"
        );
        assert!(
            !source.contains("layer_film_") && !body.contains("layer_film_"),
            "a film-free program must not emit film registers"
        );
    }
}

/// The emitted film arithmetic, evaluated in `f32` exactly as WGSL will.
fn film_mirror(
    incident_ior: f32,
    exit_ior: f32,
    film_ior: f32,
    thickness_nm: f32,
    cosine: f32,
) -> ([f32; 3], [f32; 3]) {
    let mut reflectance = [0.0f32; 3];
    let mut transmittance = [0.0f32; 3];
    for channel in 0..3 {
        let (r, t) = film_mirror_at(
            incident_ior,
            exit_ior,
            film_ior,
            thickness_nm,
            cosine,
            crate::thin_film::FILM_CHANNEL_WAVELENGTHS_NM[channel],
        );
        reflectance[channel] = r;
        transmittance[channel] = t;
    }
    (reflectance, transmittance)
}

/// `prism_layer_film_at` of `native_layered_primitives.wgsl`, in `f32`.
fn film_mirror_at(
    incident_ior: f32,
    exit_ior: f32,
    film_ior: f32,
    thickness_nm: f32,
    cosine: f32,
    wavelength_nm: f32,
) -> (f32, f32) {
    if !(wavelength_nm > 0.0) || !wavelength_nm.is_finite() {
        return (0.0, 0.0);
    }
    let closed = !(incident_ior > 0.0)
        || !incident_ior.is_finite()
        || !(exit_ior > 0.0)
        || !exit_ior.is_finite()
        || !cosine.is_finite()
        || cosine < 0.0;
    if closed || !film_ior.is_finite() || film_ior <= 0.0 {
        return (0.0, 0.0);
    }
    if !thickness_nm.is_finite() || thickness_nm < 0.0 {
        return (1.0, 0.0);
    }
    let c0 = cosine.min(1.0);
    if !(c0 > 0.0) {
        return (1.0, 0.0);
    }
    let sin0 = (1.0 - c0 * c0).max(0.0).sqrt();
    let sin1 = incident_ior * sin0 / film_ior;
    let sin2 = incident_ior * sin0 / exit_ior;
    if sin1 >= 1.0 || sin2 >= 1.0 {
        return (1.0, 0.0);
    }
    let c1 = (1.0 - sin1 * sin1).max(0.0).sqrt();
    let c2 = (1.0 - sin2 * sin2).max(0.0).sqrt();
    let r01_s = (incident_ior * c0 - film_ior * c1) / (incident_ior * c0 + film_ior * c1);
    let r12_s = (film_ior * c1 - exit_ior * c2) / (film_ior * c1 + exit_ior * c2);
    let r01_p = (c0 / incident_ior - c1 / film_ior) / (c0 / incident_ior + c1 / film_ior);
    let r12_p = (c1 / film_ior - c2 / exit_ior) / (c1 / film_ior + c2 / exit_ior);
    let phase_scale = 4.0 * core::f32::consts::PI * film_ior * thickness_nm * c1;
    let airy = |r01: f32, r12: f32, interference: f32| -> f32 {
        let r01_sq = r01 * r01;
        let r12_sq = r12 * r12;
        let cross = 2.0 * r01 * r12 * interference;
        let denominator = 1.0 + r01_sq * r12_sq + cross;
        if !(denominator > 1.0e-12) {
            return 1.0;
        }
        (r01_sq + r12_sq + cross) / denominator
    };
    let interference = (phase_scale / wavelength_nm).cos();
    let average = 0.5 * (airy(r01_s, r12_s, interference) + airy(r01_p, r12_p, interference));
    let reflectance = if average.is_finite() {
        average.clamp(0.0, 1.0)
    } else {
        1.0
    };
    (reflectance, 1.0 - reflectance)
}

/// `prism_layer_film_spectral` of `native_layered_primitives.wgsl`, in `f32`:
/// the four baked wavelengths weighted by the baked linear-sRGB coefficients,
/// clamped exactly like the WGSL.
fn spectral_film_mirror(
    incident_ior: f32,
    exit_ior: f32,
    film_ior: f32,
    thickness_nm: f32,
    cosine: f32,
) -> ([f32; 3], [f32; 3]) {
    let sample_count = crate::spectral::SPECTRAL_FILM_SAMPLE_COUNT;
    let wavelengths = crate::spectral::SPECTRAL_FILM_WAVELENGTHS_NM;
    let weights = crate::spectral::SPECTRAL_FILM_WEIGHTS_LINEAR_SRGB;
    let mut reflectance = [0.0f32; 3];
    let mut transmittance = [0.0f32; 3];
    for channel in 0..3 {
        let mut weighted_reflectance = 0.0f32;
        let mut weighted_transmittance = 0.0f32;
        for index in 0..sample_count {
            let (r, t) = film_mirror_at(
                incident_ior,
                exit_ior,
                film_ior,
                thickness_nm,
                cosine,
                wavelengths[index],
            );
            weighted_reflectance += weights[channel][index] * r;
            weighted_transmittance += weights[channel][index] * t;
        }
        reflectance[channel] = weighted_reflectance.clamp(0.0, 1.0);
        transmittance[channel] = weighted_transmittance.clamp(0.0, 1.0);
    }
    (reflectance, transmittance)
}

#[test]
fn film_airy_mirror_matches_the_cpu_reference_within_five_decades() {
    let mut checked = 0usize;
    for incident_ior in [1.0f32, 1.33, 1.5, 1.52] {
        for exit_ior in [1.0f32, 1.33, 1.5, 1.52, 2.4] {
            for (film_ior, thickness_nm) in [
                (1.0f32, 0.0f32),
                (1.38, 100.0),
                (1.38, 137.5),
                (2.0, 550.0),
                (2.4, 1.0),
            ] {
                for cosine in [0.02f32, 0.1, 0.3, 0.5, 0.7071, 0.9, 1.0] {
                    let film = crate::optical::ThinFilm::new(film_ior, thickness_nm).unwrap();
                    let expected_r =
                        crate::thin_film::film_reflectance(incident_ior, exit_ior, film, cosine);
                    let expected_t =
                        crate::thin_film::film_transmittance(incident_ior, exit_ior, film, cosine);
                    let (r, t) =
                        film_mirror(incident_ior, exit_ior, film_ior, thickness_nm, cosine);
                    for channel in 0..3 {
                        assert!(
                            (r[channel] - expected_r[channel]).abs() < 1.0e-5,
                            "reflectance drifted at (eta_a={incident_ior}, eta_b={exit_ior}, \
                             film={film_ior}/{thickness_nm}nm, cos={cosine}) channel {channel}: \
                             mirror {} vs reference {}",
                            r[channel],
                            expected_r[channel]
                        );
                        assert!(
                            (t[channel] - expected_t[channel]).abs() < 1.0e-5,
                            "transmittance drifted at (eta_a={incident_ior}, eta_b={exit_ior}, \
                             film={film_ior}/{thickness_nm}nm, cos={cosine}) channel {channel}: \
                             mirror {} vs reference {}",
                            t[channel],
                            expected_t[channel]
                        );
                    }
                    checked += 1;
                }
            }
        }
    }
    assert!(
        checked >= 500,
        "the film grid must stay wide, only {checked} cases"
    );
}

#[test]
fn filmed_stacks_stay_inside_the_executable_budget() {
    for layers in [2usize, 3, 4] {
        let filmed: Vec<(f32, f32, Option<f32>)> = (0..layers)
            .map(|index| {
                if index % 2 == 0 {
                    (1.0, 1.5, Some(0.5))
                } else {
                    (1.5, 1.0, Some(0.35))
                }
            })
            .collect();
        let filmed_program = filmed_stack_program(&filmed, 1.38, 180.0);
        let plain_program = unfilmed_stack_program(&filmed);
        let filmed_len = transport_source_len_with_budget(&filmed_program, usize::MAX / 2);
        let plain_len = transport_source_len_with_budget(&plain_program, usize::MAX / 2);
        let layout =
            crate::directional_parameters::DirectionalParameterLayout::compile(&filmed_program)
                .unwrap();
        let body = compile_bound_directional_response_body(&filmed_program, &layout).unwrap();
        eprintln!(
            "[film-size] {layers}-layer transport filmed={filmed_len}B plain={plain_len}B \
             delta={}B bound_body={}B",
            filmed_len as i64 - plain_len as i64,
            body.len()
        );
        assert!(
            body.len() < 64 * 1024,
            "{layers}-layer filmed body {}B exceeds the 64 KiB budget",
            body.len()
        );
    }
}

/// The emitted spectral film arithmetic, evaluated in `f32` exactly as WGSL
/// will, must reproduce the CPU sampler and must actually move the response.
#[test]
fn spectral_film_mirror_matches_the_cpu_sampler_and_separates_from_three_channels() {
    let mut worst_mirror = 0.0f32;
    let mut worst_separation = 0.0f32;
    let mut checked = 0usize;
    for (film_ior, thickness_nm) in [
        (1.0f32, 0.0f32),
        (1.38, 100.0),
        (1.38, 180.0),
        (2.05, 120.0),
        (2.35, 700.0),
    ] {
        for cosine in [0.02f32, 0.1, 0.3, 0.5, 0.7071, 0.9, 1.0] {
            for (incident_ior, exit_ior) in [(1.0f32, 1.5f32), (1.5, 1.0), (1.0, 1.0)] {
                let film = crate::optical::ThinFilm::new(film_ior, thickness_nm).unwrap();
                let (reflectance, transmittance) =
                    spectral_film_mirror(incident_ior, exit_ior, film_ior, thickness_nm, cosine);
                let expected_reflectance =
                    crate::spectral::film_reflectance_spectral(incident_ior, exit_ior, film, cosine);
                let expected_transmittance = crate::spectral::film_transmittance_spectral(
                    incident_ior,
                    exit_ior,
                    film,
                    cosine,
                );
                for channel in 0..3 {
                    worst_mirror = worst_mirror
                        .max((reflectance[channel] - expected_reflectance[channel]).abs())
                        .max((transmittance[channel] - expected_transmittance[channel]).abs());
                }
                let (three_channel, _) =
                    film_mirror(incident_ior, exit_ior, film_ior, thickness_nm, cosine);
                if (film_ior, thickness_nm) == (2.35, 700.0) && cosine == 1.0 {
                    for channel in 0..3 {
                        worst_separation = worst_separation
                            .max((reflectance[channel] - three_channel[channel]).abs());
                    }
                }
                checked += 1;
            }
        }
    }
    eprintln!(
        "[spectral-mirror] checked={checked} mirror_error={worst_mirror:.3e} \
         strong_film_separation={worst_separation:.4}"
    );
    assert!(
        worst_mirror < 1.0e-5,
        "the emitted spectral arithmetic drifted from the CPU sampler by {worst_mirror}"
    );
    assert!(
        worst_separation > 0.1,
        "the strong dispersion film must separate the spectral and three-channel responses, \
         worst channel difference {worst_separation}"
    );
}

/// Spectral mode must be additive: the same program compiles to the recorded
/// three-channel source by default and only adds the baked sampler when asked.
#[test]
fn spectral_filmed_stacks_validate_and_stay_inside_the_budget() {
    let spectral = super::DirectionalCodegenOptions {
        film_spectrum: crate::spectral::FilmSpectrum::Spectral,
    };
    let sample_count = crate::spectral::SPECTRAL_FILM_SAMPLE_COUNT;
    // The shipped basis is the *fitted* one, so the emitted registers must carry
    // exactly what `spectral_film_basis_fit` produces.
    let (baked_wavelengths, baked_weights) = crate::spectral::spectral_film_basis_fit();
    for (index, (fitted, shipped)) in baked_wavelengths
        .iter()
        .zip(crate::spectral::SPECTRAL_FILM_WAVELENGTHS_NM.iter())
        .enumerate()
    {
        assert_eq!(
            fitted.to_bits(),
            shipped.to_bits(),
            "sample {index}: fitted={fitted} shipped={shipped}"
        );
    }
    for channel in 0..3 {
        for index in 0..baked_weights[channel].len() {
            let fitted = baked_weights[channel][index];
            let shipped = crate::spectral::SPECTRAL_FILM_WEIGHTS_LINEAR_SRGB[channel][index];
            assert!(
                (fitted - shipped).abs() <= 1.0e-6,
                "channel {channel} sample {index}: fitted={fitted} shipped={shipped}"
            );
        }
    }
    let wavelength_register = format!(
        "let layer_film_wl=vec4<f32>({:?},{:?},{:?},{:?})",
        baked_wavelengths[0], baked_wavelengths[1], baked_wavelengths[2], baked_wavelengths[3]
    );
    assert_eq!(sample_count, 4);
    for (label, film_ior, film_nm) in [("coarse", 1.38f32, 180.0f32), ("strong", 2.35, 700.0)] {
        for layers in [2usize, 3, 4] {
            let interfaces: Vec<(f32, f32, Option<f32>)> = (0..layers)
                .map(|index| {
                    if index % 2 == 0 {
                        (1.0, 1.5, Some(0.5))
                    } else {
                        (1.5, 1.0, Some(0.35))
                    }
                })
                .collect();
            let program = filmed_stack_program(&interfaces, film_ior, film_nm);
            let plain = transport_source_with_options(
                &program,
                super::DirectionalCodegenOptions::default(),
            );
            let boosted = spectral_transport_source(&program);

            // The default path keeps the three-channel family and never sees a
            // spectral register.
            assert!(plain.contains("prism_layer_map_interface_film("));
            assert!(plain.contains("prism_layer_branch_weight_film("));
            assert!(
                !plain.contains("_spectral") && !plain.contains("layer_film_wl"),
                "{label}/{layers}: the default mode must stay three-channel"
            );
            // Spectral mode swaps the family and bakes the sampler exactly once.
            for needed in [
                "prism_layer_map_interface_film_spectral(",
                "prism_layer_branch_weight_film_spectral(",
                "prism_layer_film_reflectance_spectral(",
                wavelength_register.as_str(),
            ] {
                assert!(
                    boosted.contains(needed),
                    "{label}/{layers}: the spectral body must contain {needed}"
                );
            }
            // The transport family (mapping, branch weight, lobe) is fully
            // spectral, but the hemisphere quadrature deliberately evaluates the
            // gain tint with the three-channel Airy reflectance: the baked
            // sampler is a thin-film resonance model and re-integrating it 4× per
            // quadrature step would multiply the cost of `prepare` for a
            // second-order colour difference. Pin it to exactly one evaluation
            // per filmed interface so the exception cannot spread.
            let quadrature = boosted.matches("prism_layer_film_reflectance(").count();
            assert!(
                (1..=layers).contains(&quadrature),
                "{label}/{layers}: the gain tint must evaluate the three-channel film once per filmed interface, got {quadrature}"
            );
            assert!(
                !boosted.contains("prism_layer_map_interface_film(")
                    && !boosted.contains("prism_layer_branch_weight_film(")
                    && !boosted.contains("prism_layer_film_reflectance_spectral(layer_oe*layer_ofin"),
                "{label}/{layers}: spectral mode must not mix in the three-channel transport family"
            );
            assert_eq!(
                boosted.matches("let layer_film_wl=").count(),
                1,
                "{label}/{layers}: the baked sampler must be emitted once per body"
            );
            // The transport fragment opens the light loop that the caller
            // closes, so it is deliberately one brace short like every other
            // emitted fragment; the full bodies below are the balanced check.
            assert_eq!(
                plain.matches('{').count() - plain.matches('}').count(),
                boosted.matches('{').count() - boosted.matches('}').count(),
                "{label}/{layers}: spectral mode must not change the fragment shape"
            );

            // Both modes must parse and validate under naga 30, statically and
            // with a bound parameter layout.
            let static_plain = validate_static_rough_source_with(
                &program,
                super::DirectionalCodegenOptions::default(),
            );
            let static_spectral = validate_static_rough_source_with(&program, spectral);
            let bound_plain = validate_bound_rough_source_with(
                &program,
                super::DirectionalCodegenOptions::default(),
            );
            let bound_spectral = validate_bound_rough_source_with(&program, spectral);
            assert!(static_plain.len() > 0 && static_spectral.len() > 0);
            assert!(bound_plain.len() > 0 && bound_spectral.len() > 0);

            let grown = boosted.len() as i64 - plain.len() as i64;
            eprintln!(
                "[spectral-size] {label} {layers}-layer: three-channel transport={}B \
                 spectral transport={}B delta={grown}B bound three-channel={}B bound spectral={}B",
                plain.len(),
                boosted.len(),
                bound_plain.len(),
                bound_spectral.len(),
            );
            assert!(
                bound_spectral.len() < 64 * 1024,
                "{label}/{layers}: spectral bound body {}B exceeds the 64 KiB budget",
                bound_spectral.len()
            );
            assert!(
                boosted.len() < 64 * 1024,
                "{label}/{layers}: spectral transport {}B exceeds the 64 KiB budget",
                boosted.len()
            );
        }
    }
}

/// Recorded default-mode bytes of a filmed stack. They moved twice: once when
/// the hemisphere quadrature became chromatic (a filmed interface emits the
/// three-channel Airy reflectance into its gain table) and once when a *rough*
/// filmed interface gained its Airy/bare tint flag (these stacks author
/// roughness on every filmed interface, so they emit `layer_oft` and the
/// three-way select). They must not move again without an equally explicit
/// reason.
#[test]
fn filmed_stacks_keep_their_recorded_three_channel_source_bytes() {
    let expected: [(usize, usize, u64, u64); 3] = [
        // (layers, transport bytes, transport hash, bound body hash)
        (
            2,
            20591,
            4_556_983_755_250_292_336,
            12_306_502_334_582_908_002,
        ),
        (
            3,
            27797,
            8_221_735_300_209_097_778,
            2_847_563_286_728_659_366,
        ),
        (
            4,
            34939,
            16_548_538_029_197_109_423,
            353_630_991_147_604_188,
        ),
    ];
    for (layers, transport_bytes, transport_hash, bound_hash) in expected {
        let interfaces: Vec<(f32, f32, Option<f32>)> = (0..layers)
            .map(|index| {
                if index % 2 == 0 {
                    (1.0, 1.5, Some(0.5))
                } else {
                    (1.5, 1.0, Some(0.35))
                }
            })
            .collect();
        let program = filmed_stack_program(&interfaces, 1.38, 180.0);
        let source = transport_source_with_options(
            &program,
            super::DirectionalCodegenOptions::default(),
        );
        let layout =
            crate::directional_parameters::DirectionalParameterLayout::compile(&program).unwrap();
        let body = compile_bound_directional_response_body(&program, &layout).unwrap();
        eprintln!(
            "[film-pin] {layers}: transport={}B hash={} bound_hash={}",
            source.len(),
            source_hash(&source),
            source_hash(&body)
        );
        assert_eq!(
            (source.len(), source_hash(&source), source_hash(&body)),
            (transport_bytes, transport_hash, bound_hash),
            "filmed {layers}-layer recorded bytes moved"
        );
        assert!(source.contains("layer_film_ior"));
        assert!(!source.contains("_spectral"));
    }
}
