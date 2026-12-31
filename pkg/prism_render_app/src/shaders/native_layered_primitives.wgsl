// Shared Native/GI adapter to the single shipping OpenPBR implementation.
// These are shader-local values, never a storage attachment or material ABI.
struct NativeLayerPrepared {
    sample: _2prism_render_app_shaders_brdf_SurfaceSample,
    frame: _2prism_render_app_shaders_brdf_ShadingFrame,
    pre: _2prism_render_app_shaders_brdf_PrincipledPre,
}

fn prism_layer_block_matches(custom: RegisteredCustomData, low: u32, high: u32, words: u32) -> bool {
    if prism_layer_parameter_length(custom) != words || words < 12u { return false; }
    return prism_layer_parameter_word(custom,0u)==3u
        && prism_layer_parameter_word(custom,1u)==low
        && prism_layer_parameter_word(custom,2u)==high
        && prism_layer_parameter_word(custom,3u)==words
        && prism_layer_parameter_word(custom,4u)==custom.header.parameter_offset
        && prism_layer_parameter_word(custom,5u)==custom.header.generation
        && prism_layer_parameter_word(custom,6u)==custom.header.revision
        && prism_layer_parameter_word(custom,7u)==__PRISM_MATERIAL_ABI_VERSION__u
        && prism_layer_parameter_word(custom,8u)==custom.header.texture_count
        && prism_layer_parameter_word(custom,9u)<=128u
        && prism_layer_parameter_word(custom,8u)<=prism_layer_parameter_word(custom,9u)
        && prism_layer_parameter_word(custom,10u)==custom.header.texture_offset
        && prism_layer_parameter_word(custom,11u)==0u;
}

fn prism_layer_frame_valid(n: vec3<f32>, t: vec3<f32>, beam: vec3<f32>) -> bool {
    let n2=dot(n,n);
    let t2=dot(t,t);
    let d=dot(n,t);
    return prism_optical_finite(n2) && prism_optical_finite(t2) && prism_optical_finite(d)
        && n2>1e-12 && t2-d*d/n2>1e-12
        && all(beam>=vec3<f32>(0.0)) && all(beam<=vec3<f32>(1.0));
}

fn prism_layer_prepare(s: RegisteredSurface, f: RegisteredFrame) -> NativeLayerPrepared {
    let sample = _2prism_render_app_shaders_brdf_SurfaceSample(
        s.base_color, s.base_weight, s.diffuse_roughness, s.metallic, s.perceptual_roughness,
        s.specular_weight, s.specular_color, s.specular_ior, s.transmission,
        s.index_of_refraction, s.dispersion, s.thin_walled, s.transmission_color,
        s.transmission_scatter, s.transmission_scatter_anisotropy,
        s.transmission_dispersion_abbe_number, s.coat_darkening, s.scatter_anisotropy,
        s.ambient_occlusion, s.emissive, s.clearcoat, s.clearcoat_roughness, s.coat_ior,
        s.coat_color, s.coat_normal, s.coat_roughness_anisotropy, s.coat_tangent,
        s.sheen, s.fuzz_roughness, s.fuzz_color, s.subsurface, s.subsurface_color,
        s.subsurface_radius, s.subsurface_radius_scale, s.thickness, s.anisotropy,
        s.anisotropy_rotation, s.normal_variance, s.iridescence,
        s.iridescence_thickness_nm, s.iridescence_ior, s.glint_weight, s.glint_roughness,
        s.glint_density, s.glint_bin_half_width, s.glint_state, s.glint_cell,
        s.glint_footprint_area,
    );
    let frame = _2prism_render_app_shaders_brdf_ShadingFrame(f.normal, f.view, f.tangent, f.bitangent);
    return NativeLayerPrepared(sample, frame, _2prism_render_app_shaders_brdf__1principled_pre(sample, frame));
}

fn prism_layer_direct(p: NativeLayerPrepared, light: RegisteredLight, geometry_normal: vec3<f32>) -> RegisteredResponse {
    let sample = _2prism_render_app_shaders_brdf_DirectLightSample(light.direction, light.illuminance, light.visibility);
    let channels = _2prism_render_app_shaders_brdf__3principled_direct_channels_with(p.sample, p.frame, sample, p.pre);
    var direct = channels.direct;
    if dot(light.direction, geometry_normal) <= 0.0 || dot(p.frame.view, geometry_normal) <= 0.0 {
        direct = vec3<f32>(0.0);
    }
    // Emission is deliberately absent: the compiler integrates it once outside
    // the analytic-light loop, including the case with no analytic lights.
    return RegisteredResponse(direct, vec3<f32>(0.0), vec3<f32>(0.0), channels.transmission, vec3<f32>(0.0), 1.0);
}

// Exterior medium exit path. The exterior medium is per-program metadata
// (never a parameter word); `thickness` is the authored distance the outgoing
// radiance travels inside it, so no geometric distance is invented when none
// is authored and `0.0` is exactly lossless.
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

// Local smooth-boundary transport. Power, radiance and angular measure are
// deliberately separate: incoming irradiance uses cos_i/cos_t, while outgoing
// radiance uses 1/eta². A closed TIR/back-facing path is valid, not corrupt data.
struct NativeLayerInterfaceMapping {
    direction: vec3<f32>,
    beam: vec3<f32>,
    inverse_eta_sq: f32,
    angular_ratio: f32,
    open: bool,
    valid: bool,
}

fn prism_layer_map_interface(direction: vec3<f32>, normal: vec3<f32>, eta: f32, absorption: vec3<f32>, thickness: f32) -> NativeLayerInterfaceMapping {
    var result=NativeLayerInterfaceMapping(normal,vec3<f32>(0.0),1.0,0.0,false,true);
    let cosine=min(dot(direction,normal),1.0);
    if cosine<=0.0 {return result;}
    let inverse_eta=1.0/eta;
    let inverse_eta_sq=inverse_eta*inverse_eta;
    if !prism_optical_finite(inverse_eta_sq) || inverse_eta_sq==0.0 {result.valid=false; return result;}
    let sin2_t=(1.0-cosine*cosine)*inverse_eta_sq;
    if sin2_t>=1.0 {return result;}
    let cos_t=sqrt(1.0-sin2_t);
    let angular_ratio=cosine/cos_t;
    let refracted=(direction-normal*cosine)*inverse_eta+normal*cos_t;
    let length_sq=dot(refracted,refracted);
    if !prism_optical_finite(angular_ratio) || !prism_optical_finite(length_sq) || length_sq<1e-12 {result.valid=false; return result;}
    result.direction=normalize(refracted);
    result.beam=prism_layer_interface_beam(cosine,eta,absorption,thickness);
    result.inverse_eta_sq=inverse_eta_sq;
    result.angular_ratio=angular_ratio;
    result.open=true;
    return result;
}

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

// Mirrors CPU `interface_branch_weight` in
// `pkg/prism_render_shading/src/layered.rs` for one view or light branch.
// Returns (weight.rgb, ok as 0/1). The formula is symmetric in view and light:
// transmission at the (possibly perturbed) interface normal * Smith G2 between
// the macro-normal cosines * angular ratio * attenuation along the
// macro-normal refracted direction. The view side alone applies
// `inverse_eta_sq` and uses `cos_xh / (cos_x * cos_nh)`; the light side uses
// `cos_xh / (cos_nh * max(cos_t, 1e-6))`. `eta == 1` is the CPU attenuation-only
// branch. Closed, back-facing, non-finite or negative branches return zero.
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
// Geometric specular anti-aliasing: filtered GGX width of one rough interface.
//
// `roughness` is the perceptual layer roughness and the result is the filtered
// alpha in the same squared-perceptual-roughness units the transport emitter
// uses everywhere else (its `layer_ma`), so callers floor or clamp it exactly
// like `roughness * roughness`. The math mirrors the CPU reference
// `prism_render_shading::gi::specular_aa::normal_variance::filter_alpha_sq`
// with its default `DEFAULT_KAPPA_MAX = 0.18`; the cap bounds how much a
// silhouette or a normal discontinuity may blur the lobe. Variance 0 returns
// the base alpha unchanged, and every path is finite: a non-finite input
// contributes nothing, and the result is monotone in both arguments.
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

// Per-channel pair reduced over the three channels: `x` is the mean
// transmittance and `y` the mean reflectance. Pairs with the mean reduction of
// the CPU `interface_medium_reflection_beam`; the beams use
// `prism_layer_medium_two_flux_channel` below, because a `vec2` cannot carry a
// three-channel beam.
fn prism_layer_medium_two_flux(absorption: vec3<f32>, scattering: f32, thickness: f32, cosine: f32, twice: bool) -> vec2<f32> {
    let entry_r = prism_layer_medium_two_flux_channel(absorption.x, scattering, thickness, cosine, twice);
    let entry_g = prism_layer_medium_two_flux_channel(absorption.y, scattering, thickness, cosine, twice);
    let entry_b = prism_layer_medium_two_flux_channel(absorption.z, scattering, thickness, cosine, twice);
    return vec2<f32>((entry_r.x + entry_g.x + entry_b.x) / 3.0, (entry_r.y + entry_g.y + entry_b.y) / 3.0);
}

// Per-channel kernel of the Kubelka-Munk two-flux slab: `x` is the
// transmittance `T`, `y` the reflectance `R`. Pairs with the CPU
// `medium_two_flux` in `prism_render_shading/src/layered.rs`, expression for
// expression.
//
// The collapsed single-scatter model folded every non-elastic photon into the
// straight-through beam. A medium that can also answer backwards needs two
// numbers: with `sigma_t = sigma_a + sigma_s`, slab albedo `a_0 = sigma_s /
// sigma_t` and in-slab optical distance `sd = sigma_s * thickness * passes /
// cos`, the two-flux solution is
//   a_0 >= 1 : T = sd / (1 + sd), R = 1 / (1 + sd)
//   else     : a = 1/a_0, b = sqrt(a*a - 1),
//              den = a*sinh(b*sd) + b*cosh(b*sd), T = b/den, R = sinh(b*sd)/den
// so `T + R <= 1` for every input and the split cannot create energy. `sigma_s
// <= 0` keeps the historic Beer term bit for bit (including the `tau <= 0` and
// `cosine <= 0` corners, which reduce to `1` and `0` respectively there), so a
// purely absorbing layer is untouched by the switch.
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

// Transmitted beam of the medium: the `T` outlet of the two-flux slab, per
// channel. Pairs with the CPU `medium_two_flux(...).0`, which the scattering
// interface/film/branch-weight beams use. `scattering == 0` reproduces the
// legacy Beer beam byte for byte.
fn prism_layer_medium_beam(absorption: vec3<f32>, scattering: f32, thickness: f32, cosine: f32) -> vec3<f32> {
    return vec3<f32>(
        prism_layer_medium_two_flux_channel(absorption.x, scattering, thickness, cosine, false).x,
        prism_layer_medium_two_flux_channel(absorption.y, scattering, thickness, cosine, false).x,
        prism_layer_medium_two_flux_channel(absorption.z, scattering, thickness, cosine, false).x
    );
}

// Double pass variant of `prism_layer_medium_beam` (incident plus reflected
// path), mirroring the `twice` flag of the CPU hemisphere quadrature.
fn prism_layer_medium_beam_twice(absorption: vec3<f32>, scattering: f32, thickness: f32, cosine: f32) -> vec3<f32> {
    return vec3<f32>(
        prism_layer_medium_two_flux_channel(absorption.x, scattering, thickness, cosine, true).x,
        prism_layer_medium_two_flux_channel(absorption.y, scattering, thickness, cosine, true).x,
        prism_layer_medium_two_flux_channel(absorption.z, scattering, thickness, cosine, true).x
    );
}

// Diffuse back-scatter of the layer's medium (the `R` outlet), in the same
// `BRDF * cos(light, n)` convention as `prism_layer_sheen_lobe`, so it can be
// added straight onto the reflection response. Pairs with the CPU
// `interface_medium_reflection_beam`.
//
// The slab answer is per channel but the lobe is a scalar, so the three
// reflectances are averaged. The slab cosine is the geometric mean
// `sqrt(cos_v * cos_l)` rather than `cos_v`: with the `cos_l` of the convention
// divided out the lobe must be symmetric in `(view, light)`, and the mean still
// equals the true cosine at normal incidence and whenever `view == light`.
// Fresnel transmission of both crossings is folded in as `t_v * t_l`, so
// `R <= 1`, `cos_l / PI <= 1 / PI` and `t_v * t_l <= 1` keep the response below
// `1 / PI`; degenerate geometry, a non-positive or non-finite scattering
// coefficient or IOR, and any non-finite product return zero.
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

// One channel of `prism_layer_medium_reflection`: the slab reflectance times the
// shared cosine/Fresnel factor. Kept separate so the three channels go through
// exactly the same expression as the CPU `interface_medium_reflection_beam`.
fn medium_reflection_channel(sigma_a: f32, scattering: f32, thickness: f32, cosine: f32, scale: f32) -> f32 {
    let entry_lobe = prism_layer_medium_two_flux_channel(sigma_a, scattering, thickness, cosine, false).y * scale;
    if !prism_optical_finite(entry_lobe) { return 0.0; }
    return max(entry_lobe, 0.0);
}

// Scattering twin of `prism_layer_interface_beam`: identical Fresnel/closing
// guards, with the absorption-only Beer term replaced by the collapsed
// single-scatter response. `scattering == 0` reproduces the legacy beam bit for
// bit (the collapse is then exactly `exp(-sigma_a * thickness / cos_t)`).
fn prism_layer_interface_beam_scatter(cosine: f32, eta: f32, absorption: vec3<f32>, scattering: f32, thickness: f32) -> vec3<f32> {
    if cosine <= 0.0 { return vec3<f32>(0.0); }
    let cos_i = min(cosine, 1.0);
    let sin2_t = (1.0 - cos_i * cos_i) / (eta * eta);
    if sin2_t >= 1.0 { return vec3<f32>(0.0); }
    let cos_t = sqrt(max(1.0 - sin2_t, 0.0));
    return prism_layer_interface_beam(cosine, eta, vec3<f32>(0.0), 0.0) * prism_layer_medium_beam(absorption, scattering, thickness, cos_t);
}

// Scattering twin of `prism_layer_map_interface`. Refraction, closed-path and
// validity behaviour are delegated to the legacy helper with a lossless medium,
// so only the beam differs; the geometry cannot drift.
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

// Scattering twin of `prism_layer_map_interface_film`.
fn prism_layer_map_interface_film_scatter(direction: vec3<f32>, normal: vec3<f32>, eta: f32, absorption: vec3<f32>, scattering: f32, thickness: f32, incident_ior: f32, film_ior: f32, film_thickness_nm: f32) -> NativeLayerInterfaceMapping {
    var result = prism_layer_map_interface(direction, normal, eta, vec3<f32>(0.0), 0.0);
    if !result.open || !(result.angular_ratio > 0.0) { return result; }
    let cosine = min(dot(direction, normal), 1.0);
    let cos_t = cosine / result.angular_ratio;
    if !(cos_t > 0.0) { result.beam = vec3<f32>(0.0); return result; }
    result.beam = prism_layer_film_beam_scatter(incident_ior, eta * incident_ior, film_ior, film_thickness_nm, cosine, absorption, scattering, thickness, cos_t);
    return result;
}

// Scattering twin of `prism_layer_branch_weight`: the legacy body with a
// lossless medium, scaled by the collapsed single-scatter response along the
// macro-normal refracted direction. The `eta == 1` attenuation-only branch
// becomes the bare collapse, which is what the CPU reference evaluates.
fn prism_layer_branch_weight_scatter(direction: vec3<f32>, macro_normal: vec3<f32>, interface_normal: vec3<f32>, mapped: NativeLayerInterfaceMapping, eta: f32, roughness: f32, absorption: vec3<f32>, scattering: f32, thickness: f32, view: bool) -> vec4<f32> {
    let cos_t = dot(mapped.direction, macro_normal);
    let lossless = prism_layer_branch_weight(direction, macro_normal, interface_normal, mapped, eta, roughness, vec3<f32>(0.0), 0.0, view);
    return lossless * vec4<f32>(prism_layer_medium_beam(absorption, scattering, thickness, cos_t), 1.0);
}

fn prism_layer_film_beam_spectral_scatter(incident_ior: f32, exit_ior: f32, film_ior: f32, thickness_nm: f32, cosine: f32, absorption: vec3<f32>, scattering: f32, thickness: f32, cos_t: f32, wavelengths: vec4<f32>, weight_r: vec4<f32>, weight_g: vec4<f32>, weight_b: vec4<f32>) -> vec3<f32> {
    let film = prism_layer_film_spectral(incident_ior, exit_ior, film_ior, thickness_nm, cosine, wavelengths, weight_r, weight_g, weight_b);
    return film.transmittance * prism_layer_medium_beam(absorption, scattering, thickness, cos_t);
}

// Scattering twin of `prism_layer_map_interface_film_spectral`.
fn prism_layer_map_interface_film_spectral_scatter(direction: vec3<f32>, normal: vec3<f32>, eta: f32, absorption: vec3<f32>, scattering: f32, thickness: f32, incident_ior: f32, film_ior: f32, film_thickness_nm: f32, wavelengths: vec4<f32>, weight_r: vec4<f32>, weight_g: vec4<f32>, weight_b: vec4<f32>) -> NativeLayerInterfaceMapping {
    var result = prism_layer_map_interface(direction, normal, eta, vec3<f32>(0.0), 0.0);
    if !result.open || !(result.angular_ratio > 0.0) { return result; }
    let cosine = min(dot(direction, normal), 1.0);
    let cos_t = cosine / result.angular_ratio;
    if !(cos_t > 0.0) { result.beam = vec3<f32>(0.0); return result; }
    result.beam = prism_layer_film_beam_spectral_scatter(incident_ior, eta * incident_ior, film_ior, film_thickness_nm, cosine, absorption, scattering, thickness, cos_t, wavelengths, weight_r, weight_g, weight_b);
    return result;
}

// Scattering twin of `prism_layer_branch_weight_film`.
fn prism_layer_branch_weight_film_scatter(direction: vec3<f32>, macro_normal: vec3<f32>, interface_normal: vec3<f32>, mapped: NativeLayerInterfaceMapping, eta: f32, roughness: f32, absorption: vec3<f32>, scattering: f32, thickness: f32, view: bool, incident_ior: f32, film_ior: f32, film_thickness_nm: f32) -> vec4<f32> {
    let cos_t = dot(mapped.direction, macro_normal);
    let lossless = prism_layer_branch_weight_film(direction, macro_normal, interface_normal, mapped, eta, roughness, vec3<f32>(0.0), 0.0, view, incident_ior, film_ior, film_thickness_nm);
    return lossless * vec4<f32>(prism_layer_medium_beam(absorption, scattering, thickness, cos_t), 1.0);
}

// Scattering twin of `prism_layer_branch_weight_film_spectral`.
fn prism_layer_branch_weight_film_spectral_scatter(direction: vec3<f32>, macro_normal: vec3<f32>, interface_normal: vec3<f32>, mapped: NativeLayerInterfaceMapping, eta: f32, roughness: f32, absorption: vec3<f32>, scattering: f32, thickness: f32, view: bool, incident_ior: f32, film_ior: f32, film_thickness_nm: f32, wavelengths: vec4<f32>, weight_r: vec4<f32>, weight_g: vec4<f32>, weight_b: vec4<f32>) -> vec4<f32> {
    let cos_t = dot(mapped.direction, macro_normal);
    let lossless = prism_layer_branch_weight_film_spectral(direction, macro_normal, interface_normal, mapped, eta, roughness, vec3<f32>(0.0), 0.0, view, incident_ior, film_ior, film_thickness_nm, wavelengths, weight_r, weight_g, weight_b);
    return lossless * vec4<f32>(prism_layer_medium_beam(absorption, scattering, thickness, cos_t), 1.0);
}

// CPU `lobe_table` for one layer (16 cosine nodes): `lobe_average(profile,
// (node+0.5)/16, roughness)` with the fixed 8 quantile x 8 azimuth samples,
// Smith geometry weighting, linear profile interpolation and [0,1] clamp.
// `profile` and `table` are the shared 64-entry per-layer storage; this layer
// occupies `base .. base+16`. Mirrors `lobe_average`/`lobe_table` in
// `pkg/prism_render_shading/src/layered.rs`.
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
