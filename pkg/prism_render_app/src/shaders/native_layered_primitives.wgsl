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
