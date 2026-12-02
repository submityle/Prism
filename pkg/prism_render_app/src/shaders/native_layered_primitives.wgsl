// Shared Native/GI adapter to the single shipping OpenPBR implementation.
// These are shader-local values, never a storage attachment or material ABI.
struct NativeLayerPrepared {
    sample: _2prism_render_app_shaders_brdf_SurfaceSample,
    frame: _2prism_render_app_shaders_brdf_ShadingFrame,
    pre: _2prism_render_app_shaders_brdf_PrincipledPre,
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
