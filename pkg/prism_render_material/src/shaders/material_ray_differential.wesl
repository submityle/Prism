// Resource-free first derivatives of unit rays and triangle hits. Sample axes
// are supplied by the ray producer; no screen scale is invented here.
// status 0 means known/valid, 1..12 match the shared RayDifferentialError cases.
// Error 13 belongs to the CPU producer's exact-unit constructor only. Unknown input
// must be represented by the caller, independently of known zero derivatives.
struct PrismRayNormalDifferential {
    normal: vec3<f32>,
    derivatives: array<vec3<f32>, 2>,
    status: u32,
}
struct PrismPathRayDifferential {
    origin: vec3<f32>,
    direction: vec3<f32>,
    origin_derivatives: array<vec3<f32>, 2>,
    direction_derivatives: array<vec3<f32>, 2>,
    status: u32,
}
struct PrismSurfaceRayDifferential {
    position: vec3<f32>,
    normal: vec3<f32>,
    geometry_normal: vec3<f32>,
    uv: vec2<f32>,
    position_derivatives: array<vec3<f32>, 2>,
    normal_derivatives: array<vec3<f32>, 2>,
    uv_derivatives: array<vec2<f32>, 2>,
    incoming_direction: vec3<f32>,
    incoming_derivatives: array<vec3<f32>, 2>,
    status: u32,
}
fn prism_ray_finite(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}
fn prism_ray_finite3(value: vec3<f32>) -> bool {
    return all((bitcast<vec3<u32>>(value) & vec3<u32>(0x7f800000u)) != vec3<u32>(0x7f800000u));
}
fn prism_ray_max_abs(value: vec3<f32>) -> f32 {
    return max(max(abs(value.x), abs(value.y)), abs(value.z));
}
fn prism_ray_normalized(
    value: vec3<f32>, derivatives: array<vec3<f32>, 2>, zero_status: u32,
) -> PrismRayNormalDifferential {
    var out: PrismRayNormalDifferential;
    out.status = 8u;
    if !prism_ray_finite3(value) { return out; }
    let scale = prism_ray_max_abs(value);
    if scale == 0.0 { out.status = zero_status; return out; }
    let scaled = value / scale;
    let magnitude = sqrt(dot(scaled, scaled));
    out.normal = scaled / magnitude;
    for (var axis = 0u; axis < 2u; axis++) {
        let dv = derivatives[axis] / scale;
        if !prism_ray_finite3(dv) { return out; }
        out.derivatives[axis] = (dv - out.normal * dot(out.normal, dv)) / magnitude;
        if !prism_ray_finite3(out.derivatives[axis]) { return out; }
    }
    out.status = 0u;
    return out;
}
fn prism_path_ray(
    origin: vec3<f32>, direction: vec3<f32>,
    origin_derivatives: array<vec3<f32>, 2>, direction_derivatives: array<vec3<f32>, 2>,
) -> PrismPathRayDifferential {
    var out: PrismPathRayDifferential;
    out.status = 1u;
    if !prism_ray_finite3(origin) || !prism_ray_finite3(direction) { return out; }
    for (var axis = 0u; axis < 2u; axis++) {
        if !prism_ray_finite3(origin_derivatives[axis]) || !prism_ray_finite3(direction_derivatives[axis]) { return out; }
    }
    let normalized = prism_ray_normalized(direction, direction_derivatives, 3u);
    out.status = normalized.status;
    if out.status != 0u { return out; }
    out.origin = origin;
    out.direction = normalized.normal;
    out.origin_derivatives = origin_derivatives;
    out.direction_derivatives = normalized.derivatives;
    return out;
}
fn prism_ray_at_triangle(
    ray: PrismPathRayDifferential, distance: f32,
    positions: array<vec3<f32>, 3>, uvs: array<vec2<f32>, 3>, normals: array<vec3<f32>, 3>,
) -> PrismSurfaceRayDifferential {
    var out: PrismSurfaceRayDifferential;
    out.status = ray.status;
    if out.status != 0u { return out; }
    out.status = 1u;
    if !prism_ray_finite(distance) { return out; }
    for (var vertex = 0u; vertex < 3u; vertex++) {
        if !prism_ray_finite3(positions[vertex]) || !prism_ray_finite3(normals[vertex])
            || !prism_ray_finite(uvs[vertex].x) || !prism_ray_finite(uvs[vertex].y) { return out; }
    }
    out.status = 7u;
    if distance < 0.0 { return out; }
    let e1 = positions[1] - positions[0];
    let e2 = positions[2] - positions[0];
    out.status = 8u;
    if !prism_ray_finite3(e1) || !prism_ray_finite3(e2) { return out; }
    let scale = max(prism_ray_max_abs(e1), prism_ray_max_abs(e2));
    out.status = 4u;
    if scale == 0.0 { return out; }
    let a = e1 / scale;
    let b = e2 / scale;
    let normal_cross = cross(a, b);
    let area2 = dot(normal_cross, normal_cross);
    if area2 == 0.0 { return out; }
    out.geometry_normal = normal_cross / sqrt(area2);
    let dual_u = (cross(b, normal_cross) / area2) / scale;
    let dual_v = (cross(normal_cross, a) / area2) / scale;
    out.status = 8u;
    if !prism_ray_finite3(dual_u) || !prism_ray_finite3(dual_v) { return out; }
    let incidence = dot(out.geometry_normal, ray.direction);
    out.status = 6u;
    if incidence == 0.0 { return out; }
    let plane_distance = dot(positions[0] - ray.origin, out.geometry_normal) / incidence;
    out.status = 8u;
    if !prism_ray_finite(plane_distance) { return out; }
    let tolerance = 7.62939453125e-6 * max(max(abs(distance), abs(plane_distance)), 1.17549435e-38);
    out.status = 7u;
    if abs(plane_distance - distance) > tolerance { return out; }
    out.position = ray.origin + ray.direction * distance;
    out.status = 8u;
    if !prism_ray_finite3(out.position) { return out; }
    let relative = out.position - positions[0];
    let u = dot(relative, dual_u);
    let v = dot(relative, dual_v);
    if !prism_ray_finite(u) || !prism_ray_finite(v) { return out; }
    out.status = 7u;
    if u < -7.62939453125e-6 || v < -7.62939453125e-6 || u + v > 1.00000762939453125 { return out; }
    let uv_u = uvs[1] - uvs[0];
    let uv_v = uvs[2] - uvs[0];
    let normal_u = normals[1] - normals[0];
    let normal_v = normals[2] - normals[0];
    let raw_normal = normals[0] + (normal_u * u + normal_v * v);
    out.uv = uvs[0] + uv_u * u + uv_v * v;
    var raw_derivatives: array<vec3<f32>, 2>;
    for (var axis = 0u; axis < 2u; axis++) {
        let travel = ray.origin_derivatives[axis] + ray.direction_derivatives[axis] * distance;
        let dt = -dot(out.geometry_normal, travel) / incidence;
        let dp = travel + ray.direction * dt;
        out.status = 8u;
        if !prism_ray_finite3(travel) || !prism_ray_finite3(dp) { return out; }
        let du = dot(dp, dual_u);
        let dv = dot(dp, dual_v);
        out.position_derivatives[axis] = dp;
        raw_derivatives[axis] = normal_u * du + normal_v * dv;
        out.uv_derivatives[axis] = uv_u * du + uv_v * dv;
    }
    let normalized = prism_ray_normalized(raw_normal, raw_derivatives, 5u);
    out.status = normalized.status;
    if out.status != 0u { return out; }
    out.normal = normalized.normal;
    out.normal_derivatives = normalized.derivatives;
    if dot(out.normal, ray.direction) > 0.0 {
        out.normal = -out.normal;
        for (var axis = 0u; axis < 2u; axis++) { out.normal_derivatives[axis] = -out.normal_derivatives[axis]; }
    }
    out.status = 8u;
    if !prism_ray_finite(out.uv.x) || !prism_ray_finite(out.uv.y) { return out; }
    for (var axis = 0u; axis < 2u; axis++) {
        if !prism_ray_finite(out.uv_derivatives[axis].x) || !prism_ray_finite(out.uv_derivatives[axis].y) { return out; }
    }
    out.incoming_direction = ray.direction;
    out.incoming_derivatives = ray.direction_derivatives;
    out.status = 0u;
    return out;
}
fn prism_ray_with_shading_normal(
    surface: PrismSurfaceRayDifferential, normal: vec3<f32>, derivatives: array<vec3<f32>, 2>,
) -> PrismSurfaceRayDifferential {
    var out = surface;
    if out.status != 0u { return out; }
    out.status = 1u;
    if !prism_ray_finite3(normal) { return out; }
    for (var axis = 0u; axis < 2u; axis++) {
        if !prism_ray_finite3(derivatives[axis]) { return out; }
    }
    let normalized = prism_ray_normalized(normal, derivatives, 5u);
    out.status = normalized.status;
    if out.status != 0u { return out; }
    out.normal = normalized.normal;
    out.normal_derivatives = normalized.derivatives;
    if dot(out.normal, out.incoming_direction) > 0.0 {
        out.normal = -out.normal;
        for (var axis = 0u; axis < 2u; axis++) { out.normal_derivatives[axis] = -out.normal_derivatives[axis]; }
    }
    return out;
}
fn prism_ray_reflected(surface: PrismSurfaceRayDifferential) -> PrismPathRayDifferential {
    var invalid: PrismPathRayDifferential;
    invalid.status = surface.status;
    if surface.status != 0u { return invalid; }
    let d = surface.incoming_direction;
    let n = surface.normal;
    let cosine = dot(d, n);
    let direction = d - 2.0 * cosine * n;
    var derivatives: array<vec3<f32>, 2>;
    for (var axis = 0u; axis < 2u; axis++) {
        let dd = surface.incoming_derivatives[axis];
        let dn = surface.normal_derivatives[axis];
        derivatives[axis] = dd - 2.0 * (n * (dot(dd, n) + dot(d, dn)) + dn * cosine);
    }
    invalid.status = 8u;
    if !prism_ray_finite3(direction) { return invalid; }
    for (var axis = 0u; axis < 2u; axis++) {
        if !prism_ray_finite3(derivatives[axis]) { return invalid; }
    }
    return prism_path_ray(surface.position, direction, surface.position_derivatives, derivatives);
}
fn prism_ray_refracted(surface: PrismSurfaceRayDifferential, eta: f32) -> PrismPathRayDifferential {
    var invalid: PrismPathRayDifferential;
    invalid.status = surface.status;
    if surface.status != 0u { return invalid; }
    invalid.status = 9u;
    if !prism_ray_finite(eta) || eta <= 0.0 { return invalid; }
    let d = surface.incoming_direction;
    let n = surface.normal;
    if eta == 1.0 {
        return prism_path_ray(surface.position, d, surface.position_derivatives, surface.incoming_derivatives);
    }
    let cosine = -dot(d, n);
    invalid.status = 12u;
    if cosine == 0.0 && eta < 1.0 { return invalid; }
    let eta2 = eta * eta;
    invalid.status = 8u;
    if !prism_ray_finite(eta2) { return invalid; }
    // Tangential Snell form avoids the cancellation/FMA-dependent sign of
    // 1 - eta²(1 - cos²) at the critical boundary.
    let tangent = d + n * cosine;
    if !prism_ray_finite3(tangent) { return invalid; }
    let scale = prism_ray_max_abs(tangent);
    var sine = 0.0;
    if scale != 0.0 {
        let scaled = tangent / scale;
        sine = scale * sqrt(dot(scaled, scaled));
    }
    let transmitted_sine = eta * sine;
    if !prism_ray_finite(transmitted_sine) { return invalid; }
    invalid.status = 10u;
    if transmitted_sine > 1.0 { return invalid; }
    invalid.status = 11u;
    if transmitted_sine == 1.0 { return invalid; }
    let k = (1.0 - transmitted_sine) * (1.0 + transmitted_sine);
    let transmitted_cosine = sqrt(k);
    let beam = eta * cosine - transmitted_cosine;
    let direction = eta * tangent - transmitted_cosine * n;
    var derivatives: array<vec3<f32>, 2>;
    for (var axis = 0u; axis < 2u; axis++) {
        let dd = surface.incoming_derivatives[axis];
        let dn = surface.normal_derivatives[axis];
        let dc = -dot(n, dd) - dot(d, dn);
        derivatives[axis] = eta * dd + (n * (eta * dc - eta2 * cosine * dc / transmitted_cosine) + dn * beam);
    }
    invalid.status = 8u;
    if !prism_ray_finite3(direction) { return invalid; }
    for (var axis = 0u; axis < 2u; axis++) {
        if !prism_ray_finite3(derivatives[axis]) { return invalid; }
    }
    return prism_path_ray(surface.position, direction, surface.position_derivatives, derivatives);
}
