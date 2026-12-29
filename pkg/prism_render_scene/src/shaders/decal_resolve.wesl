//! Clustered decal resolve. The six bindings are semantic records, not generic
//! scratch storage: projector instances select materials, cluster ranges select
//! candidate instances, receiver records are resolved, and output records are
//! written with an untouched miss/back-face result.

struct DecalInstance {
    world_to_decal: array<vec4<f32>, 4>,
    projection_fade: vec4<f32>,
    fade_material: vec4<f32>,
}
struct DecalMaterial {
    albedo: vec4<f32>,
    normal: vec4<f32>,
    scalar_blend: vec4<f32>,
}
struct DecalReceiver {
    world_position: vec4<f32>,
    world_normal: vec4<f32>,
    albedo: vec4<f32>,
    scalar: vec4<f32>,
}
struct DecalClusterRange {
    offset: u32,
    count: u32,
    reserved: vec2<u32>,
}
struct DecalResolvedReceiver {
    albedo: vec4<f32>,
    normal: vec4<f32>,
    scalar_coverage: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> instances: array<DecalInstance>;
@group(0) @binding(1) var<storage, read> materials: array<DecalMaterial>;
@group(0) @binding(2) var<storage, read> receivers: array<DecalReceiver>;
@group(0) @binding(3) var<storage, read> ranges: array<DecalClusterRange>;
@group(0) @binding(4) var<storage, read> indices: array<u32>;
@group(0) @binding(5) var<storage, read_write> output: array<DecalResolvedReceiver>;

fn smoothstep_safe(a: f32, b: f32, x: f32) -> f32 {
    if b <= a { return select(1.0, 0.0, x < a); }
    let t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn safe_normalize(value: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len2 = dot(value, value);
    if len2 <= 1.0e-12 || !all(value == value) { return fallback; }
    return value / sqrt(len2);
}

fn blend_value(base: f32, decal: f32, alpha: f32, additive: bool) -> f32 {
    let b = max(base, 0.0);
    let d = max(decal, 0.0);
    return max(select(b + (d - b) * alpha, b + d * alpha, additive), 0.0);
}

fn resolve_one(base: DecalResolvedReceiver, receiver: DecalReceiver, instance: DecalInstance, material: DecalMaterial) -> DecalResolvedReceiver {
    var result: DecalResolvedReceiver = base;

    let p = vec4<f32>(receiver.world_position.xyz, 1.0);
    // `world_to_decal` is column-major, matching the CPU ABI.  Build rows
    // explicitly instead of dotting columns directly.
    let local = vec3<f32>(
        dot(vec4<f32>(
            instance.world_to_decal[0].x,
            instance.world_to_decal[1].x,
            instance.world_to_decal[2].x,
            instance.world_to_decal[3].x), p),
        dot(vec4<f32>(
            instance.world_to_decal[0].y,
            instance.world_to_decal[1].y,
            instance.world_to_decal[2].y,
            instance.world_to_decal[3].y), p),
        dot(vec4<f32>(
            instance.world_to_decal[0].z,
            instance.world_to_decal[1].z,
            instance.world_to_decal[2].z,
            instance.world_to_decal[3].z), p));
    if any(abs(local) > vec3<f32>(0.5)) { return result; }

    let receiver_normal = safe_normalize(receiver.world_normal.xyz, vec3<f32>(0.0, 0.0, 1.0));
    let base_normal = safe_normalize(base.normal.xyz, receiver_normal);
    let projection_dir = safe_normalize(instance.projection_fade.xyz, vec3<f32>(0.0, 0.0, 1.0));
    let facing = dot(base_normal, -projection_dir);
    let angle = select(0.0, smoothstep_safe(
        clamp(instance.fade_material.x, 0.0, 1.0),
        clamp(instance.projection_fade.w, 0.0, 1.0), facing), facing > 0.0);
    let edge_width = clamp(instance.fade_material.y, 0.0, 0.5);
    let edge = select(1.0, smoothstep_safe(0.0, edge_width,
        max(0.5 - max(abs(local.x), abs(local.y)), 0.0)), edge_width > 0.0);
    let alpha = clamp(angle * edge * clamp(material.scalar_blend.z, 0.0, 1.0), 0.0, 1.0);
    let additive = material.scalar_blend.w >= 0.5;
    result.albedo = vec4<f32>(blend_value(base.albedo.x, material.albedo.x, alpha, additive),
        blend_value(base.albedo.y, material.albedo.y, alpha, additive),
        blend_value(base.albedo.z, material.albedo.z, alpha, additive), base.albedo.w);
    var tangent = vec3<f32>(1.0, 0.0, 0.0);
    if abs(receiver_normal.z) < 0.999 {
        tangent = safe_normalize(cross(receiver_normal, vec3<f32>(0.0, 0.0, 1.0)), tangent);
    } else {
        tangent = safe_normalize(cross(receiver_normal, vec3<f32>(0.0, 1.0, 0.0)), tangent);
    }
    let bitangent = cross(receiver_normal, tangent);
    let tangent_normal = safe_normalize(material.normal.xyz, vec3<f32>(0.0, 0.0, 1.0));
    let decal_normal = safe_normalize(tangent * tangent_normal.x + bitangent * tangent_normal.y + receiver_normal * tangent_normal.z, receiver_normal);
    result.normal = vec4<f32>(safe_normalize(base_normal + (decal_normal - base_normal) * alpha, base_normal), 0.0);
    let coverage = select(base.scalar_coverage.z + (1.0 - base.scalar_coverage.z) * alpha,
        min(base.scalar_coverage.z + alpha, 1.0), additive);
    result.scalar_coverage = vec4<f32>(blend_value(base.scalar_coverage.x, material.scalar_blend.x, alpha, additive),
        blend_value(base.scalar_coverage.y, material.scalar_blend.y, alpha, additive), coverage, 0.0);
    return result;
}

@compute @workgroup_size(1)
fn decal_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= arrayLength(&receivers) || gid.x >= arrayLength(&ranges) { return; }
    let receiver = receivers[gid.x];
    var resolved: DecalResolvedReceiver;
    resolved.albedo = receiver.albedo;
    resolved.normal = receiver.world_normal;
    resolved.scalar_coverage = vec4<f32>(receiver.scalar.x, receiver.scalar.y, 0.0, 0.0);
    let range = ranges[gid.x];
    for (var i = 0u; i < range.count; i = i + 1u) {
        let list_index = range.offset + i;
        if list_index >= arrayLength(&indices) { break; }
        let instance_index = indices[list_index];
        if instance_index >= arrayLength(&instances) { continue; }
        let instance = instances[instance_index];
        let material_index = u32(max(instance.fade_material.z, 0.0));
        if material_index >= arrayLength(&materials) { continue; }
        resolved = resolve_one(resolved, receiver, instance, materials[material_index]);
    }
    output[gid.x] = resolved;
}
