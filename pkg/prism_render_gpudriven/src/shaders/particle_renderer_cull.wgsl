struct Frustum {
    planes: array<vec4<f32>, 6>,
}

struct Params {
    capacity: u32, // emitter-local work budget, not a source-offset bound
    input_capacity: u32, // full shared input allocation
    back_to_front: u32,
    _pad0: u32,
    near_depth: f32,
    far_depth: f32,
    max_distance: f32,
    _pad1: f32,
    camera_position: vec4<f32>,
    // enabled, registry index, expected emitter identity, stable-strip topology
    emitter_route: vec4<u32>,
}

struct Camera {
    clip_from_world: mat4x4<f32>,
    world_from_clip: mat4x4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    forward: vec4<f32>,
    origin: vec4<f32>,
    viewport: vec4<f32>,
    options: vec4<u32>,
}

struct ParticleInput {
    center_radius: vec4<f32>,
    depth: f32,
    particle_index: u32,
    flags: u32,
    emitter_id: u32,
    ribbon_id: u32,
    birth_lo: u32,
    birth_hi: u32,
    topology_flags: u32,
}

struct SortItem {
    source_index: u32,
    depth_key: u32,
}

@group(0) @binding(0) var<uniform> frustum: Frustum;
@group(0) @binding(1) var<storage, read> inputs: array<ParticleInput>;
// Renderer control is a fixed 16-byte ABI: visible count, source-range start,
// source-range end, and emitter identity.
@group(0) @binding(2) var<storage, read_write> control: array<atomic<u32>, 4>;
@group(0) @binding(3) var<storage, read_write> cull_items: array<SortItem>;
@group(0) @binding(4) var<uniform> params: Params;
@group(0) @binding(5) var<storage, read> input_count: array<u32, 1>;
// 16-byte header followed by 16-byte records in original registry order.
@group(0) @binding(6) var<storage, read> emitter_routes: array<vec4<u32>>;
@group(0) @binding(7) var<uniform> camera: Camera;

fn sort_key(depth: f32) -> u32 {
    let normalized = clamp((depth - params.near_depth) / (params.far_depth - params.near_depth), 0.0, 1.0);
    let quantized = u32(normalized * 65535.0 + 0.5);
    return select(quantized, 65535u - quantized, params.back_to_front != 0u);
}

fn native_sort_key(depth: f32) -> u32 {
    // Float-flip preserves the full signed f32 order without a near/far clamp.
    // Canonicalize signed zero so equal depths still use the particle-ID tie
    // break. Finite depths in either direction never use the padding key MAX.
    let bits = bitcast<u32>(select(depth, 0.0, depth == 0.0));
    let ordered = select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
    return select(ordered, ~ordered, params.back_to_front != 0u);
}

fn sphere_visible(input: ParticleInput) -> bool {
    let center = input.center_radius.xyz;
    let radius = input.center_radius.w;
    if params.max_distance > 0.0 {
        let origin = select(params.camera_position.xyz, camera.origin.xyz, camera.options.x != 0u);
        let delta = center - origin;
        if dot(delta, delta) > (params.max_distance + radius) * (params.max_distance + radius) {
            return false;
        }
    }
    for (var plane_index = 0u; plane_index < 6u; plane_index += 1u) {
        let plane = frustum.planes[plane_index];
        if dot(plane.xyz, center) + plane.w < -radius {
            return false;
        }
    }
    return true;
}

@compute @workgroup_size(1)
fn reset() {
    atomicStore(&control[0], 0u);
    atomicStore(&control[1], 0u);
    atomicStore(&control[2], 0u);
    atomicStore(&control[3], 0u);
    let active_count = min(min(input_count[0], params.input_capacity), arrayLength(&inputs));
    if params.emitter_route.x == 0u {
        atomicStore(&control[2], min(active_count, params.capacity));
        return;
    }
    let index = params.emitter_route.y;
    let table_length = arrayLength(&emitter_routes);
    if table_length < 1u || index >= emitter_routes[0].x || index >= table_length - 1u {
        return;
    }
    if emitter_routes[0].x > table_length - 1u
        || any(emitter_routes[0].yzw != vec3<u32>(0u)) {
        return;
    }
    let route = emitter_routes[index + 1u];
    // Fail closed on identity/range corruption; subtraction avoids overflow.
    if route.z != params.emitter_route.z || route.w != index || route.x > active_count {
        return;
    }
    // Reject over-budget ranges before launching a partial cull: truncating a
    // GPU scatter prefix would pick different particles on different frames.
    if route.y > active_count - route.x || route.y > params.capacity {
        return;
    }
    atomicStore(&control[1], route.x);
    atomicStore(&control[2], route.x + route.y);
    atomicStore(&control[3], route.z);
}

@compute @workgroup_size(64)
fn seed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if index >= arrayLength(&cull_items) {
        return;
    }
    cull_items[index] = SortItem(0xffffffffu, 0xffffffffu);
}

@compute @workgroup_size(64)
fn cull(@builtin(global_invocation_id) gid: vec3<u32>) {
    let first = atomicLoad(&control[1]);
    let end = atomicLoad(&control[2]);
    if gid.x >= end - first {
        return;
    }
    let index = first + gid.x;
    let input = inputs[index];
    if (params.emitter_route.x != 0u && input.emitter_id != params.emitter_route.z)
        || (input.flags & 1u) != 0u || !sphere_visible(input)
        || (params.emitter_route.w != 0u && input.topology_flags != 1u) {
        return;
    }
    let output = atomicAdd(&control[0], 1u);
    if output < params.capacity {
        // Strip sort compares explicit RibbonId/birth, never pool/scatter order.
        var key = 0u;
        if params.emitter_route.w == 0u {
            if camera.options.x != 0u {
                let depth = dot(input.center_radius.xyz - camera.origin.xyz, camera.forward.xyz);
                key = native_sort_key(depth);
            } else {
                // Explicit fixtures retain their clamped 16-bit contract.
                key = sort_key(input.depth);
            }
        }
        cull_items[output] = SortItem(index, key);
    }
}
