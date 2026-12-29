// Real GPU curve tessellation: bounded per-edge work, parallel count/arc scan,
// compact subedges and an indirect draw containing only generated geometry.
struct ParticleInput {
    center_radius: vec4<f32>, depth: f32, particle_index: u32,
    flags: u32, emitter_id: u32, ribbon_id: u32,
    birth_lo: u32, birth_hi: u32, topology_flags: u32,
}
struct StripVertex { u: f32, head: u32, edge_valid: u32, valid: u32 }
struct Record { end: u32, count: u32, arc: f32, head: u32 }
struct Settings {
    capacity: u32, subdivisions: u32, anchors: u32, span: u32,
    target_length: f32, target_error: f32, uv_scale: f32, width: f32,
    first_instance: u32, beam: u32, _pad: vec2<u32>,
}
struct Camera {
    clip_from_world: mat4x4<f32>, world_from_clip: mat4x4<f32>,
    right: vec4<f32>, up: vec4<f32>, forward: vec4<f32>, origin: vec4<f32>,
    viewport: vec4<f32>, options: vec4<u32>,
}
struct Step { offset: u32, _a: u32, _b: u32, _c: u32 }
struct IndexedArgs {
    index_count: u32, instance_count: u32, first_index: u32,
    base_vertex: i32, first_instance: u32,
}
struct Curve {
    a: vec3<f32>, c: vec3<f32>, d: vec3<f32>, b: vec3<f32>,
    width: f32, depth_a: f32, depth_b: f32, valid: u32,
}
@group(0) @binding(0) var<storage, read> particles: array<ParticleInput>;
@group(0) @binding(1) var<storage, read> visible: array<u32>;
// Renderer control is a fixed 16-byte ABI: visible count, source-range start,
// source-range end, and emitter identity.
@group(0) @binding(2) var<storage, read> control: array<u32, 4>;
@group(0) @binding(3) var<storage, read> strip: array<StripVertex>;
@group(0) @binding(4) var<uniform> settings: Settings;
@group(0) @binding(5) var<storage, read> source: array<Record>;
@group(0) @binding(6) var<storage, read_write> destination: array<Record>;
// Three vec4s per compact generated subedge: start/width, end/width, UV/depth.
@group(0) @binding(7) var<uniform> camera: Camera;
@group(0) @binding(8) var<storage, read_write> geometry: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> args: IndexedArgs;
@group(0) @binding(10) var<uniform> step: Step;

fn finite3(p: vec3<f32>) -> bool {
    return all(abs(p) <= vec3<f32>(3.402823466e+38));
}
fn distance3(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let delta = b - a;
    let scale = max(max(abs(delta.x), abs(delta.y)), abs(delta.z));
    if scale == 0.0 { return 0.0; }
    if !(scale <= 3.402823466e+38) { return -1.0; }
    let result = scale * length(delta / scale);
    if !(result <= 3.402823466e+38) { return -1.0; }
    return result;
}
fn uv_length(distance: f32) -> f32 {
    if settings.uv_scale <= 1.0 { return min(distance * settings.uv_scale, 1e30); }
    return min(min(distance, 1e30 / settings.uv_scale) * settings.uv_scale, 1e30);
}
fn point_at(curve: Curve, t: f32) -> vec3<f32> {
    // De Casteljau avoids cancellation of large polynomial coefficients.
    let q0 = curve.a * (1.0 - t) + curve.c * t;
    let q1 = curve.c * (1.0 - t) + curve.d * t;
    let q2 = curve.d * (1.0 - t) + curve.b * t;
    let r0 = q0 * (1.0 - t) + q1 * t;
    let r1 = q1 * (1.0 - t) + q2 * t;
    return r0 * (1.0 - t) + r1 * t;
}
fn active_count() -> u32 {
    return min(min(control[0], settings.capacity), min(arrayLength(&visible), arrayLength(&strip)));
}
fn rank_valid(rank: u32) -> bool {
    if rank >= active_count() || strip[rank].valid == 0u { return false; }
    let index = visible[rank];
    return index >= control[1] && index < min(control[2], arrayLength(&particles));
}
fn curve_at(rank: u32) -> Curve {
    var curve: Curve;
    curve.valid = 0u;
    if rank == 0u || !rank_valid(rank) || !rank_valid(rank - 1u) { return curve; }
    let vertex = strip[rank];
    if vertex.edge_valid == 0u || strip[rank - 1u].head != vertex.head || settings.span == 0u {
        return curve;
    }
    // Preserve the union covered by legacy anchored multi-segment instances,
    // but emit overlapping source edges only once. No anchor can cross a head.
    let start = rank - 1u;
    let earliest = max(vertex.head - 1u, start - min(start, settings.span - 1u));
    if earliest >= settings.anchors { return curve; }
    let a = particles[visible[start]];
    let b = particles[visible[rank]];
    curve.a = a.center_radius.xyz;
    curve.b = b.center_radius.xyz;
    let chord = curve.b - curve.a;
    curve.c = curve.a + chord / 3.0;
    curve.d = curve.b - chord / 3.0;
    if rank >= 2u && rank_valid(rank - 2u) && strip[rank - 2u].head == vertex.head {
        curve.c = curve.a + (curve.b - particles[visible[rank - 2u]].center_radius.xyz) / 6.0;
    }
    if rank + 1u < active_count() && rank_valid(rank + 1u)
        && strip[rank + 1u].head == vertex.head && strip[rank + 1u].edge_valid != 0u {
        curve.d = curve.b - (particles[visible[rank + 1u]].center_radius.xyz - curve.a) / 6.0;
    }
    curve.width = max(a.center_radius.w, settings.width);
    curve.depth_a = a.depth;
    curve.depth_b = b.depth;
    if !finite3(curve.c) || !finite3(curve.d) { return curve; }
    curve.valid = 1u;
    return curve;
}
fn pixel_position(position: vec3<f32>) -> vec3<f32> {
    var clip = vec4<f32>(position.xy, 0.0, 1.0);
    if camera.options.x != 0u { clip = camera.clip_from_world * vec4<f32>(position, 1.0); }
    if !all(abs(clip) <= vec4<f32>(3.402823466e+38)) || clip.w <= 0.0000001 {
        return vec3<f32>(0.0, 0.0, -1.0);
    }
    let pixel = clip.xy / clip.w * camera.viewport.zw * 0.5;
    if !all(abs(pixel) <= vec2<f32>(1e15)) { return vec3<f32>(0.0, 0.0, -1.0); }
    return vec3<f32>(pixel, 1.0);
}
fn subdivisions(curve: Curve) -> u32 {
    let a = pixel_position(curve.a);
    let b = pixel_position(curve.b);
    if a.z < 0.0 || b.z < 0.0 { return settings.subdivisions; }
    var previous = a.xy;
    var screen_length = 0.0;
    var deviation = 0.0;
    for (var i = 1u; i <= 4u; i += 1u) {
        let t = f32(i) * 0.25;
        let pixel = pixel_position(point_at(curve, t));
        if pixel.z < 0.0 { return settings.subdivisions; }
        screen_length += length(pixel.xy - previous);
        deviation = max(deviation, length(pixel.xy - (a.xy * (1.0 - t) + b.xy * t)));
        previous = pixel.xy;
    }
    // This is a sampled LOD heuristic, not a mathematical perspective error
    // guarantee. Singular/behind-eye projection conservatively uses the cap.
    let desired = max(screen_length / settings.target_length,
        2.0 * sqrt(deviation / settings.target_error));
    return u32(clamp(ceil(desired), 1.0, f32(settings.subdivisions)));
}

@compute @workgroup_size(64)
fn tess_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rank = gid.x;
    if rank >= settings.capacity { return; }
    // Separate pass from emission: clearing fixed regions must never race with
    // another invocation's compact output region. Includes every unused tail.
    for (var sub = 0u; sub < settings.subdivisions; sub += 1u) {
        let base = (rank * settings.subdivisions + sub) * 3u;
        geometry[base] = vec4<f32>(0.0);
        geometry[base + 1u] = vec4<f32>(0.0);
        geometry[base + 2u] = vec4<f32>(0.0);
    }
    var out = Record(0u, 0u, 0.0, rank + 1u);
    let curve = curve_at(rank);
    if curve.valid == 0u { destination[rank] = out; return; }
    let count = subdivisions(curve);
    var previous = curve.a;
    for (var i = 1u; i <= count; i += 1u) {
        let point = point_at(curve, f32(i) / f32(count));
        let distance = distance3(previous, point);
        if !finite3(point) || distance < 0.0 {
            out.arc = 0.0;
            destination[rank] = out;
            return;
        }
        out.arc = min(out.arc + uv_length(distance), 1e30);
        previous = point;
    }
    out.count = count;
    out.end = count;
    out.head = 0u;
    destination[rank] = out;
}

@compute @workgroup_size(64)
fn tess_scan(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rank = gid.x;
    if rank >= arrayLength(&destination) { return; }
    var out = source[rank];
    if rank >= step.offset {
        let left = source[rank - step.offset];
        out.end += left.end;
        if out.head == 0u { out.arc = min(out.arc + left.arc, 1e30); }
        out.head = max(out.head, left.head);
    }
    destination[rank] = out;
}

@compute @workgroup_size(64)
fn tess_emit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rank = gid.x;
    if rank >= settings.capacity { return; }
    if rank == 0u {
        args.index_count = 6u;
        args.instance_count = source[settings.capacity - 1u].end;
        args.first_index = 0u;
        args.base_vertex = 0;
        args.first_instance = settings.first_instance;
    }
    let record = source[rank];
    if record.count == 0u { return; }
    let curve = curve_at(rank);
    let first = record.end - record.count;
    var previous = curve.a;
    var arc = 0.0;
    if rank > 0u && source[rank - 1u].head == record.head { arc = source[rank - 1u].arc; }
    for (var i = 1u; i <= record.count; i += 1u) {
        let t0 = f32(i - 1u) / f32(record.count);
        let t1 = f32(i) / f32(record.count);
        let point = point_at(curve, t1);
        let next_arc = min(arc + uv_length(distance3(previous, point)), 1e30);
        let base = (first + i - 1u) * 3u;
        let taper0 = select(1.0, 1.0 - 0.35 * t0, settings.beam != 0u);
        let taper1 = select(1.0, 1.0 - 0.35 * t1, settings.beam != 0u);
        geometry[base] = vec4<f32>(previous, curve.width * taper0);
        geometry[base + 1u] = vec4<f32>(point, curve.width * taper1);
        geometry[base + 2u] = vec4<f32>(arc, next_arc,
            curve.depth_a * (1.0 - t0) + curve.depth_b * t0,
            curve.depth_a * (1.0 - t1) + curve.depth_b * t1);
        previous = point;
        arc = next_arc;
    }
}
