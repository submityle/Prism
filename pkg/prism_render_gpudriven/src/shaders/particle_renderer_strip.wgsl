// The topology sort supplies emitter/RibbonId/u64-birth order. Edge generation
// is O(N); the segmented Hillis-Steele scan is O(N log N), with no CPU readback
// and no invocation scanning a strip from its beginning.
struct ParticleInput {
    center_radius: vec4<f32>, depth: f32, particle_index: u32,
    flags: u32, emitter_id: u32, ribbon_id: u32,
    birth_lo: u32, birth_hi: u32, topology_flags: u32,
}
struct Settings {
    uv_scale: f32, max_length: f32, flags: u32, capacity: u32,
    max_gap: vec2<u32>, _pad: vec2<u32>,
}
struct StripVertex {
    u: f32,
    // One-based rank of the most recent head; zero means no head in the
    // current partial scan interval. Final valid records always have a head.
    head: u32,
    // Incoming edge survives policy. Copied unchanged by every scan pass.
    edge_valid: u32,
    valid: u32,
}
struct Step { offset: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read> particles: array<ParticleInput>;
@group(0) @binding(1) var<storage, read> visible: array<u32>;
// Renderer control is a fixed 16-byte ABI: visible count, source-range start,
// source-range end, and emitter identity.
@group(0) @binding(2) var<storage, read> control: array<u32, 4>;
@group(0) @binding(3) var<storage, read> input_count: array<u32, 1>;
@group(0) @binding(4) var<uniform> settings: Settings;
@group(0) @binding(5) var<storage, read> source: array<StripVertex>;
@group(0) @binding(6) var<storage, read_write> destination: array<StripVertex>;
@group(0) @binding(7) var<uniform> step: Step;

fn finite(v: f32) -> bool { return abs(v) <= 3.402823466e+38; }
fn valid_particle(p: ParticleInput) -> bool {
    return all(abs(p.center_radius) <= vec4<f32>(3.402823466e+38))
        && finite(p.depth) && p.center_radius.w >= 0.0
        && p.topology_flags == 1u && (p.flags & 1u) == 0u;
}

fn gap_allowed(a: ParticleInput, b: ParticleInput) -> bool {
    if b.birth_hi < a.birth_hi || (b.birth_hi == a.birth_hi && b.birth_lo <= a.birth_lo) {
        return false;
    }
    if (settings.flags & 2u) == 0u { return true; }
    // Exact unsigned subtraction including low-word borrow; never f32 age.
    let lo = b.birth_lo - a.birth_lo;
    let hi = b.birth_hi - a.birth_hi - select(0u, 1u, b.birth_lo < a.birth_lo);
    return hi < settings.max_gap.y || (hi == settings.max_gap.y && lo <= settings.max_gap.x);
}

@compute @workgroup_size(64)
fn strip_edges(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rank = gid.x;
    if rank >= arrayLength(&destination) { return; }
    // Every allocated entry is overwritten every frame, including empty and
    // invalid tails. Neither stale visible offsets nor stale scan data survive.
    var out = StripVertex(0.0, rank + 1u, 0u, 0u);
    let count = min(min(control[0], settings.capacity), arrayLength(&visible));
    let end = min(min(control[2], input_count[0]), arrayLength(&particles));
    if rank >= count { destination[rank] = out; return; }
    let current = visible[rank];
    if current < control[1] || current >= end { destination[rank] = out; return; }
    let b = particles[current];
    if !valid_particle(b) { destination[rank] = out; return; }
    out.valid = 1u;
    if rank == 0u { destination[rank] = out; return; }
    let previous = visible[rank - 1u];
    if previous < control[1] || previous >= end { destination[rank] = out; return; }
    let a = particles[previous];
    if !valid_particle(a) || a.emitter_id != b.emitter_id
        || a.ribbon_id != b.ribbon_id || !gap_allowed(a, b) {
        destination[rank] = out; return;
    }
    let delta = b.center_radius.xyz - a.center_radius.xyz;
    let magnitude = max(max(abs(delta.x), abs(delta.y)), abs(delta.z));
    if !finite(magnitude) || magnitude == 0.0 { destination[rank] = out; return; }
    // Scale before squaring: XYZ distance must not overflow length(vec3).
    let distance = magnitude * length(delta / magnitude);
    if !finite(distance) || ((settings.flags & 1u) != 0u && distance > settings.max_length) {
        destination[rank] = out; return;
    }
    // Extremely large finite authoring saturates UVs instead of creating
    // infinity/NaN varyings. Normal world-space lengths retain f32 precision.
    if settings.uv_scale <= 1.0 {
        out.u = min(distance * settings.uv_scale, 1e30);
    } else {
        out.u = min(min(distance, 1e30 / settings.uv_scale) * settings.uv_scale, 1e30);
    }
    out.head = 0u;
    out.edge_valid = 1u;
    destination[rank] = out;
}

@compute @workgroup_size(64)
fn strip_scan(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rank = gid.x;
    if rank >= arrayLength(&destination) { return; }
    var out = source[rank];
    if rank >= step.offset {
        let left = source[rank - step.offset];
        // A head anywhere inside the right interval resets the prefix. The
        // head rank also prevents a multi-segment instance crossing a break.
        if out.head == 0u { out.u = min(left.u + out.u, 1e30); }
        out.head = max(left.head, out.head);
    }
    destination[rank] = out;
}
