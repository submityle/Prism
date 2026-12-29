struct Particle {
    position_age: vec4<f32>,
    velocity_lifetime: vec4<f32>,
    radius: f32,
    alive: u32,
    particle_id: u32,
    emitter_id: u32,
    ribbon_id: u32,
    birth_lo: u32,
    birth_hi: u32,
    topology_flags: u32,
};

struct EventRecord {
    payload: vec4<f32>,
    kind: u32,
    particle_index: u32,
    pad0: u32,
    pad1: u32,
};

struct ParticleRenderInput {
    center_radius: vec4<f32>,
    depth: f32,
    particle_index: u32,
    flags: u32,
    emitter_id: u32,
    ribbon_id: u32,
    birth_lo: u32,
    birth_hi: u32,
    topology_flags: u32,
};

struct EmitterRoute {
    active_start: u32,
    particle_count: atomic<u32>,
    emitter_id: u32,
    route_index: u32,
};

struct RouteTable {
    active_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    routes: array<EmitterRoute>,
};

@group(0) @binding(0) var<storage, read> particles: array<Particle>;
@group(0) @binding(1) var<storage, read> active_indices: array<u32>;
@group(0) @binding(2) var<storage, read> compact_events: array<EventRecord>;
@group(0) @binding(3) var<storage, read> control: array<u32>;
@group(0) @binding(4) var<storage, read_write> event_flags: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> renderer_inputs: array<ParticleRenderInput>;
@group(0) @binding(6) var<storage, read_write> validation: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> emitter_routes: RouteTable;
@group(0) @binding(8) var<storage, read_write> renderer_input_count: array<atomic<u32>>;
// [0,C): per-route scatter cursors; [C,3C): sorted (emitter_id, route_index)
// lookup; [3C,...): capacity-sized hierarchical scan levels. Atomic cursor
// reservations make physical order within each packed route unspecified; the
// output particle_index remains the simulation-pool identity, not birth order.
@group(0) @binding(9) var<storage, read_write> route_scratch: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read_write> active_route_indices: array<u32>;

const INVALID_LIFETIME: u32 = 1u;
const EVENT_PRESENT: u32 = 2u;
const NO_ROUTE: u32 = 0xffffffffu;
var<workgroup> scan_values: array<u32, 64>;

fn finite1(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

fn lifetime_valid(particle: Particle) -> bool {
    let age = particle.position_age.w;
    let lifetime = particle.velocity_lifetime.w;
    return particle.alive != 0u
        && finite1(age)
        && age >= 0.0
        && finite1(lifetime)
        && lifetime >= 0.0
        && (lifetime == 0.0 || age < lifetime);
}

fn route_count() -> u32 {
    return min(emitter_routes.active_count, arrayLength(&emitter_routes.routes));
}

fn active_count() -> u32 {
    return min(control[2], min(arrayLength(&active_indices), arrayLength(&active_route_indices)));
}

fn find_route(emitter_id: u32) -> u32 {
    var low = 0u;
    var high = route_count();
    let base = arrayLength(&active_route_indices);
    loop {
        if (low >= high) { break; }
        let middle = low + (high - low) / 2u;
        let candidate = atomicLoad(&route_scratch[base + middle * 2u]);
        if (candidate < emitter_id) { low = middle + 1u; }
        else { high = middle; }
    }
    if (low < route_count() && atomicLoad(&route_scratch[base + low * 2u]) == emitter_id) {
        return atomicLoad(&route_scratch[base + low * 2u + 1u]);
    }
    return NO_ROUTE;
}

fn record_diagnostic(counter: u32, amount: u32) {
    var previous = atomicLoad(&validation[counter]);
    loop {
        let next = previous + min(amount, 0xffffffffu - previous);
        let result = atomicCompareExchangeWeak(&validation[counter], previous, next);
        if (result.exchanged) { break; }
        previous = result.old_value;
    }
}

@compute @workgroup_size(64)
fn clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index < arrayLength(&event_flags)) {
        atomicStore(&event_flags[index], 0u);
        renderer_inputs[index] = ParticleRenderInput(vec4<f32>(0.0), 0.0, 0u, INVALID_LIFETIME, 0u, 0u, 0u, 0u, 0u);
        emitter_routes.routes[index].active_start = 0u;
        atomicStore(&emitter_routes.routes[index].particle_count, 0u);
        atomicStore(&route_scratch[index], 0u);
    }
    if (index < 4u) {
        atomicStore(&validation[index], 0u);
    }
    if (index == 0u) {
        atomicStore(&renderer_input_count[0], 0u);
    }
}

@compute @workgroup_size(64)
fn mark_events(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    let channel_capacity = arrayLength(&compact_events) / 4u;
    let kind = index / channel_capacity;
    let local = index % channel_capacity;
    // Compaction uses four fixed-capacity channels, not a dense prefix.
    // On source overflow the per-kind counts overstate the compacted lengths.
    // Suppress flags in that case rather than reading stale channel tails.
    if (kind >= 4u || control[7] != 0u) {
        return;
    }
    if (local >= min(control[3u + kind], channel_capacity)) {
        return;
    }
    let event = compact_events[index];
    if (event.kind < 4u && event.particle_index < arrayLength(&event_flags)) {
        atomicOr(&event_flags[event.particle_index], EVENT_PRESENT);
    }
}

@compute @workgroup_size(64)
fn count_routes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index == 0u) {
        record_diagnostic(2u, control[2] - active_count());
        record_diagnostic(3u, control[7]);
    }
    if (index >= arrayLength(&active_route_indices)) {
        return;
    }
    active_route_indices[index] = NO_ROUTE;
    if (index >= active_count()) {
        return;
    }
    let pool_index = active_indices[index];
    if (pool_index >= arrayLength(&particles)) {
        record_diagnostic(0u, 1u);
        return;
    }
    let particle = particles[pool_index];
    if (!lifetime_valid(particle)
        || !finite1(particle.position_age.x) || !finite1(particle.position_age.y)
        || !finite1(particle.position_age.z) || !finite1(particle.radius)) {
        record_diagnostic(0u, 1u);
        return;
    }
    let route = find_route(particle.emitter_id);
    if (route == NO_ROUTE || route >= route_count()) {
        record_diagnostic(1u, 1u);
        return;
    }
    active_route_indices[index] = route;
    atomicAdd(&emitter_routes.routes[route].particle_count, 1u);
}

// Workgroup inclusive scan; every lane participates, including the padded tail.
fn inclusive_scan(value: u32, lane: u32) -> u32 {
    scan_values[lane] = value;
    workgroupBarrier();
    for (var offset = 1u; offset < 64u; offset *= 2u) {
        var preceding = 0u;
        if (lane >= offset) { preceding = scan_values[lane - offset]; }
        workgroupBarrier();
        scan_values[lane] += preceding;
        workgroupBarrier();
    }
    return scan_values[lane];
}

fn ceil_groups(count: u32) -> u32 {
    return count / 64u + select(0u, 1u, count % 64u != 0u);
}

fn scan_offset(level: u32) -> u32 {
    var count = arrayLength(&active_route_indices);
    var offset = count * 3u;
    for (var current = 0u; current < level; current += 1u) {
        count = ceil_groups(count);
        offset += count;
    }
    return offset;
}

fn scan_count(level: u32) -> u32 {
    var count = route_count();
    for (var current = 0u; current <= level; current += 1u) {
        count = ceil_groups(count);
    }
    return count;
}

@compute @workgroup_size(64)
fn prefix_routes(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let index = group.x * 64u + lane;
    let count = route_count();
    var value = 0u;
    if (index < count) { value = atomicLoad(&emitter_routes.routes[index].particle_count); }
    let inclusive = inclusive_scan(value, lane);
    if (index < count) { emitter_routes.routes[index].active_start = inclusive - value; }
    if (lane == 63u) {
        if (count > 64u) { atomicStore(&route_scratch[scan_offset(0u) + group.x], inclusive); }
        else { atomicStore(&renderer_input_count[0], inclusive); }
    }
}

fn scan_sums(level: u32, group: u32, lane: u32) {
    let index = group * 64u + lane;
    let count = scan_count(level);
    let base = scan_offset(level);
    var value = 0u;
    if (index < count) { value = atomicLoad(&route_scratch[base + index]); }
    let inclusive = inclusive_scan(value, lane);
    if (index < count) { atomicStore(&route_scratch[base + index], inclusive - value); }
    if (lane == 63u) {
        if (count > 64u) { atomicStore(&route_scratch[scan_offset(level + 1u) + group], inclusive); }
        else { atomicStore(&renderer_input_count[0], inclusive); }
    }
}

fn add_offsets(level: u32, index: u32) {
    if (index >= scan_count(level)) { return; }
    let base = scan_offset(level);
    let parent = atomicLoad(&route_scratch[scan_offset(level + 1u) + index / 64u]);
    atomicAdd(&route_scratch[base + index], parent);
}

@compute @workgroup_size(64)
fn finalize_routes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index < route_count() && route_count() > 64u) {
        emitter_routes.routes[index].active_start += atomicLoad(&route_scratch[scan_offset(0u) + index / 64u]);
    }
}

@compute @workgroup_size(64)
fn scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= active_count()) { return; }
    let route = active_route_indices[index];
    if (route == NO_ROUTE || route >= route_count()) { return; }
    let pool_index = active_indices[index];
    if (pool_index >= arrayLength(&particles)) { return; }
    let particle = particles[pool_index];
    if (particle.emitter_id != emitter_routes.routes[route].emitter_id) { return; }
    let cursor = atomicAdd(&route_scratch[route], 1u);
    let start = emitter_routes.routes[route].active_start;
    let count = atomicLoad(&emitter_routes.routes[route].particle_count);
    let capacity = arrayLength(&renderer_inputs);
    if (cursor >= count || start >= capacity || cursor >= capacity - start) { return; }
    let output_index = start + cursor;
    renderer_inputs[output_index] = ParticleRenderInput(
        vec4<f32>(particle.position_age.xyz, max(particle.radius, 0.0)),
        particle.position_age.z,
        pool_index,
        atomicLoad(&event_flags[pool_index]),
        particle.emitter_id,
        particle.ribbon_id,
        particle.birth_lo,
        particle.birth_hi,
        particle.topology_flags,
    );
}
