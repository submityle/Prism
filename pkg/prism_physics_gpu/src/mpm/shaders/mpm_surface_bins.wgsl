// Sparse sort-based spatial bins. Equal keys retain original particle order.
// Queries merge occupied runs by particle ID, not by bucket traversal order,
// preserving the serial sampler's accumulation sequence across bucket faces.
struct BinParams { origin_width: vec4<f32>, dims_particles: vec4<u32> }
struct SurfaceParams {
    origin_dx: vec4<f32>, dims_particles: vec4<u32>, sizes: vec4<u32>, kernel: vec4<f32>,
}
@group(0) @binding(0) var<uniform> bins: BinParams;
@group(0) @binding(1) var<uniform> surface: SurfaceParams;
@group(0) @binding(2) var<storage, read> particles: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> keys: array<u32>;
@group(0) @binding(4) var<storage, read_write> indices: array<u32>;
@group(0) @binding(5) var<storage, read_write> field: array<f32>;
@group(0) @binding(6) var<storage, read_write> status: atomic<u32>;

const INVALID_KEY = 0xffffffffu;
const MAX_NEIGHBORS = 125u;
fn finite(v: f32) -> bool { return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u; }
fn key_for(c: vec3<u32>) -> u32 {
    return c.x + bins.dims_particles.x * (c.y + bins.dims_particles.y * c.z);
}

@compute @workgroup_size(64)
fn surface_bin_keys(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= bins.dims_particles.w { return; }
    indices[i] = i;
    keys[i] = INVALID_KEY;
    let p = particles[i].xyz;
    // Validate ALL particles, even those far outside the mesh domain.
    if !finite(p.x) || !finite(p.y) || !finite(p.z) {
        atomicOr(&status, 1u);
        return;
    }
    let q = floor((p - bins.origin_width.xyz) / bins.origin_width.w);
    // A finite distant position may overflow the subtraction/division. It is
    // outside the halo, not an invalid source particle. Test before any cast;
    // never clamp distant particles into a boundary bin.
    if !finite(q.x) || !finite(q.y) || !finite(q.z) { return; }
    if any(q < vec3(-2.0)) || any(q >= vec3<f32>(bins.dims_particles.xyz) - vec3(2.0)) {
        return;
    }
    keys[i] = key_for(vec3<u32>(q + vec3(2.0)));
}

fn lower_bound(key: u32) -> u32 {
    var lo = 0u;
    var hi = bins.dims_particles.w;
    while lo < hi {
        let mid = lo + (hi - lo) / 2u;
        if keys[mid] < key { lo = mid + 1u; } else { hi = mid; }
    }
    return lo;
}

@compute @workgroup_size(64)
fn sample_binned_field(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= surface.sizes.x { return; }
    if atomicLoad(&status) != 0u { field[id.x] = 0.0; return; }
    let dims = surface.dims_particles.xyz;
    let coord = vec3(id.x % dims.x, (id.x / dims.x) % dims.y, id.x / (dims.x * dims.y));
    let p = surface.origin_dx.xyz + surface.origin_dx.w * vec3<f32>(coord);
    let center = vec3<i32>(floor((p - bins.origin_width.xyz) / bins.origin_width.w)) + vec3(2);
    let low = max(center - vec3(2), vec3(0));
    let high = min(center + vec3(2), vec3<i32>(bins.dims_particles.xyz) - vec3(1));
    // Heap entries are [cursor, end) in one sorted bin. Its priority is the
    // original particle ID at cursor. Bin runs are disjoint and individually
    // ID-sorted, so a min-heap merge visits every candidate once, in ID order.
    var heap: array<vec2<u32>, 125>;
    var size = 0u;
    for (var z = low.z; z <= high.z; z++) {
        for (var y = low.y; y <= high.y; y++) {
            for (var x = low.x; x <= high.x; x++) {
                let key = key_for(vec3<u32>(vec3(x,y,z)));
                let start = lower_bound(key);
                let end = lower_bound(key + 1u);
                if start == end { continue; }
                let run = vec2(start, end);
                let particle_id = indices[start];
                var at = size;
                size++;
                while at > 0u {
                    let parent = (at - 1u) / 2u;
                    if indices[heap[parent].x] < particle_id { break; }
                    heap[at] = heap[parent];
                    at = parent;
                }
                heap[at] = run;
            }
        }
    }
    var density = 0.0;
    while size > 0u {
        var run = heap[0];
        let particle = particles[indices[run.x]].xyz;
        let delta = p - particle;
        if !any(abs(delta) >= vec3(surface.kernel.x)) {
            let q = delta / surface.kernel.x;
            let weight = max(0.0, 1.0 - dot(q,q));
            density += weight * weight * weight;
        }
        run.x++;
        if run.x == run.y {
            size--;
            if size == 0u { break; }
            run = heap[size];
        }
        var at = 0u;
        while at * 2u + 1u < size {
            var child = at * 2u + 1u;
            if child + 1u < size && indices[heap[child + 1u].x] < indices[heap[child].x] {
                child++;
            }
            if indices[run.x] < indices[heap[child].x] { break; }
            heap[at] = heap[child];
            at = child;
        }
        heap[at] = run;
    }
    if !finite(density) { atomicOr(&status, 1u); density = 0.0; }
    field[id.x] = density;
}
