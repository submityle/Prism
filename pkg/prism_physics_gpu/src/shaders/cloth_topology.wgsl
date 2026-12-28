// Cloth topology rebuild — the resident twin of `cpu_rebuild_topology`.
//
// One rebuild advances the cloth from generation N to N+1: torn edges and edges
// naming a particle that is no longer alive are removed, the survivors are
// compacted, split duplicates are appended after them, and the remaining
// appended constraints are remapped onto the new slots. Every table is visited
// over its *table* capacity (the authored capacity plus the record headroom), so
// a rebuild that grew the live region past the authored capacity still sees its
// own duplicates on the next pass.
//
// Rejection is wholesale and copy-on-abort. The `validate_*` passes decide
// before any table is written whether the records can be honoured; the mutating
// passes early-return when the rejection slot is set, and `commit` then copies
// the previous generation forward verbatim so the host may still flip its front
// buffer without publishing a partial mutation. A rejected rebuild therefore
// leaves both table generations byte-identical and reports the reason in the
// counters.
//
// The `version` counter is HOST-written: a device-side rejection is only
// observable by reading the counters back, so a device-written epoch would let
// host and device disagree about which generation is current. The host bumps the
// epoch before the submit, and the device never touches that slot.

const COUNT_LIVE_VERTICES: u32 = 0u;
const COUNT_LIVE_EDGES: u32 = 1u;
const COUNT_DROPPED_EDGES: u32 = 2u;
const COUNT_SPLITS: u32 = 3u;
const COUNT_APPENDS: u32 = 4u;
const COUNT_VERSION: u32 = 5u;
const COUNT_REJECT_REASON: u32 = 6u;
const COUNT_REJECT_DETAIL: u32 = 7u;

// Rejection codes; must match `RejectReason::code` in `tearing::mod`.
const REJECT_SPLIT_SOURCE_DEAD: u32 = 1u;
const REJECT_APPEND_ENDPOINT_DEAD: u32 = 2u;
const REJECT_VERTEX_CAPACITY: u32 = 3u;
const REJECT_EDGE_CAPACITY: u32 = 4u;
const REJECT_TEAR_FLAGS_TOO_SHORT: u32 = 5u;

// A rejection is one 32-bit word: reason in the high byte, record index below.
// The word is accumulated with `atomicMax`, so several violating records resolve
// deterministically to the highest reason code and, within one reason, to the
// highest record index. The CPU twin accumulates the same way.
const REJECT_RECORD_MASK: u32 = 0x00ffffffu;

const SPLIT_BASE: u32 = 0x80000000u;
const DEAD: u32 = 0xffffffffu;
const EPS_REST: f32 = 1.0e-9;

struct Params {
    vertex_table_capacity: u32,
    edge_table_capacity: u32,
    split_count: u32,
    append_count: u32,
    tear_flag_capacity: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

// Mirrors `TopologyVertex`: 48 bytes, stride 48.
struct Vertex {
    position: vec3<f32>,
    inverse_mass: f32,
    velocity: vec3<f32>,
    damage: f32,
    root: u32,
    _pad: array<u32, 3>,
};

// Mirrors `TopologyEdge`: 20 bytes, stride 20. A break is encoded by the
// constraint's absence, so there is no flag word.
struct Edge {
    a: u32,
    b: u32,
    rest_length: f32,
    compliance: f32,
    damage: f32,
};

// Mirrors `TopologySplit`: 16 bytes. `root` is the duplicate's own stable
// identity; inheriting the source's root would make two live particles share a
// name.
struct Split {
    source: u32,
    root: u32,
    _pad0: u32,
    _pad1: u32,
};

// Mirrors `TopologyAppend`: 16 bytes. An endpoint below `SPLIT_BASE` names a
// current particle slot; above it, the ordinal of a split duplicate.
struct Append {
    a: u32,
    b: u32,
    rest_length: f32,
    compliance: f32,
};

// Group 0 is the per-generation pair of tables plus its counters.
// The counter block. Atomic because several lanes tally into it (dropped
// constraints, the rejection word), and one declaration cannot be both plain and
// atomic, so every access goes through `count_load` / `count_store`.
@group(0) @binding(0) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read> vertices_in: array<Vertex>;
@group(0) @binding(2) var<storage, read> edges_in: array<Edge>;
@group(0) @binding(3) var<storage, read_write> vertices_out: array<Vertex>;
@group(0) @binding(4) var<storage, read_write> edges_out: array<Edge>;
// Survivor flags, one per edge table slot: this generation's gather predicate.
@group(0) @binding(5) var<storage, read_write> edge_keep: array<u32>;
// Liveness marks, one per vertex table slot. Written by several lanes, so they
// are atomics; the buffer is cleared host-side before the pass.
@group(0) @binding(6) var<storage, read_write> vertex_mark: array<atomic<u32>>;

// Destination offsets: the exclusive scans of the two flag tables.
@group(1) @binding(0) var<storage, read_write> edge_offsets: array<u32>;
@group(1) @binding(1) var<storage, read_write> vertex_offsets: array<u32>;
@group(1) @binding(2) var<storage, read> edge_total: array<u32>;
@group(1) @binding(3) var<storage, read> vertex_total: array<u32>;
// Old slot -> new slot, or `DEAD` when the slot does not survive.
@group(1) @binding(4) var<storage, read_write> vertex_forward: array<u32>;
@group(1) @binding(5) var<storage, read_write> edge_forward: array<u32>;

// Group 2 is the per-rebuild input: the parameters, the tear flags, and the
// records this rebuild applies.
@group(2) @binding(0) var<uniform> params: Params;
@group(2) @binding(1) var<storage, read> tear_flags: array<u32>;
@group(2) @binding(2) var<storage, read> splits: array<Split>;
@group(2) @binding(3) var<storage, read> appends: array<Append>;

fn count_load(slot: u32) -> u32 {
    return atomicLoad(&counts[slot]);
}

fn count_store(slot: u32, value: u32) {
    atomicStore(&counts[slot], value);
}

fn reject(reason: u32, record: u32) {
    atomicMax(&counts[COUNT_REJECT_REASON], (reason << 24u) | min(record, REJECT_RECORD_MASK));
}

fn rejected() -> bool {
    return count_load(COUNT_REJECT_REASON) != 0u;
}

fn remap(endpoint: u32) -> u32 {
    if endpoint >= SPLIT_BASE {
        // Admission proved the ordinal names a duplicate of this rebuild.
        return vertex_total[0] + (endpoint - SPLIT_BASE);
    }
    // Admission proved the slot is alive in the current generation, and the
    // marks below keep every such slot, so the forward map is never `DEAD`.
    return vertex_forward[endpoint];
}

// Pass 1: refuse records that name a slot the current generation does not have,
// and refuse a tear-flag buffer that does not cover every live edge (the host
// cannot know the live edge count without a readback, so this is device-side by
// necessity).
@compute @workgroup_size(64)
fn validate_records(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = gid.x;
    if lane == 0u && params.tear_flag_capacity < count_load(COUNT_LIVE_EDGES) {
        reject(REJECT_TEAR_FLAGS_TOO_SHORT, 0u);
    }
    let live_vertices = count_load(COUNT_LIVE_VERTICES);
    if lane < params.split_count {
        if splits[lane].source >= live_vertices {
            reject(REJECT_SPLIT_SOURCE_DEAD, lane);
        }
    }
    if lane < params.append_count {
        let append = appends[lane];
        if append.a < SPLIT_BASE && append.a >= live_vertices {
            reject(REJECT_APPEND_ENDPOINT_DEAD, lane);
        }
        if append.b < SPLIT_BASE && append.b >= live_vertices {
            reject(REJECT_APPEND_ENDPOINT_DEAD, lane);
        }
    }
}

// Pass 2: the survivor flag per edge table slot.
@compute @workgroup_size(64)
fn edge_mark(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.edge_table_capacity {
        return;
    }
    edge_keep[i] = 0u;
    if i >= count_load(COUNT_LIVE_EDGES) {
        return;
    }
    // A torn edge is an expected removal, not a defect, so it is not counted as
    // dropped: the tear pass chose it.
    if tear_flags[i] != 0u {
        return;
    }
    let edge = edges_in[i];
    let live_vertices = count_load(COUNT_LIVE_VERTICES);
    if edge.a >= live_vertices || edge.b >= live_vertices || edge.a == edge.b
        || edge.rest_length <= EPS_REST {
        atomicAdd(&counts[COUNT_DROPPED_EDGES], 1u);
        return;
    }
    edge_keep[i] = 1u;
}

// Pass 3: a particle survives when a surviving edge or an appended constraint
// names it. The appended case is what keeps a real append endpoint from being
// compacted away underneath the edge being appended.
@compute @workgroup_size(64)
fn mark_vertices(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i < count_load(COUNT_LIVE_EDGES) && edge_keep[i] != 0u {
        let edge = edges_in[i];
        atomicOr(&vertex_mark[edge.a], 1u);
        atomicOr(&vertex_mark[edge.b], 1u);
    }
    if i < params.append_count {
        let append = appends[i];
        // Only real endpoints name a current particle; a duplicate ordinal is a
        // slot this rebuild creates, so there is nothing to mark for it.
        if append.a < SPLIT_BASE {
            atomicOr(&vertex_mark[append.a], 1u);
        }
        if append.b < SPLIT_BASE {
            atomicOr(&vertex_mark[append.b], 1u);
        }
    }
}

// Pass 4 (after both scans): refuse a rebuild whose compacted survivors plus the
// fresh records would not fit the table capacity.
@compute @workgroup_size(1)
fn validate_capacity() {
    if vertex_total[0] + params.split_count > params.vertex_table_capacity {
        reject(REJECT_VERTEX_CAPACITY, 0u);
    }
    if edge_total[0] + params.append_count > params.edge_table_capacity {
        reject(REJECT_EDGE_CAPACITY, 0u);
    }
}

// Pass 5: gather the live particles and publish the particle forward map.
@compute @workgroup_size(64)
fn vertex_compact(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.vertex_table_capacity {
        return;
    }
    if rejected() {
        return;
    }
    if atomicLoad(&vertex_mark[i]) == 0u {
        vertex_forward[i] = DEAD;
        return;
    }
    let dst = vertex_offsets[i];
    vertex_forward[i] = dst;
    vertices_out[dst] = vertices_in[i];
}

// Pass 6: split duplicates land after the survivors, in application order, each
// with its own root.
@compute @workgroup_size(64)
fn split_copy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x;
    if s >= params.split_count {
        return;
    }
    if rejected() {
        return;
    }
    let source = splits[s].source;
    var duplicate = vertices_in[source];
    duplicate.root = splits[s].root;
    vertices_out[vertex_total[0] + s] = duplicate;
}

// Pass 7: gather the surviving edges, remapping both endpoints.
@compute @workgroup_size(64)
fn edge_compact(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.edge_table_capacity {
        return;
    }
    if rejected() {
        return;
    }
    if edge_keep[i] == 0u {
        edge_forward[i] = DEAD;
        return;
    }
    let dst = edge_offsets[i];
    edge_forward[i] = dst;
    let edge = edges_in[i];
    edges_out[dst] = Edge(
        vertex_forward[edge.a],
        vertex_forward[edge.b],
        edge.rest_length,
        edge.compliance,
        edge.damage,
    );
}

// Pass 8: the appended constraints land after the survivors.
@compute @workgroup_size(64)
fn edge_append(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if j >= params.append_count {
        return;
    }
    if rejected() {
        return;
    }
    let append = appends[j];
    edges_out[edge_total[0] + j] = Edge(
        remap(append.a),
        remap(append.b),
        append.rest_length,
        append.compliance,
        0.0,
    );
}

// Pass 9: publish. On a rejection the previous generation is copied forward so
// both sets stay identical; the attempt itself added nothing, so the per-rebuild
// tallies are zeroed and the packed rejection is unpacked into reason/detail.
@compute @workgroup_size(64)
fn commit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if rejected() {
        if i < params.vertex_table_capacity {
            vertices_out[i] = vertices_in[i];
        }
        if i < params.edge_table_capacity {
            edges_out[i] = edges_in[i];
        }
        if i == 0u {
            count_store(COUNT_DROPPED_EDGES, 0u);
            let packed = count_load(COUNT_REJECT_REASON);
            count_store(COUNT_REJECT_REASON, packed >> 24u);
            count_store(COUNT_REJECT_DETAIL, packed & REJECT_RECORD_MASK);
        }
        return;
    }
    if i == 0u {
        count_store(COUNT_LIVE_VERTICES, vertex_total[0] + params.split_count);
        count_store(COUNT_LIVE_EDGES, edge_total[0] + params.append_count);
        count_store(COUNT_SPLITS, params.split_count);
        count_store(COUNT_APPENDS, params.append_count);
    }
}
