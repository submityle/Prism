// Device-resident rigid-body stepping pipeline: the kernels that advance a
// resident body set one fixed time step without a host round-trip.
//
// One frame is one command encoder: broad phase over the resident `LBVH`,
// narrow phase, per-frame contact/body incidence, then a substepped temporal
// Gauss-Seidel (TGS) contact solve and integration. Every work-item count that
// is not a build-time constant reaches its dispatch through an indirect
// argument block built on device, so the host never learns an intermediate size.
//
// # Determinism
//
// The solve is a *Jacobi* projection rather than the sequential Gauss-Seidel
// sweep the CPU reference uses: an iteration is one pass that reads velocities
// and writes only its own per-contact applied impulse, followed by a gather pass
// that sums a body's incident impulses in a fixed order. That order is the
// packed `(pair, point)` ascending order the incidence table carries, so every
// body's velocity update is a deterministic sum of identical terms regardless of
// thread scheduling. Pair slots are assigned by owner-leaf order and traversal
// order, never by atomic arrival.
//
// # Sleeping
//
// A sleeping body is solved as immovable: its inverse mass and inverse inertia
// are treated as zero by every solver pass. A body woken by a contact with an
// awake dynamic body is flagged in the narrow phase, applied before the
// substeps, and takes part fully in the same frame.
//
// Provenance: TGS contact stepping follows Macklin et al., "Small Steps in
// Physics Simulation" (2020) and the soft-constraint formulation of Macklin et
// al., "XPBD" (2016); the stackless BVH traversal is Hapala et al. (2011) over
// the linear BVH of Karras (2012). No Unreal Engine source or derived code.

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const NO_PARENT: u32 = 0xffffffffu;
const MAX_POINTS: u32 = 4u;

const SHAPE_SPHERE: u32 = 0u;
const SHAPE_BOX: u32 = 1u;
const SHAPE_HALFSPACE: u32 = 2u;

const FLAG_DYNAMIC: u32 = 1u;
const FLAG_ASLEEP: u32 = 2u;
const FLAG_WAKE: u32 = 4u;

const COUNTER_PAIRS: u32 = 0u;
const COUNTER_OVERFLOW: u32 = 1u;
const COUNTER_UNSUPPORTED: u32 = 2u;
const COUNTER_POINTS: u32 = 3u;
const COUNTER_WARM_ADOPTED: u32 = 4u;
// Set by `motion_probe` when any body's pose changed this frame. `build_motion_args`
// reads it before `reset_scratch` clears it: a frame that starts with the flag
// clear executes no broad-phase workgroups at all.
const COUNTER_MOVED: u32 = 5u;
// Set (to one) by `reset_scratch` for a frame whose broad phase was gated off.
const COUNTER_SKIPPED: u32 = 6u;

const OVERFLOW_PAIR_CAPACITY: u32 = 1u;
const OVERFLOW_INCIDENCE_CAPACITY: u32 = 2u;

const EPSILON: f32 = 1.1920929e-7;
const MAX_RECOVERY_SPEED: f32 = 3.0;

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

struct Params {
    // xyz gravity, w frame time step.
    gravity: vec4<f32>,
    // x linear velocity scale, y angular velocity scale, z substep, w 1/substep.
    damping: vec4<f32>,
    // x bias rate, y mass scale, z impulse scale, w slop.
    soft: vec4<f32>,
    // x body count, y body capacity, z pair capacity, w leaf count.
    counts: vec4<u32>,
    // x internal node count, y root node, z substeps, w relax iterations.
    tree: vec4<u32>,
    // x restitution threshold, y sleep linear velocity squared, z sleep angular
    // velocity squared, w sleep time.
    misc: vec4<f32>,
    // x incidence capacity, yzw reserved.
    limits: vec4<u32>,
};

struct Body {
    // xyz position, w quiet timer (seconds).
    pos: vec4<f32>,
    // Orientation quaternion, xyzw.
    rot: vec4<f32>,
    // xyz linear velocity.
    lin: vec4<f32>,
    // xyz angular velocity.
    ang: vec4<f32>,
    // Body-frame inverse inertia diagonal, xyz.
    inv_inertia: vec4<f32>,
    // Sphere: (radius, 0, 0, 0). Box: half extents xyz. Halfspace: unit world
    // plane normal xyz and plane offset in w (solid is `dot(x, n) <= w`).
    shape: vec4<f32>,
    // Frame-start position (substep linearisation reference).
    pos0: vec4<f32>,
    // Frame-start orientation.
    rot0: vec4<f32>,
    // x inverse mass, y friction, z restitution, w unused.
    material: vec4<f32>,
    // x flags, y shape kind, z unused, w unused.
    flags: vec4<u32>,
};

struct ManifoldPoint {
    // Contact anchor in body a's frame.
    local_a: vec4<f32>,
    // Contact anchor in body b's frame.
    local_b: vec4<f32>,
    // x normal impulse accumulator, y first tangent, z second tangent.
    impulse: vec4<f32>,
    // x base separation at frame start, y live separation, z penetration, w
    // unused.
    sep: vec4<f32>,
};

struct Manifold {
    // x body a, y body b, z point count, w flags.
    ab: vec4<u32>,
    // Unit contact normal, pointing from b toward a.
    normal: vec4<f32>,
    // x friction, y restitution, z approach speed at frame start.
    material: vec4<f32>,
    points: array<ManifoldPoint, 4>,
};

struct Impulse {
    // World impulse applied to body a (body b receives the negation).
    p: vec4<f32>,
    // Contact arm on body a crossed with the impulse.
    torque_a: vec4<f32>,
    // Contact arm on body b crossed with the impulse.
    torque_b: vec4<f32>,
};

// ---------------------------------------------------------------------------
// Bindings, group 0: simulation core
// ---------------------------------------------------------------------------

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> wake_flags: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> pairs_a: array<u32>;
@group(0) @binding(5) var<storage, read_write> pairs_b: array<u32>;
@group(0) @binding(6) var<storage, read_write> manifolds: array<Manifold>;
@group(0) @binding(7) var<storage, read> manifolds_prev: array<Manifold>;
@group(0) @binding(8) var<storage, read_write> impulses: array<Impulse>;

// ---------------------------------------------------------------------------
// Bindings, group 1: resident BVH
// ---------------------------------------------------------------------------

@group(1) @binding(0) var<storage, read_write> aabb_min: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read_write> aabb_max: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read> left_child: array<u32>;
@group(1) @binding(3) var<storage, read> right_child: array<u32>;
@group(1) @binding(4) var<storage, read> parent: array<u32>;
@group(1) @binding(5) var<storage, read> node_min_enc: array<u32>;
@group(1) @binding(6) var<storage, read> node_max_enc: array<u32>;
@group(1) @binding(7) var<storage, read> sorted_indices: array<u32>;

// ---------------------------------------------------------------------------
// Bindings, group 2: per-frame histograms and incidence
// ---------------------------------------------------------------------------

@group(2) @binding(0) var<storage, read_write> leaf_counts: array<u32>;
// Per-body incidence cursor/offsets: written atomically by the counting pass,
// replaced in place by the scan (bound as a plain `array<u32>` there), then read
// back atomically by the fill, sort, and gather passes.
@group(2) @binding(1) var<storage, read_write> body_counts: array<atomic<u32>>;
// Per-body fill cursors.
@group(2) @binding(2) var<storage, read_write> body_tails: array<atomic<u32>>;
@group(2) @binding(3) var<storage, read_write> incidence: array<u32>;

// ---------------------------------------------------------------------------
// Quaternion and body helpers
// ---------------------------------------------------------------------------

fn q_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y + a.y * b.w + a.z * b.x - a.x * b.z,
        a.w * b.z + a.z * b.w + a.x * b.y - a.y * b.x,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    );
}

// Rotates `v` by the unit quaternion `q`.
fn q_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let u = q.xyz;
    let s = q.w;
    return 2.0 * dot(u, v) * u + (s * s - dot(u, u)) * v + 2.0 * s * cross(u, v);
}

fn q_normalize(q: vec4<f32>) -> vec4<f32> {
    let len = length(q);
    if (len <= EPSILON) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    return q / len;
}

fn q_conj(q: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(-q.xyz, q.w);
}

// Whether a body is immovable for this step: static (zero inverse mass) or
// asleep. Every solver and integration pass consults this, so a sleeping stack
// is exactly as inert as the ground it rests on.
fn frozen(body: Body) -> bool {
    return (body.flags.x & FLAG_ASLEEP) != 0u || body.material.x <= 0.0;
}

fn inv_mass_of(body: Body) -> f32 {
    if (frozen(body)) {
        return 0.0;
    }
    return body.material.x;
}

// Applies the body's world inverse inertia tensor: `R diag(inv) R^T v`.
fn inv_inertia_apply(body: Body, v: vec3<f32>) -> vec3<f32> {
    if (frozen(body)) {
        return vec3<f32>(0.0);
    }
    let local = q_rot(q_conj(body.rot), v);
    return q_rot(body.rot, body.inv_inertia.xyz * local);
}

fn body_movable(body: Body) -> bool {
    return (body.flags.x & FLAG_DYNAMIC) != 0u;
}

// Two contact tangents spanning the plane perpendicular to `n`, matching the
// CPU solver's axes so friction agrees between the two implementations.
struct Tangents {
    t0: vec3<f32>,
    t1: vec3<f32>,
}

fn contact_tangents(n: vec3<f32>) -> Tangents {
    var t = vec3<f32>(0.0, n.z, -n.y);
    if (abs(n.x) >= 0.57735026) {
        t = vec3<f32>(n.y, -n.x, 0.0);
    }
    var t1 = vec3<f32>(1.0, 0.0, 0.0);
    let len = length(t);
    if (len > EPSILON) {
        t1 = t / len;
    }
    var tangents: Tangents;
    tangents.t0 = t1;
    tangents.t1 = cross(n, t1);
    return tangents;
}

fn contact_arm(body: Body, local: vec3<f32>) -> vec3<f32> {
    return q_rot(body.rot, local);
}

fn arm_velocity(body: Body, arm: vec3<f32>) -> vec3<f32> {
    return body.lin.xyz + cross(body.ang.xyz, arm);
}

// ---------------------------------------------------------------------------
// BVH helpers
// ---------------------------------------------------------------------------

fn from_order(u: u32) -> f32 {
    if ((u & 0x80000000u) != 0u) {
        return bitcast<f32>(u & 0x7fffffffu);
    }
    return bitcast<f32>(~u);
}

fn is_leaf(encoded: u32) -> bool {
    return encoded >= params.tree.x;
}

fn leaf_slot(encoded: u32) -> u32 {
    return encoded - params.tree.x;
}

fn node_min(encoded: u32) -> vec3<f32> {
    if (encoded < params.tree.x) {
        let base = encoded * 3u;
        return vec3<f32>(
            from_order(node_min_enc[base + 0u]),
            from_order(node_min_enc[base + 1u]),
            from_order(node_min_enc[base + 2u]),
        );
    }
    let prim = sorted_indices[leaf_slot(encoded)];
    return aabb_min[prim].xyz;
}

fn node_max(encoded: u32) -> vec3<f32> {
    if (encoded < params.tree.x) {
        let base = encoded * 3u;
        return vec3<f32>(
            from_order(node_max_enc[base + 0u]),
            from_order(node_max_enc[base + 1u]),
            from_order(node_max_enc[base + 2u]),
        );
    }
    let prim = sorted_indices[leaf_slot(encoded)];
    return aabb_max[prim].xyz;
}

fn overlaps(amin: vec3<f32>, amax: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> bool {
    return amin.x <= bmax.x && bmin.x <= amax.x
        && amin.y <= bmax.y && bmin.y <= amax.y
        && amin.z <= bmax.z && bmin.z <= amax.z;
}

// ---------------------------------------------------------------------------
// Frame prologue
// ---------------------------------------------------------------------------

// Clears every per-frame histogram, wake flag, and status counter.
@compute @workgroup_size(64)
fn reset_scratch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i == 0u) {
        // The previous frame's `motion_probe` gates this frame's broad phase: if
        // no body left its frame-start pose, there is no new overlap, so the
        // broad phase, the narrow phase, the incidence build and the solve all
        // collapse. Counting the gate here is purely so a test can tell a gated
        // frame from a frame that legitimately found no pair; the pair counter
        // itself is cleared unconditionally, which is what shrinks every later
        // dispatch to zero workgroups through the indirect argument block.
        if (atomicLoad(&counters[COUNTER_MOVED]) == 0u) {
            atomicStore(&counters[COUNTER_SKIPPED], 1u);
        } else {
            atomicStore(&counters[COUNTER_SKIPPED], 0u);
        }
        atomicStore(&counters[COUNTER_PAIRS], 0u);
        atomicStore(&counters[COUNTER_MOVED], 0u);
        atomicStore(&counters[COUNTER_OVERFLOW], 0u);
        atomicStore(&counters[COUNTER_UNSUPPORTED], 0u);
        atomicStore(&counters[COUNTER_POINTS], 0u);
        atomicStore(&counters[COUNTER_WARM_ADOPTED], 0u);
    }
    if (i < params.counts.w) {
        leaf_counts[i] = 0u;
    }
    if (i < params.counts.y) {
        atomicStore(&body_counts[i], 0u);
        atomicStore(&body_tails[i], 0u);
        atomicStore(&wake_flags[i], 0u);
    }
}

// Snapshots each body's frame-start pose, the reference the substep
// linearisation measures displacement against.
@compute @workgroup_size(64)
fn capture_frame_pose(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.counts.x) {
        return;
    }
    var body = bodies[i];
    body.pos0 = body.pos;
    body.rot0 = body.rot;
    bodies[i] = body;
}

// Applies one substep of gravity and damping to every movable, awake body.
@compute @workgroup_size(64)
fn integrate_velocities(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.counts.x) {
        return;
    }
    var body = bodies[i];
    if (!body_movable(body) || frozen(body)) {
        return;
    }
    let h = params.damping.z;
    body.lin = vec4<f32>((body.lin.xyz + params.gravity.xyz * h) * params.damping.x, 0.0);
    body.ang = vec4<f32>(body.ang.xyz * params.damping.y, 0.0);
    bodies[i] = body;
}

// Integrates one substep of translation and rotation.
@compute @workgroup_size(64)
fn integrate_positions(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.counts.x) {
        return;
    }
    var body = bodies[i];
    if (!body_movable(body) || frozen(body)) {
        return;
    }
    let h = params.damping.z;
    body.pos = vec4<f32>(body.pos.xyz + body.lin.xyz * h, body.pos.w);
    if (body.inv_inertia.x > 0.0 || body.inv_inertia.y > 0.0 || body.inv_inertia.z > 0.0) {
        let omega = vec4<f32>(body.ang.xyz, 0.0);
        body.rot = q_normalize(body.rot + 0.5 * h * q_mul(omega, body.rot));
    }
    bodies[i] = body;
}

// Records whether any body's pose changed since `capture_frame_pose`: the signal
// the next frame's broad phase uses to decide whether it has any work to do.
//
// The quiet-timer lane (`pos.w`) is deliberately excluded: a sleeping body keeps
// its position while its timer changes, so a frame where every body merely ticks
// its timer is exactly the frame whose pair set is still valid. A body that left
// its frame-start pose (including one that rotated by a fraction of an ULP) marks
// the frame dirty, which costs one full broad-phase rebuild but can never lose a
// contact.
@compute @workgroup_size(64)
fn motion_probe(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.counts.x) {
        return;
    }
    let body = bodies[i];
    // Component-wise rather than `vec3<bool>` / `vec4<bool>` comparisons: WGSL
    // logical operators do not lift over vector operands, so the test is spelled
    // out one lane at a time.
    let moved = body.pos.x != body.pos0.x
        || body.pos.y != body.pos0.y
        || body.pos.z != body.pos0.z
        || body.rot.x != body.rot0.x
        || body.rot.y != body.rot0.y
        || body.rot.z != body.rot0.z
        || body.rot.w != body.rot0.w;
    if (moved) {
        atomicOr(&counters[COUNTER_MOVED], 1u);
    }
}

// Recomputes the primitive box of every body in original primitive order, the
// input the incremental `LBVH` refit consumes.
@compute @workgroup_size(64)
fn update_aabb(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.counts.x) {
        return;
    }
    let body = bodies[i];
    let kind = body.flags.y;
    var lo = body.pos.xyz;
    var hi = body.pos.xyz;
    if (kind == SHAPE_SPHERE) {
        lo = lo - vec3<f32>(body.shape.x);
        hi = hi + vec3<f32>(body.shape.x);
    } else if (kind == SHAPE_BOX) {
        let c0 = q_rot(body.rot, vec3<f32>(1.0, 0.0, 0.0));
        let c1 = q_rot(body.rot, vec3<f32>(0.0, 1.0, 0.0));
        let c2 = q_rot(body.rot, vec3<f32>(0.0, 0.0, 1.0));
        let extent = abs(c0) * body.shape.x + abs(c1) * body.shape.y + abs(c2) * body.shape.z;
        lo = lo - extent;
        hi = hi + extent;
    }
    // Halfspaces keep a degenerate box: they are never tree candidates.
    aabb_min[i] = vec4<f32>(lo, 0.0);
    aabb_max[i] = vec4<f32>(hi, 0.0);
}

// Consumes this frame's wake requests before the solver runs, so a body woken by
// a contact takes part in the same frame instead of the next one. Waking is a
// one-frame-latency chain through a stack: the narrow phase wakes the bodies it
// touches, and those bodies wake their own neighbours next frame.
@compute @workgroup_size(64)
fn wake_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.counts.x) {
        return;
    }
    let requested = atomicLoad(&wake_flags[i]);
    var body = bodies[i];
    var flags = body.flags.x;
    if ((flags & FLAG_WAKE) == 0u && (requested & FLAG_WAKE) == 0u) {
        return;
    }
    flags = flags & ~(FLAG_ASLEEP | FLAG_WAKE);
    body.flags.x = flags;
    body.pos = vec4<f32>(body.pos.xyz, 0.0);
    bodies[i] = body;
}

// Advances each body's quiet timer and freezes it once it has slept long
// enough. Wake requests are consumed earlier in the frame by `wake_apply`.
@compute @workgroup_size(64)
fn sleep_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.counts.x) {
        return;
    }
    var body = bodies[i];
    var flags = body.flags.x;
    var timer = body.pos.w;

    if (!body_movable(body)) {
        body.flags.x = flags | FLAG_ASLEEP;
        body.pos = vec4<f32>(body.pos.xyz, 0.0);
        bodies[i] = body;
        return;
    }

    if ((flags & FLAG_ASLEEP) == 0u) {
        let lin2 = dot(body.lin.xyz, body.lin.xyz);
        let ang2 = dot(body.ang.xyz, body.ang.xyz);
        if (lin2 <= params.misc.y && ang2 <= params.misc.z) {
            timer = timer + params.gravity.w;
            if (timer >= params.misc.w) {
                flags = flags | FLAG_ASLEEP;
            }
        } else {
            timer = 0.0;
        }
    }

    if ((flags & FLAG_ASLEEP) != 0u) {
        body.lin = vec4<f32>(0.0);
        body.ang = vec4<f32>(0.0);
    }
    body.flags.x = flags;
    body.pos = vec4<f32>(body.pos.xyz, timer);
    bodies[i] = body;
}

// ---------------------------------------------------------------------------
// Broad phase
// ---------------------------------------------------------------------------

// Walks the sibling subtrees of `owner_slot`'s ancestor chain, which together
// hold exactly the leaves other than the owner, and visits every leaf whose box
// overlaps the owner's. Each unordered pair is emitted once: only the
// lower-slot owner enumerates it.
//
// `write_base` is the owner's output slab; a negative value counts only.
fn gather_neighbors(owner_slot: u32, write_base: i32) -> u32 {
    if (params.counts.w < 2u) {
        return 0u;
    }
    let owner_body = sorted_indices[owner_slot];
    let omin = aabb_min[owner_body].xyz;
    let omax = aabb_max[owner_body].xyz;

    var emitted: u32 = 0u;
    var path: u32 = params.tree.x + owner_slot;
    loop {
        let p = parent[path];
        if (p == NO_PARENT) {
            break;
        }
        var sibling: u32 = left_child[p];
        if (left_child[p] == path) {
            sibling = right_child[p];
        }
        // Stackless traversal of the sibling subtree. It has to stop at the
        // subtree root `p`: walking past it would also enumerate the higher
        // ancestors' other children, which the outer loop visits itself, and
        // every such leaf would then be emitted twice.
        var prev: u32 = p;
        var cur: u32 = sibling;
        loop {
            if (cur == NO_PARENT || cur == p) {
                break;
            }
            let cp = parent[cur];
            var next: u32;
            if (prev == cp) {
                if (overlaps(node_min(cur), node_max(cur), omin, omax)) {
                    if (is_leaf(cur)) {
                        let slot = leaf_slot(cur);
                        let partner = sorted_indices[slot];
                        // Halfspaces own their pairs (see `owner_pairs`): listing
                        // them here as well would emit each halfspace contact
                        // twice and double its impulse.
                        if (slot > owner_slot && bodies[partner].flags.y != SHAPE_HALFSPACE) {
                            if (write_base >= 0) {
                                let at = u32(write_base) + emitted;
                                if (at < params.counts.z) {
                                    pairs_a[at] = owner_body;
                                    pairs_b[at] = partner;
                                }
                            }
                            emitted = emitted + 1u;
                        }
                        next = cp;
                    } else {
                        next = left_child[cur];
                    }
                } else {
                    next = cp;
                }
            } else if (prev == left_child[cur]) {
                next = right_child[cur];
            } else {
                next = cp;
            }
            prev = cur;
            cur = next;
        }
        path = p;
    }
    return emitted;
}

// Enumerates one owner leaf's candidate pairs: tree overlaps for a finite shape,
// and every non-halfspace body for a halfspace owner (a halfspace has no finite
// box, so it can never be a tree candidate and instead owns its pairs).
fn owner_pairs(owner_slot: u32, write_base: i32) -> u32 {
    let owner_body = sorted_indices[owner_slot];
    if (bodies[owner_body].flags.y != SHAPE_HALFSPACE) {
        return gather_neighbors(owner_slot, write_base);
    }
    var emitted: u32 = 0u;
    for (var other = 0u; other < params.counts.x; other = other + 1u) {
        if (other == owner_body || bodies[other].flags.y == SHAPE_HALFSPACE) {
            continue;
        }
        if (write_base >= 0) {
            let at = u32(write_base) + emitted;
            if (at < params.counts.z) {
                pairs_a[at] = other;
                pairs_b[at] = owner_body;
            }
        }
        emitted = emitted + 1u;
    }
    return emitted;
}

// Counts one owner leaf's emitted pairs into its histogram slot.
@compute @workgroup_size(64)
fn broadphase_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= params.counts.w) {
        return;
    }
    leaf_counts[slot] = owner_pairs(slot, -1);
}

// Emits one owner leaf's pairs into its scanned slab and publishes the total.
@compute @workgroup_size(64)
fn broadphase_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= params.counts.w) {
        return;
    }
    let emitted = owner_pairs(slot, i32(leaf_counts[slot]));
    let total = atomicAdd(&counters[COUNTER_PAIRS], emitted);
    if (total + emitted > params.counts.z) {
        atomicOr(&counters[COUNTER_OVERFLOW], OVERFLOW_PAIR_CAPACITY);
    }
}

// ---------------------------------------------------------------------------
// Narrow phase
// ---------------------------------------------------------------------------

// Resolves one candidate pair into a contact manifold in place.
//
// Supported pairs are sphere/sphere, sphere/halfspace, and box/halfspace -- the
// shapes whose analytic manifold is exact. Anything else raises the unsupported
// flag instead of falling back to a silently wrong contact.
@compute @workgroup_size(64)
fn narrow_phase(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= params.counts.z || p >= atomicLoad(&counters[COUNTER_PAIRS])) {
        return;
    }
    // Retire last frame's contact in this slot before deciding whether this
    // frame produces one: every later pass treats `ab.z == 0` as "no contact",
    // so a pair that yields nothing must not leave its predecessor's count here.
    manifolds[p].ab = vec4<u32>(0u);
    let a_index = pairs_a[p];
    let b_index = pairs_b[p];
    if (a_index == b_index) {
        return;
    }
    let a = bodies[a_index];
    let b = bodies[b_index];
    let ka = a.flags.y;
    let kb = b.flags.y;
    if (frozen(a) && frozen(b)) {
        return;
    }
    // Wake propagation: an awake dynamic body wakes a sleeping partner.
    if (!frozen(a) && frozen(b) && body_movable(b)) {
        atomicOr(&wake_flags[b_index], FLAG_WAKE);
    }
    if (!frozen(b) && frozen(a) && body_movable(a)) {
        atomicOr(&wake_flags[a_index], FLAG_WAKE);
    }

    var normal = vec3<f32>(0.0, 1.0, 0.0);
    var points: array<vec3<f32>, 4>;
    var depths: array<f32, 4>;
    var count: u32 = 0u;

    if (ka == SHAPE_SPHERE && kb == SHAPE_SPHERE) {
        let delta = a.pos.xyz - b.pos.xyz;
        let dist = length(delta);
        let radius = a.shape.x + b.shape.x;
        if (dist > radius || dist <= EPSILON) {
            return;
        }
        normal = delta / dist;
        count = 1u;
        points[0] = (a.pos.xyz - normal * a.shape.x + b.pos.xyz + normal * b.shape.x) * 0.5;
        depths[0] = radius - dist;
    } else if (ka == SHAPE_SPHERE && kb == SHAPE_HALFSPACE) {
        let pn = b.shape.xyz;
        let below = dot(a.pos.xyz, pn) - b.shape.w;
        let depth = a.shape.x - below;
        if (depth <= 0.0) {
            return;
        }
        normal = pn;
        count = 1u;
        points[0] = a.pos.xyz - pn * a.shape.x;
        depths[0] = depth;
    } else if (ka == SHAPE_BOX && kb == SHAPE_HALFSPACE) {
        let pn = b.shape.xyz;
        let axes = array<vec3<f32>, 3>(
            q_rot(a.rot, vec3<f32>(1.0, 0.0, 0.0)),
            q_rot(a.rot, vec3<f32>(0.0, 1.0, 0.0)),
            q_rot(a.rot, vec3<f32>(0.0, 0.0, 1.0)),
        );
        let half = vec3<f32>(a.shape.x, a.shape.y, a.shape.z);
        // Keep the four deepest penetrating corners, ordered by depth.
        for (var corner = 0u; corner < 8u; corner = corner + 1u) {
            let sx = select(-1.0, 1.0, (corner & 1u) != 0u);
            let sy = select(-1.0, 1.0, (corner & 2u) != 0u);
            let sz = select(-1.0, 1.0, (corner & 4u) != 0u);
            let world = a.pos.xyz
                + axes[0] * (half.x * sx)
                + axes[1] * (half.y * sy)
                + axes[2] * (half.z * sz);
            let depth = dot(world, pn) - b.shape.w;
            if (depth <= 0.0) {
                continue;
            }
            if (count < MAX_POINTS) {
                points[count] = world;
                depths[count] = depth;
                count = count + 1u;
                var k = count - 1u;
                while (k > 0u && depths[k - 1u] < depths[k]) {
                    let sw = points[k - 1u];
                    points[k - 1u] = points[k];
                    points[k] = sw;
                    let sd = depths[k - 1u];
                    depths[k - 1u] = depths[k];
                    depths[k] = sd;
                    k = k - 1u;
                }
            } else if (depth > depths[MAX_POINTS - 1u]) {
                points[MAX_POINTS - 1u] = world;
                depths[MAX_POINTS - 1u] = depth;
                var k = MAX_POINTS - 1u;
                while (k > 0u && depths[k - 1u] < depths[k]) {
                    let sw = points[k - 1u];
                    points[k - 1u] = points[k];
                    points[k] = sw;
                    let sd = depths[k - 1u];
                    depths[k - 1u] = depths[k];
                    depths[k] = sd;
                    k = k - 1u;
                }
            }
        }
        if (count == 0u) {
            return;
        }
        normal = pn;
    } else {
        atomicOr(&counters[COUNTER_UNSUPPORTED], 1u);
        return;
    }

    var manifold = Manifold();
    manifold.ab = vec4<u32>(a_index, b_index, count, 0u);
    manifold.normal = vec4<f32>(normal, 0.0);
    manifold.material = vec4<f32>(
        (a.material.y + b.material.y) * 0.5,
        max(a.material.z, b.material.z),
        0.0,
        0.0,
    );
    let qa_inv = q_conj(a.rot);
    let qb_inv = q_conj(b.rot);
    for (var j = 0u; j < MAX_POINTS; j = j + 1u) {
        if (j < count) {
            let arm_a = points[j] - a.pos.xyz;
            let arm_b = points[j] - b.pos.xyz;
            manifold.points[j].local_a = vec4<f32>(q_rot(qa_inv, arm_a), 0.0);
            manifold.points[j].local_b = vec4<f32>(q_rot(qb_inv, arm_b), 0.0);
            manifold.points[j].impulse = vec4<f32>(0.0);
            manifold.points[j].sep = vec4<f32>(-depths[j], -depths[j], depths[j], 0.0);
        }
    }
    // Approach speed for restitution, measured before any impulse is applied.
    let ra = q_rot(a.rot, manifold.points[0].local_a.xyz);
    let rb = q_rot(b.rot, manifold.points[0].local_b.xyz);
    manifold.material.z = dot(arm_velocity(a, ra) - arm_velocity(b, rb), normal);
    manifolds[p] = manifold;
    let points_added = atomicAdd(&counters[COUNTER_POINTS], count);
    if (points_added + count > params.limits.x) {
        atomicOr(&counters[COUNTER_OVERFLOW], OVERFLOW_INCIDENCE_CAPACITY);
    }
}

// ---------------------------------------------------------------------------
// Incidence: which contacts touch each body, in a deterministic order
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn incidence_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= params.counts.z || p >= atomicLoad(&counters[COUNTER_PAIRS])) {
        return;
    }
    let count = manifolds[p].ab.z;
    if (count == 0u) {
        return;
    }
    // Only movable bodies need an incidence slab: a frozen body's inverse mass
    // is zero, so gathering into it would add nothing, and a halfspace is in
    // contact with every body in the scene -- giving it a slab of `n` entries
    // would make the per-body slab sort quadratic in the body count.
    let a = manifolds[p].ab.x;
    let b = manifolds[p].ab.y;
    if (!frozen(bodies[a])) {
        atomicAdd(&body_counts[a], count);
    }
    if (!frozen(bodies[b])) {
        atomicAdd(&body_counts[b], count);
    }
}

// Fills each body's incidence slab with packed `(pair, point, side)` entries.
@compute @workgroup_size(64)
fn incidence_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= params.counts.z || p >= atomicLoad(&counters[COUNTER_PAIRS])) {
        return;
    }
    let manifold = manifolds[p];
    let count = manifold.ab.z;
    if (count == 0u) {
        return;
    }
    let a = manifold.ab.x;
    let b = manifold.ab.y;
    let movable_a = !frozen(bodies[a]);
    let movable_b = !frozen(bodies[b]);
    for (var j = 0u; j < count; j = j + 1u) {
        if (movable_a) {
            let at_a = atomicLoad(&body_counts[a]) + atomicAdd(&body_tails[a], 1u);
            if (at_a < params.limits.x) {
                incidence[at_a] = (p << 3u) | (j << 1u);
            }
        }
        if (movable_b) {
            let at_b = atomicLoad(&body_counts[b]) + atomicAdd(&body_tails[b], 1u);
            if (at_b < params.limits.x) {
                incidence[at_b] = (p << 3u) | (j << 1u) | 1u;
            }
        }
    }
}

// Sorts each body's incidence slab ascending by `(pair, point, side)` so the
// gather pass sums a fixed sequence of terms.
@compute @workgroup_size(64)
fn incidence_sort(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.counts.x) {
        return;
    }
    var start = atomicLoad(&body_counts[i]);
    if (start > params.limits.x) {
        start = params.limits.x;
    }
    var end = atomicLoad(&body_counts[i + 1u]);
    if (end > params.limits.x) {
        end = params.limits.x;
    }
    for (var at = start + 1u; at < end; at = at + 1u) {
        let key = incidence[at];
        var k = at;
        while (k > start && incidence[k - 1u] > key) {
            incidence[k] = incidence[k - 1u];
            k = k - 1u;
        }
        incidence[k] = key;
    }
}

// ---------------------------------------------------------------------------
// Warm start across frames
// ---------------------------------------------------------------------------

// Adopts the previous frame's accumulated impulses for every pair that still
// occupies the same slot with the same bodies and the same point count.
//
// Pair slots are assigned by owner-leaf and traversal order, so they stay fixed
// while the contact set does: a resting stack keeps its warm start frame after
// frame. When the set changes, the shifted slots fail the identity check and
// start cold, which is the documented trade for an allocation-free, sort-free,
// deterministic slot map (no hash table, no replacement race).
@compute @workgroup_size(64)
fn warm_transfer(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= params.counts.z || p >= atomicLoad(&counters[COUNTER_PAIRS])) {
        return;
    }
    let current = manifolds[p];
    let previous = manifolds_prev[p];
    let count = current.ab.z;
    if (count == 0u
        || previous.ab.x != current.ab.x
        || previous.ab.y != current.ab.y
        || previous.ab.z != count) {
        return;
    }
    var manifold = current;
    for (var j = 0u; j < count; j = j + 1u) {
        manifold.points[j].impulse = previous.points[j].impulse;
    }
    manifolds[p] = manifold;
    atomicAdd(&counters[COUNTER_WARM_ADOPTED], count);
}

// ---------------------------------------------------------------------------
// Solver passes
// ---------------------------------------------------------------------------

// Effective inverse mass of a pair along `dir`, including the rotational terms.
fn effective_inverse_mass(a: Body, b: Body, ra: vec3<f32>, rb: vec3<f32>, dir: vec3<f32>) -> f32 {
    let ia = cross(inv_inertia_apply(a, cross(ra, dir)), ra);
    let ib = cross(inv_inertia_apply(b, cross(rb, dir)), rb);
    return inv_mass_of(a) + inv_mass_of(b) + dot(dir, ia) + dot(dir, ib);
}

fn relative_velocity(a: Body, b: Body, ra: vec3<f32>, rb: vec3<f32>) -> vec3<f32> {
    return arm_velocity(a, ra) - arm_velocity(b, rb);
}

// Warm start: re-applies each contact's accumulated impulse (every substep, as
// the CPU reference's TGS schedule does).
@compute @workgroup_size(64)
fn warm_start_impulse(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= params.counts.z || p >= atomicLoad(&counters[COUNTER_PAIRS])) {
        return;
    }
    let manifold = manifolds[p];
    let count = manifold.ab.z;
    if (count == 0u) {
        return;
    }
    let a = bodies[manifold.ab.x];
    let b = bodies[manifold.ab.y];
    let normal = manifold.normal.xyz;
    let tangents = contact_tangents(normal);
    for (var j = 0u; j < count; j = j + 1u) {
        let point = manifold.points[j];
        let ra = contact_arm(a, point.local_a.xyz);
        let rb = contact_arm(b, point.local_b.xyz);
        let impulse = normal * point.impulse.x
            + tangents.t0 * point.impulse.y
            + tangents.t1 * point.impulse.z;
        impulses[p * MAX_POINTS + j].p = vec4<f32>(impulse, 0.0);
        impulses[p * MAX_POINTS + j].torque_a = vec4<f32>(cross(ra, impulse), 0.0);
        impulses[p * MAX_POINTS + j].torque_b = vec4<f32>(cross(rb, impulse), 0.0);
    }
}

// Re-linearises every contact against the current poses, refreshing the live
// separation the bias term sees.
@compute @workgroup_size(64)
fn relinearise(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= params.counts.z || p >= atomicLoad(&counters[COUNTER_PAIRS])) {
        return;
    }
    var manifold = manifolds[p];
    let count = manifold.ab.z;
    if (count == 0u) {
        return;
    }
    let a = bodies[manifold.ab.x];
    let b = bodies[manifold.ab.y];
    let normal = manifold.normal.xyz;
    let a_shift = a.pos.xyz - a.pos0.xyz;
    let b_shift = b.pos.xyz - b.pos0.xyz;
    for (var j = 0u; j < count; j = j + 1u) {
        var point = manifold.points[j];
        let local_a = point.local_a.xyz;
        let local_b = point.local_b.xyz;
        let arm_a = q_rot(a.rot, local_a) - q_rot(a.rot0, local_a);
        let arm_b = q_rot(b.rot, local_b) - q_rot(b.rot0, local_b);
        point.sep.y = point.sep.x + dot((a_shift + arm_a) - (b_shift + arm_b), normal);
        manifold.points[j] = point;
    }
    manifolds[p] = manifold;
}

fn write_impulse(p: u32, j: u32, impulse: vec3<f32>, ra: vec3<f32>, rb: vec3<f32>) {
    impulses[p * MAX_POINTS + j].p = vec4<f32>(impulse, 0.0);
    impulses[p * MAX_POINTS + j].torque_a = vec4<f32>(cross(ra, impulse), 0.0);
    impulses[p * MAX_POINTS + j].torque_b = vec4<f32>(cross(rb, impulse), 0.0);
}

// One velocity iteration of the normal and friction constraints for every
// contact of one pair. Writes only this contact's applied impulse; the gather
// pass sums them into body velocities.
fn solve_pair(p: u32, use_bias: bool) {
    var manifold = manifolds[p];
    let count = manifold.ab.z;
    if (count == 0u) {
        return;
    }
    let a = bodies[manifold.ab.x];
    let b = bodies[manifold.ab.y];
    let normal = manifold.normal.xyz;
    let tangents = contact_tangents(normal);
    let inv_h = params.damping.w;
    let soft = params.soft;
    let friction = manifold.material.x;
    for (var j = 0u; j < count; j = j + 1u) {
        var point = manifold.points[j];
        let ra = contact_arm(a, point.local_a.xyz);
        let rb = contact_arm(b, point.local_b.xyz);
        let k_n = effective_inverse_mass(a, b, ra, rb, normal);
        if (k_n <= EPSILON) {
            impulses[p * MAX_POINTS + j] = Impulse();
            manifold.points[j] = point;
            continue;
        }
        let normal_mass = 1.0 / k_n;
        // `sep.x` is the frame-start separation (`-penetration`, negative while
        // overlapping) and `sep.y` its re-linearised value against the current
        // pose, so the soft branch sees exactly what the CPU reference sees.
        let separation = point.sep.y;
        var bias = 0.0;
        var mass_scale = 1.0;
        var impulse_scale = 0.0;
        if (separation > 0.0) {
            bias = separation * inv_h;
        } else if (use_bias) {
            bias = clamp(soft.x * (separation + soft.w), -MAX_RECOVERY_SPEED, 0.0);
            mass_scale = soft.y;
            impulse_scale = soft.z;
        }
        let relative = relative_velocity(a, b, ra, rb);
        let vn = dot(relative, normal);
        let raw = -normal_mass * mass_scale * (vn + bias) - impulse_scale * point.impulse.x;
        let accumulated = max(point.impulse.x + raw, 0.0);
        let applied_normal = accumulated - point.impulse.x;
        point.impulse.x = accumulated;

        var impulse = normal * applied_normal;
        let k_t1 = effective_inverse_mass(a, b, ra, rb, tangents.t0);
        let k_t2 = effective_inverse_mass(a, b, ra, rb, tangents.t1);
        if (k_t1 > EPSILON && k_t2 > EPSILON) {
            let delta1 = -dot(relative, tangents.t0) / k_t1;
            let delta2 = -dot(relative, tangents.t1) / k_t2;
            var next1 = point.impulse.y + delta1;
            var next2 = point.impulse.z + delta2;
            let max_friction = friction * point.impulse.x;
            let magnitude = sqrt(next1 * next1 + next2 * next2);
            if (magnitude > max_friction && magnitude > EPSILON) {
                let scale = max_friction / magnitude;
                next1 = next1 * scale;
                next2 = next2 * scale;
            }
            impulse = impulse
                + tangents.t0 * (next1 - point.impulse.y)
                + tangents.t1 * (next2 - point.impulse.z);
            point.impulse.y = next1;
            point.impulse.z = next2;
        }
        write_impulse(p, j, impulse, ra, rb);
        manifold.points[j] = point;
    }
    manifolds[p] = manifold;
}

@compute @workgroup_size(64)
fn solve_impulse(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= params.counts.z || p >= atomicLoad(&counters[COUNTER_PAIRS])) {
        return;
    }
    solve_pair(p, true);
}

@compute @workgroup_size(64)
fn relax_impulse(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= params.counts.z || p >= atomicLoad(&counters[COUNTER_PAIRS])) {
        return;
    }
    solve_pair(p, false);
}

// Applies one restitution impulse to contacts that approached faster than the
// threshold, using the approach speed captured at frame start.
@compute @workgroup_size(64)
fn restitution_impulse(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= params.counts.z || p >= atomicLoad(&counters[COUNTER_PAIRS])) {
        return;
    }
    var manifold = manifolds[p];
    let count = manifold.ab.z;
    if (count == 0u) {
        return;
    }
    let a = bodies[manifold.ab.x];
    let b = bodies[manifold.ab.y];
    let normal = manifold.normal.xyz;
    let approach = manifold.material.z;
    let restitution = manifold.material.y;
    for (var j = 0u; j < count; j = j + 1u) {
        var point = manifold.points[j];
        impulses[p * MAX_POINTS + j] = Impulse();
        if (approach < -params.misc.x && point.impulse.x > 0.0) {
            let ra = contact_arm(a, point.local_a.xyz);
            let rb = contact_arm(b, point.local_b.xyz);
            let k_n = effective_inverse_mass(a, b, ra, rb, normal);
            if (k_n > EPSILON) {
                let normal_mass = 1.0 / k_n;
                let vn = dot(relative_velocity(a, b, ra, rb), normal);
                let raw = -normal_mass * (vn + restitution * approach);
                let accumulated = max(point.impulse.x + raw, 0.0);
                let applied = accumulated - point.impulse.x;
                point.impulse.x = accumulated;
                write_impulse(p, j, normal * applied, ra, rb);
            }
        }
        manifold.points[j] = point;
    }
    manifolds[p] = manifold;
}

// Sums one body's incident impulses in its deterministic slab order and applies
// them to its velocity.
@compute @workgroup_size(64)
fn gather_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.counts.x) {
        return;
    }
    var body = bodies[i];
    if (frozen(body)) {
        return;
    }
    var start = atomicLoad(&body_counts[i]);
    if (start > params.limits.x) {
        start = params.limits.x;
    }
    var end = atomicLoad(&body_counts[i + 1u]);
    if (end > params.limits.x) {
        end = params.limits.x;
    }
    var dv = vec3<f32>(0.0);
    var dw = vec3<f32>(0.0);
    for (var at = start; at < end; at = at + 1u) {
        let packed = incidence[at];
        let pair = packed >> 3u;
        let point = (packed >> 1u) & 3u;
        let impulse = impulses[pair * MAX_POINTS + point];
        if ((packed & 1u) == 0u) {
            dv = dv + impulse.p.xyz;
            dw = dw + impulse.torque_a.xyz;
        } else {
            dv = dv - impulse.p.xyz;
            dw = dw - impulse.torque_b.xyz;
        }
    }
    body.lin = vec4<f32>(body.lin.xyz + dv * body.material.x, 0.0);
    body.ang = vec4<f32>(body.ang.xyz + inv_inertia_apply(body, dw), 0.0);
    bodies[i] = body;
}
