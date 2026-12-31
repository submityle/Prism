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
// A projection of that shape is over-relaxed by the number of contact points a
// body carries: each point computes the impulse that would stop the body on its
// own, and the body then receives all of them. The solve therefore under-relaxes
// the delta it applies by that count (`jacobi_relaxation`), which leaves the
// fixed point exactly where the sequential sweep puts it and turns the iteration
// into a contraction; without it a resting yawed box rings instead of settling,
// creeps laterally and spins up.
//
// # Sleeping
//
// A sleeping body is solved as immovable: its inverse mass and inverse inertia
// are treated as zero by every solver pass. A body woken by a contact with an
// awake dynamic body is flagged in the narrow phase, applied by `wake_apply`
// before the substeps, and takes part fully in the same frame.
//
// `sleep_update` is the criterion for a body that no joint touches: it compares
// the body's own linear and angular velocity against the thresholds. A world built
// with joints does not record this pass; it runs the articulation stage
// (`resident_rigid_articulation.wgsl`) instead, because a jointed body's own
// velocity cannot settle while its neighbour is handing it the joint's residual.
// That stage compares the *anchor-point* velocities across each incident joint,
// promotes and wakes a whole joint-connected island at once, and guarantees the
// invariant the gated frame depends on: a joint row never connects an awake
// dynamic body to an asleep dynamic body.
//
// Waking is never partial. `wake_apply` consumes the wake flags, and the
// articulation stage is what sets them for a jointed island: one awake or
// contact-woken member wakes every sleeping member of its island in the same
// frame, so a poke reaches the far end of a chain in one frame regardless of how
// many joint hops away it is.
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
const SHAPE_CAPSULE: u32 = 3u;
// A body slot that has been returned to the free list. The lane stays in every
// per-body array — the buffers and the leaf set are fixed at construction, so
// slots are reused, never reclaimed — and this kind is what every pass keys on to
// skip it: no contacts, no joint row, no instance row, and an inverted box.
const SHAPE_RETIRED: u32 = 4u;

const FLAG_DYNAMIC: u32 = 1u;
const FLAG_ASLEEP: u32 = 2u;
const FLAG_WAKE: u32 = 4u;

// Extent of the inverted box a spare or retired body slot carries. Must match
// `RETIRED_EXTENT` in `../rigid/resident/world.rs`.
const RETIRED_EXTENT: f32 = 3.0e38;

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

// Capsule narrow-phase tolerances. Each one mirrors the constant the matching
// `CPU` twin in `crate::narrowphase` uses, so both paths make the same
// degenerate decisions instead of agreeing only to within an epsilon.
const CAPSULE_SEGMENT_EPS2: f32 = 1.0e-12;
const CAPSULE_COINCIDENT_EPS2: f32 = 1.0e-12;
const CAPSULE_PARALLEL_SIN2: f32 = 1.2e-3;
const CAPSULE_OVERLAP_EPS: f32 = 1.0e-6;
const CAPSULE_SEP_EPS2: f32 = 1.0e-12;
const CAPSULE_AXIS_EPS2: f32 = 1.0e-12;
const CAPSULE_INSIDE_EPS2: f32 = 1.0e-12;
const CAPSULE_CLIP_T_EPS: f32 = 1.0e-9;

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
    // Capsule: endpoint a xyz in body-local space and the radius in w.
    shape: vec4<f32>,
    // Capsule: endpoint b xyz in body-local space. Zero for every other shape.
    shape_ext: vec4<f32>,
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
    // A retired slot owns a leaf but must never be a candidate: hand the refit an
    // inverted box. `overlaps` rejects it against every real box, and because the
    // refit is a component-wise min/max it contributes nothing to any ancestor, so
    // the rest of the tree is exactly what it would be without the slot.
    if (kind == SHAPE_RETIRED) {
        aabb_min[i] = vec4<f32>(RETIRED_EXTENT, RETIRED_EXTENT, RETIRED_EXTENT, 0.0);
        aabb_max[i] = vec4<f32>(-RETIRED_EXTENT, -RETIRED_EXTENT, -RETIRED_EXTENT, 0.0);
        return;
    }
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
    } else if (kind == SHAPE_CAPSULE) {
        // The exact box of a swept sphere: the box of the two segment ends,
        // grown by the radius on every side.
        let segment = capsule_shape(body);
        lo = min(segment.start, segment.end) - vec3<f32>(segment.radius);
        hi = max(segment.start, segment.end) + vec3<f32>(segment.radius);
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
                        if (slot > owner_slot
                            && bodies[partner].flags.y != SHAPE_HALFSPACE
                            && bodies[partner].flags.y != SHAPE_RETIRED) {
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
    // A retired slot is not a body: skip it without walking the tree. Its inverted
    // box would fail every overlap test anyway, so this is the same answer for less
    // work — and the halfspace branch below enumerates bodies by index, where an
    // inverted box is not consulted at all.
    if (bodies[owner_body].flags.y == SHAPE_RETIRED) {
        return 0u;
    }
    if (bodies[owner_body].flags.y != SHAPE_HALFSPACE) {
        return gather_neighbors(owner_slot, write_base);
    }
    var emitted: u32 = 0u;
    for (var other = 0u; other < params.counts.x; other = other + 1u) {
        if (other == owner_body
            || bodies[other].flags.y == SHAPE_HALFSPACE
            || bodies[other].flags.y == SHAPE_RETIRED) {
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

struct BoxSphereContact {
    // Unit normal pointing from the box surface toward the sphere centre.
    normal: vec3<f32>,
    // World-space contact point, always on the box surface.
    point: vec3<f32>,
    // Positive penetration depth along `normal`.
    depth: f32,
    hit: bool,
};

// Closest-point sphere/box test evaluated in the box's local frame. Exact for
// the face, edge, and vertex features: the clamped local centre is the closest
// box point, and the residual is the surface normal there. When the centre lies
// inside the box the residual vanishes, so that branch exits through the
// nearest face instead of normalising a zero vector.
fn box_sphere_contact(
    center: vec3<f32>,
    radius: f32,
    box_pos: vec3<f32>,
    box_rot: vec4<f32>,
    half: vec3<f32>,
) -> BoxSphereContact {
    var contact = BoxSphereContact(vec3<f32>(0.0, 1.0, 0.0), center, 0.0, false);
    let local = q_rot(q_conj(box_rot), center - box_pos);
    let clamped = clamp(local, -half, half);
    let delta = local - clamped;
    let dist = length(delta);
    if (dist > EPSILON) {
        if (dist > radius) {
            return contact;
        }
        contact.normal = q_rot(box_rot, delta / dist);
        contact.point = box_pos + q_rot(box_rot, clamped);
        contact.depth = radius - dist;
        contact.hit = true;
        return contact;
    }
    // Centre inside the box: push out through the face with the least to travel.
    var gap = half.x - abs(local.x);
    var axis = 0u;
    if (half.y - abs(local.y) < gap) {
        gap = half.y - abs(local.y);
        axis = 1u;
    }
    if (half.z - abs(local.z) < gap) {
        gap = half.z - abs(local.z);
        axis = 2u;
    }
    var face_normal = vec3<f32>(0.0, 1.0, 0.0);
    var face_point = local;
    if (axis == 0u) {
        let side = select(-1.0, 1.0, local.x >= 0.0);
        face_normal = vec3<f32>(side, 0.0, 0.0);
        face_point.x = side * half.x;
    } else if (axis == 1u) {
        let side = select(-1.0, 1.0, local.y >= 0.0);
        face_normal = vec3<f32>(0.0, side, 0.0);
        face_point.y = side * half.y;
    } else {
        let side = select(-1.0, 1.0, local.z >= 0.0);
        face_normal = vec3<f32>(0.0, 0.0, side);
        face_point.z = side * half.z;
    }
    contact.normal = q_rot(box_rot, face_normal);
    contact.point = box_pos + q_rot(box_rot, face_point);
    contact.depth = radius + gap;
    contact.hit = true;
    return contact;
}

// Box/box manifold: separating-axis test over the six face axes and nine
// edge-cross axes, then either reference-face clipping (up to four points) or a
// single edge/edge point. Face axes win near-ties because the cross-axis test is
// only an approximation (its separation is inflated by the sine of the angle
// between the axes), and choosing an edge there would report phantom depth.
//
// All iteration orders are fixed and every tie is broken by first-encounter, so
// the same pair always yields the same points in the same order: the warm-start
// cache in this file indexes points by slot and relies on that.
struct ClipFace {
    v: array<vec3<f32>, 8>,
    n: u32,
};

struct BoxBoxManifold {
    // Unit normal pointing from body b toward body a.
    normal: vec3<f32>,
    points: array<vec3<f32>, MAX_POINTS>,
    depths: array<f32, MAX_POINTS>,
    count: u32,
};

fn axis_component(v: vec3<f32>, i: u32) -> f32 {
    if (i == 1u) {
        return v.y;
    }
    if (i == 2u) {
        return v.z;
    }
    return v.x;
}

fn box_axes(rot: vec4<f32>) -> array<vec3<f32>, 3> {
    return array<vec3<f32>, 3>(
        q_rot(rot, vec3<f32>(1.0, 0.0, 0.0)),
        q_rot(rot, vec3<f32>(0.0, 1.0, 0.0)),
        q_rot(rot, vec3<f32>(0.0, 0.0, 1.0)),
    );
}

// Area of the box face whose outward normal is axis `axis`; used only to break
// reference-face ties toward the larger face.
fn face_area(half: vec3<f32>, axis: u32) -> f32 {
    if (axis == 1u) {
        return half.x * half.z;
    }
    if (axis == 2u) {
        return half.x * half.y;
    }
    return half.y * half.z;
}

// Sutherland-Hodgman clip of one convex face against the half-space
// `dot(p, n) <= d`. Output order follows the input order and the crossing points
// keep the edge order they were generated in, so the result is reproducible.
fn clip_face(input: ClipFace, n: vec3<f32>, d: f32) -> ClipFace {
    var face = input;
    var out = ClipFace();
    if (face.n == 0u) {
        return out;
    }
    for (var i = 0u; i < face.n; i = i + 1u) {
        let current = face.v[i];
        let next = face.v[(i + 1u) % face.n];
        let dc = dot(current, n) - d;
        let dn = dot(next, n) - d;
        if (dc <= 0.0) {
            if (out.n < 8u) {
                out.v[out.n] = current;
                out.n = out.n + 1u;
            }
        }
        if ((dc <= 0.0) != (dn <= 0.0)) {
            if (out.n < 8u) {
                let t = dc / (dc - dn);
                out.v[out.n] = current + (next - current) * t;
                out.n = out.n + 1u;
            }
        }
    }
    return out;
}

fn box_box_manifold(
    a_pos: vec3<f32>,
    a_axes: array<vec3<f32>, 3>,
    a_half: vec3<f32>,
    b_pos: vec3<f32>,
    b_axes: array<vec3<f32>, 3>,
    b_half: vec3<f32>,
) -> BoxBoxManifold {
    var result = BoxBoxManifold();
    let delta = a_pos - b_pos;

    // Face axes first: the minimum penetration among them is the reference
    // candidate, and an edge only wins when it is clearly shallower.
    var face_best = 1.0e30;
    var face_reference = 0u;  // 1 = a, 2 = b
    var face_axis = 0u;
    var overlap_a = 1.0e30;
    var axis_a = 0u;
    var overlap_b = 1.0e30;
    var axis_b = 0u;
    var edge_best = 1.0e30;
    var edge_axis = 0u;
    var edge_valid = false;

    for (var i = 0u; i < 3u; i = i + 1u) {
        let axis = a_axes[i];
        var radius_b = 0.0;
        for (var j = 0u; j < 3u; j = j + 1u) {
            radius_b = radius_b + abs(dot(b_axes[j], axis)) * axis_component(b_half, j);
        }
        let overlap = (axis_component(a_half, i) + radius_b) - abs(dot(delta, axis));
        if (overlap < 0.0) {
            return result;
        }
        if (overlap < overlap_a) {
            overlap_a = overlap;
            axis_a = i;
        }
    }
    for (var j = 0u; j < 3u; j = j + 1u) {
        let axis = b_axes[j];
        var radius_a = 0.0;
        for (var i = 0u; i < 3u; i = i + 1u) {
            radius_a = radius_a + abs(dot(a_axes[i], axis)) * axis_component(a_half, i);
        }
        let overlap = (axis_component(b_half, j) + radius_a) - abs(dot(delta, axis));
        if (overlap < 0.0) {
            return result;
        }
        if (overlap < overlap_b) {
            overlap_b = overlap;
            axis_b = j;
        }
    }
    // Both candidates describe the same contact plane whenever the two
    // overlaps agree, and then the larger reference face is the better choice:
    // the incident face fits inside it, so the clipped result is exactly the
    // incident rectangle's four corners. Choosing the smaller face instead
    // clips the larger rectangle twice and truncates an octagon to four
    // arbitrary vertices, which puts the impulse centroid off the contact
    // centroid and makes a resting box creep and yaw.
    face_best = overlap_a;
    face_reference = 1u;
    face_axis = axis_a;
    if (overlap_b < overlap_a) {
        face_best = overlap_b;
        face_reference = 2u;
        face_axis = axis_b;
    }
    let tie_tolerance = 1.0e-3 + 0.02 * max(overlap_a, overlap_b);
    if (abs(overlap_a - overlap_b) <= tie_tolerance) {
        if (face_area(b_half, axis_b) > face_area(a_half, axis_a)) {
            face_best = overlap_b;
            face_reference = 2u;
            face_axis = axis_b;
        } else {
            face_best = overlap_a;
            face_reference = 1u;
            face_axis = axis_a;
        }
    }
    for (var i = 0u; i < 3u; i = i + 1u) {
        for (var j = 0u; j < 3u; j = j + 1u) {
            let raw = cross(a_axes[i], b_axes[j]);
            let length_raw = length(raw);
            if (length_raw < 1.0e-5) {
                continue;
            }
            let axis = raw / length_raw;
            var radius_a = 0.0;
            for (var k = 0u; k < 3u; k = k + 1u) {
                radius_a = radius_a + abs(dot(a_axes[k], axis)) * axis_component(a_half, k);
            }
            var radius_b = 0.0;
            for (var k = 0u; k < 3u; k = k + 1u) {
                radius_b = radius_b + abs(dot(b_axes[k], axis)) * axis_component(b_half, k);
            }
            let overlap = (radius_a + radius_b) - abs(dot(delta, axis));
            if (overlap < 0.0) {
                return result;
            }
            if (overlap < edge_best) {
                edge_best = overlap;
                edge_axis = i * 3u + j;
                edge_valid = true;
            }
        }
    }

    if (edge_valid && edge_best < 0.98 * face_best - 0.001) {
        // Edge/edge: the deepest feature is a pair of crossing edges, so the
        // manifold is the single point where they come closest.
        let i = edge_axis / 3u;
        let j = edge_axis % 3u;
        let dir_a = a_axes[i];
        let dir_b = b_axes[j];
        let half_a = axis_component(a_half, i);
        let half_b = axis_component(b_half, j);
        var normal = cross(dir_a, dir_b);
        normal = normal / length(normal);
        if (dot(normal, delta) < 0.0) {
            normal = -normal;
        }
        // Supporting edges: the corners furthest along the contact normal on
        // each side.
        var origin_a = a_pos;
        for (var k = 0u; k < 3u; k = k + 1u) {
            if (k == i) {
                continue;
            }
            let side = select(-1.0, 1.0, dot(normal, a_axes[k]) >= 0.0);
            origin_a = origin_a + a_axes[k] * (axis_component(a_half, k) * side);
        }
        var origin_b = b_pos;
        for (var k = 0u; k < 3u; k = k + 1u) {
            if (k == j) {
                continue;
            }
            let side = select(-1.0, 1.0, dot(-normal, b_axes[k]) >= 0.0);
            origin_b = origin_b + b_axes[k] * (axis_component(b_half, k) * side);
        }
        let offset = origin_a - origin_b;
        let dirs = dot(dir_a, dir_b);
        let along_a = dot(dir_a, offset);
        let along_b = dot(dir_b, offset);
        let denominator = 1.0 - dirs * dirs;
        var s = 0.0;
        if (denominator > 1.0e-6) {
            s = (dirs * along_b - along_a) / denominator;
        }
        s = clamp(s, -half_a, half_a);
        var t = clamp(dirs * s + along_b, -half_b, half_b);
        s = clamp(dirs * t - along_a, -half_a, half_a);
        result.points[0] = (origin_a + dir_a * s + origin_b + dir_b * t) * 0.5;
        result.depths[0] = edge_best;
        result.count = 1u;
        result.normal = normal;
        return result;
    }

    // Face case: `normal` points from b toward a, so the reference box's face
    // has outward normal `-normal` when a is the reference and `+normal` when b
    // is. `reference_outward` always points away from the reference solid, into
    // the incident box.
    var normal = a_axes[face_axis];
    if (face_reference == 2u) {
        normal = b_axes[face_axis];
    }
    if (dot(normal, delta) < 0.0) {
        normal = -normal;
    }
    var reference_pos = a_pos;
    var reference_half = a_half;
    var reference_axes = a_axes;
    var incident_pos = b_pos;
    var incident_half = b_half;
    var incident_axes = b_axes;
    var reference_outward = -normal;
    if (face_reference == 2u) {
        reference_pos = b_pos;
        reference_half = b_half;
        reference_axes = b_axes;
        incident_pos = a_pos;
        incident_half = a_half;
        incident_axes = a_axes;
        reference_outward = normal;
    }
    // Incident face: the one whose outward normal most opposes the reference
    // face normal.
    var incident_axis = 0u;
    var incident_alignment = -1.0;
    for (var k = 0u; k < 3u; k = k + 1u) {
        let alignment = abs(dot(reference_outward, incident_axes[k]));
        if (alignment > incident_alignment) {
            incident_alignment = alignment;
            incident_axis = k;
        }
    }
    let facing = dot(reference_outward, incident_axes[incident_axis]);
    let incident_outward = incident_axes[incident_axis] * select(1.0, -1.0, facing >= 0.0);
    let side_u = (incident_axis + 1u) % 3u;
    let side_v = (incident_axis + 2u) % 3u;
    let centre = incident_pos
        + incident_outward * axis_component(incident_half, incident_axis);
    let extent_u = axis_component(incident_half, side_u);
    let extent_v = axis_component(incident_half, side_v);
    let axis_u = incident_axes[side_u];
    let axis_v = incident_axes[side_v];
    var face = ClipFace();
    face.n = 4u;
    face.v[0] = centre + axis_u * extent_u + axis_v * extent_v;
    face.v[1] = centre - axis_u * extent_u + axis_v * extent_v;
    face.v[2] = centre - axis_u * extent_u - axis_v * extent_v;
    face.v[3] = centre + axis_u * extent_u - axis_v * extent_v;
    // Clip to the reference face's side planes so only the overlapping result
    // survives.
    for (var r = 0u; r < 3u; r = r + 1u) {
        if (r == face_axis) {
            continue;
        }
        let axis = reference_axes[r];
        let extent = axis_component(reference_half, r);
        let centre_projection = dot(reference_pos, axis);
        face = clip_face(face, axis, centre_projection + extent);
        face = clip_face(face, -axis, -centre_projection + extent);
        if (face.n == 0u) {
            return result;
        }
    }
    let plane_offset =
        dot(reference_outward, reference_pos) + axis_component(reference_half, face_axis);
    // Gather every clipped vertex inside the reference face, then take one
    // extreme vertex per quadrant of the result plane. `MAX_POINTS` is a
    // platform cap, not a geometric bound: two cubes rotated relative to each
    // other clip to an octagon whenever they overlap partially, and every one of
    // those vertices sits at the same depth. Spending the four slots on the
    // polygon's leading vertices then concentrates the whole normal impulse on a
    // single corner arc -- the result centroid lands a corner's width away from
    // the contact centre, so the pair is torqued until the stack launches. One
    // point per quadrant spreads the impulse over the result instead, and the
    // four extreme vertices of a convex result are exactly what a stable
    // manifold needs.
    var poly: array<vec3<f32>, 8>;
    var poly_depth: array<f32, 8>;
    var poly_count = 0u;
    for (var i = 0u; i < face.n; i = i + 1u) {
        let point = face.v[i];
        let depth = plane_offset - dot(reference_outward, point);
        if (depth <= 0.0) {
            continue;
        }
        poly[poly_count] = point;
        poly_depth[poly_count] = depth;
        poly_count = poly_count + 1u;
    }
    result.normal = normal;
    if (poly_count == 0u) {
        return result;
    }
    // Quadrants are read off the reference box's own side axes, so the split is
    // a property of the reference face and does not rotate with the incident
    // body.
    let lateral = reference_axes[(face_axis + 1u) % 3u];
    let vertical = reference_axes[(face_axis + 2u) % 3u];
    var centroid = vec3<f32>(0.0);
    for (var i = 0u; i < poly_count; i = i + 1u) {
        centroid = centroid + poly[i];
    }
    centroid = centroid / f32(poly_count);
    var quadrant_best = array<u32, MAX_POINTS>(0u, 0u, 0u, 0u);
    var quadrant_far = array<f32, MAX_POINTS>(-1.0, -1.0, -1.0, -1.0);
    for (var i = 0u; i < poly_count; i = i + 1u) {
        let offset = poly[i] - centroid;
        let quadrant = select(0u, 1u, dot(offset, lateral) < 0.0)
            + select(0u, 2u, dot(offset, vertical) < 0.0);
        let distance = length(offset);
        if (distance > quadrant_far[quadrant]) {
            quadrant_far[quadrant] = distance;
            quadrant_best[quadrant] = i;
        }
    }
    // Points are emitted quadrant-ascending and then sorted deepest-first, so
    // the index a warm start keys its carried impulse by stays put while the
    // pose barely moves.
    for (var quadrant = 0u; quadrant < MAX_POINTS; quadrant = quadrant + 1u) {
        if (quadrant_far[quadrant] < 0.0) {
            continue;
        }
        let slot = result.count;
        result.points[slot] = poly[quadrant_best[quadrant]];
        result.depths[slot] = poly_depth[quadrant_best[quadrant]];
        result.count = result.count + 1u;
        var k = result.count - 1u;
        while (k > 0u && result.depths[k - 1u] < result.depths[k]) {
            let swap_point = result.points[k - 1u];
            result.points[k - 1u] = result.points[k];
            result.points[k] = swap_point;
            let swap_depth = result.depths[k - 1u];
            result.depths[k - 1u] = result.depths[k];
            result.depths[k] = swap_depth;
            k = k - 1u;
        }
    }
    return result;
}

// ---------------------------------------------------------------------------
// Capsule narrow phase
// ---------------------------------------------------------------------------
//
// A capsule is a segment swept by a radius. The segment is stored in
// body-local space -- endpoint a in `shape.xyz`, endpoint b in
// `shape_ext.xyz` -- with the radius in `shape.w`, so both ends follow the body
// orientation. The resident body position is the centre of mass, so the segment
// is required to be centred on it (the host check rejects anything else), which
// is what keeps the inertia diagonal and the contact kinematics consistent.
//
// Every routine below mirrors the `CPU` twin in `crate::narrowphase` operation
// for operation. Each helper documents which way its own normal points; the
// resident convention (b toward a) is applied at the `narrow_phase` branch, not
// inside the helper, so a helper can be compared against its twin directly.

struct CapsuleShape {
    // World-space segment endpoints and radius.
    start: vec3<f32>,
    end: vec3<f32>,
    radius: f32,
};

// Unit normal, world-space contact point and positive depth from one helper.
// `normal` points from the *other* shape toward the capsule for the
// box and sphere helpers, and from capsule a toward capsule b for the
// capsule/capsule helper; see each function's comment.
struct CapsuleContact {
    normal: vec3<f32>,
    point: vec3<f32>,
    depth: f32,
    hit: bool,
};

// Up to `MAX_POINTS` contact points sharing one normal.
struct CapsulePatch {
    normal: vec3<f32>,
    points: array<vec3<f32>, MAX_POINTS>,
    depths: array<f32, MAX_POINTS>,
    count: u32,
};

fn capsule_shape(body: Body) -> CapsuleShape {
    return CapsuleShape(
        body.pos.xyz + q_rot(body.rot, body.shape.xyz),
        body.pos.xyz + q_rot(body.rot, body.shape_ext.xyz),
        body.shape.w,
    );
}

fn empty_capsule_patch() -> CapsulePatch {
    var result: CapsulePatch;
    result.normal = vec3<f32>(0.0, 1.0, 0.0);
    result.points = array<vec3<f32>, MAX_POINTS>(
        vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0),
    );
    result.depths = array<f32, MAX_POINTS>(0.0, 0.0, 0.0, 0.0);
    result.count = 0u;
    return result;
}

fn single_capsule_patch(contact: CapsuleContact) -> CapsulePatch {
    var result = empty_capsule_patch();
    result.normal = contact.normal;
    result.points[0] = contact.point;
    result.depths[0] = contact.depth;
    result.count = 1u;
    return result;
}

// Closest point to `point` on the segment `start`..`end`, clamped to the span.
fn closest_on_segment(point: vec3<f32>, start: vec3<f32>, end: vec3<f32>) -> vec3<f32> {
    let span = end - start;
    let length2 = dot(span, span);
    if (length2 <= CAPSULE_SEGMENT_EPS2) {
        return start;
    }
    return start + span * clamp(dot(point - start, span) / length2, 0.0, 1.0);
}

struct SegmentClosest {
    // Closest point on the first segment.
    first: vec3<f32>,
    // Closest point on the second segment.
    second: vec3<f32>,
};

// Closest point pair between two segments, the clamped Ericson routine its twin
// uses: every division is guarded, so parallel and degenerate segments take a
// stable fallback instead of dividing by zero.
fn closest_pt_segment_segment(
    p1: vec3<f32>, q1: vec3<f32>, p2: vec3<f32>, q2: vec3<f32>,
) -> SegmentClosest {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = dot(d1, d1);
    let e = dot(d2, d2);
    let f = dot(d2, r);
    var s = 0.0;
    var t = 0.0;
    if (a <= CAPSULE_SEGMENT_EPS2 && e <= CAPSULE_SEGMENT_EPS2) {
        // Both segments degenerate to points.
        s = 0.0;
        t = 0.0;
    } else if (a <= CAPSULE_SEGMENT_EPS2) {
        // First segment degenerate: project its point onto the second.
        s = 0.0;
        t = clamp(f / e, 0.0, 1.0);
    } else {
        let c = dot(d1, r);
        if (e <= CAPSULE_SEGMENT_EPS2) {
            // Second segment degenerate: project its point onto the first.
            t = 0.0;
            s = clamp(-c / a, 0.0, 1.0);
        } else {
            let b = dot(d1, d2);
            let denom = a * e - b * b;
            var s0 = 0.0;
            if (denom > CAPSULE_SEGMENT_EPS2) {
                s0 = clamp((b * f - c * e) / denom, 0.0, 1.0);
            }
            let t0 = (b * s0 + f) / e;
            if (t0 < 0.0) {
                t = 0.0;
                s = clamp(-c / a, 0.0, 1.0);
            } else if (t0 > 1.0) {
                t = 1.0;
                s = clamp((b - c) / a, 0.0, 1.0);
            } else {
                t = t0;
                s = s0;
            }
        }
    }
    return SegmentClosest(p1 + d1 * s, p2 + d2 * t);
}

// Capsule against a sphere. The normal points from the capsule axis toward the
// sphere centre, matching `sphere_capsule_contact` in `crate::narrowphase`.
fn capsule_sphere_contact(
    capsule: CapsuleShape,
    center: vec3<f32>,
    sphere_radius: f32,
) -> CapsuleContact {
    var contact = CapsuleContact(vec3<f32>(1.0, 0.0, 0.0), center, 0.0, false);
    let closest = closest_on_segment(center, capsule.start, capsule.end);
    let delta = center - closest;
    let distance2 = dot(delta, delta);
    let sum_radius = sphere_radius + capsule.radius;
    // Strict overlap: an exactly touching pair carries no penetration.
    if (distance2 >= sum_radius * sum_radius) {
        return contact;
    }
    var normal = vec3<f32>(1.0, 0.0, 0.0);
    var distance = 0.0;
    if (distance2 > CAPSULE_COINCIDENT_EPS2) {
        distance = sqrt(distance2);
        normal = delta / distance;
    }
    let depth = sum_radius - distance;
    contact.normal = normal;
    contact.depth = depth;
    // Midway through the overlap, measured from the sphere centre.
    contact.point = center - normal * (sphere_radius - depth * 0.5);
    contact.hit = true;
    return contact;
}

// Capsule against capsule. The normal points from capsule `a` toward capsule
// `b`, matching `capsule_capsule_contact` in `crate::narrowphase`.
fn capsule_capsule_contact(a: CapsuleShape, b: CapsuleShape) -> CapsuleContact {
    var contact = CapsuleContact(vec3<f32>(1.0, 0.0, 0.0), a.start, 0.0, false);
    let closest = closest_pt_segment_segment(a.start, a.end, b.start, b.end);
    let delta = closest.second - closest.first;
    let distance2 = dot(delta, delta);
    let sum_radius = a.radius + b.radius;
    if (distance2 >= sum_radius * sum_radius) {
        return contact;
    }
    var normal = vec3<f32>(1.0, 0.0, 0.0);
    var distance = 0.0;
    if (distance2 > CAPSULE_COINCIDENT_EPS2) {
        distance = sqrt(distance2);
        normal = delta / distance;
    }
    let depth = sum_radius - distance;
    contact.normal = normal;
    contact.depth = depth;
    contact.point = closest.first + normal * (a.radius - depth * 0.5);
    contact.hit = true;
    return contact;
}

// Squared distance from `a + d * t` to the box with half extents `half`.
fn segment_box_distance2(
    a: vec3<f32>,
    d: vec3<f32>,
    t: f32,
    half: vec3<f32>,
) -> f32 {
    let point = a + d * t;
    let excess = point - clamp(point, -half, half);
    return dot(excess, excess);
}

// Parameters at which the segment `a + d * t` crosses the two slab planes of one
// axis, clamped to the segment. A segment parallel to the slab contributes the
// degenerate pair `[0, 0]`, which then cannot split an interval.
fn segment_box_crossings(origin: f32, direction: f32, extent: f32) -> vec2<f32> {
    if (direction * direction <= CAPSULE_AXIS_EPS2) {
        return vec2<f32>(0.0, 0.0);
    }
    let inverse = 1.0 / direction;
    return vec2<f32>(
        clamp((extent - origin) * inverse, 0.0, 1.0),
        clamp((-extent - origin) * inverse, 0.0, 1.0),
    );
}

// Selection sort of the eight break parameters, ties in generation order.
fn segment_box_sort(values: array<f32, 8>) -> array<f32, 8> {
    var sorted = values;
    for (var i = 0u; i < 8u; i = i + 1u) {
        var smallest = i;
        for (var j = i + 1u; j < 8u; j = j + 1u) {
            if (sorted[j] < sorted[smallest]) {
                smallest = j;
            }
        }
        let swapped = sorted[i];
        sorted[i] = sorted[smallest];
        sorted[smallest] = swapped;
    }
    return sorted;
}

// Stationary point of the squared distance inside one piece of the segment,
// i.e. between two consecutive break parameters. Outside the box the squared
// distance is piecewise quadratic in `t`; on a piece where the active face set
// is fixed it is `alpha * t^2 + 2 * half_beta * t + const`, so the minimiser is
// `-half_beta / alpha`, clamped to the piece.
fn segment_box_piece_vertex(
    a: vec3<f32>,
    d: vec3<f32>,
    half: vec3<f32>,
    t_lo: f32,
    t_hi: f32,
    t_mid: f32,
) -> f32 {
    let point = a + d * t_mid;
    var alpha = 0.0;
    var half_beta = 0.0;
    for (var axis = 0u; axis < 3u; axis = axis + 1u) {
        let coordinate = axis_component(point, axis);
        let extent = axis_component(half, axis);
        var offset = 0.0;
        if (coordinate > extent) {
            offset = axis_component(a, axis) - extent;
        } else if (coordinate < -extent) {
            offset = axis_component(a, axis) + extent;
        } else {
            // Inert axis: the point is inside this slab, so it contributes
            // nothing to the squared distance.
            continue;
        }
        let direction = axis_component(d, axis);
        alpha = alpha + direction * direction;
        half_beta = half_beta + direction * offset;
    }
    if (alpha <= CAPSULE_AXIS_EPS2) {
        return t_lo;
    }
    return clamp(-half_beta / alpha, t_lo, t_hi);
}

// Parameter of the point on the segment `a`..`b` (in the box frame) closest to
// the box: every slab crossing is a break parameter, and each piece between two
// consecutive breaks contributes its clamped vertex. Candidates update the best
// only on a strict improvement, so ties keep the earlier parameter and both
// paths break ties identically.
fn segment_box_closest_t(a: vec3<f32>, b: vec3<f32>, half: vec3<f32>) -> f32 {
    let d = b - a;
    let cx = segment_box_crossings(a.x, d.x, half.x);
    let cy = segment_box_crossings(a.y, d.y, half.y);
    let cz = segment_box_crossings(a.z, d.z, half.z);
    let breaks = segment_box_sort(
        array<f32, 8>(0.0, 1.0, cx.x, cx.y, cy.x, cy.y, cz.x, cz.y),
    );
    var best_t = breaks[0];
    var best_distance2 = segment_box_distance2(a, d, best_t, half);
    for (var i = 1u; i < 8u; i = i + 1u) {
        let t_lo = breaks[i - 1u];
        let t_hi = breaks[i];
        let distance2_hi = segment_box_distance2(a, d, t_hi, half);
        if (distance2_hi < best_distance2) {
            best_distance2 = distance2_hi;
            best_t = t_hi;
        }
        if (t_hi > t_lo) {
            let t_vertex = segment_box_piece_vertex(
                a, d, half, t_lo, t_hi, 0.5 * (t_lo + t_hi),
            );
            let distance2_vertex = segment_box_distance2(a, d, t_vertex, half);
            if (distance2_vertex < best_distance2) {
                best_distance2 = distance2_vertex;
                best_t = t_vertex;
            }
        }
    }
    return best_t;
}

// Project both capsule endpoints into the box frame, returning them as `start`
// and `end` of a capsule whose radius is unchanged. The normal of the
// resulting contact is therefore expressed in the box frame.
fn capsule_in_box_frame(
    capsule: CapsuleShape,
    center: vec3<f32>,
    axes: array<vec3<f32>, 3>,
) -> CapsuleShape {
    let d0 = capsule.start - center;
    let d1 = capsule.end - center;
    return CapsuleShape(
        vec3<f32>(dot(d0, axes[0]), dot(d0, axes[1]), dot(d0, axes[2])),
        vec3<f32>(dot(d1, axes[0]), dot(d1, axes[1]), dot(d1, axes[2])),
        capsule.radius,
    );
}

// Capsule against box. The normal points from the box toward the capsule (it
// pushes the capsule out), matching `capsule_obb_contact` in
// `crate::narrowphase`.
fn capsule_box_contact(
    capsule: CapsuleShape,
    center: vec3<f32>,
    axes: array<vec3<f32>, 3>,
    half: vec3<f32>,
) -> CapsuleContact {
    var contact = CapsuleContact(vec3<f32>(0.0, 1.0, 0.0), center, 0.0, false);
    let local = capsule_in_box_frame(capsule, center, axes);
    let t = segment_box_closest_t(local.start, local.end, half);
    let axis_point = local.start + (local.end - local.start) * t;
    let nearest = clamp(axis_point, -half, half);
    let diff = axis_point - nearest;
    let distance2 = dot(diff, diff);
    let radius = capsule.radius;
    var normal = vec3<f32>(0.0, 1.0, 0.0);
    var point = nearest;
    var depth = 0.0;
    if (distance2 > CAPSULE_INSIDE_EPS2) {
        // The closest axis point is outside the box: the nearest feature is the
        // clamped point itself.
        let distance = sqrt(distance2);
        if (distance >= radius) {
            return contact;
        }
        normal = diff / distance;
        depth = radius - distance;
    } else {
        // The closest axis point is inside the box: exit through the least
        // penetrated face, exactly as the sphere/box inside branch does.
        let excess = half - abs(axis_point);
        var axis = 0u;
        var least = excess.x;
        if (excess.y < least) {
            least = excess.y;
            axis = 1u;
        }
        if (excess.z < least) {
            least = excess.z;
            axis = 2u;
        }
        let sign = select(-1.0, 1.0, axis_component(axis_point, axis) >= 0.0);
        normal = vec3<f32>(
            select(0.0, sign, axis == 0u),
            select(0.0, sign, axis == 1u),
            select(0.0, sign, axis == 2u),
        );
        let face = sign * axis_component(half, axis);
        point = axis_point;
        if (axis == 0u) {
            point.x = face;
        } else if (axis == 1u) {
            point.y = face;
        } else {
            point.z = face;
        }
        depth = radius + least;
    }
    contact.normal = axes[0] * normal.x + axes[1] * normal.y + axes[2] * normal.z;
    contact.depth = depth;
    contact.point = center + axes[0] * point.x + axes[1] * point.y + axes[2] * point.z;
    contact.hit = true;
    return contact;
}

// Clip the segment `(p0u, p0v)`..`(p1u, p1v)` against the rectangle
// `|u| <= half_u`, `|v| <= half_v`. Returns `(t_enter, t_leave, hit)`: the
// parameters of the retained span, with `hit` zero when the segment misses.
fn capsule_clip_rect(
    p0u: f32,
    p0v: f32,
    p1u: f32,
    p1v: f32,
    half_u: f32,
    half_v: f32,
) -> vec3<f32> {
    let du = p1u - p0u;
    let dv = p1v - p0v;
    var t_enter = 0.0;
    var t_leave = 1.0;
    for (var edge = 0u; edge < 4u; edge = edge + 1u) {
        var p = 0.0;
        var q = 0.0;
        if (edge == 0u) {
            p = -du;
            q = p0u + half_u;
        } else if (edge == 1u) {
            p = du;
            q = half_u - p0u;
        } else if (edge == 2u) {
            p = -dv;
            q = p0v + half_v;
        } else {
            p = dv;
            q = half_v - p0v;
        }
        if (p == 0.0) {
            // Parallel to this edge: either fully inside or fully outside.
            if (q < 0.0) {
                return vec3<f32>(0.0, 0.0, 0.0);
            }
        } else if (p < 0.0) {
            let t = q / p;
            if (t > t_leave) {
                return vec3<f32>(0.0, 0.0, 0.0);
            }
            if (t > t_enter) {
                t_enter = t;
            }
        } else {
            let t = q / p;
            if (t < t_enter) {
                return vec3<f32>(0.0, 0.0, 0.0);
            }
            if (t < t_leave) {
                t_leave = t;
            }
        }
    }
    return vec3<f32>(t_enter, t_leave, 1.0);
}

// Two-point capsule/box manifold, in the resident convention (normal from the
// box toward the capsule). The reference face is the box face whose outward
// normal is most closely aligned with the contact normal; the segment is
// clipped to that face's rectangle and each retained end is lifted onto the
// face. Degenerate cases fall back to the single closest-feature contact, never
// to a fabricated second point.
fn capsule_box_patch(
    capsule: CapsuleShape,
    center: vec3<f32>,
    axes: array<vec3<f32>, 3>,
    half: vec3<f32>,
) -> CapsulePatch {
    let contact = capsule_box_contact(capsule, center, axes, half);
    if (!contact.hit) {
        return empty_capsule_patch();
    }
    let local = capsule_in_box_frame(capsule, center, axes);
    // Express the contact normal in the box frame and pick its dominant axis
    // with ties toward the lower index.
    let box_normal = vec3<f32>(
        dot(contact.normal, axes[0]),
        dot(contact.normal, axes[1]),
        dot(contact.normal, axes[2]),
    );
    var axis = 0u;
    var best = abs(box_normal.x);
    if (abs(box_normal.y) > best) {
        best = abs(box_normal.y);
        axis = 1u;
    }
    if (abs(box_normal.z) > best) {
        axis = 2u;
    }
    let u = (axis + 1u) % 3u;
    let v = (axis + 2u) % 3u;
    let sign = select(-1.0, 1.0, axis_component(box_normal, axis) >= 0.0);
    let clip = capsule_clip_rect(
        axis_component(local.start, u),
        axis_component(local.start, v),
        axis_component(local.end, u),
        axis_component(local.end, v),
        axis_component(half, u),
        axis_component(half, v),
    );
    var result = empty_capsule_patch();
    if (clip.z == 0.0 || clip.y - clip.x <= CAPSULE_CLIP_T_EPS) {
        return single_capsule_patch(contact);
    }
    var face_axis = axes[0];
    if (axis == 1u) {
        face_axis = axes[1];
    } else if (axis == 2u) {
        face_axis = axes[2];
    }
    result.normal = face_axis * sign;
    let face = sign * axis_component(half, axis);
    let span = local.end - local.start;
    var count = 0u;
    for (var end = 0u; end < 2u; end = end + 1u) {
        let t = select(clip.x, clip.y, end == 1u);
        let axis_point = local.start + span * t;
        let above = sign * axis_component(axis_point, axis) - axis_component(half, axis);
        let depth = capsule.radius - above;
        if (depth <= 0.0) {
            continue;
        }
        var point = axis_point;
        if (axis == 0u) {
            point.x = face;
        } else if (axis == 1u) {
            point.y = face;
        } else {
            point.z = face;
        }
        result.points[count] =
            center + axes[0] * point.x + axes[1] * point.y + axes[2] * point.z;
        result.depths[count] = depth;
        count = count + 1u;
    }
    if (count < 2u) {
        // Fewer than two live ends: the single closest-feature contact is the
        // honest answer, exactly as its twin reports it.
        return single_capsule_patch(contact);
    }
    let separation = result.points[1] - result.points[0];
    if (dot(separation, separation) <= CAPSULE_SEP_EPS2) {
        return single_capsule_patch(contact);
    }
    result.count = 2u;
    // Deepest first. The tie tolerance keeps a nearly flat pair in clip order,
    // so the warm start keeps attaching its carried impulse to the same end.
    let tie = 1.0e-5 * max(
        1.0,
        capsule.radius + max(half.x, max(half.y, half.z)),
    );
    if (result.depths[1] > result.depths[0] + tie) {
        let swapped_point = result.points[0];
        result.points[0] = result.points[1];
        result.points[1] = swapped_point;
        let swapped_depth = result.depths[0];
        result.depths[0] = result.depths[1];
        result.depths[1] = swapped_depth;
    }
    return result;
}

// Two-point capsule/capsule manifold for the near-parallel case, normal from
// capsule `a` toward capsule `b`. Two capsules can only share more than one
// contact point when their axes are parallel: the endpoints of `b` are projected
// onto `a`'s axis, that interval is intersected with `a`'s own span, and each
// end of the overlap becomes a corner. Everything else is the single
// closest-feature contact.
fn capsule_capsule_patch(a: CapsuleShape, b: CapsuleShape) -> CapsulePatch {
    let contact = capsule_capsule_contact(a, b);
    if (!contact.hit) {
        return empty_capsule_patch();
    }
    let da = a.end - a.start;
    let db = b.end - b.start;
    let length_a2 = dot(da, da);
    let length_b2 = dot(db, db);
    // A zero-length capsule is a sphere: one contact point only.
    if (length_a2 <= CAPSULE_SEGMENT_EPS2 || length_b2 <= CAPSULE_SEGMENT_EPS2) {
        return single_capsule_patch(contact);
    }
    // Parallel test without normalisation: |cross|^2 against sin^2 * |da|^2 |db|^2.
    let perpendicular = cross(da, db);
    if (dot(perpendicular, perpendicular) > CAPSULE_PARALLEL_SIN2 * length_a2 * length_b2) {
        return single_capsule_patch(contact);
    }
    let length_a = sqrt(length_a2);
    let length_b = sqrt(length_b2);
    let unit_a = da / length_a;
    let unit_b = db / length_b;
    // Project b's endpoints onto a's axis line and intersect with a's span.
    let sb0 = dot(b.start - a.start, unit_a);
    let sb1 = dot(b.end - a.start, unit_a);
    let overlap_lo = max(min(sb0, sb1), 0.0);
    let overlap_hi = min(max(sb0, sb1), length_a);
    if (overlap_hi - overlap_lo <= CAPSULE_OVERLAP_EPS) {
        return single_capsule_patch(contact);
    }
    let ends = array<f32, 2>(overlap_lo, overlap_hi);
    let sum_radius = a.radius + b.radius;
    var result = empty_capsule_patch();
    result.normal = contact.normal;
    var count = 0u;
    for (var end = 0u; end < 2u; end = end + 1u) {
        let on_a = a.start + unit_a * ends[end];
        // `unit_b` is unit length, so the projection is a length clamped to b.
        let on_b = b.start + unit_b * clamp(dot(on_a - b.start, unit_b), 0.0, length_b);
        let delta = on_b - on_a;
        let distance2 = dot(delta, delta);
        var distance = 0.0;
        if (distance2 > CAPSULE_COINCIDENT_EPS2) {
            distance = sqrt(distance2);
        }
        let depth = sum_radius - distance;
        if (depth <= 0.0) {
            continue;
        }
        result.points[count] = on_a + contact.normal * (a.radius - depth * 0.5);
        result.depths[count] = depth;
        count = count + 1u;
    }
    if (count < 2u) {
        return single_capsule_patch(contact);
    }
    let separation = result.points[1] - result.points[0];
    if (dot(separation, separation) <= CAPSULE_SEP_EPS2) {
        // The two ends collapsed onto one point: report it once.
        return single_capsule_patch(contact);
    }
    result.count = 2u;
    let tie = 1.0e-5 * max(1.0, sum_radius + length_a);
    if (result.depths[1] > result.depths[0] + tie) {
        let swapped_point = result.points[0];
        result.points[0] = result.points[1];
        result.points[1] = swapped_point;
        let swapped_depth = result.depths[0];
        result.depths[0] = result.depths[1];
        result.depths[1] = swapped_depth;
    }
    return result;
}

// Resolves one candidate pair into a contact manifold in place.
//
// Supported pairs are every combination of sphere, box and capsule, plus
// halfspace against any of the three -- the shapes whose analytic manifold is
// exact. Two halfspaces have no manifold at all (and are rejected before the
// scene is uploaded), so the only way to reach the final branch is a device-side
// regression; it raises the unsupported flag instead of falling back to a
// silently wrong contact.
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
        // Depth difference below which two corners count as tied. A level box
        // gives its four bottom corners bitwise-identical depths, but once the
        // box has tilted by a hair the depths differ by a few ULP and a strict
        // compare reorders the points from frame to frame. The warm start keys
        // its carried impulse by point index, so that churn would hand last
        // frame's impulse to a different corner; keeping ties in corner
        // enumeration order pins the identity instead.
        let tie = 1.0e-5 * max(1.0, max(half.x, max(half.y, half.z)));
        // Keep the four deepest penetrating corners, ordered by depth.
        for (var corner = 0u; corner < 8u; corner = corner + 1u) {
            let sx = select(-1.0, 1.0, (corner & 1u) != 0u);
            let sy = select(-1.0, 1.0, (corner & 2u) != 0u);
            let sz = select(-1.0, 1.0, (corner & 4u) != 0u);
            let world = a.pos.xyz
                + axes[0] * (half.x * sx)
                + axes[1] * (half.y * sy)
                + axes[2] * (half.z * sz);
            // Penetration of this corner, not its height above the plane. The
            // halfspace's solid is `dot(x, n) <= offset`, so a corner inside it
            // satisfies `offset - dot(world, n) > 0`. Taking the height instead
            // (the sign this kernel shipped with, unexercised) keeps the four
            // corners *above* the plane and reports a full box-height of
            // penetration, which launches a resting box upward.
            let depth = b.shape.w - dot(world, pn);
            if (depth <= 0.0) {
                continue;
            }
            if (count < MAX_POINTS) {
                points[count] = world;
                depths[count] = depth;
                count = count + 1u;
                var k = count - 1u;
                while (k > 0u && depths[k - 1u] + tie < depths[k]) {
                    let sw = points[k - 1u];
                    points[k - 1u] = points[k];
                    points[k] = sw;
                    let sd = depths[k - 1u];
                    depths[k - 1u] = depths[k];
                    depths[k] = sd;
                    k = k - 1u;
                }
            } else if (depth > depths[MAX_POINTS - 1u] + tie) {
                points[MAX_POINTS - 1u] = world;
                depths[MAX_POINTS - 1u] = depth;
                var k = MAX_POINTS - 1u;
                while (k > 0u && depths[k - 1u] + tie < depths[k]) {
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
    } else if (ka == SHAPE_SPHERE && kb == SHAPE_BOX) {
        let contact = box_sphere_contact(
            a.pos.xyz, a.shape.x, b.pos.xyz, b.rot, b.shape.xyz,
        );
        if (!contact.hit) {
            return;
        }
        normal = contact.normal;
        count = 1u;
        points[0] = contact.point;
        depths[0] = contact.depth;
    } else if (ka == SHAPE_BOX && kb == SHAPE_SPHERE) {
        let contact = box_sphere_contact(
            b.pos.xyz, b.shape.x, a.pos.xyz, a.rot, a.shape.xyz,
        );
        if (!contact.hit) {
            return;
        }
        normal = -contact.normal;
        count = 1u;
        points[0] = contact.point;
        depths[0] = contact.depth;
    } else if (ka == SHAPE_BOX && kb == SHAPE_BOX) {
        let box_patch = box_box_manifold(
            a.pos.xyz, box_axes(a.rot), a.shape.xyz,
            b.pos.xyz, box_axes(b.rot), b.shape.xyz,
        );
        if (box_patch.count == 0u) {
            return;
        }
        normal = box_patch.normal;
        count = box_patch.count;
        for (var j = 0u; j < MAX_POINTS; j = j + 1u) {
            if (j < count) {
                points[j] = box_patch.points[j];
                depths[j] = box_patch.depths[j];
            }
        }
    } else if (ka == SHAPE_SPHERE && kb == SHAPE_CAPSULE) {
        let contact = capsule_sphere_contact(capsule_shape(b), a.pos.xyz, a.shape.x);
        if (!contact.hit) {
            return;
        }
        // The helper points from the capsule toward the sphere, which is b
        // toward a here: already the resident convention.
        normal = contact.normal;
        count = 1u;
        points[0] = contact.point;
        depths[0] = contact.depth;
    } else if (ka == SHAPE_CAPSULE && kb == SHAPE_SPHERE) {
        let contact = capsule_sphere_contact(capsule_shape(a), b.pos.xyz, b.shape.x);
        if (!contact.hit) {
            return;
        }
        // Capsule toward sphere is a toward b, so the resident normal reverses.
        normal = -contact.normal;
        count = 1u;
        points[0] = contact.point;
        depths[0] = contact.depth;
    } else if (ka == SHAPE_CAPSULE && kb == SHAPE_HALFSPACE) {
        let segment = capsule_shape(a);
        let pn = b.shape.xyz;
        let radius = segment.radius;
        let span = segment.end - segment.start;
        let degenerate = dot(span, span) <= CAPSULE_SEGMENT_EPS2;
        // Same stable tie-break as the box/halfspace arm: a capsule lying flat in
        // the plane gives both ends bitwise-identical depths, and the warm start
        // keys its carried impulse by point index, so near-ties must keep the
        // axis order instead of churning between the two ends.
        let tie = 1.0e-5 * max(1.0, radius + length(span));
        for (var end = 0u; end < 2u; end = end + 1u) {
            if (end == 1u && degenerate) {
                break;
            }
            let endpoint = select(segment.start, segment.end, end == 1u);
            let above = dot(endpoint, pn) - b.shape.w;
            let depth = radius - above;
            if (depth <= 0.0) {
                continue;
            }
            points[count] = endpoint - pn * above;
            depths[count] = depth;
            count = count + 1u;
            var k = count - 1u;
            while (k > 0u && depths[k - 1u] + tie < depths[k]) {
                let sw = points[k - 1u];
                points[k - 1u] = points[k];
                points[k] = sw;
                let sd = depths[k - 1u];
                depths[k - 1u] = depths[k];
                depths[k] = sd;
                k = k - 1u;
            }
        }
        if (count == 0u) {
            return;
        }
        normal = pn;
    } else if (ka == SHAPE_CAPSULE && kb == SHAPE_BOX) {
        let capsule_patch = capsule_box_patch(
            capsule_shape(a), b.pos.xyz, box_axes(b.rot), b.shape.xyz,
        );
        if (capsule_patch.count == 0u) {
            return;
        }
        // The helper points from the box toward the capsule, i.e. b toward a.
        normal = capsule_patch.normal;
        count = capsule_patch.count;
        for (var j = 0u; j < MAX_POINTS; j = j + 1u) {
            if (j < count) {
                points[j] = capsule_patch.points[j];
                depths[j] = capsule_patch.depths[j];
            }
        }
    } else if (ka == SHAPE_BOX && kb == SHAPE_CAPSULE) {
        let capsule_patch = capsule_box_patch(
            capsule_shape(b), a.pos.xyz, box_axes(a.rot), a.shape.xyz,
        );
        if (capsule_patch.count == 0u) {
            return;
        }
        // Box toward capsule is a toward b here, so the resident normal reverses.
        normal = -capsule_patch.normal;
        count = capsule_patch.count;
        for (var j = 0u; j < MAX_POINTS; j = j + 1u) {
            if (j < count) {
                points[j] = capsule_patch.points[j];
                depths[j] = capsule_patch.depths[j];
            }
        }
    } else if (ka == SHAPE_CAPSULE && kb == SHAPE_CAPSULE) {
        let capsule_patch = capsule_capsule_patch(capsule_shape(a), capsule_shape(b));
        if (capsule_patch.count == 0u) {
            return;
        }
        // The helper points from its first capsule toward its second, i.e. a
        // toward b here, so the resident normal reverses.
        normal = -capsule_patch.normal;
        count = capsule_patch.count;
        for (var j = 0u; j < MAX_POINTS; j = j + 1u) {
            if (j < count) {
                points[j] = capsule_patch.points[j];
                depths[j] = capsule_patch.depths[j];
            }
        }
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

// Number of contact points the incidence build gave body `i` this frame.
fn incident_points(i: u32) -> u32 {
    var start = atomicLoad(&body_counts[i]);
    var end = atomicLoad(&body_counts[i + 1u]);
    if (end > params.limits.x) {
        end = params.limits.x;
    }
    if (start > end) {
        start = end;
    }
    return end - start;
}

// Under-relaxation factor of the parallel (Jacobi) velocity update.
//
// This solver evaluates every contact against one shared velocity snapshot and
// then sums the resulting impulses into the bodies (`gather_apply`). A body that
// carries `n` points therefore responds to an iteration with `n` times the
// impulse it takes to stop it: the plain update `dLambda = -m_eff (vn + bias)` has
// a gain of `n * mass_scale`, so for any manifold with two or more points it is
// not a contraction. It does not converge -- it rings. The accumulator swings
// between zero and `n` times the equilibrium impulse, the box hovers on a
// fraction of the contact slop instead of settling into it, nothing damps the
// angular velocity, and any ULP-level asymmetry between the corners of a yawed
// box is amplified by the same gain into spin and lateral creep every frame.
//
// Scaling the applied delta by `1/n` puts the gain back at `mass_scale` -- the
// value the sequential CPU reference has, where a sweep sees the velocity its
// own previous contact just produced. The fixed point is untouched (an
// under-relaxed step is zero exactly where the unrelaxed step is zero), the
// accumulator still means "the impulse actually applied", so warm starting and
// the friction clamp keep their meaning, and a symmetric `n`-point manifold
// converges in a single iteration because the `n` relaxed steps sum to the one
// full step. Scaling only the delta, and not the effective mass, is what keeps
// the soft constraint's damping term (`impulse_scale * impulse`) consistent:
// scaling the mass instead raises the gain by `n^2` and destabilises the bias.
fn jacobi_relaxation(i: u32, j: u32) -> f32 {
    let contacts = max(incident_points(i), incident_points(j));
    if (contacts <= 1u) {
        return 1.0;
    }
    return 1.0 / f32(contacts);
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
    let relax = select(1.0, jacobi_relaxation(manifold.ab.x, manifold.ab.y), use_bias);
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
        let raw = (-normal_mass * mass_scale * (vn + bias)
            - impulse_scale * point.impulse.x) * relax;
        let accumulated = max(point.impulse.x + raw, 0.0);
        let applied_normal = accumulated - point.impulse.x;
        point.impulse.x = accumulated;

        var impulse = normal * applied_normal;
        let k_t1 = effective_inverse_mass(a, b, ra, rb, tangents.t0);
        let k_t2 = effective_inverse_mass(a, b, ra, rb, tangents.t1);
        if (k_t1 > EPSILON && k_t2 > EPSILON) {
            let delta1 = -dot(relative, tangents.t0) / k_t1 * relax;
            let delta2 = -dot(relative, tangents.t1) / k_t2 * relax;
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
