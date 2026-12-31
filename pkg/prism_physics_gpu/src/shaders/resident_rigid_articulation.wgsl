// Articulation-aware sleeping for the device-resident rigid world: the passes
// that let a joint-connected island sleep as one unit and wake as one unit.
//
// # Why this is a separate module
//
// `resident_rigid_step.wgsl` decides sleep per body from that body's own
// velocity. On an articulated scene that test never fires: an island in resting
// contact keeps a small relative swing across its joints, so at least one body
// of every chain is always above the threshold and no body of the chain ever
// finishes its quiet time. Sleeping is an *island* property, not a body
// property, so the decision needs the joint table and the connectivity the joint
// table implies — neither of which the contact module has. Keeping the passes
// here also means the contact module's per-scene determinism argument is
// untouched: with no joints authored this module is never dispatched.
//
// # The criterion
//
// A body that carries no incident joint is quiet under exactly the rule
// `sleep_update` uses (its own linear and angular speed below the thresholds), so
// every unjointed scene keeps its previous trajectory bit for bit. A body that
// carries joints is quiet when, for *every* incident joint, the relative velocity
// of the two bodies at that joint's anchors is below the linear threshold:
//
//     v_anchor(i) = lin_i + ang_i x (rot_i * anchor_i)
//     quiet(i)  = for all incident j: |v_anchor(i) - v_anchor(neighbour)|^2 <= lin^2
//
// The anchor point is the quantity the joint solve actually drives to zero, so it
// is the quantity that converges on an articulated chain. A body's own centre
// velocity does not: the feet of a settled ragdoll carry the largest residual of
// the whole body set while the chain as a whole is at rest.
//
// # The invariant
//
//   No joint row ever connects an awake dynamic body to an asleep dynamic body.
//
// Two passes keep it, and they are the reason a gated frame is sound:
//
// - Promotion is island-atomic. `articulation_promote` freezes an island only
//   when the *minimum* quiet timer over its awake dynamic bodies has reached the
//   sleep time, and it freezes every body of the island in the same pass. A
//   body-by-body promotion would be undone the moment its still-awake partner
//   re-woke it, and the scene would never gate at all.
//
// - Waking is island-wide. `articulation_wake` requests a wake for every asleep
//   dynamic body of any island that has one awake dynamic body, and it runs
//   before `wake_apply` consumes the requests, so the whole island takes part in
//   the same frame. Because the pass covers a whole island rather than one hop of
//   it, a poke on one end of a chain wakes the far end in the same frame with no
//   hop count to tune.
//
// The island is the joint-connected component of the immutable joint table, baked
// by the host once at construction: each component is a contiguous slab of
// `component_bodies`, `component_offsets` holds the slab boundaries. The 3-state
// machine is therefore: awake island (promotion pending) -> asleep island ->
// (any wake request) -> awake island.
//
// # Soundness and its one gap
//
// The anchor criterion alone is satisfied by free fall: a dropped chain has zero
// relative anchor velocity because every link accelerates equally. Promotion
// therefore also requires that the island is not travelling: the magnitude of the
// mean linear velocity over the island's awake dynamic bodies must stay below the
// sleep linear threshold. A chain falling, sliding or swinging as a whole fails
// that test; an island whose centre of mass is stationary but which rotates about
// it (a tumbling chain in free space, with no support and no joint to a static
// body) still passes it and may sleep. That gap is deliberate and documented:
// closing it would need a support bit that only a contact or a static joint can
// raise, and a ragdoll resting in a pile of itself has neither.
//
// # Determinism
//
// Every decision is an ordered scan over host-baked integer lists: one thread
// walks one island's body slab in ascending body order, so the mean velocity is a
// fixed-order `f32` sum, the minimum timer is an exact comparison, and no atomic
// decides anything (`atomicOr` on `wake_flags` only sets one flag). Islands are
// disjoint body sets, so no two invocations touch the same body and the result
// does not depend on scheduling. Cost is O(island size) per island: a ragdoll is
// one invocation over sixteen bodies, and the passes are sized by the body count
// and the island count rather than by anything the host reads back.

const FLAG_DYNAMIC: u32 = 1u;
const FLAG_ASLEEP: u32 = 2u;
const FLAG_WAKE: u32 = 4u;

struct ArticulationParams {
    // x body count, y body capacity, z island count, w joint count.
    counts: vec4<u32>,
    // x frame duration, y sleep linear velocity squared, z sleep angular velocity
    // squared, w quiet time a body must accumulate before its island may sleep.
    info: vec4<f32>,
};

// Mirrors `GpuBody` in `rigid/resident/layout.rs`, 176 bytes.
struct Body {
    // xyz centre of mass, w quiet timer.
    pos: vec4<f32>,
    rot: vec4<f32>,
    lin: vec4<f32>,
    ang: vec4<f32>,
    inv_inertia: vec4<f32>,
    shape: vec4<f32>,
    shape_ext: vec4<f32>,
    pos0: vec4<f32>,
    rot0: vec4<f32>,
    // x inverse mass, y friction, z restitution.
    material: vec4<f32>,
    // x flags, y shape kind.
    flags: vec4<u32>,
};

// Mirrors `GpuJoint` in `rigid/resident/layout.rs`, 144 bytes. Only the body pair
// and the two anchors are read here; the remaining fields are part of the layout
// and cannot be omitted.
struct Joint {
    // x body a, y body b, z kind, w flags.
    ab: vec4<u32>,
    // Anchor on body a, in body a's frame.
    anchor_a: vec4<f32>,
    // Anchor on body b, in body b's frame.
    anchor_b: vec4<f32>,
    // Hinge axis in body a's frame (unit).
    axis_a: vec4<f32>,
    // The same world direction expressed in body b's frame (unit).
    axis_b: vec4<f32>,
    rest_a: vec4<f32>,
    rest_b: vec4<f32>,
    // x lower stop, y upper stop, z cone half-angle, w reserved.
    limit: vec4<f32>,
    // x target relative angular velocity, y maximum effort, zw reserved.
    motor: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: ArticulationParams;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read> joints: array<Joint>;
// Per-body incident-joint slab: `body_joint_offsets[i]..body_joint_offsets[i+1]`
// holds ascending joint indices.
@group(0) @binding(3) var<storage, read> body_joints: array<u32>;
@group(0) @binding(4) var<storage, read> body_joint_offsets: array<u32>;
// Per-island body slab: `component_offsets[c]..component_offsets[c+1]` holds
// ascending body indices.
@group(0) @binding(5) var<storage, read> component_bodies: array<u32>;
@group(0) @binding(6) var<storage, read> component_offsets: array<u32>;
// The request table `wake_apply` consumes; the narrow phase fills it for contacts.
@group(0) @binding(7) var<storage, read_write> wake_flags: array<atomic<u32>>;

// ---------------------------------------------------------------------------
// Quaternion and body helpers, identical to the contact and joint modules
// ---------------------------------------------------------------------------

fn q_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let u = q.xyz;
    let s = q.w;
    return 2.0 * dot(u, v) * u + (s * s - dot(u, u)) * v + 2.0 * s * cross(u, v);
}

fn arm_velocity(body: Body, arm: vec3<f32>) -> vec3<f32> {
    return body.lin.xyz + cross(body.ang.xyz, arm);
}

// Whether `index` is quiet for this frame, under the articulated criterion.
fn quiet(index: u32, body: Body) -> bool {
    let first = body_joint_offsets[index];
    let last = body_joint_offsets[index + 1u];
    if (first == last) {
        let lin2 = dot(body.lin.xyz, body.lin.xyz);
        let ang2 = dot(body.ang.xyz, body.ang.xyz);
        return lin2 <= params.info.y && ang2 <= params.info.z;
    }
    for (var k = first; k < last; k = k + 1u) {
        let joint = joints[body_joints[k]];
        // The CSR lists this body's incident joints, so it is one of the two
        // endpoints; the other one is the neighbour the anchor shares with.
        // Spelled as explicit branches rather than `select` because the pairing
        // of three values (the neighbour, this body's anchor, the neighbour's
        // anchor) is easy to get subtly wrong with a vector select, and getting it
        // wrong silently compares velocities at two *different* points of the
        // joint: the residual then never converges, and the island never sleeps.
        var other = joint.ab.x;
        var own_anchor = joint.anchor_a.xyz;
        var other_anchor = joint.anchor_b.xyz;
        if (joint.ab.x != index) {
            other = joint.ab.y;
            own_anchor = joint.anchor_b.xyz;
            other_anchor = joint.anchor_a.xyz;
        }
        let neighbour = bodies[other];
        let va = arm_velocity(body, q_rot(body.rot, own_anchor));
        let vb = arm_velocity(neighbour, q_rot(neighbour.rot, other_anchor));
        let relative = va - vb;
        if (dot(relative, relative) > params.info.y) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Per-body quiet timer
// ---------------------------------------------------------------------------

// Advances one body's quiet timer under the articulated criterion and freezes a
// body that is not dynamic. This is `sleep_update`'s job split in two: the timer
// advances here, the freeze decision belongs to `articulation_promote`, because a
// body may only be frozen together with the rest of its island.
//
// The timer saturates at the sleep time. That keeps the value bounded however
// long a scene runs, and makes the island test an exact equality against the
// threshold instead of an open-ended comparison.
@compute @workgroup_size(64)
fn articulation_tick(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.counts.x) {
        return;
    }
    var body = bodies[i];
    var flags = body.flags.x;
    var timer = body.pos.w;

    if ((flags & FLAG_DYNAMIC) == 0u) {
        body.flags.x = flags | FLAG_ASLEEP;
        body.pos = vec4<f32>(body.pos.xyz, 0.0);
        bodies[i] = body;
        return;
    }

    if ((flags & FLAG_ASLEEP) == 0u) {
        if (quiet(i, body)) {
            timer = min(timer + params.info.x, params.info.w);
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
// Island wake and island promotion
// ---------------------------------------------------------------------------

// Wakes a whole island when any of its dynamic bodies is awake.
//
// Runs after the narrow phase (so a contact wake counts, whether it landed in the
// body flags of a previous frame or only in this frame's request table) and before
// `wake_apply` (so the whole island is awake for the joint rows and the solve of
// this same frame). Islands are disjoint, so the request writes cannot race.
@compute @workgroup_size(64)
fn articulation_wake(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= params.counts.z) {
        return;
    }
    let first = component_offsets[c];
    let last = component_offsets[c + 1u];

    var awake = false;
    for (var k = first; k < last; k = k + 1u) {
        let i = component_bodies[k];
        let flags = bodies[i].flags.x;
        if ((flags & FLAG_DYNAMIC) == 0u) {
            continue;
        }
        if ((flags & FLAG_ASLEEP) == 0u || (atomicLoad(&wake_flags[i]) & FLAG_WAKE) != 0u) {
            awake = true;
            break;
        }
    }
    if (!awake) {
        return;
    }

    for (var k = first; k < last; k = k + 1u) {
        let i = component_bodies[k];
        let flags = bodies[i].flags.x;
        if ((flags & FLAG_DYNAMIC) == 0u || (flags & FLAG_ASLEEP) == 0u) {
            continue;
        }
        atomicOr(&wake_flags[i], FLAG_WAKE);
    }
}

// Freezes an island once every one of its awake dynamic bodies has been quiet for
// the full sleep time and the island is not travelling as a whole.
//
// One thread per island walks the island's body slab twice: the first pass takes
// the minimum timer and the mean velocity over the awake dynamic bodies, the
// second freezes all of them. The two passes are what make the decision atomic
// with respect to the invariant: the island is frozen in one step, never body by
// body.
//
// The mean-velocity gate is the answer to "a chain in free fall is quiet at its
// anchors": a falling or sliding island has a non-zero mean velocity, a resting
// one does not. It is measured over the island, not per body, so a chain that
// rests while one link still drifts is still caught by the timer of that link.
@compute @workgroup_size(64)
fn articulation_promote(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= params.counts.z) {
        return;
    }
    let first = component_offsets[c];
    let last = component_offsets[c + 1u];

    // The tick saturates every timer at the sleep time, so starting the minimum
    // there is the same as starting it at infinity and then comparing.
    var min_timer = params.info.w;
    var sum = vec3<f32>(0.0);
    var moving = 0u;
    for (var k = first; k < last; k = k + 1u) {
        let body = bodies[component_bodies[k]];
        if ((body.flags.x & FLAG_DYNAMIC) == 0u || (body.flags.x & FLAG_ASLEEP) != 0u) {
            continue;
        }
        min_timer = min(min_timer, body.pos.w);
        sum = sum + body.lin.xyz;
        moving = moving + 1u;
    }
    if (moving == 0u || min_timer < params.info.w) {
        return;
    }
    let mean = sum / f32(moving);
    if (dot(mean, mean) > params.info.y) {
        return;
    }

    for (var k = first; k < last; k = k + 1u) {
        let i = component_bodies[k];
        var body = bodies[i];
        if ((body.flags.x & FLAG_DYNAMIC) == 0u || (body.flags.x & FLAG_ASLEEP) != 0u) {
            continue;
        }
        body.flags.x = body.flags.x | FLAG_ASLEEP;
        body.lin = vec4<f32>(0.0);
        body.ang = vec4<f32>(0.0);
        bodies[i] = body;
    }
}
