// Joint kernels for the device-resident rigid world: the constraint rows a
// `ResidentJoint` contributes, their warm start, and their velocity solve.
//
// # Why a separate module
//
// The contact module owns one pair table with one point count per pair; a joint
// table is a different shape (a fixed row set per joint, an immutable slot map)
// and its passes read and write nothing the contact passes touch. Keeping it in
// its own module means `resident_rigid_step.wgsl` is not edited at all, so the
// contact path's determinism argument and its measured cost stay untouched: with
// no joints authored every one of these dispatches is zero-sized.
//
// # Determinism
//
// Same contract as the contact solve, for the same reason. One work-item solves
// one joint against the velocities at the start of the iteration (Jacobi across
// joints) and writes only that joint's own applied impulse rows. The bodies are
// then updated by a gather pass that sums each body's joint rows in the fixed
// ascending `(joint, row, side)` order the per-body sort produced, so a body's
// velocity update is a deterministic sum of identical terms no matter how the
// scheduler interleaves workgroups.
//
// # The point constraint is a 3x3 block, not three scalar rows
//
// A ball joint constrains three linear degrees of freedom, and the effective
// mass matrix of those three rows is not diagonal: each axis couples into the
// other two through the body's inertia. Solving the three rows independently
// converges slowly and, on a ragdoll whose limbs carry large lever arms, visibly
// jitters. The three rows are therefore solved as one 3x3 block per joint, with
// the block's impulse then emitted as three rows so the gather stays generic.
// Across joints the block solve is still Jacobi: every joint reads the same
// iteration-start velocities.
//
// # Warm start
//
// The accumulated impulse lives in the joint's own slot and the joint table is
// immutable, so the slot map cannot shift the way the contact pair map can: no
// transfer pass and no identity check are needed. A joint that goes inert (both
// bodies frozen) zeroes its accumulator, so it cannot wake up and shove.

const EPSILON: f32 = 1.1920929e-7;
const MAX_RECOVERY_SPEED: f32 = 3.0;

// One row per point-constraint axis. Rows above this are reserved for the
// angular rows (hinge basis, limit, motor); the row packing keeps four bits for
// the row index, so `MAX_ROWS` may not exceed 16.
const MAX_ROWS: u32 = 8u;
const POINT_ROWS: u32 = 3u;

const JOINT_KIND_BALL: u32 = 0u;
const JOINT_KIND_REVOLUTE: u32 = 1u;
// A retired slot: runtime removal stamps this tag and the kernels skip it.
const JOINT_KIND_DEAD: u32 = 2u;
const JOINT_FLAG_LIMIT: u32 = 1u;
const JOINT_FLAG_MOTOR: u32 = 2u;

const SHAPE_SPHERE: u32 = 0u;
const SHAPE_BOX: u32 = 1u;
const SHAPE_HALFSPACE: u32 = 2u;
const SHAPE_CAPSULE: u32 = 3u;

const FLAG_DYNAMIC: u32 = 1u;
const FLAG_ASLEEP: u32 = 2u;

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

struct JointParams {
    // x joint count, y body count, z joint row capacity, w rows per joint.
    counts: vec4<u32>,
    // x bias rate, y mass scale, z impulse scale, w reserved.
    info: vec4<f32>,
};

// Mirrors `GpuJoint` in `rigid/resident/layout.rs`, 144 bytes.
struct Joint {
    // x body a, y body b, z kind, w flags.
    ab: vec4<u32>,
    // Anchor on body a, in body a's frame.
    anchor_a: vec4<f32>,
    // Anchor on body b, in body b's frame.
    anchor_b: vec4<f32>,
    // Hinge axis in body a's frame (unit).
    axis_a: vec4<f32>,
    // The same world direction expressed in body b's frame (unit), derived at
    // pack time so the two agree at construction.
    axis_b: vec4<f32>,
    // Body a's construction orientation.
    rest_a: vec4<f32>,
    // Body b's construction orientation.
    rest_b: vec4<f32>,
    // x lower stop, y upper stop, z cone half-angle, w reserved.
    limit: vec4<f32>,
    // x target relative angular velocity, y maximum effort, zw reserved.
    motor: vec4<f32>,
};

// Mirrors `Body` in `resident_rigid_step.wgsl`.
struct Body {
    pos: vec4<f32>,
    rot: vec4<f32>,
    lin: vec4<f32>,
    ang: vec4<f32>,
    inv_inertia: vec4<f32>,
    shape: vec4<f32>,
    shape_ext: vec4<f32>,
    pos0: vec4<f32>,
    rot0: vec4<f32>,
    material: vec4<f32>,
    flags: vec4<u32>,
};

// Mirrors `Impulse` in `resident_rigid_step.wgsl`, 48 bytes, so the joint and
// contact applied-impulse buffers have the same layout.
struct Impulse {
    p: vec4<f32>,
    torque_a: vec4<f32>,
    torque_b: vec4<f32>,
};

// Mirrors `GpuJointImpulse`, 32 bytes: the accumulated impulse of one joint.
struct JointImpulse {
    // xyz accumulated point-constraint impulse (world space).
    linear: vec4<f32>,
    // x first hinge-basis accumulator, y second, z motor, w reserved.
    angular: vec4<f32>,
};

// ---------------------------------------------------------------------------
// Bindings
// ---------------------------------------------------------------------------

@group(0) @binding(0) var<uniform> params: JointParams;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read> joints: array<Joint>;
// Accumulated impulse per joint slot (warm start state).
@group(0) @binding(3) var<storage, read_write> joint_impulses: array<JointImpulse>;
// This iteration's applied impulse per `(joint, row)`.
@group(0) @binding(4) var<storage, read_write> joint_pairs: array<Impulse>;
// Per-body packed `(joint, row, side)` rows.
@group(0) @binding(5) var<storage, read_write> joint_rows: array<u32>;
// Per-body row offsets: atomic counts, replaced in place by the scan.
@group(0) @binding(6) var<storage, read_write> joint_row_counts: array<atomic<u32>>;
// Per-body fill cursors.
@group(0) @binding(7) var<storage, read_write> joint_row_tails: array<atomic<u32>>;
// Per-body number of incident joints, for the Jacobi under-relaxation.
@group(0) @binding(8) var<storage, read_write> joint_fanout: array<atomic<u32>>;

// ---------------------------------------------------------------------------
// Quaternion and body helpers, byte-for-byte the contact module's arithmetic
// ---------------------------------------------------------------------------

fn q_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y + a.y * b.w + a.z * b.x - a.x * b.z,
        a.w * b.z + a.z * b.w + a.x * b.y - a.y * b.x,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    );
}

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

fn frozen(body: Body) -> bool {
    return (body.flags.x & FLAG_ASLEEP) != 0u || body.material.x <= 0.0;
}

fn inv_mass_of(body: Body) -> f32 {
    if (frozen(body)) {
        return 0.0;
    }
    return body.material.x;
}

fn inv_inertia_apply(body: Body, v: vec3<f32>) -> vec3<f32> {
    if (frozen(body)) {
        return vec3<f32>(0.0);
    }
    let local = q_rot(q_conj(body.rot), v);
    return q_rot(body.rot, body.inv_inertia.xyz * local);
}

fn contact_arm(body: Body, local: vec3<f32>) -> vec3<f32> {
    return q_rot(body.rot, local);
}

fn arm_velocity(body: Body, arm: vec3<f32>) -> vec3<f32> {
    return body.lin.xyz + cross(body.ang.xyz, arm);
}

// Inverts a 3x3 matrix by its adjugate. A singular block (both bodies frozen, or
// a joint that constrains nothing) returns zero, which the caller treats as "no
// impulse" rather than as a divide by zero.
fn inverse3(m: mat3x3<f32>) -> mat3x3<f32> {
    let c0 = m[0];
    let c1 = m[1];
    let c2 = m[2];
    let r0 = cross(c1, c2);
    let r1 = cross(c2, c0);
    let r2 = cross(c0, c1);
    let det = dot(c0, r0);
    if (abs(det) < 1e-12) {
        return mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    }
    let inv_det = 1.0 / det;
    return mat3x3<f32>(
        vec3<f32>(r0.x, r1.x, r2.x) * inv_det,
        vec3<f32>(r0.y, r1.y, r2.y) * inv_det,
        vec3<f32>(r0.z, r1.z, r2.z) * inv_det,
    );
}

// One column of the point constraint's effective mass matrix for direction `d`:
// the linear term plus both bodies' angular response, exactly the scalar
// `effective_inverse_mass` the contact solver uses, generalised to a full block.
fn point_mass_column(a: Body, b: Body, ra: vec3<f32>, rb: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    let linear = (inv_mass_of(a) + inv_mass_of(b)) * d;
    let angular_a = cross(inv_inertia_apply(a, cross(ra, d)), ra);
    let angular_b = cross(inv_inertia_apply(b, cross(rb, d)), rb);
    return linear + angular_a + angular_b;
}

fn body_fanout(index: u32) -> u32 {
    return atomicLoad(&joint_fanout[index]);
}

// ---------------------------------------------------------------------------
// Per-body joint-row incidence: count, scan (host records it), fill, sort
// ---------------------------------------------------------------------------

// Rows this joint contributes to the per-body incidence table. Every joint
// reserves the full set rather than only the rows its kind uses: the table is
// sized once at construction from `MAX_ROWS` per slot, the passes that fill it
// would otherwise need one branch per kind, and the surplus rows are zeroed
// impulses the gather adds and discards. A ball joint therefore carries five
// unused rows per body; at the capacities this stage is built for that is a few
// hundred kilobytes, and a uniform table keeps the fill and gather passes free
// of kind-dependent control flow.
fn row_count(joint: Joint) -> u32 {
    // A retired slot owns no rows. Every caller below also returns early on
    // `retired`, so this is belt and braces: it keeps a hole in the table from
    // contributing rows even if a future pass forgets the guard.
    if (retired(joint)) {
        return 0u;
    }
    return MAX_ROWS;
}

// True when this slot holds no joint.
//
// A runtime removal stamps `JOINT_KIND_DEAD` into the slot and leaves the rest of
// the entry alone; the kernels below skip such a slot before they touch any
// counter, so a hole costs one dispatch lane and nothing else. That matters for
// more than tidiness: `joint_fanout` divides into every live joint's relaxation
// factor, so a dead slot that incremented it would change how the joint that
// shares a body with the hole is solved.
fn retired(joint: Joint) -> bool {
    return joint.ab.z == JOINT_KIND_DEAD;
}

// Clears the per-body row histogram, its fill cursors and the fanout, for
// `body count + 1` slots: the last slot is the scan's sentinel, which the scan
// overwrites with the total and the fill and apply passes read as `[i + 1]`.
//
// These three arrays are the joint table's own scratch, so the contact module's
// `reset_scratch` does not touch them; clearing here keeps the joint stage
// self-contained, which is what lets `resident_rigid_step.wgsl` stay unedited.
@compute @workgroup_size(64)
fn joint_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i > params.counts.y) {
        return;
    }
    atomicStore(&joint_row_counts[i], 0u);
    atomicStore(&joint_row_tails[i], 0u);
    atomicStore(&joint_fanout[i], 0u);
}

// Counts the rows each body will receive and the number of joints touching it.
@compute @workgroup_size(64)
fn joint_row_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= params.counts.x) {
        return;
    }
    let joint = joints[j];
    if (retired(joint)) {
        return;
    }
    let rows = row_count(joint);
    let a = joint.ab.x;
    let b = joint.ab.y;
    let movable_a = !frozen(bodies[a]);
    let movable_b = !frozen(bodies[b]);
    if (movable_a) {
        atomicAdd(&joint_row_counts[a], rows);
        atomicAdd(&joint_fanout[a], 1u);
    }
    if (movable_b && b != a) {
        atomicAdd(&joint_row_counts[b], rows);
        atomicAdd(&joint_fanout[b], 1u);
    }
}

// Fills each body's joint-row slab with packed `(joint, row, side)` entries.
@compute @workgroup_size(64)
fn joint_row_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= params.counts.x) {
        return;
    }
    let joint = joints[j];
    if (retired(joint)) {
        return;
    }
    let rows = row_count(joint);
    let a = joint.ab.x;
    let b = joint.ab.y;
    let movable_a = !frozen(bodies[a]);
    let movable_b = !frozen(bodies[b]) && b != a;
    for (var r = 0u; r < rows; r = r + 1u) {
        if (movable_a) {
            let at = atomicLoad(&joint_row_counts[a]) + atomicAdd(&joint_row_tails[a], 1u);
            if (at < params.counts.z) {
                joint_rows[at] = (j << 4u) | (r << 1u);
            }
        }
        if (movable_b) {
            let at = atomicLoad(&joint_row_counts[b]) + atomicAdd(&joint_row_tails[b], 1u);
            if (at < params.counts.z) {
                joint_rows[at] = (j << 4u) | (r << 1u) | 1u;
            }
        }
    }
}

// Sorts each body's row slab ascending by `(joint, row, side)` so the gather
// pass sums a fixed sequence of terms.
@compute @workgroup_size(64)
fn joint_row_sort(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.counts.y) {
        return;
    }
    var start = atomicLoad(&joint_row_counts[i]);
    if (start > params.counts.z) {
        start = params.counts.z;
    }
    var end = atomicLoad(&joint_row_counts[i + 1u]);
    if (end > params.counts.z) {
        end = params.counts.z;
    }
    for (var at = start + 1u; at < end; at = at + 1u) {
        let key = joint_rows[at];
        var k = at;
        while (k > start && joint_rows[k - 1u] > key) {
            joint_rows[k] = joint_rows[k - 1u];
            k = k - 1u;
        }
        joint_rows[k] = key;
    }
}

// ---------------------------------------------------------------------------
// Warm start
// ---------------------------------------------------------------------------

// Distributes each joint's accumulated impulse into its own rows so the gather
// pass applies it once, exactly as `warm_start_impulse` does for contacts.
@compute @workgroup_size(64)
fn joint_warm_start(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= params.counts.x) {
        return;
    }
    let joint = joints[j];
    if (retired(joint)) {
        return;
    }
    let a = bodies[joint.ab.x];
    let b = bodies[joint.ab.y];
    var accumulated = joint_impulses[j];
    if (frozen(a) && frozen(b)) {
        accumulated = JointImpulse();
        joint_impulses[j] = accumulated;
    }
    let ra = contact_arm(a, joint.anchor_a.xyz);
    let rb = contact_arm(b, joint.anchor_b.xyz);
    // One row per world axis; the three rows sum to the accumulated impulse.
    write_row(j, 0u, vec3<f32>(accumulated.linear.x, 0.0, 0.0), ra, rb);
    write_row(j, 1u, vec3<f32>(0.0, accumulated.linear.y, 0.0), ra, rb);
    write_row(j, 2u, vec3<f32>(0.0, 0.0, accumulated.linear.z), ra, rb);
    if (joint.ab.z == JOINT_KIND_REVOLUTE) {
        let axis = hinge_axis(joint, a);
        write_torque_row(j, 3u, accumulated.angular.x * hinge_tangent(axis, false));
        write_torque_row(j, 4u, accumulated.angular.y * hinge_tangent(axis, true));
    }
    // The stop cancel and the motor are not warm started: a stop is a unilateral
    // constraint that must not push when it is not violated, and a drive that
    // replayed last substep's effort would inject momentum it did not earn.
    clear_rows(j, 5u);
    // Row 7 carries this substep's passive damping. It is applied exactly once —
    // here, before the iterations — and zeroed by every solve below, so the later
    // gathers in the same substep see nothing. A coefficient of zero leaves the
    // row as `clear_rows` left it, which is what keeps an undamped scene
    // bit-identical.
    let damping = damping_torque(joint, a, b);
    if (any(damping != vec3<f32>(0.0))) {
        write_torque_row(j, 7u, damping);
    }
}

// A row that carries a pure torque: no linear impulse, and the same torque on
// both bodies so the gather's standard `+torque_a` / `-torque_b` yields
// `+inv_inertia_a * torque` on a and the opposite on b.
fn write_torque_row(j: u32, row: u32, torque: vec3<f32>) {
    let slot = j * MAX_ROWS + row;
    joint_pairs[slot].p = vec4<f32>(0.0);
    joint_pairs[slot].torque_a = vec4<f32>(torque, 0.0);
    joint_pairs[slot].torque_b = vec4<f32>(torque, 0.0);
}

fn write_row(j: u32, row: u32, impulse: vec3<f32>, ra: vec3<f32>, rb: vec3<f32>) {
    let slot = j * MAX_ROWS + row;
    joint_pairs[slot].p = vec4<f32>(impulse, 0.0);
    joint_pairs[slot].torque_a = vec4<f32>(cross(ra, impulse), 0.0);
    joint_pairs[slot].torque_b = vec4<f32>(cross(rb, impulse), 0.0);
}

// Zeroes rows `from` and up, so a row the producing pass did not write cannot be
// applied with a value left over from an earlier pass. Rows carry per-pass
// meaning: the same row index is a velocity impulse in `joint_solve` and a pose
// correction in `joint_project`, which is safe only because each pass writes
// every row it uses and clears the rest.
fn clear_rows(j: u32, first: u32) {
    for (var r = first; r < MAX_ROWS; r = r + 1u) {
        joint_pairs[j * MAX_ROWS + r] = Impulse();
    }
}

// ---------------------------------------------------------------------------
// Angular rows: hinge basis, stops, motor
// ---------------------------------------------------------------------------

// How far body b has turned away from its construction pose relative to body a,
// as a quaternion in body a's frame. The hinge angle and the ball cone are both
// read off this one quantity, so a joint whose bodies were authored in different
// orientations still measures zero at construction.
fn relative_deviation(joint: Joint, a: Body, b: Body) -> vec4<f32> {
    let rest = q_mul(q_conj(joint.rest_a), joint.rest_b);
    let now = q_mul(q_conj(a.rot), b.rot);
    return q_mul(q_conj(rest), now);
}

// Two deterministic directions spanning the plane normal to `axis`. The helper
// axis is the world axis least aligned with the hinge, so the pair never
// degenerates; the choice is a pure function of the hinge direction, so every
// work-item derives the same basis.
fn hinge_tangent(axis: vec3<f32>, second: bool) -> vec3<f32> {
    var helper = vec3<f32>(0.0, 0.0, 1.0);
    if (abs(axis.z) > 0.9) {
        helper = vec3<f32>(1.0, 0.0, 0.0);
    }
    let t0 = normalize(cross(helper, axis));
    if (!second) {
        return t0;
    }
    return cross(axis, t0);
}

// The hinge direction in world space, from body a's authored axis.
fn hinge_axis(joint: Joint, a: Body) -> vec3<f32> {
    return normalize(q_rot(a.rot, joint.axis_a.xyz));
}

// The hinge angle: the signed rotation of b relative to a about the hinge
// direction, zero at construction, in `(-pi, pi]`.
fn hinge_angle(joint: Joint, a: Body, b: Body) -> f32 {
    let deviation = relative_deviation(joint, a, b);
    return 2.0 * atan2(dot(deviation.xyz, normalize(joint.axis_a.xyz)), deviation.w);
}

// The ball joint's cone: the total angle b has swung away from its construction
// pose relative to a, always non-negative. This bounds swing and twist together,
// which is stricter than a swing-only cone but is the one scalar a ball joint
// can bound without a second authored axis.
fn cone_angle(joint: Joint, a: Body, b: Body) -> f32 {
    let deviation = relative_deviation(joint, a, b);
    return 2.0 * atan2(length(deviation.xyz), abs(deviation.w));
}

// How much relative angular velocity one unit of torque buys about `t`: the
// angular analogue of `effective_inverse_mass`, returned already inverted so the
// callers multiply by the velocity error.
fn angular_inverse_mass(a: Body, b: Body, t: vec3<f32>) -> f32 {
    let k = dot(t, inv_inertia_apply(a, t) + inv_inertia_apply(b, t));
    if (!(k > 1e-9)) {
        return 0.0;
    }
    return 1.0 / k;
}

// The signed rotation rate of b relative to a about `t`, the derivative the
// hinge rows and the stop cancel drive to zero.
fn relative_spin(a: Body, b: Body, t: vec3<f32>) -> f32 {
    return dot(a.ang.xyz - b.ang.xyz, t);
}

// ---------------------------------------------------------------------------
// Passive damping
// ---------------------------------------------------------------------------

// A joint's passive damping torque, integrated with backward Euler over one
// substep.
//
// Damping acts on the rotations the joint *leaves free* — the hinge for a
// revolute joint, all three for a ball — because the point constraint it also
// carries is not a free degree of freedom. That is also why a damped joint cannot
// pull its anchors apart: the three point rows are untouched by this term.
//
// For one free axis, `W` is the effective inertia the joint sees about it
// (`angular_inverse_mass`) and `m = 1/W` the mobility. Backward Euler on
// `spin' = spin + m * lambda` with `lambda = -h * c * spin'` gives
//
//   lambda = -h*c*spin / (1 + h*c*m) = -(spin*W) * h*c / (W + h*c)
//   spin'  = spin * W / (W + h*c)
//
// so the per-substep decay `W/(W+h*c)` is a contraction for every `c >= 0`, no
// coefficient can turn the relative spin around, and `W = 0` (both bodies frozen)
// gives exactly zero rather than a division. The impulse is the same torque on
// both bodies, which the gather turns into `+inv_inertia_a*tau` on a and the
// opposite on b.
fn damping_about(a: Body, b: Body, axis: vec3<f32>, hc: f32) -> f32 {
    let inertia = angular_inverse_mass(a, b, axis);
    // A pair with no rotational response at all (both sides frozen, or a dynamic
    // body whose body-frame inertia is zero) has nothing to damp, and the
    // reciprocal would be an infinity that the impulse then multiplied into a NaN.
    if (!(inertia > 0.0) || !(inertia < 1.0e30)) {
        return 0.0;
    }
    let spin = relative_spin(a, b, axis);
    return -(spin * inertia) * (hc / (inertia + hc));
}

fn damping_torque(joint: Joint, a: Body, b: Body) -> vec3<f32> {
    let hc = params.info.y * joint.limit.w;
    if (!(hc > 0.0)) {
        return vec3<f32>(0.0);
    }
    if (joint.ab.z == JOINT_KIND_REVOLUTE) {
        let axis = hinge_axis(joint, a);
        return damping_about(a, b, axis, hc) * axis;
    }
    // A ball joint leaves all three rotations free. One world axis at a time is
    // the diagonal of the coupled backward-Euler system; every component is still
    // solved implicitly, so no component can overshoot.
    let x = vec3<f32>(1.0, 0.0, 0.0);
    let y = vec3<f32>(0.0, 1.0, 0.0);
    let z = vec3<f32>(0.0, 0.0, 1.0);
    return damping_about(a, b, x, hc) * x
        + damping_about(a, b, y, hc) * y
        + damping_about(a, b, z, hc) * z;
}

// ---------------------------------------------------------------------------
// Velocity solve
// ---------------------------------------------------------------------------

// Solves one joint's point constraint as a 3x3 block and emits the delta as
// three rows.
//
// The velocity solve carries no position bias. Driving the position error out
// through the velocity constraint means the accumulated impulse holds a
// Baumgarte term that was only ever meant to correct a pose, and warm starting
// that term every substep re-injects it as real momentum: a chain tuned that way
// is stable at unit mass and explodes under a heavy link. Position error is
// removed by `joint_project` instead, which moves the pose and leaves velocities
// alone; the solve below then only has to make the relative velocity at the
// anchors zero.
fn solve_joint(j: u32) {
    solve_joint_scaled(j, relaxation_of(joints[j]));
}

fn solve_joint_scaled(j: u32, relax: f32) {
    let joint = joints[j];
    let a = bodies[joint.ab.x];
    let b = bodies[joint.ab.y];
    var accumulated = joint_impulses[j];
    if (frozen(a) && frozen(b)) {
        accumulated = JointImpulse();
        joint_impulses[j] = accumulated;
        for (var r = 0u; r < MAX_ROWS; r = r + 1u) {
            joint_pairs[j * MAX_ROWS + r] = Impulse();
        }
        return;
    }
    let ra = contact_arm(a, joint.anchor_a.xyz);
    let rb = contact_arm(b, joint.anchor_b.xyz);
    let relative = arm_velocity(a, ra) - arm_velocity(b, rb);
    let inv_k = point_block_inverse(a, b, ra, rb);
    let delta = -(inv_k * relative);
    // A joint between two frozen bodies has no mass; a joint with mass but a
    // singular block (a lever arm that gives no purchase on any axis) would
    // otherwise emit NaN.
    if (!any(delta != delta) && length(delta) < 1e30) {
        let relaxed = delta * relax;
        accumulated.linear = vec4<f32>(accumulated.linear.xyz + relaxed, 0.0);
        write_row(j, 0u, vec3<f32>(relaxed.x, 0.0, 0.0), ra, rb);
        write_row(j, 1u, vec3<f32>(0.0, relaxed.y, 0.0), ra, rb);
        write_row(j, 2u, vec3<f32>(0.0, 0.0, relaxed.z), ra, rb);
    } else {
        accumulated = JointImpulse();
        for (var r = 0u; r < MAX_ROWS; r = r + 1u) {
            joint_pairs[j * MAX_ROWS + r] = Impulse();
        }
        joint_impulses[j] = accumulated;
        return;
    }
    // Angular rows. A revolute joint removes the two rotation axes normal to its
    // hinge, so it drives the relative spin about each of them to zero and
    // leaves the spin about the hinge free; a ball joint leaves every axis free.
    var angular = accumulated.angular;
    let is_revolute = joint.ab.z == JOINT_KIND_REVOLUTE;
    var axis = vec3<f32>(0.0);
    if (is_revolute) {
        axis = hinge_axis(joint, a);
        let t0 = hinge_tangent(axis, false);
        let t1 = hinge_tangent(axis, true);
        let c0 = -relative_spin(a, b, t0) * angular_inverse_mass(a, b, t0) * relax;
        let c1 = -relative_spin(a, b, t1) * angular_inverse_mass(a, b, t1) * relax;
        write_torque_row(j, 3u, c0 * t0);
        write_torque_row(j, 4u, c1 * t1);
        angular.x = angular.x + c0;
        angular.y = angular.y + c1;
    } else {
        write_torque_row(j, 3u, vec3<f32>(0.0));
        write_torque_row(j, 4u, vec3<f32>(0.0));
    }

    // The stop and the motor both act about a single direction: the hinge for a
    // revolute joint, the current swing axis for a ball cone.
    var axis_of_action = axis;
    var lower = -3e38;
    var upper = 3e38;
    var driven = is_revolute;
    if (is_revolute) {
        if ((joint.ab.w & JOINT_FLAG_LIMIT) != 0u) {
            lower = joint.limit.x;
            upper = joint.limit.y;
        }
    } else if ((joint.ab.w & JOINT_FLAG_LIMIT) != 0u) {
        let deviation = relative_deviation(joint, a, b);
        let swing = length(deviation.xyz);
        if (swing > 1e-6) {
            axis_of_action = normalize(q_rot(a.rot, deviation.xyz / swing));
            lower = 0.0;
            upper = joint.limit.z;
            driven = true;
        }
    }
    if (driven) {
        let angle = select(cone_angle(joint, a, b), hinge_angle(joint, a, b), is_revolute);
        // Positive means b is turning away from a about the action axis.
        let spin = -relative_spin(a, b, axis_of_action);
        // A stop is unilateral: it cancels the spin that drives deeper into it
        // and does nothing otherwise. Cancelling the velocity rather than
        // projecting the angle is what keeps the stop from pumping energy in:
        // the pose correction below moves no velocity, and this row only ever
        // removes velocity that points into the stop.
        var stop = 0.0;
        if ((angle >= upper && spin > 0.0) || (angle <= lower && spin < 0.0)) {
            stop = spin * angular_inverse_mass(a, b, axis_of_action);
        }
        write_torque_row(j, 5u, stop * axis_of_action);
    } else {
        write_torque_row(j, 5u, vec3<f32>(0.0));
    }
    // The motor is a bounded drive: it asks for the velocity that reaches the
    // target and applies at most the effort the author allowed for one substep.
    // Feeding a stop does not fight it, because the stop row above is solved in
    // the same iteration and only removes what points into the stop.
    if (is_revolute && (joint.ab.w & JOINT_FLAG_MOTOR) != 0u) {
        let current = -relative_spin(a, b, axis);
        let request = -(joint.motor.x - current) * angular_inverse_mass(a, b, axis);
        let effort = max(0.0, joint.motor.y) * params.info.y;
        let drive = clamp(request, -effort, effort) * relax;
        write_torque_row(j, 6u, drive * axis);
    } else {
        write_torque_row(j, 6u, vec3<f32>(0.0));
    }
    // The damping row was applied once at warm start; every later gather in the
    // substep must see it empty.
    write_torque_row(j, 7u, vec3<f32>(0.0));
    accumulated.angular = angular;
    joint_impulses[j] = accumulated;
}

// The inverse of the point constraint's 3x3 effective-mass block: how much
// velocity one unit of impulse buys on the two anchors.
fn point_block_inverse(a: Body, b: Body, ra: vec3<f32>, rb: vec3<f32>) -> mat3x3<f32> {
    let k = mat3x3<f32>(
        point_mass_column(a, b, ra, rb, vec3<f32>(1.0, 0.0, 0.0)),
        point_mass_column(a, b, ra, rb, vec3<f32>(0.0, 1.0, 0.0)),
        point_mass_column(a, b, ra, rb, vec3<f32>(0.0, 0.0, 1.0)),
    );
    return inverse3(k);
}

// Projection of the point constraint onto the pose: a position-level correction
// in the shape of a mass-weighted impulse, with the same rows and the same
// gather as the velocity solve.
//
// It runs after the positions are integrated, so the error it removes is exactly
// the drift the substep produced. It changes no velocity, so it cannot add
// energy; the velocity solve that follows re-derives the anchor velocities from
// the corrected poses.
@compute @workgroup_size(64)
fn joint_project(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= params.counts.x) {
        return;
    }
    let joint = joints[j];
    if (retired(joint)) {
        return;
    }
    let a = bodies[joint.ab.x];
    let b = bodies[joint.ab.y];
    if (frozen(a) && frozen(b)) {
        for (var r = 0u; r < MAX_ROWS; r = r + 1u) {
            joint_pairs[j * MAX_ROWS + r] = Impulse();
        }
        return;
    }
    let ra = contact_arm(a, joint.anchor_a.xyz);
    let rb = contact_arm(b, joint.anchor_b.xyz);
    let error = (a.pos.xyz + ra) - (b.pos.xyz + rb);
    let correction = -(point_block_inverse(a, b, ra, rb) * error) * params.info.x;
    if (!any(correction != correction) && length(correction) < 1e30) {
        write_row(j, 0u, vec3<f32>(correction.x, 0.0, 0.0), ra, rb);
        write_row(j, 1u, vec3<f32>(0.0, correction.y, 0.0), ra, rb);
        write_row(j, 2u, vec3<f32>(0.0, 0.0, correction.z), ra, rb);
    } else {
        for (var r = 0u; r < MAX_ROWS; r = r + 1u) {
            joint_pairs[j * MAX_ROWS + r] = Impulse();
        }
        return;
    }

    // Angular pose correction, the position-level counterpart of the angular
    // rows: realign a drifted hinge, then pull a stop that was overshot back onto
    // its limit. Neither touches a velocity, so neither can add kinetic energy.
    let is_revolute = joint.ab.z == JOINT_KIND_REVOLUTE;
    if (is_revolute) {
        let axis_a = hinge_axis(joint, a);
        let axis_b = normalize(q_rot(b.rot, joint.axis_b.xyz));
        let alignment = cross(axis_b, axis_a);
        let swing = length(alignment);
        var realign = vec3<f32>(0.0);
        if (swing > 1e-7) {
            let angle = atan2(swing, dot(axis_b, axis_a));
            let direction = alignment / swing;
            realign = -angle * angular_inverse_mass(a, b, direction) * direction;
        }
        write_torque_row(j, 3u, realign * params.info.x);
    } else {
        write_torque_row(j, 3u, vec3<f32>(0.0));
    }

    var action_axis = vec3<f32>(0.0);
    var lower = -3e38;
    var upper = 3e38;
    var bounded = false;
    if (is_revolute && (joint.ab.w & JOINT_FLAG_LIMIT) != 0u) {
        action_axis = hinge_axis(joint, a);
        lower = joint.limit.x;
        upper = joint.limit.y;
        bounded = true;
    } else if (!is_revolute && (joint.ab.w & JOINT_FLAG_LIMIT) != 0u) {
        let deviation = relative_deviation(joint, a, b);
        let swing_length = length(deviation.xyz);
        if (swing_length > 1e-6) {
            action_axis = normalize(q_rot(a.rot, deviation.xyz / swing_length));
            lower = 0.0;
            upper = joint.limit.z;
            bounded = true;
        }
    }
    if (bounded) {
        let angle = select(cone_angle(joint, a, b), hinge_angle(joint, a, b), is_revolute);
        let clamped = clamp(angle, lower, upper);
        let overshoot = clamped - angle;
        write_torque_row(
            j,
            4u,
            -overshoot * angular_inverse_mass(a, b, action_axis) * params.info.x * action_axis,
        );
    } else {
        write_torque_row(j, 4u, vec3<f32>(0.0));
    }
    clear_rows(j, 5u);
}

// Under-relaxes a joint that shares a body with other joints: the delta was
// computed against iteration-start velocities, so applying it in full to a body
// that several joints push is the same over-relaxation the contact solver guards
// against. One joint on both bodies is the identity.
fn relaxation_of(joint: Joint) -> f32 {
    let fanout = max(body_fanout(joint.ab.x), body_fanout(joint.ab.y));
    if (fanout <= 1u) {
        return 1.0;
    }
    return 1.0 / f32(fanout);
}

@compute @workgroup_size(64)
fn joint_solve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= params.counts.x) {
        return;
    }
    if (retired(joints[j])) {
        return;
    }
    solve_joint(j);
}

// The relaxation pass. It runs after the position integration and after
// `joint_project`, and it is the same projection the biased iterations run: the
// solved constraint is a velocity, and re-solving it against the corrected pose
// is what removes the velocity the pose change exposed.
//
// Unlike the velocity iterations this pass applies the full correction rather
// than `relaxation_of`, exactly as the contact relax pass does: it is the last
// thing to touch the velocity this substep, nothing re-solves after it, so
// under-relaxing here would leave `1 - 1/fanout` of the residual velocity - and
// of the warm-started impulse that produced it - to persist into the next
// substep, where the warm start would replay it again.
@compute @workgroup_size(64)
fn joint_relax(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= params.counts.x) {
        return;
    }
    if (retired(joints[j])) {
        return;
    }
    solve_joint_scaled(j, 1.0);
}

// ---------------------------------------------------------------------------
// Gather
// ---------------------------------------------------------------------------

// Sums one body's incident joint rows in its deterministic slab order and
// applies them, exactly as `gather_apply` does for contacts.
@compute @workgroup_size(64)
fn joint_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.counts.y) {
        return;
    }
    var body = bodies[i];
    if (frozen(body)) {
        return;
    }
    var start = atomicLoad(&joint_row_counts[i]);
    if (start > params.counts.z) {
        start = params.counts.z;
    }
    var end = atomicLoad(&joint_row_counts[i + 1u]);
    if (end > params.counts.z) {
        end = params.counts.z;
    }
    var dv = vec3<f32>(0.0);
    var dw = vec3<f32>(0.0);
    for (var at = start; at < end; at = at + 1u) {
        let packed = joint_rows[at];
        let joint = packed >> 4u;
        let row = (packed >> 1u) & 7u;
        let impulse = joint_pairs[joint * MAX_ROWS + row];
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

// Sums one body's incident joint rows and integrates them as a pose correction,
// the position-level counterpart of `joint_apply`. The rows hold a
// mass-weighted "position impulse", so the body moves by `p / m` and turns by
// the inertia-weighted torque, exactly as an impulse would move a velocity.
@compute @workgroup_size(64)
fn joint_apply_position(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.counts.y) {
        return;
    }
    var body = bodies[i];
    if (frozen(body)) {
        return;
    }
    var start = atomicLoad(&joint_row_counts[i]);
    if (start > params.counts.z) {
        start = params.counts.z;
    }
    var end = atomicLoad(&joint_row_counts[i + 1u]);
    if (end > params.counts.z) {
        end = params.counts.z;
    }
    var dp = vec3<f32>(0.0);
    var dw = vec3<f32>(0.0);
    for (var at = start; at < end; at = at + 1u) {
        let packed = joint_rows[at];
        let joint = packed >> 4u;
        let row = (packed >> 1u) & 7u;
        let correction = joint_pairs[joint * MAX_ROWS + row];
        if ((packed & 1u) == 0u) {
            dp = dp + correction.p.xyz;
            dw = dw + correction.torque_a.xyz;
        } else {
            dp = dp - correction.p.xyz;
            dw = dw - correction.torque_b.xyz;
        }
    }
    body.pos = vec4<f32>(body.pos.xyz + dp * body.material.x, body.pos.w);
    let turn = inv_inertia_apply(body, dw);
    if (any(turn != vec3<f32>(0.0))) {
        body.rot = q_normalize(body.rot + 0.5 * q_mul(vec4<f32>(turn, 0.0), body.rot));
    }
    bodies[i] = body;
}
