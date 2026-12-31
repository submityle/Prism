// Publish pass: mirror each resident body's final world pose into the renderer's
// instance-transform table, on the device, in the frame's own submission.
//
// The output layout is not this crate's invention and may not be changed here
// alone. It mirrors `GpuSceneTransform` in
// `pkg/prism_render_architecture/src/gpu_scene/upload.rs`
// (`pub struct GpuSceneTransform { pub rows: [[f32; 4]; 3] }`, 48 bytes), whose
// `rows[r]` is matrix row `r` of a row-major affine 3x4 transform with the
// translation in the fourth *column*. The renderer's producer
// (`pkg/prism_render_app/src/visibility/lower.rs`) and consumer
// (`pkg/prism_render_app/src/taa_history.rs`, and
// `render_asset/clst_surface.wgsl`'s `struct SceneTransform`) both read it
// row-major, so any change here has to change all of them together.
//
// Composition: `world = translation(pos) * rotation(quat)`. A resident body
// carries no local scale, so the upper 3x3 is the rotation matrix alone.

const INSTANCE_ROW_NONE: u32 = 0xffffffffu;

// Shape kind of a retired body slot; must match `SHAPE_RETIRED` in
// `resident_rigid_step.wgsl`. A retired slot publishes nothing, whatever the row
// table says.
const SHAPE_RETIRED: u32 = 4u;

// Set once per publish pass, by invocation zero of the pass. The step path's
// revision counter, one lane past the counters `reset_scratch` clears, so it only
// ever counts up.
const COUNTER_PUBLISHED: u32 = 7u;

// Mirrors `Body` in `resident_rigid_step.wgsl` (176 bytes). Only `pos` and `rot`
// are read, but the struct has to be declared whole: the storage array's stride
// is the struct size, so a truncated copy would read every body one third of a
// body early.
struct Body {
    // xyz position, w quiet timer (seconds).
    pos: vec4<f32>,
    // Orientation quaternion, xyzw.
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

// Mirrors `ResidentInstanceRow` in `../rigid/resident/instance.rs`: three
// row-major `vec4`s of an affine 3x4 transform, 48 bytes, translation in the
// fourth column.
struct InstanceRow {
    rows: array<vec4<f32>, 3>,
};

// Mirrors `InstanceParams` in `../rigid/resident/world.rs`.
struct InstanceParams {
    // x body count, yzw reserved.
    counts: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: InstanceParams;
@group(0) @binding(1) var<storage, read> bodies: array<Body>;
// One lane per body: the scene row to publish into, or `INSTANCE_ROW_NONE`.
@group(0) @binding(2) var<storage, read> row_of_body: array<u32>;
@group(0) @binding(3) var<storage, read_write> instances: array<InstanceRow>;
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>>;

@compute @workgroup_size(64)
fn publish_instances(@builtin(global_invocation_id) gid: vec3<u32>) {
    // One revision per frame, from one invocation: a per-body atomic would count
    // bodies, so a scene that added a body would look like it published twice.
    // Invocation zero always exists: the dispatch is `body_count.div_ceil(64)`
    // groups and a publish pass only runs for a non-empty map.
    if (gid.x == 0u && gid.y == 0u && gid.z == 0u) {
        atomicAdd(&counters[COUNTER_PUBLISHED], 1u);
    }

    let index = gid.x;
    if (index >= params.counts.x) {
        return;
    }
    let row = row_of_body[index];
    if (row == INSTANCE_ROW_NONE) {
        return;
    }
    if (bodies[index].flags.y == SHAPE_RETIRED) {
        return;
    }

    // Quaternion to row-major rotation matrix, expanded in the same order
    // `glam::Mat3::from_quat` uses so the host reference (`ResidentInstanceRow::
    // from_pose`) and this pass agree to within rounding. The quaternion is
    // assumed unit: the integrator renormalises it every substep, and
    // `from_quat` makes the same assumption, so neither side silently rescales.
    let q = bodies[index].rot;
    let x2 = q.x + q.x;
    let y2 = q.y + q.y;
    let z2 = q.z + q.z;
    let xx = q.x * x2;
    let xy = q.x * y2;
    let xz = q.x * z2;
    let yy = q.y * y2;
    let yz = q.y * z2;
    let zz = q.z * z2;
    let wx = q.w * x2;
    let wy = q.w * y2;
    let wz = q.w * z2;

    let position = bodies[index].pos;
    instances[row].rows[0] = vec4<f32>(1.0 - (yy + zz), xy - wz, xz + wy, position.x);
    instances[row].rows[1] = vec4<f32>(xy + wz, 1.0 - (xx + zz), yz - wx, position.y);
    instances[row].rows[2] = vec4<f32>(xz - wy, yz + wx, 1.0 - (xx + yy), position.z);
}
