// Scatter wind pose application for placement instance records (ABI v2).
//
// The producer's 116-byte / 29-word placement record (ABI v1) is left byte for
// byte intact; this kernel only *derives* the wind-tilted orientation from a
// 16-byte pose side-band that sits next to the records.
//
// v1 record words:
//   words[0..6]   identity prefix (face/cell/version/seed/salt)
//   words[6..18]  xyz signed-i128 frame-local millimetres
//   words[18..21] f32 surface normal
//   words[21..28] acceptance, rank, height numerator, invalid flag
//   words[28]     reserved, zero in v1
//
// v2 keeps every v1 byte and changes exactly two semantics:
//   words[18..21] carry the wind-tilted normal (bit-identical to v1 when the
//                 pose is still, so a still instance round-trips exactly),
//   words[28]     carries the applied lean magnitude in milli-degrees instead of
//                 the reserved zero, so a reader can tell "tilted by 0" from
//                 "no wind applied".
//
// Pose side-band word layout (one `vec4<u32>` per instance):
//   .x  lean axis X, Q1.15 signed stored as a bit-cast i32 (32767 == 1.0)
//   .y  lean axis Z, Q1.15 signed stored as a bit-cast i32
//   .z  lean magnitude in milli-degrees (0 == still, at most 90 000)
//   .w  low 16 bits strength in UNORM16, high 16 bits the CPU flag word

const AXIS_Q15_SCALE: f32 = 1.0 / 32767.0;
const MILLI_DEGREE_TO_RADIAN: f32 = 1.7453292519943296e-5;

struct Record {
    words: array<u32, 29>,
};

struct PoseParams {
    count: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
};

@group(0) @binding(0) var<uniform> pose_params: PoseParams;
@group(0) @binding(1) var<storage, read> poses: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> base_records: array<Record>;
@group(0) @binding(3) var<storage, read_write> output_records: array<Record>;

@compute @workgroup_size(64)
fn scatter_wind_main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if (index >= pose_params.count) {
        return;
    }
    var record = base_records[index];
    let pose = poses[index];
    let request_milli_deg = pose.z;
    var applied_milli_deg = 0u;
    if (request_milli_deg != 0u) {
        let normal = vec3<f32>(
            bitcast<f32>(record.words[18]),
            bitcast<f32>(record.words[19]),
            bitcast<f32>(record.words[20]),
        );
        let lean_axis = vec3<f32>(
            f32(bitcast<i32>(pose.x)) * AXIS_Q15_SCALE,
            0.0,
            f32(bitcast<i32>(pose.y)) * AXIS_Q15_SCALE,
        );
        // Rotate the normal toward the lean side by the lean angle: keep only
        // the part of the lean axis perpendicular to the normal, then blend the
        // cosine/sine pair. A degenerate normal or a normal that already points
        // along the lean side yields no rotation, and the kernel then reports
        // "not tilted" instead of writing a silently repaired normal.
        let normal_sq = dot(normal, normal);
        if (normal_sq > 0.0) {
            let unit = normal * inverseSqrt(normal_sq);
            let perpendicular = lean_axis - unit * dot(unit, lean_axis);
            let perpendicular_sq = dot(perpendicular, perpendicular);
            if (perpendicular_sq > 0.0) {
                let angle = f32(request_milli_deg) * MILLI_DEGREE_TO_RADIAN;
                let direction = perpendicular * inverseSqrt(perpendicular_sq);
                let tilted = unit * cos(angle) + direction * sin(angle);
                record.words[18] = bitcast<u32>(tilted.x);
                record.words[19] = bitcast<u32>(tilted.y);
                record.words[20] = bitcast<u32>(tilted.z);
                applied_milli_deg = request_milli_deg;
            }
        }
    }
    record.words[28] = applied_milli_deg;
    output_records[index] = record;
}
