// Four-influence linear blend skinning twin.
//
// Device mirror of the scalar LBS the parity test spells out: a vertex is bound
// to at most four joints, each contributed by a model-space matrix from the
// palette, and the skinned vertex is the weighted sum of the transformed
// copies. `position` uses the full affine matrix on `vec4(p, 1)`; `normal` uses
// the linear 3x3 part on `vec3(n)` and is re-normalised afterwards, because the
// blend shrinks the length.
//
// Joint indices arrive as eight-byte `u16x4` tuples (`WGSL` has no 16-bit
// integer scalar) packed two lanes per `u32` word, low half first. Decoding with
// shifts and masks is integer-only, so it is exact and identical on CPU and GPU.
//
// An index at or beyond the palette length clamps to the last joint, so a
// truncated palette degrades to the nearest available transform instead of
// reading past the buffer. A zero-length blended normal stays zero rather than
// becoming NaN, matching the golden's guard.
//
// Provenance: standard four-influence linear blend skinning plus `wgpu` compute
// dispatch; no Unreal Engine source or derived code.

struct Params {
    vertex_count: u32,
    joint_count: u32,
    pad0: u32,
    pad1: u32,
}

// One skinned vertex: `position.w = 1`, `normal.w = 0`. Two `vec4` lanes, so the
// host readback is one interleaved 32-byte record per vertex.
struct VertexOut {
    position: vec4<f32>,
    normal: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: Params;
// Per vertex: bind-pose model-space position (xyz read, w ignored).
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
// Per vertex: bind-pose model-space normal (xyz read, w ignored).
@group(0) @binding(2) var<storage, read> normals: array<vec4<f32>>;
// Per vertex: two u32 words holding the four u16 joint indices, low half first.
@group(0) @binding(3) var<storage, read> joint_words: array<u32>;
// Per vertex: the four blend weights, expected to sum to 1.
@group(0) @binding(4) var<storage, read> weights: array<vec4<f32>>;
// Per joint: model-space transform, column-major, 64 bytes each.
@group(0) @binding(5) var<storage, read> palette: array<mat4x4<f32>>;
// Per vertex: the skinned result.
@group(0) @binding(6) var<storage, read_write> skinned: array<VertexOut>;

// Extracts 16-bit lane `i` of a packed word: low half for even `i`, high for odd.
fn packed_lane(word: u32, i: u32) -> u32 {
    return select(word >> 16u, word & 0xffffu, (i & 1u) == 0u);
}

// Joint index for `slot` of `vertex`, clamped into the palette.
fn joint_index(vertex: u32, slot: u32) -> u32 {
    let word = joint_words[vertex * 2u + (slot >> 1u)];
    return min(packed_lane(word, slot), params.joint_count - 1u);
}

// The linear 3x3 part of `m` applied to `v` (no translation, no perspective).
fn linear_part(m: mat4x4<f32>, v: vec3<f32>) -> vec3<f32> {
    return m[0].xyz * v.x + m[1].xyz * v.y + m[2].xyz * v.z;
}

@compute @workgroup_size(64)
fn evaluate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let vertex = gid.x;
    if vertex >= params.vertex_count {
        return;
    }

    let p = vec4<f32>(positions[vertex].xyz, 1.0);
    let n = normals[vertex].xyz;
    let w = weights[vertex];

    // Four explicit slots rather than a loop, so every palette read is a static
    // index and the accumulation order matches the scalar golden exactly.
    let m0 = palette[joint_index(vertex, 0u)];
    let m1 = palette[joint_index(vertex, 1u)];
    let m2 = palette[joint_index(vertex, 2u)];
    let m3 = palette[joint_index(vertex, 3u)];

    let blended_p = w.x * (m0 * p) + w.y * (m1 * p) + w.z * (m2 * p) + w.w * (m3 * p);
    var blended_n =
        w.x * linear_part(m0, n)
        + w.y * linear_part(m1, n)
        + w.z * linear_part(m2, n)
        + w.w * linear_part(m3, n);

    let len2 = dot(blended_n, blended_n);
    if len2 > 0.0 {
        blended_n = blended_n / sqrt(len2);
    }

    skinned[vertex] = VertexOut(vec4<f32>(blended_p.xyz, 1.0), vec4<f32>(blended_n, 0.0));
}
