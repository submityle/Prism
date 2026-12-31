// Quantized VAT frame decode + joint-palette compose twin.
//
// Device mirror of the scalar golden: each channel stores a u16 code against a
// `[min, min + range]` box, and the runtime decodes
// `min + range * code / 65535` before applying the vertex's palette row.
//
// The compose is folded into the same dispatch (the design's cost model is one
// dispatch per frame), so the decoded position is never uploaded a second time.
// An identity palette reproduces the bare decode exactly.
//
// Codes arrive as eight-byte `u16x4` tuples (`WGSL` has no 16-bit integer
// scalar) packed two lanes per u32 word, low half first; the fourth lane is
// unused padding that keeps the vertex stride at 8 bytes. Decoding with shifts
// and masks is integer-only, so it is exact and identical on CPU and GPU.
//
// A joint index at or beyond the palette length clamps to the last row, so a
// truncated palette degrades to the nearest available transform instead of
// reading past the buffer.
//
// Provenance: standard u16 per-channel quantization decode plus `wgpu` compute
// dispatch; no Unreal Engine source or derived code.

struct Params {
    vertex_count: u32,
    joint_count: u32,
    pad0: u32,
    pad1: u32,
    // x = minimum, y = span above it, zw unused. One vec4 per channel.
    channel_x: vec4<f32>,
    channel_y: vec4<f32>,
    channel_z: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: Params;
// Per vertex: two u32 words holding the four u16 codes, low half first.
@group(0) @binding(1) var<storage, read> code_words: array<u32>;
// Per vertex: the palette row the compose applies.
@group(0) @binding(2) var<storage, read> joints: array<u32>;
// Per joint: model-space transform, column-major, 64 bytes each.
@group(0) @binding(3) var<storage, read> palette: array<mat4x4<f32>>;
// Per vertex: the composed position (w = 1).
@group(0) @binding(4) var<storage, read_write> decoded: array<vec4<f32>>;

// Largest code a 16-bit quantized channel can carry.
const CODE_MAX: f32 = 65535.0;

// Extracts 16-bit lane `i` of a packed word: low half for even `i`, high for odd.
fn packed_lane(word: u32, i: u32) -> u32 {
    return select(word >> 16u, word & 0xffffu, (i & 1u) == 0u);
}

// Code for channel `slot` of `vertex`.
fn code_at(vertex: u32, slot: u32) -> u32 {
    let word = code_words[vertex * 2u + (slot >> 1u)];
    return packed_lane(word, slot);
}

// Decodes one code through its channel box: `min + range * code / 65535`.
fn decode(box: vec4<f32>, code: u32) -> f32 {
    return box.x + box.y * (f32(code) / CODE_MAX);
}

@compute @workgroup_size(64)
fn evaluate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let vertex = gid.x;
    if vertex >= params.vertex_count {
        return;
    }

    let position = vec3<f32>(
        decode(params.channel_x, code_at(vertex, 0u)),
        decode(params.channel_y, code_at(vertex, 1u)),
        decode(params.channel_z, code_at(vertex, 2u)),
    );

    let joint = min(joints[vertex], params.joint_count - 1u);
    let composed = palette[joint] * vec4<f32>(position, 1.0);

    decoded[vertex] = vec4<f32>(composed.xyz, 1.0);
}
