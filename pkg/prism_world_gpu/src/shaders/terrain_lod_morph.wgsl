// Terrain mixed-LOD transition vertex morph (ABI v1).
//
// `prism_world_terrain::dc_lod_multilevel` builds the transition band as `d`
// nested 2:1 rings. Level `i` of that ladder places its vertex `j` at
//
//   chord   = coarse[j >> i]                              when j is an anchor,
//             coarse[k] + (coarse[k+1] - coarse[k]) * r/2^i   for j = k 2^i + r
//   P(i, j) = chord + (fine[j << (d - i)] - chord) * i/d
//
// A fine-lattice vertex `n = j << (d - i)` has the same anchor `k = n >> d` and
// the same in-segment parameter `(n & (2^d - 1)) / 2^d`, so the whole ladder is
// the *single* per-fine-vertex curve below, sampled at `w = i/d`:
//
//   t       = local_q32 * 2^-32          in-segment chord parameter, exactly r/2^d
//   w       = level / delta              the CPU ladder weight, exactly i/d
//   chord   = coarse_a + (coarse_b - coarse_a) * t
//   morphed = chord + (fine - chord) * w
//
// `level` and `delta` travel as integers on purpose. The CPU ladder divides
// `level as f32 / delta as f32`; dividing the same two small integers here makes
// the weight bit-identical instead of a rounded copy of it, and it makes the
// weight an exact rational that integer code can validate before upload.
// `local_q32` is `r << (32 - delta)` with `r < 2^delta`, so for every admitted
// delta it is an exact `f32` whose decode below is exact as well.
//
// Both lerps use the operand order of the CPU `lerp3`, so the only difference
// left is a possible fused multiply-add contraction in the backend compiler;
// `docs/terrain_lod_morph_zh.md` measures that residue against the real CPU
// sheet instead of assuming it away.

const MORPH_Q32_SCALE: f32 = 0.00000000023283064365386962890625;

struct MorphVertex {
    // Detailed fine-lattice position in metres; `.w` is padding and must be 0.
    fine: vec4<f32>,
    // Chord start anchor (coarse rail) in metres; `.w` is padding.
    coarse_a: vec4<f32>,
    // Chord end anchor (coarse rail) in metres; `.w` is padding.
    coarse_b: vec4<f32>,
    // `.x` local_q32, `.y` level, `.z` delta, `.w` reserved (0).
    params: vec4<u32>,
};

struct MorphRecord {
    // `.xyz` morphed position in metres, `.w` the applied ladder weight.
    position: vec4<f32>,
};

struct MorphDispatch {
    count: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
};

@group(0) @binding(0) var<uniform> dispatch: MorphDispatch;
@group(0) @binding(1) var<storage, read> vertices: array<MorphVertex>;
@group(0) @binding(2) var<storage, read_write> records: array<MorphRecord>;

@compute @workgroup_size(64)
fn terrain_lod_morph_main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if invocation.x >= dispatch.count {
        return;
    }
    let vertex = vertices[invocation.x];
    let local = f32(vertex.params.x) * MORPH_Q32_SCALE;
    let weight = f32(vertex.params.y) / f32(vertex.params.z);
    let anchor = vertex.coarse_a.xyz;
    let chord = anchor + (vertex.coarse_b.xyz - anchor) * local;
    let morphed = chord + (vertex.fine.xyz - chord) * weight;
    records[invocation.x].position = vec4<f32>(morphed, weight);
}
