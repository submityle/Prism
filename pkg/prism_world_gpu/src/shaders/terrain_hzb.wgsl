// Hierarchical Z buffer reduction for the terrain occluder pyramid.
//
// One invocation per *parent* cell. The level being written is a pipeline
// override, so every level is the same kernel launched with a different
// constant, and the host records `levels - 1` dispatches into one encoder:
//
//   level 1 reads level 0, level 2 reads level 1, ... , top reads its child.
//
// Level ranges never overlap, so a dispatch that reads the level below while
// writing its own cannot race itself, and the order of the dispatches is the
// only ordering the reduction needs. No atomic is used: `min` and `max` are
// associative, so each parent is written by exactly one invocation and the words
// do not depend on scheduling.
//
// The fold is the same one `TerrainHzbChain::reduce` performs on the host:
//
//   near(parent) = min(near(children))    the nearest recorded occluder
//   far (parent) = max(far (children))    the farthest recorded occluder
//
// Children outside the parent's clipped extent are skipped, which is what makes
// an odd-sized grid reduce `3x3 -> 2x2 -> 1x1` without a `2x2` gross of padding.
// An unrecorded child holds `DEPTH_FAR` in both words, so it can never be the
// minimum and always poisons the maximum: `far` may only ever certify complete
// coverage.
//
// Everything is `u32`. There is no float and no atomic, so no vendor latitude
// reaches the reduced words.

const DEPTH_FAR: u32 = 4294967295u;

// The chain layout is carried in the cull uniform's row 8: `(base_x, base_y,
// levels, 0)`. Reusing that row keeps the chain off a uniform buffer of its own,
// so the caller uploads one block and the two kernels read the same source.
@group(0) @binding(0) var<uniform> uniforms: array<vec4<i32>, 9>;
@group(0) @binding(1) var<storage, read_write> chain: array<u32>;

// The level this dispatch writes. Level 0 is the seeded depth source and never a
// reduction target.
override level: u32 = 1u;

// `ceil(base / 2^depth)`, matching `level_cells` on the host.
fn level_cells(base: u32, depth: u32) -> u32 {
    return (base + ((1u << depth) - 1u)) >> depth;
}

// The first word of `depth`, matching `TerrainHzbLayout::level_offset`: the sum
// of every lower level's two-words-per-cell range.
fn level_offset(base: vec2<u32>, depth: u32) -> u32 {
    var offset = 0u;
    for (var lower = 0u; lower < depth; lower = lower + 1u) {
        offset = offset + 2u * level_cells(base.x, lower) * level_cells(base.y, lower);
    }
    return offset;
}

@compute @workgroup_size(64)
fn terrain_hzb_reduce_main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let base = vec2<u32>(bitcast<u32>(uniforms[8].x), bitcast<u32>(uniforms[8].y));
    let parent = vec2<u32>(level_cells(base.x, level), level_cells(base.y, level));
    let index = invocation.x;
    if (index >= parent.x * parent.y) {
        return;
    }
    let x = index % parent.x;
    let y = index / parent.x;
    let child = vec2<u32>(level_cells(base.x, level - 1u), level_cells(base.y, level - 1u));
    let child_offset = level_offset(base, level - 1u);
    var nearest = DEPTH_FAR;
    var farthest = 0u;
    for (var dy = 0u; dy < 2u; dy = dy + 1u) {
        let child_y = y * 2u + dy;
        if (child_y >= child.y) {
            continue;
        }
        for (var dx = 0u; dx < 2u; dx = dx + 1u) {
            let child_x = x * 2u + dx;
            if (child_x >= child.x) {
                continue;
            }
            let at = child_offset + 2u * (child_y * child.x + child_x);
            let cell_near = chain[at];
            let cell_far = chain[at + 1u];
            if (cell_near < nearest) {
                nearest = cell_near;
            }
            if (cell_far > farthest) {
                farthest = cell_far;
            }
        }
    }
    let at = level_offset(base, level) + 2u * index;
    chain[at] = nearest;
    chain[at + 1u] = farthest;
}
