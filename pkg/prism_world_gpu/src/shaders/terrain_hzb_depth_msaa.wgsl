// Multisampled variant of `terrain_hzb_depth.wgsl`.
//
// The only difference is how one texel becomes depth words: a multisampled depth
// target carries `samples` depths per texel, while the chain's model is one
// `(near, far)` pair per level-0 cell.
//
// # The rule: fold every sample into the cell's extremes
//
// A cell's `near` is the minimum over every sample of every texel the cell
// covers, and its `far` is the maximum over the same set. Three consequences, and
// the reason each is wanted:
//
// 1. `far` is never under-reported. The cull rule discards a cell when the
//    chain's `far` is nearer than the occluder's `near`, so an under-reported
//    `far` discards a cell whose geometry is partly in front of the occluder —
//    a hole in the frame. Resolving a texel to one sample first (the obvious
//    "take the nearest") does exactly that on every silhouette texel: the
//    samples behind the edge are dropped, so the cell claims to be nearer than
//    it is.
// 2. It is the same extremal composition the reduction applies to child levels,
//    so a level's `near` is the minimum of everything it covers and its `far`
//    the maximum, for a single-sampled and a multisampled source alike.
// 3. `min`/`max` are associative and commutative, so the words do not depend on
//    the sample order the driver reports and the chain is byte-reproducible.
//
// The price is that a texel whose samples disagree reports a wider span than any
// one sample, so such a cell culls less often. That is the safe direction: fewer
// cells certified, never a wrongly certified one. On a target whose samples are
// equal — a cleared or flat region — the fold collapses to that one value, and
// the chain is byte-identical to the single-sampled source's, which
// `text/integration/terrain_hzb_depth_gpu.rs` asserts on the device.
//
// The `depth_word` block below is byte-identical to the single-sample kernel;
// `text/unit/terrain_hzb_depth.rs` extracts both and asserts it.

const DEPTH_FAR: u32 = 4294967295u;

// Bit patterns of the interesting normalised-depth values.
const FAR_PLANE_BITS: u32 = 1065353216u; // 1.0
const SIGN_BIT: u32 = 2147483648u;
const MAGNITUDE_MASK: u32 = 2147483647u;

// `(base_x, base_y, source_x, source_y)`.
@group(0) @binding(0) var<uniform> geometry: vec4<i32>;
@group(0) @binding(1) var<storage, read_write> chain: array<u32>;
@group(0) @binding(2) var depth_source: texture_depth_multisampled_2d;

// Samples per texel, as a pipeline override so the loop bound is a compile-time
// constant per pipeline rather than a uniform load in the inner loop.
override samples: u32 = 1u;

// BEGIN depth_word
// One texel's bit pattern to one chain depth word. Integer-only: every branch
// compares the bit pattern, never the float.
fn depth_word(bits: u32) -> u32 {
    let magnitude = bits & MAGNITUDE_MASK;
    if (magnitude == 0u) {
        // `+0` and `-0` are the same depth, and `-0`'s pattern sorts as the
        // largest magnitude, so it cannot be left alone.
        return 0u;
    }
    if ((bits & SIGN_BIT) != 0u) {
        // A negative depth is not a depth; treat it as no information.
        return DEPTH_FAR;
    }
    if (magnitude >= FAR_PLANE_BITS) {
        // `1.0` is the far plane of a normalised target, `+inf` and NaN have a
        // larger exponent still, and anything above `1.0` is
        // outside the depth range.
        return DEPTH_FAR;
    }
    // The `FAR - 1` clamp, identical to `terrain_hzb_depth_word`: a legal
    // pattern can never reach the sentinel (the largest legal pattern is
    // 0x3F7FFFFF), and keeping the `min` states that as one rule for both
    // sides rather than a comment on each.
    return min(magnitude, DEPTH_FAR - 1u);
}
// END depth_word

// `ceil(source / cells) + 1`: the static per-axis bound on a cell's block.
fn block_extent(cells: u32, source: u32) -> u32 {
    return ((source + cells - 1u) / cells) + 1u;
}

// The first texel of `index`, rounded towards the earlier texel.
fn block_begin(index: u32, cells: u32, source: u32) -> u32 {
    return (index * source) / cells;
}

// The last texel of `index`, rounded towards the later texel.
fn block_end(index: u32, cells: u32, source: u32) -> u32 {
    return (((index + 1u) * source + cells - 1u) / cells) - 1u;
}

// The extremes of one texel's samples, as `(near, far)`.
fn sample_extent(coordinate: vec2<i32>) -> vec2<u32> {
    // `DEPTH_FAR` cannot be a depth word that a real sample produces (it is the
    // NaN pattern), so seeding the minimum with it keeps a target with no
    // samples at all fail-closed.
    var nearest = DEPTH_FAR;
    var farthest = 0u;
    for (var sample = 0u; sample < samples; sample = sample + 1u) {
        let word = depth_word(bitcast<u32>(textureLoad(depth_source, coordinate, i32(sample))));
        if (word < nearest) {
            nearest = word;
        }
        if (word > farthest) {
            farthest = word;
        }
    }
    return vec2<u32>(nearest, farthest);
}

@compute @workgroup_size(64)
fn terrain_hzb_depth_msaa_main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let base = vec2<u32>(bitcast<u32>(geometry.x), bitcast<u32>(geometry.y));
    let source = vec2<u32>(bitcast<u32>(geometry.z), bitcast<u32>(geometry.w));
    let index = invocation.x;
    if (index >= base.x * base.y) {
        return;
    }
    let cell = vec2<u32>(index % base.x, index / base.x);
    let count = vec2<u32>(block_extent(base.x, source.x), block_extent(base.y, source.y));
    let begin = vec2<u32>(
        block_begin(cell.x, base.x, source.x),
        block_begin(cell.y, base.y, source.y),
    );
    let end = vec2<u32>(
        block_end(cell.x, base.x, source.x),
        block_end(cell.y, base.y, source.y),
    );
    var nearest = DEPTH_FAR;
    var farthest = 0u;
    for (var step_y = 0u; step_y < count.y; step_y = step_y + 1u) {
        let texel_y = min(begin.y + step_y, end.y);
        for (var step_x = 0u; step_x < count.x; step_x = step_x + 1u) {
            let texel_x = min(begin.x + step_x, end.x);
            let coordinate = vec2<i32>(vec2<u32>(texel_x, texel_y));
            let extent = sample_extent(coordinate);
            if (extent.x < nearest) {
                nearest = extent.x;
            }
            if (extent.y > farthest) {
                farthest = extent.y;
            }
        }
    }
    chain[2u * index] = nearest;
    chain[2u * index + 1u] = farthest;
}
