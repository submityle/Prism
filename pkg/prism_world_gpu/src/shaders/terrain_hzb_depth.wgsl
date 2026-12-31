// Level-0 preprocessing for the terrain HZB chain, from the render graph's
// depth target.
//
// `terrain_hzb.wgsl` reduces levels 1..n from level 0; this pass *is* level 0.
// One invocation owns one level-0 cell, reads the block of depth texels that
// cell covers, and writes that cell's `(near, far)` pair. The chain is therefore
// built from the depth the renderer actually produced, on the device, with no
// round trip through the host: the host used to expand a depth grid into
// `(depth, depth)` pairs and `write_buffer` them, which both duplicated the
// depth image in CPU work and could never carry a per-cell `near != far` pair.
//
// # The depth word
//
// The chain's word is `u32` fixed point: `0` is nearest, `DEPTH_FAR` is "no
// occluder recorded". The depth target is normalised depth in `[0, 1]`, and for
// non-negative IEEE-754 binary32 values the bit pattern is an *order embedding*
// of the value: `a <= b` exactly when `bits(a) <= bits(b)`. So the bit pattern
// is already the fixed-point word, losslessly and without any arithmetic:
//
//   texel in [0, 1)      ->  bitcast<u32>(texel)     (monotone, exact)
//   texel == +/-0        ->  0
//   texel == 1.0         ->  DEPTH_FAR               (the far plane is empty)
//   texel == NaN / +inf  ->  DEPTH_FAR               (no information)
//   texel < 0 or > 1     ->  DEPTH_FAR               (outside the depth range)
//
// Mapping every unusable value to `DEPTH_FAR` rather than to 0 is the only
// fail-closed choice: `FAR` in *both* words is exactly the chain's "unrecorded"
// cell, which poisons `far` (the cull certificate) and is dropped by `near`
// (`min`). Mapping "no information" to a near depth would instead *fabricate*
// an occluder in front of everything.
//
// `depth_word` only ever compares integers, and the single `bitcast` is a
// reinterpretation rather than an operation, so no float arithmetic exists in
// this kernel. `text/unit/terrain_hzb_depth.rs` asserts that structurally.
//
// # Downsample rounding
//
// A level-0 cell over a `D`-cell grid covers target-space `[x*S/D, (x+1)*S/D)`
// of an `S`-texel target, which in general is not texel aligned. The block is
// rounded *outwards* on both ends:
//
//   begin = floor(x*S/D)            round towards the earlier texel
//   end   = ceil((x+1)*S/D) - 1     round towards the later texel
//
// Outwards is the conservative direction because the fold is `min`/`max` over a
// set: a superset can only make `near` smaller and `far` larger, and both are
// the safe direction (`near` smaller keeps more occluders, `far` larger refuses
// more cull certificates). The inward variant (`ceil` on the begin, `floor` on
// the end) drops the boundary texel, which understates `far` and can therefore
// certify occlusion from geometry that was never read.
//
// # Loop bound
//
// `block_extent` is a static upper bound on a cell's block per axis, so the
// loop below is bounded by geometry alone and the budget's sample total is a
// closed-form `cells_x * cells_y * extent_x * extent_y * sample_count`. The
// exact block is at most that; when the target is finer than the grid the bound
// is tight, and when it is coarser the bound is one texel per axis loose, which
// the clamped coordinate re-reads harmlessly.

const DEPTH_FAR: u32 = 4294967295u;

// Bit patterns of the interesting normalised-depth values.
const FAR_PLANE_BITS: u32 = 1065353216u; // 1.0
const SIGN_BIT: u32 = 2147483648u;
const MAGNITUDE_MASK: u32 = 2147483647u;

// `(base_x, base_y, source_x, source_y)`: the level-0 grid and the depth
// target's texel extent. The cull uniform has no row for the source extent, so
// the prepass owns this 16-byte block instead of widening the cull ABI.
@group(0) @binding(0) var<uniform> geometry: vec4<i32>;
@group(0) @binding(1) var<storage, read_write> chain: array<u32>;
@group(0) @binding(2) var depth_source: texture_depth_2d;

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

@compute @workgroup_size(64)
fn terrain_hzb_depth_main(@builtin(global_invocation_id) invocation: vec3<u32>) {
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
        // Clamping (rather than skipping) is what makes the static bound sound:
        // the exact block is always a prefix of the loop, and a step past the
        // end re-reads the last texel, which cannot change a `min`/`max`.
        let texel_y = min(begin.y + step_y, end.y);
        for (var step_x = 0u; step_x < count.x; step_x = step_x + 1u) {
            let texel_x = min(begin.x + step_x, end.x);
            let coordinate = vec2<i32>(vec2<u32>(texel_x, texel_y));
            let word = depth_word(bitcast<u32>(textureLoad(depth_source, coordinate, 0)));
            if (word < nearest) {
                nearest = word;
            }
            if (word > farthest) {
                farthest = word;
            }
        }
    }
    chain[2u * index] = nearest;
    chain[2u * index + 1u] = farthest;
}
