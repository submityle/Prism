// Scatter-instance culling with per-group indirect draw arguments.
//
// Two entry points, one module, one bind group:
//
//   `scatter_cull_candidates_main` evaluates the four host selection rules for
//   one scatter instance per thread and writes that instance's verdict — `1` for
//   a survivor, `0` for a culled instance — into the *verdict plane* of `slots`
//   at the instance's own slot index.
//
//   `scatter_cull_compact_main` runs as a single invocation and turns the
//   verdicts into group-major instance runs: it counts survivors per group,
//   prefix-sums those counts into per-group offsets, walks the verdict plane in
//   ascending slot order appending each survivor to its own group's run, and
//   finally writes one 20-byte indirect record per group plus the total.
//
// # Why a second plane instead of compaction in place
//
// Group-major output is not the ascending order compaction preserves: a survivor
// of group 1 can be written *ahead* of a slot the walk has not read yet, so an
// in-place copy would clobber an unread verdict. `slots` therefore carries two
// planes of `instance_count` words each — verdicts at `[0, N)` and the compacted
// instance runs at `[N, 2N)` — and the compaction pass reads one plane and writes
// the other. The two never overlap, so no ordering argument is needed at all.
//
// The instance plane is *fully* rewritten every dispatch: the runs occupy
// `[N, N + visible)` and the tail is zeroed, so the whole buffer is a pure
// function of the input. That is what makes two dispatches of the same batch
// byte-identical, and what lets a test compare the entire device state against a
// host twin byte for byte rather than only a prefix.
//
// # Ordering
//
// One invocation orders the whole compaction, so the instance runs are exactly
// "group 0's survivors in ascending slot order, then group 1's, ...". No atomic,
// no workgroup memory, no cross-thread read, no dependence on the workgroup
// decomposition, and no vendor latitude. An empty group still gets a record, with
// `instance_count = 0`, which `draw_indexed_indirect` treats as a no-op: record
// `g` always belongs to group `g`, so the record array needs no second
// compaction and its layout is positional.
//
// # Fixed point, no float
//
// Every geometric quantity is Q16.16 in an `i32`: resolution `2^-16`
// (`SCATTER_CULL_FIXED_UNIT`), so an in-domain field is within `2^-17` of the
// caller's value. The kernel contains no `f32`/`f64` value and no atomic, so no
// vendor floating-point latitude (FMA contraction, denormal flush, ULP of a
// transcendental) can reach the decision. Every product is one `mul_q16` with
// round-half-away-from-zero, every add saturates at `+/-2147483647`, and the
// square root is the exact integer floor.
//
// # Conservatism
//
// The kernel may cull *less* than the host, never more. Each rule compares a
// lower bound of the host's quantity against an upper bound of its threshold:
//
//   frustum   `sd_low + radius_upper < 0`         implies  `sd + r < 0`
//   distance  `length_floor - radius_upper > max_upper`
//   LOD       `lod > max_lod` (exact) and `screen_error_floor > max_error_upper`
//   occlusion `worst_occluder_depth < near_depth`
//
// The packing side supplies the bounds: centers and plane data round to nearest,
// `radius` rounds up and carries the radius slack (the derived bound on every
// rounding error the frustum dot product can accumulate), thresholds round up,
// and `screen_error` rounds down. `docs/scatter_cull_zh.md` records the
// derivation.
//
// # Scaffolding record: 4 rows of `vec4<i32>` (64 bytes), row N at word `16 * id + N`
//   row 0 (group, lod, flags, 0)
//   row 1 (center.x, center.y, center.z, radius)          Q16.16, camera-relative
//   row 2 (max_distance, screen_error, rect_min_x, rect_min_y)
//   row 3 (rect_max_x, rect_max_y, near_depth, 0)
//
// `flags` bit 0 marks a present occlusion rectangle; when it is clear the
// rectangle words are never read, and `fully_occluded` independently rejects a
// rectangle whose minimum exceeds its maximum, so a hand-built candidate cannot
// cull on absent evidence.
//
// # Group table: `vec4<u32>` (16 bytes), one entry per group
//   (index_count, first_index, base_vertex, 0)
//
// # Group state: `vec4<u32>` (16 bytes), one entry per group, scratch
//   phase 0..2 -> (unused, unused, count, 0)
//   phase 3    -> (write_cursor, offset, count, 0)
//   phase 4    -> (offset + count, offset, count, 0)
//
// # Output record: 5 words (20 bytes), word N at `5 * id + N`
//   (index_count, instance_count, first_index, base_vertex, first_instance)
//
// exactly `DRAW_INDEXED_INDIRECT_ARGS_SIZE` bytes of the render driver's
// `draw_indexed_indirect` layout. `first_instance` is the group's first slot in
// the instance plane, relative to the plane base at word `N`; the renderer adds
// that base (the stage reports it).
//
// # Uniform: 9 rows of `vec4<i32>` (144 bytes)
//   rows 0..5 (plane.normal.x, plane.normal.y, plane.normal.z, plane.distance)
//   row 6     (instance_count, max_lod, max_screen_error, occlusion_enabled)
//   row 7     (occluder_cells_x, occluder_cells_y, group_count, 0)
//   row 8     (0, 0, 0, 0)
//
// Plane distances are pre-folded by the host so that the planes are expressed in
// the same camera-at-origin frame as the centers; the kernel never needs the
// camera position.

const CANDIDATE_ROWS: u32 = 4u;
const RECORD_WORDS: u32 = 5u;
const PLANE_COUNT: u32 = 6u;

// A pyramid cell with no recorded occluder. Larger than any real depth, so it
// loses the "worst cell" reduction and can never cause a cull.
const DEPTH_FAR: u32 = 4294967295u;

// Bit 0 of a candidate's `flags` word: the occlusion rectangle is present.
const FLAG_OCCLUDER_RECT: i32 = 1;

// Saturation bounds. The symmetric range keeps negation total.
const I32_MAX: i32 = 2147483647;
const I32_MIN: i32 = -2147483647;

@group(0) @binding(0) var<uniform> uniforms: array<vec4<i32>, 9>;
@group(0) @binding(1) var<storage, read> candidates: array<vec4<i32>>;
@group(0) @binding(2) var<storage, read> groups: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> occluders: array<u32>;
@group(0) @binding(4) var<storage, read_write> slots: array<u32>;
@group(0) @binding(5) var<storage, read_write> records: array<u32>;
@group(0) @binding(6) var<storage, read_write> group_state: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read_write> draw_counts: array<u32>;

// ---------------------------------------------------------------------------
// Fixed-point primitives
// ---------------------------------------------------------------------------

// Unsigned 32x32 -> (low, high) split into 16-bit limbs.
fn wide_mul(a: u32, b: u32) -> vec2<u32> {
    let a_low = a & 0xFFFFu;
    let a_high = a >> 16u;
    let b_low = b & 0xFFFFu;
    let b_high = b >> 16u;
    let p0 = a_low * b_low;
    let p1 = a_low * b_high;
    let p2 = a_high * b_low;
    let p3 = a_high * b_high;
    let middle = (p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
    let low = (middle << 16u) | (p0 & 0xFFFFu);
    let high = p3 + (p1 >> 16u) + (p2 >> 16u) + (middle >> 16u);
    return vec2<u32>(low, high);
}

fn abs_u32(value: i32) -> u32 {
    if (value < 0) {
        return 0u - bitcast<u32>(value);
    }
    return bitcast<u32>(value);
}

fn sat_add(a: i32, b: i32) -> i32 {
    let sum = bitcast<i32>(bitcast<u32>(a) + bitcast<u32>(b));
    if (a > 0 && b > 0 && sum < 0) {
        return I32_MAX;
    }
    if (a < 0 && b < 0 && sum >= 0) {
        return I32_MIN;
    }
    if (sum < I32_MIN) {
        return I32_MIN;
    }
    return sum;
}

fn sat_sub(a: i32, b: i32) -> i32 {
    if (b == I32_MIN) {
        return I32_MAX;
    }
    return sat_add(a, -b);
}

// Q16.16 * Q16.16 -> Q16.16, round half away from zero, saturating.
fn mul_q16(a: i32, b: i32) -> i32 {
    let negative = (a < 0) != (b < 0);
    let wide = wide_mul(abs_u32(a), abs_u32(b));
    var low = wide.x;
    var high = wide.y;
    let bumped = low + 0x8000u;
    if (bumped < low) {
        high = high + 1u;
    }
    if (high >= 0x8000u) {
        if (negative) {
            return I32_MIN;
        }
        return I32_MAX;
    }
    let magnitude = (high << 16u) | (bumped >> 16u);
    let value = bitcast<i32>(magnitude);
    if (negative) {
        return -value;
    }
    return value;
}

// isqrt of the unsigned 64-bit value `high * 2^32 + low`, digit by digit.
fn isqrt_wide(low: u32, high: u32) -> u32 {
    var remainder_high = 0u;
    var remainder_low = 0u;
    var root = 0u;
    for (var step = 0u; step < 32u; step = step + 1u) {
        let shift = 62u - 2u * step;
        var pair = 0u;
        if (shift >= 32u) {
            pair = (high >> (shift - 32u)) & 3u;
        } else {
            pair = (low >> shift) & 3u;
        }
        remainder_high = (remainder_high << 2u) | (remainder_low >> 30u);
        remainder_low = (remainder_low << 2u) | pair;
        root = root << 1u;
        let trial = (root << 1u) | 1u;
        if (remainder_high != 0u || remainder_low >= trial) {
            if (remainder_low < trial) {
                remainder_high = remainder_high - 1u;
            }
            remainder_low = remainder_low - trial;
            root = root | 1u;
        }
    }
    return root;
}

// Length of (x, y, z) in Q16.16. The squares are Q32.32, so the result is the
// exact integer square root's floor: a lower bound on the true length.
fn length3_q16(x: i32, y: i32, z: i32) -> i32 {
    let x_wide = wide_mul(abs_u32(x), abs_u32(x));
    let y_wide = wide_mul(abs_u32(y), abs_u32(y));
    let z_wide = wide_mul(abs_u32(z), abs_u32(z));
    let low_xy = x_wide.x + y_wide.x;
    var high = x_wide.y + y_wide.y;
    if (low_xy < x_wide.x) {
        high = high + 1u;
    }
    let low = low_xy + z_wide.x;
    high = high + z_wide.y;
    if (low < low_xy) {
        high = high + 1u;
    }
    let root = isqrt_wide(low, high);
    if (root >= 0x80000000u) {
        return I32_MAX;
    }
    return bitcast<i32>(root);
}

// `plane.normal . center + plane.distance`, each product rounded once.
fn signed_distance_q16(normal: vec3<i32>, center: vec3<i32>, distance: i32) -> i32 {
    let x = mul_q16(normal.x, center.x);
    let y = mul_q16(normal.y, center.y);
    let z = mul_q16(normal.z, center.z);
    return sat_add(sat_add(sat_add(x, y), z), distance);
}

fn candidate_word(index: u32, word: u32) -> i32 {
    let packed = candidates[index * CANDIDATE_ROWS + (word >> 2u)];
    let column = word & 3u;
    if (column == 0u) {
        return packed.x;
    }
    if (column == 1u) {
        return packed.y;
    }
    if (column == 2u) {
        return packed.z;
    }
    return packed.w;
}

// ---------------------------------------------------------------------------
// Rule evaluation
// ---------------------------------------------------------------------------

// Returns whether the instance's screen rectangle is entirely covered by
// geometry nearer than its own nearest point.
//
// The reduction takes the *farthest* per-cell nearest-occluder depth over the
// rectangle. If even that depth is nearer than the instance, every cell of the
// rectangle is nearer, so the whole instance is hidden. An unrecorded cell
// reports `DEPTH_FAR` and defeats the cull, and so does a rectangle that leaves
// the pyramid: the rule refuses to cull on incomplete evidence.
fn fully_occluded(index: u32, cells_x: u32, cells_y: u32) -> bool {
    let min_x = bitcast<u32>(candidate_word(index, 10u));
    let min_y = bitcast<u32>(candidate_word(index, 11u));
    let max_x = bitcast<u32>(candidate_word(index, 12u));
    let max_y = bitcast<u32>(candidate_word(index, 13u));
    if (min_x > max_x || min_y > max_y) {
        return false;
    }
    if (max_x >= cells_x || max_y >= cells_y) {
        return false;
    }
    let near_depth = bitcast<u32>(candidate_word(index, 14u));
    var worst = 0u;
    for (var y = min_y; y <= max_y; y = y + 1u) {
        let row = y * cells_x;
        for (var x = min_x; x <= max_x; x = x + 1u) {
            let cell = occluders[row + x];
            if (cell > worst) {
                worst = cell;
            }
        }
    }
    if (worst == DEPTH_FAR) {
        return false;
    }
    return worst < near_depth;
}

fn scatter_culls(index: u32) -> bool {
    let center = vec3<i32>(
        candidate_word(index, 4u),
        candidate_word(index, 5u),
        candidate_word(index, 6u),
    );
    let radius = candidate_word(index, 7u);
    let max_distance = candidate_word(index, 8u);
    let screen_error = candidate_word(index, 9u);

    for (var plane = 0u; plane < PLANE_COUNT; plane = plane + 1u) {
        let normal = vec3<i32>(
            uniforms[plane].x,
            uniforms[plane].y,
            uniforms[plane].z,
        );
        let distance = uniforms[plane].w;
        if (sat_add(signed_distance_q16(normal, center, distance), radius) < 0) {
            return true;
        }
    }

    let length = length3_q16(center.x, center.y, center.z);
    if (sat_sub(length, radius) > max_distance) {
        return true;
    }

    if (candidate_word(index, 1u) > uniforms[6].y) {
        return true;
    }
    if (screen_error > uniforms[6].z) {
        return true;
    }

    if (uniforms[6].w != 0) {
        let cells_x = bitcast<u32>(uniforms[7].x);
        let cells_y = bitcast<u32>(uniforms[7].y);
        let has_rect = (candidate_word(index, 2u) & FLAG_OCCLUDER_RECT) != 0;
        if (cells_x != 0u && cells_y != 0u && has_rect) {
            if (fully_occluded(index, cells_x, cells_y)) {
                return true;
            }
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Entries
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn scatter_cull_candidates_main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    let count = bitcast<u32>(uniforms[6].x);
    if (index >= count) {
        return;
    }
    if (scatter_culls(index)) {
        slots[index] = 0u;
        return;
    }
    slots[index] = 1u;
}

@compute @workgroup_size(1)
fn scatter_cull_compact_main() {
    let count = bitcast<u32>(uniforms[6].x);
    let group_count = bitcast<u32>(uniforms[7].z);

    // Phase 1: clear the per-group scratch so `count` can accumulate.
    for (var group = 0u; group < group_count; group = group + 1u) {
        group_state[group] = vec4<u32>(0u, 0u, 0u, 0u);
    }

    // Phase 2: count survivors per group in ascending slot order.
    for (var index = 0u; index < count; index = index + 1u) {
        if (slots[index] == 0u) {
            continue;
        }
        let group = bitcast<u32>(candidate_word(index, 0u));
        let state = group_state[group];
        group_state[group] = vec4<u32>(state.x, state.y, state.z + 1u, 0u);
    }

    // Phase 3: exclusive prefix sum. `x` becomes the group's write cursor, `y`
    // its run offset. Groups are visited in ascending index, so the run layout is
    // a pure function of the counts.
    var offset = 0u;
    for (var group = 0u; group < group_count; group = group + 1u) {
        let state = group_state[group];
        group_state[group] = vec4<u32>(offset, offset, state.z, 0u);
        offset = offset + state.z;
    }
    let visible = offset;

    // Phase 4: second ascending walk, appending each survivor to its group's run
    // in the *instance plane*, which is disjoint from the verdict plane read here.
    for (var index = 0u; index < count; index = index + 1u) {
        if (slots[index] == 0u) {
            continue;
        }
        let group = bitcast<u32>(candidate_word(index, 0u));
        let state = group_state[group];
        slots[count + state.x] = index;
        group_state[group] = vec4<u32>(state.x + 1u, state.y, state.z, 0u);
    }

    // Phase 5: zero the unused tail so the whole buffer is a pure function of the
    // input, which makes two dispatches of one batch byte-identical.
    for (var index = visible; index < count; index = index + 1u) {
        slots[count + index] = 0u;
    }

    // Phase 6: one record per group, positionally. An empty group publishes
    // `instance_count = 0`, which the indirect draw treats as a no-op.
    for (var group = 0u; group < group_count; group = group + 1u) {
        let state = group_state[group];
        let entry = groups[group];
        let base = group * RECORD_WORDS;
        records[base + 0u] = entry.x;
        records[base + 1u] = state.z;
        records[base + 2u] = entry.y;
        records[base + 3u] = entry.z;
        records[base + 4u] = state.y;
    }
    draw_counts[0] = visible;
}
