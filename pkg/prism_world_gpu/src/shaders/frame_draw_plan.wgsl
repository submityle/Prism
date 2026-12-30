// Frame-level indirect draw plan: terrain tiles and scatter instances in one
// submit, one bind group, one shared input block.
//
// Five entry points, one module, one bind group:
//
//   `frame_draw_plan_clear_main` runs as a single invocation before anything
//   else and zeroes every byte this module owns: the whole record buffer (both
//   segments), both slot planes, the group scratch and the counters. It is the
//   frame boundary, and it is what makes a class that is *not* dispatched this
//   frame contribute nothing instead of leaking the previous frame's bytes.
//
//   `frame_draw_plan_tiles_main` evaluates the four host selection rules for one
//   terrain tile per thread and writes a positional 20-byte indirect record into
//   the *tile segment* of the record buffer.
//
//   `frame_draw_plan_tiles_compact_main` runs as a single invocation, walks the
//   tile segment in ascending candidate order copying every admitted record to
//   the front of that segment, zeroes the rest of the segment, and publishes the
//   tile draw count.
//
//   `frame_draw_plan_scatter_main` evaluates the same four rules for one scatter
//   instance per thread and writes that instance's verdict — `1` for a survivor,
//   `0` for a culled instance — into the verdict plane of `slots`.
//
//   `frame_draw_plan_scatter_compact_main` runs as a single invocation and turns
//   the verdicts into group-major instance runs (count, exclusive prefix sum,
//   second ascending walk), zeroes every tail it owns, writes one 20-byte record
//   per group into the *scatter segment*, and publishes the group count and the
//   surviving instance count.
//
// The tile pair and the scatter pair are independent: a frame may dispatch
// either pair alone, or both. The clear invocation is the only shared step and
// each pair clears the tails it owns again, so running one pair twice produces
// the same bytes as running it once.
//
// # Why segments instead of two buffers
//
// Both record kinds are the identical 20-byte `draw_indexed_indirect` argument,
// so one buffer serves both draws; a segment offset per class keeps the two
// lists distinguishable without a second record resource, a second indirect
// buffer or a second bind group. The offsets are computed on the host from the
// capacities and travel in the uniform block, so the kernel has no
// compile-time coupling to the frame's dimensions.
//
// # Why one shared input block
//
// The six frustum planes, the occluder pyramid and the frame serial are the same
// for both classes: they are one view of one camera. Sharing them means the
// segment offsets, the plane rows and the pyramid are uploaded once per frame,
// and it removes the possibility of the two classes disagreeing about the
// frustum. The class-specific words live beside them rather than in a second
// uniform:
//
//   rows 0..5  (plane.normal.x, plane.normal.y, plane.normal.z, plane.distance)
//   row 6      (tile_count, max_lod, max_screen_error, occlusion_enabled)
//   row 7      (occluder_cells_x, occluder_cells_y, instance_count, group_count)
//   row 8      (tile_record_offset, scatter_record_offset, tile_capacity,
//               group_capacity)                                      in words
//   row 9      (frame_index_low, frame_index_high, instance_capacity,
//               record_words)
//
// Rows 0..5 and row 6 are exactly the rows the standalone terrain kernel uses, so
// the shared prefix is byte-compatible with it. The frame serial is split across
// row 9 columns 0..1 so the read-back can prove which frame the buffer holds.
//
// # Why a second slot plane instead of compaction in place
//
// Group-major output is not the ascending order compaction preserves: a survivor
// of group 1 can be written *ahead* of a slot the walk has not read yet, so an
// in-place copy would clobber an unread verdict. `slots` therefore carries two
// planes of `instance_capacity` words each — verdicts at `[0, capacity)` and the
// compacted instance runs at `[capacity, 2 * capacity)` — and the compaction pass
// reads one plane and writes the other.
//
// # Fixed point, no float, no atomic
//
// Every geometric quantity is Q16.16 in an `i32`: resolution `2^-16`, so an
// in-domain field is within `2^-17` of the caller's value. The kernel contains no
// `f32`/`f64` value and no atomic, so no vendor floating-point latitude (FMA
// contraction, denormal flush, ULP of a transcendental) can reach a decision, and
// no reduction has an order to depend on. Every product is one `mul_q16` with
// round-half-away-from-zero, every add saturates at `+/-2147483647`, and the
// square root is the exact integer floor. One invocation orders each compaction,
// so both segments are pure functions of the input: two dispatches of one batch
// are byte-identical.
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
// `docs/frame_draw_plan_zh.md` records the derivation and the segment layout.
//
// # Input records
//
// Tile candidate and scatter candidate scaffolding both occupy 4 rows of
// `vec4<i32>` (64 bytes), row N at word `16 * id + N`:
//   row 0 (tile: index_count, first_index, base_vertex, lod)
//         (scatter: group, lod, flags, 0)
//   row 1 (center.x, center.y, center.z, radius)          Q16.16, camera-relative
//   row 2 (max_distance, screen_error, rect_min_x, rect_min_y)
//   row 3 (rect_max_x, rect_max_y, near_depth, 0)
//
// `rect_*` are inclusive pyramid cell coordinates; `near_depth` is the tile's or
// instance's nearest depth in the same monotonic `u32` units as the pyramid.
// `flags` bit 0 marks a present occlusion rectangle on the scatter side; when it
// is clear the rectangle words are never read. Both sides independently reject a
// rectangle whose minimum exceeds its maximum or that leaves the pyramid, so a
// hand-built candidate cannot cull on absent evidence.

const RECORD_WORDS: u32 = 5u;
const PLANE_COUNT: u32 = 6u;
const SLOT_PLANES: u32 = 2u;

// Words in the published counter header. Words 0..3 are the tile draw count, the
// positional scatter record count, the surviving instance count and the low half
// of the frame serial; word 4 is the high half; words 5..7 stay zero so the
// header is 32-byte aligned.
const COUNT_WORDS: u32 = 8u;

// A pyramid cell with no recorded occluder. Larger than any real depth, so it
// loses the "worst cell" reduction and can never cause a cull.
const DEPTH_FAR: u32 = 4294967295u;

// Bit 0 of a scatter candidate's `flags` word: the occlusion rectangle is present.
const FLAG_OCCLUDER_RECT: i32 = 1;

// Saturation bounds. The symmetric range keeps negation total.
const I32_MAX: i32 = 2147483647;
const I32_MIN: i32 = -2147483647;

@group(0) @binding(0) var<uniform> uniforms: array<vec4<i32>, 10>;
@group(0) @binding(1) var<storage, read> tile_candidates: array<vec4<i32>>;
@group(0) @binding(2) var<storage, read> scatter_candidates: array<vec4<i32>>;
@group(0) @binding(3) var<storage, read> groups: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> occluders: array<u32>;
@group(0) @binding(5) var<storage, read_write> records: array<u32>;
@group(0) @binding(6) var<storage, read_write> plan_counts: array<u32>;
@group(0) @binding(7) var<storage, read_write> slots: array<u32>;
@group(0) @binding(8) var<storage, read_write> group_state: array<vec4<u32>>;

// ---------------------------------------------------------------------------
// Uniform accessors
// ---------------------------------------------------------------------------

fn tile_count() -> u32 {
    return bitcast<u32>(uniforms[6].x);
}

fn instance_count() -> u32 {
    return bitcast<u32>(uniforms[7].z);
}

fn group_count() -> u32 {
    return bitcast<u32>(uniforms[7].w);
}

fn tile_base() -> u32 {
    return bitcast<u32>(uniforms[8].x);
}

fn scatter_base() -> u32 {
    return bitcast<u32>(uniforms[8].y);
}

fn tile_capacity() -> u32 {
    return bitcast<u32>(uniforms[8].z);
}

fn group_capacity() -> u32 {
    return bitcast<u32>(uniforms[8].w);
}

fn instance_capacity() -> u32 {
    return bitcast<u32>(uniforms[9].z);
}

fn record_words() -> u32 {
    return bitcast<u32>(uniforms[9].w);
}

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

fn tile_word(index: u32, word: u32) -> i32 {
    let packed = tile_candidates[index * 4u + (word >> 2u)];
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

fn scatter_word(index: u32, word: u32) -> i32 {
    let packed = scatter_candidates[index * 4u + (word >> 2u)];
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

// Returns whether the rectangle is entirely covered by geometry nearer than the
// candidate's own nearest point.
//
// The reduction takes the *farthest* per-cell nearest-occluder depth over the
// rectangle. If even that depth is nearer than the candidate, every cell of the
// rectangle is nearer, so the whole candidate is hidden. An unrecorded cell
// reports `DEPTH_FAR` and defeats the cull, and so does a rectangle that leaves
// the pyramid: the rule refuses to cull on incomplete evidence.
fn rect_occluded(
    min_x: u32,
    min_y: u32,
    max_x: u32,
    max_y: u32,
    near_depth: u32,
    cells_x: u32,
    cells_y: u32,
) -> bool {
    if (min_x > max_x || min_y > max_y) {
        return false;
    }
    if (max_x >= cells_x || max_y >= cells_y) {
        return false;
    }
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

// The four host selection rules, shared by both classes.
fn rule_culls(
    center: vec3<i32>,
    radius: i32,
    max_distance: i32,
    screen_error: i32,
    lod: i32,
    min_x: u32,
    min_y: u32,
    max_x: u32,
    max_y: u32,
    near_depth: u32,
    has_rect: bool,
) -> bool {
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

    if (lod > uniforms[6].y) {
        return true;
    }
    if (screen_error > uniforms[6].z) {
        return true;
    }

    if (has_rect && uniforms[6].w != 0) {
        let cells_x = bitcast<u32>(uniforms[7].x);
        let cells_y = bitcast<u32>(uniforms[7].y);
        if (cells_x != 0u && cells_y != 0u) {
            if (rect_occluded(min_x, min_y, max_x, max_y, near_depth, cells_x, cells_y)) {
                return true;
            }
        }
    }
    return false;
}

fn tile_culls(index: u32) -> bool {
    return rule_culls(
        vec3<i32>(tile_word(index, 4u), tile_word(index, 5u), tile_word(index, 6u)),
        tile_word(index, 7u),
        tile_word(index, 8u),
        tile_word(index, 9u),
        tile_word(index, 3u),
        bitcast<u32>(tile_word(index, 10u)),
        bitcast<u32>(tile_word(index, 11u)),
        bitcast<u32>(tile_word(index, 12u)),
        bitcast<u32>(tile_word(index, 13u)),
        bitcast<u32>(tile_word(index, 14u)),
        true,
    );
}

fn scatter_culls(index: u32) -> bool {
    let has_rect = (scatter_word(index, 2u) & FLAG_OCCLUDER_RECT) != 0;
    return rule_culls(
        vec3<i32>(scatter_word(index, 4u), scatter_word(index, 5u), scatter_word(index, 6u)),
        scatter_word(index, 7u),
        scatter_word(index, 8u),
        scatter_word(index, 9u),
        scatter_word(index, 1u),
        bitcast<u32>(scatter_word(index, 10u)),
        bitcast<u32>(scatter_word(index, 11u)),
        bitcast<u32>(scatter_word(index, 12u)),
        bitcast<u32>(scatter_word(index, 13u)),
        bitcast<u32>(scatter_word(index, 14u)),
        has_rect,
    );
}

// ---------------------------------------------------------------------------
// Entries
// ---------------------------------------------------------------------------

// Zeroes every byte this module owns. Runs before both classes, so a class that
// is not dispatched this frame leaves zeros rather than the previous frame.
@compute @workgroup_size(1)
fn frame_draw_plan_clear_main() {
    let total = record_words();
    for (var word = 0u; word < total; word = word + 1u) {
        records[word] = 0u;
    }
    let slot_total = instance_capacity() * SLOT_PLANES;
    for (var word = 0u; word < slot_total; word = word + 1u) {
        slots[word] = 0u;
    }
    let state_total = group_capacity();
    for (var group = 0u; group < state_total; group = group + 1u) {
        group_state[group] = vec4<u32>(0u, 0u, 0u, 0u);
    }
    for (var word = 0u; word < COUNT_WORDS; word = word + 1u) {
        plan_counts[word] = 0u;
    }
    // Echo the frame serial so the read-back can prove which frame it holds.
    plan_counts[3] = bitcast<u32>(uniforms[9].x);
    plan_counts[4] = bitcast<u32>(uniforms[9].y);
}

@compute @workgroup_size(64)
fn frame_draw_plan_tiles_main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if (index >= tile_count()) {
        return;
    }
    let base = tile_base() + index * RECORD_WORDS;
    if (tile_culls(index)) {
        for (var word = 0u; word < RECORD_WORDS; word = word + 1u) {
            records[base + word] = 0u;
        }
        return;
    }
    records[base + 0u] = bitcast<u32>(tile_word(index, 0u));
    records[base + 1u] = 1u;
    records[base + 2u] = bitcast<u32>(tile_word(index, 1u));
    records[base + 3u] = bitcast<u32>(tile_word(index, 2u));
    records[base + 4u] = index;
}

@compute @workgroup_size(1)
fn frame_draw_plan_tiles_compact_main() {
    let count = tile_count();
    let base = tile_base();
    var write = 0u;
    for (var read_index = 0u; read_index < count; read_index = read_index + 1u) {
        let source = base + read_index * RECORD_WORDS;
        let instance_count_word = records[source + 1u];
        if (instance_count_word == 0u) {
            continue;
        }
        // Read the whole record before writing: when nothing has been culled the
        // cursors coincide and the write would otherwise clobber the read.
        let index_count = records[source + 0u];
        let first_index = records[source + 2u];
        let base_vertex = records[source + 3u];
        let first_instance = records[source + 4u];
        let slot = base + write * RECORD_WORDS;
        records[slot + 0u] = index_count;
        records[slot + 1u] = instance_count_word;
        records[slot + 2u] = first_index;
        records[slot + 3u] = base_vertex;
        records[slot + 4u] = first_instance;
        write = write + 1u;
    }
    // The whole tile segment past the drawn prefix is zeroed, so the segment is a
    // pure function of the input and an empty frame leaves no previous record.
    for (var index = write; index < tile_capacity(); index = index + 1u) {
        let slot = base + index * RECORD_WORDS;
        for (var word = 0u; word < RECORD_WORDS; word = word + 1u) {
            records[slot + word] = 0u;
        }
    }
    plan_counts[0] = write;
}

@compute @workgroup_size(64)
fn frame_draw_plan_scatter_main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if (index >= instance_count()) {
        return;
    }
    if (scatter_culls(index)) {
        slots[index] = 0u;
        return;
    }
    slots[index] = 1u;
}

@compute @workgroup_size(1)
fn frame_draw_plan_scatter_compact_main() {
    let count = instance_count();
    let group_total = group_count();
    let capacity = instance_capacity();
    let base = scatter_base();

    // Phase 1: clear the per-group scratch over the whole table, so entries past
    // this frame's group count cannot leak a previous frame's cursor.
    for (var group = 0u; group < group_capacity(); group = group + 1u) {
        group_state[group] = vec4<u32>(0u, 0u, 0u, 0u);
    }
    // Phase 2: clear the verdict tail past this frame's instance count.
    for (var index = count; index < capacity; index = index + 1u) {
        slots[index] = 0u;
    }

    // Phase 3: count survivors per group in ascending slot order.
    for (var index = 0u; index < count; index = index + 1u) {
        if (slots[index] == 0u) {
            continue;
        }
        let group = bitcast<u32>(scatter_word(index, 0u));
        let state = group_state[group];
        group_state[group] = vec4<u32>(state.x, state.y, state.z + 1u, 0u);
    }

    // Phase 4: exclusive prefix sum. `x` becomes the group's write cursor, `y`
    // its run offset. Groups are visited in ascending index, so the run layout is
    // a pure function of the counts.
    var offset = 0u;
    for (var group = 0u; group < group_total; group = group + 1u) {
        let state = group_state[group];
        group_state[group] = vec4<u32>(offset, offset, state.z, 0u);
        offset = offset + state.z;
    }
    let visible = offset;

    // Phase 5: second ascending walk, appending each survivor to its group's run
    // in the *instance plane*, which is disjoint from the verdict plane read here.
    for (var index = 0u; index < count; index = index + 1u) {
        if (slots[index] == 0u) {
            continue;
        }
        let group = bitcast<u32>(scatter_word(index, 0u));
        let state = group_state[group];
        slots[capacity + state.x] = index;
        group_state[group] = vec4<u32>(state.x + 1u, state.y, state.z, 0u);
    }

    // Phase 6: zero the unused tail of the instance plane so the whole plane is a
    // pure function of the input.
    for (var index = visible; index < capacity; index = index + 1u) {
        slots[capacity + index] = 0u;
    }

    // Phase 7: one record per group, positionally. An empty group publishes
    // `instance_count = 0`, which the indirect draw treats as a no-op.
    for (var group = 0u; group < group_total; group = group + 1u) {
        let state = group_state[group];
        let entry = groups[group];
        let slot = base + group * RECORD_WORDS;
        records[slot + 0u] = entry.x;
        records[slot + 1u] = state.z;
        records[slot + 2u] = entry.y;
        records[slot + 3u] = entry.z;
        records[slot + 4u] = state.y;
    }
    // Phase 8: zero the rest of the scatter segment, so a frame with fewer groups
    // than the buffer holds leaves no previous record behind.
    for (var group = group_total; group < group_capacity(); group = group + 1u) {
        let slot = base + group * RECORD_WORDS;
        for (var word = 0u; word < RECORD_WORDS; word = word + 1u) {
            records[slot + word] = 0u;
        }
    }

    // `plan_counts[1]` is the number of positional scatter records; a frame that
    // dispatched no scatter pair leaves it zero, so the consumer draws nothing
    // even though the segment bytes exist.
    plan_counts[1] = group_total;
    plan_counts[2] = visible;
}
