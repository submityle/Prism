// Planet terrain tile culling and indirect draw-argument generation.
//
// Two entry points, one module, one bind group:
//
//   `terrain_cull_candidates_main` evaluates the four host selection rules for
//   one candidate tile per thread and writes a positional 20-byte indirect
//   record. A culled candidate writes `instance_count = 0`, an admitted one
//   writes `instance_count = 1` and its index span.
//
//   `terrain_cull_compact_main` runs as a single invocation, walks the records
//   in ascending candidate slot order and copies every admitted record to the
//   front of the same buffer, then publishes the admitted count. Because the
//   write cursor never passes the read cursor, the in-place copy is safe, and
//   because one thread orders the whole compaction, the draw list is exactly the
//   ascending subsequence of admitted slots. No atomic is used anywhere.
//
// # Fixed point, no float
//
// Every geometric quantity is Q16.16 in an `i32`: resolution `2^-16`
// (`TERRAIN_CULL_FIXED_UNIT`), so an in-domain field is within `2^-17` of the
// caller's value. The kernel contains no `f32`/`f64` value and no atomic, so no
// vendor floating-point latitude (FMA contraction, denormal flush, ULP of a
// transcendental) can reach the decision, and the reduction has no order to
// depend on. Every product is one `mul_q16` with round-half-away-from-zero,
// every add saturates at `+/-2147483647`, and the square root is the exact
// integer floor.
//
// # Conservatism
//
// The kernel may cull *less* than the host, never more. Each rule compares a
// lower bound of the host's quantity against an upper bound of its threshold:
//
//   frustum   `sd_low + radius_upper < 0`         implies  `sd + r < 0`
//   distance  `length_floor - radius_upper > max_upper`
//   LOD       `lod > max_lod` (exact) and `screen_error_floor > max_error_upper`
//   occlusion `worst_occluder_depth < near_depth_upper`
//
// The packing side supplies the bounds: centers and plane data round to nearest,
// `radius` rounds up and carries `TERRAIN_CULL_RADIUS_SLACK` (the derived bound
// on every rounding error the frustum dot product can accumulate), thresholds
// round up, and `screen_error` rounds down. `docs/terrain_cull_zh.md` records the
// derivation.
//
// # Input record: 4 rows of `vec4<i32>` (64 bytes), row N at word `16 * id + N`
//   row 0 (index_count, first_index, base_vertex, lod)
//   row 1 (center.x, center.y, center.z, radius)          Q16.16, camera-relative
//   row 2 (max_distance, screen_error, rect_min_x, rect_min_y)
//   row 3 (rect_max_x, rect_max_y, near_depth, 0)
//
// `rect_*` are inclusive pyramid cell coordinates; `near_depth` is the tile's
// nearest depth in the same monotonic `u32` units as the pyramid. Both are only
// read when `occlusion_enabled` is set and every cell of the rectangle is in
// range.
//
// # Output record: 5 words (20 bytes), word N at `5 * id + N`
//   (index_count, instance_count, first_index, base_vertex, first_instance)
//
// exactly `DRAW_INDEXED_INDIRECT_ARGS_SIZE` bytes of the render driver's
// `draw_indexed_indirect` layout. `first_instance` carries the candidate slot,
// which is how a recorded draw maps back to a tile after compaction.
//
// # Uniform: 9 rows of `vec4<i32>` (144 bytes)
//   rows 0..5 (plane.normal.x, plane.normal.y, plane.normal.z, plane.distance)
//   row 6     (candidate_count, max_lod, max_screen_error, occlusion_enabled)
//   row 7     (occluder_cells_x, occluder_cells_y, 0, 0)
//   row 8     (hzb_base_x, hzb_base_y, hzb_levels, 0)   -- 0 when there is no chain
//
// Plane distances are pre-folded by the host so that the planes are expressed in
// the same camera-at-origin frame as the centers; the kernel never needs the
// camera position.
//
// # Two candidate entries
//
// `terrain_cull_candidates_main` reads the single-level occluder grid at binding
// 3. `terrain_cull_candidates_hzb_main` reads the hierarchical Z buffer at
// binding 5 instead, and differs in nothing else: same four rules, same 20-byte
// records, same compaction. The host picks the entry when it builds the pipeline,
// so the two never share a bind group and the legacy stage keeps its exact
// five-binding layout and byte model.

const CANDIDATE_ROWS: u32 = 4u;
const RECORD_WORDS: u32 = 5u;
const PLANE_COUNT: u32 = 6u;

// A pyramid cell with no recorded occluder. Larger than any real depth, so it
// loses the "worst cell" reduction and can never cause a cull.
const DEPTH_FAR: u32 = 4294967295u;

// Most level cells one hierarchical query may fold.
const HZB_QUERY_CELLS: u32 = 4u;

// Saturation bounds. The symmetric range keeps negation total.
const I32_MAX: i32 = 2147483647;
const I32_MIN: i32 = -2147483647;

@group(0) @binding(0) var<uniform> uniforms: array<vec4<i32>, 9>;
@group(0) @binding(1) var<storage, read> candidates: array<vec4<i32>>;
@group(0) @binding(2) var<storage, read_write> records: array<u32>;
@group(0) @binding(3) var<storage, read> occluders: array<u32>;
@group(0) @binding(4) var<storage, read_write> draw_counts: array<u32>;
@group(0) @binding(5) var<storage, read> hzb_chain: array<u32>;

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

// Returns whether the candidate's screen rectangle is entirely covered by
// geometry nearer than its own nearest point.
//
// The reduction takes the *farthest* per-cell nearest-occluder depth over the
// rectangle. If even that depth is nearer than the tile, every cell of the
// rectangle is nearer, so the whole tile is hidden. An unrecorded cell reports
// `DEPTH_FAR` and defeats the cull, and so does a rectangle that leaves the
// pyramid: the rule refuses to cull on incomplete evidence.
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

// Rules 1..3: frustum, distance, LOD. Shared by both candidate entries, because
// the hierarchy only ever changes the occlusion rule's evidence.
fn culls_without_occlusion(index: u32) -> bool {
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

    if (candidate_word(index, 3u) > uniforms[6].y) {
        return true;
    }
    return screen_error > uniforms[6].z;
}

fn culls(index: u32) -> bool {
    if (culls_without_occlusion(index)) {
        return true;
    }
    if (uniforms[6].w != 0) {
        let cells_x = bitcast<u32>(uniforms[7].x);
        let cells_y = bitcast<u32>(uniforms[7].y);
        if (cells_x != 0u && cells_y != 0u && fully_occluded(index, cells_x, cells_y)) {
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Hierarchical Z buffer query
// ---------------------------------------------------------------------------

// `ceil(base / 2^depth)`, matching `TerrainHzbLayout::level_cells`.
fn hzb_level_cells(base: u32, depth: u32) -> u32 {
    return (base + ((1u << depth) - 1u)) >> depth;
}

// The first word of `depth`, matching `TerrainHzbLayout::level_offset`: the sum
// of every lower level's two-words-per-cell range. Recomputed rather than stored,
// so the chain buffer is the only state the kernel needs.
fn hzb_level_offset(base: vec2<u32>, depth: u32) -> u32 {
    var offset = 0u;
    for (var lower = 0u; lower < depth; lower = lower + 1u) {
        offset = offset + 2u * hzb_level_cells(base.x, lower) * hzb_level_cells(base.y, lower);
    }
    return offset;
}

// Whether the candidate's rectangle is entirely covered by recorded geometry
// nearer than its own nearest point, decided from the chain.
//
// The rule is one inequality, evaluated at the finest level whose covering cells
// fit the fold budget:
//
//   nearest = min(near(cover cells))   nearest recorded occluder under the rect
//   farthest = max(far(cover cells))   farthest recorded occluder under the rect
//
//   nearest >= near_depth  ->  not occluded (the min tree proved it visible)
//   occluded               =  farthest < near_depth
//
// Comparing the two extremes instead of the single worst cell is what keeps the
// answer conservative: a rectangle that spans recorded rock and untouched space
// has `farthest == DEPTH_FAR` (the untouched child poisons every ancestor's
// maximum), so it can never be culled on incomplete coverage. A wrong
// implementation that folded the *minimum* extreme would cull it, which is the
// counterexample the unit tests pin.
//
// The level is the finest one that fits, and the count is non-increasing in
// `depth`, so the first fit is the tightest bound the chain can give. If no level
// fits -- impossible, the top is `1x1` -- the rule refuses.
fn hzb_fully_occluded(index: u32) -> bool {
    let base = vec2<u32>(bitcast<u32>(uniforms[8].x), bitcast<u32>(uniforms[8].y));
    let levels = bitcast<u32>(uniforms[8].z);
    let min_x = bitcast<u32>(candidate_word(index, 10u));
    let min_y = bitcast<u32>(candidate_word(index, 11u));
    let max_x = bitcast<u32>(candidate_word(index, 12u));
    let max_y = bitcast<u32>(candidate_word(index, 13u));
    if (min_x > max_x || min_y > max_y) {
        return false;
    }
    if (max_x >= base.x || max_y >= base.y) {
        return false;
    }
    let near_depth = bitcast<u32>(candidate_word(index, 14u));
    for (var level = 0u; level < levels; level = level + 1u) {
        let x0 = min_x >> level;
        let x1 = max_x >> level;
        let y0 = min_y >> level;
        let y1 = max_y >> level;
        if ((x1 - x0 + 1u) * (y1 - y0 + 1u) > HZB_QUERY_CELLS) {
            continue;
        }
        let cells_x = hzb_level_cells(base.x, level);
        let offset = hzb_level_offset(base, level);
        var nearest = DEPTH_FAR;
        var farthest = 0u;
        for (var y = y0; y <= y1; y = y + 1u) {
            for (var x = x0; x <= x1; x = x + 1u) {
                let at = offset + 2u * (y * cells_x + x);
                let cell_near = hzb_chain[at];
                let cell_far = hzb_chain[at + 1u];
                if (cell_near < nearest) {
                    nearest = cell_near;
                }
                if (cell_far > farthest) {
                    farthest = cell_far;
                }
            }
        }
        if (nearest >= near_depth) {
            return false;
        }
        return farthest < near_depth;
    }
    return false;
}

fn culls_hzb(index: u32) -> bool {
    if (culls_without_occlusion(index)) {
        return true;
    }
    if (uniforms[6].w != 0) {
        return hzb_fully_occluded(index);
    }
    return false;
}

// ---------------------------------------------------------------------------
// Entries
// ---------------------------------------------------------------------------

// Writes one 20-byte record for `index`, zeroed when the tile is culled.
fn emit_record(index: u32, culled: bool) {
    let base = index * RECORD_WORDS;
    if (culled) {
        records[base + 0u] = 0u;
        records[base + 1u] = 0u;
        records[base + 2u] = 0u;
        records[base + 3u] = 0u;
        records[base + 4u] = 0u;
        return;
    }
    records[base + 0u] = bitcast<u32>(candidate_word(index, 0u));
    records[base + 1u] = 1u;
    records[base + 2u] = bitcast<u32>(candidate_word(index, 1u));
    records[base + 3u] = bitcast<u32>(candidate_word(index, 2u));
    records[base + 4u] = index;
}

@compute @workgroup_size(64)
fn terrain_cull_candidates_main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    let count = bitcast<u32>(uniforms[6].x);
    if (index >= count) {
        return;
    }
    emit_record(index, culls(index));
}

@compute @workgroup_size(64)
fn terrain_cull_candidates_hzb_main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    let count = bitcast<u32>(uniforms[6].x);
    if (index >= count) {
        return;
    }
    emit_record(index, culls_hzb(index));
}

@compute @workgroup_size(1)
fn terrain_cull_compact_main() {
    let count = bitcast<u32>(uniforms[6].x);
    var write = 0u;
    for (var read_index = 0u; read_index < count; read_index = read_index + 1u) {
        let source = read_index * RECORD_WORDS;
        let instance_count = records[source + 1u];
        if (instance_count == 0u) {
            continue;
        }
        // Read the whole record before writing: when nothing has been culled the
        // cursors coincide and the write would otherwise clobber the read.
        let index_count = records[source + 0u];
        let first_index = records[source + 2u];
        let base_vertex = records[source + 3u];
        let first_instance = records[source + 4u];
        let slot = write * RECORD_WORDS;
        records[slot + 0u] = index_count;
        records[slot + 1u] = instance_count;
        records[slot + 2u] = first_index;
        records[slot + 3u] = base_vertex;
        records[slot + 4u] = first_instance;
        write = write + 1u;
    }
    draw_counts[0] = write;
}
