// Indirect dispatch-argument builder for the resident rigid joint stage.
//
// The joint stage used to be the one pass group that ignored the broad-phase
// motion gate: it ran on every frame even when the previous frame reported that
// no body moved, so a fully settled articulated scene paid for a row count, a
// row scan, a row fill, a row sort, and 4 + 4 * (velocity + relax) joint passes
// that provably rewrote byte-identical state. This kernel turns the same
// device-side movement flag the broad phase consumes into the joint stage's own
// `(x, y, z)` workgroup counts, so a closed gate means zero workgroups for every
// joint-shaped dispatch and the host never learns the decision without asking for
// metrics.
//
// The joint stage is shaped two ways, plus a scan:
//
//   * block 0: joint-slot dispatches (row count, row fill, solve, relax,
//     project) sized by the immutable joint count;
//   * block 1: per-body dispatches (clear, row sort, apply, apply position)
//     sized by the body *capacity*. Capacity rather than count because the row
//     table has one sentinel slot past the last body, `joint_clear` fills it, and
//     every other per-body pass reads `joint_row_counts[i + 1]`; those passes
//     guard on the body count themselves, so the extra workgroup is a no-op
//     there and the sentinel is never left stale;
//   * blocks 2..: the joint row table's multi-level exclusive scan, one block per
//     pyramid level, sized by that level's element count.
//
// The scan level lengths are a pure function of the level-0 element count and
// the scan block width, so this kernel re-derives them instead of receiving a
// list: level 0 covers `body_capacity` elements (the row table is allocated for
// every body plus the sentinel), and each level above it covers one element per
// block of the level below.
//
// Provenance: the standard GPGPU indirect-dispatch pattern (ceil-divide with
// saturation at the device limit). No Unreal Engine source or derived code.

struct JointArgsParams {
    // `(joint slot count, body capacity, movement flag lane, unused)`.
    counts: vec4<u32>,
    // `(joint workgroup size, body workgroup size, scan block width, row scan
    // level count)`.
    workgroups: vec4<u32>,
};

// Largest workgroup count the device accepts along one dimension.
const MAX_GROUPS: u32 = 65535u;
// Argument blocks reserved for the joint row scan's level pyramid. Eight levels
// cover 512^8 elements, which is far past any `u32` body capacity, so the loop
// bound never truncates a real chain; it exists so the kernel has a static upper
// bound and can zero the blocks a shorter chain does not use.
const MAX_SCAN_LEVELS: u32 = 8u;

@group(0) @binding(0) var<uniform> params: JointArgsParams;
// Device-written counters; only the lane at `params.counts.z` is read.
@group(0) @binding(1) var<storage, read> counts: array<u32>;
// `(x, y, z)` workgroup counts followed by an unused fourth lane, in the order
// the header describes.
@group(0) @binding(2) var<storage, read_write> args: array<u32>;

// `items` elements in workgroups of `size`, saturated at the device limit.
fn groups_for(items: u32, size: u32) -> u32 {
    var groups = (items + size - 1u) / size;
    if (groups > MAX_GROUPS) {
        groups = MAX_GROUPS;
    }
    return groups;
}

// Writes one `(x, y, z, unused)` argument block.
fn write_block(base: u32, groups: u32) {
    args[base] = groups;
    args[base + 1u] = 1u;
    args[base + 2u] = 1u;
    args[base + 3u] = 0u;
}

@compute @workgroup_size(1)
fn build_joint_args() {
    let open = counts[params.counts.z] != 0u;

    // Joint-slot and per-body dispatches.
    var slots = 0u;
    var bodies = 0u;
    if (open) {
        slots = groups_for(params.counts.x, params.workgroups.x);
        bodies = groups_for(params.counts.y, params.workgroups.y);
    }
    write_block(0u, slots);
    write_block(4u, bodies);

    // Joint row scan: one block per level, in the same 512-fold pyramid the host
    // records, so each level's dispatch is sized exactly and the coarser levels
    // never over-dispatch into a `block_sums` slab sized for their own length.
    let levels = min(params.workgroups.w, MAX_SCAN_LEVELS);
    var items = params.counts.y;
    for (var level = 0u; level < MAX_SCAN_LEVELS; level = level + 1u) {
        let base = 8u + level * 4u;
        if (level >= levels) {
            write_block(base, 0u);
            continue;
        }
        let groups = groups_for(items, params.workgroups.z);
        write_block(base, select(0u, groups, open));
        // Every block of this level becomes one element of the next level.
        items = groups;
    }
}
