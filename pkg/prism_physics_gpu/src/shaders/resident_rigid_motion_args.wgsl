// Indirect dispatch-argument builder for the resident rigid broad phase.
//
// The broad phase is the only pass whose size can be legitimately zero even
// though it covers every leaf: when the previous frame reported no body movement
// the pair set, its count, and the per-leaf histogram are unchanged, so re-walking
// the hierarchy would recompute byte-identical results. This kernel turns that
// signal into `(x, y, z)` workgroup counts, so the decision stays on the device
// and the host never learns it without asking for metrics.
//
// Provenance: the standard GPGPU indirect-dispatch pattern (ceil-divide with
// saturation at the device limit). No Unreal Engine source or derived code.

struct MotionParams {
    // Number of owner leaves the broad phase would cover.
    leaf_count: u32,
    // Workgroup size of the broad-phase passes that read these arguments.
    workgroup_size: u32,
    // Lane of the counter block holding the previous frame's movement flag.
    flag_lane: u32,
    // Padding to a 16-byte boundary.
    _pad: u32,
};

// Largest workgroup count the device accepts along one dimension.
const MAX_GROUPS: u32 = 65535u;

@group(0) @binding(0) var<uniform> params: MotionParams;
// Device-written counters; only the lane at `params.flag_lane` is read.
@group(0) @binding(1) var<storage, read> counts: array<u32>;
// `(x, y, z)` workgroup counts, followed by an unused fourth lane.
@group(0) @binding(2) var<storage, read_write> args: array<u32>;

@compute @workgroup_size(1)
fn build_motion_args() {
    var groups = 0u;
    if (counts[params.flag_lane] != 0u) {
        groups = (params.leaf_count + params.workgroup_size - 1u) / params.workgroup_size;
    }
    if (groups > MAX_GROUPS) {
        groups = MAX_GROUPS;
    }
    args[0] = groups;
    args[1] = 1u;
    args[2] = 1u;
    args[3] = groups;
}
