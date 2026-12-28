// Indirect dispatch-argument builder for the resident rigid stepping pipeline.
//
// One invocation turns a device-side work-item count into the `(x, y, z)` triple
// `dispatchWorkgroupsIndirect` reads, so a pass whose size depends on how many
// candidate pairs this frame's broad phase found never has to be measured on the
// host. The count is clamped to the buffer capacity the shader kernels themselves
// guard with, so an overflow dispatch cannot walk past the end of any array; the
// overflow itself is reported through the counter buffer instead.
//
// Provenance: the standard GPGPU indirect-dispatch pattern (ceil-divide with
// saturation at the device limit). No Unreal Engine source or derived code.

struct ArgsParams {
    // Work-items per workgroup of the pass reading these arguments.
    workgroup_size: u32,
    // Largest work-item count the pass's buffers have room for.
    capacity: u32,
    // Index into `counts` holding the requested work-item count.
    count_offset: u32,
    // Padding to a 16-byte boundary.
    _pad: u32,
};

// Largest workgroup count the device accepts along one dimension.
const MAX_GROUPS: u32 = 65535u;

@group(0) @binding(0) var<uniform> params: ArgsParams;
// Device-written counters; only the lane at `params.count_offset` is read.
@group(0) @binding(1) var<storage, read> counts: array<u32>;
// `(x, y, z)` workgroup counts, followed by an unused fourth lane.
@group(0) @binding(2) var<storage, read_write> args: array<u32>;

@compute @workgroup_size(1)
fn build_args() {
    let requested = counts[params.count_offset];
    let clamped = min(requested, params.capacity);
    var groups = (clamped + params.workgroup_size - 1u) / params.workgroup_size;
    if (groups > MAX_GROUPS) {
        groups = MAX_GROUPS;
    }
    args[0] = groups;
    args[1] = 1u;
    args[2] = 1u;
    args[3] = groups;
}
