//! Capacity-dependent hierarchy plumbing. All GPU work stays in bounded
//! 64-wide kernels: O(C) work and O(log_64 C) dispatch depth, no pool-size loop.

use super::*;

pub(super) fn scan_level_counts(mut count: u32) -> Vec<u32> {
    let mut levels = Vec::new();
    while count > SIMULATION_WORKGROUP_SIZE {
        count = count.div_ceil(SIMULATION_WORKGROUP_SIZE);
        levels.push(count);
    }
    levels
}

pub(super) fn scratch_bytes(capacity: u32) -> u64 {
    // C flags, C exclusive prefixes, one total, then hierarchical block sums.
    // Every entry is vec4<u32>; all arithmetic here precedes GPU allocation.
    let entries = u64::from(capacity) * 2
        + 1
        + scan_level_counts(capacity)
            .into_iter()
            .map(u64::from)
            .sum::<u64>();
    entries * 16
}

pub(super) fn simulation_shader_source(capacity: u32) -> String {
    let mut source = String::from(include_str!("../shaders/particle_sim_stages.wgsl"));
    for level in 0..scan_level_counts(capacity).len() {
        source.push_str(&format!(
            "\n@compute @workgroup_size(64) fn prefix_sums_{level}(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{ scan_sums({level}u, group.x, lane); }}\n\
             @compute @workgroup_size(64) fn add_offsets_{level}(@builtin(global_invocation_id) gid: vec3<u32>) {{ add_offsets({level}u, gid.x); }}\n"
        ));
    }
    source
}
