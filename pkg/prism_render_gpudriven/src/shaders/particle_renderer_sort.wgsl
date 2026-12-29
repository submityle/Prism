struct ParticleInput {
    center_radius: vec4<f32>,
    depth: f32,
    particle_index: u32,
    flags: u32,
    emitter_id: u32,
    ribbon_id: u32,
    birth_lo: u32,
    birth_hi: u32,
    topology_flags: u32,
}

struct SortItem {
    source_index: u32,
    depth_key: u32,
}

struct Step {
    k: u32,
    j: u32,
    topology: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> sort_source: array<SortItem>;
@group(0) @binding(1) var<storage, read_write> sort_destination: array<SortItem>;
@group(0) @binding(2) var<uniform> step: Step;
@group(0) @binding(3) var<storage, read> particles: array<ParticleInput>;

fn item_less_or_equal(a: SortItem, b: SortItem) -> bool {
    if a.source_index == b.source_index {
        return true;
    }
    if a.source_index == 0xffffffffu {
        return false;
    }
    if b.source_index == 0xffffffffu {
        return true;
    }
    let pa = particles[a.source_index];
    let pb = particles[b.source_index];
    if step.topology != 0u {
        if pa.emitter_id != pb.emitter_id {
            return pa.emitter_id < pb.emitter_id;
        }
        if pa.ribbon_id != pb.ribbon_id {
            return pa.ribbon_id < pb.ribbon_id;
        }
        if pa.birth_hi != pb.birth_hi {
            return pa.birth_hi < pb.birth_hi;
        }
        if pa.birth_lo != pb.birth_lo {
            return pa.birth_lo < pb.birth_lo;
        }
    } else if a.depth_key != b.depth_key {
        return a.depth_key < b.depth_key;
    }
    let a_id = pa.particle_index;
    let b_id = pb.particle_index;
    if a_id != b_id {
        return a_id < b_id;
    }
    return a.source_index < b.source_index;
}

@compute @workgroup_size(64)
fn sort_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if index >= arrayLength(&sort_source) {
        return;
    }
    let partner = index ^ step.j;
    let left = sort_source[index];
    let right = sort_source[partner];
    let ascending = (index & step.k) == 0u;
    let is_lower = (index & step.j) == 0u;
    let left_before_right = item_less_or_equal(left, right);
    let choose_left = (ascending == is_lower) == left_before_right;
    if choose_left {
        sort_destination[index] = left;
    } else {
        sort_destination[index] = right;
    }
}
