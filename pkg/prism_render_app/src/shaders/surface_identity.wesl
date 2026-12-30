import prism_render_material::shaders::material::PrismMaterialHeader;

/// One immutable material/execution identity for one rasterized target pixel.
/// `0xffffffff` in the first word is the explicit invalid/sentinel value.
struct SurfaceIdentity {
    material_index: u32,
    generation: u32,
    revision: u32,
    execution_plan_index: u32,
    program_kind: u32,
    lighting_surface_index: u32,
    left_program_index: u32,
    right_program_index: u32,
    left_program_kind: u32,
    right_program_kind: u32,
    blended_channels: u32,
    mask_kind: u32,
    mask_index: u32,
    blend_domain: u32,
    left_program_id: u32,
    right_program_id: u32,
};

struct MaterialLightingSurface {
    material_index: u32,
    lighting_surface_index: u32,
};

struct LightingParams {
    counts: vec4<u32>,
    flags: vec4<u32>,
    /// The stylized block of the shared lighting record: four vec4 words this
    /// pass never reads. They are spelled out only so `gi` and `cull` land on
    /// the bytes the CPU writes — the record is one uniform shared with the
    /// composite, and WESL has no `@offset` to skip a member.
    reserved_stylized: array<vec4<u32>, 4>,
    /// GI screen-cell grid `[cells_x, cells_y, cell_count, cell_size]`.
    /// `cell_count == 0` is the admission word: no cell is handed out.
    gi: vec4<u32>,
    /// Forward+ light cull selector, read by the composite only.
    reserved_cull: vec4<u32>,
};

struct ExecutionPlanRow {
    left: u32,
    right: u32,
    family: u32,
    blended_channels: u32,
    mask_kind: u32,
    mask_index: u32,
    blend_domain: u32,
    optical_program_index: u32,
};

struct ExecutionProgramRow {
    kind: u32,
    package_slot: u32,
    permutation_count_low: u32,
    permutation_count_high: u32,
    program_id: u32,
};

struct OpticalProgramRow {
    node_offset: u32,
    node_count: u32,
    root: u32,
    hash_low: u32,
    hash_high: u32,
    instruction_cost: u32,
    depth: u32,
    reserved: u32,
};

struct OpticalNodeRow {
    opcode: u32,
    input_a: u32,
    input_b: u32,
    input_c: u32,
    input_d: u32,
    payload_a: u32,
    payload_b: u32,
    payload_c: u32,
    payload_d: u32,
    payload_e: u32,
    payload_f: u32,
    schema: u32,
};

@group(0) @binding(0) var normal_gbuffer: texture_2d<f32>;
@group(0) @binding(1) var surface_id_gbuffer: texture_2d<u32>;
@group(0) @binding(2) var<storage, read> material_headers: array<PrismMaterialHeader>;
@group(0) @binding(3) var<storage, read> execution_plans: array<ExecutionPlanRow>;
@group(0) @binding(4) var<storage, read> execution_programs: array<ExecutionProgramRow>;
@group(0) @binding(5) var<storage, read_write> surface_identity: array<SurfaceIdentity>;
@group(0) @binding(6) var<storage, read> material_lighting_surfaces: array<MaterialLightingSurface>;
@group(0) @binding(7) var<uniform> lighting_params: LightingParams;
@group(0) @binding(8) var<storage, read> optical_programs: array<OpticalProgramRow>;
@group(0) @binding(9) var<storage, read> optical_nodes: array<OpticalNodeRow>;

fn invalid_identity() -> SurfaceIdentity {
    return SurfaceIdentity(
        0xffffffffu,
        0xffffffffu,
        0xffffffffu,
        0xffffffffu,
        0xffffffffu,
        0xffffffffu,
        0xffffffffu,
        0xffffffffu,
        0xffffffffu,
        0xffffffffu,
        0xffffffffu,
        0xffffffffu,
        0xffffffffu,
        0xffffffffu,
        0xffffffffu,
        0xffffffffu,
    );
}

fn lighting_surface_for_material(material_index: u32) -> u32 {
    let count = min(lighting_params.counts.x, arrayLength(&material_lighting_surfaces));
    var low = 0u;
    var high = count;
    loop {
        if (low >= high) { break; }
        let middle = (low + high) / 2u;
        let candidate = material_lighting_surfaces[middle].material_index;
        if (candidate < material_index) {
            low = middle + 1u;
        } else {
            high = middle;
        }
    }
    if (low < count && material_lighting_surfaces[low].material_index == material_index) {
        return material_lighting_surfaces[low].lighting_surface_index;
    }
    return 0xffffffffu;
}

/// The GI cell a target pixel owns, or `0xffffffff` when the grid rejects it.
///
/// This mirrors `GiCellGrid::cell_index` in `lighting_gpu.rs` word for word. The
/// remainder column and row of a non-dividing grid are rejected by the
/// `cell >= gi.z` test rather than by a second extent comparison, so a pixel can
/// never alias into the next row of cells.
fn gi_cell_for_pixel(pixel: vec2<u32>, extent: vec2<u32>) -> u32 {
    let cell_size = lighting_params.gi.w;
    if (cell_size == 0u || pixel.x >= extent.x || pixel.y >= extent.y) {
        return 0xffffffffu;
    }
    let cell = (pixel.y / cell_size) * lighting_params.gi.x + (pixel.x / cell_size);
    if (cell >= lighting_params.gi.z) {
        return 0xffffffffu;
    }
    return cell;
}

/// The GI slot of one admitted pixel.
///
/// With `gi.z == 0` this returns exactly what `lighting_surface_for_material`
/// returned before cells existed, so the default frame stays bit-identical: the
/// only thing the new route adds is a read of one uniform word. With a cell
/// count admitted, the material mapping degrades to a *predicate* — a material
/// without a lighting surface still does not trace GI — and the slot a lit pixel
/// owns is its screen cell.
fn lighting_slot_for_pixel(pixel: vec2<u32>, extent: vec2<u32>, material_index: u32) -> u32 {
    let material_slot = lighting_surface_for_material(material_index);
    if (lighting_params.gi.z == 0u) {
        return material_slot;
    }
    let admitted = material_slot != 0xffffffffu;
    let cell = gi_cell_for_pixel(pixel, extent);
    return select(0xffffffffu, cell, admitted && cell < lighting_params.gi.z);
}

fn execution_permutation_is_valid(
    header: PrismMaterialHeader,
    program: ExecutionProgramRow,
) -> bool {
    if (program.permutation_count_high == 0u) {
        return program.permutation_count_low != 0u
            && header.execution_permutation_high == 0u
            && header.execution_permutation_low < program.permutation_count_low;
    }
    return header.execution_permutation_high < program.permutation_count_high
        || (header.execution_permutation_high == program.permutation_count_high
            && header.execution_permutation_low < program.permutation_count_low);
}

fn execution_program_identity_is_valid(program: ExecutionProgramRow) -> bool {
    if (program.kind > 3u) { return false; }
    if (program.kind < 3u && program.program_id != program.kind) { return false; }
    return true;
}

fn optical_program_is_valid(index: u32) -> bool {
    if (index >= arrayLength(&optical_programs)) { return false; }
    let descriptor = optical_programs[index];
    if (descriptor.node_count == 0u || descriptor.root >= descriptor.node_count
        || descriptor.depth == 0u || descriptor.depth > 32u) {
        return false;
    }
    if (descriptor.node_offset > arrayLength(&optical_nodes)
        || descriptor.node_count > arrayLength(&optical_nodes) - descriptor.node_offset) {
        return false;
    }
    for (var node_index = 0u; node_index < descriptor.node_count; node_index += 1u) {
        let node = optical_nodes[descriptor.node_offset + node_index];
        if (node.opcode > 10u) { return false; }
        if (node.input_a != 0xffffffffu && node.input_a >= descriptor.node_count) { return false; }
        if (node.input_b != 0xffffffffu && node.input_b >= descriptor.node_count) { return false; }
        if (node.input_c != 0xffffffffu && node.input_c >= descriptor.node_count) { return false; }
        if (node.input_d != 0xffffffffu && node.input_d >= descriptor.node_count) { return false; }
    }
    return true;
}

fn execution_plan_semantics_are_valid(
    plan: ExecutionPlanRow,
    left: ExecutionProgramRow,
    right: ExecutionProgramRow,
) -> bool {
    if ((plan.optical_program_index != 0xffffffffu
        && !optical_program_is_valid(plan.optical_program_index)) || plan.family > 2u) {
        return false;
    }
    let single = plan.right == 0xffffffffu;
    if (single) {
        let expected_family = select(1u, 0u, left.kind == 0u);
        return plan.family == expected_family
            && plan.blended_channels == 0u
            && plan.mask_kind == 0u
            && plan.mask_index == 0u
            && plan.blend_domain == 0u;
    }
    if (plan.blended_channels == 0u || (plan.blended_channels & ~31u) != 0u
        || plan.mask_kind < 1u || plan.mask_kind > 5u
        || plan.blend_domain > 2u) {
        return false;
    }
    if ((plan.blend_domain == 0u && plan.blended_channels != 31u)
        || (plan.blend_domain == 1u && plan.blended_channels != 1u)
        || (plan.blend_domain == 2u && plan.blended_channels == 0u)) {
        return false;
    }
    // Vertex and UV-channel masks still lack a producer payload in the
    // SurfaceData ABI. Texture and region masks are resolved later from the
    // same validated material-local texture rows as the composite consumer.
    if ((plan.mask_kind == 2u || plan.mask_kind == 3u)
        && plan.mask_index != 0u) {
        return false;
    }
    if (plan.mask_kind == 5u && plan.mask_index > 3u) { return false; }
    let both_lit = left.kind == 0u && right.kind == 0u;
    // FusedBuiltin is only implemented by Lit/Lit. NPR, Unlit, and every
    // registered arm must use the split/composition response path.
    if (plan.family == 1u
        || (both_lit && plan.family != 0u)
        || (!both_lit && plan.family != 2u)) {
        return false;
    }
    return true;
}

fn execution_tuple_is_supported(
    material_index: u32,
    header: PrismMaterialHeader,
) -> bool {
    if (header.is_active == 0u ||
        (header.generation == 0u && material_index != 0u) ||
        header.execution_plan_index == 0xffffffffu ||
        header.execution_program_index == 0xffffffffu ||
        header.execution_package_index == 0xffffffffu ||
        header.execution_plan_index >= arrayLength(&execution_plans) ||
        header.execution_program_index >= arrayLength(&execution_programs)) {
        return false;
    }

    let plan = execution_plans[header.execution_plan_index];
    if (plan.left == 0xffffffffu || plan.left >= arrayLength(&execution_programs)) {
        return false;
    }
    if (plan.right != 0xffffffffu && plan.right >= arrayLength(&execution_programs)) {
        return false;
    }
    let selected = execution_programs[header.execution_program_index];
    let left = execution_programs[plan.left];
    if (!execution_program_identity_is_valid(selected)
        || !execution_program_identity_is_valid(left)) {
        return false;
    }
    if (plan.right != 0xffffffffu
        && !execution_program_identity_is_valid(execution_programs[plan.right])) {
        return false;
    }
    if ((plan.left != header.execution_program_index &&
        plan.right != header.execution_program_index) ||
        selected.package_slot != header.execution_package_index ||
        !execution_permutation_is_valid(header, selected)) {
        return false;
    }
    var right = left;
    if (plan.right != 0xffffffffu) {
        right = execution_programs[plan.right];
    }
    if (!execution_plan_semantics_are_valid(plan, left, right)) {
        return false;
    }
    return true;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let extent = textureDimensions(normal_gbuffer);
    if (id.x >= extent.x || id.y >= extent.y) {
        return;
    }

    let output_index = id.y * extent.x + id.x;
    var identity = invalid_identity();
    let normal = textureLoad(normal_gbuffer, vec2<i32>(id.xy), 0);
    let material_index = textureLoad(surface_id_gbuffer, vec2<i32>(id.xy), 0).x;
    if (normal.a > 0.0 && material_index != 0xffffffffu &&
        material_index < arrayLength(&material_headers)) {
        let header = material_headers[material_index];
        if (execution_tuple_is_supported(material_index, header)) {
            let plan = execution_plans[header.execution_plan_index];
            let left = execution_programs[plan.left];
            var right_kind = 0xffffffffu;
            var right_id = 0xffffffffu;
            if (plan.right != 0xffffffffu) {
                let right = execution_programs[plan.right];
                right_kind = right.kind;
                right_id = right.program_id;
            }
            let selected = execution_programs[header.execution_program_index];
            identity = SurfaceIdentity(
                material_index,
                header.generation,
                header.revision,
                header.execution_plan_index,
                selected.kind,
                lighting_slot_for_pixel(id.xy, extent, material_index),
                plan.left,
                plan.right,
                left.kind,
                right_kind,
                plan.blended_channels,
                plan.mask_kind,
                plan.mask_index,
                plan.blend_domain,
                left.program_id,
                right_id,
            );
        }
    }
    surface_identity[output_index] = identity;
}
