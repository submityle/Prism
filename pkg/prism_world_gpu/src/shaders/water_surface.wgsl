// Expands integer water-cell records into welded water-surface vertices.
//
// One invocation expands one cell record into its four lattice-corner vertices,
// so a workgroup of 64 covers 64 cells and 256 vertices. Every value is an
// integer: coordinates are millimetres, heights are millimetres, and the corner
// index is the only tag. The kernel reads the same 64-byte record layout that
// `water_surface::record::WaterSurfaceCellRecord` writes and produces the same
// vertex words as its host twin, which is what the readback parity test asserts.
//
// Invariants the host enforces before dispatch, so the kernel does not check
// them: `params.count` is the number of valid records, every record's ABI word
// equals `params.abi`, and `(x + 1) * cell_mm` and `(z + 1) * cell_mm` fit an
// `i32`.

struct WaterSurfaceParams {
    // Cell edge in millimetres; even, so corner products are exact.
    cell_mm: u32,
    // Number of records to expand.
    count: u32,
    // Record ABI version this kernel expects.
    abi: u32,
    // Reserved, must be zero.
    reserved: u32,
}

@group(0) @binding(0) var<uniform> params: WaterSurfaceParams;
@group(0) @binding(1) var<storage, read> cells: array<u32>;
@group(0) @binding(2) var<storage, read_write> vertices: array<u32>;

// Expands corner `corner` of cell `cell` into vertex word 0..3.
//
// Word layout is `[x_mm, height_mm, z_mm, 0]`: the same four words
// `WaterSurfaceVertex::words` returns, so the readback is byte-comparable
// without a reinterpretation step. The last word is reserved and written as
// zero: welding merges every referent of a lattice corner into one vertex, so
// the corner index must not reach the buffer.
fn write_corner(cell: u32, corner: u32, x: i32, z: i32) {
    let record = cell * 16u;
    let dx = i32(corner & 1u);
    let dz = i32((corner >> 1u) & 1u);
    let cell_mm = i32(params.cell_mm);
    let x_mm = (x + dx) * cell_mm;
    let z_mm = (z + dz) * cell_mm;
    let level_mm = bitcast<i32>(cells[record + 4u + corner]);
    let base = (cell * 4u + corner) * 4u;
    vertices[base] = bitcast<u32>(x_mm);
    vertices[base + 1u] = bitcast<u32>(level_mm);
    vertices[base + 2u] = bitcast<u32>(z_mm);
    vertices[base + 3u] = 0u;
}

@compute @workgroup_size(64, 1, 1)
fn water_surface_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let cell = id.x;
    if (cell >= params.count) {
        return;
    }
    let base = cell * 16u;
    let x = bitcast<i32>(cells[base]);
    let z = bitcast<i32>(cells[base + 1u]);
    for (var corner = 0u; corner < 4u; corner = corner + 1u) {
        write_corner(cell, corner, x, z);
    }
}
