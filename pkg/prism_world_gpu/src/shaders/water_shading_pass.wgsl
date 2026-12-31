// Water shading compositing pass.
//
// This is the consumer the shading kernel (`water_shading.wgsl`) was missing: a
// raster pass that reads one `WaterShadingRecord` per wet cell and turns it into
// a colour so the attributes actually modulate the product image.
//
// # Binding ABI (group 0)
//
// | binding | resource | access | size |
// | --- | --- | --- | --- |
// | 0 | `WaterShadingPassParams` | uniform | 128 B |
// | 1 | shading records | storage, read | 8 × `u32` per cell (32 B) |
// | 2 | cell grid | storage, read | one `u32` per lattice slot (4 B) |
//
// The vertex ABI is the water-surface vertex record (16 B: `x_mm`, `height_mm`,
// `z_mm`, `flags`), read here as `vec3<i32>`; `flags` is constant zero and is
// not read.
//
// # Uniform layout (little endian, four-byte lanes)
//
// | offset | field | meaning |
// | --- | --- | --- |
// | 0 | `view_projection` | 4 × `vec4<f32>`, **row major**: lane `i` is row `i` |
// | 64 | `base_color_q16` | base colour rgb, `w` = ambient term |
// | 80 | `sky_color_q16` | sky colour rgb, `w` = diffuse term |
// | 96 | `grid` | `x`, `z` lattice origin, `z` = width, `w` = height |
// | 112 | `cell_meta` | `x` = cell size mm, `y` = record count, `z` = ABI, `w` = reserved |
//
// `meta` alone is a WGSL reserved keyword (`meta`/`meta!`), so the field is
// named `cell_meta`; the byte offset, not the name, is the contract.
//
// Row-major with an explicit dot product is deliberate: a column-major matrix
// would make the uniform a transpose of the Rust mirror, which is exactly the
// kind of silent misread this pass cannot afford.
//
// # Shading formula
//
// All shading arithmetic is Q16.16 integers, so the host twin in
// `text/reference/water_shading_pass.rs` reproduces it bit for bit:
//
// ```text
// fresnel   = record word 4                      (Schlick, computed upstream)
// normal    = record words 0..2                  (unit, Q16.16)
// cosine    = clamp(n·UP, 0, 65536)              (Q16.16)
// light     = ambient + mul_q16(diffuse, cosine) (≤ 65536, see below)
// mixed     = base + mul_q16(sky - base, fresnel)
// shade     = clamp(mul_q16(mixed, light), 0, 65536)
// byte      = (shade * 255 + 32768) >> 16
// colour    = byte / 255
// ```
//
// `mul_q16(x, y)` is `(x * y) >> 16`, computed by splitting `x` into its high
// and low halves: the naive product reaches `65536 * 65536 = 2^32` for the
// documented palette, one bit past `i32`, and a 32-bit wrap there would tint the
// water with a colour nobody authored. The split is exact — `x * y` is a
// multiple of `2^16` plus `(x & 0xFFFF) * y`, so the floor of the shifted sum is
// the floor of `x * y / 2^16` — and its factors stay inside `u32` because the
// second operand is always a Q16.16 fraction in `[0, 65536]`. `light` and `mixed`
// are bounded by the same interval: `ambient + diffuse <= 1` is validated before
// upload, and the blend of two colours is a convex combination.
//
// `UP` is `(0, 1, 0)`: a diffuse term from the sky, not a scene light, so a
// tilted surface darkens and a grazing view brightens through `fresnel`. The
// quantisation happens in integers and only then becomes `f32`, because
// `byte / 255` round-trips exactly through an eight-bit unorm target while
// letting the hardware round `shade / 65536` would not (a tie at exactly half a
// quantisation step rounds differently).
//
// A fragment that lands on a lattice slot with no record is `discard`ed rather
// than painted: the grid covers the bounding box of the wet cells, so slots
// inside that box are dry holes and the earlier pass's colour must survive
// there.
//
// Zero floating-point work outside clip-space transform and the final unorm
// conversion; zero atomics.

struct WaterShadingPassParams {
    view_projection: mat4x4<f32>,
    base_color_q16: vec4<u32>,
    sky_color_q16: vec4<u32>,
    grid: vec4<i32>,
    cell_meta: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: WaterShadingPassParams;
@group(0) @binding(1) var<storage, read> records: array<u32>;
@group(0) @binding(2) var<storage, read> grid: array<u32>;

/// Little-endian words per shading record (`WATER_SHADING_RECORD_BYTES / 4`).
const RECORD_WORDS: u32 = 8u;
/// Q16.16 one.
const Q16_ONE: i32 = 65536;
/// The light the diffuse term is measured against: straight up.
const LIGHT_Q16: vec3<i32> = vec3<i32>(0, 65536, 0);
/// An empty grid slot: record indices are stored biased by one.
const DRY_SLOT: u32 = 0u;

struct VertexOutput {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec2<f32>,
};

/// Row-major transform: lane `i` of the matrix is row `i`.
fn clip_position(position: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        dot(params.view_projection[0], position),
        dot(params.view_projection[1], position),
        dot(params.view_projection[2], position),
        dot(params.view_projection[3], position),
    );
}

@vertex
fn water_shading_pass_vs(@location(0) position: vec3<i32>) -> VertexOutput {
    let world = vec3<f32>(f32(position.x), f32(position.y), f32(position.z));
    var out: VertexOutput;
    out.clip = clip_position(vec4<f32>(world, 1.0));
    out.world = world.xz;
    return out;
}

/// `(x * y) >> 16` for `y` in `[0, 65536]`, without 32-bit overflow.
///
/// `x * y` can reach `2^32` for the documented palette, so the product is taken
/// as `high * y * 2^16 + low * y` with `low * y < 2^32`: the low half fits `u32`
/// and the high half is at most `2 * 65536`.
fn mul_q16(x: i32, y: i32) -> i32 {
    let high = x >> 16;
    let low = u32(x & 0xFFFF);
    return high * y + i32((low * u32(y)) >> 16);
}

/// Q16.16 dot product; every component of `b` must be in `[0, 65536]`.
fn dot_q16(a: vec3<i32>, b: vec3<i32>) -> i32 {
    return mul_q16(a.x, b.x) + mul_q16(a.y, b.y) + mul_q16(a.z, b.z);
}

/// Linear blend of two Q16.16 channels: `base + (sky - base) * fresnel`.
fn mix_q16(base: i32, sky: i32, fresnel: i32) -> i32 {
    return base + mul_q16(sky - base, fresnel);
}

/// Ambient plus a Lambert term against [`LIGHT_Q16`].
///
/// The cosine is clamped to one because the light is a unit vector: without the
/// clamp a quantisation over-shoot could make `light` exceed one, and `mixed`
/// times a `light` above one would leave the documented clamp domain.
fn light_q16(normal: vec3<i32>, ambient: i32, diffuse: i32) -> i32 {
    let cosine = clamp(dot_q16(normal, LIGHT_Q16), 0, Q16_ONE);
    return ambient + mul_q16(diffuse, cosine);
}

/// Scales a mixed channel by the light term, clamped to one.
fn shade_q16(mixed: i32, light: i32) -> i32 {
    return clamp(mul_q16(mixed, light), 0, Q16_ONE);
}

/// Q16.16 to an eight-bit unorm code, rounding to nearest.
fn quantise_q16(value: i32) -> u32 {
    return u32((value * 255 + 32768) >> 16);
}

@fragment
fn water_shading_pass_fs(in: VertexOutput) -> @location(0) vec4<f32> {
    let cell_mm = f32(params.cell_meta.x);
    let lattice = vec2<i32>(
        i32(floor(in.world.x / cell_mm)),
        i32(floor(in.world.y / cell_mm)),
    );
    let local = lattice - vec2<i32>(params.grid.x, params.grid.y);
    if (local.x < 0 || local.y < 0 || local.x >= params.grid.z || local.y >= params.grid.w) {
        discard;
    }
    let slot = u32(local.y) * u32(params.grid.z) + u32(local.x);
    let index = grid[slot];
    if (index == DRY_SLOT) {
        discard;
    }

    let base = (index - 1u) * RECORD_WORDS;
    let normal = vec3<i32>(
        i32(records[base]),
        i32(records[base + 1u]),
        i32(records[base + 2u]),
    );
    let fresnel = i32(records[base + 4u]);
    let ambient = i32(params.base_color_q16.w);
    let diffuse = i32(params.sky_color_q16.w);
    let light = light_q16(normal, ambient, diffuse);

    let red = quantise_q16(shade_q16(
        mix_q16(i32(params.base_color_q16.x), i32(params.sky_color_q16.x), fresnel),
        light,
    ));
    let green = quantise_q16(shade_q16(
        mix_q16(i32(params.base_color_q16.y), i32(params.sky_color_q16.y), fresnel),
        light,
    ));
    let blue = quantise_q16(shade_q16(
        mix_q16(i32(params.base_color_q16.z), i32(params.sky_color_q16.z), fresnel),
        light,
    ));
    return vec4<f32>(f32(red) / 255.0, f32(green) / 255.0, f32(blue) / 255.0, 1.0);
}
