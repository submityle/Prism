// Scatter wind per-vertex deform (ABI v1).
//
// The wind pose tilts a whole scatter instance rigidly. This kernel bends each
// vertex instead: the bend angle grows with the *normalised height* of the
// vertex, so the instance behaves like a cantilever instead of a rotating
// board.
//
// For a vertex at local height `y` (millimetres, pivot at `y = 0`, top at
// `y = height`):
//
//   t        = clamp(y, 0, height)
//   b(t)     = bend * t^2 / height^2                     the h^2 growth law
//   theta(t) = atan(b(t) / height)                       the local cantilever angle
//   cos, sin = height / D, b(t) / D       with D = ceil_isqrt(height^2 + b(t)^2)
//
// and the vertex is rotated by `theta(t)` about the pivot, around the horizontal
// axis that is perpendicular to the wind direction. Every quantity above is an
// integer, so both sides of the CPU/GPU comparison evaluate the identical
// formula: `cos`/`sin` are Q15 (`32768` == 1) and the angle is never materialised
// as a float. `theta(t)` is not needed to rotate, only `cos` and `sin`, so the
// `atan` in the definition is a description, not an operation.
//
// Rotating a point in the plane spanned by the wind direction `d` (Q15, unit)
// and the local `+y` axis:
//
//   along  = (d.x * p.x + d.z * p.z) >> 15
//   across = (d.z * p.x - d.x * p.z) >> 15
//   along' = (along * cos + p.y * sin) >> 15
//   y'     = (p.y * cos - along * sin) >> 15
//   p'     = (d * along' + perp(d) * across, y')
//
// Note `p.y` is used un-clamped in the rotation while the angle uses the clamped
// `t`: a vertex below the pivot keeps `sin == 0` and is copied bit-exactly, and a
// vertex above the top rotates with the tip angle, so the deformation is
// continuous in `y`.
//
// Normals rotate with the same `cos`/`sin` and are renormalised to the Q15 length
// `32767` so the record stays a legal ABI vertex for the next stage. When
// `sin == 0` the input vertex is copied verbatim instead: that is what makes the
// rest pose (`bend == 0`) and the pivot ring (`t == 0`) bit-exactly fixed.
//
// LOD cross-fade: two LOD samples `a` and `b` of the same vertex are blended with
// the Q16 weight `w` (`65536` == 1) per component,
//
//   mix(a, b, w) = ((a * (65536 - w) + 32768) >> 16)
//                + ((b * w + 32768) >> 16)
//
// which is exact at `w == 0` (`a`) and `w == 65536` (`b`) because the discarded
// `32768` is strictly below the shift, and is within one unit of the exact
// rational blend in between.
//
// Fail-closed. A dispatch that is only a copy (no compute pass) leaves the record
// buffer untouched, which is indistinguishable from "the kernel deleted the
// vertices". Every record therefore carries `RECORD_FLAG_PROCESSED` in its last
// word, so a reader can prove the kernel ran. The kernel itself trusts its
// uniform block: the host validates the ABI version, the vertex/instance counts,
// the weight and every packed range before the first write, so the arithmetic
// below stays inside `i32` by construction (see the bounds in
// `docs/scatter_wind_deform_zh.md`).

const Q15_MAX: i32 = 32767;
const Q15_ONE: i32 = 32768;
const WEIGHT_ONE: u32 = 65536u;
const ROUND_HALF: i32 = 32768;

const PARAM_FLAG_LOD_B_PRESENT: u32 = 1u;
const INSTANCE_FLAG_STILL: u32 = 1u;

const RECORD_FLAG_PROCESSED: u32 = 1u;
const RECORD_FLAG_BENDED: u32 = 2u;
const RECORD_FLAG_STILL_INSTANCE: u32 = 4u;
const RECORD_FLAG_LOD_B_USED: u32 = 8u;

struct DeformParams {
    // Vertices in this dispatch.
    count: u32,
    // Vertices per owned instance; `count` must be a multiple of it.
    vertices_per_instance: u32,
    // LOD cross-fade weight, Q16, `0..=65536`.
    weight_q16: u32,
    // `count / vertices_per_instance`.
    instance_count: u32,
    // Must equal `SCATTER_WIND_DEFORM_ABI_VERSION`.
    abi_version: u32,
    // `PARAM_FLAG_LOD_B_PRESENT` when the request carries a second LOD.
    flags: u32,
    // Must be 0.
    reserved0: u32,
    // Must be 0.
    reserved1: u32,
}

struct DeformInstance {
    // Instance height in millimetres, `1..=32767`.
    height_mm: u32,
    // Wind direction X, Q15 (bitcast of `i32`).
    dir_x_q15: u32,
    // Wind direction Z, Q15 (bitcast of `i32`).
    dir_z_q15: u32,
    // Tip displacement at `h == 1` in millimetres, `0..=32767`.
    bend_mm: u32,
    // Low 16 bits `strength01`, high 16 bits instance flags.
    strength_and_flags: u32,
    // Must be 0.
    reserved: u32,
}

struct DeformVertex {
    // Local position in millimetres, within the ABI sphere (bitcast of `i32`).
    x_mm: u32,
    // See `x_mm`.
    y_mm: u32,
    // See `x_mm`.
    z_mm: u32,
    // Normal, Q15 (bitcast of `i32`).
    nx_q15: u32,
    // See `nx_q15`.
    ny_q15: u32,
    // See `nx_q15`.
    nz_q15: u32,
}

struct DeformRecord {
    // Deformed local position in millimetres (bitcast of `i32`).
    x_mm: u32,
    // See `x_mm`.
    y_mm: u32,
    // See `x_mm`.
    z_mm: u32,
    // The weight this record was produced with, Q16.
    weight_q16: u32,
    // Deformed normal, Q15, length `32767` (bitcast of `i32`).
    nx_q15: u32,
    // See `nx_q15`.
    ny_q15: u32,
    // See `nx_q15`.
    nz_q15: u32,
    // `RECORD_FLAG_*` bits; `RECORD_FLAG_PROCESSED` proves the dispatch ran.
    flags: u32,
}

struct BentVertex {
    // Position after the bend.
    position: vec3<i32>,
    // Normal after the bend and renormalisation.
    normal: vec3<i32>,
    // Whether `cos`/`sin` rotated the sample (false means verbatim copy).
    bended: bool,
}

@group(0) @binding(0) var<uniform> params: DeformParams;
@group(0) @binding(1) var<storage, read> instances: array<DeformInstance>;
@group(0) @binding(2) var<storage, read> lod_a: array<DeformVertex>;
@group(0) @binding(3) var<storage, read> lod_b: array<DeformVertex>;
@group(0) @binding(4) var<storage, read_write> records: array<DeformRecord>;

// Floor square root for a `u32`; the same bit-restoring loop as the CPU side.
// The smallest `root` with `root * root >= value`, matching the host helper.
fn integer_sqrt_ceil(value: u32) -> u32 {
    let root = integer_sqrt(value);
    if (root * root < value) {
        return root + 1u;
    }
    return root;
}

fn integer_sqrt(value: u32) -> u32 {
    var remainder = value;
    var root: u32 = 0u;
    var bit: u32 = 1u << 30u;
    while (bit > remainder) {
        bit = bit >> 2u;
    }
    while (bit != 0u) {
        if (remainder >= root + bit) {
            remainder = remainder - (root + bit);
            root = (root >> 1u) + bit;
        } else {
            root = root >> 1u;
        }
        bit = bit >> 2u;
    }
    return root;
}

// `cos`/`sin` of the local cantilever angle at `local_y_mm`, as Q15 (`32768` == 1).
//
// `sin` is exactly 0 when the sample sits at or below the pivot or the instance
// does not bend at all; both sides use that as the trigger for the verbatim copy.
fn tilt_cos_sin(height_mm: u32, bend_mm: u32, local_y_mm: i32) -> vec2<i32> {
    let height = i32(height_mm);
    var t = local_y_mm;
    if (t < 0) {
        t = 0;
    }
    if (t > height) {
        t = height;
    }
    if (bend_mm == 0u) {
        return vec2<i32>(Q15_ONE, 0);
    }
    // h^2 growth law in integers: b(t) = bend * t^2 / height^2, evaluated as
    // `(bend * (t*t / height)) / height` so no intermediate leaves `i32`.
    let b_local = (i32(bend_mm) * ((t * t) / height)) / height;
    if (b_local == 0) {
        return vec2<i32>(Q15_ONE, 0);
    }
    // Ceiling root, exactly like the host: a floored root makes the rotation
    // longer than one unit and pushes vertices out of the ABI sphere.
    let hypotenuse = i32(integer_sqrt_ceil(u32(height * height + b_local * b_local)));
    return vec2<i32>(
        (height << 15) / hypotenuse,
        (b_local << 15) / hypotenuse,
    );
}

fn instance_flag_set(word: u32, flag: u32) -> bool {
    return ((word >> 16u) & flag) != 0u;
}

// Rotate one LOD sample by `cos_sin` around the wind-perpendicular horizontal
// axis through the pivot, then renormalise the normal.
fn bend_vertex(vertex: DeformVertex, cos_sin: vec2<i32>, dir_x: i32, dir_z: i32) -> BentVertex {
    let position = vec3<i32>(
        bitcast<i32>(vertex.x_mm),
        bitcast<i32>(vertex.y_mm),
        bitcast<i32>(vertex.z_mm),
    );
    let normal = vec3<i32>(
        bitcast<i32>(vertex.nx_q15),
        bitcast<i32>(vertex.ny_q15),
        bitcast<i32>(vertex.nz_q15),
    );
    if (cos_sin.y == 0) {
        return BentVertex(position, normal, false);
    }
    let cos_q = cos_sin.x;
    let sin_q = cos_sin.y;

    let along = (dir_x * position.x + dir_z * position.z) >> 15;
    let across = (dir_z * position.x - dir_x * position.z) >> 15;
    let rotated_along = (along * cos_q + position.y * sin_q) >> 15;
    let rotated_y = (position.y * cos_q - along * sin_q) >> 15;
    let bent_position = vec3<i32>(
        (dir_x * rotated_along + dir_z * across) >> 15,
        rotated_y,
        (dir_z * rotated_along - dir_x * across) >> 15,
    );

    let normal_along = (dir_x * normal.x + dir_z * normal.z) >> 15;
    let normal_across = (dir_z * normal.x - dir_x * normal.z) >> 15;
    let normal_rotated_along = (normal_along * cos_q + normal.y * sin_q) >> 15;
    let normal_y = (normal.y * cos_q - normal_along * sin_q) >> 15;
    let bent_x = (dir_x * normal_rotated_along + dir_z * normal_across) >> 15;
    let bent_z = (dir_z * normal_rotated_along - dir_x * normal_across) >> 15;
    let length = i32(
        integer_sqrt(
            u32(bent_x * bent_x) + u32(normal_y * normal_y) + u32(bent_z * bent_z),
        ),
    );
    if (length == 0) {
        // An admitted normal has length >= 1 and the rotation is orthonormal up
        // to truncation, so this is unreachable; keep the input rather than
        // emitting a zero normal.
        return BentVertex(bent_position, normal, true);
    }
    return BentVertex(
        bent_position,
        vec3<i32>(
            (bent_x * Q15_MAX) / length,
            (normal_y * Q15_MAX) / length,
            (bent_z * Q15_MAX) / length,
        ),
        true,
    );
}

fn blend_component(lod_a_value: i32, lod_b_value: i32, weight_q16: u32) -> i32 {
    let weight = i32(weight_q16);
    return ((lod_a_value * (i32(WEIGHT_ONE) - weight) + ROUND_HALF) >> 16)
        + ((lod_b_value * weight + ROUND_HALF) >> 16);
}

fn blend3(a: vec3<i32>, b: vec3<i32>, weight_q16: u32) -> vec3<i32> {
    return vec3<i32>(
        blend_component(a.x, b.x, weight_q16),
        blend_component(a.y, b.y, weight_q16),
        blend_component(a.z, b.z, weight_q16),
    );
}

@compute @workgroup_size(64)
fn scatter_wind_deform_main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if (invocation.x >= params.count) {
        return;
    }
    let index = invocation.x;
    let instance = instances[index / params.vertices_per_instance];
    let dir_x = bitcast<i32>(instance.dir_x_q15);
    let dir_z = bitcast<i32>(instance.dir_z_q15);
    let vertex_a = lod_a[index];

    var flags = RECORD_FLAG_PROCESSED;
    if ((params.flags & PARAM_FLAG_LOD_B_PRESENT) != 0u) {
        flags = flags | RECORD_FLAG_LOD_B_USED;
    }
    if (instance_flag_set(instance.strength_and_flags, INSTANCE_FLAG_STILL)) {
        flags = flags | RECORD_FLAG_STILL_INSTANCE;
    }

    let bent_a = bend_vertex(
        vertex_a,
        tilt_cos_sin(instance.height_mm, instance.bend_mm, bitcast<i32>(vertex_a.y_mm)),
        dir_x,
        dir_z,
    );
    if (bent_a.bended) {
        flags = flags | RECORD_FLAG_BENDED;
    }

    var position = bent_a.position;
    var normal = bent_a.normal;
    if ((params.flags & PARAM_FLAG_LOD_B_PRESENT) != 0u) {
        let vertex_b = lod_b[index];
        let bent_b = bend_vertex(
            vertex_b,
            tilt_cos_sin(instance.height_mm, instance.bend_mm, bitcast<i32>(vertex_b.y_mm)),
            dir_x,
            dir_z,
        );
        position = blend3(bent_a.position, bent_b.position, params.weight_q16);
        normal = blend3(bent_a.normal, bent_b.normal, params.weight_q16);
    }

    records[index] = DeformRecord(
        bitcast<u32>(position.x),
        bitcast<u32>(position.y),
        bitcast<u32>(position.z),
        params.weight_q16,
        bitcast<u32>(normal.x),
        bitcast<u32>(normal.y),
        bitcast<u32>(normal.z),
        flags,
    );
}
