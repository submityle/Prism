// Water-surface shading attributes, integers only.
//
// One invocation per covered cell. The record at word `10 * index` holds the
// cell's centre level and the levels of its four axial neighbours plus a presence
// bit per side; the record at word `8 * index` receives the unit normal, the
// cosine against the view direction and the Schlick Fresnel term.
//
// There is no floating-point type and no atomic in this module, and the kernel
// needs no barrier: one invocation reads one cell record and writes one output
// record, so the dispatch is embarrassingly parallel. Every precondition is
// enforced by the host stage before the dispatch (`GpuWaterShading::upload`):
// the ABI word, the presence mask, the canonical zero level of an absent side,
// the neighbour delta domain and the non-zero view direction. The kernel therefore
// contains one defensive clamp, on the gradient, which is unreachable for an
// admitted record and exists so an unadmitted one saturates instead of wrapping.

struct WaterShadingParams {
    // View direction in Q1.15 per component; never all zero.
    view_x: i32,
    view_y: i32,
    view_z: i32,
    // Lattice cell edge in millimetres, even, 16..=4096.
    cell_mm: u32,
    // Number of valid cell records.
    count: u32,
    // Schlick base reflectance in Q16.16.
    f0_q16: u32,
    // Water-shading ABI version, written into every output record.
    abi: u32,
    reserved: u32,
};

@group(0) @binding(0) var<uniform> params: WaterShadingParams;
@group(0) @binding(1) var<storage, read> cells: array<u32>;
@group(0) @binding(2) var<storage, read_write> records: array<u32>;

const CELL_WORDS: u32 = 10u;
const RECORD_WORDS: u32 = 8u;
const Q16_ONE: i32 = 65536;
const Q15_ONE: u32 = 32767u;
const MAX_GRADIENT: i32 = 16384;
// Smallest squared lattice length the normaliser works at: reaching it makes
// sqrt(S) >= 32, which bounds the truncated series' first omitted term below one ulp.
const PRESCALE_SQUARED: u32 = 1024u;

// Rounds `num / den` to the nearest integer, half away from zero. `den > 0`.
fn div_round(num: i32, den: u32) -> i32 {
    let magnitude = u32(abs(num)) + den / 2u;
    let quotient = i32(magnitude / den);
    if num < 0 {
        return -quotient;
    }
    return quotient;
}

// Square root of a `u32` rounded to nearest, by the restoring method: one root bit
// per even exponent, so sixteen iterations for the admitted range (`value < 2^31`).
fn isqrt_round(value: u32) -> u32 {
    var remainder = value;
    var root = 0u;
    for (var bit = 0x40000000u; bit != 0u; bit = bit >> 2u) {
        let trial = root + bit;
        if remainder >= trial {
            remainder = remainder - trial;
            root = (root >> 1u) | bit;
        } else {
            root = root >> 1u;
        }
    }
    // `root == floor(sqrt(value))` and `remainder == value - root^2`; rounding up is
    // exact iff the residual is at least `root + 1`.
    if remainder >= root + 1u {
        return root + 1u;
    }
    return root;
}

// One Q16.16 component of `component / sqrt(S)`, given `root` for `sqrt(S)` and the
// Q1.15 residual correction `scale_q15` that turns `/root` into `/sqrt(S)`.
fn scaled_component(component: i32, root: u32, scale_q15: u32) -> i32 {
    let magnitude = u32(abs(component));
    let numerator = (magnitude << 16u) + root / 2u;
    let quotient = numerator / root;
    let scaled = (quotient * scale_q15) >> 15u;
    var stored = i32(min(scaled, u32(Q16_ONE)));
    if component < 0 {
        stored = -stored;
    }
    return stored;
}

// Normalises the lattice normal `n` (millimetres) to Q16.16.
//
// The lattice vector is pre-scaled by powers of two until `S >= 1024`; the unit
// vector is invariant under that scale and it bounds the residual ratio
// `u = (S - d^2) / d^2` by `1/32`, which is what keeps the truncated series inside
// one ulp. Without it a short vector (`S = 2`, e.g. the Q1.15 view `(1,1,0)`) would
// be off by percent.
fn normal_q16(normal: vec3<i32>) -> vec3<i32> {
    var lattice = normal;
    var ax = u32(abs(lattice.x));
    var ay = u32(abs(lattice.y));
    var az = u32(abs(lattice.z));
    var squares = ax * ax + ay * ay + az * az;
    while squares < PRESCALE_SQUARED {
        lattice = lattice * 2;
        ax = u32(abs(lattice.x));
        ay = u32(abs(lattice.y));
        az = u32(abs(lattice.z));
        squares = ax * ax + ay * ay + az * az;
    }
    let root = isqrt_round(squares);
    let anchored = root * root;
    let residual = i32(squares) - i32(anchored);
    // `u / 2` in Q16.16, then `1 / sqrt(1 + u) = 1 - u/2 + 3u^2/8 - ...`.
    let plain = div_round(residual * 32768, anchored);
    let correction = i32((3u * u32(plain * plain)) >> 17u);
    let scale_q16 = Q16_ONE - plain + correction;
    let scale_q15 = u32(scale_q16 >> 1);
    return vec3<i32>(
        scaled_component(lattice.x, root, scale_q15),
        scaled_component(lattice.y, root, scale_q15),
        scaled_component(lattice.z, root, scale_q15),
    );
}

// Schlick reflectance in Q16.16; a cosine at or below zero saturates at 1.0.
fn fresnel_q16(cosine: i32, f0: u32) -> u32 {
    let one = u32(Q16_ONE);
    let clamped = u32(clamp(cosine, 0, Q16_ONE));
    let grazing = one - clamped;
    let half = grazing >> 1u;
    let squared = (half * half) >> 15u;
    let cubed = (squared * half) >> 15u;
    let fifth = (cubed * squared) >> 15u;
    return f0 + (((one - f0) * fifth) >> 15u);
}

@compute @workgroup_size(64, 1, 1)
fn water_shading_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if index >= params.count {
        return;
    }
    let base = index * CELL_WORDS;
    let centre = i32(cells[base + 2u]);
    let presence = cells[base + 7u];
    let has_x_minus = (presence & 1u) != 0u;
    let has_x_plus = (presence & 2u) != 0u;
    let has_z_minus = (presence & 4u) != 0u;
    let has_z_plus = (presence & 8u) != 0u;

    // Central difference when both sides are present, one-sided (doubled, so the
    // same 2*cell denominator applies) when one is, zero when neither is.
    var gradient_x = 0;
    if has_x_minus && has_x_plus {
        gradient_x = i32(cells[base + 4u]) - i32(cells[base + 3u]);
    } else if has_x_plus {
        gradient_x = 2 * (i32(cells[base + 4u]) - centre);
    } else if has_x_minus {
        gradient_x = 2 * (centre - i32(cells[base + 3u]));
    }

    var gradient_z = 0;
    if has_z_minus && has_z_plus {
        gradient_z = i32(cells[base + 6u]) - i32(cells[base + 5u]);
    } else if has_z_plus {
        gradient_z = 2 * (i32(cells[base + 6u]) - centre);
    } else if has_z_minus {
        gradient_z = 2 * (centre - i32(cells[base + 5u]));
    }

    let normal = normal_q16(vec3<i32>(
        -clamp(gradient_x, -MAX_GRADIENT, MAX_GRADIENT),
        i32(params.cell_mm) * 2,
        -clamp(gradient_z, -MAX_GRADIENT, MAX_GRADIENT),
    ));
    let cosine = clamp(
        ((normal.x * params.view_x) >> 15)
            + ((normal.y * params.view_y) >> 15)
            + ((normal.z * params.view_z) >> 15),
        -Q16_ONE,
        Q16_ONE,
    );
    // WGSL spells bitwise complement `~`: `!` is the *logical* not and only accepts
    // `bool`, so the obvious spelling fails shader validation at module creation.
    let edge_mask = (~presence) & 15u;

    let out = index * RECORD_WORDS;
    records[out + 0u] = u32(normal.x);
    records[out + 1u] = u32(normal.y);
    records[out + 2u] = u32(normal.z);
    records[out + 3u] = u32(cosine);
    records[out + 4u] = fresnel_q16(cosine, params.f0_q16);
    records[out + 5u] = edge_mask;
    records[out + 6u] = 0u;
    records[out + 7u] = params.abi;
}
