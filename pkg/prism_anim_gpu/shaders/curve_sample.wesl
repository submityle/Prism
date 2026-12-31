// One Hermite key segment, evaluated per invocation.
//
// Device mirror of `prism_anim_core::curve::HermiteCurve`'s segment body: the
// cubic Hermite basis with explicit in/out tangents expressed in value units per
// tick, so the span multiplies the tangent terms instead of being divided out.
// Retiming a clip (scaling every tick) therefore keeps the shape, which is the
// property the core documents and this twin must not lose.
//
// `p0*h00 + m0*(h10*span) + p1*h01 + m1*(h11*span)` uses the same association
// order as the scalar golden, so a component comparison isolates the device's
// arithmetic rather than a reassociated sum. Pure multiply/add: no `exp`, `pow`,
// `sqrt` or division.
//
// Provenance: standard cubic Hermite interpolation (`prism_anim_core`'s basis)
// plus `wgpu` compute dispatch; no Unreal Engine source or derived code.

struct Params {
    segment_count: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

// One key segment. Four `vec4` lanes, then the span/local-u pair and two padding
// words so the record is a multiple of 16 bytes (80) as `array<Segment>`
// requires.
struct Segment {
    p0: vec4<f32>,
    m0: vec4<f32>,
    p1: vec4<f32>,
    m1: vec4<f32>,
    span: f32,
    u: f32,
    pad0: f32,
    pad1: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
// Per segment: endpoints, tangents, span and local parameter.
@group(0) @binding(1) var<storage, read> segments: array<Segment>;
// Per segment: the evaluated `vec4`.
@group(0) @binding(2) var<storage, read_write> sampled: array<vec4<f32>>;

@compute @workgroup_size(64)
fn evaluate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if index >= params.segment_count {
        return;
    }

    let segment = segments[index];
    let u = segment.u;
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;

    sampled[index] =
        segment.p0 * h00
        + segment.m0 * (h10 * segment.span)
        + segment.p1 * h01
        + segment.m1 * (h11 * segment.span);
}
