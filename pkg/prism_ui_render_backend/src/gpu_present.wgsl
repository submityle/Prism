// Shared 128-byte PrimRaw ABI from gpu.rs. Paint order is instance order.
struct Prim {
    rect: vec4<f32>,
    fill: vec4<f32>,
    border: vec4<f32>,
    params: vec4<f32>,
    offset: vec4<f32>,
    flags: vec4<f32>,
    glyph: vec4<f32>,
    clip: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> prims: array<Prim>;
@group(0) @binding(1) var<uniform> dims: vec4<u32>;
@group(0) @binding(2) var atlas: texture_2d<f32>;
@group(0) @binding(3) var atlas_sampler: sampler;

struct QuadOut {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) primitive: u32,
};

@vertex
fn quad_vertex(@builtin(vertex_index) vertex: u32,
               @builtin(instance_index) instance: u32) -> QuadOut {
    let corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0));
    let p = prims[instance];
    let shadow = p.flags.x < 0.5;
    let offset = select(vec2<f32>(0.0), p.offset.xy, shadow);
    let pad = select(1.0, p.params.z + 1.0, shadow);
    // Round outward to pixel boundaries, also including the AA fringe and
    // the complete blur radius. Clip tests remain inclusive in the fragment.
    let lower = max(floor(p.rect.xy + offset - pad), max(floor(p.clip.xy), vec2<f32>(0.0)));
    let upper = min(ceil(p.rect.xy + offset + p.rect.zw + pad),
                    min(ceil(p.clip.zw), vec2<f32>(dims.xy)));
    // An empty intersection produces a degenerate quad, never inverted ink.
    let xy = mix(lower, max(lower, upper), corners[vertex]);
    var result: QuadOut;
    result.position = vec4<f32>(xy / vec2<f32>(dims.xy) * vec2<f32>(2.0, -2.0)
                               + vec2<f32>(-1.0, 1.0), 0.0, 1.0);
    result.primitive = instance;
    return result;
}

fn sd_rounded_box(point: vec2<f32>, half_size: vec2<f32>, radius: f32) -> f32 {
    let r = clamp(radius, 0.0, min(half_size.x, half_size.y));
    let q = abs(point) - (half_size - r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

fn coverage(distance: f32) -> f32 {
    return clamp(0.5 - distance, 0.0, 1.0);
}

fn premultiply(color: vec4<f32>, amount: f32) -> vec4<f32> {
    let a = clamp(color.a * amount, 0.0, 1.0);
    return vec4<f32>(color.rgb * a, a);
}

@fragment
fn quad_fragment(in: QuadOut) -> @location(0) vec4<f32> {
    let p = prims[in.primitive];
    let xy = in.position.xy;
    if (any(xy < p.clip.xy) || any(xy > p.clip.zw)) {
        discard;
    }
    let half_size = p.rect.zw * 0.5;
    if (p.flags.x < 0.5) {
        let distance = sd_rounded_box(xy - (p.rect.xy + half_size + p.offset.xy),
                                      half_size, p.params.x);
        var a = select(0.0, 1.0, distance <= 0.0);
        if (p.params.z > 0.0) {
            let t = clamp(distance / p.params.z, 0.0, 1.0);
            a = 1.0 - t * t * (3.0 - 2.0 * t);
        }
        return premultiply(p.fill, a * p.params.w);
    }
    if (p.flags.x < 1.5) {
        let distance = sd_rounded_box(xy - (p.rect.xy + half_size), half_size, p.params.x);
        var fill = vec4<f32>(0.0);
        if (p.flags.y > 0.5) {
            fill = premultiply(p.fill, coverage(distance) * p.params.w);
        }
        if (p.flags.z > 0.5 && p.params.y > 0.0) {
            let ring = clamp(coverage(distance) - coverage(distance + p.params.y), 0.0, 1.0);
            let border = premultiply(p.border, ring * p.params.w);
            return border + fill * (1.0 - border.a);
        }
        return fill;
    }
    let local = xy - p.rect.xy;
    if (any(local < vec2<f32>(0.0)) || any(local > p.rect.zw)) {
        discard;
    }
    let uv = p.glyph.xy + local * p.glyph.zw;
    let d = textureSampleLevel(atlas, atlas_sampler, uv, 0.0).r;
    let cov = clamp(max(p.offset.z, 1.0) * (d - 0.5) + 0.5, 0.0, 1.0);
    return premultiply(p.fill, cov * p.params.w);
}

// These entry points use a separate bind-group layout. The intermediate is
// linear premultiplied RGBA16F; no CPU pixel transfer is involved.
@group(0) @binding(4) var accumulated: texture_2d<f32>;

@vertex
fn resolve_vertex(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let corners = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0),
                                     vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(corners[vertex], 0.0, 1.0);
}

@fragment
fn resolve_straight(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let color = textureLoad(accumulated, vec2<i32>(position.xy), 0);
    if (color.a > 0.0) {
        return vec4<f32>(color.rgb / color.a, color.a);
    }
    return vec4<f32>(0.0);
}

@fragment
fn resolve_over(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(accumulated, vec2<i32>(position.xy), 0);
}
