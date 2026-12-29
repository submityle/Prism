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

struct Material {
    scale_softness: vec4<f32>,
    tint: vec4<f32>,
    ribbon_width: vec4<f32>,
    _pad: vec4<u32>,
}

struct Camera {
    clip_from_world: mat4x4<f32>,
    world_from_clip: mat4x4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    forward: vec4<f32>,
    origin: vec4<f32>,
    viewport: vec4<f32>,
    options: vec4<u32>,
}

struct MeshVertex {
    position: vec4<f32>,
    uv: vec4<f32>,
}

struct StripVertex {
    u: f32,
    head: u32,
    edge_valid: u32,
    valid: u32,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> particles: array<ParticleInput>;
@group(0) @binding(1) var<storage, read> visible_indices: array<u32>;
// Mesh uses two vec4s per vertex; tessellated strips use three per subedge.
@group(0) @binding(2) var<storage, read> mesh_vertices: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> material: Material;
@group(0) @binding(4) var<storage, read> input_count: array<u32, 1>;
// visible count, selected source-range start/end, emitter identity.
@group(0) @binding(5) var<storage, read> control: array<u32, 4>;
@group(0) @binding(6) var<uniform> camera: Camera;
@group(0) @binding(7) var<storage, read> strip_vertices: array<StripVertex>;
// Used only by fs_depth. Standalone fs requires no dummy depth resource.
@group(1) @binding(0) var scene_depth: texture_depth_2d;

fn reversed_depth(depth: f32) -> f32 {
    let near = bitcast<f32>(material._pad.y);
    let far = bitcast<f32>(material._pad.z);
    return 1.0 - clamp((depth - near) / (far - near), 0.0, 1.0);
}

fn project_world(position: vec3<f32>, fallback_depth: f32) -> vec4<f32> {
    if camera.options.x != 0u {
        return camera.clip_from_world * vec4<f32>(position, 1.0);
    }
    return vec4<f32>(position.xy, reversed_depth(fallback_depth), 1.0);
}

fn output_at(offset: vec3<f32>, uv: vec2<f32>, source_index: u32) -> VertexOutput {
    var out: VertexOutput;
    let particle = particles[source_index];
    let center = particle.center_radius.xyz;
    let radius = max(particle.center_radius.w, 0.025);
    out.clip_position = project_world(center + offset * radius, particle.depth);
    out.uv = uv;
    out.color = material.tint;
    return out;
}

@vertex
fn vs_sprite(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> VertexOutput {
    let corners = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let point = corners[vertex % 6u];
    let local = point * material.scale_softness.xy;
    let offset = camera.right.xyz * local.x + camera.up.xyz * local.y;
    return output_at(offset, point * 0.5 + vec2<f32>(0.5), visible_indices[instance - material._pad.x]);
}

@vertex
fn vs_mesh(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> VertexOutput {
    let local = mesh_vertices[vertex * 2u].xyz * vec3<f32>(material.scale_softness.xy, 1.0);
    return output_at(local * 2.0, mesh_vertices[vertex * 2u + 1u].xy, visible_indices[instance - material._pad.x]);
}

fn empty_strip() -> VertexOutput {
    var out: VertexOutput;
    out.clip_position = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.color = vec4<f32>(0.0);
    return out;
}

fn strip_unit(value: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let magnitude = max(max(abs(value.x), abs(value.y)), abs(value.z));
    if !(magnitude > 0.0 && magnitude <= 3.402823466e+38) { return fallback; }
    let scaled = value / magnitude;
    return scaled / length(scaled);
}

fn strip_vertex(vertex: u32, instance: u32, beam: bool) -> VertexOutput {
    if (material._pad.w & 2u) != 0u { return tessellated_strip_vertex(vertex, instance); }
    let active_count = min(min(arrayLength(&particles), input_count[0]), control[2]);
    let first = control[1];
    let visible_count = min(min(control[0], arrayLength(&visible_indices)), arrayLength(&strip_vertices));
    if active_count <= first || visible_count == 0u {
        return empty_strip();
    }
    let segment = vertex / 4u;
    let side = select(-1.0, 1.0, (vertex & 1u) != 0u);
    let endpoint = (vertex & 2u) != 0u;
    // Scatter offsets and recycled pool slots are not topology. Sort has
    // grouped emitters/RibbonIds and ordered each group by true birth sequence.
    let rank = instance - material._pad.x;
    if rank >= visible_count { return empty_strip(); }
    if segment >= visible_count - 1u - rank { return empty_strip(); }
    let start_rank = rank + segment;
    let next_rank = start_rank + 1u;
    let anchor = strip_vertices[rank];
    let va = strip_vertices[start_rank];
    let vb = strip_vertices[next_rank];
    if anchor.valid == 0u || va.valid == 0u || vb.valid == 0u || vb.edge_valid == 0u
        || anchor.head != va.head || va.head != vb.head {
        // A later segment of the same draw instance must not jump across an
        // earlier discontinuity, even when that later adjacent pair is valid.
        return empty_strip();
    }
    let start = visible_indices[start_rank];
    let next = visible_indices[next_rank];
    if start < first || start >= active_count || next < first || next >= active_count {
        return empty_strip();
    }
    let a = particles[start].center_radius.xyz;
    let b = particles[next].center_radius.xyz;
    let delta = b - a;
    var facing = -camera.forward.xyz;
    if camera.options.x != 0u {
        // Orthographic cameras have clip.w independent of world position.
        let perspective = any(vec3<f32>(camera.clip_from_world[0].w,
            camera.clip_from_world[1].w, camera.clip_from_world[2].w) != vec3<f32>(0.0));
        if perspective {
            let eye_delta = camera.origin.xyz - (a * 0.5 + b * 0.5);
            facing = strip_unit(eye_delta, facing);
        }
    }
    let perpendicular = cross(facing, strip_unit(delta, vec3<f32>(0.0)));
    let normal = strip_unit(perpendicular, camera.right.xyz);
    let taper = select(1.0, 0.65, beam && endpoint);
    let half_width = max(particles[start].center_radius.w, material.ribbon_width.x) * taper;
    let base = select(a, b, endpoint);
    // True XYZ arc-length UV, produced by the GPU segmented scan and reset at
    // emitter/RibbonId/birth-policy/geometry breaks, not segment ordinal.
    let uv = vec2<f32>(select(va.u, vb.u, endpoint), select(0.0, 1.0, side > 0.0));
    var out: VertexOutput;
    let depth = select(particles[start].depth, particles[next].depth, endpoint);
    let world_position = base + normal * side * half_width;
    if !all(abs(world_position) <= vec3<f32>(3.402823466e+38)) { return empty_strip(); }
    out.clip_position = project_world(world_position, depth);
    if !all(abs(out.clip_position) <= vec4<f32>(3.402823466e+38)) { return empty_strip(); }
    out.uv = uv;
    out.color = material.tint;
    return out;
}

fn tessellated_strip_vertex(vertex: u32, instance: u32) -> VertexOutput {
    let index = instance - material._pad.x;
    if index >= arrayLength(&mesh_vertices) / 3u { return empty_strip(); }
    let a = mesh_vertices[index * 3u];
    let b = mesh_vertices[index * 3u + 1u];
    let data = mesh_vertices[index * 3u + 2u];
    let endpoint = (vertex & 2u) != 0u;
    let side = select(-1.0, 1.0, (vertex & 1u) != 0u);
    var facing = -camera.forward.xyz;
    let perspective = any(vec3<f32>(camera.clip_from_world[0].w,
        camera.clip_from_world[1].w, camera.clip_from_world[2].w) != vec3<f32>(0.0));
    if camera.options.x != 0u && perspective {
        facing = strip_unit(camera.origin.xyz - (a.xyz * 0.5 + b.xyz * 0.5), facing);
    }
    let tangent = strip_unit(b.xyz - a.xyz, vec3<f32>(0.0));
    let normal = strip_unit(cross(facing, tangent), camera.right.xyz);
    let base = select(a, b, endpoint);
    let world_position = base.xyz + normal * side * base.w;
    if !all(abs(world_position) <= vec3<f32>(3.402823466e+38)) { return empty_strip(); }
    var out: VertexOutput;
    out.clip_position = project_world(world_position, select(data.z, data.w, endpoint));
    if !all(abs(out.clip_position) <= vec4<f32>(3.402823466e+38)) { return empty_strip(); }
    out.uv = vec2<f32>(select(data.x, data.y, endpoint), select(0.0, 1.0, side > 0.0));
    out.color = material.tint;
    return out;
}

@vertex
fn vs_ribbon(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> VertexOutput {
    return strip_vertex(vertex, instance, false);
}

@vertex
fn vs_beam(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> VertexOutput {
    return strip_vertex(vertex, instance, true);
}

@fragment
fn fs(input: VertexOutput) -> @location(0) vec4<f32> {
    let radial = 1.0 - material.scale_softness.z * max(abs(input.uv.y * 2.0 - 1.0), 0.0);
    return vec4<f32>(input.color.rgb * radial, input.color.a);
}

@fragment
fn fs_depth(input: VertexOutput) -> @location(0) vec4<f32> {
    let radial = 1.0 - material.scale_softness.z * max(abs(input.uv.y * 2.0 - 1.0), 0.0);
    var alpha = input.color.a;
    let distance = material.scale_softness.w;
    if distance > 0.0 {
        let extent = vec2<i32>(textureDimensions(scene_depth));
        let pixel = clamp(vec2<i32>(input.clip_position.xy), vec2<i32>(0), extent - vec2<i32>(1));
        let scene = textureLoad(scene_depth, pixel, 0);
        // Reversed-Z clear (0) means no scene surface, not a contact at far.
        if scene > 0.0 {
            let near = bitcast<f32>(material._pad.y);
            let far = bitcast<f32>(material._pad.z);
            var separation = max(input.clip_position.z - scene, 0.0) * (far - near);
            if camera.options.x != 0u {
                // Fragment builtin position.xy already addresses pixel centers.
                // Reconstruct both samples on this exact viewport ray; no
                // near/far formula assumptions, including infinite reversed Z.
                let normalized = (input.clip_position.xy - camera.viewport.xy) / camera.viewport.zw;
                let ndc = vec2<f32>(normalized.x * 2.0 - 1.0, 1.0 - normalized.y * 2.0);
                let scene_h = camera.world_from_clip * vec4<f32>(ndc, scene, 1.0);
                let particle_h = camera.world_from_clip * vec4<f32>(ndc, input.clip_position.z, 1.0);
                if abs(scene_h.w) > 0.0000001 && abs(particle_h.w) > 0.0000001 {
                    separation = max(dot(scene_h.xyz / scene_h.w - particle_h.xyz / particle_h.w,
                        camera.forward.xyz), 0.0);
                } else {
                    // Unrepresentable depth must not produce NaN coverage.
                    separation = distance;
                }
            }
            alpha *= clamp(separation / distance, 0.0, 1.0);
        }
    }
    // Straight alpha: attenuate coverage, not HDR radiance a second time.
    return vec4<f32>(input.color.rgb * radial, alpha);
}
