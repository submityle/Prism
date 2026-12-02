//! Component oracle for the actual resource-free production kernels.
//! PRISM_REQUIRE_GPU (when present) forbids skipping; software adapters are
//! never accepted. This is compute/readback coverage, not renderer integration.

use futures_lite::future::block_on;
use prism_render_architecture::ray_scene::ray_differential::{
    PathRayDifferential, RayDifferentialError, SurfaceRayDifferential,
};
use prism_render_material::{
    anisotropic_taps,
    shaders::{MATERIAL_RAY_DIFFERENTIAL_SHADER_SOURCE, MATERIAL_TEXTURE_FOOTPRINT_SHADER_SOURCE},
    RayDifferential,
};
use wgpu::naga;

const RECORD_WORDS: usize = 40;
const OUTPUT_WORDS: usize = 6 * RECORD_WORDS + 12 * RECORD_WORDS + 1;
const INPUT_WORDS: usize = 152;
const MARKER: u32 = 0x5259_4446;
const STAGES: [&str; 6] = [
    "new",
    "at_triangle",
    "reflected",
    "refracted",
    "reflected_hit",
    "refracted_hit",
];

// All differential arithmetic stays in the two concatenated production sources.
// vec4 input lanes make the Rust/WGSL storage layout explicit without repr or
// bytemuck assumptions. Output records are tightly packed u32 words.
const PROBE: &str = r#"
struct ProbeTriangle {
    positions: array<vec4<f32>, 3>,
    uvs: array<vec4<f32>, 3>,
    normals: array<vec4<f32>, 3>,
}
struct ProbeInput {
    ray: array<vec4<f32>, 6>,
    triangles: array<ProbeTriangle, 3>,
    normal_override: array<vec4<f32>, 3>,
    // First distance, eta, reflected distance, transmitted distance.
    controls: vec4<f32>,
    dimensions: vec4<u32>,
}
struct ProbeOutput {
    records: array<array<u32, 40>, 6>,
    plans: array<array<u32, 40>, 12>,
    marker: u32,
}
@group(0) @binding(0) var<storage, read> inputs: array<ProbeInput>;
@group(0) @binding(1) var<storage, read_write> outputs: array<ProbeOutput>;

fn probe_hit(ray: PrismPathRayDifferential, distance: f32, t: ProbeTriangle) -> PrismSurfaceRayDifferential {
    return prism_ray_at_triangle(ray, distance,
        array<vec3<f32>, 3>(t.positions[0].xyz, t.positions[1].xyz, t.positions[2].xyz),
        array<vec2<f32>, 3>(t.uvs[0].xy, t.uvs[1].xy, t.uvs[2].xy),
        array<vec3<f32>, 3>(t.normals[0].xyz, t.normals[1].xyz, t.normals[2].xyz));
}
fn probe_ray_record(ray: PrismPathRayDifferential) -> array<u32, 40> {
    var out: array<u32, 40>;
    out[0] = ray.status;
    let values = array<vec3<f32>, 6>(ray.origin, ray.direction,
        ray.origin_derivatives[0], ray.origin_derivatives[1],
        ray.direction_derivatives[0], ray.direction_derivatives[1]);
    for (var v = 0u; v < 6u; v++) {
        for (var c = 0u; c < 3u; c++) { out[1u + v * 3u + c] = bitcast<u32>(values[v][c]); }
    }
    return out;
}
fn probe_surface_record(s: PrismSurfaceRayDifferential) -> array<u32, 40> {
    var out: array<u32, 40>;
    out[0] = s.status;
    let vectors = array<vec3<f32>, 9>(s.position, s.normal, s.geometry_normal,
        s.position_derivatives[0], s.position_derivatives[1],
        s.normal_derivatives[0], s.normal_derivatives[1],
        s.incoming_direction, s.incoming_derivatives[0]);
    for (var v = 0u; v < 9u; v++) {
        for (var c = 0u; c < 3u; c++) { out[1u + v * 3u + c] = bitcast<u32>(vectors[v][c]); }
    }
    for (var c = 0u; c < 3u; c++) { out[28u + c] = bitcast<u32>(s.incoming_derivatives[1][c]); }
    out[31] = bitcast<u32>(s.uv.x);
    out[32] = bitcast<u32>(s.uv.y);
    for (var a = 0u; a < 2u; a++) {
        for (var c = 0u; c < 2u; c++) { out[33u + a * 2u + c] = bitcast<u32>(s.uv_derivatives[a][c]); }
    }
    return out;
}
fn probe_plan(s: PrismSurfaceRayDifferential, dimensions: vec2<u32>, cap: u32) -> array<u32, 40> {
    var out: array<u32, 40>;
    out[0] = s.status;
    if s.status != 0u { return out; }
    let gradients = vec4<f32>(s.uv_derivatives[0], s.uv_derivatives[1]);
    let scalar = max(prism_texture_footprint_length(gradients.xy), prism_texture_footprint_length(gradients.zw));
    let p = prism_texture_footprint(dimensions, cap, scalar, gradients);
    out[1] = select(0u, 1u, p.valid);
    out[2] = bitcast<u32>(p.lod);
    out[3] = bitcast<u32>(p.major_axis.x);
    out[4] = bitcast<u32>(p.major_axis.y);
    out[5] = p.tap_count;
    for (var tap = 0u; tap < 16u; tap++) {
        let uv = prism_texture_footprint_uv(p, s.uv, tap);
        out[6u + 2u * tap] = bitcast<u32>(uv.x);
        out[7u + 2u * tap] = bitcast<u32>(uv.y);
    }
    return out;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&inputs) { return; }
    let row = inputs[id.x];
    let ray = prism_path_ray(row.ray[0].xyz, row.ray[1].xyz,
        array<vec3<f32>, 2>(row.ray[2].xyz, row.ray[3].xyz),
        array<vec3<f32>, 2>(row.ray[4].xyz, row.ray[5].xyz));
    var hit = probe_hit(ray, row.controls.x, row.triangles[0]);
    if row.dimensions.z != 0u {
        hit = prism_ray_with_shading_normal(hit, row.normal_override[0].xyz,
            array<vec3<f32>, 2>(row.normal_override[1].xyz, row.normal_override[2].xyz));
    }
    let reflected = prism_ray_reflected(hit);
    let refracted = prism_ray_refracted(hit, row.controls.y);
    // Both secondary intersections use the actual propagated GPU ray in this
    // invocation, never a CPU-seeded secondary differential.
    let reflected_hit = probe_hit(reflected, row.controls.z, row.triangles[1]);
    let refracted_hit = probe_hit(refracted, row.controls.w, row.triangles[2]);
    outputs[id.x].records[0] = probe_ray_record(ray);
    outputs[id.x].records[1] = probe_surface_record(hit);
    outputs[id.x].records[2] = probe_ray_record(reflected);
    outputs[id.x].records[3] = probe_ray_record(refracted);
    outputs[id.x].records[4] = probe_surface_record(reflected_hit);
    outputs[id.x].records[5] = probe_surface_record(refracted_hit);
    let hits = array<PrismSurfaceRayDifferential, 3>(hit, reflected_hit, refracted_hit);
    let caps = array<u32, 4>(1u, 2u, 4u, 16u);
    for (var h = 0u; h < 3u; h++) {
        for (var c = 0u; c < 4u; c++) {
            outputs[id.x].plans[h * 4u + c] = probe_plan(hits[h], row.dimensions.xy, caps[c]);
        }
    }
    outputs[id.x].marker = 0x52594446u ^ id.x;
}
"#;

type RayResult = Result<PathRayDifferential, RayDifferentialError>;
type HitResult = Result<SurfaceRayDifferential, RayDifferentialError>;

#[derive(Clone, Copy, Debug)]
struct Triangle {
    positions: [[f32; 3]; 3],
    uvs: [[f32; 2]; 3],
    normals: [[f32; 3]; 3],
}

#[derive(Clone, Debug)]
struct Case {
    name: String,
    ray: [[f32; 3]; 6],
    triangles: [Triangle; 3],
    controls: [f32; 4],
    dimensions: [u32; 2],
    normal_override: Option<[[f32; 3]; 3]>,
    // Explicit fixture requirements: these are not inferred from GPU results.
    expected: [u32; 6],
}

#[derive(Clone, Copy)]
struct Trace {
    rays: [RayResult; 3],
    hits: [HitResult; 3],
}

fn intersect(ray: RayResult, t: Triangle, distance: f32) -> HitResult {
    ray.and_then(|ray| ray.at_triangle(distance, t.positions, t.uvs, t.normals))
}

fn cpu(case: &Case) -> Trace {
    let r = case.ray;
    let ray = PathRayDifferential::new(r[0], r[1], [r[2], r[3]], [r[4], r[5]]);
    let mut hit = intersect(ray, case.triangles[0], case.controls[0]);
    if let Some([normal, dx, dy]) = case.normal_override {
        hit = hit.and_then(|hit| hit.with_shading_normal(normal, [dx, dy]));
    }
    let reflected = hit.and_then(|hit| hit.reflected());
    let refracted = hit.and_then(|hit| hit.refracted(case.controls[1]));
    Trace {
        rays: [ray, reflected, refracted],
        hits: [
            hit,
            intersect(reflected, case.triangles[1], case.controls[2]),
            intersect(refracted, case.triangles[2], case.controls[3]),
        ],
    }
}

fn status<T>(result: &Result<T, RayDifferentialError>) -> u32 {
    result.as_ref().err().map_or(0, |error| *error as u32)
}

fn statuses(trace: Trace) -> [u32; 6] {
    [
        status(&trace.rays[0]),
        status(&trace.hits[0]),
        status(&trace.rays[1]),
        status(&trace.rays[2]),
        status(&trace.hits[1]),
        status(&trace.hits[2]),
    ]
}

fn base(name: &str) -> Case {
    let triangle = Triangle {
        positions: [[-1.0, -1.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 3.0, 0.0]],
        uvs: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        normals: [[0.0, 0.0, 1.0]; 3],
    };
    Case {
        name: name.into(),
        ray: [
            [0.0, 0.0, 2.0],
            [0.0, 0.0, -1.0],
            [0.0; 3],
            [0.0; 3],
            [0.037, 0.004, 0.0],
            [-0.001, 0.0017, 0.0],
        ],
        triangles: [triangle; 3],
        controls: [2.0, 2.0 / 3.0, 1.7, 1.7],
        dimensions: [257, 33],
        normal_override: None,
        expected: [0; 6],
    }
}

fn secondary_triangle(ray: PathRayDifferential, distance: f32, extent: f32) -> Triangle {
    let d = ray.direction();
    let axis = (0..3)
        .max_by(|&a, &b| d[a].abs().total_cmp(&d[b].abs()))
        .unwrap();
    let center = core::array::from_fn::<_, 3, _>(|i| ray.origin()[i] + d[i] * distance);
    let mut positions = [center; 3];
    for (vertex, offsets) in [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]].iter().enumerate() {
        positions[vertex][(axis + 1) % 3] += offsets[0] * extent;
        positions[vertex][(axis + 2) % 3] += offsets[1] * extent;
    }
    let mut normals = [[0.0; 3]; 3];
    for n in &mut normals {
        n[axis] = 1.0;
    }
    normals[1][(axis + 1) % 3] = 0.15;
    normals[2][(axis + 2) % 3] = -0.125;
    Triangle {
        positions,
        uvs: [[0.125, -0.25], [1.5, 0.375], [-0.375, 1.75]],
        normals,
    }
}

fn with_secondary(mut case: Case, scale: f32) -> Case {
    let trace = cpu(&case);
    for branch in 0..2 {
        if let Ok(ray) = trace.rays[branch + 1] {
            case.triangles[branch + 1] =
                secondary_triangle(ray, case.controls[branch + 2], 32.0 * scale);
        }
    }
    case
}

fn cases() -> Vec<Case> {
    let mut result = vec![with_secondary(base("perspective"), 1.0)];
    // Preserve exact critical and +/- ONE ULP. Do not use a wider epsilon or
    // accept either side on Metal: fused arithmetic differences are evidence.
    for (label, eta, error) in [
        ("below", f32::from_bits(1.25f32.to_bits() - 1), 0),
        ("exact", 1.25, 11),
        ("above", f32::from_bits(1.25f32.to_bits() + 1), 10),
    ] {
        let mut case = base(&format!("critical_{label}_one_ulp"));
        case.ray[1] = [4.0, 0.0, -3.0];
        case.ray[0] = [-1.6, 0.0, 1.2];
        case.controls[1] = eta;
        case.expected[3] = error;
        case.expected[5] = error;
        result.push(with_secondary(case, 1.0));
    }
    let mut tir = base("oblique_total_internal_reflection_eta1.3");
    tir.ray[1] = [4.0, 0.0, -3.0];
    tir.ray[0] = [-1.6, 0.0, 1.2];
    tir.controls[1] = 1.3;
    tir.expected[3] = 10;
    tir.expected[5] = 10;
    result.push(with_secondary(tir, 1.0));
    add_regular_cases(&mut result);
    add_rejection_cases(&mut result);
    add_override_cases(&mut result);
    result
}

fn add_regular_cases(result: &mut Vec<Case>) {
    for scale in [1.0e-10, 1.0e-6, 1.0e-3, 1.0, 1.0e3, 1.0e6, 1.0e10] {
        for mode in ["perspective", "orthographic", "oblique"] {
            for uv_kind in ["regular_uv", "uv_shear", "constant_uv", "rank_one_uv"] {
                for normal_kind in ["flat", "smooth", "flipped_smooth"] {
                    for eta in [1.0, 2.0 / 3.0, 1.3] {
                        let mut case = base(&format!(
                            "{mode}_{uv_kind}_{normal_kind}_scale{scale:e}_eta{eta}"
                        ));
                        case.controls = [2.0 * scale, eta, 1.7 * scale, 1.7 * scale];
                        case.dimensions = if mode == "orthographic" {
                            [256, 256]
                        } else {
                            [257, 33]
                        };
                        case.ray[1] = match mode {
                            "perspective" => [0.24, -0.12, -1.6],
                            "orthographic" => [0.0, 0.0, -1.0],
                            _ => [0.5, -0.15, -1.7],
                        };
                        let unit = PathRayDifferential::new(
                            [0.0; 3],
                            case.ray[1],
                            [[0.0; 3]; 2],
                            [[0.0; 3]; 2],
                        )
                        .unwrap()
                        .direction();
                        case.ray[0] = unit.map(|v| -v * case.controls[0]);
                        if mode == "orthographic" {
                            case.ray[2] = [0.031 * scale, 0.003 * scale, 0.0];
                            case.ray[3] = [-0.0013 * scale, 0.0017 * scale, 0.0];
                            case.ray[4] = [0.0; 3];
                            case.ray[5] = [0.0; 3];
                        } else {
                            case.ray[4] = [0.037, 0.004, 0.002];
                            case.ray[5] = [-0.001, 0.0017, 0.0003];
                            if mode == "oblique" {
                                case.ray[2] = [0.003 * scale, 0.0, -0.001 * scale];
                                case.ray[3] = [0.0, 0.0007 * scale, 0.0];
                            }
                        }
                        let triangle = &mut case.triangles[0];
                        for p in &mut triangle.positions {
                            let [x, y, _] = *p;
                            *p = if mode == "oblique" {
                                [
                                    (x + 0.2 * y) * scale,
                                    y * scale,
                                    (0.15 * x - 0.25 * y) * scale,
                                ]
                            } else {
                                [x * scale, y * scale, 0.0]
                            };
                        }
                        triangle.uvs = match uv_kind {
                            "uv_shear" => [[-0.2, 0.3], [2.7, 0.8], [-0.7, 1.6]],
                            "constant_uv" => [[0.375, -0.25]; 3],
                            "rank_one_uv" => [[0.0, 0.0], [1.0, -2.0], [-0.25, 0.5]],
                            _ => triangle.uvs,
                        };
                        if normal_kind != "flat" {
                            triangle.normals =
                                [[0.0, 0.0, 1.0], [0.3, -0.1, 1.2], [-0.1, 0.2, 0.9]];
                            if normal_kind == "flipped_smooth" {
                                triangle.normals = triangle.normals.map(|n| n.map(|v| -v));
                            }
                        }
                        result.push(with_secondary(case, scale));
                    }
                }
            }
        }
    }
    // Direction normalization must survive the same range independently of
    // world-space triangle scale. These are deliberately non-unit inputs.
    for direction_scale in [1.0e-10, 1.0e-6, 1.0, 1.0e6, 1.0e10] {
        let mut case = base(&format!("direction_scale{direction_scale:e}"));
        case.ray[1] = [0.0, 0.0, -direction_scale];
        case.ray[4] = case.ray[4].map(|v| v * direction_scale);
        case.ray[5] = case.ray[5].map(|v| v * direction_scale);
        result.push(with_secondary(case, 1.0));
    }
    for derivative_scale in [0.0, 1.0e-10, 1.0e-6, 1.0, 1.0e3] {
        let mut case = base(&format!("known_derivative_scale{derivative_scale:e}"));
        for v in &mut case.ray[2..6] {
            *v = v.map(|x| x * derivative_scale);
        }
        result.push(with_secondary(case, 1.0));
    }
    // Tangent shading normals are distinct from a grazing geometric plane.
    for (eta, error) in [(1.0, 0), (2.0 / 3.0, 12), (1.3, 10)] {
        let mut case = base(&format!("tangent_shading_normal_eta{eta}"));
        case.triangles[0].normals = [[1.0, 0.0, 0.0]; 3];
        case.controls[1] = eta;
        case.expected[3] = error;
        case.expected[5] = error;
        result.push(with_secondary(case, 1.0));
    }
}

fn ray_failure(mut case: Case, error: u32) -> Case {
    case.expected = [error; 6];
    case
}

fn hit_failure(mut case: Case, error: u32) -> Case {
    case.expected = [0, error, error, error, error, error];
    case
}

fn add_rejection_cases(result: &mut Vec<Case>) {
    for (label, poison) in [
        ("nan", f32::NAN),
        ("inf", f32::INFINITY),
        ("negative_inf", f32::NEG_INFINITY),
    ] {
        for vector in 0..6 {
            for component in 0..3 {
                let mut case = base(&format!(
                    "nonfinite_ray_{label}_vector{vector}_component{component}"
                ));
                case.ray[vector][component] = poison;
                result.push(ray_failure(case, 1));
            }
        }
        for vertex in 0..3 {
            for field in 0..8 {
                let mut case = base(&format!(
                    "nonfinite_triangle_{label}_vertex{vertex}_field{field}"
                ));
                match field {
                    0..=2 => case.triangles[0].positions[vertex][field] = poison,
                    3..=4 => case.triangles[0].uvs[vertex][field - 3] = poison,
                    _ => case.triangles[0].normals[vertex][field - 5] = poison,
                }
                result.push(hit_failure(case, 1));
            }
        }
        let mut case = base(&format!("nonfinite_distance_{label}"));
        case.controls[0] = poison;
        result.push(hit_failure(case, 1));
    }
    for (label, eta, error) in [
        ("zero", 0.0, 9),
        ("negative", -1.0, 9),
        ("nan", f32::NAN, 9),
        ("inf", f32::INFINITY, 9),
        ("negative_inf", f32::NEG_INFINITY, 9),
        ("eta_squared_overflow", f32::MAX, 8),
    ] {
        let mut case = base(&format!("invalid_eta_{label}"));
        case.controls[1] = eta;
        case.expected[3] = error;
        case.expected[5] = error;
        result.push(with_secondary(case, 1.0));
    }
    let mut case = base("zero_direction");
    case.ray[1] = [0.0, -0.0, 0.0];
    result.push(ray_failure(case, 3));
    let mut case = base("normalization_derivative_overflow");
    case.ray[1] = [0.0, 0.0, -1.0e-30];
    case.ray[4] = [1.0e30, 0.0, 0.0];
    result.push(ray_failure(case, 8));
    for kind in ["coincident", "collinear"] {
        let mut case = base(&format!("degenerate_triangle_{kind}"));
        case.triangles[0].positions = if kind == "coincident" {
            [[0.0; 3]; 3]
        } else {
            [[0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
        };
        result.push(hit_failure(case, 4));
    }
    let mut case = base("zero_shading_normals");
    case.triangles[0].normals = [[0.0; 3]; 3];
    result.push(hit_failure(case, 5));
    let mut case = base("cancelling_shading_normals");
    // The centre has barycentrics (1/2, 1/4, 1/4).
    case.triangles[0].normals = [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0, 0.0, -1.0]];
    result.push(hit_failure(case, 5));
    let mut case = base("geometric_grazing");
    case.ray[1] = [1.0, 0.0, 0.0];
    result.push(hit_failure(case, 6));
    for (label, distance) in [("negative", -1.0), ("wrong_plane", 1.0)] {
        let mut case = base(&format!("invalid_hit_{label}"));
        case.controls[0] = distance;
        result.push(hit_failure(case, 7));
    }
    let mut case = base("hit_outside_triangle");
    case.ray[0][0] = 8.0;
    result.push(hit_failure(case, 7));
    let mut case = base("edge_subtraction_overflow");
    case.triangles[0].positions[0][0] = -f32::MAX;
    case.triangles[0].positions[1][0] = f32::MAX;
    result.push(hit_failure(case, 8));
    let mut case = base("travel_derivative_overflow");
    case.ray[0][2] = 8.0;
    case.controls[0] = 8.0;
    case.ray[2] = [f32::MAX, 0.0, 0.0];
    case.ray[4] = [0.25 * f32::MAX, 0.0, 0.0];
    result.push(hit_failure(case, 8));
    let mut case = base("uv_edge_overflow");
    case.triangles[0].uvs = [[-f32::MAX, 0.0], [f32::MAX, 0.0], [-f32::MAX, 0.0]];
    result.push(hit_failure(case, 8));
    let mut case = base("normal_edge_overflow");
    case.triangles[0].normals = [
        [-f32::MAX, 0.0, 1.0],
        [f32::MAX, 0.0, 1.0],
        [-f32::MAX, 0.0, 1.0],
    ];
    result.push(hit_failure(case, 8));
    // A finite surface can overflow only while scattering. Constant UVs keep
    // footprint planning well-defined even with enormous position derivatives.
    let mut case = base("reflection_internal_overflow");
    case.ray[2] = [f32::MAX, 0.0, 0.0];
    case.ray[4] = [0.0; 3];
    case.ray[5] = [0.0; 3];
    case.triangles[0].normals = [[0.0, 0.0, 1.0], [3.0, 0.0, 1.0], [0.0, 0.0, 1.0]];
    // Hit at vertex zero makes the normal exactly +Z, with a large tangent dn.
    case.ray[0] = [-1.0, -1.0, 2.0];
    case.triangles[0].uvs = [[0.375, -0.25]; 3];
    case.expected = [0, 0, 8, 0, 8, 0];
    case = with_secondary(case, 1.0);
    case.triangles[2].uvs = [[0.375, -0.25]; 3];
    let mut transmission_overflow = case.clone();
    transmission_overflow.name = "refraction_internal_overflow".into();
    transmission_overflow.controls[1] = 3.0;
    transmission_overflow.expected = [0, 0, 8, 8, 8, 8];
    result.push(case);
    result.push(transmission_overflow);
    // Secondary failures must retain their own diagnostics in the same kernel.
    for branch in 0..2 {
        for (label, error) in [
            ("nonfinite", 1),
            ("degenerate", 4),
            ("negative_distance", 7),
        ] {
            let mut case = with_secondary(base(&format!("secondary_branch{branch}_{label}")), 1.0);
            match label {
                "nonfinite" => case.triangles[branch + 1].positions[0][0] = f32::NAN,
                "degenerate" => case.triangles[branch + 1].positions = [[0.0; 3]; 3],
                _ => case.controls[branch + 2] = -1.0,
            }
            case.expected[branch + 4] = error;
            result.push(case);
        }
    }
}

fn add_override_cases(result: &mut Vec<Case>) {
    for sign in [1.0, -1.0] {
        for eta in [1.0, 2.0 / 3.0, 1.3] {
            let mut case = base(&format!("normal_override_sign{sign}_eta{eta}"));
            case.controls[1] = eta;
            case.normal_override = Some([
                [0.25 * sign, -0.125 * sign, 2.0 * sign],
                [0.027 * sign, 0.009 * sign, -0.013 * sign],
                [-0.003 * sign, 0.019 * sign, 0.007 * sign],
            ]);
            result.push(with_secondary(case, 1.0));
        }
    }
    for (label, normal, derivatives, error) in [
        ("zero", [0.0; 3], [[0.0; 3]; 2], 5),
        ("nonfinite_normal", [f32::NAN, 0.0, 1.0], [[0.0; 3]; 2], 1),
        (
            "nonfinite_derivative",
            [0.0, 0.0, 1.0],
            [[f32::INFINITY, 0.0, 0.0], [0.0; 3]],
            1,
        ),
        (
            "normalization_overflow",
            [0.0, 0.0, 1.0e-30],
            [[1.0e30, 0.0, 0.0], [0.0; 3]],
            8,
        ),
    ] {
        let mut case = base(&format!("normal_override_{label}"));
        case.normal_override = Some([normal, derivatives[0], derivatives[1]]);
        result.push(hit_failure(case, error));
    }
    let mut case = base("override_preserves_prior_failure");
    case.ray[1] = [0.0; 3];
    case.normal_override = Some([[f32::NAN; 3]; 3]);
    result.push(ray_failure(case, 3));
}

fn validate(source: &str) -> naga::Module {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
    module
}

fn source() -> String {
    format!("{MATERIAL_RAY_DIFFERENTIAL_SHADER_SOURCE}\n{MATERIAL_TEXTURE_FOOTPRINT_SHADER_SOURCE}\n{PROBE}")
}

#[test]
fn production_ray_differential_is_standalone_without_resources() {
    for source in [
        MATERIAL_RAY_DIFFERENTIAL_SHADER_SOURCE,
        MATERIAL_TEXTURE_FOOTPRINT_SHADER_SOURCE,
    ] {
        let module = validate(source);
        assert!(
            module.global_variables.is_empty(),
            "production kernel acquired resources"
        );
        assert!(
            module.entry_points.is_empty(),
            "production kernel acquired an entry point"
        );
    }
    let module = validate(&source());
    assert_eq!(module.global_variables.len(), 2);
    assert_eq!(module.entry_points.len(), 1);
    // Verify the actual validated storage ABI against the manual word packing.
    for (_, global) in module.global_variables.iter() {
        let expected = match global.name.as_deref() {
            Some("inputs") => INPUT_WORDS,
            Some("outputs") => OUTPUT_WORDS,
            name => panic!("unexpected probe resource {name:?}"),
        };
        let naga::TypeInner::Array { stride, .. } = &module.types[global.ty].inner else {
            panic!("probe resource is not a struct array");
        };
        assert_eq!(
            *stride as usize,
            expected * 4,
            "{:?} storage stride",
            global.name
        );
    }
}

#[test]
fn cpu_fixtures_pin_statuses_including_exact_critical_and_one_ulp_neighbors() {
    let mut seen = [false; 13];
    let mut count = 0;
    for case in cases() {
        count += 1;
        let trace = cpu(&case);
        assert_eq!(statuses(trace), case.expected, "CPU fixture {}", case.name);
        for status in case.expected {
            seen[status as usize] = true;
        }
        if case.name.contains("constant_uv") {
            assert_eq!(
                trace.hits[0].unwrap().uv_derivatives(),
                [[0.0; 2]; 2],
                "{}",
                case.name
            );
        }
        if case.name == "known_derivative_scale0e0" {
            for hit in trace.hits {
                assert_eq!(hit.unwrap().uv_derivatives(), [[0.0; 2]; 2]);
            }
        }
    }
    // InvalidCamera=2 belongs to the camera producer's independent gate. All
    // errors reachable through new/triangle/scatter/normal override are pinned.
    for error in [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] {
        assert!(seen[error], "missing explicit status {error}");
    }
    eprintln!(
        "{count} CPU fixtures pin six-stage statuses, including known-zero and critical +/-1 ULP"
    );
}

fn input_words(case: &Case) -> Vec<u32> {
    let mut words = Vec::with_capacity(INPUT_WORDS);
    let mut lane = |v: [f32; 3]| words.extend([v[0].to_bits(), v[1].to_bits(), v[2].to_bits(), 0]);
    for v in case.ray {
        lane(v);
    }
    for t in case.triangles {
        for v in t.positions {
            lane(v);
        }
        for v in t.uvs {
            lane([v[0], v[1], 0.0]);
        }
        for v in t.normals {
            lane(v);
        }
    }
    for v in case.normal_override.unwrap_or([[0.0; 3]; 3]) {
        lane(v);
    }
    words.extend(case.controls.map(f32::to_bits));
    words.extend([
        case.dimensions[0],
        case.dimensions[1],
        u32::from(case.normal_override.is_some()),
        0,
    ]);
    assert_eq!(words.len(), INPUT_WORDS);
    words
}

fn physical_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::DX12,
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        display: None,
        backend_options: wgpu::BackendOptions::default(),
    });
    let adapter = block_on(instance.enumerate_adapters(wgpu::Backends::all()))
        .into_iter()
        .find(|adapter| {
            matches!(
                adapter.get_info().device_type,
                wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu
            )
        });
    let Some(adapter) = adapter else {
        assert!(
            std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
            "PRISM_REQUIRE_GPU: no physical integrated/discrete GPU adapter"
        );
        eprintln!("SKIP ray differential dispatch/readback: no physical GPU (set PRISM_REQUIRE_GPU=1 to fail)");
        return None;
    };
    eprintln!("ray differential physical GPU: {:?}", adapter.get_info());
    Some(
        block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
            .expect("physical GPU device"),
    )
}

fn dispatch(device: &wgpu::Device, queue: &wgpu::Queue, cases: &[Case]) -> Vec<u32> {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("production ray differential + footprint component oracle"),
        source: wgpu::ShaderSource::Wgsl(source().into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bytes: Vec<u8> = cases
        .iter()
        .flat_map(input_words)
        .flat_map(u32::to_le_bytes)
        .collect();
    let input = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ray differential input struct array"),
        size: bytes.len() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&input, 0, &bytes);
    let size = (cases.len() * OUTPUT_WORDS * 4) as u64;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ray differential six stages and twelve footprint plans"),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ray differential physical readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups((cases.len() as u32).div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("GPU completion");
    rx.recv().unwrap().expect("GPU readback");
    let mapped = readback
        .slice(..)
        .get_mapped_range()
        .expect("mapped output");
    let words = mapped
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    drop(mapped);
    readback.unmap();
    words
}

fn check_close(errors: &mut Vec<String>, actual: f32, expected: f32, scale: f32, context: &str) {
    // Relative error plus a field-local roundoff allowance, never max(1) for
    // tiny world/derivative values. A 1e-10 footprint cannot pass as zero.
    let tolerance = 8.0e-5 * expected.abs() + 2.0e-6 * scale + f32::MIN_POSITIVE;
    if !actual.is_finite() || !expected.is_finite() || (actual - expected).abs() > tolerance {
        errors.push(format!(
            "{context}: GPU={actual:e}, CPU={expected:e}, tolerance={tolerance:e}"
        ));
    }
}

fn check_group(
    errors: &mut Vec<String>,
    row: &[u32],
    offset: usize,
    values: &[f32],
    scale: f32,
    context: &str,
) {
    let scale = values
        .iter()
        .fold(scale, |scale, value| scale.max(value.abs()));
    for (component, &expected) in values.iter().enumerate() {
        check_close(
            errors,
            f32::from_bits(row[offset + component]),
            expected,
            scale,
            &format!("{context}[{component}]"),
        );
    }
}

fn check_ray(
    errors: &mut Vec<String>,
    row: &[u32],
    ray: PathRayDifferential,
    world: f32,
    context: &str,
) {
    check_group(
        errors,
        row,
        1,
        &ray.origin(),
        world,
        &format!("{context}.origin"),
    );
    check_group(
        errors,
        row,
        4,
        &ray.direction(),
        1.0,
        &format!("{context}.direction"),
    );
    check_group(
        errors,
        row,
        7,
        &ray.origin_derivatives().concat(),
        0.0,
        &format!("{context}.d_origin"),
    );
    check_group(
        errors,
        row,
        13,
        &ray.direction_derivatives().concat(),
        0.0,
        &format!("{context}.d_direction"),
    );
}

fn check_hit(
    errors: &mut Vec<String>,
    row: &[u32],
    hit: SurfaceRayDifferential,
    incoming: PathRayDifferential,
    world: f32,
    context: &str,
) {
    for (offset, name, values, scale) in [
        (1, "position", hit.position(), world),
        (4, "normal", hit.normal(), 1.0),
        (7, "geometry_normal", hit.geometry_normal(), 1.0),
        (22, "incoming_direction", incoming.direction(), 1.0),
    ] {
        check_group(
            errors,
            row,
            offset,
            &values,
            scale,
            &format!("{context}.{name}"),
        );
    }
    for (offset, name, values) in [
        (10, "d_position", hit.position_derivatives()),
        (16, "d_normal", hit.normal_derivatives()),
        (25, "d_incoming", incoming.direction_derivatives()),
    ] {
        check_group(
            errors,
            row,
            offset,
            &values.concat(),
            0.0,
            &format!("{context}.{name}"),
        );
    }
    check_group(errors, row, 31, &hit.uv(), 1.0, &format!("{context}.uv"));
    check_group(
        errors,
        row,
        33,
        &hit.uv_derivatives().concat(),
        0.0,
        &format!("{context}.d_uv"),
    );
}

fn check_plan(
    errors: &mut Vec<String>,
    row: &[u32],
    hit: HitResult,
    dimensions: [u32; 2],
    cap: u32,
    context: &str,
) {
    let expected_status = status(&hit);
    if row[0] != expected_status {
        errors.push(format!(
            "{context}: propagated status GPU={} CPU={expected_status}",
            row[0]
        ));
    }
    let Ok(hit) = hit else {
        if row[1] != 0 || row[5] != 0 {
            errors.push(format!(
                "{context}: failed hit fabricated a valid footprint"
            ));
        }
        return;
    };
    if row[1] != 1 {
        errors.push(format!(
            "{context}: valid CPU hit lost its known footprint (GPU valid={})",
            row[1]
        ));
        return;
    }
    let [dx, dy] = hit.uv_derivatives();
    if dx == [0.0; 2] && dy == [0.0; 2] {
        if f32::from_bits(row[2]) != 0.0
            || row[5] != 1
            || row[3..5].iter().any(|&v| f32::from_bits(v) != 0.0)
        {
            errors.push(format!("{context}: known zero footprint must be valid mip 0, one centre tap, zero major axis"));
        }
    }
    let rd = RayDifferential::new(dx, dy);
    let (lod, axis, taps) = if cap == 1 {
        let length = |v: [f32; 2]| (v[0] * v[0] + v[1] * v[1]).sqrt();
        let scalar = length(dx).max(length(dy));
        (
            (scalar * dimensions[0].max(dimensions[1]) as f32)
                .max(1.0)
                .log2(),
            [0.0; 2],
            vec![hit.uv()],
        )
    } else {
        let mip = rd.anisotropic_mip(dimensions[0], dimensions[1], 128.0, cap as f32);
        let axis = rd.major_axis_uv(dimensions[0], dimensions[1]);
        let taps = anisotropic_taps(hit.uv(), axis, &mip);
        (mip.lod, axis, taps.uvs().to_vec())
    };
    check_group(errors, row, 2, &[lod], 1.0, &format!("{context}.lod"));
    check_group(errors, row, 3, &axis, 0.0, &format!("{context}.major_axis"));
    if row[5] as usize != taps.len() {
        errors.push(format!(
            "{context}: tap_count GPU={} CPU={}",
            row[5],
            taps.len()
        ));
    }
    for (tap, uv) in taps.iter().enumerate() {
        check_group(
            errors,
            row,
            6 + tap * 2,
            uv,
            1.0,
            &format!("{context}.tap{tap}"),
        );
    }
    for tap in taps.len()..16 {
        if row[6 + tap * 2..8 + tap * 2]
            .iter()
            .any(|&v| !f32::from_bits(v).is_finite() || f32::from_bits(v) < 1.0e30)
        {
            errors.push(format!(
                "{context}: invalid tap {tap} failed to return finite poison"
            ));
        }
    }
}

#[test]
fn production_ray_differentials_and_two_bounce_footprints_match_cpu_on_physical_gpu() {
    let cases = cases();
    // Validate before adapter discovery so optional GPU skips cannot hide WGSL
    // parse errors or an invalid CPU fixture.
    validate(&source());
    for case in &cases {
        assert_eq!(
            statuses(cpu(case)),
            case.expected,
            "CPU fixture {}",
            case.name
        );
    }
    let Some((device, queue)) = physical_device() else {
        return;
    };
    let words = dispatch(&device, &queue, &cases);
    assert_eq!(words.len(), cases.len() * OUTPUT_WORDS);
    let mut errors = Vec::new();
    for (index, case) in cases.iter().enumerate() {
        let row = &words[index * OUTPUT_WORDS..(index + 1) * OUTPUT_WORDS];
        assert_eq!(
            row[OUTPUT_WORDS - 1],
            MARKER ^ index as u32,
            "{} dispatch marker",
            case.name
        );
        let trace = cpu(case);
        let expected = statuses(trace);
        let world = case
            .triangles
            .iter()
            .flat_map(|t| t.positions)
            .flatten()
            .chain(case.ray[0])
            .fold(
                0.0f32,
                |a, b| if b.is_finite() { a.max(b.abs()) } else { a },
            );
        for stage in 0..6 {
            let record = &row[stage * RECORD_WORDS..(stage + 1) * RECORD_WORDS];
            let context = format!("case {index} {} {}", case.name, STAGES[stage]);
            if record[0] != expected[stage] {
                errors.push(format!(
                    "{context}: STATUS GPU={} CPU={} (eta={:?}, bits=0x{:08x})",
                    record[0],
                    expected[stage],
                    case.controls[1],
                    case.controls[1].to_bits()
                ));
            }
            // Error payloads are unspecified; the error itself must match
            // exactly. A GPU status mismatch is retained above, never waived.
            if record[0] != 0 || expected[stage] != 0 {
                continue;
            }
            match stage {
                0 => check_ray(&mut errors, record, trace.rays[0].unwrap(), world, &context),
                1 => check_hit(
                    &mut errors,
                    record,
                    trace.hits[0].unwrap(),
                    trace.rays[0].unwrap(),
                    world,
                    &context,
                ),
                2 | 3 => check_ray(
                    &mut errors,
                    record,
                    trace.rays[stage - 1].unwrap(),
                    world,
                    &context,
                ),
                4 | 5 => check_hit(
                    &mut errors,
                    record,
                    trace.hits[stage - 3].unwrap(),
                    trace.rays[stage - 3].unwrap(),
                    world,
                    &context,
                ),
                _ => unreachable!(),
            }
        }
        for (hit_index, &hit) in trace.hits.iter().enumerate() {
            for (cap_index, cap) in [1, 2, 4, 16].into_iter().enumerate() {
                let offset = 6 * RECORD_WORDS + (hit_index * 4 + cap_index) * RECORD_WORDS;
                check_plan(
                    &mut errors,
                    &row[offset..offset + RECORD_WORDS],
                    hit,
                    case.dimensions,
                    cap,
                    &format!("case {index} {} hit{hit_index} cap{cap}", case.name),
                );
            }
        }
    }
    assert!(
        errors.is_empty(),
        "{} GPU/CPU differences across {} cases:\n{}",
        errors.len(),
        cases.len(),
        errors.join("\n")
    );
    eprintln!(
        "{} physical GPU cases matched all six stages and twelve footprint plans",
        cases.len()
    );
}
