//! Numeric coverage for the production dynamic kernel. This is explicitly a
//! component dispatch, NOT shading-resolve recorder/GPU acceptance. The sibling
//! resolve_surface_order target statically checks the shipping scene entry and
//! its consumers. Both integration targets compile without legacy-bevy.

mod wesl_support;

use futures_lite::future::block_on;
use prism_render_material::DynamicChannels;
use prism_render_shading::{
    apply_dynamic_channels, dissolve_coverage, dissolve_mask, SurfaceSample, DISSOLVE_EDGE_WIDTH,
    DISSOLVE_MASK_CELLS, SNOW_SHEEN,
};
use wgpu::util::DeviceExt;

const SURFACE_ROWS: usize = 12;
const ROWS: usize = SURFACE_ROWS + 1;
const WORKGROUP: usize = 64;
const GUARD: [f32; 4] = [-12_345.0; 4];

const PROBE: &str = r#"
import prism_render_scene::shaders::brdf::SurfaceSample;
import prism_render_scene::shaders::dynamic::apply_dynamic_channels;
import prism_render_scene::shaders::dynamic_mask::{dyn_dissolve_mask, dyn_dissolve_coverage};
// Exercise the same word-to-float bitcast as the material header, without
// claiming that this component dispatch is a full header/resolve consumer.
struct Input { channels: vec4<u32>, cell_emission: vec4<f32>, }
@group(0) @binding(0) var<storage, read> inputs: array<Input>;
@group(0) @binding(1) var<storage, read_write> output: array<vec4<f32>>;
@compute @workgroup_size(64)
fn dynamic_boundary(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&inputs) { return; }
    let input = inputs[id.x];
    var s: SurfaceSample;
    s.base_color = vec3<f32>(0.25, 0.5, 0.75);
    s.base_weight = 0.625;
    s.diffuse_roughness = 0.4;
    s.metallic = 0.8;
    s.perceptual_roughness = 0.6;
    s.specular_weight = 0.5;
    s.specular_color = vec3<f32>(0.375, 0.625, 0.875);
    s.specular_ior = 1.5;
    s.sheen = 0.7;
    s.clearcoat = 0.75;
    s.emissive = vec3<f32>(2.0, 0.5, 0.125) * input.cell_emission.z;
    s.normal_variance = 0.03125;
    s.glint_state = -1.0;
    s.thickness = 0.375;
    s.coat_normal = vec3<f32>(0.6, 0.0, 0.8);
    s.clearcoat_roughness = 0.2;
    s.coat_tangent = vec3<f32>(0.0, 1.0, 0.0);
    s.fuzz_roughness = 0.45;
    s.fuzz_color = vec3<f32>(0.2, 0.4, 0.6);
    s.subsurface = 0.3;
    s.subsurface_color = vec3<f32>(0.75, 0.5, 0.25);
    s.subsurface_radius = 0.125;
    s.subsurface_radius_scale = vec3<f32>(0.25, 0.5, 1.0);
    s.anisotropy = 0.35;
    s.anisotropy_rotation = 0.25;
    s.glint_cell = input.cell_emission.xy;
    s.glint_footprint_area = 0.000244140625;
    s.iridescence = 0.25;
    s.iridescence_thickness_nm = 375.0;
    s.iridescence_ior = 1.3;
    s.glint_weight = 0.375;
    let channels = bitcast<vec4<f32>>(input.channels);
    s = apply_dynamic_channels(s, channels, input.cell_emission.xy);
    let offset = id.x * 13u;
    output[offset] = vec4<f32>(s.base_color, s.metallic);
    output[offset + 1u] = vec4<f32>(s.diffuse_roughness, s.perceptual_roughness, s.specular_weight, s.specular_ior);
    output[offset + 2u] = vec4<f32>(s.sheen, s.clearcoat, s.emissive.xy);
    output[offset + 3u] = vec4<f32>(s.emissive.z, s.normal_variance, s.glint_state, s.thickness);
    output[offset + 4u] = vec4<f32>(s.coat_normal, s.clearcoat_roughness);
    output[offset + 5u] = vec4<f32>(s.coat_tangent, s.fuzz_roughness);
    output[offset + 6u] = vec4<f32>(s.fuzz_color, s.subsurface);
    output[offset + 7u] = vec4<f32>(s.subsurface_color, s.subsurface_radius);
    output[offset + 8u] = vec4<f32>(s.subsurface_radius_scale, s.anisotropy);
    output[offset + 9u] = vec4<f32>(s.glint_cell, s.glint_footprint_area, s.anisotropy_rotation);
    output[offset + 10u] = vec4<f32>(s.base_weight, s.specular_color);
    output[offset + 11u] = vec4<f32>(s.iridescence, s.iridescence_thickness_nm, s.iridescence_ior, s.glint_weight);
    output[offset + 12u] = vec4<f32>(
        dyn_dissolve_coverage(channels.w, input.cell_emission.xy),
        dyn_dissolve_mask(input.cell_emission.xy), 0.0, 0.0,
    );
}
"#;

#[derive(Clone, Debug)]
struct Case {
    name: &'static str,
    channels: [f32; 4],
    cell: [f32; 2],
    emissive: bool,
}

// Share the exact coordinates between fixture discrimination and GPU inputs;
// otherwise a CPU-only subcell check can leave the GPU boundary untested.
fn mask_edge_cells(axis: usize, edge: f32) -> [[f32; 2]; 4] {
    let step = 1.0 / (DISSOLVE_MASK_CELLS * 4096.0);
    [
        edge - step,
        edge,
        edge + step,
        edge + step + 1.0 / (DISSOLVE_MASK_CELLS * 4.0),
    ]
    .map(|coordinate| {
        let mut cell = [0.1875; 2];
        cell[axis] = coordinate;
        cell
    })
}

fn cases() -> Vec<Case> {
    let cell = [0.125, 0.25];
    let mut cases: Vec<_> = [
        ("identity", [0.0; 4]),
        ("negative clamp", [-2.0; 4]),
        ("signed zero", [-0.0; 4]),
        ("full wetness", [1.0, 0.0, 0.0, 0.0]),
        ("full snow", [0.0, 1.0, 0.0, 0.0]),
        ("wet then snow", [1.0, 1.0, 0.0, 0.0]),
        ("full damage", [0.0, 0.0, 1.0, 0.0]),
        ("mixed", [0.25, 0.5, 0.75, 0.0]),
        ("upper clamp", [2.0, 3.0, 4.0, 0.0]),
        ("full dissolve", [0.0, 0.0, 0.0, 1.0]),
        ("dissolve upper clamp", [0.0, 0.0, 0.0, 2.0]),
    ]
    .into_iter()
    .map(|(name, channels)| Case {
        name,
        channels,
        cell,
        emissive: true,
    })
    .collect();
    // Isolate both clamps on every channel; using only an all-negative tuple
    // would miss a swapped component or a clamp accidentally shared by channels.
    for channel in 0..4 {
        for value in [
            f32::MIN,
            -f32::EPSILON,
            f32::EPSILON,
            1.0 - f32::EPSILON,
            1.0,
            1.0 + f32::EPSILON,
            f32::MAX,
        ] {
            let mut channels = [0.0; 4];
            channels[channel] = value;
            cases.push(Case {
                name: "isolated channel boundary",
                channels,
                cell,
                emissive: true,
            });
        }
    }
    // Exercise noncommuting combinations, and cross more than one workgroup.
    for wetness in [0.0, 0.5, 1.0] {
        for snow in [0.0, 0.5, 1.0] {
            for damage in [0.0, 0.5, 1.0] {
                for dissolve in [0.0, 0.5, 1.0] {
                    cases.push(Case {
                        name: "channel product",
                        channels: [wetness, snow, damage, dissolve],
                        cell,
                        emissive: true,
                    });
                }
            }
        }
    }
    // Nonfinite runtime state is a publication boundary, NOT an allowed raw
    // shader input: use the production packer rather than inventing sanitization.
    for channel in 0..4 {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut raw = [0.25, 0.5, 0.75, 0.125];
            raw[channel] = value;
            let channels = dynamic(raw).to_words().map(f32::from_bits);
            assert_eq!(channels[channel], 0.0, "nonfinite publication is inert");
            for other in 0..4 {
                if other != channel {
                    assert_eq!(channels[other].to_bits(), raw[other].to_bits());
                }
            }
            cases.push(Case {
                name: "sanitized header channel",
                channels,
                cell,
                emissive: true,
            });
        }
    }
    // Pick a negative-coordinate mask cell whose midpoint cut has a real rim.
    // Do not accidentally exercise only the dissolve branch's zero-gain exits.
    let rim_cell = (-32..0)
        .map(|x| [x as f32 / 96.0, 0.1875])
        .find(|cell| dissolve_mask(*cell) > 0.25)
        .expect("nontrivial dissolve mask cell");
    let progress = dissolve_mask(rim_cell) - DISSOLVE_EDGE_WIDTH * 0.5;
    for (name, channels, emissive) in [
        ("dissolve rim", [0.0, 0.0, 0.0, progress], true),
        ("all channels and rim", [0.6, 0.4, 0.3, progress], true),
        ("nonemissive rim", [0.0, 0.0, 0.0, progress], false),
        (
            "dissolve coverage zero",
            [0.0, 0.0, 0.0, dissolve_mask(rim_cell)],
            true,
        ),
        (
            "dissolve coverage one",
            [0.0, 0.0, 0.0, dissolve_mask(rim_cell) - DISSOLVE_EDGE_WIDTH],
            true,
        ),
    ] {
        cases.push(Case {
            name,
            channels,
            cell: rim_cell,
            emissive,
        });
    }
    let mask = dissolve_mask(rim_cell);
    for boundary in [mask - DISSOLVE_EDGE_WIDTH, mask] {
        for delta in [-1e-5, 0.0, 1e-5] {
            cases.push(Case {
                name: "dissolve edge neighborhood",
                channels: [0.0, 0.0, 0.0, boundary + delta],
                cell: rim_cell,
                emissive: true,
            });
        }
    }
    // Exact ±3/96 lattice edges, their two sides, signed zero, sub-cell motion,
    // and finite coordinates beyond the saturating i32 quantizer's range.
    // Do not feed NaN/Inf UVs: WGSL float-to-int conversion is not a portable
    // oracle for nonfinite geometry, which must be rejected by its producer.
    for axis in 0..2 {
        let extremes = [-100_000_000.0, -0.0, 100_000_000.0].map(|coordinate| {
            let mut cell = [0.1875; 2];
            cell[axis] = coordinate;
            cell
        });
        let edges = [-0.03125, 0.0, 0.03125]
            .into_iter()
            .flat_map(|edge| mask_edge_cells(axis, edge));
        for cell in extremes.into_iter().chain(edges) {
            cases.push(Case {
                name: "mask lattice boundary",
                channels: [0.25, 0.5, 0.75, 0.42],
                cell,
                emissive: true,
            });
        }
    }
    cases
}

fn dynamic([wetness, snow, damage, dissolve]: [f32; 4]) -> DynamicChannels {
    DynamicChannels {
        wetness,
        snow,
        damage,
        dissolve,
    }
}

fn authored(case: &Case) -> SurfaceSample {
    SurfaceSample {
        base_color: [0.25, 0.5, 0.75],
        base_weight: 0.625,
        diffuse_roughness: 0.4,
        metallic: 0.8,
        perceptual_roughness: 0.6,
        specular_weight: 0.5,
        specular_color: [0.375, 0.625, 0.875],
        specular_ior: 1.5,
        sheen: 0.7,
        clearcoat: 0.75,
        emissive: if case.emissive {
            [2.0, 0.5, 0.125]
        } else {
            [0.0; 3]
        },
        normal_variance: 0.03125,
        glint_state: -1.0,
        thickness: 0.375,
        coat_normal: [0.6, 0.0, 0.8],
        clearcoat_roughness: 0.2,
        coat_tangent: [0.0, 1.0, 0.0],
        fuzz_roughness: 0.45,
        fuzz_color: [0.2, 0.4, 0.6],
        subsurface: 0.3,
        subsurface_color: [0.75, 0.5, 0.25],
        subsurface_radius: 0.125,
        subsurface_radius_scale: [0.25, 0.5, 1.0],
        anisotropy: 0.35,
        anisotropy_rotation: 0.25,
        glint_cell: case.cell,
        glint_footprint_area: 0.000244140625,
        iridescence: 0.25,
        iridescence_thickness_nm: 375.0,
        iridescence_ior: 1.3,
        glint_weight: 0.375,
        ..Default::default()
    }
}

fn golden(case: &Case) -> SurfaceSample {
    let mut surface = authored(case);
    apply_dynamic_channels(&mut surface, dynamic(case.channels), case.cell);
    surface
}

fn rows(s: SurfaceSample) -> [[f32; 4]; SURFACE_ROWS] {
    [
        [
            s.base_color[0],
            s.base_color[1],
            s.base_color[2],
            s.metallic,
        ],
        [
            s.diffuse_roughness,
            s.perceptual_roughness,
            s.specular_weight,
            s.specular_ior,
        ],
        [s.sheen, s.clearcoat, s.emissive[0], s.emissive[1]],
        [s.emissive[2], s.normal_variance, s.glint_state, s.thickness],
        [
            s.coat_normal[0],
            s.coat_normal[1],
            s.coat_normal[2],
            s.clearcoat_roughness,
        ],
        [
            s.coat_tangent[0],
            s.coat_tangent[1],
            s.coat_tangent[2],
            s.fuzz_roughness,
        ],
        [
            s.fuzz_color[0],
            s.fuzz_color[1],
            s.fuzz_color[2],
            s.subsurface,
        ],
        [
            s.subsurface_color[0],
            s.subsurface_color[1],
            s.subsurface_color[2],
            s.subsurface_radius,
        ],
        [
            s.subsurface_radius_scale[0],
            s.subsurface_radius_scale[1],
            s.subsurface_radius_scale[2],
            s.anisotropy,
        ],
        [
            s.glint_cell[0],
            s.glint_cell[1],
            s.glint_footprint_area,
            s.anisotropy_rotation,
        ],
        [
            s.base_weight,
            s.specular_color[0],
            s.specular_color[1],
            s.specular_color[2],
        ],
        [
            s.iridescence,
            s.iridescence_thickness_nm,
            s.iridescence_ior,
            s.glint_weight,
        ],
    ]
}

fn expected_rows(case: &Case) -> [[f32; 4]; ROWS] {
    let mut expected = [[0.0; 4]; ROWS];
    expected[..SURFACE_ROWS].copy_from_slice(&rows(golden(case)));
    // Use the production reference evaluators, not a second dissolve formula.
    expected[SURFACE_ROWS] = [
        dissolve_coverage(case.channels[3], case.cell),
        dissolve_mask(case.cell),
        0.0,
        0.0,
    ];
    expected
}

fn assert_finite_and_coverage(case: &Case, values: &[[f32; 4]]) {
    assert_eq!(values.len(), ROWS);
    for (row, values) in values.iter().enumerate() {
        for (lane, value) in values.iter().enumerate() {
            assert!(value.is_finite(), "{} [{row}][{lane}]: {value}", case.name);
        }
    }
    assert!(
        (0.0..=1.0).contains(&values[SURFACE_ROWS][0]),
        "coverage: {case:?}"
    );
    assert!(
        (0.0..1.0).contains(&values[SURFACE_ROWS][1]),
        "mask: {case:?}"
    );
}

#[test]
fn production_dynamic_boundary_fixture_has_nontrivial_order_and_rim() {
    let cases = cases();
    assert!(
        cases.len() > WORKGROUP && cases.len() % WORKGROUP != 0,
        "exercise multiple groups and a partially occupied tail"
    );
    for case in cases {
        assert!(case
            .channels
            .into_iter()
            .chain(case.cell)
            .all(f32::is_finite));
        assert_finite_and_coverage(&case, &expected_rows(&case));
        let result = golden(&case);
        match case.name {
            "identity" | "negative clamp" | "signed zero" => {
                assert_eq!(rows(result), rows(authored(&case)))
            }
            "full wetness" => assert_eq!(result.sheen, 0.0),
            "full snow" | "wet then snow" => assert_eq!(result.sheen, SNOW_SHEEN),
            "full damage" => assert_eq!(result.clearcoat, 0.0),
            "dissolve rim" | "all channels and rim" => assert!(result.emissive[0] > 3.9),
            "nonemissive rim" => assert_eq!(result.emissive, [0.0; 3]),
            "full dissolve"
            | "dissolve upper clamp"
            | "dissolve coverage zero"
            | "dissolve coverage one" => {
                for (actual, expected) in result.emissive.into_iter().zip(authored(&case).emissive)
                {
                    assert!(
                        (actual - expected).abs() < 2e-5,
                        "no rim at coverage endpoints"
                    );
                }
            }
            _ => {}
        }
        let coverage = dissolve_coverage(case.channels[3], case.cell);
        if case.channels[3] <= 0.0 || case.name == "dissolve coverage one" {
            assert!(
                (coverage - 1.0).abs() <= 2e-5,
                "identity coverage: {case:?}"
            );
        }
        if case.channels[3] >= 1.0 || case.name == "dissolve coverage zero" {
            assert_eq!(coverage, 0.0, "cut coverage: {case:?}");
        }
        assert_eq!(
            &rows(result)[4..],
            &rows(authored(&case))[4..],
            "preserved fields: {}",
            case.name
        );
    }
}

#[test]
fn production_mask_fixture_straddles_cells_and_coverage_edges() {
    // Prove the fixture is discriminating using the same reference evaluator
    // as GPU parity. No test-local hash, quantizer, or coverage implementation.
    let cases = cases();
    for axis in 0..2 {
        for edge in [-0.03125, 0.0, 0.03125] {
            let cells = mask_edge_cells(axis, edge);
            for cell in cells {
                assert!(
                    cases
                        .iter()
                        .any(|case| case.cell.map(f32::to_bits) == cell.map(f32::to_bits)),
                    "CPU lattice fixture must also reach GPU inputs: {cell:?}"
                );
            }
            let [left, at, right, subcell] = cells;
            assert_ne!(
                dissolve_mask(left).to_bits(),
                dissolve_mask(right).to_bits(),
                "fixture must distinguish the two cells: axis={axis}, edge={edge}"
            );
            assert_eq!(dissolve_mask(at).to_bits(), dissolve_mask(right).to_bits());
            assert_eq!(
                dissolve_mask(subcell).to_bits(),
                dissolve_mask(right).to_bits()
            );
        }
    }
    let rim = cases
        .iter()
        .find(|case| case.name == "dissolve rim")
        .unwrap();
    let coverage = dissolve_coverage(rim.channels[3], rim.cell);
    assert!(
        (0.4..0.6).contains(&coverage),
        "fixture must enter the lit rim"
    );
    let edges: Vec<_> = cases
        .iter()
        .filter(|case| case.name == "dissolve edge neighborhood")
        .map(|case| dissolve_coverage(case.channels[3], case.cell))
        .collect();
    assert_eq!(edges.len(), 6);
    for edge in edges.chunks_exact(3) {
        assert!(edge.windows(2).all(|pair| pair[0] >= pair[1]));
        assert!(edge[0] > edge[2], "fixture must cross a coverage boundary");
    }
}

#[test]
fn production_dynamic_boundary_wesl_compiles() {
    compile();
}

fn compile() -> String {
    let wgsl = wesl_support::compile(
        PROBE,
        "prism_render_material_gpu_tests::dynamic_boundary",
        false,
    );
    wesl_support::parse_and_validate(&wgsl);
    wgsl
}

#[test]
fn production_dynamic_boundary_gpu_matches_cpu() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::DX12,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = match block_on(instance.request_adapter(&Default::default())) {
        Ok(adapter) if adapter.get_info().device_type != wgpu::DeviceType::Cpu => adapter,
        other => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "real GPU required: {other:?}"
            );
            eprintln!("dynamic boundary GPU SKIP: no physical adapter");
            return;
        }
    };
    let (device, queue) = block_on(adapter.request_device(&Default::default()))
        .expect("request dynamic boundary GPU device");
    let cases = cases();
    let inputs: Vec<[f32; 8]> = cases
        .iter()
        .map(|case| {
            [
                case.channels[0],
                case.channels[1],
                case.channels[2],
                case.channels[3],
                case.cell[0],
                case.cell[1],
                if case.emissive { 1.0 } else { 0.0 },
                0.0,
            ]
        })
        .collect();
    // Dispatch an extra whole group as well as the partial tail. Any missing
    // invocation guard writes into a valid, sentinel-initialized storage range
    // instead of being silently hidden by GPU out-of-bounds robustness.
    let initial = vec![GUARD; (cases.len() + 2 * WORKGROUP) * ROWS];
    let bytes = std::mem::size_of_val(initial.as_slice()) as u64;
    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("dynamic boundary inputs"),
        contents: bytemuck::cast_slice(&inputs),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("dynamic boundary output and guard"),
        contents: bytemuck::cast_slice(&initial),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("production dynamic kernel boundary"),
        source: wgpu::ShaderSource::Wgsl(compile().into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("dynamic component (not production recorder)"),
        layout: None,
        module: &module,
        entry_point: Some("dynamic_boundary"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dynamic boundary"),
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
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("dynamic boundary readback"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        pass.dispatch_workgroups((cases.len().div_ceil(WORKGROUP) + 1) as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, bytes);
    queue.submit([encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |result| {
        result.expect("map dynamic readback")
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("complete dynamic boundary dispatch");
    let mapped = readback
        .slice(..)
        .get_mapped_range()
        .expect("dynamic boundary data");
    let actual: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
    assert_eq!(
        &actual[cases.len() * ROWS..],
        &initial[cases.len() * ROWS..],
        "partial-tail and extra-workgroup guard"
    );
    for (index, case) in cases.iter().enumerate() {
        let expected = expected_rows(case);
        let original = rows(authored(case));
        let actual = &actual[index * ROWS..(index + 1) * ROWS];
        assert_finite_and_coverage(case, &expected);
        assert_finite_and_coverage(case, actual);
        for row in 0..ROWS {
            for lane in 0..4 {
                let (a, b) = (actual[row][lane], expected[row][lane]);
                // FMA contraction and hash-edge rounding may differ from CPU;
                // 2e-5 at these O(1) values is much smaller than an order bug.
                assert!(
                    a.is_finite() && b.is_finite() && (a - b).abs() <= 2e-5,
                    "{} cell={:?} channels={:?} [{row}][{lane}]: GPU {a}, CPU {b}",
                    case.name,
                    case.cell,
                    case.channels
                );
                if row < SURFACE_ROWS
                    && (row >= 4
                        || (row == 3 && lane >= 1)
                        || matches!(case.name, "identity" | "negative clamp" | "signed zero"))
                {
                    assert_eq!(
                        a.to_bits(),
                        original[row][lane].to_bits(),
                        "exact identity/preservation {} [{row}][{lane}]",
                        case.name
                    );
                }
            }
        }
        assert_eq!(
            actual[SURFACE_ROWS][1].to_bits(),
            expected[SURFACE_ROWS][1].to_bits(),
            "integer-hash mask must match exactly: {case:?}"
        );
        if case.channels[3] <= 0.0 || case.channels[3] >= 1.0 {
            assert_eq!(
                actual[SURFACE_ROWS][0], expected[SURFACE_ROWS][0],
                "exact coverage endpoint: {case:?}"
            );
        }
        if matches!(case.name, "full snow" | "wet then snow") {
            assert_eq!(
                actual[2][0].to_bits(),
                SNOW_SHEEN.to_bits(),
                "snow endpoint must win over wetness"
            );
        }
    }
    drop(mapped);
    readback.unmap();
}
