//! Small native oracle for the resource-free shipping footprint and both
//! material gradient entry points. PRISM_REQUIRE_GPU=1 forbids adapter skips.

use futures_lite::future::block_on;
use prism_render_material::{anisotropic_taps, RayDifferential};
use std::borrow::Cow;
use wgpu::naga;

// Consume current production sources instead of a copied sampling algorithm.
const FOOTPRINT: &str =
    include_str!("../../prism_render_material/src/shaders/material_texture_footprint.wesl");
const MATERIAL: &str = include_str!("../../prism_render_material/src/shaders/material.wesl");
const SAMPLE: &str = include_str!("../../prism_render_material/src/shaders/material_sample.wesl");
const VT: &str =
    include_str!("../../prism_render_material/src/shaders/material_virtual_texture.wesl");

fn validate(source: &str) -> naga::Module {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .expect("validate shipping kernel");
    module
}

#[test]
fn footprint_is_standalone_wgsl_without_resources() {
    let module = validate(FOOTPRINT);
    assert!(module.global_variables.is_empty());
    assert!(module.entry_points.is_empty());
}

struct Resolver(wesl::VirtualResolver<'static>);
impl wesl::Resolver for Resolver {
    fn resolve_source(
        &self,
        path: &wesl::syntax::ModulePath,
    ) -> Result<Cow<'_, str>, wesl::ResolveError> {
        self.0.resolve_source(&self.canonical_path(path))
    }

    fn canonical_path(&self, path: &wesl::syntax::ModulePath) -> wesl::syntax::ModulePath {
        let mut result = path.clone();
        if let wesl::syntax::PathOrigin::Package(package) = &mut result.origin
            && let Some((_, dependency)) = package.rsplit_once('/')
        {
            *package = dependency.to_owned();
        }
        result
    }
}

fn linked_sampler(bindless: bool, group_two: bool) -> String {
    let mut resolver = wesl::VirtualResolver::new();
    for (name, source) in [
        ("material", MATERIAL),
        ("material_sample", SAMPLE),
        ("material_virtual_texture", VT),
        ("material_texture_footprint", FOOTPRINT),
    ] {
        resolver.add_module(
            format!("prism_render_material::shaders::{name}")
                .parse()
                .unwrap(),
            Cow::Borrowed(source),
        );
    }
    let root: wesl::syntax::ModulePath = "probe".parse().unwrap();
    resolver.add_module(root.clone(), Cow::Borrowed(r#"
import prism_render_material::shaders::material::{PrismMaterialTexture, PrismSurfaceParameters};
import prism_render_material::shaders::material_sample::{
    sample_texture_slot_grad, sample_layer_texture_grad, sample_layer_texture,
    sampled_material_defaults, fold_material_texel,
};
@group(0) @binding(0) var<storage, read> rows: array<PrismMaterialTexture>;
@group(0) @binding(1) var<storage, read_write> output: array<vec4<f32>>;
fn folded_color(row: PrismMaterialTexture, texel: vec4<f32>) -> vec4<f32> {
    var p: PrismSurfaceParameters;
    p.base_color = vec4<f32>(1.0);
    p.emission_color = vec4<f32>(1.0);
    p.transmission_color = vec4<f32>(1.0);
    p.fuzz_color = vec4<f32>(1.0);
    p.subsurface_color = vec4<f32>(1.0);
    p.specular_color = vec4<f32>(1.0);
    p.coat_color = vec4<f32>(1.0);
    let folded = fold_material_texel(row, texel, 1.0, sampled_material_defaults(p));
    switch row.semantic {
        case 0u: { return vec4<f32>(folded.base_color, folded.base_alpha); }
        case 1u: { return vec4<f32>(folded.emissive, texel.w); }
        case 13u: { return vec4<f32>(folded.transmission_color, texel.w); }
        case 20u: { return vec4<f32>(folded.fuzz_color, texel.w); }
        case 22u: { return vec4<f32>(folded.subsurface_color, texel.w); }
        case 33u: { return vec4<f32>(folded.specular_color, texel.w); }
        case 38u: { return vec4<f32>(folded.coat_color, texel.w); }
        default: { return texel; }
    }
}
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    // A cap-wide major axis and one-texel effective minor axis exercise every
    // authored tap count even with the magnification floor in the planner.
    let gradients = vec4<f32>(f32(rows[id.x].sampler_anisotropy) / 16.0, 0.0, 0.0, 0.0078125);
    let uv = select(vec2<f32>(0.5), vec2<f32>(0.55, 0.5), id.x == 2u);
    output[id.x * 3u] = sample_texture_slot_grad(rows[id.x], uv, 0.125, gradients);
    let layer = sample_layer_texture_grad(rows[id.x], uv, 0.125, gradients);
    output[id.x * 3u + 1u] = select(vec4<f32>(-1.0), layer.value, layer.valid);
    let center = sample_layer_texture(rows[id.x], uv, 0.0);
    output[id.x * 3u + 2u] = select(vec4<f32>(-1.0), center.value, center.valid);
    // Keep the original raw/residency outputs intact and append numerical
    // checks of the production fold, including scalar cap-one filtering.
    let extra = arrayLength(&rows) * 3u + id.x * 3u;
    let bilinear = sample_layer_texture(rows[id.x], vec2<f32>(7.0 / 16.0, 0.5), 0.0);
    let trilinear = sample_layer_texture(rows[id.x], vec2<f32>(0.5), 0.5);
    output[extra] = select(vec4<f32>(-1.0), folded_color(rows[id.x], bilinear.value), bilinear.valid);
    output[extra + 1u] = select(vec4<f32>(-1.0), folded_color(rows[id.x], trilinear.value), trilinear.valid);
    output[extra + 2u] = select(vec4<f32>(-1.0), folded_color(rows[id.x], layer.value), layer.valid);
}
"#));
    let mut options = wesl::CompileOptions {
        imports: true,
        condcomp: true,
        ..Default::default()
    };
    options
        .features
        .flags
        .insert("MATERIAL_BINDLESS".into(), bindless.into());
    options
        .features
        .flags
        .insert("MATERIAL_GROUP_2".into(), group_two.into());
    wesl::compile_sourcemap(&root, &Resolver(resolver), &wesl::EscapeMangler, &options)
        .unwrap_or_else(|error| panic!("{}", error.diagnostic().render_plain()))
        .to_string()
}

#[test]
fn gradient_entries_link_portable_and_bindless_in_both_material_groups() {
    for bindless in [false, true] {
        for group_two in [false, true] {
            validate(&linked_sampler(bindless, group_two));
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Case {
    dimensions: [u32; 2],
    cap: u32,
    scalar: f32,
    gradients: [f32; 4],
    valid: bool,
}

fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for dimensions in [[256, 256], [257, 33], [17, 1023]] {
        for cap in [1, 2, 3, 4, 8, 16] {
            for gradients in [
                [0.0; 4],
                [1.0e-25, 0.0, 0.0, 1.0e-25],
                [0.125, 0.0, 0.0, 0.015625],
                [0.0, -0.125, 0.015625, 0.0],
                [0.075, 0.1, -0.0125, 0.009375],
                [0.1, 0.0, 0.0, 0.03125],
                [0.125, -0.0625, 0.0, 0.0],
                [0.0, 0.0, -0.125, 0.0625],
                [0.015625, 0.015625, -0.015625, 0.015625],
            ] {
                cases.push(Case {
                    dimensions,
                    cap,
                    scalar: 0.125,
                    gradients,
                    valid: true,
                });
            }
        }
    }
    for scalar in [0.0, 0.0001, 0.015625, 0.125, 3.0] {
        cases.push(Case {
            dimensions: [257, 33],
            cap: 1,
            scalar,
            gradients: [f32::NAN; 4],
            valid: true,
        });
    }
    for cap in [0, 17, u32::MAX] {
        cases.push(Case {
            dimensions: [256; 2],
            cap,
            scalar: 0.125,
            gradients: [0.125; 4],
            valid: false,
        });
    }
    for dimensions in [[0, 256], [256, 0], [0, 0]] {
        cases.push(Case {
            dimensions,
            cap: 4,
            scalar: 0.125,
            gradients: [0.125; 4],
            valid: false,
        });
    }
    for scalar in [-1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
        cases.push(Case {
            dimensions: [256; 2],
            cap: 1,
            scalar,
            gradients: [0.125; 4],
            valid: false,
        });
    }
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
        for component in 0..4 {
            let mut gradients = [0.125; 4];
            gradients[component] = value;
            cases.push(Case {
                dimensions: [256; 2],
                cap: 16,
                scalar: 0.125,
                gradients,
                valid: false,
            });
        }
    }
    cases.push(Case {
        dimensions: [1, 1],
        cap: 16,
        scalar: 0.0,
        gradients: [1.0e29, 0.0, 0.0, 1.0e28],
        valid: true,
    });
    cases.push(Case {
        dimensions: [1, 1],
        cap: 16,
        scalar: 0.0,
        gradients: [3.0e38, 3.0e38, 0.0, 0.0],
        valid: false,
    });
    cases
}

const PROBE: &str = r#"
@group(0) @binding(0) var<storage, read> inputs: array<array<u32, 8>>;
@group(0) @binding(1) var<storage, read_write> outputs: array<array<u32, 40>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&inputs) { return; }
    let row = inputs[id.x];
    let plan = prism_texture_footprint(vec2<u32>(row[0], row[1]), row[2], bitcast<f32>(row[3]),
        vec4<f32>(bitcast<f32>(row[4]), bitcast<f32>(row[5]), bitcast<f32>(row[6]), bitcast<f32>(row[7])));
    outputs[id.x][0] = select(0u, 1u, plan.valid);
    outputs[id.x][1] = bitcast<u32>(plan.lod);
    outputs[id.x][2] = bitcast<u32>(plan.major_axis.x);
    outputs[id.x][3] = bitcast<u32>(plan.major_axis.y);
    outputs[id.x][4] = plan.tap_count;
    // A valid plan with an invalid tap index must return finite poison.
    let invalid = prism_texture_footprint_uv(plan, vec2<f32>(0.3, 0.7), 16u);
    outputs[id.x][5] = bitcast<u32>(invalid.x);
    outputs[id.x][6] = bitcast<u32>(invalid.y);
    let invalid_uv = prism_texture_footprint_uv(plan, vec2<f32>(bitcast<f32>(0x7f800000u)), 0u);
    outputs[id.x][7] = bitcast<u32>(invalid_uv.x);
    for (var tap = 0u; tap < 16u; tap = tap + 1u) {
        let uv = prism_texture_footprint_uv(plan, vec2<f32>(0.3, 0.7), tap);
        outputs[id.x][8u + tap * 2u] = bitcast<u32>(uv.x);
        outputs[id.x][9u + tap * 2u] = bitcast<u32>(uv.y);
    }
}
"#;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::DX12,
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        display: None,
        backend_options: wgpu::BackendOptions::default(),
    });
    let Ok(adapter) = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
    else {
        assert!(
            std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
            "required physical adapter missing"
        );
        eprintln!("skipping footprint GPU oracle: no adapter");
        return None;
    };
    eprintln!("footprint GPU: {:?}", adapter.get_info());
    Some(block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device"))
}

fn close(got: f32, expected: f32, context: &str) {
    assert!(
        got.is_finite() && (got - expected).abs() <= 2.0e-6 * expected.abs().max(1.0),
        "{context}: {got} != {expected}"
    );
}

#[test]
fn shipping_footprint_matches_ray_differential_and_anisotropic_taps_on_gpu() {
    let cases = cases();
    let source = format!("{FOOTPRINT}\n{PROBE}");
    validate(&source);
    let Some((device, queue)) = device() else {
        return;
    };
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("shipping material footprint"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let input_bytes: Vec<u8> = cases
        .iter()
        .flat_map(|c| {
            [
                c.dimensions[0],
                c.dimensions[1],
                c.cap,
                c.scalar.to_bits(),
                c.gradients[0].to_bits(),
                c.gradients[1].to_bits(),
                c.gradients[2].to_bits(),
                c.gradients[3].to_bits(),
            ]
        })
        .flat_map(u32::to_le_bytes)
        .collect();
    let input = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: input_bytes.len() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&input, 0, &input_bytes);
    let size = (cases.len() * 40 * 4) as u64;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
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
    rx.recv().unwrap().expect("readback");
    let data = readback
        .slice(..)
        .get_mapped_range()
        .expect("mapped footprint output");
    let words: Vec<u32> = data
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    for (index, case) in cases.iter().enumerate() {
        let row = &words[index * 40..(index + 1) * 40];
        assert_eq!(row[0], u32::from(case.valid), "case {index}: {case:?}");
        assert!(f32::from_bits(row[5]).is_finite() && f32::from_bits(row[5]) > 1.0e30);
        assert!(f32::from_bits(row[7]).is_finite() && f32::from_bits(row[7]) > 1.0e30);
        if !case.valid {
            assert_eq!(row[4], 0, "invalid plan must have no taps");
            continue;
        }
        let rd = RayDifferential::new(
            [case.gradients[0], case.gradients[1]],
            [case.gradients[2], case.gradients[3]],
        );
        let (lod, axis, uvs) = if case.cap == 1 {
            (
                (case.scalar * case.dimensions[0].max(case.dimensions[1]) as f32)
                    .max(1.0)
                    .log2(),
                [0.0; 2],
                vec![[0.3, 0.7]],
            )
        } else {
            let mut mip = rd.anisotropic_mip(
                case.dimensions[0],
                case.dimensions[1],
                128.0,
                case.cap as f32,
            );
            let mut axis = rd.major_axis_uv(case.dimensions[0], case.dimensions[1]);
            // The existing CPU golden squares f32 lengths. For deliberately
            // extreme probes use the same geometric contract in f64 so CPU
            // underflow/overflow does not become the expected GPU behaviour.
            let scale = case.gradients.iter().fold(0.0f32, |a, v| a.max(v.abs()))
                * case.dimensions[0].max(case.dimensions[1]) as f32;
            if scale != 0.0 && !(1.0e-18..=1.0e19).contains(&scale) {
                let length = |x: f32, y: f32| {
                    let x = f64::from(x) * f64::from(case.dimensions[0]);
                    let y = f64::from(y) * f64::from(case.dimensions[1]);
                    (x * x + y * y).sqrt()
                };
                let x = length(case.gradients[0], case.gradients[1]);
                let y = length(case.gradients[2], case.gradients[3]);
                let major = x.max(y).max(1.0);
                let minor = x.min(y).max(1.0);
                mip.anisotropy = (major / minor).clamp(1.0, f64::from(case.cap)) as f32;
                mip.lod = (major / f64::from(mip.anisotropy)).max(1.0).log2() as f32;
                axis = if x >= y {
                    [case.gradients[0], case.gradients[1]]
                } else {
                    [case.gradients[2], case.gradients[3]]
                };
            }
            let taps = anisotropic_taps([0.3, 0.7], axis, &mip);
            (mip.lod, axis, taps.uvs().to_vec())
        };
        close(f32::from_bits(row[1]), lod, &format!("case {index} lod"));
        assert_eq!(row[4] as usize, uvs.len(), "case {index} tap count");
        for component in 0..2 {
            close(
                f32::from_bits(row[2 + component]),
                axis[component],
                "major axis",
            );
        }
        for (tap, uv) in uvs.iter().enumerate() {
            for component in 0..2 {
                close(
                    f32::from_bits(row[8 + tap * 2 + component]),
                    uv[component],
                    "tap position",
                );
            }
        }
    }
    eprintln!(
        "{} physical-GPU footprint cases matched the CPU contract",
        cases.len()
    );
}

#[test]
fn portable_gradient_entries_average_real_taps_and_reject_partial_layer_residency() {
    let Some((device, queue)) = device() else {
        return;
    };
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("shipping material gradient atlas sampling"),
        source: wgpu::ShaderSource::Wgsl(linked_sampler(false, false).into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let storage = |words: &[u32]| {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (words.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bytes: Vec<u8> = words.iter().copied().flat_map(u32::to_le_bytes).collect();
        queue.write_buffer(&buffer, 0, &bytes);
        buffer
    };
    let row = |cap, id, width, generation| {
        [
            0u32,
            generation,
            0,
            0,
            id,
            width,
            16,
            16,
            112,
            0,
            32.0f32.to_bits(),
            cap,
        ]
    };
    let mut rows: Vec<u32> = [
        row(1, 0xfffffffe, 16, 1),
        row(8, 0xfffffffe, 16, 1),
        row(8, 7, 32, 1),
        row(8, 0xfffffffe, 16, 0),
    ]
    .into_iter()
    .flatten()
    .collect();
    for cap in [3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16] {
        rows.extend(row(cap, 0xfffffffe, 16, 1));
    }
    let numerical_start = rows.len() / 12;
    let semantics = [0, 1, 13, 20, 22, 33, 38, 2, 3, 7, 11, 14, 24];
    for semantic in semantics {
        for cap in [1, 8] {
            let mut entry = row(cap, 8, 16, 1);
            entry[2] = semantic;
            rows.extend(entry);
        }
    }
    let opaque_case_count = rows.len() / 12;
    for cap in [1, 8] {
        rows.extend(row(cap, 9, 16, 1));
    }
    let case_count = rows.len() / 12;
    let input = storage(&rows);
    // Only page (1,0) is resident for texture 7. Its centre tap is valid;
    // some directional taps cross into missing page (0,0).
    // Texture 8 has a striped base mip and a black coarse mip, so LOD 0.5
    // mixes white/black independently of the spatial bilinear check.
    let table = storage(&[
        7,
        0,
        1 << 16,
        0,
        8,
        0,
        0,
        0,
        8,
        1 << 24,
        0,
        1,
        9,
        0,
        0,
        2,
        9,
        1 << 24,
        0,
        3,
    ]);
    let config = storage(&[1, 5, 16, 16, 1, 4, 0, 1]);
    let atlas = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 4,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let pixels: Vec<u8> = (0..1024)
        .flat_map(|i| {
            let value = if (i / 256) % 2 == 0 && (i % 16 == 7 || i % 16 == 8) {
                255
            } else {
                0
            };
            let alpha = if i < 512 { 255 } else { value };
            [value, value, value, alpha]
        })
        .collect();
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &atlas,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(64),
            rows_per_image: Some(16),
        },
        atlas.size(),
    );
    let atlas_view = atlas.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    });
    let size = (case_count * 6 * 16) as u64;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let cases = device.create_bind_group(&wgpu::BindGroupDescriptor {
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
    let material = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(1),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 5,
                resource: table.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: config.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(&atlas_view),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &cases, &[]);
        pass.set_bind_group(1, &material, &[]);
        pass.dispatch_workgroups(case_count as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let mapped = readback.slice(..).get_mapped_range().unwrap();
    let values: Vec<f32> = mapped
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    for response in 0..2 {
        close(values[response * 4], 1.0, "cap1 preserves centre texel");
        close(
            values[12 + response * 4],
            0.5370987,
            "cap8 returns encoded quarter-white after averaging eight linear taps",
        );
    }
    assert_eq!(
        &values[28..32],
        &[-1.0; 4],
        "partial residency must invalidate the whole layer"
    );
    assert_eq!(
        &values[32..36],
        &[0.0, 0.0, 0.0, 1.0],
        "centre is resident, rejection comes from off-centre taps"
    );
    assert_eq!(
        &values[36..40],
        &[1.0; 4],
        "invalid ordinary row keeps semantic fallback"
    );
    assert_eq!(&values[40..44], &[-1.0; 4], "invalid layer fails closed");
    for index in 4..opaque_case_count {
        for response in 0..2 {
            let base = index * 12 + response * 4;
            assert_eq!(
                values[base + 3],
                1.0,
                "all-opaque texels remain opaque with non-power-of-two tap count, row {index}"
            );
            assert!(
                values[base..base + 4]
                    .iter()
                    .all(|value| (0.0..=1.0).contains(value)),
                "the mean must remain in the validated texel convex hull, row {index}"
            );
        }
    }
    let extra_start = case_count * 12;
    for (semantic_index, semantic) in semantics.into_iter().enumerate() {
        for (cap_index, cap) in [1, 8].into_iter().enumerate() {
            let index = numerical_start + semantic_index * 2 + cap_index;
            let extra = extra_start + index * 12;
            for stage in 0..2 {
                for lane in 0..3 {
                    // Encoded-space mixing would fold 0.5 to about 0.214.
                    close(
                        values[extra + stage * 4 + lane],
                        0.5,
                        &format!("semantic {semantic}, cap {cap}, stage {stage}: linear black/white mean after fold"),
                    );
                }
                assert_eq!(values[extra + stage * 4 + 3], 1.0, "alpha stays linear");
            }
            // The first mip contributes 1/4 white over eight directional taps.
            // cap1's scalar LOD is one and therefore reads the black coarse mip.
            let expected = if cap == 1 { 0.0 } else { 0.25 };
            for lane in 0..3 {
                close(
                    values[extra + 8 + lane],
                    expected,
                    "directional mean after fold",
                );
            }
        }
    }
    for (cap_index, cap) in [1, 8].into_iter().enumerate() {
        let index = opaque_case_count + cap_index;
        let extra = extra_start + index * 12;
        for stage in 0..3 {
            let expected = if stage < 2 {
                0.5
            } else if cap == 1 {
                0.0
            } else {
                0.25
            };
            for lane in 0..4 {
                close(
                    values[extra + stage * 4 + lane],
                    expected,
                    "RGB and alpha mix in linear light",
                );
            }
        }
        for response in 0..2 {
            assert!(
                values[index * 12 + response * 4..index * 12 + response * 4 + 4]
                    .iter()
                    .all(|value| (0.0..=1.0).contains(value)),
                "fractional-alpha mean stays bounded"
            );
        }
    }
}
