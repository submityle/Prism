//! Bevy-free component parity for the shipping material VT sampling consumer.
//!
//! The wrapper only supplies rows and observes production sampling/folding. Its
//! layouts cover reachable resources, NOT the renderer's complete material
//! group, publication lifecycle, completion/reclaim, or native full-frame path.
//! No shader algorithm is copied, extracted, or rewritten here.
//!
//! Revision is not an input to `sample_texture_slot`. A revision miss below
//! means the caller withheld a row (generation zero); it does NOT prove that
//! either the shader or the production publisher detects stale revisions.
//! Portable rows are normalized source-backed atlas tiles, not the bindless
//! page-table route: their physical sample is level zero regardless of LOD.
//!
//! The link/layout gate always runs without a device. GPU tests may skip on
//! CPU-only CI; PRISM_REQUIRE_GPU=1 makes a missing hardware adapter fatal.
//! Bindless is an explicitly reported optional capability, never emulated.

mod wesl_support;

use bytemuck::{Pod, Zeroable};
use futures_lite::future::block_on;
use prism_render_material::GpuMaterialTexture;
use prism_render_shading::{
    fold_material_texel, gi::specular_aa::normal_variance::SEMANTIC_NORMAL_VARIANCE,
    sampled_material_defaults, MaterialModulationParams, SEMANTIC_NORMAL,
};
use std::{collections::BTreeSet, num::NonZeroU32};
use wesl::Mangler;
use wgpu::{naga, util::DeviceExt};

const ROWS: usize = 6;
const GUARD: [f32; 4] = [-12345.0; 4];
const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
// Linear Rgba8Unorm alpha is already projected normal variance (sigma^2),
// not perceptual roughness, GGX alpha, or a value to rescale by normal_scale.
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 128.0 / 255.0];
const YELLOW: [f32; 4] = [1.0, 1.0, 0.0, 1.0];
const WHITE: [f32; 4] = [1.0; 4];
const FLAT: [f32; 4] = [0.5, 0.5, 1.0, 1.0];
const FLAT_VARIANCE: [f32; 4] = [0.5, 0.5, 1.0, 0.0];
// enabled, entries, page, tile, tiles/row, layers, gutter, coarsest mip.
// The three sorted entries map texture 7's mip 0/1 to different atlas layers;
// texture 8 deliberately names the first out-of-range physical slot.
const CONFIG: [u32; 8] = [1, 3, 2, 4, 1, 2, 1, 1];
const PAGES: [u32; 12] = [7, 0, 0, 0, 7, 1 << 24, 0, 1, 8, 0, 0, 2];

const PROBE: &str = r#"
import prism_render_material::shaders::material::{PrismMaterialTexture, PrismSurfaceParameters};
import prism_render_material::shaders::material_sample::{
    sample_texture_slot, sampled_material_defaults, fold_material_texel,
};
@if(MATERIAL_BINDLESS) enable wgpu_binding_array;

struct SampleCase {
    record: PrismMaterialTexture,
    uv: vec2<f32>,
    lod: f32,
    pad: f32,
}
@group(0) @binding(0) var<storage, read> cases: array<SampleCase>;
@group(0) @binding(1) var<storage, read_write> output: array<vec4<f32>>;

@compute @workgroup_size(64)
fn material_vt_parity(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&cases) { return; }
    let c = cases[id.x];
    let texel = sample_texture_slot(c.record, c.uv, c.lod);
    var p: PrismSurfaceParameters;
    p.base_color = vec4<f32>(0.25, 0.5, 0.75, 0.625);
    p.emission_color = vec4<f32>(2.0, 0.5, 0.125, 0.0);
    p.base_metalness = 0.375;
    p.specular_roughness = 0.625;
    p.ambient_occlusion = 0.875;
    p.coat_weight = 0.75;
    p.coat_roughness = 0.25;
    let s = fold_material_texel(c.record, texel, 0.5, sampled_material_defaults(p));
    let base = id.x * 6u;
    output[base] = texel;
    output[base + 1u] = vec4<f32>(s.base_color, s.base_alpha);
    output[base + 2u] = vec4<f32>(s.emissive, s.metallic);
    output[base + 3u] = vec4<f32>(s.perceptual_roughness, s.occlusion, s.clearcoat, s.clearcoat_roughness);
    output[base + 4u] = vec4<f32>(s.normal_tangent, s.offline_normal_variance);
    output[base + 5u] = vec4<f32>(s.clearcoat_normal_tangent,
        select(0.0, 1.0, s.has_normal_map) + select(0.0, 2.0, s.has_clearcoat_normal));
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SampleCase {
    record: GpuMaterialTexture,
    uv: [f32; 2],
    lod: f32,
    pad: f32,
}

struct Case {
    name: &'static str,
    input: SampleCase,
    texel: [f32; 4],
}

fn case(
    name: &'static str,
    record: GpuMaterialTexture,
    uv: [f32; 2],
    lod: f32,
    texel: [f32; 4],
) -> Case {
    Case {
        name,
        input: SampleCase {
            record,
            uv,
            lod,
            pad: 0.0,
        },
        texel,
    }
}

fn portable(slot: u32) -> GpuMaterialTexture {
    GpuMaterialTexture::with_portable_atlas(slot, 3, 0, 0, 2, 2, 2)
}

fn virtual_row(texture: u32) -> GpuMaterialTexture {
    GpuMaterialTexture::with_virtual_texture(0, 3, 0, 0, texture, 4, 4, 2)
}

fn semantic_fallback(semantic: u32) -> [f32; 4] {
    match semantic {
        3 | 7 => FLAT,
        11 => FLAT_VARIANCE,
        _ => WHITE,
    }
}

fn expected(c: &Case) -> [[f32; 4]; ROWS] {
    let p = MaterialModulationParams {
        base_color: [0.25, 0.5, 0.75, 0.625],
        emissive: [2.0, 0.5, 0.125],
        metallic: 0.375,
        perceptual_roughness: 0.625,
        ambient_occlusion: 0.875,
        normal_scale: 0.5,
        clearcoat: 0.75,
        clearcoat_roughness: 0.25,
        ..MaterialModulationParams::default()
    };
    let s = fold_material_texel(
        c.input.record.semantic,
        c.texel,
        p.normal_scale,
        sampled_material_defaults(&p),
    );
    [
        c.texel,
        [
            s.base_color[0],
            s.base_color[1],
            s.base_color[2],
            s.base_alpha,
        ],
        [s.emissive[0], s.emissive[1], s.emissive[2], s.metallic],
        [
            s.perceptual_roughness,
            s.occlusion,
            s.clearcoat,
            s.clearcoat_roughness,
        ],
        [
            s.normal_tangent[0],
            s.normal_tangent[1],
            s.normal_tangent[2],
            s.offline_normal_variance,
        ],
        [
            s.clearcoat_normal_tangent[0],
            s.clearcoat_normal_tangent[1],
            s.clearcoat_normal_tangent[2],
            f32::from(u8::from(s.has_normal_map) + 2 * u8::from(s.has_clearcoat_normal)),
        ],
    ]
}

fn linked(bindless: bool) -> String {
    wesl_support::compile(PROBE, "probe::material_vt_parity", bindless)
}

#[test]
fn normal_variance_expected_preserves_linear_sigma_squared() {
    let rows = [SEMANTIC_NORMAL, SEMANTIC_NORMAL_VARIANCE].map(|semantic| {
        expected(&case(
            "same RGB and alpha, different normal semantic",
            GpuMaterialTexture::non_virtual(1, 3, semantic, 1),
            [0.25; 2],
            0.0,
            BLUE,
        ))
    });
    // Pin units independently of the shared CPU/GPU oracle: the 0.5 normal
    // scale must not halve/square alpha or bake it into roughness at the fold.
    assert_eq!(rows[1][0][3], 128.0 / 255.0);
    assert_eq!(rows[1][4][3], 128.0 / 255.0);
    assert_eq!(rows[0][4][3], 0.0);
    assert_eq!(&rows[0][4][..3], &rows[1][4][..3]);
    for row in rows {
        assert_eq!(row[3], [0.625, 0.875, 0.75, 0.25]);
        assert_eq!(row[5][3], 1.0);
    }
}

fn storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn material_layout(bindless: bool) -> Vec<wgpu::BindGroupLayoutEntry> {
    let texture = |binding, dimension, count| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: dimension,
            multisampled: false,
        },
        count,
    };
    let sampler = |binding, count| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count,
    };
    let mut entries = vec![
        storage(5, true),
        storage(6, true),
        texture(7, wgpu::TextureViewDimension::D2Array, None),
        sampler(8, None),
    ];
    if bindless {
        entries.extend([
            texture(3, wgpu::TextureViewDimension::D2, NonZeroU32::new(2)),
            sampler(4, NonZeroU32::new(2)),
            storage(9, true),
        ]);
    }
    entries
}

fn assert_struct(module: &naga::Module, name: &str, offsets: &[u32], size: u32) {
    let ty = module
        .types
        .iter()
        .find(|(_, ty)| ty.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("missing linked ABI type {name}"));
    let naga::TypeInner::Struct { members, span } = &ty.1.inner else {
        panic!("{name} must remain a struct");
    };
    assert_eq!(*span, size, "{name} size");
    assert_eq!(
        members.iter().map(|m| m.offset).collect::<Vec<_>>(),
        offsets,
        "{name} offsets"
    );
}

/// CPU CI gate: both feature specializations link actual modules and validate
/// the wrapper ABI against the same explicit layouts used by the GPU tests.
#[test]
fn material_vt_shader_link_layout_gate() {
    assert_eq!(size_of::<GpuMaterialTexture>(), 48);
    assert_eq!(size_of::<SampleCase>(), 64);
    assert_eq!(std::mem::offset_of!(SampleCase, uv), 48);
    assert_eq!(std::mem::offset_of!(SampleCase, lod), 56);
    assert_eq!(std::mem::offset_of!(SampleCase, pad), 60);
    for bindless in [false, true] {
        let module = wesl_support::parse_and_validate(&linked(bindless));
        assert_eq!(module.entry_points.len(), 1);
        assert_eq!(module.entry_points[0].workgroup_size, [64, 1, 1]);
        let canonical = |path: &str, item: &str| {
            wesl::EscapeMangler.mangle(&path.parse().expect("canonical module path"), item)
        };
        assert_struct(&module, "SampleCase", &[0, 48, 56, 60], 64);
        assert_struct(
            &module,
            &canonical(
                "prism_render_material::shaders::material",
                "PrismMaterialTexture",
            ),
            &[0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44],
            48,
        );
        assert_struct(
            &module,
            &canonical(
                "prism_render_material::shaders::material_virtual_texture",
                "MaterialVirtualTextureConfig",
            ),
            &[0, 4, 8, 12, 16, 20, 24, 28],
            32,
        );
        let layouts = [
            vec![storage(0, true), storage(1, false)],
            material_layout(bindless),
        ];
        let mut bindings = BTreeSet::new();
        for (_, global) in module.global_variables.iter() {
            let Some(binding) = &global.binding else {
                continue;
            };
            assert!(
                bindings.insert((binding.group, binding.binding)),
                "duplicate resource binding"
            );
            let entry = layouts
                .get(binding.group as usize)
                .and_then(|entries| {
                    entries
                        .iter()
                        .find(|entry| entry.binding == binding.binding)
                })
                .expect("linked resource belongs to the tested explicit layout");
            let mut ty = &module.types[global.ty].inner;
            if let naga::TypeInner::BindingArray { base, .. } = ty {
                assert!(bindless && entry.count == NonZeroU32::new(2));
                ty = &module.types[*base].inner;
            } else {
                assert!(entry.count.is_none());
            }
            match entry.ty {
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    ..
                } => {
                    assert_eq!(
                        global.space,
                        naga::AddressSpace::Storage {
                            access: if read_only {
                                naga::StorageAccess::LOAD
                            } else {
                                naga::StorageAccess::LOAD | naga::StorageAccess::STORE
                            },
                        }
                    );
                    match binding.binding {
                        5 | 9 if binding.group == 1 => {
                            let naga::TypeInner::Array { base, stride, .. } = ty else {
                                panic!("word table");
                            };
                            assert_eq!(*stride, 4);
                            assert!(matches!(
                                module.types[*base].inner,
                                naga::TypeInner::Scalar(naga::Scalar {
                                    kind: naga::ScalarKind::Uint,
                                    width: 4
                                })
                            ));
                        }
                        6 if binding.group == 1 => {
                            // The production consumer binds the config as eight u32 words
                            // and reconstructs the named struct in `material_vt_config()`.
                            assert!(matches!(ty, naga::TypeInner::Array { stride: 4, .. }));
                        }
                        0 if binding.group == 0 => {
                            assert!(matches!(ty, naga::TypeInner::Array { stride: 64, .. }))
                        }
                        1 if binding.group == 0 => {
                            assert!(matches!(ty, naga::TypeInner::Array { stride: 16, .. }))
                        }
                        _ => panic!("unexpected storage binding"),
                    }
                }
                wgpu::BindingType::Texture { view_dimension, .. } => assert!(matches!(ty,
                    naga::TypeInner::Image { dim: naga::ImageDimension::D2, arrayed, class: naga::ImageClass::Sampled { kind: naga::ScalarKind::Float, multi: false } }
                    if *arrayed == (view_dimension == wgpu::TextureViewDimension::D2Array))),
                wgpu::BindingType::Sampler(_) => {
                    assert!(matches!(ty, naga::TypeInner::Sampler { comparison: false }))
                }
                _ => panic!("unexpected resource type"),
            }
        }
        for required in [(0, 0), (0, 1), (1, 6), (1, 7), (1, 8)] {
            assert!(bindings.contains(&required), "missing {required:?}");
        }
        if bindless {
            for binding in [3, 4, 5, 9] {
                assert!(bindings.contains(&(1, binding)));
            }
        } else {
            assert!(!module
                .types
                .iter()
                .any(|(_, ty)| matches!(ty.inner, naga::TypeInner::BindingArray { .. })));
            for binding in [3, 4, 9] {
                assert!(!bindings.contains(&(1, binding)));
            }
        }
    }
}

fn try_device(bindless: bool) -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::DX12,
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: Default::default(),
        display: None,
        backend_options: Default::default(),
    });
    let adapter = match block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
    {
        Ok(adapter) => adapter,
        Err(error) => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "PRISM_REQUIRE_GPU set: no hardware adapter: {error}"
            );
            eprintln!("SKIP material VT GPU parity (bindless={bindless}): no adapter: {error}");
            return None;
        }
    };
    let info = adapter.get_info();
    if info.device_type == wgpu::DeviceType::Cpu {
        assert!(
            std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
            "PRISM_REQUIRE_GPU set: software adapter is not hardware parity: {info:?}"
        );
        eprintln!("SKIP material VT GPU parity: software adapter {info:?}");
        return None;
    }
    let features = wgpu::Features::TEXTURE_BINDING_ARRAY
        | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING;
    let mut limits = wgpu::Limits::default();
    if bindless {
        let available = adapter.limits();
        if !adapter.features().contains(features)
            || available.max_binding_array_elements_per_shader_stage < 4
            || available.max_binding_array_sampler_elements_per_shader_stage < 4
        {
            eprintln!("SKIP optional bindless material VT GPU parity: unsupported features/array limits on {info:?}; portable test remains mandatory under PRISM_REQUIRE_GPU");
            return None;
        }
        limits.max_binding_array_elements_per_shader_stage = 4;
        limits.max_binding_array_sampler_elements_per_shader_stage = 4;
    }
    eprintln!("material VT hardware parity: bindless={bindless}, {info:?}");
    Some(
        block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: if bindless {
                features
            } else {
                wgpu::Features::empty()
            },
            required_limits: limits,
            ..Default::default()
        }))
        .expect("hardware adapter exists: device creation must succeed"),
    )
}

struct Harness {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    cases_layout: wgpu::BindGroupLayout,
    material_group: wgpu::BindGroup,
    config: wgpu::Buffer,
    generations: wgpu::Buffer,
}

impl Harness {
    fn new(device: wgpu::Device, queue: wgpu::Queue, wgsl: String, bindless: bool) -> Self {
        let buffer = |label, words: &[u32]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(words),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            })
        };
        let pages = buffer("VT sorted page table", &PAGES);
        let config = buffer("VT config", &CONFIG);
        let generations = buffer("VT heap generations", &[3, 3]);
        let texture = |label, width, height, layers, bytes: &[u8]| {
            device.create_texture_with_data(
                &queue,
                &wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: layers,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                bytes,
            )
        };
        // Test-owned texels, not a second implementation of page resolution or
        // atlas address math. Layer 0 has four quadrants with extended gutters;
        // layer 1 is solid green, so wrong physical-layer/coarse selection fails.
        let mut pixels = Vec::new();
        for y in 0..4 {
            for x in 0..4 {
                pixels.extend_from_slice(match (x < 2, y < 2) {
                    (true, true) => &[255, 0, 0, 255],
                    (false, true) => &[0, 0, 255, 128],
                    (true, false) => &[255, 255, 0, 255],
                    (false, false) => &[255, 255, 255, 255],
                });
            }
        }
        for _ in 0..16 {
            pixels.extend_from_slice(&[0, 255, 0, 255]);
        }
        let atlas = texture("VT physical atlas", 4, 4, 2, &pixels).create_view(
            &wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            },
        );
        let white = texture("VT authored-factor fallback", 1, 1, 1, &[255; 4])
            .create_view(&Default::default());
        let blue = texture("VT ordinary direct image", 1, 1, 1, &[0, 0, 255, 128])
            .create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("VT nearest clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let cases_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("VT test wrapper layout"),
            entries: &[storage(0, true), storage(1, false)],
        });
        let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("VT reachable production-resource layout (not full material layout)"),
            entries: &material_layout(bindless),
        });
        let views = [&white, &blue];
        let samplers = [&sampler, &sampler];
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 5,
                resource: pages.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: config.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(&atlas),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ];
        if bindless {
            entries.extend([
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureViewArray(&views),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::SamplerArray(&samplers),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: generations.as_entire_binding(),
                },
            ]);
        }
        let material_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("VT test-owned resources"),
            layout: &material_layout,
            entries: &entries,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("linked shipping VT sampling/folding"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("VT component pipeline"),
            bind_group_layouts: &[Some(&cases_layout), Some(&material_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("VT parity dispatch"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("material_vt_parity"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            device,
            queue,
            pipeline,
            cases_layout,
            material_group,
            config,
            generations,
        }
    }

    fn run(&self, label: &str, config: [u32; 8], generations: [u32; 2], cases: &[Case]) {
        assert!(!cases.is_empty());
        self.queue
            .write_buffer(&self.config, 0, bytemuck::cast_slice(&config));
        self.queue
            .write_buffer(&self.generations, 0, bytemuck::cast_slice(&generations));
        let inputs: Vec<_> = cases.iter().map(|c| c.input).collect();
        let input = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(&inputs),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let initial = vec![GUARD; cases.len() * ROWS + 1];
        let output = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("VT parity output plus over-dispatch guard"),
                contents: bytemuck::cast_slice(&initial),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("VT parity readback"),
            size: output.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("VT parity cases"),
            layout: &self.cases_layout,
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
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.set_bind_group(1, &self.material_group, &[]);
            pass.dispatch_workgroups((cases.len() as u32).div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, output.size());
        self.queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("GPU poll");
        rx.recv()
            .expect("readback callback")
            .expect("readback mapping");
        let mapped = slice.get_mapped_range().expect("mapped GPU results");
        let floats: Vec<_> = mapped
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("f32 bytes")))
            .collect();
        for (index, c) in cases.iter().enumerate() {
            for (row, want) in expected(c).iter().enumerate() {
                for channel in 0..4 {
                    let got = floats[(index * ROWS + row) * 4 + channel];
                    assert!(got.is_finite() && (got - want[channel]).abs() <= 2e-5,
                        "{label}: case {index} {} row {row} channel {channel}: got {got}, expected {} (uv={:?}, lod={})",
                        c.name, want[channel], c.input.uv, c.input.lod);
                }
            }
        }
        assert_eq!(
            &floats[cases.len() * ROWS * 4..],
            &GUARD,
            "over-dispatch must not write guard"
        );
        drop(mapped);
        readback.unmap();
        eprintln!(
            "PASS material VT {label}: {} hardware samples + authored folds",
            cases.len()
        );
    }
}

#[test]
fn portable_material_vt_sampling_gpu_parity() {
    let wgsl = linked(false);
    wesl_support::parse_and_validate(&wgsl);
    let Some((device, queue)) = try_device(false) else {
        return;
    };
    let harness = Harness::new(device, queue, wgsl, false);
    let mut cases = vec![
        case(
            "resident source-backed row",
            portable(0),
            [0.25, 0.25],
            0.0,
            RED,
        ),
        case(
            "different texel and alpha",
            portable(0),
            [0.75, 0.25],
            0.0,
            BLUE,
        ),
        case(
            "different source row",
            portable(0),
            [0.25, 0.75],
            0.0,
            YELLOW,
        ),
        case(
            "upper image edge/gutter",
            portable(0),
            [1.0, 1.0],
            0.0,
            WHITE,
        ),
        case("negative UV clamp", portable(0), [-1.0, -1.0], 0.0, RED),
        case("upper UV clamp", portable(0), [2.0, 0.25], 0.0, BLUE),
        case(
            "second physical layer",
            portable(1),
            [0.25, 0.25],
            0.0,
            GREEN,
        ),
        case("unresident slot", portable(2), [0.25, 0.25], 0.0, WHITE),
        case(
            "non-VT no direct heap",
            GpuMaterialTexture::non_virtual(0, 3, 0, 0),
            [0.25; 2],
            0.0,
            WHITE,
        ),
    ];
    let mut partial = portable(0);
    partial.virtual_texture_width = 1;
    partial.virtual_texture_height = 1;
    cases.push(case(
        "source smaller than page scales UV",
        partial,
        [0.75; 2],
        0.0,
        RED,
    ));
    for semantic in [SEMANTIC_NORMAL, SEMANTIC_NORMAL_VARIANCE] {
        let mut row = portable(0);
        row.semantic = semantic;
        for lod in [-2.0, 0.0, 0.999, 1.0, 2.0, 31.0] {
            cases.push(case(
                "portable normal RGB/variance alpha stays at physical level zero",
                row,
                [0.75, 0.25],
                lod,
                BLUE,
            ));
        }
        row.index = 1;
        cases.push(case(
            "portable normal RGB/variance alpha selects second physical layer",
            row,
            [0.25; 2],
            0.0,
            GREEN,
        ));
    }
    for (lod, vt_texel) in [(-2.0, WHITE), (0.999, GREEN), (1.0, GREEN), (2.0, WHITE), (31.0, WHITE)] {
        cases.push(case(
            "portable normalized tile has no mip selection",
            portable(0),
            [0.25; 2],
            lod,
            RED,
        ));
        cases.push(case(
            "ordinary VT uses its nearest virtual mip, independently of portable tiles",
            virtual_row(7),
            [0.25; 2],
            lod,
            vt_texel,
        ));
    }
    for semantic in [0, 1, 2, 3, 4, 5, 6, 7, 11] {
        let mut withheld = portable(0);
        withheld.semantic = semantic;
        withheld.generation = 0;
        cases.push(case(
            "revision miss: caller withheld row, not shader revision validation",
            withheld,
            [0.25; 2],
            0.0,
            semantic_fallback(semantic),
        ));
    }
    harness.run(
        "portable valid/source edge/withheld-row",
        CONFIG,
        [3, 3],
        &cases,
    );

    // These are adversarial inputs to the SHIPPING validation. No wrapper
    // prevalidation masks a shader regression. Every bad geometry also tests
    // normal-variance's neutral alpha=0 instead of the legacy alpha=1 normal.
    let mut invalid_rows = Vec::new();
    for (name, field, value) in [
        ("zero source width", 0, 0),
        ("zero source height", 1, 0),
        ("source width exceeds page", 0, 3),
        ("source height exceeds page", 1, 3),
        ("zero row page", 2, 0),
        ("page-size mismatch", 2, 4),
        ("slot at capacity", 3, 2),
        ("slot max", 3, u32::MAX),
    ] {
        for semantic in [0, 11] {
            let mut row = portable(0);
            row.semantic = semantic;
            match field {
                0 => row.virtual_texture_width = value,
                1 => row.virtual_texture_height = value,
                2 => row.virtual_texture_page_size = value,
                3 => row.index = value,
                _ => unreachable!(),
            }
            invalid_rows.push(case(name, row, [0.25; 2], 0.0, semantic_fallback(semantic)));
        }
    }
    harness.run(
        "portable invalid source rows",
        CONFIG,
        [3, 3],
        &invalid_rows,
    );
    for (name, word, value) in [
        ("disabled", 0, 0),
        ("zero config page", 2, 0),
        ("zero tile extent", 3, 0),
        ("zero tiles per row", 4, 0),
        ("zero atlas layers", 5, 0),
        ("overflow tile grid", 4, 65536),
        ("overflow atlas extent", 3, 1 << 31),
        ("overflow atlas capacity", 5, u32::MAX),
        ("gutter exceeds tile", 6, 2),
        ("gutter max", 6, u32::MAX),
        ("content does not fit guttered tile", 3, 3),
        ("actual atlas extent mismatch", 3, 5),
        ("actual atlas layer mismatch", 5, 3),
    ] {
        let mut config = CONFIG;
        config[word] = value;
        // A two-tile row isolates the extent/capacity overflow inputs from
        // overflowing the tile-grid square itself.
        if name == "overflow atlas extent" || name == "overflow atlas capacity" {
            config[4] = 2;
        }
        let cases: Vec<_> = [0, 11]
            .map(|semantic| {
                let mut row = portable(0);
                row.semantic = semantic;
                case(name, row, [0.25; 2], 0.0, semantic_fallback(semantic))
            })
            .into_iter()
            .collect();
        harness.run(name, config, [3, 3], &cases);
    }
    // Prove invalid-config batches did not accidentally leave the atlas path
    // disabled or turn all positive assertions into fallback assertions.
    harness.run(
        "portable valid after rejected configurations",
        CONFIG,
        [3, 3],
        &[
            case(
                "republished source-backed row",
                portable(1),
                [0.25; 2],
                0.0,
                GREEN,
            ),
            case(
                "republished normal variance source-backed row",
                GpuMaterialTexture {
                    semantic: SEMANTIC_NORMAL_VARIANCE,
                    ..portable(0)
                },
                [0.75, 0.25],
                0.0,
                BLUE,
            ),
        ],
    );
}

#[test]
fn bindless_material_vt_sampling_gpu_parity_when_supported() {
    let wgsl = linked(true);
    wesl_support::parse_and_validate(&wgsl);
    let Some((device, queue)) = try_device(true) else {
        return;
    };
    let harness = Harness::new(device, queue, wgsl, true);
    let mut cases = vec![
        case("exact resident page", virtual_row(7), [0.125; 2], 0.0, RED),
        case(
            "exact page different texel",
            virtual_row(7),
            [0.375, 0.125],
            0.0,
            BLUE,
        ),
        case(
            "fine page absent, coarse parent resident",
            virtual_row(7),
            [0.75, 0.25],
            0.0,
            GREEN,
        ),
        case(
            "immediately below page boundary",
            virtual_row(7),
            [0.5 - 1.0 / 65536.0, 0.125],
            0.0,
            BLUE,
        ),
        case(
            "exact page boundary selects next page/parent",
            virtual_row(7),
            [0.5, 0.125],
            0.0,
            GREEN,
        ),
        case(
            "image edge not phantom page",
            virtual_row(7),
            [1.0; 2],
            0.0,
            GREEN,
        ),
        case(
            "negative UV clamped before page lookup",
            virtual_row(7),
            [-1.0; 2],
            0.0,
            RED,
        ),
        case(
            "negative LOD clamps to base",
            virtual_row(7),
            [0.125; 2],
            -2.0,
            RED,
        ),
        case(
            "below mip boundary",
            virtual_row(7),
            [0.125; 2],
            1.0 - 1.0 / 65536.0,
            RED,
        ),
        case("exact mip boundary", virtual_row(7), [0.125; 2], 1.0, GREEN),
        case(
            "below missing mip boundary",
            virtual_row(7),
            [0.125; 2],
            2.0 - 1.0 / 65536.0,
            GREEN,
        ),
        case(
            "LOD miss does not sample finer resident page",
            virtual_row(7),
            [0.125; 2],
            2.0,
            WHITE,
        ),
        case(
            "large finite LOD missing tail",
            virtual_row(7),
            [0.125; 2],
            31.0,
            WHITE,
        ),
        case(
            "missing texture uses authored-factor identity image",
            virtual_row(9),
            [0.125; 2],
            0.0,
            WHITE,
        ),
        case(
            "page slot outside configured capacity",
            virtual_row(8),
            [0.125; 2],
            0.0,
            WHITE,
        ),
        case(
            "non-VT direct image unchanged",
            GpuMaterialTexture::non_virtual(1, 3, 0, 1),
            [0.25; 2],
            0.0,
            BLUE,
        ),
    ];
    let mut direct_miss = virtual_row(9);
    direct_miss.index = 1;
    direct_miss.sampler_index = 1;
    cases.push(case(
        "VT miss uses authored direct image, not always white",
        direct_miss,
        [0.25; 2],
        0.0,
        BLUE,
    ));
    for semantic in [SEMANTIC_NORMAL, SEMANTIC_NORMAL_VARIANCE] {
        cases.push(case(
            "direct normal RGB/variance alpha",
            GpuMaterialTexture::non_virtual(1, 3, semantic, 1),
            [0.25; 2],
            0.0,
            BLUE,
        ));
        let mut row = virtual_row(7);
        row.semantic = semantic;
        for (name, uv, lod, texel) in [
            (
                "VT exact page normal RGB/variance alpha",
                [0.375, 0.125],
                0.0,
                BLUE,
            ),
            (
                "VT coarse parent normal RGB/variance alpha",
                [0.75, 0.25],
                0.0,
                GREEN,
            ),
            (
                "VT explicit mip normal RGB/variance alpha",
                [0.125; 2],
                1.0,
                GREEN,
            ),
        ] {
            cases.push(case(name, row, uv, lod, texel));
        }
        let mut miss = direct_miss;
        miss.semantic = semantic;
        cases.push(case(
            "VT absent texture falls back to direct normal RGB/variance alpha",
            miss,
            [0.25; 2],
            0.0,
            BLUE,
        ));
        row.index = 1;
        row.sampler_index = 1;
        cases.push(case(
            "VT absent mip falls back to direct normal RGB/variance alpha",
            row,
            [0.125; 2],
            2.0,
            BLUE,
        ));
    }
    for semantic in [0, 1, 2, 3, 4, 5, 6, 7, 11] {
        for (name, index, generation, sampler_index) in [
            ("unpublished row", 0, 0, 0),
            ("stale texture generation", 0, 2, 0),
            ("texture index out of bounds", u32::MAX, 3, 0),
            ("sampler index out of bounds", 0, 3, u32::MAX),
        ] {
            let mut row = virtual_row(7);
            row.index = index;
            row.generation = generation;
            row.sampler_index = sampler_index;
            row.semantic = semantic;
            cases.push(case(
                name,
                row,
                [0.125; 2],
                0.0,
                semantic_fallback(semantic),
            ));
        }
    }
    harness.run(
        "bindless pages/mips/direct/generation",
        CONFIG,
        [3, 3],
        &cases,
    );
    let mut stale_sampler = virtual_row(7);
    stale_sampler.sampler_index = 1;
    stale_sampler.semantic = 11;
    harness.run(
        "bindless sampler generation mismatch",
        CONFIG,
        [3, 4],
        &[case(
            "stale sampler rejected before atlas hit",
            stale_sampler,
            [0.125; 2],
            0.0,
            FLAT_VARIANCE,
        )],
    );
    for (name, word, value) in [
        ("disabled VT direct fallback", 0, 0),
        ("empty page-table publication", 1, 0),
        ("invalid gutter direct fallback", 6, u32::MAX),
        ("actual atlas extent direct fallback", 3, 5),
        ("actual atlas layers direct fallback", 5, 3),
    ] {
        let mut config = CONFIG;
        config[word] = value;
        let mut cases = vec![case(
            "authored factors survive VT unavailability",
            virtual_row(7),
            [0.125; 2],
            0.0,
            WHITE,
        )];
        for semantic in [SEMANTIC_NORMAL, SEMANTIC_NORMAL_VARIANCE] {
            let mut row = virtual_row(7);
            row.index = 1;
            row.sampler_index = 1;
            row.semantic = semantic;
            cases.push(case(
                "normal RGB/variance alpha survives VT unavailability via direct image",
                row,
                [0.125; 2],
                0.0,
                BLUE,
            ));
        }
        harness.run(name, config, [3, 3], &cases);
    }
    let mut oversized = CONFIG;
    oversized[1] = u32::MAX;
    harness.run(
        "entry count clipped to actual page-table buffer",
        oversized,
        [3, 3],
        &[
            case(
                "clipped table still resolves exact hit",
                virtual_row(7),
                [0.125; 2],
                0.0,
                RED,
            ),
            case(
                "clipped table absent key stays miss",
                virtual_row(9),
                [0.125; 2],
                0.0,
                WHITE,
            ),
        ],
    );
}
