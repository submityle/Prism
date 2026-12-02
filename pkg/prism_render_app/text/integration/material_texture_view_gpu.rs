//! Shipping image preparation and canonical material sampling on physical Metal.
//! This uses one image binding, not a bindless descriptor-array hardware test.
#![expect(
    clippy::print_stderr,
    reason = "record adapter evidence and explicit skips"
)]

use std::{borrow::Cow, sync::atomic::AtomicBool};

use prism_asset::{AssetId, AssetIndex};
use prism_image::{
    AlphaCoveragePolicy, Image, ImageMipChain, ImageMipLevel, MipGenerationSettings,
    TextureSemantic,
};
use prism_render_app::{GpuImage, GpuPrepareBudget, PrepareContext, RenderAsset};
use prism_render_driver::{
    self as rhi, Adapter, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, BufferBindingType, BufferDescriptor,
    BufferUsages, CommandEncoder, ComputeCommand, ComputePipelineDescriptor, Extent3d,
    PipelineLayoutDescriptor, RenderDevice, RenderQueue, SamplerDescriptor, ShaderModuleDescriptor,
    ShaderSource, ShaderStages, TextureFormat,
};
use prism_render_driver_wgpu::{
    require_hardware_gpu, AdapterEvidence, WgpuAdapter, WgpuDevice, WgpuInstance, WgpuQueue,
};
use prism_render_material::{GpuMaterialTexture, MaterialSamplerPolicy};

const COLOR_SEMANTICS: [u32; 7] = [0, 1, 13, 20, 22, 33, 38];
const LINEAR: u32 = MaterialSamplerPolicy::LINEAR_FILTER_MASK;
const MATERIAL: &str = include_str!("../../../prism_render_material/src/shaders/material.wesl");
const SAMPLE: &str =
    include_str!("../../../prism_render_material/src/shaders/material_sample.wesl");
const VT: &str =
    include_str!("../../../prism_render_material/src/shaders/material_virtual_texture.wesl");
const FOOTPRINT: &str =
    include_str!("../../../prism_render_material/src/shaders/material_texture_footprint.wesl");

const PROBE: &str = r#"
import prism_render_material::shaders::material::PrismMaterialTexture;
import prism_render_material::shaders::material_sample::material_direct_sample_linear;
struct Probe {
    record: PrismMaterialTexture,
    uv_lod: vec4<f32>,
}
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var image_sampler: sampler;
@group(0) @binding(2) var<storage, read> probes: array<Probe>;
@group(0) @binding(3) var<storage, read_write> output: array<vec4<f32>>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let probe = probes[id.x];
    output[id.x * 2u] = textureLoad(image, vec2<i32>(0), 0);
    output[id.x * 2u + 1u] = material_direct_sample_linear(
        image, image_sampler, probe.record, probe.uv_lod.xy, probe.uv_lod.z,
    );
}
"#;

// WESL canonicalizes dependency imports with a parent-package prefix. Match the
// shipping footprint test's resolver so imports always resolve to these files.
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

fn linked_sampler() -> String {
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
    resolver.add_module(root.clone(), Cow::Borrowed(PROBE));
    let mut options = wesl::CompileOptions::default();
    for feature in ["MATERIAL_BINDLESS", "MATERIAL_GROUP_2"] {
        options.features.flags.insert(feature.into(), false.into());
    }
    let source =
        wesl::compile_sourcemap(&root, &Resolver(resolver), &wesl::EscapeMangler, &options)
            .unwrap_or_else(|error| panic!("{}", error.diagnostic().render_plain()))
            .to_string();
    assert!(!source.contains("binding_array"));
    source
}

#[test]
fn canonical_direct_sampler_links_without_bindless_resources() {
    let source = linked_sampler();
    // Dead-code stripping must leave only the single-image probe resources.
    assert_eq!(source.matches("@binding(").count(), 4);
}

fn metal_device() -> Option<(WgpuDevice, WgpuQueue)> {
    let instance = WgpuInstance::new();
    for native in instance.enumerate_adapters() {
        let adapter = WgpuAdapter::new(native);
        let evidence = AdapterEvidence::from_info(adapter.info());
        if evidence.is_hardware() && evidence.info.backend == rhi::Backend::Metal {
            eprintln!("material texture views PHYSICAL GPU: {evidence}");
            return Some(
                instance
                    .create_device(adapter.wgpu_adapter())
                    .expect("Metal device"),
            );
        }
    }
    assert!(
        !require_hardware_gpu(),
        "PRISM_REQUIRE_GPU=1 requires a physical Metal adapter for material texture views"
    );
    eprintln!("SKIPPED material texture views: no physical Metal adapter");
    None
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Probe {
    record: GpuMaterialTexture,
    uv_lod: [f32; 4],
}

impl Probe {
    fn new(semantic: u32, flags: u32, uv: [f32; 2], lod: f32) -> Self {
        Self {
            record: GpuMaterialTexture::non_virtual(0, 1, semantic, 0).with_sampler_policy(
                MaterialSamplerPolicy::new(flags, 0.0f32.to_bits(), 32.0f32.to_bits(), 1),
            ),
            uv_lod: [uv[0], uv[1], lod, 0.0],
        }
    }
}

struct PendingProbe {
    input: rhi::BufferId,
    output: rhi::BufferId,
    group: rhi::BindGroupId,
    count: usize,
}

struct Kernel<'a> {
    device: &'a WgpuDevice,
    queue: &'a WgpuQueue,
    layout: rhi::BindGroupLayoutId,
    pipeline_layout: rhi::PipelineLayoutId,
    shader: rhi::ShaderModuleId,
    pipeline: rhi::ComputePipelineId,
}

impl<'a> Kernel<'a> {
    fn new(device: &'a WgpuDevice, queue: &'a WgpuQueue) -> Self {
        let storage = |binding, read_only| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("material single-image probe".into()),
            entries: vec![
                BindGroupLayoutEntry::texture_2d(0, ShaderStages::COMPUTE),
                BindGroupLayoutEntry::sampler(1, ShaderStages::COMPUTE),
                storage(2, true),
                storage(3, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: vec![layout],
            push_constant_ranges: Vec::new(),
        });
        let shader = device.create_shader_module(&ShaderModuleDescriptor {
            label: Some("shipping material direct sampler".into()),
            source: ShaderSource::Wgsl(Cow::Owned(linked_sampler())),
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: None,
            layout: Some(pipeline_layout),
            module: shader,
            entry_point: "main".into(),
        });
        Self {
            device,
            queue,
            layout,
            pipeline_layout,
            shader,
            pipeline,
        }
    }

    fn submit(&self, image: &GpuImage, view: rhi::TextureViewId, probes: &[Probe]) -> PendingProbe {
        assert!(!probes.is_empty());
        let input_bytes = bytemuck::cast_slice(probes);
        let input = self.device.create_buffer(&BufferDescriptor {
            label: None,
            size: input_bytes.len() as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(input, 0, input_bytes);
        let output = self.device.create_buffer(&BufferDescriptor {
            label: None,
            size: probes.len() as u64 * 32,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let group = self.device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: Some(self.layout),
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(image.sampler),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Buffer {
                        buffer: input,
                        offset: 0,
                        size: None,
                    },
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::Buffer {
                        buffer: output,
                        offset: 0,
                        size: None,
                    },
                },
            ],
        });
        let mut encoder = CommandEncoder::labeled("material direct sample");
        encoder.push_compute_pass(
            None,
            vec![
                ComputeCommand::SetPipeline(self.pipeline),
                ComputeCommand::SetBindGroup {
                    index: 0,
                    bind_group: group,
                    dynamic_offsets: Vec::new(),
                },
                ComputeCommand::Dispatch {
                    x: probes.len() as u32,
                    y: 1,
                    z: 1,
                },
            ],
        );
        self.queue.submit(&[encoder.finish()]);
        PendingProbe {
            input,
            output,
            group,
            count: probes.len(),
        }
    }

    fn read(&self, pending: PendingProbe) -> Vec<[[f32; 4]; 2]> {
        let bytes = self
            .queue
            .read_buffer(pending.output, pending.count as u64 * 32)
            .expect("physical Metal material readback");
        assert_eq!(bytes.len(), pending.count * 32);
        let values = bytes
            .chunks_exact(32)
            .map(|pair| {
                let mut result = [[0.0; 4]; 2];
                for (slot, word) in result.iter_mut().flatten().zip(pair.chunks_exact(4)) {
                    *slot = f32::from_le_bytes(word.try_into().unwrap());
                }
                result
            })
            .collect();
        self.device.destroy_bind_group(pending.group);
        self.device.destroy_buffer(pending.input);
        self.device.destroy_buffer(pending.output);
        values
    }

    fn sample(&self, image: &GpuImage, probes: &[Probe]) -> Vec<[[f32; 4]; 2]> {
        self.read(self.submit(image, image.material_view(), probes))
    }

    fn prepare(&self, source: &Image, previous: Option<&GpuImage>) -> GpuImage {
        let mut budget = GpuPrepareBudget::unlimited();
        let cancel = AtomicBool::new(false);
        let mut context = PrepareContext::new(self.device, self.queue, &mut budget, &cancel);
        // This public RenderAsset entry calls shipping image::prepare_image.
        GpuImage::prepare_with_context(
            source,
            AssetId::new(AssetIndex::from_parts(712, 1)),
            &mut context,
            previous,
        )
        .expect("shipping image preparation")
    }
}

impl Drop for Kernel<'_> {
    fn drop(&mut self) {
        self.device.destroy_compute_pipeline(self.pipeline);
        self.device.destroy_shader_module(self.shader);
        self.device.destroy_pipeline_layout(self.pipeline_layout);
        self.device.destroy_bind_group_layout(self.layout);
    }
}

fn image(
    format: TextureFormat,
    width: u32,
    height: u32,
    pixels: &[[u8; 4]],
    sampler: SamplerDescriptor,
) -> Image {
    let bytes = pixels
        .iter()
        .flat_map(|pixel| {
            let mut pixel = *pixel;
            if matches!(
                format,
                TextureFormat::Bgra8UnormSrgb | TextureFormat::Bgra8Unorm
            ) {
                pixel.swap(0, 2);
            }
            pixel
        })
        .collect();
    Image::with_sampler(Extent3d::new_2d(width, height), format, bytes, sampler).unwrap()
}

fn texel(pixel: [u8; 4], semantic: u32) -> [f32; 4] {
    let mut out = pixel.map(|channel| f32::from(channel) / 255.0);
    if COLOR_SEMANTICS.contains(&semantic) {
        for channel in &mut out[..3] {
            *channel = if *channel <= 0.04045 {
                *channel / 12.92
            } else {
                ((*channel + 0.055) / 1.055).powf(2.4)
            };
        }
    }
    out
}

fn average(values: &[[f32; 4]]) -> [f32; 4] {
    std::array::from_fn(|channel| {
        values.iter().map(|value| value[channel]).sum::<f32>() / values.len() as f32
    })
}

fn assert_texel(actual: [f32; 4], expected: [f32; 4], rgb_tolerance: f32, label: &str) {
    for channel in 0..4 {
        // Alpha is always linear, including hardware-filtered normal/data rows.
        let tolerance = if channel == 3 { 2.0e-5 } else { rgb_tolerance };
        assert!(
            (actual[channel] - expected[channel]).abs() <= tolerance,
            "{label}, channel {channel}: actual {actual:?}, expected {expected:?}"
        );
    }
}

fn authored_views_and_semantics(kernel: &Kernel<'_>) {
    let pixels = [[128, 128, 128, 73], [32, 128, 224, 151], [240, 16, 96, 203]];
    for format in [
        TextureFormat::Rgba8UnormSrgb,
        TextureFormat::Bgra8UnormSrgb,
        TextureFormat::Rgba8Unorm,
        TextureFormat::Bgra8Unorm,
    ] {
        let source = image(format, 3, 1, &pixels, SamplerDescriptor::default());
        let prepared = kernel.prepare(&source, None);
        let srgb = format != format.without_srgb();
        assert_eq!(prepared.format, format);
        assert_eq!(prepared.view == prepared.material_view(), !srgb);
        let authored = kernel.read(kernel.submit(
            &prepared,
            prepared.view,
            &[Probe::new(2, 0, [1.0 / 6.0, 0.5], 0.0)],
        ));
        assert_texel(
            authored[0][0],
            texel(pixels[0], if srgb { 0 } else { 2 }),
            0.002,
            "authored view midgray",
        );

        // Check all 42 ABI semantic tags, including all seven color tags and
        // every normal/data tag. The second pixel also catches BGRA swizzles.
        let probes: Vec<_> = (0..42)
            .flat_map(|semantic| {
                [
                    Probe::new(semantic, 0, [1.0 / 6.0, 0.5], 0.0),
                    Probe::new(semantic, 0, [0.5, 0.5], 0.0),
                ]
            })
            .collect();
        for (index, result) in kernel.sample(&prepared, &probes).into_iter().enumerate() {
            let semantic = probes[index].record.semantic;
            assert_texel(result[0], texel(pixels[0], 2), 1.0e-6, "raw material view");
            let label = format!("{format:?} semantic {semantic} pixel {}", index % 2);
            assert_texel(
                result[1],
                texel(pixels[index % 2], semantic),
                1.0e-4,
                &label,
            );
        }
        GpuImage::unload(&prepared, kernel.device);
    }
}

fn sampler(flags: u32) -> SamplerDescriptor {
    let address = |mode| match mode {
        1 => rhi::AddressMode::Repeat,
        2 => rhi::AddressMode::MirrorRepeat,
        // Color border probes use textureLoad and implement border in shader;
        // their unused hardware sampler needs no optional border capability.
        _ => rhi::AddressMode::ClampToEdge,
    };
    let filter = |bit| {
        if flags & bit == 0 {
            rhi::FilterMode::Nearest
        } else {
            rhi::FilterMode::Linear
        }
    };
    SamplerDescriptor {
        address_mode_u: address(flags & 3),
        address_mode_v: address((flags >> 2) & 3),
        mag_filter: filter(16),
        min_filter: filter(32),
        mipmap_filter: filter(64),
        ..Default::default()
    }
}

fn npot_filtering_and_addressing(kernel: &Kernel<'_>) {
    let pixels = [
        [0, 0, 0, 51],
        [255, 255, 255, 153],
        [128, 128, 128, 231],
        [128, 128, 128, 77],
        [32, 64, 192, 17],
        [224, 96, 16, 99],
        [11, 99, 201, 29],
        [208, 128, 56, 187],
        [64, 160, 240, 213],
    ];
    // Each expected value is a named texel or an equal-weight average at an
    // exact seam. This oracle does not copy the shader's addressing algorithm.
    let cases: &[(&str, u32, [f32; 2], &[usize])] = &[
        ("nearest", 0, [0.5, 0.5], &[4]),
        ("nearest at bilinear seam", 0, [1.0 / 3.0; 2], &[4]),
        ("bilinear two taps", LINEAR, [1.0 / 3.0, 1.0 / 6.0], &[0, 1]),
        ("bilinear four taps", LINEAR, [1.0 / 3.0; 2], &[0, 1, 3, 4]),
        ("clamp upper corner", 0, [2.0, 2.0], &[8]),
        ("clamp negative U", 0, [-1.0 / 6.0, 1.0 / 6.0], &[0]),
        ("repeat negative U", 1, [-1.0 / 6.0, 1.0 / 6.0], &[2]),
        ("mirror negative U", 2, [-1.0 / 6.0, 1.0 / 6.0], &[0]),
        ("repeat positive U", 1, [7.0 / 6.0, 1.0 / 6.0], &[0]),
        ("mirror positive U", 2, [7.0 / 6.0, 1.0 / 6.0], &[2]),
        ("repeat negative V", 4, [1.0 / 6.0, -1.0 / 6.0], &[6]),
        ("mirror negative V", 8, [1.0 / 6.0, -1.0 / 6.0], &[0]),
        (
            "bilinear repeat seam",
            LINEAR | 1,
            [0.0, 1.0 / 6.0],
            &[2, 0],
        ),
        ("bilinear mirror seam", LINEAR | 2, [0.0, 1.0 / 6.0], &[0]),
    ];
    for format in [TextureFormat::Rgba8UnormSrgb, TextureFormat::Bgra8UnormSrgb] {
        for &(name, flags, uv, contributors) in cases {
            let prepared = kernel.prepare(&image(format, 3, 3, &pixels, sampler(flags)), None);
            let probes: Vec<_> = COLOR_SEMANTICS
                .into_iter()
                .chain([2, 3, 11])
                .map(|semantic| Probe::new(semantic, flags, uv, 0.0))
                .collect();
            for (probe, result) in probes.iter().zip(kernel.sample(&prepared, &probes)) {
                let expected: Vec<_> = contributors
                    .iter()
                    .map(|&index| texel(pixels[index], probe.record.semantic))
                    .collect();
                let label = format!("{format:?} {name} semantic {}", probe.record.semantic);
                assert_texel(result[1], average(&expected), 1.0e-4, &label);
            }
            GpuImage::unload(&prepared, kernel.device);
        }
        let prepared = kernel.prepare(&image(format, 3, 3, &pixels, sampler(0)), None);
        for (border_flags, border) in [
            (MaterialSamplerPolicy::BORDER_TRANSPARENT_BLACK, [0.0; 4]),
            (
                MaterialSamplerPolicy::BORDER_OPAQUE_BLACK,
                [0.0, 0.0, 0.0, 1.0],
            ),
            (MaterialSamplerPolicy::BORDER_OPAQUE_WHITE, [1.0; 4]),
        ] {
            for (name, filter_flags, uv, source_weight) in [
                ("nearest border", 0, [-0.25, 0.5], 0.0),
                ("bilinear border edge", LINEAR, [0.0, 1.0 / 6.0], 0.5),
                ("bilinear border corner", LINEAR, [0.0, 0.0], 0.25),
            ] {
                let flags = 3 | (3 << 2) | border_flags | filter_flags;
                let probes: Vec<_> = COLOR_SEMANTICS
                    .map(|semantic| Probe::new(semantic, flags, uv, 0.0))
                    .into();
                for (probe, result) in probes.iter().zip(kernel.sample(&prepared, &probes)) {
                    let color = texel(pixels[0], probe.record.semantic);
                    let expected = std::array::from_fn(|channel| {
                        color[channel] * source_weight + border[channel] * (1.0 - source_weight)
                    });
                    assert_texel(result[1], expected, 1.0e-4, name);
                }
            }
        }
        GpuImage::unload(&prepared, kernel.device);
    }
}

fn mip_filtering(kernel: &Kernel<'_>) {
    let pixels = [[128, 64, 192, 53], [224, 32, 96, 167], [16, 80, 240, 229]];
    // Authored levels make mip interpolation independent of mip generation.
    // NPOT extents 5x3 -> 2x1 -> 1x1 also exercise real mip dimensions.
    let levels = [(5, 3), (2, 1), (1, 1)]
        .into_iter()
        .zip(pixels)
        .map(|((width, height), pixel)| {
            ImageMipLevel::new(
                width,
                height,
                (0..width * height).flat_map(|_| pixel).collect(),
            )
            .unwrap()
        })
        .collect();
    let chain = ImageMipChain::from_levels(
        levels,
        TextureSemantic::ColorSrgb,
        AlphaCoveragePolicy::Preserve,
        MipGenerationSettings::default(),
    )
    .unwrap();
    for flags in [0, LINEAR] {
        let source =
            Image::from_mip_chain(&chain, TextureFormat::Rgba8UnormSrgb, sampler(flags)).unwrap();
        let prepared = kernel.prepare(&source, None);
        assert_eq!(prepared.mip_level_count, 3);
        let cases: &[(f32, [f32; 3])] = if flags == LINEAR {
            &[
                (-0.5, [1.0, 0.0, 0.0]),
                (0.0, [1.0, 0.0, 0.0]),
                (0.25, [0.75, 0.25, 0.0]),
                (0.5, [0.5, 0.5, 0.0]),
                (1.0, [0.0, 1.0, 0.0]),
                (1.25, [0.0, 0.75, 0.25]),
                (2.0, [0.0, 0.0, 1.0]),
                (32.0, [0.0, 0.0, 1.0]),
            ]
        } else {
            &[
                (0.0, [1.0, 0.0, 0.0]),
                (0.49, [1.0, 0.0, 0.0]),
                (0.51, [0.0, 1.0, 0.0]),
                (1.49, [0.0, 1.0, 0.0]),
                (1.51, [0.0, 0.0, 1.0]),
                (32.0, [0.0, 0.0, 1.0]),
            ]
        };
        for semantic in COLOR_SEMANTICS.into_iter().chain([2, 3, 11]) {
            let probes: Vec<_> = cases
                .iter()
                .map(|(lod, _)| Probe::new(semantic, flags, [0.5; 2], *lod))
                .collect();
            for ((lod, weights), result) in cases.iter().zip(kernel.sample(&prepared, &probes)) {
                let colors = pixels.map(|pixel| texel(pixel, semantic));
                let expected = std::array::from_fn(|channel| {
                    (0..3).map(|mip| colors[mip][channel] * weights[mip]).sum()
                });
                assert_texel(
                    result[1],
                    expected,
                    1.0e-4,
                    &format!("mip flags {flags} semantic {semantic} LOD {lod}"),
                );
            }
        }
        GpuImage::unload(&prepared, kernel.device);
    }

    // The selected integer levels can lie outside these fractional clamps.
    // Reapplying the hardware clamp to either tap changes its mip and can
    // interpolate twice, even though the initial material LOD was correct.
    for (low, high) in [(1.25f32, 1.75f32), (0.25, 1.75)] {
        for flags in [0, LINEAR] {
            let mut image_sampler = sampler(flags);
            image_sampler.lod_min_clamp = low;
            image_sampler.lod_max_clamp = high;
            let policy = MaterialSamplerPolicy::new(flags, low.to_bits(), high.to_bits(), 1);
            assert!(policy.is_valid());
            let source =
                Image::from_mip_chain(&chain, TextureFormat::Rgba8UnormSrgb, image_sampler)
                    .unwrap();
            let prepared = kernel.prepare(&source, None);
            let cases: &[(f32, [f32; 3])] = match (low > 1.0, flags == LINEAR) {
                (true, false) => &[
                    (-1.0, [0.0, 1.0, 0.0]),
                    (1.25, [0.0, 1.0, 0.0]),
                    (1.49, [0.0, 1.0, 0.0]),
                    (1.51, [0.0, 0.0, 1.0]),
                    (1.75, [0.0, 0.0, 1.0]),
                    (32.0, [0.0, 0.0, 1.0]),
                ],
                (true, true) => &[
                    (-1.0, [0.0, 0.75, 0.25]),
                    (1.25, [0.0, 0.75, 0.25]),
                    (1.5, [0.0, 0.5, 0.5]),
                    (1.75, [0.0, 0.25, 0.75]),
                    (32.0, [0.0, 0.25, 0.75]),
                ],
                (false, false) => &[
                    (-1.0, [1.0, 0.0, 0.0]),
                    (0.25, [1.0, 0.0, 0.0]),
                    (0.49, [1.0, 0.0, 0.0]),
                    (0.51, [0.0, 1.0, 0.0]),
                    (1.49, [0.0, 1.0, 0.0]),
                    (1.51, [0.0, 0.0, 1.0]),
                    (32.0, [0.0, 0.0, 1.0]),
                ],
                (false, true) => &[
                    (-1.0, [0.75, 0.25, 0.0]),
                    (0.25, [0.75, 0.25, 0.0]),
                    (0.5, [0.5, 0.5, 0.0]),
                    (1.0, [0.0, 1.0, 0.0]),
                    (1.5, [0.0, 0.5, 0.5]),
                    (32.0, [0.0, 0.25, 0.75]),
                ],
            };
            for semantic in COLOR_SEMANTICS.into_iter().chain([2, 3, 11]) {
                let probes: Vec<_> = cases
                    .iter()
                    .map(|(lod, _)| {
                        let mut probe = Probe::new(semantic, flags, [0.5; 2], *lod);
                        probe.record = probe.record.with_sampler_policy(policy);
                        probe
                    })
                    .collect();
                let colors = pixels.map(|pixel| texel(pixel, semantic));
                for ((lod, weights), result) in cases.iter().zip(kernel.sample(&prepared, &probes))
                {
                    let expected = std::array::from_fn(|channel| {
                        (0..3).map(|mip| colors[mip][channel] * weights[mip]).sum()
                    });
                    assert_texel(
                        result[1],
                        expected,
                        1.0e-4,
                        &format!(
                        "fractional clamp {low}..{high} flags {flags} semantic {semantic} LOD {lod}"
                    ),
                    );
                }
            }
            GpuImage::unload(&prepared, kernel.device);
        }
    }
}

fn mixed_min_mag_filtering(kernel: &Kernel<'_>) {
    let base = [[0, 0, 0, 31], [255, 128, 64, 193]];
    let middle = [[32, 160, 224, 57], [192, 64, 16, 213]];
    let last = [96, 48, 128, 109];
    // At UV=(0.5,0.5), mip zero selects base[1] with nearest or
    // averages base[0..2] with linear. Mip one likewise distinguishes filters.
    let chain = ImageMipChain::from_levels(
        vec![
            ImageMipLevel::new(
                4,
                2,
                [base[0], base[0], base[1], base[1]]
                    .into_iter()
                    .cycle()
                    .take(8)
                    .flatten()
                    .collect(),
            )
            .unwrap(),
            ImageMipLevel::new(2, 1, middle.into_iter().flatten().collect()).unwrap(),
            ImageMipLevel::new(1, 1, last.to_vec()).unwrap(),
        ],
        TextureSemantic::ColorSrgb,
        AlphaCoveragePolicy::Preserve,
        MipGenerationSettings::default(),
    )
    .unwrap();
    for flags in [16, 32, 16 | 64, 32 | 64] {
        for low in [0.0f32, 0.25] {
            let mut image_sampler = sampler(flags);
            image_sampler.lod_min_clamp = low;
            image_sampler.lod_max_clamp = 1.75;
            let policy = MaterialSamplerPolicy::new(flags, low.to_bits(), 1.75f32.to_bits(), 1);
            assert!(policy.is_valid());
            let source =
                Image::from_mip_chain(&chain, TextureFormat::Rgba8UnormSrgb, image_sampler)
                    .unwrap();
            let prepared = kernel.prepare(&source, None);
            // Cases carry independent, explicit expected mip weights. A
            // fractional lower clamp makes even a negative request minifying.
            let mut cases: Vec<(f32, [f32; 3], bool)> = if flags & 64 == 0 {
                vec![
                    (0.25, [1.0, 0.0, 0.0], false),
                    (0.49, [1.0, 0.0, 0.0], false),
                    (0.51, [0.0, 1.0, 0.0], false),
                    (1.0, [0.0, 1.0, 0.0], false),
                    (32.0, [0.0, 0.0, 1.0], false),
                ]
            } else {
                vec![
                    (0.25, [0.75, 0.25, 0.0], false),
                    (0.5, [0.5, 0.5, 0.0], false),
                    (1.0, [0.0, 1.0, 0.0], false),
                    (1.25, [0.0, 0.75, 0.25], false),
                    (32.0, [0.0, 0.25, 0.75], false),
                ]
            };
            let lower_weights = if low == 0.0 || flags & 64 == 0 {
                [1.0, 0.0, 0.0]
            } else {
                [0.75, 0.25, 0.0]
            };
            cases.extend([
                (-1.0, lower_weights, low == 0.0),
                (0.0, lower_weights, low == 0.0),
            ]);
            for semantic in COLOR_SEMANTICS.into_iter().chain([2, 3, 11]) {
                let probes: Vec<_> = cases
                    .iter()
                    .map(|(lod, _, _)| {
                        let mut probe = Probe::new(semantic, flags, [0.5; 2], *lod);
                        probe.record = probe.record.with_sampler_policy(policy);
                        probe
                    })
                    .collect();
                for ((lod, weights, magnifying), result) in
                    cases.iter().zip(kernel.sample(&prepared, &probes))
                {
                    let linear = flags & if *magnifying { 16 } else { 32 } != 0;
                    let colors = if linear {
                        [
                            average(&base.map(|pixel| texel(pixel, semantic))),
                            average(&middle.map(|pixel| texel(pixel, semantic))),
                            texel(last, semantic),
                        ]
                    } else {
                        [
                            texel(base[1], semantic),
                            texel(middle[1], semantic),
                            texel(last, semantic),
                        ]
                    };
                    let expected = std::array::from_fn(|channel| {
                        (0..3).map(|mip| colors[mip][channel] * weights[mip]).sum()
                    });
                    assert_texel(result[1], expected, 1.0e-4, &format!(
                        "mixed min/mag flags {flags} clamp {low}..1.75 semantic {semantic} LOD {lod}"
                    ));
                }
            }
            GpuImage::unload(&prepared, kernel.device);
        }
    }
}

fn invalid_inputs(kernel: &Kernel<'_>) {
    let pixel = [120, 50, 240, 95];
    let prepared = kernel.prepare(
        &image(TextureFormat::Rgba8UnormSrgb, 1, 1, &[pixel], sampler(0)),
        None,
    );
    for semantic in [0, 2, 3, 11, 38] {
        let valid = Probe::new(semantic, 0, [0.5; 2], 0.0);
        assert_texel(
            kernel.sample(&prepared, &[valid])[0][1],
            texel(pixel, semantic),
            1.0e-4,
            "valid control",
        );
        let mut probes = Vec::new();
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.1e30, -1.1e30] {
            for axis in 0..2 {
                let mut probe = valid;
                probe.uv_lod[axis] = invalid;
                probes.push(probe);
            }
        }
        for lod in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut probe = valid;
            probe.uv_lod[2] = lod;
            probes.push(probe);
        }
        for policy in [
            MaterialSamplerPolicy::new(512, 0, 32.0f32.to_bits(), 1),
            MaterialSamplerPolicy::new(384, 0, 32.0f32.to_bits(), 1),
            MaterialSamplerPolicy::new(0, f32::NAN.to_bits(), 32.0f32.to_bits(), 1),
            MaterialSamplerPolicy::new(0, 0, f32::INFINITY.to_bits(), 1),
            MaterialSamplerPolicy::new(0, (-1.0f32).to_bits(), 32.0f32.to_bits(), 1),
            MaterialSamplerPolicy::new(0, 2.0f32.to_bits(), 1.0f32.to_bits(), 1),
            MaterialSamplerPolicy::new(0, 0, 32.0f32.to_bits(), 0),
            MaterialSamplerPolicy::new(0, 0, 32.0f32.to_bits(), 17),
            MaterialSamplerPolicy::new(0, 0, 32.0f32.to_bits(), 2),
        ] {
            assert!(!policy.is_valid());
            let mut probe = valid;
            probe.record = probe.record.with_sampler_policy(policy);
            probes.push(probe);
        }
        let fallback = match semantic {
            3 => [0.5, 0.5, 1.0, 1.0],
            11 => [0.5, 0.5, 1.0, 0.0],
            _ => [1.0; 4],
        };
        for result in kernel.sample(&prepared, &probes) {
            assert_texel(
                result[1],
                fallback,
                0.0,
                "invalid direct sample fails closed",
            );
        }
    }
    GpuImage::unload(&prepared, kernel.device);
}

fn replacement_preserves_submitted_snapshot(kernel: &Kernel<'_>) {
    let pixels = [[128, 64, 192, 73], [32, 224, 80, 183]];
    for format in [TextureFormat::Rgba8UnormSrgb, TextureFormat::Bgra8UnormSrgb] {
        let first_source = image(format, 1, 1, &pixels[..1], sampler(0));
        let first = kernel.prepare(&first_source, None);
        let probes: Vec<_> = COLOR_SEMANTICS
            .into_iter()
            .chain([2, 3, 11])
            .map(|semantic| Probe::new(semantic, 0, [0.5; 2], 0.0))
            .collect();
        // Keep GPU outputs pending across replacement: no CPU read or wait
        // occurs before the previous RHI texture and views are released.
        let old_authored = kernel.submit(&first, first.view, &probes);
        let old_material = kernel.submit(&first, first.material_view(), &probes);
        let second_source = image(format, 1, 1, &pixels[1..], sampler(0));
        let second = kernel.prepare(&second_source, Some(&first));
        assert_ne!(first.texture, second.texture);
        assert_ne!(first.view, second.view);
        assert_ne!(first.material_view(), second.material_view());
        assert_eq!(first.sampler, second.sampler);
        let new_authored = kernel.submit(&second, second.view, &probes);
        let new_material = kernel.submit(&second, second.material_view(), &probes);
        for (pixel, authored, material) in [
            (pixels[0], old_authored, old_material),
            (pixels[1], new_authored, new_material),
        ] {
            for result in kernel.read(authored) {
                assert_texel(
                    result[0],
                    texel(pixel, 0),
                    0.002,
                    "authored replacement snapshot",
                );
            }
            for (probe, result) in probes.iter().zip(kernel.read(material)) {
                assert_texel(
                    result[0],
                    texel(pixel, 2),
                    1.0e-6,
                    "raw replacement snapshot",
                );
                assert_texel(
                    result[1],
                    texel(pixel, probe.record.semantic),
                    1.0e-4,
                    "sampled replacement snapshot",
                );
            }
        }
        GpuImage::unload(&second, kernel.device);
    }
}

// Default targets keep their original format restriction; only image prepare
// opts into raw views. Expected validation rejection must leave the device usable.
#[test]
fn raw_view_permission_does_not_expand_normal_srgb_textures() {
    let Some((device, _queue)) = metal_device() else {
        return;
    };
    for format in [TextureFormat::Rgba8UnormSrgb, TextureFormat::Bgra8UnormSrgb] {
        for enabled in [false, true] {
            let mut usage = rhi::TextureUsages::TEXTURE_BINDING | rhi::TextureUsages::COPY_DST;
            if enabled {
                usage |= rhi::TextureUsages::RAW_SRGB_VIEW;
            }
            let texture = device.create_texture(&rhi::TextureDescriptor::new_2d(
                Extent3d::new_2d(1, 1),
                format,
                usage,
            ));
            let raw = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                device.create_texture_view(
                    texture,
                    &rhi::TextureViewDescriptor {
                        format: Some(format.without_srgb()),
                        ..Default::default()
                    },
                )
            }));
            if enabled {
                device.destroy_texture_view(raw.expect("explicit raw-view permission"));
            } else {
                assert!(
                    raw.is_err(),
                    "ordinary sRGB allocations must retain their format restriction"
                );
            }
            let authored = device.create_texture_view(texture, &Default::default());
            device.destroy_texture_view(authored);
            device.destroy_texture(texture);
        }
    }
    assert!(device.poll_wait());
}

#[test]
fn prepared_images_sample_once_in_linear_light_on_physical_metal() {
    let Some((device, queue)) = metal_device() else {
        return;
    };
    let kernel = Kernel::new(&device, &queue);
    authored_views_and_semantics(&kernel);
    npot_filtering_and_addressing(&kernel);
    mip_filtering(&kernel);
    mixed_min_mag_filtering(&kernel);
    invalid_inputs(&kernel);
    replacement_preserves_submitted_snapshot(&kernel);
    assert!(device.poll_wait(), "Metal device stays healthy");
}
