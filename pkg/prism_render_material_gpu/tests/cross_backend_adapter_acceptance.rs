//! Minimal cross-backend/adapter acceptance for the production material path.
//!
//! This is intentionally small, but it does not use a procedural substitute:
//! every physical adapter creates and dispatches the production material
//! unpacker, composite material consumer, and Native GI evaluator.

use std::{borrow::Cow, collections::BTreeSet, sync::mpsc};

use futures_lite::future::block_on;
use prism_render_architecture::ray_scene::{
    NativeGiMaterialEvaluationRecord, NativeGiMaterialEvaluatorConfig,
    NATIVE_GI_MATERIAL_EVALUATOR_ABI_VERSION,
};
use prism_render_material::{
    GpuMaterialHeader, GpuMaterialTexture, GpuSurfaceParameters, LobeMask,
    SurfaceParameterBlock,
};
use wgpu::util::DeviceExt;

const INVALID: u32 = u32::MAX;

const UNPACKER: &str = r#"
import prism_render_material::shaders::material_unpack::{prism_unpack_surface};
@group(0) @binding(0) var<storage, read> input_words: array<u32>;
@group(0) @binding(1) var<storage, read_write> output_words: array<f32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x != 0u || arrayLength(&input_words) < 105u { return; }
    var words: array<u32, 104>;
    for (var i = 0u; i < 104u; i += 1u) { words[i] = input_words[i + 1u]; }
    let surface = prism_unpack_surface(words, input_words[0u]);
    output_words[0] = surface.base_color.x;
    output_words[1] = surface.base_color.y;
    output_words[2] = surface.base_color.z;
    output_words[3] = surface.base_metalness;
}
"#;

const COMPOSITE_WRAPPER: &str = r#"
struct TestStylized {
    bands: u32, wrap: f32, ramp_softness: f32, shadow_threshold: f32,
    shadow_softness: f32, specular_intensity: f32, specular_threshold: f32,
    specular_softness: f32, specular_color: vec3<f32>, rim_intensity: f32,
    rim_color: vec3<f32>, rim_power: f32,
};
struct TestParams { stylized: TestStylized, };
@group(0) @binding(0) var<uniform> params: TestParams;
@group(0) @binding(1) var<storage, read_write> output_words: array<f32>;
fn finite(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x != 0u { return; }
    let header = composite_material_headers[0u];
    let identity = SurfaceIdentity(
        0u, header.generation, header.revision, header.execution_plan_index,
        0u, 0u, 0u, 0xffffffffu, 0u, 0xffffffffu,
        0u, 0u, 0u, 0u, 0u, 0xffffffffu,
    );
    let material = prism_composite_material_surface(identity);
    output_words[0] = select(0.0, material.surface.base_color.x, material.valid);
    output_words[1] = select(0.0, material.surface.base_color.y, material.valid);
    output_words[2] = select(0.0, material.surface.base_color.z, material.valid);
    output_words[3] = select(0.0, 1.0, material.valid);
}
"#;

#[derive(Clone, Copy)]
struct Backend {
    name: &'static str,
    mask: wgpu::Backends,
}

const BACKENDS: [Backend; 3] = [
    Backend { name: "metal", mask: wgpu::Backends::METAL },
    Backend { name: "vulkan", mask: wgpu::Backends::VULKAN },
    Backend { name: "dx12", mask: wgpu::Backends::DX12 },
];

fn required(name: &str) -> bool {
    std::env::var(name).is_ok_and(|value| value == "1")
}

fn physical(info: &wgpu::AdapterInfo) -> bool {
    matches!(info.device_type, wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu)
}

fn identity(info: &wgpu::AdapterInfo) -> String {
    format!(
        "backend={:?};name={};type={:?};vendor=0x{:04x};device=0x{:04x}",
        info.backend, info.name, info.device_type, info.vendor, info.device
    )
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
        let mut canonical = path.clone();
        if let wesl::syntax::PathOrigin::Package(package) = &mut canonical.origin
            && let Some((_, dependency)) = package.rsplit_once('/')
        {
            *package = dependency.to_owned();
        }
        canonical
    }
}

fn resolver() -> Resolver {
    let mut resolver = wesl::VirtualResolver::new();
    let modules = [
        (
            "prism_render_material::shaders::material",
            prism_render_material::shaders::MATERIAL_SHADER_SOURCE,
        ),
        (
            "prism_render_material::shaders::material_unpack",
            prism_render_material::shaders::MATERIAL_UNPACK_SHADER_SOURCE,
        ),
        (
            "prism_render_material::shaders::material_sample",
            prism_render_material::shaders::MATERIAL_SAMPLE_SHADER_SOURCE,
        ),
        (
            "prism_render_material::shaders::material_texture_footprint",
            prism_render_material::shaders::MATERIAL_TEXTURE_FOOTPRINT_SHADER_SOURCE,
        ),
        (
            "prism_render_material::shaders::material_virtual_texture",
            prism_render_material::shaders::MATERIAL_VIRTUAL_TEXTURE_SHADER_SOURCE,
        ),
        (
            "prism_render_material::shaders::material_coverage",
            prism_render_material::shaders::MATERIAL_COVERAGE_SHADER_SOURCE,
        ),
        (
            "prism_render_app::shaders::lighting",
            include_str!("../../prism_render_app/src/shaders/native/lighting.wesl"),
        ),
        (
            "prism_render_app::shaders::tangent",
            include_str!("../../prism_render_app/src/shaders/native/tangent.wesl"),
        ),
        (
            "prism_render_app::shaders::specular_aa",
            include_str!("../../prism_render_app/src/shaders/native/specular_aa.wesl"),
        ),
        (
            "prism_render_app::shaders::thin_film",
            include_str!("../../prism_render_app/src/shaders/native/thin_film.wesl"),
        ),
        (
            "prism_render_app::shaders::glint",
            include_str!("../../prism_render_app/src/shaders/native/glint.wesl"),
        ),
        (
            "prism_render_app::shaders::lobe_budget",
            include_str!("../../prism_render_app/src/shaders/native/lobe_budget.wesl"),
        ),
        (
            "prism_render_app::shaders::brdf",
            include_str!("../../prism_render_app/src/shaders/native/brdf.wesl"),
        ),
    ];
    for (module, source) in modules {
        resolver.add_module(module.parse().expect("production WESL module path"), Cow::Borrowed(source));
    }
    Resolver(resolver)
}

fn link(source: &str, root_name: &str, material_group_2: bool) -> String {
    let root: wesl::syntax::ModulePath = root_name.parse().expect("test WESL root");
    let mut resolver = resolver().0;
    resolver.add_module(root.clone(), Cow::Owned(source.to_owned()));
    let mut options = wesl::CompileOptions {
        imports: true,
        condcomp: true,
        strip: !material_group_2,
        ..Default::default()
    };
    options.features.flags.insert("MATERIAL_BINDLESS".into(), false.into());
    options
        .features
        .flags
        .insert("MATERIAL_GROUP_2".into(), material_group_2.into());
    wesl::compile_sourcemap(&root, &Resolver(resolver), &wesl::EscapeMangler, &options)
        .unwrap_or_else(|error| panic!("WESL link {root_name}: {}", error.diagnostic().render_plain()))
        .to_string()
}

fn validate(source: &str) {
    let module = wgpu::naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("linked WGSL: {}", error.emit_to_string(source)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .expect("validate linked production material shader");
}

fn readback(device: &wgpu::Device, buffer: &wgpu::Buffer, size: u64) -> Vec<u8> {
    let (sender, receiver) = mpsc::channel();
    buffer.slice(..size).map_async(wgpu::MapMode::Read, move |result| {
        sender.send(result).expect("material acceptance map callback");
    });
    device.poll(wgpu::PollType::wait_indefinitely()).expect("material acceptance poll");
    receiver.recv().expect("material acceptance map result").expect("material acceptance map");
    let mapped = buffer
        .slice(..size)
        .get_mapped_range()
        .expect("material acceptance mapped range");
    let bytes = mapped.to_vec();
    drop(mapped);
    buffer.unmap();
    bytes
}

fn output_buffer(device: &wgpu::Device, words: usize) -> (wgpu::Buffer, wgpu::Buffer, u64) {
    let size = (words * core::mem::size_of::<f32>()) as u64;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("material acceptance output"),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("material acceptance readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    (output, readback, size)
}

fn dispatch_unpack(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    shader: &str,
    packed: &[u32],
    mask: LobeMask,
) -> [f32; 4] {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("production material unpacker"),
        source: wgpu::ShaderSource::Wgsl(shader.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("production material unpacker pipeline"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let mut words = vec![0u32; 105];
    words[0] = mask.bits();
    words[1..1 + packed.len()].copy_from_slice(packed);
    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("material unpack input"),
        contents: bytemuck::cast_slice(&words),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let (output, readback_buffer, size) = output_buffer(device, 4);
    let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("material unpack bindings"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: input.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: output.as_entire_binding() },
        ],
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback_buffer, 0, size);
    queue.submit([encoder.finish()]);
    bytemuck::pod_read_unaligned::<[f32; 4]>(&readback(device, &readback_buffer, size))
}

fn make_texture_array(device: &wgpu::Device) -> (wgpu::TextureView, wgpu::Sampler) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("material acceptance VT atlas"),
        size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    (view, device.create_sampler(&wgpu::SamplerDescriptor::default()))
}

fn dispatch_composite(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    shader: &str,
    header: &GpuMaterialHeader,
    packed: &[u32],
) -> [f32; 4] {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("production material composite"),
        source: wgpu::ShaderSource::Wgsl(shader.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("production material composite pipeline"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let params = [0u32; 16];
    let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&params), usage: wgpu::BufferUsages::UNIFORM });
    let headers = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::bytes_of(header), usage: wgpu::BufferUsages::STORAGE });
    let parameters = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(packed), usage: wgpu::BufferUsages::STORAGE });
    let rows = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::bytes_of(&GpuMaterialTexture::default()), usage: wgpu::BufferUsages::STORAGE });
    let page_table = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&[0u32; 4]), usage: wgpu::BufferUsages::STORAGE });
    let vt_config = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&[0u32; 8]), usage: wgpu::BufferUsages::STORAGE });
    let (atlas, sampler) = make_texture_array(device);
    let (output, readback_buffer, size) = output_buffer(device, 4);
    let group0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: params_buffer.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: output.as_entire_binding() },
        ],
    });
    let group2 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(2),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: headers.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: parameters.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: rows.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: page_table.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: vt_config.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&atlas) },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&sampler) },
        ],
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group0, &[]);
        pass.set_bind_group(2, &group2, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback_buffer, 0, size);
    queue.submit([encoder.finish()]);
    bytemuck::pod_read_unaligned::<[f32; 4]>(&readback(device, &readback_buffer, size))
}

fn trace_hit(header: &GpuMaterialHeader) -> Vec<u32> {
    let mut hit = vec![0u32; 32];
    hit[0] = 1;
    hit[5] = 0;
    hit[6] = 101;
    hit[7] = 202;
    hit[8] = 0;
    hit[9] = header.generation;
    hit[10] = header.revision;
    hit[11] = header.material_epoch_low;
    hit[12] = header.material_epoch_high;
    hit[13] = header.execution_plan_index;
    hit[14] = header.execution_program_index;
    hit[15] = header.execution_package_index;
    hit[16] = 0;
    hit[17] = 0;
    hit[18] = 0.25f32.to_bits();
    hit[19] = 0.75f32.to_bits();
    hit[20] = 0.0f32.to_bits();
    hit[21] = 0.0f32.to_bits();
    hit[22] = 1.0f32.to_bits();
    hit[23] = 1.0f32.to_bits();
    hit[24] = 0.0f32.to_bits();
    hit[25] = 0.0f32.to_bits();
    hit[26] = 1.0f32.to_bits();
    hit[27] = 0.0f32.to_bits();
    hit[28] = 0.0f32.to_bits();
    hit[29] = (-1.0f32).to_bits();
    hit
}

fn dispatch_evaluator(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    shader: &str,
    header: &GpuMaterialHeader,
    packed: &[u32],
) -> NativeGiMaterialEvaluationRecord {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("production Native GI evaluator"), source: wgpu::ShaderSource::Wgsl(shader.into()) });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("production Native GI evaluator pipeline"), layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
    let config = NativeGiMaterialEvaluatorConfig {
        abi_version: NATIVE_GI_MATERIAL_EVALUATOR_ABI_VERSION,
        material_epoch_low: header.material_epoch_low,
        material_epoch_high: header.material_epoch_high,
        execution_table_version: 1,
        vt_generation_low: 0,
        vt_generation_high: 0,
        material_header_count: 1,
        parameter_word_count: packed.len() as u32,
        texture_row_count: 1,
        execution_plan_count: 1,
        execution_program_count: 1,
        texture_slot_count: 0,
        vt_page_table_word_count: 0,
        // The synthetic trace hits below are a test oracle, not scene lighting.
        lighting_mode: 2,
        _padding: [0; 2],
    };
    let trace = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&trace_hit(header)), usage: wgpu::BufferUsages::STORAGE });
    let config_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::bytes_of(&config), usage: wgpu::BufferUsages::UNIFORM });
    let evaluations = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: core::mem::size_of::<NativeGiMaterialEvaluationRecord>() as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    let headers = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::bytes_of(header), usage: wgpu::BufferUsages::STORAGE });
    let parameters = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(packed), usage: wgpu::BufferUsages::STORAGE });
    let rows = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::bytes_of(&GpuMaterialTexture::default()), usage: wgpu::BufferUsages::STORAGE });
    // The builtin program exposes one valid permutation; the evaluator checks
    // the hit permutation against this half-open count.
    let execution_table = [0u32, INVALID, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0];
    let execution = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&execution_table), usage: wgpu::BufferUsages::STORAGE });
    let page_table = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&[0u32; 4]), usage: wgpu::BufferUsages::STORAGE });
    let vt_config = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&[0u32; 8]), usage: wgpu::BufferUsages::STORAGE });
    let (atlas, sampler) = make_texture_array(device);
    let output_size = core::mem::size_of::<NativeGiMaterialEvaluationRecord>() as u64;
    let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: output_size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let group0 = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[
        wgpu::BindGroupEntry { binding: 0, resource: trace.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 1, resource: config_buffer.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 2, resource: evaluations.as_entire_binding() },
    ] });
    let group1 = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(1), entries: &[
        wgpu::BindGroupEntry { binding: 0, resource: headers.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 1, resource: parameters.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 2, resource: rows.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 5, resource: page_table.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 6, resource: vt_config.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&atlas) },
        wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&sampler) },
    ] });
    let group2 = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(2), entries: &[wgpu::BindGroupEntry { binding: 0, resource: execution.as_entire_binding() }] });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group0, &[]);
        pass.set_bind_group(1, &group1, &[]);
        pass.set_bind_group(2, &group2, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&evaluations, 0, &readback_buffer, 0, output_size);
    queue.submit([encoder.finish()]);
    bytemuck::pod_read_unaligned(&readback(device, &readback_buffer, output_size))
}

fn run_adapter(adapter: &wgpu::Adapter, unpacker: &str, composite: &str, evaluator: &str) {
    let info = adapter.get_info();
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("Prism material acceptance"), ..Default::default() }))
        .unwrap_or_else(|error| panic!("{} device request failed: {error}", identity(&info)));
    let surface = GpuSurfaceParameters::default();
    let mask = LobeMask::default();
    let packed = SurfaceParameterBlock::from_full(&surface, mask).pack();
    let header = GpuMaterialHeader {
        generation: 7,
        revision: 3,
        parameter_size: (packed.len() * 4) as u32,
        is_active: 1,
        material_epoch_low: 11,
        execution_plan_index: 0,
        execution_program_index: 0,
        execution_package_index: 0,
        execution_permutation_low: 0,
        execution_permutation_high: 0,
        ..GpuMaterialHeader::default()
    };
    let unpacked = dispatch_unpack(&device, &queue, unpacker, &packed, mask);
    assert_eq!(unpacked, [0.8, 0.8, 0.8, 0.0]);
    let composited = dispatch_composite(&device, &queue, composite, &header, &packed);
    assert_eq!(composited, [0.8, 0.8, 0.8, 1.0]);
    let evaluation = dispatch_evaluator(&device, &queue, evaluator, &header, &packed);
    assert_eq!(evaluation.valid, 1, "Native evaluator must produce a valid proof");
    assert_eq!(evaluation.instance_id, 101);
    assert_eq!(evaluation.geometry_id, 202);
    assert_eq!(evaluation.material_index, 0);
    assert!(evaluation.response_rgb.into_iter().all(|value| value.is_finite() && value >= 0.0));
    eprintln!("PRISM_MATERIAL_ADAPTER backend={:?} status=PASS {}", info.backend, identity(&info));
}

#[test]
fn material_cross_backend_and_adapter_acceptance() {
    let unpacker = link(UNPACKER, "prism_render_material_gpu_tests::material_unpack", false);
    let composite_source = format!(
        "{}\n{}",
        include_str!("../../prism_render_app/src/shaders/composite_material.wesl"),
        COMPOSITE_WRAPPER
    );
    let composite = link(&composite_source, "prism_render_material_gpu_tests::composite", true);
    let evaluator = link(
        include_str!("../../prism_render_app/src/shaders/native_gi_material_evaluator.wesl"),
        "prism_render_material_gpu_tests::native_gi_evaluator",
        false,
    );
    validate(&unpacker);
    validate(&composite);
    validate(&evaluator);

    let mut physical_count = 0usize;
    let mut distinct_adapters = BTreeSet::new();
    let mut missing_backends = Vec::new();
    for backend in BACKENDS {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: backend.mask, ..wgpu::InstanceDescriptor::new_without_display_handle() });
        let adapters = block_on(instance.enumerate_adapters(backend.mask));
        let physical_adapters: Vec<_> = adapters.iter().filter(|adapter| physical(&adapter.get_info())).collect();
        eprintln!("PRISM_MATERIAL_ADAPTER backend={} enumerated={} physical={}", backend.name, adapters.len(), physical_adapters.len());
        if physical_adapters.is_empty() {
            missing_backends.push(backend.name);
            eprintln!("PRISM_MATERIAL_ADAPTER backend={} status=SKIP reason=no_physical_adapter", backend.name);
            continue;
        }
        for adapter in physical_adapters {
            physical_count += 1;
            distinct_adapters.insert(identity(&adapter.get_info()));
            run_adapter(adapter, &unpacker, &composite, &evaluator);
        }
    }
    if required("PRISM_REQUIRE_GPU") && physical_count == 0 {
        panic!("PRISM_REQUIRE_GPU=1: no physical adapter ran material kernel/composite/evaluator");
    }
    if required("PRISM_REQUIRE_BACKEND_MATRIX") && !missing_backends.is_empty() {
        panic!("PRISM_REQUIRE_BACKEND_MATRIX=1: missing physical backends: {}", missing_backends.join(", "));
    }
    if required("PRISM_REQUIRE_MULTI_ADAPTER") && distinct_adapters.len() < 2 {
        panic!("PRISM_REQUIRE_MULTI_ADAPTER=1: observed only {} distinct physical adapter(s)", distinct_adapters.len());
    }
    if physical_count == 0 {
        eprintln!("PRISM_MATERIAL_ADAPTER summary=SKIP reason=no_physical_adapter");
    } else {
        eprintln!("PRISM_MATERIAL_ADAPTER summary=PASS physical_adapters={} distinct_adapters={} missing_backends={}", physical_count, distinct_adapters.len(), missing_backends.join("|"));
    }
}
