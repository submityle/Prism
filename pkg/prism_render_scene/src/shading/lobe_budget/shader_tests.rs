//! WESL link coverage for the shared expensive-lobe sample-budget module.
//!
//! Like the thin-film and specular-AA link tests, this builds a tiny compute
//! entry point that references every exported constant, the `LobeSampleBudget`
//! struct, and every validator, so import visibility, signatures, and type
//! checking are exercised rather than merely parsing the source. Numeric
//! fidelity is guaranteed by exact mirroring of the CPU golden
//! (`prism_render_shading::quality`): the floors, the odd-`>= 3` tap rule, and
//! the clamp/total helpers all follow the same operation order and branches.

use bevy_asset::{uuid::Uuid, AssetId};
use bevy_platform::future::block_on;
use bevy_shader::{Shader, ShaderCache, ShaderCacheError, ShaderCacheSource, ValidateShader};
use prism_render_shading::{
    evaluate_subsurface_direct_with_budget, DirectLightSample, LobeSampleBudget, ShadingFrame,
    ShadingQuality, SurfaceSample,
};
use std::mem::size_of;
use wgpu::util::{BufferInitDescriptor, DeviceExt};

fn load_source(
    _: &(),
    source: ShaderCacheSource,
    _: &ValidateShader,
) -> Result<String, ShaderCacheError> {
    match source {
        ShaderCacheSource::Wgsl(source) => Ok(source),
        ShaderCacheSource::SpirV(_) => unreachable!("lobe-budget shaders are WESL"),
    }
}

fn shader_id(tag: u128) -> AssetId<Shader> {
    AssetId::Uuid {
        uuid: Uuid::from_u128(tag),
    }
}

const LINK_TEST_SOURCE: &str = r#"
import prism_render_scene::shaders::lobe_budget::{
    LB_MIN_SSS_TAPS, LB_MIN_PREINTEGRATION_STEPS, LB_MIN_TRANSLUCENCY_SAMPLES,
    LB_MIN_MULTISCATTER_DIR, LB_MIN_MULTISCATTER_MARCH,
    LobeSampleBudget,
    lb_clamp_min,
    lb_force_odd_at_least_three,
    lb_clamped,
    lb_total_samples,
    lb_uploaded,
    lb_uploaded_revision,
    lb_uploaded_total_samples,
    lb_expensive_lobe_limit,
};

@group(0) @binding(0)
var<storage, read_write> output: array<u32>;

@compute @workgroup_size(1)
fn lobe_budget_link_test(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x != 0u) {
        return;
    }

    let fixed = lb_uploaded();

    output[0] = fixed.sss_separable_taps;
    output[1] = fixed.sss_preintegration_steps;
    output[2] = fixed.translucency_profile_samples;
    output[3] = fixed.multiscatter_dir_samples;
    output[4] = fixed.multiscatter_march_samples;
    output[5] = lb_total_samples(fixed);
    output[6] = lb_force_odd_at_least_three(8u);
    output[7] = lb_clamp_min(0u, LB_MIN_PREINTEGRATION_STEPS);
    output[8] = LB_MIN_SSS_TAPS;
    output[9] = LB_MIN_TRANSLUCENCY_SAMPLES;
    output[10] = LB_MIN_MULTISCATTER_DIR;
    output[11] = LB_MIN_MULTISCATTER_MARCH;
    output[12] = lb_uploaded_revision();
    output[13] = lb_uploaded_total_samples();
    output[14] = lb_expensive_lobe_limit();
}
"#;

const GPU_BUDGET_CONSUMER_SOURCE: &str = r#"
import prism_render_scene::shaders::lobe_budget::{
    lb_uploaded,
    lb_uploaded_revision,
    lb_uploaded_total_samples,
    lb_expensive_lobe_limit,
    lb_total_samples,
};
import prism_render_scene::shaders::lobe_sampling::{
    LS_SEED_SALT,
    ls_full_evaluations,
    ls_select_expensive_lobe_factors,
};

@group(0) @binding(0)
var<storage, read_write> output: array<u32>;

@compute @workgroup_size(1)
fn lobe_budget_gpu_consumer(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x != 0u) {
        return;
    }

    let budget = lb_uploaded();
    let limit = lb_expensive_lobe_limit();
    let factors = ls_select_expensive_lobe_factors(
        vec2<f32>(0.5, 1.0),
        limit,
        vec2<u32>(17u, 29u),
        3u,
        0u,
        LS_SEED_SALT,
    );
    output[0] = budget.sss_separable_taps;
    output[1] = budget.sss_preintegration_steps;
    output[2] = budget.translucency_profile_samples;
    output[3] = budget.multiscatter_dir_samples;
    output[4] = budget.multiscatter_march_samples;
    output[5] = lb_total_samples(budget);
    output[6] = lb_uploaded_revision();
    output[7] = limit;
    output[8] = bitcast<u32>(factors.x);
    output[9] = bitcast<u32>(factors.y);
    output[10] = ls_full_evaluations(limit, 2u);
    output[11] = lb_uploaded_total_samples();
}
"#;

const GPU_SSS_CONSUMER_SOURCE: &str = r#"
import prism_render_scene::shaders::brdf::{
    SurfaceSample,
    ShadingFrame,
    DirectLightSample,
};
import prism_render_scene::shaders::subsurface::{
    subsurface_direct,
};

@group(0) @binding(0)
var<storage, read_write> output: array<vec4<f32>>;

@compute @workgroup_size(1)
fn lobe_budget_sss_consumer(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x != 0u) {
        return;
    }

    var surface: SurfaceSample;
    surface.base_color = vec3<f32>(0.75, 0.45, 0.25);
    surface.base_weight = 1.0;
    surface.perceptual_roughness = 0.5;
    surface.specular_color = vec3<f32>(1.0);
    surface.specular_ior = 1.5;
    surface.subsurface = 0.8;
    surface.subsurface_color = vec3<f32>(0.9, 0.7, 0.5);
    surface.subsurface_radius = 2.0;
    surface.subsurface_radius_scale = vec3<f32>(0.6, 1.0, 1.4);
    surface.thickness = 0.2;

    var frame: ShadingFrame;
    frame.normal = vec3<f32>(0.0, 1.0, 0.0);
    frame.view = vec3<f32>(0.0, 1.0, 0.0);
    frame.tangent = vec3<f32>(1.0, 0.0, 0.0);
    frame.bitangent = vec3<f32>(0.0, 0.0, -1.0);

    var front_light: DirectLightSample;
    front_light.direction = vec3<f32>(0.9949874, 0.1, 0.0);
    front_light.illuminance = vec3<f32>(1.0);
    front_light.visibility = 1.0;

    var back_light: DirectLightSample;
    back_light.direction = vec3<f32>(0.0, -1.0, 0.0);
    back_light.illuminance = vec3<f32>(1.0);
    back_light.visibility = 1.0;

    output[0] = vec4<f32>(subsurface_direct(surface, frame, front_light), 1.0);
    output[1] = vec4<f32>(subsurface_direct(surface, frame, back_light), 1.0);
}
"#;

/// Links the shared module through a real compute entry point, exercising every
/// exported item so none can disappear behind dead-code elimination.
#[test]
fn lobe_budget_wesl_compiles_and_links_every_helper() {
    let mut cache = ShaderCache::new((), load_source);

    let module = shader_id(0x5052_4953_4d5f_4c42_5544_4745_5f00_0001);
    cache.set_shader(
        module,
        Shader::from_wesl(
            include_str!("../../shaders/lobe_budget.wesl"),
            "embedded://prism_render_scene/shaders/lobe_budget.wesl",
        ),
    );

    let link_test = shader_id(0x5052_4953_4d5f_4c42_5544_4745_5f00_0002);
    cache.set_shader(
        link_test,
        Shader::from_wesl(
            LINK_TEST_SOURCE,
            "embedded://prism_render_scene/shading/lobe_budget/link_test.wesl",
        ),
    );

    cache.get(0, link_test, &[]).unwrap_or_else(|error| {
        panic!("lobe_budget.wesl failed to compile/link every helper: {error}")
    });
}

fn gpu_consumer_wgsl() -> String {
    let mut cache = ShaderCache::new((), load_source);
    for (id, source, path) in [
        (
            shader_id(0x5052_4953_4d5f_4c42_5341_4d50_0001),
            include_str!("../../shaders/lobe_sampling.wesl"),
            "embedded://prism_render_scene/shaders/lobe_sampling.wesl",
        ),
        (
            shader_id(0x5052_4953_4d5f_4c42_5544_4745_0003),
            include_str!("../../shaders/lobe_budget.wesl"),
            "embedded://prism_render_scene/shaders/lobe_budget.wesl",
        ),
        (
            shader_id(0x5052_4953_4d5f_4c42_4750_5500_0001),
            GPU_BUDGET_CONSUMER_SOURCE,
            "embedded://prism_render_scene/shading/lobe_budget/gpu_consumer.wesl",
        ),
    ] {
        cache.set_shader(id, Shader::from_wesl(source, path));
    }
    let id = shader_id(0x5052_4953_4d5f_4c42_4750_5500_0001);
    (*cache
        .get(0, id, &[])
        .unwrap_or_else(|error| panic!("GPU lobe-budget consumer failed to link: {error}")))
    .clone()
}

fn gpu_sss_consumer_wgsl() -> String {
    let mut cache = ShaderCache::new((), load_source);
    for (id, source, path) in [
        (
            shader_id(0x5052_4953_4d5f_5353_5354_414e_0001),
            include_str!("../../shaders/tangent.wesl"),
            "embedded://prism_render_scene/shaders/tangent.wesl",
        ),
        (
            shader_id(0x5052_4953_4d5f_5353_534c_4954_0002),
            include_str!("../../shaders/lighting.wesl"),
            "embedded://prism_render_scene/shaders/lighting.wesl",
        ),
        (
            shader_id(0x5052_4953_4d5f_5353_5350_4141_0003),
            include_str!("../../shaders/specular_aa.wesl"),
            "embedded://prism_render_scene/shaders/specular_aa.wesl",
        ),
        (
            shader_id(0x5052_4953_4d5f_5353_5354_4649_0004),
            include_str!("../../shaders/thin_film.wesl"),
            "embedded://prism_render_scene/shaders/thin_film.wesl",
        ),
        (
            shader_id(0x5052_4953_4d5f_5353_5347_4c49_0005),
            include_str!("../../shaders/glint.wesl"),
            "embedded://prism_render_scene/shaders/glint.wesl",
        ),
        (
            shader_id(0x5052_4953_4d5f_5353_5342_5544_0006),
            include_str!("../../shaders/lobe_budget.wesl"),
            "embedded://prism_render_scene/shaders/lobe_budget.wesl",
        ),
        (
            shader_id(0x5052_4953_4d5f_5353_5342_5244_0007),
            include_str!("../../shaders/brdf.wesl"),
            "embedded://prism_render_scene/shaders/brdf.wesl",
        ),
        (
            shader_id(0x5052_4953_4d5f_5353_5353_5542_0008),
            include_str!("../../shaders/subsurface.wesl"),
            "embedded://prism_render_scene/shaders/subsurface.wesl",
        ),
        (
            shader_id(0x5052_4953_4d5f_5353_5347_5055_0009),
            GPU_SSS_CONSUMER_SOURCE,
            "embedded://prism_render_scene/shading/lobe_budget/sss_consumer.wesl",
        ),
    ] {
        cache.set_shader(id, Shader::from_wesl(source, path));
    }
    let id = shader_id(0x5052_4953_4d5f_5353_5347_5055_0009);
    (*cache
        .get(0, id, &[])
        .unwrap_or_else(|error| panic!("production SSS consumer failed to link: {error}")))
    .clone()
}

fn find_entry_point(wgsl: &str, needle: &str) -> String {
    for line in wgsl.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("fn ")
            && let Some(paren) = rest.find('(')
        {
            let name = &rest[..paren];
            if name.contains(needle) {
                return name.to_owned();
            }
        }
    }
    panic!("compiled WGSL has no entry point containing `{needle}`");
}

fn gpu_unavailable(reason: impl std::fmt::Display) -> Option<(wgpu::Device, wgpu::Queue)> {
    assert!(
        std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
        "PRISM_REQUIRE_GPU: lobe-budget GPU gate failed: {reason}"
    );
    eprintln!("lobe-budget GPU test skipped: {reason}");
    None
}

fn gpu_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::DX12,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = match block_on(instance.request_adapter(&Default::default())) {
        Ok(adapter) => adapter,
        Err(error) => return gpu_unavailable(error),
    };
    let info = adapter.get_info();
    if !matches!(
        info.device_type,
        wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu
    ) {
        return gpu_unavailable(format!("adapter is not physical GPU hardware: {info:?}"));
    }
    if adapter.limits().max_bind_groups < 8 {
        return gpu_unavailable(format!(
            "production lobe budget requires group 7, adapter limits are {:?}",
            adapter.limits()
        ));
    }
    let mut required_limits = wgpu::Limits::default();
    required_limits.max_bind_groups = 8;
    match block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("prism lobe-budget GPU consumption test"),
        required_limits,
        ..Default::default()
    })) {
        Ok(pair) => {
            eprintln!(
                "lobe-budget GPU adapter: {} / {:?} / {:?}",
                info.name, info.backend, info.device_type
            );
            Some(pair)
        }
        Err(error) => gpu_unavailable(error),
    }
}

fn dispatch_budget(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipeline: &wgpu::ComputePipeline,
    budget: &super::GpuLobeSampleBudget,
) -> [u32; 12] {
    let output = device.create_buffer_init(&BufferInitDescriptor {
        label: Some("lobe-budget GPU output"),
        contents: bytemuck::bytes_of(&[0u32; 12]),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let uniform = device.create_buffer_init(&BufferInitDescriptor {
        label: Some("lobe-budget GPU uniform"),
        contents: bytemuck::bytes_of(budget),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let output_layout = pipeline.get_bind_group_layout(0);
    let output_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lobe-budget GPU output group"),
        layout: &output_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: output.as_entire_binding(),
        }],
    });
    let budget_layout = pipeline.get_bind_group_layout(7);
    let budget_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lobe-budget GPU uniform group"),
        layout: &budget_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 9,
            resource: uniform.as_entire_binding(),
        }],
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("lobe-budget GPU readback"),
        size: (12 * size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("lobe-budget GPU encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("lobe-budget GPU consumer"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &output_group, &[]);
        pass.set_bind_group(7, &budget_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, (12 * size_of::<u32>()) as u64);
    queue.submit([encoder.finish()]);

    readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("lobe-budget GPU dispatch should complete");
    let mapped = readback
        .slice(..)
        .get_mapped_range()
        .expect("lobe-budget GPU readback should be mapped");
    let result = bytemuck::cast_slice::<u8, u32>(&mapped)
        .try_into()
        .expect("lobe-budget GPU output has twelve words");
    drop(mapped);
    readback.unmap();
    result
}

fn dispatch_sss(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipeline: &wgpu::ComputePipeline,
    budget: &super::GpuLobeSampleBudget,
) -> [[f32; 3]; 2] {
    let output = device.create_buffer_init(&BufferInitDescriptor {
        label: Some("SSS budget GPU output"),
        contents: bytemuck::bytes_of(&[0.0f32; 8]),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let uniform = device.create_buffer_init(&BufferInitDescriptor {
        label: Some("SSS budget GPU uniform"),
        contents: bytemuck::bytes_of(budget),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let output_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("SSS budget GPU output group"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: output.as_entire_binding(),
        }],
    });
    let budget_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("SSS budget GPU uniform group"),
        layout: &pipeline.get_bind_group_layout(7),
        entries: &[wgpu::BindGroupEntry {
            binding: 9,
            resource: uniform.as_entire_binding(),
        }],
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("SSS budget GPU readback"),
        size: (8 * size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("SSS budget GPU encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("production SSS budget consumer"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &output_group, &[]);
        pass.set_bind_group(7, &budget_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, (8 * size_of::<f32>()) as u64);
    queue.submit([encoder.finish()]);

    readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("production SSS GPU dispatch should complete");
    let mapped = readback
        .slice(..)
        .get_mapped_range()
        .expect("production SSS GPU readback should be mapped");
    let rgba: [f32; 8] = bytemuck::cast_slice::<u8, f32>(&mapped)
        .try_into()
        .expect("production SSS GPU output has two RGBA values");
    drop(mapped);
    readback.unmap();
    [[rgba[0], rgba[1], rgba[2]], [rgba[4], rgba[5], rgba[6]]]
}

fn sss_fixture() -> (
    SurfaceSample,
    ShadingFrame,
    DirectLightSample,
    DirectLightSample,
) {
    let surface = SurfaceSample {
        base_color: [0.75, 0.45, 0.25],
        base_weight: 1.0,
        perceptual_roughness: 0.5,
        specular_weight: 0.0,
        specular_color: [1.0; 3],
        specular_ior: 1.5,
        subsurface: 0.8,
        subsurface_color: [0.9, 0.7, 0.5],
        subsurface_radius: 2.0,
        subsurface_radius_scale: [0.6, 1.0, 1.4],
        thickness: 0.2,
        ..Default::default()
    };
    let frame = ShadingFrame {
        normal: [0.0, 1.0, 0.0],
        view: [0.0, 1.0, 0.0],
        tangent: [1.0, 0.0, 0.0],
        bitangent: [0.0, 0.0, -1.0],
    };
    let front_light = DirectLightSample {
        // Near the terminator, the low-step Penner quadrature has a measurable
        // error; a smooth, front-facing fixture masks that count's effect.
        direction: [0.9949874, 0.1, 0.0],
        illuminance: [1.0; 3],
        visibility: 1.0,
    };
    let back_light = DirectLightSample {
        direction: [0.0, -1.0, 0.0],
        illuminance: [1.0; 3],
        visibility: 1.0,
    };
    (surface, frame, front_light, back_light)
}

fn sss_budgets() -> (
    LobeSampleBudget,
    LobeSampleBudget,
    LobeSampleBudget,
    LobeSampleBudget,
) {
    let high = ShadingQuality::High.budget();
    let low_taps = LobeSampleBudget {
        sss_separable_taps: LobeSampleBudget::MIN_SSS_TAPS,
        ..high
    };
    let low_preintegration = LobeSampleBudget {
        sss_preintegration_steps: LobeSampleBudget::MIN_PREINTEGRATION_STEPS,
        ..high
    };
    let low_translucency = LobeSampleBudget {
        translucency_profile_samples: LobeSampleBudget::MIN_TRANSLUCENCY_SAMPLES,
        ..high
    };
    (high, low_taps, low_preintegration, low_translucency)
}

fn assert_rgb_close(actual: [f32; 3], expected: [f32; 3], tolerance: f32) {
    for channel in 0..3 {
        let delta = (actual[channel] - expected[channel]).abs();
        assert!(
            delta <= tolerance,
            "channel {channel}: actual={} expected={} delta={} tolerance={}",
            actual[channel],
            expected[channel],
            delta,
            tolerance,
        );
    }
}

#[test]
fn production_p1e_budget_call_chain_is_live() {
    let brdf = include_str!("../../shaders/brdf.wesl");
    let subsurface = include_str!("../../shaders/subsurface.wesl");
    let resolve = include_str!("../../shaders/shading_resolve.wesl");

    assert!(subsurface
        .contains("return subsurface_direct_with_budget(surface, frame, light, lb_uploaded());"));
    assert!(subsurface.contains(
        "transmitted[c] = transmitted[c] * brdf_sss_translucency_factor(surface, budget, c);"
    ));
    // Check each consumer's own loop, not unrelated loops elsewhere in BRDF.
    let function = |name: &str| {
        brdf.split_once(&format!("fn {name}("))
            .unwrap_or_else(|| panic!("missing production function {name}"))
            .1
            .split("\nfn ")
            .next()
            .unwrap()
    };
    for (name, bound) in [
        (
            "brdf_sss_budget_quality",
            "let count = max(budget.sss_separable_taps, 3u);",
        ),
        (
            "brdf_sss_preintegrated_channel",
            "let count = max(steps, 1u);",
        ),
        ("brdf_sss_profile_energy", "let count = max(samples, 1u);"),
    ] {
        let body = function(name);
        assert!(body.contains(bound), "{name} must use its runtime count");
        assert!(
            body.contains("for (var i = 0u; i < count; i = i + 1u)"),
            "{name} must perform count-dependent work",
        );
    }
    assert!(function("brdf_sss_budget_quality").contains("budget.sss_preintegration_steps,"));
    assert!(
        brdf.contains("brdf_sss_profile_energy(d, albedo, budget.translucency_profile_samples)")
    );
    assert!(function("principled_direct_channels_with").contains("let budget = lb_uploaded();"));
    assert!(resolve.contains("principled_direct_channels_with(lit, frame, direct, pre)"));
    assert!(
        resolve
            .matches("subsurface_direct(lit, frame, to_direct_sample(sample))")
            .count()
            >= 2
    );
}

#[test]
fn production_budget_layout_is_shared_by_resolve_variants() {
    // The typed auxiliary-layout tests check binding 9's actual descriptor.
    // Also lock the constructor/relink paths to that same eight-group layout;
    // a valid descriptor alone cannot guard a divergent pipeline variant.
    let pipeline = include_str!("../resolve/pipeline.rs");
    let layouts = pipeline
        .split_once("let layout_descriptors: [BindGroupLayoutDescriptor; 8] = [")
        .unwrap()
        .1
        .split_once("];")
        .unwrap()
        .0;
    let descriptors: Vec<_> = layouts
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with("//"))
        .collect();
    assert_eq!(descriptors.len(), 8);
    assert_eq!(descriptors[7], "area_descriptor,");
    assert!(pipeline.contains(
        "queue_resolve_pipeline(&cache, layout, shader.clone(), material_bindings.bindless())"
    ));
    let queue = pipeline
        .split_once("fn queue_resolve_pipeline(")
        .unwrap()
        .1
        .split_once("pub(crate) fn refresh_shading_resolve_pipeline(")
        .unwrap()
        .0;
    assert!(queue.contains("layout: [BindGroupLayoutDescriptor; 8]"));
    assert!(queue.contains("layout: layout.into(),"));
    assert!(queue.contains(
        "shader_defs: vec![ShaderDefVal::Bool(\"MATERIAL_BINDLESS\".into(), bindless)],"
    ));
    let refresh = pipeline
        .split_once("pub(crate) fn refresh_shading_resolve_pipeline(")
        .unwrap()
        .1;
    assert!(refresh.contains("pipeline.layout_descriptors.clone(),"));
    assert!(refresh.contains("pipeline.bindless,"));
}

#[test]
fn cpu_production_sss_consumes_each_budget_field() {
    let (surface, frame, front_light, back_light) = sss_fixture();
    let (high, low_taps, low_preintegration, low_translucency) = sss_budgets();
    let high_front = evaluate_subsurface_direct_with_budget(surface, frame, front_light, &high);
    let low_taps_front =
        evaluate_subsurface_direct_with_budget(surface, frame, front_light, &low_taps);
    let low_preintegration_front =
        evaluate_subsurface_direct_with_budget(surface, frame, front_light, &low_preintegration);
    let high_back = evaluate_subsurface_direct_with_budget(surface, frame, back_light, &high);
    let low_translucency_back =
        evaluate_subsurface_direct_with_budget(surface, frame, back_light, &low_translucency);

    assert!(
        (0..3).any(|channel| (low_taps_front[channel] - high_front[channel]).abs() > 1.0e-5),
        "separable tap count must change production output: low={low_taps_front:?} high={high_front:?}"
    );
    assert!(
        (0..3).any(|channel| {
            (low_preintegration_front[channel] - high_front[channel]).abs() > 1.0e-5
        }),
        "preintegration step count must change production output: low={low_preintegration_front:?} high={high_front:?}"
    );
    assert!(
        (0..3).all(|channel| {
            (low_translucency_back[channel] - high_back[channel]).abs() > 1.0e-3
        }),
        "translucency sample count must change production output: low={low_translucency_back:?} high={high_back:?}"
    );
}

#[test]
fn production_sss_budget_wesl_compiles_and_links() {
    let wgsl = gpu_sss_consumer_wgsl();
    assert!(wgsl.contains("lobe_budget_sss_consumer"));
}

#[test]
fn p1e_sss_sample_counts_drive_production_gpu_loops_and_match_cpu() {
    let wgsl = gpu_sss_consumer_wgsl();
    let entry = find_entry_point(&wgsl, "lobe_budget_sss_consumer");
    let Some((device, queue)) = gpu_device() else {
        return;
    };
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("linked production SSS budget consumer"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("linked production SSS budget consumer"),
        layout: None,
        module: &module,
        entry_point: Some(&entry),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let (surface, frame, front_light, back_light) = sss_fixture();
    let (high, low_taps, low_preintegration, low_translucency) = sss_budgets();
    let cases = [high, low_taps, low_preintegration, low_translucency];
    let mut gpu = Vec::with_capacity(cases.len());
    for (revision, budget) in cases.into_iter().enumerate() {
        gpu.push(dispatch_sss(
            &device,
            &queue,
            &pipeline,
            &super::GpuLobeSampleBudget::from_budget(
                ShadingQuality::High,
                budget,
                100 + revision as u32,
            ),
        ));
    }

    for (budget, actual) in cases.into_iter().zip(&gpu) {
        let expected_front =
            evaluate_subsurface_direct_with_budget(surface, frame, front_light, &budget);
        let expected_back =
            evaluate_subsurface_direct_with_budget(surface, frame, back_light, &budget);
        assert_rgb_close(actual[0], expected_front, 2.0e-4);
        assert_rgb_close(actual[1], expected_back, 2.0e-4);
    }

    eprintln!(
        "SSS budget GPU readback: budgets={cases:?}; high={:?}; low_taps={:?}; low_steps={:?}; low_profile={:?}",
        gpu[0], gpu[1], gpu[2], gpu[3],
    );

    assert!(
        (0..3).any(|channel| (gpu[1][0][channel] - gpu[0][0][channel]).abs() > 1.0e-5),
        "GPU separable tap count must change front-lit production output: high={:?} low={:?}",
        gpu[0][0],
        gpu[1][0],
    );
    assert!(
        (0..3).any(|channel| (gpu[2][0][channel] - gpu[0][0][channel]).abs() > 1.0e-5),
        "GPU preintegration step count must change front-lit production output: high={:?} low={:?}",
        gpu[0][0],
        gpu[2][0],
    );
    assert!(
        (0..3).all(|channel| (gpu[3][1][channel] - gpu[0][1][channel]).abs() > 1.0e-3),
        "GPU translucency sample count must change back-lit production output: high={:?} low={:?}",
        gpu[0][1],
        gpu[3][1],
    );
}

/// Executes the real budget and lobe-sampling WESL modules on a physical GPU.
/// The canonical High budget evaluates both live expensive lobes in full;
/// scaling the same tier down changes both the reported work count and the
/// glint mixture state read back from the shader.
#[test]
fn lobe_budget_gpu_uniform_changes_expensive_lobe_work_and_output() {
    let wgsl = gpu_consumer_wgsl();
    let entry = find_entry_point(&wgsl, "lobe_budget_gpu_consumer");
    let Some((device, queue)) = gpu_device() else {
        return;
    };
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("linked production lobe-budget consumer"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("linked production lobe-budget consumer"),
        layout: None,
        module: &module,
        entry_point: Some(&entry),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let canonical = ShadingQuality::High.budget();
    let scaled = canonical.with_global_scale(0.5);
    let full = dispatch_budget(
        &device,
        &queue,
        &pipeline,
        &super::GpuLobeSampleBudget::from_budget(ShadingQuality::High, canonical, 41),
    );
    let reduced = dispatch_budget(
        &device,
        &queue,
        &pipeline,
        &super::GpuLobeSampleBudget::from_budget(ShadingQuality::High, scaled, 42),
    );

    let canonical_words = [
        canonical.sss_separable_taps,
        canonical.sss_preintegration_steps,
        canonical.translucency_profile_samples,
        canonical.multiscatter_dir_samples,
        canonical.multiscatter_march_samples,
    ];
    let scaled_words = [
        scaled.sss_separable_taps,
        scaled.sss_preintegration_steps,
        scaled.translucency_profile_samples,
        scaled.multiscatter_dir_samples,
        scaled.multiscatter_march_samples,
    ];
    assert_eq!(full[..5], canonical_words);
    assert_eq!(full[5], canonical.total_samples());
    assert_eq!(full[6], 41);
    assert_eq!(full[7], u32::MAX);
    assert_eq!(f32::from_bits(full[8]), -1.0);
    assert_eq!(f32::from_bits(full[9]), 1.0);
    assert_eq!(full[10], 2);
    assert_eq!(full[11], canonical.total_samples());

    assert_eq!(reduced[..5], scaled_words);
    assert_eq!(reduced[5], scaled.total_samples());
    assert_eq!(reduced[6], 42);
    assert_eq!(reduced[7], 1);
    let reduced_glint = f32::from_bits(reduced[8]);
    assert!(reduced_glint == 0.0 || reduced_glint == 1.0);
    assert_eq!(f32::from_bits(reduced[9]), 1.0);
    assert_eq!(reduced[10], 1);
    assert_eq!(reduced[11], scaled.total_samples());
    assert_ne!(full[8], reduced[8]);
    assert_ne!(full[10], reduced[10]);
}
