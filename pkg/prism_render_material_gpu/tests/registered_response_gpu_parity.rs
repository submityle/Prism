//! Real-device parity for the finite registered-response dispatch contract.
//!
//! The test uses the production resolve linker (`registered_source::functions`)
//! and a small, validated two-variant response package. It then dispatches that
//! linked WGSL on a physical adapter, reads the packed response words back, and
//! compares them with an independent CPU oracle. Unknown programs and
//! permutations must retain the production quiet-NaN fail-closed marker; no
//! builtin or hash-color response is permitted.
//!
//! A host without a physical adapter is explicitly unverified. It is allowed to
//! skip for ordinary local runs, but `PRISM_REQUIRE_GPU=1` turns that state into
//! a failure.

#[path = "../../prism_render_shading/tests/fixtures/legacy_shaders/registered_source.rs"]
mod registered_source;

use bytemuck::{Pod, Zeroable};
use futures_lite::future::block_on;
use prism_render_architecture::{
    abi::{AbiHash, AbiVersion},
    shader_package::{
        ArtifactDigest, PermutationSpace, ShaderPackageId, ShaderPackageManifest,
        ShaderPackageVariantManifest,
    },
};
use prism_render_material::{response_source::RESPONSE_FUNCTION_ABI, CompiledEntry};
use std::borrow::Cow;
use std::mem::size_of;
use std::sync::mpsc;
use wgpu::{
    util::DeviceExt, Adapter, AdapterInfo, BackendOptions, Backends, BindGroupDescriptor,
    BindGroupEntry, BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingType,
    BufferBindingType, BufferDescriptor, BufferUsages, CommandEncoderDescriptor,
    ComputePassDescriptor, ComputePipelineDescriptor, Device, DeviceDescriptor, Features, Instance,
    InstanceDescriptor, InstanceFlags, MapMode, PipelineLayoutDescriptor, PollType,
    PowerPreference, RequestAdapterOptions, ShaderModuleDescriptor, ShaderSource, ShaderStages,
};

const PROGRAM_ID: u32 = 41;
const VARIANT_COUNT: usize = 2;
const OUTPUT_WORDS: usize = 16;
const DIFFUSE_IRRADIANCE: [f32; 3] = [0.11, 0.22, 0.33];
const ENVIRONMENT_RADIANCE: [f32; 3] = [0.71, 0.61, 0.51];

/// The compact storage record is expanded into the production response ABI by
/// the probe entry point. Four vec4s keep the storage stride 16-byte aligned.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ProbeCase {
    base_color_opacity: [f32; 4],
    specular_transmission: [f32; 4],
    emissive_luminance: [f32; 4],
    indirect_total: [f32; 4],
    selector: [u32; 4],
}

fn response_bodies() -> Vec<String> {
    vec![
        "return RegisteredResponse(\n            surface.sample.base_color * lighting.indirect_total,\n            lighting.diffuse_irradiance,\n            surface.sample.specular_color * lighting.environment_radiance,\n            vec3<f32>(surface.sample.transmission),\n            surface.sample.emissive * surface.parameters.emission_luminance,\n            surface.parameters.geometry_opacity\n        );"
        .into(),
        "return RegisteredResponse(\n            surface.sample.base_color * lighting.indirect_total + vec3<f32>(0.25, 0.50, 0.75),\n            lighting.diffuse_irradiance * 2.0,\n            surface.sample.specular_color * lighting.environment_radiance + vec3<f32>(0.10, 0.20, 0.30),\n            vec3<f32>(surface.sample.transmission * 2.0),\n            surface.sample.emissive * surface.parameters.emission_luminance + vec3<f32>(0.01, 0.02, 0.03),\n            min(surface.parameters.geometry_opacity + 0.10, 1.0)\n        );"
        .into(),
    ]
}

fn response_manifest() -> ShaderPackageManifest {
    let permutations = PermutationSpace::new([VARIANT_COUNT as u32]);
    ShaderPackageManifest {
        id: ShaderPackageId::new("registered-response-gpu-parity"),
        source_revision: "gpu-parity-v1".into(),
        entry_point: "main".into(),
        abi_version: AbiVersion::from_parts(1, 0),
        abi_hash: AbiHash::from_bytes(RESPONSE_FUNCTION_ABI.as_bytes()),
        variants: ShaderPackageVariantManifest::from_digests(
            &permutations,
            [ArtifactDigest([0x11; 32]), ArtifactDigest([0x22; 32])],
        )
        .expect("parity manifest has exactly two variants"),
    }
}

fn linked_probe_shader() -> String {
    let compiled = CompiledEntry::from_response_wgsl(response_manifest(), response_bodies())
        .expect("finite response source must pass the production ABI validator");
    let module = registered_source::RegisteredModule {
        program_id: PROGRAM_ID,
        compiled: &compiled,
    };
    let dispatch = registered_source::functions(&[module])
        .expect("finite response source must pass the production resolve linker");

    // `functions` is the same response section injected into the native resolve.
    // The probe only supplies its own compact inputs and output buffer; it does
    // not add an alternate response implementation or a builtin fallback.
    format!("{RESPONSE_FUNCTION_ABI}\n{dispatch}\n{PROBE_KERNEL}")
}

const PROBE_KERNEL: &str = r#"
struct ProbeCase {
    base_color_opacity: vec4<f32>,
    specular_transmission: vec4<f32>,
    emissive_luminance: vec4<f32>,
    indirect_total: vec4<f32>,
    selector: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> cases: array<ProbeCase>;
@group(0) @binding(1) var<storage, read_write> output_words: array<f32>;

fn write_response(base: u32, response: RegisteredResponse) {
    output_words[base + 0u] = response.direct.x;
    output_words[base + 1u] = response.direct.y;
    output_words[base + 2u] = response.direct.z;
    output_words[base + 3u] = response.indirect_diffuse.x;
    output_words[base + 4u] = response.indirect_diffuse.y;
    output_words[base + 5u] = response.indirect_diffuse.z;
    output_words[base + 6u] = response.reflection.x;
    output_words[base + 7u] = response.reflection.y;
    output_words[base + 8u] = response.reflection.z;
    output_words[base + 9u] = response.transmission.x;
    output_words[base + 10u] = response.transmission.y;
    output_words[base + 11u] = response.transmission.z;
    output_words[base + 12u] = response.emission.x;
    output_words[base + 13u] = response.emission.y;
    output_words[base + 14u] = response.emission.z;
    output_words[base + 15u] = response.alpha;
}

@compute @workgroup_size(1)
fn registered_response_probe(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&cases) { return; }
    let c = cases[id.x];

    var surface: RegisteredSurfaceData;
    surface.sample.base_color = c.base_color_opacity.xyz;
    surface.sample.specular_color = c.specular_transmission.xyz;
    surface.sample.transmission = c.specular_transmission.w;
    surface.sample.emissive = c.emissive_luminance.xyz;
    surface.parameters.emission_color = c.emissive_luminance;
    surface.parameters.emission_luminance = c.emissive_luminance.w;
    surface.parameters.geometry_opacity = c.base_color_opacity.w;

    var lighting: RegisteredLightingContext;
    lighting.indirect_total = c.indirect_total.xyz;
    lighting.diffuse_irradiance = vec3<f32>(0.11, 0.22, 0.33);
    lighting.environment_radiance = vec3<f32>(0.71, 0.61, 0.51);

    var custom: RegisteredCustomData;
    custom.permutation_low = c.selector.y;
    custom.permutation_high = c.selector.z;

    var view: RegisteredView;
    view.position = vec3<f32>(0.0, 0.0, 1.0);
    view.pixel = vec2<u32>(id.x, 0u);
    view.size = vec2<u32>(arrayLength(&cases), 1u);
    view.frame_index = 0u;

    let response = registered_evaluate(
        surface,
        lighting,
        view,
        custom,
        c.selector.x,
        c.selector.y,
        c.selector.z,
    );
    write_response(id.x * 16u, response);
}
"#;

fn expected(case: ProbeCase) -> [f32; OUTPUT_WORDS] {
    let invalid = || {
        let mut words = [0.0; OUTPUT_WORDS];
        words[0] = f32::from_bits(0x7fc0_0000);
        words
    };
    if case.selector[0] != PROGRAM_ID
        || case.selector[2] != 0
        || case.selector[1] as usize >= VARIANT_COUNT
    {
        return invalid();
    }

    let b = &case.base_color_opacity;
    let s = &case.specular_transmission;
    let e = &case.emissive_luminance;
    let i = &case.indirect_total;
    let mut words = [0.0; OUTPUT_WORDS];
    let variant = case.selector[1];
    let offset = if variant == 0 { 0.0 } else { 0.25 };
    words[0] = b[0] * i[0] + offset;
    words[1] = b[1] * i[1] + if variant == 0 { 0.0 } else { 0.50 };
    words[2] = b[2] * i[2] + if variant == 0 { 0.0 } else { 0.75 };
    words[3..6].copy_from_slice(if variant == 0 {
        &DIFFUSE_IRRADIANCE
    } else {
        &[0.22, 0.44, 0.66]
    });
    words[6] = s[0] * ENVIRONMENT_RADIANCE[0] + if variant == 0 { 0.0 } else { 0.10 };
    words[7] = s[1] * ENVIRONMENT_RADIANCE[1] + if variant == 0 { 0.0 } else { 0.20 };
    words[8] = s[2] * ENVIRONMENT_RADIANCE[2] + if variant == 0 { 0.0 } else { 0.30 };
    let transmission_scale = if variant == 0 { 1.0 } else { 2.0 };
    words[9] = s[3] * transmission_scale;
    words[10] = words[9];
    words[11] = words[9];
    words[12] = e[0] * e[3] + if variant == 0 { 0.0 } else { 0.01 };
    words[13] = e[1] * e[3] + if variant == 0 { 0.0 } else { 0.02 };
    words[14] = e[2] * e[3] + if variant == 0 { 0.0 } else { 0.03 };
    words[15] = if variant == 0 {
        b[3]
    } else {
        (b[3] + 0.10).min(1.0)
    };
    words
}

fn cases() -> Vec<ProbeCase> {
    vec![
        ProbeCase {
            base_color_opacity: [0.42, 0.31, 0.23, 0.64],
            specular_transmission: [0.91, 0.67, 0.38, 0.27],
            emissive_luminance: [0.12, 0.25, 0.07, 1.75],
            indirect_total: [0.80, 0.55, 0.35, 0.0],
            selector: [PROGRAM_ID, 0, 0, 0],
        },
        ProbeCase {
            base_color_opacity: [0.18, 0.73, 0.51, 0.96],
            specular_transmission: [0.22, 0.44, 0.88, 0.61],
            emissive_luminance: [0.33, 0.08, 0.19, 0.45],
            indirect_total: [0.27, 0.63, 0.92, 0.0],
            selector: [PROGRAM_ID, 1, 0, 0],
        },
        // Unknown program: no builtin/hash response may be substituted.
        ProbeCase {
            selector: [999, 0, 0, 0],
            ..ProbeCase::zeroed()
        },
        // Known program but an unregistered low permutation.
        ProbeCase {
            selector: [PROGRAM_ID, VARIANT_COUNT as u32, 0, 0],
            ..ProbeCase::zeroed()
        },
        // A non-zero high word is unresolved even when the low word is valid.
        ProbeCase {
            selector: [PROGRAM_ID, 0, 1, 0],
            ..ProbeCase::zeroed()
        },
    ]
}

fn require_gpu() -> bool {
    std::env::var("PRISM_REQUIRE_GPU").is_ok_and(|value| value == "1")
}

fn physical(info: &AdapterInfo) -> bool {
    matches!(
        info.device_type,
        wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu
    )
}

fn request_physical_adapter(backends: Backends) -> Option<(Instance, Adapter)> {
    let instance = Instance::new(InstanceDescriptor {
        backends,
        flags: InstanceFlags::default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        display: None,
        backend_options: BackendOptions::default(),
    });
    let adapter = block_on(instance.request_adapter(&RequestAdapterOptions {
        power_preference: PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        ..Default::default()
    }))
    .ok()?;
    physical(&adapter.get_info()).then_some((instance, adapter))
}

fn map_readback(device: &Device, buffer: &wgpu::Buffer, bytes: u64) -> Vec<u8> {
    let (sender, receiver) = mpsc::channel();
    buffer
        .slice(..bytes)
        .map_async(MapMode::Read, move |result| {
            sender
                .send(result)
                .expect("registered response map receiver");
        });
    device
        .poll(PollType::wait_indefinitely())
        .expect("registered response readback poll");
    receiver
        .recv()
        .expect("registered response map callback")
        .expect("registered response map success");
    let mapped = buffer
        .slice(..bytes)
        .get_mapped_range()
        .expect("registered response mapped range");
    let bytes = mapped.to_vec();
    drop(mapped);
    buffer.unmap();
    bytes
}

#[test]
fn registered_response_gpu_matches_cpu_and_fails_closed() {
    let selected = request_physical_adapter(Backends::METAL)
        .or_else(|| request_physical_adapter(Backends::METAL | Backends::VULKAN | Backends::DX12));
    let Some((_instance, adapter)) = selected else {
        assert!(
            !require_gpu(),
            "PRISM_REQUIRE_GPU=1: no physical adapter found"
        );
        eprintln!("skipping registered response GPU parity: no physical adapter");
        return;
    };
    let info = adapter.get_info();
    eprintln!(
        "registered response GPU parity adapter: backend={:?}, name={}, type={:?}",
        info.backend, info.name, info.device_type
    );
    assert!(
        physical(&info),
        "registered response parity requires a physical GPU"
    );

    let (device, queue) = block_on(adapter.request_device(&DeviceDescriptor {
        label: Some("registered response parity"),
        required_features: Features::empty(),
        required_limits: wgpu::Limits::downlevel_defaults(),
        experimental_features: Default::default(),
        memory_hints: Default::default(),
        trace: Default::default(),
    }))
    .expect("physical adapter device");
    let module = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("registered response parity linked resolve"),
        source: ShaderSource::Wgsl(Cow::Owned(linked_probe_shader())),
    });
    let pipeline = {
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("registered response parity layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("registered response parity pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("registered response parity pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("registered_response_probe"),
            compilation_options: Default::default(),
            cache: None,
        });
        (layout, pipeline)
    };

    let input_cases = cases();
    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("registered response parity inputs"),
        contents: bytemuck::cast_slice(&input_cases),
        usage: BufferUsages::STORAGE,
    });
    let output_bytes = (input_cases.len() * OUTPUT_WORDS * size_of::<f32>()) as u64;
    let output = device.create_buffer(&BufferDescriptor {
        label: Some("registered response parity output"),
        size: output_bytes,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&BufferDescriptor {
        label: Some("registered response parity readback"),
        size: output_bytes,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind_group = device.create_bind_group(&BindGroupDescriptor {
        label: Some("registered response parity bind group"),
        layout: &pipeline.0,
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
        ],
    });

    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("registered response parity encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("registered response parity dispatch"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline.1);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(input_cases.len() as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, output_bytes);
    queue.submit([encoder.finish()]);

    let bytes = map_readback(&device, &readback, output_bytes);
    let gpu: Vec<f32> = bytes
        .chunks_exact(size_of::<f32>())
        .map(|word| f32::from_le_bytes(word.try_into().expect("f32 word")))
        .collect();
    assert_eq!(gpu.len(), input_cases.len() * OUTPUT_WORDS);

    for (index, case) in input_cases.into_iter().enumerate() {
        let got = &gpu[index * OUTPUT_WORDS..(index + 1) * OUTPUT_WORDS];
        let want = expected(case);
        if want[0].is_nan() {
            assert!(
                got[0].is_nan(),
                "case {index}: unresolved response was not NaN-marked: {got:?}"
            );
            assert!(
                got[1..].iter().all(|value| value.to_bits() == 0),
                "case {index}: unresolved response leaked a fallback payload: {got:?}"
            );
        } else {
            for (word, (&actual, &expected)) in got.iter().zip(want.iter()).enumerate() {
                let tolerance = 2.0e-6 * expected.abs().max(1.0);
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "case {index} word {word}: GPU {actual:?} != CPU {expected:?} (tol {tolerance})"
                );
            }
        }
    }
}
