// Physical-GPU acceptance for the hit point's shadow atlas binding.
//
// Two claims can only be settled on a real adapter:
//
// 1. the evaluator's new group-1 entries — a `Depth` `D2Array` texture and a
//    `Comparison` sampler — are accepted by a pipeline layout that declares
//    them, and `textureSampleCompareLevel` on a depth *array* returns the
//    comparison the CPU mirror assumes (a stored depth in front of the
//    reference hides the receiver, a far/empty texel does not);
// 2. the production evaluator shader, with the whole shadow decode and sampling
//    path in it, still links against the layout the device built, which now
//    carries bindings 10 and 11.
//
// The arithmetic itself is held by `gi_hit_shadow_mirror`; this file is the
// hardware half. Without a hardware adapter the tests print a SKIP and return,
// unless `PRISM_REQUIRE_GPU=1` is set.

use std::sync::Arc;

use prism_render_driver as rhi;
use prism_render_driver::{
    BufferDescriptor, BufferUsages, ComputeCommand, Extent3d, ImageDataLayout, RenderDevice,
    TextureWrite,
};
use prism_render_driver_wgpu::{
    HardwareDeviceError, WgpuDevice, WgpuInstance, WgpuQueue, require_hardware_gpu,
};

/// Probe shader: the smallest consumer of the two new bindings.
///
/// It writes the comparison result for a reference depth of 0.75 against layer
/// 0 (a caster plane at 0.6) and layer 1 (an empty, far layer). This is deliberately
/// not the evaluator: it isolates the *binding and sampler* contract from the
/// incident-lighting arithmetic.
const PROBE_WGSL: &str = r#"
@group(0) @binding(0) var atlas: texture_depth_2d_array;
@group(0) @binding(1) var comparison: sampler_comparison;
@group(0) @binding(2) var<storage, read_write> out: array<f32, 2>;

@compute @workgroup_size(1)
fn main() {
    out[0] = textureSampleCompareLevel(atlas, comparison, vec2<f32>(0.5, 0.5), 0, 0.75);
    out[1] = textureSampleCompareLevel(atlas, comparison, vec2<f32>(0.5, 0.5), 1, 0.75);
}
"#;

const ATLAS_SIZE: u32 = 4;
/// Depth a caster pass clears a face to when a caster covers it.
const CASTER_DEPTH: f32 = 0.6;
/// Depth of an untouched face: nothing was drawn there.
const EMPTY_DEPTH: f32 = 1.0;

fn hardware_device() -> Option<(Arc<WgpuDevice>, WgpuQueue)> {
    match WgpuInstance::new().request_default_hardware_device() {
        Ok((device, queue)) => Some((Arc::new(device), queue)),
        Err(HardwareDeviceError::NoAdapter) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1 but no physical adapter was found"
            );
            eprintln!("SKIPPED hit-shadow atlas binding: no adapter");
            None
        }
        Err(HardwareDeviceError::NonHardware(evidence)) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1 requires a physical GPU: {evidence}"
            );
            eprintln!("SKIPPED hit-shadow atlas binding: {evidence}");
            None
        }
        Err(HardwareDeviceError::Device(error)) => {
            panic!("hardware GPU device creation failed: {error}")
        }
    }
}

#[test]
fn hardware_shadow_atlas_samples_a_depth_array_with_a_comparison_sampler() {
    let Some((device, queue)) = hardware_device() else {
        return;
    };

    // A two-layer depth atlas in the shape the caster pass publishes: layer 0
    // was rendered (a caster plane at 0.6), layer 1 was never touched (far).
    // Depth formats reject `write_texture`, so each layer is established by a
    // pass clear, which is also how the real caster pass begins.
    let atlas = device.create_texture(&rhi::TextureDescriptor {
        label: Some("hit-shadow-atlas-probe".into()),
        size: Extent3d {
            width: ATLAS_SIZE,
            height: ATLAS_SIZE,
            depth_or_array_layers: 2,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: rhi::TextureDimension::D2,
        format: rhi::TextureFormat::Depth32Float,
        usage: rhi::TextureUsages::TEXTURE_BINDING
            | rhi::TextureUsages::RENDER_ATTACHMENT,
    });
    let layer_view = |layer: u32| {
        device.create_texture_view(
            atlas,
            &rhi::TextureViewDescriptor {
                label: Some(format!("hit-shadow-atlas-probe-layer-{layer}").into()),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..rhi::TextureViewDescriptor::default()
            },
        )
    };
    let mut encoder = rhi::CommandEncoder::new();
    for (layer, depth) in [(0_u32, CASTER_DEPTH), (1, EMPTY_DEPTH)] {
        encoder.push_render_pass(
            rhi::RenderPassDescriptor {
                label: Some(format!("hit-shadow-atlas-clear-{layer}").into()),
                color_attachments: Vec::new(),
                depth_stencil_attachment: Some(rhi::DepthStencilAttachment {
                    view: layer_view(layer),
                    depth: Some(rhi::DepthOperations {
                        load: rhi::DepthLoadOp::Clear(depth),
                        store: rhi::StoreOp::Store,
                    }),
                    stencil: None,
                }),
            },
            Vec::new(),
        );
    }
    queue.submit(&[encoder.finish()]);

    // The sampler sees the whole array, as the evaluator's binding does.
    let atlas_view = device.create_texture_view(
        atlas,
        &rhi::TextureViewDescriptor {
            label: Some("hit-shadow-atlas-probe-array".into()),
            dimension: rhi::TextureViewDimension::D2Array,
            ..rhi::TextureViewDescriptor::default()
        },
    );
    // `LessEqual` is the comparison the composite's own sampler performs.
    let comparison = device.create_sampler(&rhi::SamplerDescriptor {
        compare: Some(rhi::CompareFunction::LessEqual),
        ..rhi::SamplerDescriptor::default()
    });

    let out = device.create_buffer(&BufferDescriptor::new(
        8,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC,
    ));
    let layout = device.create_bind_group_layout(&rhi::BindGroupLayoutDescriptor {
        label: Some("hit-shadow-probe-layout".into()),
        entries: vec![
            rhi::BindGroupLayoutEntry {
                binding: 0,
                visibility: rhi::ShaderStages::COMPUTE,
                ty: rhi::BindingType::Texture {
                    sample_type: rhi::TextureSampleType::Depth,
                    view_dimension: rhi::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            rhi::BindGroupLayoutEntry {
                binding: 1,
                visibility: rhi::ShaderStages::COMPUTE,
                ty: rhi::BindingType::Sampler(rhi::SamplerBindingType::Comparison),
                count: None,
            },
            rhi::BindGroupLayoutEntry {
                binding: 2,
                visibility: rhi::ShaderStages::COMPUTE,
                ty: rhi::BindingType::Buffer {
                    ty: rhi::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: Some(8),
                },
                count: None,
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&rhi::PipelineLayoutDescriptor {
        label: Some("hit-shadow-probe-pipeline-layout".into()),
        bind_group_layouts: vec![layout],
        push_constant_ranges: Vec::new(),
    });
    let module = device.create_shader_module(&rhi::ShaderModuleDescriptor {
        label: Some("hit-shadow-probe".into()),
        source: rhi::ShaderSource::Wgsl(PROBE_WGSL.into()),
    });
    let pipeline = device.create_compute_pipeline(&rhi::ComputePipelineDescriptor {
        label: Some("hit-shadow-probe".into()),
        layout: Some(pipeline_layout),
        module,
        entry_point: "main".into(),
    });
    let group = device.create_bind_group(&rhi::BindGroupDescriptor {
        label: Some("hit-shadow-probe".into()),
        layout: Some(layout),
        entries: vec![
            rhi::BindGroupEntry {
                binding: 0,
                resource: rhi::BindingResource::TextureView(atlas_view),
            },
            rhi::BindGroupEntry {
                binding: 1,
                resource: rhi::BindingResource::Sampler(comparison),
            },
            rhi::BindGroupEntry {
                binding: 2,
                resource: rhi::BindingResource::Buffer {
                    buffer: out,
                    offset: 0,
                    size: Some(8),
                },
            },
        ],
    });

    let mut encoder = rhi::CommandEncoder::new();
    encoder.push_compute_pass(
        Some("hit-shadow-probe".into()),
        vec![
            ComputeCommand::SetPipeline(pipeline),
            ComputeCommand::SetBindGroup {
                index: 0,
                bind_group: group,
                dynamic_offsets: Vec::new(),
            },
            ComputeCommand::Dispatch { x: 1, y: 1, z: 1 },
        ],
    );
    queue.submit(&[encoder.finish()]);
    let bytes = queue
        .read_buffer(out, 8)
        .expect("hit-shadow probe readback must complete");
    let values = bytes
        .chunks_exact(4)
        .map(|word| f32::from_ne_bytes(word.try_into().unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(values.len(), 2);
    // Layer 0 stores 0.6, i.e. nearer than the 0.75 reference, so the receiver
    // behind it is hidden; layer 1 stores the far plane, so it stays lit. This
    // is the mirror's `stored <= reference` rule, confirmed by the real
    // comparison sampler.
    assert_eq!(
        values[0], 0.0,
        "a nearer stored depth must occlude the receiver, got {}",
        values[0]
    );
    assert_eq!(
        values[1], 1.0,
        "an empty layer must leave the receiver lit, got {}",
        values[1]
    );
}

#[test]
fn hardware_production_evaluator_links_the_shadow_path() {
    let Some((device, _queue)) = hardware_device() else {
        return;
    };
    let link = prism_render_material::response_source::linked_registered_response_wgsl(&[
        prism_render_material::response_source::RegisteredResponseSource::new(
            23,
            vec![
                "return RegisteredResponse(vec3<f32>(0.25, 0.5, 0.75), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 1.0);".into(),
            ],
        ),
    ]);
    let trace_device: Arc<dyn RenderDevice + Send + Sync> = device;
    let mut trace = super::LightingTraceGpu::new(trace_device);
    // `ensure_evaluator_pipeline` creates the compute pipeline against the
    // device's evaluator pipeline layout, which now carries bindings 10 and 11.
    // A mismatch between the shader's declarations and that layout — or any
    // WGSL error in the shadow decode — fails here on the real device.
    trace.ensure_evaluator_pipeline(&link);
    assert_eq!(trace.evaluator_link_source.as_ref(), link);
    assert!(trace
        .evaluator_link_source
        .contains("prism_native_registered_p23_v0"));
}
