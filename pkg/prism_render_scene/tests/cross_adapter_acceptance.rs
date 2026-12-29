//! Cross-adapter GPU acceptance gate.
//!
//! The gate enumerates compiled-in backends, rejects software/virtual devices
//! as physical-GPU evidence, and runs the same submitted/read-back compute
//! probe on every distinct physical adapter.  A second physical adapter is a
//! hard prerequisite for a cross-adapter claim: the default profile emits an
//! explicit `SKIP_UNVERIFIED` record, while `PRISM_REQUIRE_GPU=1` fails.
//!
//! This target is deliberately not a fake full-scene parity test.  Its probe
//! verifies adapter-local device creation, shader compilation, submission and
//! readback.  Water/Scene/TAA full-frame replay remains a separate evidence
//! item and is recorded as such in the refactoring documents.

use bevy_platform::future::block_on;
use std::collections::BTreeSet;
use std::sync::mpsc;

const CONTRACT: &str = include_str!("fixtures/cross_adapter_acceptance.txt");
const PROBE_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> values: array<u32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x == 0u) { values[0] = 0x5052_4953u; }
}
"#;

fn require_gpu() -> bool {
    matches!(std::env::var("PRISM_REQUIRE_GPU"), Ok(value) if value == "1")
}

fn physical(adapter: &wgpu::Adapter) -> bool {
    matches!(
        adapter.get_info().device_type,
        wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu
    )
}

fn identity(adapter: &wgpu::Adapter) -> String {
    let info = adapter.get_info();
    format!(
        "backend={:?};name={};device_type={:?};vendor=0x{:04x};device=0x{:04x}",
        info.backend, info.name, info.device_type, info.vendor, info.device
    )
}

fn read_u32(device: &wgpu::Device, buffer: &wgpu::Buffer) -> u32 {
    let (sender, receiver) = mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            sender
                .send(result)
                .expect("readback receiver remains alive");
        });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("adapter probe completion");
    receiver
        .recv()
        .expect("adapter probe map callback")
        .expect("adapter probe map success");
    let mapped = buffer
        .slice(..)
        .get_mapped_range()
        .expect("mapped probe buffer");
    let value = u32::from_le_bytes(mapped[0..4].try_into().expect("u32 bytes"));
    drop(mapped);
    buffer.unmap();
    value
}

fn probe(adapter: &wgpu::Adapter) -> Result<(), String> {
    let info = adapter.get_info();
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("Prism cross-adapter acceptance probe"),
        ..Default::default()
    }))
    .map_err(|error| format!("device request failed: {error}"))?;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Prism cross-adapter acceptance shader"),
        source: wgpu::ShaderSource::Wgsl(PROBE_WGSL.into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Prism cross-adapter acceptance layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Prism cross-adapter acceptance pipeline"),
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Prism cross-adapter acceptance pipeline layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            }),
        ),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let values = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Prism cross-adapter acceptance storage values"),
        size: 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Prism cross-adapter acceptance readback"),
        size: 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Prism cross-adapter acceptance bind group"),
        layout: &layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: values.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("Prism cross-adapter acceptance encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Prism cross-adapter acceptance pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&values, 0, &readback, 0, 4);
    queue.submit([encoder.finish()]);
    let value = read_u32(&device, &readback);
    if value != 0x5052_4953 {
        return Err(format!(
            "readback mismatch on {:?}: got 0x{value:08x}",
            info
        ));
    }
    Ok(())
}

#[test]
fn cross_adapter_gpu_gate_has_strict_skip_and_fail_contract() {
    for marker in [
        "required_env=PRISM_REQUIRE_GPU=1",
        "minimum_distinct_physical_adapters=2",
        "missing_second_adapter_default=SKIP_UNVERIFIED",
        "missing_second_adapter_required=FAIL",
        "skip_is_not_acceptance=TRUE",
    ] {
        assert!(
            CONTRACT.contains(marker),
            "cross-adapter fixture lost marker {marker}"
        );
    }

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapters = block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    let physical_adapters: Vec<_> = adapters.into_iter().filter(physical).collect();
    let identities: BTreeSet<_> = physical_adapters.iter().map(identity).collect();
    eprintln!(
        "PRISM_CROSS_ADAPTER inventory compiled_adapters={} physical_adapters={} distinct_physical_adapters={}",
        identities.len(),
        physical_adapters.len(),
        identities.len()
    );
    for (index, adapter) in physical_adapters.iter().enumerate() {
        eprintln!(
            "PRISM_CROSS_ADAPTER adapter_index={index} {}",
            identity(adapter)
        );
    }

    if identities.len() < 2 {
        let reason = format!(
            "cross-adapter evidence requires at least two distinct physical adapters; observed {} ({})",
            identities.len(),
            identities.iter().cloned().collect::<Vec<_>>().join(", ")
        );
        if require_gpu() {
            panic!("PRISM_REQUIRE_GPU=1: {reason}; rerun on a host exposing two physical adapters");
        }
        eprintln!("PRISM_CROSS_ADAPTER SKIP_UNVERIFIED: {reason}");
        return;
    }

    assert_eq!(
        identities.len(),
        physical_adapters.len(),
        "adapter identity deduplication changed the probe set"
    );
    for (index, adapter) in physical_adapters.iter().enumerate() {
        probe(adapter).unwrap_or_else(|error| {
            panic!("adapter {index} ({}) failed: {error}", identity(adapter))
        });
        eprintln!("PRISM_CROSS_ADAPTER adapter_index={index} status=PASS");
    }
}
