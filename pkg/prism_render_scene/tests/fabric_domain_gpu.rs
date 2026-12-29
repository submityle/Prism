//! External-crate coverage of the public Domain GPU binding/lease boundary.
//!
//! This is a storage-subrange compute probe, not full-scene acceptance. Only
//! physical GPUs count; absence emits SKIP_UNVERIFIED unless PRISM_REQUIRE_GPU=1.

use std::{num::NonZeroU64, sync::mpsc, sync::Arc};

use bevy_platform::future::block_on;
use bevy_render::renderer::{RenderAdapter, RenderDevice, RenderQueue};
use prism_render_architecture::{
    motion::MotionSource,
    render_fabric::{
        DomainObjectHandle, DomainPayload, FrameRenderItem, PhysicalResource, RenderDomain,
        RenderObjectId, ResourceLayout, ResourcePayload,
    },
};
use prism_render_driver::{BufferDescriptor, BufferState, BufferUsages};
use prism_render_scene::{
    fabric_domains::{
        gpu::{
            DomainBufferOwner, DomainBufferOwnerRef, DomainGpuBinding, DomainGpuResourceError,
            DomainGpuResourceOwner, DomainRecordReadyResource, DomainRecordReadyView,
            DomainResourceIdentity,
        },
        resources::{contract, template},
    },
    init_scene_rhi, SceneRhi, SceneRhiBuffer, SceneRhiImportedBuffer,
};

const FRAME: u64 = 19;
const SENTINEL: u32 = 0xdead_beef;
const VALUE_BASE: u32 = 0x5052_0000;
const PROBE_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> values: array<u32>;
@compute @workgroup_size(1)
fn main() {
    let count = arrayLength(&values);
    for (var i = 0u; i < count; i = i + 1u) {
        values[i] = 0x50520000u + i;
    }
    values[0] = count;
}
"#;

struct Host {
    // Keep the originating instance/tuple alive through completion and readback.
    _instance: wgpu::Instance,
    adapter: RenderAdapter,
    device: RenderDevice,
    queue: RenderQueue,
}

fn host_or_skip() -> Option<Host> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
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
            !matches!(std::env::var("PRISM_REQUIRE_GPU"), Ok(value) if value == "1"),
            "PRISM_REQUIRE_GPU=1: Domain GPU probe requires a physical GPU"
        );
        eprintln!(
            "PRISM_FABRIC_DOMAIN_GPU SKIP_UNVERIFIED: no physical GPU; not acceptance evidence"
        );
        return None;
    };
    eprintln!("PRISM_FABRIC_DOMAIN_GPU adapter={:?}", adapter.get_info());
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("fabric-domain-public-api-host"),
        ..Default::default()
    }))
    .expect("physical Domain GPU host device");
    Some(Host {
        _instance: instance,
        adapter: RenderAdapter::new(adapter),
        device: RenderDevice::new(device),
        queue: RenderQueue::new(queue),
    })
}

fn buffer_owner(owner: DomainBufferOwner, offset: u64) -> DomainGpuResourceOwner {
    DomainGpuResourceOwner::Buffer {
        owner,
        offset,
        entry_state: BufferState::initial(),
    }
}

fn native_buffer(owner: &DomainBufferOwner) -> &wgpu::Buffer {
    match owner {
        DomainBufferOwner::Allocated(owner) => owner.buffer(),
        DomainBufferOwner::Imported(owner) => owner.buffer(),
    }
}

fn assert_rejected(
    result: Result<DomainGpuBinding, DomainGpuResourceError>,
    expected: DomainGpuResourceError,
) {
    match result {
        Err(actual) => assert_eq!(actual, expected),
        Ok(_) => panic!("public binding accepted invalid owner/offset; expected {expected:?}"),
    }
}

fn read_words(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Vec<u32> {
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
        .expect("Domain GPU host completion");
    receiver
        .recv()
        .expect("readback callback")
        .expect("readback mapped successfully");
    let mapped = buffer.slice(..).get_mapped_range().expect("mapped data");
    let words = mapped
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().expect("u32 bytes")))
        .collect();
    drop(mapped);
    buffer.unmap();
    words
}

#[test]
fn public_domain_gpu_api_binds_device_aligned_subranges_and_retains_leases() {
    let Some(host) = host_or_skip() else {
        return;
    };
    // Both entry points are reachable from an external crate. Startup is
    // idempotent and must not replace the table with outstanding leases.
    let mut world = bevy_ecs::world::World::new();
    world.insert_resource(host.adapter.clone());
    world.insert_resource(host.device.clone());
    world.insert_resource(host.queue.clone());
    init_scene_rhi(&mut world);
    let original_table = Arc::clone(world.resource::<SceneRhi>().device());
    init_scene_rhi(&mut world);
    assert!(Arc::ptr_eq(
        &original_table,
        world.resource::<SceneRhi>().device()
    ));
    let rhi = world
        .remove_resource::<SceneRhi>()
        .expect("public SceneRhi");
    let other_table = SceneRhi::from_bevy(&host.adapter, &host.device, &host.queue);
    assert!(!Arc::ptr_eq(rhi.device(), other_table.device()));

    let device_alignment = u64::from(host.device.limits().min_storage_buffer_offset_alignment);
    assert!(device_alignment.is_power_of_two());
    let object = DomainObjectHandle::new(7, 3);
    let mut items = Vec::new();
    let mut bindings = Vec::new();
    let mut foreign_view_bindings = Vec::new();
    let mut allocated_leases = Vec::<std::sync::Weak<SceneRhiBuffer>>::new();
    let mut imported_leases = Vec::<std::sync::Weak<SceneRhiImportedBuffer>>::new();

    // One small Hair resource contract exercises both owner kinds. No renderer,
    // gameplay producer, lighting pass, or full-scene execution is installed.
    for (index, requirement) in contract(RenderDomain::Hair)
        .expect("Hair resource contract")
        .requirements
        .iter()
        .enumerate()
    {
        let canonical = template(requirement.key).expect("canonical resource template");
        let ResourceLayout::Buffer { bytes, usage } = canonical.layout else {
            panic!("storage probe requires a buffer contract");
        };
        assert!(usage.contains(BufferUsages::STORAGE));
        assert!(canonical.alignment.is_power_of_two());
        // Canonical data alignment alone is not a valid device binding offset.
        let offset = canonical.alignment.max(device_alignment);
        let size = offset + bytes + offset;
        let owner = if index == 1 {
            let buffer = host.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fabric-domain-imported-buffer"),
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            // Only this host's original device is imported, never a foreign
            // native handle whose device provenance cannot be authenticated.
            let lease = Arc::new(rhi.import_buffer(&buffer));
            imported_leases.push(Arc::downgrade(&lease));
            DomainBufferOwner::Imported(lease)
        } else {
            let lease = Arc::new(rhi.create_buffer(&BufferDescriptor::new(
                size,
                usage | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            )));
            allocated_leases.push(Arc::downgrade(&lease));
            DomainBufferOwner::Allocated(lease)
        };
        let initial = vec![SENTINEL; usize::try_from(size / 4).expect("small test buffer")];
        host.queue
            .write_buffer(native_buffer(&owner), 0, bytemuck::cast_slice(&initial));

        let identity =
            DomainResourceIdentity::new(RenderDomain::Hair, object, 11, requirement.role)
                .expect("canonical resource identity");
        assert_rejected(
            DomainGpuBinding::new(
                &other_table,
                identity,
                FRAME,
                4,
                buffer_owner(owner.clone(), offset),
            ),
            DomainGpuResourceError::OwnerTableMismatch { identity },
        );
        let invalid_offset = if device_alignment > canonical.alignment {
            canonical.alignment
        } else {
            // If the device is unusually permissive, canonical data alignment
            // still applies; do not claim a device-only negative in this case.
            canonical.alignment / 2
        };
        let expected_alignment = if device_alignment > canonical.alignment {
            device_alignment
        } else {
            canonical.alignment
        };
        assert_rejected(
            DomainGpuBinding::new(
                &rhi,
                identity,
                FRAME,
                4,
                buffer_owner(owner.clone(), invalid_offset),
            ),
            DomainGpuResourceError::BufferOffsetAlignment {
                identity,
                offset: invalid_offset,
                alignment: expected_alignment,
            },
        );
        items.push(FrameRenderItem {
            object_id: RenderObjectId::Hair(object),
            domain: RenderDomain::Hair,
            history_key: identity.history_key(),
            motion_source: MotionSource::Rigid,
            payload: DomainPayload::Resource(ResourcePayload {
                resource: canonical.key,
                lifetime: canonical.lifetime,
                size: bytes,
                alignment: canonical.alignment,
                layout: canonical.layout,
                role: requirement.role,
            }),
        });
        foreign_view_bindings.push(
            DomainGpuBinding::new(
                &rhi,
                identity,
                FRAME,
                4,
                buffer_owner(owner.clone(), offset),
            )
            .expect("valid binding before view table revalidation"),
        );
        bindings.push(
            DomainGpuBinding::new(&rhi, identity, FRAME, 4, buffer_owner(owner, offset))
                .expect("device-aligned public binding"),
        );
    }

    assert_eq!(allocated_leases.len(), 2);
    assert_eq!(imported_leases.len(), 1);
    assert!(matches!(
        DomainRecordReadyView::from_items(&other_table, FRAME, &items, foreign_view_bindings),
        Err(DomainGpuResourceError::OwnerTableMismatch { .. })
    ));
    let view = DomainRecordReadyView::from_items(&rhi, FRAME, &items, bindings)
        .expect("externally constructed record-ready domain view");
    assert_eq!(view.frame(), FRAME);
    assert_eq!(view.resources().len(), items.len());
    // Only the view now owns the leases; neither a surviving table Arc nor
    // native bind-group handles may substitute for those lease lifetimes.
    drop(rhi);
    drop(other_table);
    drop(original_table);
    assert!(allocated_leases
        .iter()
        .all(|lease| lease.upgrade().is_some()));
    assert!(imported_leases
        .iter()
        .all(|lease| lease.upgrade().is_some()));

    let device = host.device.wgpu_device();
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("fabric-domain-subrange-layout"),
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
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fabric-domain-subrange-shader"),
        source: wgpu::ShaderSource::Wgsl(PROBE_WGSL.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("fabric-domain-subrange-pipeline"),
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("fabric-domain-subrange-pipeline-layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            }),
        ),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("fabric-domain-subrange-encoder"),
    });
    let mut readbacks = Vec::new();
    for resource in view
        .record_ready_resources()
        .expect("retained recorder leases")
    {
        let DomainRecordReadyResource::Buffer {
            binding,
            owner,
            offset,
            bytes,
            ..
        } = resource
        else {
            panic!("storage probe unexpectedly received a texture");
        };
        let buffer = match owner {
            DomainBufferOwnerRef::Allocated(owner) => owner.buffer(),
            DomainBufferOwnerRef::Imported(owner) => owner.buffer(),
        };
        assert!(
            matches!(binding.physical, PhysicalResource::Buffer { offset: actual, .. } if actual == offset)
        );
        assert!(offset > 0 && offset + bytes < buffer.size());
        assert_eq!(offset % device_alignment, 0);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fabric-domain-exact-subrange-bind-group"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer,
                    offset,
                    size: Some(NonZeroU64::new(bytes).expect("nonempty canonical range")),
                }),
            }],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fabric-domain-exact-subrange-compute"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fabric-domain-whole-allocation-readback"),
            size: buffer.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, buffer.size());
        readbacks.push((readback, offset, bytes));
    }
    host.queue.submit([encoder.finish()]);
    for (readback, offset, bytes) in readbacks {
        let words = read_words(device, &readback);
        let start = usize::try_from(offset / 4).expect("small offset");
        let count = usize::try_from(bytes / 4).expect("small subrange");
        for (index, word) in words.into_iter().enumerate() {
            let expected = if index == start {
                u32::try_from(count).expect("shader array length")
            } else if (start..start + count).contains(&index) {
                VALUE_BASE + u32::try_from(index - start).expect("shader word index")
            } else {
                SENTINEL
            };
            assert_eq!(word, expected, "whole-allocation readback word {index}");
        }
    }
    // Readback polling above confirms host completion before releasing storage.
    drop(view);
    assert!(allocated_leases
        .iter()
        .all(|lease| lease.upgrade().is_none()));
    assert!(imported_leases
        .iter()
        .all(|lease| lease.upgrade().is_none()));
    eprintln!("PRISM_FABRIC_DOMAIN_GPU PASS: aligned allocated/imported subranges, guards, lease lifetime");
}
