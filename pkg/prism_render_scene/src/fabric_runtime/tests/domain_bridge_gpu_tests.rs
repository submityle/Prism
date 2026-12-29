//! Authenticated domain leases through the real runtime, not domain rendering.
//! The kernels below validate transport/isolation only; they do not implement
//! strand shading, volume integration, decal projection or full-frame parity.

use super::{
    multipass_gpu::{hardware_context, read_word_at},
    *,
};
use crate::fabric_domains::{
    gpu::{DomainBufferOwner, DomainGpuBinding, DomainGpuResourceOwner, DomainResourceIdentity},
    resources::{contract, template},
};
use bevy_render::renderer::RenderQueue;
use prism_render_architecture::{
    motion::MotionSource,
    render_fabric::{
        DomainObjectHandle, ObjectLayoutPolicy, PayloadRole, RenderDomain, RenderObjectId,
        ResourcePayload,
    },
};
use prism_render_driver::{BufferDescriptor, BufferUsages};

const FRAME: u64 = 23;
const SENTINEL: u32 = 0xdead_beef;
const ACTIVE: &[PassKey] = &[PassKey(0x5001), PassKey(0x5006), PassKey(0x5007)];

fn declarations(object: RenderObjectId, history_key: u32) -> Vec<FrameRenderItem> {
    contract(object.domain())
        .unwrap()
        .requirements
        .iter()
        .map(|requirement| {
            let canonical = template(requirement.key).unwrap();
            FrameRenderItem {
                object_id: object,
                domain: object.domain(),
                history_key,
                motion_source: MotionSource::Rigid,
                payload: DomainPayload::Resource(ResourcePayload {
                    resource: requirement.key,
                    lifetime: canonical.lifetime,
                    size: canonical.layout.size().unwrap(),
                    alignment: canonical.alignment,
                    layout: canonical.layout,
                    role: requirement.role,
                }),
            }
        })
        .collect()
}

#[test]
fn domain_join_rejects_duplicate_identity_before_import() {
    let item = declarations(RenderObjectId::Hair(DomainObjectHandle::new(7, 3)), 11)[0];
    assert!(matches!(
        collect_domain_resources(FRAME, &[item, item], &[]),
        Err(SceneFabricRuntimeError::Compile(
            FabricCompileError::DuplicatePayloadRole { .. }
        ))
    ));
}

#[test]
fn domain_join_rejects_mismatched_object_domain_before_import() {
    let mut item = declarations(RenderObjectId::Hair(DomainObjectHandle::new(7, 3)), 11)[0];
    item.domain = RenderDomain::Volume;
    assert!(matches!(
        collect_domain_resources(FRAME, &[item], &[]),
        Err(SceneFabricRuntimeError::Compile(
            FabricCompileError::DomainIdentityMismatch { .. }
        ))
    ));
}

#[test]
fn authenticated_domain_views_upload_dispatch_and_preserve_subranges() {
    let Some((device, queue, adapter, render_device)) = hardware_context() else {
        return;
    };
    let rhi = SceneRhi::from_bevy(&adapter, &render_device, &RenderQueue::new(queue.clone()));
    let catalog = builtin_catalog().unwrap();
    let roots = builtin_roots(&catalog).unwrap();
    let scene = SceneFabric(
        DeviceFabric::new(
            catalog,
            roots,
            CapabilitySet::WEBGPU_BASELINE,
            RenderQualityTier::High,
        )
        .unwrap(),
    );
    let objects = [
        (
            RenderObjectId::Hair(DomainObjectHandle::new(7, 3)),
            11,
            PassKey(0x5006),
        ),
        (
            RenderObjectId::Hair(DomainObjectHandle::new(7, 4)),
            11,
            PassKey(0x5006),
        ),
        (
            RenderObjectId::Hair(DomainObjectHandle::new(7, 3)),
            12,
            PassKey(0x5006),
        ),
        (
            RenderObjectId::Volume(DomainObjectHandle::new(7, 3)),
            11,
            PassKey(0x5001),
        ),
        (
            RenderObjectId::Decal(DomainObjectHandle::new(7, 3)),
            11,
            PassKey(0x5007),
        ),
    ];
    let items: Vec<_> = objects
        .iter()
        .flat_map(|&(object, history, _)| declarations(object, history))
        .collect();
    let max_size = items
        .iter()
        .map(|item| match item.payload {
            DomainPayload::Resource(payload) => payload.size,
            DomainPayload::Value(_) => unreachable!("resource-only fixture"),
        })
        .max()
        .unwrap();
    let alignment = u64::from(device.limits().min_storage_buffer_offset_alignment).max(
        items
            .iter()
            .map(|item| match item.payload {
                DomainPayload::Resource(payload) => payload.alignment,
                DomainPayload::Value(_) => unreachable!("resource-only fixture"),
            })
            .max()
            .unwrap(),
    );
    let stride = (max_size + 4).div_ceil(alignment) * alignment;
    let output = Arc::new(rhi.create_buffer(&BufferDescriptor::new(
        stride * items.len() as u64,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    )));
    queue.write_buffer(
        output.buffer(),
        0,
        &vec![SENTINEL.to_le_bytes(); (stride * items.len() as u64 / 4) as usize].concat(),
    );
    let views_for = |frame, alias: bool| {
        objects
            .iter()
            .enumerate()
            .map(|(object_index, &(object, history, _))| {
                let handle = match object {
                    RenderObjectId::Hair(handle)
                    | RenderObjectId::Volume(handle)
                    | RenderObjectId::Decal(handle) => handle,
                    _ => unreachable!("three-domain fixture"),
                };
                let slice = &items[object_index * 3..object_index * 3 + 3];
                let bindings = slice
                    .iter()
                    .enumerate()
                    .map(|(ordinal, item)| {
                        let index = if alias && object_index == 1 && ordinal == 0 {
                            0
                        } else {
                            object_index * 3 + ordinal
                        };
                        DomainGpuBinding::new(
                            &rhi,
                            DomainResourceIdentity::new(
                                object.domain(),
                                handle,
                                history,
                                item.payload_role(),
                            )
                            .unwrap(),
                            frame,
                            10 + (object_index * 3 + ordinal) as u32,
                            DomainGpuResourceOwner::Buffer {
                                owner: DomainBufferOwner::Allocated(output.clone()),
                                offset: stride * index as u64,
                                entry_state: BufferState::initial(),
                            },
                        )
                        .unwrap()
                    })
                    .collect();
                DomainRecordReadyView::from_items(&rhi, frame, slice, bindings).unwrap()
            })
            .collect::<Vec<_>>()
    };
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("domain-lease-transport-probe"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
            @group(0) @binding(0) var<storage, read_write> a: array<u32>;
            @group(0) @binding(1) var<storage, read_write> b: array<u32>;
            @group(0) @binding(2) var<storage, read_write> c: array<u32>;
            @compute @workgroup_size(1) fn main() {
                a[0] = a[1] * 3u + arrayLength(&a);
                b[0] = b[1] * 5u + arrayLength(&b);
                c[0] = c[1] * 7u + arrayLength(&c);
            }
        "#
            .into(),
        ),
    });
    let pipeline = ComputePipeline::from(device.create_compute_pipeline(
        &wgpu::ComputePipelineDescriptor {
            label: Some("domain-lease-transport-probe"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        },
    ));
    let groups: Vec<_> = objects
        .iter()
        .enumerate()
        .map(|(object_index, _)| {
            let entries: Vec<_> = (0..3)
                .map(|ordinal| wgpu::BindGroupEntry {
                    binding: ordinal as u32,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: output.buffer(),
                        offset: stride * (object_index * 3 + ordinal) as u64,
                        size: std::num::NonZeroU64::new(
                            match items[object_index * 3 + ordinal].payload {
                                DomainPayload::Resource(payload) => payload.size,
                                _ => unreachable!("resource fixture"),
                            },
                        ),
                    }),
                })
                .collect();
            BindGroup::from(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("authenticated-domain-subranges"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            }))
        })
        .collect();
    let accesses: Vec<_> = [
        RenderDomain::Volume,
        RenderDomain::Hair,
        RenderDomain::Decal,
    ]
    .into_iter()
    .zip(ACTIVE.iter().copied())
    .flat_map(|(domain, pass)| {
        contract(domain)
            .unwrap()
            .requirements
            .iter()
            .enumerate()
            .map(move |(ordinal, requirement)| ObjectResourceAccess {
                pass,
                ordinal,
                domain: None,
                role: requirement.role,
                layout: ObjectLayoutPolicy::Exact,
            })
    })
    .collect();
    let request = || SceneFabricRequest {
        frame: FRAME,
        extent: Extent3d::new_2d(1, 1),
        items: &items,
        active_passes: ACTIVE,
        fulfilled_dependencies: &[],
        resources: Vec::new(),
        recorders: ACTIVE
            .iter()
            .map(|&pass| SceneFabricPass::Compute {
                pass,
                dispatches: objects
                    .iter()
                    .zip(&groups)
                    .filter(|((_, _, domain_pass), _)| *domain_pass == pass)
                    .map(|(_, bind_group)| SceneFabricDispatch {
                        pipeline: &pipeline,
                        bind_group,
                        bind_group_index: 0,
                        workgroups: [1, 1, 1],
                        push_constants: None,
                    })
                    .collect(),
            })
            .collect(),
    };
    let views = views_for(FRAME, false);
    let refs: Vec<_> = views.iter().collect();
    let wrong_frame = views_for(FRAME - 1, false);
    assert!(matches!(
        prepare_with_domains(&scene, &rhi, request(), &[], &accesses, &wrong_frame.iter().collect::<Vec<_>>()),
        Err(SceneFabricRuntimeError::DomainFrameMismatch { expected: FRAME, actual }) if actual == FRAME - 1
    ));
    for mutation in 0..5 {
        let mut altered = items.clone();
        match mutation {
            0 => altered[0].motion_source = MotionSource::Camera,
            1 => altered[0].history_key += 100,
            2 => altered[0].object_id = RenderObjectId::Hair(DomainObjectHandle::new(7, 99)),
            3 => {
                if let DomainPayload::Resource(payload) = &mut altered[0].payload {
                    payload.size += 4;
                }
            }
            4 => {
                if let DomainPayload::Resource(payload) = &mut altered[0].payload {
                    payload.role = PayloadRole(0xffff);
                }
            }
            _ => unreachable!(),
        }
        let mut invalid = request();
        invalid.items = &altered;
        assert!(matches!(
            prepare_with_domains(&scene, &rhi, invalid, &[], &accesses, &refs),
            Err(SceneFabricRuntimeError::DomainDeclarationMismatch { .. })
        ));
    }
    assert!(prepare_with_domains(&scene, &rhi, request(), &[], &accesses, &refs[..4]).is_err());
    let mut duplicated = refs.clone();
    duplicated.push(refs[0]);
    assert!(matches!(
        prepare_with_domains(&scene, &rhi, request(), &[], &accesses, &duplicated),
        Err(SceneFabricRuntimeError::Compile(
            FabricCompileError::DuplicateObjectBinding(_)
        ))
    ));
    let aliased = views_for(FRAME, true);
    assert!(matches!(
        prepare_with_domains(
            &scene,
            &rhi,
            request(),
            &[],
            &accesses,
            &aliased.iter().collect::<Vec<_>>()
        ),
        Err(SceneFabricRuntimeError::Compile(
            FabricCompileError::OverlappingBindings { .. }
        ))
    ));
    for index in 0..items.len() {
        assert_eq!(
            read_word_at(&device, &queue, output.buffer(), stride * index as u64),
            SENTINEL
        );
    }
    let mut runtime = prepare_with_domains(&scene, &rhi, request(), &[], &accesses, &refs).unwrap();
    let mut resource_ids = BTreeSet::new();
    let mut expected = Vec::new();
    for (index, item) in items.iter().enumerate().rev() {
        let DomainPayload::Resource(payload) = item.payload else {
            unreachable!()
        };
        let identity = ObjectResourceIdentity::new(item.object_id, item.history_key, payload.role);
        let declaration = runtime.graph.declaration();
        assert!(declaration.resource_id(payload.resource, FRAME).is_none());
        let id = declaration
            .object_resource_id(payload.resource, FRAME, identity)
            .unwrap();
        assert!(resource_ids.insert(id.0));
        let binding = declaration.resources()[id.0 as usize].external.unwrap();
        assert_eq!(
            binding.physical,
            PhysicalResource::Buffer {
                id: output.id(),
                offset: stride * index as u64
            }
        );
        assert_eq!(binding.version, 10 + index as u32);
        let mut words = vec![0u32; payload.size as usize / 4];
        words[1] = index as u32 + 17;
        expected.push((index, words[1] * [3, 5, 7][index % 3] + words.len() as u32));
        let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        assert!(runtime.upload_payload(&rhi, item, &bytes[..12]).is_err());
        let mut wrong_motion = *item;
        wrong_motion.motion_source = MotionSource::Camera;
        assert!(runtime.upload_payload(&rhi, &wrong_motion, &bytes).is_err());
        runtime.upload_payload(&rhi, item, &bytes).unwrap();
    }
    runtime
        .submit_tracked(&rhi)
        .wait_for_completion(&rhi)
        .expect("domain transport submission completed");
    for (index, value) in expected {
        let DomainPayload::Resource(payload) = items[index].payload else {
            unreachable!()
        };
        assert_eq!(
            read_word_at(&device, &queue, output.buffer(), stride * index as u64),
            value
        );
        assert_eq!(
            read_word_at(
                &device,
                &queue,
                output.buffer(),
                stride * index as u64 + payload.size
            ),
            SENTINEL
        );
    }
}
