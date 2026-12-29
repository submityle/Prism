//! Real raster commands, exact object imports and completion-gated leases.
use super::{multipass_gpu::hardware_context, *};
use bevy_render::{
    render_resource::RenderPipeline,
    renderer::{RenderDevice, RenderQueue},
};
use prism_render_architecture::{
    gpu_scene::SceneHandle,
    motion::MotionSource,
    render_fabric::ResourceLifetime,
    render_fabric::{
        AccessKind, FeatureCatalog, FeatureDefinition, FeatureId, FeatureVariant, FrozenRoots,
        ObjectLayoutPolicy, PassTemplate, PayloadRole, QueueClass, RenderDomain, RenderObjectId,
        ResourceInput, ResourcePayload, ResourceScope, ResourceUse, ServiceSet, VariantId,
    },
};
use prism_render_driver::{
    BufferUsages, IndexFormat, RenderCommand, TextureDimension, TextureFormat, TextureUsages,
};
use std::panic::{catch_unwind, AssertUnwindSafe};

const FEATURE: FeatureId = FeatureId(0xfa00);
const COLOR: ResourceKey = ResourceKey::of(FEATURE, 0);
const DATA: ResourceKey = ResourceKey::of(FEATURE, 1);
const PALETTE: ResourceKey = ResourceKey::of(FEATURE, 2);
const PASS: PassKey = PassKey(0xfa00);
const FRAME: u64 = 23;
const ROLE: PayloadRole = PayloadRole(5);
const COLORS: [[u8; 4]; 4] = [
    [255, 0, 0, 255],
    [0, 255, 0, 255],
    [0, 0, 255, 255],
    [255, 255, 0, 255],
];

pub(super) fn table<T>(values: Vec<T>) -> &'static [T] {
    Box::leak(values.into_boxed_slice())
}

struct Fixture {
    scene: SceneFabric,
    templates: [ResourceTemplate; 3],
    scopes: [ObjectResourceAccess; 2],
    identities: [ObjectResourceIdentity; 4],
    items: Vec<FrameRenderItem>,
    texture: Texture,
    view: TextureView,
    buffers: Vec<Buffer>,
    palette: Buffer,
    pipeline: RenderPipeline,
    group: BindGroup,
}

impl Fixture {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, render_device: &RenderDevice) -> Self {
        let scopes = [1, 2].map(|ordinal| ObjectResourceAccess {
            pass: PASS,
            ordinal,
            domain: None,
            role: ROLE,
            layout: ObjectLayoutPolicy::Exact,
        });
        let usage = |key, access| ResourceUse {
            key,
            access,
            scope: ResourceScope::Whole,
            frame_lag: None,
            input: ResourceInput::Initial,
        };
        let builtin = builtin_catalog().unwrap();
        let builtin_roots = builtin_roots(&builtin).unwrap();
        let mut features: Vec<_> = builtin.features().copied().collect();
        features.push(FeatureDefinition::subsystem(
            FEATURE,
            RenderDomain::Surface,
            ServiceSet::EMPTY,
            table(vec![FeatureVariant {
                id: VariantId(0xfa00),
                rank: 0,
                min_quality: RenderQualityTier::Low,
                required_caps: CapabilitySet::EMPTY,
                requires_services_extra: ServiceSet::EMPTY,
                shader_permutation: None,
                passes: table(vec![PassTemplate {
                    id: PASS,
                    queue: QueueClass::Graphics,
                    depends_on: &[],
                    accesses: table(vec![
                        usage(COLOR, AccessKind::ColorAttachment),
                        usage(DATA, AccessKind::IndexRead),
                        usage(DATA, AccessKind::IndirectRead),
                        usage(PALETTE, AccessKind::UniformRead),
                    ]),
                }]),
            }]),
        ));
        let mut resources: Vec<_> = builtin.resources().collect();
        resources.extend([COLOR, DATA, PALETTE]);
        let catalog =
            FeatureCatalog::new_with_object_accesses(table(features), table(resources), &scopes)
                .unwrap();
        let mut subsystems = builtin_roots.subsystems().to_vec();
        subsystems.push(FEATURE);
        let roots = FrozenRoots::from_build_profile(
            &catalog,
            table(subsystems),
            table(builtin_roots.responses().to_vec()),
        )
        .unwrap();
        let scene = SceneFabric(
            DeviceFabric::new(
                catalog,
                roots,
                CapabilitySet::WEBGPU_BASELINE,
                RenderQualityTier::High,
            )
            .unwrap(),
        );
        let templates = [
            ResourceTemplate {
                key: COLOR,
                lifetime: ResourceLifetime::Imported,
                alignment: 4,
                layout: ResourceLayout::Texture {
                    extent: [4, 4, 1],
                    dimension: TextureDimension::D2,
                    format: TextureFormat::Rgba8Unorm,
                    mip_levels: 1,
                    samples: 1,
                    usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
                },
            },
            ResourceTemplate {
                key: DATA,
                lifetime: ResourceLifetime::Imported,
                alignment: 4,
                layout: ResourceLayout::Buffer {
                    bytes: 64,
                    usage: BufferUsages::INDEX
                        | BufferUsages::INDIRECT
                        | BufferUsages::COPY_DST
                        | BufferUsages::COPY_SRC,
                },
            },
            ResourceTemplate {
                key: PALETTE,
                lifetime: ResourceLifetime::Imported,
                alignment: 16,
                layout: ResourceLayout::Buffer {
                    bytes: 64,
                    usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                },
            },
        ];
        let identities =
            [(7, 3, 11), (7, 4, 11), (7, 3, 12), (8, 3, 11)].map(|(index, generation, history)| {
                ObjectResourceIdentity::new(
                    RenderObjectId::Surface(SceneHandle::new(index, generation)),
                    history,
                    ROLE,
                )
            });
        let items = identities
            .iter()
            .map(|identity| FrameRenderItem {
                object_id: identity.object(),
                domain: identity.domain(),
                history_key: identity.history_key(),
                motion_source: MotionSource::Rigid,
                payload: DomainPayload::Resource(ResourcePayload {
                    resource: DATA,
                    lifetime: templates[1].lifetime,
                    size: 64,
                    alignment: 4,
                    layout: templates[1].layout,
                    role: ROLE,
                }),
            })
            .collect();
        let texture = render_device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fabric-typed-raster-target"),
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let buffers = (0..4)
            .map(|i| {
                let base = Self::base(i);
                let buffer = render_device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("fabric-exact-object-index-indirect"),
                    size: base + 64 + 32,
                    usage: wgpu::BufferUsages::INDEX
                        | wgpu::BufferUsages::INDIRECT
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                // Poisoned native prefixes/suffixes surround the 64-byte object
                // allocation. The 24-byte index slice ends before the argument
                // record and native suffix, so offset..native_end is incorrect.
                // Distinct contents expose same-key/slot-only instance resolution.
                queue.write_buffer(&buffer, 0, &vec![0x55; (base + 64 + 32) as usize]);
                let indices: [u32; 6] = if i == 3 {
                    [19, 20, 21, 22, 23, 24]
                } else {
                    [7, 8, 9, 10, 11, 12]
                };
                queue.write_buffer(&buffer, base + 8, bytemuck::cast_slice(&indices));
                let args = if i == 3 {
                    vec![6, 1, 0, u32::MAX, 0]
                } else {
                    vec![6, 1, 12, 0]
                };
                queue.write_buffer(&buffer, base + 40, bytemuck::cast_slice(&args));
                buffer
            })
            .collect();
        let palette = render_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fabric-shared-graphics-palette"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let colors: Vec<f32> = COLORS
            .iter()
            .flatten()
            .map(|&v| f32::from(v) / 255.)
            .collect();
        queue.write_buffer(&palette, 0, bytemuck::cast_slice(&colors));
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label:Some("fabric-typed-four-draws"),source:wgpu::ShaderSource::Wgsl(r#"
                struct Vertex { @builtin(position) position: vec4f, @location(0) @interpolate(flat) quadrant: u32 }
                @group(0) @binding(0) var<uniform> palette: array<vec4f,4>;
                @vertex fn vs(@builtin(vertex_index) i: u32) -> Vertex {
                    let p = array<vec2f,6>(vec2f(-1.,-1.),vec2f(1.,-1.),vec2f(-1.,1.),
                        vec2f(-1.,1.),vec2f(1.,-1.),vec2f(1.,1.));
                    let q = i / 6u;
                    let center = vec2f(select(-0.5,0.5,(q & 1u) != 0u),select(-0.5,0.5,q >= 2u));
                    return Vertex(vec4f(p[i % 6u] * 0.5 + center,0.,1.),q);
                }
                @fragment fn fs(v: Vertex) -> @location(0) vec4f { return palette[v.quadrant]; }
            "#.into()),
        });
        let native_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fabric-typed-raster"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let group = BindGroup::from(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fabric-shared-graphics-group"),
            layout: &native_pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: palette.as_entire_binding(),
            }],
        }));
        Self {
            scene,
            templates,
            scopes,
            identities,
            items,
            texture,
            view,
            buffers,
            palette,
            pipeline: RenderPipeline::from(native_pipeline),
            group,
        }
    }

    fn base(i: usize) -> u64 {
        16 + i as u64 * 16
    }

    fn slice(&self, i: usize, ordinal: usize, offset: u64, bytes: u64) -> SceneFabricBufferSlice {
        SceneFabricBufferSlice {
            access: SceneFabricAccess {
                ordinal,
                identity: Some(self.identities[i]),
            },
            offset,
            bytes,
        }
    }

    fn draws(&self) -> Vec<SceneFabricDraw<'_>> {
        let commands = [
            SceneFabricDrawCommand::Draw {
                vertices: 0..6,
                instances: 0..1,
            },
            SceneFabricDrawCommand::Indexed {
                indices: 0..6,
                base_vertex: -1,
                instances: 0..1,
            },
            SceneFabricDrawCommand::Indirect {
                arguments: self.slice(2, 2, 40, 16),
            },
            SceneFabricDrawCommand::IndexedIndirect {
                arguments: self.slice(3, 2, 40, 20),
            },
        ];
        commands
            .into_iter()
            .enumerate()
            .map(|(i, command)| SceneFabricDraw {
                pipeline: &self.pipeline,
                bind_groups: vec![SceneFabricBindGroup {
                    index: 0,
                    group: &self.group,
                    dynamic_offsets: vec![],
                }],
                vertex_buffers: vec![],
                index_buffer: match i {
                    1 => Some(SceneFabricIndexBuffer {
                        slice: self.slice(i, 1, 8, 24),
                        format: IndexFormat::Uint32,
                    }),
                    3 => Some(SceneFabricIndexBuffer {
                        slice: self.slice(i, 1, 8, 24),
                        format: IndexFormat::Uint32,
                    }),
                    _ => None,
                },
                command,
            })
            .collect()
    }

    fn prepare<'a>(
        &'a self,
        rhi: &SceneRhi,
        draws: Vec<SceneFabricDraw<'a>>,
    ) -> Result<SceneFabricRuntime<'a>, SceneFabricRuntimeError> {
        prepare_with_objects(
            &self.scene,
            rhi,
            SceneFabricRequest {
                frame: FRAME,
                extent: Extent3d::new_2d(4, 4),
                items: &self.items,
                active_passes: &[PASS],
                fulfilled_dependencies: &[],
                resources: vec![
                    SceneFabricResource::Texture {
                        key: COLOR,
                        frame: FRAME,
                        version: 0,
                        texture: &self.texture,
                        default_view: &self.view,
                        entry_state: TextureState::initial(),
                        exit_state: TextureState::copy_src(),
                        mip_levels: 1,
                        array_layers: 1,
                    },
                    SceneFabricResource::Buffer {
                        key: PALETTE,
                        frame: FRAME,
                        version: 0,
                        buffer: &self.palette,
                        offset: 0,
                    },
                ],
                recorders: vec![SceneFabricPass::Graphics { pass: PASS, draws }],
            },
            &self.templates,
            &self.scopes,
            self.identities
                .iter()
                .enumerate()
                .map(|(i, &identity)| SceneFabricObjectResource {
                    identity,
                    layout: self.templates[1].layout,
                    resource: SceneFabricResource::Buffer {
                        key: DATA,
                        frame: FRAME,
                        version: 10 + i as u32,
                        buffer: &self.buffers[i],
                        offset: Self::base(i),
                    },
                })
                .collect(),
        )
    }
}

struct LeaseIds {
    pipelines: Vec<prism_render_driver::RenderPipelineId>,
    groups: Vec<prism_render_driver::BindGroupId>,
    buffers: Vec<prism_render_driver::BufferId>,
    textures: Vec<prism_render_driver::TextureId>,
    views: Vec<prism_render_driver::TextureViewId>,
}

impl LeaseIds {
    fn from(runtime: &SceneFabricRuntime<'_>) -> Self {
        Self {
            pipelines: runtime
                ._render_pipeline_leases
                .iter()
                .map(|lease| lease.id())
                .collect(),
            groups: runtime
                ._bind_group_leases
                .iter()
                .map(|lease| lease.id())
                .collect(),
            buffers: runtime
                ._buffer_leases
                .iter()
                .map(|lease| lease.id())
                .collect(),
            textures: runtime
                ._texture_leases
                .iter()
                .map(|lease| lease.id())
                .collect(),
            views: runtime
                ._view_leases
                .iter()
                .map(|lease| lease.id())
                .collect(),
        }
    }

    fn assert_live(&self, rhi: &SceneRhi) {
        for &id in &self.pipelines {
            let _ = rhi.device().wgpu_render_pipeline(id);
        }
        for &id in &self.groups {
            let _ = rhi.device().wgpu_bind_group(id);
        }
        for &id in &self.buffers {
            let _ = rhi.device().wgpu_buffer(id);
        }
        for &id in &self.textures {
            let _ = rhi.device().wgpu_texture(id);
        }
        for &id in &self.views {
            let _ = rhi.device().wgpu_texture_view(id);
        }
    }

    fn assert_released(&self, rhi: &SceneRhi) {
        // Stale generational-ID panics are the expected assertion here.
        for &id in &self.pipelines {
            assert!(
                catch_unwind(AssertUnwindSafe(|| rhi.device().wgpu_render_pipeline(id))).is_err()
            );
        }
        for &id in &self.groups {
            assert!(catch_unwind(AssertUnwindSafe(|| rhi.device().wgpu_bind_group(id))).is_err());
        }
        for &id in &self.buffers {
            assert!(catch_unwind(AssertUnwindSafe(|| rhi.device().wgpu_buffer(id))).is_err());
        }
        for &id in &self.textures {
            assert!(catch_unwind(AssertUnwindSafe(|| rhi.device().wgpu_texture(id))).is_err());
        }
        for &id in &self.views {
            assert!(catch_unwind(AssertUnwindSafe(|| rhi.device().wgpu_texture_view(id))).is_err());
        }
    }
}

fn assert_pixels(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fabric-four-quadrants-readback"),
        size: 1024,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: Some(4),
            },
        },
        wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    staging.slice(..).map_async(wgpu::MapMode::Read, |result| {
        result.expect("graphics readback map")
    });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = staging.slice(..).get_mapped_range().unwrap();
    for row in 0..4 {
        for col in 0..4 {
            let q = usize::from(row < 2) * 2 + usize::from(col >= 2);
            let offset = row * 256 + col * 4;
            assert_eq!(
                &mapped[offset..offset + 4],
                &COLORS[q],
                "pixel ({col},{row}) quadrant {q}"
            );
        }
    }
    drop(mapped);
    staging.unmap();
}

#[test]
fn real_direct_indexed_indirect_draws_preserve_object_identity_and_completion_leases() {
    let Some((device, queue, adapter, render_device)) = hardware_context() else {
        return;
    };
    let rhi = SceneRhi::from_bevy(&adapter, &render_device, &RenderQueue::new(queue.clone()));
    let fixture = Fixture::new(&device, &queue, &render_device);
    let runtime = fixture.prepare(&rhi, fixture.draws()).unwrap();
    let compiled = runtime.graph.declaration();
    assert_eq!(
        compiled.passes().len(),
        1,
        "one domain-batch, not one pass per object"
    );
    assert_eq!(
        compiled.resources().len(),
        6,
        "four objects and two shared resources"
    );
    let expected: Vec<_> = fixture
        .identities
        .iter()
        .enumerate()
        .map(|(i, &identity)| {
            let id = compiled.object_resource_id(DATA, FRAME, identity).unwrap();
            let binding = compiled.resources()[id.0 as usize].external.unwrap();
            assert_eq!(binding.version, 10 + i as u32);
            let PhysicalResource::Buffer { id, offset } = binding.physical else {
                panic!("object buffer")
            };
            assert_eq!(offset, Fixture::base(i));
            assert!(
                offset + 64 < rhi.device().wgpu_buffer(id).size(),
                "object allocation is a bounded interior native suballocation"
            );
            (id, offset)
        })
        .collect();
    let ids = LeaseIds::from(&runtime);
    assert_eq!(ids.pipelines.len(), 4);
    assert_eq!(ids.groups.len(), 4);
    let mut submission = runtime.submit_tracked_with(
        &rhi,
        |recorded| {
            let commands = recorded.commands();
            let draws: Vec<_> = commands
                .passes
                .iter()
                .filter_map(|pass| match pass {
                    prism_render_driver::Pass::Render { commands, .. } => Some(commands.as_slice()),
                    _ => None,
                })
                .collect();
            assert_eq!(draws.len(), 1);
            assert!(draws[0].contains(&RenderCommand::Draw {
                vertices: 0..6,
                instances: 0..1
            }));
            assert!(draws[0].contains(&RenderCommand::DrawIndexed {
                indices: 0..6,
                base_vertex: -1,
                instances: 0..1
            }));
            assert!(draws[0].contains(&RenderCommand::DrawIndirect {
                buffer: expected[2].0,
                offset: expected[2].1 + 40
            }));
            assert!(draws[0].contains(&RenderCommand::DrawIndexedIndirect {
                buffer: expected[3].0,
                offset: expected[3].1 + 40
            }));
            let indexes: Vec<_> = draws[0]
                .iter()
                .filter_map(|command| match command {
                    RenderCommand::SetIndexBuffer(binding) => Some(*binding),
                    _ => None,
                })
                .collect();
            assert_eq!(indexes.len(), 2);
            for (binding, i) in indexes.iter().zip([1, 3]) {
                assert_eq!(binding.buffer, expected[i].0);
                assert_eq!(binding.offset, expected[i].1 + 8);
                assert_eq!(binding.format, IndexFormat::Uint32);
                assert_eq!(binding.size.map(|size| size.get()), Some(24));
                assert!(
                    binding.offset + binding.size.unwrap().get() < expected[i].1 + 64,
                    "both indexed commands bind only the semantic index slice"
                );
            }
            rhi.queue().encode(commands)
        },
        |native| Box::new(queue.submit([native])),
    );
    ids.assert_live(&rhi);
    let foreign = SceneRhi::from_bevy(&adapter, &render_device, &RenderQueue::new(queue.clone()));
    submission = submission
        .wait_for_completion(&foreign)
        .expect_err("foreign table cannot retire leases");
    ids.assert_live(&rhi);
    let token = std::mem::replace(&mut submission.completion, Box::new(0u32));
    submission = submission
        .wait_for_completion(&rhi)
        .expect_err("unsupported completion evidence is not success");
    ids.assert_live(&rhi);
    submission.completion = token;
    submission
        .wait_for_completion(&rhi)
        .expect("actual graphics completion");
    ids.assert_released(&rhi);
    assert_pixels(&device, &queue, &fixture.texture);
}

#[test]
fn host_encoded_graphics_retains_leases_after_wrappers_drop_until_native_completion() {
    let Some((device, queue, adapter, render_device)) = hardware_context() else {
        return;
    };
    let rhi = SceneRhi::from_bevy(&adapter, &render_device, &RenderQueue::new(queue.clone()));
    let fixture = Fixture::new(&device, &queue, &render_device);
    let runtime = fixture.prepare(&rhi, fixture.draws()).unwrap();
    let ids = LeaseIds::from(&runtime);
    let (native, recorded) = runtime.encode(&rhi);
    let readback = fixture.texture.deref().clone();
    drop(fixture);
    ids.assert_live(&rhi);
    assert!(recorded.allocations().is_empty());
    queue.submit([native]);
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    ids.assert_released(&rhi);
    assert_pixels(&device, &queue, &readback);
    recorded.release(rhi.device().as_ref());
}

#[test]
fn unsubmitted_graphics_releases_imports_but_unconfirmed_host_handoff_preserves_them() {
    let Some((device, queue, adapter, render_device)) = hardware_context() else {
        return;
    };
    let rhi = SceneRhi::from_bevy(&adapter, &render_device, &RenderQueue::new(queue.clone()));
    let fixture = Fixture::new(&device, &queue, &render_device);
    let runtime = fixture.prepare(&rhi, fixture.draws()).unwrap();
    let ids = LeaseIds::from(&runtime);
    drop(runtime);
    ids.assert_released(&rhi);
    let runtime = fixture.prepare(&rhi, fixture.draws()).unwrap();
    let ids = LeaseIds::from(&runtime);
    let (native, recorded) = runtime.encode(&rhi);
    drop(native);
    device.poll(wgpu::PollType::Poll).unwrap();
    // A dropped host callback is not confirmation that a handoff completed.
    // Its conservative owner intentionally retains these entries.
    ids.assert_live(&rhi);
    recorded.release(rhi.device().as_ref());
}

#[test]
fn typed_graphics_prepare_rejects_wrong_identity_scope_kind_ranges_and_command_metadata() {
    let Some((device, queue, adapter, render_device)) = hardware_context() else {
        return;
    };
    let rhi = SceneRhi::from_bevy(&adapter, &render_device, &RenderQueue::new(queue.clone()));
    let fixture = Fixture::new(&device, &queue, &render_device);
    for case in 0..14 {
        let mut draws = fixture.draws();
        match case {
            0 => {
                draws[1]
                    .index_buffer
                    .as_mut()
                    .unwrap()
                    .slice
                    .access
                    .identity = None
            }
            1 => draws[1].index_buffer.as_mut().unwrap().slice.access.ordinal = 2,
            2 => {
                draws[1]
                    .index_buffer
                    .as_mut()
                    .unwrap()
                    .slice
                    .access
                    .identity = Some(ObjectResourceIdentity::new(
                    fixture.identities[1].object(),
                    99,
                    ROLE,
                ))
            }
            3 => {
                draws[1]
                    .index_buffer
                    .as_mut()
                    .unwrap()
                    .slice
                    .access
                    .identity = Some(ObjectResourceIdentity::new(
                    fixture.identities[1].object(),
                    11,
                    PayloadRole(9),
                ))
            }
            4 => {
                draws[1]
                    .index_buffer
                    .as_mut()
                    .unwrap()
                    .slice
                    .access
                    .identity = Some(ObjectResourceIdentity::new(
                    RenderObjectId::Surface(SceneHandle::new(7, 99)),
                    11,
                    ROLE,
                ))
            }
            5 => draws[1].index_buffer.as_mut().unwrap().slice.offset = 9,
            6 => draws[1].index_buffer.as_mut().unwrap().slice.bytes = 20,
            7 => draws[1].index_buffer = None,
            8 => draws[3].index_buffer.as_mut().unwrap().slice.bytes = 60,
            9 => {
                draws[2].command = SceneFabricDrawCommand::Indirect {
                    arguments: fixture.slice(2, 2, 40, 12),
                }
            }
            10 => {
                draws[2].command = SceneFabricDrawCommand::Indirect {
                    arguments: fixture.slice(2, 2, 41, 16),
                }
            }
            11 => {
                draws[2].command = SceneFabricDrawCommand::Indirect {
                    arguments: fixture.slice(2, 2, u64::MAX, 16),
                }
            }
            12 => draws[0].bind_groups.push(SceneFabricBindGroup {
                index: 0,
                group: &fixture.group,
                dynamic_offsets: vec![],
            }),
            13 => {
                draws[0].command = SceneFabricDrawCommand::Draw {
                    vertices: 6..6,
                    instances: 0..1,
                }
            }
            _ => unreachable!(),
        }
        assert!(
            matches!(
                fixture.prepare(&rhi, draws),
                Err(SceneFabricRuntimeError::Command { .. }
                    | SceneFabricRuntimeError::CommandAccess { .. })
            ),
            "negative case {case}"
        );
    }
}
