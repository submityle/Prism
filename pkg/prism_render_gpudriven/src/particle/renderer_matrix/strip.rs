//! GPU-only segmented arc-length scan. No source data returns to the host.

use super::*;

mod tessellation;
pub use tessellation::ParticleStripTessellation;
pub(super) use tessellation::TessellationGpu;

pub(super) const STRIP_VERTEX_BYTES: u64 = 16;

/// Ribbon/Beam longitudinal UV density and optional discontinuity limits.
/// Limits are inclusive; `None` disables that limit, while `Some(0)` is an
/// explicit zero limit (and therefore disconnects every positive edge/gap).
/// Emitter/RibbonId changes, non-increasing births, invalid records and
/// zero-length edges always break, independent of these options.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleStripSettings {
    pub uv_units_per_world_unit: f32,
    pub max_segment_length: Option<f32>,
    /// Difference of the immutable u64 birth sequences, not frame age or slot.
    pub max_birth_gap: Option<u64>,
}

impl Default for ParticleStripSettings {
    fn default() -> Self {
        Self {
            uv_units_per_world_unit: 1.0,
            max_segment_length: None,
            max_birth_gap: None,
        }
    }
}

impl ParticleStripSettings {
    pub fn validate(self) -> bool {
        self.uv_units_per_world_unit.is_finite()
            && self.uv_units_per_world_unit >= 0.0
            && self
                .max_segment_length
                .is_none_or(|v| v.is_finite() && v >= 0.0)
    }

    fn bytes(self, capacity: u32) -> [u8; 32] {
        let mut bytes = [0; 32];
        let gap = self.max_birth_gap.unwrap_or(0);
        for (index, word) in [
            self.uv_units_per_world_unit.to_bits(),
            self.max_segment_length.unwrap_or(0.0).to_bits(),
            u32::from(self.max_segment_length.is_some())
                | (u32::from(self.max_birth_gap.is_some()) << 1),
            capacity,
            gap as u32,
            (gap >> 32) as u32,
            0,
            0,
        ]
        .into_iter()
        .enumerate()
        {
            bytes[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }
}

pub(super) struct StripGpu {
    pub tessellation: Option<TessellationGpu>,
    capacity: u32,
    buffers: [BufferId; 2],
    params: BufferId,
    shader: ShaderModuleId,
    layout: BindGroupLayoutId,
    pipeline_layout: PipelineLayoutId,
    init_pipeline: ComputePipelineId,
    scan_pipeline: ComputePipelineId,
    init_group: BindGroupId,
    scan_groups: Vec<BindGroupId>,
    steps: Vec<BufferId>,
}

impl StripGpu {
    pub fn new<D: RenderDevice + ?Sized>(
        device: &D,
        capacity: u32,
        input: BufferId,
        input_count: BufferId,
        visible: BufferId,
        control: BufferId,
        tessellation: Option<TessellationGpu>,
    ) -> Self {
        let buffers = core::array::from_fn(|_| {
            device.create_buffer(&BufferDescriptor::new(
                u64::from(capacity) * STRIP_VERTEX_BYTES,
                BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            ))
        });
        let params = device.create_buffer(&BufferDescriptor::new(
            32,
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        ));
        let shader = device.create_shader_module(&ShaderModuleDescriptor::wgsl(include_str!(
            "../../shaders/particle_renderer_strip.wgsl"
        )));
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some(String::from("particle-strip-bgl")),
            entries: (0..8)
                .map(|binding| {
                    buffer_entry(
                        binding,
                        match binding {
                            4 | 7 => BufferBindingType::Uniform,
                            6 => BufferBindingType::Storage { read_only: false },
                            _ => BufferBindingType::Storage { read_only: true },
                        },
                        ShaderStages::COMPUTE,
                    )
                })
                .collect(),
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some(String::from("particle-strip-pl")),
            bind_group_layouts: vec![layout],
            push_constant_ranges: Vec::new(),
        });
        let init_pipeline = make_compute(device, pipeline_layout, shader, "strip_edges");
        let scan_pipeline = make_compute(device, pipeline_layout, shader, "strip_scan");
        let group = |source, destination, step| {
            device.create_bind_group(&BindGroupDescriptor {
                label: Some(String::from("particle-strip-bg")),
                layout: Some(layout),
                entries: vec![
                    bind_buffer(0, input),
                    bind_buffer(1, visible),
                    bind_buffer(2, control),
                    bind_buffer(3, input_count),
                    bind_buffer(4, params),
                    bind_buffer(5, source),
                    bind_buffer(6, destination),
                    bind_buffer(7, step),
                ],
            })
        };
        let init_group = group(buffers[1], buffers[0], params);
        let mut scan_groups = Vec::new();
        let mut steps = Vec::new();
        let mut offset = 1u32;
        while offset < capacity {
            let step = device.create_buffer(&BufferDescriptor::new(
                16,
                BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            ));
            let index = steps.len() % 2;
            scan_groups.push(group(buffers[index], buffers[1 - index], step));
            steps.push(step);
            // Capacity was already admitted as a representable power-of-two
            // padded sort capacity by the owning stage.
            offset *= 2;
        }
        Self {
            tessellation,
            capacity,
            buffers,
            params,
            shader,
            layout,
            pipeline_layout,
            init_pipeline,
            scan_pipeline,
            init_group,
            scan_groups,
            steps,
        }
    }

    pub fn output(&self) -> BufferId {
        self.buffers[self.steps.len() % 2]
    }

    pub fn initialize_static(&self, queue: &impl RenderQueue) {
        if let Some(tessellation) = &self.tessellation {
            tessellation.initialize_static(queue);
        }
        for (index, step) in self.steps.iter().copied().enumerate() {
            let mut bytes = [0; 16];
            bytes[..4].copy_from_slice(&(1u32 << index).to_le_bytes());
            queue.write_buffer(step, 0, &bytes);
        }
    }

    pub fn upload(&self, queue: &impl RenderQueue, material: ParticleSurfaceMaterial) {
        let settings = material.strip;
        queue.write_buffer(self.params, 0, &settings.bytes(self.capacity));
        if let Some(tessellation) = &self.tessellation {
            tessellation.upload(queue, material);
        }
    }

    pub fn append(
        &self,
        graph: &mut RenderGraph,
        input: BufferHandle,
        input_count: BufferHandle,
        visible: BufferHandle,
        control: BufferHandle,
    ) -> BufferHandle {
        let params = import_buffer(
            graph,
            "particle-strip-settings",
            self.params,
            32,
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            BufferState::copy_dst(),
        );
        let mut buffers = self.buffers.map(|buffer| {
            import_buffer(
                graph,
                "particle-strip-vertices",
                buffer,
                u64::from(self.capacity) * STRIP_VERTEX_BYTES,
                BufferUsages::STORAGE | BufferUsages::COPY_SRC,
                BufferState::storage_write(PipelineStages::COMPUTE_SHADER),
            )
        });
        let groups = self.capacity.div_ceil(64);
        let mut output = buffers[0];
        let pipeline = self.init_pipeline;
        let group = self.init_group;
        graph.add_compute_pass("particle-strip-edges", PassFlags::SIDE_EFFECT, |builder| {
            builder.read_storage_buffer(input);
            builder.read_storage_buffer(input_count);
            builder.read_storage_buffer(visible);
            builder.read_storage_buffer(control);
            builder.read_uniform(params);
            output = builder.write_storage_buffer(buffers[0]);
            move |context| {
                context
                    .set_compute_pipeline(pipeline)
                    .set_compute_bind_group(0, group, Vec::new())
                    .dispatch(groups, 1, 1);
            }
        });
        buffers[0] = output;
        for (index, group) in self.scan_groups.iter().copied().enumerate() {
            let source = buffers[index % 2];
            let destination = buffers[1 - index % 2];
            let step = import_buffer(
                graph,
                "particle-strip-scan-step",
                self.steps[index],
                16,
                BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                BufferState::copy_dst(),
            );
            let pipeline = self.scan_pipeline;
            graph.add_compute_pass(
                format!("particle-strip-scan-{index}"),
                PassFlags::SIDE_EFFECT,
                |builder| {
                    builder.read_storage_buffer(source);
                    builder.read_uniform(step);
                    output = builder.write_storage_buffer(destination);
                    move |context| {
                        context
                            .set_compute_pipeline(pipeline)
                            .set_compute_bind_group(0, group, Vec::new())
                            .dispatch(groups, 1, 1);
                    }
                },
            );
            buffers[1 - index % 2] = output;
        }
        output
    }

    pub fn destroy<D: RenderDevice + ?Sized>(&self, device: &D) {
        if let Some(tessellation) = &self.tessellation {
            tessellation.destroy(device);
        }
        device.destroy_bind_group(self.init_group);
        for &group in &self.scan_groups {
            device.destroy_bind_group(group);
        }
        for &step in &self.steps {
            device.destroy_buffer(step);
        }
        for buffer in self.buffers {
            device.destroy_buffer(buffer);
        }
        device.destroy_buffer(self.params);
        device.destroy_compute_pipeline(self.init_pipeline);
        device.destroy_compute_pipeline(self.scan_pipeline);
        device.destroy_pipeline_layout(self.pipeline_layout);
        device.destroy_bind_group_layout(self.layout);
        device.destroy_shader_module(self.shader);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_render_driver::Instance as _;
    use prism_render_driver_null::NullInstance;

    #[test]
    fn strip_settings_validate_limits_and_preserve_full_birth_gap() {
        assert!(ParticleStripSettings::default().validate());
        for invalid in [f32::NAN, f32::INFINITY, -1.0] {
            assert!(!ParticleStripSettings {
                uv_units_per_world_unit: invalid,
                ..Default::default()
            }
            .validate());
            assert!(!ParticleStripSettings {
                max_segment_length: Some(invalid),
                ..Default::default()
            }
            .validate());
        }
        let settings = ParticleStripSettings {
            uv_units_per_world_unit: 2.0,
            max_segment_length: Some(0.0),
            max_birth_gap: Some(0x1234_5678_9abc_def0),
        };
        assert!(settings.validate());
        let bytes = settings.bytes(17);
        let words: Vec<_> = bytes
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        assert_eq!(
            words,
            [2.0f32.to_bits(), 0, 3, 17, 0x9abc_def0, 0x1234_5678, 0, 0]
        );
        assert_eq!(ParticleStripSettings::default().bytes(1)[8..12], [0; 4]);
    }

    #[test]
    fn strip_configuration_is_atomic_and_resources_retire_with_stage() {
        let instance = NullInstance::new();
        let adapter = instance.request_adapter(&Default::default()).unwrap();
        let (device, queue) = instance
            .create_device(&adapter, &Default::default())
            .unwrap();
        let baseline = device.live_resource_count();
        for kind in [RendererKind::Ribbon, RendererKind::Beam] {
            let geometry = if kind == RendererKind::Ribbon {
                RendererGeometry::Ribbon {
                    chain_count: 65,
                    segments_per_chain: 1,
                    first_instance: 0,
                }
            } else {
                RendererGeometry::Beam {
                    chain_count: 65,
                    segments_per_chain: 1,
                    first_instance: 0,
                }
            };
            let route = ParticleRendererRoute::new(kind, SortStrategy::None, geometry).unwrap();
            let mut stage = ParticleRendererGpu::new(&device, 65, route).unwrap();
            let settings = ParticleStripSettings {
                uv_units_per_world_unit: 2.0,
                max_segment_length: Some(4.0),
                max_birth_gap: Some(u64::MAX),
            };
            stage.set_strip_settings(settings).unwrap();
            assert_eq!(stage.material.strip, settings);
            let resources = device.live_resource_count();
            for invalid in [
                ParticleStripSettings {
                    uv_units_per_world_unit: f32::NAN,
                    ..settings
                },
                ParticleStripSettings {
                    max_segment_length: Some(f32::INFINITY),
                    ..settings
                },
                ParticleStripSettings {
                    max_segment_length: Some(-1.0),
                    ..settings
                },
            ] {
                assert_eq!(
                    stage.set_strip_settings(invalid),
                    Err(ParticleRendererGpuError::InvalidInput)
                );
                assert_eq!(
                    stage.set_material(ParticleSurfaceMaterial {
                        strip: invalid,
                        ..stage.material
                    }),
                    Err(ParticleRendererGpuError::InvalidInput)
                );
                assert_eq!(stage.material.strip, settings);
                assert_eq!(device.live_resource_count(), resources);
            }
            // Registry materials and direct setters share a single policy; a
            // subsequent view must publish the most recent material's settings.
            stage
                .set_material(ParticleSurfaceMaterial {
                    strip: ParticleStripSettings::default(),
                    ..stage.material
                })
                .unwrap();
            stage
                .set_view(&queue, ParticleCullView::unrestricted())
                .unwrap();
            assert_eq!(stage.material.strip, ParticleStripSettings::default());
            stage.destroy(&device);
            assert_eq!(device.live_resource_count(), baseline);
        }
        let route = ParticleRendererRoute::new(
            RendererKind::Sprite,
            SortStrategy::None,
            RendererGeometry::Sprite {
                alive_count: 1,
                first_instance: 0,
            },
        )
        .unwrap();
        let mut stage = ParticleRendererGpu::new(&device, 1, route).unwrap();
        assert!(stage.strip_vertices().is_none());
        assert_eq!(
            stage.set_strip_settings(ParticleStripSettings::default()),
            Err(ParticleRendererGpuError::InvalidInput)
        );
        stage.destroy(&device);
        assert_eq!(device.live_resource_count(), baseline);
    }

    #[test]
    fn strip_graph_scan_is_logarithmic_and_handles_non_power_of_two_capacity() {
        let instance = NullInstance::new();
        let adapter = instance.request_adapter(&Default::default()).unwrap();
        let (device, queue) = instance
            .create_device(&adapter, &Default::default())
            .unwrap();
        let baseline = device.live_resource_count();
        for capacity in [1u32, 65, 129] {
            let route = ParticleRendererRoute::new(
                RendererKind::Ribbon,
                SortStrategy::None,
                RendererGeometry::Ribbon {
                    chain_count: capacity,
                    segments_per_chain: 1,
                    first_instance: 0,
                },
            )
            .unwrap();
            let stage = ParticleRendererGpu::new(&device, capacity, route).unwrap();
            stage
                .set_inputs(&queue, &[], ParticleCullView::unrestricted())
                .unwrap();
            let recorded = stage.execute(&device, &queue).unwrap();
            let mut scan_passes = 0;
            let mut edges_seen = false;
            let mut raster_seen = false;
            for pass in &recorded.commands().passes {
                match pass {
                    rhi::Pass::Compute { label, commands } => {
                        let label = label.as_deref().unwrap_or("");
                        if label == "particle-strip-edges"
                            || label.starts_with("particle-strip-scan-")
                        {
                            assert!(!raster_seen);
                            if label == "particle-strip-edges" {
                                assert!(!edges_seen);
                                edges_seen = true;
                            } else {
                                assert!(edges_seen);
                                scan_passes += 1;
                            }
                            let dispatches: Vec<_> = commands
                                .iter()
                                .filter_map(|command| match command {
                                    rhi::ComputeCommand::Dispatch { x, y, z } => Some((*x, *y, *z)),
                                    _ => None,
                                })
                                .collect();
                            assert_eq!(dispatches, [(capacity.div_ceil(64), 1, 1)]);
                        }
                    }
                    rhi::Pass::Render { .. } => {
                        assert!(edges_seen);
                        assert_eq!(scan_passes, capacity.next_power_of_two().trailing_zeros());
                        raster_seen = true;
                    }
                    _ => {}
                }
            }
            assert!(edges_seen && raster_seen);
            assert_eq!(scan_passes, capacity.next_power_of_two().trailing_zeros());
            recorded.release(&device);
            stage.destroy(&device);
            assert_eq!(device.live_resource_count(), baseline);
        }
    }
}
