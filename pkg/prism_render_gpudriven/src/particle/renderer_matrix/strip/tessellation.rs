//! Bounded GPU curve subdivision, parallel count/arc scan and compact emission.

use super::*;

/// Opt-in Catmull-Rom/Hermite strips, with a fixed allocation budget and
/// camera-dependent draw work. Neighbors never cross a discontinuity head.
/// Screen-space targets use quarter-point samples, not a strict error bound.
/// Each source edge emits 1..=max_subdivisions straight GPU-generated subedges.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleStripTessellation {
    /// Maximum subedges per source edge; accepted range is 1..=64.
    pub max_subdivisions: u32,
    pub target_segment_pixels: f32,
    pub target_curve_error_pixels: f32,
}

impl Default for ParticleStripTessellation {
    fn default() -> Self {
        Self {
            max_subdivisions: 16,
            target_segment_pixels: 16.0,
            target_curve_error_pixels: 0.5,
        }
    }
}

impl ParticleStripTessellation {
    pub fn validate(self) -> bool {
        (1..=64).contains(&self.max_subdivisions)
            && self.target_segment_pixels.is_finite()
            && self.target_segment_pixels > 0.0
            && self.target_curve_error_pixels.is_finite()
            && self.target_curve_error_pixels > 0.0
    }

    /// Admission runs before any stage allocation. The expanded budget is
    /// bounded by both storage binding size and u32 indirect instance count.
    pub(crate) fn admit<D: RenderDevice + ?Sized>(
        self,
        device: &D,
        capacity: u32,
        route: ParticleRendererRoute,
    ) -> Result<(), ParticleRendererGpuError> {
        if !self.validate() || !matches!(route.kind(), RendererKind::Ribbon | RendererKind::Beam) {
            return Err(ParticleRendererGpuError::InvalidInput);
        }
        let limits = device.capabilities().limits;
        if limits.max_storage_buffers_per_shader_stage < 8 {
            return Err(ParticleRendererGpuError::BindingLimitTooSmall {
                requested: 8,
                limit: limits.max_storage_buffers_per_shader_stage,
            });
        }
        if limits.max_bindings_per_bind_group < 11 {
            return Err(ParticleRendererGpuError::BindingLimitTooSmall {
                requested: 11,
                limit: limits.max_bindings_per_bind_group,
            });
        }
        let edges = capacity
            .checked_mul(self.max_subdivisions)
            .ok_or(ParticleRendererGpuError::CapacityOverflow)?;
        edges
            .checked_mul(3)
            .ok_or(ParticleRendererGpuError::CapacityOverflow)?;
        let size = u64::from(edges) * 48;
        let limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if size > limit {
            return Err(ParticleRendererGpuError::BufferTooLarge {
                resource: "particle tessellated strip edges",
                requested: size,
                limit,
            });
        }
        Ok(())
    }
}

pub(crate) struct TessellationGpu {
    pub settings: ParticleStripTessellation,
    capacity: u32,
    route: ParticleRendererRoute,
    emitter_local: bool,
    pub geometry: BufferId,
    records: [BufferId; 2],
    params: BufferId,
    shader: ShaderModuleId,
    layout: BindGroupLayoutId,
    pipeline_layout: PipelineLayoutId,
    count_pipeline: ComputePipelineId,
    scan_pipeline: ComputePipelineId,
    emit_pipeline: ComputePipelineId,
    count_group: Option<BindGroupId>,
    emit_group: Option<BindGroupId>,
    scan_groups: Vec<BindGroupId>,
    steps: Vec<BufferId>,
}

impl TessellationGpu {
    pub fn new<D: RenderDevice + ?Sized>(
        device: &D,
        capacity: u32,
        route: ParticleRendererRoute,
        settings: ParticleStripTessellation,
        emitter_local: bool,
    ) -> Self {
        let storage = BufferUsages::STORAGE | BufferUsages::COPY_SRC;
        let geometry = device.create_buffer(&BufferDescriptor::new(
            u64::from(capacity) * u64::from(settings.max_subdivisions) * 48,
            storage,
        ));
        let records = core::array::from_fn(|_| {
            device.create_buffer(&BufferDescriptor::new(u64::from(capacity) * 16, storage))
        });
        let params = device.create_buffer(&BufferDescriptor::new(
            48,
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        ));
        let shader = device.create_shader_module(&ShaderModuleDescriptor::wgsl(include_str!(
            "../../../shaders/particle_renderer_tessellate.wgsl"
        )));
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some(String::from("particle-strip-tessellation-bgl")),
            entries: (0..11)
                .map(|binding| {
                    buffer_entry(
                        binding,
                        match binding {
                            4 | 7 | 10 => BufferBindingType::Uniform,
                            6 | 8 | 9 => BufferBindingType::Storage { read_only: false },
                            _ => BufferBindingType::Storage { read_only: true },
                        },
                        ShaderStages::COMPUTE,
                    )
                })
                .collect(),
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some(String::from("particle-strip-tessellation-pl")),
            bind_group_layouts: vec![layout],
            push_constant_ranges: Vec::new(),
        });
        let count_pipeline = make_compute(device, pipeline_layout, shader, "tess_count");
        let scan_pipeline = make_compute(device, pipeline_layout, shader, "tess_scan");
        let emit_pipeline = make_compute(device, pipeline_layout, shader, "tess_emit");
        let mut steps = Vec::new();
        let mut offset = 1u32;
        while offset < capacity {
            steps.push(device.create_buffer(&BufferDescriptor::new(
                16,
                BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            )));
            offset *= 2;
        }
        // The count/emit groups also bind a real 16-byte dummy step for N=1.
        if steps.is_empty() {
            steps.push(device.create_buffer(&BufferDescriptor::new(
                16,
                BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            )));
        }
        Self {
            settings,
            capacity,
            route,
            emitter_local,
            geometry,
            records,
            params,
            shader,
            layout,
            pipeline_layout,
            count_pipeline,
            scan_pipeline,
            emit_pipeline,
            count_group: None,
            emit_group: None,
            scan_groups: Vec::new(),
            steps,
        }
    }

    fn scan_count(&self) -> usize {
        self.capacity.next_power_of_two().trailing_zeros() as usize
    }

    pub fn prefixes(&self) -> BufferId {
        self.records[self.scan_count() % 2]
    }

    pub fn bind<D: RenderDevice + ?Sized>(
        &mut self,
        device: &D,
        input: BufferId,
        visible: BufferId,
        control: BufferId,
        strip: BufferId,
        camera: BufferId,
        indexed: BufferId,
    ) {
        let layout = self.layout;
        let params = self.params;
        let geometry = self.geometry;
        let group = |source, destination, step| {
            device.create_bind_group(&BindGroupDescriptor {
                label: Some(String::from("particle-strip-tessellation-bg")),
                layout: Some(layout),
                entries: vec![
                    bind_buffer(0, input),
                    bind_buffer(1, visible),
                    bind_buffer(2, control),
                    bind_buffer(3, strip),
                    bind_buffer(4, params),
                    bind_buffer(5, source),
                    bind_buffer(6, destination),
                    bind_buffer(7, camera),
                    bind_buffer(8, geometry),
                    bind_buffer(9, indexed),
                    bind_buffer(10, step),
                ],
            })
        };
        self.count_group = Some(group(self.records[1], self.records[0], self.steps[0]));
        self.emit_group = Some(group(
            self.prefixes(),
            self.records[1 - self.scan_count() % 2],
            self.steps[0],
        ));
        self.scan_groups = (0..self.scan_count())
            .map(|i| group(self.records[i % 2], self.records[1 - i % 2], self.steps[i]))
            .collect();
    }

    pub fn initialize_static(&self, queue: &impl RenderQueue) {
        for (i, &step) in self.steps.iter().enumerate() {
            let mut bytes = [0; 16];
            bytes[..4].copy_from_slice(&(1u32 << i).to_le_bytes());
            queue.write_buffer(step, 0, &bytes);
        }
    }

    pub fn upload(&self, queue: &impl RenderQueue, material: ParticleSurfaceMaterial) {
        queue.write_buffer(self.params, 0, &self.parameter_bytes(material));
    }

    fn parameter_bytes(&self, material: ParticleSurfaceMaterial) -> [u8; 48] {
        let span = match self.route.geometry {
            RendererGeometry::Ribbon {
                segments_per_chain, ..
            }
            | RendererGeometry::Beam {
                segments_per_chain, ..
            } => segments_per_chain,
            _ => unreachable!(),
        };
        let words = [
            self.capacity,
            self.settings.max_subdivisions,
            if self.emitter_local {
                self.capacity
            } else {
                self.route.geometry_count()
            },
            span,
            self.settings.target_segment_pixels.to_bits(),
            self.settings.target_curve_error_pixels.to_bits(),
            material.strip.uv_units_per_world_unit.to_bits(),
            material.ribbon_width.to_bits(),
            if self.emitter_local {
                0
            } else {
                self.route.first_instance()
            },
            u32::from(self.route.kind() == RendererKind::Beam),
            0,
            0,
        ];
        let mut bytes = [0; 48];
        for (i, word) in words.into_iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    pub fn append(
        &self,
        graph: &mut RenderGraph,
        input: BufferHandle,
        visible: BufferHandle,
        control: BufferHandle,
        strip: BufferHandle,
        camera: BufferHandle,
        indexed: BufferHandle,
    ) -> (BufferHandle, BufferHandle) {
        let params = import_buffer(
            graph,
            "particle-strip-tessellation-settings",
            self.params,
            48,
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            BufferState::copy_dst(),
        );
        let mut records = self.records.map(|buffer| {
            import_buffer(
                graph,
                "particle-strip-tessellation-counts",
                buffer,
                u64::from(self.capacity) * 16,
                BufferUsages::STORAGE | BufferUsages::COPY_SRC,
                BufferState::storage_write(PipelineStages::COMPUTE_SHADER),
            )
        });
        let mut geometry = import_buffer(
            graph,
            "particle-strip-tessellated-geometry",
            self.geometry,
            u64::from(self.capacity) * u64::from(self.settings.max_subdivisions) * 48,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            BufferState::storage_write(PipelineStages::COMPUTE_SHADER),
        );
        let groups = self.capacity.div_ceil(64);
        let mut output = records[0];
        let pipeline = self.count_pipeline;
        let group = self
            .count_group
            .expect("tessellation bound at construction");
        graph.add_compute_pass(
            "particle-strip-tessellation-count",
            PassFlags::SIDE_EFFECT,
            |b| {
                b.read_storage_buffer(input);
                b.read_storage_buffer(visible);
                b.read_storage_buffer(control);
                b.read_storage_buffer(strip);
                b.read_uniform(camera);
                b.read_uniform(params);
                output = b.write_storage_buffer(records[0]);
                geometry = b.write_storage_buffer(geometry);
                move |c| {
                    c.set_compute_pipeline(pipeline)
                        .set_compute_bind_group(0, group, Vec::new())
                        .dispatch(groups, 1, 1);
                }
            },
        );
        records[0] = output;
        for (i, &group) in self.scan_groups.iter().enumerate() {
            let step = import_buffer(
                graph,
                "particle-strip-tessellation-step",
                self.steps[i],
                16,
                BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                BufferState::copy_dst(),
            );
            let pipeline = self.scan_pipeline;
            graph.add_compute_pass(
                format!("particle-strip-tessellation-scan-{i}"),
                PassFlags::SIDE_EFFECT,
                |b| {
                    b.read_storage_buffer(records[i % 2]);
                    b.read_uniform(step);
                    output = b.write_storage_buffer(records[1 - i % 2]);
                    move |c| {
                        c.set_compute_pipeline(pipeline)
                            .set_compute_bind_group(0, group, Vec::new())
                            .dispatch(groups, 1, 1);
                    }
                },
            );
            records[1 - i % 2] = output;
        }
        let mut indexed_output = indexed;
        let pipeline = self.emit_pipeline;
        let group = self.emit_group.expect("tessellation bound at construction");
        graph.add_compute_pass(
            "particle-strip-tessellation-emit",
            PassFlags::SIDE_EFFECT,
            |b| {
                b.read_storage_buffer(input);
                b.read_storage_buffer(visible);
                b.read_storage_buffer(control);
                b.read_storage_buffer(strip);
                b.read_storage_buffer(output);
                b.read_uniform(params);
                geometry = b.write_storage_buffer(geometry);
                indexed_output = b.write_storage_buffer(indexed);
                move |c| {
                    c.set_compute_pipeline(pipeline)
                        .set_compute_bind_group(0, group, Vec::new())
                        .dispatch(groups, 1, 1);
                }
            },
        );
        (geometry, indexed_output)
    }

    pub fn destroy<D: RenderDevice + ?Sized>(&self, device: &D) {
        for group in self
            .count_group
            .iter()
            .chain(self.emit_group.iter())
            .chain(self.scan_groups.iter())
        {
            device.destroy_bind_group(*group);
        }
        for buffer in self
            .records
            .into_iter()
            .chain(self.steps.iter().copied())
            .chain([self.params, self.geometry])
        {
            device.destroy_buffer(buffer);
        }
        for pipeline in [self.count_pipeline, self.scan_pipeline, self.emit_pipeline] {
            device.destroy_compute_pipeline(pipeline);
        }
        device.destroy_pipeline_layout(self.pipeline_layout);
        device.destroy_bind_group_layout(self.layout);
        device.destroy_shader_module(self.shader);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_render_driver::Instance as _;
    use prism_render_driver_null::{NullDevice, NullInstance};

    fn route(kind: RendererKind, count: u32) -> ParticleRendererRoute {
        let geometry = match kind {
            RendererKind::Ribbon => RendererGeometry::Ribbon {
                chain_count: count,
                segments_per_chain: 2,
                first_instance: 7,
            },
            RendererKind::Beam => RendererGeometry::Beam {
                chain_count: count,
                segments_per_chain: 2,
                first_instance: 7,
            },
            _ => RendererGeometry::Sprite {
                alive_count: count,
                first_instance: 0,
            },
        };
        ParticleRendererRoute::new(kind, SortStrategy::None, geometry).unwrap()
    }

    #[test]
    fn tessellation_rejects_invalid_settings_and_expansion_before_allocating() {
        let instance = NullInstance::new();
        let adapter = instance.request_adapter(&Default::default()).unwrap();
        let (device, _) = instance
            .create_device(&adapter, &Default::default())
            .unwrap();
        let baseline = device.live_resource_count();
        let settings = ParticleStripTessellation::default();
        for invalid in [
            ParticleStripTessellation {
                max_subdivisions: 0,
                ..settings
            },
            ParticleStripTessellation {
                max_subdivisions: 65,
                ..settings
            },
            ParticleStripTessellation {
                target_segment_pixels: 0.0,
                ..settings
            },
            ParticleStripTessellation {
                target_segment_pixels: f32::NAN,
                ..settings
            },
            ParticleStripTessellation {
                target_curve_error_pixels: -1.0,
                ..settings
            },
            ParticleStripTessellation {
                target_curve_error_pixels: f32::INFINITY,
                ..settings
            },
        ] {
            assert!(matches!(
                ParticleRendererGpu::new_tessellated(
                    &device,
                    1,
                    route(RendererKind::Ribbon, 1),
                    invalid,
                ),
                Err(ParticleRendererGpuError::InvalidInput)
            ));
            assert_eq!(device.live_resource_count(), baseline);
        }
        assert!(matches!(
            ParticleRendererGpu::new_tessellated(
                &device,
                1,
                route(RendererKind::Sprite, 1),
                settings,
            ),
            Err(ParticleRendererGpuError::InvalidInput)
        ));
        assert!(matches!(
            ParticleRendererGpu::new_tessellated(
                &device,
                u32::MAX,
                route(RendererKind::Ribbon, 1),
                settings,
            ),
            Err(ParticleRendererGpuError::CapacityOverflow)
        ));
        assert_eq!(device.live_resource_count(), baseline);
        for insufficient_bindings in [false, true] {
            let mut caps = device.capabilities().clone();
            if insufficient_bindings {
                caps.limits.max_storage_buffers_per_shader_stage = 7;
            } else {
                caps.limits.max_bindings_per_bind_group = 10;
            }
            let limited = NullDevice::new_with_capabilities(caps);
            assert!(matches!(
                ParticleRendererGpu::new_tessellated(
                    &limited,
                    1,
                    route(RendererKind::Ribbon, 1),
                    settings,
                ),
                Err(ParticleRendererGpuError::BindingLimitTooSmall { .. })
            ));
            assert_eq!(limited.live_resource_count(), 0);
        }
        let mut caps = device.capabilities().clone();
        caps.limits.max_storage_buffer_binding_size = 4096;
        let limited = NullDevice::new_with_capabilities(caps);
        assert!(matches!(
            ParticleRendererGpu::new_tessellated(
                &limited,
                65,
                route(RendererKind::Beam, 65),
                settings,
            ),
            Err(ParticleRendererGpuError::BufferTooLarge {
                resource: "particle tessellated strip edges",
                ..
            })
        ));
        assert_eq!(limited.live_resource_count(), 0);
    }

    #[test]
    fn tessellation_graph_counts_scans_emits_before_raster_and_retires_resources() {
        let instance = NullInstance::new();
        let adapter = instance.request_adapter(&Default::default()).unwrap();
        let (device, queue) = instance
            .create_device(&adapter, &Default::default())
            .unwrap();
        let baseline = device.live_resource_count();
        for capacity in [1u32, 65, 129] {
            for kind in [RendererKind::Ribbon, RendererKind::Beam] {
                let stage = ParticleRendererGpu::new_tessellated(
                    &device,
                    capacity,
                    route(kind, capacity),
                    ParticleStripTessellation::default(),
                )
                .unwrap();
                let tessellation = stage.strip.as_ref().unwrap().tessellation.as_ref().unwrap();
                assert_eq!(
                    tessellation.scan_count(),
                    capacity.next_power_of_two().trailing_zeros() as usize
                );
                let words: Vec<_> = tessellation
                    .parameter_bytes(stage.material)
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                assert_eq!(&words[..4], &[capacity, 16, capacity, 2]);
                assert_eq!(words[8], 7);
                assert_eq!(words[9], u32::from(kind == RendererKind::Beam));
                assert_eq!(
                    u32::from_le_bytes(
                        stage.material_bytes(ParticleCullView::unrestricted())[60..64]
                            .try_into()
                            .unwrap()
                    ),
                    3
                );
                stage
                    .set_inputs(&queue, &[], ParticleCullView::unrestricted())
                    .unwrap();
                let recorded = stage.execute(&device, &queue).unwrap();
                let mut count_seen = false;
                let mut scans = 0;
                let mut emit_seen = false;
                let mut raster_seen = false;
                for pass in &recorded.commands().passes {
                    match pass {
                        rhi::Pass::Compute { label, commands } => {
                            let label = label.as_deref().unwrap_or("");
                            if !label.starts_with("particle-strip-tessellation-") {
                                continue;
                            }
                            assert!(!raster_seen);
                            if label == "particle-strip-tessellation-count" {
                                assert!(!count_seen && !emit_seen);
                                count_seen = true;
                            } else if label.starts_with("particle-strip-tessellation-scan-") {
                                assert!(count_seen && !emit_seen);
                                scans += 1;
                            } else {
                                assert_eq!(label, "particle-strip-tessellation-emit");
                                assert!(count_seen && !emit_seen);
                                assert_eq!(scans, tessellation.scan_count());
                                emit_seen = true;
                            }
                            let dispatches: Vec<_> = commands
                                .iter()
                                .filter_map(|c| match c {
                                    rhi::ComputeCommand::Dispatch { x, y, z } => Some((*x, *y, *z)),
                                    _ => None,
                                })
                                .collect();
                            assert_eq!(dispatches, [(capacity.div_ceil(64), 1, 1)]);
                        }
                        rhi::Pass::Render { .. } => {
                            assert!(emit_seen);
                            raster_seen = true;
                        }
                        _ => {}
                    }
                }
                assert!(count_seen && emit_seen && raster_seen);
                recorded.release(&device);
                stage.destroy(&device);
                assert_eq!(device.live_resource_count(), baseline);
            }
        }
    }

    #[test]
    fn tessellation_emitter_uses_local_budget_and_zero_based_instances() {
        let instance = NullInstance::new();
        let adapter = instance.request_adapter(&Default::default()).unwrap();
        let (device, _) = instance
            .create_device(&adapter, &Default::default())
            .unwrap();
        let baseline = device.live_resource_count();
        let owner = ParticleRendererGpu::new(&device, 8, route(RendererKind::Sprite, 8)).unwrap();
        let source = ParticleEmitterGpuSource {
            input: owner.input_buffer(),
            input_count: owner.input_count_buffer(),
            route_table: owner.route_table,
            route_index: 0,
            route_capacity: 0,
            emitter_id: 0,
        };
        // Only construction/ABI is tested here; a live route table is supplied
        // by the producer in the physical emitter regression.
        let stage = ParticleRendererGpu::new_emitter_tessellated_with_budget(
            &device,
            8,
            3,
            route(RendererKind::Beam, 0),
            ParticleEmitterGpuSource {
                route_capacity: 1,
                ..source
            },
            ParticleStripTessellation::default(),
        )
        .unwrap();
        let tessellation = stage.strip.as_ref().unwrap().tessellation.as_ref().unwrap();
        let bytes = tessellation.parameter_bytes(stage.material);
        assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 3);
        assert_eq!(u32::from_le_bytes(bytes[32..36].try_into().unwrap()), 0);
        stage.destroy(&device);
        owner.destroy(&device);
        assert_eq!(device.live_resource_count(), baseline);
    }
}
