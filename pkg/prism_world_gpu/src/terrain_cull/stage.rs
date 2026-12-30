//! Device stage and dispatch for the terrain cull kernel.
//!
//! The stage owns the uniform block, the packed candidate buffer, the indirect
//! record buffer (which the renderer draws from directly), the occluder pyramid,
//! the drawn-record counter and the read-back staging buffer, all sized once
//! from a fixed candidate capacity. [`GpuTerrainCull::new`] checks the byte
//! budget before it creates anything, so a rejected budget cannot leave a
//! buffer behind.

use bytemuck::cast_slice;

use super::{
    TerrainCullAdmission, TerrainCullBudget, TerrainCullError, TerrainCullIndirectRecord,
    TerrainCullPacked, TERRAIN_CULL_CANDIDATE_ENTRY, TERRAIN_CULL_COMPACT_ENTRY,
    TERRAIN_CULL_COUNT_BYTES, TERRAIN_CULL_INDIRECT_BYTES, TERRAIN_CULL_UNIFORM_BYTES,
    TERRAIN_CULL_WGSL, TERRAIN_CULL_WORKGROUP,
};
use crate::gpu::GpuContext;

/// A reusable device stage for one candidate capacity.
#[derive(Debug)]
pub struct GpuTerrainCull {
    queue: wgpu::Queue,
    capacity: u32,
    admission: TerrainCullAdmission,
    uniforms: wgpu::Buffer,
    candidates: wgpu::Buffer,
    records: wgpu::Buffer,
    occluders: wgpu::Buffer,
    counts: wgpu::Buffer,
    staging: wgpu::Buffer,
    candidate_pipeline: wgpu::ComputePipeline,
    compact_pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
}

impl GpuTerrainCull {
    /// Builds a stage for `capacity` candidates.
    ///
    /// Every byte the stage will ever own is computed and checked against the
    /// budget *before* the first `create_buffer`, so a rejected budget leaves
    /// the device untouched and produces no partial indirect buffer.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainCullError::CapacityExceeded`],
    /// [`TerrainCullError::CandidateCountExceedsBudget`],
    /// [`TerrainCullError::IndirectRecordsExceedBudget`],
    /// [`TerrainCullError::BufferBudgetExceeded`],
    /// [`TerrainCullError::ArithmeticOverflow`], or
    /// [`TerrainCullError::DeviceFault`] when the device refuses the pipeline.
    pub fn new(
        context: &GpuContext,
        capacity: u32,
        occluder_cells: u64,
        budget: &TerrainCullBudget,
    ) -> Result<Self, TerrainCullError> {
        if capacity == 0 {
            return Err(TerrainCullError::CapacityExceeded {
                required: 1,
                capacity: 0,
            });
        }
        // `records == capacity` because the compaction pass must be able to hold
        // one record per survivor.
        let admission = budget.admit(capacity, capacity, occluder_cells)?;
        let device = context.device();
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain_cull_uniforms"),
            size: TERRAIN_CULL_UNIFORM_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let candidates = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain_cull_candidates"),
            size: admission.candidate_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let records = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain_cull_records"),
            size: admission.record_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        let occluders = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain_cull_occluders"),
            size: admission.occluder_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let counts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain_cull_counts"),
            size: TERRAIN_CULL_COUNT_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain_cull_staging"),
            size: admission.staging_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain_cull"),
            source: wgpu::ShaderSource::Wgsl(TERRAIN_CULL_WGSL.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain_cull_layout"),
            entries: &[
                uniform_entry(0, TERRAIN_CULL_UNIFORM_BYTES),
                storage_entry(1, admission.candidate_bytes, true),
                storage_entry(2, admission.record_bytes, false),
                storage_entry(3, admission.occluder_bytes, true),
                storage_entry(4, TERRAIN_CULL_COUNT_BYTES, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain_cull_pipeline_layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let candidate_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("terrain_cull_candidates_pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(TERRAIN_CULL_CANDIDATE_ENTRY),
            compilation_options: Default::default(),
            cache: None,
        });
        let compact_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("terrain_cull_compact_pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(TERRAIN_CULL_COMPACT_ENTRY),
            compilation_options: Default::default(),
            cache: None,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain_cull_bind_group"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: candidates.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: records.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: occluders.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: counts.as_entire_binding(),
                },
            ],
        });
        Ok(Self {
            queue: context.queue().clone(),
            capacity,
            admission,
            uniforms,
            candidates,
            records,
            occluders,
            counts,
            staging,
            candidate_pipeline,
            compact_pipeline,
            bind_group,
        })
    }

    /// How many candidates this stage can hold.
    #[must_use]
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// The byte totals this stage was admitted with.
    #[must_use]
    pub fn admission(&self) -> TerrainCullAdmission {
        self.admission
    }

    /// The indirect record buffer, for the renderer's `multi_draw_indirect`.
    ///
    /// Its usage includes [`wgpu::BufferUsages::INDIRECT`], and the drawn-record
    /// counter lives in a separate buffer, so the renderer reads
    /// `capacity * TERRAIN_CULL_INDIRECT_BYTES` of valid arguments after a
    /// dispatch with [`Self::dispatch_packed`].
    #[must_use]
    pub fn records_buffer(&self) -> &wgpu::Buffer {
        &self.records
    }

    /// Runs both passes and returns the staging bytes plus the device's count.
    ///
    /// The returned bytes are `capacity * TERRAIN_CULL_INDIRECT_BYTES` of record
    /// buffer followed by the four-byte drawn-record counter, which is exactly
    /// what the two `copy_buffer_to_buffer` calls in this method write. Only the
    /// first `draw_count` records are meaningful.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainCullError::CapacityExceeded`] when the batch does not
    /// fit the stage, and [`TerrainCullError::DeviceFault`] when the device
    /// refuses to map the staging buffer.
    pub fn dispatch_packed_raw(
        &self,
        context: &GpuContext,
        packed: &TerrainCullPacked,
    ) -> Result<TerrainCullReadback, TerrainCullError> {
        let count = u32::try_from(packed.candidates.len())
            .map_err(|_| TerrainCullError::ArithmeticOverflow)?;
        if count > self.capacity {
            return Err(TerrainCullError::CapacityExceeded {
                required: count,
                capacity: self.capacity,
            });
        }
        if packed.candidate_count() != count {
            return Err(TerrainCullError::DeviceFault {
                stage: "staging",
                detail: format!(
                    "the uniform block declares {} candidates but {} were packed",
                    packed.candidate_count(),
                    count
                ),
            });
        }
        let occluder_bytes = (packed.occluders.len() as u64)
            .checked_mul(4)
            .ok_or(TerrainCullError::ArithmeticOverflow)?;
        if occluder_bytes > self.admission.occluder_bytes {
            return Err(TerrainCullError::CapacityExceeded {
                required: u32::try_from(packed.occluders.len()).unwrap_or(u32::MAX),
                capacity: (self.admission.occluder_bytes / 4) as u32,
            });
        }

        self.queue
            .write_buffer(&self.uniforms, 0, cast_slice(&packed.uniform.rows));
        if !packed.candidates.is_empty() {
            self.queue
                .write_buffer(&self.candidates, 0, cast_slice(&packed.candidates));
        }
        if !packed.occluders.is_empty() {
            self.queue
                .write_buffer(&self.occluders, 0, cast_slice(&packed.occluders));
        }

        let device = context.device();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("terrain_cull_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("terrain_cull_candidates_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.candidate_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(count.div_ceil(TERRAIN_CULL_WORKGROUP), 1, 1);
        }
        {
            // One invocation orders the whole compaction, so this pass never
            // grows with the candidate count.
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("terrain_cull_compact_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.compact_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(
            &self.records,
            0,
            &self.staging,
            0,
            self.admission.record_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &self.counts,
            0,
            &self.staging,
            self.admission.record_bytes,
            TERRAIN_CULL_COUNT_BYTES,
        );
        self.queue.submit(core::iter::once(encoder.finish()));
        context.wait();

        let bytes = self
            .admission
            .record_bytes
            .checked_add(TERRAIN_CULL_COUNT_BYTES)
            .ok_or(TerrainCullError::ArithmeticOverflow)?;
        let slice = self.staging.slice(..bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        context.wait();
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| TerrainCullError::DeviceFault {
                stage: "readback",
                detail: format!("{error:?}"),
            })?;
        let readback = TerrainCullReadback {
            bytes: mapped.to_vec(),
            capacity: self.capacity,
        };
        drop(mapped);
        self.staging.unmap();
        Ok(readback)
    }

    /// Runs both passes and decodes the drawn records.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::dispatch_packed_raw`] and reports
    /// [`TerrainCullError::DeviceFault`] when the counter is missing.
    pub fn dispatch_packed(
        &self,
        context: &GpuContext,
        packed: &TerrainCullPacked,
    ) -> Result<super::TerrainCullPlan, TerrainCullError> {
        let readback = self.dispatch_packed_raw(context, packed)?;
        readback.plan()
    }
}

/// The bytes one dispatch staged back, and the drawn-record count they carry.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TerrainCullReadback {
    /// `capacity * 20` record bytes followed by the four-byte drawn-record count.
    pub bytes: Vec<u8>,
    /// The capacity the record bytes were sized for.
    pub capacity: u32,
}

impl TerrainCullReadback {
    /// The drawn-record counter the compaction pass published.
    #[must_use]
    pub fn draw_count(&self) -> Option<u32> {
        let offset = self
            .bytes
            .len()
            .checked_sub(TERRAIN_CULL_COUNT_BYTES as usize)?;
        let slice = self.bytes.get(offset..)?;
        let mut raw = [0_u8; 4];
        raw.copy_from_slice(slice);
        Some(u32::from_le_bytes(raw))
    }

    /// The first `draw_count` records as raw bytes, or `None` when the counter
    /// is missing or claims more records than were staged.
    #[must_use]
    pub fn record_bytes(&self) -> Option<&[u8]> {
        let draw_count = self.draw_count()?;
        let length = usize::try_from(draw_count)
            .ok()?
            .checked_mul(TERRAIN_CULL_INDIRECT_BYTES as usize)?;
        let counter = self
            .bytes
            .len()
            .checked_sub(TERRAIN_CULL_COUNT_BYTES as usize)?;
        if length > counter {
            return None;
        }
        self.bytes.get(..length)
    }

    /// The first `draw_count` records, decoded.
    #[must_use]
    pub fn records(&self) -> Vec<TerrainCullIndirectRecord> {
        match self.record_bytes() {
            Some(bytes) => TerrainCullIndirectRecord::decode_all(bytes),
            None => Vec::new(),
        }
    }

    /// The compacted plan, as the device computed it.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainCullError::DeviceFault`] when the staged bytes carry no
    /// readable counter or a counter larger than the staged record array.
    pub fn plan(&self) -> Result<super::TerrainCullPlan, TerrainCullError> {
        let draw_count = self.draw_count().ok_or(TerrainCullError::DeviceFault {
            stage: "readback",
            detail: String::from("the staged bytes carry no drawn-record counter"),
        })?;
        let bytes = self.record_bytes().ok_or(TerrainCullError::DeviceFault {
            stage: "readback",
            detail: String::from("the counter claims more records than were staged"),
        })?;
        Ok(super::TerrainCullPlan {
            records: TerrainCullIndirectRecord::decode_all(bytes),
            draw_count,
        })
    }
}

fn uniform_entry(binding: u32, bytes: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(bytes),
        },
        count: None,
    }
}

fn storage_entry(binding: u32, bytes: u64, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(bytes),
        },
        count: None,
    }
}
