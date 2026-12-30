//! Device stage and dispatch for the scatter cull kernel.
//!
//! The stage owns the uniform block, the packed instance buffer, the group
//! table, the slot buffer (both planes), the indirect record buffer the renderer
//! draws from directly, the per-group scratch buffer, the occluder pyramid, the
//! drawn-instance counter and the read-back staging buffer, all sized once from a
//! fixed instance and group capacity. [`GpuScatterCull::new`] checks every budget
//! before it creates anything, so a rejected budget cannot leave a buffer behind.

use bytemuck::cast_slice;

use super::{
    ScatterCullAdmission, ScatterCullBudget, ScatterCullError, ScatterCullIndirectRecord,
    ScatterCullPacked, ScatterCullPlan, SCATTER_CULL_CANDIDATE_BYTES, SCATTER_CULL_CANDIDATE_ENTRY,
    SCATTER_CULL_COMPACT_ENTRY, SCATTER_CULL_COMPACT_WORKGROUP, SCATTER_CULL_COUNT_BYTES,
    SCATTER_CULL_GROUP_BYTES, SCATTER_CULL_GROUP_STATE_BYTES, SCATTER_CULL_INDIRECT_BYTES,
    SCATTER_CULL_INDIRECT_WORDS, SCATTER_CULL_UNIFORM_BYTES, SCATTER_CULL_WGSL,
    SCATTER_CULL_WORKGROUP,
};
use crate::gpu::GpuContext;

/// A reusable device stage for one instance and group capacity.
#[derive(Debug)]
pub struct GpuScatterCull {
    queue: wgpu::Queue,
    capacity: u32,
    group_capacity: u32,
    admission: ScatterCullAdmission,
    uniforms: wgpu::Buffer,
    candidates: wgpu::Buffer,
    groups: wgpu::Buffer,
    slots: wgpu::Buffer,
    records: wgpu::Buffer,
    occluders: wgpu::Buffer,
    counts: wgpu::Buffer,
    staging: wgpu::Buffer,
    candidate_pipeline: wgpu::ComputePipeline,
    compact_pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
}

impl GpuScatterCull {
    /// Builds a stage for `capacity` instances across `group_capacity` groups.
    ///
    /// Every byte the stage will ever own is computed and checked against the
    /// budget *before* the first `create_buffer`, so a rejected budget leaves the
    /// device untouched and produces no partial indirect buffer.
    ///
    /// `group_capacity` also fixes the indirect record count: the compaction pass
    /// writes exactly one record per declared group, so the record buffer must
    /// hold `group_capacity` records even when a frame declares fewer groups.
    ///
    /// # Errors
    ///
    /// Returns [`ScatterCullError::CapacityExceeded`],
    /// [`ScatterCullError::InstanceCountExceedsBudget`],
    /// [`ScatterCullError::IndirectRecordsExceedBudget`],
    /// [`ScatterCullError::GroupCountExceedsBudget`],
    /// [`ScatterCullError::BufferBudgetExceeded`],
    /// [`ScatterCullError::ArithmeticOverflow`], or
    /// [`ScatterCullError::DeviceFault`] when the device refuses the pipeline.
    pub fn new(
        context: &GpuContext,
        capacity: u32,
        group_capacity: u32,
        occluder_cells: u64,
        budget: &ScatterCullBudget,
    ) -> Result<Self, ScatterCullError> {
        if capacity == 0 {
            return Err(ScatterCullError::CapacityExceeded {
                required: 1,
                capacity: 0,
            });
        }
        if group_capacity == 0 {
            return Err(ScatterCullError::CapacityExceeded {
                required: 1,
                capacity: 0,
            });
        }
        let admission = budget.admit(capacity, group_capacity, occluder_cells)?;
        let device = context.device();
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scatter_cull_uniforms"),
            size: SCATTER_CULL_UNIFORM_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let candidates = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scatter_cull_candidates"),
            size: admission.candidate_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let groups = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scatter_cull_groups"),
            size: admission.group_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let slots = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scatter_cull_slots"),
            size: admission.slot_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let records = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scatter_cull_records"),
            size: admission.record_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        let group_state = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scatter_cull_group_state"),
            size: admission.group_state_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let occluders = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scatter_cull_occluders"),
            size: admission.occluder_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let counts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scatter_cull_counts"),
            size: SCATTER_CULL_COUNT_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scatter_cull_staging"),
            size: admission.staging_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scatter_cull"),
            source: wgpu::ShaderSource::Wgsl(SCATTER_CULL_WGSL.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scatter_cull_layout"),
            entries: &[
                uniform_entry(0, SCATTER_CULL_UNIFORM_BYTES),
                storage_entry(1, admission.candidate_bytes, true),
                storage_entry(2, admission.group_bytes, true),
                storage_entry(3, admission.occluder_bytes, true),
                storage_entry(4, admission.slot_bytes, false),
                storage_entry(5, admission.record_bytes, false),
                storage_entry(6, admission.group_state_bytes, false),
                storage_entry(7, SCATTER_CULL_COUNT_BYTES, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scatter_cull_pipeline_layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let candidate_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("scatter_cull_candidates_pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(SCATTER_CULL_CANDIDATE_ENTRY),
            compilation_options: Default::default(),
            cache: None,
        });
        let compact_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("scatter_cull_compact_pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(SCATTER_CULL_COMPACT_ENTRY),
            compilation_options: Default::default(),
            cache: None,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scatter_cull_bind_group"),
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
                    resource: groups.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: occluders.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: slots.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: records.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: group_state.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: counts.as_entire_binding(),
                },
            ],
        });
        Ok(Self {
            queue: context.queue().clone(),
            capacity,
            group_capacity,
            admission,
            uniforms,
            candidates,
            groups,
            slots,
            records,
            occluders,
            counts,
            staging,
            candidate_pipeline,
            compact_pipeline,
            bind_group,
        })
    }

    /// How many instances this stage can hold.
    #[must_use]
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// How many groups, and therefore indirect records, this stage can hold.
    #[must_use]
    pub fn group_capacity(&self) -> u32 {
        self.group_capacity
    }

    /// The byte totals this stage was admitted with.
    #[must_use]
    pub fn admission(&self) -> ScatterCullAdmission {
        self.admission
    }

    /// The indirect record buffer, for the renderer's `multi_draw_indirect`.
    ///
    /// Its usage includes [`wgpu::BufferUsages::INDIRECT`], and its records are
    /// positional: record `g` is group `g`, so the renderer draws
    /// `group_capacity` records at offset zero and needs no reorder. An empty
    /// group's record carries `instance_count == 0`, which draws nothing.
    #[must_use]
    pub fn records_buffer(&self) -> &wgpu::Buffer {
        &self.records
    }

    /// The slot buffer, whose second half holds the compacted instance runs.
    ///
    /// Instance `k` of group `g`'s draw is the word at
    /// `capacity + record.first_instance + k`, where `capacity` is
    /// [`Self::capacity`] — the run plane's base in words. The renderer binds the
    /// same buffer as a storage buffer and reads it with that index.
    #[must_use]
    pub fn slots_buffer(&self) -> &wgpu::Buffer {
        &self.slots
    }

    /// Runs both passes and returns the staging bytes.
    ///
    /// The returned bytes are, in order, the verdict plane (`capacity` words), the
    /// instance-run plane (`capacity` words), the `group_capacity` indirect
    /// records and the four-byte drawn-instance counter — exactly what the three
    /// `copy_buffer_to_buffer` calls in this method write, and exactly
    /// [`ScatterCullPlan::state_bytes`] for a plan of the same dimensions. The
    /// tail of the run plane is zeroed by the compaction pass, so an equality
    /// check covers the whole buffer rather than a prefix.
    ///
    /// # Errors
    ///
    /// Returns [`ScatterCullError::CapacityExceeded`] when the batch does not fit
    /// the stage, and [`ScatterCullError::DeviceFault`] when the device refuses to
    /// map the staging buffer.
    pub fn dispatch_packed_raw(
        &self,
        context: &GpuContext,
        packed: &ScatterCullPacked,
    ) -> Result<ScatterCullReadback, ScatterCullError> {
        let count = u32::try_from(packed.candidates.len())
            .map_err(|_| ScatterCullError::ArithmeticOverflow)?;
        if count > self.capacity {
            return Err(ScatterCullError::CapacityExceeded {
                required: count,
                capacity: self.capacity,
            });
        }
        let groups =
            u32::try_from(packed.groups.len()).map_err(|_| ScatterCullError::ArithmeticOverflow)?;
        if groups > self.group_capacity {
            return Err(ScatterCullError::CapacityExceeded {
                required: groups,
                capacity: self.group_capacity,
            });
        }
        if packed.instance_count() != count {
            return Err(ScatterCullError::DeviceFault {
                stage: "staging",
                detail: format!(
                    "the uniform block declares {} instances but {} were packed",
                    packed.instance_count(),
                    count
                ),
            });
        }
        if packed.group_count() != groups {
            return Err(ScatterCullError::DeviceFault {
                stage: "staging",
                detail: format!(
                    "the uniform block declares {} groups but {} were packed",
                    packed.group_count(),
                    groups
                ),
            });
        }
        // A hand-built packed value could name a group that does not exist, which
        // the kernel would clamp into a wrong record instead of reporting. Packing
        // already guarantees this, so the check only ever fires on a caller that
        // bypassed `ScatterCullConfig::pack`.
        packed.validate_groups()?;
        let occluder_bytes = (packed.occluders.len() as u64)
            .checked_mul(4)
            .ok_or(ScatterCullError::ArithmeticOverflow)?;
        if occluder_bytes > self.admission.occluder_bytes {
            return Err(ScatterCullError::CapacityExceeded {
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
        if !packed.groups.is_empty() {
            self.queue
                .write_buffer(&self.groups, 0, cast_slice(&packed.groups));
        }
        if !packed.occluders.is_empty() {
            self.queue
                .write_buffer(&self.occluders, 0, cast_slice(&packed.occluders));
        }
        // The group scratch buffer is fully written by the compaction pass before
        // it is read, so it needs no upload; clearing it here would only cost a
        // copy without changing a byte of the result. Its only handle is the bind
        // group, which keeps the buffer alive for as long as the stage exists.

        let device = context.device();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("scatter_cull_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("scatter_cull_candidates_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.candidate_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(count.div_ceil(SCATTER_CULL_WORKGROUP), 1, 1);
        }
        {
            // One invocation orders the whole compaction, so this pass never grows
            // with the instance count and never needs an atomic.
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("scatter_cull_compact_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.compact_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(SCATTER_CULL_COMPACT_WORKGROUP, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.slots, 0, &self.staging, 0, self.admission.slot_bytes);
        encoder.copy_buffer_to_buffer(
            &self.records,
            0,
            &self.staging,
            self.admission.slot_bytes,
            self.admission.record_bytes,
        );
        let counter_offset = self
            .admission
            .slot_bytes
            .checked_add(self.admission.record_bytes)
            .ok_or(ScatterCullError::ArithmeticOverflow)?;
        encoder.copy_buffer_to_buffer(
            &self.counts,
            0,
            &self.staging,
            counter_offset,
            SCATTER_CULL_COUNT_BYTES,
        );
        self.queue.submit(core::iter::once(encoder.finish()));
        context.wait();

        let bytes = counter_offset
            .checked_add(SCATTER_CULL_COUNT_BYTES)
            .ok_or(ScatterCullError::ArithmeticOverflow)?;
        let slice = self.staging.slice(..bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        context.wait();
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| ScatterCullError::DeviceFault {
                stage: "readback",
                detail: format!("{error:?}"),
            })?;
        let readback = ScatterCullReadback {
            bytes: mapped.to_vec(),
            capacity: self.capacity,
            groups: self.group_capacity,
        };
        drop(mapped);
        self.staging.unmap();
        Ok(readback)
    }

    /// Runs both passes and decodes the device plan.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::dispatch_packed_raw`] and reports
    /// [`ScatterCullError::DeviceFault`] when the counter is missing.
    pub fn dispatch_packed(
        &self,
        context: &GpuContext,
        packed: &ScatterCullPacked,
    ) -> Result<ScatterCullPlan, ScatterCullError> {
        let readback = self.dispatch_packed_raw(context, packed)?;
        readback.plan()
    }
}

/// The bytes one dispatch staged back, and the counts they carry.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScatterCullReadback {
    /// `capacity * 8` slot bytes, `groups * 20` record bytes and the four-byte
    /// drawn-instance counter, in that order.
    pub bytes: Vec<u8>,
    /// The instance capacity the slot bytes were sized for.
    pub capacity: u32,
    /// The group capacity the record bytes were sized for.
    pub groups: u32,
}

impl ScatterCullReadback {
    /// Offset of the indirect record array inside [`Self::bytes`].
    fn record_offset(&self) -> Option<usize> {
        usize::try_from(self.capacity).ok()?.checked_mul(8)
    }

    /// The verdict plane: one word per instance slot, in ascending order.
    ///
    /// `1` marks a surviving instance, `0` a rejected one.
    #[must_use]
    pub fn verdicts(&self) -> Vec<u32> {
        let Some(length) = usize::try_from(self.capacity).ok() else {
            return Vec::new();
        };
        decode_words(&self.bytes, 0, length)
    }

    /// The instance-run plane: compacted source slots, group major.
    ///
    /// Only the first [`Self::visible`] words are meaningful; the compaction pass
    /// zeroes the rest so the buffer is a pure function of the input.
    #[must_use]
    pub fn instance_plane(&self) -> Vec<u32> {
        let Some(length) = usize::try_from(self.capacity).ok() else {
            return Vec::new();
        };
        let Some(offset) = length.checked_mul(4) else {
            return Vec::new();
        };
        decode_words(&self.bytes, offset, length)
    }

    /// The drawn-instance counter the compaction pass published.
    #[must_use]
    pub fn visible(&self) -> Option<u32> {
        let offset = self
            .bytes
            .len()
            .checked_sub(SCATTER_CULL_COUNT_BYTES as usize)?;
        let slice = self.bytes.get(offset..)?;
        let mut raw = [0_u8; 4];
        raw.copy_from_slice(slice);
        Some(u32::from_le_bytes(raw))
    }

    /// Every indirect record, positionally: record `g` is group `g`.
    #[must_use]
    pub fn records(&self) -> Vec<ScatterCullIndirectRecord> {
        let Some(offset) = self.record_offset() else {
            return Vec::new();
        };
        let Some(length) = usize::try_from(self.groups)
            .ok()
            .and_then(|groups| groups.checked_mul(SCATTER_CULL_INDIRECT_BYTES as usize))
        else {
            return Vec::new();
        };
        let Some(end) = offset.checked_add(length) else {
            return Vec::new();
        };
        match self.bytes.get(offset..end) {
            Some(bytes) => ScatterCullIndirectRecord::decode_all(bytes),
            None => Vec::new(),
        }
    }

    /// The whole device state, trimmed to this batch's dimensions.
    ///
    /// [`Self::bytes`] is already exactly the verdict plane, the run plane, one
    /// record per group and the counter, so this is the buffer a byte comparison
    /// against [`ScatterCullPlan::state_bytes`] uses.
    #[must_use]
    pub fn state_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The compacted plan, as the device computed it.
    ///
    /// # Errors
    ///
    /// Returns [`ScatterCullError::DeviceFault`] when the staged bytes carry no
    /// readable counter or a counter larger than the instance capacity.
    pub fn plan(&self) -> Result<ScatterCullPlan, ScatterCullError> {
        let visible = self.visible().ok_or(ScatterCullError::DeviceFault {
            stage: "readback",
            detail: String::from("the staged bytes carry no drawn-instance counter"),
        })?;
        if visible > self.capacity {
            return Err(ScatterCullError::DeviceFault {
                stage: "readback",
                detail: format!(
                    "the counter claims {visible} instances but the stage holds {}",
                    self.capacity
                ),
            });
        }
        let mut instances = self.instance_plane();
        instances.truncate(visible as usize);
        Ok(ScatterCullPlan {
            verdicts: self.verdicts(),
            instances,
            records: self.records(),
            visible,
        })
    }
}

fn decode_words(bytes: &[u8], offset: usize, count: usize) -> Vec<u32> {
    let Some(end) = offset.checked_add(count.saturating_mul(4)) else {
        return Vec::new();
    };
    let Some(slice) = bytes.get(offset..end) else {
        return Vec::new();
    };
    slice
        .chunks_exact(4)
        .map(|chunk| {
            let mut raw = [0_u8; 4];
            raw.copy_from_slice(chunk);
            u32::from_le_bytes(raw)
        })
        .collect()
}

/// Words in one group-table entry, re-exported so the stage and the ABI cannot
/// drift.
const fn group_words() -> usize {
    SCATTER_CULL_GROUP_BYTES as usize / 4
}

const _: () = assert!(SCATTER_CULL_CANDIDATE_BYTES == 64);
const _: () = assert!(SCATTER_CULL_INDIRECT_BYTES as usize == SCATTER_CULL_INDIRECT_WORDS * 4);
const _: () = assert!(SCATTER_CULL_GROUP_BYTES as usize == group_words() * 4);
const _: () = assert!(SCATTER_CULL_GROUP_STATE_BYTES == SCATTER_CULL_GROUP_BYTES);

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
