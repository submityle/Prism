//! Device stage for the merged frame draw plan.
//!
//! One stage owns every buffer a frame needs: the shared uniform block, both
//! candidate arrays, the group table, the one occluder pyramid, the one record
//! buffer with both segments, the counter header, both slot planes, the group
//! scratch and one read-back staging buffer. [`GpuFrameDrawPlan::new`] checks the
//! four budget limits before the first `create_buffer`, so a refused frame cannot
//! leave a half-built indirect buffer behind.
//!
//! A dispatch issues one compute pass per requested class plus a clear pass and
//! one ordered compaction per class, all in a single submit, so the two classes
//! share one uniform upload, one pyramid upload and one command buffer. Either
//! class can be dispatched alone: the clear pass zeroes every byte the stage owns
//! before the classes run, so a class that is not dispatched publishes a zero
//! count instead of the previous frame's records.

use bytemuck::cast_slice;

use super::{
    FrameDrawClasses, FrameDrawLayout, FrameDrawPlan, FrameDrawPlanAdmission, FrameDrawPlanBudget,
    FrameDrawPlanError, FrameDrawPlanPacked, FrameDrawRecord, FrameDrawUniform,
    FRAME_DRAW_PLAN_CLEAR_ENTRY, FRAME_DRAW_PLAN_COMPACT_WORKGROUP, FRAME_DRAW_PLAN_COUNT_BYTES,
    FRAME_DRAW_PLAN_COUNT_WORDS, FRAME_DRAW_PLAN_INDIRECT_BYTES,
    FRAME_DRAW_PLAN_SCATTER_COMPACT_ENTRY, FRAME_DRAW_PLAN_SCATTER_ENTRY,
    FRAME_DRAW_PLAN_TILE_COMPACT_ENTRY, FRAME_DRAW_PLAN_TILE_ENTRY, FRAME_DRAW_PLAN_UNIFORM_BYTES,
    FRAME_DRAW_PLAN_WGSL, FRAME_DRAW_PLAN_WORKGROUP,
};
use crate::gpu::GpuContext;

/// A reusable device stage for one frame layout.
#[derive(Debug)]
pub struct GpuFrameDrawPlan {
    queue: wgpu::Queue,
    layout: FrameDrawLayout,
    admission: FrameDrawPlanAdmission,
    occluder_cells: u64,
    uniforms: wgpu::Buffer,
    tile_candidates: wgpu::Buffer,
    scatter_candidates: wgpu::Buffer,
    groups: wgpu::Buffer,
    occluders: wgpu::Buffer,
    records: wgpu::Buffer,
    counts: wgpu::Buffer,
    slots: wgpu::Buffer,
    group_state: wgpu::Buffer,
    staging: wgpu::Buffer,
    clear_pipeline: wgpu::ComputePipeline,
    tile_pipeline: wgpu::ComputePipeline,
    tile_compact_pipeline: wgpu::ComputePipeline,
    scatter_pipeline: wgpu::ComputePipeline,
    scatter_compact_pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
}

impl GpuFrameDrawPlan {
    /// Builds a stage for `layout` and an `occluder_cells`-cell depth pyramid.
    ///
    /// The four budget limits are checked before the first `create_buffer`, so a
    /// refused layout leaves the device untouched.
    ///
    /// # Errors
    ///
    /// Returns [`FrameDrawPlanError::CapacityExceeded`] for a layout with no
    /// record slot at all, whatever [`FrameDrawPlanBudget::admit`] reports for the
    /// layout's full capacities, and [`FrameDrawPlanError::DeviceFault`] when the
    /// device refuses a pipeline.
    pub fn new(
        context: &GpuContext,
        layout: FrameDrawLayout,
        occluder_cells: u64,
        budget: &FrameDrawPlanBudget,
    ) -> Result<Self, FrameDrawPlanError> {
        if layout.total_record_words() == 0 {
            return Err(FrameDrawPlanError::CapacityExceeded {
                required: 1,
                capacity: 0,
            });
        }
        let admission = budget.admit(
            layout.tile_capacity,
            layout.instance_capacity,
            layout.group_capacity,
            occluder_cells,
        )?;
        let device = context.device();
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_draw_plan_uniforms"),
            size: FRAME_DRAW_PLAN_UNIFORM_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tile_candidates = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_draw_plan_tile_candidates"),
            size: admission.tile_candidate_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scatter_candidates = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_draw_plan_scatter_candidates"),
            size: admission.scatter_candidate_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let groups = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_draw_plan_groups"),
            size: admission.group_table_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let occluders = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_draw_plan_occluders"),
            size: admission.occluder_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let records = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_draw_plan_records"),
            size: admission.record_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        let counts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_draw_plan_counts"),
            size: FRAME_DRAW_PLAN_COUNT_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let slots = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_draw_plan_slots"),
            size: admission.slot_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let group_state = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_draw_plan_group_state"),
            size: admission.group_state_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_draw_plan_staging"),
            size: admission.staging_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("frame_draw_plan"),
            source: wgpu::ShaderSource::Wgsl(FRAME_DRAW_PLAN_WGSL.into()),
        });
        let layout_entries = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame_draw_plan_layout"),
            entries: &[
                uniform_entry(0, FRAME_DRAW_PLAN_UNIFORM_BYTES),
                storage_entry(1, admission.tile_candidate_bytes, true),
                storage_entry(2, admission.scatter_candidate_bytes, true),
                storage_entry(3, admission.group_table_bytes, true),
                storage_entry(4, admission.occluder_bytes, true),
                storage_entry(5, admission.record_bytes, false),
                storage_entry(6, FRAME_DRAW_PLAN_COUNT_BYTES, false),
                storage_entry(7, admission.slot_bytes, false),
                storage_entry(8, admission.group_state_bytes, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("frame_draw_plan_pipeline_layout"),
            bind_group_layouts: &[Some(&layout_entries)],
            immediate_size: 0,
        });
        let clear_pipeline = pipeline(
            device,
            &pipeline_layout,
            &module,
            FRAME_DRAW_PLAN_CLEAR_ENTRY,
            "frame_draw_plan_clear_pipeline",
        );
        let tile_pipeline = pipeline(
            device,
            &pipeline_layout,
            &module,
            FRAME_DRAW_PLAN_TILE_ENTRY,
            "frame_draw_plan_tiles_pipeline",
        );
        let tile_compact_pipeline = pipeline(
            device,
            &pipeline_layout,
            &module,
            FRAME_DRAW_PLAN_TILE_COMPACT_ENTRY,
            "frame_draw_plan_tiles_compact_pipeline",
        );
        let scatter_pipeline = pipeline(
            device,
            &pipeline_layout,
            &module,
            FRAME_DRAW_PLAN_SCATTER_ENTRY,
            "frame_draw_plan_scatter_pipeline",
        );
        let scatter_compact_pipeline = pipeline(
            device,
            &pipeline_layout,
            &module,
            FRAME_DRAW_PLAN_SCATTER_COMPACT_ENTRY,
            "frame_draw_plan_scatter_compact_pipeline",
        );
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frame_draw_plan_bind_group"),
            layout: &layout_entries,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: tile_candidates.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scatter_candidates.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: groups.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: occluders.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: records.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: counts.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: slots.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: group_state.as_entire_binding(),
                },
            ],
        });
        Ok(Self {
            queue: context.queue().clone(),
            layout,
            admission,
            occluder_cells,
            uniforms,
            tile_candidates,
            scatter_candidates,
            groups,
            occluders,
            records,
            counts,
            slots,
            group_state,
            staging,
            clear_pipeline,
            tile_pipeline,
            tile_compact_pipeline,
            scatter_pipeline,
            scatter_compact_pipeline,
            bind_group,
        })
    }

    /// The layout this stage was built for.
    #[must_use]
    pub fn layout(&self) -> FrameDrawLayout {
        self.layout
    }

    /// The byte totals this stage was admitted with.
    #[must_use]
    pub fn admission(&self) -> FrameDrawPlanAdmission {
        self.admission
    }

    /// Depth pyramid cells the stage holds.
    #[must_use]
    pub fn occluder_cells(&self) -> u64 {
        self.occluder_cells
    }

    /// The one record buffer, for the renderer's two indirect draws.
    ///
    /// Its usage includes [`wgpu::BufferUsages::INDIRECT`]; the tile segment
    /// starts at word zero and the scatter segment at the layout's scatter
    /// offset, both of which the uniform block repeats for the kernel.
    #[must_use]
    pub fn records_buffer(&self) -> &wgpu::Buffer {
        &self.records
    }

    /// Runs the requested classes and stages every buffer back.
    ///
    /// The returned bytes are, in order, the whole record buffer, the counter
    /// header, both slot planes and the group scratch — the same order
    /// [`FrameDrawPlan::state_bytes`] uses, which is what makes the comparison
    /// byte for byte.
    ///
    /// # Errors
    ///
    /// Returns [`FrameDrawPlanError::CapacityExceeded`] when the batch does not
    /// fit the stage, [`FrameDrawPlanError::SharedInputMismatch`] when the packet's
    /// two classes disagree about a shared field, and
    /// [`FrameDrawPlanError::DeviceFault`] when the device refuses to map the
    /// staging buffer.
    pub fn dispatch_packed_raw(
        &self,
        context: &GpuContext,
        packed: &FrameDrawPlanPacked,
        classes: FrameDrawClasses,
    ) -> Result<FrameDrawPlanReadback, FrameDrawPlanError> {
        let tile_count = u32::try_from(packed.tiles.candidates.len())
            .map_err(|_| FrameDrawPlanError::ArithmeticOverflow)?;
        let instance_count = u32::try_from(packed.scatter.candidates.len())
            .map_err(|_| FrameDrawPlanError::ArithmeticOverflow)?;
        let group_count = u32::try_from(packed.scatter.groups.len())
            .map_err(|_| FrameDrawPlanError::ArithmeticOverflow)?;
        check_capacity(tile_count, self.layout.tile_capacity)?;
        check_capacity(instance_count, self.layout.instance_capacity)?;
        check_capacity(group_count, self.layout.group_capacity)?;
        if packed.tiles.candidate_count() != tile_count {
            return Err(FrameDrawPlanError::DeviceFault {
                stage: "staging",
                detail: format!(
                    "the uniform block declares {} tiles but {tile_count} were packed",
                    packed.tiles.candidate_count()
                ),
            });
        }
        if packed.scatter.instance_count() != instance_count
            || packed.scatter.group_count() != group_count
        {
            return Err(FrameDrawPlanError::DeviceFault {
                stage: "staging",
                detail: String::from("the packet's scatter uniform does not match its arrays"),
            });
        }
        if packed.uniform.layout() != self.layout {
            return Err(FrameDrawPlanError::CapacityExceeded {
                required: packed.uniform.total_capacity(),
                capacity: self.layout.total_capacity(),
            });
        }
        packed.validate_shared()?;
        let occluder_bytes = (packed.occluders().len() as u64)
            .checked_mul(4)
            .ok_or(FrameDrawPlanError::ArithmeticOverflow)?;
        if occluder_bytes > self.admission.occluder_bytes {
            return Err(FrameDrawPlanError::CapacityExceeded {
                required: u32::try_from(packed.occluders().len()).unwrap_or(u32::MAX),
                capacity: u32::try_from(self.admission.occluder_bytes / 4).unwrap_or(u32::MAX),
            });
        }

        // One uniform upload per frame, and one pyramid upload shared by both
        // classes.
        self.queue
            .write_buffer(&self.uniforms, 0, cast_slice(&packed.uniform.rows));
        if !packed.tiles.candidates.is_empty() {
            self.queue.write_buffer(
                &self.tile_candidates,
                0,
                cast_slice(&packed.tiles.candidates),
            );
        }
        if !packed.scatter.candidates.is_empty() {
            self.queue.write_buffer(
                &self.scatter_candidates,
                0,
                cast_slice(&packed.scatter.candidates),
            );
        }
        if !packed.scatter.groups.is_empty() {
            self.queue
                .write_buffer(&self.groups, 0, cast_slice(&packed.scatter.groups));
        }
        if !packed.occluders().is_empty() {
            self.queue
                .write_buffer(&self.occluders, 0, cast_slice(packed.occluders()));
        }

        let clear_threads = u64::from(self.layout.total_record_words())
            + u64::from(FRAME_DRAW_PLAN_COUNT_WORDS)
            + u64::from(self.layout.slot_words())
            + u64::from(self.layout.group_capacity) * 4;
        let device = context.device();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("frame_draw_plan_encoder"),
        });
        {
            // Zeroing the whole footprint first is what makes a class that is not
            // dispatched publish zeros instead of the previous frame's bytes.
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("frame_draw_plan_clear_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.clear_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(workgroups(clear_threads, FRAME_DRAW_PLAN_WORKGROUP), 1, 1);
        }
        if classes.tiles && tile_count > 0 {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("frame_draw_plan_tiles_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.tile_pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.dispatch_workgroups(
                    workgroups(u64::from(tile_count), FRAME_DRAW_PLAN_WORKGROUP),
                    1,
                    1,
                );
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("frame_draw_plan_tiles_compact_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.tile_compact_pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.dispatch_workgroups(FRAME_DRAW_PLAN_COMPACT_WORKGROUP, 1, 1);
            }
        }
        // The compaction runs whenever the class is requested and the frame has a
        // group to report: a group whose every instance was culled still owes the
        // renderer a record with a zero instance count, so the pass cannot be
        // skipped just because no instance survived.
        if classes.instances && (instance_count > 0 || group_count > 0) {
            if instance_count > 0 {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("frame_draw_plan_scatter_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.scatter_pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.dispatch_workgroups(
                    workgroups(u64::from(instance_count), FRAME_DRAW_PLAN_WORKGROUP),
                    1,
                    1,
                );
            }
            {
                // One invocation orders the whole compaction: prefix offsets and
                // the group-major instance runs are both serial walks.
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("frame_draw_plan_scatter_compact_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.scatter_compact_pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.dispatch_workgroups(FRAME_DRAW_PLAN_COMPACT_WORKGROUP, 1, 1);
            }
        }
        let mut offset = 0_u64;
        for (buffer, length) in [
            (&self.records, self.admission.record_bytes),
            (&self.counts, FRAME_DRAW_PLAN_COUNT_BYTES),
            (&self.slots, self.admission.slot_bytes),
            (&self.group_state, self.admission.group_state_bytes),
        ] {
            encoder.copy_buffer_to_buffer(buffer, 0, &self.staging, offset, length);
            offset = offset
                .checked_add(length)
                .ok_or(FrameDrawPlanError::ArithmeticOverflow)?;
        }
        self.queue.submit(core::iter::once(encoder.finish()));
        context.wait();

        let staged = self.layout.staged_bytes();
        let slice = self.staging.slice(..staged);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        context.wait();
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| FrameDrawPlanError::DeviceFault {
                stage: "readback",
                detail: format!("{error:?}"),
            })?;
        let readback = FrameDrawPlanReadback {
            bytes: mapped.to_vec(),
            layout: self.layout,
        };
        drop(mapped);
        self.staging.unmap();
        Ok(readback)
    }

    /// Runs the requested classes and decodes the frame plan they produced.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::dispatch_packed_raw`] and reports
    /// [`FrameDrawPlanError::DeviceFault`] when a segment is missing.
    pub fn dispatch_packed(
        &self,
        context: &GpuContext,
        packed: &FrameDrawPlanPacked,
        classes: FrameDrawClasses,
    ) -> Result<FrameDrawPlan, FrameDrawPlanError> {
        let readback = self.dispatch_packed_raw(context, packed, classes)?;
        readback.plan()
    }
}

/// The bytes one dispatch staged back, and the layout they were sized for.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameDrawPlanReadback {
    /// The record buffer, the counter header, both slot planes and the group
    /// scratch, in that order.
    pub bytes: Vec<u8>,
    /// The layout the bytes were sized for.
    pub layout: FrameDrawLayout,
}

impl FrameDrawPlanReadback {
    /// The counter header the kernel published, or `None` when the bytes are
    /// short.
    #[must_use]
    pub fn count_words(&self) -> Option<[u32; FRAME_DRAW_PLAN_COUNT_WORDS as usize]> {
        let start = usize::try_from(self.layout.total_record_bytes()).ok()?;
        let end = start.checked_add(FRAME_DRAW_PLAN_COUNT_BYTES as usize)?;
        let slice = self.bytes.get(start..end)?;
        let mut words = [0_u32; FRAME_DRAW_PLAN_COUNT_WORDS as usize];
        for (index, word) in words.iter_mut().enumerate() {
            *word = read_word(slice, index);
        }
        Some(words)
    }

    /// The whole record buffer, both segments.
    #[must_use]
    pub fn record_bytes(&self) -> Option<&[u8]> {
        let length = usize::try_from(self.layout.total_record_bytes()).ok()?;
        self.bytes.get(..length)
    }

    /// The tile segment's drawable records.
    #[must_use]
    pub fn tile_records(&self) -> Vec<FrameDrawRecord> {
        let Some(words) = self.count_words() else {
            return Vec::new();
        };
        let Some(bytes) = self.record_bytes() else {
            return Vec::new();
        };
        let count = words[0] as usize;
        let length = count.saturating_mul(FRAME_DRAW_PLAN_INDIRECT_BYTES as usize);
        match bytes.get(..length) {
            Some(drawable) => FrameDrawRecord::decode_all(drawable),
            None => Vec::new(),
        }
    }

    /// The scatter segment's positional records.
    #[must_use]
    pub fn scatter_records(&self) -> Vec<FrameDrawRecord> {
        let Some(words) = self.count_words() else {
            return Vec::new();
        };
        let Some(bytes) = self.record_bytes() else {
            return Vec::new();
        };
        let start = self.layout.scatter_record_offset_words() as usize
            * FRAME_DRAW_PLAN_INDIRECT_BYTES as usize;
        let count = (words[1] as usize).min(self.layout.group_capacity as usize);
        let length = count.saturating_mul(FRAME_DRAW_PLAN_INDIRECT_BYTES as usize);
        match bytes.get(start..start.checked_add(length).unwrap_or(start)) {
            Some(segment) => FrameDrawRecord::decode_all(segment),
            None => Vec::new(),
        }
    }

    /// The frame plan the device computed.
    ///
    /// # Errors
    ///
    /// Returns [`FrameDrawPlanError::DeviceFault`] when the staged bytes carry no
    /// readable counter header.
    pub fn plan(&self) -> Result<FrameDrawPlan, FrameDrawPlanError> {
        let words = self.count_words().ok_or(FrameDrawPlanError::DeviceFault {
            stage: "readback",
            detail: String::from("the staged bytes carry no counter header"),
        })?;
        let records = self.record_bytes().ok_or(FrameDrawPlanError::DeviceFault {
            stage: "readback",
            detail: String::from("the staged bytes carry no record buffer"),
        })?;
        let layout = self.layout;
        let mut tiles = FrameDrawRecord::decode_all(records);
        let boundary = (layout.tile_capacity as usize).min(tiles.len());
        let scatter_records = tiles.split_off(boundary);
        let slot_start = usize::try_from(
            layout
                .total_record_bytes()
                .saturating_add(FRAME_DRAW_PLAN_COUNT_BYTES),
        )
        .unwrap_or(usize::MAX);
        let plane_words = layout.instance_capacity as usize;
        let slots = self.bytes.get(slot_start..).unwrap_or(&[]);
        let verdicts = (0..plane_words)
            .map(|index| read_word(slots, index))
            .collect::<Vec<u32>>();
        let instances = (0..plane_words)
            .map(|index| read_word(slots, plane_words + index))
            .collect::<Vec<u32>>();
        let frame_index = (u64::from(words[4]) << 32) | u64::from(words[3]);
        Ok(FrameDrawPlan {
            frame_index,
            layout,
            tiles,
            tile_draw_count: words[0],
            scatter_records,
            scatter_record_count: words[1],
            verdicts,
            instances,
            visible_instances: words[2],
        })
    }
}

/// The `u32` at word `index` of a little-endian byte run, or zero.
fn read_word(bytes: &[u8], index: usize) -> u32 {
    let offset = index.saturating_mul(4);
    match bytes.get(offset..offset.saturating_add(4)) {
        Some(slice) => match <[u8; 4]>::try_from(slice) {
            Ok(raw) => u32::from_le_bytes(raw),
            Err(_) => 0,
        },
        None => 0,
    }
}

/// Workgroups a `threads`-thread pass needs, never zero for a live pass.
fn workgroups(threads: u64, workgroup: u32) -> u32 {
    let width = u64::from(workgroup.max(1));
    u32::try_from(threads.div_ceil(width).max(1)).unwrap_or(u32::MAX)
}

/// Refuses a batch larger than a segment.
fn check_capacity(required: u32, capacity: u32) -> Result<(), FrameDrawPlanError> {
    if required > capacity {
        return Err(FrameDrawPlanError::CapacityExceeded { required, capacity });
    }
    Ok(())
}

/// Creates one compute pipeline of the merged module.
fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
    label: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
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

/// Part of the ABI: the uniform block must describe the same layout the stage
/// was built for.
impl FrameDrawUniform {
    /// Total record slots the uniform block describes.
    #[must_use]
    pub fn total_capacity(&self) -> u32 {
        self.tile_capacity().saturating_add(self.group_capacity())
    }
}
