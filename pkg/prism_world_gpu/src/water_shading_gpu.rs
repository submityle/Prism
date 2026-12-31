//! Real-device computation of water-surface shading attributes.
//!
//! [`crate::water_shading`] already holds the contract: the integer normal from
//! neighbour levels, the cosine against a Q1.15 view direction and the Schlick
//! Fresnel term, plus the 40-byte input and 32-byte output records. This stage does
//! the one job a renderer wants on the device: turn the input records into shading
//! attributes so a rebuild that only changes water state re-uploads 40-byte records
//! instead of recomputing attributes on the host and uploading 32-byte ones.
//!
//! The kernel is [`WATER_SHADING_WGSL`], one invocation per cell, 64 cells per
//! workgroup, and it contains no floating-point type and no atomic. Its output is
//! compared byte for byte against the host twin in
//! `text/reference/water_shading.rs`, which reads nothing but the record bytes and
//! re-derives the same integer arithmetic rather than calling the kernel's helpers;
//! per `docs/CODE_RULES.md` §8.1 the twin is a test asset, not production API, so
//! this module exports no reference implementation.
//!
//! Every ceiling is checked before the first `create_buffer`: the cell capacity
//! against the stage's own capacity, the owned byte footprint against the caller's
//! `max_buffer_bytes`, and each storage buffer against the adapter's
//! `max_storage_buffer_binding_size`. A refused upload performs no write, so the
//! previously uploaded records stay valid.

use std::num::NonZeroUsize;

use wgpu::util::DeviceExt;

use crate::gpu::GpuContext;
use crate::water_shading::{
    validate_cell_mm, validate_f0_q16, WaterShadingCellRecord, WaterShadingError, WaterShadingView,
    WATER_SHADING_ABI_VERSION, WATER_SHADING_CELL_RECORD_BYTES, WATER_SHADING_ENTRY,
    WATER_SHADING_RECORD_BYTES, WATER_SHADING_UNIFORM_BYTES, WATER_SHADING_WORKGROUP,
};

/// The water-shading kernel, one invocation per cell record.
pub const WATER_SHADING_WGSL: &str = include_str!("shaders/water_shading.wgsl");

/// Bytes one cell record produces: exactly one shading record.
pub const WATER_SHADING_RECORD_BYTES_PER_CELL: u64 = WATER_SHADING_RECORD_BYTES as u64;

/// Defines one storage-buffer binding of the water-shading layout.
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

/// Maps an overflowing operation onto the shared error.
fn overflow(operation: &'static str) -> WaterShadingError {
    WaterShadingError::ArithmeticOverflow { operation }
}

/// A fixed-capacity device stage that derives water-shading attributes.
///
/// The stage owns three buffers and one pipeline for its whole life: a uniform
/// dispatch record, the read-only cell records and the read-write shading records.
/// All three are sized from `capacity` at construction and never resized, so a
/// per-frame upload is a `write_buffer` of records plus a dispatch.
pub struct GpuWaterShading {
    queue: wgpu::Queue,
    cell_mm: i32,
    capacity: usize,
    cells: wgpu::Buffer,
    records: wgpu::Buffer,
    params: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
}

impl GpuWaterShading {
    /// Creates the fixed-capacity shading stage.
    ///
    /// # Errors
    ///
    /// [`WaterShadingError::CellMmOutOfDomain`] for a cell edge outside `[16,
    /// 4096]` or an odd one, [`WaterShadingError::ArithmeticOverflow`] when the
    /// footprint does not fit a `u64`, [`WaterShadingError::BufferBudgetExceeded`]
    /// when the owned buffers would exceed `max_buffer_bytes`, and
    /// [`WaterShadingError::DeviceLimitExceeded`] when a single storage buffer would
    /// exceed the adapter's binding limit. Every check runs before the first device
    /// allocation.
    pub fn new(
        context: &GpuContext,
        cell_mm: i32,
        capacity: NonZeroUsize,
        max_buffer_bytes: u64,
    ) -> Result<Self, WaterShadingError> {
        validate_cell_mm(cell_mm)?;
        let capacity = capacity.get();
        let cell_bytes = (capacity as u64)
            .checked_mul(WATER_SHADING_CELL_RECORD_BYTES as u64)
            .ok_or_else(|| overflow("cell_bytes"))?;
        let record_bytes = (capacity as u64)
            .checked_mul(WATER_SHADING_RECORD_BYTES_PER_CELL)
            .ok_or_else(|| overflow("record_bytes"))?;
        let owned_bytes = cell_bytes
            .checked_add(record_bytes)
            .and_then(|total| total.checked_add(WATER_SHADING_UNIFORM_BYTES))
            .ok_or_else(|| overflow("owned_bytes"))?;
        if owned_bytes > max_buffer_bytes {
            return Err(WaterShadingError::BufferBudgetExceeded {
                required: owned_bytes,
                limit: max_buffer_bytes,
            });
        }

        let device = context.device();
        let binding_limit = device.limits().max_storage_buffer_binding_size;
        for (limit, required) in [("cells", cell_bytes), ("records", record_bytes)] {
            if required > binding_limit {
                return Err(WaterShadingError::DeviceLimitExceeded {
                    limit,
                    required,
                    allowed: binding_limit,
                });
            }
        }

        let cells = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("water shading cells"),
            size: cell_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let records = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("water shading records"),
            size: record_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("water shading dispatch"),
            contents: bytemuck::bytes_of(&[0_u32; 8]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water shading bindings"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(WATER_SHADING_UNIFORM_BYTES),
                    },
                    count: None,
                },
                storage_entry(1, WATER_SHADING_CELL_RECORD_BYTES as u64, true),
                storage_entry(2, WATER_SHADING_RECORD_BYTES_PER_CELL, false),
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water shading"),
            source: wgpu::ShaderSource::Wgsl(WATER_SHADING_WGSL.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("water shading layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("water shading pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some(WATER_SHADING_ENTRY),
            compilation_options: Default::default(),
            cache: None,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("water shading stage"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: cells.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: records.as_entire_binding(),
                },
            ],
        });
        Ok(Self {
            queue: context.queue().clone(),
            cell_mm,
            capacity,
            cells,
            records,
            params,
            pipeline,
            bind_group,
        })
    }

    /// Fixed cell capacity of this stage.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Cell edge the kernel multiplies into the vertical normal component, in mm.
    #[must_use]
    pub const fn cell_mm(&self) -> i32 {
        self.cell_mm
    }

    /// Owned logical bytes: input records, output records and the uniform.
    #[must_use]
    pub fn logical_bytes(&self) -> u64 {
        self.cells.size() + self.records.size() + self.params.size()
    }

    /// The read-only cell-record buffer.
    #[must_use]
    pub const fn cells(&self) -> &wgpu::Buffer {
        &self.cells
    }

    /// The writable shading-record buffer the kernel fills.
    #[must_use]
    pub const fn records(&self) -> &wgpu::Buffer {
        &self.records
    }

    /// Uploads `cells` with the view direction and base reflectance.
    ///
    /// Every record is validated and every precondition the kernel relies on is
    /// checked here — ABI, presence mask, canonical zero level of an absent side,
    /// neighbour delta domain, non-zero view, `f0 <= 1` — before the first
    /// `write_buffer`. A refusal writes nothing, so the previously uploaded records
    /// stay intact.
    ///
    /// # Errors
    ///
    /// [`WaterShadingError::CapacityExceeded`] above the stage's capacity,
    /// [`WaterShadingError::ArithmeticOverflow`] when the count does not fit a
    /// `u32`, [`WaterShadingError::ZeroViewDirection`], and any record validation
    /// error from [`WaterShadingCellRecord::validate`].
    pub fn upload(
        &self,
        cells: &[WaterShadingCellRecord],
        view: WaterShadingView,
        f0_q16: u32,
    ) -> Result<(), WaterShadingError> {
        let view = view.validate()?;
        validate_f0_q16(f0_q16)?;
        let required = u32::try_from(cells.len()).map_err(|_| overflow("upload count"))?;
        if u64::try_from(cells.len()).map_err(|_| overflow("upload count"))? > self.capacity as u64
        {
            return Err(WaterShadingError::CapacityExceeded {
                required,
                capacity: u32::try_from(self.capacity).map_err(|_| overflow("capacity"))?,
            });
        }
        let mut bytes =
            Vec::with_capacity(cells.len().saturating_mul(WATER_SHADING_CELL_RECORD_BYTES));
        for record in cells {
            record.validate()?;
            bytes.extend_from_slice(&record.to_bytes());
        }
        let dispatch = [
            view.x as u32,
            view.y as u32,
            view.z as u32,
            self.cell_mm as u32,
            required,
            f0_q16,
            WATER_SHADING_ABI_VERSION,
            0,
        ];
        self.queue
            .write_buffer(&self.params, 0, bytemuck::bytes_of(&dispatch));
        if !bytes.is_empty() {
            self.queue.write_buffer(&self.cells, 0, &bytes);
        }
        Ok(())
    }

    /// Encodes the shading of the first `cells` uploaded records.
    ///
    /// One workgroup covers [`WATER_SHADING_WORKGROUP`] cells; the dispatch is the
    /// ceiling division of the cell count.
    ///
    /// # Errors
    ///
    /// [`WaterShadingError::CapacityExceeded`] above the stage's capacity and
    /// [`WaterShadingError::ArithmeticOverflow`] when the count does not fit a
    /// `u32`.
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        cells: usize,
    ) -> Result<(), WaterShadingError> {
        let cells_u32 = u32::try_from(cells).map_err(|_| overflow("encode cells"))?;
        if cells > self.capacity {
            return Err(WaterShadingError::CapacityExceeded {
                required: cells_u32,
                capacity: u32::try_from(self.capacity).map_err(|_| overflow("capacity"))?,
            });
        }
        if cells == 0 {
            return Ok(());
        }
        let workgroups = cells_u32.div_ceil(WATER_SHADING_WORKGROUP);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("water shading"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
        drop(pass);
        Ok(())
    }

    /// Copies the first `cells` shading records into `destination`.
    ///
    /// # Errors
    ///
    /// [`WaterShadingError::CapacityExceeded`] above the stage's capacity,
    /// [`WaterShadingError::ArithmeticOverflow`] when the byte range does not fit a
    /// `u64`, and [`WaterShadingError::ReadbackTooShort`] when `destination` cannot
    /// hold the copy.
    pub fn encode_readback(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        destination: &wgpu::Buffer,
        offset: u64,
        cells: usize,
    ) -> Result<(), WaterShadingError> {
        let cells_u32 = u32::try_from(cells).map_err(|_| overflow("readback cells"))?;
        if cells > self.capacity {
            return Err(WaterShadingError::CapacityExceeded {
                required: cells_u32,
                capacity: u32::try_from(self.capacity).map_err(|_| overflow("capacity"))?,
            });
        }
        let bytes = (cells as u64)
            .checked_mul(WATER_SHADING_RECORD_BYTES_PER_CELL)
            .ok_or_else(|| overflow("readback bytes"))?;
        let required = offset
            .checked_add(bytes)
            .ok_or_else(|| overflow("readback range"))?;
        if destination.size() < required {
            return Err(WaterShadingError::ReadbackTooShort {
                required,
                available: destination.size(),
            });
        }
        if bytes == 0 {
            return Ok(());
        }
        encoder.copy_buffer_to_buffer(&self.records, 0, destination, offset, bytes);
        Ok(())
    }
}
