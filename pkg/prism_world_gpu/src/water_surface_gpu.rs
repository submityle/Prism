//! Real-device expansion of water-cell records into water-surface vertices.
//!
//! The CPU side already knows the geometry: [`topology::WaterSurfaceMesh`] holds
//! welded vertices and indices, and [`record::WaterSurfaceCellRecord`] holds the
//! same cells as fixed 64-byte kernel input. This stage does the one job a
//! renderer wants on the device: turn those records into the per-cell quad
//! vertices a vertex shader consumes, so a rebuild that only changes water state
//! re-uploads 64-byte records instead of vertex data.
//!
//! The kernel is [`WATER_SURFACE_WGSL`], one invocation per cell, 64 cells per
//! workgroup. Its output is compared byte for byte against the host twin in
//! `text/reference/water_surface.rs`, which reads nothing but the record bytes
//! and re-derives the same integer arithmetic rather than calling the kernel's
//! own helpers; per `docs/CODE_RULES.md` §8.1 the twin is a test asset, not
//! production API, so this module exports no reference implementation.
//!
//! Every ceiling is checked before the first `create_buffer`: the cell capacity
//! against the stage's own capacity, the owned byte footprint against the
//! caller's `max_buffer_bytes`, and each storage buffer against the adapter's
//! `max_storage_buffer_binding_size`. A refused call performs no write, so the
//! previously uploaded records stay valid.
//!
//! [`topology::WaterSurfaceMesh`]: crate::water_surface::topology::WaterSurfaceMesh
//! [`record::WaterSurfaceCellRecord`]: crate::water_surface::record::WaterSurfaceCellRecord

use std::num::NonZeroUsize;

use wgpu::util::DeviceExt;

use crate::gpu::GpuContext;
use crate::water_surface::math::{
    WATER_SURFACE_ABI_VERSION, WATER_SURFACE_CORNER_COUNT, WATER_SURFACE_ENTRY,
    WATER_SURFACE_UNIFORM_BYTES, WATER_SURFACE_VERTEX_BYTES, WATER_SURFACE_WORKGROUP,
};
use crate::water_surface::record::{WaterSurfaceCellRecord, WATER_SURFACE_CELL_RECORD_BYTES};
use crate::water_surface::{WaterSurfaceError, WaterSurfaceProfile};

/// The water-surface expansion kernel, one invocation per cell record.
pub const WATER_SURFACE_WGSL: &str = include_str!("shaders/water_surface.wgsl");

/// Bytes of the dispatch uniform: `cell_mm`, `count`, `abi`, workgroup.
pub const WATER_SURFACE_DISPATCH_BYTES: u64 = WATER_SURFACE_UNIFORM_BYTES;

/// Vertices one cell record expands into: one per lattice corner.
pub const WATER_SURFACE_VERTICES_PER_RECORD: usize = WATER_SURFACE_CORNER_COUNT as usize;

/// Bytes one cell record expands into.
pub const WATER_SURFACE_VERTEX_BYTES_PER_RECORD: u64 =
    (WATER_SURFACE_VERTICES_PER_RECORD as u64) * WATER_SURFACE_VERTEX_BYTES;

/// Defines one storage-buffer binding of the water-surface layout.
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
fn overflow(operation: &'static str) -> WaterSurfaceError {
    WaterSurfaceError::ArithmeticOverflow { operation }
}

/// A fixed-capacity device stage that expands water-cell records.
///
/// The stage owns three buffers and one pipeline for its whole life: a uniform
/// dispatch record, the read-only cell records and the read-write vertices. All
/// three are sized from `capacity` at construction and never resized, so a
/// per-frame upload is a `write_buffer` of records plus a dispatch.
pub struct GpuWaterSurface {
    queue: wgpu::Queue,
    cell_mm: i32,
    capacity: usize,
    records: wgpu::Buffer,
    vertices: wgpu::Buffer,
    params: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
}

impl GpuWaterSurface {
    /// Creates the fixed-capacity expansion stage.
    ///
    /// # Errors
    ///
    /// [`WaterSurfaceError::ProfileOutOfDomain`] for a profile outside its
    /// admitted domain, [`WaterSurfaceError::ArithmeticOverflow`] when the
    /// footprint does not fit a `u64`, [`WaterSurfaceError::BufferBudgetExceeded`]
    /// when the owned buffers would exceed `max_buffer_bytes`, and
    /// [`WaterSurfaceError::DeviceLimitExceeded`] when a single storage buffer
    /// would exceed the adapter's binding limit. Every check runs before the
    /// first device allocation.
    pub fn new(
        context: &GpuContext,
        profile: &WaterSurfaceProfile,
        capacity: NonZeroUsize,
        max_buffer_bytes: u64,
    ) -> Result<Self, WaterSurfaceError> {
        profile.validate()?;
        let capacity = capacity.get();
        let record_bytes = (capacity as u64)
            .checked_mul(WATER_SURFACE_CELL_RECORD_BYTES as u64)
            .ok_or_else(|| overflow("record_bytes"))?;
        let vertex_bytes = (capacity as u64)
            .checked_mul(WATER_SURFACE_VERTEX_BYTES_PER_RECORD)
            .ok_or_else(|| overflow("vertex_bytes"))?;
        let owned_bytes = record_bytes
            .checked_add(vertex_bytes)
            .and_then(|total| total.checked_add(WATER_SURFACE_DISPATCH_BYTES))
            .ok_or_else(|| overflow("owned_bytes"))?;
        if owned_bytes > max_buffer_bytes {
            return Err(WaterSurfaceError::BufferBudgetExceeded {
                required: owned_bytes,
                limit: max_buffer_bytes,
            });
        }

        let device = context.device();
        let binding_limit = device.limits().max_storage_buffer_binding_size;
        for (limit, required) in [("records", record_bytes), ("vertices", vertex_bytes)] {
            if required > binding_limit {
                return Err(WaterSurfaceError::DeviceLimitExceeded {
                    limit,
                    required,
                    allowed: binding_limit,
                });
            }
        }

        let records = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("water surface records"),
            size: record_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vertices = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("water surface vertices"),
            size: vertex_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("water surface dispatch"),
            contents: bytemuck::bytes_of(&[0_u32; 4]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water surface bindings"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(WATER_SURFACE_DISPATCH_BYTES),
                    },
                    count: None,
                },
                storage_entry(1, WATER_SURFACE_CELL_RECORD_BYTES as u64, true),
                storage_entry(2, WATER_SURFACE_VERTEX_BYTES, false),
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water surface"),
            source: wgpu::ShaderSource::Wgsl(WATER_SURFACE_WGSL.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("water surface layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("water surface pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some(WATER_SURFACE_ENTRY),
            compilation_options: Default::default(),
            cache: None,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("water surface stage"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: records.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: vertices.as_entire_binding(),
                },
            ],
        });
        Ok(Self {
            queue: context.queue().clone(),
            cell_mm: profile.cell_mm,
            capacity,
            records,
            vertices,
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

    /// Cell edge the kernel multiplies lattice indices by, in millimetres.
    #[must_use]
    pub const fn cell_mm(&self) -> i32 {
        self.cell_mm
    }

    /// Owned logical bytes: records, vertices and the dispatch uniform.
    #[must_use]
    pub fn logical_bytes(&self) -> u64 {
        self.records.size() + self.vertices.size() + self.params.size()
    }

    /// The read-only cell-record buffer.
    #[must_use]
    pub const fn records(&self) -> &wgpu::Buffer {
        &self.records
    }

    /// The writable vertex buffer the kernel expands into.
    #[must_use]
    pub const fn vertices(&self) -> &wgpu::Buffer {
        &self.vertices
    }

    /// Uploads `records` and the dispatch count.
    ///
    /// Must run before the encoder that calls [`Self::encode`] is submitted. A
    /// refusal writes nothing, so the previously uploaded records stay intact.
    ///
    /// # Errors
    ///
    /// [`WaterSurfaceError::CapacityExceeded`] above the stage's capacity,
    /// [`WaterSurfaceError::ArithmeticOverflow`] when the count does not fit a
    /// `u32`, and any record validation error from
    /// [`WaterSurfaceCellRecord::validate`].
    pub fn upload(&self, records: &[WaterSurfaceCellRecord]) -> Result<(), WaterSurfaceError> {
        let required = u32::try_from(records.len()).map_err(|_| overflow("upload count"))?;
        if u64::try_from(records.len()).map_err(|_| overflow("upload count"))?
            > self.capacity as u64
        {
            return Err(WaterSurfaceError::CapacityExceeded {
                required,
                capacity: u32::try_from(self.capacity).map_err(|_| overflow("capacity"))?,
            });
        }
        let mut bytes = Vec::with_capacity(
            records
                .len()
                .saturating_mul(WATER_SURFACE_CELL_RECORD_BYTES),
        );
        for record in records {
            record.validate()?;
            bytes.extend_from_slice(&record.to_bytes());
        }
        let dispatch = [
            self.cell_mm as u32,
            required,
            WATER_SURFACE_ABI_VERSION,
            WATER_SURFACE_WORKGROUP,
        ];
        self.queue
            .write_buffer(&self.params, 0, bytemuck::bytes_of(&dispatch));
        if !bytes.is_empty() {
            self.queue.write_buffer(&self.records, 0, &bytes);
        }
        Ok(())
    }

    /// Encodes the expansion of the first `cells` uploaded records.
    ///
    /// One workgroup covers [`WATER_SURFACE_WORKGROUP`] cells and therefore
    /// `WATER_SURFACE_WORKGROUP * 4` vertices; the dispatch is the ceiling
    /// division of the cell count.
    ///
    /// # Errors
    ///
    /// [`WaterSurfaceError::CapacityExceeded`] above the stage's capacity and
    /// [`WaterSurfaceError::ArithmeticOverflow`] when the count does not fit a
    /// `u32`.
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        cells: usize,
    ) -> Result<(), WaterSurfaceError> {
        let cells_u32 = u32::try_from(cells).map_err(|_| overflow("encode cells"))?;
        if cells > self.capacity {
            return Err(WaterSurfaceError::CapacityExceeded {
                required: cells_u32,
                capacity: u32::try_from(self.capacity).map_err(|_| overflow("capacity"))?,
            });
        }
        if cells == 0 {
            return Ok(());
        }
        let workgroups = cells_u32.div_ceil(WATER_SURFACE_WORKGROUP);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("water surface"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
        drop(pass);
        Ok(())
    }

    /// Copies the first `cells` expanded vertex sets into `destination`.
    ///
    /// # Errors
    ///
    /// [`WaterSurfaceError::CapacityExceeded`] above the stage's capacity,
    /// [`WaterSurfaceError::ArithmeticOverflow`] when the byte range does not fit
    /// a `u64`, and [`WaterSurfaceError::ReadbackTooShort`] when `destination`
    /// cannot hold the copy.
    pub fn encode_readback(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        destination: &wgpu::Buffer,
        offset: u64,
        cells: usize,
    ) -> Result<(), WaterSurfaceError> {
        let cells_u32 = u32::try_from(cells).map_err(|_| overflow("readback cells"))?;
        if cells > self.capacity {
            return Err(WaterSurfaceError::CapacityExceeded {
                required: cells_u32,
                capacity: u32::try_from(self.capacity).map_err(|_| overflow("capacity"))?,
            });
        }
        let bytes = (cells as u64)
            .checked_mul(WATER_SURFACE_VERTEX_BYTES_PER_RECORD)
            .ok_or_else(|| overflow("readback bytes"))?;
        let required = offset
            .checked_add(bytes)
            .ok_or_else(|| overflow("readback range"))?;
        if destination.size() < required {
            return Err(WaterSurfaceError::ReadbackTooShort {
                required,
                available: destination.size(),
            });
        }
        if bytes == 0 {
            return Ok(());
        }
        encoder.copy_buffer_to_buffer(&self.vertices, 0, destination, offset, bytes);
        Ok(())
    }
}
