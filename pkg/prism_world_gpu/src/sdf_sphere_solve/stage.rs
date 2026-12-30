//! Device stage and dispatch for the SDF sphere-batch solve.
//!
//! The stage owns the three device buffers (contacts, uniform, results), the
//! read-back staging buffer, the pipeline and the bind group, all sized once
//! from a fixed contact capacity. [`GpuSdfSphereSolve::new`] validates the byte
//! budget before it creates anything, so an oversized stage cannot allocate a
//! buffer and then fail.

use bytemuck::cast_slice;

use super::{
    encode_contacts, SdfSphereSolveBudget, SdfSphereSolveConfig, SdfSphereSolveContact,
    SdfSphereSolveContactRecord, SdfSphereSolveError, SdfSphereSolveResult,
    SdfSphereSolveResultRecord, SDF_SPHERE_SOLVE_CONTACT_BYTES, SDF_SPHERE_SOLVE_ENTRY,
    SDF_SPHERE_SOLVE_RESULT_BYTES, SDF_SPHERE_SOLVE_UNIFORM_BYTES, SDF_SPHERE_SOLVE_WGSL,
    SDF_SPHERE_SOLVE_WORKGROUP,
};
use crate::gpu::GpuContext;

/// A reusable device stage for one contact capacity.
#[derive(Debug)]
pub struct GpuSdfSphereSolve {
    queue: wgpu::Queue,
    capacity: u32,
    contacts: wgpu::Buffer,
    uniforms: wgpu::Buffer,
    results: wgpu::Buffer,
    staging: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
}

impl GpuSdfSphereSolve {
    /// Builds a stage for `capacity` contacts.
    ///
    /// Every byte the stage will ever own is computed and checked against
    /// `budget.max_buffer_bytes` *before* the first `create_buffer`, so a
    /// rejected budget leaves the device untouched.
    ///
    /// # Errors
    ///
    /// Returns [`SdfSphereSolveError::BufferBudgetExceeded`],
    /// [`SdfSphereSolveError::ArithmeticOverflow`], or
    /// [`SdfSphereSolveError::DeviceFault`] when the device refuses the
    /// pipeline.
    pub fn new(
        context: &GpuContext,
        capacity: u32,
        budget: &SdfSphereSolveBudget,
    ) -> Result<Self, SdfSphereSolveError> {
        if capacity == 0 {
            return Err(SdfSphereSolveError::CapacityExceeded {
                required: 1,
                capacity: 0,
            });
        }
        if capacity > budget.max_contacts {
            return Err(SdfSphereSolveError::ContactCountExceedsBudget {
                required: capacity,
                limit: budget.max_contacts,
            });
        }
        let admitted = SdfSphereSolveBudget::bytes_for(capacity)?;
        if admitted.total > budget.max_buffer_bytes {
            return Err(SdfSphereSolveError::BufferBudgetExceeded {
                required: admitted.total,
                limit: budget.max_buffer_bytes,
            });
        }
        let device = context.device();
        let contacts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf_sphere_solve_contacts"),
            size: admitted.contacts,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf_sphere_solve_uniforms"),
            size: SDF_SPHERE_SOLVE_UNIFORM_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let results = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf_sphere_solve_results"),
            size: admitted.results,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf_sphere_solve_staging"),
            size: admitted.results,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sdf_sphere_solve"),
            source: wgpu::ShaderSource::Wgsl(SDF_SPHERE_SOLVE_WGSL.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sdf_sphere_solve_layout"),
            entries: &[
                uniform_entry(0, SDF_SPHERE_SOLVE_UNIFORM_BYTES),
                storage_entry(1, admitted.contacts, true),
                storage_entry(2, admitted.results, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sdf_sphere_solve_pipeline_layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sdf_sphere_solve_pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(SDF_SPHERE_SOLVE_ENTRY),
            compilation_options: Default::default(),
            cache: None,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sdf_sphere_solve_bind_group"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: contacts.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: results.as_entire_binding(),
                },
            ],
        });
        Ok(Self {
            queue: context.queue().clone(),
            capacity,
            contacts,
            uniforms,
            results,
            staging,
            pipeline,
            bind_group,
        })
    }

    /// How many contacts this stage can hold.
    #[must_use]
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Packed bytes one contact occupies on the device.
    #[must_use]
    pub const fn contact_bytes() -> u64 {
        SDF_SPHERE_SOLVE_CONTACT_BYTES
    }

    /// Reads every record back as raw bytes, without decoding.
    ///
    /// This is the byte-level surface a determinism check compares, and the only
    /// place the staging buffer is mapped.
    ///
    /// # Errors
    ///
    /// Returns [`SdfSphereSolveError::CapacityExceeded`] when the batch does not
    /// fit, or the packing errors of
    /// [`SdfSphereSolveContact::encode`] / [`check_contact_independence`].
    pub fn dispatch_raw(
        &self,
        context: &GpuContext,
        contacts: &[SdfSphereSolveContact],
        config: &SdfSphereSolveConfig,
    ) -> Result<Vec<u8>, SdfSphereSolveError> {
        let records = encode_contacts(contacts)?;
        self.dispatch_records_raw(context, &records, config)
    }

    /// Reads every record back as raw bytes, from already packed records.
    ///
    /// # Errors
    ///
    /// Returns [`SdfSphereSolveError::CapacityExceeded`] when the batch does not
    /// fit, or the packing errors of [`SdfSphereSolveConfig::validate`].
    pub fn dispatch_records_raw(
        &self,
        context: &GpuContext,
        records: &[SdfSphereSolveContactRecord],
        config: &SdfSphereSolveConfig,
    ) -> Result<Vec<u8>, SdfSphereSolveError> {
        let count =
            u32::try_from(records.len()).map_err(|_| SdfSphereSolveError::ArithmeticOverflow)?;
        if count > self.capacity {
            return Err(SdfSphereSolveError::CapacityExceeded {
                required: count,
                capacity: self.capacity,
            });
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        let uniforms = config.encode(count)?;
        self.queue
            .write_buffer(&self.contacts, 0, cast_slice(records));
        self.queue
            .write_buffer(&self.uniforms, 0, cast_slice(&uniforms));

        let device = context.device();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sdf_sphere_solve_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sdf_sphere_solve_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(count.div_ceil(SDF_SPHERE_SOLVE_WORKGROUP), 1, 1);
        }
        let result_bytes = u64::from(count)
            .checked_mul(SDF_SPHERE_SOLVE_RESULT_BYTES)
            .ok_or(SdfSphereSolveError::ArithmeticOverflow)?;
        encoder.copy_buffer_to_buffer(&self.results, 0, &self.staging, 0, result_bytes);
        self.queue.submit(core::iter::once(encoder.finish()));
        context.wait();

        let slice = self.staging.slice(..result_bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        context.wait();
        let mapped =
            slice
                .get_mapped_range()
                .map_err(|error| SdfSphereSolveError::DeviceFault {
                    stage: "readback",
                    detail: format!("{error:?}"),
                })?;
        let bytes = mapped.to_vec();
        drop(mapped);
        self.staging.unmap();
        Ok(bytes)
    }

    /// Runs one solve and decodes every result record.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::dispatch_raw`] and reports
    /// [`SdfSphereSolveError::DeviceFault`] when a returned byte range is not a
    /// whole number of records.
    pub fn dispatch(
        &self,
        context: &GpuContext,
        contacts: &[SdfSphereSolveContact],
        config: &SdfSphereSolveConfig,
    ) -> Result<Vec<SdfSphereSolveResult>, SdfSphereSolveError> {
        let bytes = self.dispatch_raw(context, contacts, config)?;
        decode_results(&bytes)
    }

    /// Runs one solve from already packed records and decodes every result.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::dispatch_records_raw`] and
    /// [`SdfSphereSolveError::DeviceFault`] when a returned byte range is not a
    /// whole number of records.
    pub fn dispatch_records(
        &self,
        context: &GpuContext,
        records: &[SdfSphereSolveContactRecord],
        config: &SdfSphereSolveConfig,
    ) -> Result<Vec<SdfSphereSolveResult>, SdfSphereSolveError> {
        let bytes = self.dispatch_records_raw(context, records, config)?;
        decode_results(&bytes)
    }
}

fn decode_results(bytes: &[u8]) -> Result<Vec<SdfSphereSolveResult>, SdfSphereSolveError> {
    let stride = SDF_SPHERE_SOLVE_RESULT_BYTES as usize;
    let mut results = Vec::with_capacity(bytes.len() / stride);
    for chunk in bytes.chunks_exact(stride) {
        let record = SdfSphereSolveResultRecord::from_le_bytes(chunk).ok_or_else(|| {
            SdfSphereSolveError::DeviceFault {
                stage: "decoding",
                detail: String::from("result record had the wrong length"),
            }
        })?;
        results.push(SdfSphereSolveResult::from_record(&record));
    }
    Ok(results)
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
