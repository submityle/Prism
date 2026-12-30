//! Device stage for the hierarchical Z buffer: one chain buffer, one staging
//! buffer, one reduction pipeline per level.
//!
//! The stage owns no query kernel. The chain is built here and consumed by the
//! cull kernel's `terrain_cull_candidates_hzb_main` entry, which reads the same
//! words through binding 5 of [`crate::GpuTerrainCull`]'s HZB bind group. Keeping
//! the build and the query in one stage would have put the chain behind a second
//! copy of the cull buffers, so the chain is a value the cull stage composes.
//!
//! [`GpuTerrainHzbChain::new`] takes an [`TerrainHzbAdmission`] the caller has
//! already obtained from [`TerrainHzbBudget::admit`], so every byte is checked
//! before the first `create_buffer` and a rejected budget leaves the device
//! untouched.

use bytemuck::cast_slice;

use super::{
    TerrainHzbAdmission, TerrainHzbError, TerrainHzbLayout, TERRAIN_HZB_REDUCE_ENTRY,
    TERRAIN_HZB_WGSL, TERRAIN_HZB_WORKGROUP,
};
use crate::gpu::GpuContext;
use crate::terrain_cull::{TerrainCullError, TERRAIN_CULL_UNIFORM_BYTES};

/// The reduction pipelines, chain buffer and read-back staging of one chain.
#[derive(Debug)]
pub struct GpuTerrainHzbChain {
    layout: TerrainHzbLayout,
    admission: TerrainHzbAdmission,
    chain: wgpu::Buffer,
    staging: wgpu::Buffer,
    /// One pipeline per reduced level; index `l - 1` writes level `l`.
    reduce_pipelines: Vec<wgpu::ComputePipeline>,
    bind_group: wgpu::BindGroup,
}

impl GpuTerrainHzbChain {
    /// Allocates the chain and compiles one reduction pipeline per level.
    ///
    /// `uniforms` must be the cull stage's uniform buffer: the level-0 grid extent
    /// and the level count travel in its row
    /// [`super::TERRAIN_HZB_LAYOUT_ROW`], so the reduction and the query read one
    /// source of truth and no extra uniform block exists.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainCullError::Hzb`] when the layout disagrees with the
    /// admission, and [`TerrainCullError::DeviceFault`] when the device refuses
    /// the module or a pipeline.
    pub fn new(
        device: &wgpu::Device,
        uniforms: &wgpu::Buffer,
        layout: TerrainHzbLayout,
        admission: TerrainHzbAdmission,
    ) -> Result<Self, TerrainCullError> {
        if admission.levels != layout.levels()
            || admission.chain_words != layout.words()
            || admission.chain_bytes != layout.bytes().max(4)
        {
            return Err(TerrainCullError::Hzb(TerrainHzbError::InvalidLayout {
                field: "admission",
                detail: "the admission was not computed for this layout",
            }));
        }
        let chain = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain_hzb_chain"),
            size: admission.chain_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain_hzb_staging"),
            size: admission.staging_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain_hzb"),
            source: wgpu::ShaderSource::Wgsl(TERRAIN_HZB_WGSL.into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain_hzb_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(TERRAIN_CULL_UNIFORM_BYTES),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(admission.chain_bytes),
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain_hzb_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let mut reduce_pipelines = Vec::with_capacity(admission.reduce_dispatches as usize);
        for level in 1..layout.levels() {
            // The level is a pipeline override rather than a uniform field, so the
            // kernel's loop bound is a constant and the offset sum is folded by
            // the compiler at pipeline creation.
            let constants = [("level", f64::from(level))];
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("terrain_hzb_reduce_pipeline"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(TERRAIN_HZB_REDUCE_ENTRY),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                cache: None,
            });
            reduce_pipelines.push(pipeline);
        }
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain_hzb_bind_group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: chain.as_entire_binding(),
                },
            ],
        });
        Ok(Self {
            layout,
            admission,
            chain,
            staging,
            reduce_pipelines,
            bind_group,
        })
    }

    /// The chain's layout.
    #[must_use]
    pub fn layout(&self) -> &TerrainHzbLayout {
        &self.layout
    }

    /// The byte totals this chain was admitted with.
    #[must_use]
    pub fn admission(&self) -> TerrainHzbAdmission {
        self.admission
    }

    /// The chain buffer the cull kernel reads.
    #[must_use]
    pub fn chain_buffer(&self) -> &wgpu::Buffer {
        &self.chain
    }

    /// The bind group the reduction passes use.
    #[must_use]
    pub fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    /// Uploads a depth source as level 0.
    ///
    /// The source is the caller's single-level occluder grid: `u32` depths in
    /// row-major order, smaller meaning nearer. It is expanded to `(depth, depth)`
    /// pairs on the host, so the upload is one `write_buffer` of the level-0 range
    /// and the device still performs every reduction.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainCullError::Hzb`] when `depths` is not one entry per
    /// level-0 cell.
    pub fn upload_seed(&self, queue: &wgpu::Queue, depths: &[u32]) -> Result<(), TerrainCullError> {
        let words = self.layout.seed_words(depths)?;
        queue.write_buffer(&self.chain, 0, cast_slice(&words));
        Ok(())
    }

    /// Records one compute pass per reduced level, ascending.
    ///
    /// Passes are separate so the ordering guarantee is the pass boundary rather
    /// than a same-pass execution assumption: level `l` reads only level `l - 1`,
    /// so the sequence is a straight chain with no read-after-write hazard inside
    /// a dispatch.
    pub fn record_reduce(&self, encoder: &mut wgpu::CommandEncoder) {
        for (offset, pipeline) in self.reduce_pipelines.iter().enumerate() {
            let level = offset as u32 + 1;
            let entries = self
                .layout
                .level_entries(level)
                .unwrap_or(0)
                .div_ceil(TERRAIN_HZB_WORKGROUP);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("terrain_hzb_reduce_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(entries.max(1), 1, 1);
        }
    }

    /// Copies the chain back and returns its words.
    ///
    /// This is the diagnostic path the parity tests use; a frame never calls it,
    /// because the point of the chain is that the cull kernel reads it on device.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainCullError::DeviceFault`] when the device refuses to map
    /// the staging buffer.
    pub fn readback(&self, context: &GpuContext) -> Result<TerrainHzbReadback, TerrainCullError> {
        let device = context.device();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("terrain_hzb_readback_encoder"),
        });
        encoder.copy_buffer_to_buffer(&self.chain, 0, &self.staging, 0, self.admission.chain_bytes);
        context.queue().submit(core::iter::once(encoder.finish()));
        context.wait();
        let slice = self.staging.slice(..self.admission.chain_bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        context.wait();
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| TerrainCullError::DeviceFault {
                stage: "hzb readback",
                detail: format!("{error:?}"),
            })?;
        let readback = TerrainHzbReadback {
            bytes: mapped.to_vec(),
        };
        drop(mapped);
        self.staging.unmap();
        Ok(readback)
    }
}

/// The chain words one read-back staged, plus the byte view they came from.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TerrainHzbReadback {
    /// `chain_words * 4` little-endian words.
    pub bytes: Vec<u8>,
}

impl TerrainHzbReadback {
    /// The staged bytes as words.
    #[must_use]
    pub fn words(&self) -> Vec<u32> {
        self.bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect()
    }
}
