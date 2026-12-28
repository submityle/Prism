//! Sparse spatial bins for resident surface sampling. No positions or counts
//! cross the bus: key generation, stable radix sorting, range searches and
//! original-particle-order field summation share the publication's encoder.
//!
//! There is deliberately no dense bin table. Virtual linear keys identify bins
//! and two binary searches find each occupied run in the sorted key stream.
//! This bounds storage by particle count even in sparse, anisotropic domains.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use wgpu::{BindGroup, BindGroupLayout, Buffer, BufferBindingType, ComputePipeline};

use super::{ResidentSurfaceConfig, ResidentSurfaceError};
use crate::context::GpuContext;
use crate::mpm::gpu::layout::{buffer_entry, entry};
use crate::radix::gpu::SortedBuffers;
use crate::radix::{PASSES, RADIX, TILE};
use crate::{buffer, radix::GpuRadixSort};

/// Keep normalized coordinates below 2^18. Two rounded float32 operations then
/// have much less than 1/4 bin of absolute error. Together with the authored
/// node precision check this makes a +/-2-bin query conservative, including
/// nodes on bin faces and particles just outside the sampling domain.
const MAX_COORD: f64 = 262_144.0;

#[derive(Clone, Copy, Debug)]
pub(super) struct BinPlan {
    width: f32,
    dims: [u32; 3],
}

impl BinPlan {
    pub(super) fn new(config: ResidentSurfaceConfig) -> Result<Self, ResidentSurfaceError> {
        let spans = config
            .nodes
            .map(|n| f64::from(n - 1) * f64::from(config.dx));
        let target = spans
            .into_iter()
            .fold(f64::from(config.radius.max(config.dx)), |w, s| {
                w.max(s / MAX_COORD)
            });
        let mut width = target as f32;
        if f64::from(width) < target {
            width = width.next_up();
        }
        loop {
            if !width.is_finite() || width <= 0.0 || !width.recip().is_finite() {
                return Err(ResidentSurfaceError::InvalidConfig);
            }
            // Quantize relative to the original domain origin, not a rounded
            // halo origin. Shift signed floor coordinates by two for the key;
            // retain extra upper halo for endpoint/FMA rounding differences.
            let dims = spans.map(|s| (s / f64::from(width)).ceil() as u32 + 6);
            if dims
                .into_iter()
                .try_fold(1u32, |n, d| n.checked_mul(d))
                .is_some_and(|n| n < u32::MAX)
            {
                return Ok(Self { width, dims });
            }
            // Coarsening changes only candidate work, never the field kernel.
            // Reserve u32::MAX for all finite particles outside the halo.
            width *= 2.0;
        }
    }
}

fn buffer_limit(limits: &wgpu::Limits) -> u64 {
    limits
        .max_buffer_size
        .min(u64::from(limits.max_storage_buffer_binding_size))
}

/// Checks each scan buffer/dispatch, returning all level-buffer bytes including
/// the caller-owned input. Unlike GpuScan's general wrapping-u32 contract, this
/// path requires representable lengths and nonwrapping caller-proved sums.
pub(super) fn scan_preflight(
    limits: &wgpu::Limits,
    mut n: u64,
) -> Result<u64, ResidentSurfaceError> {
    let mut bytes = 0u64;
    loop {
        let level_bytes = n.checked_mul(4).ok_or(ResidentSurfaceError::DeviceLimit)?;
        let groups = n.div_ceil(u64::from(crate::scan::BLOCK));
        if n == 0
            || n > u64::from(u32::MAX)
            || level_bytes > buffer_limit(limits)
            || groups > u64::from(limits.max_compute_workgroups_per_dimension)
        {
            return Err(ResidentSurfaceError::DeviceLimit);
        }
        bytes = bytes
            .checked_add(level_bytes)
            .ok_or(ResidentSurfaceError::DeviceLimit)?;
        if n <= u64::from(crate::scan::BLOCK) {
            // record_scan always allocates a final length-one total level.
            return bytes
                .checked_add(4)
                .ok_or(ResidentSurfaceError::DeviceLimit);
        }
        n = groups;
    }
}

/// All buffers allocated by record_sort, including four independent histogram
/// scan pyramids, plus the two original key/payload inputs. No dense-bin storage.
pub(super) fn preflight(
    limits: &wgpu::Limits,
    particles: usize,
) -> Result<u64, ResidentSurfaceError> {
    let n = u64::try_from(particles)
        .map_err(|_| ResidentSurfaceError::DeviceLimit)?
        .max(1);
    let blocks = n.div_ceil(u64::from(TILE));
    let hist_len = blocks
        .checked_mul(u64::from(RADIX))
        .ok_or(ResidentSurfaceError::DeviceLimit)?;
    if n > u64::from(u32::MAX)
        || n * 4 > buffer_limit(limits)
        || blocks > u64::from(limits.max_compute_workgroups_per_dimension)
        || n.div_ceil(64) > u64::from(limits.max_compute_workgroups_per_dimension)
        || limits.max_compute_invocations_per_workgroup < TILE
        || limits.max_compute_workgroup_size_x < TILE
        || limits.max_compute_workgroup_storage_size < RADIX * 4
        || limits.max_uniform_buffer_binding_size < 64
        || limits.max_uniform_buffers_per_shader_stage < 2
    {
        return Err(ResidentSurfaceError::DeviceLimit);
    }
    let per_pass = scan_preflight(limits, hist_len)?
        .checked_add(16)
        .ok_or(ResidentSurfaceError::DeviceLimit)?;
    // Four key/payload buffers, then all per-pass histograms and uniforms.
    (n * 16)
        .checked_add(per_pass * u64::from(PASSES))
        .ok_or(ResidentSurfaceError::DeviceLimit)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BinParams {
    origin_width: [f32; 4],
    dims_particles: [u32; 4],
}

pub(super) struct SampleInputs<'a> {
    pub positions: &'a Buffer,
    pub field: &'a Buffer,
    pub status: &'a Buffer,
    pub surface_params: &'a Buffer,
    pub origin: Vec3,
    pub particles: usize,
    pub nodes: u32,
    pub plan: BinPlan,
}

/// Per-publication scratch ownership. Output leases never reference this scratch
/// and the producer never caches an index across a solver step/upload. Command
/// submission retains resources; Rust owners also span the entire recording.
pub(super) struct BinWork {
    _params: Buffer,
    _input: BindGroup,
    _output: BindGroup,
    _sorted: SortedBuffers,
}

pub(super) struct SurfaceBins {
    layout: BindGroupLayout,
    key: ComputePipeline,
    sample: ComputePipeline,
    radix: GpuRadixSort,
}

impl SurfaceBins {
    pub(super) fn new(ctx: &GpuContext) -> Self {
        let device = ctx.device();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("prism_mpm_surface_bins"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/mpm_surface_bins.wgsl").into(),
            ),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("prism_mpm_surface_bins_layout"),
            entries: &[
                buffer_entry(0, BufferBindingType::Uniform),
                buffer_entry(1, BufferBindingType::Uniform),
                buffer_entry(2, BufferBindingType::Storage { read_only: true }),
                buffer_entry(3, BufferBindingType::Storage { read_only: false }),
                buffer_entry(4, BufferBindingType::Storage { read_only: false }),
                buffer_entry(5, BufferBindingType::Storage { read_only: false }),
                buffer_entry(6, BufferBindingType::Storage { read_only: false }),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("prism_mpm_surface_bins_pipeline_layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            key: pipeline("surface_bin_keys"),
            sample: pipeline("sample_binned_field"),
            layout,
            radix: GpuRadixSort::new(ctx),
        }
    }

    pub(super) fn record(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: SampleInputs<'_>,
    ) -> BinWork {
        // Empty batches sort one inert slot but expose length zero to every
        // shader. This avoids zero-size buffers/scan inputs without a different
        // sampling algorithm or a host readback path.
        let n = input.particles.max(1);
        let keys = buffer::storage_rw_zeroed(device, "prism_surface_bin_keys", n as u64 * 4);
        let indices = buffer::storage_rw_zeroed(device, "prism_surface_bin_indices", n as u64 * 4);
        let params = buffer::uniform(
            device,
            "prism_surface_bin_params",
            &BinParams {
                origin_width: [
                    input.origin.x,
                    input.origin.y,
                    input.origin.z,
                    input.plan.width,
                ],
                dims_particles: [
                    input.plan.dims[0],
                    input.plan.dims[1],
                    input.plan.dims[2],
                    input.particles as u32,
                ],
            },
        );
        let bind = |keys: &Buffer, indices: &Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("prism_surface_bin_bind"),
                layout: &self.layout,
                entries: &[
                    entry(0, &params),
                    entry(1, input.surface_params),
                    entry(2, input.positions),
                    entry(3, keys),
                    entry(4, indices),
                    entry(5, input.field),
                    entry(6, input.status),
                ],
            })
        };
        let input_bind = bind(&keys, &indices);
        dispatch(encoder, &self.key, &input_bind, (n as u32).div_ceil(64));
        let sorted = self.radix.record_sort(device, encoder, keys, indices, n);
        let output_bind = bind(sorted.keys(), sorted.values());
        dispatch(
            encoder,
            &self.sample,
            &output_bind,
            input.nodes.div_ceil(64),
        );
        BinWork {
            _params: params,
            _input: input_bind,
            _output: output_bind,
            _sorted: sorted,
        }
    }
}

fn dispatch(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &ComputePipeline,
    bind: &BindGroup,
    groups: u32,
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("prism_surface_bins_pass"),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind, &[]);
    pass.dispatch_workgroups(groups, 1, 1);
}
