//! Batched M12 wind/flow-field sampler.
//!
//! One dispatch evaluates every probe against the composed
//! [`WindField`] (steady base, linear shear, gusts, value-noise turbulence,
//! slipstream and downwash jets, ground effect) and one readback returns every
//! sample. The number of host synchronizations per call is therefore exactly
//! one — independent of probe count — which is the property the cross-layer
//! performance test pins with a counter.
//!
//! # Parity contract
//!
//! `field_wind.wgsl` mirrors the CPU twin in
//! `prism_physics_core::aero::field` operation for operation. Trigonometry and
//! `pow` are only used for gust oscillation, jet falloff and nothing else;
//! everything else is fused-multiply-add-free scalar arithmetic, so the two
//! samplers agree to within a few ULP for the same input. `GpuWindSampler`
//! implements [`AeroFlowBatch`], and the parity test compares it against
//! [`CpuFlowBatch`] over a randomized corpus.
//!
//! # Buffer residency
//!
//! Buffers are retained and grown geometrically; a steady-state step performs
//! zero allocations. The readback target is a dedicated mapped staging buffer,
//! unmapped immediately after the copy is consumed.

use std::sync::{mpsc, Mutex};
use std::time::Duration;
use std::{mem::size_of, sync::atomic::{AtomicU64, Ordering}};

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use prism_physics_core::aero::{
    AeroFlowBatch, GroundEffectScale, SampledFlow, WindField, WindSample,
};
use wgpu::{
    BindGroupLayout, BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingType,
    BufferBindingType, BufferDescriptor, BufferUsages, ComputePipeline, ComputePipelineDescriptor,
    Device, PipelineCompilationOptions, PipelineLayoutDescriptor, ShaderModule, ShaderModuleDescriptor,
    ShaderSource, ShaderStages,
};

use crate::buffer;
use crate::context::{GpuContext, GpuFault};

use super::gpu::{FieldGpuError, WORKGROUP};
use super::workspace::scoped_gpu;

/// Retained GPU capacity and allocation diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WindBufferStats {
    /// Probe records retained without replacing GPU buffers.
    pub probe_capacity: usize,
    /// Gust records retained.
    pub gust_capacity: usize,
    /// Jet records retained per jet buffer (slipstreams and downwash).
    pub jet_capacity: usize,
    /// Buffer-set allocations, not sample calls.
    pub allocations: u64,
}

/// Uniform parameters shared with `Params` in `field_wind.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Params {
    counts: [u32; 4],
    scalars: [f32; 4],
    base_velocity: [f32; 4],
    shear: [f32; 4],
    turbulence: [f32; 4],
    switches: [u32; 4],
    ground_point: [f32; 4],
    ground_normal: [f32; 4],
    ground_gains: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct PackedGust {
    center: [f32; 4],
    direction: [f32; 4],
    window: [f32; 4],
    oscillation: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct PackedJet {
    origin: [f32; 4],
    axis: [f32; 4],
    shape: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct PackedFlow {
    velocity: [f32; 4],
    acceleration: [f32; 4],
    ground: [f32; 4],
}

fn pack_vec3(value: Vec3) -> [f32; 4] {
    [value.x, value.y, value.z, 0.0]
}

fn pack_gust(gust: &prism_physics_core::aero::Gust) -> PackedGust {
    PackedGust {
        center: [gust.center.x, gust.center.y, gust.center.z, gust.amplitude],
        direction: [gust.direction.x, gust.direction.y, gust.direction.z, gust.radius],
        window: [gust.start_time, gust.end_time, gust.ramp_time, 0.0],
        oscillation: [gust.frequency, gust.phase, 0.0, 0.0],
    }
}

fn pack_jet(jet: &prism_physics_core::aero::FlowJet) -> PackedJet {
    PackedJet {
        origin: pack_vec3(jet.origin),
        axis: [jet.direction.x, jet.direction.y, jet.direction.z, jet.length],
        shape: [jet.radius, jet.speed, jet.edge_exponent, 0.0],
    }
}

/// A compiled, reusable GPU wind sampler.
///
/// The sampler owns its device context so it can implement
/// [`AeroFlowBatch`], whose `sample` method has no context parameter.
pub struct GpuWindSampler {
    context: GpuContext,
    workspace: Mutex<WindWorkspace>,
    host_syncs: AtomicU64,
    dispatches: AtomicU64,
    #[expect(
        dead_code,
        reason = "kept alive so the compute pipeline it produced stays valid"
    )]
    module: ShaderModule,
    layout: BindGroupLayout,
    pipeline: ComputePipeline,
}

impl GpuWindSampler {
    /// Compiles the wind kernel on `context`.
    ///
    /// # Errors
    ///
    /// Returns scoped shader/layout/pipeline validation failures.
    pub fn new(context: GpuContext) -> Result<Self, FieldGpuError> {
        let device = context.device().clone();
        scoped_gpu(&device, "pipeline", || {
            let module = device.create_shader_module(ShaderModuleDescriptor {
                label: Some("prism_wind_sample"),
                source: ShaderSource::Wgsl(include_str!("../shaders/field_wind.wgsl").into()),
            });
            let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some("prism_wind_layout"),
                entries: &[
                    buffer_entry(0, BufferBindingType::Uniform),
                    buffer_entry(1, BufferBindingType::Storage { read_only: true }),
                    buffer_entry(2, BufferBindingType::Storage { read_only: true }),
                    buffer_entry(3, BufferBindingType::Storage { read_only: true }),
                    buffer_entry(4, BufferBindingType::Storage { read_only: true }),
                    buffer_entry(5, BufferBindingType::Storage { read_only: false }),
                ],
            });
            let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("prism_wind_pipeline_layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some("prism_wind_pipeline"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("sample_wind"),
                compilation_options: PipelineCompilationOptions::default(),
                cache: None,
            });
            Ok(Self {
                context,
                workspace: Mutex::new(WindWorkspace::default()),
                host_syncs: AtomicU64::new(0),
                dispatches: AtomicU64::new(0),
                module,
                layout,
                pipeline,
            })
        })
    }

    /// Latches `fault` on this sampler's context and returns it as a typed error.
    ///
    /// A failed wait or map poisons the context: the submission state is then
    /// unknowable, so [`Self::sample_probes`] refuses on entry instead of
    /// dispatching onto a device that may already be gone.
    fn latch_device_fault(&self, fault: GpuFault) -> FieldGpuError {
        self.context.latch_fault(fault);
        FieldGpuError::DeviceFault { fault }
    }

    /// Retained capacity without synchronizing the device.
    ///
    /// # Errors
    ///
    /// Returns [`FieldGpuError::WorkspacePoisoned`] after a panicking caller.
    pub fn buffer_stats(&self) -> Result<WindBufferStats, FieldGpuError> {
        Ok(self
            .workspace
            .lock()
            .map_err(|_| FieldGpuError::WorkspacePoisoned)?
            .stats())
    }

    /// Cumulative host synchronizations (one per successful readback).
    #[must_use]
    pub fn host_syncs(&self) -> u64 {
        self.host_syncs.load(Ordering::Relaxed)
    }

    /// Cumulative compute dispatches.
    #[must_use]
    pub fn dispatches(&self) -> u64 {
        self.dispatches.load(Ordering::Relaxed)
    }

    /// Samples every probe against `flow` at `time` in one dispatch and one
    /// readback.
    ///
    /// An empty probe slice returns immediately without allocating or
    /// synchronizing. The returned records retain probe order.
    ///
    /// # Errors
    ///
    /// Rejects buffer/dispatch limit violations before allocation and returns
    /// scoped allocation/upload/encoding/submission/readback failures.
    pub fn sample_probes(
        &self,
        flow: &WindField,
        time: f32,
        probes: &[Vec3],
    ) -> Result<Vec<SampledFlow>, FieldGpuError> {
        if probes.is_empty() {
            return Ok(Vec::new());
        }
        // A poisoned context never receives more work; the mapped bytes would be
        // unknowable, so report the typed fault instead of dispatching.
        if let Some(fault) = self.context.fault() {
            return Err(FieldGpuError::DeviceFault { fault });
        }
        let device = self.context.device();
        let limits = device.limits();
        let mut workspace = self
            .workspace
            .lock()
            .map_err(|_| FieldGpuError::WorkspacePoisoned)?;
        let needed = workspace.prepare(device, &self.layout, flow, time, probes, &limits)?;
        let buffers = workspace
            .buffers
            .as_ref()
            .expect("prepared batch has buffers");
        let queue = self.context.queue();
        scoped_gpu(device, "upload", || {
            queue.write_buffer(&buffers.params, 0, bytemuck::bytes_of(&needed));
            queue.write_buffer(&buffers.gusts, 0, bytemuck::cast_slice(&workspace.gusts));
            queue.write_buffer(
                &buffers.slipstreams,
                0,
                bytemuck::cast_slice(&workspace.slipstreams),
            );
            queue.write_buffer(
                &buffers.downwash,
                0,
                bytemuck::cast_slice(&workspace.downwash),
            );
            queue.write_buffer(&buffers.probes, 0, bytemuck::cast_slice(&workspace.probes));
            Ok(())
        })?;
        let output_bytes = (probes.len() * size_of::<PackedFlow>()) as u64;
        let groups = (needed.counts[0]).div_ceil(WORKGROUP);
        let commands = scoped_gpu(device, "encoding", || {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("prism_wind_encoder"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("prism_wind_sample"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &buffers.bind_group, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            buffer::copy(&mut encoder, &buffers.output, &buffers.staging, output_bytes);
            Ok(encoder.finish())
        })?;
        let submission = scoped_gpu(device, "submission", || Ok(queue.submit([commands])))?;
        self.dispatches.fetch_add(1, Ordering::Relaxed);
        let result = scoped_gpu(device, "readback", || {
            let slice = buffers.staging.slice(..output_bytes);
            let (sender, receiver) = mpsc::sync_channel(1);
            slice.map_async(wgpu::MapMode::Read, move |outcome| {
                let _ = sender.send(outcome);
            });
            let result = (|| {
                // A failed wait is not proof of loss (wgpu 30's `PollError` has
                // only a timeout and a wrong submission index), so it is tagged
                // `Internal`; the `map_async` callback is the reliable signal.
                device
                    .poll(wgpu::PollType::Wait {
                        submission_index: Some(submission),
                        timeout: Some(Duration::from_secs(30)),
                    })
                    .map_err(|_error| {
                        self.latch_device_fault(GpuFault::Internal {
                            stage: "field.wind.readback.poll",
                        })
                    })?;
                receiver
                    .try_recv()
                    .map_err(|_error| {
                        self.latch_device_fault(GpuFault::Internal {
                            stage: "field.wind.readback.callback",
                        })
                    })
                    .and_then(|outcome| {
                        outcome.map_err(|_error| {
                            self.latch_device_fault(GpuFault::DeviceLost {
                                stage: "field.wind.readback.map",
                            })
                        })
                    })?;
                match slice.get_mapped_range() {
                    Ok(view) => Ok(bytemuck::cast_slice::<u8, PackedFlow>(&view)
                        .iter()
                        .map(|flow| SampledFlow {
                            wind: WindSample {
                                velocity: Vec3::new(
                                    flow.velocity[0],
                                    flow.velocity[1],
                                    flow.velocity[2],
                                ),
                                acceleration: Vec3::new(
                                    flow.acceleration[0],
                                    flow.acceleration[1],
                                    flow.acceleration[2],
                                ),
                            },
                            ground_effect: GroundEffectScale {
                                lift: flow.ground[0],
                                drag: flow.ground[1],
                            },
                        })
                        .collect()),
                    Err(_error) => Err(self.latch_device_fault(GpuFault::Internal {
                        stage: "field.wind.readback.range",
                    })),
                }
            })();
            buffers.staging.unmap();
            result
        })?;
        self.host_syncs.fetch_add(1, Ordering::Relaxed);
        Ok(result)
    }
}

impl AeroFlowBatch for GpuWindSampler {
    type Error = FieldGpuError;

    fn sample(
        &mut self,
        flow: &WindField,
        time: f32,
        probes: &[Vec3],
    ) -> Result<Vec<SampledFlow>, Self::Error> {
        self.sample_probes(flow, time, probes)
    }

    fn host_syncs(&self) -> u64 {
        Self::host_syncs(self)
    }

    fn dispatches(&self) -> u64 {
        Self::dispatches(self)
    }
}

fn buffer_entry(binding: u32, ty: BufferBindingType) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[derive(Default)]
struct WindWorkspace {
    buffers: Option<WindBuffers>,
    gusts: Vec<PackedGust>,
    slipstreams: Vec<PackedJet>,
    downwash: Vec<PackedJet>,
    probes: Vec<[f32; 4]>,
    allocations: u64,
}

struct WindBuffers {
    params: wgpu::Buffer,
    gusts: wgpu::Buffer,
    slipstreams: wgpu::Buffer,
    downwash: wgpu::Buffer,
    probes: wgpu::Buffer,
    output: wgpu::Buffer,
    staging: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    probe_capacity: usize,
    gust_capacity: usize,
    jet_capacity: usize,
}

fn storage_limit(limits: &wgpu::Limits) -> u64 {
    limits
        .max_buffer_size
        .min(u64::from(limits.max_storage_buffer_binding_size))
}

fn grown_capacity(required: usize, previous: usize, maximum: usize) -> usize {
    required
        .max(previous)
        .checked_next_power_of_two()
        .unwrap_or(maximum)
        .min(maximum)
}

impl WindWorkspace {
    fn stats(&self) -> WindBufferStats {
        WindBufferStats {
            probe_capacity: self.buffers.as_ref().map_or(0, |b| b.probe_capacity),
            gust_capacity: self.buffers.as_ref().map_or(0, |b| b.gust_capacity),
            jet_capacity: self.buffers.as_ref().map_or(0, |b| b.jet_capacity),
            allocations: self.allocations,
        }
    }

    fn prepare(
        &mut self,
        device: &Device,
        layout: &BindGroupLayout,
        flow: &WindField,
        time: f32,
        probes: &[Vec3],
        limits: &wgpu::Limits,
    ) -> Result<Params, FieldGpuError> {
        let limit = storage_limit(limits);
        if probes.len() > u32::MAX as usize {
            return Err(FieldGpuError::BufferLimit {
                buffer: "probes",
                requested: probes.len() as u64,
                limit: u64::from(u32::MAX),
            });
        }
        let groups = (probes.len() as u32).div_ceil(WORKGROUP);
        if groups > limits.max_compute_workgroups_per_dimension {
            return Err(FieldGpuError::DispatchLimit {
                requested: groups,
                limit: limits.max_compute_workgroups_per_dimension,
            });
        }
        for (buffer, count, stride) in [
            ("probes", probes.len(), size_of::<PackedFlow>()),
            ("gusts", flow.gusts.len().max(1), size_of::<PackedGust>()),
            ("slipstreams", flow.slipstreams.len().max(1), size_of::<PackedJet>()),
            ("downwash", flow.downwash.len().max(1), size_of::<PackedJet>()),
            ("output", probes.len(), size_of::<PackedFlow>()),
        ] {
            let requested = (count as u64).checked_mul(stride as u64).unwrap_or(u64::MAX);
            if requested > limit {
                return Err(FieldGpuError::BufferLimit {
                    buffer,
                    requested,
                    limit,
                });
            }
        }
        let stats = self.stats();
        let jets = flow.slipstreams.len().max(flow.downwash.len());
        if probes.len() > stats.probe_capacity
            || flow.gusts.len().max(1) > stats.gust_capacity
            || jets.max(1) > stats.jet_capacity
        {
            let probe_capacity = grown_capacity(
                probes.len(),
                stats.probe_capacity,
                limit as usize / size_of::<PackedFlow>(),
            );
            let gust_capacity = grown_capacity(
                flow.gusts.len().max(1),
                stats.gust_capacity,
                limit as usize / size_of::<PackedGust>(),
            );
            let jet_capacity = grown_capacity(
                jets.max(1),
                stats.jet_capacity,
                limit as usize / size_of::<PackedJet>(),
            );
            let replacement = WindBuffers::new(
                device,
                layout,
                probe_capacity,
                gust_capacity,
                jet_capacity,
            )?;
            self.buffers = Some(replacement);
            self.allocations += 1;
        }

        self.gusts.clear();
        self.gusts.extend(flow.gusts.iter().map(pack_gust));
        if self.gusts.is_empty() {
            self.gusts.push(PackedGust::zeroed());
        }
        self.slipstreams.clear();
        self.slipstreams
            .extend(flow.slipstreams.iter().map(|jet| pack_jet(&jet.0)));
        if self.slipstreams.is_empty() {
            self.slipstreams.push(PackedJet::zeroed());
        }
        self.downwash.clear();
        self.downwash
            .extend(flow.downwash.iter().map(|jet| pack_jet(&jet.0)));
        if self.downwash.is_empty() {
            self.downwash.push(PackedJet::zeroed());
        }
        self.probes.clear();
        self.probes
            .extend(probes.iter().map(|probe| [probe.x, probe.y, probe.z, 0.0]));

        Ok(Params {
            counts: [
                probes.len() as u32,
                flow.gusts.len() as u32,
                flow.slipstreams.len() as u32,
                flow.downwash.len() as u32,
            ],
            scalars: [
                time,
                flow.turbulence.cell_size,
                flow.turbulence.temporal_frequency,
                flow.ground_effect.influence_height,
            ],
            base_velocity: [
                flow.base_velocity.x,
                flow.base_velocity.y,
                flow.base_velocity.z,
                flow.shear.reference_height,
            ],
            shear: [
                flow.shear.gradient.x,
                flow.shear.gradient.y,
                flow.shear.gradient.z,
                0.0,
            ],
            turbulence: [
                flow.turbulence.amplitude.x,
                flow.turbulence.amplitude.y,
                flow.turbulence.amplitude.z,
                0.0,
            ],
            switches: [
                flow.turbulence.seed,
                u32::from(flow.turbulence.amplitude != Vec3::ZERO),
                u32::from(flow.ground_effect.influence_height > 1.0e-6),
                0,
            ],
            ground_point: pack_vec3(flow.ground_effect.plane_point),
            ground_normal: pack_vec3(flow.ground_effect.plane_normal),
            ground_gains: [
                flow.ground_effect.lift_gain,
                flow.ground_effect.drag_gain,
                0.0,
                0.0,
            ],
        })
    }
}

impl WindBuffers {
    fn new(
        device: &Device,
        layout: &BindGroupLayout,
        probes: usize,
        gusts: usize,
        jets: usize,
    ) -> Result<Self, FieldGpuError> {
        scoped_gpu(device, "allocation", || {
            let create = |label: &str, size: u64, usage: BufferUsages| {
                device.create_buffer(&BufferDescriptor {
                    label: Some(label),
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let params = create(
                "prism_wind_params",
                size_of::<Params>() as u64,
                BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            );
            let storage = BufferUsages::STORAGE | BufferUsages::COPY_DST;
            let gust_buffer = create(
                "prism_wind_gusts",
                (gusts * size_of::<PackedGust>()) as u64,
                storage,
            );
            let slipstreams = create(
                "prism_wind_slipstreams",
                (jets * size_of::<PackedJet>()) as u64,
                storage,
            );
            let downwash = create(
                "prism_wind_downwash",
                (jets * size_of::<PackedJet>()) as u64,
                storage,
            );
            let probe_buffer = create(
                "prism_wind_probes",
                (probes * size_of::<[f32; 4]>()) as u64,
                storage,
            );
            let output = buffer::storage_rw_zeroed(
                device,
                "prism_wind_output",
                (probes * size_of::<PackedFlow>()) as u64,
            );
            let staging = buffer::staging(
                device,
                "prism_wind_stage",
                (probes * size_of::<PackedFlow>()) as u64,
            );
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("prism_wind_bind_group"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: gust_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: slipstreams.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: downwash.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: probe_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: output.as_entire_binding(),
                    },
                ],
            });
            Ok(Self {
                params,
                gusts: gust_buffer,
                slipstreams,
                downwash,
                probes: probe_buffer,
                output,
                staging,
                bind_group,
                probe_capacity: probes,
                gust_capacity: gusts,
                jet_capacity: jets,
            })
        })
    }
}
