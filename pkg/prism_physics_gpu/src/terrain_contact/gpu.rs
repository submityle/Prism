//! Real-device dispatch of the terrain contact kernel.
//!
//! [`GpuTerrainContact`] compiles `shaders/terrain_contact.wgsl` once and exposes
//! [`GpuTerrainContact::dispatch`], which runs a validated
//! [`TerrainContactPlan`] on the device and decodes the dense readback back into
//! [`TerrainTriangleContact`] points. The kernel side is described in the shader
//! header and in `docs/prism_physics_gpu_terrain_contact_design_zh.md`; this
//! module owns only the `wgpu` plumbing, and it deliberately contains no
//! geometry so the twin in [`super::cpu`] stays the single CPU-side oracle.
//!
//! # Why the readback is dense
//!
//! The kernel writes one 64-byte slot per `(pair, rank)` in pair-major order and
//! marks unused ranks with `valid = 0`, rather than compacting survivors. That
//! keeps the readback index aligned with the pair index, so a parity test can
//! compare pair by pair and a later [`crate::scan`] compaction can stream the
//! survivors without a second pass — the same convention the other narrow-phase
//! channels use.
//!
//! # Failures
//!
//! This module reports device failures as [`GpuFault`] and nothing else:
//! validation and budget rejections belong to
//! [`TerrainContactRequest::plan`](super::TerrainContactRequest::plan) and
//! [`TerrainContactPlan::check_limits`], and
//! [`super::TerrainContactRuntime`] is what turns a fault into a typed fallback.
//! Splitting it that way is what keeps a fault from being mistaken for a
//! malformed batch.
//!
//! Provenance: standard `wgpu` compute plumbing; the two contact families are
//! Prism's own terrain narrow phase. No Unreal Engine source or derived code.

use wgpu::{
    BindGroupDescriptor, BindGroupLayout, BindGroupLayoutDescriptor, BufferBindingType,
    CommandEncoderDescriptor, ComputePassDescriptor, ComputePipeline, ComputePipelineDescriptor,
    PipelineCompilationOptions, PipelineLayoutDescriptor, ShaderModule, ShaderModuleDescriptor,
    ShaderSource,
};

use crate::buffer;
use crate::context::{GpuContext, GpuFault};
use crate::narrowphase::layout::{buffer_entry, entry};

use super::layout::{self, GpuParams};
use super::{
    TerrainContactPlan, TerrainContactReport, TerrainContactRequest, TerrainRoute,
    TerrainTriangleContact, TERRAIN_ORDINAL_BASE, TERRAIN_WORK_PER_PAIR,
};

/// A compiled, reusable terrain contact pipeline.
#[derive(Debug)]
pub struct GpuTerrainContact {
    /// Kept alive so the pipeline it produced stays valid.
    #[expect(
        dead_code,
        reason = "kept alive so the pipeline it produced stays valid"
    )]
    module: ShaderModule,
    /// The bind-group layout wiring params, boxes, triangles, pairs, and slots.
    layout: BindGroupLayout,
    /// The contact kernel: one invocation per candidate pair.
    contacts: ComputePipeline,
}

impl GpuTerrainContact {
    /// Compiles the terrain contact kernel on `ctx`.
    #[must_use]
    pub fn new(ctx: &GpuContext) -> GpuTerrainContact {
        let device = ctx.device();
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("prism_terrain_contact"),
            source: ShaderSource::Wgsl(include_str!("../shaders/terrain_contact.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("prism_terrain_contact_layout"),
            entries: &[
                buffer_entry(0, BufferBindingType::Uniform),
                buffer_entry(1, BufferBindingType::Storage { read_only: true }),
                buffer_entry(2, BufferBindingType::Storage { read_only: true }),
                buffer_entry(3, BufferBindingType::Storage { read_only: true }),
                buffer_entry(4, BufferBindingType::Storage { read_only: false }),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("prism_terrain_contact_pipeline_layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let contacts = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("prism_terrain_contact_pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("terrain_contact"),
            compilation_options: PipelineCompilationOptions::default(),
            cache: None,
        });
        GpuTerrainContact {
            module,
            layout,
            contacts,
        }
    }

    /// Runs `plan` on the device and decodes its contacts into `out`.
    ///
    /// The request must already have passed [`TerrainContactRequest::plan`] — the
    /// caller passes the plan it validated so this method never re-validates and
    /// never allocates a buffer for a batch that plan rejected.
    ///
    /// An empty pair list returns a zero-contact report without touching the
    /// device, matching the other channels.
    ///
    /// # Errors
    ///
    /// [`GpuFault`] when the readback latches one, i.e. the device was lost or
    /// the queue failed mid-batch. Currency of the output is then undefined, so
    /// the caller must discard it and re-run on the twin.
    pub(crate) fn dispatch(
        &self,
        ctx: &GpuContext,
        request: &TerrainContactRequest<'_>,
        plan: TerrainContactPlan,
        out: &mut Vec<TerrainTriangleContact>,
    ) -> Result<TerrainContactReport, GpuFault> {
        let contacts = self.run(ctx, request, plan)?;
        out.extend_from_slice(&contacts);
        Ok(TerrainContactReport {
            route: TerrainRoute::Gpu,
            fallback: None,
            pairs: plan.pairs(),
            contacts: contacts.len(),
            work: (plan.pairs() as u64).saturating_mul(TERRAIN_WORK_PER_PAIR),
            // The runtime fills in its own cumulative count; this channel only
            // reports the batch.
            fallbacks_total: 0,
        })
    }

    /// Dispatches the kernel and decodes the readback.
    fn run(
        &self,
        ctx: &GpuContext,
        request: &TerrainContactRequest<'_>,
        plan: TerrainContactPlan,
    ) -> Result<Vec<TerrainTriangleContact>, GpuFault> {
        let points = plan.points_per_pair();
        if request.pairs.is_empty() || points == 0 {
            return Ok(Vec::new());
        }

        let device = ctx.device();
        let params = GpuParams {
            num_pairs: lane(request.pairs.len()),
            points_per_pair: lane(points),
            num_boxes: lane(request.boxes.len()),
            num_triangles: lane(request.triangles.len()),
            pad0: 0,
            pad1: 0,
            pad2: 0,
            pad3: 0,
        };
        let params_buf = buffer::uniform(device, "prism_terrain_contact_params", &params);

        let boxes = layout::pack_boxes(request.boxes);
        let boxes_buf = buffer::storage_read(device, "prism_terrain_contact_boxes", &boxes);

        let triangles = layout::pack_triangles(request.triangles);
        let triangles_buf =
            buffer::storage_read(device, "prism_terrain_contact_triangles", &triangles);

        let pairs = layout::pack_pairs(request.pairs);
        let pairs_buf = buffer::storage_read(device, "prism_terrain_contact_pairs", &pairs);

        let slots = plan.pairs().saturating_mul(points);
        let contacts_bytes = (slots as u64).saturating_mul(TerrainContactPlan::SLOT_BYTES);
        let contacts_buf =
            buffer::storage_rw_zeroed(device, "prism_terrain_contact_contacts", contacts_bytes);
        let contacts_stage = buffer::staging(
            device,
            "prism_terrain_contact_contacts_stage",
            contacts_bytes,
        );

        let bind = device.create_bind_group(&BindGroupDescriptor {
            label: Some("prism_terrain_contact_bind"),
            layout: &self.layout,
            entries: &[
                entry(0, &params_buf),
                entry(1, &boxes_buf),
                entry(2, &triangles_buf),
                entry(3, &pairs_buf),
                entry(4, &contacts_buf),
            ],
        });

        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("prism_terrain_contact_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("prism_terrain_contact_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.contacts);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(plan.groups(), 1, 1);
        }
        buffer::copy(&mut encoder, &contacts_buf, &contacts_stage, contacts_bytes);
        ctx.queue().submit([encoder.finish()]);

        let raw =
            buffer::try_read_back::<layout::GpuSlot>(ctx, &contacts_stage, "terrain_contact")?;

        let mut decoded = Vec::with_capacity(raw.len());
        for (index, group) in raw.chunks(points).enumerate() {
            let Some(pair) = request.pairs.get(index) else {
                // `raw` has exactly `pairs * points` slots, so a short chunk can
                // only come from a device-side write beyond the plan; dropping
                // the tail is the conservative reading.
                break;
            };
            let Some(shape) = request.triangles.get(pair.triangle_index as usize) else {
                // The plan validated every pair index, so this is unreachable;
                // skipping keeps the module panic-free.
                continue;
            };
            for (rank, slot) in group.iter().enumerate() {
                let Some((class, point_a_um, point_b_um, depth_um)) = layout::unpack_slot(slot)
                else {
                    continue;
                };
                decoded.push(TerrainTriangleContact {
                    pair: lane(index),
                    triangle: pair.triangle_index,
                    ordinal: TERRAIN_ORDINAL_BASE.saturating_add(pair.triangle_index),
                    class,
                    rank: lane(rank),
                    normal_q16: shape.normal_q16,
                    point_a_um,
                    point_b_um,
                    depth_um,
                });
            }
        }
        Ok(decoded)
    }
}

/// Narrows a host count to a kernel lane.
///
/// The plan already rejects counts above `u32::MAX`, so saturation here is a
/// belt-and-braces guard that cannot fire on a validated batch.
fn lane(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}
