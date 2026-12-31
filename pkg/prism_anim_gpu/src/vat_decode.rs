//! `wgpu` compute twin of a quantized `VAT` (vertex animation texture) frame
//! decode, folded with its joint-palette compose.
//!
//! The design doc's far-field crowd path (`§12.2`, `VAT` / 群体, ≤1000 instances)
//! replaces per-character sampling with a pre-baked vertex animation texture
//! sampled at 8–16 fps with shader-side interpolation, and budgets 32 MiB for a
//! whole motion set shared by every instance of a skeleton (`§12.3`). Baking a
//! frame at that budget means *quantized* positions: each channel stores a
//! `u16` code against a per-channel `[min, min + range]` box, and the runtime
//! decodes `min + range * code / 65535` before the instance's transform is
//! applied.
//!
//! # What the kernel evaluates
//!
//! [`GpuVatDecode::eval`] takes one [`VatFrame`] batch and returns one `vec4`
//! position per vertex, preserving order. The vertex index is the invocation id
//! (`@compute @workgroup_size(64)`, one-dimensional dispatch over
//! `global_invocation_id.x`); invocations past the vertex count early-return.
//!
//! Per vertex:
//!
//! ```text
//! decoded  = (min_k + range_k * codes[k] / 65535) for k in {x, y, z}
//! position = palette[joint] * vec4(decoded, 1)
//! ```
//!
//! # The compose is folded into the same dispatch
//!
//! `VAT` playback is decode-then-transform, and the design's cost model is a
//! *single* dispatch per frame, so this kernel keeps both steps in one pass
//! rather than a second upload of the decoded positions: each vertex names one
//! joint, and the compose reads that row of the palette. An identity palette
//! reproduces the bare decode exactly, which is how the parity suite separates
//! the two halves. (`VAT` is a far-field presentation path and never feeds
//! gameplay state — `§12.1`, `§12.2` — so a single joint per vertex is
//! sufficient at that LOD; the four-influence blend lives in
//! [`crate::skinning`].)
//!
//! A joint index at or beyond the palette length is clamped to the last joint
//! (mirroring the golden), so a truncated palette degrades to the nearest
//! available transform instead of reading out of bounds. The host contract is
//! still "every index is in range, and the palette is non-empty"
//! ([`GpuVatDecode::eval`] debug-asserts it).
//!
//! # Code packing
//!
//! Codes travel as `u16x4` — eight bytes per vertex, the fourth lane unused
//! padding so the vertex stride stays a clean 8 bytes — because `WGSL` has no
//! 16-bit integer scalar. See [`crate::layout`] for the packing contract; the
//! shader decodes lanes with shifts and masks, so the decode is exact on `CPU`
//! and `GPU` and the only floating-point step left is `code / 65535`.
//!
//! # Correctness model
//!
//! Per channel the value is one division, one multiply-add and one matrix
//! multiply-add, all of which a `GPU` may fuse, so `CPU` and `GPU` agree to
//! within the crate's documented fma tolerance (`abs_diff < 1e-4` or
//! `rel_diff < 1e-3`) rather than bit-for-bit. `code / 65535` is a correctly
//! rounded `IEEE` division on both sides, so a `u16` code round-trips exactly:
//! code `0` maps to `min` and code `65535` to `min + range` on both sides.
//!
//! # Portability
//!
//! The kernel uses only division, multiply/add and integer shifts — no `exp`,
//! `pow`, `sin` or optional device feature — so the twin runs unmodified on
//! Metal, Vulkan and DX12.
//!
//! The crate forbids `unsafe`; it relies solely on the safe `wgpu` and
//! `bytemuck` surfaces.
//!
//! Provenance: standard `u16` per-channel quantization decode plus `wgpu`
//! compute dispatch; no Unreal Engine source or derived code.

use bytemuck::{Pod, Zeroable};
use core::mem::size_of;
use prism_math::Mat4;
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::{
    BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, BufferBindingType, BufferDescriptor, BufferUsages,
    CommandEncoderDescriptor, ComputePassDescriptor, ComputePipeline, ComputePipelineDescriptor,
    MapMode, PipelineCompilationOptions, PipelineLayoutDescriptor, ShaderModule,
    ShaderModuleDescriptor, ShaderSource, ShaderStages,
};

use crate::context::GpuContext;
use crate::layout::{pack_u16x4, palette_columns};

/// The largest code a 16-bit quantized `VAT` channel can carry.
pub const VAT_CODE_MAX: f32 = 65535.0;

/// Decoded value at `code`: `min` + `range` scaled into `[0, 1]` by the code.
///
/// One `VAT` channel's quantization box. The bake picks `min` and `range` per
/// channel so the whole frame's extent fits, and the runtime maps a uniform code
/// back into that box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VatChannel {
    /// Value the code `0` decodes to.
    pub min: f32,
    /// Span added across the full code range: code `65535` decodes to
    /// `min + range`.
    pub range: f32,
}

impl VatChannel {
    /// Builds one channel box from its minimum and the span above it.
    #[must_use]
    pub fn new(min: f32, range: f32) -> VatChannel {
        VatChannel { min, range }
    }

    /// Decodes one code through this box, mirroring the shader's arithmetic.
    #[must_use]
    pub fn decode(&self, code: u16) -> f32 {
        self.min + self.range * (f32::from(code) / VAT_CODE_MAX)
    }
}

/// One `VAT` frame to decode, plus the palette its vertices compose with.
///
/// `codes`, `joints` and the returned positions all share one length: the
/// vertex count and the dispatch size. The palette must be non-empty and every
/// joint index must address it (the kernel clamps, but the contract is in
/// range).
#[derive(Clone, Copy, Debug)]
pub struct VatFrame<'a> {
    /// Quantized `xyz` codes per vertex; the fourth lane is unused padding.
    pub codes: &'a [[u16; 4]],
    /// Per-channel quantization boxes for `x`, `y` and `z`, in that order.
    pub channels: [VatChannel; 3],
    /// Joint index per vertex, selecting the palette row the compose applies.
    pub joints: &'a [u32],
    /// Model-space matrix per joint, indexed by [`VatFrame::joints`].
    pub palette: &'a [Mat4],
}

/// Uniform parameters for one `VAT` decode dispatch. Layout matches `Params` in
/// `shaders/vat_decode.wesl`: two counts and two padding words, then one
/// `vec4` per channel holding `(min, range, 0, 0)`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    vertex_count: u32,
    joint_count: u32,
    pad0: u32,
    pad1: u32,
    channel_x: [f32; 4],
    channel_y: [f32; 4],
    channel_z: [f32; 4],
}

/// A compiled, reusable `VAT` decode-and-compose pipeline.
pub struct GpuVatDecode {
    #[expect(
        dead_code,
        reason = "kept alive so the pipeline it produced stays valid"
    )]
    module: ShaderModule,
    layout: BindGroupLayout,
    pipeline: ComputePipeline,
}

impl GpuVatDecode {
    /// Compiles the `VAT` decode kernel on `ctx`.
    ///
    /// The kernel uses only the portable core-`WGSL` subset, so no optional
    /// device feature is required.
    #[must_use]
    pub fn new(ctx: &GpuContext) -> GpuVatDecode {
        let device = ctx.device();
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("prism_anim_vat_decode"),
            source: ShaderSource::Wgsl(include_str!("../shaders/vat_decode.wesl").into()),
        });
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("prism_anim_vat_decode_layout"),
            entries: &[
                buffer_entry(0, BufferBindingType::Uniform),
                buffer_entry(1, BufferBindingType::Storage { read_only: true }),
                buffer_entry(2, BufferBindingType::Storage { read_only: true }),
                buffer_entry(3, BufferBindingType::Storage { read_only: true }),
                buffer_entry(4, BufferBindingType::Storage { read_only: false }),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("prism_anim_vat_decode_pipeline_layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("prism_anim_vat_decode_pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("evaluate"),
            compilation_options: PipelineCompilationOptions::default(),
            cache: None,
        });
        GpuVatDecode {
            module,
            layout,
            pipeline,
        }
    }

    /// Decodes and composes one frame, returning one position per vertex in
    /// input order.
    ///
    /// Each result equals [`reference_vat_decode`] of the same vertex — and
    /// therefore a bare `min + range * code / 65535` decode followed by the
    /// palette compose — to within the module's documented fma tolerance. An
    /// empty frame yields an empty vector without a dispatch — storage buffers
    /// cannot be zero-sized.
    ///
    /// # Panics
    ///
    /// Debug-asserts that `codes` and `joints` share a length and that the
    /// palette is non-empty, since a mismatch would either truncate the batch
    /// silently or leave the shader's index clamp without a target.
    #[must_use]
    pub fn eval(&self, ctx: &GpuContext, frame: &VatFrame<'_>) -> Vec<[f32; 4]> {
        let vertex_count = frame.codes.len();
        debug_assert_eq!(frame.joints.len(), vertex_count, "one joint per vertex");
        debug_assert!(!frame.palette.is_empty(), "palette must hold a joint");
        if vertex_count == 0 {
            return Vec::new();
        }

        let device = ctx.device();

        let uniforms = Params {
            vertex_count: vertex_count as u32,
            joint_count: frame.palette.len() as u32,
            pad0: 0,
            pad1: 0,
            channel_x: [frame.channels[0].min, frame.channels[0].range, 0.0, 0.0],
            channel_y: [frame.channels[1].min, frame.channels[1].range, 0.0, 0.0],
            channel_z: [frame.channels[2].min, frame.channels[2].range, 0.0, 0.0],
        };
        let code_words = pack_u16x4(frame.codes);
        let palette = palette_columns(frame.palette);
        let out_bytes = (vertex_count as u64) * (size_of::<[f32; 4]>() as u64);

        let params_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("prism_anim_vat_decode_params"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: BufferUsages::UNIFORM,
        });
        let codes_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("prism_anim_vat_decode_codes"),
            contents: bytemuck::cast_slice(&code_words),
            usage: BufferUsages::STORAGE,
        });
        let joints_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("prism_anim_vat_decode_joints"),
            contents: bytemuck::cast_slice(frame.joints),
            usage: BufferUsages::STORAGE,
        });
        let palette_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("prism_anim_vat_decode_palette"),
            contents: bytemuck::cast_slice(&palette),
            usage: BufferUsages::STORAGE,
        });
        let out_buf = device.create_buffer(&BufferDescriptor {
            label: Some("prism_anim_vat_decode_out"),
            size: out_bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out_stage = device.create_buffer(&BufferDescriptor {
            label: Some("prism_anim_vat_decode_stage"),
            size: out_bytes,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("prism_anim_vat_decode_bind_group"),
            layout: &self.layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: codes_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: joints_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: palette_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("prism_anim_vat_decode_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("prism_anim_vat_decode_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups((vertex_count as u32).div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &out_stage, 0, out_bytes);
        ctx.queue().submit([encoder.finish()]);

        out_stage.slice(..).map_async(MapMode::Read, |_| {});
        ctx.wait();
        let view = out_stage
            .slice(..)
            .get_mapped_range()
            .expect("mapped readback range should be available after poll");
        let out: Vec<[f32; 4]> = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        out_stage.unmap();

        out
    }
}

/// The scalar mirror of the decode-and-compose kernel for one vertex.
///
/// Decodes each of `x`, `y`, `z` through its channel box exactly as
/// [`VatChannel::decode`] documents, then composes with `palette[joint]` applied
/// to `vec4(decoded, 1)` using the matrix's columns explicitly — the goldens for
/// this crate are written out in scalar form so a device twin cannot inherit a
/// bug from a shared helper. A joint index at or beyond the palette is clamped
/// to the last entry, mirroring the shader.
#[must_use]
pub fn reference_vat_decode(
    codes: [u16; 4],
    channels: [VatChannel; 3],
    joint: u32,
    palette: &[Mat4],
) -> [f32; 4] {
    let x = channels[0].decode(codes[0]);
    let y = channels[1].decode(codes[1]);
    let z = channels[2].decode(codes[2]);
    let last = palette.len().saturating_sub(1);
    let index = (joint as usize).min(last);
    let m = palette[index].to_cols_array();
    // Column-major: m[0..4] is the x column, m[12..16] the translation.
    let px = m[0] * x + m[4] * y + m[8] * z + m[12];
    let py = m[1] * x + m[5] * y + m[9] * z + m[13];
    let pz = m[2] * x + m[6] * y + m[10] * z + m[14];
    [px, py, pz, 1.0]
}

/// Builds a compute-visible buffer binding layout entry.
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
