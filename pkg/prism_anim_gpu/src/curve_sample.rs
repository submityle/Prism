//! `wgpu` compute twin of one Hermite key segment.
//!
//! [`prism_anim_core::curve::HermiteCurve`] is the authoring and decompression
//! target for every non-bone channel (scalar weights, translations, scales), and
//! its cubic Hermite basis with explicit in/out tangents is the semantics the
//! `GPU` sampling path (`§12.2`, "`GPU` 采样 + 蒙皮", where
//! `CompressedClip` pages stay resident in VRAM) has to reproduce. The engine's
//! decompressor writes exact tangents instead of retiming, so the segment form —
//! two endpoints, two tangents, a span and a local parameter — is the unit both
//! sides evaluate. This crate is the on-device twin of that segment, written so
//! a real-device parity test is direct evidence the kernel agrees with the
//! reference basis, not merely that its shader compiles.
//!
//! # What the kernel evaluates
//!
//! [`GpuCurveSample::eval`] takes a batch of [`CurveSegment`]s and returns one
//! `vec4` per segment, preserving order. The segment index is the invocation id
//! (`@compute @workgroup_size(64)`, one-dimensional dispatch over
//! `global_invocation_id.x`); invocations past the segment count early-return.
//!
//! The basis is exactly `HermiteCurve`'s (`curve.rs`), component-wise:
//!
//! ```text
//! h00 = 2u³ - 3u² + 1     h10 = u³ - 2u² + u
//! h01 = -2u³ + 3u²        h11 = u³ - u²
//! value = p0*h00 + m0*(h10*span) + p1*h01 + m1*(h11*span)
//! ```
//!
//! Tangents stay in **value units per tick**, so the span multiplies the tangent
//! terms rather than being divided out — retiming a clip (scaling every tick)
//! therefore keeps the shape, which is the property the core documents and this
//! twin must not lose. The host computes `u` and `span` exactly as
//! `HermiteCurve::sample_local` does (span from the tick difference, `u` from the
//! `f64` ratio cast to `f32`); a table of segments is the flattened segment
//! stream of a whole clip, which is what makes the dispatch worth issuing.
//!
//! # Correctness model
//!
//! The basis is a chain of multiply-adds a `GPU` may fuse, so `CPU` and `GPU`
//! agree to within the crate's documented fma tolerance (`abs_diff < 1e-4` or
//! `rel_diff < 1e-3`) rather than bit-for-bit. [`reference_curve_sample`] is the
//! scalar mirror; the parity suite additionally ties it to a real
//! [`prism_anim_core::curve::Vec3Curve`] sample so the mirror cannot drift from
//! the core's own basis. No `sin`/`cos` appears anywhere — every input is an
//! explicit decimal literal.
//!
//! # Portability
//!
//! The kernel is pure multiply/add — no `exp`, `pow`, `sqrt`, division or
//! optional device feature — so the twin runs unmodified on Metal, Vulkan and
//! DX12.
//!
//! The crate forbids `unsafe`; it relies solely on the safe `wgpu` and
//! `bytemuck` surfaces.
//!
//! Provenance: standard cubic Hermite interpolation (`prism_anim_core`'s basis)
//! plus `wgpu` compute dispatch; no Unreal Engine source or derived code.

use bytemuck::{Pod, Zeroable};
use core::mem::size_of;
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::{
    BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, BufferBindingType, BufferDescriptor, BufferUsages,
    CommandEncoderDescriptor, ComputePassDescriptor, ComputePipeline, ComputePipelineDescriptor,
    MapMode, PipelineCompilationOptions, PipelineLayoutDescriptor, ShaderModule,
    ShaderModuleDescriptor, ShaderSource, ShaderStages,
};

use crate::context::GpuContext;

/// Bytes per [`CurveSegment`]: four `vec4` lanes plus the span/`u` pair and two
/// padding words, rounded up to the `vec4` alignment `WGSL` requires.
pub const SEGMENT_BYTES: usize = 80;

/// One Hermite key segment, in the exact layout `WGSL` reads.
///
/// The four `vec4` lanes come first (16-byte aligned), then the span and the
/// local parameter, then two padding words so the record stays a multiple of 16
/// bytes — the stride the shader's `array<Segment>` assumes. Tangents are in
/// value units per tick, so [`CurveSegment::span`] multiplies them.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct CurveSegment {
    /// Value at the segment start.
    pub p0: [f32; 4],
    /// Outgoing tangent at the segment start, in value units per tick.
    pub m0: [f32; 4],
    /// Value at the segment end.
    pub p1: [f32; 4],
    /// Incoming tangent at the segment end, in value units per tick.
    pub m1: [f32; 4],
    /// Segment length in ticks (the gap between the two keys).
    pub span: f32,
    /// Local parameter in `[0, 1]` along the segment.
    pub u: f32,
    /// Padding to the 16-byte stride; ignored by the kernel.
    pub pad0: f32,
    /// Padding to the 16-byte stride; ignored by the kernel.
    pub pad1: f32,
}

impl CurveSegment {
    /// Builds one segment from its endpoints, tangents, span and local `u`.
    ///
    /// The two padding words are zeroed here so a caller never has to think
    /// about them.
    #[must_use]
    pub fn new(
        p0: [f32; 4],
        m0: [f32; 4],
        p1: [f32; 4],
        m1: [f32; 4],
        span: f32,
        u: f32,
    ) -> CurveSegment {
        CurveSegment {
            p0,
            m0,
            p1,
            m1,
            span,
            u,
            pad0: 0.0,
            pad1: 0.0,
        }
    }
}

/// Uniform parameters for one curve-sampling dispatch. Layout matches `Params`
/// in `shaders/curve_sample.wesl`: a segment count and three padding words.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    segment_count: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

/// A compiled, reusable Hermite-segment sampling pipeline.
pub struct GpuCurveSample {
    #[expect(
        dead_code,
        reason = "kept alive so the pipeline it produced stays valid"
    )]
    module: ShaderModule,
    layout: BindGroupLayout,
    pipeline: ComputePipeline,
}

impl GpuCurveSample {
    /// Compiles the curve-sampling kernel on `ctx`.
    ///
    /// The kernel uses only the portable core-`WGSL` subset, so no optional
    /// device feature is required.
    #[must_use]
    pub fn new(ctx: &GpuContext) -> GpuCurveSample {
        let device = ctx.device();
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("prism_anim_curve_sample"),
            source: ShaderSource::Wgsl(include_str!("../shaders/curve_sample.wesl").into()),
        });
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("prism_anim_curve_sample_layout"),
            entries: &[
                buffer_entry(0, BufferBindingType::Uniform),
                buffer_entry(1, BufferBindingType::Storage { read_only: true }),
                buffer_entry(2, BufferBindingType::Storage { read_only: false }),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("prism_anim_curve_sample_pipeline_layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("prism_anim_curve_sample_pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("evaluate"),
            compilation_options: PipelineCompilationOptions::default(),
            cache: None,
        });
        GpuCurveSample {
            module,
            layout,
            pipeline,
        }
    }

    /// Evaluates one `vec4` per segment, preserving input order.
    ///
    /// Each result equals [`reference_curve_sample`] of the same segment — and
    /// therefore `HermiteCurve`'s own basis — to within the module's documented
    /// fma tolerance. An empty batch yields an empty vector without a dispatch —
    /// storage buffers cannot be zero-sized.
    #[must_use]
    pub fn eval(&self, ctx: &GpuContext, segments: &[CurveSegment]) -> Vec<[f32; 4]> {
        let segment_count = segments.len();
        if segment_count == 0 {
            return Vec::new();
        }

        let device = ctx.device();

        let uniforms = Params {
            segment_count: segment_count as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let out_bytes = (segment_count as u64) * (size_of::<[f32; 4]>() as u64);

        let params_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("prism_anim_curve_sample_params"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: BufferUsages::UNIFORM,
        });
        let segments_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("prism_anim_curve_sample_segments"),
            contents: bytemuck::cast_slice(segments),
            usage: BufferUsages::STORAGE,
        });
        let out_buf = device.create_buffer(&BufferDescriptor {
            label: Some("prism_anim_curve_sample_out"),
            size: out_bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out_stage = device.create_buffer(&BufferDescriptor {
            label: Some("prism_anim_curve_sample_stage"),
            size: out_bytes,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("prism_anim_curve_sample_bind_group"),
            layout: &self.layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: segments_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("prism_anim_curve_sample_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("prism_anim_curve_sample_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups((segment_count as u32).div_ceil(64), 1, 1);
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

/// The scalar mirror of one Hermite segment, term for term.
///
/// This is `prism_anim_core::curve::HermiteCurve`'s private `hermite` body
/// re-derived from the documented `h00`/`h10`/`h01`/`h11` basis, evaluated with
/// the identical association order the shader uses (`p0*h00 + m0*(h10*span) +
/// p1*h01 + m1*(h11*span)`), so a component comparison isolates the device's
/// arithmetic rather than a reassociated sum. The parity suite also checks this
/// against a real [`prism_anim_core::curve::Vec3Curve`] sample, which is what
/// keeps the mirror honest.
///
/// # Panics
///
/// Never: any finite input yields a finite-or-`inf` arithmetic result, and no
/// index is taken.
#[must_use]
pub fn reference_curve_sample(
    p0: [f32; 4],
    m0: [f32; 4],
    p1: [f32; 4],
    m1: [f32; 4],
    span: f32,
    u: f32,
) -> [f32; 4] {
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;
    let mut out = [0.0f32; 4];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = p0[i] * h00 + m0[i] * (h10 * span) + p1[i] * h01 + m1[i] * (h11 * span);
    }
    out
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
