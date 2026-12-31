//! `wgpu` compute twin of four-influence linear blend skinning (`LBS`).
//!
//! The design doc's three presentation paths (`## 12.2`) all end in the same
//! arithmetic: a vertex is bound to at most four joints, each joint contributes
//! a model-space transform from the palette, and the skinned vertex is the
//! weighted sum of the transformed copies. The `CPU` path does it in the engine
//! before the palette is uploaded; the `GPU` sampling path (`§12.2`, "`GPU` 采样 +
//! 蒙皮") and the `VAT` crowd path both need the same blend on device, and the
//! skinning budget is 0.6 ms/frame at T0 (`§17.1`). This crate is that
//! on-device twin, written so a parity test on a real device is direct evidence
//! the kernel computes the same values as a scalar `LBS` — not merely that its
//! shader compiles.
//!
//! # What the kernel evaluates
//!
//! [`GpuSkinning::eval`] takes one [`SkinningInput`] batch (positions, normals,
//! four joint indices, four weights, and a palette of model-space matrices) and
//! returns one [`SkinnedVertex`] per input vertex, preserving input order. The
//! vertex index is the invocation id (`@compute @workgroup_size(64)`,
//! one-dimensional dispatch over `global_invocation_id.x`); invocations past the
//! vertex count early-return.
//!
//! Per vertex, with palette matrices `M_k` and weights `w_k`:
//!
//! ```text
//! position = sum_k w_k * (M_k * vec4(p.xyz, 1))
//! normal   = normalize(sum_k w_k * linear3x3(M_k) * n.xyz)
//! ```
//!
//! The normal uses the palette matrix's linear 3x3 part and is re-normalised —
//! the standard rigid-palette `LBS` normal, and what a per-vertex bone transform
//! implies once the blend has shrunk the length. Weights are *not* re-normalised
//! here: the engine guarantees a partition of unity, and silently rescaling
//! would hide an authoring error the golden standard also reproduces.
//!
//! Output is a pair of `vec4` lanes per vertex (`position.w = 1`, `normal.w =
//! 0`), so the readback is one interleaved array and a downstream vertex stage
//! can bind it directly.
//!
//! # Index packing
//!
//! Joint indices travel as `u16x4` — eight bytes per vertex — because `WGSL` has
//! no 16-bit integer scalar. See [`crate::layout`] for the packing contract; the
//! shader decodes lanes with shifts and masks, so the decode is exact on `CPU`
//! and `GPU`.
//!
//! An index at or beyond the palette length is clamped to the last joint
//! (mirroring the golden), so a truncated palette degrades to the nearest
//! available transform instead of reading out of bounds. The host contract is
//! still "every index is in range, and the palette is non-empty"
//! ([`GpuSkinning::eval`] debug-asserts it).
//!
//! # Correctness model
//!
//! The blend is a chain of multiply-adds a `GPU` may fuse, so `CPU` and `GPU`
//! agree to within the crate's documented fma tolerance (`abs_diff < 1e-4` or
//! `rel_diff < 1e-3`) rather than bit-for-bit; the re-normalise adds one `sqrt`.
//! A zero-length blended normal is left as the zero vector on both sides, so a
//! degenerate bind does not become a `NaN` in the output buffer.
//!
//! # Portability
//!
//! The kernel uses only multiply/add, `sqrt` and integer shifts — no `exp`,
//! `pow`, `sin` or optional device feature — so the twin runs unmodified on
//! Metal, Vulkan and DX12.
//!
//! The crate forbids `unsafe`; it relies solely on the safe `wgpu` and
//! `bytemuck` surfaces.
//!
//! Provenance: standard four-influence linear blend skinning plus `wgpu` compute
//! dispatch; no Unreal Engine source or derived code.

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

/// One skinned vertex: position and normal, each a `vec4` lane.
///
/// The interleaved 32-byte layout is exactly `WGSL`'s
/// `VertexOut { position: vec4<f32>, normal: vec4<f32> }`, so a readback casts
/// straight into this type. `position.w` is always `1` and `normal.w` always
/// `0`; the trailing lanes exist to keep every vertex on a `vec4` boundary.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SkinnedVertex {
    /// Skinned model-space position in `xyz`; `w` is `1`.
    pub position: [f32; 4],
    /// Skinned, re-normalised model-space normal in `xyz`; `w` is `0`.
    pub normal: [f32; 4],
}

/// One batch of vertices to skin, plus the palette they bind to.
///
/// All vertex slices must have the same length; the length is the dispatch size.
/// The palette must be non-empty and every joint index must address it (the
/// kernel clamps, but the contract is in range).
#[derive(Clone, Copy, Debug)]
pub struct SkinningInput<'a> {
    /// Bind-pose model-space positions, `vec4` (only `xyz` is read).
    pub positions: &'a [[f32; 4]],
    /// Bind-pose model-space normals, `vec4` (only `xyz` is read).
    pub normals: &'a [[f32; 4]],
    /// Four joint indices per vertex, packed to eight bytes by [`crate::layout`].
    pub joints: &'a [[u16; 4]],
    /// Four blend weights per vertex, expected to sum to `1`.
    pub weights: &'a [[f32; 4]],
    /// Model-space matrix per joint, indexed by [`SkinningInput::joints`].
    pub palette: &'a [Mat4],
}

/// Uniform parameters for one skinning dispatch. Layout matches `Params` in
/// `shaders/skinning.wesl`: two counts and two padding words, one 16-byte slot.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    vertex_count: u32,
    joint_count: u32,
    pad0: u32,
    pad1: u32,
}

/// A compiled, reusable four-influence skinning pipeline.
pub struct GpuSkinning {
    #[expect(
        dead_code,
        reason = "kept alive so the pipeline it produced stays valid"
    )]
    module: ShaderModule,
    layout: BindGroupLayout,
    pipeline: ComputePipeline,
}

impl GpuSkinning {
    /// Compiles the skinning kernel on `ctx`.
    ///
    /// The kernel uses only the portable core-`WGSL` subset, so no optional
    /// device feature is required.
    #[must_use]
    pub fn new(ctx: &GpuContext) -> GpuSkinning {
        let device = ctx.device();
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("prism_anim_skinning"),
            source: ShaderSource::Wgsl(include_str!("../shaders/skinning.wesl").into()),
        });
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("prism_anim_skinning_layout"),
            entries: &[
                buffer_entry(0, BufferBindingType::Uniform),
                buffer_entry(1, BufferBindingType::Storage { read_only: true }),
                buffer_entry(2, BufferBindingType::Storage { read_only: true }),
                buffer_entry(3, BufferBindingType::Storage { read_only: true }),
                buffer_entry(4, BufferBindingType::Storage { read_only: true }),
                buffer_entry(5, BufferBindingType::Storage { read_only: true }),
                buffer_entry(6, BufferBindingType::Storage { read_only: false }),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("prism_anim_skinning_pipeline_layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("prism_anim_skinning_pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("evaluate"),
            compilation_options: PipelineCompilationOptions::default(),
            cache: None,
        });
        GpuSkinning {
            module,
            layout,
            pipeline,
        }
    }

    /// Skins one batch of vertices, returning one [`SkinnedVertex`] per input
    /// vertex in input order.
    ///
    /// Each result equals a scalar four-influence `LBS` blend of the same inputs
    /// to within the module's documented fma tolerance. An empty batch yields an
    /// empty vector without a dispatch — storage buffers cannot be zero-sized.
    ///
    /// # Panics
    ///
    /// Debug-asserts that the four vertex slices share a length and that the
    /// palette is non-empty, since a mismatch would either truncate the batch
    /// silently or leave the shader's index clamp without a target.
    #[must_use]
    pub fn eval(&self, ctx: &GpuContext, input: &SkinningInput<'_>) -> Vec<SkinnedVertex> {
        let vertex_count = input.positions.len();
        debug_assert_eq!(input.normals.len(), vertex_count, "one normal per vertex");
        debug_assert_eq!(
            input.joints.len(),
            vertex_count,
            "one index tuple per vertex"
        );
        debug_assert_eq!(
            input.weights.len(),
            vertex_count,
            "one weight tuple per vertex"
        );
        debug_assert!(!input.palette.is_empty(), "palette must hold a joint");
        if vertex_count == 0 {
            return Vec::new();
        }

        let device = ctx.device();

        let uniforms = Params {
            vertex_count: vertex_count as u32,
            joint_count: input.palette.len() as u32,
            pad0: 0,
            pad1: 0,
        };
        let joint_words = pack_u16x4(input.joints);
        let palette = palette_columns(input.palette);
        let out_bytes = (vertex_count as u64) * (size_of::<SkinnedVertex>() as u64);

        let params_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("prism_anim_skinning_params"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: BufferUsages::UNIFORM,
        });
        let positions_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("prism_anim_skinning_positions"),
            contents: bytemuck::cast_slice(input.positions),
            usage: BufferUsages::STORAGE,
        });
        let normals_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("prism_anim_skinning_normals"),
            contents: bytemuck::cast_slice(input.normals),
            usage: BufferUsages::STORAGE,
        });
        let joints_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("prism_anim_skinning_joints"),
            contents: bytemuck::cast_slice(&joint_words),
            usage: BufferUsages::STORAGE,
        });
        let weights_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("prism_anim_skinning_weights"),
            contents: bytemuck::cast_slice(input.weights),
            usage: BufferUsages::STORAGE,
        });
        let palette_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("prism_anim_skinning_palette"),
            contents: bytemuck::cast_slice(&palette),
            usage: BufferUsages::STORAGE,
        });
        let out_buf = device.create_buffer(&BufferDescriptor {
            label: Some("prism_anim_skinning_out"),
            size: out_bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out_stage = device.create_buffer(&BufferDescriptor {
            label: Some("prism_anim_skinning_stage"),
            size: out_bytes,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("prism_anim_skinning_bind_group"),
            layout: &self.layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: positions_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: normals_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: joints_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: weights_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: palette_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 6,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("prism_anim_skinning_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("prism_anim_skinning_pass"),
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
        let out: Vec<SkinnedVertex> = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        out_stage.unmap();

        out
    }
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
