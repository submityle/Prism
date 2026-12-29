//! Bin-driven queueing: packed draw bins → queued indirect draws.
//!
//! `prism_render_visibility::binning` groups the visible set into deterministic
//! draw bins and packs them into one command stream: one indirect-argument slot
//! per instance, one header per (pipeline class, geometry, LOD) group. This
//! module is the app-side half of that contract. It turns each bin's slot range
//! into the [`IndirectArgs`] a multi-draw reads, resolves the bin's pipeline
//! through the same curve the direct path uses ([`SceneRegistry::bin_variant`]
//! rebuilds the full permutation from the bin's compact class, so a material
//! specializes to *one* pipeline, not two), and appends one [`PhaseItem`] to the
//! phase its packed class names.
//!
//! The two halves must agree on the slot arithmetic: the offset is
//! `(command_buffer_start + bin.command_start) * DRAW_INDEXED_INDIRECT_ARGS_SIZE`,
//! exactly what `GpuDrawBinHeader::from_range_at` publishes to the GPU, so the
//! header a shader reads and the CPU's queued range cannot drift.
//!
//! The bin path binds geometry and pipeline per bin, but the *material* it draws
//! with is per instance: a bin batches every material that shares the
//! permutation class, so the per-instance material index (GPU scene) is what
//! selects the bindings at draw time. The item's `material` is the bin's
//! representative — the instance the header was built from — which is what a
//! non-bindless fallback and diagnostics use.

use prism_render_architecture::gpu_scene::CpuRenderScene;
use prism_render_driver::{RenderDevice, TextureFormat, DRAW_INDEXED_INDIRECT_ARGS_SIZE};
use prism_render_graph::BufferHandle;
use prism_render_visibility::{DrawBinRange, ViewDrawBins};

use crate::draw::DrawFunctionId;
use crate::forward_lit::surface_uv1_layout;
use crate::frame::RENDER_TARGET_FORMAT;
use crate::mesh_pipeline::{MeshPipelineProvider, MeshPipelineSpecializer};
use crate::queue::{IndirectArgs, PhaseItem, RenderQueues};
use crate::scene::SceneRegistry;

/// The indirect argument range one packed bin owns.
///
/// `command_base` is the stream's [`ViewDrawBins::command_buffer_start`] after
/// [`pack_draw_bin_streams`](prism_render_visibility::pack_draw_bin_streams):
/// bins store stream-local slots, and the shared argument buffer is what the
/// absolute slot is relative to. The addition saturates, mirroring
/// `GpuDrawBinHeader::from_range_at`, so a pathological total cannot wrap into
/// another stream's arguments.
#[must_use]
pub fn bin_indirect_args(
    args: BufferHandle,
    range: &DrawBinRange,
    command_base: u32,
) -> IndirectArgs {
    IndirectArgs {
        args,
        offset: u64::from(command_base.saturating_add(range.command_start))
            * u64::from(DRAW_INDEXED_INDIRECT_ARGS_SIZE),
        count: range.command_capacity,
        stride: DRAW_INDEXED_INDIRECT_ARGS_SIZE,
    }
}

/// What queueing one bin stream did.
///
/// A caller can tell "nothing was visible" (`queued == 0` with no skips) from
/// "the stream and the registry disagree" (a non-zero skip count), which is what
/// an asset-streaming bug looks like from here.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct BinQueueOutcome {
    /// Bins queued as indirect draws.
    pub queued: usize,
    /// Work items produced (a split bin produces three, not one).
    pub work_items: usize,
    /// Bins whose descriptor-table index was unknown and therefore used the
    /// complete spine fallback query.
    pub unknown_class: usize,
    /// Bins skipped because the pipeline or the representative instance was
    /// missing from the registry.
    pub unresolved: usize,
}

impl BinQueueOutcome {
    /// The number of bins the stream contained.
    #[must_use]
    pub const fn total(self) -> usize {
        self.queued + self.unresolved
    }
}

impl RenderQueues {
    /// Queues a packed bin stream as indirect draws, one item per bin.
    ///
    /// Each bin becomes one [`PhaseItem`] whose [`IndirectArgs`] cover the bin's
    /// slot range, so the bin draw function issues a single multi-draw for the
    /// whole bin and the CPU never learns the instance count (the cull pass
    /// writes it). The item carries no element range: `first`, `count`, and
    /// `base_vertex` live in the argument slot, and `lod_level` is the stream's
    /// cluster/LOD selector for diagnostics.
    ///
    /// Items are ordered by their absolute command slot, so the queue records
    /// bins in the same order the argument buffer stores them. A bin whose
    /// descriptor index is unknown uses the registry's complete spine fallback
    /// and is counted in `unknown_class`; geometry/instance residency failures
    /// remain unresolved and are skipped.
    pub fn fill_bins<D: RenderDevice, P: MeshPipelineProvider>(
        &mut self,
        device: &D,
        specializer: &mut MeshPipelineSpecializer,
        registry: &SceneRegistry,
        meshes: &crate::RenderAssets<crate::RenderMesh>,
        instances: &CpuRenderScene,
        args: BufferHandle,
        bins: &ViewDrawBins,
        depth_format: Option<TextureFormat>,
        sample_count: u32,
        draw: DrawFunctionId,
        provider: &P,
    ) -> BinQueueOutcome {
        let mut outcome = BinQueueOutcome::default();
        for range in &bins.bins {
            let Some(instance) = instances.get(range.representative_scene) else {
                outcome.unresolved += 1;
                continue;
            };
            let frozen_material = registry.material_is_frozen(instance.material);
            if frozen_material
                && registry.material_pass_index(instance.material) != Some(range.key.pipeline_class)
            {
                panic!(
                    "frozen bin material lost its pass-table identity: material {:?}, expected {:?}, got {:?}",
                    instance.material,
                    registry.material_pass_index(instance.material),
                    range.key.pipeline_class
                );
            }
            let fallback_pass;
            let passes = match registry.pass_descriptors(range.key.pipeline_class) {
                Some(passes) => passes,
                None => {
                    if frozen_material {
                        panic!(
                            "frozen bin material lost its shader pass table: material {:?}, table {:?}",
                            instance.material, range.key.pipeline_class
                        );
                    }
                    // The packed stream cannot recover a missing material pass
                    // set. Keep the draw alive with a complete, known query and
                    // make the loss observable to diagnostics.
                    outcome.unknown_class += 1;
                    fallback_pass = registry.fallback_pass();
                    core::slice::from_ref(&fallback_pass)
                }
            };
            let Some(mesh_class) = registry.mesh_class(range.key.vertex_buffer_class) else {
                outcome.unresolved += 1;
                continue;
            };
            // A class is a vertex stage; the buffers are the geometry's mesh's.
            let Some(buffers) = registry
                .geometry_mesh(range.key.geometry)
                .and_then(|mesh| meshes.get(mesh))
                .map(|prepared| prepared.buffers.clone())
            else {
                outcome.unresolved += 1;
                continue;
            };
            let Some(instance) = instances.get(range.representative_scene) else {
                unreachable!("representative instance was validated above");
            };
            for pass in passes {
                if frozen_material && pass.shader_package.is_none() {
                    panic!(
                        "frozen bin pass lost shader package provenance: material {:?}, table {:?}, phase {:?}",
                        instance.material, range.key.pipeline_class, pass.render_phase
                    );
                }
                let mut layout = mesh_class.layout.clone();
                if provider.uses_surface_uv1_fallback() {
                    layout = match surface_uv1_layout(&layout) {
                        Ok(layout) => layout,
                        Err(_) => {
                            outcome.unresolved += 1;
                            continue;
                        }
                    };
                }
                let variant = pass.mesh_variant(
                    mesh_class.topology,
                    Some(RENDER_TARGET_FORMAT),
                    depth_format,
                    sample_count,
                );
                let pipeline = if pass.shader_package.is_some() {
                    specializer
                        .specialize_frozen_pass(device, pass, variant, &layout, |variant| {
                            provider.descriptor(variant)
                        })
                        .unwrap_or_else(|error| {
                            panic!("frozen bin pipeline identity rejected: {error:?}")
                        })
                        .id()
                } else {
                    specializer
                        .specialize_with_provider(device, variant, &layout, provider)
                        .id()
                };
                self.push(
                    pass.render_phase,
                    PhaseItem {
                        pipeline,
                        draw: pass.draw.unwrap_or(draw),
                        geometry: range.key.geometry,
                        vertices: buffers.vertices.clone(),
                        vertex_sizes: buffers.vertex_sizes.clone(),
                        indices: buffers.indices,
                        index_size: buffers.index_size,
                        first: 0,
                        count: 0,
                        base_vertex: 0,
                        indirect: Some(bin_indirect_args(args, range, bins.command_buffer_start)),
                        lod_level: range.key.lod_or_cluster,
                        material: instance.material,
                        scene: range.representative_scene,
                        order: u64::from(
                            bins.command_buffer_start
                                .saturating_add(range.command_start),
                        ),
                    },
                );
                outcome.work_items += 1;
            }
            outcome.queued += 1;
        }
        outcome
    }
}
