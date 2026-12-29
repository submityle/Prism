//! Depth-only cascade caster.
//!
//! One directional light with cascaded shadow maps renders its depth once per
//! cascade, into one array layer of the shadow map. Every cascade records the
//! same queued geometry through a *substituted* pipeline: the item's material
//! pipeline is replaced by the caster pipeline that matches the item's mesh
//! layout, and the geometry binding commands are reused unchanged from
//! [`crate::mesh_draw::mesh_draw`]. That is the same substitution trick
//! [`crate::queue::RenderQueues::record_secondary`] uses for the
//! identity/UV attachments, and it keeps the caster independent of the
//! material ABI: no material bind group is bound, because the caster shader
//! consumes nothing but the vertex position.
//!
//! ## Why a dedicated shader instead of a mesh permutation
//!
//! The material permutation space exists to specialize *shading*. A caster
//! shades nothing: it writes light-space depth for a position-only vertex
//! input. Routing it through [`crate::mesh_pipeline::MeshPipelineSpecializer`]
//! would require a `ModuleId`/`PermutationIndex` for a shader the material
//! system does not own, so this module carries its own tiny WGSL
//! ([`SHADOW_CASTER_WGSL`]) and its own layout-keyed cache. The pipeline is
//! still specialized per vertex layout, because vertex buffer layout is
//! pipeline state.
//!
//! ## Bias
//!
//! Two bias stages, both explicit:
//!
//! * the rasterizer's slope-scaled bias ([`SHADOW_DEPTH_BIAS_SLOPE`] /
//!   [`SHADOW_DEPTH_BIAS_CONSTANT`]) widens the depth of every caster
//!   primitive in light space;
//! * the composite's normal-offset + slope-scaled bias
//!   ([`super::composite`]) biases the receiver before the compare.
//!
//! Neither is a substitute for the other: rasterizer bias alone leaves acne on
//! receivers nearly parallel to the light, and receiver bias alone cannot fix
//! casters that are thinner than one depth unit at the cascade's texel scale.
//!
//! ## Casters are never back-face culled
//!
//! `cull_mode` is `None` on purpose. Front-face culling is the classic trick
//! for closed solids, but the design authority requires thin walls and
//! single-sided receivers to shadow correctly (§7), and a culled back face on a
//! thin wall leaks light straight through it. The cost is paid in bias instead.

use alloc::string::String;
use alloc::vec::Vec;

use prism_render_architecture::gpu_scene::GeometryHandle;
use prism_render_driver::{
    BindGroupDescriptor, BindGroupEntry, BindGroupId, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindGroupLayoutId, BindingResource, BindingType, BufferBindingType,
    BufferDescriptor, BufferId, BufferUsages, CompareFunction, DepthBiasState, DepthStencilState,
    MultisampleState, PipelineLayoutDescriptor, PipelineLayoutId, PrimitiveState,
    PrimitiveTopology, RenderDevice, RenderPipelineDescriptor, RenderPipelineId, RenderQueue,
    ShaderModuleDescriptor, ShaderModuleId, ShaderStages, StencilState, TextureFormat,
    VertexBufferLayout, VertexState,
};

use crate::draw::MeshRecorder;
use crate::mesh_draw::mesh_draw;
use crate::queue::{PhaseItem, RenderQueues};
use crate::scene::SceneRegistry;
use crate::sets::RenderPhase;
use crate::shadow::composite::{ShadowFramePlan, SHADOW_MATRIX_COUNT};

/// The caster WGSL, compiled once per device generation.
pub const SHADOW_CASTER_WGSL: &str = include_str!("../shaders/shadow_caster.wgsl");

/// The caster's vertex entry point.
pub const SHADOW_CASTER_VERTEX_ENTRY: &str = "vs_main";
/// The caster's no-color fragment entry point.
pub const SHADOW_CASTER_FRAGMENT_ENTRY: &str = "fs_main";

/// Bytes of one cascade's `view_proj` in the caster's uniform buffer.
pub const SHADOW_CASTER_VIEW_BYTES: u64 = 64;

/// Stride between cascade view matrices in the caster's uniform buffer.
///
/// 256 is WebGPU's guaranteed minimum `min_uniform_buffer_offset_alignment`, so
/// a dynamic offset of `layer * 256` is valid on every conforming adapter
/// without querying the limit.
pub const SHADOW_CASTER_UNIFORM_ALIGN: u32 = 256;

/// The caster's rasterizer depth-bias constant, in depth units.
pub const SHADOW_DEPTH_BIAS_CONSTANT: i32 = 2;

/// The caster's rasterizer slope-scaled depth bias.
pub const SHADOW_DEPTH_BIAS_SLOPE: f32 = 2.0;

/// The caster depth format. Matches [`super::map::shadow_texture_descriptor`].
pub const SHADOW_CASTER_DEPTH_FORMAT: TextureFormat = TextureFormat::Depth32Float;

/// Total bytes of the caster's cascade matrix buffer.
#[must_use]
pub const fn shadow_caster_buffer_bytes() -> u64 {
    SHADOW_MATRIX_COUNT as u64 * SHADOW_CASTER_UNIFORM_ALIGN as u64
}

/// How a queued geometry maps to the vertex layout the caster must specialize.
///
/// Implemented for [`SceneRegistry`] in production; tests substitute a map so
/// the recording logic is exercised without a scene.
pub trait ShadowCasterLayouts {
    /// The vertex layout and topology of `geometry`, or `None` when the
    /// registry has no such geometry (the caster then skips the item and says
    /// so).
    fn caster_layout(
        &self,
        geometry: GeometryHandle,
    ) -> Option<(&[VertexBufferLayout], PrimitiveTopology)>;
}

impl ShadowCasterLayouts for SceneRegistry {
    fn caster_layout(
        &self,
        geometry: GeometryHandle,
    ) -> Option<(&[VertexBufferLayout], PrimitiveTopology)> {
        let record = self.geometry(geometry)?;
        let class = self.mesh_class(record.vertex_buffer_class)?;
        Some((class.layout.as_slice(), class.topology))
    }
}

/// A vertex layout reduced to the state that actually specializes a pipeline.
///
/// Two meshes with the same layout share one caster pipeline; a different
/// stride, step mode, attribute format, offset, or shader location produces a
/// different pipeline, because all of those are pipeline state.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ShadowCasterLayoutKey {
    buffers: Vec<ShadowCasterBufferKey>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
struct ShadowCasterBufferKey {
    array_stride: u64,
    instance_step: bool,
    attributes: Vec<(u32, u64, u32)>,
}

/// Reduces a mesh vertex layout to its pipeline-specializing identity.
#[must_use]
pub fn caster_layout_key(layout: &[VertexBufferLayout]) -> ShadowCasterLayoutKey {
    ShadowCasterLayoutKey {
        buffers: layout
            .iter()
            .map(|buffer| ShadowCasterBufferKey {
                array_stride: buffer.array_stride,
                instance_step: matches!(
                    buffer.step_mode,
                    prism_render_driver::VertexStepMode::Instance
                ),
                attributes: buffer
                    .attributes
                    .iter()
                    .map(|attribute| (attribute.format as u32, attribute.offset, attribute.shader_location))
                    .collect(),
            })
            .collect(),
    }
}

/// The caster's group 0: a single dynamic-offset uniform view matrix.
///
/// One group serves every cascade; the dynamic offset selects the slice, so a
/// frame binds this group once and draws each cascade with a different offset.
#[must_use]
pub fn shadow_caster_bind_group_layout_descriptor() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: Some(String::from("prism.shadow.caster.views")),
        entries: alloc::vec![BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::VERTEX,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: Some(SHADOW_CASTER_VIEW_BYTES),
            },
            count: None,
        }],
    }
}

/// The depth-only caster pipeline state for one mesh layout.
///
/// `fragment` is `None` and the primitive writes no color target: the pass has
/// exactly one attachment, the cascade's depth layer.
#[must_use]
pub fn shadow_caster_pipeline_descriptor(
    module: ShaderModuleId,
    pipeline_layout: PipelineLayoutId,
    layout: &[VertexBufferLayout],
    topology: PrimitiveTopology,
) -> RenderPipelineDescriptor {
    RenderPipelineDescriptor {
        label: Some(String::from("prism.shadow.caster")),
        layout: Some(pipeline_layout),
        vertex: VertexState {
            module,
            entry_point: SHADOW_CASTER_VERTEX_ENTRY.into(),
            buffers: layout.to_vec(),
        },
        primitive: PrimitiveState {
            topology,
            // Never cull: a thin wall's back face is the face that must occlude.
            cull_mode: None,
            ..PrimitiveState::default()
        },
        depth_stencil: Some(DepthStencilState {
            format: SHADOW_CASTER_DEPTH_FORMAT,
            depth_write_enabled: true,
            depth_compare: CompareFunction::LessEqual,
            stencil: StencilState::default(),
            bias: DepthBiasState {
                constant: SHADOW_DEPTH_BIAS_CONSTANT,
                slope_scale: SHADOW_DEPTH_BIAS_SLOPE,
                clamp: 0.0,
            },
        }),
        multisample: MultisampleState::default(),
        fragment: None,
    }
}

/// What one cascade's recording produced. Counts are exact: the recorder
/// counts the draw calls the geometry path actually issued.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShadowCasterStats {
    /// Items the queue offered to the caster.
    pub candidates: u32,
    /// Draw calls actually recorded.
    pub drawn: u32,
    /// Items skipped because the registry had no layout for the geometry.
    pub skipped_unknown_layout: u32,
    /// Items whose geometry ranges [`mesh_draw`] rejected as inconsistent.
    pub skipped_invalid_ranges: u32,
}

impl ShadowCasterStats {
    /// Whether every candidate was recorded without a skip.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.skipped_unknown_layout == 0 && self.skipped_invalid_ranges == 0
    }

    /// Stable one-line diagnostic.
    #[must_use]
    pub fn summary(&self) -> String {
        alloc::format!(
            "shadow casters candidates={} drawn={} skipped_unknown_layout={} skipped_invalid_ranges={}",
            self.candidates,
            self.drawn,
            self.skipped_unknown_layout,
            self.skipped_invalid_ranges
        )
    }
}

/// The caster's device resources: shader, group 0 layout, pipeline layout, the
/// per-cascade view matrices, and the layout-keyed pipeline cache.
///
/// Owned by the directional shadow state, created per device generation, and
/// rebuilt from scratch after device recovery — never a fixed-size global
/// singleton.
pub struct ShadowCasters {
    generation: u64,
    module: ShaderModuleId,
    bind_group_layout: BindGroupLayoutId,
    pipeline_layout: PipelineLayoutId,
    buffer: BufferId,
    bind_group: BindGroupId,
    pipelines: Vec<(ShadowCasterLayoutKey, PrimitiveTopology, RenderPipelineId)>,
}

impl ShadowCasters {
    /// Creates the caster resources for one device generation.
    #[must_use]
    pub fn create(device: &dyn RenderDevice, generation: u64) -> Self {
        let module = device.create_shader_module(&ShaderModuleDescriptor::wgsl(SHADOW_CASTER_WGSL));
        let bind_group_layout =
            device.create_bind_group_layout(&shadow_caster_bind_group_layout_descriptor());
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some(String::from("prism.shadow.caster")),
            bind_group_layouts: alloc::vec![bind_group_layout],
            push_constant_ranges: Vec::new(),
        });
        let buffer = device.create_buffer(&BufferDescriptor {
            label: Some(String::from("prism.shadow.caster.views")),
            size: shadow_caster_buffer_bytes(),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some(String::from("prism.shadow.caster.views")),
            layout: Some(bind_group_layout),
            entries: alloc::vec![BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer {
                    buffer,
                    offset: 0,
                    size: Some(SHADOW_CASTER_VIEW_BYTES),
                },
            }],
        });
        Self {
            generation,
            module,
            bind_group_layout,
            pipeline_layout,
            buffer,
            bind_group,
            pipelines: Vec::new(),
        }
    }

    /// The device generation these resources belong to.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The dynamic offset of one cascade's view matrix.
    ///
    /// # Panics
    ///
    /// Panics when `layer` is past the shadow matrix array: the composite's
    /// layer arithmetic and the caster's must agree, and a silent clamp would
    /// render one cascade's depth into another cascade's slot.
    #[must_use]
    pub fn dynamic_offset(&self, layer: u32) -> u32 {
        assert!(
            layer < SHADOW_MATRIX_COUNT as u32,
            "shadow caster layer {layer} exceeds {} cascade slots",
            SHADOW_MATRIX_COUNT
        );
        layer * SHADOW_CASTER_UNIFORM_ALIGN
    }

    /// The cascade view bind group (group 0 for the caster pipeline).
    #[must_use]
    pub fn bind_group(&self) -> BindGroupId {
        self.bind_group
    }

    /// The caster pipeline for `layout`/`topology`, compiled on first use.
    pub fn pipeline(
        &mut self,
        device: &dyn RenderDevice,
        layout: &[VertexBufferLayout],
        topology: PrimitiveTopology,
    ) -> RenderPipelineId {
        let key = caster_layout_key(layout);
        if let Some((_, _, pipeline)) = self
            .pipelines
            .iter()
            .find(|(existing, existing_topology, _)| {
                *existing == key && *existing_topology == topology
            })
        {
            return *pipeline;
        }
        let descriptor =
            shadow_caster_pipeline_descriptor(self.module, self.pipeline_layout, layout, topology);
        let pipeline = device.create_render_pipeline(&descriptor);
        self.pipelines.push((key, topology, pipeline));
        pipeline
    }

    /// How many distinct layouts have been specialized.
    #[must_use]
    pub fn specialized_layouts(&self) -> usize {
        self.pipelines.len()
    }

    /// Uploads every cascade's `view_proj` into its own slice.
    ///
    /// Inactive layers are written as identity so a stale matrix can never be
    /// sampled: the composite reads `enabled` first, but a wrong matrix in a
    /// disabled slot would still be a silent data race waiting to become a
    /// visible artifact.
    pub fn upload(&self, queue: &dyn RenderQueue, plan: &ShadowFramePlan) {
        let stride = SHADOW_CASTER_UNIFORM_ALIGN as usize;
        let mut staging = Vec::with_capacity(shadow_caster_buffer_bytes() as usize);
        for layer in 0..SHADOW_MATRIX_COUNT {
            let start = layer * 16;
            let matrix: [f32; 16] = plan.matrices[start..start + 16]
                .try_into()
                .expect("shadow matrix slice is exactly one matrix");
            for value in matrix {
                staging.extend_from_slice(&value.to_ne_bytes());
            }
            staging.resize((layer + 1) * stride, 0);
        }
        queue.write_buffer(self.buffer, 0, &staging);
    }

    /// Rebuilds after device recovery.
    ///
    /// A no-op when the generation is unchanged; otherwise every device object
    /// is recreated and the pipeline cache is dropped, because pipelines are
    /// device objects.
    pub fn recover(&mut self, device: &dyn RenderDevice, generation: u64) {
        if generation == self.generation {
            return;
        }
        self.release(device);
        *self = Self::create(device, generation);
    }

    /// Releases every device object.
    pub fn release(&self, device: &dyn RenderDevice) {
        for (_, _, pipeline) in &self.pipelines {
            device.destroy_render_pipeline(*pipeline);
        }
        device.destroy_bind_group(self.bind_group);
        device.destroy_buffer(self.buffer);
        device.destroy_pipeline_layout(self.pipeline_layout);
        device.destroy_bind_group_layout(self.bind_group_layout);
        device.destroy_shader_module(self.module);
    }
}

/// Records one cascade's casters into `ctx`, which must already target the
/// cascade's depth layer view.
///
/// The caller owns the pass; this function owns the draw selection. The group 0
/// bind is the cascade's view matrix slice. Items whose geometry the registry
/// cannot resolve are counted and skipped rather than drawn with a guessed
/// layout — a guessed layout either fails pipeline validation or, worse,
/// silently reads the wrong offsets.
pub fn record_shadow_casters(
    ctx: &mut dyn MeshRecorder,
    queues: &RenderQueues,
    phase: RenderPhase,
    layouts: &dyn ShadowCasterLayouts,
    casters: &mut ShadowCasters,
    device: &dyn RenderDevice,
    layer: u32,
) -> ShadowCasterStats {
    let batch = batch_shadow_casters(device, queues, phase, layouts, casters, layer);
    record_shadow_caster_batch(ctx, &batch);
    batch.stats
}

/// One caster item with its depth-only pipeline already specialized.
///
/// Splitting selection from recording lets the frame graph resolve everything
/// that needs a device or a scene registry while it *builds* the pass, then
/// hand the recorder an owned batch. The graph requires its pass closures to be
/// `'static`, so they cannot hold `&dyn RenderDevice` or `&SceneRegistry`.
#[derive(Clone)]
pub struct ShadowCasterDraw {
    /// The queue item, with `pipeline` already replaced by the caster pipeline.
    pub item: PhaseItem,
}

/// A cascade layer's caster draws, resolved at graph-build time.
#[derive(Clone, Default)]
pub struct ShadowCasterBatch {
    bind_group: Option<BindGroupId>,
    dynamic_offset: u32,
    draws: Vec<ShadowCasterDraw>,
    stats: ShadowCasterStats,
}

impl ShadowCasterBatch {
    /// What selecting this layer found.
    #[must_use]
    pub const fn stats(&self) -> ShadowCasterStats {
        self.stats
    }

    /// Whether this layer has any draw to record.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.draws.is_empty()
    }
}

/// Selects and specializes one cascade layer's caster draws without recording.
///
/// Same rules as [`record_shadow_casters`]: unknown layouts and inconsistent
/// geometry ranges are counted, never silently drawn. Selecting during graph
/// construction is what makes the recorder closure `'static`.
pub fn batch_shadow_casters(
    device: &dyn RenderDevice,
    queues: &RenderQueues,
    phase: RenderPhase,
    layouts: &dyn ShadowCasterLayouts,
    casters: &mut ShadowCasters,
    layer: u32,
) -> ShadowCasterBatch {
    let mut batch = ShadowCasterBatch {
        bind_group: Some(casters.bind_group()),
        dynamic_offset: casters.dynamic_offset(layer),
        draws: Vec::new(),
        stats: ShadowCasterStats::default(),
    };
    let items: Vec<PhaseItem> = queues.phase(phase).to_vec();
    for item in items {
        batch.stats.candidates += 1;
        let Some((layout, topology)) = layouts.caster_layout(item.geometry) else {
            batch.stats.skipped_unknown_layout += 1;
            continue;
        };
        let pipeline = casters.pipeline(device, layout, topology);
        if !crate::mesh_draw::ranges_are_valid(&item, item.indirect.is_some()) {
            batch.stats.skipped_invalid_ranges += 1;
            continue;
        }
        let mut caster_item = item;
        caster_item.pipeline = pipeline;
        batch.draws.push(ShadowCasterDraw { item: caster_item });
    }
    batch.stats.drawn = batch.draws.len() as u32;
    batch
}

/// Records a batch produced by [`batch_shadow_casters`].
///
/// # Panics
///
/// Panics when the batch was built from a [`ShadowCasters`] whose bind group is
/// gone; that is a programming error, not a frame condition.
pub fn record_shadow_caster_batch(ctx: &mut dyn MeshRecorder, batch: &ShadowCasterBatch) -> u32 {
    let Some(bind_group) = batch.bind_group else {
        return 0;
    };
    if batch.draws.is_empty() {
        return 0;
    }
    ctx.set_render_bind_group(0, bind_group, alloc::vec![batch.dynamic_offset]);
    let mut counter = CountingRecorder {
        inner: ctx,
        draws: 0,
    };
    for draw in &batch.draws {
        mesh_draw(&draw.item, &mut counter);
    }
    counter.draws
}

/// Forwards recording to the wrapped recorder while counting the draw calls the
/// geometry path actually issued.
struct CountingRecorder<'a> {
    inner: &'a mut dyn MeshRecorder,
    draws: u32,
}

impl MeshRecorder for CountingRecorder<'_> {
    fn set_pipeline(&mut self, pipeline: RenderPipelineId) {
        self.inner.set_pipeline(pipeline);
    }

    fn set_render_bind_group(
        &mut self,
        index: u32,
        bind_group: BindGroupId,
        dynamic_offsets: Vec<u32>,
    ) {
        self.inner
            .set_render_bind_group(index, bind_group, dynamic_offsets);
    }

    fn set_vertex_buffer(
        &mut self,
        slot: u32,
        buffer: BufferId,
        offset: u64,
        size: Option<core::num::NonZeroU64>,
    ) {
        self.inner.set_vertex_buffer(slot, buffer, offset, size);
    }

    fn set_index_buffer(
        &mut self,
        buffer: BufferId,
        format: prism_render_driver::IndexFormat,
        offset: u64,
        size: Option<core::num::NonZeroU64>,
    ) {
        self.inner.set_index_buffer(buffer, format, offset, size);
    }

    fn draw(&mut self, vertices: core::ops::Range<u32>, instances: core::ops::Range<u32>) {
        self.draws += 1;
        self.inner.draw(vertices, instances);
    }

    fn draw_indexed(
        &mut self,
        indices: core::ops::Range<u32>,
        base_vertex: i32,
        instances: core::ops::Range<u32>,
    ) {
        self.draws += 1;
        self.inner.draw_indexed(indices, base_vertex, instances);
    }

    // The caster draws direct element ranges only, but forwarding keeps the
    // wrapper honest if the geometry path ever gains an indirect variant.
    fn draw_indexed_indirect(&mut self, args: prism_render_graph::BufferHandle, offset: u64) {
        self.draws += 1;
        self.inner.draw_indexed_indirect(args, offset);
    }

    fn multi_draw_indirect(
        &mut self,
        args: prism_render_graph::BufferHandle,
        offset: u64,
        count: u32,
        stride: u32,
    ) {
        self.draws += count;
        self.inner.multi_draw_indirect(args, offset, count, stride);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::canonical::MESH_UNBOUND;
    use prism_render_driver::{DeviceDescriptor, IndexFormat, Instance};
    use prism_render_driver_null::NullInstance;

    fn device() -> (prism_render_driver_null::NullDevice, prism_render_driver_null::NullQueue) {
        let instance = NullInstance::new();
        let adapter = instance
            .enumerate_adapters()
            .into_iter()
            .next()
            .expect("null backend has an adapter");
        instance
            .create_device(&adapter, &DeviceDescriptor::default())
            .expect("null backend creates a device")
    }

    fn layout(stride: u64, location: u32) -> VertexBufferLayout {
        use prism_render_driver::VertexFormat;
        use prism_render_driver::VertexStepMode;
        VertexBufferLayout {
            array_stride: stride,
            step_mode: VertexStepMode::Vertex,
            attributes: alloc::vec![prism_render_driver::VertexAttribute {
                format: VertexFormat::Float32x3,
                offset: 0,
                shader_location: location,
            }],
        }
    }

    fn item(pipeline: RenderPipelineId, geometry: GeometryHandle, indexed: bool) -> PhaseItem {
        PhaseItem {
            pipeline,
            draw: MESH_UNBOUND,
            geometry,
            vertices: alloc::vec![BufferId::from_parts(1, 1)],
            vertex_sizes: alloc::vec![96],
            indices: indexed.then(|| (BufferId::from_parts(2, 1), IndexFormat::Uint32)),
            index_size: indexed.then_some(48),
            first: 0,
            count: 3,
            base_vertex: 0,
            indirect: None,
            lod_level: 0,
            material: GeometryHandle::new(1, 1),
            scene: GeometryHandle::new(1, 1),
            order: 0,
        }
    }

    struct MapLayouts(Vec<(GeometryHandle, Vec<VertexBufferLayout>, PrimitiveTopology)>);

    impl ShadowCasterLayouts for MapLayouts {
        fn caster_layout(
            &self,
            geometry: GeometryHandle,
        ) -> Option<(&[VertexBufferLayout], PrimitiveTopology)> {
            self.0
                .iter()
                .find(|(handle, _, _)| *handle == geometry)
                .map(|(_, layout, topology)| (layout.as_slice(), *topology))
        }
    }

    #[derive(Default)]
    struct CapturingRecorder {
        pipelines: Vec<RenderPipelineId>,
        groups: Vec<(u32, BindGroupId, Vec<u32>)>,
        draws: u32,
    }

    impl MeshRecorder for CapturingRecorder {
        fn set_pipeline(&mut self, pipeline: RenderPipelineId) {
            self.pipelines.push(pipeline);
        }

        fn set_render_bind_group(
            &mut self,
            index: u32,
            bind_group: BindGroupId,
            dynamic_offsets: Vec<u32>,
        ) {
            self.groups.push((index, bind_group, dynamic_offsets));
        }

        fn set_vertex_buffer(
            &mut self,
            _slot: u32,
            _buffer: BufferId,
            _offset: u64,
            _size: Option<core::num::NonZeroU64>,
        ) {
        }

        fn set_index_buffer(
            &mut self,
            _buffer: BufferId,
            _format: IndexFormat,
            _offset: u64,
            _size: Option<core::num::NonZeroU64>,
        ) {
        }

        fn draw(&mut self, _vertices: core::ops::Range<u32>, _instances: core::ops::Range<u32>) {
            self.draws += 1;
        }

        fn draw_indexed(
            &mut self,
            _indices: core::ops::Range<u32>,
            _base_vertex: i32,
            _instances: core::ops::Range<u32>,
        ) {
            self.draws += 1;
        }

        fn draw_indexed_indirect(&mut self, _args: prism_render_graph::BufferHandle, _offset: u64) {
            self.draws += 1;
        }

        fn multi_draw_indirect(
            &mut self,
            _args: prism_render_graph::BufferHandle,
            _offset: u64,
            count: u32,
            _stride: u32,
        ) {
            self.draws += count;
        }
    }

    #[test]
    fn pipeline_descriptor_is_depth_only_with_slope_scaled_bias() {
        let (device, _queue) = device();
        let casters = ShadowCasters::create(&device, 1);
        let mesh_layout = layout(32, 0);
        let descriptor = shadow_caster_pipeline_descriptor(
            casters.module,
            casters.pipeline_layout,
            core::slice::from_ref(&mesh_layout),
            PrimitiveTopology::TriangleList,
        );
        assert_eq!(descriptor.vertex.entry_point, SHADOW_CASTER_VERTEX_ENTRY);
        assert_eq!(descriptor.vertex.buffers.len(), 1);
        assert_eq!(descriptor.vertex.buffers[0], mesh_layout);
        assert!(
            descriptor.fragment.is_none(),
            "the caster writes no color attachment"
        );
        assert_eq!(descriptor.color_target_count(), 0);
        assert_eq!(descriptor.primitive.topology, PrimitiveTopology::TriangleList);
        assert!(
            descriptor.primitive.cull_mode.is_none(),
            "thin walls must occlude from either face"
        );
        let depth = descriptor.depth_stencil.expect("caster has depth state");
        assert_eq!(depth.format, TextureFormat::Depth32Float);
        assert!(depth.depth_write_enabled);
        assert_eq!(depth.depth_compare, CompareFunction::LessEqual);
        assert_eq!(depth.bias.constant, SHADOW_DEPTH_BIAS_CONSTANT);
        assert_eq!(depth.bias.slope_scale, SHADOW_DEPTH_BIAS_SLOPE);
        assert_eq!(descriptor.multisample.count, 1);
        assert!(descriptor.is_valid());
    }

    #[test]
    fn bind_group_layout_declares_one_dynamic_uniform_slice() {
        let descriptor = shadow_caster_bind_group_layout_descriptor();
        assert_eq!(descriptor.entries.len(), 1);
        let entry = descriptor.entries[0];
        assert_eq!(entry.binding, 0);
        assert_eq!(entry.visibility, ShaderStages::VERTEX);
        match entry.ty {
            BindingType::Buffer {
                ty,
                has_dynamic_offset,
                min_binding_size,
            } => {
                assert_eq!(ty, BufferBindingType::Uniform);
                assert!(
                    has_dynamic_offset,
                    "one group serves every cascade by dynamic offset"
                );
                assert_eq!(min_binding_size, Some(64));
            }
            other => panic!("expected a uniform buffer, got {other:?}"),
        }
    }

    #[test]
    fn dynamic_offsets_cover_every_cascade_without_overlap() {
        let (device, _queue) = device();
        let casters = ShadowCasters::create(&device, 1);
        let mut previous = 0;
        for layer in 0..SHADOW_MATRIX_COUNT as u32 {
            let offset = casters.dynamic_offset(layer);
            assert_eq!(offset, layer * SHADOW_CASTER_UNIFORM_ALIGN);
            assert_eq!(offset % 256, 0, "dynamic offsets must be 256-aligned");
            assert!(offset >= previous);
            previous = offset;
            assert!(
                u64::from(offset) + SHADOW_CASTER_VIEW_BYTES <= shadow_caster_buffer_bytes(),
                "cascade {layer} must fit inside the matrix buffer"
            );
        }
    }

    #[test]
    fn out_of_range_layers_are_a_hard_error() {
        let (device, _queue) = device();
        let casters = ShadowCasters::create(&device, 1);
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            casters.dynamic_offset(SHADOW_MATRIX_COUNT as u32)
        }));
        assert!(panic.is_err(), "a layer past the array must not be clamped");
    }

    #[test]
    fn every_resolvable_caster_draws_through_the_caster_pipeline() {
        let (device, _queue) = device();
        let mut casters = ShadowCasters::create(&device, 1);
        let material_pipeline = RenderPipelineId::from_parts(9, 1);
        let known = GeometryHandle::new(4, 3);
        let unknown = GeometryHandle::new(5, 3);
        let mesh_layout = layout(32, 0);
        let layouts = MapLayouts(alloc::vec![(
            known,
            alloc::vec![mesh_layout.clone()],
            PrimitiveTopology::TriangleList
        )]);
        let mut queues = RenderQueues::new();
        queues.push(RenderPhase::Opaque, item(material_pipeline, known, true));
        queues.push(RenderPhase::Opaque, item(material_pipeline, unknown, true));
        queues.push(RenderPhase::Opaque, item(material_pipeline, known, false));
        let mut recorder = CapturingRecorder::default();
        let stats = record_shadow_casters(
            &mut recorder,
            &queues,
            RenderPhase::Opaque,
            &layouts,
            &mut casters,
            &device,
            2,
        );
        assert_eq!(stats.candidates, 3);
        assert_eq!(stats.drawn, 2, "two items have a resolvable layout");
        assert_eq!(stats.skipped_unknown_layout, 1);
        assert_eq!(stats.skipped_invalid_ranges, 0);
        assert_eq!(recorder.draws, 2);
        assert_eq!(recorder.pipelines.len(), 2);
        assert!(
            recorder
                .pipelines
                .iter()
                .all(|pipeline| *pipeline != material_pipeline),
            "the material pipeline must be substituted, never bound"
        );
        assert_eq!(recorder.groups.len(), 1, "group 0 is bound once per cascade");
        assert_eq!(recorder.groups[0].0, 0);
        assert_eq!(recorder.groups[0].2, alloc::vec![2 * SHADOW_CASTER_UNIFORM_ALIGN]);
        assert_eq!(casters.specialized_layouts(), 1);
        assert!(!stats.is_complete(), "the skipped item is reported, not hidden");
        assert!(stats.summary().contains("skipped_unknown_layout=1"));
    }

    #[test]
    fn inconsistent_geometry_ranges_are_counted_not_drawn() {
        let (device, _queue) = device();
        let mut casters = ShadowCasters::create(&device, 1);
        let known = GeometryHandle::new(7, 1);
        let mesh_layout = layout(32, 0);
        let layouts = MapLayouts(alloc::vec![(
            known,
            alloc::vec![mesh_layout],
            PrimitiveTopology::TriangleList
        )]);
        let mut broken = item(RenderPipelineId::from_parts(1, 1), known, true);
        broken.vertex_sizes = alloc::vec![96, 32];
        let mut queues = RenderQueues::new();
        queues.push(RenderPhase::Opaque, broken);
        let mut recorder = CapturingRecorder::default();
        let stats = record_shadow_casters(
            &mut recorder,
            &queues,
            RenderPhase::Opaque,
            &layouts,
            &mut casters,
            &device,
            0,
        );
        assert_eq!(stats.candidates, 1);
        assert_eq!(stats.drawn, 0);
        assert_eq!(stats.skipped_invalid_ranges, 1);
        assert_eq!(recorder.draws, 0);
    }

    #[test]
    fn distinct_layouts_specialize_distinct_pipelines_and_share_within_a_layout() {
        let (device, _queue) = device();
        let mut casters = ShadowCasters::create(&device, 1);
        let a = layout(32, 0);
        let b = layout(48, 0);
        let first = casters.pipeline(&device, core::slice::from_ref(&a), PrimitiveTopology::TriangleList);
        let again = casters.pipeline(&device, core::slice::from_ref(&a), PrimitiveTopology::TriangleList);
        let other = casters.pipeline(&device, core::slice::from_ref(&b), PrimitiveTopology::TriangleList);
        assert_eq!(first, again, "one pipeline per layout");
        assert_ne!(first, other, "a different stride is a different pipeline");
        assert_eq!(casters.specialized_layouts(), 2);
    }

    #[test]
    fn layout_keys_ignore_what_pipeline_state_ignores() {
        let a = layout(32, 0);
        let b = layout(32, 0);
        assert_eq!(caster_layout_key(core::slice::from_ref(&a)), caster_layout_key(core::slice::from_ref(&b)));
        let mut moved = layout(32, 0);
        moved.attributes[0].shader_location = 1;
        assert_ne!(caster_layout_key(core::slice::from_ref(&a)), caster_layout_key(core::slice::from_ref(&moved)));
    }

    #[test]
    fn wgsl_declares_a_position_only_caster() {
        assert!(SHADOW_CASTER_WGSL.contains("@group(0) @binding(0) var<uniform> caster_view"));
        assert!(SHADOW_CASTER_WGSL.contains("@location(0) position: vec3<f32>"));
        assert!(SHADOW_CASTER_WGSL.contains(SHADOW_CASTER_VERTEX_ENTRY));
        assert!(SHADOW_CASTER_WGSL.contains(SHADOW_CASTER_FRAGMENT_ENTRY));
        assert!(
            !SHADOW_CASTER_WGSL.contains("return 0.0"),
            "a caster writes depth, it never fakes visibility"
        );
    }

    #[test]
    fn recovery_rebuilds_everything_on_a_new_generation() {
        let (device, _queue) = device();
        let mut casters = ShadowCasters::create(&device, 3);
        let mesh_layout = layout(32, 0);
        let before = casters.pipeline(&device, &[mesh_layout.clone()], PrimitiveTopology::TriangleList);
        let bind_group = casters.bind_group();
        casters.recover(&device, 3);
        assert_eq!(casters.bind_group(), bind_group, "same generation is a no-op");
        assert_eq!(casters.specialized_layouts(), 1);
        casters.recover(&device, 4);
        assert_eq!(casters.generation(), 4);
        assert_eq!(
            casters.specialized_layouts(),
            0,
            "pipelines are device objects and cannot survive recovery"
        );
        assert_ne!(casters.bind_group(), bind_group);
        let after = casters.pipeline(&device, &[mesh_layout], PrimitiveTopology::TriangleList);
        assert_ne!(after, before);
    }
}
