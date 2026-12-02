//! Draw functions and the recording context they record into.
//!
//! Bevy's render phases reference a `DrawFunctionId` into a per-phase
//! `DrawFunctions` registry; the draw command then records real GPU work. Prism
//! keeps that shape, but decouples the queue layer from the frame graph: a draw
//! function records into the object-safe [`MeshRecorder`] trait, which the graph
//! implements for its pass recorder ([`prism_render_graph::ExecuteContext`]) and
//! a test implements for any scratch type.
//!
//! A trait object (rather than a generic `C`) is deliberate: a pass hands out a
//! fresh `ExecuteContext<'_>` per call, so a draw function must be callable for
//! any lifetime — exactly what `&mut dyn MeshRecorder` gives and a monomorphic
//! `DrawFunctions<ExecuteContext<'a>>` cannot.

use alloc::vec::Vec;
use core::num::NonZeroU64;
use core::ops::Range;

use prism_render_driver::{BindGroupId, BufferId, IndexFormat, RenderPipelineId, TextureViewId};

use crate::queue::PhaseItem;

/// The draw functions the render spine registers, at stable ids.
///
/// A queue stage needs to name a draw when it queues an item ("draw this mesh
/// directly"), and the phase stage needs the same function to record it. Pinning
/// the ids means the queue can name one without reaching into the registry's
/// insertion order.
pub mod canonical {
    use alloc::vec::Vec;

    use super::{
        BindGroupBindingId, DrawFunctionId, DrawFunctions, RenderBindGroupBindingContract,
    };

    /// Binds a mesh's geometry and draws its element range.
    pub const MESH: DrawFunctionId = DrawFunctionId(0);
    /// Binds a mesh's geometry and issues one multi-draw over its indirect
    /// argument range (the GPU-driven bin path).
    pub const MESH_BIN: DrawFunctionId = DrawFunctionId(1);
    /// Binds a mesh's geometry and draws it without the canonical surface
    /// material group. This is reserved for custom providers whose pipeline
    /// layout deliberately has no group-0 material contract.
    pub const MESH_UNBOUND: DrawFunctionId = DrawFunctionId(2);
    /// Canonical surface producer with bounded pre-discard VT demand at group 2.
    pub const MESH_MASKED_FEEDBACK: DrawFunctionId = DrawFunctionId(3);

    /// The stable logical identity of the default surface material group.
    pub const SURFACE_MATERIAL: BindGroupBindingId = BindGroupBindingId(0);
    /// The shader group occupied by the default surface material contract.
    pub const SURFACE_GROUP: u32 = 0;

    /// The registry the spine installs: every canonical draw function present at
    /// its id, in order.
    #[must_use]
    pub fn registry() -> DrawFunctions {
        let mut functions = DrawFunctions::new();
        registered(&mut functions);
        functions
    }

    /// Registers the canonical draw functions, in id order.
    pub fn registered(functions: &mut DrawFunctions) {
        let ids: Vec<DrawFunctionId> = Vec::from([
            functions.register_with_bind_groups_and_dynamic_contract(
                super::super::mesh_draw,
                Vec::new(),
                vec![
                    RenderBindGroupBindingContract {
                        identity: SURFACE_MATERIAL,
                        index: SURFACE_GROUP,
                    },
                    RenderBindGroupBindingContract {
                        identity: BindGroupBindingId(1),
                        index: 1,
                    },
                ],
            ),
            functions.register(super::super::mesh_bin_draw),
            functions.register(super::super::mesh_draw),
            functions.register_with_bind_groups_and_dynamic_contract(
                super::super::mesh_draw,
                Vec::new(),
                (0..3)
                    .map(|index| RenderBindGroupBindingContract {
                        identity: BindGroupBindingId(index),
                        index,
                    })
                    .collect(),
            ),
        ]);
        debug_assert_eq!(
            ids.as_slice(),
            [MESH, MESH_BIN, MESH_UNBOUND, MESH_MASKED_FEEDBACK],
            "the canonical ids are stable"
        );
    }
}

/// The render commands a mesh draw function records.
///
/// Implemented for the frame graph's pass recorder; a minimal surface keeps the
/// queue layer independent of the graph's internals and lets a test capture the
/// exact command sequence.
pub trait MeshRecorder {
    /// Binds the active render pipeline.
    fn set_pipeline(&mut self, pipeline: RenderPipelineId);
    /// Binds a render bind group at `index`.
    ///
    /// The default is an explicit failure rather than a no-op: a recorder that
    /// accepts a bind-group-aware draw must implement this operation, otherwise
    /// the draw would silently execute with an incomplete shader state.
    fn set_render_bind_group(
        &mut self,
        _index: u32,
        _bind_group: BindGroupId,
        _dynamic_offsets: Vec<u32>,
    ) {
        panic!("MeshRecorder must implement render bind-group recording");
    }
    /// Binds a vertex buffer at `slot`.
    fn set_vertex_buffer(
        &mut self,
        slot: u32,
        buffer: BufferId,
        offset: u64,
        size: Option<NonZeroU64>,
    );
    /// Binds an index buffer.
    fn set_index_buffer(
        &mut self,
        buffer: BufferId,
        format: IndexFormat,
        offset: u64,
        size: Option<NonZeroU64>,
    );
    /// Records a non-indexed draw.
    fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>);
    /// Records an indexed draw.
    fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>);
    /// Records one non-indexed 16-byte indirect argument record. Recorders
    /// accepting resident streams must implement it; never fall back to the
    /// indexed (20-byte) ABI or a CPU element count.
    fn draw_indirect(&mut self, _args: prism_render_graph::BufferHandle, _offset: u64) {
        panic!("MeshRecorder must implement non-indexed indirect recording");
    }
    /// Records a single indexed indirect draw from a declared argument buffer.
    fn draw_indexed_indirect(&mut self, args: prism_render_graph::BufferHandle, offset: u64);
    /// Records `count` packed indexed indirect draws from a declared argument
    /// array (the GPU-driven bin path).
    fn multi_draw_indirect(
        &mut self,
        args: prism_render_graph::BufferHandle,
        offset: u64,
        count: u32,
        stride: u32,
    );
}

/// The logical identity of one render bind-group contract.
///
/// The identity is carried by the existing [`DrawFunctionId`] in a
/// [`PhaseItem`] or [`crate::DrawRequest`]. A draw function registered with a
/// bind-group contract therefore cannot accidentally use a different binding
/// declaration while it is queued or recorded.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct BindGroupBindingId(pub u32);

/// The read access a mesh shader uses for one bound buffer.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RenderBindGroupBufferAccess {
    /// A uniform-buffer read.
    Uniform,
    /// A read-only storage-buffer read.
    Storage,
    /// Storage accesses including fragment writes; the graph must publish SSA writes.
    StorageReadWrite,
}

/// One physical buffer consumed by a render bind group.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RenderBindGroupBuffer {
    /// The physical buffer bound by the group.
    pub buffer: BufferId,
    /// The shader-visible access class of the binding.
    pub access: RenderBindGroupBufferAccess,
}

/// A complete render bind-group binding declaration.
///
/// Besides the driver bind-group handle, this carries the graph-visible
/// resources that the group reads. Bind-group objects are opaque to the frame
/// graph, so keeping this declaration beside the handle is what prevents a
/// recorded shader read from being absent from graph synchronization.
#[derive(Clone)]
pub struct RenderBindGroupBinding {
    /// Stable logical identity used by queue/debug tooling.
    pub identity: BindGroupBindingId,
    /// The shader `@group(index)` slot.
    pub index: u32,
    /// The driver bind-group object.
    pub bind_group: BindGroupId,
    /// Dynamic buffer offsets in bind-group layout order.
    pub dynamic_offsets: Vec<u32>,
    /// The buffers read by this group.
    pub buffers: Vec<RenderBindGroupBuffer>,
    /// Imported texture views sampled by this group.
    pub sampled_textures: Vec<TextureViewId>,
    /// External resource owners whose lifetime must cover each consuming graph.
    pub external_owners: Vec<alloc::sync::Arc<dyn core::any::Any + Send + Sync>>,
}

impl PartialEq for RenderBindGroupBinding {
    fn eq(&self, other: &Self) -> bool {
        self.identity == other.identity
            && self.index == other.index
            && self.bind_group == other.bind_group
            && self.dynamic_offsets == other.dynamic_offsets
            && self.buffers == other.buffers
            && self.sampled_textures == other.sampled_textures
            && self.external_owners.len() == other.external_owners.len()
            && self
                .external_owners
                .iter()
                .zip(&other.external_owners)
                .all(|(a, b)| alloc::sync::Arc::ptr_eq(a, b))
    }
}

impl Eq for RenderBindGroupBinding {}

impl core::fmt::Debug for RenderBindGroupBinding {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RenderBindGroupBinding")
            .field("identity", &self.identity)
            .field("index", &self.index)
            .field("bind_group", &self.bind_group)
            .field("dynamic_offsets", &self.dynamic_offsets)
            .field("buffers", &self.buffers)
            .field("sampled_textures", &self.sampled_textures)
            .field("external_owner_count", &self.external_owners.len())
            .finish()
    }
}

/// The identity and slot a per-item bind group is required to provide.
///
/// The physical bind group is intentionally absent here: it belongs to the
/// queued item, while this contract belongs to the draw function. Keeping the
/// two separate lets one pipeline contract be reused by many materials.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RenderBindGroupBindingContract {
    /// Stable logical identity expected from the queued item.
    pub identity: BindGroupBindingId,
    /// The shader `@group(index)` slot expected from the queued item.
    pub index: u32,
}

/// A registered draw function.
///
/// Behind an [`Arc`] (and `Send + Sync`) because two places need it: the phase
/// stage records through it while the queue stage may still be reading the
/// registry, and a pass closure outlives the borrow of the registry it came from,
/// so it captures owned clones rather than a reference.
type DrawFn = alloc::sync::Arc<dyn Fn(&PhaseItem, &mut dyn MeshRecorder) + Send + Sync>;

#[derive(Clone)]
struct RegisteredDrawFunction {
    function: DrawFn,
    bind_groups: Vec<RenderBindGroupBinding>,
    dynamic_bind_groups: Vec<RenderBindGroupBindingContract>,
}

/// A stable handle to a registered draw function.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct DrawFunctionId(pub u32);

/// A registry of draw functions keyed by [`DrawFunctionId`].
///
/// A render-world resource: the queue stage resolves the draw function for each
/// item, and the phase stage records through it, so both need the same registry.
/// Cloning it is cheap — the functions are shared, not copied — which is what
/// lets a pass own the ones it records with.
#[derive(Clone, Default, prism_ecs::prelude::Resource)]
pub struct DrawFunctions {
    functions: Vec<RegisteredDrawFunction>,
}

impl DrawFunctions {
    /// An empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            functions: Vec::new(),
        }
    }

    /// Registers `function` and returns its id.
    pub fn register(
        &mut self,
        function: impl Fn(&PhaseItem, &mut dyn MeshRecorder) + Send + Sync + 'static,
    ) -> DrawFunctionId {
        self.register_with_bind_groups(function, Vec::new())
    }

    /// Registers a draw function together with its explicit render binding
    /// contract.
    ///
    /// Bind-group slots and logical identities must be unique within one
    /// function. A duplicate would make the shader contract ambiguous, so it is
    /// rejected at registration instead of being resolved by order.
    pub fn register_with_bind_groups(
        &mut self,
        function: impl Fn(&PhaseItem, &mut dyn MeshRecorder) + Send + Sync + 'static,
        bind_groups: Vec<RenderBindGroupBinding>,
    ) -> DrawFunctionId {
        self.register_with_bind_groups_and_dynamic_contract(function, bind_groups, Vec::new())
    }

    /// Registers a draw function with static groups and required per-item
    /// groups.
    pub fn register_with_bind_groups_and_dynamic_contract(
        &mut self,
        function: impl Fn(&PhaseItem, &mut dyn MeshRecorder) + Send + Sync + 'static,
        bind_groups: Vec<RenderBindGroupBinding>,
        dynamic_bind_groups: Vec<RenderBindGroupBindingContract>,
    ) -> DrawFunctionId {
        assert_unique_bind_groups(&bind_groups);
        assert_unique_dynamic_contract(&bind_groups, &dynamic_bind_groups);
        let id = DrawFunctionId(self.functions.len() as u32);
        self.functions.push(RegisteredDrawFunction {
            function: alloc::sync::Arc::new(function),
            bind_groups,
            dynamic_bind_groups,
        });
        id
    }

    /// Registers the canonical forward mesh draw with explicit bind groups.
    ///
    /// The binding wrapper inserts groups immediately after the mesh draw sets
    /// its pipeline, preserving the command order required by a forward-lit
    /// render pipeline.
    pub fn register_mesh_with_bind_groups(
        &mut self,
        bind_groups: Vec<RenderBindGroupBinding>,
    ) -> DrawFunctionId {
        self.register_with_bind_groups(crate::mesh_draw::mesh_draw, bind_groups)
    }

    /// Replaces a registered function while preserving phase items' stable id.
    pub(crate) fn replace(
        &mut self,
        id: DrawFunctionId,
        function: impl Fn(&PhaseItem, &mut dyn MeshRecorder) + Send + Sync + 'static,
    ) {
        let bind_groups = core::mem::take(&mut self.functions[id.0 as usize].bind_groups);
        let dynamic_bind_groups =
            core::mem::take(&mut self.functions[id.0 as usize].dynamic_bind_groups);
        self.functions[id.0 as usize] = RegisteredDrawFunction {
            function: alloc::sync::Arc::new(function),
            bind_groups,
            dynamic_bind_groups,
        };
    }

    /// The number of registered draw functions.
    #[must_use]
    pub fn len(&self) -> usize {
        self.functions.len()
    }

    /// Whether no draw functions are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.functions.is_empty()
    }

    /// Records `item` by invoking the draw function `id`.
    ///
    /// A no-op for an unknown id, so a queue entry can never panic the frame.
    pub fn call(&self, id: DrawFunctionId, item: &PhaseItem, context: &mut dyn MeshRecorder) {
        if self.functions.get(id.0 as usize).is_some() {
            self.call_with_bindings(id, item, &[], context);
        }
    }

    /// Records `item` after resolving its static contract and dynamic groups.
    ///
    /// Static groups are emitted first, followed by the groups carried by the
    /// item. Dynamic bindings must exactly match the registered dynamic
    /// contract; unknown, duplicate, or missing bindings are hard errors.
    pub fn call_with_bindings(
        &self,
        id: DrawFunctionId,
        item: &PhaseItem,
        dynamic_bind_groups: &[RenderBindGroupBinding],
        context: &mut dyn MeshRecorder,
    ) {
        let registered = self
            .functions
            .get(id.0 as usize)
            .unwrap_or_else(|| panic!("unknown draw function {:?}", id));
        let ordered_dynamic_bind_groups =
            registered.ordered_dynamic_bind_groups(dynamic_bind_groups);
        if registered.bind_groups.is_empty() && ordered_dynamic_bind_groups.is_empty() {
            (registered.function)(item, context);
            return;
        }

        let mut recorder = BoundMeshRecorder {
            inner: context,
            static_bind_groups: &registered.bind_groups,
            dynamic_bind_groups: &ordered_dynamic_bind_groups,
            pipeline_bound: false,
        };
        (registered.function)(item, &mut recorder);
        assert!(
            recorder.pipeline_bound,
            "a bind-group-aware draw function must bind its pipeline"
        );
    }

    /// Returns the binding contract for a draw function, or an empty slice for
    /// an unknown ID.
    #[must_use]
    pub fn bind_groups(&self, id: DrawFunctionId) -> &[RenderBindGroupBinding] {
        self.functions
            .get(id.0 as usize)
            .map_or(&[], |registered| registered.bind_groups.as_slice())
    }

    /// Returns the first explicit binding identity for a draw function.
    ///
    /// Forward-lit mesh draws use one material/scene binding contract. The
    /// full [`bind_groups`](Self::bind_groups) view remains available for
    /// multi-group pipelines.
    #[must_use]
    pub fn bind_group_identity(&self, id: DrawFunctionId) -> Option<BindGroupBindingId> {
        self.bind_groups(id)
            .first()
            .map(|binding| binding.identity)
            .or_else(|| {
                self.dynamic_bind_group_contracts(id)
                    .first()
                    .map(|contract| contract.identity)
            })
    }

    /// Returns the required per-item binding contracts for a draw function.
    #[must_use]
    pub fn dynamic_bind_group_contracts(
        &self,
        id: DrawFunctionId,
    ) -> &[RenderBindGroupBindingContract] {
        self.functions
            .get(id.0 as usize)
            .map_or(&[], |registered| registered.dynamic_bind_groups.as_slice())
    }
}

impl RegisteredDrawFunction {
    fn ordered_dynamic_bind_groups(
        &self,
        dynamic_bind_groups: &[RenderBindGroupBinding],
    ) -> Vec<RenderBindGroupBinding> {
        assert_unique_bind_groups(dynamic_bind_groups);
        // Transform decoration may replace the canonical mesh function with a
        // generated recorder that still needs the same per-item group. Such a
        // recorder has no independent contract, so it inherits the queue-side
        // binding list verbatim; functions with an explicit contract continue
        // through the strict path below.
        if self.dynamic_bind_groups.is_empty() {
            for binding in dynamic_bind_groups {
                assert!(
                    self.bind_groups
                        .iter()
                        .all(|registered| registered.index != binding.index),
                    "static and queued render bind groups cannot share a slot"
                );
                assert!(
                    self.bind_groups
                        .iter()
                        .all(|registered| registered.identity != binding.identity),
                    "static and queued render bind groups cannot share an identity"
                );
            }
            return dynamic_bind_groups.to_vec();
        }
        assert_eq!(
            dynamic_bind_groups.len(),
            self.dynamic_bind_groups.len(),
            "draw item is missing required dynamic render bind groups"
        );
        for binding in dynamic_bind_groups {
            assert!(
                self.dynamic_bind_groups.iter().any(|contract| {
                    contract.identity == binding.identity && contract.index == binding.index
                }),
                "draw item contains an unknown dynamic render bind group"
            );
        }

        let mut ordered = Vec::with_capacity(self.dynamic_bind_groups.len());
        for contract in &self.dynamic_bind_groups {
            let binding = dynamic_bind_groups
                .iter()
                .find(|binding| {
                    binding.identity == contract.identity && binding.index == contract.index
                })
                .expect("validated dynamic render bind group contract")
                .clone();
            ordered.push(binding);
        }
        ordered
    }
}

fn assert_unique_bind_groups(bind_groups: &[RenderBindGroupBinding]) {
    for (index, binding) in bind_groups.iter().enumerate() {
        assert!(
            bind_groups[index + 1..]
                .iter()
                .all(|other| other.index != binding.index),
            "a draw function cannot register duplicate bind-group slots"
        );
        assert!(
            bind_groups[index + 1..]
                .iter()
                .all(|other| other.identity != binding.identity),
            "a draw function cannot register duplicate bind-group identities"
        );
    }
}

fn assert_unique_dynamic_contract(
    static_bind_groups: &[RenderBindGroupBinding],
    dynamic_bind_groups: &[RenderBindGroupBindingContract],
) {
    for (index, contract) in dynamic_bind_groups.iter().enumerate() {
        assert!(
            dynamic_bind_groups[index + 1..]
                .iter()
                .all(|other| other.index != contract.index),
            "a draw function cannot require duplicate dynamic bind-group slots"
        );
        assert!(
            dynamic_bind_groups[index + 1..]
                .iter()
                .all(|other| other.identity != contract.identity),
            "a draw function cannot require duplicate dynamic bind-group identities"
        );
        assert!(
            static_bind_groups
                .iter()
                .all(|binding| binding.index != contract.index),
            "a dynamic bind-group slot cannot overlap a static bind-group slot"
        );
        assert!(
            static_bind_groups
                .iter()
                .all(|binding| binding.identity != contract.identity),
            "a dynamic bind-group identity cannot overlap a static bind-group identity"
        );
    }
}

struct BoundMeshRecorder<'a> {
    inner: &'a mut dyn MeshRecorder,
    static_bind_groups: &'a [RenderBindGroupBinding],
    dynamic_bind_groups: &'a [RenderBindGroupBinding],
    pipeline_bound: bool,
}

impl MeshRecorder for BoundMeshRecorder<'_> {
    fn set_pipeline(&mut self, pipeline: RenderPipelineId) {
        self.inner.set_pipeline(pipeline);
        if !self.pipeline_bound {
            for binding in self
                .static_bind_groups
                .iter()
                .chain(self.dynamic_bind_groups)
            {
                self.inner.set_render_bind_group(
                    binding.index,
                    binding.bind_group,
                    binding.dynamic_offsets.clone(),
                );
            }
            self.pipeline_bound = true;
        }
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
        size: Option<NonZeroU64>,
    ) {
        self.inner.set_vertex_buffer(slot, buffer, offset, size);
    }

    fn set_index_buffer(
        &mut self,
        buffer: BufferId,
        format: IndexFormat,
        offset: u64,
        size: Option<NonZeroU64>,
    ) {
        self.inner.set_index_buffer(buffer, format, offset, size);
    }

    fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        self.inner.draw(vertices, instances);
    }

    fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        self.inner.draw_indexed(indices, base_vertex, instances);
    }

    fn draw_indirect(&mut self, args: prism_render_graph::BufferHandle, offset: u64) {
        self.inner.draw_indirect(args, offset);
    }

    fn draw_indexed_indirect(&mut self, args: prism_render_graph::BufferHandle, offset: u64) {
        self.inner.draw_indexed_indirect(args, offset);
    }

    fn multi_draw_indirect(
        &mut self,
        args: prism_render_graph::BufferHandle,
        offset: u64,
        count: u32,
        stride: u32,
    ) {
        self.inner.multi_draw_indirect(args, offset, count, stride);
    }
}

impl MeshRecorder for prism_render_graph::ExecuteContext<'_> {
    fn set_pipeline(&mut self, pipeline: RenderPipelineId) {
        self.set_render_pipeline(pipeline);
    }

    fn set_render_bind_group(
        &mut self,
        index: u32,
        bind_group: BindGroupId,
        dynamic_offsets: Vec<u32>,
    ) {
        self.set_render_bind_group(index, bind_group, dynamic_offsets);
    }

    fn set_vertex_buffer(
        &mut self,
        slot: u32,
        buffer: BufferId,
        offset: u64,
        size: Option<NonZeroU64>,
    ) {
        self.set_vertex_buffer(slot, buffer, offset, size);
    }

    fn set_index_buffer(
        &mut self,
        buffer: BufferId,
        format: IndexFormat,
        offset: u64,
        size: Option<NonZeroU64>,
    ) {
        self.set_index_buffer(buffer, format, offset, size);
    }

    fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        self.draw(vertices, instances);
    }

    fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        self.draw_indexed(indices, base_vertex, instances);
    }

    fn draw_indirect(&mut self, args: prism_render_graph::BufferHandle, offset: u64) {
        prism_render_graph::ExecuteContext::draw_indirect(self, args, offset);
    }

    fn draw_indexed_indirect(&mut self, args: prism_render_graph::BufferHandle, offset: u64) {
        self.draw_indexed_indirect(args, offset);
    }

    fn multi_draw_indirect(
        &mut self,
        args: prism_render_graph::BufferHandle,
        offset: u64,
        count: u32,
        stride: u32,
    ) {
        self.multi_draw_indirect(args, offset, count, stride);
    }
}
