//! Zero-copy MPM triangle streams. This is deliberately not a `RenderMesh`:
//! the producer owns the allocations and the vertex count stays on the GPU.
//!
//! Install `PhysicsResidentSurfacePlugin` after the wgpu render/visibility
//! plugins. Use `PhysicsResidentSurface` (not `PhysicsSurface`) together with
//! `MpmResidentSurfaceConfig::resident_only` and a GPU `MpmBinding` whose CPU
//! reconstruction is disabled. The plugin shares ONE original renderer host
//! adoption with physics; an independently acquired/adopted device is rejected.
//!
//! Queue integration must retain `ResidentDrawRequest::lease` in its per-item
//! external-indirect sidecar. Import that physical argument buffer afresh for
//! EACH graph, call `retain_external_owner`, and declare its indirect read in
//! the raster pass. The normal camera-local GBuffer/HDR/depth passes then draw
//! the stream. Neither queue cleanup, source removal nor present failure is a
//! GPU completion fence. Runtime graph allocations retain the lease until
//! confirmed completion (or deliberately leak it on unconfirmed retirement).
//!
//! This first consumer supports ordinary single surface passes, not custom
//! draw overrides/split-response composition. Those are explicit rejections,
//! never direct draws of the capacity. No motion correspondence, ray-tracing
//! mesh or shadow representation is fabricated from a changing triangle soup.

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use prism_app::{App, Plugin, PostUpdate};
use prism_ecs::prelude::{Component, Entity, Resource, World};
use prism_ecs::schedule::IntoSystemConfigs;
use prism_math::{Aabb3, Vec3};
use prism_physics_ecs::{MpmBinding, MpmGpuHost, MpmResidentSurfaceSnapshot};
use prism_physics_gpu::context::GpuContext;
use prism_physics_gpu::mpm::gpu::surface::{
    ResidentSurface, ResidentSurfaceConfig, SurfaceDrawIndirect, SurfaceVertex,
    RESIDENT_SURFACE_ABI,
};
use prism_render_architecture::geometry::{
    GeometryLodRecord, GeometryPrimitiveKind, GeometryRecord,
};
use prism_render_architecture::gpu_scene::GeometryHandle;
use prism_render_driver::{
    BufferId, BufferState, BufferUsages, PrimitiveTopology, TextureFormat, VertexAttribute,
    VertexBufferLayout, VertexFormat, VertexStepMode,
};
use prism_render_driver_wgpu::{WgpuDevice, WgpuInstance, WgpuQueue};
use prism_render_graph::{BufferDesc, BufferHandle, ImportedBuffer, RenderGraph};
use prism_render_runtime::RenderRuntime;
use prism_render_visibility::GpuRenderWorkItem;
use prism_transform::GlobalTransform;

use super::PhysicsSurface;
use crate::draw::{canonical, DrawFunctionId, DrawFunctions, MeshRecorder};
use crate::pipeline_pass::PassRole;
use crate::queue::{DrawRequest, IndirectArgs, PhaseItem};
use crate::runtime_resource::RenderRuntimeResource;
use crate::scene::{coarse_sort_key, MeshClass, SceneRegistry};
use crate::visibility::{
    GeometryLod, GeometryLodChain, LocalBounds, PrismRenderScene, PrismVisibilitySystems,
};
use crate::RenderApp;

/// Separate opt-in avoids two publishers claiming one CPU/GPU surface source.
/// The inner IDs have the same caller-reservation contract as `PhysicsSurface`.
/// World-space vertices always use an identity-transform render proxy. Raster
/// shadows are suppressed until there is a resident shadow consumer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicsResidentSurface(pub PhysicsSurface);
impl Component for PhysicsResidentSurface {}

/// Fail-closed reasons exposed on the corresponding bridge runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentSurfaceRejection {
    HostMismatch,
    WrongDevice,
    CpuSurfaceConflict,
    InvalidGeometry,
    GeometryOccupied,
    ClassOccupied,
    InvalidBounds,
    RevisionExhausted,
    PublicationRegressed,
    PublicationInconsistent,
    MissingMaterial,
    MaterialBindingUnavailable,
    UnsupportedMaterialPass,
    GeometryChanged,
}

/// Renderer-created provenance. `from_runtime` never requests another device,
/// adopts another RHI table, or replaces device-loss/completion callbacks.
#[derive(Clone)]
pub struct ResidentSurfaceHost {
    device: Arc<WgpuDevice>,
    generation: u64,
    context: GpuContext,
}
impl Resource for ResidentSurfaceHost {}

impl ResidentSurfaceHost {
    #[must_use]
    pub fn from_runtime(runtime: &RenderRuntime<WgpuInstance>) -> Self {
        let device = runtime.device_handle();
        Self {
            context: GpuContext::from_wgpu(
                runtime.instance().wgpu_instance().clone(),
                runtime.adapter().wgpu_adapter().clone(),
                device.wgpu_device().clone(),
                runtime.queue().wgpu_queue().clone(),
            ),
            device,
            generation: runtime.device_generation(),
        }
    }

    #[must_use]
    pub fn physics_host(&self) -> MpmGpuHost {
        MpmGpuHost(self.context.clone())
    }

    #[must_use]
    pub fn matches_runtime(&self, runtime: &RenderRuntime<WgpuInstance>) -> bool {
        // Arc/table identity is checked BEFORE native handles: native numeric
        // IDs alone may collide across independently acquired wgpu instances.
        Arc::ptr_eq(&self.device, &runtime.device_handle())
            && self.generation == runtime.device_generation()
            && self.context.queue() == runtime.queue().wgpu_queue()
    }

    /// Queue admission is generic over backends; reject a different backend,
    /// creating table, queue or generation before exposing table-local IDs.
    pub(crate) fn matches_device_queue<D: 'static, Q: 'static>(
        &self,
        device: &D,
        queue: &Q,
        generation: u64,
    ) -> bool {
        let device = (device as &dyn Any).downcast_ref::<WgpuDevice>();
        let queue = (queue as &dyn Any).downcast_ref::<WgpuQueue>();
        device.is_some_and(|device| std::ptr::eq(self.device.as_ref(), device))
            && generation == self.generation
            && queue.is_some_and(|queue| self.context.queue() == queue.wgpu_queue())
    }

    #[must_use]
    pub fn matches_physics_host(&self, host: &MpmGpuHost) -> bool {
        self.context.shares_device(&host.0)
    }

    /// Validates provenance before registering either table-local buffer ID.
    pub fn import(
        &self,
        surface: &ResidentSurface,
    ) -> Result<Arc<ResidentSurfaceLease>, ResidentSurfaceRejection> {
        if !surface.is_for_context(&self.context) {
            return Err(ResidentSurfaceRejection::WrongDevice);
        }
        Ok(Arc::new(ResidentSurfaceLease {
            vertices: self.device.register_buffer(surface.vertices()),
            indirect: self.device.register_buffer(surface.indirect()),
            surface: surface.clone(),
            device: self.device.clone(),
            generation: self.generation,
        }))
    }
}

/// Immutable borrowed native allocations plus their CREATING table owner.
/// Final drop unregisters table entries only, never destroys native buffers.
/// Hold an Arc in queued work AND in graph allocations until GPU completion.
pub struct ResidentSurfaceLease {
    vertices: BufferId,
    indirect: BufferId,
    surface: ResidentSurface,
    device: Arc<WgpuDevice>,
    generation: u64,
}

impl Drop for ResidentSurfaceLease {
    fn drop(&mut self) {
        self.device.release_buffer(self.indirect);
        self.device.release_buffer(self.vertices);
    }
}

impl ResidentSurfaceLease {
    #[must_use]
    pub fn vertex_buffer(&self) -> BufferId {
        self.vertices
    }
    #[must_use]
    pub fn indirect_buffer(&self) -> BufferId {
        self.indirect
    }
    #[must_use]
    pub fn vertex_bytes(&self) -> u64 {
        u64::from(self.surface.config().max_vertices) * size_of::<SurfaceVertex>() as u64
    }
    #[must_use]
    pub fn device_generation(&self) -> u64 {
        self.generation
    }
    #[must_use]
    pub fn is_for_host(&self, host: &ResidentSurfaceHost) -> bool {
        Arc::ptr_eq(&self.device, &host.device)
            && self.generation == host.generation
            && self.surface.is_for_context(&host.context)
    }
    #[must_use]
    pub fn external_owner(self: &Arc<Self>) -> Arc<dyn Any + Send + Sync> {
        self.clone()
    }

    pub(crate) fn queued_draw(self: &Arc<Self>) -> crate::queue::ExternalIndirectDraw {
        crate::queue::ExternalIndirectDraw {
            args: self.indirect,
            vertices: vec![(self.vertices, self.vertex_bytes())],
            owner: self.external_owner(),
        }
    }

    /// A graph-local handle must NEVER be stored back in the persistent queue.
    /// `import` lets the frame's physical-buffer deduplicator import it once
    /// across cameras. Read it with `builder.read_indirect(args.args)`.
    pub fn import_indirect(
        self: &Arc<Self>,
        graph: &mut RenderGraph,
        import: impl FnOnce(&mut RenderGraph, BufferId, BufferDesc) -> BufferHandle,
    ) -> IndirectArgs {
        graph.retain_external_owner(self.external_owner());
        let args = import(
            graph,
            self.indirect,
            BufferDesc::new(
                size_of::<SurfaceDrawIndirect>() as u64,
                BufferUsages::INDIRECT,
            ),
        );
        IndirectArgs {
            args,
            offset: 0,
            count: 1,
            stride: 16,
        }
    }

    /// Standalone convenience; shared camera graphs should use their common
    /// physical-buffer deduplicator via `import_indirect` instead.
    pub fn import_indirect_once(self: &Arc<Self>, graph: &mut RenderGraph) -> IndirectArgs {
        self.import_indirect(graph, |graph, buffer, desc| {
            graph.import_buffer(
                "mpm-resident-indirect",
                desc,
                ImportedBuffer {
                    buffer,
                    entry_state: BufferState::initial(),
                },
            )
        })
    }
}

/// Stable draw IDs; register once per DrawFunctions registry, not publication.
#[derive(Clone, Copy, Debug)]
pub struct ResidentSurfaceDrawFunctions {
    pub surface: DrawFunctionId,
    pub unbound: DrawFunctionId,
}
impl Resource for ResidentSurfaceDrawFunctions {}

/// The injected operation is exactly non-indexed `MeshRecorder::draw_indirect`.
/// Keeping the forwarding operation here explicit lets the shared recorder
/// interface land independently without an indexed fallback or CPU readback.
pub fn register_resident_draws(
    functions: &mut DrawFunctions,
    draw_indirect: impl Fn(&mut dyn MeshRecorder, BufferHandle, u64) + Send + Sync + 'static,
) -> ResidentSurfaceDrawFunctions {
    let operation = Arc::new(draw_indirect);
    let surface_operation = operation.clone();
    let contracts = functions
        .dynamic_bind_group_contracts(canonical::MESH)
        .to_vec();
    let surface = functions.register_with_bind_groups_and_dynamic_contract(
        move |item, recorder| record_resident(item, recorder, &*surface_operation),
        Vec::new(),
        contracts,
    );
    let unbound =
        functions.register(move |item, recorder| record_resident(item, recorder, &*operation));
    ResidentSurfaceDrawFunctions { surface, unbound }
}

fn record_resident(
    item: &PhaseItem,
    recorder: &mut dyn MeshRecorder,
    operation: &impl Fn(&mut dyn MeshRecorder, BufferHandle, u64),
) {
    // Incomplete graph/queue plumbing is an invariant failure, never a direct
    // draw of max_vertices or a silent fallback to indexed indirect.
    let args = item
        .indirect
        .expect("resident draw requires graph-local indirect arguments");
    assert!(item.indices.is_none() && item.count == 0 && item.first == 0 && item.base_vertex == 0);
    assert_eq!((args.offset, args.count, args.stride), (0, 1, 16));
    assert_eq!(
        item.vertices.len(),
        1,
        "world-space stream has one vertex slot"
    );
    recorder.set_pipeline(item.pipeline);
    recorder.set_vertex_buffer(0, item.vertices[0], 0, None);
    operation(recorder, args.args, args.offset);
}

/// Queue-side result. Material bindings and specialization use the ordinary
/// per-camera path. Do NOT transform-decorate these already-world-space vertices.
/// Carry `lease` through sorting/splitting and graph creation, not just resolve.
pub struct ResidentDrawRequest {
    pub request: DrawRequest,
    pub lease: Arc<ResidentSurfaceLease>,
}

/// Publication identity without a fake CPU mesh asset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicsResidentSurfaceBinding {
    pub proxy: Entity,
    pub geometry: GeometryHandle,
    pub epoch: u64,
    pub revision: u64,
    pub version: u64,
    pub tick: u64,
}

struct Publication {
    binding: PhysicsResidentSurfaceBinding,
    config: PhysicsSurface,
    record: GeometryRecord,
    snapshot: MpmResidentSurfaceSnapshot,
}

/// Main-world desired publications. No arrays of particles/triangles are read.
#[derive(Default)]
pub struct PhysicsResidentSurfaceRuntime {
    entries: BTreeMap<Entity, Publication>,
    revisions: BTreeMap<GeometryHandle, u32>,
    pub rejections: BTreeMap<Entity, ResidentSurfaceRejection>,
}
impl Resource for PhysicsResidentSurfaceRuntime {}
impl PhysicsResidentSurfaceRuntime {
    #[must_use]
    pub fn binding(&self, source: Entity) -> Option<PhysicsResidentSurfaceBinding> {
        self.entries.get(&source).map(|entry| entry.binding)
    }
    #[must_use]
    pub fn live_count(&self) -> usize {
        self.entries.len()
    }
}

struct RenderPublication {
    source: Entity,
    record: GeometryRecord,
    lease: Arc<ResidentSurfaceLease>,
}

/// Render-world admitted streams. An occupied geometry/class is never stolen.
#[derive(Default)]
pub struct ResidentSurfaceImports {
    entries: BTreeMap<GeometryHandle, RenderPublication>,
    owned_classes: BTreeSet<u32>,
    pub rejections: BTreeMap<Entity, ResidentSurfaceRejection>,
    /// Last queue admission, keyed by full camera identity and geometry.
    /// A rejected resident item never falls back to CPU mesh resolution.
    pub queue_rejections: BTreeMap<(Entity, GeometryHandle), ResidentSurfaceRejection>,
}
impl Resource for ResidentSurfaceImports {}

impl ResidentSurfaceImports {
    #[must_use]
    pub fn contains(&self, geometry: GeometryHandle) -> bool {
        self.entries.contains_key(&geometry)
    }

    /// Resolve the camera's NORMAL visibility item, never a camera-less union.
    /// All passes are validated before returning any request (atomic reject).
    pub fn resolve_passes(
        &self,
        host: &ResidentSurfaceHost,
        registry: &SceneRegistry,
        item: &GpuRenderWorkItem,
        depth_format: Option<TextureFormat>,
        sample_count: u32,
        draw: DrawFunctionId,
    ) -> Result<Option<Vec<ResidentDrawRequest>>, ResidentSurfaceRejection> {
        let Some(entry) = self.entries.get(&item.geometry) else {
            return Ok(None);
        };
        if !entry.lease.is_for_host(host) {
            return Err(ResidentSurfaceRejection::WrongDevice);
        }
        if registry.geometry(item.geometry) != Some(&entry.record)
            || registry.geometry_mesh(item.geometry).is_some()
            || registry.mesh_class(entry.record.vertex_buffer_class) != Some(&resident_mesh_class())
        {
            return Err(ResidentSurfaceRejection::GeometryChanged);
        }
        let lod = entry
            .record
            .resolve_lod(item.lod_or_cluster)
            .ok_or(ResidentSurfaceRejection::GeometryChanged)?;
        let index = registry
            .material_pass_index(item.material)
            .ok_or(ResidentSurfaceRejection::MissingMaterial)?;
        let passes = registry
            .pass_descriptors(index)
            .ok_or(ResidentSurfaceRejection::MissingMaterial)?;
        if passes.len() != 1
            || passes
                .iter()
                .any(|pass| pass.draw.is_some() || pass.role != PassRole::Surface)
        {
            return Err(ResidentSurfaceRejection::UnsupportedMaterialPass);
        }
        Ok(Some(
            passes
                .iter()
                .map(|pass| ResidentDrawRequest {
                    request: DrawRequest {
                        phase: pass.render_phase,
                        variant: pass.mesh_variant(
                            PrimitiveTopology::TriangleList,
                            Some(crate::frame::RENDER_TARGET_FORMAT),
                            depth_format,
                            sample_count,
                        ),
                        layout: resident_mesh_class().layout,
                        lod_level: lod.level,
                        geometry: item.geometry,
                        material: item.material,
                        scene: item.scene,
                        order: coarse_sort_key(item.sort_key, pass.sort_class).0,
                        draw,
                        vertices: vec![entry.lease.vertices],
                        indices: None,
                        first: 0,
                        count: 0,
                        base_vertex: 0,
                    },
                    lease: entry.lease.clone(),
                })
                .collect(),
        ))
    }

    fn remove(&mut self, geometry: GeometryHandle, registry: &mut SceneRegistry) {
        if let Some(entry) = self.entries.remove(&geometry) {
            if registry.geometry(geometry) == Some(&entry.record)
                && registry.geometry_mesh(geometry).is_none()
            {
                registry.remove_geometry(geometry);
            }
            // Graph/queue owners may keep this lease alive after removal.
        }
        self.retire_unused_classes(registry);
    }

    fn retire_unused_classes(&mut self, registry: &mut SceneRegistry) {
        self.owned_classes.retain(|&class| {
            if registry.mesh_class(class) != Some(&resident_mesh_class()) {
                // A foreign publisher replaced the slot; surrender ownership.
                return false;
            }
            if registry
                .geometry_records()
                .any(|record| record.vertex_buffer_class == class)
            {
                return true;
            }
            registry.mesh_classes.remove(&class);
            false
        });
    }

    fn reconcile(
        &mut self,
        host: &ResidentSurfaceHost,
        desired: &PhysicsResidentSurfaceRuntime,
        registry: &mut SceneRegistry,
    ) {
        self.rejections.clear();
        let obsolete: Vec<_> = self
            .entries
            .iter()
            .filter_map(|(&geometry, entry)| {
                let live = desired
                    .entries
                    .get(&entry.source)
                    .is_some_and(|publication| {
                        publication.record.handle == geometry && entry.lease.is_for_host(host)
                    });
                (!live).then_some(geometry)
            })
            .collect();
        for geometry in obsolete {
            self.remove(geometry, registry);
        }
        for (&source, publication) in &desired.entries {
            let geometry = publication.record.handle;
            let own = self.entries.get(&geometry);
            let occupied = registry
                .geometry_at_index(geometry.index)
                .is_some_and(|record| {
                    own.is_none_or(|entry| entry.source != source || &entry.record != record)
                })
                || registry.geometry_mesh(geometry).is_some();
            let class = publication.record.vertex_buffer_class;
            let error = if occupied {
                Some(ResidentSurfaceRejection::GeometryOccupied)
            } else if registry
                .mesh_class(class)
                .is_some_and(|current| current != &resident_mesh_class())
            {
                Some(ResidentSurfaceRejection::ClassOccupied)
            } else {
                None
            };
            if let Some(error) = error {
                self.rejections.insert(source, error);
                self.remove(geometry, registry);
                continue;
            }
            if own.is_some_and(|entry| {
                entry.source == source
                    && entry.record == publication.record
                    && entry.lease.surface.sequence() == publication.snapshot.surface.sequence()
                    && entry.lease.is_for_host(host)
            }) {
                // Registry extraction/recovery can clear either slot without
                // changing the desired publication. Restore only vacant slots,
                // keeping the same native lease/table IDs. Conflicting foreign
                // geometry (including another generation) and classes were
                // rejected above and must never be overwritten here.
                if registry.mesh_class(class).is_none() {
                    registry.mesh_classes.insert(class, resident_mesh_class());
                    self.owned_classes.insert(class);
                }
                if registry.geometry(geometry).is_none() {
                    registry.insert_geometry(publication.record.clone());
                }
                continue;
            }
            match host.import(&publication.snapshot.surface) {
                Ok(lease) => {
                    if registry.mesh_class(class).is_none() {
                        registry.mesh_classes.insert(class, resident_mesh_class());
                        self.owned_classes.insert(class);
                    }
                    registry.insert_geometry(publication.record.clone());
                    self.entries.insert(
                        geometry,
                        RenderPublication {
                            source,
                            record: publication.record.clone(),
                            lease,
                        },
                    );
                    self.retire_unused_classes(registry);
                }
                Err(error) => {
                    self.rejections.insert(source, error);
                    self.remove(geometry, registry);
                }
            }
        }
    }
}

#[must_use]
pub fn resident_mesh_class() -> MeshClass {
    // The ABI is NOT packed Float32x3+Float32x3 (24 bytes).
    MeshClass::new(
        vec![VertexBufferLayout {
            array_stride: 32,
            step_mode: VertexStepMode::Vertex,
            attributes: vec![
                VertexAttribute {
                    format: VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x3,
                    offset: 16,
                    shader_location: 1,
                },
            ],
        }],
        PrimitiveTopology::TriangleList,
    )
}

fn surface_bounds(config: ResidentSurfaceConfig) -> Result<LocalBounds, ResidentSurfaceRejection> {
    config
        .validate(0)
        .map_err(|_| ResidentSurfaceRejection::InvalidBounds)?;
    let (min, max) = config.bounds();
    let min = Vec3::from_array(min.to_array());
    let max = Vec3::from_array(max.to_array());
    let bounds = LocalBounds(Aabb3::from_center_half_extents(
        min * 0.5 + max * 0.5,
        max * 0.5 - min * 0.5,
    ));
    let lowered = crate::visibility::scene_bounds(&bounds, &GlobalTransform::IDENTITY);
    if !lowered.radius.is_finite()
        || lowered
            .center
            .iter()
            .chain(lowered.half_extents.iter())
            .any(|v| !v.is_finite())
    {
        return Err(ResidentSurfaceRejection::InvalidBounds);
    }
    Ok(bounds)
}

fn chain(geometry: GeometryHandle) -> GeometryLodChain {
    GeometryLodChain {
        geometry,
        lods: vec![GeometryLod {
            level: 0,
            screen_error: 0.0,
            resident: true,
            fallback: true,
        }],
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ProxyOwner(Entity, GeometryHandle);
impl Component for ProxyOwner {}

fn retire(world: &mut World, source: Entity, publication: Publication) {
    let proxy = publication.binding.proxy;
    if world.get::<ProxyOwner>(proxy) == Some(&ProxyOwner(source, publication.binding.geometry)) {
        world.despawn(proxy);
    }
    let scene = world.resource_mut::<PrismRenderScene>();
    if scene
        .geometry_records()
        .any(|current| current == &chain(publication.binding.geometry))
    {
        scene.remove_geometry(publication.binding.geometry);
    }
}

fn validate_publication(
    previous: &MpmResidentSurfaceSnapshot,
    next: &MpmResidentSurfaceSnapshot,
) -> Result<(), ResidentSurfaceRejection> {
    if next.epoch < previous.epoch {
        return Err(ResidentSurfaceRejection::PublicationRegressed);
    }
    if next.epoch != previous.epoch {
        return Ok(());
    }
    if next.revision < previous.revision
        || next.version < previous.version
        || next.tick < previous.tick
        || next.surface.sequence() < previous.surface.sequence()
    {
        return Err(ResidentSurfaceRejection::PublicationRegressed);
    }
    let same_revision = next.revision == previous.revision;
    let same_surface = next.surface.sequence() == previous.surface.sequence();
    if same_revision != same_surface
        || (same_revision && (next.version != previous.version || next.tick != previous.tick))
    {
        return Err(ResidentSurfaceRejection::PublicationInconsistent);
    }
    Ok(())
}

fn publish(world: &mut World) {
    let Some(host) = world.get_resource::<ResidentSurfaceHost>().cloned() else {
        return;
    };
    let mut runtime = world
        .remove_resource::<PhysicsResidentSurfaceRuntime>()
        .unwrap_or_default();
    runtime.rejections.clear();
    let rows: BTreeMap<_, _> = {
        let mut query = world.query::<(
            Entity,
            &PhysicsResidentSurface,
            &MpmBinding,
            &MpmResidentSurfaceSnapshot,
        )>();
        query
            .iter(world)
            .filter(|(_, config, _, _)| config.0.enabled)
            .map(|(source, config, binding, snapshot)| {
                (
                    source,
                    (config.0, binding.surface.is_some(), snapshot.clone()),
                )
            })
            .collect()
    };
    let mut reservations = BTreeMap::<u32, usize>::new();
    for (config, _, _) in rows.values() {
        *reservations.entry(config.geometry.index).or_default() += 1;
    }
    let host_ok = world
        .get_resource::<MpmGpuHost>()
        .is_some_and(|physics| host.matches_physics_host(physics));
    let mut accepted = BTreeSet::new();
    for (source, (config, cpu_surface, snapshot)) in rows {
        let prior = runtime.entries.get(&source);
        let own = prior.map(|entry| entry.binding.geometry);
        let error = if !host_ok {
            Some(ResidentSurfaceRejection::HostMismatch)
        } else if !snapshot.surface.is_for_context(&host.context) {
            Some(ResidentSurfaceRejection::WrongDevice)
        } else if cpu_surface
            || world
                .get::<PhysicsSurface>(source)
                .is_some_and(|cpu| cpu.enabled)
        {
            Some(ResidentSurfaceRejection::CpuSurfaceConflict)
        } else if !config.geometry.is_valid() || config.geometry.index == u32::MAX {
            Some(ResidentSurfaceRejection::InvalidGeometry)
        } else if reservations[&config.geometry.index] != 1
            || world
                .resource::<PrismRenderScene>()
                .geometry_records()
                .any(|record| {
                    record.geometry.index == config.geometry.index && Some(record.geometry) != own
                })
        {
            Some(ResidentSurfaceRejection::GeometryOccupied)
        } else {
            prior.and_then(|entry| validate_publication(&entry.snapshot, &snapshot).err())
        };
        if let Some(error) = error {
            runtime.rejections.insert(source, error);
            continue;
        }
        let bounds = match surface_bounds(snapshot.surface.config()) {
            Ok(bounds) => bounds,
            Err(error) => {
                runtime.rejections.insert(source, error);
                continue;
            }
        };
        let unchanged = prior.is_some_and(|entry| {
            entry.config == config
                && entry.snapshot.epoch == snapshot.epoch
                && entry.snapshot.revision == snapshot.revision
                && entry.snapshot.surface.sequence() == snapshot.surface.sequence()
                && world.get::<ProxyOwner>(entry.binding.proxy)
                    == Some(&ProxyOwner(source, config.geometry))
                && world.get::<crate::visibility::PrismRenderable>(entry.binding.proxy)
                    == Some(&resident_renderable(config))
                && world.get::<LocalBounds>(entry.binding.proxy) == Some(&bounds)
                && world.get::<GlobalTransform>(entry.binding.proxy)
                    == Some(&GlobalTransform::IDENTITY)
                && world
                    .resource::<PrismRenderScene>()
                    .geometry_records()
                    .any(|record| record == &chain(config.geometry))
        });
        if unchanged {
            accepted.insert(source);
            continue;
        }
        let revision = match runtime
            .revisions
            .get(&config.geometry)
            .copied()
            .unwrap_or(0)
            .checked_add(1)
        {
            Some(revision) => revision,
            None => {
                runtime
                    .rejections
                    .insert(source, ResidentSurfaceRejection::RevisionExhausted);
                continue;
            }
        };
        // Validation completes before replacing any publication/proxy.
        let reuse = prior
            .filter(|entry| {
                entry.binding.geometry == config.geometry
                    && world.get::<ProxyOwner>(entry.binding.proxy)
                        == Some(&ProxyOwner(source, config.geometry))
            })
            .map(|entry| entry.binding.proxy);
        let renderable = resident_renderable(config);
        let proxy = if let Some(proxy) = reuse {
            // Keep the full scene entity identity stable across publications.
            world.insert(proxy, (renderable, bounds, GlobalTransform::IDENTITY));
            proxy
        } else {
            if let Some(previous) = runtime.entries.remove(&source) {
                retire(world, source, previous);
            }
            world.spawn((
                renderable,
                bounds,
                GlobalTransform::IDENTITY,
                ProxyOwner(source, config.geometry),
            ))
        };
        // A new GPU publication does not change the visibility LOD chain.
        // Re-registering an identical chain would discard per-camera history.
        if !world
            .resource::<PrismRenderScene>()
            .geometry_records()
            .any(|record| record == &chain(config.geometry))
        {
            world
                .resource_mut::<PrismRenderScene>()
                .insert_geometry(chain(config.geometry));
        }
        let capacity = snapshot.surface.config().max_vertices;
        let record = GeometryRecord {
            handle: config.geometry,
            revision,
            vertex_buffer_class: config.vertex_buffer_class,
            index_buffer_class: 0,
            primitive_start: 0,
            primitive_count: 1,
            lods: vec![GeometryLodRecord {
                level: 0,
                primitive_kind: GeometryPrimitiveKind::NonIndexed,
                element_count: capacity,
                first_element: 0,
                base_vertex: 0,
                vertex_count: capacity,
                screen_error: 0.0,
                resident: true,
                fallback: true,
            }],
        };
        let binding = PhysicsResidentSurfaceBinding {
            proxy,
            geometry: config.geometry,
            epoch: snapshot.epoch,
            revision: snapshot.revision,
            version: snapshot.version,
            tick: snapshot.tick,
        };
        runtime.entries.insert(
            source,
            Publication {
                binding,
                config,
                record,
                snapshot,
            },
        );
        runtime.revisions.insert(config.geometry, revision);
        accepted.insert(source);
    }
    let obsolete: Vec<_> = runtime
        .entries
        .keys()
        .copied()
        .filter(|source| !accepted.contains(source))
        .collect();
    for source in obsolete {
        if let Some(publication) = runtime.entries.remove(&source) {
            retire(world, source, publication);
        }
    }
    world.insert_resource(runtime);
}

fn resident_renderable(config: PhysicsSurface) -> crate::visibility::PrismRenderable {
    let mut renderable = super::renderable(config);
    renderable.flags |= 1; // no shadow representation for this triangle stream
    renderable
}

/// Wgpu-only resident bridge; it coexists with the portable CPU bridge on
/// different source entities. Install once, after renderer and visibility.
#[derive(Clone, Copy, Default)]
pub struct PhysicsResidentSurfacePlugin;
impl Plugin for PhysicsResidentSurfacePlugin {
    fn build(&self, app: &mut App) {
        assert_eq!(
            RESIDENT_SURFACE_ABI, 1,
            "unsupported MPM native surface ABI"
        );
        assert!(
            app.world().get_resource::<PrismRenderScene>().is_some(),
            "install visibility first"
        );
        assert!(
            app.world().get_resource::<MpmGpuHost>().is_none(),
            "resident plugin owns MpmGpuHost; do not install a second native adoption"
        );
        let render = app
            .sub_app_mut(RenderApp)
            .expect("install wgpu renderer first");
        let runtime = render
            .world
            .resource::<RenderRuntimeResource<WgpuInstance>>()
            .runtime();
        let host = ResidentSurfaceHost::from_runtime(runtime);
        render.world.insert_resource(host.clone());
        render.world.init_resource::<ResidentSurfaceImports>();
        let draws = register_resident_draws(
            render.world.resource_mut::<DrawFunctions>(),
            |recorder, args, offset| recorder.draw_indirect(args, offset),
        );
        render.world.insert_resource(draws);
        app.insert_resource(host.physics_host());
        app.insert_resource(host);
        app.init_resource::<PhysicsResidentSurfaceRuntime>();
        app.add_systems(PostUpdate, publish.before(PrismVisibilitySystems::Sync));
        app.add_extract(RenderApp, extract);
    }
}

fn extract(main: &mut World, render: &mut World) {
    let runtime = render
        .resource::<RenderRuntimeResource<WgpuInstance>>()
        .runtime();
    let mut host = render.resource::<ResidentSurfaceHost>().clone();
    if !host.matches_runtime(runtime) {
        host = ResidentSurfaceHost::from_runtime(runtime);
        // Physics rebuilds its epochs at the next fixed Sync. Old snapshots
        // fail import now; their queued/submitted leases keep the old owner.
        main.insert_resource(host.physics_host());
        main.insert_resource(host.clone());
        render.insert_resource(host.clone());
    }
    let mut imports = render
        .remove_resource::<ResidentSurfaceImports>()
        .unwrap_or_default();
    imports.reconcile(
        &host,
        main.resource::<PhysicsResidentSurfaceRuntime>(),
        render.resource_mut::<SceneRegistry>(),
    );
    render.insert_resource(imports);
}

#[cfg(test)]
#[path = "resident/tests.rs"]
mod tests;
