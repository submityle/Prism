//! Optional MPM and topology surface publication into the native renderer.
//!
//! Install after `PrismRenderPlugin` and `PrismVisibilityPlugin`. Attach
//! [`PhysicsSurface`] to an entity with `MpmBinding`, or install
//! [`M15TopologySurfacePlugin`] for ECS-managed soft-body topology. If both
//! producers are attached, an enabled MPM surface takes precedence. The caller reserves a
//! unique geometry **index** and a position/normal vertex-buffer class, and
//! registers the material through the normal CPU/render/canonical registries.
//! This plugin owns only its mesh, geometry registration and identity-transform
//! proxy: reconstructed positions are already in world space.
//!
//! Meshes use the existing render-asset extraction/preparation/unload systems;
//! no device or bespoke mesh uploader enters the simulation world. Changed
//! publications copy geometry once into a native `Mesh`; unchanged frames only
//! clone the snapshot's `Arc`. An AssetServer present at installation is used
//! for runtime assets, otherwise the compatibility `Assets<Mesh>` arena is used.
//! Do not replace/remove that asset arena while this plugin is installed.
//!
//! Native surface views are scheduled per camera/output/viewport. Physics
//! proxies enter the same view-scoped visibility extraction as every native
//! instance; this bridge does not copy, union or retain a second camera-less
//! work list.
//! Invalid/zero/overflowing normals and bounds retire the previous mesh. Native
//! geometry revisions never wrap: exhaustion retires the reservation until the
//! caller supplies a fresh geometry handle. Revision tombstones remain for the
//! plugin runtime's lifetime, including after source removal or disable/restart.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use prism_app::{App, Plugin, PostUpdate};
use prism_asset::{AssetId, AssetServer, Assets, Handle};
use prism_ecs::prelude::{Component, Entity, Resource, World};
use prism_ecs::schedule::IntoSystemConfigs;
use prism_math::{Aabb3, Vec3};
use prism_mesh::{Indices, Mesh, MeshVertexAttribute, VertexAttributeValues};
use prism_physics_ecs::core::soft::SoftBodyHandle;
use prism_physics_ecs::{
    M15TopologyBridge, MpmBinding, MpmSurfaceSnapshot, PhysicsBindings, PhysicsWorldResource,
};
use prism_render_architecture::geometry::{
    GeometryLodRecord, GeometryPrimitiveKind, GeometryRecord,
};
use prism_render_architecture::gpu_scene::{GeometryHandle, SceneMaterialHandle};
use prism_render_driver::{PrimitiveTopology, VertexFormat};
use prism_transform::GlobalTransform;

use crate::m15_topology_surface::{M15NativeMeshAdapter, M15TopologyMeshMailbox};
use crate::visibility::{
    GeometryLod, GeometryLodChain, LocalBounds, PrismRenderScene, PrismRenderable,
    PrismVisibilitySystems,
};
use crate::{RenderApp, RenderAssets, RenderMesh, SceneRegistry};

mod topology;
use topology::TopologySurfaceFrame;

/// Zero-copy, wgpu-hosted MPM triangle streams (no CPU `Mesh` publication).
#[cfg(feature = "physics-resident")]
pub mod resident;

/// Opt-in surface renderer. Geometry indices must not be shared with another
/// surface or scene owner, even with a different generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicsSurface {
    /// Turning this off retires the asset, geometry and render proxy.
    pub enabled: bool,
    /// Caller-reserved native geometry identity.
    pub geometry: GeometryHandle,
    /// Caller-owned, normally registered native/canonical material identity.
    pub material: SceneMaterialHandle,
    /// Caller-reserved class for Float32x3 position (0) and normal (1).
    pub vertex_buffer_class: u32,
    /// Intersected with the camera's layer mask.
    pub render_layers: u32,
    /// Native instance flags.
    pub flags: u32,
}

impl Component for PhysicsSurface {}

impl PhysicsSurface {
    /// Enables a surface using explicitly reserved geometry/material/class IDs.
    #[must_use]
    pub const fn new(
        geometry: GeometryHandle,
        material: SceneMaterialHandle,
        vertex_buffer_class: u32,
    ) -> Self {
        Self {
            enabled: true,
            geometry,
            material,
            vertex_buffer_class,
            render_layers: u32::MAX,
            flags: 0,
        }
    }
}

/// Read-only identity of one currently published native surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicsSurfaceBinding {
    /// Dedicated entity with identity transform and native visibility components.
    pub proxy: Entity,
    /// Native source asset, prepared by the normal `RenderMesh` family.
    pub mesh: AssetId<Mesh>,
    /// Registered geometry identity.
    pub geometry: GeometryHandle,
    /// MPM runtime epoch, or packed generational soft-body identity for topology.
    pub epoch: u64,
    /// Mesh publication revision (not the particle version).
    pub revision: u64,
    /// Source particle/topology version, retained for diagnostics only.
    pub version: u64,
}

struct Publication {
    binding: PhysicsSurfaceBinding,
    handle: Handle<Mesh>,
    // Retain only the small draw metadata for render-world reconciliation;
    // retrying a blocked registration must not republish the mesh asset.
    record: GeometryRecord,
}

struct Entry {
    // None retries a failed asset write while retaining its native revision.
    stamp: Option<SurfaceStamp>,
    config: PhysicsSurface,
    publication: Option<Publication>,
}

enum GeometryChange {
    Upsert(GeometryRecord, AssetId<Mesh>),
    Remove(GeometryHandle, AssetId<Mesh>),
}

struct SurfaceInput {
    stamp: SurfaceStamp,
    epoch: u64,
    revision: u64,
    version: u64,
    element_count: u32,
    payload: SurfacePayload,
}

enum SurfacePayload {
    Mpm(MpmSurfaceSnapshot),
    Topology(Arc<Mesh>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SurfaceStamp {
    Mpm { epoch: u64, revision: u64 },
    Topology { body: SoftBodyHandle, frame: u64 },
}

impl SurfaceInput {
    fn into_mesh(self) -> Option<(Mesh, LocalBounds)> {
        match self.payload {
            SurfacePayload::Mpm(snapshot) => mesh_from_snapshot(&snapshot),
            SurfacePayload::Topology(mesh) => {
                let bounds = native_mesh_bounds(&mesh)?;
                Some(((*mesh).clone(), bounds))
            }
        }
    }
}

/// Main-world ownership and counters. Source keys include the full entity
/// generation; geometry revision history outlives source ownership.
#[derive(Default)]
pub struct PhysicsSurfaceRuntime {
    entries: BTreeMap<Entity, Entry>,
    topology_mailbox: Option<M15TopologyMeshMailbox>,
    topology_sources: BTreeMap<SoftBodyHandle, Entity>,
    topology_frames: BTreeMap<SoftBodyHandle, TopologySurfaceFrame>,
    // Reservation history outlives source entities, disabled/missing components,
    // retries and geometry switches. Only a different full generational handle
    // starts a new sequence. Keep one scalar tombstone per published handle for
    // this runtime's lifetime; forgetting one would allow revision rollback.
    geometry_revisions: BTreeMap<GeometryHandle, u32>,
    changes: Vec<GeometryChange>,
    pending_releases: BTreeSet<AssetId<Mesh>>,
    server: bool,
    /// Number of changed snapshots converted into a native mesh.
    pub publications: u64,
    /// Rejected snapshots, reservations, asset writes or exhausted revisions.
    pub rejected: u64,
}

impl Resource for PhysicsSurfaceRuntime {}

impl PhysicsSurfaceRuntime {
    /// Current live native binding; empty/disabled/removed sources return None.
    #[must_use]
    pub fn binding(&self, source: Entity) -> Option<PhysicsSurfaceBinding> {
        self.entries
            .get(&source)?
            .publication
            .as_ref()
            .map(|publication| publication.binding)
    }

    /// Number of mesh assets/proxies currently owned by this bridge.
    #[must_use]
    pub fn live_count(&self) -> usize {
        self.entries
            .values()
            .filter(|entry| entry.publication.is_some())
            .count()
    }
}

#[derive(Default)]
struct RenderSurfaceOwnership {
    geometries: BTreeMap<GeometryHandle, AssetId<Mesh>>,
}
impl Resource for RenderSurfaceOwnership {}

/// Optional, backend-independent physics surface → native renderer bridge.
#[derive(Clone, Copy, Debug, Default)]
pub struct PhysicsSurfacePlugin;

/// Installs the native topology adapter and publishes accepted M15 revisions
/// through the same asset/scene owner used by [`PhysicsSurfacePlugin`].
///
/// Replaces the bridge's existing adapter. This stages render meshes only; it
/// does not install a production collision/CCD consumer or make render-world
/// extraction atomic with physics simulation.
#[derive(Clone, Copy, Debug, Default)]
pub struct M15TopologySurfacePlugin;

impl Plugin for M15TopologySurfacePlugin {
    fn build(&self, app: &mut App) {
        assert!(
            app.world()
                .get_resource::<PhysicsSurfaceRuntime>()
                .is_some(),
            "M15TopologySurfacePlugin requires PhysicsSurfacePlugin first"
        );
        assert!(
            app.world().get_resource::<M15TopologyBridge>().is_some(),
            "M15TopologySurfacePlugin requires M15TopologyBridgePlugin first"
        );
        assert!(
            app.world().get_resource::<PhysicsBindings>().is_some(),
            "M15TopologySurfacePlugin requires the physics ECS plugin first"
        );
        let (adapter, mailbox) = M15NativeMeshAdapter::new();
        app.world_mut()
            .resource_mut::<M15TopologyBridge>()
            .set_adapter(adapter);
        app.world_mut()
            .resource_mut::<PhysicsSurfaceRuntime>()
            .topology_mailbox = Some(mailbox);
    }
}

impl Plugin for PhysicsSurfacePlugin {
    fn build(&self, app: &mut App) {
        assert!(
            app.get_sub_app(RenderApp).is_some_and(|render| render
                .world
                .get_resource::<RenderAssets<RenderMesh>>()
                .is_some()),
            "PhysicsSurfacePlugin requires PrismRenderPlugin first"
        );
        assert!(
            app.world().get_resource::<PrismRenderScene>().is_some(),
            "PhysicsSurfacePlugin requires PrismVisibilityPlugin first"
        );
        let server = app.world().get_resource::<AssetServer>().is_some();
        if !server {
            app.init_resource::<Assets<Mesh>>();
        }
        app.insert_resource(PhysicsSurfaceRuntime {
            server,
            ..Default::default()
        });
        app.add_systems(
            PostUpdate,
            publish_surfaces.before(PrismVisibilitySystems::Sync),
        );
        app.add_extract(RenderApp, extract_physics_surfaces);
    }
}

fn retire(world: &mut World, runtime: &mut PhysicsSurfaceRuntime, publication: Publication) {
    world.despawn(publication.binding.proxy);
    world
        .resource_mut::<PrismRenderScene>()
        .remove_geometry(publication.binding.geometry);
    runtime.changes.push(GeometryChange::Remove(
        publication.binding.geometry,
        publication.binding.mesh,
    ));
    if !runtime.server {
        world
            .resource_mut::<Assets<Mesh>>()
            .remove(publication.binding.mesh);
    } else {
        runtime.pending_releases.insert(publication.binding.mesh);
    }
    drop(publication);
}

fn mesh_from_snapshot(snapshot: &MpmSurfaceSnapshot) -> Option<(Mesh, LocalBounds)> {
    let surface = &snapshot.mesh;
    if surface.positions.is_empty()
        || surface.indices.is_empty()
        || surface.positions.len() != surface.normals.len()
        || u32::try_from(surface.positions.len()).is_err()
        || u32::try_from(surface.indices.len()).is_err()
        || !surface.indices_are_valid()
        || surface.positions.iter().any(|value| !value.is_finite())
        || surface.normals.iter().any(|value| {
            let length_squared = value.length_squared();
            !value.is_finite() || !length_squared.is_finite() || length_squared <= 1.0e-12
        })
    {
        return None;
    }
    let mesh = Mesh::new(PrimitiveTopology::TriangleList)
        .with_attribute(
            MeshVertexAttribute::new("Vertex_Position", VertexFormat::Float32x3, 0),
            VertexAttributeValues::Float32x3(
                surface
                    .positions
                    .iter()
                    .map(|value| value.to_array())
                    .collect(),
            ),
        )
        .ok()?
        .with_attribute(
            MeshVertexAttribute::new("Vertex_Normal", VertexFormat::Float32x3, 1),
            VertexAttributeValues::Float32x3(
                surface
                    .normals
                    .iter()
                    .map(|value| value.to_array())
                    .collect(),
            ),
        )
        .ok()?
        .indexed(Indices::Uint32(surface.indices.clone()));
    mesh.validate().ok()?;
    let bounds = native_mesh_bounds(&mesh)?;
    Some((mesh, bounds))
}

pub(crate) fn native_mesh_bounds(mesh: &Mesh) -> Option<LocalBounds> {
    mesh.validate().ok()?;
    let bounds = mesh.bounds()?;
    let min = Vec3::from_array(bounds.min);
    let max = Vec3::from_array(bounds.max);
    // Halving before addition/subtraction avoids overflow for finite extremes.
    let center = min * 0.5 + max * 0.5;
    let half = max * 0.5 - min * 0.5;
    let bounds = LocalBounds(Aabb3::from_center_half_extents(center, half));
    // Check the actual native lowering too: finite vertices can still overflow
    // AABB arithmetic or the enclosing sphere and poison a scene transaction.
    let lowered = crate::visibility::scene_bounds(&bounds, &GlobalTransform::IDENTITY);
    if !lowered.radius.is_finite()
        || lowered.center.iter().any(|value| !value.is_finite())
        || lowered.half_extents.iter().any(|value| !value.is_finite())
    {
        return None;
    }
    Some(bounds)
}

fn publish_surfaces(world: &mut World) {
    let mut runtime = world
        .remove_resource::<PhysicsSurfaceRuntime>()
        .expect("physics surface runtime installed");
    assert_eq!(
        runtime.server,
        world.get_resource::<AssetServer>().is_some(),
        "do not switch physics surface asset arenas after installation"
    );
    // Cloning a snapshot only clones its Arc, never the large geometry arrays.
    let mut rows: BTreeMap<_, _> = {
        let mut query =
            world.query::<(Entity, &PhysicsSurface, &MpmBinding, &MpmSurfaceSnapshot)>();
        query
            .iter(world)
            .filter(|(_, config, binding, _)| config.enabled && binding.surface.is_some())
            .map(|(entity, config, _, snapshot)| {
                let input = SurfaceInput {
                    stamp: SurfaceStamp::Mpm {
                        epoch: snapshot.epoch,
                        revision: snapshot.revision,
                    },
                    epoch: snapshot.epoch,
                    revision: snapshot.revision,
                    version: snapshot.version,
                    element_count: u32::try_from(snapshot.mesh.indices.len()).unwrap_or(u32::MAX),
                    payload: SurfacePayload::Mpm(snapshot.clone()),
                };
                (entity, (*config, input))
            })
            .collect()
    };

    if let Some(mailbox) = runtime.topology_mailbox.clone() {
        match mailbox.drain() {
            Ok(batch) => {
                for body in batch.removed {
                    runtime.topology_sources.remove(&body);
                    runtime.topology_frames.remove(&body);
                }
                // Keep identities even when rendering is disabled or unconfigured.
                // The mailbox retains the latest accepted mesh, so enabling a
                // surface later needs neither a new physics tick nor re-registration.
                let mut retry = crate::M15TopologyMeshBatch::default();
                for (body, prepared) in batch.changed {
                    if let Some(source) = world
                        .get_resource::<PhysicsBindings>()
                        .and_then(|bindings| bindings.soft_entity(body))
                    {
                        runtime.topology_sources.insert(body, source);
                    } else {
                        retry.changed.insert(body, prepared);
                    }
                }
                if !retry.changed.is_empty() && mailbox.restore(retry).is_err() {
                    runtime.rejected = runtime.rejected.saturating_add(1);
                }
            }
            Err(_) => runtime.rejected = runtime.rejected.saturating_add(1),
        }
        let tracked: Vec<_> = runtime.topology_sources.keys().copied().collect();
        for body in tracked {
            let source = world
                .get_resource::<PhysicsBindings>()
                .and_then(|bindings| bindings.soft_entity(body));
            let (Some(source), Some(prepared)) = (source, mailbox.get(body)) else {
                runtime.topology_sources.remove(&body);
                runtime.topology_frames.remove(&body);
                continue;
            };
            runtime.topology_sources.insert(body, source);
            let Some(config) = world.get::<PhysicsSurface>(source).copied() else {
                continue;
            };
            if !config.enabled || rows.contains_key(&source) {
                continue;
            }
            let Some(live) = world
                .get_resource::<PhysicsWorldResource>()
                .and_then(|physics| physics.soft_bodies.get(body))
            else {
                runtime.topology_frames.remove(&body);
                continue;
            };
            let frame = match runtime.topology_frames.entry(body) {
                std::collections::btree_map::Entry::Occupied(entry) => {
                    let frame = entry.into_mut();
                    if frame.refresh(&prepared, live).is_none() {
                        runtime.rejected = runtime.rejected.saturating_add(1);
                        continue;
                    }
                    frame
                }
                std::collections::btree_map::Entry::Vacant(entry) => {
                    let Some(frame) = TopologySurfaceFrame::new(&prepared, live) else {
                        runtime.rejected = runtime.rejected.saturating_add(1);
                        continue;
                    };
                    entry.insert(frame)
                }
            };
            let element_count = match prepared.mesh.indices() {
                Some(Indices::Uint32(indices)) => match u32::try_from(indices.len()) {
                    Ok(count) => count,
                    Err(_) => {
                        runtime.rejected = runtime.rejected.saturating_add(1);
                        continue;
                    }
                },
                _ => {
                    runtime.rejected = runtime.rejected.saturating_add(1);
                    continue;
                }
            };
            rows.insert(
                source,
                (
                    config,
                    SurfaceInput {
                        stamp: SurfaceStamp::Topology {
                            body,
                            frame: frame.sequence,
                        },
                        epoch: (u64::from(body.index()) << 32) | u64::from(body.generation()),
                        revision: frame.sequence,
                        version: prepared.revision,
                        element_count,
                        payload: SurfacePayload::Topology(Arc::clone(&frame.mesh)),
                    },
                ),
            );
        }
    }
    let removed: Vec<_> = runtime
        .entries
        .keys()
        .filter(|entity| !rows.contains_key(entity))
        .copied()
        .collect();
    for source in removed {
        if let Some(publication) = runtime
            .entries
            .remove(&source)
            .and_then(|entry| entry.publication)
        {
            retire(world, &mut runtime, publication);
        }
    }
    // Index the scene once instead of scanning all geometry for every source
    // on every unchanged frame. Remove each incumbent as it is considered;
    // `reserved` protects the indices already accepted in this pass.
    let mut occupied: BTreeSet<_> = world
        .resource::<PrismRenderScene>()
        .geometry_records()
        .map(|chain| chain.geometry)
        .collect();
    // Reservations are per index, not merely per (index, generation).
    let mut reserved = BTreeSet::new();
    for (source, (config, input)) in rows {
        let stamp = input.stamp;
        let mut entry = runtime.entries.remove(&source);
        if let Some(publication) = entry.as_ref().and_then(|entry| entry.publication.as_ref()) {
            occupied.remove(&publication.binding.geometry);
        }
        let previous_revision = runtime
            .geometry_revisions
            .get(&config.geometry)
            .copied()
            .unwrap_or(0);
        let conflict = !config.geometry.is_valid()
            || !config.material.is_valid()
            || !reserved.insert(config.geometry.index)
            || occupied
                .range(
                    GeometryHandle::new(config.geometry.index, 0)
                        ..=GeometryHandle::new(config.geometry.index, u32::MAX),
                )
                .next()
                .is_some();
        if conflict {
            if let Some(publication) = entry.take().and_then(|entry| entry.publication) {
                retire(world, &mut runtime, publication);
            }
            runtime.rejected += 1;
            runtime.entries.insert(
                source,
                Entry {
                    stamp: None,
                    config,
                    publication: None,
                },
            );
            continue;
        }
        let unchanged = entry
            .as_ref()
            .is_some_and(|entry| entry.stamp == Some(stamp) && entry.config == config);
        if unchanged
            && entry
                .as_ref()
                .and_then(|entry| entry.publication.as_ref())
                .is_none_or(|publication| world.get_entity(publication.binding.proxy).is_ok())
        {
            runtime.entries.insert(source, entry.unwrap());
            continue;
        }
        // Material/layer edits do not recopy geometry or emit asset events.
        if let Some(current) = entry.as_mut() {
            if current.stamp == Some(stamp)
                && current.config.geometry == config.geometry
                && current.config.vertex_buffer_class == config.vertex_buffer_class
            {
                if let Some(publication) = &current.publication {
                    if world.get_entity(publication.binding.proxy).is_ok() {
                        world.insert(publication.binding.proxy, (renderable(config),));
                        current.config = config;
                        runtime.entries.insert(source, entry.unwrap());
                        continue;
                    }
                }
            }
        }
        let Some(revision) = previous_revision.checked_add(1) else {
            if let Some(publication) = entry.and_then(|entry| entry.publication) {
                retire(world, &mut runtime, publication);
            }
            runtime.rejected += 1;
            // Fail closed without wrapping or panicking. A fresh caller-owned
            // geometry handle is required to resume this exhausted reservation.
            runtime.entries.insert(
                source,
                Entry {
                    stamp: Some(stamp),
                    config,
                    publication: None,
                },
            );
            continue;
        };
        let element_count = input.element_count;
        let epoch = input.epoch;
        let snapshot_revision = input.revision;
        let version = input.version;
        let Some((mesh, bounds)) = input.into_mesh() else {
            if let Some(publication) = entry.and_then(|entry| entry.publication) {
                retire(world, &mut runtime, publication);
            }
            runtime.rejected += 1;
            runtime.entries.insert(
                source,
                Entry {
                    stamp: Some(stamp),
                    config,
                    publication: None,
                },
            );
            continue;
        };
        let vertex_count = mesh.vertex_count() as u32;
        let mut previous = entry.and_then(|entry| entry.publication);
        if previous
            .as_ref()
            .is_some_and(|publication| publication.binding.geometry != config.geometry)
        {
            retire(world, &mut runtime, previous.take().unwrap());
        }
        let handle = if runtime.server {
            let server = world.resource::<AssetServer>();
            if let Some(publication) = &previous {
                server
                    .replace_runtime(&publication.handle, mesh, [])
                    .ok()
                    .map(|()| publication.handle.clone())
            } else {
                server.insert_runtime(mesh, []).ok()
            }
        } else {
            let assets = world.resource_mut::<Assets<Mesh>>();
            if let Some(publication) = &previous {
                assets
                    .fulfill(publication.binding.mesh, mesh)
                    .then(|| publication.handle.clone())
            } else {
                Some(assets.insert(mesh))
            }
        };
        let Some(handle) = handle else {
            if let Some(publication) = previous {
                retire(world, &mut runtime, publication);
            }
            runtime.rejected += 1;
            // Retry publication failures rather than memoizing them as bad geometry.
            runtime.entries.insert(
                source,
                Entry {
                    stamp: None,
                    config,
                    publication: None,
                },
            );
            continue;
        };
        let record = GeometryRecord {
            handle: config.geometry,
            revision,
            vertex_buffer_class: config.vertex_buffer_class,
            index_buffer_class: 0,
            primitive_start: 0,
            primitive_count: 1,
            lods: vec![GeometryLodRecord {
                level: 0,
                primitive_kind: GeometryPrimitiveKind::Indexed,
                element_count,
                first_element: 0,
                base_vertex: 0,
                vertex_count,
                screen_error: 0.0,
                resident: true,
                fallback: true,
            }],
        };
        let proxy = previous
            .as_ref()
            .map(|publication| publication.binding.proxy)
            .filter(|proxy| world.get_entity(*proxy).is_ok())
            .unwrap_or_else(|| world.spawn(()));
        world.insert(
            proxy,
            (renderable(config), bounds, GlobalTransform::IDENTITY),
        );
        world
            .resource_mut::<PrismRenderScene>()
            .insert_geometry(GeometryLodChain {
                geometry: config.geometry,
                lods: vec![GeometryLod {
                    level: 0,
                    screen_error: 0.0,
                    resident: true,
                    fallback: true,
                }],
            });
        runtime
            .changes
            .push(GeometryChange::Upsert(record.clone(), handle.id()));
        let binding = PhysicsSurfaceBinding {
            proxy,
            mesh: handle.id(),
            geometry: config.geometry,
            epoch,
            revision: snapshot_revision,
            version,
        };
        // Advance only after a successful asset write. Failed writes remain
        // retryable without consuming the final available native revision.
        runtime.geometry_revisions.insert(config.geometry, revision);
        runtime.entries.insert(
            source,
            Entry {
                stamp: Some(stamp),
                config,
                publication: Some(Publication {
                    binding,
                    handle,
                    record,
                }),
            },
        );
        runtime.publications += 1;
    }
    if !runtime.pending_releases.is_empty() {
        // One normal reclamation point per frame, including frames after the
        // final surface vanished. This also completes deferred grace windows.
        let server = world.resource::<AssetServer>();
        server.collect_releases();
        runtime
            .pending_releases
            .retain(|id| server.with_asset::<Mesh, _>(*id, |_| ()).is_some());
    }
    world.insert_resource(runtime);
}

fn renderable(config: PhysicsSurface) -> PrismRenderable {
    PrismRenderable {
        geometry: config.geometry,
        material: config.material,
        render_layers: config.render_layers,
        flags: config.flags,
    }
}

fn reconcile_surface_geometry(
    registry: &mut SceneRegistry,
    ownership: &mut RenderSurfaceOwnership,
    record: &GeometryRecord,
    mesh: AssetId<Mesh>,
) -> bool {
    let geometry = record.handle;
    let occupied = registry
        .geometry_at_index(geometry.index)
        .is_some_and(|current| {
            current.handle != geometry
                || ownership
                    .geometries
                    .get(&geometry)
                    .is_none_or(|owned| registry.geometry_mesh(geometry) != Some(*owned))
        });
    if occupied {
        // A render-only producer may have taken this slot since our last
        // extraction. Leave its resources untouched. Visibility may still
        // contain the proxy, but queue resolution fails closed without our
        // matching geometry registration.
        return false;
    }
    if registry.geometry(geometry) == Some(record) && registry.geometry_mesh(geometry) == Some(mesh)
    {
        return true;
    }
    let old_class = registry
        .geometry(geometry)
        .map(|previous| previous.vertex_buffer_class);
    let class = record.vertex_buffer_class;
    registry.insert_geometry(record.clone());
    registry.bind_geometry_mesh(geometry, mesh);
    ownership.geometries.insert(geometry, mesh);
    if let Some(old_class) = old_class.filter(|previous| *previous != class) {
        if !registry
            .geometry_records()
            .any(|record| record.vertex_buffer_class == old_class)
        {
            registry.mesh_classes.remove(&old_class);
        }
    }
    true
}

fn extract_physics_surfaces(main: &mut World, render: &mut World) {
    let changes = core::mem::take(&mut main.resource_mut::<PhysicsSurfaceRuntime>().changes);
    let mut ownership = render
        .remove_resource::<RenderSurfaceOwnership>()
        .unwrap_or_default();
    let registry = render.resource_mut::<SceneRegistry>();
    for change in changes {
        match change {
            GeometryChange::Remove(geometry, mesh) => {
                if ownership.geometries.get(&geometry) == Some(&mesh) {
                    ownership.geometries.remove(&geometry);
                    if registry.geometry_mesh(geometry) == Some(mesh) {
                        let class = registry
                            .geometry(geometry)
                            .map(|record| record.vertex_buffer_class);
                        registry.remove_geometry(geometry);
                        registry.mesh_bindings.remove(&geometry);
                        if let Some(class) = class {
                            if !registry
                                .geometry_records()
                                .any(|record| record.vertex_buffer_class == class)
                            {
                                registry.mesh_classes.remove(&class);
                            }
                        }
                    }
                }
            }
            GeometryChange::Upsert(record, mesh) => {
                reconcile_surface_geometry(registry, &mut ownership, &record, mesh);
            }
        }
    }
    {
        let runtime = main.resource::<PhysicsSurfaceRuntime>();
        for entry in runtime.entries.values() {
            if let Some(publication) = entry.publication.as_ref() {
                // Retry registration from the existing publication even when
                // its snapshot/config is unchanged. Only metadata is checked
                // on an unchanged frame: no asset writes or mesh-array clones.
                reconcile_surface_geometry(
                    registry,
                    &mut ownership,
                    &publication.record,
                    publication.binding.mesh,
                );
            }
        }
    }
    render.insert_resource(ownership);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use prism_physics_ecs::core::mpm::{Grid, MaterialPoints, MpmConfig, MpmMaterial, MpmSolver};
    use prism_physics_ecs::core::reconstruct::SurfaceMesh;
    use prism_physics_ecs::Vec3 as PhysicsVec3;

    fn fixture() -> (World, Entity) {
        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        world.insert_resource(PrismRenderScene::default());
        world.insert_resource(PhysicsSurfaceRuntime::default());
        let mut mesh = SurfaceMesh::new();
        mesh.positions = vec![PhysicsVec3::ZERO, PhysicsVec3::X, PhysicsVec3::Y];
        mesh.normals = vec![PhysicsVec3::Z; 3];
        mesh.indices = vec![0, 1, 2];
        let source = world.spawn((
            PhysicsSurface::new(GeometryHandle::new(1, 1), SceneMaterialHandle::new(1, 1), 5),
            MpmBinding::cpu(MpmSolver::new(
                MaterialPoints::new(),
                Grid::new(4, 4, 4, 0.1, PhysicsVec3::ZERO),
                MpmMaterial::default(),
                MpmConfig::new(0.001, PhysicsVec3::ZERO),
            ))
            .with_surface_reconstruction(Default::default()),
            MpmSurfaceSnapshot {
                epoch: 1,
                revision: 1,
                version: 1,
                tick: 1,
                mesh: Arc::new(mesh),
            },
        ));
        publish_surfaces(&mut world);
        (world, source)
    }

    #[test]
    fn exhausted_geometry_revision_retires_without_wrap_and_requires_fresh_handle() {
        let (mut world, source) = fixture();
        let old = world
            .resource::<PhysicsSurfaceRuntime>()
            .binding(source)
            .unwrap();
        world
            .resource_mut::<PhysicsSurfaceRuntime>()
            .geometry_revisions
            .insert(old.geometry, u32::MAX);
        world
            .get_mut::<MpmSurfaceSnapshot>(source)
            .unwrap()
            .revision = 2;
        publish_surfaces(&mut world);
        assert!(world
            .resource::<PhysicsSurfaceRuntime>()
            .binding(source)
            .is_none());
        assert_eq!(
            world.resource::<PhysicsSurfaceRuntime>().geometry_revisions[&old.geometry],
            u32::MAX
        );
        assert!(world.get_entity(old.proxy).is_err());
        assert!(world.resource::<Assets<Mesh>>().get(old.mesh).is_none());
        world
            .get_mut::<MpmSurfaceSnapshot>(source)
            .unwrap()
            .revision = 3;
        publish_surfaces(&mut world);
        assert!(world
            .resource::<PhysicsSurfaceRuntime>()
            .binding(source)
            .is_none());
        // A new generation is a fresh caller-owned reservation, even at the
        // same stable GPU slot. The old generation is already tombstoned.
        world.get_mut::<PhysicsSurface>(source).unwrap().geometry = GeometryHandle::new(1, 2);
        publish_surfaces(&mut world);
        let runtime = world.resource::<PhysicsSurfaceRuntime>();
        assert!(runtime.binding(source).is_some());
        assert_eq!(runtime.geometry_revisions[&GeometryHandle::new(1, 2)], 1);
    }

    #[test]
    fn exhausted_reservation_survives_source_retirement_and_geometry_round_trip() {
        for reason in 0..6 {
            let (mut world, source) = fixture();
            let old = world
                .resource::<PhysicsSurfaceRuntime>()
                .binding(source)
                .unwrap();
            let authored = world.get::<MpmBinding>(source).unwrap().clone();
            let config = *world.get::<PhysicsSurface>(source).unwrap();
            let snapshot = world.get::<MpmSurfaceSnapshot>(source).unwrap().clone();
            world
                .resource_mut::<PhysicsSurfaceRuntime>()
                .geometry_revisions
                .insert(old.geometry, u32::MAX);
            world
                .get_mut::<MpmSurfaceSnapshot>(source)
                .unwrap()
                .revision += 1;
            publish_surfaces(&mut world);
            assert!(world
                .resource::<PhysicsSurfaceRuntime>()
                .binding(source)
                .is_none());

            match reason {
                0 => world.get_mut::<PhysicsSurface>(source).unwrap().enabled = false,
                1 => {
                    world.remove::<PhysicsSurface>(source);
                }
                2 => world.get_mut::<MpmBinding>(source).unwrap().surface = None,
                3 => {
                    world.remove::<MpmBinding>(source);
                }
                4 => {
                    world.remove::<MpmSurfaceSnapshot>(source);
                }
                _ => {
                    world.despawn(source);
                }
            }
            publish_surfaces(&mut world);
            assert!(world.resource::<PhysicsSurfaceRuntime>().entries.is_empty());
            let source = if reason == 5 {
                world.spawn((authored, config, snapshot))
            } else {
                world.insert(source, (authored, config, snapshot));
                source
            };
            publish_surfaces(&mut world);
            assert!(world
                .resource::<PhysicsSurfaceRuntime>()
                .binding(source)
                .is_none());
            // Resetting the MPM epoch/revision is not a new geometry identity.
            world.get_mut::<MpmSurfaceSnapshot>(source).unwrap().epoch += 1;
            publish_surfaces(&mut world);
            assert!(world
                .resource::<PhysicsSurfaceRuntime>()
                .binding(source)
                .is_none());
            assert!(world.resource::<Assets<Mesh>>().get(old.mesh).is_none());

            let fresh = GeometryHandle::new(old.geometry.index, old.geometry.generation + 1);
            world.get_mut::<PhysicsSurface>(source).unwrap().geometry = fresh;
            publish_surfaces(&mut world);
            let fresh_binding = world
                .resource::<PhysicsSurfaceRuntime>()
                .binding(source)
                .unwrap();
            assert_eq!(
                world.resource::<PhysicsSurfaceRuntime>().geometry_revisions[&fresh],
                1
            );
            world.get_mut::<PhysicsSurface>(source).unwrap().geometry = old.geometry;
            publish_surfaces(&mut world);
            let runtime = world.resource::<PhysicsSurfaceRuntime>();
            assert!(runtime.binding(source).is_none());
            assert_eq!(runtime.geometry_revisions[&old.geometry], u32::MAX);
            assert_eq!(runtime.geometry_revisions[&fresh], 1);
            assert!(world.get_entity(fresh_binding.proxy).is_err());
            assert!(world
                .resource::<Assets<Mesh>>()
                .get(fresh_binding.mesh)
                .is_none());
            assert!(world
                .resource::<PrismRenderScene>()
                .geometry_records()
                .next()
                .is_none());
        }
    }

    #[test]
    fn failed_asset_write_does_not_consume_last_native_revision() {
        let (mut world, source) = fixture();
        let old = world
            .resource::<PhysicsSurfaceRuntime>()
            .binding(source)
            .unwrap();
        world
            .resource_mut::<PhysicsSurfaceRuntime>()
            .geometry_revisions
            .insert(old.geometry, u32::MAX - 1);
        world.resource_mut::<Assets<Mesh>>().remove(old.mesh);
        world
            .get_mut::<MpmSurfaceSnapshot>(source)
            .unwrap()
            .revision += 1;
        publish_surfaces(&mut world);
        let runtime = world.resource::<PhysicsSurfaceRuntime>();
        assert!(runtime.binding(source).is_none());
        assert_eq!(runtime.geometry_revisions[&old.geometry], u32::MAX - 1);
        assert_eq!(runtime.entries[&source].stamp, None);

        // Unchanged snapshot retries successfully at MAX, then deduplicates.
        publish_surfaces(&mut world);
        let runtime = world.resource::<PhysicsSurfaceRuntime>();
        let recovered = runtime.binding(source).unwrap();
        assert_ne!(recovered.mesh, old.mesh);
        assert_eq!(runtime.geometry_revisions[&old.geometry], u32::MAX);
        assert!(
            matches!(runtime.changes.last(), Some(GeometryChange::Upsert(record, _)) if record.revision == u32::MAX)
        );
        let publications = runtime.publications;
        publish_surfaces(&mut world);
        assert_eq!(
            world.resource::<PhysicsSurfaceRuntime>().binding(source),
            Some(recovered)
        );
        assert_eq!(
            world.resource::<PhysicsSurfaceRuntime>().publications,
            publications
        );

        world
            .get_mut::<MpmSurfaceSnapshot>(source)
            .unwrap()
            .revision += 1;
        publish_surfaces(&mut world);
        assert!(world
            .resource::<PhysicsSurfaceRuntime>()
            .binding(source)
            .is_none());
        assert_eq!(
            world.resource::<PhysicsSurfaceRuntime>().geometry_revisions[&old.geometry],
            u32::MAX
        );
    }

    #[test]
    fn retired_reservation_retries_conflict_without_mutating_external_geometry() {
        let (mut world, source) = fixture();
        let old = world
            .resource::<PhysicsSurfaceRuntime>()
            .binding(source)
            .unwrap();
        world.get_mut::<PhysicsSurface>(source).unwrap().enabled = false;
        publish_surfaces(&mut world);
        let external = GeometryLodChain {
            geometry: GeometryHandle::new(old.geometry.index, old.geometry.generation + 1),
            lods: vec![GeometryLod {
                level: 0,
                screen_error: 0.25,
                resident: true,
                fallback: true,
            }],
        };
        world
            .resource_mut::<PrismRenderScene>()
            .insert_geometry(external.clone());
        let epoch = world.resource::<PrismRenderScene>().geometry_epoch();
        world.get_mut::<PhysicsSurface>(source).unwrap().enabled = true;
        for _ in 0..2 {
            publish_surfaces(&mut world);
            let runtime = world.resource::<PhysicsSurfaceRuntime>();
            assert!(runtime.binding(source).is_none());
            assert_eq!(runtime.geometry_revisions[&old.geometry], 1);
            assert_eq!(runtime.geometry_revisions.len(), 1);
            assert_eq!(runtime.entries[&source].stamp, None);
            let scene = world.resource::<PrismRenderScene>();
            assert_eq!(scene.geometry_epoch(), epoch);
            assert_eq!(
                scene.geometry_records().collect::<Vec<_>>(),
                vec![&external]
            );
        }
        // Only the external owner removes its reservation. The exact same
        // waiting snapshot now retries and continues this plugin's sequence.
        world
            .resource_mut::<PrismRenderScene>()
            .remove_geometry(external.geometry);
        publish_surfaces(&mut world);
        let runtime = world.resource::<PhysicsSurfaceRuntime>();
        assert!(runtime.binding(source).is_some());
        assert_eq!(runtime.geometry_revisions[&old.geometry], 2);
    }
}
