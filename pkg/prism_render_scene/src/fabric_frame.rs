//! Lower the retained render-world scene into the Render Fabric frame contract.
//!
//! `FrameRenderItem` is intentionally smaller than a scene instance. Geometry
//! and material handles remain in the persistent [`RenderGpuScene`] mirror;
//! this module only emits the per-frame identity, temporal classification and
//! the real value payload needed by the first surface slice.

use bevy_ecs::{
    prelude::{Query, Res, ResMut, Resource},
    schedule::SystemSet,
};
use prism_particle_render::ParticleFabricFrame;
use prism_render_architecture::{
    gpu_scene::{SceneHandle, SceneMaterialHandle},
    motion::MotionSource,
    render_fabric::{
        DomainPayload, FrameRenderItem, PayloadRole, PayloadValue, RenderDomain,
        RenderFabricFrame as SharedRenderFabricFrame,
        RenderFabricFrameError as SharedRenderFabricFrameError, RenderObjectId, ValuePayload,
    },
};
use thiserror::Error;

use crate::{
    extract::ExtractedSceneInstance, fabric_domains::FabricDomainFrame,
    geometry::RenderGeometryRegistry, scene::RenderGpuScene,
};

/// The first real payload role emitted by the scene adapter.
///
/// Bounds are an inline value because they are not a graph resource. The
/// geometry and material rows referenced by the scene handle stay in the
/// persistent GPU Scene tables.
pub const SURFACE_BOUNDS_PAYLOAD_ROLE: PayloadRole = PayloadRole(0);

/// Bevy resource owning the shared, validated Render Fabric frame.
#[derive(Resource, Clone, Debug, Default, PartialEq)]
pub struct RenderFabricFrame {
    shared: SharedRenderFabricFrame,
}

/// Stable render-schedule anchors for domain producers and shared-frame
/// publication.
#[derive(SystemSet, Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum RenderFabricSystems {
    /// Hair, Volume, and Decal owners publish current-frame contributions here.
    CollectDomainContributions,
    /// Surface extraction drains the contributions and publishes one frame.
    BuildFrame,
}

/// One-shot Hair, Volume, and Decal contributions waiting for the shared frame.
///
/// Producers publish a validated [`FabricDomainFrame`] every frame in which
/// they are active. The build system drains this resource exactly once, so a
/// removed producer cannot leave stale items in a later frame.
#[derive(Resource, Clone, Debug, Default, PartialEq)]
pub struct FabricDomainContributions {
    pending: Option<SharedRenderFabricFrame>,
    rejection: Option<FabricDomainAggregationError>,
}

impl FabricDomainContributions {
    /// Adds one producer's current-frame output. Multiple producers may publish
    /// the same frame; cross-producer identity/role collisions reject and clear
    /// the whole domain batch.
    pub fn publish(
        &mut self,
        contribution: FabricDomainFrame,
    ) -> Result<(), FabricDomainAggregationError> {
        if let Some(error) = self.rejection {
            return Err(error);
        }

        let incoming_frame = contribution.frame();
        let Some(existing) = self.pending.take() else {
            return match SharedRenderFabricFrame::from_items(
                incoming_frame,
                contribution.into_items(),
            ) {
                Ok(frame) => {
                    self.pending = Some(frame);
                    Ok(())
                }
                Err(error) => {
                    Err(self.reject(FabricDomainAggregationError::InvalidContribution(error)))
                }
            };
        };

        if existing.frame() != incoming_frame {
            return Err(
                self.reject(FabricDomainAggregationError::MixedSourceFrames {
                    retained: existing.frame(),
                    incoming: incoming_frame,
                }),
            );
        }

        let mut items = existing.into_items();
        items.extend(contribution.into_items());
        match SharedRenderFabricFrame::from_items(incoming_frame, items) {
            Ok(frame) => {
                self.pending = Some(frame);
                Ok(())
            }
            Err(error) => {
                Err(self.reject(FabricDomainAggregationError::InvalidContribution(error)))
            }
        }
    }

    fn reject(&mut self, error: FabricDomainAggregationError) -> FabricDomainAggregationError {
        self.pending = None;
        self.rejection = Some(error);
        error
    }

    fn drain_for_frame(
        &mut self,
        requested: u64,
    ) -> Result<Vec<FrameRenderItem>, FabricDomainAggregationError> {
        if let Some(error) = self.rejection.take() {
            self.pending = None;
            return Err(error);
        }
        let Some(frame) = self.pending.take() else {
            return Ok(Vec::new());
        };
        if frame.frame() != requested {
            return Err(FabricDomainAggregationError::PendingFrameMismatch {
                requested,
                actual: frame.frame(),
            });
        }
        Ok(frame.into_items())
    }
}

/// Observable result of the most recent production-frame aggregation.
#[derive(Resource, Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FabricDomainAggregationStatus {
    frame: u64,
    accepted_items: usize,
    rejection: Option<FabricDomainAggregationError>,
}

impl FabricDomainAggregationStatus {
    #[must_use]
    pub const fn frame(&self) -> u64 {
        self.frame
    }

    #[must_use]
    pub const fn accepted_items(&self) -> usize {
        self.accepted_items
    }

    #[must_use]
    pub const fn rejection(&self) -> Option<FabricDomainAggregationError> {
        self.rejection
    }

    /// Frame number domain producers must publish during the next collection
    /// set. `None` means the render-world clock has exhausted `u64`.
    #[must_use]
    pub const fn next_frame(&self) -> Option<u64> {
        self.frame.checked_add(1)
    }

    fn publish(
        &mut self,
        frame: u64,
        accepted_items: usize,
        rejection: Option<FabricDomainAggregationError>,
    ) {
        self.frame = frame;
        self.accepted_items = accepted_items;
        self.rejection = rejection;
    }
}

/// Monotonic render-world frame identity used by the Fabric extraction seam.
#[derive(Resource, Clone, Copy, Debug, Default)]
pub(crate) struct RenderFabricFrameClock(u64);

/// Builds the frame-local Fabric items after scene changes and geometry
/// registrations have been applied for this render frame.
pub(crate) fn build_render_fabric_frame_system(
    instances: Query<&ExtractedSceneInstance>,
    scene: Res<RenderGpuScene>,
    geometry: Res<RenderGeometryRegistry>,
    mut clock: ResMut<RenderFabricFrameClock>,
    mut contributions: ResMut<FabricDomainContributions>,
    mut aggregation: ResMut<FabricDomainAggregationStatus>,
    mut frame: ResMut<RenderFabricFrame>,
) {
    let Some(next_frame) = clock.0.checked_add(1) else {
        // Never reuse the last successful frame as a fresh publication. Drop
        // pending contributions too, including a producer's latched rejection.
        *contributions = FabricDomainContributions::default();
        frame.shared.clear(clock.0);
        aggregation.publish(
            clock.0,
            0,
            Some(FabricDomainAggregationError::FrameClockExhausted),
        );
        return;
    };
    clock.0 = next_frame;
    let (additional, mut rejection) = match contributions.drain_for_frame(clock.0) {
        Ok(items) => (items, None),
        Err(error) => (Vec::new(), Some(error)),
    };
    let accepted_items = additional.len();
    if let Err(error) = frame.rebuild(clock.0, instances.iter(), &scene, &geometry, &additional) {
        // Rebuild has already discarded both old and partial items. Surface
        // extraction can fail independently of domains; do not retry the same
        // invalid scene or publish only a successful prefix of this frame.
        rejection = Some(FabricDomainAggregationError::SharedFrame(error));
    }
    aggregation.publish(
        clock.0,
        if rejection.is_none() {
            accepted_items
        } else {
            0
        },
        rejection,
    );
}

impl RenderFabricFrame {
    /// Builds the first surface frame from the actual render-world scene.
    pub fn from_instances<'a, I>(
        frame: u64,
        instances: I,
        scene: &RenderGpuScene,
        geometry: &RenderGeometryRegistry,
    ) -> Result<Self, RenderFabricFrameError>
    where
        I: IntoIterator<Item = &'a ExtractedSceneInstance>,
    {
        let mut result = Self::default();
        result.rebuild(frame, instances, scene, geometry, &[])?;
        Ok(result)
    }

    /// Builds the shared frame from real Surface extraction and an immutable
    /// Hair, Volume, and Decal source frame. Both sources must describe the
    /// same render frame.
    pub fn from_instances_with_domain_frame<'a, I>(
        frame: u64,
        instances: I,
        scene: &RenderGpuScene,
        geometry: &RenderGeometryRegistry,
        domains: &FabricDomainFrame,
    ) -> Result<Self, RenderFabricFrameError>
    where
        I: IntoIterator<Item = &'a ExtractedSceneInstance>,
    {
        ensure_source_frame(frame, domains.frame(), "Hair/Volume/Decal")?;
        let mut result = Self::default();
        result.rebuild(frame, instances, scene, geometry, domains.items())?;
        Ok(result)
    }

    /// Frame number used to produce this transient item list.
    pub const fn frame(&self) -> u64 {
        self.shared.frame()
    }

    /// Validated items retaining their Surface or domain-owned identities.
    pub fn items(&self) -> &[FrameRenderItem] {
        self.shared.items()
    }

    pub fn is_empty(&self) -> bool {
        self.shared.is_empty()
    }

    pub fn len(&self) -> usize {
        self.shared.len()
    }

    /// Stream lowering directly into the retained shared allocation. A failed
    /// scene lookup must discard the valid prefix just like shared validation.
    fn rebuild<'a, I>(
        &mut self,
        frame: u64,
        instances: I,
        scene: &RenderGpuScene,
        geometry: &RenderGeometryRegistry,
        additional: &[FrameRenderItem],
    ) -> Result<(), RenderFabricFrameError>
    where
        I: IntoIterator<Item = &'a ExtractedSceneInstance>,
    {
        let mut extraction_error = None;
        let items = instances
            .into_iter()
            .map(|instance| lower_scene_instance(instance, scene, geometry))
            .chain(additional.iter().copied().map(Ok))
            .map_while(|result| match result {
                Ok(item) => Some(item),
                Err(error) => {
                    extraction_error = Some(error);
                    None
                }
            });
        let result = self.shared.replace(frame, items);
        if let Some(error) = extraction_error {
            self.shared.clear(frame);
            return Err(error);
        }
        result.map_err(Into::into)
    }
}

/// Build the frame item list without requiring a temporary wrapper at the
/// caller. This is the render-world entry point for the first slice.
pub fn build_render_fabric_frame<'a, I>(
    frame: u64,
    instances: I,
    scene: &RenderGpuScene,
    geometry: &RenderGeometryRegistry,
) -> Result<RenderFabricFrame, RenderFabricFrameError>
where
    I: IntoIterator<Item = &'a ExtractedSceneInstance>,
{
    RenderFabricFrame::from_instances(frame, instances, scene, geometry)
}

/// Builds the shared frame from Surface scene instances and a real particle
/// producer output. Visibility may select only the Surface identities it
/// understands, while Fabric recorders can consume both domains.
pub fn build_render_fabric_frame_with_particles<'a, I>(
    frame: u64,
    instances: I,
    scene: &RenderGpuScene,
    geometry: &RenderGeometryRegistry,
    particles: &ParticleFabricFrame,
) -> Result<RenderFabricFrame, RenderFabricFrameError>
where
    I: IntoIterator<Item = &'a ExtractedSceneInstance>,
{
    ensure_source_frame(frame, particles.frame(), "Particle")?;
    let mut result = RenderFabricFrame::default();
    result.rebuild(frame, instances, scene, geometry, particles.items())?;
    Ok(result)
}

fn ensure_source_frame(
    requested: u64,
    source: u64,
    source_name: &'static str,
) -> Result<(), RenderFabricFrameError> {
    if requested != source {
        return Err(RenderFabricFrameError::SourceFrameMismatch {
            source_name,
            requested,
            actual: source,
        });
    }
    Ok(())
}

/// Convert one committed render-world instance into a real Fabric item.
pub fn frame_render_item(
    instance: &ExtractedSceneInstance,
    scene: &RenderGpuScene,
    geometry: &RenderGeometryRegistry,
) -> Result<FrameRenderItem, RenderFabricFrameError> {
    // The standalone constructor uses the same shared validation as a frame.
    // Production rebuilds stream the lowering below without a per-item frame.
    let frame = RenderFabricFrame::from_instances(0, [instance], scene, geometry)?;
    Ok(frame.items()[0])
}

fn lower_scene_instance(
    instance: &ExtractedSceneInstance,
    scene: &RenderGpuScene,
    geometry: &RenderGeometryRegistry,
) -> Result<FrameRenderItem, RenderFabricFrameError> {
    let handle = instance
        .handle
        .ok_or(RenderFabricFrameError::UncommittedInstance)?;
    let record = scene
        .mirror()
        .get(handle)
        .ok_or(RenderFabricFrameError::StaleSceneHandle { handle })?;

    if let Some(expected) = instance.geometry
        && expected != record.geometry
    {
        return Err(RenderFabricFrameError::GeometryHandleMismatch {
            handle,
            extracted: expected,
            scene: record.geometry,
        });
    }
    if instance.material != SceneMaterialHandle::default() && instance.material != record.material {
        return Err(RenderFabricFrameError::MaterialHandleMismatch {
            handle,
            extracted: instance.material,
            scene: record.material,
        });
    }
    if geometry.record(record.geometry).is_none() {
        return Err(RenderFabricFrameError::MissingGeometry {
            handle,
            geometry: record.geometry,
        });
    }
    if !record.material.is_valid() {
        return Err(RenderFabricFrameError::InvalidMaterial {
            handle,
            material: record.material,
        });
    }

    let bounds = record.bounds;
    let min = [
        bounds.center[0] - bounds.half_extents[0],
        bounds.center[1] - bounds.half_extents[1],
        bounds.center[2] - bounds.half_extents[2],
    ];
    let max = [
        bounds.center[0] + bounds.half_extents[0],
        bounds.center[1] + bounds.half_extents[1],
        bounds.center[2] + bounds.half_extents[2],
    ];
    Ok(FrameRenderItem {
        object_id: RenderObjectId::Surface(handle),
        domain: RenderDomain::Surface,
        // The first slice has no independent history allocator yet. The scene
        // slot is the stable stream key; the generational scene handle still
        // guards stale identity when a slot is recycled.
        history_key: handle.index,
        // The retained scene currently exposes one current/previous rigid
        // transform pair, so Rigid is the truthful classification for this
        // slice. Skinned/particle sources need their own extracted contracts.
        motion_source: MotionSource::Rigid,
        payload: DomainPayload::Value(ValuePayload {
            value: PayloadValue::Bounds { min, max },
            role: SURFACE_BOUNDS_PAYLOAD_ROLE,
        }),
    })
}

#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum RenderFabricFrameError {
    #[error(
        "{source_name} extraction frame {actual} does not match requested shared frame {requested}"
    )]
    SourceFrameMismatch {
        source_name: &'static str,
        requested: u64,
        actual: u64,
    },
    #[error("render-world instance has no committed GPU Scene handle")]
    UncommittedInstance,
    #[error("GPU Scene handle {handle:?} is stale or absent from the mirror")]
    StaleSceneHandle { handle: SceneHandle },
    #[error("scene handle {handle:?} has no resident geometry record for {geometry:?}")]
    MissingGeometry {
        handle: SceneHandle,
        geometry: prism_render_architecture::gpu_scene::GeometryHandle,
    },
    #[error(
        "scene handle {handle:?} extracted geometry {extracted:?}, but the mirror owns {scene:?}"
    )]
    GeometryHandleMismatch {
        handle: SceneHandle,
        extracted: prism_render_architecture::gpu_scene::GeometryHandle,
        scene: prism_render_architecture::gpu_scene::GeometryHandle,
    },
    #[error(
        "scene handle {handle:?} extracted material {extracted:?}, but the mirror owns {scene:?}"
    )]
    MaterialHandleMismatch {
        handle: SceneHandle,
        extracted: SceneMaterialHandle,
        scene: SceneMaterialHandle,
    },
    #[error("scene handle {handle:?} has an invalid material handle {material:?}")]
    InvalidMaterial {
        handle: SceneHandle,
        material: SceneMaterialHandle,
    },
    #[error("scene handle {handle:?} has non-finite bounds")]
    NonFiniteBounds { handle: SceneHandle },
    #[error(
        "render item {object:?}/{domain:?}/history {history_key}/role {role:?} appears more than once in one Fabric frame"
    )]
    DuplicateItem {
        object: RenderObjectId,
        domain: RenderDomain,
        history_key: u32,
        role: PayloadRole,
    },
    #[error(transparent)]
    InvalidFrame(SharedRenderFabricFrameError),
}

#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum FabricDomainAggregationError {
    #[error("render Fabric frame clock exhausted u64; no new frame can be published")]
    FrameClockExhausted,
    #[error("domain contributors published mixed source frames {retained} and {incoming}")]
    MixedSourceFrames { retained: u64, incoming: u64 },
    #[error("pending domain frame {actual} does not match requested shared frame {requested}")]
    PendingFrameMismatch { requested: u64, actual: u64 },
    #[error("domain contribution failed shared validation: {0}")]
    InvalidContribution(SharedRenderFabricFrameError),
    #[error("domain contribution conflicted with the shared Surface frame: {0}")]
    SharedFrame(RenderFabricFrameError),
}

impl From<SharedRenderFabricFrameError> for RenderFabricFrameError {
    fn from(error: SharedRenderFabricFrameError) -> Self {
        match error {
            SharedRenderFabricFrameError::DuplicateItem {
                object,
                domain,
                history_key,
                role,
            } => Self::DuplicateItem {
                object,
                domain,
                history_key,
                role,
            },
            SharedRenderFabricFrameError::NonFiniteValue {
                object: RenderObjectId::Surface(handle),
                role: SURFACE_BOUNDS_PAYLOAD_ROLE,
            } => Self::NonFiniteBounds { handle },
            error => Self::InvalidFrame(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use bevy_asset::{Assets, RenderAssetUsages};
    use bevy_ecs::{entity::Entity, system::RunSystemOnce, world::FromWorld, world::World};
    use bevy_mesh::{Mesh, Mesh3d, PrimitiveTopology};
    use bevy_render::sync_world::MainEntity;
    use bevy_transform::components::GlobalTransform;
    use prism_math::Mat4;
    use prism_render_architecture::{
        deformation::DeformationHandle,
        geometry::{GeometryLodRecord, GeometryRecord},
        gpu_scene::{
            GeometryHandle, InstanceRecord, SceneBounds, SceneMaterialHandle, SceneOperation,
            SceneTransactionBuilder, SceneTransform,
        },
        hair::{HairGroup, HairGroupHandle, HairLodTier},
        render_fabric::DomainObjectHandle,
        volumetric::{
            budget::{VolumetricJobKind, VolumetricJobRequest, VolumetricPlan},
            CloudLayerHandle,
        },
    };
    use prism_render_shading::gi::decal::DecalProjector;

    use super::*;
    use crate::buffers::GpuSceneBuffers;
    use crate::fabric_domains::{
        DecalDomainInput, DomainFrameIdentity, FabricDomainFrame, HairDomainInput,
        VolumeDomainInput,
    };

    fn committed_scene() -> (
        RenderGpuScene,
        RenderGeometryRegistry,
        ExtractedSceneInstance,
    ) {
        committed_scene_with_bounds(SceneBounds {
            center: [2.0, 3.0, 4.0],
            radius: 5.0,
            half_extents: [1.0, 2.0, 3.0],
            _padding: 0.0,
        })
    }

    fn committed_scene_with_bounds(
        bounds: SceneBounds,
    ) -> (
        RenderGpuScene,
        RenderGeometryRegistry,
        ExtractedSceneInstance,
    ) {
        let mut assets = Assets::<Mesh>::default();
        let mesh = assets.add(Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        ));
        let geometry_handle = GeometryHandle::new(7, 1);
        let material_handle = SceneMaterialHandle::new(11, 3);
        let mut geometry = RenderGeometryRegistry::default();
        assert!(geometry.upsert(
            mesh.id(),
            GeometryRecord {
                handle: geometry_handle,
                lods: vec![GeometryLodRecord {
                    level: 0,
                    resident: true,
                    fallback: true,
                    ..Default::default()
                }],
                ..Default::default()
            },
        ));

        let mut scene = RenderGpuScene::new(16);
        let scene_handle = scene.allocate().expect("scene slot");
        assert!(scene.bind_geometry_mesh(geometry_handle, mesh.id()));
        let record = InstanceRecord {
            current_transform: SceneTransform::IDENTITY,
            previous_transform: SceneTransform::IDENTITY,
            bounds,
            geometry: geometry_handle,
            material: material_handle,
            render_layers: 1,
            flags: 0,
        };
        let mut transaction_builder = SceneTransactionBuilder::for_producer(1, 1, 1);
        transaction_builder.push(SceneOperation::Create {
            handle: scene_handle,
            record,
        });
        let transaction = transaction_builder.finish();
        let mut world = World::new();
        let mut buffers = GpuSceneBuffers::from_world(&mut world);
        let report = scene.apply_transaction(&mut buffers, &transaction);
        assert!(report.errors.is_empty());

        let extracted = ExtractedSceneInstance {
            main_entity: MainEntity::from(Entity::from_raw_u32(42).unwrap()),
            handle: Some(scene_handle),
            transform: GlobalTransform::IDENTITY,
            bounds: None,
            mesh: Mesh3d(mesh.clone()),
            lod_meshes: Vec::new(),
            geometry: Some(geometry_handle),
            material: material_handle,
            material_asset: None,
            flags: 0,
            render_layers: 1,
        };
        (scene, geometry, extracted)
    }

    fn all_domain_frame(frame: u64) -> FabricDomainFrame {
        let groom = HairGroup {
            handle: HairGroupHandle(4),
            guide_strand_count: 2,
            max_render_strands: 8,
            segments_per_strand: 4,
            deformation: DeformationHandle(6),
            native_form: HairLodTier::Strands,
        };
        let layer = CloudLayerHandle(5);
        let plan = VolumetricPlan {
            scheduled: vec![VolumetricJobRequest {
                handle: layer,
                kind: VolumetricJobKind::Raymarch,
                cost: 10,
                priority: 3,
            }],
            ..Default::default()
        };
        let identity = |index, history_key| DomainFrameIdentity {
            object: DomainObjectHandle::new(index, 1),
            history_key,
            motion_source: MotionSource::Rigid,
        };
        let projector = DecalProjector::new(Mat4::IDENTITY, 0.8, 0.2, 0.1);
        FabricDomainFrame::from_inputs(
            frame,
            &[HairDomainInput {
                identity: identity(1, 1),
                groom: &groom,
            }],
            &[VolumeDomainInput {
                identity: identity(2, 2),
                layer,
                plan: &plan,
            }],
            &[DecalDomainInput {
                identity: identity(3, 3),
                projector: &projector,
                material: &prism_render_architecture::render_fabric::DecalMaterial::default(),
                receiver: &prism_render_architecture::render_fabric::DecalReceiver::default(),
            }],
        )
        .unwrap()
    }

    fn hair_domain_frame(frame: u64) -> FabricDomainFrame {
        let groom = HairGroup {
            handle: HairGroupHandle(4),
            guide_strand_count: 2,
            max_render_strands: 8,
            segments_per_strand: 4,
            deformation: DeformationHandle(6),
            native_form: HairLodTier::Strands,
        };
        FabricDomainFrame::from_inputs(
            frame,
            &[HairDomainInput {
                identity: DomainFrameIdentity {
                    object: DomainObjectHandle::new(1, 1),
                    history_key: 1,
                    motion_source: MotionSource::Rigid,
                },
                groom: &groom,
            }],
            &[],
            &[],
        )
        .unwrap()
    }

    fn volume_decal_domain_frame(frame: u64) -> FabricDomainFrame {
        let layer = CloudLayerHandle(5);
        let plan = VolumetricPlan {
            scheduled: vec![VolumetricJobRequest {
                handle: layer,
                kind: VolumetricJobKind::Raymarch,
                cost: 10,
                priority: 3,
            }],
            ..Default::default()
        };
        let projector = DecalProjector::new(Mat4::IDENTITY, 0.8, 0.2, 0.1);
        let identity = |index, history_key| DomainFrameIdentity {
            object: DomainObjectHandle::new(index, 1),
            history_key,
            motion_source: MotionSource::Rigid,
        };
        FabricDomainFrame::from_inputs(
            frame,
            &[],
            &[VolumeDomainInput {
                identity: identity(2, 2),
                layer,
                plan: &plan,
            }],
            &[DecalDomainInput {
                identity: identity(3, 3),
                projector: &projector,
                material: &prism_render_architecture::render_fabric::DecalMaterial::default(),
                receiver: &prism_render_architecture::render_fabric::DecalReceiver::default(),
            }],
        )
        .unwrap()
    }

    #[test]
    fn converts_committed_scene_to_a_real_non_empty_item() {
        let (scene, geometry, extracted) = committed_scene();
        let frame = build_render_fabric_frame(9, [&extracted], &scene, &geometry).unwrap();

        assert_eq!(frame.frame(), 9);
        assert_eq!(frame.len(), 1);
        let item = frame.items()[0];
        assert_eq!(
            item.object_id,
            RenderObjectId::Surface(extracted.handle.unwrap())
        );
        assert_eq!(item.domain, RenderDomain::Surface);
        assert_eq!(item.motion_source, MotionSource::Rigid);
        assert_eq!(
            item.history_key,
            item.object_id.scene_handle().unwrap().index
        );
        assert_eq!(item.payload_role(), SURFACE_BOUNDS_PAYLOAD_ROLE);
        assert!(matches!(
            item.payload,
            DomainPayload::Value(ValuePayload {
                value: PayloadValue::Bounds {
                    min: [1.0, 1.0, 1.0],
                    max: [3.0, 5.0, 7.0],
                },
                ..
            })
        ));
    }

    #[test]
    fn production_rebuilds_reuse_the_shared_allocation_across_empty_frames() {
        let (scene, geometry, extracted) = committed_scene();
        let mut world = World::new();
        world.insert_resource(scene);
        world.insert_resource(geometry);
        world.init_resource::<RenderFabricFrameClock>();
        world.init_resource::<RenderFabricFrame>();
        world.init_resource::<FabricDomainContributions>();
        world.init_resource::<FabricDomainAggregationStatus>();
        let entity = world.spawn(extracted.clone()).id();

        world
            .run_system_once(build_render_fabric_frame_system)
            .unwrap();
        let frame = world.resource::<RenderFabricFrame>();
        assert_eq!(frame.frame(), 1);
        let allocation = frame.items().as_ptr();
        let expected = frame.items()[0];
        world
            .run_system_once(build_render_fabric_frame_system)
            .unwrap();
        let frame = world.resource::<RenderFabricFrame>();
        assert_eq!(frame.frame(), 2);
        assert_eq!(frame.items(), &[expected]);
        assert_eq!(frame.items().as_ptr(), allocation);

        world.entity_mut(entity).remove::<ExtractedSceneInstance>();
        world
            .run_system_once(build_render_fabric_frame_system)
            .unwrap();
        let frame = world.resource::<RenderFabricFrame>();
        assert_eq!(frame.frame(), 3);
        assert!(frame.is_empty());
        assert_eq!(frame.items().as_ptr(), allocation);

        world.entity_mut(entity).insert(extracted);
        world
            .run_system_once(build_render_fabric_frame_system)
            .unwrap();
        let frame = world.resource::<RenderFabricFrame>();
        assert_eq!(frame.frame(), 4);
        assert_eq!(frame.items(), &[expected]);
        assert_eq!(frame.items().as_ptr(), allocation);
    }

    #[test]
    fn failed_rebuilds_discard_old_and_partial_items_without_losing_capacity() {
        let (scene, geometry, extracted) = committed_scene();
        let mut frame =
            RenderFabricFrame::from_instances(1, [&extracted], &scene, &geometry).unwrap();
        let expected = frame.items()[0];
        let other_history = FrameRenderItem {
            history_key: expected.history_key.wrapping_add(1),
            ..expected
        };
        frame
            .rebuild(1, [&extracted], &scene, &geometry, &[other_history])
            .unwrap();
        let allocation = frame.items().as_ptr();
        let mut uncommitted = extracted.clone();
        uncommitted.handle = None;
        assert_eq!(
            frame.rebuild(2, [&extracted, &uncommitted], &scene, &geometry, &[]),
            Err(RenderFabricFrameError::UncommittedInstance)
        );
        assert_eq!(frame.frame(), 2);
        assert!(frame.is_empty());
        assert_eq!(frame.items().as_ptr(), allocation);
        assert_eq!(
            frame.rebuild(3, [&extracted, &extracted], &scene, &geometry, &[]),
            Err(RenderFabricFrameError::DuplicateItem {
                object: expected.object_id,
                domain: expected.domain,
                history_key: expected.history_key,
                role: expected.payload_role(),
            })
        );
        assert_eq!(frame.frame(), 3);
        assert!(frame.is_empty());
        assert_eq!(frame.items().as_ptr(), allocation);

        frame
            .rebuild(4, [&extracted], &scene, &geometry, &[])
            .unwrap();
        assert_eq!(frame.items(), &[expected]);
        assert_eq!(frame.items().as_ptr(), allocation);
    }

    #[test]
    fn shared_validation_preserves_nonfinite_bounds_errors_for_both_constructors() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
            let (scene, geometry, extracted) = committed_scene_with_bounds(SceneBounds {
                center: [value, 0.0, 0.0],
                half_extents: [f32::MAX, 1.0, 1.0],
                radius: 1.0,
                _padding: 0.0,
            });
            let expected = RenderFabricFrameError::NonFiniteBounds {
                handle: extracted.handle.unwrap(),
            };
            assert_eq!(
                frame_render_item(&extracted, &scene, &geometry),
                Err(expected)
            );
            assert_eq!(
                RenderFabricFrame::from_instances(1, [&extracted], &scene, &geometry),
                Err(expected)
            );
        }
    }

    #[test]
    fn shared_validation_rejects_inverted_surface_bounds() {
        let (scene, geometry, extracted) = committed_scene_with_bounds(SceneBounds {
            center: [0.0; 3],
            half_extents: [-1.0, 1.0, 1.0],
            radius: 1.0,
            _padding: 0.0,
        });
        assert_eq!(
            frame_render_item(&extracted, &scene, &geometry),
            Err(RenderFabricFrameError::InvalidFrame(
                SharedRenderFabricFrameError::InvertedBounds {
                    object: RenderObjectId::Surface(extracted.handle.unwrap()),
                    role: SURFACE_BOUNDS_PAYLOAD_ROLE,
                }
            ))
        );
    }

    #[test]
    fn scene_geometry_and_material_generations_are_not_erased_by_shared_storage() {
        let (scene, geometry, extracted) = committed_scene();
        let handle = extracted.handle.unwrap();
        let mut stale = extracted.clone();
        let stale_handle = SceneHandle::new(handle.index, handle.generation + 1);
        stale.handle = Some(stale_handle);
        assert_eq!(
            frame_render_item(&stale, &scene, &geometry),
            Err(RenderFabricFrameError::StaleSceneHandle {
                handle: stale_handle
            })
        );

        let mut stale = extracted.clone();
        let resident = extracted.geometry.unwrap();
        let stale_geometry = GeometryHandle::new(resident.index, resident.generation + 1);
        stale.geometry = Some(stale_geometry);
        assert_eq!(
            frame_render_item(&stale, &scene, &geometry),
            Err(RenderFabricFrameError::GeometryHandleMismatch {
                handle,
                extracted: stale_geometry,
                scene: resident,
            })
        );

        let mut stale = extracted.clone();
        let resident = extracted.material;
        stale.material = SceneMaterialHandle::new(resident.index, resident.generation + 1);
        assert_eq!(
            frame_render_item(&stale, &scene, &geometry),
            Err(RenderFabricFrameError::MaterialHandleMismatch {
                handle,
                extracted: stale.material,
                scene: resident,
            })
        );
    }

    #[test]
    fn rejects_uncommitted_or_missing_geometry_instead_of_emitting_empty_items() {
        let (scene, geometry, mut extracted) = committed_scene();
        extracted.handle = None;
        assert_eq!(
            frame_render_item(&extracted, &scene, &geometry),
            Err(RenderFabricFrameError::UncommittedInstance)
        );

        let (scene, _, extracted) = committed_scene();
        let empty_geometry = RenderGeometryRegistry::default();
        assert!(matches!(
            frame_render_item(&extracted, &scene, &empty_geometry),
            Err(RenderFabricFrameError::MissingGeometry { .. })
        ));
    }

    #[test]
    fn frame_order_is_deterministic_for_reversed_instance_input() {
        let (mut scene, geometry, extracted) = committed_scene();
        let first = extracted.handle.expect("committed handle");
        let second = scene.allocate().expect("second scene slot");
        let record = *scene.mirror().get(first).expect("committed record");
        let mut transaction_builder = SceneTransactionBuilder::for_producer(2, 2, 2);
        transaction_builder.push(SceneOperation::Create {
            handle: second,
            record,
        });
        let transaction = transaction_builder.finish();
        let mut world = World::new();
        let mut buffers = GpuSceneBuffers::from_world(&mut world);
        let report = scene.apply_transaction(&mut buffers, &transaction);
        assert!(report.errors.is_empty());

        let mut second_instance = extracted.clone();
        second_instance.handle = Some(second);
        let frame = build_render_fabric_frame(2, [&second_instance, &extracted], &scene, &geometry)
            .unwrap();

        assert_eq!(
            frame
                .items()
                .iter()
                .map(|item| item.object_id.scene_handle().unwrap())
                .collect::<Vec<_>>(),
            vec![first, second]
        );
    }

    #[test]
    fn duplicate_frame_handles_are_rejected() {
        let (scene, geometry, extracted) = committed_scene();
        let error =
            build_render_fabric_frame(1, [&extracted, &extracted], &scene, &geometry).unwrap_err();
        assert!(matches!(
            error,
            RenderFabricFrameError::DuplicateItem { .. }
        ));
    }

    #[test]
    fn shared_frame_merges_real_particle_items_without_scene_identity_fabrication() {
        let (scene, geometry, extracted) = committed_scene();
        let particles = ParticleFabricFrame::from_batch(&crate::particle::ParticleExtractBatch {
            frame: 12,
            instances: vec![crate::particle::ParticleInstanceSnapshot {
                instance: (2_u64 << 32) | 7,
                system_asset: 9,
                fixed_tick: 10,
                elapsed_seconds: 0.5,
                playback_rate: 1.0,
                seed: 11,
                translation: [1.0, 2.0, 3.0],
            }],
        })
        .unwrap();

        let frame = build_render_fabric_frame_with_particles(
            12,
            [&extracted],
            &scene,
            &geometry,
            &particles,
        )
        .unwrap();
        assert_eq!(frame.len(), 2);
        assert_eq!(frame.frame(), 12);
        assert!(frame
            .items()
            .iter()
            .any(|item| matches!(item.object_id, RenderObjectId::Surface(_))));
        assert!(frame
            .items()
            .iter()
            .any(|item| matches!(item.object_id, RenderObjectId::Particle(_))));
        assert!(frame
            .items()
            .iter()
            .filter(|item| item.domain == RenderDomain::Particle)
            .all(|item| item.object_id.scene_handle().is_none()));
    }

    #[test]
    fn shared_frame_merges_surface_with_real_non_surface_domain_extraction() {
        let (scene, geometry, extracted) = committed_scene();
        let domains = all_domain_frame(21);

        let frame = RenderFabricFrame::from_instances_with_domain_frame(
            21,
            [&extracted],
            &scene,
            &geometry,
            &domains,
        )
        .unwrap();

        assert_eq!(frame.len(), 20);
        assert!(frame
            .items()
            .iter()
            .any(|item| item.domain == RenderDomain::Surface));
        for domain in [
            RenderDomain::Hair,
            RenderDomain::Volume,
            RenderDomain::Decal,
        ] {
            assert!(frame.items().iter().any(|item| item.domain == domain));
        }
    }

    #[test]
    fn domain_contributions_merge_same_frame_and_are_consumed_once() {
        let complete = all_domain_frame(7);
        let mut contributions = FabricDomainContributions::default();
        contributions.publish(hair_domain_frame(7)).unwrap();
        contributions.publish(volume_decal_domain_frame(7)).unwrap();

        let items = contributions.drain_for_frame(7).unwrap();
        assert_eq!(items, complete.items());
        assert!(contributions.drain_for_frame(8).unwrap().is_empty());
    }

    #[test]
    fn domain_contributions_reject_mixed_frames_and_recover_after_drain() {
        let mut contributions = FabricDomainContributions::default();
        contributions.publish(FabricDomainFrame::empty(10)).unwrap();
        let expected = FabricDomainAggregationError::MixedSourceFrames {
            retained: 10,
            incoming: 11,
        };
        assert_eq!(
            contributions.publish(FabricDomainFrame::empty(11)),
            Err(expected)
        );
        assert_eq!(contributions.drain_for_frame(11), Err(expected));

        contributions.publish(FabricDomainFrame::empty(12)).unwrap();
        assert!(contributions.drain_for_frame(12).unwrap().is_empty());
    }

    #[test]
    fn domain_contributions_reject_duplicate_cross_producer_items() {
        let mut contributions = FabricDomainContributions::default();
        contributions.publish(hair_domain_frame(7)).unwrap();
        let expected = FabricDomainAggregationError::InvalidContribution(
            SharedRenderFabricFrameError::DuplicateItem {
                object: hair_domain_frame(7).items()[0].object_id,
                domain: RenderDomain::Hair,
                history_key: hair_domain_frame(7).items()[0].history_key,
                role: hair_domain_frame(7).items()[0].payload_role(),
            },
        );
        assert_eq!(contributions.publish(hair_domain_frame(7)), Err(expected));
        assert_eq!(contributions.drain_for_frame(7), Err(expected));

        contributions.publish(hair_domain_frame(8)).unwrap();
        assert!(!contributions.drain_for_frame(8).unwrap().is_empty());
    }

    #[test]
    fn production_aggregation_consumes_domains_and_never_replays_removed_producers() {
        let (scene, geometry, extracted) = committed_scene();
        let mut world = World::new();
        world.insert_resource(scene);
        world.insert_resource(geometry);
        world.init_resource::<RenderFabricFrameClock>();
        world.init_resource::<RenderFabricFrame>();
        world.init_resource::<FabricDomainContributions>();
        world.init_resource::<FabricDomainAggregationStatus>();
        world.spawn(extracted);
        world
            .resource_mut::<FabricDomainContributions>()
            .publish(all_domain_frame(1))
            .unwrap();

        world
            .run_system_once(build_render_fabric_frame_system)
            .unwrap();
        let frame = world.resource::<RenderFabricFrame>();
        assert_eq!(frame.frame(), 1);
        assert_eq!(frame.len(), 20);
        let status = world.resource::<FabricDomainAggregationStatus>();
        assert_eq!(status.frame(), 1);
        assert_eq!(status.next_frame(), Some(2));
        assert_eq!(status.accepted_items(), 19);
        assert_eq!(status.rejection(), None);

        world
            .run_system_once(build_render_fabric_frame_system)
            .unwrap();
        let frame = world.resource::<RenderFabricFrame>();
        assert_eq!(frame.frame(), 2);
        assert_eq!(frame.len(), 1);
        assert_eq!(frame.items()[0].domain, RenderDomain::Surface);
        let status = world.resource::<FabricDomainAggregationStatus>();
        assert_eq!(status.accepted_items(), 0);
        assert_eq!(status.rejection(), None);

        world
            .resource_mut::<FabricDomainContributions>()
            .publish(all_domain_frame(2))
            .unwrap();
        world
            .run_system_once(build_render_fabric_frame_system)
            .unwrap();
        let frame = world.resource::<RenderFabricFrame>();
        assert_eq!(frame.frame(), 3);
        assert_eq!(frame.len(), 1);
        assert_eq!(frame.items()[0].domain, RenderDomain::Surface);
        assert_eq!(
            world
                .resource::<FabricDomainAggregationStatus>()
                .rejection(),
            Some(FabricDomainAggregationError::PendingFrameMismatch {
                requested: 3,
                actual: 2,
            })
        );
    }

    #[test]
    fn production_aggregation_clock_exhaustion_clears_publication_and_pending_state() {
        let (scene, geometry, extracted) = committed_scene();
        let initial =
            RenderFabricFrame::from_instances(u64::MAX - 1, [&extracted], &scene, &geometry)
                .unwrap();
        let mut world = World::new();
        world.insert_resource(scene);
        world.insert_resource(geometry);
        world.insert_resource(RenderFabricFrameClock(u64::MAX - 1));
        world.insert_resource(initial);
        world.init_resource::<FabricDomainContributions>();
        world.init_resource::<FabricDomainAggregationStatus>();
        world.spawn(extracted);
        world
            .resource_mut::<FabricDomainContributions>()
            .publish(all_domain_frame(u64::MAX))
            .unwrap();

        world
            .run_system_once(build_render_fabric_frame_system)
            .unwrap();
        assert_eq!(world.resource::<RenderFabricFrame>().len(), 20);
        let allocation = world.resource::<RenderFabricFrame>().items().as_ptr();

        for conflicting_frames in [false, true] {
            let mut contributions = world.resource_mut::<FabricDomainContributions>();
            contributions.publish(all_domain_frame(u64::MAX)).unwrap();
            if conflicting_frames {
                assert!(contributions.publish(hair_domain_frame(0)).is_err());
            }
            world
                .run_system_once(build_render_fabric_frame_system)
                .unwrap();
            let frame = world.resource::<RenderFabricFrame>();
            assert_eq!(frame.frame(), u64::MAX);
            assert!(frame.is_empty());
            assert_eq!(frame.items().as_ptr(), allocation);
            assert_eq!(world.resource::<RenderFabricFrameClock>().0, u64::MAX);
            let status = world.resource::<FabricDomainAggregationStatus>();
            assert_eq!(status.frame(), u64::MAX);
            assert_eq!(status.next_frame(), None);
            assert_eq!(status.accepted_items(), 0);
            assert_eq!(
                status.rejection(),
                Some(FabricDomainAggregationError::FrameClockExhausted)
            );
            assert_eq!(
                *world.resource::<FabricDomainContributions>(),
                FabricDomainContributions::default()
            );
        }
    }

    #[test]
    fn production_aggregation_invalid_surface_clears_domains_and_recovers_without_replay() {
        let (scene, geometry, extracted) = committed_scene();
        let initial =
            RenderFabricFrame::from_instances(0, [&extracted], &scene, &geometry).unwrap();
        let mut world = World::new();
        world.insert_resource(scene);
        world.insert_resource(geometry);
        world.insert_resource(initial);
        world.init_resource::<RenderFabricFrameClock>();
        world.init_resource::<FabricDomainContributions>();
        world.init_resource::<FabricDomainAggregationStatus>();
        world.spawn(extracted.clone());
        let mut invalid = extracted.clone();
        invalid.handle = None;
        let invalid_entity = world.spawn(invalid).id();
        world
            .resource_mut::<FabricDomainContributions>()
            .publish(all_domain_frame(1))
            .unwrap();

        world
            .run_system_once(build_render_fabric_frame_system)
            .unwrap();
        let frame = world.resource::<RenderFabricFrame>();
        assert_eq!(frame.frame(), 1);
        assert!(frame.is_empty());
        let status = world.resource::<FabricDomainAggregationStatus>();
        assert_eq!(status.accepted_items(), 0);
        assert_eq!(status.next_frame(), Some(2));
        assert_eq!(
            status.rejection(),
            Some(FabricDomainAggregationError::SharedFrame(
                RenderFabricFrameError::UncommittedInstance
            ))
        );
        assert_eq!(
            *world.resource::<FabricDomainContributions>(),
            FabricDomainContributions::default()
        );

        world.despawn(invalid_entity);
        world
            .run_system_once(build_render_fabric_frame_system)
            .unwrap();
        let frame = world.resource::<RenderFabricFrame>();
        assert_eq!(frame.frame(), 2);
        assert_eq!(frame.len(), 1);
        assert_eq!(frame.items()[0].domain, RenderDomain::Surface);
        assert_eq!(
            world
                .resource::<FabricDomainAggregationStatus>()
                .rejection(),
            None
        );
    }

    #[test]
    fn production_aggregation_shared_validation_failure_clears_the_entire_frame() {
        let (scene, geometry, extracted) = committed_scene();
        let initial =
            RenderFabricFrame::from_instances(0, [&extracted], &scene, &geometry).unwrap();
        let expected = initial.items()[0];
        let mut world = World::new();
        world.insert_resource(scene);
        world.insert_resource(geometry);
        world.insert_resource(initial);
        world.init_resource::<RenderFabricFrameClock>();
        world.init_resource::<FabricDomainContributions>();
        world.init_resource::<FabricDomainAggregationStatus>();
        world.spawn(extracted.clone());
        let duplicate = world.spawn(extracted).id();
        world
            .resource_mut::<FabricDomainContributions>()
            .publish(all_domain_frame(1))
            .unwrap();

        world
            .run_system_once(build_render_fabric_frame_system)
            .unwrap();
        let frame = world.resource::<RenderFabricFrame>();
        assert_eq!(frame.frame(), 1);
        assert!(frame.is_empty());
        let status = world.resource::<FabricDomainAggregationStatus>();
        assert_eq!(status.accepted_items(), 0);
        assert_eq!(
            status.rejection(),
            Some(FabricDomainAggregationError::SharedFrame(
                RenderFabricFrameError::DuplicateItem {
                    object: expected.object_id,
                    domain: expected.domain,
                    history_key: expected.history_key,
                    role: expected.payload_role(),
                }
            ))
        );

        world.despawn(duplicate);
        world
            .run_system_once(build_render_fabric_frame_system)
            .unwrap();
        let frame = world.resource::<RenderFabricFrame>();
        assert_eq!(frame.frame(), 2);
        assert_eq!(frame.items(), &[expected]);
        assert_eq!(
            world
                .resource::<FabricDomainAggregationStatus>()
                .rejection(),
            None
        );
    }

    #[test]
    fn shared_frame_rejects_domain_source_frame_mismatch() {
        let (scene, geometry, mut extracted) = committed_scene();
        // Clock mismatch must win even if scene extraction would fail.
        extracted.handle = None;
        let domains = FabricDomainFrame::empty(20);
        assert!(matches!(
            RenderFabricFrame::from_instances_with_domain_frame(
                21,
                [&extracted],
                &scene,
                &geometry,
                &domains,
            ),
            Err(RenderFabricFrameError::SourceFrameMismatch {
                source_name: "Hair/Volume/Decal",
                requested: 21,
                actual: 20,
            })
        ));
    }

    #[test]
    fn shared_frame_rejects_particle_source_frame_mismatch_before_scene_lowering() {
        let (scene, geometry, mut extracted) = committed_scene();
        extracted.handle = None;
        assert_eq!(
            build_render_fabric_frame_with_particles(
                21,
                [&extracted],
                &scene,
                &geometry,
                &ParticleFabricFrame::empty(20),
            ),
            Err(RenderFabricFrameError::SourceFrameMismatch {
                source_name: "Particle",
                requested: 21,
                actual: 20,
            })
        );
    }
}
