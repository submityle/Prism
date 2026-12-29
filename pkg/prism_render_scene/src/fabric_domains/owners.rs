//! Bevy render-world owners and the production contribution producer.
//!
//! Hair and decal descriptors are persistent render-world snapshots: they are
//! emitted every frame until explicitly removed. Volume layer identities are
//! persistent, while [`VolumetricPlan`] is consumed as a one-shot input by the
//! next collection pass and is never retained as a reusable contribution.

use bevy_ecs::prelude::{Component, Query, Res, ResMut, Resource};
use bevy_render::Extract;
use prism_render_architecture::{
    hair::{groom_import::ResampledGroom, HairGroup},
    render_fabric::{DecalMaterial, DecalReceiver, DomainObjectHandle, RenderDomain},
    volumetric::{budget::VolumetricPlan, CloudLayerHandle},
};
use prism_render_shading::gi::decal::DecalProjector;
use thiserror::Error;

use super::{
    DecalDomainInput, DomainFrameIdentity, FabricDomainFrame, FabricDomainFrameError,
    HairDomainInput, VolumeDomainInput,
};
use crate::fabric_frame::{
    FabricDomainAggregationError, FabricDomainAggregationStatus, FabricDomainContributions,
};

/// One render-world-owned Hair object with immutable temporal identity.
#[derive(Clone, Debug, PartialEq)]
pub struct OwnedHairDomainObject {
    identity: DomainFrameIdentity,
    groom: HairGroup,
    geometry: ResampledGroom,
}

impl OwnedHairDomainObject {
    #[must_use]
    pub const fn identity(&self) -> DomainFrameIdentity {
        self.identity
    }

    #[must_use]
    pub const fn groom(&self) -> &HairGroup {
        &self.groom
    }

    #[must_use]
    pub const fn geometry(&self) -> &ResampledGroom {
        &self.geometry
    }
}

/// Cache-friendly, deterministically ordered owner of extracted Hair inputs.
#[derive(Resource, Clone, Debug, Default, PartialEq)]
pub struct HairRenderWorldOwner {
    objects: Vec<OwnedHairDomainObject>,
}

impl HairRenderWorldOwner {
    fn replace_validated_snapshot(&mut self, objects: Vec<OwnedHairDomainObject>) {
        self.objects = objects;
    }

    /// Registers a new object. Its handle, history stream, and motion source
    /// remain immutable until removal, preventing accidental temporal aliasing.
    pub fn register(
        &mut self,
        identity: DomainFrameIdentity,
        groom: HairGroup,
        geometry: ResampledGroom,
    ) -> Result<(), DomainOwnerMutationError> {
        validate_identity(RenderDomain::Hair, identity)?;
        match search_by_object(&self.objects, identity.object, |entry| entry.identity) {
            Ok(_) => Err(DomainOwnerMutationError::AlreadyRegistered {
                domain: RenderDomain::Hair,
                object: identity.object,
            }),
            Err(index) => {
                self.objects.insert(
                    index,
                    OwnedHairDomainObject {
                        identity,
                        groom,
                        geometry,
                    },
                );
                Ok(())
            }
        }
    }

    /// Replaces only the current groom snapshot while retaining temporal
    /// identity and history continuity.
    pub fn update_groom(
        &mut self,
        object: DomainObjectHandle,
        groom: HairGroup,
        geometry: ResampledGroom,
    ) -> Result<(), DomainOwnerMutationError> {
        let index = registered_index(&self.objects, RenderDomain::Hair, object, |entry| {
            entry.identity
        })?;
        self.objects[index].groom = groom;
        self.objects[index].geometry = geometry;
        Ok(())
    }

    pub fn remove(&mut self, object: DomainObjectHandle) -> Option<OwnedHairDomainObject> {
        search_by_object(&self.objects, object, |entry| entry.identity)
            .ok()
            .map(|index| self.objects.remove(index))
    }

    #[must_use]
    pub fn get(&self, object: DomainObjectHandle) -> Option<&OwnedHairDomainObject> {
        search_by_object(&self.objects, object, |entry| entry.identity)
            .ok()
            .map(|index| &self.objects[index])
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.objects.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.objects.is_empty()
    }

    /// Iterates the deterministic object snapshot without cloning groom geometry.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &OwnedHairDomainObject> {
        self.objects.iter()
    }
}

/// One render-world-owned volumetric layer with immutable temporal identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OwnedVolumeDomainObject {
    identity: DomainFrameIdentity,
    layer: CloudLayerHandle,
}

impl OwnedVolumeDomainObject {
    #[must_use]
    pub const fn identity(&self) -> DomainFrameIdentity {
        self.identity
    }

    #[must_use]
    pub const fn layer(&self) -> CloudLayerHandle {
        self.layer
    }
}

/// Render-world owner of stable Volume layers and one-shot frame plans.
#[derive(Resource, Clone, Debug, Default, Eq, PartialEq)]
pub struct VolumeRenderWorldOwner {
    objects: Vec<OwnedVolumeDomainObject>,
    pending_plan: Option<VolumetricPlan>,
}

impl VolumeRenderWorldOwner {
    pub fn register(
        &mut self,
        identity: DomainFrameIdentity,
        layer: CloudLayerHandle,
    ) -> Result<(), DomainOwnerMutationError> {
        validate_identity(RenderDomain::Volume, identity)?;
        match search_by_object(&self.objects, identity.object, |entry| entry.identity) {
            Ok(_) => Err(DomainOwnerMutationError::AlreadyRegistered {
                domain: RenderDomain::Volume,
                object: identity.object,
            }),
            Err(index) => {
                self.objects
                    .insert(index, OwnedVolumeDomainObject { identity, layer });
                Ok(())
            }
        }
    }

    /// Queues the actual budget result for the next collection set. A plan may
    /// only be submitted once before collection, making accidental overwrite
    /// and stale replay observable instead of silently accepting either.
    pub fn submit_plan(&mut self, plan: VolumetricPlan) -> Result<(), DomainOwnerMutationError> {
        if self.pending_plan.is_some() {
            return Err(DomainOwnerMutationError::VolumePlanAlreadyPending);
        }
        self.pending_plan = Some(plan);
        Ok(())
    }

    /// Explicitly discards a queued plan, for example when its source view was
    /// invalidated before the render schedule reached collection.
    pub fn clear_pending_plan(&mut self) -> Option<VolumetricPlan> {
        self.pending_plan.take()
    }

    pub fn remove(&mut self, object: DomainObjectHandle) -> Option<OwnedVolumeDomainObject> {
        search_by_object(&self.objects, object, |entry| entry.identity)
            .ok()
            .map(|index| self.objects.remove(index))
    }

    #[must_use]
    pub fn get(&self, object: DomainObjectHandle) -> Option<&OwnedVolumeDomainObject> {
        search_by_object(&self.objects, object, |entry| entry.identity)
            .ok()
            .map(|index| &self.objects[index])
    }

    #[must_use]
    pub fn has_pending_plan(&self) -> bool {
        self.pending_plan.is_some()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.objects.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.objects.is_empty()
    }

    /// Iterates the deterministic object snapshot.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &OwnedVolumeDomainObject> {
        self.objects.iter()
    }
}

/// One render-world-owned Decal object with immutable temporal identity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OwnedDecalDomainObject {
    identity: DomainFrameIdentity,
    projector: DecalProjector,
    material: DecalMaterial,
    receiver: DecalReceiver,
}

impl OwnedDecalDomainObject {
    #[must_use]
    pub const fn identity(&self) -> DomainFrameIdentity {
        self.identity
    }

    #[must_use]
    pub const fn projector(&self) -> DecalProjector {
        self.projector
    }

    #[must_use]
    pub const fn material(&self) -> DecalMaterial {
        self.material
    }

    #[must_use]
    pub const fn receiver(&self) -> DecalReceiver {
        self.receiver
    }
}

/// Cache-friendly, deterministically ordered owner of extracted Decal inputs.
#[derive(Resource, Clone, Debug, Default, PartialEq)]
pub struct DecalRenderWorldOwner {
    objects: Vec<OwnedDecalDomainObject>,
}

impl DecalRenderWorldOwner {
    fn replace_validated_snapshot(&mut self, objects: Vec<OwnedDecalDomainObject>) {
        self.objects = objects;
    }

    pub fn register(
        &mut self,
        identity: DomainFrameIdentity,
        projector: DecalProjector,
    ) -> Result<(), DomainOwnerMutationError> {
        self.register_with_data(
            identity,
            projector,
            DecalMaterial::default(),
            DecalReceiver::default(),
        )
    }

    pub fn register_with_data(
        &mut self,
        identity: DomainFrameIdentity,
        projector: DecalProjector,
        material: DecalMaterial,
        receiver: DecalReceiver,
    ) -> Result<(), DomainOwnerMutationError> {
        validate_identity(RenderDomain::Decal, identity)?;
        match search_by_object(&self.objects, identity.object, |entry| entry.identity) {
            Ok(_) => Err(DomainOwnerMutationError::AlreadyRegistered {
                domain: RenderDomain::Decal,
                object: identity.object,
            }),
            Err(index) => {
                self.objects.insert(
                    index,
                    OwnedDecalDomainObject {
                        identity,
                        projector,
                        material,
                        receiver,
                    },
                );
                Ok(())
            }
        }
    }

    /// Replaces only the current projector snapshot while retaining temporal
    /// identity and history continuity.
    pub fn update_projector(
        &mut self,
        object: DomainObjectHandle,
        projector: DecalProjector,
    ) -> Result<(), DomainOwnerMutationError> {
        let index = registered_index(&self.objects, RenderDomain::Decal, object, |entry| {
            entry.identity
        })?;
        self.objects[index].projector = projector;
        Ok(())
    }

    pub fn update_material(
        &mut self,
        object: DomainObjectHandle,
        material: DecalMaterial,
    ) -> Result<(), DomainOwnerMutationError> {
        let index = registered_index(&self.objects, RenderDomain::Decal, object, |entry| {
            entry.identity
        })?;
        self.objects[index].material = material;
        Ok(())
    }

    pub fn update_receiver(
        &mut self,
        object: DomainObjectHandle,
        receiver: DecalReceiver,
    ) -> Result<(), DomainOwnerMutationError> {
        let index = registered_index(&self.objects, RenderDomain::Decal, object, |entry| {
            entry.identity
        })?;
        self.objects[index].receiver = receiver;
        Ok(())
    }

    pub fn remove(&mut self, object: DomainObjectHandle) -> Option<OwnedDecalDomainObject> {
        search_by_object(&self.objects, object, |entry| entry.identity)
            .ok()
            .map(|index| self.objects.remove(index))
    }

    #[must_use]
    pub fn get(&self, object: DomainObjectHandle) -> Option<&OwnedDecalDomainObject> {
        search_by_object(&self.objects, object, |entry| entry.identity)
            .ok()
            .map(|index| &self.objects[index])
    }

    /// Iterates the validated, deterministically ordered Decal snapshot.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &OwnedDecalDomainObject> {
        self.objects.iter()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.objects.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.objects.is_empty()
    }
}

/// Main-world input for one Hair groom published to the shared Fabric frame.
///
/// The object/history/motion identity is owned by the domain producer; this
/// component does not infer gameplay authority or scene identity.
#[derive(Component, Clone, Debug, PartialEq)]
pub struct HairFabricInput {
    /// Stable render-domain identity and temporal stream.
    pub identity: DomainFrameIdentity,
    /// Current authored groom description.
    pub groom: HairGroup,
    /// Current resampled strand geometry consumed by the raster upload path.
    pub geometry: ResampledGroom,
}

/// Main-world input for one Decal projector published to the shared Fabric frame.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct DecalFabricInput {
    /// Stable render-domain identity and temporal stream.
    pub identity: DomainFrameIdentity,
    /// Current world-to-decal transform and projection fades.
    pub projector: DecalProjector,
    /// Material record consumed by the deferred decal resolve.
    pub material: DecalMaterial,
    /// Receiver/G-buffer record used by the production vertical slice.
    pub receiver: DecalReceiver,
}

/// Extracts current Hair and Decal inputs as atomic render-world owner snapshots.
///
/// Rebuilding from the complete extracted query makes component removal and
/// entity despawn retire stale domain contributions on the next extraction.
pub(crate) fn extract_hair_and_decal_fabric_inputs(
    mut hair_owner: ResMut<HairRenderWorldOwner>,
    mut decal_owner: ResMut<DecalRenderWorldOwner>,
    mut diagnostics: ResMut<FabricDomainExtractionDiagnostics>,
    hair: Extract<Query<&HairFabricInput>>,
    decals: Extract<Query<&DecalFabricInput>>,
) {
    let hair_snapshot = hair
        .iter()
        .map(|input| OwnedHairDomainObject {
            identity: input.identity,
            groom: input.groom,
            geometry: input.geometry.clone(),
        })
        .collect();
    let decal_snapshot = decals
        .iter()
        .map(|input| OwnedDecalDomainObject {
            identity: input.identity,
            projector: input.projector,
            material: input.material,
            receiver: input.receiver,
        })
        .collect();
    // Validate both domains before mutating either owner. If either snapshot is
    // invalid, fail closed for both so extraction cannot publish a mixed-age
    // Hair/Decal pair. Record the exact rejection for runtime inspection.
    apply_extracted_snapshots(
        &mut hair_owner,
        &mut decal_owner,
        &mut diagnostics,
        hair_snapshot,
        decal_snapshot,
    );
}

fn apply_extracted_snapshots(
    hair_owner: &mut HairRenderWorldOwner,
    decal_owner: &mut DecalRenderWorldOwner,
    diagnostics: &mut FabricDomainExtractionDiagnostics,
    hair_snapshot: Vec<OwnedHairDomainObject>,
    decal_snapshot: Vec<OwnedDecalDomainObject>,
) {
    let mut hair_snapshot = hair_snapshot;
    let mut decal_snapshot = decal_snapshot;
    hair_snapshot.sort_unstable_by_key(|object| object.identity.object);
    decal_snapshot.sort_unstable_by_key(|object| object.identity.object);
    let result = validate_sorted_snapshot(
        RenderDomain::Hair,
        hair_snapshot.iter().map(|object| object.identity),
    )
    .and_then(|()| {
        validate_sorted_snapshot(
            RenderDomain::Decal,
            decal_snapshot.iter().map(|object| object.identity),
        )
    });
    match result {
        Ok(()) => {
            hair_owner.replace_validated_snapshot(hair_snapshot);
            decal_owner.replace_validated_snapshot(decal_snapshot);
            diagnostics.record_success();
        }
        Err(error) => {
            hair_owner.objects.clear();
            decal_owner.objects.clear();
            diagnostics.record_rejection(error);
        }
    }
}

/// Diagnostics for the atomic main-world Hair/Decal extraction boundary.
#[derive(Resource, Clone, Debug, Default, Eq, PartialEq)]
pub struct FabricDomainExtractionDiagnostics {
    accepted_snapshots: u64,
    rejected_snapshots: u64,
    last_error: Option<DomainOwnerMutationError>,
}

impl FabricDomainExtractionDiagnostics {
    #[must_use]
    pub const fn accepted_snapshots(&self) -> u64 {
        self.accepted_snapshots
    }

    #[must_use]
    pub const fn rejected_snapshots(&self) -> u64 {
        self.rejected_snapshots
    }

    #[must_use]
    pub const fn last_error(&self) -> Option<DomainOwnerMutationError> {
        self.last_error
    }

    fn record_success(&mut self) {
        self.accepted_snapshots = self.accepted_snapshots.saturating_add(1);
        self.last_error = None;
    }

    fn record_rejection(&mut self, error: DomainOwnerMutationError) {
        self.rejected_snapshots = self.rejected_snapshots.saturating_add(1);
        self.last_error = Some(error);
    }
}

/// Queryable production status for the owner-backed frame producer.
#[derive(Resource, Clone, Debug, Default, Eq, PartialEq)]
pub struct FabricDomainOwnerDiagnostics {
    last_source_frame: Option<u64>,
    hair_objects: usize,
    volume_objects: usize,
    decal_objects: usize,
    hair_items: usize,
    volume_items: usize,
    decal_items: usize,
    published_frames: u64,
    rejected_frames: u64,
    last_error: Option<FabricDomainOwnerProducerError>,
}

impl FabricDomainOwnerDiagnostics {
    #[must_use]
    pub const fn last_source_frame(&self) -> Option<u64> {
        self.last_source_frame
    }

    #[must_use]
    pub const fn object_counts(&self) -> [usize; 3] {
        [self.hair_objects, self.volume_objects, self.decal_objects]
    }

    #[must_use]
    pub const fn item_counts(&self) -> [usize; 3] {
        [self.hair_items, self.volume_items, self.decal_items]
    }

    #[must_use]
    pub const fn published_frames(&self) -> u64 {
        self.published_frames
    }

    #[must_use]
    pub const fn rejected_frames(&self) -> u64 {
        self.rejected_frames
    }

    #[must_use]
    pub fn last_error(&self) -> Option<&FabricDomainOwnerProducerError> {
        self.last_error.as_ref()
    }

    fn begin(&mut self, source_frame: Option<u64>, object_counts: [usize; 3]) {
        self.last_source_frame = source_frame;
        [self.hair_objects, self.volume_objects, self.decal_objects] = object_counts;
        self.hair_items = 0;
        self.volume_items = 0;
        self.decal_items = 0;
        self.last_error = None;
    }

    fn publish(&mut self, item_counts: [usize; 3]) {
        [self.hair_items, self.volume_items, self.decal_items] = item_counts;
        self.published_frames = self.published_frames.saturating_add(1);
    }

    fn reject(&mut self, error: FabricDomainOwnerProducerError) {
        self.rejected_frames = self.rejected_frames.saturating_add(1);
        self.last_error = Some(error);
    }
}

/// Registers, builds and publishes all currently owned non-surface inputs.
///
/// This runs in `RenderFabricSystems::CollectDomainContributions`. Every
/// successful build publishes an explicit frame, including an empty one, so
/// clearing all owners cannot leave an ambiguous producer state.
/// [`FabricDomainContributions`] remains one-shot and is drained by the
/// subsequent frame-build set.
pub(crate) fn collect_owned_domain_contributions_system(
    hair: Res<HairRenderWorldOwner>,
    mut volume: ResMut<VolumeRenderWorldOwner>,
    decals: Res<DecalRenderWorldOwner>,
    aggregation: Res<FabricDomainAggregationStatus>,
    mut contributions: ResMut<FabricDomainContributions>,
    mut diagnostics: ResMut<FabricDomainOwnerDiagnostics>,
) {
    let source_frame = aggregation.next_frame();
    diagnostics.begin(
        source_frame,
        [
            hair.objects.len(),
            volume.objects.len(),
            decals.objects.len(),
        ],
    );
    let Some(source_frame) = source_frame else {
        // Consume transient volume work even when the clock is exhausted; it
        // cannot be validly associated with any future Fabric frame.
        volume.pending_plan = None;
        diagnostics.reject(FabricDomainOwnerProducerError::FrameClockExhausted);
        return;
    };

    let volume_plan = volume.pending_plan.take();
    let hair_inputs: Vec<_> = hair
        .objects
        .iter()
        .map(|entry| HairDomainInput {
            identity: entry.identity,
            groom: &entry.groom,
        })
        .collect();
    let volume_inputs: Vec<_> = volume_plan
        .as_ref()
        .into_iter()
        .flat_map(|plan| {
            volume.objects.iter().map(move |entry| VolumeDomainInput {
                identity: entry.identity,
                layer: entry.layer,
                plan,
            })
        })
        .collect();
    let decal_inputs: Vec<_> = decals
        .objects
        .iter()
        .map(|entry| DecalDomainInput {
            identity: entry.identity,
            projector: &entry.projector,
            material: &entry.material,
            receiver: &entry.receiver,
        })
        .collect();

    let frame = match FabricDomainFrame::from_inputs(
        source_frame,
        &hair_inputs,
        &volume_inputs,
        &decal_inputs,
    ) {
        Ok(frame) => frame,
        Err(error) => {
            diagnostics.reject(FabricDomainOwnerProducerError::Build(error));
            return;
        }
    };
    let mut item_counts = [0usize; 3];
    for item in frame.items() {
        let index = match item.domain {
            RenderDomain::Hair => 0,
            RenderDomain::Volume => 1,
            RenderDomain::Decal => 2,
            RenderDomain::Surface | RenderDomain::Particle => continue,
        };
        item_counts[index] = item_counts[index].saturating_add(1);
    }
    if let Err(error) = contributions.publish(frame) {
        diagnostics.reject(FabricDomainOwnerProducerError::Publish(error));
        return;
    }
    diagnostics.publish(item_counts);
}

fn validate_identity(
    domain: RenderDomain,
    identity: DomainFrameIdentity,
) -> Result<(), DomainOwnerMutationError> {
    if identity.object.index() == u32::MAX {
        return Err(DomainOwnerMutationError::ReservedObjectHandle {
            domain,
            object: identity.object,
        });
    }
    Ok(())
}

fn validate_sorted_snapshot(
    domain: RenderDomain,
    identities: impl IntoIterator<Item = DomainFrameIdentity>,
) -> Result<(), DomainOwnerMutationError> {
    let mut previous = None;
    for identity in identities {
        validate_identity(domain, identity)?;
        if previous == Some(identity.object) {
            return Err(DomainOwnerMutationError::AlreadyRegistered {
                domain,
                object: identity.object,
            });
        }
        previous = Some(identity.object);
    }
    Ok(())
}

fn search_by_object<T>(
    objects: &[T],
    object: DomainObjectHandle,
    identity: impl Fn(&T) -> DomainFrameIdentity,
) -> Result<usize, usize> {
    objects.binary_search_by_key(&object, |entry| identity(entry).object)
}

fn registered_index<T>(
    objects: &[T],
    domain: RenderDomain,
    object: DomainObjectHandle,
    identity: impl Fn(&T) -> DomainFrameIdentity,
) -> Result<usize, DomainOwnerMutationError> {
    search_by_object(objects, object, identity)
        .map_err(|_| DomainOwnerMutationError::NotRegistered { domain, object })
}

#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum DomainOwnerMutationError {
    #[error("{domain:?} object {object:?} uses the reserved invalid handle")]
    ReservedObjectHandle {
        domain: RenderDomain,
        object: DomainObjectHandle,
    },
    #[error("{domain:?} object {object:?} is already registered")]
    AlreadyRegistered {
        domain: RenderDomain,
        object: DomainObjectHandle,
    },
    #[error("{domain:?} object {object:?} is not registered")]
    NotRegistered {
        domain: RenderDomain,
        object: DomainObjectHandle,
    },
    #[error("a VolumetricPlan is already pending for the next collection frame")]
    VolumePlanAlreadyPending,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum FabricDomainOwnerProducerError {
    #[error("the render Fabric frame clock is exhausted")]
    FrameClockExhausted,
    #[error("owned domain inputs could not build a Fabric frame: {0}")]
    Build(FabricDomainFrameError),
    #[error("owned domain frame publication was rejected: {0}")]
    Publish(FabricDomainAggregationError),
}

#[cfg(test)]
mod tests {
    use bevy_app::{App, AppLabel, Plugin};
    use bevy_ecs::{
        schedule::{ScheduleLabel, SystemSet},
        system::RunSystemOnce,
        world::World,
    };
    use bevy_render::{extract_plugin::ExtractPlugin, ExtractSchedule, RenderSystems};
    use prism_math::Mat4;
    use prism_render_architecture::{
        deformation::DeformationHandle,
        hair::{dynamics::Vec3, groom_import::StrandAttributes, HairGroupHandle, HairLodTier},
        motion::MotionSource,
        render_fabric::RenderObjectId,
        volumetric::budget::{VolumetricJobKind, VolumetricJobRequest},
    };

    use super::*;
    use crate::{
        fabric_frame::{
            build_render_fabric_frame_system, RenderFabricFrame, RenderFabricFrameClock,
        },
        geometry::RenderGeometryRegistry,
        scene::RenderGpuScene,
    };

    fn identity(index: u32, generation: u32, history_key: u32) -> DomainFrameIdentity {
        DomainFrameIdentity {
            object: DomainObjectHandle::new(index, generation),
            history_key,
            motion_source: MotionSource::VertexAnimation,
        }
    }

    fn hair_group(handle: u32) -> HairGroup {
        HairGroup {
            handle: HairGroupHandle(handle),
            guide_strand_count: 128,
            max_render_strands: 2048,
            segments_per_strand: 16,
            deformation: DeformationHandle(7),
            native_form: HairLodTier::Strands,
        }
    }

    fn resampled_groom(seed: f32) -> ResampledGroom {
        ResampledGroom {
            points_per_strand: 2,
            positions: vec![Vec3::new(seed, 0.0, 0.0), Vec3::new(seed, 1.0, 0.0)],
            attributes: vec![StrandAttributes::new(0.05, 0.01, [0.0; 2], seed as u32)],
        }
    }

    fn render_world() -> World {
        let mut world = World::new();
        world.init_resource::<HairRenderWorldOwner>();
        world.init_resource::<VolumeRenderWorldOwner>();
        world.init_resource::<DecalRenderWorldOwner>();
        world.init_resource::<FabricDomainOwnerDiagnostics>();
        world.init_resource::<FabricDomainContributions>();
        world.init_resource::<FabricDomainAggregationStatus>();
        world.init_resource::<RenderFabricFrameClock>();
        world.init_resource::<RenderFabricFrame>();
        world.init_resource::<RenderGpuScene>();
        world.init_resource::<RenderGeometryRegistry>();
        world
    }

    #[test]
    fn owner_identity_is_stable_while_payload_snapshots_update() {
        let first = identity(4, 2, 11);
        let mut hair = HairRenderWorldOwner::default();
        hair.register(first, hair_group(1), resampled_groom(1.0))
            .unwrap();
        assert!(matches!(
            hair.register(
                DomainFrameIdentity {
                    history_key: 99,
                    ..first
                },
                hair_group(2),
                resampled_groom(2.0)
            ),
            Err(DomainOwnerMutationError::AlreadyRegistered { .. })
        ));
        hair.update_groom(first.object, hair_group(3), resampled_groom(3.0))
            .unwrap();
        let owned = hair.get(first.object).unwrap();
        assert_eq!(owned.identity(), first);
        assert_eq!(owned.groom().handle, HairGroupHandle(3));
        assert_eq!(owned.geometry(), &resampled_groom(3.0));
        assert!(matches!(
            hair.update_groom(
                DomainObjectHandle::new(99, 1),
                hair_group(4),
                resampled_groom(4.0)
            ),
            Err(DomainOwnerMutationError::NotRegistered { .. })
        ));
    }

    #[test]
    fn extracted_hair_and_decal_snapshots_validate_and_replace_atomically() {
        let hair_identity = identity(1, 2, 10);
        let decal_identity = identity(2, 3, 20);
        let mut hair_owner = HairRenderWorldOwner::default();
        let mut decal_owner = DecalRenderWorldOwner::default();
        let mut diagnostics = FabricDomainExtractionDiagnostics::default();
        hair_owner
            .register(identity(8, 1, 80), hair_group(80), resampled_groom(80.0))
            .unwrap();
        decal_owner
            .register(
                identity(9, 1, 90),
                DecalProjector::new(Mat4::IDENTITY, 0.5, 0.1, 0.1),
            )
            .unwrap();

        apply_extracted_snapshots(
            &mut hair_owner,
            &mut decal_owner,
            &mut diagnostics,
            vec![OwnedHairDomainObject {
                identity: hair_identity,
                groom: hair_group(1),
                geometry: resampled_groom(1.0),
            }],
            vec![OwnedDecalDomainObject {
                identity: decal_identity,
                projector: DecalProjector::new(Mat4::IDENTITY, 0.8, 0.2, 0.1),
                material: DecalMaterial::default(),
                receiver: DecalReceiver::default(),
            }],
        );
        assert_eq!(hair_owner.len(), 1);
        assert_eq!(decal_owner.len(), 1);
        assert!(hair_owner.get(hair_identity.object).is_some());
        assert!(decal_owner.get(decal_identity.object).is_some());
        assert_eq!(diagnostics.accepted_snapshots(), 1);
        assert_eq!(diagnostics.rejected_snapshots(), 0);

        let invalid_identity = identity(3, 4, 30);
        apply_extracted_snapshots(
            &mut hair_owner,
            &mut decal_owner,
            &mut diagnostics,
            vec![OwnedHairDomainObject {
                identity: hair_identity,
                groom: hair_group(2),
                geometry: resampled_groom(2.0),
            }],
            vec![
                OwnedDecalDomainObject {
                    identity: invalid_identity,
                    projector: DecalProjector::new(Mat4::IDENTITY, 0.8, 0.2, 0.1),
                    material: DecalMaterial::default(),
                    receiver: DecalReceiver::default(),
                },
                OwnedDecalDomainObject {
                    identity: invalid_identity,
                    projector: DecalProjector::new(Mat4::IDENTITY, 0.7, 0.2, 0.1),
                    material: DecalMaterial::default(),
                    receiver: DecalReceiver::default(),
                },
            ],
        );
        assert!(hair_owner.is_empty());
        assert!(decal_owner.is_empty());
        assert_eq!(diagnostics.accepted_snapshots(), 1);
        assert_eq!(diagnostics.rejected_snapshots(), 1);
        assert_eq!(
            diagnostics.last_error(),
            Some(DomainOwnerMutationError::AlreadyRegistered {
                domain: RenderDomain::Decal,
                object: invalid_identity.object,
            })
        );
    }

    #[test]
    fn extract_schedule_snapshots_components_and_retires_removed_entities() {
        #[derive(AppLabel, Debug, Hash, PartialEq, Eq, Clone, Default, Copy)]
        struct TestRenderApp;
        #[derive(bevy_ecs::schedule::ScheduleLabel, Debug, Hash, PartialEq, Eq, Clone, Default)]
        struct TestRenderSchedule;
        impl TestRenderSchedule {
            fn base_schedule() -> bevy_ecs::schedule::Schedule {
                bevy_ecs::schedule::Schedule::new(Self)
            }
        }
        struct TestExtractionPlugin;
        impl Plugin for TestExtractionPlugin {
            fn build(&self, app: &mut App) {
                app.add_plugins(ExtractPlugin::<TestRenderApp>::new(
                    |_, _| {},
                    TestRenderSchedule::base_schedule,
                    TestRenderSchedule.intern(),
                    RenderSystems::ExtractCommands.intern(),
                    RenderSystems::PostCleanup.intern(),
                ));
                let sub_app = app.get_sub_app_mut(TestRenderApp).unwrap();
                sub_app.add_schedule(TestRenderSchedule::base_schedule());
                sub_app.world_mut().init_resource::<HairRenderWorldOwner>();
                sub_app.world_mut().init_resource::<DecalRenderWorldOwner>();
                sub_app
                    .world_mut()
                    .init_resource::<FabricDomainExtractionDiagnostics>();
                sub_app.add_systems(ExtractSchedule, extract_hair_and_decal_fabric_inputs);
                sub_app.update_schedule = Some(TestRenderSchedule.intern());
            }
        }

        let mut app = App::new();
        app.add_plugins(TestExtractionPlugin);
        let hair_identity = identity(1, 2, 10);
        let decal_identity = identity(2, 3, 20);
        let hair_entity = app
            .world_mut()
            .spawn(HairFabricInput {
                identity: hair_identity,
                groom: hair_group(1),
                geometry: resampled_groom(1.0),
            })
            .id();
        let decal_entity = app
            .world_mut()
            .spawn(DecalFabricInput {
                identity: decal_identity,
                projector: DecalProjector::new(Mat4::IDENTITY, 0.8, 0.2, 0.1),
                material: DecalMaterial::default(),
                receiver: DecalReceiver::default(),
            })
            .id();

        app.update();
        let render_world = app.get_sub_app(TestRenderApp).unwrap().world();
        assert!(render_world
            .resource::<HairRenderWorldOwner>()
            .get(hair_identity.object)
            .is_some_and(|owned| owned.geometry() == &resampled_groom(1.0)));
        assert!(render_world
            .resource::<DecalRenderWorldOwner>()
            .get(decal_identity.object)
            .is_some());
        assert_eq!(
            render_world
                .resource::<FabricDomainExtractionDiagnostics>()
                .accepted_snapshots(),
            1
        );

        app.world_mut().despawn(hair_entity);
        app.world_mut().despawn(decal_entity);
        app.update();
        let render_world = app.get_sub_app(TestRenderApp).unwrap().world();
        assert!(render_world.resource::<HairRenderWorldOwner>().is_empty());
        assert!(render_world.resource::<DecalRenderWorldOwner>().is_empty());
        assert_eq!(
            render_world
                .resource::<FabricDomainExtractionDiagnostics>()
                .accepted_snapshots(),
            2
        );
    }

    #[test]
    fn producer_publishes_real_owned_inputs_and_removal_has_no_stale_replay() {
        let mut world = render_world();
        let hair_identity = identity(1, 3, 10);
        let volume_identity = identity(2, 4, 20);
        let decal_identity = identity(3, 5, 30);
        world
            .resource_mut::<HairRenderWorldOwner>()
            .register(hair_identity, hair_group(8), resampled_groom(8.0))
            .unwrap();
        world
            .resource_mut::<VolumeRenderWorldOwner>()
            .register(volume_identity, CloudLayerHandle(9))
            .unwrap();
        world
            .resource_mut::<VolumeRenderWorldOwner>()
            .submit_plan(VolumetricPlan {
                scheduled: vec![VolumetricJobRequest {
                    handle: CloudLayerHandle(9),
                    kind: VolumetricJobKind::Raymarch,
                    cost: 64,
                    priority: 7,
                }],
                ..Default::default()
            })
            .unwrap();
        world
            .resource_mut::<DecalRenderWorldOwner>()
            .register(
                decal_identity,
                DecalProjector::new(Mat4::IDENTITY, 0.8, 0.2, 0.1),
            )
            .unwrap();

        world
            .run_system_once(collect_owned_domain_contributions_system)
            .unwrap();
        world
            .run_system_once(build_render_fabric_frame_system)
            .unwrap();
        let frame = world.resource::<RenderFabricFrame>();
        assert_eq!(frame.frame(), 1);
        assert!(frame.items().iter().any(|item| {
            item.object_id == RenderObjectId::Hair(hair_identity.object)
                && item.history_key == hair_identity.history_key
                && item.motion_source == hair_identity.motion_source
        }));
        assert!(frame
            .items()
            .iter()
            .any(|item| item.object_id == RenderObjectId::Volume(volume_identity.object)));
        assert!(frame
            .items()
            .iter()
            .any(|item| item.object_id == RenderObjectId::Decal(decal_identity.object)));
        assert!(!world
            .resource::<VolumeRenderWorldOwner>()
            .has_pending_plan());

        world
            .resource_mut::<HairRenderWorldOwner>()
            .remove(hair_identity.object);
        world
            .resource_mut::<VolumeRenderWorldOwner>()
            .remove(volume_identity.object);
        world
            .resource_mut::<DecalRenderWorldOwner>()
            .remove(decal_identity.object);
        world
            .run_system_once(collect_owned_domain_contributions_system)
            .unwrap();
        world
            .run_system_once(build_render_fabric_frame_system)
            .unwrap();
        let frame = world.resource::<RenderFabricFrame>();
        assert_eq!(frame.frame(), 2);
        assert!(frame.is_empty());
        let diagnostics = world.resource::<FabricDomainOwnerDiagnostics>();
        assert_eq!(diagnostics.object_counts(), [0, 0, 0]);
        assert_eq!(diagnostics.item_counts(), [0, 0, 0]);
        assert_eq!(diagnostics.published_frames(), 2);
        assert_eq!(diagnostics.rejected_frames(), 0);
    }

    #[test]
    fn producer_reports_publish_rejection_without_panicking() {
        let mut world = render_world();
        world
            .resource_mut::<FabricDomainContributions>()
            .publish(FabricDomainFrame::empty(99))
            .unwrap();
        world
            .run_system_once(collect_owned_domain_contributions_system)
            .unwrap();
        let diagnostics = world.resource::<FabricDomainOwnerDiagnostics>();
        assert_eq!(diagnostics.published_frames(), 0);
        assert_eq!(diagnostics.rejected_frames(), 1);
        assert_eq!(
            diagnostics.last_error(),
            Some(&FabricDomainOwnerProducerError::Publish(
                FabricDomainAggregationError::MixedSourceFrames {
                    retained: 99,
                    incoming: 1,
                }
            ))
        );
    }
}
